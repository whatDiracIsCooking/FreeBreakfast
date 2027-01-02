//! The NEVPT2 cubic harness's k = 3 references at the QD points, the
//! unequal, the equal, the dynamic one and the SA-3 of doublets
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! "A QD state", "Dynamic weights", "Open shells"), SC and PC: the
//! third derivatives along the one parametrization (`Point::inputs_at` at
//! zero parameters) of term (i)'s Lagrangian's functionals of the
//! integrals at fixed parameters, multipliers and densities, the QD
//! sibling of `skeleton.rs`'s.
//!
//! - **N's adjoint** ([`Functionals::adjoint`]): f = ⟨h̄, h_MO⟩ + ⟨Λ,
//!   B_MO⟩ at L[W^P]'s extra MO adjoint.
//! - **The relaxed functional** ([`Functionals::relaxed`]): E_ρ +
//!   Z·g_SA + Σ_r 2 w_r z_r·(H − E_r) c_r + Σ_{r<s} p_sr ⟨c_s|H|c_r⟩, p_sr =
//!   2 (w_r − w_s) Θ_sr + ζ_sr (`lx.rs`'s L less N), Θ a rotating pair's
//!   alone, so at the equal point, where no pair rotates, p_sr = ζ_sr (θ,
//!   a parameter, is zero along the one parametrization), at ρ = diag
//!   W^P, V_nn included: E_ρ at ρ's γ and Γ, the CI terms at `lx.rs`'s
//!   quadratic forms Σ_r w_r ½ (γ(c_r + u_r) − γ(c_r − u_r)) + Σ_{r<s}
//!   p_sr ¼ (γ(c_r + c_s) − γ(c_r − c_s)), u_r = z_r − (z_r·c_r) c_r, of
//!   trace 0 so with no core term, and Z·g_SA the state average's energy's
//!   derivative along C (1 + ε K(Z)), `skeleton.rs`'s five-point stencil.
//!   At dynamic weights it gains the weights' term μ·(ω − w(E)), ω the
//!   point's weights and μ its multiplier (`point::Point::mu`) held, E_s
//!   = ⟨c_s|H|c_s⟩ + V_nn at the integrals: its derivative is the W′ term
//!   that joins E_ρ's places at the gradient's mix v = ρ + q + u.
//! - **The moved term** ([`Functionals::moved`]): the relaxed functional
//!   at R's integrals over the orbitals carried from R′, as `skeleton.rs`'s.
//! - **The root share** ([`Functionals::root`]): E_ρ, z, Z, Θ, ζ and μ
//!   at zero, and its moved term.
//!
//! Each vector's RDMs are spin-summed over the point's own strings, so at
//! the doublets they are the sum of the open shell's α and β densities.
//!
//! [`Grid`] evaluates them at displaced geometries, each once, along
//! chosen triples ([`Grid::along`], `skeleton::ARRAYS`' order), and N's
//! adjoint alone at a step chosen by its own truncation and measured
//! rounding ([`Grid::balanced`], [`Grid::adjoint_noise`]).

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;
use std::sync::Mutex;

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

use super::super::super::kappa_of;
use super::super::super::pass::{download, upload};
use super::super::super::water::{self, Cas, EriS, Run, Sa, Shared};
use super::super::b::product;
use super::super::point::Inputs;
use super::super::skeleton::{Ladder, RUNGS, Rdms, corners, energy, solve, turned, turned_b};
use super::super::straight::TRIPLES as STRAIGHT;
use super::point::{CONTRACTIONS, Point};

/// The QD skeleton sets' rows, as indices into a, b, c and v: the straight
/// set's, then two with v.
pub(crate) const TRIPLES: [[usize; 3]; 5] =
    [STRAIGHT[0], STRAIGHT[1], STRAIGHT[2], [0, 1, 3], [1, 2, 3]];

/// The stencil's reach: max |ε K(Z)|.
const REACH: f64 = 0.1;

/// One contraction's densities: ρ's RDMs and tr ρ, the CI terms' trace-0
/// RDMs, the state average's and K(Z) (`n_mo²`, column-major).
pub(crate) struct Relaxed {
    pub rho: Rdms,
    pub trace: f64,
    pub transition: Rdms,
    pub sa: Rdms,
    pub k: Vec<f64>,
}

/// The functionals of [`CONTRACTIONS`]' QD states at the point.
pub(crate) struct Functionals<'p> {
    pub point: &'p Point,
    pub relaxed: Vec<Relaxed>,
    /// Each root's RDMs, the weights' term's energies'.
    pub roots: Vec<Rdms>,
}

/// `Σ x_k g_k` of RDMs `g` at coefficients `x`.
fn sum(g: &[&Rdms], x: &[f64]) -> Rdms {
    let mut out = Rdms {
        gamma: vec![0.0; g[0].gamma.len()],
        gamma2: vec![0.0; g[0].gamma2.len()],
    };
    for (g, x) in g.iter().zip(x) {
        out.gamma
            .iter_mut()
            .zip(&g.gamma)
            .for_each(|(o, v)| *o += x * v);
        out.gamma2
            .iter_mut()
            .zip(&g.gamma2)
            .for_each(|(o, v)| *o += x * v);
    }
    out
}

impl<'p> Functionals<'p> {
    /// The functionals at `p`: one plan at R₀ for the RDMs.
    ///
    /// # Panics
    /// If the plan fails.
    pub(crate) fn new(p: &'p Point) -> Self {
        let nr = p.weights.len();
        let dim = p.roots.len() / nr;
        let root = |r: usize| &p.roots[r * dim..(r + 1) * dim];
        let combined = |x: &[f64], y: &[f64], sign: f64| -> Vec<f64> {
            x.iter().zip(y).map(|(x, y)| x + sign * y).collect()
        };
        // The vectors: each root, c_r ± c_s each pair, then each
        // contraction's c_r ± u_r.
        let mut vectors: Vec<Vec<f64>> = (0..nr).map(|r| root(r).to_vec()).collect();
        for r in 0..nr {
            for s in r + 1..nr {
                for sign in [1.0, -1.0] {
                    vectors.push(combined(root(r), root(s), sign));
                }
            }
        }
        for qd in &p.qd {
            for r in 0..nr {
                let z = &qd.z_c[r * dim..(r + 1) * dim];
                let along: f64 = z.iter().zip(root(r)).map(|(a, b)| a * b).sum();
                let u: Vec<f64> = (z.iter().zip(root(r)))
                    .map(|(z, c)| z - along * c)
                    .collect();
                for sign in [1.0, -1.0] {
                    vectors.push(combined(root(r), &u, sign));
                }
            }
        }
        let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
        let job = Job {
            weights: p.weights.clone(),
            vectors,
        };
        let plan = water::run_on(water, p.case.bases, Probe, job);
        let got = std::mem::take(&mut *plan.output(Probe).got.lock().expect("unpoisoned"));
        let roots: Vec<&Rdms> = got[..nr].iter().collect();
        let root_rdms = got[..nr].to_vec();
        let pairs = nr * (nr - 1) / 2;
        let m = p.water.n_mo;
        let orbital_pairs = Pairs::new(m, p.water.n_core, p.water.n_act).expect("the pairs");
        let relaxed = (p.qd.iter().enumerate())
            .map(|(k, qd)| {
                let rho: Vec<f64> = (0..nr).map(|r| qd.w[r + nr * r]).collect();
                let (mut terms, mut x) = (Vec::new(), Vec::new());
                let (mut rotates, mut thetas) = (rotating_pairs(&p.weights), qd.theta.iter());
                let mut n = 0;
                for r in 0..nr {
                    for s in r + 1..nr {
                        let mut c = qd.zeta[n];
                        if rotates.next() == Some(true) {
                            let t = thetas.next().expect("a Θ a rotating pair");
                            c += 2.0 * (p.weights[r] - p.weights[s]) * t;
                        }
                        terms.extend([&got[nr + 2 * n], &got[nr + 2 * n + 1]]);
                        x.extend([0.25 * c, -0.25 * c]);
                        n += 1;
                    }
                }
                let own = nr + 2 * pairs + 2 * nr * k;
                for r in 0..nr {
                    terms.extend([&got[own + 2 * r], &got[own + 2 * r + 1]]);
                    x.extend([0.5 * p.weights[r], -0.5 * p.weights[r]]);
                }
                Relaxed {
                    rho: sum(&roots, &rho),
                    trace: rho.iter().sum(),
                    transition: sum(&terms, &x),
                    sa: sum(&roots, &p.weights),
                    k: kappa_of(&orbital_pairs, m, &qd.z_o),
                }
            })
            .collect();
        Functionals {
            point: p,
            relaxed,
            roots: root_rdms,
        }
    }

    /// f = ⟨h̄, h_MO⟩ + ⟨Λ, B_MO⟩ at `inputs`, contraction `k`'s adjoint.
    pub(crate) fn adjoint(&self, k: usize, inputs: &Inputs) -> f64 {
        let qd = &self.point.qd[k];
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        dot(&qd.h_bar, &inputs.h_mo) + dot(&qd.lambda, &inputs.b_mo)
    }

    /// f's terms' magnitudes, ⟨|h̄|, |h_MO|⟩ + ⟨|Λ|, |B_MO|⟩.
    pub(crate) fn adjoint_scale(&self, k: usize, inputs: &Inputs) -> f64 {
        let qd = &self.point.qd[k];
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| (x * y).abs()).sum::<f64>();
        dot(&qd.h_bar, &inputs.h_mo) + dot(&qd.lambda, &inputs.b_mo)
    }

    /// `rdms`' energy at `inputs`' integrals over the orbitals turned by
    /// `turn`, the core at `omega`.
    fn at(&self, inputs: &Inputs, turn: Option<&[f64]>, rdms: &Rdms, omega: f64) -> f64 {
        let w = &self.point.water;
        let (m, nc, o) = (w.n_mo, w.n_core, w.n_core + w.n_act);
        let q = inputs.b_mo.len() / (m * m);
        let (h, b) = (
            turned(&inputs.h_mo, turn, m, o),
            turned_b(&inputs.b_mo, turn, (q, m, o)),
        );
        energy(&h, &b, rdms, omega, (q, o, nc))
    }

    /// Contraction `k`'s relaxed functional at `inputs`' integrals over
    /// its orbitals turned by `turn` (`n_mo²`; none, the identity).
    pub(crate) fn relaxed(&self, k: usize, inputs: &Inputs, turn: Option<&[f64]>) -> f64 {
        let m = self.point.water.n_mo;
        let d = &self.relaxed[k];
        let identity = |e: usize| f64::from(u8::from(e % m == e / m));
        let base: Vec<f64> = match turn {
            Some(t) => t.to_vec(),
            None => (0..m * m).map(identity).collect(),
        };
        let largest = d.k.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        let eps = REACH / largest;
        let zg = FIRST_5.accumulate(eps, |o_k| {
            let step: Vec<f64> = (0..m * m)
                .map(|e| identity(e) + f64::from(o_k) * eps * d.k[e])
                .collect();
            [self.at(inputs, Some(&product(&base, &step, m)), &d.sa, 1.0)]
        })[0];
        self.root(k, inputs, turn)
            + self.at(inputs, turn, &d.transition, 0.0)
            + zg
            + self.weights_term(k, inputs, turn)
    }

    /// Contraction `k`'s weights' term μ·(ω − w(E)), E the roots' energies
    /// at `inputs` over the orbitals turned by `turn`; zero at fixed
    /// weights.
    fn weights_term(&self, k: usize, inputs: &Inputs, turn: Option<&[f64]>) -> f64 {
        let p = self.point;
        let Some(dynamic) = p.dynamic else {
            return 0.0;
        };
        let e: Vec<f64> = (self.roots.iter())
            .map(|g| self.at(inputs, turn, g, 1.0) + inputs.e_nuc)
            .collect();
        let w = dynamic.weights(&e);
        (p.mu[k].iter().zip(&p.weights).zip(&w))
            .map(|((mu, omega), w)| mu * (omega - w))
            .sum()
    }

    /// Contraction `k`'s root share, E_ρ, V_nn at tr ρ.
    pub(crate) fn root(&self, k: usize, inputs: &Inputs, turn: Option<&[f64]>) -> f64 {
        let d = &self.relaxed[k];
        self.at(inputs, turn, &d.rho, d.trace) + d.trace * inputs.e_nuc
    }

    /// Contraction `k`'s moved terms' functionals, the relaxed one's and
    /// the root share's: `at_r`'s integrals over C(R′) = `c_prime`.
    pub(crate) fn moved(&self, k: usize, at_r: &Inputs, c_prime: &[f64]) -> [f64; 2] {
        let m = self.point.water.n_mo;
        assert_eq!(at_r.c.len(), m * m, "C is square");
        let turn = solve(&at_r.c, c_prime, m);
        [
            self.relaxed(k, at_r, Some(&turn)),
            self.root(k, at_r, Some(&turn)),
        ]
    }
}

/// One geometry's functionals ([`Grid::values`]' order) and inputs.
struct At {
    values: Vec<f64>,
    inputs: Inputs,
}

/// The evaluations at displacements from R₀, each geometry once.
pub(crate) struct Grid<'f, 'p> {
    f: &'f Functionals<'p>,
    cache: HashMap<Vec<u64>, At>,
    /// The geometries evaluated, `inputs_at`'s plans.
    pub evaluations: usize,
}

impl<'f, 'p> Grid<'f, 'p> {
    pub(crate) fn new(f: &'f Functionals<'p>) -> Self {
        Grid {
            f,
            cache: HashMap::new(),
            evaluations: 0,
        }
    }

    /// The geometry R₀ + `r`.
    fn at(&mut self, r: &[f64]) -> &At {
        let key: Vec<u64> = r.iter().map(|x| (x + 0.0).to_bits()).collect();
        if !self.cache.contains_key(&key) {
            let p = self.f.point;
            let m = p.water.n_mo;
            let inputs = p.inputs_at(r, (&vec![0.0; m * m], &vec![0.0; p.roots.len()]));
            let k = CONTRACTIONS.len();
            let values = (0..k)
                .map(|k| self.f.adjoint(k, &inputs))
                .chain((0..k).map(|k| self.f.relaxed(k, &inputs, None)))
                .chain((0..k).map(|k| self.f.root(k, &inputs, None)))
                .collect();
            self.evaluations += 1;
            self.cache.insert(key.clone(), At { values, inputs });
        }
        &self.cache[&key]
    }

    /// Every functional at R₀ + `r`: each contraction's f, then its
    /// relaxed functional, then its root share.
    pub(crate) fn values(&mut self, r: &[f64]) -> Vec<f64> {
        self.at(r).values.clone()
    }

    /// The mixed third central difference of every functional along `d` at
    /// step `s`, `skeleton::Grid::third`'s.
    pub(crate) fn third(&mut self, s: f64, d: [&[f64]; 3]) -> Vec<f64> {
        let mut sum = vec![0.0; 3 * CONTRACTIONS.len()];
        for (a, b, c) in corners() {
            let r: Vec<f64> = (0..d[0].len())
                .map(|i| s * (a * d[0][i] + b * d[1][i] + c * d[2][i]))
                .collect();
            for (t, v) in sum.iter_mut().zip(&self.at(&r).values) {
                *t += a * b * c * v;
            }
        }
        sum.iter().map(|t| t / (8.0 * s * s * s)).collect()
    }

    /// Each contraction's moved terms along `d` at step `s`, the relaxed
    /// functional's, then its root share's, `skeleton::Grid::moved`'s.
    pub(crate) fn moved(&mut self, s: f64, d: [&[f64]; 3]) -> Vec<f64> {
        let k = CONTRACTIONS.len();
        let mut sum = vec![0.0; 2 * k];
        for (i, j, l) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            for (a, b, c) in corners() {
                let r: Vec<f64> = (0..d[0].len())
                    .map(|x| s * (a * d[i][x] + b * d[j][x]))
                    .collect();
                let r_prime: Vec<f64> = d[l].iter().map(|x| s * c * x).collect();
                let c_prime = self.at(&r_prime).inputs.c.clone();
                let f = self.f;
                let at_r = &self.at(&r).inputs;
                for p in 0..k {
                    let [relaxed, root] = f.moved(p, at_r, &c_prime);
                    sum[p] += a * b * c * relaxed;
                    sum[k + p] += a * b * c * root;
                }
            }
        }
        sum.iter().map(|t| t / (8.0 * s * s * s)).collect()
    }

    /// Contraction `k`'s `skeleton::ARRAYS` along each of `triples`, one
    /// element a triple, `skeleton::Grid::along`'s: the adjoint's ladder
    /// from `h.0`, the others' from `h.1`, σ 64 ε of ⟨|h̄|, |h_MO|⟩ +
    /// ⟨|Λ|, |B_MO|⟩ for the adjoint and of |F − V_nn| + V_nn for the
    /// others at R₀, twice it for `relaxed` and `root`.
    pub(crate) fn along(
        &mut self,
        k: usize,
        triples: &[[&[f64]; 3]],
        h: (f64, f64),
    ) -> [Ladder; 5] {
        let (f, n) = (self.f, CONTRACTIONS.len());
        let zero = vec![0.0; triples[0][0].len()];
        let at_r0 = self.values(&zero);
        let inputs = &self.at(&zero).inputs;
        let (scale, e_nuc) = (f.adjoint_scale(k, inputs), inputs.e_nuc);
        let rounding = |x: f64| 64.0 * f64::EPSILON * x;
        let energy = |x: f64| rounding((x - e_nuc).abs() + e_nuc);
        let sigma = [
            rounding(scale),
            2.0 * energy(at_r0[n + k]),
            energy(at_r0[n + k]),
            2.0 * energy(at_r0[2 * n + k]),
            energy(at_r0[2 * n + k]),
        ];
        let mut d: [[Vec<f64>; 3]; 5] = Default::default();
        for (r, rung) in RUNGS.iter().enumerate() {
            for &t in triples {
                d[0][r].push(self.third(rung * h.0, t)[k]);
                let (full, moved) = (self.third(rung * h.1, t), self.moved(rung * h.1, t));
                d[1][r].push(full[n + k] - moved[k]);
                d[2][r].push(moved[k]);
                d[3][r].push(full[2 * n + k] - moved[n + k]);
                d[4][r].push(moved[n + k]);
            }
        }
        let mut d = d.into_iter();
        std::array::from_fn(|a| Ladder {
            h: if a == 0 { h.0 } else { h.1 },
            d: d.next().expect("five"),
            sigma: sigma[a],
        })
    }

    /// Contraction `k`'s adjoint's evaluation error along `line` from R₀
    /// at spacing `delta`, Moré and Wild's estimate (SIAM J. Sci. Comput.
    /// 33, 1292 (2011)): for each order j = 1..=[`NOISE_POINTS`], the root
    /// mean square of f's j-th differences over R₀ + i `delta` `line`, i =
    /// 0..=[`NOISE_POINTS`], times ((j!)² / (2j)!)^½. Where f's smooth
    /// part has died away the orders agree, at the noise's σ.
    pub(crate) fn adjoint_noise(
        &mut self,
        k: usize,
        line: &[f64],
        delta: f64,
    ) -> [f64; NOISE_POINTS] {
        let mut table: Vec<f64> = (0..=NOISE_POINTS)
            .map(|i| {
                let r: Vec<f64> = line.iter().map(|x| (i as f64) * delta * x).collect();
                self.values(&r)[k]
            })
            .collect();
        std::array::from_fn(|j| {
            table = table.windows(2).map(|w| w[1] - w[0]).collect();
            let order = j + 1;
            // (j!)² / (2j)! = Π_{i=1..j} i / (j + i).
            let gamma: f64 = (1..=order).map(|i| i as f64 / (order + i) as f64).product();
            let mean = table.iter().map(|x| x * x).sum::<f64>() / table.len() as f64;
            (gamma * mean).sqrt()
        })
    }

    /// Contraction `k`'s adjoint's ladder along each of `triples` from
    /// `h`, its rounding `sigma` an evaluation.
    pub(crate) fn adjoint(
        &mut self,
        k: usize,
        triples: &[[&[f64]; 3]],
        h: f64,
        sigma: f64,
    ) -> Ladder {
        let mut d: [Vec<f64>; 3] = Default::default();
        for (rung, at) in RUNGS.iter().zip(&mut d) {
            for &t in triples {
                at.push(self.third(rung * h, t)[k]);
            }
        }
        Ladder { h, d, sigma }
    }

    /// Contraction `k`'s adjoint along `triple`, its step balancing
    /// truncation against rounding ([`Balanced`]): R(h) = (4 D(h) − D(2h))
    /// / 3 is off by c h⁴ and its bar's spread |R(h) − R(2h)| is 15 c h⁴,
    /// while its rounding is 1.375 σ / h³, so the bar is least at h⁷ =
    /// 1.375 σ / (20 c). c is read off the ladder at `largest`, the
    /// longest step the caller's reach allows: (D(4h) − D(2h)) − 4 (D(2h)
    /// − D(h)) = 180 c h⁴, the ratio's departure from 4. Where that is
    /// within ten times its own rounding, 4.64 σ / h³, c is not resolved
    /// and the step is `largest`; otherwise the least of the two.
    pub(crate) fn balanced(
        &mut self,
        k: usize,
        triple: [&[f64]; 3],
        sigma: f64,
        largest: f64,
    ) -> Balanced {
        let probe = self.adjoint(k, &[triple], largest, sigma);
        let [d1, d2, d4] = [0, 1, 2].map(|r| probe.d[r][0]);
        let departure = ((d4 - d2) - 4.0 * (d2 - d1)).abs();
        let rounding = (1.0 / 64.0 + 5.0 / 8.0 + 4.0) * sigma / largest.powi(3);
        let resolved = departure > 10.0 * rounding;
        let c = departure / (180.0 * largest.powi(4));
        let h = if resolved {
            (1.375 * sigma / (20.0 * c)).powf(1.0 / 7.0).min(largest)
        } else {
            largest
        };
        let ladder = if h == largest {
            Ladder {
                h,
                d: probe.d.clone(),
                sigma,
            }
        } else {
            self.adjoint(k, &[triple], h, sigma)
        };
        Balanced {
            probe,
            c,
            resolved,
            ladder,
        }
    }
}

/// [`Grid::adjoint_noise`]'s points past R₀, and its orders.
pub(crate) const NOISE_POINTS: usize = 8;

/// [`Grid::balanced`]'s step: the ladder at the longest step, the
/// truncation's c read off it and whether it is resolved, and the ladder
/// at the step chosen.
pub(crate) struct Balanced {
    pub probe: Ladder,
    pub c: f64,
    pub resolved: bool,
    pub ladder: Ladder,
}

/// The probe's job: the weights and the vectors whose RDMs it reads.
struct Job {
    weights: Vec<f64>,
    vectors: Vec<Vec<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    vector: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    got: Mutex<Vec<Rdms>>,
}

/// The RDMs' probe: γ and Γ of each of the job's vectors.
#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "qd_skeleton";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Job>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Job>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (a, dim) = (s.water.n_act, s.dim());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.water.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            sa,
            vector: dev(dim),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            scratch: dev(rdm::scratch_len(a, dim)),
            got: Mutex::new(Vec::new()),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let (a, dim) = (s.water.n_act, s.dim());
        let ProbeOutput {
            sa,
            vector,
            gamma,
            gamma2,
            scratch,
            got,
        } = out;
        let got = got.get_mut().expect("unpoisoned");
        sa.run(s, manager, held, lease, |held, p| {
            for x in &s.extra.vectors {
                upload(held, &mut *p.staging, x, vector)?;
                rdm::rdm12(
                    held.gpu(0),
                    p.sets,
                    CiLayout::Full,
                    &[1.0],
                    &part(vector, 0, dim),
                    &mut part_mut(gamma, 0, a * a),
                    &mut part_mut(gamma2, 0, a.pow(4)),
                    scratch,
                )?;
                got.push(Rdms {
                    gamma: download(held, p.staging, gamma, a * a)?,
                    gamma2: download(held, p.staging, gamma2, a.pow(4))?,
                });
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}
