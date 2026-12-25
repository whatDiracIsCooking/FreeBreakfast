//! The NEVPT2 cubic harness's k = 3 references (`docs/nevpt2_cubic.md`,
//! "The correlation energy's third derivative", "One root, assembled") at
//! [`point`]'s point, SC and PC: the third derivatives along the one
//! parametrization (C₀ carried by Löwdin, B in the symmetric-square-root
//! gauge, `Point::inputs_at` at zero parameters) of two functionals of the
//! integrals at fixed parameters, multipliers and densities.
//!
//! - **N's adjoint** ([`Functionals::adjoint`]): f = ⟨h̄, h_MO⟩ + ⟨Λ,
//!   B_MO⟩ at the Lagrangian's extra MO adjoint (h̄, Λ), whose third
//!   derivative is ⟨N_I, I^ABC⟩, `adjoint_xyz` at N's adjoint.
//! - **The relaxed density** ([`Functionals::relaxed`]): E_cas + Z·g_orb +
//!   z·g_ci at the point's root and the Lagrangian's (Z, z), V_nn
//!   included, as eq. exyz's ω V_nn^xyz is: the energy at the root's γ
//!   and Γ, plus at z's transition γ_T and Γ_T (Qz against c, both
//!   orders, no core term),
//!   plus Z·g_orb, the root's energy's derivative along C (1 + ε K(Z)),
//!   the five-point stencil at max |ε K(Z)| = 0.1, exact for an energy of
//!   degree four in C. Its third derivative is eq. exyz at the relaxed
//!   density, k = 3 plus the moved term.
//! - **The moved term** ([`Functionals::moved`]): the relaxed functional
//!   with the integrals at R and the orbitals carried from R′, C(R′) =
//!   C(R) M; ∂_x ∂_y over R and ∂_z over R′ is 2⟨F[I^(xy)], τ^z⟩, summed
//!   over the three splits as `df_cubic::k3` leaves it out.
//! - **The root share** ([`Functionals::root`]): the relaxed functional
//!   at z and Z zero, E_cas, and its moved term: k = 3 of a
//!   state-specific CASSCF, `DfCubic<Casscf>`'s without `[nevpt2]`.
//!
//! Not a difference of `adjoint_xy` or `exy` at displaced geometries:
//! there each is the Hessian of the functional whose connection starts at
//! the displaced point, which differs from f's by a rotation of the
//! orbitals that moves with the geometry (`adjoint_xyz_device.rs`'s doc).
//! The functionals are polynomials in the integrals, so SC's symmetry-empty
//! perturbers do not enter: every coordinate is differenced.
//!
//! [`Grid::third`] and [`Grid::moved`] take any three directions, so a
//! point's arrays come either as the whole tensor (the water's generator)
//! or along chosen triples alone ([`Grid::along`], the doublet's).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;
use std::sync::Mutex;

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::orbital_pairs::Pairs;

use super::super::kappa_of;
use super::super::pass::{download, upload};
use super::super::water::{self, Cas, EriS, Run, Shared};
use super::b::product;
use super::point::{Inputs, Point};

/// The stencil's offsets and weights, d/dε E = Σ_k w_k E(o_k ε) / (12 ε).
const STENCIL: [(f64, f64); 4] = [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)];
/// The stencil's reach: max |ε K(Z)|.
const REACH: f64 = 0.1;

/// An active space's γ (`n_act²`, `γ_tu` at `t + n_act u`) and Γ
/// (`n_act⁴`, `Γ_tuvw` at `t + n_act (u + n_act (v + n_act w))`, pairing
/// (tu|vw)), `make_rdm12`'s spin-summed convention.
#[derive(Clone)]
pub struct Rdms {
    pub gamma: Vec<f64>,
    pub gamma2: Vec<f64>,
}

/// One contraction's relaxed density: the root's RDMs, z's symmetrized
/// transition RDMs and K(Z) (`n_mo²`, column-major).
#[derive(Clone)]
pub struct Relaxed {
    pub root: Rdms,
    pub transition: Rdms,
    pub k: Vec<f64>,
}

/// The two functionals of each of the points' contractions, in the
/// points' order.
pub struct Functionals<'p> {
    pub points: Vec<&'p Point>,
    pub relaxed: Vec<Relaxed>,
}

/// `Mᵀ X M` restricted to the first `o` columns of M (`m × m`), X `m × m`.
pub(super) fn turned(x: &[f64], turn: Option<&[f64]>, m: usize, o: usize) -> Vec<f64> {
    let Some(t) = turn else {
        let mut out = vec![0.0; o * o];
        for j in 0..o {
            out[j * o..(j + 1) * o].copy_from_slice(&x[m * j..m * j + o]);
        }
        return out;
    };
    let mut half = vec![0.0; m * o];
    for j in 0..o {
        for k in 0..m {
            let tkj = t[k + m * j];
            if tkj == 0.0 {
                continue;
            }
            for i in 0..m {
                half[i + m * j] += x[i + m * k] * tkj;
            }
        }
    }
    let mut out = vec![0.0; o * o];
    for j in 0..o {
        for i in 0..o {
            out[i + o * j] = (0..m).map(|k| t[k + m * i] * half[k + m * j]).sum();
        }
    }
    out
}

/// B's occupied block over `M`'s first `o` columns, `[i][j][Q]`.
pub(super) fn turned_b(
    b: &[f64],
    turn: Option<&[f64]>,
    (q, m, o): (usize, usize, usize),
) -> Vec<f64> {
    let Some(t) = turn else {
        let mut out = vec![0.0; q * o * o];
        for j in 0..o {
            for i in 0..o {
                out[q * (i + o * j)..q * (i + o * j + 1)]
                    .copy_from_slice(&b[q * (i + m * j)..q * (i + m * j + 1)]);
            }
        }
        return out;
    };
    // half[Q, p, j] = Σ_r B[Q, p, r] t[r, j]
    let mut half = vec![0.0; q * m * o];
    for j in 0..o {
        for r in 0..m {
            let trj = t[r + m * j];
            if trj == 0.0 {
                continue;
            }
            for p in 0..m {
                let (to, from) = (q * (p + m * j), q * (p + m * r));
                for k in 0..q {
                    half[to + k] += b[from + k] * trj;
                }
            }
        }
    }
    let mut out = vec![0.0; q * o * o];
    for j in 0..o {
        for i in 0..o {
            let to = q * (i + o * j);
            for p in 0..m {
                let tpi = t[p + m * i];
                if tpi == 0.0 {
                    continue;
                }
                let from = q * (p + m * j);
                for k in 0..q {
                    out[to + k] += tpi * half[from + k];
                }
            }
        }
    }
    out
}

/// The electronic energy `ω E_core + Σ γ_tu F^I_tu + ½ Σ Γ_tuvw (tu|vw)`
/// over the occupied blocks `h` (`o²`) and `b` (`[i][j][Q]`), `nc` core
/// orbitals first.
pub(super) fn energy(
    h: &[f64],
    b: &[f64],
    rdms: &Rdms,
    omega: f64,
    (q, o, nc): (usize, usize, usize),
) -> f64 {
    let a = o - nc;
    let row = |i: usize, j: usize| &b[q * (i + o * j)..q * (i + o * j + 1)];
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let mut coulomb = vec![0.0; q];
    for i in 0..nc {
        for (c, v) in coulomb.iter_mut().zip(row(i, i)) {
            *c += v;
        }
    }
    let mut e_core = 0.0;
    for i in 0..nc {
        e_core += 2.0 * h[i + o * i];
        for j in 0..nc {
            e_core += 2.0 * dot(row(i, i), row(j, j)) - dot(row(i, j), row(i, j));
        }
    }
    let mut e = omega * e_core;
    for u in 0..a {
        for t in 0..a {
            let (tt, uu) = (nc + t, nc + u);
            let mut f = h[tt + o * uu] + 2.0 * dot(&coulomb, row(tt, uu));
            for i in 0..nc {
                f -= dot(row(i, tt), row(i, uu));
            }
            e += rdms.gamma[t + a * u] * f;
        }
    }
    for w in 0..a {
        for v in 0..a {
            for u in 0..a {
                for t in 0..a {
                    let g = rdms.gamma2[t + a * (u + a * (v + a * w))];
                    if g != 0.0 {
                        e += 0.5 * g * dot(row(nc + t, nc + u), row(nc + v, nc + w));
                    }
                }
            }
        }
    }
    e
}

/// `A⁻¹ B` of the square `m × m` A and B, by Gauss's elimination with
/// partial pivoting.
// Its back substitution runs by columns, not fb_core::dense::solve's dot form: kept.
pub fn solve(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let (mut a, mut x) = (a.to_vec(), b.to_vec());
    for col in 0..m {
        let pivot = (col..m)
            .max_by(|&i, &j| a[i + m * col].abs().total_cmp(&a[j + m * col].abs()))
            .expect("a row");
        for k in 0..m {
            a.swap(col + m * k, pivot + m * k);
            x.swap(col + m * k, pivot + m * k);
        }
        let d = a[col + m * col];
        for i in col + 1..m {
            let f = a[i + m * col] / d;
            if f == 0.0 {
                continue;
            }
            for k in 0..m {
                a[i + m * k] -= f * a[col + m * k];
                x[i + m * k] -= f * x[col + m * k];
            }
        }
    }
    for col in (0..m).rev() {
        let d = a[col + m * col];
        for k in 0..m {
            x[col + m * k] /= d;
        }
        for i in 0..col {
            let f = a[i + m * col];
            for k in 0..m {
                x[i + m * k] -= f * x[col + m * k];
            }
        }
    }
    x
}

impl<'p> Functionals<'p> {
    /// The functionals of `points` (one plan at R₀ each for its RDMs).
    ///
    /// # Panics
    /// If a plan fails.
    pub fn new(points: &[&'p Point]) -> Functionals<'p> {
        let relaxed = points.iter().map(|p| relaxed_of(p)).collect();
        Functionals {
            points: points.to_vec(),
            relaxed,
        }
    }

    /// f = ⟨h̄, h_MO⟩ + ⟨Λ, B_MO⟩ at `inputs`, point `k`'s adjoint.
    pub fn adjoint(&self, k: usize, inputs: &Inputs) -> f64 {
        let l = &self.points[k].multipliers;
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        dot(&l.h_bar, &inputs.h_mo) + dot(&l.lambda, &inputs.b_mo)
    }

    /// f's terms' magnitudes, ⟨|h̄|, |h_MO|⟩ + ⟨|Λ|, |B_MO|⟩, the scale of
    /// its rounding at `inputs`.
    pub fn adjoint_scale(&self, k: usize, inputs: &Inputs) -> f64 {
        let l = &self.points[k].multipliers;
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| (x * y).abs()).sum::<f64>();
        dot(&l.h_bar, &inputs.h_mo) + dot(&l.lambda, &inputs.b_mo)
    }

    /// The relaxed functional of point `k` at `inputs`' integrals over its
    /// orbitals turned by `turn` (`n_mo²`; none, the identity).
    pub fn relaxed(&self, k: usize, inputs: &Inputs, turn: Option<&[f64]>) -> f64 {
        let w = &self.points[k].water;
        let (m, nc, o) = (w.n_mo, w.n_core, w.n_core + w.n_act);
        let q = inputs.b_mo.len() / (m * m);
        let d = &self.relaxed[k];
        let at = |t: Option<&[f64]>, rdms: &Rdms, omega: f64| {
            let (h, b) = (
                turned(&inputs.h_mo, t, m, o),
                turned_b(&inputs.b_mo, t, (q, m, o)),
            );
            energy(&h, &b, rdms, omega, (q, o, nc))
        };
        let base: Vec<f64> = match turn {
            Some(t) => t.to_vec(),
            None => (0..m * m)
                .map(|e| f64::from(u8::from(e % m == e / m)))
                .collect(),
        };
        let largest = d.k.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        let eps = REACH / largest;
        let mut zg = 0.0;
        for (o_k, w_k) in STENCIL {
            let step: Vec<f64> = (0..m * m)
                .map(|e| f64::from(u8::from(e % m == e / m)) + o_k * eps * d.k[e])
                .collect();
            zg += w_k * at(Some(&product(&base, &step, m)), &d.root, 1.0);
        }
        self.root(k, inputs, turn) + at(turn, &d.transition, 0.0) + zg / (12.0 * eps)
    }

    /// The root's share of point `k`'s relaxed functional at `inputs`'
    /// integrals over its orbitals turned by `turn`, z and Z at zero.
    pub fn root(&self, k: usize, inputs: &Inputs, turn: Option<&[f64]>) -> f64 {
        let w = &self.points[k].water;
        let (m, nc, o) = (w.n_mo, w.n_core, w.n_core + w.n_act);
        let q = inputs.b_mo.len() / (m * m);
        let (h, b) = (
            turned(&inputs.h_mo, turn, m, o),
            turned_b(&inputs.b_mo, turn, (q, m, o)),
        );
        energy(&h, &b, &self.relaxed[k].root, 1.0, (q, o, nc)) + inputs.e_nuc
    }

    /// The moved terms' functionals of point `k`, the relaxed one's and
    /// its root share's: the integrals of `at_r` (at R) over the orbitals
    /// C(R′) = `c_prime` (`n_ao × n_mo`).
    pub fn moved(&self, k: usize, at_r: &Inputs, c_prime: &[f64]) -> [f64; 2] {
        let m = self.points[k].water.n_mo;
        assert_eq!(at_r.c.len(), m * m, "C is square");
        let turn = solve(&at_r.c, c_prime, m);
        [
            self.relaxed(k, at_r, Some(&turn)),
            self.root(k, at_r, Some(&turn)),
        ]
    }
}

/// The ladder's steps, in units of h.
pub const RUNGS: [f64; 3] = [1.0, 2.0, 4.0];

/// One geometry's functionals ([`Grid::values`]' order) and inputs.
struct At {
    values: Vec<f64>,
    inputs: Inputs,
}

/// The evaluations at displacements from R₀, each geometry once: the
/// inputs from the first point's `inputs_at` at zero parameters (the
/// points share C₀ and the root to their solves' tolerance), every
/// functional of every point at each.
pub struct Grid<'f, 'p> {
    f: &'f Functionals<'p>,
    cache: HashMap<Vec<u64>, At>,
    /// The geometries evaluated, `inputs_at`'s plans.
    pub evaluations: usize,
}

impl<'f, 'p> Grid<'f, 'p> {
    pub fn new(f: &'f Functionals<'p>) -> Grid<'f, 'p> {
        Grid {
            f,
            cache: HashMap::new(),
            evaluations: 0,
        }
    }

    /// Forgets the geometries held, keeping the count.
    pub fn clear(&mut self) {
        self.cache.clear();
    }

    /// The geometry R₀ + `r`.
    fn at(&mut self, r: &[f64]) -> &At {
        let key: Vec<u64> = r.iter().map(|x| (x + 0.0).to_bits()).collect();
        if !self.cache.contains_key(&key) {
            let p = self.f.points[0];
            let m = p.water.n_mo;
            let inputs = p.inputs_at(r, (&vec![0.0; m * m], &vec![0.0; p.root.len()]));
            let k = self.f.points.len();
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

    /// Every functional at R₀ + `r`: each point's f, then each point's
    /// relaxed functional, then its root share.
    pub fn values(&mut self, r: &[f64]) -> Vec<f64> {
        self.at(r).values.clone()
    }

    /// The inputs at R₀ + `r`.
    pub fn inputs(&mut self, r: &[f64]) -> &Inputs {
        &self.at(r).inputs
    }

    /// The mixed third central difference of every functional along
    /// `d`'s three directions at step `s`: the eight corners
    /// `s (a d₀ + b d₁ + c d₂)`, a, b, c = ±1, weighted `a b c / 8 s³`.
    pub fn third(&mut self, s: f64, d: [&[f64]; 3]) -> Vec<f64> {
        let mut sum = vec![0.0; 3 * self.f.points.len()];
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

    /// Each point's moved terms along `d` at step `s`, the relaxed
    /// functional's, then its root share's: over the three splits (d_i,
    /// d_j | d_k), the corners of the integrals at R₀ + s (a d_i + b d_j)
    /// and the orbitals carried from R₀ + s c d_k.
    pub fn moved(&mut self, s: f64, d: [&[f64]; 3]) -> Vec<f64> {
        let k = self.f.points.len();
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
}

/// The arrays, [`Grid::along`]'s order: N's adjoint, the relaxed
/// functional's k = 3 (its moved term taken out), the moved term, and the
/// same two of the root share.
pub const ARRAYS: [&str; 5] = ["adjoint", "relaxed", "relaxed_moved", "root", "root_moved"];

impl Grid<'_, '_> {
    /// The first point's [`ARRAYS`] along each of `triples`, one element a
    /// triple: the adjoint's ladder from `h.0`, the others' from `h.1`, σ
    /// one evaluation's rounding at R₀, 64 ε of ⟨|h̄|, |h_MO|⟩ + ⟨|Λ|,
    /// |B_MO|⟩ for the adjoint and of |F − V_nn| + V_nn for the others,
    /// twice it for `relaxed` and `root`, each a difference of two.
    pub fn along(&mut self, triples: &[[&[f64]; 3]], h: (f64, f64)) -> [Ladder; 5] {
        let (f, k) = (self.f, self.f.points.len());
        let zero = vec![0.0; triples[0][0].len()];
        let at_r0 = self.values(&zero);
        let inputs = self.inputs(&zero);
        let (scale, e_nuc) = (f.adjoint_scale(0, inputs), inputs.e_nuc);
        let rounding = |x: f64| 64.0 * f64::EPSILON * x;
        let energy = |x: f64| rounding((x - e_nuc).abs() + e_nuc);
        let sigma = [
            rounding(scale),
            2.0 * energy(at_r0[k]),
            energy(at_r0[k]),
            2.0 * energy(at_r0[2 * k]),
            energy(at_r0[2 * k]),
        ];
        let mut d: [[Vec<f64>; 3]; 5] = Default::default();
        for (r, rung) in RUNGS.iter().enumerate() {
            for &t in triples {
                d[0][r].push(self.third(rung * h.0, t)[0]);
                let (full, moved) = (self.third(rung * h.1, t), self.moved(rung * h.1, t));
                d[1][r].push(full[k] - moved[0]);
                d[2][r].push(moved[0]);
                d[3][r].push(full[2 * k] - moved[k]);
                d[4][r].push(moved[k]);
            }
        }
        let mut d = d.into_iter();
        std::array::from_fn(|a| Ladder {
            h: if a == 0 { h.0 } else { h.1 },
            d: d.next().expect("five"),
            sigma: sigma[a],
        })
    }
}

/// The eight signs (a, b, c).
pub(super) fn corners() -> impl Iterator<Item = (f64, f64, f64)> {
    (0..8).map(|n| {
        let sign = |bit: usize| if n >> bit & 1 == 1 { -1.0 } else { 1.0 };
        (sign(0), sign(1), sign(2))
    })
}

/// A third difference's ladder over [`RUNGS`] at h, each element's D(h),
/// D(2h) and D(4h), and one evaluation's rounding σ.
pub struct Ladder {
    pub h: f64,
    pub d: [Vec<f64>; 3],
    pub sigma: f64,
}

/// The ratio check's tolerance about 4, and the spread past which an
/// element is resolved, in units of its rounding.
pub const RATIO: (f64, f64) = (4.0, 0.8);
pub const RESOLVED: f64 = 10.0;

/// What [`Ladder::ratios`] found.
#[derive(Debug)]
pub struct Ratios {
    pub resolved: usize,
    pub worst: f64,
}

impl Ladder {
    /// R(h) = (4 D(h) − D(2h)) / 3 and its error bar, |R(h) − R(2h)| plus
    /// R(h)'s rounding, `(4 + 1/8) / 3 σ / h³` (a corner's weight is
    /// 1 / 8 s³, eight of them), each element.
    pub fn richardson(&self) -> (Vec<f64>, Vec<f64>) {
        let [d1, d2, d4] = &self.d;
        let rounding = 1.375 * self.sigma / self.h.powi(3);
        (0..d1.len())
            .map(|e| {
                let r1 = (4.0 * d1[e] - d2[e]) / 3.0;
                let r2 = (4.0 * d2[e] - d4[e]) / 3.0;
                (r1, (r1 - r2).abs() + rounding)
            })
            .unzip()
    }

    /// The ratio (D(2h) − D(4h)) / (D(h) − D(2h)) over the elements whose
    /// spread is past [`RESOLVED`] times its rounding `(1 + 1/8) σ / h³`.
    ///
    /// # Errors
    /// The first such ratio off 4 by more than [`RATIO`]'s tolerance, or
    /// no element resolved.
    pub fn ratios(&self) -> std::result::Result<Ratios, String> {
        let [d1, d2, d4] = &self.d;
        let noise = 1.125 * self.sigma / self.h.powi(3);
        let mut out = Ratios {
            resolved: 0,
            worst: RATIO.0,
        };
        for e in 0..d1.len() {
            let (s1, s2) = (d1[e] - d2[e], d2[e] - d4[e]);
            if s1.abs() <= RESOLVED * noise {
                continue;
            }
            out.resolved += 1;
            let ratio = s2 / s1;
            if (ratio - RATIO.0).abs() > (out.worst - RATIO.0).abs() {
                out.worst = ratio;
            }
            if (ratio - RATIO.0).abs() > RATIO.1 {
                return Err(format!(
                    "element {e}: the ladder's ratio is {ratio} (spreads {s1:e}, {s2:e}, \
                     rounding {noise:e})"
                ));
            }
        }
        match out.resolved {
            0 => Err("no element's spread is past ten times its rounding".to_owned()),
            _ => Ok(out),
        }
    }
}

/// Point `p`'s relaxed density: one plan at R₀ for the RDMs.
fn relaxed_of(p: &Point) -> Relaxed {
    let w = &p.water;
    let m = w.n_mo;
    let along: f64 = p
        .root
        .iter()
        .zip(&p.multipliers.z_c)
        .map(|(a, b)| a * b)
        .sum();
    let qz: Vec<f64> = (p.multipliers.z_c.iter().zip(&p.root))
        .map(|(z, c)| z - along * c)
        .collect();
    let water = p.water_at(&vec![0.0; p.coordinates()], w.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, [p.root.clone(), qz]);
    let [root, transition] =
        (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the point's pairs");
    Relaxed {
        root,
        transition,
        k: kappa_of(&pairs, m, &p.multipliers.z_o),
    }
}

/// γ and Γ read back.
fn read(
    held: &mut Held<'_>,
    staging: &mut Option<fb_core_gpu::budget::PinnedBuf<f64>>,
    (gamma, gamma2): (&DeviceBuf<f64>, &DeviceBuf<f64>),
    a: usize,
) -> Result<Rdms> {
    Ok(Rdms {
        gamma: download(held, staging, gamma, a * a)?,
        gamma2: download(held, staging, gamma2, a.pow(4))?,
    })
}

/// The probe's extra: the root and Qz.
type Vectors = [Vec<f64>; 2];

struct ProbeOutput {
    cas: Cas,
    vectors: [DeviceBuf<f64>; 2],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    got: Mutex<Option<[Rdms; 2]>>,
}

/// The RDMs' probe.
#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Vectors>> for Probe {
    const NAME: &'static str = "skeleton";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Vectors>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Vectors>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Vectors>,
        _: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Vectors>, Self>,
    ) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Vectors>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (a, dim) = (s.water.n_act, s.dim());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            cas,
            vectors: [dev(dim), dev(dim)],
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            scratch: dev(rdm::scratch_len(a, dim)),
            got: Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Vectors>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let (a, dim) = (s.water.n_act, s.dim());
        let ProbeOutput {
            cas,
            vectors,
            gamma,
            gamma2,
            scratch,
            got,
        } = out;
        let rdms = cas.run(s, manager, held, lease, |held, p| {
            for (host, device) in s.extra.iter().zip(vectors.iter_mut()) {
                upload(held, &mut *p.staging, host, device)?;
            }
            let [c, qz] = &*vectors;
            rdm::rdm12(
                held.gpu(0),
                p.sets,
                CiLayout::Full,
                &[1.0],
                &part(c, 0, dim),
                &mut part_mut(gamma, 0, a * a),
                &mut part_mut(gamma2, 0, a.pow(4)),
                scratch,
            )?;
            let root = read(held, p.staging, (gamma, gamma2), a)?;
            let mut transition = Rdms {
                gamma: vec![0.0; a * a],
                gamma2: vec![0.0; a.pow(4)],
            };
            for (bra, ket) in [(qz, c), (c, qz)] {
                rdm::trans_rdm12(
                    held.gpu(0),
                    p.sets,
                    CiLayout::Full,
                    &part(bra, 0, dim),
                    &part(ket, 0, dim),
                    &mut part_mut(gamma, 0, a * a),
                    &mut part_mut(gamma2, 0, a.pow(4)),
                    scratch,
                )?;
                let one = read(held, p.staging, (gamma, gamma2), a)?;
                for (t, x) in transition.gamma.iter_mut().zip(&one.gamma) {
                    *t += x;
                }
                for (t, x) in transition.gamma2.iter_mut().zip(&one.gamma2) {
                    *t += x;
                }
            }
            Ok([root, transition])
        })?;
        *got.get_mut().expect("unpoisoned") = Some(rdms);
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Vectors>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Vectors>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}
