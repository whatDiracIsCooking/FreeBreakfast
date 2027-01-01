//! `fb_mrpt::caspt2::nac` on GPU 0 (tier 4; `docs/caspt2_gradient.md`,
//! "The coupling"): D^PT2 of the three XMS states of the skew water's
//! CAS(4,4), against the determinant oracle's ⟨Ψ¹_M̃|E_xy|Ñ⟩
//! (`mrpt/gpu/tests/data/README.md`, `caspt2_nac/pt2_transition_density/`),
//! each state solved here from the oracle's `(h, B, c)` and U, whose
//! columns fix the states' signs.
//!
//! - **Each ordered pair** (`each_ordered_pair_is_the_oracles`): T one-hot,
//!   `T_MN = 1` and `T_NM = −1`, with every state's amplitudes but M's
//!   zero, so D is ⟨Ψ¹_M̃|E_xy|Ñ⟩ alone. Within 1e-8: the solve stops at a
//!   residual of 1e-10, and the least denominator is 0.17 hartree, so the
//!   amplitudes are within 1e-9 and D, whose E_xy|Ñ⟩ has a norm of 2 at
//!   most, within 2e-9.
//! - **An antisymmetric T over every pair**
//!   (`an_antisymmetric_t_is_the_oracles_sum`): at the same bar times the
//!   n (n − 1) weights of 1 at most. At T = 0 D is zero; a T that is not
//!   antisymmetric, or not n × n, is `InvalidConfig`. With the lowest core
//!   orbital frozen, its tuples struck from the same amplitudes, D is the
//!   same but at that orbital, where it is exactly zero.
//!
//! - **XDW's states each in a frame**
//!   (`a_framed_bras_density_is_turned_back`): from the oracle's inputs in
//!   core and virtual orbitals turned by a seeded W, at the average's equal
//!   weights. At ζ = 0 each state's Fock is the average's, so D is the
//!   oracle's sum turned by W, at the sum's bar; that fixes the way R_M
//!   turns. At ζ = 50, where each D_I is its own, D is Σ_M R_M D^M R_Mᵀ of
//!   each bra's alone, D^M taken with no frame and turned here, within
//!   1e-13: that fixes whose R_M turns it.
//!
//! Outside (t, i), (a, t) and (a, i) every element is exactly zero.
//!
//! Measured (CUDA, a GH200): each ordered pair within 3.8e-12, of elements up
//! to 6.8e-2; the sum over every pair within 5.6e-13.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{ErrorKind, Result};
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{Budget, Kind, Layout as Scratch};
use fb_core_gpu::device::{GpuResources, part};
use fb_mrpt::caspt2::adjoint::{Dynamic, Ends, Frames, xdw_energy};
use fb_mrpt::caspt2::nac::{RotatedStates, pt2_transition_density, pt2_transition_density_scratch};
use fb_mrpt::caspt2::{Options, Shift, Solution, Space};
use fb_mrpt::class::Class;

use crate::caspt2_adjoint_device::at_raw;
use crate::caspt2_fixture::{
    Case, DENSITY, OnCard, Raw, core_and_virtual_turn, device, dm1_of, ledger, numbers, read,
    solved, strings,
};
use crate::common::data_dir;
use crate::nevpt2_reference::npy;

/// D against the oracle's, an element.
const BAR: f64 = 1e-8;
/// The residual each state's solve stops at.
const RESIDUAL: f64 = 1e-10;
/// The same arithmetic over fewer tuples, an element of D, which is under 1.
const SAME: f64 = 1e-14;
/// The same amplitudes' sum turned on the host, an element: some 1e2 terms
/// under 1 each.
const TURNED: f64 = 1e-13;
const CASE: &str = "h2o_skew_631g_cas44_sa3";

/// The rotated states on the card, their solves and the oracle's density.
struct States<'a> {
    budget: &'a Budget<'a>,
    gpu: &'a GpuResources,
    alpha: &'a DeviceStringSet<'a>,
    beta: &'a DeviceStringSet<'a>,
    space: Space,
    ci: Vec<f64>,
    solutions: Vec<Solution>,
    /// `[M, N, x, y]` in Fortran order.
    oracle: Vec<f64>,
}

impl States<'_> {
    fn n(&self) -> usize {
        self.solutions.len()
    }

    /// D at `t` over `solutions` in `space`, column-major.
    fn density(&self, space: &Space, solutions: &[Solution], t: &[f64]) -> Result<Vec<f64>> {
        let (budget, stream) = (self.budget, self.gpu.stream());
        let n_det = self.ci.len() / self.n();
        let (len, pinned) = pt2_transition_density_scratch(space, n_det, Parity::None).unwrap();
        let rotated = device(budget, stream, &self.ci);
        // Not zero on entry: D is written, not added onto.
        let mut out = device(budget, stream, &vec![1.0; space.n_mo().pow(2)]);
        let mut host = Some(budget.pinned::<f64>(0, pinned));
        pt2_transition_density(
            self.gpu,
            &RotatedStates {
                space,
                alpha: self.alpha,
                beta: self.beta,
                parity: Parity::None,
                rotated: part(&rotated, 0, self.ci.len()),
                solutions,
                frames: None,
            },
            t,
            &mut out,
            &mut host,
            &mut budget.device::<f64>(0, len),
        )?;
        assert!(host.is_some(), "the host end is home");
        Ok(read(budget, stream, &out))
    }

    /// The oracle's Σ_MN `t`_MN D^(MN), `t` column-major.
    fn expected(&self, t: &[f64]) -> Vec<f64> {
        let nn = t.len();
        (self.oracle.chunks(nn))
            .map(|d| d.iter().zip(t).map(|(d, t)| d * t).sum())
            .collect()
    }

    /// Whether (x, y) is in one of D's blocks.
    fn in_blocks(&self, x: usize, y: usize) -> bool {
        let core = self.space.n_core();
        let virt = core + self.space.counts.act;
        (x >= core && y < core) || (x >= virt && y < virt)
    }

    /// Every element of `d` outside the blocks is zero.
    fn zero_outside(&self, d: &[f64]) {
        let m = self.space.n_mo();
        for (k, d) in d.iter().enumerate() {
            let (x, y) = (k % m, k / m);
            assert!(self.in_blocks(x, y) || *d == 0.0, "D[{x}, {y}] = {d:e}");
        }
    }
}

/// The average's Fock over the oracle's orbitals, `n_mo²`: f_pq = h_pq +
/// Σ_rs D_rs [(pq|rs) − ½ (ps|rq)], D the core's 2 and the active `gamma`.
/// `h` and `b`, `(Q, p, q)` in Fortran order, are symmetric in the pair.
fn fock(h: &[f64], b: &[f64], gamma: &[f64], n_core: usize) -> Vec<f64> {
    let m = h.len().isqrt();
    let a = gamma.len().isqrt();
    let q = b.len() / (m * m);
    let of = |r: usize, s: usize| -> f64 {
        let active = |p: usize| (n_core..n_core + a).contains(&p);
        if r == s && r < n_core {
            2.0
        } else if active(r) && active(s) {
            gamma[(r - n_core) * a + s - n_core]
        } else {
            0.0
        }
    };
    let row = |p: usize, r: usize| &b[q * (p * m + r)..q * (p * m + r + 1)];
    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(x, y)| x * y).sum() };
    let mut f = h.to_vec();
    for (r, s) in (0..m * m).map(|k| (k / m, k % m)) {
        let d = of(r, s);
        if d != 0.0 {
            for (k, f) in f.iter_mut().enumerate() {
                let (p, t) = (k / m, k % m);
                *f += d * (dot(row(p, t), row(r, s)) - 0.5 * dot(row(p, s), row(r, t)));
            }
        }
    }
    f
}

/// The case's record.
fn record() -> serde_json::Value {
    let path = data_dir().join(format!("{DENSITY}pt2_transition_density.json"));
    let text = std::fs::read_to_string(path).expect("the manifest");
    let mut manifest: serde_json::Value = serde_json::from_str(&text).expect("the manifest");
    manifest["cases"][CASE].take()
}

/// Runs `check` over the case's states.
fn over_the_states(check: impl FnOnce(&States<'_>)) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let ledger = ledger();
    let budget = ledger.budget("t");
    let c = &record();
    let dir = format!("{DENSITY}{CASE}");
    let size = |key: &str| c[key].as_u64().expect(key) as usize;
    let (n, act, core) = (size("nroots"), size("nact"), size("ncore"));
    let weights = numbers(&c["weights"]);
    let u: Vec<f64> = (0..n).flat_map(|j| numbers(&c["rotation"][j])).collect();
    // ci's npy is (r, I_α, I_β) in Fortran order.
    let roots = npy(&dir, "ci");
    let rows = roots.len() / n;
    let electrons = [0, 1].map(|s| c["nelecas"][s].as_u64().expect("a count") as usize);
    let mut gamma = vec![0.0; act * act];
    for (r, w) in weights.iter().enumerate() {
        let ci: Vec<f64> = (0..rows).map(|k| roots[r + n * k]).collect();
        let dm1 = dm1_of(act, (electrons[0], electrons[1]), &ci);
        gamma.iter_mut().zip(&dm1).for_each(|(g, d)| *g += w * d);
    }
    let fock = fock(&npy(&dir, "h1"), &npy(&dir, "b"), &gamma, core);
    let cases: Vec<Case> = (0..n)
        .map(|i| {
            let ci = (0..rows)
                .map(|k| (0..n).map(|j| roots[j + n * k] * u[j * n + i]).sum())
                .collect();
            Case::density(CASE, c, ci, fock.clone())
        })
        .collect();
    let solutions: Vec<Solution> = (cases.iter())
        .map(|case| {
            let card = OnCard::new(&budget, &gpu, case);
            solved(
                &budget,
                &gpu,
                &card.inputs(case),
                (Shift::None, 0.0),
                RESIDUAL,
            )
        })
        .collect();
    let e2: Vec<f64> = solutions.iter().map(|s| s.e2).collect();
    let miss = max_abs_diff(&e2, &numbers(&c["e2"]));
    println!("E2 off the oracle's by {miss:.1e}");
    assert!(miss <= BAR, "E2 {e2:?} off the oracle's by {miss:e}");

    let sets = electrons.map(|k| StringSet::new(act, k).unwrap());
    let mut tables = Scratch::new();
    let spans = [0, 1].map(|k| tables.span(DeviceStringSet::staging_len(&sets[k])));
    let held = crate::caspt2_fixture::ledger();
    held.budget("tables")
        .scratch(0, Kind::Device, tables.bytes());
    held.finish(&["tables"], &[vec![]]).unwrap();
    let lease = held.lease("tables");
    let [alpha, beta] = spans.map(|span| lease.device(0, span));
    let alpha = strings(&budget, gpu.stream(), alpha, &sets[0]);
    let beta = strings(&budget, gpu.stream(), beta, &sets[1]);
    check(&States {
        budget: &budget,
        gpu: &gpu,
        alpha: &alpha,
        beta: &beta,
        space: cases[0].space,
        ci: cases.iter().flat_map(|case| case.ci.clone()).collect(),
        solutions,
        oracle: npy(&dir, "pt2_density"),
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_ordered_pair_is_the_oracles() {
    over_the_states(|states| {
        let n = states.n();
        let mut worst = 0.0_f64;
        for (bra, ket) in (0..n * n).map(|k| (k / n, k % n)).filter(|(m, k)| m != k) {
            let mut alone = states.solutions.clone();
            for (k, solution) in alone.iter_mut().enumerate() {
                if k != bra {
                    solution.amplitudes.fill(0.0);
                }
            }
            let mut t = vec![0.0; n * n];
            (t[bra + n * ket], t[ket + n * bra]) = (1.0, -1.0);
            let got = states.density(&states.space, &alone, &t).unwrap();
            states.zero_outside(&got);
            t[ket + n * bra] = 0.0;
            let want = states.expected(&t);
            let miss = max_abs_diff(&got, &want);
            let largest = want.iter().fold(0.0_f64, |b, x| b.max(x.abs()));
            println!("<Psi1_{bra}|E|{ket}>: off by {miss:.1e}, of {largest:.1e}");
            assert!(miss <= BAR, "bra {bra}, ket {ket}: off by {miss:e}");
            worst = worst.max(miss);
        }
        println!("every ordered pair within {worst:.1e}");
    });
}

/// `solution` with the lowest core orbital's tuples struck from Si and Sir,
/// each class's coordinates where they stood in what is left.
fn frozen(solution: &Solution, core: usize) -> Solution {
    let mut out = solution.clone();
    out.amplitudes.clear();
    for class in &mut out.classes {
        let of = &solution.amplitudes[class.at..class.at + class.len];
        let tuples = match class.class {
            Class::Si => core,
            Class::Sir => core * (class.len / (core * modes(class.class, &class.u))),
            _ => 1,
        };
        let m = class.len / tuples;
        class.at = out.amplitudes.len();
        // i is the tuple's last index.
        let kept = of.chunks(m).enumerate();
        let kept = kept.filter(|(t, _)| tuples == 1 || t % core != 0);
        out.amplitudes.extend(kept.flat_map(|(_, y)| y));
        class.len = out.amplitudes.len() - class.at;
    }
    out
}

/// The modes `class`'s U keeps, over CAS(4,4).
fn modes(class: Class, u: &[f64]) -> usize {
    let d = if class == Class::Sir { 32 } else { 64 };
    u.len() / d
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_antisymmetric_t_is_the_oracles_sum() {
    over_the_states(|states| {
        let n = states.n();
        let t = antisymmetric(n);
        let got = states
            .density(&states.space, &states.solutions, &t)
            .unwrap();
        states.zero_outside(&got);
        let miss = max_abs_diff(&got, &states.expected(&t));
        println!("an antisymmetric T: off by {miss:.1e}");
        assert!(miss <= BAR * (n * (n - 1)) as f64, "off by {miss:e}");

        let zero = states.density(&states.space, &states.solutions, &vec![0.0; n * n]);
        assert!(zero.unwrap().iter().all(|d| *d == 0.0), "D at T = 0");

        for (what, t) in [("symmetric", vec![1.0; n * n]), ("short", vec![0.0; n])] {
            let refused = states.density(&states.space, &states.solutions, &t);
            let e = refused.expect_err(what);
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{what}: {e}");
        }

        let mut space = states.space;
        (space.frozen, space.counts.core) = (1, space.counts.core - 1);
        let core = states.space.n_core();
        let solutions: Vec<Solution> = (states.solutions.iter()).map(|s| frozen(s, core)).collect();
        let less = states.density(&space, &solutions, &t).unwrap();
        let m = space.n_mo();
        assert!(less[..m].iter().all(|d| *d == 0.0), "y the frozen orbital");
        let miss = max_abs_diff(&less[m..], &got[m..]);
        println!("frozen: off the rest by {miss:.1e}");
        assert!(miss <= SAME, "frozen: off the rest by {miss:e}");
    });
}

/// A seeded antisymmetric T, `n²`.
fn antisymmetric(n: usize) -> Vec<f64> {
    let x = Seeded::splitmix64(7254).uniform(n * n);
    (0..n * n)
        .map(|k| 0.5 * (x[k] - x[(k % n) * n + k / n]))
        .collect()
}

/// L x R of `m × m` column-major matrices, R transposed.
fn sandwich(l: &[f64], x: &[f64], r: &[f64], m: usize) -> Vec<f64> {
    let half: Vec<f64> = (0..m * m)
        .map(|at| {
            (0..m)
                .map(|k| l[at % m + m * k] * x[k + m * (at / m)])
                .sum()
        })
        .collect();
    (0..m * m)
        .map(|at| {
            (0..m)
                .map(|k| half[at % m + m * k] * r[at / m + m * k])
                .sum()
        })
        .collect()
}

/// XDW at `zeta` of the turned `raw`'s average: D at `t`, and the sum over
/// the bras of each one's alone, turned by its frame here.
fn framed(gpu: &GpuResources, raw: &Raw, t: &[f64], zeta: f64) -> [Vec<f64>; 2] {
    let ledger = ledger();
    let budget = &ledger.budget("t");
    at_raw(budget, gpu, raw, Shift::None, |f, point| {
        let (n, m, stream) = (raw.energies.len(), raw.space.n_mo(), gpu.stream());
        let (n_det, mm) = (raw.ci.len() / n, m * m);
        let (len, pinned) = (f.xdw_scratch(n, n_det, n_det, |k| gpu.syevd_lwork(k))).unwrap();
        let (own, own_pinned) =
            pt2_transition_density_scratch(&raw.space, n_det, Parity::None).unwrap();
        let mut arrays = budget.device::<f64>(0, f.xdw_arrays_len(n, n_det));
        let mut scratch = budget.device::<f64>(0, len.max(own));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(own_pinned)));
        let form = Dynamic {
            weights: &vec![1.0 / n as f64; n],
            zeta,
            frames: Frames::Canonical,
        };
        let options = Options {
            tolerance: RESIDUAL,
            ..Options::default()
        };
        let ends = Ends {
            host: &mut host,
            host_info: &mut Some(budget.pinned::<i32>(0, 2)),
            scratch: &mut scratch,
            info: &mut budget.device::<i32>(0, 2),
        };
        let (_, energy) = xdw_energy(gpu, f, point, form, &options, &mut arrays, ends).unwrap();
        let states = RotatedStates {
            space: &raw.space,
            alpha: point.alpha,
            beta: point.beta,
            parity: Parity::None,
            rotated: part(&arrays, f.arrays_len(), n * n_det),
            solutions: &energy.states,
            frames: Some(part(&arrays, f.xms_arrays_len(n, n_det), n * mm)),
        };
        let mut density = |of: &RotatedStates<'_>| -> Vec<f64> {
            let mut out = device(budget, stream, &vec![1.0; mm]);
            pt2_transition_density(gpu, of, t, &mut out, &mut host, &mut scratch).unwrap();
            read(budget, stream, &out)
        };
        let whole = density(&states);
        let frames = read(budget, stream, states.frames.as_ref().unwrap());
        let mut sum = vec![0.0; mm];
        for (bra, r) in frames.chunks(mm).enumerate() {
            let mut alone = energy.states.clone();
            for (k, solution) in alone.iter_mut().enumerate() {
                if k != bra {
                    solution.amplitudes.fill(0.0);
                }
            }
            let d = density(&RotatedStates {
                solutions: &alone,
                frames: None,
                ..states
            });
            let d = sandwich(r, &d, r, m);
            sum.iter_mut().zip(&d).for_each(|(s, d)| *s += d);
        }
        [whole, sum]
    })
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_framed_bras_density_is_turned_back() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let c = &record();
    let dir = format!("{DENSITY}{CASE}");
    let raw = Raw::averaged(c, &dir);
    let (n, m) = (raw.energies.len(), raw.space.n_mo());
    let w = core_and_virtual_turn(&raw.space, 7817);
    let raw = raw.turned(&w);
    let t = antisymmetric(n);
    // `w` is row-major, so Wᵀ column-major: D turned is Wᵀ D W.
    let oracle: Vec<f64> = (npy(&dir, "pt2_density").chunks(n * n))
        .map(|d| d.iter().zip(&t).map(|(d, t)| d * t).sum())
        .collect();
    let want = sandwich(&w, &oracle, &w, m);

    let [got, sum] = framed(&gpu, &raw, &t, 0.0);
    let (miss, unturned) = (max_abs_diff(&got, &want), max_abs_diff(&oracle, &want));
    println!("at ζ = 0: off the oracle's by {miss:.1e}, W moves it by {unturned:.1e}");
    assert!(miss <= BAR * (n * (n - 1)) as f64, "off by {miss:e}");
    assert!(max_abs_diff(&got, &sum) <= TURNED, "ζ = 0's sum");

    let [own, sum] = framed(&gpu, &raw, &t, 50.0);
    let (miss, apart) = (max_abs_diff(&own, &sum), max_abs_diff(&own, &got));
    println!("at ζ = 50: off its bras' sum by {miss:.1e}, off ζ = 0's by {apart:.1e}");
    assert!(miss <= TURNED, "off its bras' sum by {miss:e}");
    assert!(apart > 1e-5, "ζ = 50 is ζ = 0");
}
