//! g1's tangent in t at fixed integrals and λ,
//! [`DensityPhase::run_lambda_t_share`], on a card (tier 4,
//! `docs/ccsd_hessian.md`, "The first-order quantities"), at seeded t1,
//! t2, λ1, λ2, symmetric B and h with a frozen orbital, and a seeded
//! direction `(t1ˣ, t2ˣ)`; nothing relies on stationarity.
//!
//! **Richardson's central difference, 1e-11 relative.** At fixed B, h and
//! λ, `L = E + λ1·Ω1 + λ2·Ω2` is a polynomial of degree four in t, so g1 =
//! ∂L/∂t1 is one of degree three along any direction, and the central
//! difference `D(s) = [g1(t + s tˣ) − g1(t − s tˣ)] / 2s` is the tangent
//! plus `c s²` alone: `(4 D(½) − D(1)) / 3` is the tangent exactly. g1 at
//! each point is [`DensityPhase::run_lambda_share`] at the ladder's part
//! there, `2 Σ_bd M_abcd B̃_Q,bd` formed on the host from that point's t2
//! and dressed rows, and the tangent's ladder rows are that product's
//! exact derivative. What is left is rounding: each element a sum of at
//! most `n_aux n_mo²` (810) products, ε each, the stencil's weights
//! summing to under two; 1e-11 is the bar of g1's tangent in its
//! integrals (`tests/hessian_lambda_device.rs`). **The t2 direction
//! alone, 1e-11**: g1 is at most quadratic in t2, so the plain central
//! difference at `s = 1` is exact.
//!
//! **Placements, 1e-12 relative**: two logical GPUs of one card and a
//! batch of one aux row, alone and over two, against the widest one-GPU
//! run: the same sums in other gemm shapes. Every scratch and result
//! starts as NaN bytes.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use common::whole;
use fb_cc::ccsd::density::{DensityPhase, Sources, TangentInT};
use fb_cc::ccsd::{Pinned, Share};
use fb_core::dense::matmul;
use fb_core::primitives::max_abs;
use fb_core::testing::Seeded;
use fb_core::testing::fd::extrapolated;
use fb_core_gpu::budget::{Budget, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_core_gpu::testing::{ledger, upload};

/// `n_aux`, `n_frz`, `n_act`, `n_vir`: a frozen orbital, so every dressed
/// block has a frozen row.
const DIMS: (usize, usize, usize, usize) = (10, 1, 3, 5);

/// The bar against the exact difference, relative.
const BAR: f64 = 1e-11;

/// The bar of a placement against the widest run, relative.
const PLACED: f64 = 1e-12;

/// `n` seeded numbers in [-1, 1) at `scale`.
fn seeded(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    Seeded::splitmix64(seed)
        .uniform(n)
        .into_iter()
        .map(|x| scale * x)
        .collect()
}

/// `n_occ` and `n_mo`.
fn orbitals() -> (usize, usize) {
    let (_, f, o, v) = DIMS;
    (f + o, f + o + v)
}

/// `t[i, j, a, b]` at `b + v (a + v (j + o i))`.
fn at(i: usize, j: usize, a: usize, b: usize) -> usize {
    let (_, _, o, v) = DIMS;
    b + v * (a + v * (j + o * i))
}

/// A seeded amplitude-shaped tensor with `t_ij^ab = t_ji^ba`, of
/// magnitude a quarter.
fn pairs(seed: u64) -> Vec<f64> {
    let (_, _, o, v) = DIMS;
    let s = seeded(o * o * v * v, seed, 1.0);
    let mut t = vec![0.0; s.len()];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    t[at(i, j, a, b)] = 0.125 * (s[at(i, j, a, b)] + s[at(j, i, b, a)]);
                }
            }
        }
    }
    t
}

/// `n` seeded symmetric `n_mo × n_mo` matrices.
fn symmetric_rows(n: usize, seed: u64) -> Vec<f64> {
    let (_, m) = orbitals();
    let mut rng = Seeded::splitmix64(seed);
    (0..n).flat_map(|_| rng.symmetric(m)).collect()
}

/// `a b`, both `n_mo × n_mo` row-major: column-major `bᵀ aᵀ`.
fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let (_, m) = orbitals();
    matmul(b, a, m, m, m)
}

/// `a + s b`.
fn axpy(a: &[f64], s: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + s * y).collect()
}

/// The `n_mo × n_mo` matrix t, `t_ai = t_i^a`, of singles `t1`, `[i, a]`.
fn singles(t1: &[f64]) -> Vec<f64> {
    let (_, f, o, v) = DIMS;
    let (no, m) = orbitals();
    let mut t = vec![0.0; m * m];
    for i in 0..o {
        for a in 0..v {
            t[(no + a) * m + f + i] = t1[a + v * i];
        }
    }
    t
}

/// Each `n_mo²` row of `rows` dressed at `t1`, `x X y`, and its
/// derivative along `t1_x`, `−tˣ X y + x X tˣ`.
fn dressed(t1: &[f64], t1_x: &[f64], rows: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (_, m) = orbitals();
    let (t, tx) = (singles(t1), singles(t1_x));
    let eye: Vec<f64> = (0..m * m)
        .map(|k| if k % (m + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let (x, y) = (axpy(&eye, -1.0, &t), axpy(&eye, 1.0, &t));
    let (mut at, mut along) = (Vec::new(), Vec::new());
    for row in rows.chunks_exact(m * m) {
        at.extend(mul(&mul(&x, row), &y));
        let (left, right) = (mul(&mul(&tx, row), &y), mul(&mul(&x, row), &tx));
        along.extend(axpy(&right, -1.0, &left));
    }
    (at, along)
}

/// Symmetric rows packed as the MO store's three blocks.
fn store(rows: &[f64]) -> [Vec<f64>; 3] {
    let (_, _, _, v) = DIMS;
    let (no, m) = orbitals();
    let (mut oo, mut vo, mut vv) = (Vec::new(), Vec::new(), Vec::new());
    for row in rows.chunks_exact(m * m) {
        for i in 0..no {
            for j in 0..=i {
                oo.push(row[i * m + j]);
            }
        }
        for i in 0..no {
            for a in 0..v {
                vo.push(row[(no + a) * m + i]);
            }
        }
        for a in 0..v {
            for c in 0..=a {
                vv.push(row[(no + a) * m + no + c]);
            }
        }
    }
    [oo, vo, vv]
}

/// The ladder's part of Γ̃3 at `t2`, `λ2` and dressed rows `rows`,
/// `n_vir × n_vir × n_aux`: `2 Σ_bd M_abcd B̃_Q,bd`, `M_abcd = Σ_ij
/// λ_ij^ab t_ij^cd`.
fn ladder_part(t2: &[f64], l2: &[f64], rows: &[f64]) -> Vec<f64> {
    let (q, _, o, v) = DIMS;
    let (no, m) = orbitals();
    let mut lad = vec![0.0; q * v * v];
    for a in 0..v {
        for b in 0..v {
            for c in 0..v {
                for d in 0..v {
                    let mabcd: f64 = (0..o)
                        .flat_map(|i| (0..o).map(move |j| (i, j)))
                        .map(|(i, j)| l2[at(i, j, a, b)] * t2[at(i, j, c, d)])
                        .sum();
                    for qq in 0..q {
                        lad[qq + q * (c + v * a)] +=
                            2.0 * mabcd * rows[(qq * m + no + b) * m + no + d];
                    }
                }
            }
        }
    }
    lad
}

/// The case: t, λ, B's rows and h, and the direction `(t1ˣ, t2ˣ)`.
#[derive(Clone)]
struct Case {
    t1: Vec<f64>,
    t2: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    b: Vec<f64>,
    h: Vec<f64>,
    t1_x: Vec<f64>,
    t2_x: Vec<f64>,
}

impl Case {
    fn seeded() -> Self {
        let (q, _, o, v) = DIMS;
        Self {
            t1: seeded(o * v, 101, 0.1),
            t2: pairs(103),
            l1: seeded(o * v, 107, 0.5),
            l2: pairs(109),
            b: symmetric_rows(q, 113),
            h: symmetric_rows(1, 127),
            t1_x: seeded(o * v, 131, 0.1),
            t2_x: pairs(137),
        }
    }

    /// The case at `t + s (t1ˣ, t2ˣ)`, along the same direction.
    fn moved(&self, s: f64) -> Self {
        Self {
            t1: axpy(&self.t1, s, &self.t1_x),
            t2: axpy(&self.t2, s, &self.t2_x),
            ..self.clone()
        }
    }

    /// The case along t2ˣ alone.
    fn t2_only(&self) -> Self {
        Self {
            t1_x: vec![0.0; self.t1.len()],
            ..self.clone()
        }
    }

    /// The ladder's part at t and its exact derivative along the
    /// direction: M's along t2ˣ against `B̃_vv` and M's against `B̃_vv`'s
    /// along t1ˣ.
    fn ladder(&self) -> (Vec<f64>, Vec<f64>) {
        let (rows, rows_x) = dressed(&self.t1, &self.t1_x, &self.b);
        let lad = ladder_part(&self.t2, &self.l2, &rows);
        let lad_x = axpy(
            &ladder_part(&self.t2_x, &self.l2, &rows),
            1.0,
            &ladder_part(&self.t2, &self.l2, &rows_x),
        );
        (lad, lad_x)
    }
}

/// The guards of `n` logical GPUs of card 0 and their ledger.
fn cards(n: usize) -> (Ledger, Vec<std::sync::Mutex<GpuResources>>) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let ledger = ledger(&vec![0; n]).unwrap();
    (ledger, (0..n).map(|k| GpuResources::new(k, 0)).collect())
}

/// The relative 2-norm of `got − want`, every element of `got` finite.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().all(|x| x.is_finite()),
        "an element no task wrote"
    );
    let diff: f64 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

/// g1 at `c`, or with `tangent` its tangent along `c`'s direction, over
/// the first `n` of `gpus` at `phase`'s cut, every share gathered.
fn g1_run(
    budget: &Budget<'_>,
    gpus: &[&GpuResources],
    (phase, n): (DensityPhase, usize),
    c: &Case,
    tangent: bool,
) -> Vec<f64> {
    let (_, _, o, v) = DIMS;
    let ring = ForkStream::new(0);
    let packed = store(&c.b);
    let store = [&packed[0][..], &packed[1][..], &packed[2][..]];
    let (lad, lad_x) = c.ladder();
    let mut shares = vec![f64::NAN; phase.batch_tasks() * o * v];
    let mut dealt = phase.deal_lambda(n, &mut shares);
    for (k, (gpu, tasks)) in gpus.iter().zip(dealt.iter_mut()).take(n).enumerate() {
        let stream = gpu.stream();
        let up = |y: &[f64]| upload(budget, k, stream, y).unwrap();
        let (t1, t2, l1, l2) = (up(&c.t1), up(&c.t2), up(&c.l1), up(&c.l2));
        let (t1x, t2x) = (up(&c.t1_x), up(&c.t2_x));
        let len = if tangent {
            phase.lambda_t_len()
        } else {
            phase.device_len()
        };
        let mut scratch = budget.device::<f64>(k, len);
        stream.fill(&mut scratch, 0xFF).unwrap();
        let mut staging = budget.pinned::<f64>(k, phase.staging_len());
        let mut landing = budget.pinned::<f64>(k, phase.landing_len());
        staging.fill(f64::NAN);
        landing.fill(f64::NAN);
        let ends = if tangent {
            phase.run_lambda_t_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                Pinned { staging, landing },
                Sources {
                    store,
                    lad: &lad,
                    t1: whole(&t1),
                    t2: whole(&t2),
                    l1: whole(&l1),
                    l2: whole(&l2),
                },
                TangentInT {
                    h: &c.h,
                    lad_x: &lad_x,
                    t1x: whole(&t1x),
                    t2x: whole(&t2x),
                },
                &mut scratch,
                tasks,
            )
        } else {
            phase.run_lambda_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                Pinned { staging, landing },
                Sources {
                    store,
                    lad: &lad,
                    t1: whole(&t1),
                    t2: whole(&t2),
                    l1: whole(&l1),
                    l2: whole(&l2),
                },
                &c.h,
                &mut scratch,
                tasks,
            )
        };
        drop(ends.unwrap());
        stream.sync().unwrap();
    }
    drop(dealt);
    let mut g1 = vec![f64::NAN; o * v];
    phase.gather_lambda(&shares, &mut g1);
    g1
}

/// The widest density phase.
fn widest() -> DensityPhase {
    let (q, f, o, v) = DIMS;
    DensityPhase::new(q, f, o, v, usize::MAX).unwrap()
}

/// `D(s)`, g1's central difference at step `s` along `c`'s direction.
fn central(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    phase: DensityPhase,
    c: &Case,
    s: f64,
) -> Vec<f64> {
    let point = |s: f64| g1_run(budget, &[gpu], (phase, 1), &c.moved(s), false);
    let (plus, minus) = (point(s), point(-s));
    plus.iter()
        .zip(&minus)
        .map(|(p, m)| (p - m) / (2.0 * s))
        .collect()
}

/// Check (a): the tangent along `(t1ˣ, t2ˣ)` against Richardson's
/// extrapolation of the central differences at ½ and 1, and along t2ˣ
/// alone against the plain one at 1, at the module head's 1e-11; of the
/// plain phase and the homogeneous one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_g1s_tangent_in_t_is_richardsons_exact_difference() {
    let c = Case::seeded();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    for (what, phase) in [
        ("g1", widest()),
        ("the homogeneous g1", widest().homogeneous()),
    ] {
        let (half, one) = (
            central(&budget, &held, phase, &c, 0.5),
            central(&budget, &held, phase, &c, 1.0),
        );
        let want: Vec<f64> = half
            .iter()
            .zip(&one)
            .map(|(h, w)| extrapolated(*h, *w))
            .collect();
        let got = g1_run(&budget, &[&*held], (phase, 1), &c, true);
        let miss = relative(&got, &want);
        let largest = max_abs(&want);
        println!("{what}'s tangent in t against Richardson's difference: {miss:.1e} relative");
        assert!(largest > 1.0, "{what}'s tangent is not trivial: {largest}");
        assert!(miss <= BAR, "{what}: {miss:e}");

        let t2 = c.t2_only();
        let want = central(&budget, &held, phase, &t2, 1.0);
        let got = g1_run(&budget, &[&*held], (phase, 1), &t2, true);
        let miss = relative(&got, &want);
        println!("{what}'s tangent along t2ˣ against its central difference: {miss:.1e} relative");
        assert!(miss <= BAR, "{what} along t2ˣ: {miss:e}");
    }
}

/// The tangent over two logical GPUs, and at a batch of one alone and
/// over two, against the widest one-GPU run at the module head's 1e-12.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_g1s_tangent_in_t_on_two_gpus_and_a_batch_of_one_matches_the_plain_run() {
    let (q, f, o, v) = DIMS;
    let c = Case::seeded();
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let guards: Vec<&GpuResources> = held.iter().map(|h| &**h).collect();
    let reference = g1_run(&budget, &guards, (widest(), 1), &c, true);
    let narrowest = DensityPhase::new(q, f, o, v, DensityPhase::least_bytes(q, f, o, v)).unwrap();
    assert_eq!(narrowest.batch(), 1, "the least's batch");
    for (phase, n) in [(widest(), 2), (narrowest, 1), (narrowest, 2)] {
        let got = g1_run(&budget, &guards, (phase, n), &c, true);
        let miss = relative(&got, &reference);
        println!(
            "batch {}, {n} GPU(s): off the widest by {miss:.1e}",
            phase.batch()
        );
        assert!(
            miss <= PLACED,
            "batch {}, {n} GPU(s): {miss:e}",
            phase.batch()
        );
    }
}
