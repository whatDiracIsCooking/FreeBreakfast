//! The Λ residual's tangent in its integrals, `fb_cc::ccsd::hessian::lambda`,
//! on a card (tier 4, `docs/ccsd_hessian.md`, "The first-order
//! quantities"), at seeded t2, λ1, λ2, blocks at t, Fock matrix and their
//! first-order partners on all four blocks: g2's share, the mixed ladder
//! over the two exchanged slabs with λ2, and the residual's sum; and g1's,
//! [`DensityPhase::run_lambda_x_share`], with a frozen orbital.
//!
//! **g2's central difference, 1e-11 relative.** At fixed t2 and λ, g2 is
//! quadratic in the blocks `B̃_oo`, `B_ov`, `B̃_vo`, `B̃_vv` (each term's
//! two integral factors, `(ia|jb)` and Φ through `B_ov` twice) and linear
//! in F̃, so `g2(I + s Iˣ)` is a quadratic in s whose linear coefficient,
//! the tangent, is `[g2(I + Iˣ) − g2(I − Iˣ)] / 2` exactly: no step, no
//! truncation, and g2's two points the size of the tangent. g2 is the Λ
//! phase, the ladder over [`LambdaPhase::exchange`]'s copy and their host
//! sum over the blocks and F̃ at each point, `(ia|jb)` and Φ formed on the
//! host there, and the same of the homogeneous phase. What is left is
//! rounding: each element a sum of at most `2 n_aux + 3 o v + o² + v² +
//! 32` (131) products, ε each, and the seeded terms' cancellation within
//! ten of the result's norm, `≈ 1e-13` of it; 1e-11 is a hundred times
//! that, as ξ's bar (`tests/hessian_omega_device.rs`).
//!
//! **Placements, 1e-12 relative**: two logical GPUs of one card, the
//! narrowest occupied block with both virtual slabs streamed a row at a
//! time and the least ladder, alone and over two GPUs, and blocks of two
//! with two virtual rows, against the widest run on one GPU: the same
//! sums in other gemm shapes. Every scratch and result starts as NaN
//! bytes.
//!
//! **g2's tangent in t2, 1e-11 relative**: at fixed integrals and λ, g2
//! is affine in t2 (Φ and u linear in it, Λ2's ladder free of it), so
//! `[g2(t2 + t2ˣ) − g2(t2 − t2ˣ)] / 2` is
//! [`lambda::run_t2_share`]'s tangent exactly, at a seeded `t2ˣ` with the
//! pair symmetry, Φˣ and uˣ formed on the host; the same sums as g2's,
//! so its bar. **Its placements, 1e-12**, g2's.
//!
//! **g1's central difference, 1e-11 relative**: at seeded t1, symmetric
//! B, h and the ladder's rows, and their seeded partners, g1's tangent at
//! `𝒯(Bˣ)`, `𝒯(hˣ)` and the ladder's first-order rows against `[g1(+) −
//! g1(−)] / 2` of [`DensityPhase::run_lambda_share`] at the stores `B ±
//! Bˣ`: g1 is linear in h and quadratic in B and the ladder's rows at
//! fixed t and λ, so exact but for rounding, sums of at most `n_aux n_mo²`
//! (810) products, ε each; g2's bar. **Its placements, 1e-12**: two
//! logical GPUs and a batch of one aux row, alone and over two, against
//! the widest one-GPU run, at blocks along `t1ˣ` too.
//!
//! **The whole g, 1e-8 relative**: at λ = L, the homogeneous phases, the
//! tangent `(g1ˣ, g2ˣ)` at the blocks `[B̃, x(t1ˣ)]`, not symmetric, with
//! their F̃ˣ, paired with a seeded R, against Richardson's central
//! difference (h = 1e-3, 2e-3) of `⟨g(t1 + s t1ˣ), R⟩`, g the left sigma
//! `∂(L·Ω)/∂t` at the blocks dressed at each point: the second derivative
//! of `L·Ω` along `([t1ˣ, 0], R)`. g is a polynomial in t1 of degree past
//! two, so the stencil leaves `h⁴` of its fifth derivative, under 1e-12
//! here, and rounding `ε / h` of the pairing; 1e-8 is the scalar
//! stencil's bar. The dressing, F̃, the ladder's rows and their exact
//! derivatives along `t1ˣ` are formed on the host, the same formulas at
//! both ends.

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

use common::{turn_blocks, whole};
use fb_cc::ccsd::density::{DensityPhase, FirstOrder, Sources};
use fb_cc::ccsd::hessian::lambda;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::lambda::{LambdaPhase, Operands};
use fb_cc::ccsd::residual::ResidualPhase;
use fb_cc::ccsd::{Pinned, Share, Vector, Vv};
use fb_core::dense::matmul;
use fb_core::primitives::max_abs;
use fb_core::testing::Seeded;
use fb_core::testing::fd::extrapolated;
use fb_core_gpu::budget::{Budget, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_core_gpu::testing::{download, ledger, upload};

/// `n_aux`, `n_act`, `n_vir`: three occupied orbitals, so a block of two
/// leaves a ragged last one, and five virtuals, so a virtual block of two
/// does too.
const DIMS: (usize, usize, usize) = (10, 3, 5);

/// The bar against g2's central difference, relative.
const BAR: f64 = 1e-11;

/// The bar of a placement against the widest run, relative.
const PLACED: f64 = 1e-12;

/// `t[i, j, a, b]` at `b + v (a + v (j + o i))`.
fn at(i: usize, j: usize, a: usize, b: usize) -> usize {
    let (_, o, v) = DIMS;
    b + v * (a + v * (j + o * i))
}

/// A seeded amplitude-shaped tensor with `t_ij^ab = t_ji^ba`, of
/// magnitude a quarter.
fn symmetric(seed: u64) -> Vec<f64> {
    let (_, o, v) = DIMS;
    let s = Seeded::splitmix64(seed).uniform(o * o * v * v);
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

/// t2 and the multipliers λ1, λ2.
struct Amplitudes {
    t2: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
}

/// The integrals: the blocks `[B̃_oo, B_ov, B̃_vo, B̃_vv]` in the Λ
/// phase's layouts, and the `(o + v)²` Fock matrix, no frozen orbital.
#[derive(Clone)]
struct Integrals {
    blocks: [Vec<f64>; 4],
    fock: Vec<f64>,
}

impl Integrals {
    fn seeded(seed: u64) -> Self {
        let (q, o, v) = DIMS;
        let lens = [o * o * q, o * v * q, o * v * q, v * v * q];
        Self {
            blocks: [0, 1, 2, 3].map(|k| Seeded::splitmix64(seed + k as u64).uniform(lens[k])),
            fock: Seeded::splitmix64(seed + 4).uniform((o + v) * (o + v)),
        }
    }

    /// `self + h along`.
    fn moved(&self, h: f64, along: &Self) -> Self {
        let add = |x: &Vec<f64>, y: &Vec<f64>| x.iter().zip(y).map(|(x, y)| x + h * y).collect();
        Self {
            blocks: [0, 1, 2, 3].map(|k| add(&self.blocks[k], &along.blocks[k])),
            fock: add(&self.fock, &along.fock),
        }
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

/// `B̃_vv` with its virtual indices exchanged, as the ladder reads it.
fn exchanged(phase: &LambdaPhase, vv: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; vv.len()];
    phase.exchange(vv, &mut out);
    out
}

/// g2 from the ladder's slices and the gathered rows, by the host's sum.
fn summed(lad: &[f64], rows: &[f64]) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let residual = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let mut g = vec![f64::NAN; residual.out_len()];
    residual.omega(lad, rows, &mut g);
    g.truncate(o * o * v * v);
    g
}

/// g2 at the amplitudes and `x`, of `phase` (the plain phase or its
/// homogeneous one), widest, on GPU 0.
fn g2_at(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    phase: LambdaPhase,
    amps: &Amplitudes,
    x: &Integrals,
) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let (ring, stream) = (ForkStream::new(0), gpu.stream());
    let up = |y: &[f64]| upload(budget, 0, stream, y).unwrap();
    let [b_oo, b_ov, b_vo, b_vv] = &x.blocks;
    let (u, g, [f_ov, fp_oo, fp_vv]) = turn_blocks((0, o, v, q), &amps.t2, b_ov, &x.fock);
    let (t2, u, l1, l2, g) = (up(&amps.t2), up(&u), up(&amps.l1), up(&amps.l2), up(&g));
    let (oo, ov, vo) = (up(b_oo), up(b_ov), up(b_vo));
    let (f_ov, fp_oo, fp_vv) = (up(&f_ov), up(&fp_oo), up(&fp_vv));
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let mut out = budget.device::<f64>(0, phase.out_len());
    stream.fill(&mut scratch, 0xFF).unwrap();
    stream.fill(&mut out, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    drop(
        (phase.run_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu,
                ring: &ring,
            },
            staging,
            &Operands {
                t2: whole(&t2),
                u: whole(&u),
                l1: whole(&l1),
                l2: whole(&l2),
                g: whole(&g),
                oo: whole(&oo),
                ov: whole(&ov),
                vo: whole(&vo),
                f_ov: whole(&f_ov),
                fp_oo: whole(&fp_oo),
                fp_vv: whole(&fp_vv),
                vv: b_vv,
            },
            &mut scratch,
            &mut out,
        ))
        .unwrap(),
    );
    let mut rows = vec![0.0; phase.out_len()];
    phase.gather(&[download(budget, 0, stream, &out).unwrap()], &mut rows);

    let ladder = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    let mut slices = vec![f64::NAN; ladder.slices_len()];
    let mut dealt = ladder.deal(1, &mut slices);
    let mut scratch = budget.device::<f64>(0, ladder.device_len());
    let staging = budget.pinned::<f64>(0, ladder.staging_len());
    let landing = budget.pinned::<f64>(0, ladder.landing_len());
    let swapped = exchanged(&phase, b_vv);
    drop(
        (ladder.run_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu,
                ring: &ring,
            },
            Pinned { staging, landing },
            Vv::Host(&swapped),
            &l2,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap(),
    );
    drop(dealt);
    let mut lad = vec![f64::NAN; o * o * v * v];
    ladder.gather(&slices, &mut lad);
    summed(&lad, &rows)
}

/// g2's tangent at the amplitudes and `x` along `dx`: `phase` and
/// `ladder` dealt over the first `n` of `gpus`, each share run in turn,
/// gathered and summed on the host.
fn tangent(
    budget: &Budget<'_>,
    gpus: &[&GpuResources],
    (phase, ladder, n): (LambdaPhase, LadderPhase, usize),
    (amps, x, dx): (&Amplitudes, &Integrals, &Integrals),
) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let ring = ForkStream::new(0);
    let [b_oo, b_ov, b_vo, b_vv] = &x.blocks;
    let [x_oo, x_ov, x_vo, x_vv] = &dx.blocks;
    let (u, ..) = turn_blocks((0, o, v, q), &amps.t2, b_ov, &x.fock);
    // (ia|jb)ˣ and F̃ˣ's blocks with Φˣ: linear coefficients of a
    // quadratic in (B_ov, F̃) along (Bˣ_ov, F̃ˣ), so half the difference
    // of the two ends, exactly.
    let ends = [1.0, -1.0].map(|s| {
        let y = x.moved(s, dx);
        turn_blocks((0, o, v, q), &amps.t2, &y.blocks[1], &y.fock)
    });
    let half = |p: &[f64], m: &[f64]| -> Vec<f64> {
        p.iter().zip(m).map(|(p, m)| 0.5 * (p - m)).collect()
    };
    let g_x = half(&ends[0].1, &ends[1].1);
    let fock_x = [0, 1, 2].map(|k| half(&ends[0].2[k], &ends[1].2[k]));
    let slabs = [exchanged(&phase, x_vv), exchanged(&phase, b_vv)];

    let mut slices = vec![f64::NAN; ladder.slices_len()];
    let mut dealt = ladder.deal(n, &mut slices);
    let mut shares = Vec::new();
    for (k, (gpu, tasks)) in gpus.iter().zip(dealt.iter_mut()).take(n).enumerate() {
        let stream = gpu.stream();
        let up = |y: &[f64]| upload(budget, k, stream, y).unwrap();
        let (t2, d_u, l1, l2) = (up(&amps.t2), up(&u), up(&amps.l1), up(&amps.l2));
        let (oo, ov, vo) = (up(b_oo), up(b_ov), up(b_vo));
        let (gx, oox, ovx, vox) = (up(&g_x), up(x_oo), up(x_ov), up(x_vo));
        let [fx_ov, fpx_oo, fpx_vv] = [&fock_x[0], &fock_x[1], &fock_x[2]].map(|f| up(f));
        let mut scratch = budget.device::<f64>(k, phase.device_len());
        let mut out = budget.device::<f64>(k, phase.out_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        stream.fill(&mut out, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(k, phase.staging_len());
        drop(
            lambda::run_share(
                &phase,
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                staging,
                &lambda::AlongIntegrals {
                    vv: [b_vv, x_vv],
                    t: lambda::Doubles {
                        t2: whole(&t2),
                        u: whole(&d_u),
                    },
                    l: Vector {
                        singles: whole(&l1),
                        doubles: whole(&l2),
                    },
                    blocks: lambda::Blocks {
                        oo: whole(&oo),
                        ov: whole(&ov),
                        vo: whole(&vo),
                    },
                    g_x: whole(&gx),
                    blocks_x: lambda::Blocks {
                        oo: whole(&oox),
                        ov: whole(&ovx),
                        vo: whole(&vox),
                    },
                    f_ov: whole(&fx_ov),
                    fp_oo: whole(&fpx_oo),
                    fp_vv: whole(&fpx_vv),
                },
                &mut scratch,
                &mut out,
            )
            .unwrap(),
        );
        shares.push(download(budget, k, stream, &out).unwrap());

        // The ladder's share: the mixed walk over the exchanged slabs.
        let mut scratch = budget.device::<f64>(k, ladder.device_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(k, ladder.staging_len());
        let landing = budget.pinned::<f64>(k, ladder.landing_len());
        drop(
            ladder
                .run_mixed_share(
                    Share {
                        k,
                        n_gpus: n,
                        gpu,
                        ring: &ring,
                    },
                    Pinned { staging, landing },
                    [Vv::Host(&slabs[0]), Vv::Host(&slabs[1])],
                    &l2,
                    &mut scratch,
                    tasks,
                )
                .unwrap(),
        );
    }
    drop(dealt);
    // Λ1's part is not this phase's: zero, so the sum's copy of it is.
    let mut rows = vec![0.0; phase.out_len()];
    phase.gather(&shares, &mut rows);
    let mut lad = vec![f64::NAN; o * o * v * v];
    ladder.gather(&slices, &mut lad);
    summed(&lad, &rows)
}

/// The seeded case: t2, λ, the integrals at t and their tangent.
fn case() -> (Amplitudes, Integrals, Integrals) {
    let (_, o, v) = DIMS;
    let l1 = Seeded::splitmix64(7)
        .uniform(o * v)
        .iter()
        .map(|x| 0.5 * x)
        .collect();
    let amps = Amplitudes {
        t2: symmetric(5),
        l1,
        l2: symmetric(9),
    };
    (amps, Integrals::seeded(11), Integrals::seeded(41))
}

/// The widest tangent phase and mixed ladder, on one GPU.
fn widest() -> (LambdaPhase, LadderPhase, usize) {
    let (q, o, v) = DIMS;
    let phase = LambdaPhase::tangent(q, o, v, usize::MAX).unwrap();
    assert!(phase.resident() && phase.width() == o && phase.vir_width() == v);
    (phase, LadderPhase::new(2 * q, o, v, usize::MAX).unwrap(), 1)
}

/// The tangent against g2's central difference along it at the module
/// head's 1e-11, of the plain phase and of its homogeneous one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_tangent_is_g2s_central_difference_in_its_integrals() {
    let (q, o, v) = DIMS;
    let (amps, x, dx) = case();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let plain = LambdaPhase::new(q, o, v, usize::MAX).unwrap();
    let (tangent_phase, ladder, n) = widest();
    for (what, at, cut) in [
        ("g2", plain, tangent_phase),
        (
            "the homogeneous g2",
            plain.homogeneous(),
            tangent_phase.homogeneous(),
        ),
    ] {
        // g2(s) along the tangent is a quadratic in s: its linear
        // coefficient is [g2(1) − g2(−1)] / 2, exactly.
        let mut want = vec![0.0; o * o * v * v];
        for (s, weight) in [(1.0, 0.5), (-1.0, -0.5)] {
            let at_s = g2_at(&budget, &held, at, &amps, &x.moved(s, &dx));
            for (w, y) in want.iter_mut().zip(&at_s) {
                *w += weight * y;
            }
        }
        let got = tangent(&budget, &[&*held], (cut, ladder, n), (&amps, &x, &dx));
        let miss = relative(&got, &want);
        let largest = max_abs(&want);
        println!("{what}'s tangent against its central difference: {miss:.1e} relative");
        assert!(largest > 1.0, "{what}'s tangent is not trivial: {largest}");
        assert!(miss <= BAR, "{what}: {miss:e}");
    }
}

/// Every placement's tangent against the widest one-GPU run at the
/// module head's 1e-12.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_and_the_narrowest_blocks_match_the_plain_run() {
    let (q, o, v) = DIMS;
    let (amps, x, dx) = case();
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let guards: Vec<&GpuResources> = held.iter().map(|h| &**h).collect();
    let on = (&amps, &x, &dx);
    let reference = tangent(&budget, &guards, widest(), on);

    let (phase, ladder, _) = widest();
    let resident = 8 * LambdaPhase::resident_len(o, v);
    let cut = |w, nv| {
        LambdaPhase::tangent(
            q,
            o,
            v,
            resident + LambdaPhase::tangent_bytes(q, o, v, w, nv),
        )
        .unwrap()
    };
    let least = LadderPhase::new(2 * q, o, v, LadderPhase::least_bytes(2 * q, o, v)).unwrap();
    assert!(!least.resident() && least.width() == 1);
    let placements = [
        (phase, ladder, 2, (o, v)),
        (cut(1, 1), least, 1, (1, 1)),
        (cut(1, 1), least, 2, (1, 1)),
        (cut(2, 2), ladder, 1, (2, 2)),
    ];
    for (phase, ladder, n, (w, nv)) in placements {
        assert_eq!(
            (phase.width(), phase.vir_width()),
            (w, nv),
            "the grant's cut"
        );
        let got = tangent(&budget, &guards, (phase, ladder, n), on);
        let miss = relative(&got, &reference);
        println!("width {w}, {nv} virtual rows, {n} GPU(s): off the widest by {miss:.1e}");
        assert!(
            miss <= PLACED,
            "width {w}, {nv} virtual rows, {n} GPU(s): {miss:e}"
        );
    }
}

// ---- g2's tangent in t2 ----------------------------------------------------

/// g2's tangent in t2 at the amplitudes and `x` along `t2_x`: `phase`
/// dealt over the first `n` of `gpus`, each share run in turn, gathered
/// and summed on the host over a ladder of zeros, Λ2's ladder holding no
/// t2.
fn t2_tangent(
    budget: &Budget<'_>,
    gpus: &[&GpuResources],
    (phase, n): (LambdaPhase, usize),
    (amps, x, t2_x): (&Amplitudes, &Integrals, &[f64]),
) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let ring = ForkStream::new(0);
    // uˣ and Φˣ: u's and Φ's at t2ˣ, both linear in t2, F̃ held.
    let zero_fock = vec![0.0; x.fock.len()];
    let (u_x, g, [_, phi_oo, phi_vv]) = turn_blocks((0, o, v, q), t2_x, &x.blocks[1], &zero_fock);
    let mut shares = Vec::new();
    for (k, gpu) in gpus.iter().enumerate().take(n) {
        let stream = gpu.stream();
        let up = |y: &[f64]| upload(budget, k, stream, y).unwrap();
        let (t2x, ux, l1, l2, gd) = (up(t2_x), up(&u_x), up(&amps.l1), up(&amps.l2), up(&g));
        let (oo, vv) = (up(&phi_oo), up(&phi_vv));
        let mut scratch = budget.device::<f64>(k, phase.device_len());
        let mut out = budget.device::<f64>(k, phase.out_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        stream.fill(&mut out, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(k, phase.staging_len());
        drop(
            lambda::run_t2_share(
                &phase,
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                staging,
                &lambda::AlongT2 {
                    t_x: lambda::Doubles {
                        t2: whole(&t2x),
                        u: whole(&ux),
                    },
                    l: Vector {
                        singles: whole(&l1),
                        doubles: whole(&l2),
                    },
                    g: whole(&gd),
                    phi_oo: whole(&oo),
                    phi_vv: whole(&vv),
                },
                &mut scratch,
                &mut out,
            )
            .unwrap(),
        );
        shares.push(download(budget, k, stream, &out).unwrap());
    }
    let mut rows = vec![0.0; phase.out_len()];
    phase.gather(&shares, &mut rows);
    summed(&vec![0.0; o * o * v * v], &rows)
}

/// The seeded case's `t2ˣ`, with the pair symmetry.
fn t2_x() -> Vec<f64> {
    symmetric(43)
}

/// g2's tangent in t2 against `[g2(t2 + t2ˣ) − g2(t2 − t2ˣ)] / 2` at the
/// module head's 1e-11.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn g2s_t2_tangent_is_its_central_difference_in_t2() {
    let (q, o, v) = DIMS;
    let (amps, x, _) = case();
    let dt = t2_x();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let plain = LambdaPhase::new(q, o, v, usize::MAX).unwrap();
    // g2 is affine in t2 at fixed integrals and λ: half the difference
    // of the two ends is its tangent, exactly.
    let mut want = vec![0.0; o * o * v * v];
    for (s, weight) in [(1.0, 0.5), (-1.0, -0.5)] {
        let moved = Amplitudes {
            t2: amps.t2.iter().zip(&dt).map(|(t, d)| t + s * d).collect(),
            l1: amps.l1.clone(),
            l2: amps.l2.clone(),
        };
        let at_s = g2_at(&budget, &held, plain, &moved, &x);
        for (w, y) in want.iter_mut().zip(&at_s) {
            *w += weight * y;
        }
    }
    let got = t2_tangent(&budget, &[&*held], (plain, 1), (&amps, &x, &dt));
    let miss = relative(&got, &want);
    let largest = max_abs(&want);
    println!("g2's tangent in t2 against its central difference: {miss:.1e} relative");
    assert!(largest > 1.0, "the tangent is not trivial: {largest}");
    assert!(miss <= BAR, "{miss:e}");
}

/// g2's tangent in t2 over two logical GPUs, at the narrowest occupied
/// block with the virtual rows one at a time, alone and over two, and at
/// a block of one with B̃_vv resident, against the widest one-GPU run at
/// the module head's 1e-12.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn g2s_t2_tangent_on_two_gpus_and_the_narrowest_blocks_matches_the_plain_run() {
    let (q, o, v) = DIMS;
    let (amps, x, _) = case();
    let dt = t2_x();
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let guards: Vec<&GpuResources> = held.iter().map(|h| &**h).collect();
    let on = (&amps, &x, &dt[..]);
    let widest = LambdaPhase::new(q, o, v, usize::MAX).unwrap();
    let reference = t2_tangent(&budget, &guards, (widest, 1), on);
    let resident = 8 * LambdaPhase::resident_len(o, v);
    let cut =
        |w, nv| LambdaPhase::new(q, o, v, resident + LambdaPhase::bytes(q, o, v, w, nv)).unwrap();
    for (phase, n, (w, nv)) in [
        (widest, 2, (o, v)),
        (cut(1, 1), 1, (1, 1)),
        (cut(1, 1), 2, (1, 1)),
        // The plain phase's scratch at blocks of two holds B̃_vv whole
        // at a block of one.
        (cut(2, 2), 1, (1, v)),
    ] {
        assert_eq!(
            (phase.width(), phase.vir_width()),
            (w, nv),
            "the grant's cut"
        );
        let got = t2_tangent(&budget, &guards, (phase, n), on);
        let miss = relative(&got, &reference);
        println!("width {w}, {nv} virtual rows, {n} GPU(s): off the widest by {miss:.1e}");
        assert!(
            miss <= PLACED,
            "width {w}, {nv} virtual rows, {n} GPU(s): {miss:e}"
        );
    }
}

// ---- g1's tangent ---------------------------------------------------------

/// The frozen orbitals of g1's cases, beside [`DIMS`]: one, so every block
/// of B̃ and Γ̃3 has a frozen row.
const FRZ: usize = 1;

/// The whole g's bar against Richardson's difference, relative.
const STENCIL: f64 = 1e-8;

/// `n_occ` and `n_mo` of g1's cases.
fn orbitals() -> (usize, usize) {
    let (_, o, v) = DIMS;
    (FRZ + o, FRZ + o + v)
}

/// `n` seeded `n_mo × n_mo` matrices, each symmetric, at `scale`.
// Not `Seeded::symmetric`: the scale is folded into the half, `(½ scale)(x + xᵀ)`.
fn symmetric_rows(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let (_, m) = orbitals();
    let s = Seeded::splitmix64(seed).uniform(n * m * m);
    let mut out = vec![0.0; s.len()];
    for r in 0..n {
        for p in 0..m {
            for q in 0..m {
                let at = |p: usize, q: usize| (r * m + p) * m + q;
                out[at(p, q)] = 0.5 * scale * (s[at(p, q)] + s[at(q, p)]);
            }
        }
    }
    out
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
    let (_, o, v) = DIMS;
    let (no, m) = orbitals();
    let mut t = vec![0.0; m * m];
    for i in 0..o {
        for a in 0..v {
            t[(no + a) * m + FRZ + i] = t1[a + v * i];
        }
    }
    t
}

/// Each `n_mo²` block of `rows` dressed at `t1`, `x X y`, and along
/// `t1_x` its derivative, `−t^x X y + x X t^x`, added to `𝒯(rows_x)`:
/// the dressing's total derivative at `t1` along `(rows_x, t1_x)`.
fn dressed(t1: &[f64], rows: &[f64], along: Option<(&[f64], &[f64])>) -> (Vec<f64>, Vec<f64>) {
    let (_, m) = orbitals();
    let t = singles(t1);
    let eye: Vec<f64> = (0..m * m)
        .map(|k| if k % (m + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let (x, y) = (axpy(&eye, -1.0, &t), axpy(&eye, 1.0, &t));
    let mut out = (Vec::new(), Vec::new());
    for (r, row) in rows.chunks_exact(m * m).enumerate() {
        out.0.extend(mul(&mul(&x, row), &y));
        if let Some((rows_x, t1_x)) = along {
            let tx = singles(t1_x);
            let first = mul(&mul(&x, &rows_x[r * m * m..][..m * m]), &y);
            let left = mul(&mul(&tx, row), &y);
            let right = mul(&mul(&x, row), &tx);
            out.1
                .extend((0..m * m).map(|k| first[k] - left[k] + right[k]));
        }
    }
    out
}

/// Symmetric rows packed as the MO store's three blocks.
fn store(rows: &[f64]) -> [Vec<f64>; 3] {
    let (_, _, v) = DIMS;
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

/// The ladder's part of Γ̃3 at dressed rows `rows`, `n_vir × n_vir ×
/// n_aux`: `2 Σ_bd M_abcd B̃_Q,bd`, `M_abcd = Σ_ij λ_ij^ab t_ij^cd`.
fn ladder_part(amps: &Amplitudes, rows: &[f64]) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let (no, m) = orbitals();
    let mut lad = vec![0.0; q * v * v];
    for a in 0..v {
        for b in 0..v {
            for c in 0..v {
                for d in 0..v {
                    let mabcd: f64 = (0..o)
                        .flat_map(|i| (0..o).map(move |j| (i, j)))
                        .map(|(i, j)| amps.l2[at(i, j, a, b)] * amps.t2[at(i, j, c, d)])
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

/// `Σ_Q [2 J(X)_Q Y_Q − X_Q O Y_Q]` over rows `x` and `y`, `J(X)_Q` the
/// trace of X_Q's occupied block and O the occupied projector: F̃'s
/// two-electron part is it at `(B̃, B̃)`.
fn two_electron(x: &[f64], y: &[f64]) -> Vec<f64> {
    let (no, m) = orbitals();
    let mut out = vec![0.0; m * m];
    for (xq, yq) in x.chunks_exact(m * m).zip(y.chunks_exact(m * m)) {
        let j: f64 = (0..no).map(|k| xq[k * (m + 1)]).sum();
        for p in 0..m {
            for r in 0..m {
                out[p * m + r] += 2.0 * j * yq[p * m + r]
                    - (0..no).map(|k| xq[p * m + k] * yq[k * m + r]).sum::<f64>();
            }
        }
    }
    out
}

/// The Λ phase's integrals of dressed rows `rows` and the dressed Fock
/// matrix `fock`, both over every orbital: their active and virtual
/// blocks in [`Integrals`]' layouts.
fn active(rows: &[f64], fock: &[f64]) -> Integrals {
    let (q, o, v) = DIMS;
    let (no, m) = orbitals();
    let el = |qq: usize, p: usize, r: usize| rows[(qq * m + p) * m + r];
    let mut blocks = [o * o, o * v, v * o, v * v].map(|len| vec![0.0; len * q]);
    for qq in 0..q {
        for i in 0..o {
            for k in 0..o {
                blocks[0][qq + q * (k + o * i)] = el(qq, FRZ + k, FRZ + i);
            }
            for a in 0..v {
                blocks[1][qq + q * (a + v * i)] = el(qq, FRZ + i, no + a);
                blocks[2][qq + q * (a + v * i)] = el(qq, no + a, FRZ + i);
            }
        }
        for a in 0..v {
            for c in 0..v {
                blocks[3][qq + q * (c + v * a)] = el(qq, no + a, no + c);
            }
        }
    }
    let n = o + v;
    let fock = (0..n * n)
        .map(|k| fock[(FRZ + k / n) * m + FRZ + k % n])
        .collect();
    Integrals { blocks, fock }
}

/// g1's case: t1, its perturbation, B's rows, h, their perturbations,
/// the ladder's seeded rows and their perturbation.
struct Case1 {
    t1: Vec<f64>,
    t1_x: Vec<f64>,
    b: Vec<f64>,
    b_x: Vec<f64>,
    h: Vec<f64>,
    h_x: Vec<f64>,
    lad: Vec<f64>,
    lad_x: Vec<f64>,
}

fn case1() -> Case1 {
    let (q, o, v) = DIMS;
    let tenth = |seed| {
        Seeded::splitmix64(seed)
            .uniform(o * v)
            .iter()
            .map(|x| 0.1 * x)
            .collect()
    };
    Case1 {
        t1: tenth(61),
        t1_x: tenth(67),
        b: symmetric_rows(q, 71, 1.0),
        b_x: symmetric_rows(q, 73, 1.0),
        h: symmetric_rows(1, 79, 1.0),
        h_x: symmetric_rows(1, 83, 1.0),
        lad: Seeded::splitmix64(89).uniform(q * v * v),
        lad_x: Seeded::splitmix64(97).uniform(q * v * v),
    }
}

/// g1 over the first `n` of `gpus` at `phase`'s cut: Λ1's residual at
/// the store of `b`, `t1`, `lad` and `h`, or with `first` (`B̃ˣ`'s rows,
/// the ladder's first-order rows and 𝒯(h)ˣ) its tangent there; every
/// share gathered.
fn g1_run(
    budget: &Budget<'_>,
    gpus: &[&GpuResources],
    (phase, n): (DensityPhase, usize),
    amps: &Amplitudes,
    (t1, b, lad, h): (&[f64], &[f64], &[f64], &[f64]),
    first: Option<(&[f64], &[f64], &[f64])>,
) -> Vec<f64> {
    let (_, o, v) = DIMS;
    let ring = ForkStream::new(0);
    let packed = store(b);
    let store = [&packed[0][..], &packed[1][..], &packed[2][..]];
    let mut shares = vec![f64::NAN; phase.batch_tasks() * o * v];
    let mut dealt = phase.deal_lambda(n, &mut shares);
    for (k, (gpu, tasks)) in gpus.iter().zip(dealt.iter_mut()).take(n).enumerate() {
        let stream = gpu.stream();
        let up = |y: &[f64]| upload(budget, k, stream, y).unwrap();
        let (t1, t2, l1, l2) = (up(t1), up(&amps.t2), up(&amps.l1), up(&amps.l2));
        let mut scratch = budget.device::<f64>(k, phase.device_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let mut staging = budget.pinned::<f64>(k, phase.staging_len());
        let mut landing = budget.pinned::<f64>(k, phase.landing_len());
        staging.fill(f64::NAN);
        landing.fill(f64::NAN);
        let ends = match first {
            None => phase.run_lambda_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                Pinned { staging, landing },
                Sources {
                    store,
                    lad,
                    t1: whole(&t1),
                    t2: whole(&t2),
                    l1: whole(&l1),
                    l2: whole(&l2),
                },
                h,
                &mut scratch,
                tasks,
            ),
            Some((rows_x, lad_x, h_x)) => phase.run_lambda_x_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                Pinned { staging, landing },
                Sources {
                    store,
                    lad,
                    t1: whole(&t1),
                    t2: whole(&t2),
                    l1: whole(&l1),
                    l2: whole(&l2),
                },
                FirstOrder {
                    rows: rows_x,
                    lad_x,
                    h_x,
                },
                &mut scratch,
                tasks,
            ),
        };
        drop(ends.unwrap());
        stream.sync().unwrap();
    }
    drop(dealt);
    let mut g1 = vec![f64::NAN; o * v];
    phase.gather_lambda(&shares, &mut g1);
    g1
}

/// The widest density phase over g1's dimensions.
fn widest_density() -> DensityPhase {
    let (q, o, v) = DIMS;
    DensityPhase::new(q, FRZ, o, v, usize::MAX).unwrap()
}

/// Check (a): g1's tangent at the blocks `𝒯(Bˣ)`, `t1ˣ = 0`, with the
/// ladder's first-order rows and `𝒯(hˣ)`, against the central difference
/// of g1 at `B ± Bˣ`, `lad ± ladˣ` and `h ± hˣ`: g1 is quadratic in them
/// at fixed t and λ, so the difference is the tangent exactly, at the
/// module head's 1e-11; of the plain phase and the homogeneous one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn g1s_tangent_is_its_central_difference_in_its_integrals() {
    let (amps, ..) = case();
    let c = case1();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let (_, rows_x) = dressed(&c.t1, &c.b, Some((&c.b_x, &vec![0.0; c.t1.len()])));
    let (h_x, _) = dressed(&c.t1, &c.h_x, None);
    for (what, phase) in [
        ("g1", widest_density()),
        ("the homogeneous g1", widest_density().homogeneous()),
    ] {
        let mut want = vec![0.0; c.t1.len()];
        for s in [1.0, -1.0] {
            let (b, lad, h) = (
                axpy(&c.b, s, &c.b_x),
                axpy(&c.lad, s, &c.lad_x),
                axpy(&c.h, s, &c.h_x),
            );
            let at_s = g1_run(
                &budget,
                &[&*held],
                (phase, 1),
                &amps,
                (&c.t1, &b, &lad, &h),
                None,
            );
            want.iter_mut()
                .zip(&at_s)
                .for_each(|(w, y)| *w += 0.5 * s * y);
        }
        let got = g1_run(
            &budget,
            &[&*held],
            (phase, 1),
            &amps,
            (&c.t1, &c.b, &c.lad, &c.h),
            Some((&rows_x, &c.lad_x, &h_x)),
        );
        let miss = relative(&got, &want);
        let largest = max_abs(&want);
        println!("{what}'s tangent against its central difference: {miss:.1e} relative");
        assert!(largest > 1.0, "{what}'s tangent is not trivial: {largest}");
        assert!(miss <= BAR, "{what}: {miss:e}");
    }
}

/// g1's tangent over two logical GPUs, and at the narrowest batch alone
/// and over two, against the widest one-GPU run at the module head's
/// 1e-12.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn g1s_tangent_on_two_gpus_and_the_narrowest_batch_matches_the_plain_run() {
    let (q, o, v) = DIMS;
    let (amps, ..) = case();
    let c = case1();
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let guards: Vec<&GpuResources> = held.iter().map(|h| &**h).collect();
    let (_, rows_x) = dressed(&c.t1, &c.b, Some((&c.b_x, &c.t1_x)));
    let first = Some((&rows_x[..], &c.lad_x[..], &c.h_x[..]));
    let on = (&c.t1[..], &c.b[..], &c.lad[..], &c.h[..]);
    let reference = g1_run(&budget, &guards, (widest_density(), 1), &amps, on, first);
    let least = DensityPhase::least_bytes(q, FRZ, o, v);
    let narrowest = DensityPhase::new(q, FRZ, o, v, least).unwrap();
    assert_eq!(narrowest.batch(), 1, "the least's batch");
    for (phase, n) in [(widest_density(), 2), (narrowest, 1), (narrowest, 2)] {
        let got = g1_run(&budget, &guards, (phase, n), &amps, on, first);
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

/// The whole g's tangent paired with R against Richardson's difference
/// of the pairing along `t1ˣ`, at the module head's 1e-8.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_gs_tangent_is_the_second_difference_of_l_omega() {
    let (q, o, v) = DIMS;
    let (amps, ..) = case();
    let c = case1();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let r1 = Seeded::splitmix64(101).uniform(o * v);
    let r2 = symmetric(103);
    let plain = LambdaPhase::new(q, o, v, usize::MAX).unwrap().homogeneous();
    let density = widest_density().homogeneous();
    // g at t1: the left sigma at the blocks and F̃ dressed there, paired with R.
    let pairing = |t1: &[f64]| {
        let (rows, _) = dressed(t1, &c.b, None);
        let (h, _) = dressed(t1, &c.h, None);
        let fock = axpy(&h, 1.0, &two_electron(&rows, &rows));
        let lad = ladder_part(&amps, &rows);
        let g2 = g2_at(&budget, &held, plain, &amps, &active(&rows, &fock));
        let g1 = g1_run(
            &budget,
            &[&*held],
            (density, 1),
            &amps,
            (t1, &c.b, &lad, &c.h),
            None,
        );
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        dot(&g1, &r1) + dot(&g2, &r2)
    };
    let difference = |h: f64| {
        (pairing(&axpy(&c.t1, h, &c.t1_x)) - pairing(&axpy(&c.t1, -h, &c.t1_x))) / (2.0 * h)
    };
    let want = extrapolated(difference(1e-3), difference(2e-3));

    let zero_b = vec![0.0; c.b.len()];
    let (rows, rows_x) = dressed(&c.t1, &c.b, Some((&zero_b, &c.t1_x)));
    let zero_h = vec![0.0; c.h.len()];
    let (h, h_x) = dressed(&c.t1, &c.h, Some((&zero_h, &c.t1_x)));
    let fock = axpy(&h, 1.0, &two_electron(&rows, &rows));
    let fock_x: Vec<f64> = (0..h_x.len())
        .map(|k| h_x[k] + two_electron(&rows_x, &rows)[k] + two_electron(&rows, &rows_x)[k])
        .collect();
    let lad = ladder_part(&amps, &rows);
    let lad_x = ladder_part(&amps, &rows_x);
    let mut dx = active(&rows_x, &fock_x);
    // Bˣ_ov is zero along t1ˣ: the dressing leaves the ov block.
    assert!(dx.blocks[1].iter().all(|&x| x == 0.0));
    dx.blocks[1].fill(0.0);
    let (tangent_phase, ladder, _) = widest();
    let g2_x = tangent(
        &budget,
        &[&*held],
        (tangent_phase.homogeneous(), ladder, 1),
        (&amps, &active(&rows, &fock), &dx),
    );
    let g1_x = g1_run(
        &budget,
        &[&*held],
        (density, 1),
        &amps,
        (&c.t1, &c.b, &lad, &c.h),
        Some((&rows_x, &lad_x, &h_x)),
    );
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let got = dot(&g1_x, &r1) + dot(&g2_x, &r2);
    let miss = (got - want).abs() / want.abs();
    println!("⟨(g1ˣ, g2ˣ), R⟩ = {got:e} against the stencil's {want:e}: {miss:.1e} relative");
    assert!(want.abs() > 1e-2, "the pairing is not trivial: {want:e}");
    assert!(miss <= STENCIL, "{miss:e}");
}
