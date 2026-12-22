//! g2's tangent in its integrals, `fb_cc::ccsd::hessian::lambda`, on a
//! card (tier 4, `docs/ccsd_hessian.md`, "The first-order quantities"),
//! at seeded t2, λ1, λ2, blocks at t, Fock matrix and their first-order
//! partners on all four blocks: the share, the mixed ladder over the two
//! exchanged slabs with λ2, and the residual's sum, as g2's.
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

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod common;

use common::{turn_blocks, upload};
use fb_cc::ccsd::Vv;
use fb_cc::ccsd::hessian::lambda;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::lambda::LambdaPhase;
use fb_cc::ccsd::residual::ResidualPhase;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream};

/// `n_aux`, `n_act`, `n_vir`: three occupied orbitals, so a block of two
/// leaves a ragged last one, and five virtuals, so a virtual block of two
/// does too.
const DIMS: (usize, usize, usize) = (10, 3, 5);

/// The bar against g2's central difference, relative.
const BAR: f64 = 1e-11;

/// The bar of a placement against the widest run, relative.
const PLACED: f64 = 1e-12;

/// Uniform in [-1, 1): splitmix64, so each tensor's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `n` seeded numbers in [-1, 1).
fn seeded(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n).map(|_| uniform(&mut state)).collect()
}

/// `t[i, j, a, b]` at `b + v (a + v (j + o i))`.
fn at(i: usize, j: usize, a: usize, b: usize) -> usize {
    let (_, o, v) = DIMS;
    b + v * (a + v * (j + o * i))
}

/// A seeded amplitude-shaped tensor with `t_ij^ab = t_ji^ba`, of
/// magnitude a quarter.
fn symmetric(seed: u64) -> Vec<f64> {
    let (_, o, v) = DIMS;
    let s = seeded(o * o * v * v, seed);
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
    fn seeded(seed: u64) -> Integrals {
        let (q, o, v) = DIMS;
        let lens = [o * o * q, o * v * q, o * v * q, v * v * q];
        Integrals {
            blocks: [0, 1, 2, 3].map(|k| seeded(lens[k], seed + k as u64)),
            fock: seeded((o + v) * (o + v), seed + 4),
        }
    }

    /// `self + h along`.
    fn moved(&self, h: f64, along: &Integrals) -> Integrals {
        let add = |x: &Vec<f64>, y: &Vec<f64>| x.iter().zip(y).map(|(x, y)| x + h * y).collect();
        Integrals {
            blocks: [0, 1, 2, 3].map(|k| add(&self.blocks[k], &along.blocks[k])),
            fock: add(&self.fock, &along.fock),
        }
    }
}

/// `buf` on the host, from logical GPU `k`, synced.
fn download(budget: &Budget<'_>, k: usize, stream: &Stream, buf: &DeviceBuf<f64>) -> Vec<f64> {
    let out = budget.pinned::<f64>(k, buf.len());
    stream.download(out, buf).unwrap().sync().unwrap().to_vec()
}

/// The guards of `n` logical GPUs of card 0 and their ledger.
fn cards(n: usize) -> (Ledger, Vec<std::sync::Mutex<GpuResources>>) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let devices = vec![0; n];
    let caps = Caps::read(&devices, &vec![None; n], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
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
    let up = |y: &[f64]| upload(budget, 0, stream, y);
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
            (0, 1),
            gpu,
            &ring,
            staging,
            b_vv,
            (&t2, &u),
            (&l1, &l2),
            (&g, &oo, &ov, &vo),
            (&f_ov, &fp_oo, &fp_vv),
            &mut scratch,
            &mut out,
        ))
        .unwrap(),
    );
    let mut rows = vec![0.0; phase.out_len()];
    phase.gather(&[download(budget, 0, stream, &out)], &mut rows);

    let ladder = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    let mut slices = vec![f64::NAN; ladder.slices_len()];
    let mut dealt = ladder.deal(1, &mut slices);
    let mut scratch = budget.device::<f64>(0, ladder.device_len());
    let staging = budget.pinned::<f64>(0, ladder.staging_len());
    let landing = budget.pinned::<f64>(0, ladder.landing_len());
    let swapped = exchanged(&phase, b_vv);
    drop(
        (ladder.run_share(
            (0, 1),
            gpu,
            &ring,
            staging,
            landing,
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
#[allow(clippy::too_many_lines, reason = "one tangent's stages, in order")]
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
        let up = |y: &[f64]| upload(budget, k, stream, y);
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
                (k, n),
                gpu,
                &ring,
                staging,
                [b_vv, x_vv],
                (&t2, &d_u),
                (&l1, &l2),
                (&oo, &ov, &vo),
                (&gx, &oox, &ovx, &vox),
                (&fx_ov, &fpx_oo, &fpx_vv),
                &mut scratch,
                &mut out,
            )
            .unwrap(),
        );
        shares.push(download(budget, k, stream, &out));

        // The ladder's share: the mixed walk over the exchanged slabs.
        let mut scratch = budget.device::<f64>(k, ladder.device_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(k, ladder.staging_len());
        let landing = budget.pinned::<f64>(k, ladder.landing_len());
        drop(
            ladder
                .run_mixed_share(
                    (k, n),
                    gpu,
                    &ring,
                    staging,
                    landing,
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
    let l1 = seeded(o * v, 7).iter().map(|x| 0.5 * x).collect();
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
        let largest = want.iter().fold(0.0f64, |m, y| m.max(y.abs()));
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
