//! ξ, `fb_cc::ccsd::hessian::omega`, on a card (tier 4,
//! `docs/ccsd_hessian.md`, "The first-order quantities"), at seeded t2,
//! blocks at t, Fock matrix and their first-order partners on all four
//! blocks: the share, the mixed ladder with t2, Φˣ by the right phase's
//! Φ at `(ia|jb)ˣ` and t2, and gpu0's sum, as the right sigma's.
//!
//! **Ω's central difference, 1e-11 relative.** At fixed t2, Ω is
//! quadratic in the blocks `B̃_oo`, `B_ov`, `B̃_vo`, `B̃_vv` (each term's
//! two integral factors, `(ia|jb)` and Φ through `B_ov` twice) and linear
//! in F̃, so `Ω(I + s Iˣ)` is a quadratic in s whose linear coefficient,
//! ξ, is `[Ω(I + Iˣ) − Ω(I − Iˣ)] / 2` exactly: no step, no truncation,
//! and Ω's two points the size of ξ. Ω is the residual phase, the ladder
//! and their host sum over the blocks and F̃ at each point, `(ia|jb)` and
//! Φ formed on the host there. What is left is rounding: each element a
//! sum of at most `2 n_aux + 3 o v + o² + v² + 32` (131) products, ε each,
//! and the cancellation of the seeded terms within ten of the result's
//! norm, `≈ 1e-13` of it; 1e-11 is a hundred times that, as the right
//! phase's own bar against the residual's derivative.
//!
//! **EOM's right sigma, 1e-13 relative.** With `Bˣ_ov = 0`, so `(ia|jb)ˣ
//! = 0` and Φˣ = 0, ξ is the right sigma at `R = [x, 0]` whose first-order
//! blocks the tangent's are: the right phase at R2 = 0, its ladder at R2 =
//! 0, `F′ˣ = F̃ˣ`. Every term either takes the same products in the same
//! order or adds a zero, so only the gemms' own blocking separates them.
//!
//! **Placements, 1e-12 relative**: two logical GPUs of one card, the
//! narrowest occupied block with both virtual slabs streamed a row at a
//! time and the least ladder, alone and over two GPUs, and both slabs in
//! place over two, against the widest run on one GPU: the same sums in
//! other gemm shapes. Every scratch and result starts as NaN bytes.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use common::{fock_blocks, turn_blocks, whole};
use fb_cc::ccsd::hessian::lambda::{Blocks, Doubles};
use fb_cc::ccsd::hessian::omega;
use fb_cc::ccsd::ladder::{LadderPhase, RightDoubles};
use fb_cc::ccsd::residual::{Operands, ResidualPhase};
use fb_cc::ccsd::{Pinned, Share, Vv};
use fb_cc::eom::right::{AlongR2, RightPhase, Sources};
use fb_core::primitives::max_abs;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, part};
use fb_core_gpu::testing::{download, ledger, upload};

/// `n_aux`, `n_act`, `n_vir`: three occupied orbitals, so a block of two
/// leaves a ragged last one, and five virtuals.
const DIMS: (usize, usize, usize) = (10, 3, 5);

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

/// `Σ_Q x_Q,ia y_Q,jb` at `[i, j, a, b]`, over `B_ov`'s layout.
fn pair(x: &[f64], y: &[f64]) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let mut g = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    g[at(i, j, a, b)] = (0..q)
                        .map(|p| x[p + q * (a + v * i)] * y[p + q * (b + v * j)])
                        .sum();
                }
            }
        }
    }
    g
}

/// The integrals: the blocks `[B̃_oo, B_ov, B̃_vo, B̃_vv]` in the residual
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

/// Ω `[Ω2, Ω1]` at t2 and `x`: the residual phase and the ladder, widest,
/// on GPU 0, summed on the host.
fn omega_at(budget: &Budget<'_>, gpu: &GpuResources, t2: &[f64], x: &Integrals) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let (ring, stream) = (ForkStream::new(0), gpu.stream());
    let up = |y: &[f64]| upload(budget, 0, stream, y).unwrap();
    let [b_oo, b_ov, b_vo, b_vv] = &x.blocks;
    let (u, g, [f_ov, fp_oo, fp_vv]) = turn_blocks((0, o, v, q), t2, b_ov, &x.fock);
    let [_, f_vo, _, _] = fock_blocks((0, o, v), &x.fock, &vec![0.0; o * o], &vec![0.0; v * v]);
    let phase = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let (d_t2, d_u, d_g) = (up(t2), up(&u), up(&g));
    let (oo, ov, vo) = (up(b_oo), up(b_ov), up(b_vo));
    let (d_f_ov, d_f_vo, d_fp_oo, d_fp_vv) = (up(&f_ov), up(&f_vo), up(&fp_oo), up(&fp_vv));
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let mut out = budget.device::<f64>(0, phase.out_len());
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
            Vv::Host(b_vv),
            &Operands {
                t2: whole(&d_t2),
                u: whole(&d_u),
                g: whole(&d_g),
                oo: whole(&oo),
                ov: whole(&ov),
                vo: whole(&vo),
                f_ov: whole(&d_f_ov),
                f_vo: whole(&d_f_vo),
                fp_oo: whole(&d_fp_oo),
                fp_vv: whole(&d_fp_vv),
            },
            &mut scratch,
            &mut out,
        ))
        .unwrap(),
    );
    let residual = download(budget, 0, stream, &out).unwrap();

    let ladder = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    let mut slices = vec![f64::NAN; ladder.slices_len()];
    let mut dealt = ladder.deal(1, &mut slices);
    let mut scratch = budget.device::<f64>(0, ladder.device_len());
    let staging = budget.pinned::<f64>(0, ladder.staging_len());
    let landing = budget.pinned::<f64>(0, ladder.landing_len());
    drop(
        (ladder.run_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu,
                ring: &ring,
            },
            Pinned { staging, landing },
            Vv::Host(b_vv),
            &d_t2,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap(),
    );
    drop(dealt);
    let mut lad = vec![f64::NAN; o * o * v * v];
    ladder.gather(&slices, &mut lad);
    let mut omega = vec![f64::NAN; phase.out_len()];
    phase.omega(&lad, &residual, &mut omega);
    omega
}

/// What a sigma's phases take beyond the integrals: R2 for EOM's right
/// sigma, none for ξ.
#[derive(Clone, Copy)]
enum Run<'a> {
    Xi,
    Sigma(&'a [f64]),
}

/// ξ `[ξ2, ξ1]`, or EOM's σ at `R = [x, r2]`, at t2 and `x` along `dx`:
/// `phase` and `ladder` dealt over the first `n` of `gpus`, each share run
/// in turn, gathered on the host and summed on GPU 0.
#[expect(clippy::too_many_lines, reason = "one sigma's stages, in order")]
fn sigma(
    budget: &Budget<'_>,
    gpus: &[&GpuResources],
    (phase, ladder, n): (RightPhase, LadderPhase, usize),
    run: Run<'_>,
    (t2, x, dx): (&[f64], &Integrals, &Integrals),
) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let l2 = o * o * v * v;
    let ring = ForkStream::new(0);
    let [b_oo, b_ov, b_vo, b_vv] = &x.blocks;
    let [x_oo, x_ov, x_vo, x_vv] = &dx.blocks;
    let (u, g, [f_ov, fp_oo, fp_vv]) = turn_blocks((0, o, v, q), t2, b_ov, &x.fock);
    let g_x: Vec<f64> = (pair(x_ov, b_ov).iter().zip(pair(b_ov, x_ov)))
        .map(|(a, b)| a + b)
        .collect();
    // Φˣ at (ia|jb)ˣ and t2, or Φᴿ at (ia|jb) and R2, on GPU 0; then F′ˣ.
    let (zero, stream0) = (gpus[0], gpus[0].stream());
    let (phi_g, phi_t) = match run {
        Run::Xi => (&g_x, t2),
        Run::Sigma(r2) => (&g, r2),
    };
    let (d_g, d_t) = (
        upload(budget, 0, stream0, phi_g).unwrap(),
        upload(budget, 0, stream0, phi_t).unwrap(),
    );
    let (mut vv, mut oo) = (
        budget.device::<f64>(0, v * v),
        budget.device::<f64>(0, o * o),
    );
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    (phase.phi(zero, &d_g, &d_t, &mut vv, &mut oo, &mut scratch)).unwrap();
    let (phi_vv, phi_oo) = (
        download(budget, 0, stream0, &vv).unwrap(),
        download(budget, 0, stream0, &oo).unwrap(),
    );
    let [fx_ov, fx_vo, fpx_oo, fpx_vv] = fock_blocks((0, o, v), &dx.fock, &phi_oo, &phi_vv);

    let mut slices = vec![f64::NAN; ladder.slices_len()];
    let mut dealt = ladder.deal(n, &mut slices);
    let mut shares = Vec::new();
    for (k, (gpu, tasks)) in gpus.iter().zip(dealt.iter_mut()).take(n).enumerate() {
        let stream = gpu.stream();
        let up = |y: &[f64]| upload(budget, k, stream, y).unwrap();
        let (d_t2, d_u, d_g, d_gx) = (up(t2), up(&u), up(&g), up(&g_x));
        let (oo, ov, vo, vv) = (up(b_oo), up(b_ov), up(b_vo), up(b_vv));
        let (oox, ovx, vox, vvx) = (up(x_oo), up(x_ov), up(x_vo), up(x_vv));
        let [d_fx_ov, d_fx_vo, d_fpx_oo, d_fpx_vv] =
            [&fx_ov, &fx_vo, &fpx_oo, &fpx_vv].map(|f| up(f));
        let mut scratch = budget.device::<f64>(k, phase.device_len());
        let mut out = budget.device::<f64>(k, phase.out_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        stream.fill(&mut out, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(k, phase.staging_len().max(1));
        let slabs = if phase.vir_width() == 0 {
            [
                Vv::Device(part(&vv, 0, vv.len())),
                Vv::Device(part(&vvx, 0, vvx.len())),
            ]
        } else {
            [Vv::Host(b_vv), Vv::Host(x_vv)]
        };
        // R2 and the Fock blocks at t, which only σ reads.
        let r2 = up(match run {
            Run::Xi => t2,
            Run::Sigma(r2) => r2,
        });
        let fock = [&f_ov, &fp_oo, &fp_vv].map(|f| up(f));
        let staging = match run {
            Run::Xi => omega::run_share(
                &phase,
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                staging,
                &omega::AlongIntegrals {
                    vv: slabs,
                    t: Doubles {
                        t2: whole(&d_t2),
                        u: whole(&d_u),
                    },
                    g: whole(&d_g),
                    blocks: Blocks {
                        oo: whole(&oo),
                        ov: whole(&ov),
                        vo: whole(&vo),
                    },
                    g_x: whole(&d_gx),
                    blocks_x: Blocks {
                        oo: whole(&oox),
                        ov: whole(&ovx),
                        vo: whole(&vox),
                    },
                    f_ov: whole(&d_fx_ov),
                    f_vo: whole(&d_fx_vo),
                    fp_oo: whole(&d_fpx_oo),
                    fp_vv: whole(&d_fpx_vv),
                },
                &mut scratch,
                &mut out,
            ),
            Run::Sigma(_) => phase.run_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                staging,
                &Sources {
                    vv: slabs,
                    t: Doubles {
                        t2: whole(&d_t2),
                        u: whole(&d_u),
                    },
                    g: whole(&d_g),
                    blocks: Blocks {
                        oo: whole(&oo),
                        ov: whole(&ov),
                        vo: whole(&vo),
                    },
                    oo_x: whole(&oox),
                    vo_x: whole(&vox),
                    fx_ov: whole(&d_fx_ov),
                    fx_vo: whole(&d_fx_vo),
                    fpx_oo: whole(&d_fpx_oo),
                    fpx_vv: whole(&d_fpx_vv),
                },
                AlongR2 {
                    r2: whole(&r2),
                    f_ov: whole(&fock[0]),
                    fp_oo: whole(&fock[1]),
                    fp_vv: whole(&fock[2]),
                },
                &mut scratch,
                &mut out,
            ),
        };
        drop(staging.unwrap());
        shares.push(download(budget, k, stream, &out).unwrap());

        // The ladder's share: the mixed walk with t2, after R2's for σ.
        let mut scratch = budget.device::<f64>(k, ladder.device_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(k, ladder.staging_len());
        let landing = budget.pinned::<f64>(k, ladder.landing_len());
        let slabs = [Vv::Host(x_vv), Vv::Host(b_vv)];
        let ends = match run {
            Run::Xi => ladder.run_mixed_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                Pinned { staging, landing },
                slabs,
                &d_t2,
                &mut scratch,
                tasks,
            ),
            Run::Sigma(_) => ladder.run_sigma_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring: &ring,
                },
                Pinned { staging, landing },
                slabs,
                RightDoubles { r2: &r2, t2: &d_t2 },
                &mut scratch,
                tasks,
            ),
        };
        drop(ends.unwrap());
    }
    drop(dealt);
    let mut gathered = vec![f64::NAN; phase.out_len()];
    phase.gather(&shares, &mut gathered);
    let mut lad = vec![f64::NAN; l2];
    ladder.gather(&slices, &mut lad);

    // gpu0's sum: the ladder in σ's head, then ξ2 = X + Xᵀ.
    let right = upload(budget, 0, stream0, &gathered).unwrap();
    let mut head = lad;
    head.extend(vec![f64::NAN; o * v]);
    let mut d_sigma = upload(budget, 0, stream0, &head).unwrap();
    let mut swap = budget.device::<f64>(0, l2);
    (phase.sum(zero, &right, &mut swap, &mut d_sigma)).unwrap();
    download(budget, 0, stream0, &d_sigma).unwrap()
}

/// The seeded case: t2, the integrals at t and their tangent.
fn case() -> (Vec<f64>, Integrals, Integrals) {
    (symmetric(5), Integrals::seeded(11), Integrals::seeded(41))
}

/// The widest phases on one GPU.
fn widest() -> (RightPhase, LadderPhase, usize) {
    let (q, o, v) = DIMS;
    let phase = RightPhase::new(q, o, v, usize::MAX).unwrap();
    assert!(phase.width() == o && phase.vir_width() == v);
    (phase, LadderPhase::new(2 * q, o, v, usize::MAX).unwrap(), 1)
}

/// ξ against Ω's central difference along the tangent at the module
/// head's 1e-11, ξ2 exactly symmetric.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xi_is_omegas_central_difference_in_its_integrals() {
    let (_, o, v) = DIMS;
    let (t2, x, dx) = case();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    // Ω(s) along the tangent is a quadratic in s: its linear coefficient
    // is [Ω(1) − Ω(−1)] / 2, exactly.
    let mut want = vec![0.0; o * o * v * v + o * v];
    for (s, weight) in [(1.0, 0.5), (-1.0, -0.5)] {
        let at_s = omega_at(&budget, &held, &t2, &x.moved(s, &dx));
        for (w, y) in want.iter_mut().zip(&at_s) {
            *w += weight * y;
        }
    }
    let xi = sigma(&budget, &[&*held], widest(), Run::Xi, (&t2, &x, &dx));
    let l2 = o * o * v * v;
    let (doubles, singles) = (
        relative(&xi[..l2], &want[..l2]),
        relative(&xi[l2..], &want[l2..]),
    );
    println!("ξ against Ω's central difference: ξ2 {doubles:.1e}, ξ1 {singles:.1e} relative");
    assert!(
        doubles <= 1e-11 && singles <= 1e-11,
        "{doubles:e} {singles:e}"
    );
    let largest = max_abs(&want);
    assert!(largest > 1.0, "the tangent is not trivial: {largest}");
    for (i, j, a, b) in (0..o).flat_map(|i| {
        (0..o).flat_map(move |j| (0..v).flat_map(move |a| (0..v).map(move |b| (i, j, a, b))))
    }) {
        let (p, q) = (xi[at(i, j, a, b)], xi[at(j, i, b, a)]);
        assert!(
            p.to_bits() == q.to_bits(),
            "ξ2 at ({i}, {j}, {a}, {b}) {p:e} against {q:e}"
        );
    }
}

/// With `Bˣ_ov = 0`, ξ against EOM's right sigma at `R = [x, 0]` over the
/// same first-order blocks, at the module head's 1e-13.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xi_without_the_ov_block_is_the_right_sigma_at_r2_zero() {
    let (_, o, v) = DIMS;
    let (t2, x, mut dx) = case();
    dx.blocks[1].fill(0.0);
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let on = (&t2[..], &x, &dx);
    let xi = sigma(&budget, &[&*held], widest(), Run::Xi, on);
    let zero = vec![0.0; o * o * v * v];
    let sigma = sigma(&budget, &[&*held], widest(), Run::Sigma(&zero), on);
    let miss = relative(&xi, &sigma);
    println!("ξ at Bˣ_ov = 0 against σ at R2 = 0: {miss:.1e} relative");
    assert!(miss <= 1e-13, "{miss:e}");
}

/// Every placement's ξ against the widest one-GPU run at the module
/// head's 1e-12.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_and_the_narrowest_blocks_match_the_plain_run() {
    let (q, o, v) = DIMS;
    let (t2, x, dx) = case();
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let guards: Vec<&GpuResources> = held.iter().map(|h| &**h).collect();
    let on = (&t2[..], &x, &dx);
    let reference = sigma(&budget, &guards, widest(), Run::Xi, on);

    let (phase, ladder, _) = widest();
    let narrowest = RightPhase::new(q, o, v, RightPhase::bytes(q, o, v, 1, 1)).unwrap();
    let in_place = RightPhase::in_place(q, o, v, RightPhase::bytes(q, o, v, 1, 0)).unwrap();
    let least = LadderPhase::new(2 * q, o, v, LadderPhase::least_bytes(2 * q, o, v)).unwrap();
    assert!(!least.resident() && least.width() == 1);
    let placements = [
        (phase, ladder, 2, (o, v)),
        (narrowest, least, 1, (1, 1)),
        (narrowest, least, 2, (1, 1)),
        (in_place, ladder, 2, (1, 0)),
    ];
    for (phase, ladder, n, (w, nv)) in placements {
        assert_eq!(
            (phase.width(), phase.vir_width()),
            (w, nv),
            "the grant's cut"
        );
        let got = sigma(&budget, &guards, (phase, ladder, n), Run::Xi, on);
        let miss = relative(&got, &reference);
        println!("width {w}, {nv} virtual rows, {n} GPU(s): off the widest by {miss:.1e}");
        assert!(
            miss <= 1e-12,
            "width {w}, {nv} virtual rows, {n} GPU(s): {miss:e}"
        );
    }
}
