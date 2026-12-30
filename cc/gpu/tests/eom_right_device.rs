//! The EOM-CCSD right phase, `fb_cc::eom::right`, on GPU 0 (tier 4),
//! against the tree's own residual phase over seeded dressed blocks, t2,
//! u and Fock blocks: the check that each term has both of its
//! linearisations, and every placement against the widest run. The phase
//! against the dense script's right sigma is below.
//!
//! **Both linearisations.** Scale t2, u, the dressed blocks `B̃_oo`,
//! `B̃_vo`, `B̃_vv` and the Fock blocks by s, `B_ov` and `(ia|jb)` held:
//! the residual phase's Ŝ(s) and `Ω1(s)` are polynomials in s of degree at
//! most three (C2's `t2 (ki|ac)~`, B2's `t2 (ki|lj)~`), and F′ scales as s
//! with them, Φ being linear in u. Their derivative at s = 1 is A's along
//! `R = t` scaled so: R2 = t2, the first-order blocks the dressed ones,
//! F̃ˣ = F̃ and so `F′ˣ = F′`, Φᴿ then Φ. So the right phase at those
//! inputs is the five-point derivative `[−Ŝ(2) + 8 Ŝ(3/2) − 8 Ŝ(1/2) +
//! Ŝ(0)] / 6`, exact for a quartic, and every quadratic term counted
//! once per factor: a term missing one of its linearisations is off by
//! its own size. Φᴿ at R2 = t2 is the residual phase's Φ.
//!
//! **The bars** are the two phases' rounding, relative on the 2-norm:
//! each element a sum of at most `2 n_aux + 3 o v + o² + v² + 32` (131)
//! products of these magnitudes, ε each, through the stencil's weights
//! (18 / 6) and the largest scale's cube (8), `≈ 7e-13` of the products'
//! sum, which the seeded terms' cancellation leaves within ten of the
//! result's norm: 1e-11. Placements against the widest run, the same
//! sums in other gemm shapes: 1e-12. Φᴿ against Φ, the same two sums in
//! another split: 1e-13.
//!
//! **Against the dense script**:
//! `fb_cc::eom::right`'s right phase on a card (tier 4,
//! `docs/eom_ccsd.md`, "The bars"): the frozen-core water of
//! `tests/data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), the right sigma's
//! every term but the ladder's at the script's probe pair (R1, R2), σ1
//! and the non-ladder σ2, `P Ŝˣ`, against the dense script's, 1e-10
//! relative.
//!
//! **The fixture** is `common`'s: the script's B, the tree's fitted
//! tensor in the JSON's orbitals, as the committed MO store
//! (`tests/data/eom_mo_store_reference.py`), the store the dress phase reads. The dressed blocks and F̃
//! are the dress at the JSON's t1 and ε, the first-order blocks and F̃ˣ
//! the first-order dress along the probe's R1, t2 the JSON's; `(ia|jb)`,
//! u, Φ and the Fock blocks are formed on the host as the `ccsd` step
//! forms them (`common::turn_blocks`, `fock_blocks`), Φᴿ by the
//! phase on the card, and σ summed on the card by
//! [`RightPhase::sum`] over a zero ladder.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`fb-steps`' `chain_device.rs`, `waters_b_matches_pyscf`), and
//! every term is a sum of products at most bilinear in B̃ and B̃ˣ, each
//! linear in B, through F̃ and F̃ˣ too, so it carries that error at first
//! order; its own rounding, sums of `n_aux`, `o v` and `v²` products, is
//! far under it. σ1 in full, on the 2-norm of the difference; `P Ŝˣ` on
//! its summary, as `common::misses` reads it. The phase's own bars,
//! against the residual phase at scaled amplitudes and slabs and across
//! placements, are the `tests/eom_right_device.rs`'.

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

use common::{case, dims, dress, flat, fock_blocks, misses, probes, store, turn_blocks, whole};
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::hessian::lambda::{Blocks, Doubles};
use fb_cc::ccsd::residual::{Operands, ResidualPhase};
use fb_cc::ccsd::{OrbitalCounts, Share, Vv};
use fb_cc::eom::right::{AlongR2, RightPhase, Sources};
use fb_core::primitives::max_abs;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, Ledger};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, part, part_mut};
use fb_core_gpu::testing::{download, ledger, upload};

/// `n_aux`, `n_act`, `n_vir`: three occupied orbitals, so a block of two
/// leaves a ragged last one, and five virtuals, so a virtual block of two
/// does too.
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

/// `2 t − tᵀ`, the virtual pair exchanged.
fn u_of(t: &[f64]) -> Vec<f64> {
    let (_, o, v) = DIMS;
    let mut u = vec![0.0; t.len()];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    u[at(i, j, a, b)] = 2.0 * t[at(i, j, a, b)] - t[at(i, j, b, a)];
                }
            }
        }
    }
    u
}

/// The operands at t: t2, the dressed blocks `[oo, vo, vv]`, the Fock
/// blocks `[F̃_ov, F̃_vo, F′_oo, F′_vv]`; `B_ov` and `(ia|jb)`, which no
/// scaling moves.
struct AtT {
    t2: Vec<f64>,
    blocks: [Vec<f64>; 3],
    fock: [Vec<f64>; 4],
    ov: Vec<f64>,
    g: Vec<f64>,
}

impl AtT {
    fn new() -> Self {
        let (q, o, v) = DIMS;
        let ov = Seeded::splitmix64(11).uniform(o * v * q);
        let mut g = vec![0.0; o * o * v * v];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        g[at(i, j, a, b)] = (0..q)
                            .map(|p| ov[p + q * (a + v * i)] * ov[p + q * (b + v * j)])
                            .sum();
                    }
                }
            }
        }
        Self {
            t2: symmetric(5),
            blocks: [
                Seeded::splitmix64(13).uniform(o * o * q),
                Seeded::splitmix64(17).uniform(o * v * q),
                Seeded::splitmix64(19).uniform(v * v * q),
            ],
            fock: [
                Seeded::splitmix64(23).uniform(o * v),
                Seeded::splitmix64(29).uniform(v * o),
                Seeded::splitmix64(31).uniform(o * o),
                Seeded::splitmix64(37).uniform(v * v),
            ],
            ov,
            g,
        }
    }

    /// Every operand but `B_ov` and `(ia|jb)` times `s`.
    fn scaled(&self, s: f64) -> Self {
        let times = |x: &Vec<f64>| x.iter().map(|y| s * y).collect::<Vec<_>>();
        Self {
            t2: times(&self.t2),
            blocks: self.blocks.each_ref().map(times),
            fock: self.fock.each_ref().map(times),
            ov: self.ov.clone(),
            g: self.g.clone(),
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

/// The relative 2-norm of `got − want`.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    let diff: f64 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

/// The right phase's operands besides those at t: R2, the first-order
/// blocks `[oo, vo, vv]` and the first-order Fock blocks `[F̃ˣ_ov, F̃ˣ_vo,
/// F′ˣ_oo, F′ˣ_vv]`.
struct Along {
    r2: Vec<f64>,
    blocks: [Vec<f64>; 3],
    fock: [Vec<f64>; 4],
}

/// The residual phase's result, widest, on GPU 0 at `x`.
fn residual(budget: &Budget<'_>, gpu: &GpuResources, ring: &ForkStream, x: &AtT) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let stream = gpu.stream();
    let up = |y: &[f64]| upload(budget, 0, stream, y).unwrap();
    let phase = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let (t2, u, g) = (up(&x.t2), up(&u_of(&x.t2)), up(&x.g));
    let [oo, vo, _] = x.blocks.each_ref().map(|b| up(b));
    let ov = up(&x.ov);
    let [f_ov, f_vo, fp_oo, fp_vv] = x.fock.each_ref().map(|f| up(f));
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let mut out = budget.device::<f64>(0, phase.out_len());
    stream.fill(&mut out, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    let staging = (phase.run_share(
        Share {
            k: 0,
            n_gpus: 1,
            gpu,
            ring,
        },
        staging,
        Vv::Host(&x.blocks[2]),
        &Operands {
            t2: whole(&t2),
            u: whole(&u),
            g: whole(&g),
            oo: whole(&oo),
            ov: whole(&ov),
            vo: whole(&vo),
            f_ov: whole(&f_ov),
            f_vo: whole(&f_vo),
            fp_oo: whole(&fp_oo),
            fp_vv: whole(&fp_vv),
        },
        &mut scratch,
        &mut out,
    ))
    .unwrap();
    drop(staging);
    download(budget, 0, stream, &out).unwrap()
}

/// The right phase's result at `x` along `r`, `phase` dealt over the
/// first `n` of `gpus`, each share run in turn and gathered.
fn right(
    budget: &Budget<'_>,
    gpus: &[&GpuResources],
    (phase, n): (RightPhase, usize),
    x: &AtT,
    r: &Along,
) -> Vec<f64> {
    let ring = ForkStream::new(0);
    let mut shares = Vec::new();
    for (k, gpu) in gpus.iter().take(n).enumerate() {
        let stream = gpu.stream();
        let up = |y: &[f64]| upload(budget, k, stream, y).unwrap();
        let (t2, u, r2, g) = (up(&x.t2), up(&u_of(&x.t2)), up(&r.r2), up(&x.g));
        let [oo, vo, vv] = x.blocks.each_ref().map(|b| up(b));
        let [oox, vox, vvx] = r.blocks.each_ref().map(|b| up(b));
        let ov = up(&x.ov);
        let [f_ov, _, fp_oo, fp_vv] = x.fock.each_ref().map(|f| up(f));
        let [fx_ov, fx_vo, fpx_oo, fpx_vv] = r.fock.each_ref().map(|f| up(f));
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
            [Vv::Host(&x.blocks[2]), Vv::Host(&r.blocks[2])]
        };
        let staging = (phase.run_share(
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
                    t2: whole(&t2),
                    u: whole(&u),
                },
                g: whole(&g),
                blocks: Blocks {
                    oo: whole(&oo),
                    ov: whole(&ov),
                    vo: whole(&vo),
                },
                oo_x: whole(&oox),
                vo_x: whole(&vox),
                fx_ov: whole(&fx_ov),
                fx_vo: whole(&fx_vo),
                fpx_oo: whole(&fpx_oo),
                fpx_vv: whole(&fpx_vv),
            },
            AlongR2 {
                r2: whole(&r2),
                f_ov: whole(&f_ov),
                fp_oo: whole(&fp_oo),
                fp_vv: whole(&fp_vv),
            },
            &mut scratch,
            &mut out,
        ))
        .unwrap();
        drop(staging);
        shares.push(download(budget, k, stream, &out).unwrap());
    }
    let mut gathered = vec![f64::NAN; phase.out_len()];
    phase.gather(&shares, &mut gathered);
    gathered
}

/// The right phase along `R = t` scaled so each quadratic term is counted
/// once per factor, R2 = t2, the first-order blocks the dressed ones and
/// `F̃ˣ = F̃`, against the five-point derivative of the residual phase at
/// every operand but `B_ov` and `(ia|jb)` scaled by s, at the module
/// head's bar; and Φᴿ at R2 = t2 against the residual phase's Φ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_right_phase_at_t_is_the_residuals_derivative_along_its_scale() {
    let (q, o, v) = DIMS;
    let x = AtT::new();
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let ring = ForkStream::new(0);
    let stencil = [(2.0, -1.0), (1.5, 8.0), (0.5, -8.0), (0.0, 1.0)];
    let mut want = vec![0.0; o * o * v * v + o * v];
    for (s, weight) in stencil {
        let at_s = residual(&budget, &held, &ring, &x.scaled(s));
        for (w, y) in want.iter_mut().zip(&at_s) {
            *w += weight / 6.0 * y;
        }
    }
    let along = Along {
        r2: x.t2.clone(),
        blocks: x.blocks.clone(),
        fock: x.fock.clone(),
    };
    let phase = RightPhase::new(q, o, v, usize::MAX).unwrap();
    let got = right(&budget, &[&*held], (phase, 1), &x, &along);
    let split = o * o * v * v;
    let (doubles, singles) = (
        relative(&got[..split], &want[..split]),
        relative(&got[split..], &want[split..]),
    );
    println!("along R = t: Ŝˣ off by {doubles:.1e}, σ1 by {singles:.1e} relative");
    assert!(
        doubles <= 1e-11 && singles <= 1e-11,
        "{doubles:e} {singles:e}"
    );
    let largest = max_abs(&want);
    assert!(largest > 1.0, "the derivative is not trivial: {largest}");

    // Φᴿ at R2 = t2 against Φ.
    let stream = held.stream();
    let up = |y: &[f64]| upload(&budget, 0, stream, y).unwrap();
    let (t2, u, g) = (up(&x.t2), up(&u_of(&x.t2)), up(&x.g));
    let mut phis = Vec::new();
    for by_right in [false, true] {
        let mut vv = budget.device::<f64>(0, v * v);
        let mut oo = budget.device::<f64>(0, o * o);
        if by_right {
            let mut scratch = budget.device::<f64>(0, phase.device_len());
            phase
                .phi(&held, &g, &t2, &mut vv, &mut oo, &mut scratch)
                .unwrap();
        } else {
            let residual = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
            let mut scratch = budget.device::<f64>(0, residual.device_len());
            (residual.phi(&held, &g, &u, &mut vv, &mut oo, &mut scratch)).unwrap();
        }
        let mut phi = download(&budget, 0, stream, &vv).unwrap();
        phi.extend(download(&budget, 0, stream, &oo).unwrap());
        phis.push(phi);
    }
    let miss = relative(&phis[1], &phis[0]);
    println!("Φᴿ at R2 = t2: off Φ by {miss:.1e} relative");
    assert!(miss <= 1e-13, "{miss:e}");
}

/// Every placement's Ŝˣ and σ1 at a seeded R2, first-order blocks and
/// first-order Fock blocks against the widest one-GPU run, at the module
/// head's bar: blocks of two orbitals (a ragged last one) and of one, both
/// virtual slabs streamed a row and two rows at a time, in place, and the
/// widest and the narrowest dealt over two logical GPUs of one card. Every
/// scratch and result starts as NaN bytes, so a task that read what it
/// did not write, or a row taken from the wrong GPU's result, fails.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_placement_matches_the_widest_run() {
    let (q, o, v) = DIMS;
    let x = AtT::new();
    let along = Along {
        r2: symmetric(41),
        blocks: [
            Seeded::splitmix64(43).uniform(o * o * q),
            Seeded::splitmix64(47).uniform(o * v * q),
            Seeded::splitmix64(53).uniform(v * v * q),
        ],
        fock: [
            Seeded::splitmix64(59).uniform(o * v),
            Seeded::splitmix64(61).uniform(v * o),
            Seeded::splitmix64(67).uniform(o * o),
            Seeded::splitmix64(71).uniform(v * v),
        ],
    };
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let guards: Vec<&GpuResources> = held.iter().map(|h| &**h).collect();
    let widest = RightPhase::new(q, o, v, usize::MAX).unwrap();
    assert!(widest.width() == o && widest.vir_width() == v);
    let reference = right(&budget, &guards, (widest, 1), &x, &along);
    assert!(reference.iter().all(|y| y.is_finite()));

    let cut = |w, nv| RightPhase::new(q, o, v, RightPhase::bytes(q, o, v, w, nv)).unwrap();
    let in_place = |w| RightPhase::in_place(q, o, v, RightPhase::bytes(q, o, v, w, 0)).unwrap();
    let placements = [
        (cut(2, v), 1, (2, v)),
        (cut(1, v), 1, (1, v)),
        (cut(1, 1), 1, (1, 1)),
        (cut(1, 2), 1, (1, 2)),
        (in_place(2), 1, (2, 0)),
        (widest, 2, (o, v)),
        (cut(1, 1), 2, (1, 1)),
        (in_place(1), 2, (1, 0)),
    ];
    for (phase, n, (w, nv)) in placements {
        assert_eq!(
            (phase.width(), phase.vir_width()),
            (w, nv),
            "the grant's cut"
        );
        let got = right(&budget, &guards, (phase, n), &x, &along);
        let miss = relative(&got, &reference);
        println!("width {w}, {nv} virtual rows, {n} GPU(s): off the widest by {miss:.1e}");
        assert!(
            miss <= 1e-12,
            "width {w}, {nv} virtual rows, {n} GPU(s): {miss:e}"
        );
    }
}

/// Φᴿ's `(vv, oo)` blocks at `(ia|jb)` and R2 on `held`, down, of a phase
/// cut whole: its widths are the active and the virtual counts.
fn phi_r(
    phase: &RightPhase,
    budget: &Budget<'_>,
    held: &GpuResources,
    d_g: &impl DeviceSlice<f64>,
    d_r2: &impl DeviceSlice<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let (o, v) = (phase.width(), phase.vir_width());
    let stream = held.stream();
    let (mut d_phi_vv, mut d_phi_oo) = (
        budget.device::<f64>(0, v * v),
        budget.device::<f64>(0, o * o),
    );
    (phase.phi(held, d_g, d_r2, &mut d_phi_vv, &mut d_phi_oo, scratch)).unwrap();
    (
        download(budget, 0, stream, &d_phi_vv).unwrap(),
        download(budget, 0, stream, &d_phi_oo).unwrap(),
    )
}

/// The phase in one share on `held` and `ring` from buffers of NaN bytes,
/// then σ on the card over a zero ladder, down.
fn sigma_of(
    phase: &RightPhase,
    budget: &Budget<'_>,
    held: &GpuResources,
    ring: &ForkStream,
    from: &Sources<'_>,
    along: AlongR2<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Vec<f64> {
    let (stream, len2) = (held.stream(), along.r2.len());
    let mut out = budget.device::<f64>(0, phase.out_len());
    stream.fill(&mut out, 0xFF).unwrap();
    stream.fill(scratch, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    let share = Share {
        k: 0,
        n_gpus: 1,
        gpu: held,
        ring,
    };
    let staging = (phase.run_share(share, staging, from, along, scratch, &mut out)).unwrap();
    drop(staging);
    let mut sigma = budget.device::<f64>(0, phase.out_len());
    stream.fill(&mut sigma, 0xFF).unwrap();
    stream.zero(&mut part_mut(&mut sigma, 0, len2)).unwrap();
    let mut swap = budget.device::<f64>(0, len2);
    phase.sum(held, &out, &mut swap, &mut sigma).unwrap();
    download(budget, 0, stream, &sigma).unwrap()
}

/// The bar, relative.
const BAR: f64 = 1e-10;

/// The dense script's frozen-core water: σ1 and `P Ŝˣ` against the
/// JSON's `sigma1` and `rest` at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_right_phase_matches_the_dense_scripts() {
    let case = case();
    let (f, o, v, q) = dims(&case);
    let n = f + o + v;
    let store = store();
    let eps = flat(&case["arrays"]["eps"]["values"]);
    let t1 = flat(&case["arrays"]["t1"]["values"]);
    let t2 = flat(&case["arrays"]["t2"]);
    assert_eq!(t2.len(), o * o * v * v);
    let (r1, r2) = probes(o, v);

    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let stream = held.stream();

    // The dress at t1 and the first-order dress along R1; F̃ and F̃ˣ.
    let orbitals = OrbitalCounts {
        n_frz: f,
        n_act: o,
        n_vir: v,
    };
    let dress_phase = DressPhase::new(q, orbitals, usize::MAX).unwrap();
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    let on = (&budget, &*held, &ring);
    let at_t = dress(&dress_phase, on, store, &t1, None);
    let along = dress(&dress_phase, on, store, &t1, Some(&r1));
    let mut fock = vec![f64::NAN; n * n];
    dress_phase.fock(&eps, &t1, &at_t[4], &mut fock);
    let mut fock_x = vec![f64::NAN; n * n];
    dress_phase.first_order_fock(&fock, &r1, &along[4], &mut fock_x);

    // u, (ia|jb), Φ and the Fock blocks on the host, as the `ccsd` step's
    // turn has them.
    let (u, g, [f_ov, fp_oo, fp_vv]) = turn_blocks((f, o, v, q), &t2, &at_t[2], &fock);

    let up = |x: &[f64]| upload(&budget, 0, stream, x).unwrap();
    let (d_t2, d_u, d_r2, d_g) = (up(&t2), up(&u), up(&r2), up(&g));
    let (d_oo, d_ov, d_vo) = (up(&at_t[0]), up(&at_t[2]), up(&at_t[1]));
    let (d_oox, d_vox) = (up(&along[0]), up(&along[1]));
    let (d_f_ov, d_fp_oo, d_fp_vv) = (up(&f_ov), up(&fp_oo), up(&fp_vv));

    // Φᴿ on the card, then F′ˣ = F̃ˣ ∓ Φᴿ.
    let phase = RightPhase::new(q, o, v, usize::MAX).unwrap();
    assert!(phase.width() == o && phase.vir_width() == v);
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let (phi_r_vv, phi_r_oo) = phi_r(&phase, &budget, &held, &d_g, &d_r2, &mut scratch);
    let [fx_ov, fx_vo, fpx_oo, fpx_vv] = fock_blocks((f, o, v), &fock_x, &phi_r_oo, &phi_r_vv);
    let (d_fx_ov, d_fx_vo, d_fpx_oo, d_fpx_vv) = (up(&fx_ov), up(&fx_vo), up(&fpx_oo), up(&fpx_vv));

    // The phase in one share, then σ on the card over a zero ladder.
    let sigma = sigma_of(
        &phase,
        &budget,
        &held,
        &ring,
        &Sources {
            vv: [Vv::Host(&at_t[3]), Vv::Host(&along[3])],
            t: Doubles {
                t2: whole(&d_t2),
                u: whole(&d_u),
            },
            g: whole(&d_g),
            blocks: Blocks {
                oo: whole(&d_oo),
                ov: whole(&d_ov),
                vo: whole(&d_vo),
            },
            oo_x: whole(&d_oox),
            vo_x: whole(&d_vox),
            fx_ov: whole(&d_fx_ov),
            fx_vo: whole(&d_fx_vo),
            fpx_oo: whole(&d_fpx_oo),
            fpx_vv: whole(&d_fpx_vv),
        },
        AlongR2 {
            r2: whole(&d_r2),
            f_ov: whole(&d_f_ov),
            fp_oo: whole(&d_fp_oo),
            fp_vv: whole(&d_fp_vv),
        },
        &mut scratch,
    );
    let (rest, sigma1) = sigma.split_at(t2.len());

    let right = &case["arrays"]["at_probes"]["right"];
    let want = flat(&right["sigma1"]["values"]);
    let diff: f64 = (sigma1.iter().zip(&want))
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    let miss1 = (diff / norm).sqrt();
    let misses2 = misses(rest, &right["rest"]);
    println!(
        "σ1: {miss1:.1e} relative; P Ŝˣ: norm, largest, probe off by {:.1e} {:.1e} {:.1e} relative",
        misses2[0], misses2[1], misses2[2]
    );
    assert!(miss1 <= BAR, "σ1: {miss1:e}");
    let worst = misses2.iter().fold(0.0, |m: f64, x| m.max(*x));
    assert!(worst <= BAR, "P Ŝˣ: {worst:e}");
}
