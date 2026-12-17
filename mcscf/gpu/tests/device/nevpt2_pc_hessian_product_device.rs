//! `fb_mcscf::nevpt2::hessian_product::pc_hessian_product` (tier 4, #3358;
//! `docs/nevpt2_hessian.md`, "The Hessian-vector product"): PC's product of
//! E_corr + Φ in (h, B, c) at fixed multipliers z (seeded on the host,
//! symmetric over the core–core and virtual–virtual pairs, as z^c is laid
//! out), #3355's three checks with PC's adjoint and energy in SC's places,
//! at the same bars. The case is `nevpt2_hessian_product_device.rs`'s, not
//! `n2_ccpvdz_cas44_casscf_df`: that golden commits no C, h_AO, AO B, B_cc
//! or B_vv, so E(h, B, c) and X cannot be built on it (the issue's "Note
//! from the split of #3355"). It is `casscf_fock.json`'s water, cc-pVDZ /
//! cc-pVDZ-JKFIT, CAS(4,4), all-electron, at `nevpt2_adjoint_device.rs`'s
//! mixed point (`common::water::Water`, `MIXED_SEEDS` [777, 778]), h and B
//! carried to the mixed C on the host, the root `fb_ci`'s solver's with its
//! sign fixed on the host, PC at `common::water::PC_FLOOR`, 1e-5: at the
//! default 1e-10 three classes keep near-null modes a move of the root
//! lifts linearly, and E_corr is near a pole along the CI there (the
//! helper's doc), so no difference of it converges.
//!
//! Along three directions, (ḣ, Ḃ, 0), (0, 0, ċ) and (ḣ, Ḃ, ċ), each ċ a
//! unit singlet orthogonal to the root plus 0.3 c (so the projection has a
//! share along c to take off), against the committed reference
//! (`tests/data/nevpt2_pc_hessian_product_device_fd.json`, the generator
//! below), taken of the Rayleigh-normalized functional F = (E_corr +
//! Φ)(h, B, c / |c|) along the straight line:
//!
//! - **Line 1**: each of ḣ̄, Λ̇, ẏ, Ẋ and Ȧ against the five-point
//!   difference of PC's adjoint plus Φ's at ĉ (`sc_adjoint` over PC's walk
//!   at the floor, then `zc::adjoint`; ẏ F's c-gradient P(ĉ) y(ĉ) / |c|; X
//!   = 2 h h̄ + 2 B Λ and A = X − Xᵀ on the host at each shifted point),
//!   at h = `TAKEN.h` = 2⁻¹⁴: ḣ̄, ẏ, Ẋ and Ȧ whole, Λ̇ at `SAMPLES`
//!   elements seeded on the host and in one contraction with a fixed
//!   random weight, each within `DIFFERENCE` = 1e-7 of its output's
//!   largest element, the contraction within 1e-7 of its term scale.
//! - **Line 2**: ⟨t_a, product(t_b)⟩ against ⟨t_b, product(t_a)⟩ over every
//!   pair, within 1e-9 of the pairings' term scale.
//! - **Line 3**: ½ ⟨t, product(t)⟩ against half the committed seven-point
//!   second difference of F along t at h = `ENERGY_H` = 2⁻¹², within 1e-7
//!   of |E_corr|.
//!
//! The guard is the eight class energies and Φ, within 1e-9. The
//! generator prints its half-step ladders, the bars' measure of the
//! difference's own error.
//!
//! In the same run, with no reference: **the floor that drops no mode**
//! (acceptance line 2). The product at a floor of 0, the energy's
//! round-off cut, against the product at the default 1e-10, every class's
//! dropped count the same at both (asserted), each field within 1e-12 of
//! its largest element; and the lifts: per direction eight, Sijrs's
//! nothing, and along (ḣ, Ḃ, 0), which moves no metric, nothing at all.
//!
//! **Backend independence.** Every input the checks read is built on the
//! host from the committed JSON and fixed seeds; the root differs between
//! cards by its solver's 1e-12 residual alone, which the guard bounds.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::sc_adjoint;
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::pc_lift::Lift;
use fb_mcscf::nevpt2::sc::Class;
use fb_mcscf::nevpt2::zc;

use crate::common;

use common::fd;
use common::water::{self, BATCH, Cas, Contraction, EriS, PC_FLOOR, Run, Shared};

const TEST: &str = "nevpt2_pc_hessian_product_device";
/// The step, the samples' seed and the directions' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_061_035_156_25,
    seed: 33_580,
    directions: [33_581, 33_582],
};
/// The step of the energies' seven-point second difference,
/// `(2 E(±3h) − 27 E(±2h) + 270 E(±h) − 490 E(0)) / 180 h²`.
const ENERGY_H: f64 = 0.000_244_140_625;
/// The directions: (ḣ, Ḃ, 0), (0, 0, ċ) and (ḣ, Ḃ, ċ).
const K: usize = 3;
/// Λ̇'s elements the reference holds, of each direction.
const SAMPLES: usize = 256;
/// Each tangent against the difference, of its output's largest element.
const DIFFERENCE: f64 = 1e-7;
/// The product's symmetry, relative to the pairings' term scale.
const SYMMETRIC: f64 = 1e-9;
/// The guard, absolute.
const GUARD: f64 = 1e-9;
/// The default floor, `[hessian] pc_floor`'s.
const DEFAULT_FLOOR: f64 = 1e-10;
/// The product at a floor that drops no more modes than the default's,
/// against the default's, of each field's largest element.
const SAME_CUT: f64 = 1e-12;

/// The bus's extra: whether to take the difference.
type Write = bool;

/// What the probe saw.
#[derive(Default)]
struct Got {
    energies: Vec<f64>,
    e_corr: f64,
    phi: f64,
    hd: Vec<f64>,
    bd: Vec<f64>,
    cd: Vec<f64>,
    /// The product at [`PC_FLOOR`], field by field over the directions.
    product: Vec<f64>,
    lifts: Vec<[Lift; 8]>,
    /// The product at the default floor and at 0, and each one's dropped
    /// counts.
    default: (Vec<f64>, Vec<usize>),
    zero: (Vec<f64>, Vec<usize>),
    /// The generator's: each direction's difference at its steps and at
    /// half of them.
    difference: Vec<Vec<f64>>,
    half: Vec<Vec<f64>>,
}

struct Bufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    /// The generator's: a shifted c, sc_adjoint's arrays and bars, its
    /// adjoint and 𝒲.
    c_s: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pool: HeldPool,
}

struct ProbeOutput {
    cas: Cas,
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// splitmix64's stream from `seed`.
fn stream(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Λ's sampled elements, seeded on the host.
fn samples(len: usize) -> Vec<usize> {
    let mut next = stream(TAKEN.seed);
    (0..SAMPLES)
        .map(|_| (next() % len as u64) as usize)
        .collect()
}

/// Λ's fixed weight.
fn weight(len: usize) -> Vec<f64> {
    fd::direction(TAKEN.seed + 1, len)
}

/// Λ's samples, its contraction with the weight and that's term scale.
fn sampled(lambda: &[f64]) -> (Vec<f64>, f64, f64) {
    let w = weight(lambda.len());
    (
        samples(lambda.len()).iter().map(|&i| lambda[i]).collect(),
        lambda.iter().zip(&w).map(|(a, b)| a * b).sum(),
        lambda.iter().zip(&w).map(|(a, b)| (a * b).abs()).sum(),
    )
}

/// X = 2 h h̄ + 2 Σ_L B^L Λ_L on the host, column-major `m²` (X_xy at
/// `x + m y`), h and h̄ `[p][q]`, B and Λ `[p][q][Q]`; and A = X − Xᵀ.
fn host_source(
    (h, h_bar): (&[f64], &[f64]),
    (b, lambda): (&[f64], &[f64]),
    (m, q): (usize, usize),
) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; m * m];
    for xx in 0..m {
        for y in 0..m {
            let mut v = 0.0;
            for r in 0..m {
                v += h[xx * m + r] * h_bar[r * m + y];
                let (br, lr) = (q * (r + m * xx), q * (y + m * r));
                v += (0..q).map(|l| b[br + l] * lambda[lr + l]).sum::<f64>();
            }
            x[xx + m * y] = 2.0 * v;
        }
    }
    let a = (0..m * m).map(|k| x[k] - x[(k % m) * m + k / m]).collect();
    (x, a)
}

/// The fixed multipliers z on the host: symmetric, over the core–core and
/// the virtual–virtual pairs off the diagonal, 0.05 in scale.
fn multipliers(m: usize, nc: usize, v0: usize) -> Vec<f64> {
    let r = fd::direction(TAKEN.seed + 30, m * m);
    let mut z = vec![0.0; m * m];
    for p in 0..m {
        for qq in 0..p {
            if (p < nc && qq < nc) || (p >= v0 && qq >= v0) {
                let v = 0.05 * m as f64 * r[p * m + qq];
                z[p * m + qq] = v;
                z[qq * m + p] = v;
            }
        }
    }
    z
}

/// Direction `seed`'s ḣ (symmetric `m²`) and Ḃ (each Ḃ_L symmetric in its
/// orbital pair, `[p][r][Q]`), each of unit norm.
fn direction(seed: u64, m: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
    let h = fd::direction(seed * 100, m * m);
    let b = fd::direction(seed * 100 + 1, m * m * q);
    let h: Vec<f64> = (0..m * m)
        .map(|k| 0.5 * (h[k] + h[(k % m) * m + k / m]))
        .collect();
    let b: Vec<f64> = (0..m * m * q)
        .map(|k| {
            let (p, r, l) = (k / (m * q), (k / q) % m, k % q);
            0.5 * (b[k] + b[(r * m + p) * q + l])
        })
        .collect();
    let unit = |v: Vec<f64>| {
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.into_iter().map(|x| x / n).collect::<Vec<f64>>()
    };
    (unit(h), unit(b))
}

/// A CI direction from `seed`: a singlet, orthogonal to the root `c`, of
/// unit norm, plus 0.3 c.
fn ci_direction(s: &Shared<Write>, c: &[f64], seed: u64) -> Vec<f64> {
    let mut u = common::singlet(&s.alpha, &s.beta, &fd::direction(seed, s.dim()));
    let along: f64 = u.iter().zip(c).map(|(u, c)| u * c).sum();
    u.iter_mut().zip(c).for_each(|(u, c)| *u -= along * c);
    let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    u.iter().zip(c).map(|(u, c)| u / norm + 0.3 * c).collect()
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    at: usize,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let e = held
        .gpu(0)
        .stream()
        .download(e, &part(device, at, len))?
        .sync()?;
    let got = e[..len].to_vec();
    *end = Some(e);
    Ok(got)
}

fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let mut e = end.take().expect("the host end is home");
    e[..host.len()].copy_from_slice(host);
    let e = held
        .gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), e)?
        .sync()?;
    *end = Some(e);
    Ok(())
}

/// The root down, its sign fixed on the host: its largest element
/// positive.
fn root(
    held: &mut Held<'_>,
    vector: &impl DeviceSlice<f64>,
    dim: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let mut c = download(held, vector, 0, dim, end)?;
    let top = (0..dim)
        .max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs()))
        .unwrap_or(0);
    if c[top] < 0.0 {
        c.iter_mut().for_each(|x| *x = -*x);
    }
    Ok(c)
}

impl Step<Run<ProbeOutput, Write>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Write>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Write>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Write>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Write>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Write>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (need, host, work) = pc_hessian_product_scratch(&f, &spans, K, (BATCH, s.lwork))?;
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(ProbeOutput {
            cas,
            scratch: Some(scratch),
            bufs: Bufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * dim),
                z: dev(m2),
                product: dev(K * product_len(&f, dim)),
                c_s: dev(dim),
                arrays: dev(f.arrays_len()),
                bars: dev(f.arrays_len()),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(dim),
                w_act: dev(f.counts.act.pow(2)),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(K * product_len(&f, dim)))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pool: HeldPool::new(
                    pc_hessian_product_pool(&f.counts, 1)
                        .map(|len| budget.heap(len))
                        .collect(),
                ),
            },
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Write>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let w = &s.water;
        let (b_rows, _) = manager.b_whole()?;
        let host_b = water::host_b_mo(&s.dims, &s.basis, &b_rows, &w.c, m);
        let host_h = water::host_h_mo(n, &w.h, &w.c, m);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let c = root(held, &p.vector, dim, &mut bufs.host)?;
            upload(held, &c, &mut bufs.vector, &mut bufs.host)?;
            upload(held, &host_h, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, &host_b, &mut bufs.b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let zs = multipliers(m, nc, nc + f.counts.act);
            upload(held, &zs, &mut bufs.z, &mut bufs.host)?;
            let (h0, b0) = direction(TAKEN.directions[0], m, q);
            let (h2, b2) = direction(TAKEN.directions[1], m, q);
            got.hd = [h0, vec![0.0; m2], h2].concat();
            got.bd = [b0, vec![0.0; qm2], b2].concat();
            got.cd = [
                vec![0.0; dim],
                ci_direction(s, &c, TAKEN.seed + 41),
                ci_direction(s, &c, TAKEN.seed + 43),
            ]
            .concat();
            upload(held, &got.hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(held, &got.bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(held, &got.cd, &mut bufs.c_dot, &mut bufs.host)?;

            let len = K * product_len(&f, dim);
            let mut product = |held: &mut Held<'_>, floor: f64| -> Result<_> {
                let result = pc_hessian_product(
                    held.gpu(0),
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    (&mut *p.spare, p.sets),
                    part(&bufs.vector, 0, dim),
                    part(&bufs.z, 0, m2),
                    (BATCH, floor, s.lwork),
                    (
                        part(&bufs.h_dot, 0, K * m2),
                        part(&bufs.b_dot, 0, K * qm2),
                        part(&bufs.c_dot, 0, K * dim),
                    ),
                    &mut part_mut(&mut bufs.product, 0, len),
                    (
                        &mut bufs.host,
                        &mut bufs.host_info,
                        &mut bufs.work,
                        &bufs.pool,
                    ),
                    &mut scratch,
                    &mut bufs.info,
                )?;
                let values = download(held, &bufs.product, 0, len, &mut bufs.host)?;
                Ok((result, values))
            };
            let (result, values) = product(held, PC_FLOOR)?;
            got.energies = result.energies.classes.iter().map(|c| c.energy).collect();
            got.e_corr = result.energies.total;
            got.phi = result.phi;
            got.lifts = result.lifts;
            got.product = values;
            if !s.extra {
                for (floor, into) in [(DEFAULT_FLOOR, &mut got.default), (0.0, &mut got.zero)] {
                    let (result, values) = product(held, floor)?;
                    let dropped = result.energies.classes.iter().map(|c| c.dropped);
                    *into = (values, dropped.collect());
                }
                return Ok(());
            }

            // The generator: F = (E_corr + Φ)(h, B, c / |c|), its adjoint
            // (h̄, Λ, P(ĉ) y(ĉ) / |c|, X, A) at (h + o ḣ, B + o Ḃ, c + o ċ).
            let (hd, bd, cd) = (&got.hd, &got.bd, &got.cd);
            let mut at = |held: &mut Held<'_>, k: usize, o: f64| -> Result<(f64, Vec<f64>)> {
                let hs: Vec<f64> = (0..m2).map(|i| host_h[i] + o * hd[k * m2 + i]).collect();
                let bs: Vec<f64> = (0..qm2).map(|i| host_b[i] + o * bd[k * qm2 + i]).collect();
                let cs: Vec<f64> = (0..dim).map(|i| c[i] + o * cd[k * dim + i]).collect();
                let norm = cs.iter().map(|x| x * x).sum::<f64>().sqrt();
                let unit: Vec<f64> = cs.iter().map(|x| x / norm).collect();
                upload(held, &hs, &mut bufs.h_mo, &mut bufs.host)?;
                upload(held, &bs, &mut bufs.b_mo, &mut bufs.host)?;
                upload(held, &unit, &mut bufs.c_s, &mut bufs.host)?;
                let gpu = held.gpu(0);
                let (energies, _) = sc_adjoint(
                    gpu,
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    p.sets,
                    (&part(&bufs.c_s, 0, dim), Parity::None),
                    |x, bars, lambda, host, scratch| {
                        water::walk(
                            Contraction::Pc,
                            gpu,
                            &f,
                            x,
                            bars,
                            lambda,
                            host,
                            scratch,
                            (&mut bufs.host_info, &mut bufs.info),
                        )
                    },
                    (&mut bufs.arrays, &mut bufs.bars),
                    (
                        &mut part_mut(&mut bufs.h_bar, 0, m2),
                        &mut part_mut(&mut bufs.lambda, 0, qm2),
                        &mut part_mut(&mut bufs.y, 0, dim),
                    ),
                    &mut bufs.host,
                    &mut scratch,
                )?;
                let phi = zc::adjoint(
                    gpu,
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    (&mut *p.spare, p.sets),
                    (&[1.0], part(&bufs.c_s, 0, dim)),
                    part(&bufs.z, 0, m2),
                    (
                        &mut part_mut(&mut bufs.h_bar, 0, m2),
                        &mut part_mut(&mut bufs.lambda, 0, qm2),
                        &mut part_mut(&mut bufs.y, 0, dim),
                        &mut bufs.w_act,
                    ),
                    (&mut bufs.host, &mut bufs.work),
                    &mut scratch,
                )?;
                let h_bar = download(held, &bufs.h_bar, 0, m2, &mut bufs.host)?;
                let lambda = download(held, &bufs.lambda, 0, qm2, &mut bufs.host)?;
                let y = download(held, &bufs.y, 0, dim, &mut bufs.host)?;
                let cy: f64 = unit.iter().zip(&y).map(|(a, b)| a * b).sum();
                let (x, a) = host_source((&hs, &h_bar), (&bs, &lambda), (m, q));
                let (samples, contraction, _) = sampled(&lambda);
                let mut v = h_bar;
                v.extend(y.iter().zip(&unit).map(|(y, u)| (y - cy * u) / norm));
                v.extend(samples);
                v.push(contraction);
                v.extend(x);
                v.extend(a);
                Ok((energies.total + phi, v))
            };
            let (e0, _) = at(held, 0, 0.0)?;
            for (step, e_step, into) in [(TAKEN.h, ENERGY_H, 0), (TAKEN.h / 2.0, ENERGY_H / 2.0, 1)]
            {
                for k in 0..K {
                    let mut d: Vec<f64> = Vec::new();
                    for (o, wt) in [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)] {
                        let (_, v) = at(held, k, o * step)?;
                        d.resize(v.len(), 0.0);
                        for (d, x) in d.iter_mut().zip(v) {
                            *d += wt * x / (12.0 * step);
                        }
                    }
                    let mut second = -490.0 * e0;
                    for (o, wt) in [
                        (-3.0, 2.0),
                        (-2.0, -27.0),
                        (-1.0, 270.0),
                        (1.0, 270.0),
                        (2.0, -27.0),
                        (3.0, 2.0),
                    ] {
                        second += wt * at(held, k, o * e_step)?.0;
                    }
                    d.push(second / (180.0 * e_step * e_step));
                    match into {
                        0 => got.difference.push(d),
                        _ => got.half.push(d),
                    }
                }
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The guard: the class energies and Φ.
fn guard(got: &Got) -> Vec<f64> {
    let mut v = got.energies.clone();
    v.push(got.phi);
    v
}

/// The product's five fields over the directions, `(name, start, len a
/// direction)`.
fn fields(m2: usize, qm2: usize, dim: usize) -> [(&'static str, usize, usize); 5] {
    [
        ("h̄", 0, m2),
        ("Λ", K * m2, qm2),
        ("y", K * (m2 + qm2), dim),
        ("X", K * (m2 + qm2 + dim), m2),
        ("A", K * (2 * m2 + qm2 + dim), m2),
    ]
}

/// ⟨t_a, product(t_b)⟩ over (h, B, c), and its term scale.
fn pairing(got: &Got, (a, b): (usize, usize), (m2, qm2, dim): (usize, usize, usize)) -> (f64, f64) {
    let [(_, h0, _), (_, l0, _), (_, y0, _), ..] = fields(m2, qm2, dim);
    let (mut value, mut scale) = (0.0, 0.0);
    for (t, at, n) in [(&got.hd, h0, m2), (&got.bd, l0, qm2), (&got.cd, y0, dim)] {
        let p = &got.product[at + b * n..at + (b + 1) * n];
        for (x, y) in t[a * n..(a + 1) * n].iter().zip(p) {
            value += x * y;
            scale += (x * y).abs();
        }
    }
    (value, scale)
}

/// Every check, over one run (the module's doc).
///
/// Slow (#4148): `nevpt2_pc_hvp_walk_device.rs`'s `the_whole_walk_is_symmetric` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pcs_product_is_the_difference_of_its_adjoint_and_symmetric() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(Probe, false);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let f = s.functional();
    let (m2, qm2, dim) = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    let reference = fd::read(TEST, &TAKEN, "pc");
    let moved = fd::guard(TEST, &reference, &guard(got), GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    assert_eq!(reference.difference.len(), K, "a difference a direction");
    let [h, l, y, x, a] = fields(m2, qm2, dim);
    for k in 0..K {
        let d = &reference.difference[k];
        let of = |(_, at, n): (&str, usize, usize)| &got.product[at + k * n..at + (k + 1) * n];
        let (samples, contraction, scale) = sampled(of(l));
        let x0 = m2 + dim + SAMPLES + 1;
        // Line 1: each field against the difference.
        let parts = [
            ("h̄", of(h).to_vec(), &d[..m2], largest(of(h))),
            ("y", of(y).to_vec(), &d[m2..m2 + dim], largest(of(y))),
            (
                "Λ",
                samples,
                &d[m2 + dim..m2 + dim + SAMPLES],
                largest(of(l)),
            ),
            ("X", of(x).to_vec(), &d[x0..x0 + m2], largest(of(x))),
            (
                "A",
                of(a).to_vec(),
                &d[x0 + m2..x0 + 2 * m2],
                largest(of(a)),
            ),
        ];
        for (what, analytic, difference, largest) in parts {
            let off = worst(&analytic, difference);
            println!(
                "direction {k}: {what}'s tangent off the difference by {off:.2e} of its largest \
                 {largest:.3e} ({:.1e})",
                off / largest
            );
            assert!(
                off <= DIFFERENCE * largest,
                "direction {k}: {what}'s tangent is {off:e} off the difference, past {:e}",
                DIFFERENCE * largest
            );
        }
        let off = (contraction - d[m2 + dim + SAMPLES]).abs();
        println!(
            "direction {k}: Λ's contraction {contraction:.6e} off by {off:.2e} of {scale:.3e}"
        );
        assert!(
            off <= DIFFERENCE * scale,
            "direction {k}: Λ's contraction is {off:e} off, past {:e}",
            DIFFERENCE * scale
        );
        // Line 3: ½ ⟨t, product(t)⟩ against ½ F's second difference.
        let (quad, _) = pairing(got, (k, k), (m2, qm2, dim));
        let second = d[d.len() - 1];
        let off = 0.5 * (quad - second).abs();
        let bar = DIFFERENCE * got.e_corr.abs();
        println!(
            "direction {k}: ½ ⟨t, Ht⟩ {:.10e} off ½ the second difference by {off:.2e} (bar \
             {bar:.2e})",
            0.5 * quad
        );
        assert!(
            off <= bar,
            "direction {k}: ½ ⟨t, Ht⟩ is {off:e} off, past {bar:e}"
        );
    }
    // Line 2: symmetric over every pair.
    for a in 0..K {
        for b in a + 1..K {
            let (ab, s_ab) = pairing(got, (a, b), (m2, qm2, dim));
            let (ba, s_ba) = pairing(got, (b, a), (m2, qm2, dim));
            let scale = s_ab.max(s_ba);
            let off = (ab - ba).abs();
            println!(
                "pair ({a}, {b}): ⟨t_a, Ht_b⟩ {ab:.10e} against {ba:.10e}, off by {off:.1e} of \
                 {scale:.3e}"
            );
            assert!(
                off <= SYMMETRIC * scale,
                "pair ({a}, {b}): asymmetric by {off:e}, past {:e}",
                SYMMETRIC * scale
            );
        }
    }
    // The lifts: eight a direction, Sijrs's none, and none along (ḣ, Ḃ, 0).
    assert_eq!(got.lifts.len(), K, "the lifts of every direction");
    for (k, lifts) in got.lifts.iter().enumerate() {
        println!("direction {k}: lifts {lifts:?}");
        let sijrs = Class::ALL.iter().position(|&c| c == Class::Sijrs);
        let sijrs = lifts[sijrs.expect("Sijrs is a class")];
        assert!(
            sijrs.lift == 0.0 && sijrs.step.is_infinite(),
            "Sijrs lifts {sijrs:?}"
        );
    }
    for lift in &got.lifts[0] {
        assert!(
            lift.lift == 0.0 && lift.step.is_infinite(),
            "(ḣ, Ḃ, 0) moves no metric, and lifts {lift:?}"
        );
    }
    // Acceptance line 2: at a floor that drops no mode the default's does
    // not, the product is the default's.
    let ((default, kept), (zero, kept_zero)) = (&got.default, &got.zero);
    println!("dropped at {DEFAULT_FLOOR:e}: {kept:?}; at 0: {kept_zero:?}");
    assert_eq!(kept, kept_zero, "the floor 0 drops what the default does");
    for (what, at, n) in fields(m2, qm2, dim) {
        let (d, z) = (&default[at..at + K * n], &zero[at..at + K * n]);
        let (off, scale) = (worst(d, z), largest(d));
        println!("{what}: at the floor 0 off the default's by {off:.1e} of {scale:.3e}");
        assert!(
            off <= SAME_CUT * scale,
            "{what}: at the floor 0 {off:e} off the default's, past {:e}",
            SAME_CUT * scale
        );
    }
}

/// The generator: the five-point difference of PC's adjoint plus Φ's, and
/// of X and A, along each direction at `TAKEN.h`, and the energy's
/// seven-point second difference at `ENERGY_H`, each ladder against half
/// its step printed, and the guard's quantity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let plan = water::run(Probe, true);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let f = s.functional();
    let (m2, qm2, dim) = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    let x0 = m2 + dim + SAMPLES + 1;
    for k in 0..K {
        let (d, half) = (&got.difference[k], &got.half[k]);
        let of = |at: usize, n: usize| &got.product[at + k * n..at + (k + 1) * n];
        let [h, _, y, x, a] = fields(m2, qm2, dim);
        for (what, range, scale) in [
            ("h̄", 0..m2, largest(of(h.1, h.2))),
            ("y", m2..m2 + dim, largest(of(y.1, y.2))),
            ("Λ", m2 + dim..x0, largest(&d[m2 + dim..x0])),
            ("X", x0..x0 + m2, largest(of(x.1, x.2))),
            ("A", x0 + m2..x0 + 2 * m2, largest(of(a.1, a.2))),
        ] {
            println!(
                "direction {k}: {what}'s ladder moves by {:.2e} of {scale:.3e} from h to h / 2",
                worst(&d[range.clone()], &half[range])
            );
        }
        let n = d.len() - 1;
        println!(
            "direction {k}: F's second difference {:.10e}, its ladder by {:.2e}",
            d[n],
            (d[n] - half[n]).abs()
        );
    }
    let mut cases = BTreeMap::new();
    cases.insert(
        "pc".to_owned(),
        fd::Case {
            value: guard(got),
            difference: got.difference.clone(),
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
