//! PC-QD's Schur lift on every model state (`docs/nevpt2_hessian.md`,
//! "PC"): `fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_lifts`, the
//! kept refusal of `pc_effective_hamiltonian_hvp` and the lifts, on GPU 0
//! (tier 4) at `hcn_sto3g`'s reference point (`nevpt2_pc_lift_device.rs`'s:
//! CAS(4,4), linear, Sir's two null modes by symmetry), and
//! `pc_lift::schur_overlap` and `PcQdLifts::refused` on constructed cases.
//!
//! The model set is built on the host: c_0 the root, c_1 the normalized
//! totally symmetric singlet `P Σ h_pq E_pq c_0` (h the point's active
//! `h1eff`), Gram–Schmidt twice, to round-off. The directions are
//! `nevpt2_pc_lift_device.rs`'s two, each projected off c_0 and c_1 and
//! normalized; every entry's tangent is `Γ(u_N, c_M) + Γ(c_N, u_M)` by
//! `trans_rdm3`, at `pc_floor` [`FLOOR`] unless said:
//!
//! - **Reduction** (`on_ket_zero_alone_it_is_the_one_state_lift`): the
//!   breaking direction on ket 0 alone, ċ = (u, 0): ket 0's lifts against
//!   `class_lift`'s along u within [`SAME`] relative (the same builds, Γ″
//!   assembled in another order), and ket 1, which the direction leaves,
//!   reports ℓ = 0 and t* infinite, exactly.
//! - **One root** (`at_one_root_it_is_the_one_state_lift`): the
//!   model set c_0 alone, its base walks at W = 1 with no bra, along the
//!   breaking direction: the lifts against `class_lift`'s along u within
//!   [`SAME`] relative, as the reduction, and the one overlap row exactly
//!   0.
//! - **The symmetric direction lifts nothing on any ket**
//!   (`the_symmetric_direction_lifts_nothing_on_any_ket`), ċ = (u, u):
//!   every ℓ within [`SYMMETRIC`], every overlap exactly 0.
//! - **A thin kept ket is refused** (`a_thin_kept_ket_is_refused_naming_its_state`):
//!   c_0 moved along the breaking direction by δ = √(2 · 1e-11 / ℓ_Sir), so
//!   Sir's lifted mode sits at 1e-11 of σ_max, ten times under `KEPT` and
//!   about a hundred over the round-off cut. At `pc_floor` 0 the product
//!   and the lifts are `Numerical` naming the moved state and Sir; with
//!   the moved ket as state 1 the message names state 1; at `pc_floor`
//!   1e-10, which cuts it, neither refuses.
//! - **The overlap's algebra** (`the_overlap_matches_its_closed_form`): a
//!   3 × 3 S = diag(0, 1, 2), S′ with its first row (0, a, b), S″ = c e₁e₁ᵀ,
//!   so L = c − 2a² − b², W = (a, b/√2) and ρ = A′₀ − a A₁ − (b/2) A₂, A and
//!   A′ fixed matrices, within [`CLOSED`] relative.
//!
//! Not gated, printed: the breaking direction's ket-0 overlaps with bra 1,
//! and the seconds of one direction's lifts against one product's.
//!
//! **Backend independence.** The point is in the helper's gauge, the
//! directions built on the host from its `h1eff` and a fixed seed; a lift
//! is an eigenvalue and an overlap a norm, and everything is compared
//! within the run.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::OnceLock;
use std::time::Instant;

use common::fd;
use common::nevpt2_water::{self as water, BATCH, Cas, EriS, Run, Sa, SaPoint, Shared};
use common::reference_point::{GAUGE, Golden};
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mrpt::class::Class;
use fb_mrpt::functional::Functional;
use fb_mrpt::inputs::{EnergyBars, EnergyInputs};
use fb_mrpt::integrals::MoBlocks;
use fb_mrpt::nevpt2::adjoint::builders;
use fb_mrpt::nevpt2::pc_adjoint::{
    Held as Base, class_couplings_walk, matrices_len, transition_matrices_len,
};
use fb_mrpt::nevpt2::pc_hvp::couplings_hvp_scratch;
use fb_mrpt::nevpt2::pc_lift::{LIFT_OVERLAP, Lift, class_lift, schur_overlap};
use fb_mrpt::nevpt2::qd_hvp::{
    PcQdLifts, pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
    pc_effective_hamiltonian_lifts, pc_effective_hamiltonian_lifts_scratch,
};

use crate::common;
use crate::common::nevpt2_water::Shape as _;

/// The golden.
const CASE: &str = "hcn_sto3g";
/// The Hessian's conditioning floor (`[hessian] pc_floor`'s default).
const FLOOR: f64 = 1e-10;
/// Ket 0's lifts against `class_lift`'s, relative.
const SAME: f64 = 1e-10;
/// A lift along the symmetric direction, of S's largest eigenvalue.
const SYMMETRIC: f64 = 1e-10;
/// The closed form's bar, relative: a few 3 × 3 products' rounding.
const CLOSED: f64 = 1e-13;
/// Where the thin ket's lifted mode sits, of S's largest eigenvalue.
const THIN: f64 = 1e-11;
/// The breaking direction's seed (`nevpt2_pc_lift_device.rs`'s).
const SEED: u64 = 40_410;
/// W, row-major: both states and their coupling, each weighed.
const W: [f64; 4] = [0.5, 0.5, 0.5, 0.5];
/// Sir's index in `Class::ALL`.
const SIR: usize = 7;

/// What the probe saw.
#[derive(Clone, Debug, Default)]
struct Got {
    /// Ket 0 alone: the QD lifts, and `class_lift`'s per class.
    reduction: Option<PcQdLifts>,
    single: Vec<Option<Lift>>,
    /// c_0 alone: the lifts, and `class_lift`'s per class.
    one_root: Option<PcQdLifts>,
    one_single: Vec<Option<Lift>>,
    /// The symmetric direction on both kets.
    symmetric: Option<PcQdLifts>,
    /// The thin ket at floor 0: the product's and the lifts' errors, ket 0
    /// moved, then ket 1 moved; at the floor, whether each ran.
    refusals: Vec<String>,
    accepted: Vec<bool>,
    /// The closed form: (L, overlap) got and expected.
    closed: [(f64, f64); 2],
}

struct Bufs {
    arrays: [DeviceBuf<f64>; 3],
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    /// One bar set's ten fields per state, Λ.
    bars: Vec<DeviceBuf<f64>>,
    lambda: DeviceBuf<f64>,
    /// The pair walk's transition bars, the base walks' store.
    pair: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    /// trans_rdm3's dm1, dm2 and dm3; the pairs' (0, 1) and (1, 0)'s.
    rdms: [DeviceBuf<f64>; 3],
    pairs: [DeviceBuf<f64>; 6],
    /// The four entries' tangents' dm1, dm2 and dm3, entry-major.
    tangents: Vec<DeviceBuf<f64>>,
    /// The one-state path's second derivative.
    second: [DeviceBuf<f64>; 3],
    /// The roots, the raw ċ and two vectors for `trans_rdm3`.
    roots: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    vectors: [DeviceBuf<f64>; 2],
    /// Zeros as long as the longest field, for a zero direction.
    zeros: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

struct ProbeOutput {
    sa: Sa,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

fn download(
    held: &mut Held<'_>,
    from: &impl DeviceSlice<f64>,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let (got, e) = download_at(held.gpu(0).stream(), from, (0, len), e)?;
    *end = Some(e);
    Ok(got)
}

fn upload(
    held: &mut Held<'_>,
    from: &[f64],
    to: &mut DeviceBuf<f64>,
    at: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let e = end.take().expect("the host end is home");
    *end = Some(upload_at(held.gpu(0).stream(), from, to, at, e)?);
    Ok(())
}

/// `Σ_pq x_pq E_pq c` (`nevpt2_pc_lift_device.rs`'s).
fn excited(sets: (&StringSet, &StringSet), n: usize, x: &[f64], c: &[f64]) -> Vec<f64> {
    let (alpha, beta) = sets;
    let nb = beta.count();
    let mut out = vec![0.0; c.len()];
    for ia in 0..alpha.count() {
        for ib in 0..nb {
            let value = c[ia * nb + ib];
            for r in alpha.replacements(ia) {
                let to = r.target as usize * nb + ib;
                out[to] += x[usize::from(r.p) * n + usize::from(r.q)] * f64::from(r.sign) * value;
            }
            for r in beta.replacements(ib) {
                let to = ia * nb + r.target as usize;
                out[to] += x[usize::from(r.p) * n + usize::from(r.q)] * f64::from(r.sign) * value;
            }
        }
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `v` projected off each unit vector of `off`, twice, and normalized.
fn unit_off(v: &[f64], off: &[&[f64]]) -> Vec<f64> {
    let mut v = v.to_vec();
    for _ in 0..2 {
        for c in off {
            let along = dot(&v, c);
            for (x, y) in v.iter_mut().zip(c.iter()) {
                *x -= along * y;
            }
        }
    }
    let norm = dot(&v, &v).sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

/// The `n × n` random symmetric matrix of `seed`, row-major.
fn breaking(n: usize, seed: u64) -> Vec<f64> {
    let r = fd::direction(seed, n * n);
    let mut x = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            x[p * n + q] = r[p * n + q] + r[q * n + p];
        }
    }
    x
}

/// Γ(bra, ket)'s dm1, dm2 and dm3 by `trans_rdm3`, on the host.
fn transition(
    held: &mut Held<'_>,
    sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    (bra, ket): (&[f64], &[f64]),
    (vectors, rdms): (&mut [DeviceBuf<f64>; 2], &mut [DeviceBuf<f64>; 3]),
    scratch: &mut DeviceBuf<f64>,
    host: &mut Option<PinnedBuf<f64>>,
) -> Result<[Vec<f64>; 3]> {
    let dim = bra.len();
    let [b, k] = vectors;
    upload(held, bra, b, 0, host)?;
    upload(held, ket, k, 0, host)?;
    let [dm1, dm2, dm3] = rdms;
    trans_rdm3(
        held.gpu(0),
        sets,
        (&part(b, 0, dim), &part(k, 0, dim)),
        (Parity::None, Parity::None),
        (dm1, dm2, dm3),
        scratch,
    )?;
    Ok([
        download(held, dm1, dm1.len(), host)?,
        download(held, dm2, dm2.len(), host)?,
        download(held, dm3, dm3.len(), host)?,
    ])
}

fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// The n² entries' tangents along ċ (u_r = ċ_r here, each ⊥ the roots):
/// entry (N, M)'s `Γ(u_N, c_M) + Γ(c_N, u_M)`, up into `tangents`.
#[expect(clippy::type_complexity, reason = "the probe's tenants")]
fn tangents(
    held: &mut Held<'_>,
    sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    (c, u): (&[Vec<f64>], &[Vec<f64>]),
    (vectors, rdms, out): (
        &mut [DeviceBuf<f64>; 2],
        &mut [DeviceBuf<f64>; 3],
        &mut [DeviceBuf<f64>],
    ),
    scratch: &mut DeviceBuf<f64>,
    host: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let roots = c.len();
    for bra in 0..roots {
        for ket in 0..roots {
            let a = transition(
                held,
                sets,
                (&u[bra], &c[ket]),
                (vectors, rdms),
                scratch,
                host,
            )?;
            let b = transition(
                held,
                sets,
                (&c[bra], &u[ket]),
                (vectors, rdms),
                scratch,
                host,
            )?;
            for k in 0..3 {
                let at = (bra * roots + ket) * 3 + k;
                upload(held, &add(&a[k], &b[k]), &mut out[at], 0, host)?;
            }
        }
    }
    Ok(())
}

/// Parts of `bufs[at..at + 3]` as dm1, dm2 and dm3 of `n`.
fn rdm_parts(bufs: &[DeviceBuf<f64>], at: usize, n: usize) -> [Part<'_, f64>; 3] {
    [
        part(&bufs[at], 0, n * n),
        part(&bufs[at + 1], 0, n.pow(4)),
        part(&bufs[at + 2], 0, n.pow(6)),
    ]
}

/// The `entries` entries' tangents as `EnergyInputs` over `base`.
fn dot_entries<'a>(
    base: &EnergyInputs<'a>,
    t: &'a [DeviceBuf<f64>],
    (n, entries): (usize, usize),
) -> Vec<EnergyInputs<'a>> {
    (0..entries)
        .map(|e| {
            let [dm1, dm2, dm3] = rdm_parts(t, 3 * e, n);
            EnergyInputs {
                dm1,
                dm2,
                dm3,
                ..*base
            }
        })
        .collect()
}

/// The closed form (the module's doc), on gpu0.
fn closed_form(
    held: &mut Held<'_>,
    scratch: &mut DeviceBuf<f64>,
    (zeros, info): (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
    (host, host_info): (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
) -> Result<[(f64, f64); 2]> {
    let (a, b, c) = (0.5, 0.3, 10.0);
    let s1 = [0.0, a, b, a, 0.0, 0.0, b, 0.0, 0.0];
    let s2 = [c, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let v_n = [1.0, 0.0, 0.0];
    let r = 0.5_f64.sqrt();
    let u = [0.0, 1.0, 0.0, 0.0, 0.0, r];
    let am = [0.3, -1.2, 0.7, 2.0, 0.4, -0.5, 1.1, 0.9, -0.8];
    let ad = [0.6, 0.1, -0.4, -0.3, 1.5, 0.2, 0.8, -0.7, 0.05];
    let (s_max, kept, cut) = (2.0, 0.5, FLOOR);
    let mut at = 0;
    for x in [&s1[..], &s2, &v_n, &u, &am, &ad] {
        upload(held, x, zeros, at, host)?;
        at += x.len();
    }
    let p = |o: usize, l: usize| part(&*zeros, o, l);
    let (lifts, overlap) = schur_overlap(
        held.gpu(0),
        Class::Sir,
        (p(0, 9), p(9, 9)),
        (p(18, 3), p(21, 6)),
        &[(p(27, 9), p(36, 9))],
        (s_max, kept, cut),
        (host, host_info),
        scratch,
        info,
    )?;
    let ell = c - 2.0 * a * a - b * b;
    let rho: Vec<f64> = (0..3)
        .map(|k| ad[k] - a * am[3 + k] - 0.5 * b * am[6 + k])
        .collect();
    let fro = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let w = (a * a + 0.5 * b * b).sqrt();
    let ua: Vec<f64> = (0..3)
        .map(|k| am[3 + k])
        .chain((0..3).map(|k| r * am[6 + k]))
        .collect();
    let scale = fro(&ad) + w * fro(&ua);
    let round_off = f64::EPSILON * 3.0_f64.sqrt() / kept;
    Ok([
        (lifts[0], overlap),
        (ell / s_max, fro(&rho) / (scale * round_off)),
    ])
}

/// A state's own dm1, dm2, dm3, f3ca and f3ac over `shared`'s other
/// fields.
fn own<'a>(b: EnergyInputs<'a>, shared: EnergyInputs<'a>) -> EnergyInputs<'a> {
    EnergyInputs {
        dm1: b.dm1,
        dm2: b.dm2,
        dm3: b.dm3,
        f3ca: b.f3ca,
        f3ac: b.f3ac,
        ..shared
    }
}

/// What [`model`] runs at its model set.
#[derive(Clone, Copy)]
enum Action<'d> {
    /// The lifts along one direction's raw ċ (each ⊥ the roots), and with
    /// `true` `class_lift` of ket 0 along its part too.
    Lifts(&'d [Vec<f64>], bool),
    /// The product along a zero direction at W = 1 on the diagonal, of a
    /// two-state set.
    Hvp,
}

/// What [`model`] gave.
enum Outcome {
    Lifts(Vec<PcQdLifts>, Vec<Option<Lift>>, f64),
    Hvp(f64),
}

/// The model set `model`, one state or two, at the point: its entries (the
/// pairs' transition RDMs by `trans_rdm3`, state 1's own RDMs and f3 by
/// the builders), each ket's base walks at `floor` (`class_couplings_walk`
/// at [`W`] with its bra, or at 1 with none for one state), then `action`.
#[expect(clippy::too_many_lines, reason = "the entries, the bases, the action")]
fn model(
    held: &mut Held<'_>,
    (f, p): (&Functional, &SaPoint<'_, '_, '_>),
    bufs: &mut Bufs,
    (model, floor): (&[&Vec<f64>], f64),
    action: Action<'_>,
) -> Result<Outcome> {
    let counts = f.counts;
    let n = counts.act;
    let dim = model[0].len();
    let Bufs {
        arrays,
        scratch,
        info,
        bars,
        lambda,
        pair,
        store,
        rdms,
        pairs,
        tangents: tans,
        second,
        roots,
        c_dot,
        vectors,
        zeros,
        host,
        host_info,
    } = bufs;
    let states = model.len();
    for (r, c) in model.iter().enumerate() {
        upload(held, c, roots, r * dim, host)?;
    }
    let ordered = match model {
        [c0, c1] => vec![(*c0, *c1), (*c1, *c0)],
        _ => Vec::new(),
    };
    for (k, (bra, ket)) in ordered.into_iter().enumerate() {
        let got = transition(held, p.sets, (bra, ket), (vectors, rdms), scratch, host)?;
        for (j, x) in got.iter().enumerate() {
            upload(held, x, &mut pairs[3 * k + j], 0, host)?;
        }
    }
    let [a_shared, a0, a1] = arrays;
    let shared = builders(
        held.gpu(0),
        f,
        (p.h_mo, p.b_mo),
        p.sets,
        (&part(&p.roots, 0, dim), Parity::None),
        a_shared,
        host,
        scratch,
    )?;
    let b0 = builders(
        held.gpu(0),
        f,
        (p.h_mo, p.b_mo),
        p.sets,
        (&part(roots, 0, dim), Parity::None),
        a0,
        host,
        scratch,
    )?;
    let base_in = shared.inputs();
    let in0 = own(b0.inputs(), base_in);
    let b1 = if states == 2 {
        Some(builders(
            held.gpu(0),
            f,
            (p.h_mo, p.b_mo),
            p.sets,
            (&part(roots, dim, dim), Parity::None),
            a1,
            host,
            scratch,
        )?)
    } else {
        None
    };
    let [d1, d2, d3] = rdm_parts(&pairs[..], 0, n);
    let p01 = EnergyInputs {
        dm1: d1,
        dm2: d2,
        dm3: d3,
        ..in0
    };
    let [d1, d2, d3] = rdm_parts(&pairs[..], 3, n);
    let p10 = EnergyInputs {
        dm1: d1,
        dm2: d2,
        dm3: d3,
        ..in0
    };
    let entries = match &b1 {
        Some(b1) => vec![in0, p01, p10, own(b1.inputs(), base_in)],
        None => vec![in0],
    };
    let blocks = shared.blocks();
    let mut bases = Vec::new();
    let mut at = 0;
    for j in 0..states {
        for class in Class::ALL {
            if class == Class::Sijrs {
                bases.push(Base::default());
                continue;
            }
            let len = matrices_len(class, &counts)
                + (states - 1) * transition_matrices_len(class, &counts);
            let (bra, weight) = if states == 2 {
                (
                    vec![(&entries[j * 2 + (1 - j)], W[(1 - j) * 2 + j])],
                    W[j * 3],
                )
            } else {
                (Vec::new(), 1.0)
            };
            let [h1, h2, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bars[..10] else {
                unreachable!("ten bars")
            };
            let (mut e_core, mut e_virt) = (vec![0.0; counts.core], vec![0.0; counts.virt]);
            let mut eb = EnergyBars {
                h1e: part_mut(h1, 0, h1.len()),
                h2e: part_mut(h2, 0, h2.len()),
                h1e_v_sr: part_mut(sr, 0, sr.len()),
                h1e_v_si: part_mut(si, 0, si.len()),
                h1e_v_sir: part_mut(sir, 0, sir.len()),
                dm1: part_mut(dm1, 0, dm1.len()),
                dm2: part_mut(dm2, 0, dm2.len()),
                dm3: part_mut(dm3, 0, dm3.len()),
                f3ca: part_mut(f3ca, 0, f3ca.len()),
                f3ac: part_mut(f3ac, 0, f3ac.len()),
                e_core: &mut e_core,
                e_virt: &mut e_virt,
            };
            let (plen, llen) = (pair.len(), lambda.len());
            let (_, _, base) = class_couplings_walk(
                held.gpu(0),
                class,
                &counts,
                &blocks,
                (&entries[j * 3], weight),
                &bra,
                (BATCH, floor),
                None,
                &mut eb,
                &mut part_mut(pair, 0, plen),
                (&mut part_mut(lambda, 0, llen), 0),
                (Some(&mut part_mut(store, at, len)), true),
                (host, host_info),
                scratch,
                info,
            )?;
            bases.push(base);
            at += len;
        }
    }
    let c: Vec<Vec<f64>> = model.iter().map(|&c| c.clone()).collect();
    match action {
        Action::Lifts(c_dot_host, single) => {
            tangents(
                held,
                p.sets,
                (&c, c_dot_host),
                (vectors, rdms, tans),
                scratch,
                host,
            )?;
            for (r, u) in c_dot_host.iter().enumerate() {
                upload(held, u, c_dot, r * dim, host)?;
            }
            let dots = dot_entries(&in0, tans, (n, states * states));
            let start = Instant::now();
            let lifts = pc_effective_hamiltonian_lifts(
                held.gpu(0),
                (&counts, p.sets),
                &entries,
                (&bases, floor),
                part(roots, 0, states * dim),
                &[(&dots[..], part(c_dot, 0, states * dim))],
                (host, host_info),
                (scratch, info),
            )?;
            let seconds = start.elapsed().as_secs_f64();
            let mut one = Vec::new();
            if single {
                // Γ″ = 2 Γ(u, u) − 2 |u|² Γ(c, c) on ket 0 alone.
                let u = &c_dot_host[0];
                let norm2 = dot(u, u);
                let uu = transition(held, p.sets, (u, u), (vectors, rdms), scratch, host)?;
                let cc = transition(held, p.sets, (&c[0], &c[0]), (vectors, rdms), scratch, host)?;
                for k in 0..3 {
                    let g: Vec<f64> = uu[k]
                        .iter()
                        .zip(&cc[k])
                        .map(|(a, b)| 2.0 * a - 2.0 * norm2 * b)
                        .collect();
                    upload(held, &g, &mut second[k], 0, host)?;
                }
                let first = rdm_parts(tans, 0, n);
                let two = rdm_parts(&second[..], 0, n);
                for (x, class) in Class::ALL.into_iter().enumerate() {
                    if class == Class::Sijrs {
                        one.push(None);
                        continue;
                    }
                    one.push(Some(class_lift(
                        held.gpu(0),
                        class,
                        &counts,
                        &entries[0],
                        ((first[0], first[1], first[2]), (two[0], two[1], two[2])),
                        (&bases[x], floor),
                        (host, host_info),
                        scratch,
                        info,
                    )?));
                }
            }
            Ok(Outcome::Lifts(lifts, one, seconds))
        }
        Action::Hvp => {
            let z = |len: usize| part(&*zeros, 0, len);
            let zero_blocks = MoBlocks {
                aa: z(blocks.aa.len()),
                ca: z(blocks.ca.len()),
                va: z(blocks.va.len()),
                cv: z(blocks.cv.len()),
                vc: z(blocks.vc.len()),
            };
            let (no_core, no_virt) = (vec![0.0; counts.core], vec![0.0; counts.virt]);
            let dots: Vec<EnergyInputs<'_>> = entries
                .iter()
                .map(|e| EnergyInputs {
                    h1e: z(e.h1e.len()),
                    h2e: z(e.h2e.len()),
                    h1e_v_sr: z(e.h1e_v_sr.len()),
                    h1e_v_si: z(e.h1e_v_si.len()),
                    h1e_v_sir: z(e.h1e_v_sir.len()),
                    dm1: z(e.dm1.len()),
                    dm2: z(e.dm2.len()),
                    dm3: z(e.dm3.len()),
                    f3ca: z(e.f3ca.len()),
                    f3ac: z(e.f3ac.len()),
                    delta: e.delta,
                    e_core: &no_core,
                    e_virt: &no_virt,
                })
                .collect();
            let (mut cores, mut virts) = (
                [vec![0.0; counts.core], vec![0.0; counts.core]],
                [vec![0.0; counts.virt], vec![0.0; counts.virt]],
            );
            let (first, rest) = bars.split_at_mut(10);
            let mut sets: Vec<EnergyBars<'_>> = [first, rest]
                .into_iter()
                .zip(cores.iter_mut().zip(virts.iter_mut()))
                .map(|(b, (e_core, e_virt))| {
                    let [h1, h2, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut b[..10] else {
                        unreachable!("ten bars")
                    };
                    EnergyBars {
                        h1e: part_mut(h1, 0, h1.len()),
                        h2e: part_mut(h2, 0, h2.len()),
                        h1e_v_sr: part_mut(sr, 0, sr.len()),
                        h1e_v_si: part_mut(si, 0, si.len()),
                        h1e_v_sir: part_mut(sir, 0, sir.len()),
                        dm1: part_mut(dm1, 0, dm1.len()),
                        dm2: part_mut(dm2, 0, dm2.len()),
                        dm3: part_mut(dm3, 0, dm3.len()),
                        f3ca: part_mut(f3ca, 0, f3ca.len()),
                        f3ac: part_mut(f3ac, 0, f3ac.len()),
                        e_core,
                        e_virt,
                    }
                })
                .collect();
            let start = Instant::now();
            let llen = lambda.len();
            pc_effective_hamiltonian_hvp(
                held.gpu(0),
                &counts,
                &blocks,
                &entries,
                &W,
                (BATCH, floor),
                (&bases, part(store, 0, at)),
                &[(&zero_blocks, &dots[..])],
                &mut sets,
                (&mut [part_mut(lambda, 0, llen)], 0),
                |_, _, _, _| Ok(()),
                (host, host_info),
                (scratch, info),
            )?;
            Ok(Outcome::Hvp(start.elapsed().as_secs_f64()))
        }
    }
}

impl Step<Run<ProbeOutput, Golden>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Golden>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Golden>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Golden>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Golden>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Golden>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let c = &f.counts;
        let (n, m, q, dim) = (c.act, f.n_mo(), c.aux, s.dim());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.water.c.clone())
            .gauged(GAUGE);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let (bd, bp) = f.builders_scratch(dim)?;
        let (hd, hp) = pc_effective_hamiltonian_hvp_scratch(c, 2, BATCH, s.lwork)?;
        let (ld, lp) = pc_effective_hamiltonian_lifts_scratch(c, dim, 2, s.lwork)?;
        let (mut scratch, mut host) = (
            bd.max(rdm3_scratch_len(n, dim, dim, Parity::None))
                .max(hd)
                .max(ld),
            bp.max(n.pow(6)).max(hp).max(lp),
        );
        let mut per_ket = 0;
        for class in Class::ALL {
            if class == Class::Sijrs {
                continue;
            }
            let (ad, ap) = couplings_hvp_scratch(class, c, BATCH, s.lwork, 1)?;
            scratch = scratch.max(ad);
            host = host.max(ap);
            per_ket += matrices_len(class, c) + transition_matrices_len(class, c);
        }
        let dev = |len: usize| budget.device::<f64>(0, len.max(1));
        let (n2, n4, n6) = (n * n, n.pow(4), n.pow(6));
        let bar_lens = [
            n2,
            n4,
            c.virt * n,
            n * c.core,
            c.virt * c.core,
            n2,
            n4,
            n6,
            n6,
            n6,
        ];
        let longest = bar_lens.iter().copied().max().unwrap_or(0).max(q * m * m);
        Ok(ProbeOutput {
            sa,
            bufs: Bufs {
                arrays: [
                    dev(f.arrays_len()),
                    dev(f.arrays_len()),
                    dev(f.arrays_len()),
                ],
                scratch: dev(scratch),
                info: budget.device::<i32>(0, 1),
                bars: (0..2).flat_map(|_| bar_lens).map(dev).collect(),
                lambda: dev(q * m * m),
                pair: dev(n2 + n4 + n6),
                store: dev(2 * per_ket),
                rdms: [n2, n4, n6].map(dev),
                pairs: [n2, n4, n6, n2, n4, n6].map(dev),
                tangents: (0..4).flat_map(|_| [n2, n4, n6]).map(dev).collect(),
                second: [n2, n4, n6].map(dev),
                roots: dev(3 * dim),
                c_dot: dev(2 * dim),
                vectors: [dim, dim].map(dev),
                zeros: dev(longest.max(64)),
                host: Some(budget.pinned(0, host.max(2 * dim))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
            },
            got: Got::default(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's lifts, each at the roots the one before was built from"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Golden>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, dim) = (f.counts.act, s.dim());
        let ProbeOutput { sa, bufs, got } = out;
        sa.run(s, manager, held, lease, |held, p| {
            got.closed = closed_form(
                held,
                &mut bufs.scratch,
                (&mut bufs.zeros, &mut bufs.info),
                (&mut bufs.host, &mut bufs.host_info),
            )?;
            let c0 = download(held, &p.roots, dim, &mut bufs.host)?;
            let h1e = {
                let built = builders(
                    held.gpu(0),
                    &f,
                    (p.h_mo, p.b_mo),
                    p.sets,
                    (&part(&p.roots, 0, dim), Parity::None),
                    &mut bufs.arrays[0],
                    &mut bufs.host,
                    &mut bufs.scratch,
                )?;
                download(held, &built.inputs().h1e, n * n, &mut bufs.host)?
            };
            let sets = (&s.alpha, &s.beta);
            let c1 = unit_off(&excited(sets, n, &h1e, &c0), &[&c0]);
            let brk = excited(
                sets,
                n,
                &breaking(n, SEED + 1),
                &excited(sets, n, &breaking(n, SEED), &c0),
            );
            let u_sym = unit_off(&excited(sets, n, &h1e, &c1), &[&c0, &c1]);
            let u_brk = unit_off(&brk, &[&c0, &c1]);
            let zero = vec![0.0; dim];
            let point = (&f, &p);

            // Reduction, and the breaking direction's overlaps.
            let ket0 = [u_brk.clone(), zero.clone()];
            let Outcome::Lifts(lifts, single, seconds) = model(
                held,
                point,
                bufs,
                (&[&c0, &c1], FLOOR),
                Action::Lifts(&ket0, true),
            )?
            else {
                unreachable!("lifts asked")
            };
            let reduction = lifts.into_iter().next().expect("one direction");
            println!(
                "breaking direction, ket 0's overlaps with bra 1 per class: {:?}; its lifts took \
                 {seconds:.3} s",
                reduction.overlaps[0][1]
            );
            let ell = reduction.lifts[0][SIR].lift;
            got.reduction = Some(reduction);
            got.single = single;

            let both = [u_sym.clone(), u_sym];
            let Outcome::Lifts(lifts, _, _) = model(
                held,
                point,
                bufs,
                (&[&c0, &c1], FLOOR),
                Action::Lifts(&both, false),
            )?
            else {
                unreachable!("lifts asked")
            };
            got.symmetric = lifts.into_iter().next();

            // One root: c_0 alone along the breaking direction.
            let Outcome::Lifts(lifts, single, _) = model(
                held,
                point,
                bufs,
                (&[&c0], FLOOR),
                Action::Lifts(std::slice::from_ref(&u_brk), true),
            )?
            else {
                unreachable!("lifts asked")
            };
            got.one_root = lifts.into_iter().next();
            got.one_single = single;

            // The thin ket: c_0 moved so that Sir's lifted mode sits at
            // THIN of σ_max.
            let delta = (2.0 * THIN / ell).sqrt();
            println!("ℓ_Sir {ell:.6e}, δ {delta:.6e}");
            let moved: Vec<f64> = c0
                .iter()
                .zip(&u_brk)
                .map(|(a, b)| delta.cos() * a + delta.sin() * b)
                .collect();
            let none = [zero.clone(), zero];
            for order in [[&moved, &c1], [&c1, &moved]] {
                for action in [Action::Hvp, Action::Lifts(&none, false)] {
                    let error = match model(held, point, bufs, (&order, 0.0), action) {
                        Ok(_) => "accepted".to_owned(),
                        Err(e) => e.to_string(),
                    };
                    println!("pc_floor 0: {error}");
                    got.refusals.push(error);
                }
            }
            for action in [Action::Hvp, Action::Lifts(&none, false)] {
                let ran = model(held, point, bufs, (&[&moved, &c1], FLOOR), action);
                if let Ok(Outcome::Hvp(seconds)) = ran {
                    println!("one product along one direction took {seconds:.3} s");
                }
                if let Err(e) = &ran {
                    println!("pc_floor {FLOOR:e}: {e}");
                }
                // The model set's c_1 is an intruder of Sir's in the
                // product (|y / (λ + Δ)| 1.13): the energy's own refusal,
                // passed on. What is held here is that no kept refusal is.
                got.accepted.push(match &ran {
                    Ok(_) => true,
                    Err(e) => !e.to_string().contains("keeps"),
                });
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Golden>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Golden>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The probe's run, once per process: every case reads it.
fn got() -> &'static Got {
    static GOT: OnceLock<Got> = OnceLock::new();
    GOT.get_or_init(|| {
        let (golden, point) = Golden::load(CASE);
        let basis = golden.basis.clone();
        let plan = water::run_on(point, (&basis, "cc-pvdz-jkfit"), Probe, golden);
        plan.output(Probe).got.clone()
    })
}

/// Ket 0's lifts `qd` against `class_lift`'s `single` per class, within
/// [`SAME`] of the direction's largest lift (Sir's): a class that lifts
/// nothing reads round-off, whose own relative difference is no measure.
fn same_as_single(qd: &[Lift; 8], single: &[Option<Lift>], what: &str) {
    let largest = single
        .iter()
        .flatten()
        .map(|l| l.lift.abs())
        .fold(0.0, f64::max);
    let mut worst = 0.0_f64;
    for (x, single) in single.iter().enumerate() {
        let Some(single) = single else { continue };
        let qd = qd[x];
        assert_eq!(
            qd.null,
            single.null,
            "{what}: {:?}'s null modes",
            Class::ALL[x]
        );
        let off = (qd.lift - single.lift).abs() / single.lift.abs().max(largest);
        worst = worst.max(off);
        assert!(
            off <= SAME,
            "{what}, {:?}: ket 0 lifts {:e}, class_lift {:e}",
            Class::ALL[x],
            qd.lift,
            single.lift
        );
    }
    println!("{what}: ket 0 against class_lift, worst {worst:.1e} relative");
    assert!(qd[SIR].lift > 0.0, "{what}: Sir lifts on ket 0");
}

/// The reduction (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn on_ket_zero_alone_it_is_the_one_state_lift() {
    let got = got();
    let lifts = got.reduction.as_ref().expect("the reduction ran");
    same_as_single(&lifts.lifts[0], &got.single, "the reduction");
    for (x, lift) in lifts.lifts[1].iter().enumerate() {
        assert!(
            lift.lift == 0.0 && lift.step == f64::INFINITY,
            "ket 1, which the direction leaves, lifts {:?} in {:?}",
            lift,
            Class::ALL[x]
        );
    }
}

/// One root (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_it_is_the_one_state_lift() {
    let got = got();
    let lifts = got.one_root.as_ref().expect("the one-root lifts ran");
    assert_eq!(lifts.lifts.len(), 1, "one ket");
    same_as_single(&lifts.lifts[0], &got.one_single, "one root");
    assert_eq!(lifts.overlaps, [[[0.0; 8]]], "one root has no bra");
}

/// The symmetric direction (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_symmetric_direction_lifts_nothing_on_any_ket() {
    let lifts = got()
        .symmetric
        .as_ref()
        .expect("the symmetric direction ran");
    let worst = lifts
        .lifts
        .iter()
        .flatten()
        .map(|l| l.lift.abs())
        .fold(0.0, f64::max);
    println!("the symmetric direction's largest lift: {worst:.1e} of σ_max");
    assert!(
        worst <= SYMMETRIC,
        "a lift of {worst:e} along the symmetric direction"
    );
    for o in lifts.overlaps.iter().flatten().flatten() {
        assert_eq!(*o, 0.0, "an overlap along the symmetric direction");
    }
}

/// The thin kept ket (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_thin_kept_ket_is_refused_naming_its_state() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let got = got();
    assert_eq!(got.refusals.len(), 4);
    for (k, error) in got.refusals.iter().enumerate() {
        let state = k / 2;
        assert!(
            error.contains(&format!("Sir of state {state}")) && error.contains("keeps"),
            "refusal {k} names Sir of state {state}: {error}"
        );
    }
    assert_eq!(
        got.accepted,
        [true, true],
        "at the floor neither refuses a kept class"
    );
}

/// The overlap's closed form (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_overlap_matches_its_closed_form() {
    let [(lift, overlap), (lift_ref, overlap_ref)] = got().closed;
    let off = ((lift - lift_ref) / lift_ref)
        .abs()
        .max(((overlap - overlap_ref) / overlap_ref).abs());
    println!(
        "closed form: L {lift:.15e} against {lift_ref:.15e}, overlap {overlap:.15e} against {overlap_ref:.15e}, off {off:.1e}"
    );
    assert!(off <= CLOSED, "the closed form off by {off:e}");
}

/// Reports whose block overlaps are `along` and `partner` on (bra 0, ket
/// 1, Sir).
fn reports(along: f64, partner: f64) -> (PcQdLifts, PcQdLifts) {
    let none = Lift {
        null: 0,
        lift: 0.0,
        step: f64::INFINITY,
    };
    let make = |o: f64, step: f64| {
        let mut l = PcQdLifts {
            lifts: vec![[none; 8]; 2],
            overlaps: vec![vec![[0.0; 8]; 2]; 2],
        };
        l.overlaps[1][0][SIR] = o;
        l.lifts[1][SIR].step = step;
        l
    };
    (make(along, 1e-5), make(partner, 2e-5))
}

/// The block refusal on constructed reports (host only).
#[test]
fn a_block_is_refused_exactly_when_both_directions_pass() {
    let (below, above) = (LIFT_OVERLAP - 1.0, LIFT_OVERLAP + 1.0);
    for (along, partner, refused) in [
        (above, above, true),
        (above, below, false),
        (below, above, false),
        (below, below, false),
    ] {
        let (u, v) = reports(along, partner);
        let blocks = u.refused(&v);
        assert_eq!(blocks.len(), usize::from(refused), "{along}, {partner}");
        if refused {
            let b = blocks[0];
            assert_eq!((b.bra, b.ket, b.class), (0, 1, Class::Sir));
            assert_eq!(b.steps, [1e-5, 2e-5]);
        }
    }
    // With no partner a direction is its own.
    let (u, _) = reports(above, 0.0);
    assert_eq!(u.refused(&u).len(), 1);
    let (u, _) = reports(below, 0.0);
    assert_eq!(u.refused(&u), [] as [fb_mrpt::nevpt2::qd_hvp::LiftBlock; 0]);
}

/// The pairs of directions named from their lifts are those with a block
/// refused in either order, a direction with itself included, over seven
/// three-state directions whose overlaps a seeded stream puts past the bar
/// or not. Host only.
#[test]
fn the_pairs_named_from_the_lifts_are_those_refused_in_either_order() {
    let none = Lift {
        null: 0,
        lift: 0.0,
        step: f64::INFINITY,
    };
    let (k, n) = (7, 3);
    let mut seeded = Seeded::splitmix64(7940);
    let mut lifts: Vec<PcQdLifts> = Vec::new();
    for _ in 0..k {
        let mut l = PcQdLifts {
            lifts: vec![[none; 8]; n],
            overlaps: vec![vec![[0.0; 8]; n]; n],
        };
        // One in eight past the bar, so of 48 blocks two directions share one
        // about as often as not.
        for (ket, bra) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
            for class in 0..8 {
                let past = seeded.next_f64().abs() < 0.12;
                l.overlaps[ket][bra][class] = if past { 2.0 } else { 0.5 } * LIFT_OVERLAP;
                l.lifts[ket][class].step = 1e-5 * (1.0 + seeded.next_f64().abs());
            }
        }
        lifts.push(l);
    }
    // The last direction lifts nothing.
    lifts[k - 1].overlaps = vec![vec![[0.0; 8]; n]; n];

    let named = PcQdLifts::refused_pairs(&lifts);
    let pairs: Vec<(usize, usize)> = named.iter().map(|&(p, _)| p).collect();
    let mut expected: Vec<(usize, usize)> = (0..k).map(|i| (i, i)).collect();
    expected.extend((0..k).flat_map(|i| (i + 1..k).map(move |j| (i, j))));
    expected.retain(|&(i, j)| {
        let either = [(i, j), (j, i)].map(|(a, b)| !lifts[a].refused(&lifts[b]).is_empty());
        either[0] || either[1]
    });
    println!("refused pairs {pairs:?} of {k} directions");
    assert_eq!(pairs, expected);
    for ((i, j), block) in &named {
        assert_eq!(lifts[*i].refused(&lifts[*j]), [*block], "({i}, {j})");
    }
    // The draw holds every kind: a direction refused with itself and one
    // not, two refused alone taken as a pair and two not.
    let alone = |i: usize| pairs.contains(&(i, i));
    let of = |taken: bool| {
        (0..k).any(|i| (i + 1..k).any(|j| alone(i) && alone(j) && pairs.contains(&(i, j)) == taken))
    };
    assert!(!alone(k - 1) && of(true) && of(false), "{pairs:?}");
}

/// A block past the bar in several classes and both couplings names one,
/// the first ket-major, then bra, then class: `cpp-final`'s product stops
/// at it (h2nb's ket 1 lifts Sijr, Srs and Sir past the bar, and
/// `cpp-final` names Sijr). Host only.
#[test]
fn a_block_past_the_bar_in_several_classes_names_the_first() {
    let none = Lift {
        null: 0,
        lift: 0.0,
        step: f64::INFINITY,
    };
    let mut l = PcQdLifts {
        lifts: vec![[none; 8]; 3],
        overlaps: vec![vec![[0.0; 8]; 3]; 3],
    };
    let above = 2.0 * LIFT_OVERLAP;
    let (sijr, srs) = (3, 5);
    for (ket, bra, class) in [
        (1, 0, SIR),
        (1, 0, srs),
        (1, 0, sijr),
        (1, 2, sijr),
        (2, 0, sijr),
    ] {
        l.overlaps[ket][bra][class] = above;
    }
    l.lifts[1][sijr].step = 1.5e-5;
    let blocks = l.refused(&l);
    assert_eq!(blocks.len(), 1, "{blocks:?}");
    let b = blocks[0];
    assert_eq!((b.bra, b.ket, b.class), (0, 1, Class::Sijr));
    assert_eq!(b.steps, [1.5e-5, 1.5e-5]);
}
