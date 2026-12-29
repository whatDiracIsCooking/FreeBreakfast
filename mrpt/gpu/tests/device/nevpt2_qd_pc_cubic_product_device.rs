//! `fb_mrpt::nevpt2::cubic_product`'s `qd_pc_cubic_product` on GPU 0
//! (tier 4), PC-QD's second line tangent of E\[W\] + Φ^SA's adjoint at
//! fixed multipliers z along straight lines of the raw inputs
//! (`docs/nevpt2_cubic.md`, "The second line tangent", eq. nabc). The
//! point, W and the two lines are `nevpt2_qd_sc_cubic_product_device`'s,
//! h's core and virtual orbital energies moved `nevpt2_pc_cubic_product_device`'s
//! two hartree further from the active ones, PC at the raised floor 5e-3
//! (`FLOOR`), which drops real modes of every ket beside its bras, so the
//! kept span's rotation is in the derivative.
//!
//! - **Check (a), against the difference of the first tangent**: each of
//!   ḧ̄, Λ̈, Ÿ, Ẍ and Ä whole, against the committed five-point central
//!   difference at h = `TAKEN.h` of the raw first tangent along the line
//!   at the inputs moved along it, within 1e-7 of that output's largest
//!   element plus ε / kept of it, kept the least kept metric eigenvalue
//!   over its largest of any ket's class (`docs/nevpt2_cubic.md`, "The
//!   bars"). The first tangent is `qd_pc_hessian_product`'s body at raw
//!   roots, which it refuses: E\[W\]'s by `qd_adjoint_tangent` over PC's
//!   pair walk backwards (`pc_effective_hamiltonian_adjoint`) and its
//!   second order (`pc_effective_hamiltonian_hvp` over each ket's
//!   `class_couplings_walk` base walks), plus Φ^SA's by the odd five-point
//!   stencil over `zc::adjoint`, exact on its cubic adjoint; Ẋ and Ȧ
//!   `source_tangent`'s at the sums. The generator asserts every ket's
//!   dropped counts the point's at every rung.
//! - **The lifts**: along the line, no block refused; along the line with
//!   each ċ_r projected off the roots' span, where `qd_pc_hessian_product`'s
//!   generator u_r is ċ_r and the two walk one path, the Hessian's with no
//!   partners, within 1e-12 absolute.
//!
//! The guard is E\[W\] and Φ^SA at the point, within 1e-10. The whole line
//! is slow, and holds the Hessian's lifts along both lines; the CI line,
//! check (a) with no block refused, is its representative on the push
//! gate.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::DeviceStringSet;
use fb_core_gpu::budget::{DeviceBuf, Kind, Layout};
use fb_core_gpu::device::{GpuResources, part, part_mut, split_at_mut};
use fb_mrpt::class::Class;
use fb_mrpt::nevpt2::cubic_product::{
    qd_pc_cubic_product, qd_pc_cubic_product_pool, qd_pc_cubic_product_scratch,
};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product_pool, product_len, qd_adjoint_tangent, qd_adjoint_tangent_scratch,
    qd_pc_hessian_product, qd_pc_hessian_product_scratch, source_tangent,
};
use fb_mrpt::nevpt2::pc::ClassEnergies;
use fb_mrpt::nevpt2::pc_adjoint::{
    Held, HeldPool, class_couplings_walk, matrices_len, pc_effective_hamiltonian_adjoint,
    pc_effective_hamiltonian_adjoint_scratch, transition_matrices_len,
};
use fb_mrpt::nevpt2::pc_hvp::couplings_hvp_scratch;
use fb_mrpt::nevpt2::qd_adjoint::arrays_len;
use fb_mrpt::nevpt2::qd_hvp::{
    PcQdLifts, pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
};
use fb_mrpt::nevpt2::sc::EnergyInputs;
use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;
use fb_mrpt::nevpt2::tangent::qd_outputs_len;
use fb_mrpt::nevpt2::zc;

use crate::common::fd;
use crate::nevpt2_pc_cubic_product_device::{lwork, pc_point};
use crate::nevpt2_qd_sc_cubic_product_device::{PHI_STEP, WEIGHTS, line, point, w};
use crate::nevpt2_sc_cubic_product_device::{
    BAR, BATCH, GUARD, NAMES, Point, dot, functional, key, ledger, multipliers, set,
};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::testing::{download, upload};

const TEST: &str = "nevpt2_qd_pc_cubic_product_device";
/// Check (a)'s step, 2⁻¹⁵, and the seeds, `nevpt2_qd_sc_cubic_product_device`'s:
/// the kept span's rotation near the floor turns the whole line's first
/// tangent over a short scale, its five-point difference off by 2.5e-5 of
/// its largest at 2⁻¹² by the ladder (h⁴, the rungs' ratio 17).
const TAKEN: fd::Taken = fd::Taken {
    h: 3.051_757_812_5e-5,
    seed: 5233,
    directions: [52_331, 52_332],
};
/// The floor: raised, it drops real modes of every ket beside its bras.
/// At the one-root case's 1e-3, and at any floor from 3e-4 to 1e-2 but
/// this one, a mode of a ket's class crosses it within 2⁻¹⁰ along a line;
/// here every ket's dropped counts hold to 2⁻¹⁰ along both, past the
/// ladder's 4h.
pub(crate) const FLOOR: f64 = 5e-3;
/// Each lift against the Hessian's, absolute: both relative to S's largest
/// eigenvalue.
const LIFTS: f64 = 1e-12;

/// The SC-QD case's point with the PC case's orbital energies.
pub(crate) fn qd_pc_point() -> Point {
    let mut p = point();
    p.h = pc_point().h;
    p
}

/// What one evaluation asks for.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Ask {
    /// The second line tangent.
    Cubic,
    /// The raw first tangent along the line.
    Tangent,
    /// `qd_pc_hessian_product`'s lifts along the line.
    Hessian,
}

/// One evaluation: the five outputs, E\[W\] and Φ^SA, every ket's classes'
/// dropped counts and the least kept, the line's lifts (none for the
/// first tangent), and p's line tangent, p̈ the cubic's and ṗ the first
/// tangent's with Φ^SA's share (none for the Hessian's lifts).
pub(crate) struct Eval {
    pub(crate) outputs: [Vec<f64>; 5],
    pub(crate) energy: f64,
    pub(crate) phi: f64,
    pub(crate) dropped: Vec<usize>,
    pub(crate) kept: f64,
    pub(crate) lifts: Option<PcQdLifts>,
    pub(crate) p: Vec<f64>,
}

/// Each ket's classes with a solve, its dropped counts and the least kept
/// over its largest, from the pair walk's n² elements.
fn walked(elements: &[ClassEnergies]) -> (Vec<usize>, f64) {
    let n = WEIGHTS.len();
    let mut dropped = Vec::new();
    let mut kept = 1.0_f64;
    for j in 0..n {
        for (class, e) in Class::ALL.iter().zip(&elements[j * n + j].classes) {
            if *class != Class::Sijrs {
                dropped.push(e.dropped);
                if e.kept > 0.0 {
                    kept = kept.min(e.kept);
                }
            }
        }
    }
    (dropped, kept)
}

/// Each ket's base walks, the store of their matrices, and their dropped
/// counts and least kept.
type Bases = (Vec<Held>, DeviceBuf<f64>, Vec<usize>, f64);

/// E\[W\] from the n² elements.
fn energy(elements: &[ClassEnergies], w: &[f64]) -> f64 {
    elements.iter().zip(w).map(|(e, w)| w * e.total).sum()
}

/// `ask` at `at` and the weights `weights` along `d` and `w_dot`, the
/// weight slot (the Hessian's lifts take none).
#[expect(
    clippy::too_many_lines,
    reason = "the harness, then one of three calls"
)]
pub(crate) fn evaluate(
    at: &Point,
    d: &Point,
    ask: Ask,
    (weights, w_dot): (&[f64], Option<&[f64]>),
) -> Eval {
    let heap = ledger();
    let budget = heap.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let set = set();
    let mut layout = Layout::new();
    let span = layout.span(DeviceStringSet::staging_len(&set));
    let spans = SigmaSpans::new(&mut layout, &set, &set).unwrap();
    let f = functional();
    let counts = f.counts;
    let lwork = lwork(&gpu, &counts);
    let n = WEIGHTS.len();
    let tables = ledger();
    tables
        .budget("tables")
        .scratch(0, Kind::Device, layout.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut strings = DeviceStringSet::new(lease.device(0, span), &set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
    drop(
        strings
            .upload(stream, &set, staging)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let zc_lens = zc::adjoint_scratch(&f, n, &spans);
    let lens = match ask {
        Ask::Cubic => qd_pc_cubic_product_scratch(&f, &spans, n, (BATCH, lwork)),
        _ => qd_pc_hessian_product_scratch(&f, &spans, n, 1, (BATCH, lwork)),
    }
    .unwrap();
    let mut sigma = spans.carve(&lease, 0);
    let strings = (&strings, &strings);

    let (m, q, a) = (f.n_mo(), counts.aux, counts.act);
    let (m2, bq, ny) = (m * m, m * m * q, at.c.len());
    let up = |x: &[f64]| upload(&budget, 0, stream, x).unwrap();
    let (h, b, c, z) = (up(&at.h), up(&at.b), up(&at.c), up(&multipliers()));
    let (hd, bd, cd) = (up(&d.h), up(&d.b), up(&d.c));
    let w = w();
    let integrals = (part(&h, 0, m2), part(&b, 0, bq));
    let (vectors, zp) = (part(&c, 0, ny), part(&z, 0, m2));
    let line = (part(&hd, 0, m2), part(&bd, 0, bq), part(&cd, 0, ny), w_dot);
    let len = product_len(&f, ny);
    let mut product = budget.device::<f64>(0, len);
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let got = match ask {
        Ask::Cubic | Ask::Hessian => {
            let (device, pinned, work) = lens;
            let mut scratch = budget.device::<f64>(0, device);
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
            let mut work = vec![0.0; work];
            let slabs: Vec<usize> = match ask {
                Ask::Cubic => qd_pc_cubic_product_pool(&counts, n).collect(),
                _ => pc_hessian_product_pool(&counts, n).collect(),
            };
            let count = slabs.len();
            let pool = HeldPool::new(slabs.into_iter().map(|len| budget.heap(len)).collect());
            let ends = (&mut host, &mut host_info, &mut work[..], &pool);
            let (elements, phi, lifts, p) = match ask {
                Ask::Cubic => {
                    let got = qd_pc_cubic_product(
                        &gpu,
                        &f,
                        integrals,
                        (&mut sigma, strings),
                        (weights, vectors),
                        (&w, zp),
                        (BATCH, FLOOR),
                        line,
                        &mut product,
                        ends,
                        &mut scratch,
                        &mut info,
                    )
                    .unwrap();
                    (got.adjoint.walked, got.phi, got.lifts, got.p_ddot)
                }
                _ => {
                    let none = part(&hd, 0, 0);
                    let mut got = qd_pc_hessian_product(
                        &gpu,
                        &f,
                        integrals,
                        (&mut sigma, strings),
                        (weights, vectors),
                        (&w, zp),
                        (BATCH, FLOOR, lwork),
                        (line.0, line.1, line.2, None),
                        (none, none, none),
                        &mut product,
                        ends,
                        &mut scratch,
                        &mut info,
                    )
                    .unwrap();
                    (got.adjoint.walked, got.phi, got.lifts.remove(0), Vec::new())
                }
            };
            assert_eq!(pool.free(), count, "every slab is back in the pool");
            let (dropped, kept) = walked(&elements);
            let all = download(&budget, 0, stream, &part(&product, 0, len)).unwrap();
            (
                all,
                energy(&elements, &w),
                phi,
                dropped,
                kept,
                Some(lifts),
                p,
            )
        }
        Ask::Tangent => {
            let (ad, ap) =
                pc_effective_hamiltonian_adjoint_scratch(&counts, n, BATCH, lwork).unwrap();
            let (hd2, hp) = pc_effective_hamiltonian_hvp_scratch(&counts, n, BATCH, lwork).unwrap();
            let (device, pinned) =
                qd_adjoint_tangent_scratch(&f, n, ny / n, (ad.max(hd2), ap.max(hp))).unwrap();
            let mut scratch = budget.device::<f64>(0, device.max(zc_lens.0));
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(zc_lens.1).max(1)));
            let mut work = vec![0.0; zc_lens.2];
            let (outs, bars) = (qd_outputs_len(&f, n), arrays_len(&f, n).1);
            let mut buffers = [outs, outs, bars, bars].map(|l| budget.device::<f64>(0, l));
            let mut adjoint = [m2, bq, ny].map(|l| budget.device::<f64>(0, l));
            let (mut ht, mut rest) = split_at_mut(&mut product, m2);
            let (mut lt, mut rest) = split_at_mut(&mut rest, bq);
            let (mut yt, mut rest) = split_at_mut(&mut rest, ny);
            let (mut xt, mut at_) = split_at_mut(&mut rest, m2);
            let [v0, v1, v2, v3] = &mut buffers;
            let [a0, a1, a2] = &mut adjoint;
            // Each ket's base walks at the point, their bars dropped, as
            // the pair walk's second order reads them.
            let bases: RefCell<Option<Bases>> = RefCell::new(None);
            // The roots' dm1 and their tangents, as the walks are handed them.
            let own = |pairs: &[EnergyInputs<'_>]| -> Vec<Vec<f64>> {
                (0..n)
                    .map(|r| download(&budget, 0, stream, &pairs[r * n + r].dm1).unwrap())
                    .collect()
            };
            let (gammas, gamma_dots) = (RefCell::new(Vec::new()), RefCell::new(Vec::new()));
            let mut hvp_info = budget.device::<i32>(0, 1);
            let mut hvp_host_info = Some(budget.pinned::<i32>(0, 1));
            let (base, _, p_dot) = qd_adjoint_tangent(
                &gpu,
                &f,
                weights,
                integrals,
                strings,
                &vectors,
                line,
                (
                    |qd, sets, lambda, transition, host, scratch| {
                        *gammas.borrow_mut() = own(&qd.pairs());
                        let elements = pc_effective_hamiltonian_adjoint(
                            &gpu,
                            &counts,
                            &qd.blocks(),
                            &qd.pairs(),
                            &w,
                            BATCH,
                            FLOOR,
                            sets,
                            lambda,
                            transition,
                            (&mut *host, &mut host_info),
                            &mut *scratch,
                            &mut info,
                        )?;
                        let (blocks, pairs) = (qd.blocks(), qd.pairs());
                        let lens: Vec<usize> = Class::ALL
                            .iter()
                            .map(|&k| match k {
                                Class::Sijrs => 0,
                                _ => {
                                    matrices_len(k, &counts)
                                        + (n - 1) * transition_matrices_len(k, &counts)
                                }
                            })
                            .collect();
                        let per_ket: usize = lens.iter().sum();
                        let mut store = budget.device::<f64>(0, n * per_ket);
                        let plen = a.pow(2) + a.pow(4) + a.pow(6);
                        let fields: Vec<usize> = {
                            let s = &sets[0];
                            [
                                &s.h1e,
                                &s.h2e,
                                &s.h1e_v_sr,
                                &s.h1e_v_si,
                                &s.h1e_v_sir,
                                &s.dm1,
                                &s.dm2,
                                &s.dm3,
                                &s.f3ca,
                                &s.f3ac,
                            ]
                            .map(fb_core_gpu::device::DeviceSlice::len)
                            .to_vec()
                        };
                        let mut held = Vec::new();
                        for j in 0..n {
                            let bras: Vec<(&EnergyInputs<'_>, f64)> = (0..n)
                                .filter(|&i| i != j)
                                .map(|i| (&pairs[j * n + i], w[i * n + j]))
                                .collect();
                            let mut offset = j * per_ket;
                            for (&class, &len) in Class::ALL.iter().zip(&lens) {
                                if class == Class::Sijrs {
                                    held.push(Held::default());
                                    continue;
                                }
                                let (dev, pinned) =
                                    couplings_hvp_scratch(class, &counts, BATCH, lwork, n - 1)?;
                                let mut work = budget.device::<f64>(0, dev.max(1));
                                let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
                                let mut bufs: Vec<DeviceBuf<f64>> = fields
                                    .iter()
                                    .map(|&l| budget.device::<f64>(0, l.max(1)))
                                    .collect();
                                let (mut e_core, mut e_virt) =
                                    (vec![0.0; counts.core], vec![0.0; counts.virt]);
                                let mut dropped_lambda = budget.device::<f64>(0, bq);
                                let mut pair = budget.device::<f64>(0, ((n - 1) * plen).max(1));
                                let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] =
                                    &mut bufs[..]
                                else {
                                    unreachable!()
                                };
                                let mut dropped = EnergyBars {
                                    h1e: part_mut(h1e, 0, fields[0]),
                                    h2e: part_mut(h2e, 0, fields[1]),
                                    h1e_v_sr: part_mut(sr, 0, fields[2]),
                                    h1e_v_si: part_mut(si, 0, fields[3]),
                                    h1e_v_sir: part_mut(sir, 0, fields[4]),
                                    dm1: part_mut(dm1, 0, fields[5]),
                                    dm2: part_mut(dm2, 0, fields[6]),
                                    dm3: part_mut(dm3, 0, fields[7]),
                                    f3ca: part_mut(f3ca, 0, fields[8]),
                                    f3ac: part_mut(f3ac, 0, fields[9]),
                                    e_core: &mut e_core,
                                    e_virt: &mut e_virt,
                                };
                                let (_, _, got) = class_couplings_walk(
                                    &gpu,
                                    class,
                                    &counts,
                                    &blocks,
                                    (&pairs[j * n + j], w[j * n + j]),
                                    &bras,
                                    (BATCH, FLOOR),
                                    None,
                                    &mut dropped,
                                    &mut part_mut(&mut pair, 0, (n - 1) * plen),
                                    (&mut dropped_lambda, 0),
                                    (Some(&mut part_mut(&mut store, offset, len)), true),
                                    (&mut host, &mut host_info),
                                    &mut work,
                                    &mut info,
                                )?;
                                held.push(got);
                                offset += len;
                            }
                        }
                        let (dropped, kept) = walked(&elements);
                        *bases.borrow_mut() = Some((held, store, dropped, kept));
                        Ok(elements)
                    },
                    |x, along, sets, (lambda, frozen), transition, host, scratch| {
                        let held = bases.borrow();
                        let (bases, store, _, _) = held.as_ref().unwrap();
                        let len = fb_core_gpu::device::DeviceSlice::len(store);
                        let (blocks, entries) = (along.blocks(), along.pairs());
                        *gamma_dots.borrow_mut() = own(&entries);
                        pc_effective_hamiltonian_hvp(
                            &gpu,
                            &counts,
                            &x.blocks(),
                            &x.pairs(),
                            &w,
                            (BATCH, FLOOR),
                            (&bases[..], part(store, 0, len)),
                            &[(&blocks, &entries[..])],
                            sets,
                            (std::slice::from_mut(lambda), frozen),
                            |_, j, i, got| transition(j, i, got),
                            (host, &mut hvp_host_info),
                            (scratch, &mut hvp_info),
                        )
                    },
                ),
                (v0, v1, v2, v3),
                (a0, a1, a2),
                (&mut ht, &mut lt, &mut yt),
                &mut host,
                &mut scratch,
            )
            .unwrap();
            let energy = energy(&base.walked, &w);
            let (dropped, kept) = {
                let held = bases.borrow();
                let (_, _, dropped, kept) = held.as_ref().unwrap();
                (dropped.clone(), *kept)
            };
            // Φ^SA's adjoint onto E[W]'s and its tangent onto theirs, the
            // weights moved with the rung, 𝒲's tangent by the same stencil.
            let mut w_act = budget.device::<f64>(0, a * a);
            let mut sink = budget.device::<f64>(0, m2);
            let phi = zc::adjoint(
                &gpu,
                &f,
                integrals,
                (&mut sigma, strings),
                (weights, vectors),
                zp,
                (a0, a1, a2, &mut w_act),
                (&mut host, &mut work),
                &mut scratch,
            )
            .unwrap();
            let w_now = download(&budget, 0, stream, &part(&w_act, 0, a * a)).unwrap();
            let mut w_tangent = vec![0.0; a * a];
            // FIRST_5's weights over 12, paired and folded into the multipliers: kept.
            for (k, weight) in [(1.0, 2.0 / 3.0), (2.0, -1.0 / 12.0)] {
                for sign in [1.0, -1.0] {
                    let s = sign * k * PHI_STEP;
                    let moved = at.moved(d, s);
                    let (bs, cs) = (up(&moved.b), up(&moved.c));
                    let ws: Vec<f64> = match w_dot {
                        Some(wd) => weights.iter().zip(wd).map(|(w, d)| w + s * d).collect(),
                        None => weights.to_vec(),
                    };
                    let zs: Vec<f64> = multipliers()
                        .iter()
                        .map(|x| sign * weight / PHI_STEP * x)
                        .collect();
                    let zs = up(&zs);
                    zc::adjoint(
                        &gpu,
                        &f,
                        (integrals.0, part(&bs, 0, bq)),
                        (&mut sigma, strings),
                        (&ws, part(&cs, 0, ny)),
                        part(&zs, 0, m2),
                        (&mut sink, &mut lt, &mut yt, &mut w_act),
                        (&mut host, &mut work),
                        &mut scratch,
                    )
                    .unwrap();
                    let got = download(&budget, 0, stream, &part(&w_act, 0, a * a)).unwrap();
                    w_tangent.iter_mut().zip(got).for_each(|(t, x)| *t += x);
                }
            }
            let (gammas, gamma_dots) = (gammas.borrow(), gamma_dots.borrow());
            let p: Vec<f64> = (0..n)
                .map(|r| p_dot[r] + dot(&w_tangent, &gammas[r]) + dot(&w_now, &gamma_dots[r]))
                .collect();
            source_tangent(
                &gpu,
                &f,
                integrals,
                (part(&*a0, 0, m2), part(&*a1, 0, bq)),
                (line.0, line.1),
                (part(&ht, 0, m2), part(&lt, 0, bq)),
                (&mut xt, &mut at_),
            )
            .unwrap();
            let all = download(&budget, 0, stream, &part(&product, 0, len)).unwrap();
            (all, energy, phi, dropped, kept, None, p)
        }
    };
    let (all, energy, phi, dropped, kept, lifts, p) = got;
    let mut from = 0;
    let outputs = [m2, bq, ny, m2, m2].map(|l| {
        from += l;
        all[from - l..from].to_vec()
    });
    Eval {
        outputs,
        energy,
        phi,
        dropped,
        kept,
        lifts,
        p,
    }
}

/// `d` with each ċ_r projected off every root of `at`, where the
/// Hessian's generator u_r is ċ_r.
fn off_the_roots(at: &Point, d: &Point) -> Point {
    let n_det = at.c.len() / WEIGHTS.len();
    let roots: Vec<&[f64]> = at.c.chunks(n_det).collect();
    let mut off = d.clone();
    for c in off.c.chunks_mut(n_det) {
        for root in &roots {
            let along: f64 = c.iter().zip(*root).map(|(x, y)| x * y).sum();
            c.iter_mut().zip(*root).for_each(|(x, y)| *x -= along * y);
        }
    }
    off
}

/// Check (a) along line `k`, and that no block is refused.
fn check(k: usize) {
    let at = qd_pc_point();
    let d = line(k, &at);
    let reference = fd::read(TEST, &TAKEN, &key(k));
    let started = Instant::now();
    let got = evaluate(&at, &d, Ask::Cubic, (&WEIGHTS, None));
    eprintln!(
        "line {k}: the second line tangent in {:.2} s; dropped {:?}, kept {:.2e}",
        started.elapsed().as_secs_f64(),
        got.dropped,
        got.kept
    );
    fd::guard(TEST, &reference, &[got.energy, got.phi], GUARD);
    let mut from = 0;
    for (name, output) in NAMES.iter().zip(&got.outputs) {
        let diff = &reference.difference[0][from..from + output.len()];
        from += output.len();
        let (off, big) = (max_abs_diff(output, diff), max_abs(diff));
        let bar = (BAR + f64::EPSILON / got.kept) * big;
        eprintln!("line {k} (a) {name}: off {off:.1e} of its largest element {big:.1e}");
        assert!(
            off <= bar,
            "line {k}: {name}'s second tangent is {off:e} off the difference, past {bar:e}"
        );
    }
    let own = got.lifts.unwrap();
    assert!(own.refused(&own).is_empty(), "line {k}: a block is refused");
}

/// The lifts along line `k` with each ċ_r off the roots' span against the
/// Hessian's.
fn lifts(k: usize) {
    let at = qd_pc_point();
    let d = line(k, &at);
    // The Hessian's lifts walk the generator u, the cubic's the raw line:
    // they share the path where every ċ_r is off the roots' span.
    let off = off_the_roots(&at, &d);
    let (own, hessian) = (
        evaluate(&at, &off, Ask::Cubic, (&WEIGHTS, None))
            .lifts
            .unwrap(),
        evaluate(&at, &off, Ask::Hessian, (&WEIGHTS, None))
            .lifts
            .unwrap(),
    );
    for (ket, (a, b)) in own.lifts.iter().zip(&hessian.lifts).enumerate() {
        for (c, (a, b)) in a.iter().zip(b).enumerate() {
            eprintln!("line {k}: ket {ket}'s {:?} lift {a:?}", Class::ALL[c]);
            assert!(
                a.null == b.null && (a.lift - b.lift).abs() <= LIFTS,
                "line {k}: ket {ket}'s {:?} lift {a:?} is not the Hessian's {b:?}",
                Class::ALL[c]
            );
        }
    }
}

/// The CI line (0, 0, {ċ_r}), check (a) alone: the push gate's
/// representative of the slow whole line, which holds the lifts along both.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_pc_ci_lines_second_tangent_matches_the_differences() {
    check(1);
}

/// Slow: the line (ḣ, Ḃ, {ċ_r}) moves every builder; and the lifts along
/// both lines, two more evaluations a line (about 2 s on the GH200).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_pc_whole_lines_second_tangent_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(0);
    lifts(0);
    lifts(1);
}

/// Check (a)'s five-point differences of the raw first tangent along each
/// line, E\[W\] and Φ^SA at the point their guard (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed"); every
/// ket's dropped counts at every rung the point's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let at = qd_pc_point();
    let mut cases = BTreeMap::new();
    for k in 0..2 {
        let d = line(k, &at);
        let started = Instant::now();
        let base = evaluate(&at, &d, Ask::Tangent, (&WEIGHTS, None));
        eprintln!(
            "line {k}: one first tangent in {:.2} s; dropped {:?}, kept {:.2e}",
            started.elapsed().as_secs_f64(),
            base.dropped,
            base.kept
        );
        let tangent = |s: f64| -> Vec<f64> {
            let got = evaluate(&at.moved(&d, s), &d, Ask::Tangent, (&WEIGHTS, None));
            assert_eq!(
                got.dropped, base.dropped,
                "line {k}: the cut moved at s = {s:e}"
            );
            got.outputs.concat()
        };
        let five = |h: f64| -> Vec<f64> { FIRST_5.accumulate(h, |k| tangent(f64::from(k) * h)) };
        let (one, half, twice) = (five(TAKEN.h), five(TAKEN.h / 2.0), five(2.0 * TAKEN.h));
        eprintln!(
            "line {k} (a): the difference's largest {:.3e}, moved at h / 2 by {:.1e}, at 2h by \
             {:.1e}",
            max_abs(&one),
            max_abs_diff(&one, &half),
            max_abs_diff(&one, &twice)
        );
        cases.insert(
            key(k),
            fd::Case {
                value: vec![base.energy, base.phi],
                difference: vec![one],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
