//! Runs QD-NEVPT2's couplings over the roots' own RDMs, and H_eff's
//! eigensolve.

use fb_ci::rdm::{rdm3_scratch_len, trans_rdm3, trans_rdm3_f3};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Span};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::{scope, turn_read};

use super::body::{Body, Ctx, source, whole};
use super::coupled::{Coupled, Coupling, Kets, WalkScratch};
use super::{GPU0, QdResults, QdSpans, Results, Shape, UniformSpans};
use crate::class::Batch;
use crate::integrals::BlockSource;
use crate::intermediates::reversed_f3;
use crate::nevpt2::adjoint::tile_of;
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::{qd, qd_adjoint};

/// QD's inputs and where its answers land.
pub(super) struct Qd<'x, 'q> {
    /// The state average's weights, a root each.
    pub(super) weights: &'x [f64],
    /// The reference's energies, a root each.
    pub(super) energies: &'x [f64],
    /// Where H_eff and its eigenpairs land.
    pub(super) out: &'x mut QdResults<'q>,
}

/// A pair's tenants: its transition RDMs both ways and an `n_act⁶` of
/// zeros.
struct PairSpans {
    /// A pair's transition dm1, dm2 and dm3, of (I, J) then of (J, I).
    pair: [Span<f64>; 6],
    /// A transition entry's f3ca and f3ac.
    zeros: Span<f64>,
}

/// H_eff's eigensolve's tenants.
struct EigenSpans {
    /// H_eff, then its eigenvectors in place.
    heff: Span<f64>,
    eigenvalues: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    /// H_eff and its eigenvalues up and down.
    h_heff: Span<f64>,
    h_info: Span<i32>,
}

/// QD: the couplings over `own`, the roots' own RDMs, the roots' classes
/// into `results`, then H_eff at `energies` and its eigensolve into `out`.
pub(super) fn effective_hamiltonian(
    ctx: &Ctx<'_, '_>,
    gpu: &GpuResources,
    body: &mut Body<'_>,
    spans: QdSpans,
    own: &[[DeviceScratch<'_, f64>; 5]],
    results: &mut Results<'_>,
    qd: Qd<'_, '_>,
) -> Status {
    let pairs = PairSpans {
        pair: spans.pair,
        zeros: spans.zeros,
    };
    let eigen = EigenSpans {
        heff: spans.heff,
        eigenvalues: spans.eigenvalues,
        work: spans.work,
        info: spans.info,
        h_heff: spans.h_heff,
        h_info: spans.h_info,
    };
    let c = couplings(ctx, gpu, body, own, pairs, spans.uniform, results)?;
    heff_solve(ctx, gpu, eigen, qd.energies, &c, qd.out)
}

/// The couplings C_IJ, row-major, from each element's total: the diagonal
/// once, then each pair with the kets passed back, or the uniform
/// perturber space's one solve.
fn couplings(
    ctx: &Ctx<'_, '_>,
    gpu: &GpuResources,
    body: &mut Body<'_>,
    own: &[[DeviceScratch<'_, f64>; 5]],
    spans: PairSpans,
    uniform_spans: Option<UniformSpans>,
    results: &mut Results<'_>,
) -> Result<Vec<f64>> {
    let Shape {
        n: m,
        nc,
        nf,
        a,
        roots: n_roots,
        ..
    } = ctx.shape;
    let couplings = scope!(info, "couplings");
    let base = EnergyInputs {
        h1e: whole(&body.h1e),
        h2e: whole(&body.h2e),
        h1e_v_sr: whole(&body.sr),
        h1e_v_si: whole(&body.si),
        h1e_v_sir: whole(&body.sir),
        dm1: whole(&body.delta),
        dm2: whole(&body.dm2),
        dm3: whole(&body.dm3),
        f3ca: whole(&body.f3ca),
        f3ac: whole(&body.f3ac),
        delta: whole(&body.delta),
        e_core: &body.epsilon[nf..nc],
        e_virt: &body.epsilon[nc + a..m],
    };
    let mut pairs: Vec<Option<EnergyInputs<'_>>> = (0..n_roots * n_roots).map(|_| None).collect();
    for (k, o) in own.iter().enumerate() {
        pairs[k * n_roots + k] = Some(EnergyInputs {
            dm1: whole(&o[0]),
            dm2: whole(&o[1]),
            dm3: whole(&o[2]),
            f3ca: whole(&o[3]),
            f3ac: whole(&o[4]),
            ..base
        });
    }
    // C_IJ, row-major, from each element's total.
    let mut c = (0..n_roots * n_roots).map(|_| 0.0).collect::<Vec<f64>>();
    let blocks = source(
        &ctx.counts,
        &body.resident,
        &body.h_mo,
        &mut body.slots,
        &mut body.h_stage,
    );
    let at = Coupling {
        gpu,
        blocks: &blocks,
        base,
        eri: whole(&body.eri),
        delta: whole(&body.delta),
    };
    let mut w = WalkScratch {
        walk: &mut body.walk,
        info: &mut body.walk_info,
        host: &mut body.h_walk,
        host_info: &mut body.h_walk_info,
    };
    if let Some(u) = uniform_spans {
        uniform(ctx, &at, u, pairs, &mut w, results, &mut c)?;
    } else {
        let kets = diagonal(ctx, &at, &pairs, &mut w, results, &mut c)?;
        pair_walks(ctx, &at, spans, &kets, &mut w, &mut c)?;
    }
    drop(couplings);
    Ok(c)
}

/// The uniform perturber space: every ordered pair's transition RDMs and
/// f3s, then one solve over every pair, the roots' classes its diagonal
/// elements' and `c` each element's total.
fn uniform<B: BlockSource>(
    ctx: &Ctx<'_, '_>,
    at: &Coupling<'_, B>,
    u: UniformSpans,
    pairs: Vec<Option<EnergyInputs<'_>>>,
    w: &mut WalkScratch<'_, '_>,
    results: &mut Results<'_>,
    c: &mut [f64],
) -> Status {
    let (gpu, scratch, n_roots) = (at.gpu, ctx.scratch, ctx.shape.roots);
    let dev = |span| scratch.device(GPU0, span);
    let mut off: Vec<[DeviceScratch<'_, f64>; 5]> =
        u.pairs.into_iter().map(|p| p.map(dev)).collect();
    let mut solve = dev(u.scratch);
    uniform_transitions(ctx, at, &mut off, &mut solve, &mut *w.walk)?;
    let mut pairs: Vec<Option<EnergyInputs<'_>>> = pairs;
    let ordered = (0..n_roots * n_roots).filter(|at| at / n_roots != at % n_roots);
    for (k, o) in ordered.zip(&off) {
        pairs[k] = Some(EnergyInputs {
            dm1: whole(&o[0]),
            dm2: whole(&o[1]),
            dm3: whole(&o[2]),
            f3ca: whole(&o[3]),
            f3ac: whole(&o[4]),
            ..at.base
        });
    }
    let stage = scope!(info, "uniform");
    let mut host = Some(scratch.pinned(GPU0, u.host));
    // h whole, the functional the uniform gradient differentiates.
    let given: Vec<EnergyInputs<'_>> = pairs.iter().flatten().copied().collect();
    let h = qd_adjoint::active_hamiltonian(gpu, &given, &mut host)?;
    let got = qd::pc_effective_hamiltonian_uniform(
        gpu,
        &ctx.counts,
        at.blocks,
        &pairs,
        (&h, false),
        Batch::Budget,
        0.0,
        &mut host,
        &mut *w.host_info,
        &mut solve,
        &mut *w.info,
    )?;
    for k in 0..n_roots {
        let e = &got[k * n_roots + k];
        for (j, class) in e.classes.iter().enumerate() {
            results.classes[k * 8 + j] = class.energy;
            results.dropped[k * 8 + j] = class.dropped as u64;
        }
        results.correlation[k] = e.total;
    }
    for (k, e) in got.iter().enumerate() {
        c[k] = e.total;
    }
    stage.end([gpu.stream()])?;
    Ok(())
}

/// Every ordered pair's transition dm1, dm2, dm3, f3ca and f3ac into
/// `off`: (I, J)'s built and (J, I)'s reversed from them, through `solve`,
/// the solve's scratch, idle until the solve.
fn uniform_transitions<B>(
    ctx: &Ctx<'_, '_>,
    at: &Coupling<'_, B>,
    off: &mut [[DeviceScratch<'_, f64>; 5]],
    solve: &mut DeviceScratch<'_, f64>,
    walk: &mut DeviceScratch<'_, f64>,
) -> Status {
    let Shape {
        a,
        dim,
        tile,
        roots: n_roots,
        ..
    } = ctx.shape;
    let (gpu, reference) = (at.gpu, ctx.reference);
    let vector = |k: usize| part(&reference.vectors, k * dim, dim);
    let stage = scope!(info, "transition rdms");
    // Each ordered pair's place in `off`, row-major without the diagonal.
    let slot = |i: usize, j: usize| i * (n_roots - 1) + j - usize::from(j > i);
    for i in 0..n_roots {
        for j in i + 1..n_roots {
            let (front, back) = off.split_at_mut(slot(j, i));
            // (i, j) comes before (j, i), whose slot leads `back`.
            let [d1, d2, d3, ca, ac] = &mut front[slot(i, j)];
            let [e1, e2, e3, eca, eac] = &mut back[0];
            trans_rdm3_f3(
                gpu,
                ctx.sets,
                (&vector(i), &vector(j)),
                (reference.parity, reference.parity),
                &at.eri,
                (d1, d2, d3),
                (ca, ac),
                &mut tile_of(tile, &mut *walk, dim, |w| {
                    rdm3_scratch_len(a, dim, w, reference.parity)
                }),
            )?;
            // The reversal's scratch: the solve's, idle until the
            // solve and declared at least its need.
            let work = &mut *solve;
            {
                let mut tmp = part_mut(work, 0, a.pow(6));
                for (from, to) in [(&*d1, &mut *e1), (&*d2, &mut *e2), (&*d3, &mut *e3)] {
                    qd_adjoint::reversed(gpu, a, from, &mut tmp, to)?;
                }
            }
            reversed_f3(
                gpu,
                a,
                (at.eri, at.delta),
                (whole(&*d3), whole(&*ca), whole(&*ac)),
                (eca, eac),
                work,
            )?;
        }
    }
    stage.end([gpu.stream()])?;
    Ok(())
}

/// The diagonal call: each root's classes on the shared orbitals into
/// `results` and its total onto `c`'s diagonal; returns its kets.
fn diagonal<B: BlockSource>(
    ctx: &Ctx<'_, '_>,
    at: &Coupling<'_, B>,
    pairs: &[Option<EnergyInputs<'_>>],
    w: &mut WalkScratch<'_, '_>,
    results: &mut Results<'_>,
    c: &mut [f64],
) -> Result<Kets> {
    let (gpu, n_roots) = (at.gpu, ctx.shape.roots);
    let stage = scope!(info, "diagonal");
    let diagonal = Coupled::of(ctx.pc, &ctx.counts, at, pairs, None, w)?;
    for k in 0..n_roots {
        let at = k * 8;
        match &diagonal {
            Coupled::Sc(d) => {
                let e = d[k * n_roots + k].as_ref().expect("the diagonal's element");
                for (j, class) in e.classes.iter().enumerate() {
                    results.classes[at + j] = class.energy;
                    results.norms[at + j] = class.norm;
                }
                (results.correlation[k], c[k * n_roots + k]) = (e.total, e.total);
            }
            Coupled::Pc(d) => {
                let e = d[k * n_roots + k].as_ref().expect("the diagonal's element");
                for (j, class) in e.classes.iter().enumerate() {
                    results.classes[at + j] = class.energy;
                    results.dropped[at + j] = class.dropped as u64;
                }
                (results.correlation[k], c[k * n_roots + k]) = (e.total, e.total);
            }
        }
    }
    stage.end([gpu.stream()])?;
    Ok(diagonal.kets(n_roots))
}

/// Each unordered pair's transition RDMs, (J, I)'s as (I, J)'s reversed,
/// and its call with `kets` passed back, its two totals into `c`.
fn pair_walks<B: BlockSource>(
    ctx: &Ctx<'_, '_>,
    at: &Coupling<'_, B>,
    spans: PairSpans,
    kets: &Kets,
    w: &mut WalkScratch<'_, '_>,
    c: &mut [f64],
) -> Status {
    let Shape {
        a,
        dim,
        tile,
        roots: n_roots,
        ..
    } = ctx.shape;
    let (gpu, reference, scratch) = (at.gpu, ctx.reference, ctx.scratch);
    let dev = |span| scratch.device(GPU0, span);
    let vector = |k: usize| part(&reference.vectors, k * dim, dim);
    let pairs_stage = scope!(info, "pairs");
    let mut pair: Vec<DeviceScratch<'_, f64>> = spans.pair.into_iter().map(dev).collect();
    let mut zeros = dev(spans.zeros);
    gpu.stream().zero(&mut zeros)?;
    for i in 0..n_roots {
        for j in i + 1..n_roots {
            let [d1, d2, d3, e1, e2, e3] = &mut pair[..] else {
                unreachable!("six spans")
            };
            let stage = scope!(info, "transition rdms");
            trans_rdm3(
                gpu,
                ctx.sets,
                (&vector(i), &vector(j)),
                (reference.parity, reference.parity),
                (d1, d2, d3),
                &mut tile_of(tile, &mut *w.walk, dim, |w| {
                    rdm3_scratch_len(a, dim, w, reference.parity)
                }),
            )?;
            // (J, I)'s as (I, J)'s reversed, through the walk's front.
            let mut tmp = part_mut(&mut *w.walk, 0, a.pow(6));
            for (from, to) in [(&*d1, &mut *e1), (&*d2, &mut *e2), (&*d3, &mut *e3)] {
                qd_adjoint::reversed(gpu, a, from, &mut tmp, to)?;
            }
            stage.end([gpu.stream()])?;
            let stage = scope!(info, "transition walks");
            let mut off: Vec<Option<EnergyInputs<'_>>> =
                (0..n_roots * n_roots).map(|_| None).collect();
            let transition = |d1, d2, d3| EnergyInputs {
                dm1: d1,
                dm2: d2,
                dm3: d3,
                f3ca: whole(&zeros),
                f3ac: whole(&zeros),
                ..at.base
            };
            off[i * n_roots + j] = Some(transition(whole(d1), whole(d2), whole(d3)));
            off[j * n_roots + i] = Some(transition(whole(e1), whole(e2), whole(e3)));
            let got = Coupled::of(ctx.pc, &ctx.counts, at, &off, Some(kets), w)?;
            for k in [i * n_roots + j, j * n_roots + i] {
                c[k] = got.total(k);
            }
            stage.end([gpu.stream()])?;
        }
    }
    pairs_stage.end([gpu.stream()])?;
    Ok(())
}

/// H_eff = E_I δ_IJ + ½ (C_IJ + C_JI) and its eigensolve on gpu0, read
/// once, each eigenvector signed so its largest-magnitude component is
/// positive.
fn heff_solve(
    ctx: &Ctx<'_, '_>,
    gpu: &GpuResources,
    spans: EigenSpans,
    energies: &[f64],
    c: &[f64],
    out: &mut QdResults<'_>,
) -> Status {
    let (scratch, n_roots) = (ctx.scratch, ctx.shape.roots);
    let dev = |span| scratch.device(GPU0, span);
    for i in 0..n_roots {
        for j in 0..n_roots {
            let e = if i == j { energies[i] } else { 0.0 };
            out.heff[i * n_roots + j] = e + 0.5 * (c[i * n_roots + j] + c[j * n_roots + i]);
        }
    }
    let mut heff = dev(spans.heff);
    let (mut w, mut work) = (dev(spans.eigenvalues), dev(spans.work));
    let mut flag = scratch.device(GPU0, spans.info);
    let mut host = scratch.pinned(GPU0, spans.h_heff);
    host[..n_roots * n_roots].copy_from_slice(out.heff);
    let host = turn_read!(gpu.stream().upload(&mut heff, host)?)?;
    gpu.syevd(n_roots, &mut heff, &mut w, &mut work, &mut flag)?;
    let flags = turn_read!((gpu.stream()).download(scratch.pinned(GPU0, spans.h_info), &flag)?)?;
    if flags[0] != 0 {
        return Err(Error::numerical(format!(
            "nevpt2 QD: H_eff's eigensolve returned flag {}",
            flags[0]
        )));
    }
    let host = turn_read!(gpu.stream().download(host, &heff)?)?;
    out.eigenvectors.copy_from_slice(&host[..n_roots * n_roots]);
    let host = turn_read!(gpu.stream().download(host, &w)?)?;
    out.eigenvalues.copy_from_slice(&host[..n_roots]);
    // Each column signed so its largest-magnitude component is positive.
    for column in out.eigenvectors.chunks_mut(n_roots) {
        let largest = column
            .iter()
            .copied()
            .fold(0.0_f64, |l, x| if x.abs() > l.abs() { x } else { l });
        if largest < 0.0 {
            column.iter_mut().for_each(|x| *x = -*x);
        }
    }
    Ok(())
}
