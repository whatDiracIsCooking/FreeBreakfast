//! Runs a root's stages over the body's tenants: its RDMs, its Fock and
//! the orbitals over it, the MO blocks, and its classes.

use fb_ci::rdm::{self, rdm3, rdm3_scratch_len};
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{DeviceSlice, OP_N, OP_T, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::canonical;
use fb_mcscf::fock::{self, Matrices};
use fb_recipes::congruence;
use fb_recipes::einsum::{Block, contract, permute};

use super::body::{Body, Ctx, Once, source, whole};
use super::naf::Naf;
use super::{GPU0, Results, Shape};
use crate::class::Batch;
use crate::integrals::{Counts, MoBlocks, h2e, mo_blocks};
use crate::nevpt2::adjoint::tile_of;
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::{pc, sc};

/// Root `r`'s γ and Γ at weight 1.
fn root_rdm12(ctx: &Ctx<'_, '_>, held: &mut Held<'_>, body: &mut Body<'_>, r: usize) -> Status {
    let dim = ctx.shape.dim;
    let vector = part(&ctx.reference.vectors, r * dim, dim);
    rdm::rdm12(
        held.gpu(GPU0),
        ctx.sets,
        CiLayout::Full,
        &[1.0],
        &vector,
        &mut body.gamma,
        &mut body.gamma2,
        &mut body.rdm,
    )
}

/// Once: the active-space integrals, F^I over root 0's RDMs, and δ.
pub(super) fn integrals(
    ctx: &Ctx<'_, '_>,
    held: &mut Held<'_>,
    body: &mut Body<'_>,
    mut once: Once<'_>,
) -> Status {
    let Shape { n: m, nc, a, .. } = ctx.shape;
    let reference = ctx.reference;
    let (dims, basis) = (reference.dims, reference.basis);
    let (h, c) = (reference.h, reference.c);
    let e_core = {
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut body.h_eff, 0, a * a),
            eri: part_mut(&mut body.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut body.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut body.papa, 0, m * m * a * a),
        };
        reference.manager.active_space(
            dims,
            basis,
            held,
            (h, c, m),
            (nc, a),
            reference.e_nuc,
            (&mut body.active_space, &mut body.h_slab),
            &mut into,
        )?
    };
    root_rdm12(ctx, held, body, 0)?;
    {
        let count = body.g_packed.len();
        let mut matrices = Matrices {
            inactive: part_mut(&mut body.inactive, 0, m * m),
            active: part_mut(&mut body.active, 0, m * m),
            generalized: part_mut(&mut body.generalized, 0, m * m),
            gradient: part_mut(&mut body.g_packed, 0, count),
        };
        let into = ActiveSpaceInto {
            h_eff: part_mut(&mut body.h_eff, 0, a * a),
            eri: part_mut(&mut body.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut body.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut body.papa, 0, m * m * a * a),
        };
        fock::build(
            reference.manager,
            (dims, basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (whole(&body.gamma), whole(&body.gamma2)),
            (&mut body.fock, once.energy),
            &mut matrices,
        )?;
    }
    for (k, x) in once.delta.iter_mut().enumerate() {
        *x = if k / a == k % a { 1.0 } else { 0.0 };
    }
    // Dropped: its host end is a tenant of the lease, and what
    // reads δ is on the same stream.
    drop(
        held.gpu(GPU0)
            .stream()
            .upload(&mut body.delta, once.delta)?,
    );
    Ok(())
}

/// 1: the RDMs the Fock is over, the state average's at `average`'s
/// weights, else root `r`'s.
pub(super) fn fock_rdms(
    ctx: &Ctx<'_, '_>,
    held: &mut Held<'_>,
    body: &mut Body<'_>,
    average: Option<&[f64]>,
    r: usize,
) -> Status {
    let stage = scope!(info, "rdms");
    match average {
        Some(w) => rdm::rdm12(
            held.gpu(GPU0),
            ctx.sets,
            CiLayout::Full,
            w,
            &ctx.reference.vectors,
            &mut body.gamma,
            &mut body.gamma2,
            &mut body.rdm,
        )?,
        None => root_rdm12(ctx, held, body, r)?,
    }
    stage.end([held.gpu(GPU0).stream()])?;
    Ok(())
}

/// 2–4: F = F^I + F^A(γ), a copy of C canonicalized over it, and Rᵀ F^I R
/// sliced into the one-electron blocks.
///
/// `ai` and `mm` are `n_act²` and `n_mo²` for the BLAS.
pub(super) fn canonical_fock(
    ctx: &Ctx<'_, '_>,
    held: &mut Held<'_>,
    body: &mut Body<'_>,
    ai: i32,
    mm: i32,
) -> Status {
    let Shape {
        n, nc, nf, a, v, ..
    } = ctx.shape;
    let m = n;
    let stage = scope!(info, "fock");
    let gpu = held.gpu(GPU0);
    let on = gpu.stream();
    on.copy_device(&mut body.f, &part(&body.inactive, 0, m * m))?;
    gpu.gemv(
        OP_N,
        mm,
        ai,
        1.0,
        &body.ppaa,
        mm,
        &body.gamma,
        1.0,
        &mut body.f,
    )?;
    gpu.gemv(
        OP_N,
        mm,
        ai,
        -0.5,
        &body.papa,
        mm,
        &body.gamma,
        1.0,
        &mut body.f,
    )?;
    on.copy_device(&mut body.c_r, &ctx.reference.c)?;
    let (up, back) = canonical::canonicalize(
        gpu,
        n,
        (m, nc, a),
        &body.f,
        &mut body.c_r,
        &mut body.rot,
        &mut body.canonical,
        &mut body.info,
        body.h_canonical
            .take()
            .expect("the canonicalization's host end is home"),
        body.h_info.take().expect("the flags' host end is home"),
        &mut body.epsilon[..m],
    )?;
    body.h_info = Some(back);
    body.h_canonical = Some(turn_read!(up)?);

    // 4: Rᵀ F^I R and the one-electron blocks.
    congruence(
        gpu,
        (m, m, m, m),
        (OP_T, &body.rot),
        &body.inactive,
        (OP_N, &body.rot),
        (1.0, 0.0),
        &mut body.t,
        &mut body.fi,
    )?;
    let square = [m, m];
    for (at, extent, to) in [
        ([nc, nc], [a, a], &mut body.h1e),
        ([nc + a, nc], [v, a], &mut body.sr),
        ([nc, nf], [a, nc - nf], &mut body.si),
        ([nc + a, nf], [v, nc - nf], &mut body.sir),
    ] {
        let from = Block::of(&square, &at, &extent);
        permute(
            gpu,
            1.0,
            (&body.fi, &from),
            0.0,
            (to, &Block::whole(&extent)),
        )?;
    }
    stage.end([gpu.stream()])?;
    Ok(())
}

/// 5: the MO blocks over C_r, h2e, the blocks projected where `naf` is
/// given, and Σ_b (rb|ba) off `h1e_v_sr`; the counts the blocks are left
/// over.
pub(super) fn mo_blocks_and_h2e(
    ctx: &Ctx<'_, '_>,
    held: &mut Held<'_>,
    body: &mut Body<'_>,
    naf: Option<&mut Naf<'_>>,
) -> Result<Counts> {
    let Shape { n, nf, a, v, .. } = ctx.shape;
    // The whole set's, though an earlier root's blocks were projected.
    let (m, counts, reference) = (n, &ctx.shape.counts(), ctx.reference);
    let stage = scope!(info, "mo blocks");
    {
        // B_cv and B_vc empty: left on the host end.
        let [aa, ca, va] = &mut body.resident;
        let (aa, mut none) = split_at_mut(aa, aa.len());
        let (cv, vc) = split_at_mut(&mut none, 0);
        let mut out = MoBlocks {
            aa,
            ca: part_mut(ca, 0, ca.len()),
            va: part_mut(va, 0, va.len()),
            cv,
            vc,
        };
        mo_blocks(
            reference.manager,
            (reference.dims, reference.basis),
            held,
            part(&body.c_r, n * nf, n * (m - nf)),
            counts,
            &mut body.h_mo,
            &mut body.mo,
            &mut out,
        )?;
    }
    let gpu = held.gpu(GPU0);
    let [aa, _, va] = &body.resident;
    let blocks = MoBlocks {
        aa: whole(aa),
        ca: part(aa, 0, 0),
        va: whole(va),
        cv: part(aa, 0, 0),
        vc: part(aa, 0, 0),
    };
    h2e(gpu, counts, &blocks, &mut body.h2e, &mut body.h2e_scratch)?;
    let counts = match naf {
        Some(naf) => naf.project(gpu, body, counts)?,
        None => *counts,
    };
    let [aa, _, va] = &body.resident;
    if v > 0 {
        contract(
            gpu,
            -1.0,
            "rbq,baq->ra",
            (va, &Block::whole(&[v, a, counts.aux])),
            (aa, &Block::whole(&[a, a, counts.aux])),
            1.0,
            (&mut body.sr, &Block::whole(&[v, a])),
            &mut body.contraction,
        )?;
    }
    stage.end([gpu.stream()])?;
    Ok(counts)
}

/// Which root a stage is at, and whether under QD.
#[derive(Clone, Copy)]
pub(super) struct Root {
    /// The root.
    pub(super) r: usize,
    /// Whether the roots are QD's, on shared orbitals.
    pub(super) qd: bool,
}

/// 6: root `at.r`'s dm2 = Γ + δ_qr γ_ps, dm3, f3ca and f3ac, into `own`
/// with its γ beside them where QD gives the root its own.
pub(super) fn root_rdms<'l>(
    ctx: &Ctx<'_, '_>,
    held: &mut Held<'_>,
    body: &mut Body<'l>,
    own: Option<&mut [DeviceScratch<'l, f64>; 5]>,
    at: Root,
) -> Status {
    let Shape { a, dim, tile, .. } = ctx.shape;
    let (reference, r) = (ctx.reference, at.r);
    let stage = scope!(info, "rdms");
    if at.qd && r == 0 {
        // The state average's RDMs gave the Fock; root 0's own now.
        root_rdm12(ctx, held, body, 0)?;
    }
    let gpu = held.gpu(GPU0);

    // dm2 = Γ + δ_qr γ_ps; dm3, f3ca and f3ac, QD's in the root's own,
    // with its γ beside them.
    let [dm1_r, dm2_r, dm3_r, f3ca_r, f3ac_r] = match own {
        Some(own) => {
            let [d1, d2, d3, ca, ac] = own;
            gpu.stream().copy_device(d1, &body.gamma)?;
            [d1, d2, d3, ca, ac]
        }
        None => [
            &mut body.gamma,
            &mut body.dm2,
            &mut body.dm3,
            &mut body.f3ca,
            &mut body.f3ac,
        ],
    };
    gpu.stream().copy_device(dm2_r, &body.gamma2)?;
    let row = Block::whole(&[a, 1, 1, a]);
    for k in 0..a {
        let at = Block::of(&[a, a, a, a], &[0, k, k, 0], &[a, 1, 1, a]);
        permute(gpu, 1.0, (&*dm1_r, &row), 1.0, (&mut *dm2_r, &at))?;
    }
    rdm3(
        gpu,
        ctx.sets,
        (&part(&reference.vectors, r * dim, dim), reference.parity),
        &body.eri,
        dm3_r,
        f3ca_r,
        f3ac_r,
        &mut tile_of(tile, &mut body.walk, dim, |w| {
            rdm3_scratch_len(a, dim, w, reference.parity)
        }),
    )?;
    stage.end([gpu.stream()])?;
    Ok(())
}

/// 7: root `r`'s eight classes into `results`, SC's or PC's at no floor.
pub(super) fn classes(
    ctx: &Ctx<'_, '_>,
    held: &mut Held<'_>,
    body: &mut Body<'_>,
    results: &mut Results<'_>,
    r: usize,
) -> Status {
    let Shape {
        n: m, nc, nf, a, ..
    } = ctx.shape;
    let (counts, gpu) = (&ctx.counts, held.gpu(GPU0));
    let inputs = EnergyInputs {
        h1e: whole(&body.h1e),
        h2e: whole(&body.h2e),
        h1e_v_sr: whole(&body.sr),
        h1e_v_si: whole(&body.si),
        h1e_v_sir: whole(&body.sir),
        dm1: whole(&body.gamma),
        dm2: whole(&body.dm2),
        dm3: whole(&body.dm3),
        f3ca: whole(&body.f3ca),
        f3ac: whole(&body.f3ac),
        delta: whole(&body.delta),
        e_core: &body.epsilon[nf..nc],
        e_virt: &body.epsilon[nc + a..m],
    };
    let blocks = source(
        counts,
        &body.resident,
        &body.h_mo,
        &mut body.slots,
        &mut body.h_stage,
    );
    let at = r * 8;
    let stage = scope!(info, "classes");
    if ctx.pc {
        let classes = pc::class_energies(
            gpu,
            counts,
            &blocks,
            &inputs,
            Batch::Budget,
            0.0,
            &mut body.h_walk,
            &mut body.h_walk_info,
            &mut body.walk,
            &mut body.walk_info,
        )?;
        for (k, class) in classes.classes.iter().enumerate() {
            results.classes[at + k] = class.energy;
            results.dropped[at + k] = class.dropped as u64;
        }
        results.correlation[r] = classes.total;
    } else {
        let classes = sc::class_energies(
            gpu,
            counts,
            &blocks,
            &inputs,
            Batch::Budget,
            &mut body.h_walk,
            &mut body.walk,
        )?;
        for (k, class) in classes.classes.iter().enumerate() {
            results.classes[at + k] = class.energy;
            results.norms[at + k] = class.norm;
        }
        results.correlation[r] = classes.total;
    }
    stage.end([gpu.stream()])?;
    Ok(())
}
