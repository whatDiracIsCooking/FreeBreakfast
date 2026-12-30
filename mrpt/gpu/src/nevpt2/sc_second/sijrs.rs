//! Computes Sijrs's second line tangent, the class with no finish, for
//! [`class_energy_second`].
//!
//! # Sijrs
//!
//! Sijrs has no finish ([`crate::nevpt2::sc_hvp`], "Sijrs"): its bars are 2 θ / D
//! on the slab and −g θ / D² on the orbital energies, polynomial in B at
//! fixed ε (degree at most four) and rational in D = ε_i + ε_j − ε_a − ε_b.
//! Along the line x = (B, ε) its Ë is the sum of
//!
//! - **along B at fixed ε**, ∂²_ḂḂ + ∂_B̈: six shifted reverse walks along
//!   Ḃ by the even stencil, its centre one walk at the base point, and six
//!   along B̈ by the odd one, exact by degree as above;
//! - **the mixed part**, 2 ∂_Ḃ ∂_ε̇: the first tangent along ε̇ at fixed B,
//!   analytic ([`crate::nevpt2::sc_hvp`], "Sijrs"), at each of the six rungs along
//!   Ḃ at the odd stencil's coefficient twice, exact by degree in B;
//! - **along ε at fixed B**, ∂²_ε̇ε̇ + ∂_ε̈, analytic: one walk of the
//!   reverse's own permutes, gemms and `divide_t1` at the second tangents
//!   (1/D)″ = 2 Ḋ² / D³ − D̈ / D² and (1/D²)″ = 6 Ḋ² / D⁴ − 2 D̈ / D³, Ḋ and
//!   D̈ each applied by a scale per (i, a, b) and one per j. It gives the
//!   class's norm and energy.
//!
//! Twenty walks a line, fourteen when ẍ moves no B; the curve's walk holds
//! four slabs and both tangents' orbital energies, past the first
//! tangent's scratch, so [`second_scratch`] is its own for Sijrs.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use super::Stencil;
#[cfg(doc)]
use super::{class_energy_second, second_scratch};
use crate::class::{Batch, Class};
use crate::integrals::{Counts, ExtBlock, MoBlocks, slab, slab_adjoint};
use crate::nevpt2::adjoint::{put, read};
use crate::nevpt2::sc::{ClassEnergy, EnergyInputs, Plan, extent, fit, slab_dims, walked};
use crate::nevpt2::sc_adjoint::{EnergyBars, Seed, onto_energies, reverse, sijrs_along};
use crate::nevpt2::sc_hvp::{LINE, shift, shifted_lens};

/// [`class_energy_second`] of Sijrs (the module's "Sijrs"), the steps
/// along ẋ's and ẍ's B `s1` and `s2`, none for a tangent that moves no B:
/// along ẋ six shifted reverse walks by the even stencil, its centre a
/// walk at the base point, and at each the tangent along ε̇ at the odd
/// stencil's twice; along ẍ six by the odd stencil; then the curve along
/// the orbital energies, analytic, which gives the class's norm and
/// energy.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_second's, the two steps in the scratch's place"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's two tangents, as class_energy_second's"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "one line's stencil: every shifted pass adds into the same bars"
)]
pub(super) fn sijrs_second<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (first, second): (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        (&MoBlocks<D>, &EnergyInputs<'_>),
    ),
    (batch, s1, s2): (Batch, Option<f64>, Option<f64>),
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let lens = shifted_lens(counts);
    let shifted_len: usize = lens.iter().sum();
    let (mut held, mut work) = split_at_mut(scratch, shifted_len);
    let (e_core, e_virt) = (inputs.e_core, inputs.e_virt);
    let rungs = |s: Option<f64>| {
        s.into_iter().flat_map(|s| {
            LINE.into_iter()
                .flat_map(move |(k, w)| [1.0, -1.0].map(|sign| (s, sign, k, w)))
        })
    };
    for (s, sign, k, w) in rungs(s1) {
        let (at_inputs, at_blocks) = shift(
            gpu,
            &lens,
            (blocks, inputs),
            &[(first, 1.0)],
            sign * k * s,
            &mut held,
            (e_core, e_virt),
        )?;
        let seed = Seed::Own {
            weight: Stencil::Even.coefficient(sign, k, w, s),
            a: &[],
        };
        reverse(
            gpu,
            Class::Sijrs,
            counts,
            &at_blocks,
            &at_inputs,
            batch,
            seed,
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?;
        let c = 2.0 * Stencil::Odd.coefficient(sign, k, w, s);
        let scaled = |e: &[f64]| -> Vec<f64> { e.iter().map(|x| c * x).collect() };
        let (core_dot, virt_dot) = (scaled(first.1.e_core), scaled(first.1.e_virt));
        sijrs_along(
            gpu,
            counts,
            &at_blocks,
            &at_inputs,
            batch,
            (&core_dot, &virt_dot),
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?;
    }
    if let Some(s) = s1 {
        reverse(
            gpu,
            Class::Sijrs,
            counts,
            blocks,
            inputs,
            batch,
            Seed::Own {
                weight: Stencil::centre(s),
                a: &[],
            },
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?;
    }
    for (s, sign, k, w) in rungs(s2) {
        let (at_inputs, at_blocks) = shift(
            gpu,
            &lens,
            (blocks, inputs),
            &[(second, 1.0)],
            sign * k * s,
            &mut held,
            (e_core, e_virt),
        )?;
        let seed = Seed::Own {
            weight: Stencil::Odd.coefficient(sign, k, w, s),
            a: &[],
        };
        reverse(
            gpu,
            Class::Sijrs,
            counts,
            &at_blocks,
            &at_inputs,
            batch,
            seed,
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?;
    }
    sijrs_curve(
        gpu,
        counts,
        (blocks, inputs),
        (
            (first.1.e_core, first.1.e_virt),
            (second.1.e_core, second.1.e_virt),
        ),
        batch,
        bars,
        (lambda, frozen),
        host,
        &mut work,
    )
}

/// Sijrs's walk at a batch of `width` for [`sijrs_curve`]: four slabs, D's
/// rows w = ε_a + ε_b − ε_i and each tangent's ẇ, ε, ε̇ and ε̈ of the
/// core, the norm and energy, ones and the orbital energies' partial sums
/// and bars on the device; the host end the largest upload or read.
pub(super) fn sijrs_plan(counts: &Counts, width: usize) -> Result<Plan> {
    let (nc, nv) = (counts.core, counts.virt);
    let extent = extent(Class::Sijrs, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if !walked(Class::Sijrs, counts) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let len: usize = slab_dims(ExtBlock::Sijrs, counts, step).iter().product();
    let run = nc * step * nv;
    let rows = nc * nv * nv;
    Ok(Plan {
        step,
        device: 4 * len + 3 * (rows + nc) + 2 + 2 * run + nc * step + nc + nv,
        pinned: rows.max(run).max(nc + nv).max(2),
    })
}

/// The second derivative of Sijrs's bars at the state `inputs` along the
/// curve of the orbital energies ε + s ε̇ + s²/2 ε̈ at fixed B, `along`'s
/// ((ε̇_core, ε̇_virt), (ε̈_core, ε̈_virt)), added onto `bars` and Λ, and
/// Sijrs's norm and energy at `inputs`. Analytic, the bars being rational
/// in D (the module's "Sijrs"): with T = θ / D, A = Ḋ² T / D and C = D̈ T,
/// the slab's bar 2 θ (1/D)″ is −2 (C − 2A) / D onto Λ and the orbital
/// energies' g θ (1/D²)″ is −2 g ⊙ (C − 3A) / D², each Ḋ and D̈ by a scale
/// per (i, a, b) and one per j and each 1/D by `divide_t1`. `scratch` and
/// `host` hold [`sijrs_plan`]'s doubles at the batch.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under the walk's, or an extent
/// past the BLAS's 32-bit dispatch; a slab's, a contraction's, a copy's or
/// a divide's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[expect(
    clippy::too_many_arguments,
    reason = "sijrs_along's, both tangents in the direction's place"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one slab's forward, its two tangents, its bar and the orbital energies' sums, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "the curve's two tangents of the core and the virtual orbital energies"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital energies' rows and bars on the host, as the reverse's own Sijrs"
)]
#[track_caller]
fn sijrs_curve<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: ((&[f64], &[f64]), (&[f64], &[f64])),
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let class = Class::Sijrs;
    if !walked(class, counts) {
        return Ok(ClassEnergy::none());
    }
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            sijrs_plan(counts, w)
        })?,
    };
    let plan = sijrs_plan(counts, width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 Sijrs second tangent along the orbital energies: its scratch is {} doubles \
             and its host end {host_len}, under the {} and {} it takes",
            scratch.len(),
            plan.device,
            plan.pinned
        )));
    }
    // Not `blas_extent`, whose refusal is `Unsupported`.
    let int = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 Sijrs second tangent: {what} of {extent} is past the BLAS's 32-bit \
                 dispatch"
            ))
        })
    };
    let (step, (nc, nv)) = (plan.step, (counts.core, counts.virt));
    let (len, run, rows) = (step * nv * nc * nv, nc * step * nv, nc * nv * nv);
    let (mut g, mut rest) = split_at_mut(scratch, len);
    let (mut gl, mut rest) = split_at_mut(&mut rest, len);
    let (mut bar, mut rest) = split_at_mut(&mut rest, len);
    let (mut x, mut rest) = split_at_mut(&mut rest, len);
    let (mut w, mut rest) = split_at_mut(&mut rest, rows);
    let (mut w1, mut rest) = split_at_mut(&mut rest, rows);
    let (mut w2, mut rest) = split_at_mut(&mut rest, rows);
    let (mut eps, mut rest) = split_at_mut(&mut rest, nc);
    let (mut e1, mut rest) = split_at_mut(&mut rest, nc);
    let (mut e2, mut rest) = split_at_mut(&mut rest, nc);
    let (mut acc, mut rest) = split_at_mut(&mut rest, 2);
    let (mut ones, mut rest) = split_at_mut(&mut rest, run);
    let (mut sum_b, mut rest) = split_at_mut(&mut rest, run);
    let (mut sum_ab, mut e_bar) = split_at_mut(&mut rest, nc * step);
    let mut e_bar = part_mut(&mut e_bar, 0, nc + nv);
    // w = ε_a + ε_b − ε_i, laid [i][a][b], and its tangents the same way.
    let rows_of = |core: &[f64], virt: &[f64]| -> Vec<f64> {
        core.iter()
            .flat_map(|&ei| {
                virt.iter()
                    .flat_map(move |&ea| virt.iter().map(move |&eb| ea + eb - ei))
            })
            .collect()
    };
    let ((core1, virt1), (core2, virt2)) = along;
    for (dst, values) in [
        (&mut w, rows_of(inputs.e_core, inputs.e_virt)),
        (&mut w1, rows_of(core1, virt1)),
        (&mut w2, rows_of(core2, virt2)),
        (&mut eps, inputs.e_core.to_vec()),
        (&mut e1, core1.to_vec()),
        (&mut e2, core2.to_vec()),
        (&mut ones, vec![1.0; run]),
    ] {
        put(gpu, host, dst, values.into_iter())?;
    }
    gpu.stream().zero(&mut acc)?;
    gpu.stream().zero(&mut e_bar)?;
    let nc32 = int("n_core", nc)?;
    let mut b0 = 0;
    while b0 < nc {
        let b1 = (b0 + step).min(nc);
        let nb = b1 - b0;
        let len = nb * nv * nc * nv;
        let (k, r) = (int("a slab", len)?, nb * nv * nv);
        let r32 = int("a slab's row", r)?;
        let (mut g, mut gl, mut bar, mut x) = (
            part_mut(&mut g, 0, len),
            part_mut(&mut gl, 0, len),
            part_mut(&mut bar, 0, len),
            part_mut(&mut x, 0, len),
        );
        let laid = Block::whole(&[nc, nb, nv, nv]);
        let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
        let back = laid.permuted(&[1, 2, 0, 3]);
        let raw = Block::whole(&[nb, nv, nc, nv]);
        let eps_vir = part(&w, b0 * nv * nv, r);
        let eps_occ = part(&eps, 0, nc);
        // The forward's θ and T = θ / D, the reverse's Sijrs.
        slab(
            gpu,
            counts,
            blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &mut g,
            &mut part_mut(&mut x, 0, 0),
        )?;
        permute(gpu, 1.0, (&g, &from), 0.0, (&mut gl, &laid))?;
        permute(gpu, 2.0, (&gl, &laid), 0.0, (&mut g, &laid))?;
        permute(
            gpu,
            -1.0,
            (&gl, &laid.permuted(&[0, 1, 3, 2])),
            1.0,
            (&mut g, &laid),
        )?;
        // 1 × 1 gemms, not `fb_recipes::dot`: each sums onto the slabs
        // before, in its order.
        let mut norm = part_mut(&mut acc, 0, 1);
        gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gl, 1, &g, k, 1.0, &mut norm, 1)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        let mut energy = part_mut(&mut acc, 1, 1);
        gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gl, 1, &g, k, 1.0, &mut energy, 1)?;
        // `out = Ḋ ⊙ src`, Ḋ = ε̇_j − ẇ[i, a, b] laid [j][i][a][b] from the
        // tangent's rows `wd` and core `ed`: ẇ's slab over every j into
        // `bar`, then the two scales.
        let tangent = |src: &PartMut<'_, f64>,
                       (wd, ed): (&PartMut<'_, f64>, &PartMut<'_, f64>),
                       bar: &mut PartMut<'_, f64>,
                       out: &mut PartMut<'_, f64>|
         -> Status {
            let row = part(wd, b0 * nv * nv, r);
            gpu.gemm(
                OP_N,
                OP_N,
                r32,
                nc32,
                1,
                1.0,
                &row,
                r32,
                &part(&ones, 0, nc),
                1,
                0.0,
                bar,
                r32,
            )?;
            gpu.gemm_strided_batched(
                OP_N, OP_N, 1, 1, 1, -1.0, src, 1, 1, &*bar, 1, 1, 0.0, out, 1, 1, k,
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                r32,
                1,
                1,
                1.0,
                src,
                r32,
                i64::from(r32),
                &part(ed, 0, nc),
                1,
                1,
                1.0,
                out,
                r32,
                i64::from(r32),
                nc32,
            )
        };
        // Ḋ T into gl, C = D̈ T into x, Ḋ² T into g and A = Ḋ² T / D.
        tangent(&g, (&w1, &e1), &mut bar, &mut gl)?;
        tangent(&g, (&w2, &e2), &mut bar, &mut x)?;
        tangent(&gl, (&w1, &e1), &mut bar, &mut g)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        // The slab's bar −2 (C − 2A) / D, onto Λ.
        permute(gpu, -2.0, (&g, &laid), 1.0, (&mut x, &laid))?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut x)?;
        permute(gpu, -2.0, (&x, &back), 0.0, (&mut bar, &raw))?;
        slab_adjoint(
            gpu,
            counts,
            blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &bar,
            (&mut *lambda, frozen),
            &mut part_mut(&mut sum_ab, 0, 0),
        )?;
        // The orbital energies' −2 g ⊙ (C − 3A) / D², g built again and
        // laid.
        divide_t1(gpu, &eps_occ, &eps_vir, &mut x)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        permute(gpu, -1.0, (&g, &laid), 1.0, (&mut x, &laid))?;
        slab(
            gpu,
            counts,
            blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &mut g,
            &mut part_mut(&mut bar, 0, 0),
        )?;
        permute(gpu, 1.0, (&g, &from), 0.0, (&mut bar, &laid))?;
        gpu.gemm_strided_batched(
            OP_N, OP_N, 1, 1, 1, -2.0, &bar, 1, 1, &x, 1, 1, 0.0, &mut gl, 1, 1, k,
        )?;
        onto_energies(
            gpu,
            (nc, nv),
            (b0, nb),
            &part(&gl, 0, len),
            &part(&ones, 0, run),
            (&mut sum_b, &mut sum_ab),
            &mut e_bar,
        )?;
        b0 = b1;
    }
    let sums = read(gpu, host, &part(&acc, 0, 2))?;
    let e = read(gpu, host, &e_bar)?;
    for (to, v) in bars.e_core.iter_mut().zip(&e[..nc]) {
        *to += v;
    }
    for (to, v) in bars.e_virt.iter_mut().zip(&e[nc..]) {
        *to += v;
    }
    Ok(ClassEnergy {
        norm: sums[0],
        energy: sums[1],
        amplitudes: Vec::new(),
    })
}
