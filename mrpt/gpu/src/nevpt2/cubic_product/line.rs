//! Holds a single state's second line tangent: one body over SC's or PC's
//! walks, its scratch and its even stencil over the reverse pass.
//!
//! # The line on the bars
//!
//! The adjoint is Jᵀ Ē, Ē the class walk's bars on the builders' outputs
//! and J their Jacobian, so along a straight line e of (h, B, c) its second
//! derivative is J̈ᵀ Ē + 2 J̇ᵀ Ė + Jᵀ Ë (eq. `line`). All three are the second
//! derivative at 0 of one function,
//!
//! ```text
//! g(t) = J(I + t e)ᵀ (Ē + t Ė + ½ t² Ë)
//! ```
//!
//! [`sc_adjoint`]'s reverse pass at the shifted inputs seeded with the bars'
//! Taylor line in the walk's place. Ė is the walk's second order
//! ([`class_energies_hvp_partnered`]) and Ë [`class_energy_second`] of every
//! class along [`builders_tangent`]'s and [`builders_second`]'s outputs, the
//! class multipliers differentiated analytically there. At fixed bars J is a
//! polynomial of degree at most four along the line (the builders' outputs
//! are of degree five, [`builders_second`]), so g is of degree six and the
//! even stencil
//!
//! ```text
//! Σ_k w_k [g(k t) + g(−k t) − 2 g(0)] / (k t)²,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//! ```
//!
//! exact through degree seven, is its second derivative exactly, not a
//! difference: the step is chosen for rounding alone, the power of two
//! nearest an eighth of the smallest of ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖ and 1 / ‖u‖.
//! Seven reverse passes, the centre's at Ē. The walk's bars on B's blocks
//! reach Λ by a constant map, so their second derivative is Ë's alone,
//! which [`class_energy_second`] adds onto Λ̈ before the passes.
//!
//! **Φ's share** at fixed z^c is a cubic along the same line, Φ reading no
//! h, so the same stencil over [`zc::adjoint`] at the shifted (B, c) is its
//! second derivative exactly, each rung at z scaled by its weight, since
//! Φ's adjoint is linear in z; h̄^Φ = z does not move.
//!
//! # X and A
//!
//! The orbital source term X = 2 h h̄ + 2 Σ_L B^L Λ_L at the summed adjoint
//! has the second derivative
//!
//! ```text
//! Ẍ = 2 h ḧ̄ + 2 Σ_L B^L Λ̈_L + 4 ḣ ḣ̄ + 4 Σ_L Ḃ^L Λ̇_L,    Ä = Ẍ − Ẍᵀ
//! ```
//!
//! along the straight (h, B) of the line, which is [`source_tangent`] at
//! the first tangents doubled in the adjoint's place.

use std::ops::DerefMut;

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use crate::integrals::MoBlocks;
use crate::nevpt2::adjoint::{Built, Field, Functional, Shape, cut, read, sc_adjoint, symmetrize};
use crate::nevpt2::hessian_product::{
    adjoint_tangent, phi_tangent, phi_tangent_scratch, source_tangent,
};
use crate::nevpt2::sc::{ClassEnergies, ClassEnergy, EnergyInputs};
use crate::nevpt2::sc_adjoint::EnergyBars;
#[cfg(doc)]
use crate::nevpt2::sc_hvp::class_energies_hvp_partnered;
#[cfg(doc)]
use crate::nevpt2::sc_second::class_energy_second;
use crate::nevpt2::tangent::{builders_second, builders_tangent};
use crate::nevpt2::zc;

/// How far |c|² may sit from 1, [`sc_hessian_product`](crate::nevpt2::hessian_product::sc_hessian_product)'s bound.
const UNIT: f64 = 1e-10;

/// The even stencil's weights, rung k = 1, 2, 3 (the module's "The line on
/// the bars").
pub(super) const WEIGHTS: [f64; 3] = [1.5, -0.6, 0.1];

/// The walk's bars' fields in [`EnergyBars`]' order.
const WALK: [Field; 10] = [
    Field::H1e,
    Field::H2e,
    Field::Sr,
    Field::Si,
    Field::Sir,
    Field::Dm1,
    Field::Dm2,
    Field::Dm3,
    Field::F3ca,
    Field::F3ac,
];

/// Each walk field's run in a set of the walk's bars, laid one after
/// another in [`WALK`]'s order.
pub(super) fn runs(s: &Shape) -> [(usize, usize); 10] {
    let mut at = 0;
    WALK.map(|field| {
        let len = s.run(field).1;
        at += len;
        (at - len, len)
    })
}

/// The doubles of one set of the walk's bars.
fn walk_len(s: &Shape) -> usize {
    runs(s).iter().map(|r| r.1).sum()
}

/// The held head over `n_det` determinants: the two stacked directions
/// (the line and the curve's (0, 0, ĉ″)), the builders' value and two
/// sets of outputs, the bars and their tangent, the base adjoint and its
/// two first tangents, the three sets of the walk's bars, the shifted
/// point and a pass's adjoint, z's rung, a sink each for h̄^Φ and 𝒲, and a
/// dot.
fn held_len(f: &Functional, n_det: usize) -> usize {
    let (m2, a) = (f.n_mo() * f.n_mo(), f.counts.act);
    let set = m2 + f.counts.aux * m2 + n_det;
    7 * set
        + 3 * f.outputs_len()
        + 2 * f.arrays_len()
        + 3 * walk_len(&Shape::of(f))
        + 2 * m2
        + a * a
        + 1
}

/// The `(device, pinned, host work)` doubles of the line's scratch at `f`'s
/// shape over the sigma `sigma` lays out: the held head beside the most of
/// [`adjoint_tangent`]'s at the walks' `walks`, [`builders_tangent`]'s, the
/// bars' second tangent's `second`, [`sc_adjoint`]'s, [`zc::adjoint`]'s and
/// [`phi_tangent`]'s, which take the rest in turn; the host end the most of
/// theirs, and the host work [`zc::adjoint`]'s.
pub(super) fn line_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    walks: (usize, usize),
    second: (usize, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let at = f.adjoint_tangent_scratch(n_det, walks)?;
    let tangent = f.tangent_scratch(n_det)?;
    let adjoint = f.adjoint_scratch(n_det)?;
    let zc = zc::adjoint_scratch(f, 1, sigma);
    let phi = phi_tangent_scratch(f, sigma);
    let device = [at.0, tangent.0, second.0, adjoint.0, zc.0, phi.0]
        .into_iter()
        .fold(0, usize::max);
    let pinned = [at.1, tangent.1, second.1, adjoint.1, zc.1, phi.1]
        .into_iter()
        .fold(0, usize::max);
    Ok((held_len(f, n_det) + device, pinned, zc.2.max(phi.2)))
}

/// The builders' value at a point or along a line, as the class walks
/// take it: its MO blocks and its energy inputs.
pub(super) type At<'b, 'i> = (&'b MoBlocks<Part<'b, f64>>, &'b EnergyInputs<'i>);

/// What a class walk writes: the bars, Λ and its frozen offset, the host
/// end and the scratch.
pub(super) struct Room<'r, 'b, 'l, 's, H> {
    pub(super) bars: &'r mut EnergyBars<'b>,
    pub(super) lambda: &'r mut PartMut<'l, f64>,
    pub(super) frozen: usize,
    pub(super) host: &'r mut Option<H>,
    pub(super) scratch: &'r mut PartMut<'s, f64>,
}

/// The second line tangent's one body over the walks `walks` (the module's
/// "The line on the bars"): the class walk backwards, its second order
/// (given the line's CI part u along the line, none along the curve's
/// (0, 0, ĉ″)) and every class's bars' second tangent along the builders'
/// first and second tangents, onto the bars and Λ̈. It returns the walk's
/// energies, Φ and the second order's along the line; `who` names the
/// product in its errors.
#[expect(
    clippy::too_many_arguments,
    reason = "the public products', and the walks"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the curve, the first tangents, the bars' second tangent, the passes, Φ's, X and A, and the sphere's terms, in order"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital energies' bars, a double an orbital"
)]
#[track_caller]
pub(super) fn line_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, z, who): (Part<'_, f64>, Part<'_, f64>, &str),
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    (walk, mut hvp, mut second): (
        impl FnOnce(
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        impl FnMut(
            &Built<'_>,
            &Built<'_>,
            Option<Part<'_, f64>>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
        impl FnMut(
            At<'_, '_>,
            (At<'_, '_>, At<'_, '_>),
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Status,
    ),
) -> Result<(ClassEnergies, f64, R)> {
    let s = Shape::of(f);
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, bq, n_det) = (m * m, q * m * m, vector.len());
    let (outputs, arrays, walk_set) = (f.outputs_len(), f.arrays_len(), walk_len(&s));
    let held = held_len(f, n_det);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under the {held} its head holds",
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (ni, mi, bqi) = (
        blas("n_det", n_det)?,
        blas("n_mo²", m2)?,
        blas("n_aux n_mo²", bq)?,
    );
    let stream = gpu.stream();

    let (mut h2, mut rest) = split_at_mut(scratch, 2 * m2);
    let (mut b2, mut rest) = split_at_mut(&mut rest, 2 * bq);
    let (mut c2, mut rest) = split_at_mut(&mut rest, 2 * n_det);
    let (mut value, mut rest) = split_at_mut(&mut rest, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, 2 * outputs);
    let (mut bars, mut rest) = split_at_mut(&mut rest, arrays);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, arrays);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut h_t, mut rest) = split_at_mut(&mut rest, 2 * m2);
    let (mut lambda_t, mut rest) = split_at_mut(&mut rest, 2 * bq);
    let (mut y_t, mut rest) = split_at_mut(&mut rest, 2 * n_det);
    let (mut e0, mut rest) = split_at_mut(&mut rest, walk_set);
    let (mut e1, mut rest) = split_at_mut(&mut rest, walk_set);
    let (mut e2, mut rest) = split_at_mut(&mut rest, walk_set);
    let (mut h_s, mut rest) = split_at_mut(&mut rest, m2);
    let (mut b_s, mut rest) = split_at_mut(&mut rest, bq);
    let (mut c_s, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut h_p, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda_p, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_p, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut z_s, mut rest) = split_at_mut(&mut rest, m2);
    let (mut sink, mut rest) = split_at_mut(&mut rest, m2);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut dot, mut work_d) = split_at_mut(&mut rest, 1);
    let mut inner = |x: &Part<'_, f64>, v: &Part<'_, f64>, n: i32, host: &mut Option<H>| {
        inner_product(gpu, (x, v, n), &mut dot, host)
    };

    // The curve: u = ċ − α c and ĉ″ = −2 α u − |u|² c, the two stacked
    // directions (ḣ, Ḃ, u) and (0, 0, ĉ″).
    let norm2 = inner(&vector, &vector, ni, host)?;
    if (norm2 - 1.0).abs() > UNIT {
        return Err(Error::config(format!(
            "{who}: |c|² is {norm2:.17}: the vector must be a unit vector within {UNIT:e}"
        )));
    }
    let (h_dot, b_dot, c_dot) = line;
    let alpha = inner(&vector, &c_dot, ni, host)?;
    let (whole_m, whole_b, whole_c) = (
        Block::whole(&[m2]),
        Block::whole(&[bq]),
        Block::whole(&[n_det]),
    );
    stream.zero(&mut h2)?;
    stream.zero(&mut b2)?;
    stream.copy_device(&mut part_mut(&mut h2, 0, m2), &h_dot)?;
    stream.copy_device(&mut part_mut(&mut b2, 0, bq), &b_dot)?;
    {
        let (mut u, mut curve) = split_at_mut(&mut c2, n_det);
        stream.copy_device(&mut u, &c_dot)?;
        permute(gpu, -alpha, (&vector, &whole_c), 1.0, (&mut u, &whole_c))?;
        stream.zero(&mut curve)?;
        permute(
            gpu,
            -2.0 * alpha,
            (&u, &whole_c),
            0.0,
            (&mut curve, &whole_c),
        )?;
    }
    let u = part(&c2, 0, n_det);
    let uu = inner(&u, &u, ni, host)?;
    {
        let mut curve = part_mut(&mut c2, n_det, n_det);
        permute(gpu, -uu, (&vector, &whole_c), 1.0, (&mut curve, &whole_c))?;
    }
    let u = part(&c2, 0, n_det);

    // E_corr's adjoint and its first tangents along both, the walk's bars
    // Ē and the line's Ė kept as they are handed over.
    let mut energy_host = [0, 1, 2].map(|_| (vec![0.0; s.c], vec![0.0; s.v]));
    let mut next = 0;
    let mut along = None;
    let (energies, _) = {
        let [h0, h1, _] = &mut energy_host;
        adjoint_tangent(
            gpu,
            f,
            (h_mo, b_mo),
            strings,
            &vector,
            (
                part(&h2, 0, 2 * m2),
                part(&b2, 0, 2 * bq),
                part(&c2, 0, 2 * n_det),
            ),
            (
                |x: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 lambda,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let energies = walk(x, bars, lambda, host, scratch)?;
                    keep(gpu, &s, bars, &mut e0, h0)?;
                    Ok(energies)
                },
                |x: &Built<'_>,
                 dot: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 lambda,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let first = next == 0;
                    next += 1;
                    let got = hvp(x, dot, first.then_some(u), bars, lambda, host, scratch)?;
                    if first {
                        keep(gpu, &s, bars, &mut e1, h1)?;
                        along = Some(got);
                    }
                    Ok(())
                },
            ),
            (&mut value, &mut tangents, &mut bars, &mut bar_dot),
            (&mut h_bar, &mut lambda, &mut y),
            (&mut h_t, &mut lambda_t, &mut y_t),
            host,
            &mut work_d,
        )?
    };
    let along = along.ok_or_else(|| Error::config(format!("{who}: the line took no walk")))?;

    // Φ's adjoint onto E_corr's and its first tangents onto theirs.
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        (&[1.0], vector),
        z,
        (&mut h_bar, &mut lambda, &mut y, &mut w_act),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    phi_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        vector,
        z,
        (part(&b2, 0, 2 * bq), part(&c2, 0, 2 * n_det)),
        (&mut lambda_t, &mut y_t),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;

    // Ë along the line: every class's bars' second tangent, its blocks'
    // onto Λ̈ symmetrized.
    let (mut h_out, mut rest) = split_at_mut(product, m2);
    let (mut lambda_out, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_out, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut x_out, mut a_out) = split_at_mut(&mut rest, m2);
    stream.zero(&mut lambda_out)?;
    stream.zero(&mut e2)?;
    {
        let (mut first_set, mut second_set) = split_at_mut(&mut tangents, outputs);
        let (v, firsts) = builders_tangent(
            gpu,
            f,
            (h_mo, b_mo),
            strings,
            &vector,
            (part(&h2, 0, m2), part(&b2, 0, bq), u),
            (&mut value, &mut first_set),
            host,
            &mut work_d,
        )?;
        let seconds = builders_second(
            gpu,
            f,
            b_mo,
            strings,
            &vector,
            (part(&b2, 0, bq), u),
            (&v, &firsts),
            &mut second_set,
            host,
            &mut work_d,
        )?;
        let (first, second_built) = (&firsts[0].built, &seconds[0].built);
        let (dot_blocks, dot_inputs) = (first.blocks(), first.inputs());
        let (ddot_blocks, ddot_inputs) = (second_built.blocks(), second_built.inputs());
        let (blocks, inputs) = (v.built.blocks(), v.built.inputs());
        let [_, _, (core, virt)] = &mut energy_host;
        let mut lens = runs(&s).map(|r| r.1).into_iter();
        let mut rest = part_mut(&mut e2, 0, walk_set);
        cut!(rest, lens; h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac);
        let mut bars2 = EnergyBars {
            h1e,
            h2e,
            h1e_v_sr: sr,
            h1e_v_si: si,
            h1e_v_sir: sir,
            dm1,
            dm2,
            dm3,
            f3ca,
            f3ac,
            e_core: core,
            e_virt: virt,
        };
        second(
            (&blocks, &inputs),
            ((&dot_blocks, &dot_inputs), (&ddot_blocks, &ddot_inputs)),
            &mut bars2,
            (&mut lambda_out, f.frozen),
            host,
            &mut work_d,
        )?;
    }
    symmetrize(gpu, &mut lambda_out, (m, q), &mut work_d, f.tile_bytes)?;

    // The passes along the line at the bars' Taylor line, and Φ's at z by
    // the rung's weight, onto ḧ̄, Λ̈ and ỹ″.
    stream.zero(&mut h_out)?;
    stream.zero(&mut y_out)?;
    let step = {
        let mut ratio = |d: &Part<'_, f64>, x: &Part<'_, f64>, n: i32| -> Result<f64> {
            let dd = inner(d, d, n, host)?;
            Ok(match dd {
                0.0 => 0.0,
                _ => (dd / inner(x, x, n, host)?).sqrt(),
            })
        };
        let r = ratio(&h_dot, &h_mo, mi)?
            .max(ratio(&b_dot, &b_mo, bqi)?)
            .max(uu.sqrt());
        (r > 0.0).then(|| (1.0 / (8.0 * r)).log2().round().exp2())
    };
    if let Some(t) = step {
        let rungs = WEIGHTS.iter().enumerate().flat_map(|(k, &w)| {
            let at = (k + 1) as f64 * t;
            [(at, w / (at * at)), (-at, w / (at * at))]
        });
        let centre: f64 = WEIGHTS
            .iter()
            .enumerate()
            .map(|(k, &w)| -2.0 * w / ((k + 1) as f64 * t).powi(2))
            .sum();
        for (at, weight) in std::iter::once((0.0, centre)).chain(rungs) {
            stream.copy_device(&mut h_s, &h_mo)?;
            permute(gpu, at, (&h_dot, &whole_m), 1.0, (&mut h_s, &whole_m))?;
            stream.copy_device(&mut b_s, &b_mo)?;
            permute(gpu, at, (&b_dot, &whole_b), 1.0, (&mut b_s, &whole_b))?;
            stream.copy_device(&mut c_s, &vector)?;
            permute(gpu, at, (&u, &whole_c), 1.0, (&mut c_s, &whole_c))?;
            let line_bars = [(&e0, 1.0), (&e1, at), (&e2, 0.5 * at * at)];
            let [h0, h1, h2] = &energy_host;
            sc_adjoint(
                gpu,
                f,
                (part(&h_s, 0, m2), part(&b_s, 0, bq)),
                strings,
                (&c_s, Parity::None),
                |_: &Built<'_>,
                 to: &mut EnergyBars<'_>,
                 _,
                 _: &mut Option<H>,
                 _: &mut PartMut<'_, f64>| {
                    seed(gpu, &s, &line_bars, [h0, h1, h2], to)?;
                    Ok(ClassEnergies {
                        classes: std::array::from_fn(|_| ClassEnergy::none()),
                        total: 0.0,
                    })
                },
                (&mut part_mut(&mut value, 0, arrays), &mut bars),
                (&mut h_p, &mut lambda_p, &mut y_p),
                host,
                &mut work_d,
            )?;
            permute(gpu, weight, (&h_p, &whole_m), 1.0, (&mut h_out, &whole_m))?;
            permute(
                gpu,
                weight,
                (&lambda_p, &whole_b),
                1.0,
                (&mut lambda_out, &whole_b),
            )?;
            permute(gpu, weight, (&y_p, &whole_c), 1.0, (&mut y_out, &whole_c))?;
            stream.zero(&mut z_s)?;
            permute(gpu, weight, (&z, &whole_m), 0.0, (&mut z_s, &whole_m))?;
            zc::adjoint(
                gpu,
                f,
                (h_mo, part(&b_s, 0, bq)),
                (&mut *sigma, strings),
                (&[1.0], part(&c_s, 0, n_det)),
                part(&z_s, 0, m2),
                (&mut sink, &mut lambda_out, &mut y_out, &mut w_act),
                (&mut *host, &mut *work),
                &mut work_d,
            )?;
        }
    }

    // The curve's raw first tangent along (0, 0, ĉ″).
    permute(
        gpu,
        1.0,
        (&part(&h_t, m2, m2), &whole_m),
        1.0,
        (&mut h_out, &whole_m),
    )?;
    permute(
        gpu,
        1.0,
        (&part(&lambda_t, bq, bq), &whole_b),
        1.0,
        (&mut lambda_out, &whole_b),
    )?;
    permute(
        gpu,
        1.0,
        (&part(&y_t, n_det, n_det), &whole_c),
        1.0,
        (&mut y_out, &whole_c),
    )?;

    // Ẍ and Ä: the source tangent at the first tangents doubled.
    permute(
        gpu,
        2.0,
        (&part(&h_t, 0, m2), &whole_m),
        0.0,
        (&mut h_p, &whole_m),
    )?;
    permute(
        gpu,
        2.0,
        (&part(&lambda_t, 0, bq), &whole_b),
        0.0,
        (&mut lambda_p, &whole_b),
    )?;
    source_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (part(&h_p, 0, m2), part(&lambda_p, 0, bq)),
        (h_dot, b_dot),
        (part(&h_out, 0, m2), part(&lambda_out, 0, bq)),
        (&mut x_out, &mut a_out),
    )?;

    // The sphere's terms (the module's "On the sphere").
    let (yv, ydot) = (part(&y, 0, n_det), part(&y_t, 0, n_det));
    let cy = inner(&vector, &yv, ni, host)?;
    let uy = inner(&u, &yv, ni, host)?;
    let c_ydot = inner(&vector, &ydot, ni, host)?;
    let u_ydot = inner(&u, &ydot, ni, host)?;
    let c_yddot = inner(&vector, &part(&y_out, 0, n_det), ni, host)?;
    let k_u = 4.0 * alpha * cy - 2.0 * uy - 2.0 * c_ydot;
    let k_c = (3.0 * uu - 2.0 * alpha * alpha) * cy + 4.0 * alpha * uy + 2.0 * alpha * c_ydot
        - 2.0 * u_ydot
        - c_yddot;
    for (scale, from) in [
        (-2.0 * alpha, ydot),
        (2.0 * alpha * alpha - uu, yv),
        (k_u, u),
        (k_c, vector),
    ] {
        permute(gpu, scale, (&from, &whole_c), 1.0, (&mut y_out, &whole_c))?;
    }
    Ok((energies, phi, along))
}

/// ⟨x, v⟩ over `n` doubles, through `dot` and the host end.
pub(super) fn inner_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (x, v, n): (&Part<'_, f64>, &Part<'_, f64>, i32),
    dot: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<f64> {
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    gpu.gemv(OP_T, n, 1, 1.0, x, n, v, 0.0, dot)?;
    Ok(read(gpu, host, &*dot)?[0])
}

/// The walk's bars `bars` into one set `to` laid out by [`runs`], the
/// orbital energies' into `host`.
fn keep(
    gpu: &GpuResources,
    s: &Shape,
    bars: &EnergyBars<'_>,
    to: &mut PartMut<'_, f64>,
    host: &mut (Vec<f64>, Vec<f64>),
) -> Status {
    let from = [
        &bars.h1e,
        &bars.h2e,
        &bars.h1e_v_sr,
        &bars.h1e_v_si,
        &bars.h1e_v_sir,
        &bars.dm1,
        &bars.dm2,
        &bars.dm3,
        &bars.f3ca,
        &bars.f3ac,
    ];
    for ((at, len), from) in runs(s).into_iter().zip(from) {
        if len > 0 {
            gpu.stream().copy_device(&mut part_mut(to, at, len), from)?;
        }
    }
    host.0.copy_from_slice(bars.e_core);
    host.1.copy_from_slice(bars.e_virt);
    Ok(())
}

/// The walk's bars `to` seeded with Σ_k c_k E_k over the sets and scales
/// `sets` and their orbital energies' `host`, a set of zero scale skipped.
fn seed(
    gpu: &GpuResources,
    s: &Shape,
    sets: &[(&PartMut<'_, f64>, f64); 3],
    host: [&(Vec<f64>, Vec<f64>); 3],
    to: &mut EnergyBars<'_>,
) -> Status {
    let into = [
        &mut to.h1e,
        &mut to.h2e,
        &mut to.h1e_v_sr,
        &mut to.h1e_v_si,
        &mut to.h1e_v_sir,
        &mut to.dm1,
        &mut to.dm2,
        &mut to.dm3,
        &mut to.f3ca,
        &mut to.f3ac,
    ];
    for ((at, len), into) in runs(s).into_iter().zip(into) {
        if len == 0 {
            continue;
        }
        let whole = Block::whole(&[len]);
        let mut beta = 0.0;
        for &(set, scale) in sets.iter().filter(|(_, scale)| *scale != 0.0) {
            permute(
                gpu,
                scale,
                (&part(set, at, len), &whole),
                beta,
                (&mut *into, &whole),
            )?;
            beta = 1.0;
        }
    }
    for (i, e) in to.e_core.iter_mut().enumerate() {
        *e = sets.iter().zip(host).map(|((_, c), h)| c * h.0[i]).sum();
    }
    for (i, e) in to.e_virt.iter_mut().enumerate() {
        *e = sets.iter().zip(host).map(|((_, c), h)| c * h.1[i]).sum();
    }
    Ok(())
}
