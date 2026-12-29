//! k = 2 of N (`docs/nevpt2_cubic.md`, "The correlation energy's third
//! derivative"): the second-derivative integrals at the first-order
//! adjoints, by [`adjoint_xy`](fb_mcscf::adjoint_xy)'s build at each
//! coordinate's,
//!
//! ```text
//! S_ABC = Σ_(AB|C) ⟨I^AB, â^C⟩        â^C = 𝔞^C + κ^C a − a κ^C
//! ```
//!
//! 𝔞^C the first-order adjoint of coordinate C and the one-index term
//! κ^C a − a κ^C, on h̄ and each Λ_Q, carrying ⟨N_I, O(I^AB, κ^C)⟩, since
//! ⟨a, O(M, κ)⟩ = ⟨κ a − a κ, M⟩. With Φ^C = ⟨I^AB, â^C⟩ the Hessian's
//! skeleton at â^C, the sum over the splits puts Φ^C_AB at (A, B, C),
//! (A, C, B) and (C, A, B). Any first-order adjoint serves: Φ's at z^c,C
//! and E^corr\[W\]'s are the same call.
//!
//! The caller hands a run of coordinates' 𝔞^C and κ^C at a time, as many
//! as its device room holds; each coordinate is one build, its walk its
//! own, and its Φ^C onto the sum before the next.

use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, OP_N, OP_T, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::PointCharge;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::nevpt2::adjoint::Functional;
use fb_mcscf::adjoint_xy::{Skeleton, Tenants};
use fb_mcscf::gradient::MoAdjoint;

/// The GPU the one-index terms run on, the build's.
const GPU0: usize = 0;

/// The `(device, pinned)` doubles [`skeleton_second`] takes beside the
/// build's tenants: â^C's h̄, X and Λ (`2 n_mo² + n_aux n_mo²`), which the
/// host end reads down.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic::skeleton_second::skeleton_second_scratch;
/// use fb_mrpt::nevpt2::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(skeleton_second_scratch(&f), (12 * 121, 12 * 121));
/// ```
#[must_use]
pub fn skeleton_second_scratch(f: &Functional) -> (usize, usize) {
    let m2 = f.n_mo() * f.n_mo();
    let len = (2 + f.counts.aux) * m2;
    (len, len)
}

/// The run's share of k = 2 (the module's sum) added onto `into`,
/// `(3 n_atom)³` at `(A n + B) n + C`, for the coordinates `run` of C.
///
/// The build's own arguments come first, as [`Tenants::build`] takes them
/// (`tenants` carved once for the body, the manager, its dimensions and
/// bases, the GPU guards, then C, h, the metric and M¹, and S^x and h^x),
/// and `charges` the nuclei the host's potential Hessian takes. Then on
/// gpu0 the point's `(h_MO, B_MO)` and N's adjoint `(h̄, Λ)`, symmetric in
/// [`MoAdjoint`]'s layouts, and the run's first-order adjoints `(h̄^C, Λ^C)`
/// and κ^C, the total κ_nr + κ_oo, `n_mo²` column-major and antisymmetric,
/// stacked a coordinate each in `run`'s order. `pieces` is the build's
/// host end, reused coordinate by coordinate; `scratch` and the host end
/// hold [`skeleton_second_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`skeleton_second_scratch`]'s, or an extent past the BLAS's 32-bit
/// dispatch, before anything is enqueued; a gemm's, a copy's or a read's
/// failure, and [`Tenants::build`]'s.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it; and
/// [`Tenants::build`]'s.
#[debug_requires(
    eq!(f.counts.aux, eri.0.n_aux) && eq!(c.len(), eri.0.n_ao * f.n_mo()),
    "the functional is over the manager's aux functions and C's orbitals"
)]
#[debug_requires(
    eq!(point.0.len(), f.n_mo() * f.n_mo()) && eq!(adjoint.0.len(), point.0.len()),
    "h and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(point.1.len(), f.counts.aux * f.n_mo() * f.n_mo()) && eq!(adjoint.1.len(), point.1.len()),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(
    le!(run.start, run.end) && le!(run.end, 3 * eri.1.0.natoms() as usize),
    "the run is of the coordinates"
)]
#[debug_requires(
    eq!(first_order.0.len(), run.len() * point.0.len())
        && eq!(first_order.1.len(), run.len() * point.1.len())
        && eq!(kappa.len(), first_order.0.len()),
    "a first-order adjoint and a κ a coordinate of the run"
)]
#[debug_requires(
    eq!(into.len(), (3 * eri.1.0.natoms() as usize).pow(3)),
    "the sum is (3 n_atom)³"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the build's arguments, then the point, the two adjoints, κ and the ends, each once"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the one-index terms, the build and the sum, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the build's pairs, spelled out once"
)]
#[track_caller]
pub fn skeleton_second<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    tenants: &mut Tenants<'_>,
    f: &Functional,
    manager: &EriManager,
    eri: (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    (c, h): (Part<'_, f64>, Part<'_, f64>),
    (metric, m1): (Part<'_, f64>, Part<'_, f64>),
    (ao, charges): ((&[f64], &[f64]), &[PointCharge]),
    point: (Part<'_, f64>, Part<'_, f64>),
    adjoint: (Part<'_, f64>, Part<'_, f64>),
    run: Range<usize>,
    first_order: (Part<'_, f64>, Part<'_, f64>),
    kappa: Part<'_, f64>,
    (host, scratch): (&mut Option<H>, &mut impl DeviceSliceMut<f64>),
    pieces: Skeleton<'_>,
    into: &mut [f64],
) -> Status {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq) = (m * m, q * m * m);
    let (dims, bases) = eri;
    let nx = 3 * bases.0.natoms() as usize;
    let (need, pinned) = skeleton_second_scratch(f);
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 cubic k = 2: the scratch is {} doubles and the host end {room}, under the \
             {need} and {pinned} it takes",
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 cubic k = 2: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, qi, qmi) = (
        blas("n_mo", m)?,
        blas("n_aux", q)?,
        blas("n_aux n_mo", q * m)?,
    );
    let _ = blas("n_aux n_mo²", bq)?;
    let stride = (q * m) as i64;
    let (h_mo, b_mo) = point;
    let (h_bar, lambda) = adjoint;
    let (first_h, first_l) = first_order;
    let (mut hat, _) = split_at_mut(scratch, need);
    let Skeleton {
        phi,
        density,
        weight,
        w,
    } = pieces;

    for (j, at) in run.enumerate() {
        // â^C = 𝔞^C + κ h̄ − h̄ κ on h̄, and on each Λ_Q, B's outer index by
        // one gemm over Λ as the (n_aux n_mo) × n_mo matrix, its inner one
        // slab by slab; then X = 2 h ĥ̄ + 2 Σ_Q B_Q Λ̂_Q, laid out
        // [h̄ | X | Λ].
        {
            let gpu = held.gpu(GPU0);
            let ka = part(&kappa, j * m2, m2);
            let (mut hh, mut rest) = split_at_mut(&mut hat, m2);
            let (mut xx, mut ll) = split_at_mut(&mut rest, m2);
            gpu.stream()
                .copy_device(&mut hh, &part(&first_h, j * m2, m2))?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &ka, mi, &h_bar, mi, 1.0, &mut hh, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, -1.0, &h_bar, mi, &ka, mi, 1.0, &mut hh, mi,
            )?;
            gpu.stream()
                .copy_device(&mut ll, &part(&first_l, j * bq, bq))?;
            gpu.gemm_strided_batched(
                OP_N, OP_T, qi, mi, mi, 1.0, &lambda, qi, stride, &ka, mi, 0, 1.0, &mut ll, qi,
                stride, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, qmi, mi, mi, -1.0, &lambda, qmi, &ka, mi, 1.0, &mut ll, qmi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 2.0, &h_mo, mi, &hh, mi, 0.0, &mut xx, mi,
            )?;
            gpu.gemm(
                OP_T, OP_N, mi, mi, qmi, 2.0, &b_mo, qmi, &ll, qmi, 1.0, &mut xx, mi,
            )?;
        }
        // Read where it lands: the end comes home once the build has read it.
        let end = fb_mcscf::home(host, "nevpt2 cubic k = 2's");
        let stream = held.gpu(GPU0).stream();
        let end = turn_read!(stream.download(end, &part_mut(&mut hat, 0, need))?)?;
        let down = &end[..need];
        tenants.build(
            manager,
            (dims, bases),
            held,
            c,
            h,
            (metric, m1),
            ao,
            &MoAdjoint {
                h_bar: &down[..m2],
                x: &down[m2..2 * m2],
                lambda: ([None, None], &down[2 * m2..]),
            },
            Skeleton {
                phi: &mut *phi,
                density: &mut *density,
                weight: &mut *weight,
                w: &mut *w,
            },
        )?;
        *host = Some(end);
        let terms = [
            kinetic_hessian(bases.0, density),
            potential_en_hessian(bases.0, charges, density),
            overlap_hessian(bases.0, weight),
            metric_hessian(bases.1, w),
        ];
        for a in 0..nx {
            for b in 0..nx {
                let v = phi[a * nx + b] + terms.iter().map(|t| t[a * nx + b]).sum::<f64>();
                into[(a * nx + b) * nx + at] += v;
                into[(a * nx + at) * nx + b] += v;
                into[(at * nx + a) * nx + b] += v;
            }
        }
    }
    Ok(())
}
