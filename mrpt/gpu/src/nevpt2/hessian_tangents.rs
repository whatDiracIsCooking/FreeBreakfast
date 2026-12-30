//! Builds the NEVPT2 Hessian's parameter response and total tangent t_x,
//! of one root and over a state average.
//!
//! The pages are `docs/nevpt2_hessian.md`, "The parameter response and the
//! tangent", and `nevpt2.tex` eqs. `koo` and `tx`. It is the port of
//! `cpp-final:src/hessian/df_nevpt2_tangents.cpp` and its README's "The
//! NEVPT2 parameter response and total tangent". Per run of coordinates,
//! from [`fb_mcscf::derivative::Tenants::integrals`]' (h^x, τ^x, W^x) and
//! the CP-CASSCF columns λ^x the caller solved, [`tangents`] writes
//!
//! ```text
//! ḣ^x = h^x + O(h, τ^x + κ^x)      Ḃ^x_Q = W^x_Q + O(B_Q, τ^x + κ^x)      ċ^x = c^x
//! κ^x = κ^x_nr + κ^x_oo            κ^x_oo,pq = −f^(x)_pq / (ε_p − ε_q)
//! ```
//!
//! O(M, t) = tᵀ M + M t the one-index transform, τ^x = −½ S^x the Löwdin
//! connection the derivative integrals leave to their consumer, (p, q)
//! core–core or virtual–virtual, in the MO basis of C.
//!
//! # The response, in order
//!
//! 1. **κ_nr and c^x** are λ^x: z_o unpacked by [`Pairs::unpack`] (C → C
//!    exp κ), z_c the CI response itself, the caller's columns. A Hessian
//!    that has solved them does not solve them again.
//! 2. **f^(x)**, the first-order change of f's inactive blocks along
//!    everything but κ_oo: [`builders_tangent`]'s f blocks along
//!    (h^x + O(h, τ + κ_nr), W^x + O(B, τ + κ_nr), c^x), ε the diagonals of
//!    its value's.
//! 3. **κ_oo** by [`kappa_oo`], one division a pair, then its own
//!    transform onto ḣ and Ḃ, and κ the sum. Along κ_oo f_pq moves by
//!    κ_pq (ε_p − ε_q) and nothing else f reads moves (a core–core or
//!    virtual–virtual rotation leaves D and γ), so f's off-diagonal
//!    inactive blocks stay zero to first order along t_x.
//!
//! Each one-index transform is gemms over the MO factor: O(h, t) two; on
//! B, `B_Q t` for every Q is one gemm over B as the `(n_aux n_mo) × n_mo`
//! matrix of rows (Q, p), and `tᵀ B_Q` one strided-batched gemm over its
//! `n_aux × n_mo` slabs. Every B_Q is symmetric, so the sum is too and
//! either orbital index may lead: W^x's `(Q, p, q)` at
//! `Q + n_aux (p + n_mo q)` is B_MO's `[p][q][Q]` as it stands, with no
//! transpose.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_mcscf::orbital_pairs::Pairs;

use super::adjoint::{Functional, read};
use super::tangent::builders_tangent;

mod koo;
mod qd;
mod weights;

pub use koo::{CLUSTER, Degenerate, REACH, Response, kappa_oo, taken_pairs};
pub use qd::{QdResponse, qd_tangents, qd_tangents_scratch, theta};
pub(super) use weights::weight_floor;
pub use weights::{WEIGHT_FLOOR, weight_tangents};

/// Returns the `(device, pinned)` doubles of scratch [`tangents`] takes
/// over a CI vector of `n_det` determinants for a run of `count`
/// coordinates.
///
/// They are the transform's matrix and κ_oo's, `(1 + count) n_mo²`, the
/// builders' tangent's value and its `count` directions, `(1 + count)`
/// [`Functional::outputs_len`], beside [`Functional::tangent_scratch`]'s;
/// and the host end, the most of the builders' tangent's, κ_oo's `count
/// n_mo²` going up and f's blocks coming down.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_tangents::tangents_scratch;
/// use fb_mrpt::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let (device, pinned) = tangents_scratch(&f, 36, 3).unwrap();
/// assert_eq!(device, 4 * 11 * 11 + 4 * f.outputs_len() + f.tangent_scratch(36).unwrap().0);
/// assert!(pinned >= 3 * 11 * 11);
/// ```
///
/// # Errors
/// [`Functional::tangent_scratch`]'s.
pub fn tangents_scratch(f: &Functional, n_det: usize, count: usize) -> Result<(usize, usize)> {
    let m2 = f.n_mo() * f.n_mo();
    let (device, pinned) = f.tangent_scratch(n_det)?;
    let blocks = f.counts.core.pow(2) + f.counts.virt.pow(2);
    Ok((
        (1 + count) * (m2 + f.outputs_len()) + device,
        pinned.max(count * m2).max(blocks),
    ))
}

/// One-index transform by `t` (`n_mo²`, column-major) onto `h_out` and
/// `b_out`: `tᵀ h + h t`, and per Q `B_Q t + tᵀ B_Q`.
fn one_index(
    gpu: &GpuResources,
    (m, q): (i32, i32),
    (h_mo, b_mo): (&Part<'_, f64>, &Part<'_, f64>),
    t: &impl DeviceSlice<f64>,
    (h_out, b_out): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let qm = q * m;
    gpu.gemm(OP_T, OP_N, m, m, m, 1.0, t, m, h_mo, m, 1.0, h_out, m)?;
    gpu.gemm(OP_N, OP_N, m, m, m, 1.0, h_mo, m, t, m, 1.0, h_out, m)?;
    gpu.gemm(OP_N, OP_N, qm, m, m, 1.0, b_mo, qm, t, m, 1.0, b_out, qm)?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        q,
        m,
        m,
        1.0,
        b_mo,
        q,
        i64::from(qm),
        t,
        m,
        0,
        1.0,
        b_out,
        q,
        i64::from(qm),
        m,
    )
}

/// Writes the total tangent t_x of a run of `k` coordinates from `first`
/// (the module's doc) into the caller's stacks, on `gpu`'s stream.
///
/// The stacks are `h_dot` and `kappa` `n_mo²` a coordinate (κ
/// column-major, κ_pq at `p + n_mo q`), `b_dot` `n_aux n_mo²` in `b_mo`'s
/// layout; ċ^x is `z_c` as it stands. The point is the builders'
/// tangent's: `h_mo` (`Cᵀ h C`), `b_mo` (B over every orbital,
/// `[p][q][Q]`) and the unit CI vector `vector` over `alpha` and `beta`,
/// C's core and virtuals canonical. `(h_x, tau, w)` are the run's
/// [`fb_mcscf::derivative::Tenants::integrals`], `n_mo²`, `n_mo²` and
/// `n_aux n_mo²` a coordinate; `(z_o, z_c)` its CP-CASSCF columns, the
/// packed pairs ([`Pairs`]) and the determinants a coordinate. `pc` takes
/// PC's degenerate-pair rule. `scratch` holds [`tangents_scratch`]'s
/// device doubles and `host` its pinned ones; the call waits on the stream
/// for each read and for κ_oo's upload.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch or a host
/// end under [`tangents_scratch`]'s; `Unsupported` for `n_aux n_mo` past
/// the BLAS's 32-bit extents; [`kappa_oo`]'s, naming the coordinate;
/// [`builders_tangent`]'s; a gemm's, a geam's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(b_mo.len(), f.counts.aux * h_mo.len()),
    "h_MO is n_mo² and B_MO n_aux n_mo²"
)]
#[debug_requires(
    eq!(h_x.len() % (f.n_mo() * f.n_mo()), 0) && eq!(tau.len(), h_x.len())
        && eq!(w.len(), f.counts.aux * h_x.len()),
    "h^x and τ^x are whole n_mo² coordinates and W^x n_aux n_mo² each"
)]
#[debug_requires(
    eq!(
        z_o.len() * f.n_mo() * f.n_mo(),
        h_x.len()
            * (f.counts.core * (f.n_mo() - f.counts.core)
                + f.counts.act * f.counts.virt)
    ) && eq!(z_c.len() * f.n_mo() * f.n_mo(), h_x.len() * vector.len()),
    "λ^x is the pairs and the determinants a coordinate"
)]
#[debug_requires(
    eq!(h_dot.len(), h_x.len()) && eq!(kappa.len(), h_x.len()) && eq!(b_dot.len(), w.len()),
    "the stacks are the run's"
)]
#[debug_requires(le!(1, f.counts.act), "an active space")]
#[expect(
    clippy::too_many_arguments,
    reason = "the point, the run's integrals and columns, and the three stacks"
)]
#[track_caller]
pub fn tangents<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    (h_x, tau, w): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (z_o, z_c): (Part<'_, f64>, Part<'_, f64>),
    (first, pc): (usize, bool),
    (h_dot, b_dot, kappa): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Response> {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, qm2) = (m * m, q * m * m);
    let k = h_x.len() / m2;
    let n_det = vector.len();
    let (device, pinned) = tangents_scratch(f, n_det, k)?;
    let room = host.as_ref().map_or(0, H::len);
    if scratch.len() < device || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 tangents: the scratch is {} doubles and the host end {room}, under the \
             {device} and {pinned} a run of {k} takes",
            scratch.len()
        )));
    }
    let extents = i32::try_from(q * m)
        .ok()
        .zip(i32::try_from(m).ok())
        .zip(i32::try_from(q).ok());
    let Some(((_, mi), qi)) = extents else {
        return Err(Error::unsupported(format!(
            "nevpt2 tangents: n_aux {q} times n_mo {m} is past the BLAS's 32-bit extents"
        )));
    };
    let pairs = Pairs::new(m, f.counts.core, f.counts.act)?;
    let len = f.outputs_len();
    let point = (&h_mo, &b_mo);
    let sizes = ((m, q), (mi, qi));

    let (mut t, mut rest) = split_at_mut(scratch, m2);
    let (mut koo, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut value, mut rest) = split_at_mut(&mut rest, len);
    let (mut along, mut work) = split_at_mut(&mut rest, k * len);

    // Everything but κ_oo: h^x and W^x, and their transform by τ^x + κ_nr^x.
    nonredundant(
        gpu,
        &pairs,
        sizes,
        point,
        (&h_x, &tau, &w, &z_o),
        (&mut *h_dot, &mut *b_dot, &mut *kappa),
        &mut t,
    )?;

    // f's inactive blocks at the point and their change along that.
    let (value_f, along_f) = {
        let (at, dirs) = builders_tangent(
            gpu,
            f,
            (h_mo, b_mo),
            (alpha, beta),
            vector,
            (
                part(&*h_dot, 0, k * m2),
                part(&*b_dot, 0, k * qm2),
                part(&z_c, 0, k * n_det),
            ),
            (&mut value, &mut along),
            host,
            &mut work,
        )?;
        let value_f = (read(gpu, host, &at.f_core)?, read(gpu, host, &at.f_virt)?);
        let along_f = dirs
            .iter()
            .map(|d| Ok((read(gpu, host, &d.f_core)?, read(gpu, host, &d.f_virt)?)))
            .collect::<Result<Vec<_>>>()?;
        (value_f, along_f)
    };

    inactive(
        gpu,
        f,
        point,
        sizes,
        (&value_f, &along_f),
        (first, pc),
        (h_dot, b_dot, kappa),
        (&mut t, &mut koo),
        host,
    )
}

/// `(n_mo, n_aux)` and the same as the BLAS's extents.
type Sizes = ((usize, usize), (i32, i32));

/// f's core and virtual blocks, row-major, as [`kappa_oo`] reads them.
type Blocks = (Vec<f64>, Vec<f64>);

/// Step 1's orbital half over a run of coordinates, `h_x.len() / n_mo²` of
/// them: κ_nr^x unpacked from `z_o` into `kappa`, and ḣ^x = h^x +
/// O(h, τ^x + κ_nr^x) and Ḃ^x = W^x + O(B, τ^x + κ_nr^x) into `h_dot` and
/// `b_dot`, through `t`, `n_mo²`.
fn nonredundant(
    gpu: &GpuResources,
    pairs: &Pairs,
    ((m, q), (mi, qi)): Sizes,
    point: (&Part<'_, f64>, &Part<'_, f64>),
    (h_x, tau, w, z_o): (
        &Part<'_, f64>,
        &Part<'_, f64>,
        &Part<'_, f64>,
        &Part<'_, f64>,
    ),
    (h_dot, b_dot, kappa): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    t: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m2, qm2) = (m * m, q * m * m);
    let count = pairs.count();
    for j in 0..h_x.len() / m2 {
        let mut kappa_j = part_mut(&mut *kappa, j * m2, m2);
        pairs.unpack(gpu, &part(z_o, j * count, count), &mut kappa_j)?;
        let tau_j = part(tau, j * m2, m2);
        gpu.geam(
            OP_N, OP_N, mi, mi, 1.0, &tau_j, mi, 1.0, &kappa_j, mi, t, mi,
        )?;
        let (mut h_j, mut b_j) = (
            part_mut(&mut *h_dot, j * m2, m2),
            part_mut(&mut *b_dot, j * qm2, qm2),
        );
        gpu.stream().copy_device(&mut h_j, &part(h_x, j * m2, m2))?;
        gpu.stream().copy_device(&mut b_j, &part(w, j * qm2, qm2))?;
        one_index(gpu, (mi, qi), point, &*t, (&mut h_j, &mut b_j))?;
    }
    Ok(())
}

/// Step 3 over a run of coordinates, one a direction of `along_f`: κ_oo by
/// [`kappa_oo`] from f's blocks `value_f` at the point and their changes
/// `along_f`, up in one copy into `koo` (`n_mo²` a coordinate), its
/// transform onto `h_dot` and `b_dot`, and `kappa` the total, through `t`.
#[expect(
    clippy::too_many_arguments,
    reason = "the point, f's blocks, the rule, the three stacks and the two scratches"
)]
#[track_caller]
fn inactive<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    point: (&Part<'_, f64>, &Part<'_, f64>),
    ((m, q), (mi, qi)): Sizes,
    (value_f, along_f): (&Blocks, &[Blocks]),
    (first, pc): (usize, bool),
    (h_dot, b_dot, kappa): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    (t, koo): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    host: &mut Option<H>,
) -> Result<Response> {
    let (m2, qm2) = (m * m, q * m * m);
    let k = along_f.len();
    // κ_oo a coordinate under the rule, up in one copy.
    let mut out = Response::default();
    let mut end = fb_mcscf::home(host, "nevpt2 tangents'");
    end[..k * m2].fill(0.0);
    for (j, (core, virt)) in along_f.iter().enumerate() {
        let most = kappa_oo(
            f,
            (&value_f.0, &value_f.1),
            (core, virt),
            (first + j, pc),
            &mut end[j * m2..(j + 1) * m2],
            &mut out.degenerate,
        )?;
        out.max_kappa_oo = out.max_kappa_oo.max(most);
    }
    *host = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(koo, 0, k * m2), end)?
    )?);

    // κ_oo's transform onto ḣ and Ḃ, and κ the total.
    for j in 0..k {
        let koo_j = part(&*koo, j * m2, m2);
        let (mut h_j, mut b_j) = (
            part_mut(&mut *h_dot, j * m2, m2),
            part_mut(&mut *b_dot, j * qm2, qm2),
        );
        one_index(gpu, (mi, qi), point, &koo_j, (&mut h_j, &mut b_j))?;
        let mut kappa_j = part_mut(&mut *kappa, j * m2, m2);
        gpu.stream().copy_device(t, &kappa_j)?;
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &*t,
            mi,
            1.0,
            &koo_j,
            mi,
            &mut kappa_j,
            mi,
        )?;
    }
    Ok(out)
}
