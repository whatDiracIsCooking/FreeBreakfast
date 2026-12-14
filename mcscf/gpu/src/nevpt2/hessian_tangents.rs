//! The single-state NEVPT2 Hessian's parameter response and total tangent
//! t_x (`docs/nevpt2_hessian.md`, "The parameter response and the
//! tangent"; `nevpt2.tex` eqs. `koo` and `tx`): the port of
//! `cpp-final:src/hessian/df_nevpt2_tangents.cpp` and its README's "The
//! NEVPT2 parameter response and total tangent". Per run of coordinates,
//! from [`crate::derivative::Tenants::integrals`]' (h^x, τ^x, W^x) and the
//! CP-CASSCF columns λ^x the caller solved, [`tangents`] writes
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
//!
//! # The degenerate-pair rule
//!
//! z^c's ([`super::zc`]) at its constants: under a gap of 1e-6 Eh κ_oo is
//! 0 while |f^(x)_pq| is at most 1e-8, a split the displacement does not
//! lift. Past that **SC refuses**, `Numerical`, naming the pair, the gap,
//! f^(x)_pq and the coordinate: SC is not invariant to the rotation, and
//! κ_oo enters its Hessian quadratically. **PC records** every pair under
//! the floor along every coordinate as a [`Degenerate`], κ_oo left 0, and
//! goes on: PC is invariant to the rotation and takes the pair's
//! off-diagonal f in the Hessian itself ("A degenerate inactive pair").
//! PC's reach is the floor here; its 1e-4 Eh reach and the clusters
//! (`cpp-final`'s `pc_taken_pairs`) are #3369's, and the Hessian takes a
//! recorded pair's terms by #3367's. An off-diagonal |f_pq| above 1e-8 at
//! the point is refused, `Numerical`: the orbitals are not canonical, and
//! the division is f_pq = 0's stationarity only where f is diagonal.
//!
//! **All-electron**: the Hessian refuses a frozen core
//! (`docs/nevpt2_hessian.md`, "The decisions"), and so do the builders'
//! tangent and this.
//!
//! | C++ (`free_breakfast::hessian`) | Here |
//! |---|---|
//! | `df_nevpt2_tangents` over `df_integral_derivatives`' chunks | [`tangents`], one run of coordinates into the caller's stacks, which it consumes before the next |
//! | the `consume` callback | the caller's `(h_dot, b_dot, kappa)`, read after the call |
//! | the κ_oo loop, `kTangentGapFloor`, `kTangentZeroSource`, `kTangentCanonicalTolerance` | [`kappa_oo`], over [`super::zc`]'s `GAP_FLOOR` and `ZERO_SOURCE` and the module's canonical tolerance |
//! | `DegeneratePair` | [`Degenerate`] |
//! | `pc_taken_pairs`, `kPcPairReach` | not ported here: #3369 |
//! | h_MO and B_MO from AO h and B inside the call | the caller's, the point [`builders_tangent`] takes |
//! | W^x transposed to B's layout by a `geam` | none: the derivative's W^x is in B_MO's layout |
//! | `nevpt2_tangent_chunk_footprint`, `widest_fitting` | [`tangents_scratch`] at the caller's run |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;

use super::adjoint::{Functional, read};
use super::tangent::builders_tangent;
use super::zc::{GAP_FLOOR, ZERO_SOURCE};
use crate::orbital_pairs::Pairs;
use crate::{OP_N, OP_T};

/// The largest off-diagonal |f_pq| over the core or the virtuals of
/// orbitals still canonical; a canonicalized CASSCF's sits at round-off.
const CANONICAL: f64 = 1e-8;

/// A near-degenerate inactive pair PC took along one coordinate, its κ_oo
/// left 0 (the module's "The degenerate-pair rule").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Degenerate {
    /// The coordinate, `3 A + k`.
    pub coordinate: usize,
    /// The pair's upper orbital, both core or both virtual, over every
    /// orbital.
    pub p: usize,
    /// Its lower orbital, q < p.
    pub q: usize,
    /// ε_p − ε_q, Eh.
    pub gap: f64,
    /// f^(x)_pq, symmetrized.
    pub f: f64,
    /// The change of the pair's split, (f^(x)_pp − f^(x)_qq) / 2.
    pub split: f64,
}

/// What [`tangents`] reports beside the stacks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Response {
    /// PC's pairs under the floor, coordinate by coordinate; empty for SC,
    /// which refuses them.
    pub degenerate: Vec<Degenerate>,
    /// The largest |κ_oo| written over the run.
    pub max_kappa_oo: f64,
}

/// κ_oo along one coordinate into `kappa` (`n_mo²`, column-major, κ_pq at
/// `p + n_mo q`, antisymmetric), every element but the core–core and
/// virtual–virtual pairs' left as it is: `value` is f's two inactive
/// blocks at the point and `tangent` their change f^(x) along everything
/// but κ_oo, each `(f_core, f_virt)` row-major as
/// [`super::tangent::Outputs`] lays them out; `coordinate` names the
/// coordinate, and `pc` takes PC's rule (the module's "The degenerate-pair
/// rule"), recording its pairs onto `pairs`. Returns the largest |κ_oo|
/// written.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::hessian_tangents::kappa_oo;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// // Two core orbitals, one active, none virtual: f_core is 2 × 2.
/// let f = Functional { counts: Counts { aux: 1, core: 2, act: 1, virt: 0 }, frozen: 0, electrons: 2 };
/// let value = [-1.0, 0.0, 0.0, -0.5];
/// let tangent = [0.0, 0.2, 0.2, 0.0];
/// let mut kappa = [0.0; 9];
/// let mut pairs = Vec::new();
/// let most = kappa_oo(&f, (&value, &[]), (&tangent, &[]), (0, false), &mut kappa, &mut pairs).unwrap();
/// assert_eq!(kappa[1], -0.2 / 0.5); // κ_10 = −f^(x)_10 / (ε_1 − ε_0)
/// assert_eq!((kappa[3], most), (0.2 / 0.5, 0.4));
/// assert!(pairs.is_empty());
/// ```
///
/// # Errors
/// `Numerical` for an off-diagonal |f_pq| above 1e-8 at the point, naming
/// the pair; and under SC for a pair under the 1e-6 Eh floor whose
/// |f^(x)_pq| passes 1e-8, naming the pair, the gap, f^(x)_pq and the
/// coordinate.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(value.0.len(), f.counts.core * f.counts.core)
        && eq!(tangent.0.len(), value.0.len()),
    "the core blocks are n_core²"
)]
#[debug_requires(
    eq!(value.1.len(), f.counts.virt * f.counts.virt)
        && eq!(tangent.1.len(), value.1.len()),
    "the virtual blocks are n_virt²"
)]
#[debug_requires(eq!(kappa.len(), f.n_mo() * f.n_mo()), "κ is n_mo²")]
pub fn kappa_oo(
    f: &Functional,
    value: (&[f64], &[f64]),
    tangent: (&[f64], &[f64]),
    (coordinate, pc): (usize, bool),
    kappa: &mut [f64],
    pairs: &mut Vec<Degenerate>,
) -> Result<f64> {
    let m = f.n_mo();
    let (nc, v0) = (f.counts.core, f.counts.core + f.counts.act);
    let mut most = 0.0_f64;
    for (first, width, at, along) in [
        (0, nc, value.0, tangent.0),
        (v0, f.counts.virt, value.1, tangent.1),
    ] {
        let eps = |p: usize| at[p * (width + 1)];
        for p in 0..width {
            for q in 0..width {
                let f_pq = at[q + width * p];
                if p != q && f_pq.abs() > CANONICAL {
                    return Err(Error::numerical(format!(
                        "nevpt2 tangents: f_{},{} is {f_pq:.2e} (past {CANONICAL:e}): the core \
                         and the virtuals are not canonical",
                        first + p,
                        first + q
                    )));
                }
            }
        }
        for p in 1..width {
            for q in 0..p {
                let f_pq = 0.5 * (along[q + width * p] + along[p + width * q]);
                let gap = eps(p) - eps(q);
                let (op, oq) = (first + p, first + q);
                if gap.abs() < GAP_FLOOR {
                    if pc {
                        pairs.push(Degenerate {
                            coordinate,
                            p: op,
                            q: oq,
                            gap,
                            f: f_pq,
                            split: 0.5 * (along[p * (width + 1)] - along[q * (width + 1)]),
                        });
                        continue;
                    }
                    if f_pq.abs() <= ZERO_SOURCE {
                        continue;
                    }
                    return Err(Error::numerical(format!(
                        "nevpt2 tangents: orbitals {op} and {oq} are {:.2e} Eh apart (floor \
                         {GAP_FLOOR:e}) and f^(x)_pq is {f_pq:.2e} along coordinate {coordinate} \
                         (past {ZERO_SOURCE:e}): their κ_oo is not determined by the state, and \
                         SC is not invariant to it",
                        gap.abs()
                    )));
                }
                let value = -f_pq / gap;
                kappa[op + m * oq] = value;
                kappa[oq + m * op] = -value;
                most = most.max(value.abs());
            }
        }
    }
    Ok(most)
}

/// The `(device, pinned)` doubles of scratch [`tangents`] takes over a CI
/// vector of `n_det` determinants for a run of `count` coordinates: the
/// transform's matrix and κ_oo's, `(1 + count) n_mo²`, the builders'
/// tangent's value and its `count` directions,
/// `(1 + count)` [`Functional::outputs_len`], beside
/// [`Functional::tangent_scratch`]'s; and the host end, the most of the
/// builders' tangent's, κ_oo's `count n_mo²` going up and f's blocks coming
/// down.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::hessian_tangents::tangents_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4 };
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

/// The total tangent t_x of a run of `k` coordinates from `first` (the
/// module's doc) into the caller's stacks, on `gpu`'s stream: `h_dot` and
/// `kappa` `n_mo²` a coordinate (κ column-major, κ_pq at `p + n_mo q`),
/// `b_dot` `n_aux n_mo²` in `b_mo`'s layout; ċ^x is `z_c` as it stands.
/// The point is the builders' tangent's: `h_mo` (`Cᵀ h C`), `b_mo` (B over
/// every orbital, `[p][q][Q]`) and the unit CI vector `vector` over
/// `alpha` and `beta`, C's core and virtuals canonical. `(h_x, tau, w)` are
/// the run's [`crate::derivative::Tenants::integrals`], `n_mo²`, `n_mo²`
/// and `n_aux n_mo²` a coordinate; `(z_o, z_c)` its CP-CASSCF columns, the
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
#[allow(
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
    let room = host.as_ref().map_or(0, |h| h.len());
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
    let count = pairs.count();
    let len = f.outputs_len();
    let point = (&h_mo, &b_mo);

    let (mut t, mut rest) = split_at_mut(scratch, m2);
    let (mut koo, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut value, mut rest) = split_at_mut(&mut rest, len);
    let (mut along, mut work) = split_at_mut(&mut rest, k * len);

    // Everything but κ_oo: h^x and W^x, and their transform by τ^x + κ_nr^x.
    for j in 0..k {
        let mut kappa_j = part_mut(&mut *kappa, j * m2, m2);
        pairs.unpack(gpu, &part(&z_o, j * count, count), &mut kappa_j)?;
        let tau_j = part(&tau, j * m2, m2);
        gpu.geam(
            OP_N, OP_N, mi, mi, 1.0, &tau_j, mi, 1.0, &kappa_j, mi, &mut t, mi,
        )?;
        let (mut h_j, mut b_j) = (
            part_mut(&mut *h_dot, j * m2, m2),
            part_mut(&mut *b_dot, j * qm2, qm2),
        );
        gpu.stream()
            .copy_device(&mut h_j, &part(&h_x, j * m2, m2))?;
        gpu.stream()
            .copy_device(&mut b_j, &part(&w, j * qm2, qm2))?;
        one_index(gpu, (mi, qi), point, &t, (&mut h_j, &mut b_j))?;
    }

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

    // κ_oo a coordinate under the rule, up in one copy.
    let mut out = Response::default();
    let mut end = crate::home(host, "nevpt2 tangents'");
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
        gpu.stream()
            .upload(&mut part_mut(&mut koo, 0, k * m2), end)?
    )?);

    // κ_oo's transform onto ḣ and Ḃ, and κ the total.
    for j in 0..k {
        let koo_j = part(&koo, j * m2, m2);
        let (mut h_j, mut b_j) = (
            part_mut(&mut *h_dot, j * m2, m2),
            part_mut(&mut *b_dot, j * qm2, qm2),
        );
        one_index(gpu, (mi, qi), point, &koo_j, (&mut h_j, &mut b_j))?;
        let mut kappa_j = part_mut(&mut *kappa, j * m2, m2);
        gpu.stream().copy_device(&mut t, &kappa_j)?;
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &t,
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
