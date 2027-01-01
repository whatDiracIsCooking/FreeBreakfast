//! Builds the tangent over a state average, in three block-triangular steps.
//!
//! # Over a state average
//!
//! [`qd_tangents`] is the QD-NEVPT2 Hessian's (`docs/nevpt2_hessian.md`,
//! "The parameter response and the tangent", its state average; the port
//! of `cpp-final:src/hessian/df_qd_nevpt2_tangents.cpp`): the inputs
//! of H^eff, (h_MO, B_MO, {c_r}), along
//!
//! ```text
//! ḣ^x = h^x + O(h, τ^x + κ^x)      Ḃ^x_Q = W^x_Q + O(B_Q, τ^x + κ^x)
//! ċ^x_r = ξ^x_r + Σ_s θ^x_sr c_s   θ_rs = −θ_sr      κ^x = κ^x_nr + κ^x_oo
//! ```
//!
//! in three block-triangular steps, each closed once the one before it is:
//!
//! 1. **CP-SA-CASSCF**, the caller's columns, one solve for every QD
//!    state: z_o unpacks to κ_nr, z_c is the ξ_r (off every root), and Θ
//!    the rotations of the pairs of **unequal** weights
//!    ([`rotating_pairs`]), which E_SA sees. Weights equal for some pairs
//!    only (0.4, 0.4, 0.2) are taken: each pair rotates in the solve or is
//!    step 2's.
//! 2. **The equal-weight rotations**, Eq. `qd-theta` by [`theta`]:
//!    θ^x_sr = 𝓗^x_sr / (E_r − E_s), 𝓗^x_sr = Σ ḣ1e_tu γ^(sr)_tu +
//!    ½ Σ (tu|vw)˙ Γ^(sr)_tuvw the change of ⟨c_s|H|c_r⟩ along step 1, the
//!    active Hamiltonian's tangent from [`qd_builders_tangent`]'s `h1e` and
//!    `eri` against the roots' transition RDMs (`fb_ci::rdm::trans_rdm12`,
//!    symmetrized, as a real H reads them). ξ adds nothing
//!    (⟨ξ_s|H|c_r⟩ = E_r ⟨ξ_s|c_r⟩ = 0 at eigenvectors), and nor does κ_oo
//!    (a core–core or virtual–virtual rotation leaves h1e and (tu|vw)).
//! 3. **κ_oo at f^SA**: [`kappa_oo`] over [`qd_builders_tangent`]'s f^SA
//!    blocks along steps 1 and the unequal Θ, ε f^SA's diagonal. γ̇_SA
//!    takes a rotation by (w_r − w_s), so an equal-weight θ moves f^SA not
//!    at all, and the tangent taken before step 2's θ is added serves both.
//!
//! A rotation of the roots is one gemm a coordinate over them, ċ += C T
//! with T the `n × n` antisymmetric matrix of the coordinate's θ. Every
//! rotation, the solve's and Eq. `qd-theta`'s, is returned for the L_xx
//! actions ([`QdResponse::theta`]) with max |θ| and κ_oo's [`Response`].
//!
//! **Near a degeneracy it refuses**, `Numerical`: two roots under 1e-8 Eh
//! apart before anything runs, naming both; a rotation |θ^x_sr| above 10
//! per bohr, the solve's or Eq. `qd-theta`'s, naming the pair and the
//! coordinate, `root_rotation`'s bound, where the quadratic model holds
//! within about 1/20 bohr. The QD gap is not this call's: H^eff's
//! eigenvectors are the Hessian's. At one root of weight 1 there is no
//! pair, f^SA is f, and [`qd_tangents`] is [`tangents`].
//!
//! **All-electron**: the Hessian refuses a frozen core
//! (`docs/nevpt2_hessian.md`, "The decisions"), and so do the builders'
//! tangent and this.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, Part, PartMut, blas_extent,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::root_rotation::{GAP_FLOOR as ROOT_GAP_FLOOR, MAX_ROTATION};
use fb_mcscf::zvector::rotating_pairs;

use super::super::adjoint::{Field, read};
use super::super::tangent::{qd_builders_tangent, qd_outputs_len};
use super::koo::Response;
#[cfg(doc)]
use super::koo::kappa_oo;
#[cfg(doc)]
use super::weights::weight_tangents;
use super::{Blocks, Fock, Run, Sizes, Stacks, Transform};
#[cfg(doc)]
use super::{tangents, tangents_scratch};
use crate::functional::Functional;

/// What [`qd_tangents`] reports beside the stacks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QdResponse {
    /// Every pair of roots' rotation θ^x_sr, the coefficient of c_s in ċ_r,
    /// over the pairs r < s in row order, a coordinate after another: the
    /// CP solve's Θ at a pair of unequal weights, Eq. `qd-theta`'s at an
    /// equal one.
    pub theta: Vec<f64>,
    /// The largest |θ| over the run.
    pub max_theta: f64,
    /// κ_oo's at f^SA: PC's pairs under the floor, and the largest |κ_oo|.
    pub inactive: Response,
}

/// Two roots under the root-gap floor, 1e-8 Eh, refused before anything
/// runs, naming both.
fn root_gaps(energies: &[f64]) -> Status {
    for (r, e_r) in energies.iter().enumerate() {
        for (s, e_s) in energies.iter().enumerate().skip(r + 1) {
            let gap = (e_r - e_s).abs();
            if !gap.is_finite() || gap < ROOT_GAP_FLOOR {
                return Err(Error::numerical(format!(
                    "nevpt2 QD tangents: roots {r} and {s} are {gap:.3e} Eh apart, under \
                     {ROOT_GAP_FLOOR:.0e}: their rotation divides by the gap"
                )));
            }
        }
    }
    Ok(())
}

/// Returns every pair of roots' rotation along one coordinate (the
/// module's "Over a state average", step 2).
///
/// It is at a pair of unequal weights the CP solve's Θ, the next of `cp`
/// (the rotating pairs' in [`rotating_pairs`]' order), and at an equal
/// pair Eq. `qd-theta`'s θ_sr = 𝓗_sr / (E_r − E_s), 𝓗_sr its element of
/// `coupling`, the change of ⟨c_s|H|c_r⟩ along step 1, over every pair r <
/// s in row order. `coordinate` names the coordinate.
///
/// ```
/// use fb_mrpt::nevpt2::hessian_tangents::theta;
///
/// // Roots 0 and 1 at equal weights, root 2 apart: Θ_20 and Θ_21 the
/// // solve's, θ_10 = 𝓗_10 / (E_0 − E_1).
/// let got = theta((&[0.4, 0.4, 0.2], &[-1.0, -0.5, -0.25]), (&[0.3, -0.2], &[0.25, 9.0, 9.0]), 0);
/// assert_eq!(got.unwrap(), [-0.5, 0.3, -0.2]);
/// ```
///
/// # Errors
/// `Numerical` for two roots under 1e-8 Eh apart, naming both, and for a
/// rotation past 10 per bohr, naming the pair and the coordinate.
#[debug_requires(eq!(weights.len(), energies.len()), "an energy a root")]
#[debug_requires(
    eq!(cp.len(), rotating_pairs(weights).filter(|&p| p).count()),
    "Θ is the rotating pairs'"
)]
#[debug_requires(
    eq!(2 * coupling.len(), weights.len() * weights.len().saturating_sub(1)),
    "𝓗 is every pair's"
)]
pub fn theta(
    (weights, energies): (&[f64], &[f64]),
    (cp, coupling): (&[f64], &[f64]),
    coordinate: usize,
) -> Result<Vec<f64>> {
    root_gaps(energies)?;
    let n = energies.len();
    let mut solved = cp.iter();
    (0..n)
        .flat_map(|r| (r + 1..n).map(move |s| (r, s)))
        .zip(rotating_pairs(weights))
        .zip(coupling)
        .map(|(((r, s), rotates), h)| {
            let value = if rotates {
                solved.next().copied().unwrap_or(0.0)
            } else {
                h / (energies[r] - energies[s])
            };
            if !value.is_finite() || value.abs() > MAX_ROTATION {
                return Err(Error::numerical(format!(
                    "nevpt2 QD tangents: roots {r} and {s} rotate into each other at {:.3e} per \
                     bohr along coordinate {coordinate} (past {MAX_ROTATION}): too near a \
                     degeneracy for the QD states to have a Hessian",
                    value.abs()
                )));
            }
            Ok(value)
        })
        .collect()
}

/// Returns the `(device, pinned)` doubles of scratch [`qd_tangents`] takes
/// over `roots` CI vectors of `n_det` determinants for a run of `count`
/// coordinates.
///
/// They are [`tangents_scratch`]'s transform and κ_oo matrices, a rotation
/// matrix `roots²` a coordinate, [`qd_outputs_len`] for the QD builders'
/// value and each direction, beside the more of
/// [`Functional::tangent_scratch`]'s and a transition γ and Γ with
/// `fb_ci::rdm::trans_rdm12`'s scratch; and the host end, the most of the
/// builders' tangent's, the uploads' and the reads'.
///
/// ```
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_tangents::{qd_tangents_scratch, tangents_scratch};
/// use fb_mrpt::nevpt2::tangent::qd_outputs_len;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let (device, pinned) = qd_tangents_scratch(&f, 36, 3, 2).unwrap();
/// assert!(device >= 3 * 11 * 11 + 2 * 9 + 3 * qd_outputs_len(&f, 3) + f.tangent_scratch(36).unwrap().0);
/// assert!(pinned >= tangents_scratch(&f, 36, 2).unwrap().1);
/// ```
///
/// # Errors
/// [`Functional::tangent_scratch`]'s.
pub fn qd_tangents_scratch(
    f: &Functional,
    n_det: usize,
    roots: usize,
    count: usize,
) -> Result<(usize, usize)> {
    let (m2, a) = (f.n_mo() * f.n_mo(), f.counts.act);
    let (a2, a4) = (a * a, a.pow(4));
    let (device, pinned) = f.tangent_scratch(n_det)?;
    let transition = a2 + a4 + fb_ci::rdm::scratch_len(a, n_det);
    let blocks = f.counts.core.pow(2) + f.counts.virt.pow(2);
    Ok((
        (1 + count) * (m2 + qd_outputs_len(f, roots))
            + count * roots * roots
            + device.max(transition),
        pinned
            .max(count * m2)
            .max(count * roots * roots)
            .max(blocks)
            .max(a2 + a4),
    ))
}

/// The roots of the state average.
struct Roots<'a, V> {
    /// Each root's weight in the average.
    weights: &'a [f64],
    /// Each root's energy, Eh.
    energies: &'a [f64],
    /// The α strings the determinants are over.
    alpha: &'a DeviceStringSet<'a>,
    /// The β strings.
    beta: &'a DeviceStringSet<'a>,
    /// The CI vectors, root r at `r n_det`.
    vectors: &'a V,
    /// How many roots there are.
    n: usize,
    /// The determinants of one root.
    n_det: usize,
}

/// The run's tangent so far, as the QD builders' tangent reads it.
struct Along<'a> {
    /// ḣ^x after step 1.
    h_dot: Part<'a, f64>,
    /// Ḃ^x after step 1.
    b_dot: Part<'a, f64>,
    /// ċ^x after step 1.
    c_dot: Part<'a, f64>,
}

/// The active Hamiltonian's change along one coordinate.
struct Active {
    /// ḣ1e, `n_act²`.
    h1e: Vec<f64>,
    /// (tu|vw)˙, `n_act⁴`.
    eri: Vec<f64>,
}

/// The scratch as [`qd_tangents`] carves it, and the host end.
struct Tenants<'a, H> {
    /// The transform's matrix, `n_mo²`.
    t: PartMut<'a, f64>,
    /// κ_oo, `n_mo²` a coordinate.
    koo: PartMut<'a, f64>,
    /// The roots' rotation matrix, `n²` a coordinate.
    rot: PartMut<'a, f64>,
    /// The QD builders' value.
    value: PartMut<'a, f64>,
    /// The QD builders' directions, one a coordinate.
    along: PartMut<'a, f64>,
    /// What is left: the builders' scratch, then a transition γ and Γ's.
    work: PartMut<'a, f64>,
    /// The host end.
    host: &'a mut Option<H>,
}

/// `c_dot` += every coordinate's rotation (`theta`, every pair of the
/// roots a coordinate, as [`QdResponse::theta`]): ċ_r += θ_sr c_s and
/// ċ_s −= θ_sr c_r, one gemm a coordinate over the roots' vectors
/// (`n_det` each, `n_det` the BLAS's extent) by the `n × n` matrix up in
/// `rot`.
fn rotate<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    roots: &Roots<'_, impl DeviceSlice<f64>>,
    theta: &[f64],
    rot: &mut impl DeviceSliceMut<f64>,
    c_dot: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
) -> Status {
    let (n, n_det, vectors) = (roots.n, roots.n_det, roots.vectors);
    let (n2, pairs) = (n * n, n * n.saturating_sub(1) / 2);
    let k = theta.len() / pairs.max(1);
    if pairs == 0 || theta.iter().all(|t| *t == 0.0) {
        return Ok(());
    }
    let mut end = fb_mcscf::home(host, "nevpt2 QD tangents'");
    end[..k * n2].fill(0.0);
    for (j, column) in theta.chunks_exact(pairs).enumerate() {
        let at = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
        for ((r, s), value) in at.zip(column) {
            // T[s, r] = θ_sr and T[r, s] = −θ_sr, column-major.
            end[j * n2 + s + n * r] = *value;
            end[j * n2 + r + n * s] = -value;
        }
    }
    *host = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(rot, 0, k * n2), end)?
    )?);
    let (ni, len) = (blas_extent("nevpt2 QD tangents: the roots", n)?, n_det * n);
    let n_det = blas_extent("nevpt2 QD tangents: n_det", n_det)?;
    for j in 0..k {
        gpu.gemm(
            OP_N,
            OP_N,
            n_det,
            ni,
            ni,
            1.0,
            vectors,
            n_det,
            &part(&*rot, j * n2, n2),
            ni,
            1.0,
            &mut part_mut(&mut *c_dot, j * len, len),
            n_det,
        )?;
    }
    Ok(())
}

/// Writes the QD-NEVPT2 Hessian's parameter response and total tangent
/// over a state average (the module's "Over a state average") for a run of
/// `k` coordinates from `first`, on `gpu`'s stream.
///
/// It is [`tangents`]' with the roots `vectors` (root r at `r n_det`,
/// unit, orthonormal, eigenvectors of H at `energies`, their weights
/// `weights`) in place of one, f^SA in place of f, and the rotations of
/// the roots among themselves. `z_c` is the CP-SA-CASSCF columns' ξ, every
/// root's off every root, `(k n + r) n_det` as [`qd_builders_tangent`]
/// lays them out, and `cp` its Θ, the rotating pairs' a coordinate in
/// [`rotating_pairs`]' order, and `w_dot` the weight slot, ẇ^x_r at `r + n
/// j` ([`weight_tangents`]' over the run), which f^SA's tangent, and so
/// κ_oo, takes as γ̇_SA += Σ_r ẇ_r γ_r (the module's "Dynamic weights"),
/// `None` at fixed weights; `c_dot` takes ċ_r = ξ_r + Σ_s θ_sr c_s in
/// `z_c`'s layout. C's core and virtuals are canonical in f^SA. `scratch`
/// holds [`qd_tangents_scratch`]'s device doubles and `host` its pinned
/// ones; the call waits on the stream for each read and each upload. At
/// one root of weight 1 it is [`tangents`].
///
/// # Errors
/// `Numerical`, before anything is enqueued, for two roots under 1e-8 Eh
/// apart, naming both; `InvalidConfig`, before anything is enqueued, for a
/// scratch or a host end under [`qd_tangents_scratch`]'s; `Unsupported`
/// for `n_aux n_mo` or `n_det` past the BLAS's 32-bit extents; [`theta`]'s
/// bound, naming the pair and the coordinate; [`kappa_oo`]'s, at f^SA,
/// naming the coordinate; [`qd_builders_tangent`]'s and
/// `fb_ci::rdm::trans_rdm12`'s; a gemm's, a geam's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(weights.len(), energies.len()) && le!(1, weights.len()),
    "a root at least, an energy a root"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * alpha.strings().len() * beta.strings().len()),
    "the roots are every determinant each"
)]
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
    ) && eq!(z_c.len() * f.n_mo() * f.n_mo(), h_x.len() * vectors.len())
        && eq!(
            cp.len() * f.n_mo() * f.n_mo(),
            h_x.len() * rotating_pairs(weights).filter(|&p| p).count()
        ),
    "λ^x is the pairs, every root's determinants and the rotating pairs a coordinate"
)]
#[debug_requires(
    eq!(
        w_dot.map_or(h_x.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        h_x.len() * weights.len()
    ),
    "ẇ is one number a root and coordinate"
)]
#[debug_requires(
    w_dot.is_none_or(|w| w.chunks(weights.len().max(1)).all(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    })),
    "each coordinate's ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    eq!(h_dot.len(), h_x.len()) && eq!(kappa.len(), h_x.len()) && eq!(b_dot.len(), w.len())
        && eq!(c_dot.len(), z_c.len()),
    "the stacks are the run's"
)]
#[debug_requires(le!(1, f.counts.act), "an active space")]
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn qd_tangents<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (weights, energies): (&[f64], &[f64]),
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (h_x, tau, w): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (z_o, z_c, cp, w_dot): (Part<'_, f64>, Part<'_, f64>, &[f64], Option<&[f64]>),
    (first, pc): (usize, bool),
    (h_dot, b_dot, c_dot, kappa): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdResponse> {
    root_gaps(energies)?;
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, qm2) = (m * m, q * m * m);
    let k = h_x.len() / m2;
    let n_det = vectors.len() / n;
    let (device, pinned) = qd_tangents_scratch(f, n_det, n, k)?;
    let room = host.as_ref().map_or(0, H::len);
    if scratch.len() < device || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 QD tangents: the scratch is {} doubles and the host end {room}, under the \
             {device} and {pinned} a run of {k} over {n} roots takes",
            scratch.len()
        )));
    }
    let sizes = qd_extents(m, q, n, n_det)?;
    let pairs = Pairs::new(m, f.counts.core, f.counts.act)?;
    let len = qd_outputs_len(f, n);
    let transform = Transform {
        gpu,
        sizes,
        h_mo: &h_mo,
        b_mo: &b_mo,
    };
    let roots = Roots {
        weights,
        energies,
        alpha,
        beta,
        vectors,
        n,
        n_det,
    };
    let n_pairs = n * (n - 1) / 2;
    let n_rot = cp.len() / k.max(1);
    let rotates: Vec<bool> = rotating_pairs(weights).collect();

    let (t, mut rest) = split_at_mut(scratch, m2);
    let (koo, mut rest) = split_at_mut(&mut rest, k * m2);
    let (rot, mut rest) = split_at_mut(&mut rest, k * n * n);
    let (value, mut rest) = split_at_mut(&mut rest, len);
    let (along, work) = split_at_mut(&mut rest, k * len);
    let mut tenants = Tenants {
        t,
        koo,
        rot,
        value,
        along,
        work,
        host,
    };
    let mut stacks = Stacks {
        h_dot,
        b_dot,
        kappa,
    };

    // Step 1: κ_nr's transform, and ċ = ξ + the CP solve's rotations.
    let run = Run {
        h_x: &h_x,
        tau: &tau,
        w: &w,
        z_o: &z_o,
    };
    transform.nonredundant(&pairs, &run, &mut stacks, &mut tenants.t)?;
    gpu.stream()
        .copy_device(&mut part_mut(&mut *c_dot, 0, z_c.len()), &z_c)?;
    let solved = solved_rotations(cp, &rotates, k, n_rot);
    let (rot, host) = (&mut tenants.rot, &mut *tenants.host);
    rotate(gpu, &roots, &solved, rot, &mut *c_dot, host)?;

    let along = Along {
        h_dot: part(&*stacks.h_dot, 0, k * m2),
        b_dot: part(&*stacks.b_dot, 0, k * qm2),
        c_dot: part(&*c_dot, 0, z_c.len()),
    };
    let (fock, hamiltonian) = builders_reads(&transform, f, &roots, along, w_dot, &mut tenants)?;

    // Step 2: the equal pairs' transition γ and Γ, PySCF's rdm12
    // convention, then 𝓗 = Σ ḣ1e γ + ½ Σ (tu|vw)˙ Γ (both integrals
    // symmetric, so their layout and the RDMs' row-major one dot flat), θ
    // every pair's, and the equal pairs' onto ċ.
    let transition = transition_rdms(gpu, a, &roots, &rotates, &mut tenants)?;
    let mut out = every_theta(&roots, cp, n_rot, &hamiltonian, &transition, first, a * a)?;
    let equal = equal_pairs(&out.theta, &rotates, n_pairs);
    let (rot, host) = (&mut tenants.rot, &mut *tenants.host);
    rotate(gpu, &roots, &equal, rot, &mut *c_dot, host)?;

    // Step 3: κ_oo at f^SA, taken before step 2's θ, which f^SA does not
    // see; its transform, and κ the total.
    out.inactive = transform.inactive_up(f, &fock, first, pc, &mut tenants.koo, tenants.host)?;
    transform.inactive_onto(fock.along.len(), &tenants.koo, &mut stacks, &mut tenants.t)?;
    Ok(out)
}

/// `n_mo` and `n_aux` as the BLAS's extents; `Unsupported` for `n_aux
/// n_mo` or the `n` roots' `n_det` determinants past 32 bits.
fn qd_extents(m: usize, q: usize, n: usize, n_det: usize) -> Result<Sizes> {
    let extents = i32::try_from(q * m)
        .ok()
        .zip(i32::try_from(m).ok())
        .zip(i32::try_from(q).ok())
        .zip(i32::try_from(n_det * n).ok());
    let Some((((_, mi), qi), _)) = extents else {
        return Err(Error::unsupported(format!(
            "nevpt2 QD tangents: n_aux {q} times n_mo {m}, or {n} roots of {n_det} \
             determinants, are past the BLAS's 32-bit extents"
        )));
    };
    Ok(Sizes { m, q, mi, qi })
}

/// The CP solve's Θ over every pair of roots, a coordinate after another
/// of the `k`: `cp`'s next at a rotating pair (`n_rot` a coordinate), 0 at
/// an equal one.
fn solved_rotations(cp: &[f64], rotates: &[bool], k: usize, n_rot: usize) -> Vec<f64> {
    (0..k)
        .flat_map(|j| {
            let mut column = cp[j * n_rot..(j + 1) * n_rot].iter();
            rotates.iter().map(move |r| {
                if *r {
                    column.next().copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            })
        })
        .collect()
}

/// Returns f^SA's blocks and the active Hamiltonian's change, h1e's and
/// (tu|vw)'s, read back from the QD builders at the point and along
/// `along`.
#[track_caller]
fn builders_reads<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    transform: &Transform<'_, '_>,
    f: &Functional,
    roots: &Roots<'_, impl DeviceSlice<f64>>,
    along: Along<'_>,
    w_dot: Option<&[f64]>,
    tenants: &mut Tenants<'_, H>,
) -> Result<(Fock, Vec<Active>)> {
    let gpu = transform.gpu;
    // The QD builders at the point and along that: f^SA's blocks, and the
    // active Hamiltonian's change, h1e's and (tu|vw)'s.
    let (at, dirs) = qd_builders_tangent(
        gpu,
        f,
        roots.weights,
        (*transform.h_mo, *transform.b_mo),
        (roots.alpha, roots.beta),
        roots.vectors,
        (along.h_dot, along.b_dot, along.c_dot),
        w_dot,
        (&mut tenants.value, &mut tenants.along),
        tenants.host,
        &mut tenants.work,
    )?;
    let host = &mut *tenants.host;
    let core = read(gpu, host, &at.shared.f_core)?;
    let virt = read(gpu, host, &at.shared.f_virt)?;
    let value = Blocks { core, virt };
    let mut along_f = Vec::new();
    let mut hamiltonian = Vec::new();
    for d in &dirs {
        let core = read(gpu, host, &d.shared.f_core)?;
        let virt = read(gpu, host, &d.shared.f_virt)?;
        along_f.push(Blocks { core, virt });
        let built = &d.shared.built;
        let h1e = read(gpu, host, &built.get(Field::H1e))?;
        let eri = read(gpu, host, &built.get(Field::Eri))?;
        hamiltonian.push(Active { h1e, eri });
    }
    let fock = Fock {
        value,
        along: along_f,
    };
    Ok((fock, hamiltonian))
}

/// Returns each pair of roots' transition γ then Γ over the `a` active
/// orbitals, read back, a pair r < s after another in row order; `None`
/// at a rotating pair.
#[track_caller]
fn transition_rdms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    a: usize,
    roots: &Roots<'_, impl DeviceSlice<f64>>,
    rotates: &[bool],
    tenants: &mut Tenants<'_, H>,
) -> Result<Vec<Option<Vec<f64>>>> {
    let (a2, a4) = (a * a, a.pow(4));
    let (n, n_det, vectors) = (roots.n, roots.n_det, roots.vectors);
    let work = &mut tenants.work;
    let at = || (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    let mut transition = Vec::new();
    for ((r, s), rotating) in at().zip(rotates) {
        if *rotating {
            transition.push(None);
            continue;
        }
        {
            let (mut gamma, mut rest) = split_at_mut(work, a2);
            let (mut gamma2, mut rdm_work) = split_at_mut(&mut rest, a4);
            fb_ci::rdm::trans_rdm12(
                gpu,
                (roots.alpha, roots.beta),
                CiLayout::Full,
                &part(vectors, s * n_det, n_det),
                &part(vectors, r * n_det, n_det),
                &mut gamma,
                &mut gamma2,
                &mut rdm_work,
            )?;
        }
        transition.push(Some(read(gpu, tenants.host, &part(&*work, 0, a2 + a4))?));
    }
    Ok(transition)
}

/// Returns every pair's θ a coordinate, from `first`, and the largest
/// |θ|: [`theta`] over the solve's `cp` (`n_rot` a coordinate) and 𝓗, the
/// coordinate's `hamiltonian` against each pair's `transition` RDMs, γ
/// its first `a2` doubles.
fn every_theta(
    roots: &Roots<'_, impl DeviceSlice<f64>>,
    cp: &[f64],
    n_rot: usize,
    hamiltonian: &[Active],
    transition: &[Option<Vec<f64>>],
    first: usize,
    a2: usize,
) -> Result<QdResponse> {
    let mut out = QdResponse::default();
    for (j, Active { h1e, eri }) in hamiltonian.iter().enumerate() {
        let coupling: Vec<f64> = transition
            .iter()
            .map(|rdms| {
                rdms.as_ref().map_or(0.0, |g| {
                    let dot =
                        |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
                    dot(h1e, &g[..a2]) + 0.5 * dot(eri, &g[a2..])
                })
            })
            .collect();
        let every = theta(
            (roots.weights, roots.energies),
            (&cp[j * n_rot..(j + 1) * n_rot], &coupling),
            first + j,
        )?;
        out.max_theta = every.iter().fold(out.max_theta, |l, x| l.max(x.abs()));
        out.theta.extend(every);
    }
    Ok(out)
}

/// `theta` with the rotating pairs' entries zeroed: Eq. `qd-theta`'s
/// rotations alone, `n_pairs` a coordinate.
fn equal_pairs(theta: &[f64], rotates: &[bool], n_pairs: usize) -> Vec<f64> {
    theta
        .iter()
        .enumerate()
        .map(|(e, x)| if rotates[e % n_pairs.max(1)] { 0.0 } else { *x })
        .collect()
}
