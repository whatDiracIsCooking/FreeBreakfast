//! Partially contracted NEVPT2's Schur lift (`docs/nevpt2_hessian.md`,
//! "PC"): how a class metric's null modes rise at second order along a
//! path of the CI vector, the port of `pc_metric_lifts`
//! (`cpp-final:src/nevpt2/energy/pc.cpp`; the gradient README's "The Schur
//! lift" and "The Schur lift on every model state"). One class's lift is
//! [`class_lift`], over the scratch [`lift_scratch`] sizes; a ket's with its
//! null modes' first-order overlap with each bra is [`class_couplings_lift`],
//! over the same scratch, whose algebra on given matrices is
//! [`schur_overlap`]. Under the uniform space (`docs/nevpt2.md`, "The
//! uniform perturber space") a class's lift is [`class_uniform_lift`]'s,
//! over the scratch [`uniform_lift_scratch`] sizes.
//!
//! # The lift
//!
//! Along a path c(t) of unit CI vectors the class metric moves as
//! `S(t) = S + t S′ + ½ t² S″`. With S = V diag(σ) Vᵀ cut as the base walk
//! cut it, V_n its null modes and `S⁺ = U Uᵀ` over the kept ones (U the
//! walk's, `Uᵀ S U = 1`), the null block's eigenvalues rise as `½ t²
//! eig(L)`,
//!
//! ```text
//! L = V_nᵀ (S″ − 2 S′ S⁺ S′) V_n ⪰ 0,
//! ```
//!
//! and its largest, ℓ, carries a null mode across the cut at
//!
//! ```text
//! t* = √(2 cut σ_max / ℓ).
//! ```
//!
//! The metric's builder is affine in the RDMs, its constants δ's, so S′
//! and S″ are each the difference of two builds of the class's S: at the
//! path's first (second) derivatives of dm1, dm2 and dm3, and at zero
//! RDMs, every other input the base point's. Along `c(t) = cos(t |u|) c +
//! sin(t |u|) u / |u|`, u ⊥ c, those derivatives are `Γ(c, u) + Γ(u, c)` and
//! `2 Γ(u, u) − 2 |u|² Γ(c, c)`, Γ(bra, ket) the transition RDMs.
//!
//! **The null modes** are the dropped ones at σ's round-off: at most
//! [`NULL_MODES`] times `ε √d` of S's largest (the C++'s `kPcNullModes`);
//! a mode between that and the cut is a small real one, not a null mode,
//! and is not lifted. They are read by σ, not by kind: a structural null
//! mode gives L = 0 on every path, a spin-null one on a path of the
//! reference's spin, and a symmetry-null one wherever the path keeps the
//! symmetry; a path that breaks it lifts the last kind.
//!
//! # The overlap with a bra
//!
//! In QD a null vector v of ket N's metric annihilates every transition row
//! whose ket is N at the point, so the coupling C_MN is safe there; along a
//! path that lifts v, the lifted function's first-order overlap with bra
//! M's internal functions fails C_MN one order earlier than the lift fails
//! the energy (`docs/nevpt2/nevpt2.tex`, Eq. `qd-pcfail`). A null mode moves
//! as `v′ = −S⁺ S′ v`, and the pair (N, M)'s transition metric A (row-major
//! `d × d`, unsymmetrized, as the walk's `T_{M←N} = Aᵀ U` reads it; S₁'s
//! rows the same) as A′, so the rows' part along the null modes moves as
//!
//! ```text
//! ρ = Eᵀ [V_nᵀ A′ − W Uᵀ A],   W = V_nᵀ S′ U,
//! ```
//!
//! E L's eigenvectors: zero to round-off where no lifted function reaches
//! the bra, and of the lift's own order where one does (‖ρ_e‖² ≤ ½ ℓ_e σ_N
//! σ_M). The overlap is `max_e ‖ρ_e‖` over the terms' whole sizes `‖A′‖ +
//! ‖W‖ ‖Uᵀ A‖`, in units of V_n's accuracy `ε √d / kept`, over the modes
//! that reach the cut within [`LIFT_STEP`] (`½ ℓ_e LIFT_STEP²` at least the
//! cut); 0 where no mode counts. A ket and bra whose overlap is past
//! [`LIFT_OVERLAP`] along a direction and its partner are refused by the
//! caller.
//!
//! # The uniform space
//!
//! The uniform solve's metric is the stacked one over every ordered pair
//! (`super::pc`, "The uniform solve"), `n d × n d`, its block (M, M′) the
//! pair's S at ⟨M|M′⟩ = δ. Along a path of the roots, `c_N(t)`, kept
//! orthonormal, ⟨M|M′⟩ does not move and the block's builder is linear in
//! the pair's transition RDMs, so S′ and S″ stack each pair's transition
//! S at its RDMs' first and second derivatives, `Γ(c_M, c_M′)′` and
//! `Γ(c_M, c_M′)″`. The lift is then the one above at `n d`: S
//! symmetrized and cut as the uniform pencil cuts it, at
//! `max(1e-13, 100 ε √(n d), floor)`, its null modes the dropped ones at
//! [`NULL_MODES`] times `ε √(n d)` of its largest, and `S⁺ = X Xᵀ` over
//! the kept ones, `X = V_kept σ_kept^(−½)`. A root's own null modes,
//! padded by zeros in the others' blocks, are null modes of the stacked
//! metric, an open shell's spin-null ones among them
//! (`docs/nevpt2_hessian.md`, "Open shells"), and a path of states of the
//! reference's spin keeps them null. At one root it is [`class_lift`].

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, RIGHT, part,
    part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_recipes::{Parity, congruence, symmetrize, symmetrize_in_place};

use super::adjoint::read;
use super::integrals::Counts;
use super::intermediates::{Intermediate, make};
use super::pc::{Walk, dispatch, n1, regroup_scratch, relative_cut, sizes, transition_matrices};
use super::pc_adjoint::{Held, class_matrices, class_matrices_scratch, matrices_len};
use super::sc::{Class, EnergyInputs, without_overlap};
use super::sc_adjoint::offsets;

/// A dropped mode at or below this multiple of σ's round-off, `ε √d` of
/// S's largest, is a null mode of S (the C++'s `kPcNullModes`).
pub const NULL_MODES: f64 = 10.0;

/// The least kept eigenvalue of S, relative to its largest, at which a
/// class's second derivative is taken (`docs/nevpt2_hessian.md`, "PC").
pub const KEPT: f64 = 1e-10;

/// The step along a direction within which a lifted null mode counts
/// toward a bra's overlap: 1e-3 bohr, the C++'s `kPcLiftStep`. A
/// mode that needs more to reach the cut is no lift within any step a
/// Hessian takes, and a direction the response leaves at round-off by
/// symmetry, normalized, lifts freely but no mode of it counts.
pub const LIFT_STEP: f64 = 1e-3;

/// The overlap, in units of its round-off, past which a ket and a bra
/// refuse a block (the module's "The overlap with a bra"): the cut's own
/// multiple of σ's round-off, the C++'s `kPcLiftOverlap`.
pub const LIFT_OVERLAP: f64 = 100.0;

/// One class's Schur lift along one path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lift {
    /// S's null modes: its dropped modes at round-off.
    pub null: usize,
    /// L's largest eigenvalue over S's largest along the path as given:
    /// per |u|² for a unit u. 0 with no null mode.
    pub lift: f64,
    /// `t* = √(2 cut / lift)`, the cut relative too, in the path's t;
    /// infinite where nothing lifts (`lift` not positive).
    pub step: f64,
}

/// No null mode, so no lift.
const NO_LIFT: Lift = Lift {
    null: 0,
    lift: 0.0,
    step: f64::INFINITY,
};

/// The doubles `(device, pinned)` of scratch [`class_lift`] and
/// [`class_couplings_lift`] take for `class` over `counts`, `lwork`
/// syevd's work at S's order: zero RDMs, two builds of S, K and S₁ (a
/// bra's A and A′ after them, [`matrices_len`] each), S′, S″, V's, U's, W's
/// and L's `d²` each and L's `d` eigenvalues, then the largest of a build's,
/// a transition build's and [`schur_overlap`]'s products' `3 d² + 1` beside
/// the eigensolve's work; pinned, S, K and S₁'s.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_lift::lift_scratch;
/// use fb_mcscf::nevpt2::sc::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (device, pinned) = lift_scratch(Class::Sir, &counts, 64).unwrap();
/// assert!(device > 6 * 18 * 18 && pinned >= 18 * 18);
/// assert!(lift_scratch(Class::Sijrs, &counts, 64).is_err());
/// ```
///
/// # Errors
/// `Unsupported` for Sijrs, which has no metric; a build's scratch
/// errors.
pub fn lift_scratch(class: Class, counts: &Counts, lwork: usize) -> Result<(usize, usize)> {
    if class == Class::Sijrs {
        return Err(Error::unsupported(
            "nevpt2 PC Schur lift: Sijrs has no metric",
        ));
    }
    let n = counts.act;
    let d = sizes(class, counts).0;
    let mats = matrices_len(class, counts);
    let zeros = n.pow(2) + n.pow(4) + n.pow(6);
    let tail = class_matrices_scratch(class, counts)?
        .max(transition_scratch(class, counts)?)
        .max(products_len(d, lwork));
    Ok((zeros + 2 * mats + 6 * d * d + d + tail, mats.max(8)))
}

/// `class`'s Schur lift (the module's "The lift") at the state `inputs`
/// on gpu0 along the path whose RDMs' first and second derivatives are
/// `path`'s, each `(dm1, dm2, dm3)`, over `base`, the class's own walk at
/// `inputs` at `floor` (`class_energy_walk` with no held set, its report
/// on), whose V, σ and U it reads. `scratch` and `host` hold
/// [`lift_scratch`]'s doubles, `info` and `host_info` one `i32` each. It
/// synchronizes at each read back: V and U up, L's eigenvalues down.
///
/// # Errors
/// `Unsupported` for Sijrs; `InvalidConfig` for `scratch` or `host` under
/// [`lift_scratch`]'s or a `base` not of the class's sizes; `Numerical`
/// for a metric with no positive eigenvalue (the energy's pole), a class
/// whose smallest kept eigenvalue is under [`KEPT`] of its largest, naming
/// it and the floor that cuts it, or a failed eigensolve; a build's
/// errors.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    path.0.0.len() == inputs.dm1.len()
        && path.0.1.len() == inputs.dm2.len()
        && path.0.2.len() == inputs.dm3.len()
        && path.1.0.len() == inputs.dm1.len()
        && path.1.1.len() == inputs.dm2.len()
        && path.1.2.len() == inputs.dm3.len(),
    "each of the path's RDMs is its input's length"
)]
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[allow(
    clippy::too_many_arguments,
    reason = "the class, its point and path, the base walk and the tenants"
)]
#[allow(clippy::type_complexity, reason = "the path's two sets of three RDMs")]
#[track_caller]
pub fn class_lift<B, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    path: (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    (base, floor): (&Held<B>, f64),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Lift>
where
    B: Deref<Target = [f64]>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (lift, _) = lift_on(
        gpu,
        (class, counts),
        (inputs, &[]),
        path,
        (base, floor, None),
        (host, host_info),
        scratch,
        info,
    )?;
    Ok(lift)
}

/// [`class_lift`] of ket N at the state `inputs`, its own pair's entry,
/// along N's own path `path`, with its null modes' first-order overlap
/// with each bra (the module's "The overlap with a bra"): per bra M, `bras`
/// holds the pair (N, M)'s transition entry and its tangent along the
/// path, whose dm1, dm2 and dm3 alone are read. It returns the lift and,
/// per bra in `bras`' order, the overlap in units of its round-off. `state`
/// is N, named in a refusal. Its scratch is [`lift_scratch`]'s, the pair's
/// matrices built in turn in the space the path's builds took.
///
/// # Errors
/// [`class_lift`]'s, a kept refusal naming `state`.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    path.0.0.len() == inputs.dm1.len()
        && path.0.1.len() == inputs.dm2.len()
        && path.0.2.len() == inputs.dm3.len()
        && path.1.0.len() == inputs.dm1.len()
        && path.1.1.len() == inputs.dm2.len()
        && path.1.2.len() == inputs.dm3.len(),
    "each of the path's RDMs is its input's length"
)]
#[debug_requires(
    bras.iter().all(|(a, t)| {
        a.dm1.len() == inputs.dm1.len()
            && a.dm2.len() == inputs.dm2.len()
            && a.dm3.len() == inputs.dm3.len()
            && t.dm1.len() == inputs.dm1.len()
            && t.dm2.len() == inputs.dm2.len()
            && t.dm3.len() == inputs.dm3.len()
    }),
    "each pair's RDMs and their tangents are the ket's lengths"
)]
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[allow(
    clippy::too_many_arguments,
    reason = "class_lift's, the bras and the state"
)]
#[allow(clippy::type_complexity, reason = "the path's two sets of three RDMs")]
#[track_caller]
pub fn class_couplings_lift<B, H, I>(
    gpu: &GpuResources,
    (class, counts): (Class, &Counts),
    (inputs, bras): (&EnergyInputs<'_>, &[(&EnergyInputs<'_>, &EnergyInputs<'_>)]),
    path: (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    (base, floor, state): (&Held<B>, f64, usize),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Lift, Vec<f64>)>
where
    B: Deref<Target = [f64]>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    lift_on(
        gpu,
        (class, counts),
        (inputs, bras),
        path,
        (base, floor, Some(state)),
        (host, host_info),
        scratch,
        info,
    )
}

/// The doubles `(device, pinned)` of scratch [`class_uniform_lift`] takes
/// for `class` over `counts` and `roots` states, `lwork` syevd's work over
/// every order up to `roots d`: the stacked S, S′ and S″, V, X, W and L,
/// `(roots d)²` each, and σ, its kept modes' inverse roots and L's
/// eigenvalues, `roots d` each, then the larger of one block's build (S, K
/// and S₁, [`matrices_len`], and the larger of a build's and a transition
/// build's scratch) and [`schur_overlap`]'s products beside the
/// eigensolve's work; pinned, the larger of a build's and `roots d`.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_lift::{lift_scratch, uniform_lift_scratch};
/// use fb_mcscf::nevpt2::sc::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (two, pinned) = uniform_lift_scratch(Class::Sir, &counts, 2, 64).unwrap();
/// assert!(two > 7 * 36 * 36 && pinned >= 36);
/// assert!(uniform_lift_scratch(Class::Sir, &counts, 1, 64).unwrap().0 < two);
/// assert!(uniform_lift_scratch(Class::Sijrs, &counts, 2, 64).is_err());
/// ```
///
/// # Errors
/// `Unsupported` for Sijrs, which has no metric; a build's scratch
/// errors.
pub fn uniform_lift_scratch(
    class: Class,
    counts: &Counts,
    roots: usize,
    lwork: usize,
) -> Result<(usize, usize)> {
    if class == Class::Sijrs {
        return Err(Error::unsupported(
            "nevpt2 PC Schur lift: Sijrs has no metric",
        ));
    }
    let big = roots * sizes(class, counts).0;
    let mats = matrices_len(class, counts);
    let build =
        mats + class_matrices_scratch(class, counts)?.max(transition_scratch(class, counts)?);
    let tail = build.max(products_len(big, lwork));
    Ok((7 * big * big + 3 * big + tail, mats.max(big).max(8)))
}

/// `class`'s Schur lift over the uniform space's stacked metric (the
/// module's "The uniform space") at the n × n `pairs` (`pairs[M n + M′]`
/// bra M, ket M′, every entry given, as the uniform solve takes them) on
/// gpu0, along the path whose pairs' RDM derivatives are `path`'s, per
/// pair in `pairs`' order its first and second derivative, whose dm1, dm2
/// and dm3 alone are read, the stacked metric cut at `floor`. It returns
/// the lift, [`Lift::step`] the path's t*, and the stacked metric's
/// dropped eigenvalues over its largest, ascending: its null modes by σ,
/// the first [`Lift::null`] of them. `scratch` and `host` hold
/// [`uniform_lift_scratch`]'s doubles at syevd's work over every order up
/// to `n d`, `info` and `host_info` one `i32` each. It synchronizes at
/// each read back: σ and L's eigenvalues down, the kept modes' inverse
/// roots up.
///
/// # Errors
/// `Unsupported` for Sijrs; `InvalidConfig` for `scratch` or `host` under
/// [`uniform_lift_scratch`]'s, or sizes past the BLAS's 32-bit dispatch;
/// `Numerical` for a stacked metric with no positive eigenvalue or one
/// whose cut drops every mode, one whose smallest kept eigenvalue is under
/// [`KEPT`] of its largest, naming the class and the floor that cuts it,
/// or a failed eigensolve; a build's errors.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    !pairs.is_empty() && pairs.len().isqrt().pow(2) == pairs.len(),
    "the pairs are n × n"
)]
#[debug_requires(eq!(path.len(), pairs.len()), "a path entry a pair")]
#[debug_requires(
    path.iter().zip(pairs).all(|((a, b), p)| {
        a.dm1.len() == p.dm1.len()
            && a.dm2.len() == p.dm2.len()
            && a.dm3.len() == p.dm3.len()
            && b.dm1.len() == p.dm1.len()
            && b.dm2.len() == p.dm2.len()
            && b.dm3.len() == p.dm3.len()
    }),
    "each pair's path RDMs are its lengths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the class, the pairs and their path, the floor and the tenants"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the stack, then its eigensolve and cut, then L, in order"
)]
#[allow(clippy::type_complexity, reason = "each pair's two derivatives")]
#[track_caller]
pub fn class_uniform_lift<H, I>(
    gpu: &GpuResources,
    (class, counts): (Class, &Counts),
    (pairs, path): (
        &[&EnergyInputs<'_>],
        &[(&EnergyInputs<'_>, &EnergyInputs<'_>)],
    ),
    floor: f64,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Lift, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    if class == Class::Sijrs {
        return Err(Error::unsupported(
            "nevpt2 PC Schur lift: Sijrs has no metric",
        ));
    }
    let roots = pairs.len().isqrt();
    let d = sizes(class, counts).0;
    let big = roots * d;
    let lwork = syevd_lwork(1..=big.max(1), |k| gpu.syevd_lwork(k))?;
    let (need, pinned) = uniform_lift_scratch(class, counts, roots, lwork)?;
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned || info.is_empty() {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform Schur lift: the scratch is {} doubles, the host end \
             {room} and the flag {}, under the {need}, {pinned} and 1 it takes",
            scratch.len(),
            info.len()
        )));
    }
    let (di, bigi) = (dispatch(class, d)?, dispatch(class, big)?);
    let (d2, b2) = (d * d, big * big);
    let mats = matrices_len(class, counts);
    let (mut s0, mut rest) = split_at_mut(scratch, b2);
    let (mut s1, mut rest) = split_at_mut(&mut rest, b2);
    let (mut s2, mut rest) = split_at_mut(&mut rest, b2);
    let (mut v, mut rest) = split_at_mut(&mut rest, b2);
    let (mut x, mut rest) = split_at_mut(&mut rest, b2);
    let (mut w, mut rest) = split_at_mut(&mut rest, b2);
    let (mut l, mut rest) = split_at_mut(&mut rest, b2);
    let (mut sigma, mut rest) = split_at_mut(&mut rest, big);
    let (mut inv, mut rest) = split_at_mut(&mut rest, big);
    let (mut eig, mut region) = split_at_mut(&mut rest, big);

    // Block (M, M′) of S, S′ and S″, row-major at (M d, M′ d): a root's own
    // S as its solve builds it, a transition's at its RDMs, and S′ and S″
    // a transition's at the RDMs' derivatives, ⟨M|M′⟩ held.
    for (at, (&pair, &(first, second))) in pairs.iter().zip(path).enumerate() {
        let (a, b) = (at / roots, at % roots);
        let offset = a * d * big + b * d;
        for k in 0..3 {
            let (mut out, mut work) = split_at_mut(&mut region, mats);
            if k == 0 && a == b {
                class_matrices(
                    gpu,
                    class,
                    counts,
                    pair,
                    (host, host_info),
                    &mut out,
                    &mut work,
                )?;
            } else {
                let moved = match k {
                    0 => *pair,
                    1 => with_rdms(pair, (first.dm1, first.dm2, first.dm3)),
                    _ => with_rdms(pair, (second.dm1, second.dm2, second.dm3)),
                };
                let walk = Walk {
                    gpu,
                    counts,
                    inputs: &moved,
                    host: &mut *host,
                    host_info: &mut *host_info,
                };
                transition_metric(&walk, class, &mut out, &mut work)?;
            }
            let into = match k {
                0 => &mut s0,
                1 => &mut s1,
                _ => &mut s2,
            };
            // A row-major d × d read column-major at the leading dimension
            // `big` is its block's transpose, as the source's is.
            let block = part(&out, 0, d2);
            let mut to = part_mut(into, offset, b2 - offset);
            gpu.stream().copy_2d(&mut to, bigi, &block, di, di, di)?;
        }
    }

    // Each symmetrized, ½ (A + Aᵀ), as the uniform pencil reads S; S into
    // V for its eigensolve, S′ and S″ through W back in place.
    let half = (0.5, Parity::Symmetric);
    symmetrize(gpu, big, half, &s0, &mut v)?;
    for into in [&mut s1, &mut s2] {
        symmetrize_in_place(gpu, big, half, into, &mut w)?;
    }
    let mut walk = Walk {
        gpu,
        counts,
        inputs: pairs[0],
        host: &mut *host,
        host_info: &mut *host_info,
    };
    walk.eigensolve(class, big, &mut v, &mut sigma, &mut region, info)?;
    let sigma = walk.eigen(class, "stacked metric", &sigma, info)?;
    let s_max = sigma[big - 1];
    if s_max.is_nan() || s_max <= 0.0 {
        return Err(Error::numerical(format!(
            "nevpt2 PC {class:?}: its stacked metric has no positive eigenvalue (the largest is \
             {s_max:e})"
        )));
    }
    let cut = relative_cut(big, floor);
    let dropped = sigma.iter().take_while(|&&e| e <= cut * s_max).count();
    let m = big - dropped;
    if m == 0 {
        return Err(Error::numerical(format!(
            "nevpt2 PC {class:?}: its cut at {:e} drops every mode of its stacked metric",
            cut * s_max
        )));
    }
    kept_below(class, &sigma, m, " over the uniform space")?;
    let relative: Vec<f64> = sigma[..dropped].iter().map(|e| e / s_max).collect();
    let round_off = NULL_MODES * f64::EPSILON * (big as f64).sqrt();
    let null = relative.iter().take_while(|&&e| e <= round_off).count();
    if null == 0 {
        return Ok((NO_LIFT, relative));
    }

    // X = V_kept diag(σ_kept^−½), big × m column-major: S⁺ = X Xᵀ. Not
    // `Eigensolver::inverse_root`: its cut and its σ^−½ are the host's.
    let mi = dispatch(class, m)?;
    let mut inv = part_mut(&mut inv, 0, m);
    walk.put(&mut inv, sigma[dropped..].iter().map(|e| 1.0 / e.sqrt()))?;
    let mut x = part_mut(&mut x, 0, big * m);
    gpu.dgmm(
        RIGHT,
        bigi,
        mi,
        &part(&v, dropped * big, big * m),
        bigi,
        &inv,
        &mut x,
        bigi,
    )?;
    let mut on = Schur {
        gpu,
        class,
        dims: (big, null, m),
        host,
        host_info,
    };
    let lifts = on.lifts(
        (&s1, &s2),
        (&part(&v, 0, big * null), &x),
        (&mut w, &mut l, &mut eig),
        &mut region,
        info,
    )?;
    let lift = lifts[null - 1] / s_max;
    Ok((
        Lift {
            null,
            lift,
            step: if lift > 0.0 {
                (2.0 * cut / lift).sqrt()
            } else {
                f64::INFINITY
            },
        },
        relative,
    ))
}

/// The module's L and one bra's overlap from the matrices themselves, on
/// gpu0: `s1` and `s2` S′ and S″ (`d × d`, symmetric), `v_n` and `u` the
/// null modes and the kept ones' U (`d × null` and `d × m` column-major),
/// and `bra` the pair's parts, each A and A′ row-major `d × cols` (S's
/// `d × d`, then S₁'s, if any), at S's largest eigenvalue `s_max`, its
/// kept `kept` and its cut `cut`, both relative. It returns L's eigenvalues
/// over `s_max`, ascending, and the overlap in units of its round-off (0
/// with `bra` empty). `scratch` holds `5 d² + d + 1` doubles beside syevd's
/// work at order `null`, `host` `d²`. It synchronizes at each read back.
///
/// # Errors
/// `InvalidConfig` for a `scratch` or `host` under that, or for sizes
/// past the BLAS's 32-bit dispatch; `Numerical` for a failed eigensolve.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(eq!(s1.len(), s2.len()), "S′ and S″ are one order")]
#[debug_requires(
    bra.iter().all(|(a, t)| a.len() == t.len()),
    "each part's A and A′ are one size"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the matrices, the bra, the spectrum's scale and the tenants"
)]
#[track_caller]
pub fn schur_overlap<H, I>(
    gpu: &GpuResources,
    class: Class,
    (s1, s2): (Part<'_, f64>, Part<'_, f64>),
    (v_n, u): (Part<'_, f64>, Part<'_, f64>),
    bra: &[(Part<'_, f64>, Part<'_, f64>)],
    (s_max, kept, cut): (f64, f64, f64),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<f64>, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let d = s1.len().isqrt();
    let (null, m) = (v_n.len() / d.max(1), u.len() / d.max(1));
    let lwork = gpu.syevd_lwork(null)?;
    let need = 2 * d * d + d + products_len(d, lwork);
    let room = host.as_ref().map_or(0, |h| h.len());
    if d * d != s1.len() || scratch.len() < need || room < d * d || info.is_empty() {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Schur overlap: S′ of {} at d = {d}, the scratch {} doubles, \
             the host end {room} and the flag {}, under the {need}, {} and 1 it takes",
            s1.len(),
            scratch.len(),
            info.len(),
            d * d
        )));
    }
    let (mut w, mut rest) = split_at_mut(scratch, d * d);
    let (mut l, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut eig, mut region) = split_at_mut(&mut rest, d);
    let mut on = Schur {
        gpu,
        class,
        dims: (d, null, m),
        host,
        host_info,
    };
    let lifts = on.lifts(
        (&s1, &s2),
        (&v_n, &u),
        (&mut w, &mut l, &mut eig),
        &mut region,
        info,
    )?;
    let relative: Vec<f64> = lifts.iter().map(|x| x / s_max).collect();
    let overlap = if bra.is_empty() {
        0.0
    } else {
        on.overlap((&v_n, &u, &w, &l), bra, (&relative, kept, cut), &mut region)?
    };
    Ok((relative, overlap))
}

/// `class`'s refusal of a ket kept below [`KEPT`] of its metric's largest
/// eigenvalue at its base walk `base` (`docs/nevpt2_hessian.md`, "PC"):
/// `Numerical`, naming `state` when given, the class, its kept and the
/// floor that would cut it. A base with no kept mode or no positive
/// eigenvalue is passed: those are the walk's to refuse.
///
/// # Errors
/// `Numerical` as above.
pub(super) fn kept_refusal<B>(class: Class, base: &Held<B>, state: Option<usize>) -> Status {
    let of = state.map_or_else(String::new, |j| format!(" of state {j}"));
    kept_below(class, &base.sigma, base.lambda.len(), &of)
}

/// [`kept_refusal`] over the ascending `sigma` and its `m` kept modes,
/// `of` naming whose metric it is.
fn kept_below(class: Class, sigma: &[f64], m: usize, of: &str) -> Status {
    let d = sigma.len();
    if m == 0 || m > d {
        return Ok(());
    }
    let s_max = sigma[d - 1];
    if s_max.is_nan() || s_max <= 0.0 {
        return Ok(());
    }
    let kept = sigma[d - m] / s_max;
    if kept >= KEPT {
        return Ok(());
    }
    Err(Error::numerical(format!(
        "nevpt2 PC {class:?}{of}: it keeps {kept:.3e} of its metric's largest eigenvalue, under \
         {KEPT:e}, where its second derivative is not attainable; a pc_floor of {KEPT:e} or more \
         cuts it"
    )))
}

/// The doubles of [`schur_overlap`]'s products past W, L and L's
/// eigenvalues: V_nᵀ S′ (then a part's V_nᵀ A′), `Uᵀ A` and ρ, `d²` each,
/// a norm's one, and syevd's `lwork`.
fn products_len(d: usize, lwork: usize) -> usize {
    3 * d * d + 1 + lwork
}

/// The doubles of scratch [`transition_metric`] takes for `class`: its
/// intermediates, then the larger of their builds (hdm2's δ ⊗ δ among
/// them) and the regrouping's `d²` and its own.
fn transition_scratch(class: Class, counts: &Counts) -> Result<usize> {
    let n = counts.act;
    let d = sizes(class, counts).0;
    let built = transition_matrices(class);
    let made: usize = built.iter().map(|b| b.len(n)).sum();
    let mut build = n.pow(4);
    for &b in built {
        build = build.max(b.scratch(n)?);
    }
    Ok(made + build.max(d * d + regroup_scratch(class, n)?))
}

/// A transition entry's S and S₁ at `inputs`, unsymmetrized and without
/// the rows that read δ alone (`super::pc`, "A transition entry"), row-major
/// into `out`'s first `d²` and the `d n1` after them; `region` holds
/// [`transition_scratch`]'s doubles. Enqueue-only.
#[track_caller]
fn transition_metric<H, I>(
    walk: &Walk<'_, '_, H, I>,
    class: Class,
    out: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (gpu, inputs) = (walk.gpu, walk.inputs);
    let n = walk.counts.act;
    let d = sizes(class, walk.counts).0;
    let built = transition_matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    let at = offsets(&lens);
    let (mut made, mut region) = split_at_mut(region, made_len);
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(&mut made, at[k]);
        let earlier: Vec<_> = built[..k]
            .iter()
            .zip(&at)
            .zip(&lens)
            .map(|((&b, &o), &len)| (b, part(&done, o, len)))
            .collect();
        let mut into = part_mut(&mut tail, 0, lens[k]);
        make(gpu, which, n, inputs, &earlier, &mut into, &mut region)?;
        without_overlap(gpu, which, n, inputs.delta, &mut into, &mut region)?;
    }
    let made = part(&made, 0, made_len);
    let get = |which: Intermediate| -> Part<'_, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(&made, at[j], lens[j])
    };
    let (mut s, mut rest) = split_at_mut(out, d * d);
    let mut s1 = part_mut(&mut rest, 0, d * n1(class, n));
    let (mut tmp, mut work) = split_at_mut(&mut region, d * d);
    let (mut no_k, mut tmp) = split_at_mut(&mut tmp, 0);
    walk.regroup(
        class,
        &get,
        false,
        (&mut s, &mut no_k, &mut s1),
        &mut tmp,
        &mut work,
    )
}

/// The lift's GPU and host ends, and the sizes `(d, null, m)`.
struct Schur<'s, H, I> {
    gpu: &'s GpuResources,
    class: Class,
    dims: (usize, usize, usize),
    host: &'s mut Option<H>,
    host_info: &'s mut Option<I>,
}

impl<H, I> Schur<'_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// `‖x‖`, through the one double `slot`.
    #[track_caller]
    fn norm(
        &mut self,
        x: &impl DeviceSlice<f64>,
        slot: &mut impl DeviceSliceMut<f64>,
    ) -> Result<f64> {
        let len = dispatch(self.class, x.len())?;
        if len == 0 {
            return Ok(0.0);
        }
        // A gemv, not `fb_recipes::dot`, which sums in another order.
        self.gpu.gemv(OP_T, len, 1, 1.0, x, len, x, 0.0, slot)?;
        Ok(read(self.gpu, self.host, slot)?[0].max(0.0).sqrt())
    }

    /// W = V_nᵀ S′ U into `w` and L = V_nᵀ S″ V_n − 2 W Wᵀ into `l`, then
    /// L's eigenvectors E in `l` and its eigenvalues, ascending, returned
    /// and in `eig`; `region` holds [`products_len`]'s doubles.
    #[allow(clippy::type_complexity, reason = "the three outputs")]
    #[track_caller]
    fn lifts(
        &mut self,
        (s1, s2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (v_n, u): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (w, l, eig): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        region: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Vec<f64>> {
        let (gpu, class) = (self.gpu, self.class);
        let (d, null, m) = self.dims;
        let (di, ni, mi) = (
            dispatch(class, d)?,
            dispatch(class, null)?,
            dispatch(class, m)?,
        );
        let (mut sv, mut work) = split_at_mut(region, d * d);
        let mut sv = part_mut(&mut sv, 0, d * null);
        let mut w = part_mut(w, 0, null * m);
        let mut l = part_mut(l, 0, null * null);
        let mut eig = part_mut(eig, 0, null);
        // W as (S′ V_n)ᵀ U, not `congruence`'s V_nᵀ (S′ U), which rounds
        // otherwise.
        gpu.gemm(
            OP_N, OP_N, di, ni, di, 1.0, s1, di, v_n, di, 0.0, &mut sv, di,
        )?;
        gpu.gemm(OP_T, OP_N, ni, mi, di, 1.0, &sv, di, u, di, 0.0, &mut w, ni)?;
        congruence(
            gpu,
            (null, d, d, null),
            (OP_T, v_n),
            s2,
            (OP_N, v_n),
            (1.0, 0.0),
            &mut sv,
            &mut l,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, mi, -2.0, &w, ni, &w, ni, 1.0, &mut l, ni,
        )?;
        let need = gpu.syevd_lwork(null)?;
        if work.len() < need {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?}: syevd at order {null} takes {need} doubles of work, and \
                 its scratch holds {}",
                work.len()
            )));
        }
        gpu.syevd(null, &mut l, &mut eig, &mut work, info)?;
        let end = crate::home(self.host, "nevpt2 PC lift's");
        let flag = crate::home(self.host_info, "nevpt2 PC lift's flag");
        let on = gpu.stream();
        let read = on
            .download(end, &eig)?
            .join(on.download(flag, &part(info, 0, 1))?)?;
        let (end, flag) = turn_read!(read)?;
        let (values, failed) = (end[..null].to_vec(), flag[0]);
        *self.host = Some(end);
        *self.host_info = Some(flag);
        if failed != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: the syevd of its Schur lift returned flag {failed}"
            )));
        }
        Ok(values)
    }

    /// One bra's overlap over its parts `bra` (the module's "The overlap
    /// with a bra"), from [`Self::lifts`]' W and E and `relative`, L's
    /// eigenvalues over S's largest, at `kept` and `cut`; `region` holds
    /// [`products_len`]'s doubles.
    #[allow(clippy::type_complexity, reason = "the four operands")]
    #[allow(
        clippy::disallowed_macros,
        reason = "small scratch: a norm per null mode"
    )]
    #[track_caller]
    fn overlap(
        &mut self,
        (v_n, u, w, e): (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        bra: &[(Part<'_, f64>, Part<'_, f64>)],
        (relative, kept, cut): (&[f64], f64, f64),
        region: &mut impl DeviceSliceMut<f64>,
    ) -> Result<f64> {
        let (gpu, class) = (self.gpu, self.class);
        let (d, null, m) = self.dims;
        let (di, ni, mi) = (
            dispatch(class, d)?,
            dispatch(class, null)?,
            dispatch(class, m)?,
        );
        let (mut lead, mut rest) = split_at_mut(region, d * d);
        let (mut au, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut rho, mut rest) = split_at_mut(&mut rest, d * d);
        let mut slot = part_mut(&mut rest, 0, 1);
        let w_norm = self.norm(&part(w, 0, null * m), &mut slot)?;
        let mut rows = vec![0.0; null];
        let mut scale = 0.0;
        for (a, a_dot) in bra {
            let cols = a.len() / d;
            if cols == 0 {
                continue;
            }
            let ci = dispatch(class, cols)?;
            let mut lead = part_mut(&mut lead, 0, null * cols);
            let mut au = part_mut(&mut au, 0, m * cols);
            let mut rho = part_mut(&mut rho, 0, null * cols);
            // A row-major d × cols read column-major is Aᵀ (cols × d):
            // V_nᵀ A′ and Uᵀ A each (OP_T)(OP_T).
            gpu.gemm(
                OP_T, OP_T, ni, ci, di, 1.0, v_n, di, a_dot, ci, 0.0, &mut lead, ni,
            )?;
            gpu.gemm(OP_T, OP_T, mi, ci, di, 1.0, u, di, a, ci, 0.0, &mut au, mi)?;
            scale += self.norm(a_dot, &mut slot)? + w_norm * self.norm(&au, &mut slot)?;
            gpu.gemm(
                OP_N, OP_N, ni, ci, mi, -1.0, w, ni, &au, mi, 1.0, &mut lead, ni,
            )?;
            gpu.gemm(
                OP_T, OP_N, ni, ci, ni, 1.0, e, ni, &lead, ni, 0.0, &mut rho, ni,
            )?;
            let got = read(self.gpu, self.host, &rho)?;
            for (x, row) in rows.iter_mut().enumerate() {
                *row += (0..cols).map(|c| got[x + null * c].powi(2)).sum::<f64>();
            }
        }
        let num = rows
            .iter()
            .zip(relative)
            .filter(|&(_, &ell)| 0.5 * ell * LIFT_STEP * LIFT_STEP >= cut)
            .map(|(row, _)| row.sqrt())
            .fold(0.0, f64::max);
        let round_off = f64::EPSILON * (d as f64).sqrt() / kept;
        Ok(if scale > 0.0 && kept > 0.0 {
            num / (scale * round_off)
        } else {
            0.0
        })
    }
}

/// [`class_lift`]'s and [`class_couplings_lift`]'s body: the lift, then
/// per bra its pair's A and A′ built where the path's builds were and its
/// overlap. `state` names the ket in the kept refusal.
#[allow(
    clippy::too_many_arguments,
    reason = "the class, its point and path, its bras, the base walk and the tenants"
)]
#[allow(clippy::type_complexity, reason = "the path's two sets of three RDMs")]
#[allow(
    clippy::too_many_lines,
    reason = "the builds, then L, then the bras, in order"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "small scratch: an overlap per bra and a bra's two parts"
)]
#[track_caller]
fn lift_on<B, H, I>(
    gpu: &GpuResources,
    (class, counts): (Class, &Counts),
    (inputs, bras): (&EnergyInputs<'_>, &[(&EnergyInputs<'_>, &EnergyInputs<'_>)]),
    path: (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    (base, floor, state): (&Held<B>, f64, Option<usize>),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Lift, Vec<f64>)>
where
    B: Deref<Target = [f64]>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let d = sizes(class, counts).0;
    let lwork = gpu.syevd_lwork(d)?;
    let (need, pinned) = lift_scratch(class, counts, lwork)?;
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned || info.is_empty() {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Schur lift: the scratch is {} doubles, the host end {room} \
             and the flag {}, under the {need}, {pinned} and 1 it takes",
            scratch.len(),
            info.len()
        )));
    }
    let m = base.lambda.len();
    if base.sigma.len() != d || base.v.len() != d * d || m == 0 || base.u.len() != d * m {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Schur lift: its base walk holds {} of S's {d} eigenvalues, {} \
             of V's {} and {} of U for {m} kept modes",
            base.sigma.len(),
            base.v.len(),
            d * d,
            base.u.len()
        )));
    }
    let s_max = base.sigma[d - 1];
    if s_max.is_nan() || s_max <= 0.0 {
        return Err(Error::numerical(format!(
            "nevpt2 PC {class:?}: its metric has no positive eigenvalue (the largest is \
             {s_max:e})"
        )));
    }
    kept_refusal(class, base, state)?;
    let none = vec![0.0; bras.len()];
    let kept = base.sigma[d - m] / s_max;
    let cut = relative_cut(d, floor);
    let round_off = NULL_MODES * f64::EPSILON * (d as f64).sqrt() * s_max;
    let null = base.sigma[..d - m]
        .iter()
        .take_while(|&&e| e <= round_off)
        .count();
    if null == 0 {
        return Ok((NO_LIFT, none));
    }

    let n = counts.act;
    let mats = matrices_len(class, counts);
    let d2 = d * d;
    let (mut zeros, mut rest) = split_at_mut(scratch, n.pow(2) + n.pow(4) + n.pow(6));
    let (mut at_zero, mut rest) = split_at_mut(&mut rest, mats);
    let (mut at_path, mut rest) = split_at_mut(&mut rest, mats);
    let (mut s1, mut rest) = split_at_mut(&mut rest, d2);
    let (mut s2, mut rest) = split_at_mut(&mut rest, d2);
    let (mut v_n, mut rest) = split_at_mut(&mut rest, d2);
    let (mut u, mut rest) = split_at_mut(&mut rest, d2);
    let (mut w, mut rest) = split_at_mut(&mut rest, d2);
    let (mut l, mut rest) = split_at_mut(&mut rest, d2);
    let (mut eig, mut region) = split_at_mut(&mut rest, d);
    gpu.stream().zero(&mut zeros)?;
    let (dm1, mut rest) = split_at_mut(&mut zeros, n.pow(2));
    let (dm2, dm3) = split_at_mut(&mut rest, n.pow(4));
    let di = dispatch(class, d)?;
    let zero = with_rdms(
        inputs,
        (
            part(&dm1, 0, dm1.len()),
            part(&dm2, 0, dm2.len()),
            part(&dm3, 0, dm3.len()),
        ),
    );
    class_matrices(
        gpu,
        class,
        counts,
        &zero,
        (host, host_info),
        &mut at_zero,
        &mut region,
    )?;
    // S′ and S″: each derivative's build less the zero RDMs' (δ's
    // constants), S the builds' first d².
    for (along, into) in [(path.0, &mut s1), (path.1, &mut s2)] {
        class_matrices(
            gpu,
            class,
            counts,
            &with_rdms(inputs, along),
            (host, host_info),
            &mut at_path,
            &mut region,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            di,
            di,
            1.0,
            &part(&at_path, 0, d2),
            di,
            -1.0,
            &part(&at_zero, 0, d2),
            di,
            into,
            di,
        )?;
    }

    // V_n, V's first `null` columns, and U, d × m column-major.
    {
        let mut walk = Walk {
            gpu,
            counts,
            inputs,
            host: &mut *host,
            host_info: &mut *host_info,
        };
        let mut v_n = part_mut(&mut v_n, 0, d * null);
        walk.put(&mut v_n, base.v[..d * null].iter().copied())?;
        let mut u = part_mut(&mut u, 0, d * m);
        walk.put(&mut u, base.u.iter().copied())?;
    }
    let (v_n, u) = (part(&v_n, 0, d * null), part(&u, 0, d * m));
    let mut on = Schur {
        gpu,
        class,
        dims: (d, null, m),
        host,
        host_info,
    };
    let lifts = on.lifts(
        (&s1, &s2),
        (&v_n, &u),
        (&mut w, &mut l, &mut eig),
        &mut region,
        info,
    )?;
    let relative: Vec<f64> = lifts.iter().map(|x| x / s_max).collect();
    let lift = relative[null - 1];
    let mut overlaps = none;
    let cols = n1(class, n);
    for (&(pair, dot), overlap) in bras.iter().zip(&mut overlaps) {
        // A at the pair, A′ along its tangent: a transition entry's build
        // reads the RDMs alone, linearly.
        for (at, into) in [
            (*pair, &mut at_zero),
            (with_rdms(pair, (dot.dm1, dot.dm2, dot.dm3)), &mut at_path),
        ] {
            let walk = Walk {
                gpu,
                counts,
                inputs: &at,
                host: &mut *on.host,
                host_info: &mut *on.host_info,
            };
            transition_metric(&walk, class, into, &mut region)?;
        }
        let mut parts = vec![(part(&at_zero, 0, d2), part(&at_path, 0, d2))];
        if cols > 0 {
            parts.push((part(&at_zero, d2, d * cols), part(&at_path, d2, d * cols)));
        }
        *overlap = on.overlap(
            (&v_n, &u, &w, &l),
            &parts,
            (&relative, kept, cut),
            &mut region,
        )?;
    }
    Ok((
        Lift {
            null,
            lift,
            step: if lift > 0.0 {
                (2.0 * cut / lift).sqrt()
            } else {
                f64::INFINITY
            },
        },
        overlaps,
    ))
}

/// `inputs` with its dm1, dm2 and dm3 replaced by `rdms`'.
fn with_rdms<'a>(
    inputs: &EnergyInputs<'a>,
    (dm1, dm2, dm3): (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
) -> EnergyInputs<'a> {
    EnergyInputs {
        dm1,
        dm2,
        dm3,
        ..*inputs
    }
}
