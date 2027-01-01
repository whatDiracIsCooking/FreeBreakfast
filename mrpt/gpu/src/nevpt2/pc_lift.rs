//! Computes partially contracted NEVPT2's Schur lift
//! (`docs/nevpt2_hessian.md`, "PC"): how a class metric's null modes rise
//! at second order along a path of the CI vector.
//!
//! It is the port of `pc_metric_lifts`
//! (`cpp-final:src/nevpt2/energy/pc.cpp`; the gradient README's "The Schur
//! lift" and "The Schur lift on every model state"). One class's lift is
//! [`class_lift`], over the scratch [`lift_scratch`] sizes; a ket's with
//! its null modes' first-order overlap with each bra is
//! [`class_couplings_lift`], over the same scratch, whose algebra on given
//! matrices is [`schur_overlap`]. Under the uniform space
//! (`docs/nevpt2.md`, "The uniform perturber space") a class's lift is
//! [`class_uniform_lift`]'s, over the scratch [`uniform_lift_scratch`]
//! sizes.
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
//!
//! The stacked metric of the uniform space is [`class_uniform_lift`]'s
//! (`uniform`'s "The uniform space").

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, Part, PartMut, part,
    part_mut, split_at_mut,
};

use super::pc_adjoint::{Held, class_matrices, class_matrices_scratch, matrices_len};
use crate::class::{Class, n1, sizes};
use crate::class_solve::{Walk, dispatch, relative_cut};
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;

mod schur;
mod transition;
mod uniform;

pub use self::schur::schur_overlap;
use self::schur::{Cut, Dims, Lifted, Moved, Schur, products_len};
use self::transition::{transition_metric, transition_scratch};
pub use self::uniform::{class_uniform_lift, uniform_lift_scratch};

/// A dropped mode at or below this multiple of σ's round-off, `ε √d` of
/// S's largest, is a null mode of S (the C++'s `kPcNullModes`).
pub const NULL_MODES: f64 = 10.0;

/// The least kept eigenvalue of S, relative to its largest, at which a
/// class's second derivative is taken (`docs/nevpt2_hessian.md`, "PC").
pub const KEPT: f64 = 1e-10;

/// Sets the step along a direction within which a lifted null mode counts
/// toward a bra's overlap: 1e-3 bohr, the C++'s `kPcLiftStep`.
///
/// A mode that needs more to reach the cut is no lift within any step a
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

/// Returns the doubles `(device, pinned)` of scratch [`class_lift`] and
/// [`class_couplings_lift`] take for `class` over `counts`, `lwork`
/// syevd's work at S's order.
///
/// They are zero RDMs, two builds of S, K and S₁ (a bra's A and A′ after
/// them, [`matrices_len`] each), S′, S″, V's, U's, W's and L's `d²` each
/// and L's `d` eigenvalues, then the largest of a build's, a transition
/// build's and [`schur_overlap`]'s products' `3 d² + 1` beside the
/// eigensolve's work; pinned, S, K and S₁'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_lift::lift_scratch;
/// use fb_mrpt::class::Class;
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

/// Computes the Schur lift of `class` (the module's "The lift") at the
/// state `inputs` on gpu0 along the path whose RDMs' first and second
/// derivatives are `path`'s.
///
/// Each of `path`'s is `(dm1, dm2, dm3)`, over `base`, the class's own
/// walk at `inputs` at `floor` (`class_energy_walk` with no held set, its
/// report on), whose V, σ and U it reads. `scratch` and `host` hold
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
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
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
    let ((dm1, dm2, dm3), second) = path;
    let ket = Ket {
        class,
        counts,
        inputs,
        bras: &[],
        first: EnergyInputs {
            dm1,
            dm2,
            dm3,
            ..*inputs
        },
        second: EnergyInputs {
            dm1: second.0,
            dm2: second.1,
            dm3: second.2,
            ..*inputs
        },
        base,
        floor,
        state: None,
    };
    let (lift, _) = lift_on(gpu, &ket, host, host_info, scratch, info)?;
    Ok(lift)
}

/// Runs [`class_lift`] of ket N at the state `inputs`, its own pair's
/// entry, along N's own path `path`, with its null modes' first-order
/// overlap with each bra (the module's "The overlap with a bra").
///
/// Per bra M, `bras` holds the pair (N, M)'s transition entry and its
/// tangent along the path, whose dm1, dm2 and dm3 alone are read. It
/// returns the lift and, per bra in `bras`' order, the overlap in units of
/// its round-off. `state` is N, named in a refusal. Its scratch is
/// [`lift_scratch`]'s, the pair's matrices built in turn in the space the
/// path's builds took.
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
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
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
    let ((dm1, dm2, dm3), second) = path;
    let ket = Ket {
        class,
        counts,
        inputs,
        bras,
        first: EnergyInputs {
            dm1,
            dm2,
            dm3,
            ..*inputs
        },
        second: EnergyInputs {
            dm1: second.0,
            dm2: second.1,
            dm3: second.2,
            ..*inputs
        },
        base,
        floor,
        state: Some(state),
    };
    lift_on(gpu, &ket, host, host_info, scratch, info)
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

/// A ket's lift's inputs: its class and point, its bras, the point at its
/// path's derivatives and its base walk.
struct Ket<'a, 'e, B> {
    class: Class,
    counts: &'a Counts,
    /// The state's own entry.
    inputs: &'a EnergyInputs<'e>,
    /// Per bra, the pair's transition entry and its tangent along the path.
    bras: &'a [(&'a EnergyInputs<'e>, &'a EnergyInputs<'e>)],
    /// `inputs` at the RDMs' first derivatives along the path.
    first: EnergyInputs<'e>,
    /// `inputs` at their second derivatives.
    second: EnergyInputs<'e>,
    base: &'a Held<B>,
    floor: f64,
    /// The ket, named in the kept refusal.
    state: Option<usize>,
}

/// The base walk's spectrum as a lift reads it.
struct Spectrum {
    /// S's largest eigenvalue.
    s_max: f64,
    /// Its smallest kept eigenvalue over `s_max`.
    kept: f64,
    /// Its cut, relative too.
    cut: f64,
    /// Its null modes.
    null: usize,
}

/// Where a lift's builds land: the zero RDMs, two builds of S, K and S₁
/// (then a bra's A and A′), and the builds' scratch.
struct Builds<'a> {
    zeros: PartMut<'a, f64>,
    at_zero: PartMut<'a, f64>,
    at_path: PartMut<'a, f64>,
    region: PartMut<'a, f64>,
}

/// [`class_lift`]'s and [`class_couplings_lift`]'s body: the lift, then
/// per bra its pair's A and A′ built where the path's builds were and its
/// overlap.
#[expect(
    clippy::disallowed_macros,
    reason = "small scratch: an overlap per bra"
)]
#[track_caller]
fn lift_on<B, H, I>(
    gpu: &GpuResources,
    ket: &Ket<'_, '_, B>,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Lift, Vec<f64>)>
where
    B: Deref<Target = [f64]>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (class, counts, base) = (ket.class, ket.counts, ket.base);
    let d = sizes(class, counts).0;
    let m = base.lambda.len();
    let room = host.as_ref().map_or(0, HostSlice::len);
    let Spectrum {
        s_max,
        kept,
        cut,
        null,
    } = base_spectrum(gpu, ket, room, scratch, info)?;
    let none = vec![0.0; ket.bras.len()];
    if null == 0 {
        return Ok((NO_LIFT, none));
    }

    let n = counts.act;
    let mats = matrices_len(class, counts);
    let d2 = d * d;
    let (zeros, mut rest) = split_at_mut(scratch, n.pow(2) + n.pow(4) + n.pow(6));
    let (at_zero, mut rest) = split_at_mut(&mut rest, mats);
    let (at_path, mut rest) = split_at_mut(&mut rest, mats);
    let (mut s1, mut rest) = split_at_mut(&mut rest, d2);
    let (mut s2, mut rest) = split_at_mut(&mut rest, d2);
    let (mut v_n, mut rest) = split_at_mut(&mut rest, d2);
    let (mut u, mut rest) = split_at_mut(&mut rest, d2);
    let (w, mut rest) = split_at_mut(&mut rest, d2);
    let (l, mut rest) = split_at_mut(&mut rest, d2);
    let (eig, region) = split_at_mut(&mut rest, d);
    let mut builds = Builds {
        zeros,
        at_zero,
        at_path,
        region,
    };
    let mut on = Schur {
        gpu,
        class,
        dims: Dims { d, null, m },
        host,
        host_info,
    };
    path_metrics(&mut on, ket, &mut builds, &mut s1, &mut s2)?;

    // V_n, V's first `null` columns, and U, d × m column-major.
    {
        let mut walk = Walk {
            gpu,
            counts,
            inputs: ket.inputs,
            host: &mut *on.host,
            host_info: &mut *on.host_info,
        };
        let mut v_n = part_mut(&mut v_n, 0, d * null);
        walk.put(&mut v_n, base.v[..d * null].iter().copied())?;
        let mut u = part_mut(&mut u, 0, d * m);
        walk.put(&mut u, base.u.iter().copied())?;
    }
    let moved = Moved {
        s1: part(&s1, 0, d2),
        s2: part(&s2, 0, d2),
        v_n: part(&v_n, 0, d * null),
        u: part(&u, 0, d * m),
    };
    let mut lifted = Lifted { w, l, eig };
    let lifts = on.lifts(&moved, &mut lifted, &mut builds.region, info)?;
    let relative: Vec<f64> = lifts.iter().map(|x| x / s_max).collect();
    let lift = relative[null - 1];
    let mut overlaps = none;
    let at = Cut {
        relative: &relative,
        kept,
        cut,
    };
    bra_overlaps(
        &mut on,
        ket,
        &moved,
        &lifted,
        &at,
        &mut builds,
        &mut overlaps,
    )?;
    Ok((lift_at(null, lift, cut), overlaps))
}

/// The lift of `null` modes whose L's largest eigenvalue over S's largest
/// is `lift`, its step from the relative `cut`.
fn lift_at(null: usize, lift: f64, cut: f64) -> Lift {
    Lift {
        null,
        lift,
        step: if lift > 0.0 {
            (2.0 * cut / lift).sqrt()
        } else {
            f64::INFINITY
        },
    }
}

/// Checks `ket`'s scratch and its base walk's sizes, refuses a metric with
/// no positive eigenvalue or kept below [`KEPT`], and reads the walk's
/// spectrum; `room` is the host end's doubles.
fn base_spectrum<B>(
    gpu: &GpuResources,
    ket: &Ket<'_, '_, B>,
    room: usize,
    scratch: &impl DeviceSlice<f64>,
    info: &impl DeviceSlice<i32>,
) -> Result<Spectrum>
where
    B: Deref<Target = [f64]>,
{
    let (class, counts, base) = (ket.class, ket.counts, ket.base);
    let d = sizes(class, counts).0;
    let lwork = gpu.syevd_lwork(d)?;
    let (need, pinned) = lift_scratch(class, counts, lwork)?;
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
    kept_refusal(class, base, ket.state)?;
    let kept = base.sigma[d - m] / s_max;
    let cut = relative_cut(d, ket.floor);
    let round_off = NULL_MODES * f64::EPSILON * (d as f64).sqrt() * s_max;
    let null = base.sigma[..d - m]
        .iter()
        .take_while(|&&e| e <= round_off)
        .count();
    Ok(Spectrum {
        s_max,
        kept,
        cut,
        null,
    })
}

/// Builds S′ into `s1` and S″ into `s2`: the class's S at each of the
/// path's derivatives less its build at zero RDMs, which `builds` keeps.
#[track_caller]
fn path_metrics<'p, B, H, I>(
    on: &mut Schur<'_, H, I>,
    ket: &Ket<'_, '_, B>,
    builds: &mut Builds<'_>,
    s1: &mut PartMut<'p, f64>,
    s2: &mut PartMut<'p, f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (gpu, class, counts, inputs) = (on.gpu, ket.class, ket.counts, ket.inputs);
    let (host, host_info) = (&mut *on.host, &mut *on.host_info);
    let (n, d) = (counts.act, on.dims.d);
    let d2 = d * d;
    let Builds {
        zeros,
        at_zero,
        at_path,
        region,
    } = builds;
    gpu.stream().zero(zeros)?;
    let (dm1, mut rest) = split_at_mut(zeros, n.pow(2));
    let (dm2, dm3) = split_at_mut(&mut rest, n.pow(4));
    let di = dispatch(class, d)?;
    let zero = EnergyInputs {
        dm1: part(&dm1, 0, dm1.len()),
        dm2: part(&dm2, 0, dm2.len()),
        dm3: part(&dm3, 0, dm3.len()),
        ..*inputs
    };
    class_matrices(
        gpu,
        class,
        counts,
        &zero,
        (host, host_info),
        at_zero,
        region,
    )?;
    // S′ and S″: each derivative's build less the zero RDMs' (δ's
    // constants), S the builds' first d².
    for (along, into) in [(&ket.first, s1), (&ket.second, s2)] {
        class_matrices(
            gpu,
            class,
            counts,
            along,
            (host, host_info),
            at_path,
            region,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            di,
            di,
            1.0,
            &part(at_path, 0, d2),
            di,
            -1.0,
            &part(at_zero, 0, d2),
            di,
            into,
            di,
        )?;
    }
    Ok(())
}

/// Fills `overlaps`, per bra of `ket` its overlap with the lifted modes
/// (the module's "The overlap with a bra"), the pair's A and A′ built in
/// `builds` in turn.
#[expect(clippy::disallowed_macros, reason = "small scratch: a bra's two parts")]
#[track_caller]
fn bra_overlaps<B, H, I>(
    on: &mut Schur<'_, H, I>,
    ket: &Ket<'_, '_, B>,
    moved: &Moved<'_>,
    lifted: &Lifted<'_>,
    at: &Cut<'_>,
    builds: &mut Builds<'_>,
    overlaps: &mut [f64],
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (gpu, class, counts) = (on.gpu, ket.class, ket.counts);
    let d = on.dims.d;
    let d2 = d * d;
    let (at_zero, at_path, region) = (&mut builds.at_zero, &mut builds.at_path, &mut builds.region);
    let cols = n1(class, counts.act);
    for (&(pair, dot), overlap) in ket.bras.iter().zip(overlaps) {
        // A at the pair, A′ along its tangent: a transition entry's build
        // reads the RDMs alone, linearly.
        for (entry, into) in [
            (*pair, &mut *at_zero),
            (with_rdms(pair, dot), &mut *at_path),
        ] {
            let walk = Walk {
                gpu,
                counts,
                inputs: &entry,
                host: &mut *on.host,
                host_info: &mut *on.host_info,
            };
            transition_metric(&walk, class, into, region)?;
        }
        let mut parts = vec![(part(at_zero, 0, d2), part(at_path, 0, d2))];
        if cols > 0 {
            parts.push((part(at_zero, d2, d * cols), part(at_path, d2, d * cols)));
        }
        *overlap = on.overlap(moved, lifted, &parts, at, region)?;
    }
    Ok(())
}

/// `inputs` with its dm1, dm2 and dm3 replaced by `from`'s.
fn with_rdms<'a>(inputs: &EnergyInputs<'a>, from: &EnergyInputs<'a>) -> EnergyInputs<'a> {
    EnergyInputs {
        dm1: from.dm1,
        dm2: from.dm2,
        dm3: from.dm3,
        ..*inputs
    }
}
