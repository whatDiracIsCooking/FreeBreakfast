//! Partially contracted NEVPT2's Schur lift (`docs/nevpt2_hessian.md`,
//! "PC"): how a class metric's null modes rise at second order along a
//! path of the CI vector, the port of the one-state `pc_metric_lifts`
//! (`cpp-final:src/nevpt2/energy/pc.cpp`; the gradient README's "The Schur
//! lift"). One class's lift is [`class_lift`], over the scratch
//! [`lift_scratch`] sizes.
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
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `pc_metric_lifts`, one state, one class | [`class_lift`] |
//! | `PcMetricLifts::lift`, and `cut` and `kept` | [`Lift::lift`]; the base walk's [`ClassEnergy`](super::pc::ClassEnergy) |
//! | the hessian step's t* | [`Lift::step`] |
//! | `PcMetricLifts::overlap`, the QD overload | not ported (#3362) |
//! | `pc_metric_lifts_footprint` | [`lift_scratch`] |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};

use super::integrals::Counts;
use super::pc::{Walk, dispatch, relative_cut, sizes};
use super::pc_adjoint::{Held, class_matrices, class_matrices_scratch, matrices_len};
use super::sc::{Class, EnergyInputs};
use crate::{OP_N, OP_T};

/// A dropped mode at or below this multiple of σ's round-off, `ε √d` of
/// S's largest, is a null mode of S (the C++'s `kPcNullModes`).
pub const NULL_MODES: f64 = 10.0;

/// The least kept eigenvalue of S, relative to its largest, at which a
/// class's second derivative is taken (`docs/nevpt2_hessian.md`, "PC").
pub const KEPT: f64 = 1e-10;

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

/// The doubles `(device, pinned)` of scratch [`class_lift`] takes for
/// `class` over `counts`, `lwork` syevd's work at S's order: zero RDMs,
/// two builds of S, K and S₁ ([`matrices_len`]), S′, S″, V's and U's
/// `d²` each, then the larger of a build's and the products' `3 d² + d`
/// beside the eigensolve's work; pinned, S, K and S₁'s.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_lift::lift_scratch;
/// use fb_mcscf::nevpt2::sc::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (device, pinned) = lift_scratch(Class::Sir, &counts, 64).unwrap();
/// assert!(device > 4 * 18 * 18 && pinned >= 18 * 18);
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
    let tail = class_matrices_scratch(class, counts)?.max(3 * d * d + d + lwork);
    Ok((zeros + 2 * mats + 4 * d * d + tail, mats.max(8)))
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
#[allow(clippy::too_many_lines, reason = "the builds, then L, in order")]
#[track_caller]
pub fn class_lift<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    path: (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    (base, floor): (&Held, f64),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Lift>
where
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
    let kept = base.sigma[d - m] / s_max;
    if kept < KEPT {
        return Err(Error::numerical(format!(
            "nevpt2 PC {class:?}: it keeps {kept:.3e} of its metric's largest eigenvalue, under \
             {KEPT:e}, where its second derivative is not attainable; a pc_floor of {KEPT:e} \
             or more cuts it"
        )));
    }
    let cut = relative_cut(d, floor);
    let round_off = NULL_MODES * f64::EPSILON * (d as f64).sqrt() * s_max;
    let null = base.sigma[..d - m]
        .iter()
        .take_while(|&&e| e <= round_off)
        .count();
    if null == 0 {
        return Ok(Lift {
            null,
            lift: 0.0,
            step: f64::INFINITY,
        });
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
    let (mut u, mut region) = split_at_mut(&mut rest, d2);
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

    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    // V_n, V's first `null` columns, and U, d × m column-major.
    let mut v_n = part_mut(&mut v_n, 0, d * null);
    walk.put(&mut v_n, base.v[..d * null].iter().copied())?;
    let mut u = part_mut(&mut u, 0, d * m);
    walk.put(&mut u, base.u.iter().copied())?;
    let (ni, mi) = (dispatch(class, null)?, dispatch(class, m)?);
    let (mut sv, mut rest) = split_at_mut(&mut region, d2);
    let (mut w, mut rest) = split_at_mut(&mut rest, d2);
    let (mut l, mut rest) = split_at_mut(&mut rest, d2);
    let (mut eig, mut work) = split_at_mut(&mut rest, d);
    let mut sv = part_mut(&mut sv, 0, d * null);
    let mut w = part_mut(&mut w, 0, null * m);
    let mut l = part_mut(&mut l, 0, null * null);
    let mut eig = part_mut(&mut eig, 0, null);
    // W = V_nᵀ S′ U, then L = V_nᵀ S″ V_n − 2 W Wᵀ (S⁺ = U Uᵀ).
    gpu.gemm(
        OP_N, OP_N, di, ni, di, 1.0, &s1, di, &v_n, di, 0.0, &mut sv, di,
    )?;
    gpu.gemm(
        OP_T, OP_N, ni, mi, di, 1.0, &sv, di, &u, di, 0.0, &mut w, ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, di, ni, di, 1.0, &s2, di, &v_n, di, 0.0, &mut sv, di,
    )?;
    gpu.gemm(
        OP_T, OP_N, ni, ni, di, 1.0, &v_n, di, &sv, di, 0.0, &mut l, ni,
    )?;
    gpu.gemm(
        OP_N, OP_T, ni, ni, mi, -2.0, &w, ni, &w, ni, 1.0, &mut l, ni,
    )?;
    walk.eigensolve(class, null, &mut l, &mut eig, &mut work, info)?;
    let lifts = walk.eigen(class, "Schur lift", &eig, info)?;
    let lift = lifts[null - 1] / s_max;
    Ok(Lift {
        null,
        lift,
        step: if lift > 0.0 {
            (2.0 * cut / lift).sqrt()
        } else {
            f64::INFINITY
        },
    })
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
