//! Computes the Schur lift of a class over the uniform perturber space's
//! stacked metric.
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
//!
//! [`class_lift`]: super::class_lift

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, PartMut, RIGHT, part,
    part_mut, split_at_mut, syevd_lwork,
};
use fb_recipes::{Parity, symmetrize, symmetrize_in_place};

use super::{
    Dims, Lift, Lifted, Moved, NO_LIFT, NULL_MODES, Schur, kept_below, products_len,
    transition_metric, transition_scratch, with_rdms,
};
#[cfg(doc)]
use super::{KEPT, schur_overlap};
use crate::class::{Class, sizes};
use crate::integrals::Counts;
use crate::nevpt2::pc::{Walk, dispatch, relative_cut};
use crate::nevpt2::pc_adjoint::{class_matrices, class_matrices_scratch, matrices_len};
use crate::nevpt2::sc::EnergyInputs;

/// Returns the doubles `(device, pinned)` of scratch
/// [`class_uniform_lift`] takes for `class` over `counts` and `roots`
/// states, `lwork` syevd's work over every order up to `roots d`.
///
/// They are the stacked S, S′ and S″, V, X, W and L, `(roots d)²` each,
/// and σ, its kept modes' inverse roots and L's eigenvalues, `roots d`
/// each, then the larger of one block's build (S, K and S₁,
/// [`matrices_len`], and the larger of a build's and a transition build's
/// scratch) and [`schur_overlap`]'s products beside the eigensolve's work;
/// pinned, the larger of a build's and `roots d`.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_lift::{lift_scratch, uniform_lift_scratch};
/// use fb_mrpt::class::Class;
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

/// Computes the Schur lift of `class` over the uniform space's stacked
/// metric at the n × n `pairs` on gpu0 (the module's "The uniform space").
///
/// `pairs[M n + M′]` is bra M, ket M′, every entry given, as the uniform
/// solve takes them. The lift is taken along the path whose pairs' RDM
/// derivatives are `path`'s, per pair in `pairs`' order its first and
/// second derivative, whose dm1, dm2 and dm3 alone are read, the stacked
/// metric cut at `floor`. It returns the lift, [`Lift::step`] the path's
/// t*, and the stacked metric's dropped eigenvalues over its largest,
/// ascending: its null modes by σ, the first [`Lift::null`] of them.
/// `scratch` and `host` hold [`uniform_lift_scratch`]'s doubles at syevd's
/// work over every order up to `n d`, `info` and `host_info` one `i32`
/// each. It synchronizes at each read back: σ and L's eigenvalues down,
/// the kept modes' inverse roots up.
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
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || room < pinned || info.is_empty() {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform Schur lift: the scratch is {} doubles, the host end \
             {room} and the flag {}, under the {need}, {pinned} and 1 it takes",
            scratch.len(),
            info.len()
        )));
    }
    let b2 = big * big;
    let (s0, mut rest) = split_at_mut(scratch, b2);
    let (s1, mut rest) = split_at_mut(&mut rest, b2);
    let (s2, mut rest) = split_at_mut(&mut rest, b2);
    let (v, mut rest) = split_at_mut(&mut rest, b2);
    let (x, mut rest) = split_at_mut(&mut rest, b2);
    let (w, mut rest) = split_at_mut(&mut rest, b2);
    let (l, mut rest) = split_at_mut(&mut rest, b2);
    let (sigma, mut rest) = split_at_mut(&mut rest, big);
    let (inv, mut rest) = split_at_mut(&mut rest, big);
    let (eig, region) = split_at_mut(&mut rest, big);
    let space = Space {
        class,
        counts,
        pairs,
        path,
        floor,
    };
    let mut tenants = Tenants {
        s0,
        s1,
        s2,
        v,
        x,
        w,
        sigma,
        inv,
        region,
    };
    stacked_metrics(gpu, &space, host, host_info, &mut tenants)?;
    let Kept {
        s_max,
        cut,
        dropped,
        relative,
        null,
        sigma,
    } = stacked_spectrum(gpu, &space, host, host_info, &mut tenants, info)?;
    if null == 0 {
        return Ok((NO_LIFT, relative));
    }
    let m = big - dropped;
    kept_inverse_root(
        gpu,
        &space,
        host,
        host_info,
        &mut tenants,
        &sigma[dropped..],
    )?;
    let mut on = Schur {
        gpu,
        class,
        dims: Dims { d: big, null, m },
        host,
        host_info,
    };
    let moved = Moved {
        s1: part(&tenants.s1, 0, b2),
        s2: part(&tenants.s2, 0, b2),
        v_n: part(&tenants.v, 0, big * null),
        u: part(&tenants.x, 0, big * m),
    };
    let mut lifted = Lifted {
        w: tenants.w,
        l,
        eig,
    };
    let lifts = on.lifts(&moved, &mut lifted, &mut tenants.region, info)?;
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

/// The uniform space's point and path: the class, the n × n pairs, each
/// pair's first and second RDM derivatives, and the floor the stacked
/// metric is cut at.
struct Space<'a, 'e> {
    class: Class,
    counts: &'a Counts,
    pairs: &'a [&'a EnergyInputs<'e>],
    path: &'a [(&'a EnergyInputs<'e>, &'a EnergyInputs<'e>)],
    floor: f64,
}

/// The stacked matrices' places, `(n d)²` each but σ's and its inverse
/// roots' `n d`, and the builds' and products' scratch.
struct Tenants<'a> {
    /// The stacked S.
    s0: PartMut<'a, f64>,
    /// The stacked S′.
    s1: PartMut<'a, f64>,
    /// The stacked S″.
    s2: PartMut<'a, f64>,
    /// S symmetrized, then its eigenvectors V.
    v: PartMut<'a, f64>,
    /// X = V_kept σ_kept^(−½).
    x: PartMut<'a, f64>,
    /// A symmetrization's scratch, then W.
    w: PartMut<'a, f64>,
    /// S's eigenvalues.
    sigma: PartMut<'a, f64>,
    /// The kept ones' inverse roots.
    inv: PartMut<'a, f64>,
    region: PartMut<'a, f64>,
}

/// The stacked metric's spectrum, cut.
struct Kept {
    /// Its largest eigenvalue.
    s_max: f64,
    /// Its cut, relative.
    cut: f64,
    /// Its dropped modes.
    dropped: usize,
    /// Their eigenvalues over `s_max`, ascending.
    relative: Vec<f64>,
    /// Its null modes, the first of the dropped ones.
    null: usize,
    /// Every eigenvalue, ascending.
    sigma: Vec<f64>,
}

/// Stacks S, S′ and S″ over every pair into `to`'s `s0`, `s1` and `s2`,
/// each block built in `to`'s region. Enqueue-only but a build's reads.
#[track_caller]
fn stacked_metrics<H, I>(
    gpu: &GpuResources,
    space: &Space<'_, '_>,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    to: &mut Tenants<'_>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (class, counts, pairs, path) = (space.class, space.counts, space.pairs, space.path);
    let roots = pairs.len().isqrt();
    let d = sizes(class, counts).0;
    let big = roots * d;
    let (di, bigi) = (dispatch(class, d)?, dispatch(class, big)?);
    let (d2, b2) = (d * d, big * big);
    let mats = matrices_len(class, counts);
    let (s0, s1, s2, region) = (&mut to.s0, &mut to.s1, &mut to.s2, &mut to.region);
    // Block (M, M′) of S, S′ and S″, row-major at (M d, M′ d): a root's own
    // S as its solve builds it, a transition's at its RDMs, and S′ and S″
    // a transition's at the RDMs' derivatives, ⟨M|M′⟩ held.
    for (at, (&pair, &(first, second))) in pairs.iter().zip(path).enumerate() {
        let (a, b) = (at / roots, at % roots);
        let offset = a * d * big + b * d;
        for k in 0..3 {
            let (mut out, mut work) = split_at_mut(region, mats);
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
                    1 => with_rdms(pair, first),
                    _ => with_rdms(pair, second),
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
                0 => &mut *s0,
                1 => &mut *s1,
                _ => &mut *s2,
            };
            // A row-major d × d read column-major at the leading dimension
            // `big` is its block's transpose, as the source's is.
            let block = part(&out, 0, d2);
            let mut to = part_mut(into, offset, b2 - offset);
            gpu.stream().copy_2d(&mut to, bigi, &block, di, di, di)?;
        }
    }
    Ok(())
}

/// Symmetrizes the stacked S, S′ and S″, solves S's eigenproblem into
/// `to`'s `v` and cuts its spectrum at `space`'s floor, refusing a metric
/// with no positive eigenvalue, one the cut drops whole or one kept below
/// [`KEPT`](super::KEPT).
#[track_caller]
fn stacked_spectrum<H, I>(
    gpu: &GpuResources,
    space: &Space<'_, '_>,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    to: &mut Tenants<'_>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Kept>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (class, counts, pairs) = (space.class, space.counts, space.pairs);
    let big = pairs.len().isqrt() * sizes(class, counts).0;
    // Each symmetrized, ½ (A + Aᵀ), as the uniform pencil reads S; S into
    // V for its eigensolve, S′ and S″ through W back in place.
    let half = (0.5, Parity::Symmetric);
    symmetrize(gpu, big, half, &to.s0, &mut to.v)?;
    for into in [&mut to.s1, &mut to.s2] {
        symmetrize_in_place(gpu, big, half, into, &mut to.w)?;
    }
    let mut walk = Walk {
        gpu,
        counts,
        inputs: pairs[0],
        host: &mut *host,
        host_info: &mut *host_info,
    };
    walk.eigensolve(class, big, &mut to.v, &mut to.sigma, &mut to.region, info)?;
    let sigma = walk.eigen(class, "stacked metric", &to.sigma, info)?;
    let s_max = sigma[big - 1];
    if s_max.is_nan() || s_max <= 0.0 {
        return Err(Error::numerical(format!(
            "nevpt2 PC {class:?}: its stacked metric has no positive eigenvalue (the largest is \
             {s_max:e})"
        )));
    }
    let cut = relative_cut(big, space.floor);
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
    Ok(Kept {
        s_max,
        cut,
        dropped,
        relative,
        null,
        sigma,
    })
}

/// Writes X = V_kept diag(σ_kept^−½), `n d × m` column-major, into `to`'s
/// `x` from the kept eigenvalues `kept`: S⁺ = X Xᵀ.
#[track_caller]
fn kept_inverse_root<H, I>(
    gpu: &GpuResources,
    space: &Space<'_, '_>,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    to: &mut Tenants<'_>,
    kept: &[f64],
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (class, counts, pairs) = (space.class, space.counts, space.pairs);
    let big = pairs.len().isqrt() * sizes(class, counts).0;
    let m = kept.len();
    let dropped = big - m;
    let bigi = dispatch(class, big)?;
    let mut walk = Walk {
        gpu,
        counts,
        inputs: pairs[0],
        host: &mut *host,
        host_info: &mut *host_info,
    };
    // X = V_kept diag(σ_kept^−½), big × m column-major: S⁺ = X Xᵀ. Not
    // `Eigensolver::inverse_root`: its cut and its σ^−½ are the host's.
    let mi = dispatch(class, m)?;
    let mut inv = part_mut(&mut to.inv, 0, m);
    walk.put(&mut inv, kept.iter().map(|e| 1.0 / e.sqrt()))?;
    let mut x = part_mut(&mut to.x, 0, big * m);
    gpu.dgmm(
        RIGHT,
        bigi,
        mi,
        &part(&to.v, dropped * big, big * m),
        bigi,
        &inv,
        &mut x,
        bigi,
    )
}
