//! Runs a class's metric, Fock block and right-hand side backwards, bilinear
//! in the amplitudes.
//!
//! It is the adjoint of [`super::classes`]' S, A and b for the eight
//! classes ([`class_adjoint`] over [`class_adjoint_scratch`]'s doubles), on
//! the structure of the NEVPT2 gradient's class walks
//! (`docs/caspt2_gradient.md`, "The adjoint's operands").
//!
//! # The form
//!
//! At a class's bases held fixed, over its tuples t (a paired class's ±
//! ones, each block its own U; the others' PC's), k the kept modes, and Δ_t
//! the tuple's virtual less its core orbital energies,
//!
//! ```text
//! Q = Σ_(L,T) L·Ĥ T + Σ_(P,R) P·Ŝ R + M_b·V        V = Uᵀ b
//! Ĥ = Uᵀ (A + Δ_t S) U        Ŝ = Uᵀ S U
//! ```
//!
//! ([`Form`]). At a solution y of `Ĥ y = −V` the class's Hylleraas value is
//! Q at the one Ĥ pair (y, y) and `M_b = 2 y`. Ĥ is diagonal, λ_k + Δ_t, and
//! Ŝ is 1 only at the point itself: the bars keep the elements between two
//! modes.
//!
//! - **A ± block's S_± and A_±** ([`super::classes`], "The ± coordinates")
//!   are the class's S and A, each symmetrized as the solve's:
//!   `U_±ᵀ X_± U_± = c U_±ᵀ X U_±`, `c = (1, 3)` for Sijr and Srsi, `(2, 2)`
//!   for Srs and Sij, whose U_± has the swap P's own sign, and 1 elsewhere.
//! - **V** is the solve's: PC's walk's rows `y_t = (S U)ᵀ x_t + (S₁ U)ᵀ h1_t`
//!   over the slabs x and Sr's, Si's and Sir's one-body rows h1. A paired
//!   class's go to their exchange partners' covariant (`2 y_t − y_t′` for
//!   Sijr and Srsi, `y_t′` for Srs and Sij, `4 x_t − 2 x_t′` for Sijrs) and
//!   to ± by [`Paired::to_pm`], whose `K_± = Uᵀ S U_±` is held with the
//!   bases: `K_±ᵀ Uᵀ = U_±ᵀ`.
//! - **Sijrs** has no U: `Ĥ = Δ_t`, `Ŝ = 1`, its bars Δ's and the slab's.
//!
//! # The bars
//!
//! With `W[X] = Σ c U X Uᵀ` over the blocks, z the transpose of V's map on
//! M_b (a row a tuple) and `[·]` the symmetric part, summed over the pairs,
//!
//! ```text
//! Ā = [W[Σ_t T_t L_tᵀ]]      x̄_t = S U z_t      h̄1_t = S₁ U z_t      Δ̄_t = L_t · T_t
//! S̄ = [W[Σ_t (Δ_t T_t L_tᵀ + R_t P_tᵀ)] + Σ_t (x_t z_tᵀ) Uᵀ] + the dressing's
//! S̄₁ = Σ_t (h1_t z_tᵀ) Uᵀ
//! ```
//!
//! Δ̄_t reads `Ŝ = 1`, so the inputs are the ones the bases were solved at.
//! x̄ and Sr's exchange in h1 go onto Λ, the rest of h̄1 onto F^I, Δ̄ onto the
//! orbital energies, `+` a virtual's and `−` a core's, Ā, S̄ and S̄₁ onto what
//! the blocks read. What stays the caller's is [`Bars`]'.

mod dressing;
mod pairs;
mod transition;
mod turn;
mod walk;

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{PinnedBuf, widest};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::Parity;

use self::dressing::Back;
use self::pairs::{Pairs, linear_rows};
pub(super) use self::transition::{
    Transition, TransitionBars, transition_adjoint, transition_adjoint_scratch,
};
use self::turn::turned;
use self::walk::{Linear, Reverse, SR_DIAGONAL};
#[cfg(doc)]
use super::classes::Paired;
use super::classes::{
    Metric, build_len, class_block, empty, fill_rows, front_len, labels, made_len, none_struck,
    pairs_up, read_front, reads_dm3, reads_dm4f, regroup, rows_block, rows_len, rows_scratch,
};
use super::{Inputs, Solved};
use crate::class::{
    Batch, Class, n1, one_body, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::class_solve::Walk;
use crate::class_solve::adjoint::contraction_scratch;
use crate::integrals::{Counts, LambdaTarget};
use crate::intermediates::einsum_scratch;

/// The bilinear form Q one class is differentiated at (the module's "The
/// form").
///
/// Each amplitude set is the class's coordinates laid as
/// [`Solution::amplitudes`](super::Solution::amplitudes)' share of it: `m` a
/// tuple in PC's order, or a paired class's + block's pairs, `m_+` a pair,
/// then the − block's.
#[derive(Clone, Copy)]
pub struct Form<'a> {
    /// The class and its bases, held fixed.
    pub basis: &'a Solved,
    /// The pairs (L, T) on Ĥ.
    pub fock: &'a [AmplitudePair<'a>],
    /// The pairs (P, R) on Ŝ.
    pub metric: &'a [AmplitudePair<'a>],
    /// M_b, V's.
    pub linear: &'a [f64],
    /// Where the basis has a [`Solved::span`], the residuals of what reads
    /// U beside the class's own blocks, over the span's dropped modes:
    /// [`Span::residuals`](super::Span::residuals) doubles, `V_nᵀ Ū`'s
    /// share. None is zero, and is all a basis without a span takes.
    pub outside: Option<&'a [f64]>,
}

/// Two amplitude sets a matrix is taken between, `left · X right`.
#[derive(Clone, Copy, Debug)]
pub struct AmplitudePair<'a> {
    /// L or P.
    pub left: &'a [f64],
    /// T or R.
    pub right: &'a [f64],
}

/// The bars one class's reverse adds onto, each its field's layout and
/// length (the module's "The bars"); the caller zeroes them.
///
/// dm2f = dm2 · f, dm3f = dm3 · f, dm4f and `E0^act = Σ_tu f_tu γ_tu` are
/// inputs of their own here, their bars summed over the classes before the
/// caller takes them onto dm2, dm3, the CI vector, γ and f_tu. A's E0^act stands beside the
/// connected RDMs alone (`dm2f − E0^act dm1`): a metric's constant terms
/// carry none, their ⟨F⟩ and their E0^act cancelled in the forward. The
/// bases are held, but for the turn of a [`Solved::span`] with S, which S's
/// bar takes.
pub struct Bars<'a> {
    /// On dm1, `n_act²`.
    pub dm1: PartMut<'a, f64>,
    /// On dm2, `n_act⁴`.
    pub dm2: PartMut<'a, f64>,
    /// On dm3, `n_act⁶`.
    pub dm3: PartMut<'a, f64>,
    /// On dm2f = ⟨E_pq F⟩, `n_act²`.
    pub dm2f: PartMut<'a, f64>,
    /// On dm3f = ⟨E_pq E_rs F⟩, `n_act⁴`.
    pub dm3f: PartMut<'a, f64>,
    /// On dm4f = ⟨E_pq E_rs E_tu F⟩, `n_act⁶`: Sr's and Si's.
    pub dm4f: PartMut<'a, f64>,
    /// On f_tu through the label dressing, `n_act²`, raw: the caller
    /// symmetrizes once, after dm2f's and dm3f's bars have gone onto it.
    pub f_act: PartMut<'a, f64>,
    /// On F^I, `n_mo²`: the rectangular bar at the block Sr (f_ta's place),
    /// Si (f_it's) or Sir (f_ia's) reads, whole there.
    pub inactive: PartMut<'a, f64>,
    /// On E0^act, host.
    pub e0_act: &'a mut f64,
    /// On the correlated core orbital energies, host.
    pub e_core: &'a mut [f64],
    /// On the virtual orbital energies, host.
    pub e_virt: &'a mut [f64],
}

/// What a basis extent past the BLAS's index is named.
const BASIS: &str = "caspt2 reverse: a class's basis";

/// A class's reverse walk at a batch: its step over the batch axis and its
/// scratch.
#[derive(Clone, Copy)]
struct Plan {
    step: usize,
    device: usize,
    pinned: usize,
}

/// The dressing's two einsums, `A[P, a, c] = Σ_w S[P, w, c] f[w, a]`
/// backwards onto f and onto S.
const DRESSING: [&str; 2] = ["pwc,pac->wa", "pac,wa->pwc"];

/// Each label's extents `[P, n_act, c]` of the dressing over S's `d × d`.
fn label_dims(class: Class, n: usize, d: usize) -> impl Iterator<Item = (f64, [usize; 3])> {
    let signs = labels(class);
    signs.iter().enumerate().map(move |(k, &sign)| {
        let inner: usize = signs[k + 1..].iter().map(|_| n).product();
        (sign, [d * d / (n * inner), n, inner])
    })
}

/// `class`'s reverse over `c` at a batch of `width` of its batch axis, 0
/// the whole extent: the device doubles S and A and their front, then the
/// more of the block's build and [`held_len`]'s with the most of the
/// one-body rows' and S₁'s build, the walk, the quadratic form's and the
/// blocks' way back; pinned, a batch's rows, a `d²` or δ.
fn plan(class: Class, c: &Counts, width: usize) -> Result<Plan> {
    let n = c.act;
    let (d, extent) = sizes(class, c);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if class == Class::Sijrs {
        let len = tuples_of(class, c, step);
        return Ok(Plan {
            step,
            device: len,
            pinned: len,
        });
    }
    if empty(class, c) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let (d2, two) = (d * d, [n, n]);
    let rows = tuples(class, c, step) * d;
    let made = made_len(class, n);
    let build = build_len(class, c)?;
    let connected: usize = connected_lens(class, n).iter().sum();
    let mut back = 1 + connected + Metric::back_scratch(class, n, d)?;
    for (_, cube) in label_dims(class, n, d) {
        back = back
            .max(einsum_scratch(DRESSING[0], &[&cube, &cube], &two)?)
            .max(einsum_scratch(DRESSING[1], &[&cube, &two], &cube)?);
    }
    let stages = (2 * rows + 4 * d2)
        .max(rows + walk_len(class, c, step, d)?)
        .max(back)
        .max(rows_scratch(class, c)?)
        .max(build - made);
    let after = held_len(class, c) + stages;
    Ok(Plan {
        step,
        device: 2 * d2 + front_len(class, c) + made + build.max(after),
        pinned: d2.max(rows).max(n * n),
    })
}

/// A batch of `step`'s one-body rows and their bar, and its slabs, their
/// bars and contractions, over `d` modes.
fn walk_len(class: Class, c: &Counts, step: usize, d: usize) -> Result<usize> {
    let (n, y) = (c.act, y_dims(class, c, step, d));
    let row = rows_block(class, c, 0, step).dims().to_vec();
    let (mut held, mut most) = (0, 0);
    if let Some(spec) = one_body(class) {
        held = 2 * row.iter().product::<usize>();
        most = contraction_scratch(spec, &row, &t1_dims(class, n, d), &y)?;
    }
    for &(block, spec, ..) in walked(class).iter().filter(|w| w.2 == 0) {
        let dims = slab_dims(block, c, step);
        let mut work = contraction_scratch(spec, &dims, &t_dims(class, n, d), &y)?;
        if class == Class::Sr {
            work = work.max(einsum_scratch(SR_DIAGONAL, &[&[n, n], &row], &dims)?);
        }
        let slabs = 2 * dims.iter().product::<usize>();
        most = most.max(slabs + work.max(block.scratch(c, step)));
    }
    Ok(held + most)
}

/// The tenants every stage after the block's build shares: U, T̄, Ā, S̄, W
/// and W_Δ (`d²` each), S₁, S̄₁, t1 and t̄1 (`d n1` each) and h1's bar.
fn held_len(class: Class, c: &Counts) -> usize {
    let d = sizes(class, c).0;
    6 * d * d + 4 * d * n1(class, c.act) + rows_len(class, c)
}

/// d̄1′'s, d̄2′'s and d̄3′'s doubles, each where A reads it.
fn connected_lens(class: Class, n: usize) -> [usize; 3] {
    [
        n * n,
        usize::from(reads_dm3(class)) * n.pow(4),
        usize::from(reads_dm4f(class)) * n.pow(6),
    ]
}

/// PC's tuples over `nb` of `class`'s batch axis, Sijrs's a slab's
/// elements.
fn tuples_of(class: Class, c: &Counts, nb: usize) -> usize {
    if class == Class::Sijrs {
        nb * c.virt * c.core * c.virt
    } else {
        tuples(class, c, nb)
    }
}

/// Returns the `(device, pinned)` doubles of scratch [`class_adjoint`]
/// takes for `class` over `counts` at `batch`, [`Batch::Budget`]'s least a
/// batch of one.
///
/// ```
/// use fb_mrpt::caspt2::classes_adjoint::class_adjoint_scratch;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = class_adjoint_scratch(Class::Srs, &counts, Batch::Width(0)).unwrap();
/// let (one, _) = class_adjoint_scratch(Class::Srs, &counts, Batch::Budget).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn class_adjoint_scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width).map(|p| (p.device, p.pinned))
}

/// Adds the bars of the form `of` (the module's "The form") onto `bars`
/// and, the slabs', onto `lambda`, at the state `inputs` its bases were
/// solved at.
///
/// The slabs are walked the widest batch `scratch` and `host` hold
/// ([`class_adjoint_scratch`]'s, at least a batch of one's). `lambda` is
/// the whole Λ, its frozen orbitals [`Space::frozen`](super::Space::frozen),
/// or the block bars. A class of no coordinate adds nothing. It waits on an
/// upload a batch and a read of E0^act's bar.
///
/// # Errors
/// `InvalidConfig` for Sr or Si over inputs with no dm4f;
/// `Unsupported` for inputs whose core-refilling functions are struck, or
/// an extent past the BLAS's 32-bit index; `InvalidConfig` for `scratch`
/// or `host` under a batch of one's, or a contraction past that dispatch;
/// an intermediate's, a slab's, a contraction's, a copy's or a gemm's
/// failure, the bars then unspecified.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    of.basis.paired.as_ref().map(|p| p.class)
        == pairs_up(of.basis.class).then_some(of.basis.class),
    "a paired class's ± bases are its own"
)]
#[debug_requires(
    eq!(of.linear.len(), of.basis.len)
        && of.fock.iter().chain(of.metric).all(
            |p| p.left.len() == of.basis.len && p.right.len() == of.basis.len
        ),
    "each set is the class's coordinates"
)]
#[debug_requires(
    of.outside.is_none_or(
        |r| of.basis.span.as_ref().is_some_and(|s| s.residuals() == r.len())
    ),
    "the outside residuals are over a span's dropped modes"
)]
#[debug_requires(
    eq!(bars.dm1.len(), inputs.space.counts.act.pow(2))
        && eq!(bars.dm2.len(), inputs.space.counts.act.pow(4))
        && eq!(bars.dm3.len(), inputs.space.counts.act.pow(6))
        && eq!(bars.dm2f.len(), inputs.space.counts.act.pow(2))
        && eq!(bars.dm3f.len(), inputs.space.counts.act.pow(4))
        && eq!(bars.dm4f.len(), inputs.space.counts.act.pow(6))
        && eq!(bars.inactive.len(), inputs.inactive.len())
        && eq!(bars.f_act.len(), inputs.space.counts.act.pow(2))
        && eq!(bars.e_core.len(), inputs.space.counts.core)
        && eq!(bars.e_virt.len(), inputs.space.counts.virt),
    "each bar is its field's length"
)]
#[track_caller]
pub fn class_adjoint<H>(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    of: &Form<'_>,
    bars: &mut Bars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let class = of.basis.class;
    let c = inputs.space.counts;
    if of.basis.len == 0 {
        return Ok(());
    }
    none_struck(class, inputs)?;
    let plan = fit(class, &c, ends(scratch, host), plan)?;
    let pairs = Pairs::new(inputs, of);
    pairs.onto_energies(bars);
    let reverse = Reverse {
        gpu,
        inputs,
        class,
        step: plan.step,
        rows: linear_rows(of.basis, &c, of.linear),
    };
    if class == Class::Sijrs {
        return reverse.sijrs(lambda, host, scratch);
    }

    let (n, d) = (c.act, sizes(class, &c).0);
    let m = of.basis.u.len() / d;
    let (mut s, mut rest) = split_at_mut(scratch, d * d);
    let (mut a, mut rest) = split_at_mut(&mut rest, d * d);
    class_block(gpu, class, inputs, host, &mut s, &mut a, &mut rest)?;
    // The block's front and its made intermediates stand where it left
    // them; the one-body rows go in beside.
    let (mut front, mut rest) = split_at_mut(&mut rest, front_len(class, &c));
    let (made, mut rest) = split_at_mut(&mut rest, made_len(class, n));
    fill_rows(gpu, class, inputs, &mut front, &mut rest)?;
    let (energy_inputs, connected) = read_front(class, inputs, &front);
    let one = n1(class, n);
    let (mut u, mut rest) = split_at_mut(&mut rest, d * m);
    let (mut t_bar, mut rest) = split_at_mut(&mut rest, d * m);
    let (mut a_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut s_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut w_a, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut w_s, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut s1, mut rest) = split_at_mut(&mut rest, d * one);
    let (mut s1_bar, mut rest) = split_at_mut(&mut rest, d * one);
    let (t1, mut rest) = split_at_mut(&mut rest, m * one);
    let (mut t1_bar, mut rest) = split_at_mut(&mut rest, m * one);
    let (rows_bar, mut rest) = split_at_mut(&mut rest, rows_len(class, &c));
    if one > 0 {
        let to = [&mut s, &mut s1];
        regroup(gpu, class, &c, &energy_inputs, &made, to, &mut rest)?;
    }
    let mut no_flag = None::<PinnedBuf<i32>>;
    let mut walk = Walk {
        gpu,
        counts: &c,
        inputs: &energy_inputs,
        host,
        host_info: &mut no_flag,
    };
    // S̄ of V, then the quadratic form's on S and on A, symmetrized.
    let s = part(&s, 0, d * d);
    let mut at = Linear {
        basis: &of.basis.u,
        s,
        s1: part(&s1, 0, d * one),
        h1: part(
            &front,
            front.len() - rows_len(class, &c),
            rows_len(class, &c),
        ),
        u: part_mut(&mut u, 0, d * m),
        t: part_mut(&mut a_bar, 0, d * m),
        t_bar: part_mut(&mut t_bar, 0, d * m),
        s_bar: part_mut(&mut s_bar, 0, d * d),
        t1,
        t1_bar: part_mut(&mut t1_bar, 0, m * one),
        s1_bar: part_mut(&mut s1_bar, 0, d * one),
        rows_bar,
        transition: None,
    };
    reverse.linear(&mut walk, &mut at, &mut bars.inactive, lambda, &mut rest)?;
    gpu.stream().copy_device(&mut w_s, &s_bar)?;
    gpu.stream().zero(&mut w_a)?;
    pairs.quadratic(
        &mut walk,
        tuples(class, &c, plan.step) * d,
        [&mut w_a, &mut w_s],
        &mut rest,
    )?;
    fb_recipes::symmetrize(gpu, d, (0.5, Parity::Symmetric), &w_a, &mut a_bar)?;
    let [a_bar, a, u, s1, t_bar, t1_bar] =
        [&a_bar, &a, &u, &s1, &t_bar, &t1_bar].map(|x| part(x, 0, x.len()));
    let b = [s, s1, t_bar, t1_bar];
    turned(&mut walk, of, [u, a, a_bar], b, &mut w_s, &mut rest)?;
    fb_recipes::symmetrize(gpu, d, (0.5, Parity::Symmetric), &w_s, &mut s_bar)?;
    let back = Back {
        gpu,
        class,
        inputs: &energy_inputs,
        metric: Metric::held(gpu, class, energy_inputs, part(&made, 0, made.len())),
        e0_act: inputs.e0 - 2.0 * inputs.canonical.e_core.iter().sum::<f64>(),
    };
    back.dressing([s, a_bar, connected.f_act], &mut s_bar, bars, &mut rest)?;
    let s1_bar = part(&s1_bar, 0, s1_bar.len());
    back.metric(part(&s_bar, 0, d * d), Some(s1_bar), bars, &mut rest)?;
    back.connected(&mut walk, a_bar, bars, &mut rest)
}

/// The doubles of a scratch and of a host end, 0 one that is not home.
fn ends(scratch: &impl DeviceSlice<f64>, host: &Option<impl HostSliceMut<f64>>) -> [usize; 2] {
    [scratch.len(), host.as_ref().map_or(0, HostSlice::len)]
}

/// The widest batch whose plan by `plan` `ends` hold, the doubles of scratch
/// and of the host end.
///
/// # Errors
/// `InvalidConfig` naming the class when a batch of one does not fit.
fn fit(
    class: Class,
    c: &Counts,
    ends: [usize; 2],
    plan: fn(Class, &Counts, usize) -> Result<Plan>,
) -> Result<Plan> {
    let [device, pinned] = ends;
    let widths: Vec<usize> = (1..=sizes(class, c).1.max(1)).collect();
    let bytes = |x: usize| x.saturating_mul(size_of::<f64>());
    let room = (bytes(device) as u64, bytes(pinned) as u64);
    let width = widest(&widths, room, |w| {
        plan(class, c, w).map_or((usize::MAX, usize::MAX), |p| {
            (bytes(p.device), bytes(p.pinned))
        })
    });
    let plan = plan(class, c, width.unwrap_or(1))?;
    if device < plan.device || pinned < plan.pinned {
        return Err(Error::config(format!(
            "caspt2 {class:?} reverse: its scratch is {device} doubles and its host end {pinned}, \
             under the {} and {} it takes",
            plan.device, plan.pinned
        )));
    }
    Ok(plan)
}
