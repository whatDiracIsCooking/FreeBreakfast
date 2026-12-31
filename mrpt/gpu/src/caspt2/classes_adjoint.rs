//! Runs a class's metric, Fock block and right-hand side backwards, bilinear
//! in the amplitudes.
//!
//! It is the adjoint of [`super::classes`]' S, A and b for the five paired
//! classes, Sijrs, Sijr, Srsi, Srs and Sij ([`class_adjoint`] over
//! [`class_adjoint_scratch`]'s doubles), on the structure of the NEVPT2
//! gradient's class walks (`docs/nevpt2_gradient.md`, "The module and its
//! edges").
//!
//! # The form
//!
//! At a class's ± bases held fixed, over the ± tuples t of each block, k its
//! kept modes, and Δ_t the tuple's virtual less its core orbital energies,
//!
//! ```text
//! Q = Σ_(L,T) L·Ĥ T + Σ_(P,R) P·Ŝ R + M_b·V        V = U_±ᵀ b_±
//! Ĥ = U_±ᵀ (A_± + Δ_t S_±) U_±        Ŝ = U_±ᵀ S_± U_±
//! ```
//!
//! ([`Form`]): any number of pairs on Ĥ and on Ŝ, and a set M_b of its
//! own, the energy weighing b apart from Ĥ. At a solution y of `Ĥ y = −V`
//! the class's Hylleraas value is Q at the one Ĥ pair (y, y) and
//! `M_b = 2 y`. Ĥ is diagonal, λ_k + Δ_t, and Ŝ is 1 only at the
//! point itself: the bars keep the elements between two modes.
//!
//! - **S_± and A_±** ([`super::classes`], "The ± coordinates") enter
//!   through the class's S and A alone, each symmetrized as the solve's:
//!   `U_±ᵀ X_± U_± = c_± U_±ᵀ X U_±`, `c_± = (1, 3)` for Sijr and Srsi,
//!   and `(2, 2)` for Srs and Sij, whose U_± has the swap P's own sign.
//! - **V** is the solve's: PC's walk's rows `y_t = (S U)ᵀ x_t` over the
//!   slab x, taken to their exchange partners' covariant (`2 y_t − y_t′`
//!   for Sijr and Srsi, `y_t′` for Srs and Sij, `4 x_t − 2 x_t′` for
//!   Sijrs) and to ± by [`Paired::to_pm`], whose `K_± = Uᵀ S U_±` is held
//!   with the bases: `K_±ᵀ Uᵀ = U_±ᵀ`.
//! - **Sijrs** has no U: `Ĥ = Δ_t`, `Ŝ = 1`, its bars Δ's and the slab's.
//!
//! # The bars
//!
//! With `W[X] = Σ_± c_± U_± X_± U_±ᵀ`, z the transpose of V's map on M_b
//! (PC's rows' bar, a row a tuple) and `[·]` the symmetric part,
//!
//! ```text
//! Ā = [W[Σ_t T_t L_tᵀ]]      x̄_t = S U z_t      Δ̄_t = L_t · T_t
//! S̄ = [W[Σ_t (Δ_t T_t L_tᵀ + R_t P_tᵀ)] + Σ_t (x_t z_tᵀ) Uᵀ] + the dressing's
//! ```
//!
//! summed over the pairs. Δ̄_t reads `Ŝ = 1`, so the inputs are the ones
//! the bases were solved at. x̄ goes onto Λ, Δ̄ onto the orbital energies,
//! `+` a virtual's and `−` a core's, Ā and S̄ onto what the blocks read.
//! What stays the caller's is [`Bars`]'.

mod dressing;
mod pairs;
mod walk;

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{PinnedBuf, widest};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, PartMut, part, split_at_mut,
};
use fb_recipes::Parity;

use self::dressing::Back;
use self::pairs::Pairs;
use self::walk::Reverse;
#[cfg(doc)]
use super::classes::Paired;
use super::classes::{
    block_scratch, class_block, empty, front_len, labels, made_len, metric, pairs_up, read_front,
    reads_dm3, struck,
};
use super::{Inputs, Solved};
use crate::class::{Batch, Class, sizes, slab_dims, t_dims, tuples, walked, y_dims};
use crate::integrals::{Counts, LambdaTarget};
use crate::intermediates::einsum_scratch;
use crate::nevpt2::pc::Walk;
use crate::nevpt2::pc_adjoint::{back_scratch, contraction_scratch};
use crate::nevpt2::sc_adjoint::rows_adjoint_scratch;

/// The bilinear form Q one class is differentiated at (the module's "The
/// form").
///
/// Each amplitude set is the class's coordinates laid as
/// [`Solution::amplitudes`](super::Solution::amplitudes)' share of it: the
/// + block's pairs, `m_+` a pair, then the − block's.
#[derive(Clone, Copy, Debug)]
pub struct Form<'a> {
    /// The class and its bases, held fixed.
    pub basis: &'a Solved,
    /// The pairs (L, T) on Ĥ.
    pub fock: &'a [AmplitudePair<'a>],
    /// The pairs (P, R) on Ŝ.
    pub metric: &'a [AmplitudePair<'a>],
    /// M_b, V's.
    pub linear: &'a [f64],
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
/// dm2f = dm2 · f, dm3f = dm3 · f and `E0^act = Σ_tu f_tu γ_tu` are inputs
/// of their own here, their bars summed over the classes before the caller
/// takes them onto dm2, dm3, γ and f_tu. A's E0^act stands beside the
/// connected RDMs alone (`dm2f − E0^act dm1`): a metric's constant terms
/// carry none, their ⟨F⟩ and their E0^act cancelled in the forward. The
/// bases are held: where a cut drops a mode, the kept span's rotation is in
/// no bar.
pub struct Bars<'a> {
    /// On dm1, `n_act²`.
    pub dm1: PartMut<'a, f64>,
    /// On dm2, `n_act⁴`.
    pub dm2: PartMut<'a, f64>,
    /// On dm3, `n_act⁶`: what a metric reads of it, which no paired class's
    /// does; dm3f's bar goes onto it by the caller.
    pub dm3: PartMut<'a, f64>,
    /// On dm2f = ⟨E_pq F⟩, `n_act²`.
    pub dm2f: PartMut<'a, f64>,
    /// On dm3f = ⟨E_pq E_rs F⟩, `n_act⁴`.
    pub dm3f: PartMut<'a, f64>,
    /// On f_tu through the label dressing, `n_act²`, raw.
    pub f_act: PartMut<'a, f64>,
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
/// the whole extent: the device doubles S and A and their front, U, T, T̄,
/// the three `d²` bars, the intermediates' bars, d̄1′ and d̄2′ and a scalar,
/// then the most of the block's build, the quadratic form's, the walk's
/// and the metric's reverse; pinned, a batch's rows, a `d²` or δ.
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
    let d2 = d * d;
    let rows = tuples(class, c, step) * d;
    let (block, spec, ..) = walked(class)[0];
    let dims = slab_dims(block, c, step);
    let slabs = 2 * dims.iter().product::<usize>();
    let contraction = contraction_scratch(
        spec,
        &dims,
        &t_dims(class, n, d),
        &y_dims(class, c, step, d),
    )?;
    let walk = rows + slabs + contraction.max(block.scratch(c, step));
    let mut back = back_scratch(class, n)?;
    for &which in metric(class) {
        back = back.max(rows_adjoint_scratch(which, n)?);
    }
    for (_, cube) in label_dims(class, n, d) {
        let two = [n, n];
        back = back
            .max(einsum_scratch(DRESSING[0], &[&cube, &cube], &two)?)
            .max(einsum_scratch(DRESSING[1], &[&cube, &two], &cube)?);
    }
    let held = front_len(class, c) + made_len(class, n);
    let block = block_scratch(class, c)? - held;
    let after = bars_len(class, n, d) + (2 * rows + 4 * d2).max(walk).max(d2 + back);
    Ok(Plan {
        step,
        device: 2 * d2 + held + block.max(after),
        pinned: d2.max(rows).max(n * n),
    })
}

/// The tenants every stage after the block's build shares: U, T, T̄, W,
/// W_Δ and S̄'s `d²`, the intermediates' bars, d̄1′, d̄2′ and the scalar.
fn bars_len(class: Class, n: usize, d: usize) -> usize {
    6 * d * d + made_len(class, n) + n * n + d2_len(class, n) + 1
}

/// d̄2′'s doubles, where A reads dm3.
fn d2_len(class: Class, n: usize) -> usize {
    usize::from(reads_dm3(class)) * n.pow(4)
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
#[debug_requires(pairs_up(class), "the class pairs: Sijrs, Sijr, Srsi, Srs or Sij")]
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
/// `Unsupported` for inputs whose core-refilling functions are struck, or
/// an extent past the BLAS's 32-bit index; `InvalidConfig` for `scratch`
/// or `host` under a batch of one's, or a contraction past that dispatch; an intermediate's, a
/// slab's, a contraction's, a copy's or a gemm's failure, the bars then
/// unspecified.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    of.basis.paired.as_ref().is_some_and(|p| pairs_up(p.class) && p.class == of.basis.class),
    "the class pairs and its ± bases are its own"
)]
#[debug_requires(
    eq!(of.linear.len(), of.basis.len)
        && of.fock.iter().chain(of.metric).all(
            |p| p.left.len() == of.basis.len && p.right.len() == of.basis.len
        ),
    "each set is the class's coordinates"
)]
#[debug_requires(
    eq!(bars.dm1.len(), inputs.space.counts.act.pow(2))
        && eq!(bars.dm2.len(), inputs.space.counts.act.pow(4))
        && eq!(bars.dm3.len(), inputs.space.counts.act.pow(6))
        && eq!(bars.dm2f.len(), inputs.space.counts.act.pow(2))
        && eq!(bars.dm3f.len(), inputs.space.counts.act.pow(4))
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
    let Some(paired) = &of.basis.paired else {
        return Err(Error::config(format!(
            "caspt2 {class:?} reverse: its basis holds no ± blocks"
        )));
    };
    if of.basis.len == 0 {
        return Ok(());
    }
    if struck(class, inputs).is_some() {
        return Err(Error::unsupported(format!(
            "caspt2 {class:?} reverse: a core-excited reference's struck functions have none"
        )));
    }
    let plan = fit(class, &c, scratch.len(), host.as_ref().map_or(0, H::len))?;
    let pairs = Pairs::new(inputs, of, paired);
    pairs.onto_energies(bars);
    let reverse = Reverse {
        gpu,
        inputs,
        class,
        step: plan.step,
        rows: pairs.linear_rows(&c),
    };
    if class == Class::Sijrs {
        return reverse.sijrs(lambda, host, scratch);
    }

    let (n, d) = (c.act, sizes(class, &c).0);
    let (mut s, mut rest) = split_at_mut(scratch, d * d);
    let (mut a, mut rest) = split_at_mut(&mut rest, d * d);
    class_block(gpu, class, inputs, host, &mut s, &mut a, &mut rest)?;
    // The block's front and its made intermediates stand where it left them.
    let (front, mut rest) = split_at_mut(&mut rest, front_len(class, &c));
    let (made, mut rest) = split_at_mut(&mut rest, made_len(class, n));
    let (energy_inputs, connected) = read_front(class, inputs, &front);
    let mut no_flag = None::<PinnedBuf<i32>>;
    let mut walk = Walk {
        gpu,
        counts: &c,
        inputs: &energy_inputs,
        host,
        host_info: &mut no_flag,
    };
    let (mut u, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut a_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut s_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut w, mut rest) = split_at_mut(&mut rest, 2 * d * d);
    // S̄ of b, then the quadratic form's on S and on A, symmetrized.
    let s = part(&s, 0, d * d);
    reverse.linear(
        &mut walk,
        of.basis,
        s,
        [&mut u, &mut a, &mut t_bar, &mut s_bar],
        lambda,
        &mut rest,
    )?;
    let (mut w_a, mut w_s) = split_at_mut(&mut w, d * d);
    gpu.stream().copy_device(&mut w_s, &s_bar)?;
    gpu.stream().zero(&mut w_a)?;
    pairs.quadratic(
        &mut walk,
        tuples(class, &c, plan.step) * d,
        [&mut w_a, &mut w_s],
        &mut rest,
    )?;
    let half = (0.5, Parity::Symmetric);
    fb_recipes::symmetrize(gpu, d, half, &w_a, &mut a_bar)?;
    fb_recipes::symmetrize(gpu, d, half, &w_s, &mut s_bar)?;
    let a_bar = part(&a_bar, 0, d * d);
    let back = Back {
        gpu,
        class,
        inputs: &energy_inputs,
        made: part(&made, 0, made.len()),
        e0_act: inputs.e0 - 2.0 * inputs.canonical.e_core.iter().sum::<f64>(),
    };
    back.dressing([s, a_bar, connected.f_act], &mut s_bar, bars, &mut rest)?;
    back.metric(part(&s_bar, 0, d * d), bars, &mut rest)?;
    back.connected(&mut walk, a_bar, bars, &mut rest)
}

/// The widest batch whose [`plan`] `device` doubles of scratch and `pinned`
/// of the host end hold.
///
/// # Errors
/// `InvalidConfig` naming the class when a batch of one does not fit.
fn fit(class: Class, c: &Counts, device: usize, pinned: usize) -> Result<Plan> {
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
