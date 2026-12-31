//! Runs the couplings through f_ta backwards, bilinear in two amplitude
//! sets.
//!
//! It is the adjoint of [`super::sigma_ta`]'s [`sigma_ta`] onto the Fock and
//! the RDMs ([`sigma_ta_adjoint`] over [`sigma_ta_adjoint_scratch`]'s doubles),
//! over its dm3 pairs, Si–Sir and Sr–Srs; every other pair is refused.
//!
//! # The form
//!
//! For a pair (P, Q), P the lower class and Q the upper, and each class's
//! two amplitude sets L and T, the scalar differentiated is
//!
//! ```text
//! Q(L, T) = L_P · σ_P(T_Q) + L_Q · σ_Q(T_P)
//! ```
//!
//! σ the forward's, both ways, its sign and factors the forward's and no ½
//! or 2 of this module's. The bases U and the amplitudes are held fixed.
//! Q(L, T) = Q(T, L), so a state's `w E2(y) + λ · (M y + b)` passes
//! `L = w y + λ` and `T = y`, in either place, and at `L = T` it is
//! `2 T_P · σ_P(T_Q)`, one array passed as both.
//!
//! **Amplitudes** are the forward's: PC's per-tuple coordinates, every
//! ordered tuple its own, `m` modes last. A paired class's ± coordinates z
//! go through T first, `L = T z_L`
//! ([`Paired::to_tuples`](super::classes::Paired::to_tuples)), as they do
//! for the forward: `z_L · Tᵀ σ(T z_T) = (T z_L) · σ(T z_T)`, T held as U
//! is, and nothing comes back through Tᵀ.
//!
//! # The reverse
//!
//! With the forward's raw amplitudes `z = U_P y_P` and `x = U_Q y_Q`, its
//! label swaps M(f), S the lower class's metric and Sr–Srs's δ factors
//! `g(x)` and `h(z)`, Q is, over (y_P, y_Q) = (L_P, T_Q) and (T_P, L_Q),
//!
//! ```text
//! Q      = Σ ⟨z, S M(f) x⟩ − ⟨Γ, z ⊗ g(x)⟩          ⟨Γ, z ⊗ g(x)⟩ = ⟨h(z), g(x)⟩
//! F̄[y, r] += Σ (S z)[…y…] x[…r…]                    each swap's, less h(z)'s with x
//! S̄[a, b] += Σ_t (z_L[t, a] (M x_T)[t, b] + (M x_L)[t, a] z_T[t, b])
//! Γ̄[r, p, q, t] −= Σ_b z[b, p, q, r] g[b, t]
//! ```
//!
//! and S̄ goes back through the metric's regrouping and intermediates onto
//! dm3 (Sr's) or dm2 and dm3 (Si's), Γ̄ being dm2's; neither reads dm1.
//! S is built here from the state's RDMs, as [`super::classes::class_block`] builds it.
//!
//! **The bars** ([`Bars`]) are raw partial derivatives at the index order
//! the forward reads, with no permutational symmetry imposed on the RDMs'.
//! F̄ reads S symmetric, as a state's is. The Fock's is the
//! **rectangular** `F̄[w, a] = ∂Q/∂f_wa`, whole, at the entries of f that
//! [`FockBlock::ActiveVirtual`](super::FockBlock::ActiveVirtual) names,
//! nothing at `(a, w)`: the symmetric bar, which pairs with a symmetric df
//! over every ordered pair, is `f̄_wa = f̄_aw = ½ F̄[w, a]`, so the caller
//! takes `½ (F̄ + F̄ᵀ)` once over every contribution to the array.
//!
//! **Where a class's cut drops a mode** its U turns with S, and neither
//! bar holds that rotation: U is held.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, most_bytes};

use super::classes::Metric;
#[cfg(doc)]
use super::sigma_ta::sigma_ta;
use super::sigma_ta::{
    DELTA_G, DELTA_GAMMA, DELTA_H, Laid, Raw, TaPair, delta_len, shapes, sigma_ta_scratch,
};
use super::{Inputs, Space};
use crate::class::Class;
use crate::nevpt2::pc_adjoint::swapped;
use crate::nevpt2::sc_adjoint::whole_mut;

/// The pairs this module takes: the dm3 pairs.
const TAKEN: [TaPair; 2] = [TaPair::SiSir, TaPair::SrSrs];

/// The contraction onto S̄ of the raw amplitudes its two labels index.
const ONTO_METRIC: &str = "ta,tb->ab";

/// One class of a coupled pair, as a coupling's reverse reads it.
///
/// Its amplitudes are per tuple, `n_tuples × kept` row-major in
/// [`super::sigma_ta`]'s order.
#[derive(Clone, Copy)]
pub struct Side<'a> {
    /// The class.
    pub class: Class,
    /// Its U, `d × kept` column-major, held fixed.
    pub u: Part<'a, f64>,
    /// U's columns, the modes a tuple.
    pub kept: usize,
    /// L.
    pub left: Part<'a, f64>,
    /// T.
    pub right: Part<'a, f64>,
}

/// The bars a coupling's reverse **adds onto**, each its input's layout
/// and length (the module's "The bars"); the caller zeroes them.
pub struct Bars<'a> {
    /// On f, `n_mo²`: the rectangular F̄ at the coupling's own block of it.
    pub fock: PartMut<'a, f64>,
    /// On dm1, `n_act²`: no dm3 pair's metric reads it.
    pub dm1: PartMut<'a, f64>,
    /// On dm2, `n_act⁴`.
    pub dm2: PartMut<'a, f64>,
    /// On dm3, `n_act⁶`.
    pub dm3: PartMut<'a, f64>,
}

/// The pair of `first` and `second`, and whether `first` is its upper
/// class.
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair this module does not
/// take.
fn taken(first: Class, second: Class) -> Result<(TaPair, bool)> {
    let is = |a, b| TAKEN.into_iter().find(|p| p.classes() == (a, b));
    is(first, second)
        .map(|p| (p, false))
        .or_else(|| is(second, first).map(|p| (p, true)))
        .ok_or_else(|| {
            Error::config(format!(
                "caspt2 sigma_ta_adjoint: {first:?} and {second:?} are not a dm3 pair, the only \
                 ones whose coupling runs backwards"
            ))
        })
}

/// The scratch's parts, in order: δ, the metric's intermediates, S and S̄
/// (`d²` each), then `rest`, the most of the metric's build and way back
/// and of the amplitudes' share, the raw amplitudes, the δ factor and the
/// contractions.
struct Lens {
    made: usize,
    metric: usize,
    rest: usize,
}

/// `pair`'s [`Lens`] over `space`, every mode kept.
fn lens(pair: TaPair, space: &Space) -> Result<Lens> {
    let c = &space.counts;
    let [(t_lo, d_lo), (t_up, d_up)] = shapes(pair, c);
    let (made, build) = Metric::scratch(pair.classes().0, c)?;
    let laid = Laid::of(pair, space);
    let upper = laid.steps()[0].upper;
    let mut most = most_bytes([(ONTO_METRIC, &laid.zb, &laid.zb, &laid.s)])?;
    for swap in laid.steps() {
        let back = swapped(swap.down, 0)?;
        most = most.max(most_bytes([(&*back, &swap.lower, &swap.upper, &laid.f)])?);
    }
    if pair == TaPair::SrSrs {
        let gamma = swapped(DELTA_GAMMA, 0)?;
        most = most.max(most_bytes([(&*gamma, &laid.raw, &laid.gb, &laid.gamma)])?);
        for spec in DELTA_G {
            let back = swapped(spec, 0)?;
            most = most.max(most_bytes([(&*back, &laid.gb, &upper, &laid.f)])?);
        }
    }
    let raw = t_up * d_up + 2 * t_lo * d_lo + delta_len(pair, c);
    // The forward's own holds the same tenants and its contractions'.
    let amplitudes =
        (raw + most.div_ceil(size_of::<f64>())).max(sigma_ta_scratch(pair, space, (d_lo, d_up))?);
    Ok(Lens {
        made,
        metric: d_lo * d_lo,
        rest: build.max(amplitudes),
    })
}

/// Returns the doubles of scratch [`sigma_ta_adjoint`] takes for the pair of
/// `first` and `second`, either first, over `space`, at every mode kept.
///
/// They are δ, the lower class's metric S with its intermediates and its
/// bar, and the larger of S's build or way back and the amplitudes' share:
/// both classes' raw amplitudes, the lower's twice, Sr–Srs's δ factor and
/// the most a contraction takes.
///
/// ```
/// use fb_mrpt::caspt2::Space;
/// use fb_mrpt::caspt2::sigma_ta_adjoint::sigma_ta_adjoint_scratch;
/// use fb_mrpt::class::Class;
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 3, virt: 4 }, frozen: 0 };
/// for pair in [(Class::Si, Class::Sir), (Class::Srs, Class::Sr)] {
///     // S and its bar are n_act⁶ each.
///     assert!(sigma_ta_adjoint_scratch(pair.0, pair.1, &space).unwrap() > 2 * 3_usize.pow(6));
/// }
/// assert!(sigma_ta_adjoint_scratch(Class::Sij, Class::Sijr, &space).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair this module does not
/// take, or for a contraction past the BLAS's 32-bit dispatch.
pub fn sigma_ta_adjoint_scratch(first: Class, second: Class, space: &Space) -> Result<usize> {
    let (pair, _) = taken(first, second)?;
    let lens = lens(pair, space)?;
    Ok(space.counts.act.pow(2) + lens.made + 2 * lens.metric + lens.rest)
}

/// Adds the bars of `L_P · σ_P(T_Q) + L_Q · σ_Q(T_P)` onto `bars` for the
/// state `inputs` (the module's equations).
///
/// `sides` are the pair's two classes, either first. δ goes up through
/// `host`, at least `n_act²` doubles; `scratch` holds
/// [`sigma_ta_adjoint_scratch`]'s doubles.
///
/// ```no_run
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_mrpt::caspt2::Inputs;
/// # use fb_mrpt::caspt2::sigma_ta_adjoint::{Bars, Side, sigma_ta_adjoint};
/// # use fb_mrpt::class::Class;
/// # fn go(gpu: &GpuResources, inputs: &Inputs<'_>, u: [Part<'_, f64>; 2], kept: [usize; 2],
/// #       lambda: [Part<'_, f64>; 2], y: [Part<'_, f64>; 2], bars: &mut Bars<'_>,
/// #       host: &mut Option<PinnedBuf<f64>>, mut work: PartMut<'_, f64>) {
/// // λ · C y over Si and Sir, both ways: λ the one set, y the other.
/// let side = |k: usize, class| Side { class, u: u[k], kept: kept[k], left: lambda[k], right: y[k] };
/// let sides = [&side(0, Class::Si), &side(1, Class::Sir)];
/// sigma_ta_adjoint(gpu, inputs, sides, bars, host, &mut work).unwrap();
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair this module does not
/// take, or for `scratch` under [`sigma_ta_adjoint_scratch`]'s; `Unsupported`
/// for inputs whose core-refilling functions are struck; a copy's, an
/// einsum's or a contraction's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    sides.iter().all(|s| {
        let c = &inputs.space.counts;
        TAKEN.iter().all(|&pair| {
            let (lo, up) = pair.classes();
            let [(t_lo, d_lo), (t_up, d_up)] = shapes(pair, c);
            [(lo, t_lo, d_lo), (up, t_up, d_up)].iter().all(|&(class, t, d)| {
                class != s.class
                    || (s.kept <= d
                        && s.u.len() >= d * s.kept
                        && s.left.len() == t * s.kept
                        && s.right.len() == t * s.kept)
            })
        })
    }),
    "each class keeps at most its basis d, U is d × kept, L and T its tuples times its modes"
)]
#[debug_requires(
    eq!(bars.fock.len(), inputs.space.n_mo().pow(2))
        && eq!(bars.dm1.len(), inputs.space.counts.act.pow(2))
        && eq!(bars.dm2.len(), inputs.space.counts.act.pow(4))
        && eq!(bars.dm3.len(), inputs.space.counts.act.pow(6)),
    "each bar is its input's length"
)]
#[track_caller]
pub fn sigma_ta_adjoint<H>(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    sides: [&Side<'_>; 2],
    bars: &mut Bars<'_>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let [first, second] = sides;
    let (pair, upper_first) = taken(first.class, second.class)?;
    let (lower, upper) = if upper_first {
        (second, first)
    } else {
        (first, second)
    };
    let c = inputs.space.counts;
    let need = sigma_ta_adjoint_scratch(lower.class, upper.class, &inputs.space)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "caspt2 sigma_ta_adjoint {pair:?}: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let [(t_lo, d_lo), (t_up, d_up)] = shapes(pair, &c);
    if t_lo * d_lo * t_up * d_up * lower.kept * upper.kept == 0 {
        return Ok(());
    }
    let lens = lens(pair, &inputs.space)?;
    let (mut delta, mut rest) = split_at_mut(scratch, c.act.pow(2));
    let (mut made, mut rest) = split_at_mut(&mut rest, lens.made);
    let (mut s, mut rest) = split_at_mut(&mut rest, lens.metric);
    let (mut s_bar, mut rest) = split_at_mut(&mut rest, lens.metric);
    let metric = Metric::build(
        gpu,
        lower.class,
        inputs,
        host,
        [&mut delta, &mut made],
        &mut s,
        &mut rest,
    )?;
    gpu.stream().zero(&mut s_bar)?;
    let of = Reverse {
        gpu,
        inputs,
        pair,
        laid: Laid::of(pair, &inputs.space),
        lower,
        upper,
        s: part(&s, 0, lens.metric),
    };
    {
        let (x, mut rest) = split_at_mut(&mut rest, t_up * d_up);
        let (z, mut rest) = split_at_mut(&mut rest, t_lo * d_lo);
        let (w, mut rest) = split_at_mut(&mut rest, t_lo * d_lo);
        let (v, mut rest) = split_at_mut(&mut rest, 0);
        let (g, work) = split_at_mut(&mut rest, delta_len(pair, &c));
        let mut held = Raw {
            x,
            z,
            w,
            v,
            g,
            work,
        };
        for way in [Way::OntoLower, Way::OntoUpper] {
            of.add(way, &mut held, bars, &mut s_bar)?;
        }
    }
    let onto = [&mut bars.dm1, &mut bars.dm2, &mut bars.dm3].map(whole_mut);
    metric.onto_rdms(part(&s_bar, 0, lens.metric), onto, &mut rest)
}

/// Which term of the form: `L_P · σ_P(T_Q)` or `L_Q · σ_Q(T_P)`.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    OntoLower,
    OntoUpper,
}

/// One coupling's reverse: the state, the pair's blocks and sides, and the
/// lower class's S.
struct Reverse<'a, 'i> {
    gpu: &'a GpuResources,
    inputs: &'a Inputs<'i>,
    pair: TaPair,
    laid: Laid,
    lower: &'a Side<'a>,
    upper: &'a Side<'a>,
    s: Part<'a, f64>,
}

impl Reverse<'_, '_> {
    /// One term's F̄ and Γ̄ onto `bars` and its S̄ onto `s_bar`.
    #[track_caller]
    fn add(
        &self,
        way: Way,
        held: &mut Raw<'_>,
        bars: &mut Bars<'_>,
        s_bar: &mut PartMut<'_, f64>,
    ) -> Status {
        let (gpu, laid) = (self.gpu, &self.laid);
        let (y_lo, y_up) = match way {
            Way::OntoLower => (&self.lower.left, &self.upper.right),
            Way::OntoUpper => (&self.lower.right, &self.upper.left),
        };
        let sides = [
            (self.upper, y_up, &mut held.x, &laid.xb),
            (self.lower, y_lo, &mut held.z, &laid.zb),
        ];
        for (side, y, to, block) in sides {
            let (t, d) = (y.len() / side.kept, to.len() / (y.len() / side.kept));
            contract(
                gpu,
                1.0,
                "tk,ka->ta",
                (y, &Block::whole(&[t, side.kept])),
                (&side.u, &Block::whole(&[side.kept, d])),
                0.0,
                (to, block),
                &mut held.work,
            )?;
        }
        // F̄ = (S z) x over each swap's labels.
        held.covariant(gpu, laid, &self.s)?;
        for swap in laid.steps() {
            contract(
                gpu,
                1.0,
                &swapped(swap.down, 0)?,
                (&held.w, &swap.lower),
                (&held.x, &swap.upper),
                1.0,
                (&mut bars.fock, &laid.f),
                &mut held.work,
            )?;
        }
        // M x in the covariant's place, then S̄, the σ's own class first.
        gpu.stream().zero(&mut held.w)?;
        for swap in laid.steps() {
            contract(
                gpu,
                1.0,
                swap.down,
                (&self.inputs.fock, &laid.f),
                (&held.x, &swap.upper),
                1.0,
                (&mut held.w, &swap.lower),
                &mut held.work,
            )?;
        }
        let (row, column) = match way {
            Way::OntoLower => (&held.z, &held.w),
            Way::OntoUpper => (&held.w, &held.z),
        };
        contract(
            gpu,
            1.0,
            ONTO_METRIC,
            (row, &laid.zb),
            (column, &laid.zb),
            1.0,
            (s_bar, &laid.s),
            &mut held.work,
        )?;
        if self.pair == TaPair::SrSrs {
            self.delta_terms(held, bars)?;
        }
        Ok(())
    }

    /// Sr–Srs's δ terms' Γ̄ and F̄, over `held`'s raw amplitudes.
    #[track_caller]
    fn delta_terms(&self, held: &mut Raw<'_>, bars: &mut Bars<'_>) -> Status {
        let (gpu, laid) = (self.gpu, &self.laid);
        let upper = &laid.steps()[0].upper;
        for (spec, beta) in DELTA_G.into_iter().zip([0.0, 1.0]) {
            contract(
                gpu,
                1.0,
                spec,
                (&self.inputs.fock, &laid.f),
                (&held.x, upper),
                beta,
                (&mut held.g, &laid.gb),
                &mut held.work,
            )?;
        }
        contract(
            gpu,
            -1.0,
            &swapped(DELTA_GAMMA, 0)?,
            (&held.z, &laid.raw),
            (&held.g, &laid.gb),
            1.0,
            (&mut bars.dm2, &laid.gamma),
            &mut held.work,
        )?;
        contract(
            gpu,
            1.0,
            DELTA_H,
            (&self.inputs.dm2, &laid.gamma),
            (&held.z, &laid.raw),
            0.0,
            (&mut held.g, &laid.gb),
            &mut held.work,
        )?;
        for spec in DELTA_G {
            contract(
                gpu,
                -1.0,
                &swapped(spec, 0)?,
                (&held.g, &laid.gb),
                (&held.x, upper),
                1.0,
                (&mut bars.fock, &laid.f),
                &mut held.work,
            )?;
        }
        Ok(())
    }
}
