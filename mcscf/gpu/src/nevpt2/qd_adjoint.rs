//! QD-NEVPT2's functional E\[W\] = Σ_MN W_MN H_MN over a state average and
//! its adjoint, SC's and PC's (`docs/nevpt2_gradient.md`, "The QD
//! functional and its Lagrangian"): the port of `qd_arrays`,
//! `qd_sc_energy`, `qd_pc_energy`, `qd_adjoint`, `qd_sc_adjoint` and
//! `qd_pc_adjoint` (`cpp-final:src/nevpt2/gradient/qd.cpp`; its README's
//! "SC-QD-NEVPT2: the functional E\[W\] and its adjoint" and PC's).
//! [`builders`] builds every pair's inputs from `(h, B)` and the roots,
//! which `sc_effective_hamiltonian` or `pc_effective_hamiltonian` walk;
//! [`qd_adjoint`] runs either walk backwards at H̄ = W and the builders
//! after it, onto h̄, Λ, every root's ȳ and the weights' bars.
//!
//! # The functional
//!
//! **It mirrors E(h, B, c)'s** ([`super::adjoint`], "The functional") over
//! the shared orbitals. One set of shared arrays, [`super::adjoint`]'s
//! builders over no state, serves every pair: the blocks, B_cc, B_vv's
//! diagonal, h2e, `(tu|vw)`, F^I and the `h1e_v_*`. Their dm3, f3ca and
//! f3ac are zeroed rather than built, since no QD reader takes them: a
//! state's entry reads its own, a transition's its own dm1–dm3 and no f3,
//! and the builders backwards skip the traces. Then:
//!
//! - **Each root r's own RDMs**: dm3, f3ca and f3ac by `fb_ci::rdm::rdm3`
//!   over the shared `(tu|vw)`, dm2 and dm1 dm3's traces `/ N`.
//! - **Each ordered pair (I, J), I ≠ J**: the transition dm3 ⟨I|E E E|J⟩ by
//!   `fb_ci::rdm::trans_rdm3`, dm2 and dm1 its traces `/ N` (Σ_t E_tt is N
//!   on the ket), so its bars fold into dm3's by the traces' adjoint; no
//!   transition f3 is built, since only a state's own entry reads one.
//! - **γ_SA = Σ_r w_r γ_r in the shared dm1**, and g, ε_core and ε_virt
//!   built again over it: ε is the **state-averaged** Fock's diagonal,
//!   rebuilt from the roots at every point. The weights are taken as given,
//!   so the functional is defined, and differentiated, at any weights.
//!
//! The walk's pair inputs are n × n row-major: entry `(I, I)` root I's own
//! RDMs, entry `(I, J)` the pair's transition dm1, dm2 and dm3 with the
//! shared arrays' zeroed f3ca and f3ac (n⁶ long, not read), each over the
//! shared fields and ε_SA. At one root of weight 1 every input a walk reads
//! is [`super::adjoint`]'s through the same operations (γ_SA is 1 · γ).
//!
//! # The reverse pass
//!
//! [`qd_adjoint`] builds the arrays and hands the walk, at H̄ = W, the
//! shared bars (h1e, h2e, the `h1e_v_*`, the orbital energies) on root 0's
//! set, each root's own RDMs' bars on its set, and a hand-off for each
//! transition pair's dm1, dm2 and dm3 bars. Then, in order:
//!
//! 1. **Each transition pair as it is handed over**: dm1's and dm2's bars
//!    folded into dm3's by the traces' adjoint, and
//!    `fb_ci::rdm::trans_rdm3_adjoint` onto ȳ_bra and ȳ_ket. Streamed
//!    ([`qd_adjoint_streamed`]), each pair's bars are held as handed over
//!    and folded in that order once the walk is done, in its room, so the
//!    fold's tile is never beside the walk's ([`streamed_scratch`]).
//! 2. **The shared builders backwards** ([`super::adjoint`], "The reverse
//!    pass", steps 1 and 2): the frame, then the table, the last build
//!    first, but for the traces, which are each root's own. γ̄_SA collects
//!    in the shared dm1 bar.
//! 3. **Each root's own**: its dm1 bar takes w_r γ̄_SA, so every root
//!    carries ε's share through γ_SA, its W_rr zero or not; the traces'
//!    adjoint, and `fb_ci::rdm::rdm3_adjoint` onto ȳ_r and `(tu|vw)`'s bar.
//! 4. **h̄, Λ as [`super::adjoint::sc_adjoint`]'s** (its steps 3 to 6):
//!    B_cc's diagonal, `(tu|vw)` onto h2e onto Λ, the builders' blocks onto
//!    Λ, h̄ and each Λ_L symmetrized. X and A are then
//!    [`super::adjoint::orbital_source`]'s, as for one root.
//!
//! ȳ_r is **raw**, at fixed `(h, B)`, every root's, unprojected. **γ̄_SA is
//! returned** with each root's ⟨γ̄_SA, γ_r⟩ = ∂E\[W\]/∂w_r at fixed `(h, B,
//! c)`, the dynamic weights' explicit derivative's E\[W\] part
//! (`docs/nevpt2_gradient.md`, "Dynamic weights"). **The frozen core** is
//! [`super::adjoint`]'s: the builders over the whole core, the walk over
//! the correlated frame, its Λ at the frame's corner.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `qd_arrays`, `pair_inputs`, `with_qd_inputs` | [`builders`], [`QdBuilt::pairs`] |
//! | `qd_sc_energy`, `qd_pc_energy` | [`builders`], then the caller's `sc_effective_hamiltonian` or `pc_effective_hamiltonian` |
//! | `qd_adjoint`, `qd_sc_adjoint`, `qd_pc_adjoint`, `qd_adjoints` | [`qd_adjoint`], the walk passed in, one W a call |
//! | (none: two W walked twice) | [`qd_adjoint_seeds`], [`qd_adjoint_rows_seeds`] and [`qd_adjoint_streamed_seeds`]: the builders and the walk once over several W, each seed's builders backwards its own (#4348) |
//! | `check_weights` | none: the functional is defined at any weights, ∂E/∂w_r its derivative off their sum's 1 |
//! | `QdBuilderBars`, `QdFixedBars` | not ported here: the kept bars of [`super::hessian_product::qd_adjoint_tangent`] |
//! | the walk's transition callback | the hand-off [`qd_adjoint`] gives the walk |

use std::cell::Cell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{
    Parity, rdm3, rdm3_adjoint, rdm3_adjoint_scratch_len, rdm3_scratch_len, trans_rdm3,
    trans_rdm3_adjoint,
};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{
    BMo, BUILDS, Build, Built, Dims, Field, From, Functional, Holds, LambdaAt, Shape, WalkOnto,
    bars_onto_rows, capped, frame_bars, frame_streamed, onto_rows, other_target, put, read,
    read_write, runs_backward, runs_forward, source, split, symmetrize, symmetrize_host, terms,
    tile_of, whole,
};
use super::integrals::{Counts, MoBlocks, Streamed, StreamedBars, h2e_adjoint, mo_blocks_adjoint};
use super::intermediates::{einsum, quadratic};
use super::sc::EnergyInputs;
use super::sc_adjoint::{
    EnergyBars, einsum_adjoint, einsum_adjoint_scratch, term_adjoint, transition_len,
};
use crate::cut;

/// A root's runs of bars: its own dm1, dm2, dm3, f3ca and f3ac, and five
/// empty ones, the shared fields' its [`EnergyBars`] does not read.
const OWN_RUNS: usize = 10;

/// The doubles of one root's own RDMs: dm1, dm2, dm3, f3ca and f3ac over
/// `a` active orbitals.
pub(super) fn own_len(a: usize) -> usize {
    a * a + a.pow(4) + 3 * a.pow(6)
}

/// One root's own runs' lengths, the RDMs' then the five empty ones.
fn own_lens(a: usize) -> [usize; OWN_RUNS] {
    let n6 = a.pow(6);
    [a * a, a.pow(4), n6, n6, n6, 0, 0, 0, 0, 0]
}

/// The doubles of `arrays` and of `bars` [`qd_adjoint`] takes over `roots`
/// roots: arrays, [`Functional::arrays_len`]'s shared arrays, each root's
/// own RDMs and each ordered pair's transition dm1, dm2 and dm3; bars, the
/// shared arrays' bars and each root's own RDMs'. [`builders`] takes the
/// first.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::arrays_len;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 2, virt: 5 },
///     frozen: 0,
///     electrons: 2,
/// };
/// let own = 4 + 16 + 3 * 64;
/// assert_eq!(arrays_len(&f, 1), (f.arrays_len() + own, f.arrays_len() + own));
/// let (arrays, bars) = arrays_len(&f, 2);
/// assert_eq!((arrays - bars, bars), (2 * (4 + 16 + 64), f.arrays_len() + 2 * own));
/// ```
#[must_use]
pub fn arrays_len(f: &Functional, roots: usize) -> (usize, usize) {
    let a = f.counts.act;
    let bars = f.arrays_len() + roots * own_len(a);
    let pairs = roots * roots.saturating_sub(1);
    (bars + pairs * transition_len(a), bars)
}

/// [`arrays_len`] over the streamed builders' layout, [`builders_streamed`]'
/// and [`qd_adjoint_streamed`]'s: the shared arrays and their bars
/// [`Functional::streamed_lens`]' in place of [`Functional::arrays_len`]'s,
/// each root's own RDMs and each pair's transition ones as before.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::{arrays_len, streamed_lens};
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 2, virt: 5 },
///     frozen: 1,
///     electrons: 2,
/// };
/// let (shared, shared_bars) = f.streamed_lens();
/// let (whole, whole_bars) = arrays_len(&f, 2);
/// let (arrays, bars) = streamed_lens(&f, 2);
/// assert_eq!(whole - arrays, f.arrays_len() - shared);
/// assert_eq!(whole_bars - bars, f.arrays_len() - shared_bars);
/// ```
#[must_use]
pub fn streamed_lens(f: &Functional, roots: usize) -> (usize, usize) {
    let a = f.counts.act;
    let (arrays, bars) = f.streamed_lens();
    let own = roots * own_len(a);
    let pairs = roots * roots.saturating_sub(1);
    (arrays + own + pairs * transition_len(a), bars + own)
}

/// The hand-off's doubles over `a` active orbitals and `n_det`
/// determinants: dm2's and dm3's bars, then [`handoff_work`]'s.
fn handoff_len(a: usize, n_det: usize) -> Result<usize> {
    Ok(a.pow(4) + a.pow(6) + handoff_work(a, n_det)?)
}

/// The hand-off's doubles past the bars it folds: the bra's and the
/// ket's, and the more of the traces' adjoints' and `trans_rdm3_adjoint`'s
/// at a tile of every determinant, capped as
/// [`Functional::adjoint_scratch`]'s, that tile [`handoff_tile`]'s.
fn handoff_work(a: usize, n_det: usize) -> Result<usize> {
    Ok(2 * n_det + handoff_tile(a, n_det)?)
}

/// The doubles of the hand-off's tile: the more of the traces' adjoints'
/// and `trans_rdm3_adjoint`'s at a tile of every determinant, capped.
fn handoff_tile(a: usize, n_det: usize) -> Result<usize> {
    let tile = capped(n_det, |w| rdm3_adjoint_scratch_len(a, w, false));
    Ok(tile.max(trace_scratch(a)?))
}

/// The doubles the streamed hand-off holds through the walk over `roots`
/// roots at one seed: every ordered pair's transition bars as the walk
/// hands them over, dm1's, dm2's and dm3's ([`transition_len`]), folded
/// onto ȳ after it ([`qd_adjoint_streamed`]); k seeds hold k times it.
fn held_len(a: usize, roots: usize) -> usize {
    roots * roots.saturating_sub(1) * transition_len(a)
}

/// The doubles of scratch the two traces' adjoints take.
fn trace_scratch(a: usize) -> Result<usize> {
    let dm1 = einsum_adjoint_scratch(trace_spec(Field::Dm1), &[&[a; 4]], 0, &[a, a])?;
    let dm2 = einsum_adjoint_scratch(trace_spec(Field::Dm2), &[&[a; 6]], 0, &[a; 4])?;
    Ok(dm1.max(dm2))
}

/// A root's own reverse's doubles beyond the hand-off: the more of
/// [`Functional::adjoint_scratch`]'s (`streamed`,
/// [`Functional::streamed_scratch`]'s) and of `rdm3_adjoint`'s with its
/// two outputs, at a tile of `width` determinants of `n_det`, capped as
/// [`Functional::adjoint_scratch`]'s.
fn own_scratch(f: &Functional, n_det: usize, width: usize, streamed: bool) -> Result<usize> {
    let a = f.counts.act;
    let (adjoint, _) = match streamed {
        true => f.streamed_scratch(width)?,
        false => f.adjoint_scratch(width)?,
    };
    let tile = capped(width, |w| rdm3_adjoint_scratch_len(a, w, true));
    Ok(adjoint.max(n_det + a.pow(4) + tile))
}

/// The `(device, pinned)` doubles of scratch [`qd_adjoint`] takes over
/// CI vectors of `n_det` determinants, the walk's `walk` beside it: the
/// hand-off, held through the walk, and then the more of the walk's, the
/// forward's ([`Functional::builders_scratch`]) and the reverse's (the
/// builders' adjoints and `rdm3_adjoint`'s with its two outputs), each at
/// a tile of every determinant capped at 512 MiB, never under one
/// determinant's; pinned, the more of the walk's and
/// [`Functional::adjoint_scratch`]'s.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::adjoint_scratch;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
/// };
/// let (device, pinned) = adjoint_scratch(&f, 36, (1000, 7)).unwrap();
/// assert!(device >= 1000 + 4usize.pow(6) && pinned >= 7);
/// assert!(device >= f.adjoint_scratch(36).unwrap().0);
/// ```
///
/// # Errors
/// [`Functional::adjoint_scratch`]'s, and `InvalidConfig` for a trace's
/// adjoint the lowering refuses.
pub fn adjoint_scratch(
    f: &Functional,
    n_det: usize,
    walk: (usize, usize),
) -> Result<(usize, usize)> {
    let (forward, _) = f.builders_scratch(n_det)?;
    let (_, pinned) = f.adjoint_scratch(n_det)?;
    let rest = walk
        .0
        .max(forward)
        .max(own_scratch(f, n_det, n_det, false)?);
    Ok((handoff_len(f.counts.act, n_det)? + rest, walk.1.max(pinned)))
}

/// [`adjoint_scratch`] over the streamed builders ([`qd_adjoint_streamed`],
/// or [`qd_adjoint_streamed_seeds`] over `seeds` seeds) at `roots` roots:
/// the forward's and the builders' adjoints'
/// [`Functional::streamed_scratch`]'s in place of
/// [`Functional::builders_scratch`]'s and [`Functional::adjoint_scratch`]'s,
/// so without Λ's device symmetrization copy, a run of the whole core's
/// rows at a time. The hand-off holds only every seed's ordered pairs'
/// transition bars through the walk (`seeds roots (roots − 1)` of
/// `n_act² + n_act⁴ + n_act⁶`) and folds them onto ȳ after it, in the
/// walk's room: the more of the forward's, the reverse's, and the held
/// bars beside the more of the walk's (at `seeds` seeds) and the fold's.
/// The walk's four stage slots and their two host ends are the caller's,
/// `fb_mcscf::nevpt2::integrals::streamed_scratch`'s each at any number
/// of seeds.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::streamed_scratch;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
/// };
/// let (device, pinned) = streamed_scratch(&f, 2, 1, 36, (1000, 7)).unwrap();
/// let held = 2 * (4 * 4 + 4usize.pow(4) + 4usize.pow(6));
/// assert!(device >= held + 1000 && pinned >= 7);
/// assert!(device >= f.streamed_scratch(36).unwrap().0);
/// // Two seeds hold each seed's pairs.
/// let (two, _) = streamed_scratch(&f, 2, 2, 36, (1 << 20, 7)).unwrap();
/// assert_eq!(two, 2 * held + (1 << 20));
/// // One root holds no pair: the walk's room alone, past the reverse's.
/// let (one, _) = streamed_scratch(&f, 1, 1, 36, (1 << 20, 7)).unwrap();
/// assert_eq!(one, 1 << 20);
/// ```
///
/// # Errors
/// [`Functional::streamed_scratch`]'s, and `InvalidConfig` for a trace's
/// adjoint the lowering refuses.
pub fn streamed_scratch(
    f: &Functional,
    roots: usize,
    seeds: usize,
    n_det: usize,
    walk: (usize, usize),
) -> Result<(usize, usize)> {
    let a = f.counts.act;
    let (forward, pinned) = f.streamed_scratch(n_det)?;
    let own = own_scratch(f, n_det, n_det, true)?;
    let walked = seeds * held_len(a, roots) + walk.0.max(handoff_work(a, n_det)?);
    Ok((forward.max(own).max(walked), walk.1.max(pinned)))
}

/// The trace build's string whose output is `out`, dm2's or dm1's.
fn trace_spec(out: Field) -> &'static str {
    BUILDS
        .iter()
        .find(|b| b.out == out)
        .and_then(|b| b.terms.first())
        .map_or("", |t| t.spec)
}

/// The ordered pairs (bra, ket), bra ≠ ket, of `n` roots in row-major
/// order: the transition runs' order.
pub(super) fn off_diagonal(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n * n)
        .map(move |k| (k / n, k % n))
        .filter(|(i, j)| i != j)
}

/// One of the four passes of an `a⁶` tensor's index reversal,
/// `out[p, q, r, s, t, u] = in[u, t, s, r, q, p]`, each a permute of rank
/// at most four: the three pairs' order reversed, then each pair's two
/// indices swapped, the first, the middle and the last.
fn reversal_pass(
    gpu: &GpuResources,
    a: usize,
    k: usize,
    from: &impl DeviceSlice<f64>,
    beta: f64,
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (a2, a4) = (a * a, a.pow(4));
    let (dims, axes): (&[usize], &[usize]) = match k {
        0 => (&[a2, a2, a2], &[2, 1, 0]),
        1 => (&[a, a, a4], &[1, 0, 2]),
        2 => (&[a2, a, a, a2], &[0, 2, 1, 3]),
        _ => (&[a4, a, a], &[0, 2, 1]),
    };
    let from_block = Block::whole(dims).permuted(axes);
    permute(
        gpu,
        1.0,
        (from, &from_block),
        beta,
        (to, &Block::whole(dims)),
    )
}

/// `to = R from`, R the index reversal that takes the pair (I, J)'s
/// transition RDM to (J, I)'s, one of dm1, dm2 and dm3 over `a` active
/// orbitals, told apart by its length (`a²`, `a⁴`, `a⁶`) in `trans_rdm3`'s
/// layout: for real vectors `E_pqᵀ = E_qp`, so `dm1ᴶᴵ_pq = dm1ᴵᴶ_qp`,
/// `dm2ᴶᴵ_pqrs = dm2ᴵᴶ_srqp` and `⟨J|E_pq E_rs E_tu|I⟩ = ⟨I|E_ut E_sr
/// E_qp|J⟩`, the same sums as a second `trans_rdm3` with the bra and the
/// ket swapped, in another grouping. dm1 and dm2 are one permute each;
/// dm3, past the permute's rank of four, is four passes
/// ([`reversal_pass`]) through `tmp` and `to`, each `a⁶` long. The one
/// reversal of the QD energy (`super::state`), its adjoint and its tangent
/// (#4004).
///
/// # Errors
/// A permute's failure, and `InvalidConfig` for a length none of the three.
pub(super) fn reversed(
    gpu: &GpuResources,
    a: usize,
    from: &impl DeviceSlice<f64>,
    tmp: &mut impl DeviceSliceMut<f64>,
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let len = from.len();
    if len == a * a {
        let pair = Block::whole(&[a, a]);
        permute(gpu, 1.0, (from, &pair.permuted(&[1, 0])), 0.0, (to, &pair))
    } else if len == a.pow(4) {
        let four = Block::whole(&[a; 4]);
        permute(
            gpu,
            1.0,
            (from, &four.permuted(&[3, 2, 1, 0])),
            0.0,
            (to, &four),
        )
    } else if len == a.pow(6) {
        reversal_pass(gpu, a, 0, from, 0.0, tmp)?;
        reversal_pass(gpu, a, 1, &*tmp, 0.0, to)?;
        reversal_pass(gpu, a, 2, &*to, 0.0, tmp)?;
        reversal_pass(gpu, a, 3, &*tmp, 0.0, to)
    } else {
        Err(Error::config(format!(
            "nevpt2 QD reversal: {len} doubles is no transition RDM over {a} active orbitals"
        )))
    }
}

/// `to += R from`, a dm3 bar carried by [`reversed`]'s R, its own
/// transpose: the four passes go through `tmp` and `from`, which they
/// overwrite, each `a⁶` long.
fn reverse_dm3_onto(
    gpu: &GpuResources,
    a: usize,
    from: &mut PartMut<'_, f64>,
    tmp: &mut PartMut<'_, f64>,
    to: &mut PartMut<'_, f64>,
) -> Status {
    reversal_pass(gpu, a, 0, &*from, 0.0, tmp)?;
    reversal_pass(gpu, a, 1, &*tmp, 0.0, from)?;
    reversal_pass(gpu, a, 2, &*from, 0.0, tmp)?;
    reversal_pass(gpu, a, 3, &*tmp, 1.0, to)
}

/// `onto += from`, both `from.len()` long.
fn add(
    gpu: &GpuResources,
    from: &impl DeviceSlice<f64>,
    onto: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let whole = Block::whole(&[from.len()]);
    permute(gpu, 1.0, (from, &whole), 1.0, (onto, &whole))
}

/// dm2 and dm1, dm3's traces `/ N`, into `dm12`'s head (`a²`, dm1) and
/// tail (`a⁴`, dm2), over δ.
pub(super) fn traces(
    gpu: &GpuResources,
    (a, per_electron): (usize, f64),
    delta: Part<'_, f64>,
    dm3: Part<'_, f64>,
    dm12: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mut dm1, mut dm2) = split_at_mut(dm12, a * a);
    gpu.stream().zero(&mut dm2)?;
    einsum(
        gpu,
        trace_spec(Field::Dm2),
        &[(dm3, &[a; 6][..])],
        Some(delta),
        per_electron,
        (&mut dm2, &[a; 4]),
        scratch,
    )?;
    gpu.stream().zero(&mut dm1)?;
    einsum(
        gpu,
        trace_spec(Field::Dm1),
        &[(part(&dm2, 0, a.pow(4)), &[a; 4][..])],
        Some(delta),
        per_electron,
        (&mut dm1, &[a, a]),
        scratch,
    )
}

/// The traces backwards: `dm2_bar += ∂⟨dm1_bar, dm1⟩/∂dm2`, then `dm3_bar
/// += ∂⟨dm2_bar, dm2⟩/∂dm3`, each over the forward's operand.
#[allow(
    clippy::too_many_arguments,
    reason = "the sizes, δ, the two operands and the three bars"
)]
pub(super) fn traces_adjoint(
    gpu: &GpuResources,
    (a, per_electron): (usize, f64),
    delta: Part<'_, f64>,
    (dm2, dm3): (Part<'_, f64>, Part<'_, f64>),
    dm1_bar: Part<'_, f64>,
    dm2_bar: &mut impl DeviceSliceMut<f64>,
    dm3_bar: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    einsum_adjoint(
        gpu,
        trace_spec(Field::Dm1),
        &[(dm2, &[a; 4][..])],
        0,
        dm2_bar,
        (dm1_bar, &[a, a]),
        delta,
        per_electron,
        scratch,
    )?;
    einsum_adjoint(
        gpu,
        trace_spec(Field::Dm2),
        &[(dm3, &[a; 6][..])],
        0,
        dm3_bar,
        (part(dm2_bar, 0, a.pow(4)), &[a; 4]),
        delta,
        per_electron,
        scratch,
    )
}

/// `arrays` once [`builders`] has written them, and ε_SA on the host: the
/// shared arrays, each root's own RDMs and each ordered pair's transition
/// ones.
pub struct QdBuilt<'a> {
    pub(super) built: Built<'a>,
    pub(super) rdms: Part<'a, f64>,
    pub(super) roots: usize,
}

impl QdBuilt<'_> {
    /// The class walks' five blocks, [`Built::blocks`]'.
    #[must_use]
    pub fn blocks(&self) -> MoBlocks<Part<'_, f64>> {
        self.built.blocks()
    }

    /// ε_SA over every orbital, `n_mo`: the state-averaged Fock's diagonal
    /// at every core and virtual orbital, the frozen core's included, 0 on
    /// the active.
    #[must_use]
    pub fn epsilon(&self) -> &[f64] {
        self.built.epsilon()
    }

    /// Root `r`'s own run `k`: dm1, dm2, dm3, f3ca, f3ac.
    fn own(&self, r: usize, k: usize) -> Part<'_, f64> {
        let lens = own_lens(self.built.shape.a);
        let at = r * own_len(self.built.shape.a) + lens[..k].iter().sum::<usize>();
        part(&self.rdms, at, lens[k])
    }

    /// The transition dm1, dm2 and dm3 of the pair (bra, ket), bra ≠ ket.
    fn pair(&self, bra: usize, ket: usize) -> [Part<'_, f64>; 3] {
        let (a, n) = (self.built.shape.a, self.roots);
        let k = bra * (n - 1) + ket - usize::from(ket > bra);
        let at = n * own_len(a) + k * transition_len(a);
        [
            part(&self.rdms, at, a * a),
            part(&self.rdms, at + a * a, a.pow(4)),
            part(&self.rdms, at + a * a + a.pow(4), a.pow(6)),
        ]
    }

    /// The walk's inputs, n × n row-major (the module's "The functional"):
    /// entry `(I, I)` root I's own RDMs, entry `(I, J)` the transition
    /// ⟨I|…|J⟩'s dm1, dm2 and dm3 beside the shared f3s, zeroed, which no
    /// transition entry reads; every entry over the shared fields and
    /// ε_SA, as `sc_effective_hamiltonian` and `pc_effective_hamiltonian`
    /// take them.
    #[must_use]
    pub fn pairs(&self) -> Vec<EnergyInputs<'_>> {
        let n = self.roots;
        let base = self.built.inputs();
        (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                if i == j {
                    EnergyInputs {
                        dm1: self.own(i, 0),
                        dm2: self.own(i, 1),
                        dm3: self.own(i, 2),
                        f3ca: self.own(i, 3),
                        f3ac: self.own(i, 4),
                        ..base
                    }
                } else {
                    let [dm1, dm2, dm3] = self.pair(i, j);
                    EnergyInputs {
                        dm1,
                        dm2,
                        dm3,
                        ..base
                    }
                }
            })
            .collect()
    }
}

/// One build of the table forward over `runs`, from `h_mo`: its output
/// written from its block of h or zeroed, then each term added
/// ([`super::adjoint`], "The builders", step 4).
fn build_forward(
    gpu: &GpuResources,
    s: &Shape,
    build: &'static Build,
    runs: &mut [PartMut<'_, f64>],
    (h_mo, per_electron): (Part<'_, f64>, f64),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let m = s.m();
    let out_dims = s.dims(build.out);
    let (out, others) = split(runs, build.out);
    match build.from {
        From::Zero => gpu.stream().zero(out)?,
        From::H(rows, cols) => {
            let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
            let from = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
            permute(
                gpu,
                1.0,
                (&h_mo, &from),
                0.0,
                (out, &Block::whole(&[nr, nk])),
            )?;
        }
        From::Diagonal(space) => {
            let (p0, n) = s.space(space);
            let from = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
            permute(gpu, 1.0, (&h_mo, &from), 0.0, (out, &Block::whole(&[n, 1])))?;
        }
    }
    for t in terms(build, s.held) {
        let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
        let operands: Vec<(Part<'_, f64>, &[usize])> = t
            .ops
            .iter()
            .zip(&dims)
            .map(|(&o, d)| (others.get(o), d.s()))
            .collect();
        let scale = match t.per_electron {
            true => t.scale * per_electron,
            false => t.scale,
        };
        match t.batched {
            true => {
                let delta = others.get(Field::DeltaA);
                quadratic(gpu, t.spec, &operands, delta, scale, out, scratch)?;
            }
            false => {
                let delta = t.delta.map(|d| others.get(d));
                einsum(
                    gpu,
                    t.spec,
                    &operands,
                    delta,
                    scale,
                    (out, out_dims.s()),
                    scratch,
                )?;
            }
        }
    }
    Ok(())
}

/// Every pair's inputs of E\[W\] over `weights.len()` roots, from `h_mo`
/// (`Cᵀ h C`, `n_mo²` row-major), `b_mo` (B over every orbital,
/// [`super::adjoint::BMo`], whole on gpu0 or on its host end) and the unit CI vectors `vectors` over `alpha`
/// and `beta` in the full layout, root r at `[r n_det, (r + 1) n_det)`,
/// each of the swap `parity` its caller declares (`rdm3`'s and
/// `trans_rdm3`'s, `fb_ci::rdm::Parity`),
/// into `arrays` on `gpu`'s stream (the module's "The functional"), its
/// first [`arrays_len`] doubles, with `scratch` of
/// [`Functional::builders_scratch`]'s doubles and a host end of its pinned
/// ones. γ_SA is `Σ_r weights[r] γ_r`. It waits on the stream for ε_SA,
/// which it returns on the host with views of the arrays.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for no weights, `vectors`
/// not one vector a weight or `arrays` under [`arrays_len`]'s;
/// [`super::adjoint::builders`]', `rdm3`'s, `trans_rdm3`'s, and an
/// einsum's, a permute's or a copy's failure.
///
/// # Panics
/// [`super::adjoint::builders`]'.
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h_mo is n_mo²")]
#[debug_requires(
    eq!(Into::<BMo<'_>>::into(b_mo).len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "b_mo is n_mo² n_aux"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the shared builders' arguments and the weights"
)]
#[track_caller]
pub fn builders<'a, 'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdBuilt<'a>> {
    build(
        gpu,
        (f, false),
        weights,
        (h_mo, b_mo.into()),
        strings,
        (vectors, parity),
        arrays,
        host,
        scratch,
    )
}

/// [`builders`] with B_cv, B_vc and B_cc never on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds"), as
/// [`super::adjoint::builders_streamed`] is [`super::adjoint::builders`]:
/// `b_mo` is B over every orbital on the host, `[p][q][Q]`, the shared
/// arrays are [`super::adjoint::builders_streamed`]' over no state (the module's "The functional"),
/// and `arrays` holds [`streamed_lens`]' first count. γ_SA's rebuild of g
/// and ε adds ε's terms over B_cc and B_cv again a run of the whole core's
/// rows at a time, the runs [`super::adjoint::builders_streamed`] took.
/// [`QdBuilt::blocks`]' B_cv and B_vc are empty: a walk reads them
/// streamed from B's host end ([`qd_adjoint_streamed`]). `scratch` and the
/// host end hold [`Functional::streamed_scratch`]'s doubles.
///
/// # Errors
/// [`builders`]', [`super::adjoint::builders_streamed`]' in place of
/// [`super::adjoint::builders`]', and `arrays` against [`streamed_lens`]'.
///
/// # Panics
/// [`builders`]'.
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h_mo is n_mo²")]
#[debug_requires(
    eq!(b_mo.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "b_mo is n_mo² n_aux"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the shared builders' arguments and the weights"
)]
#[track_caller]
pub fn builders_streamed<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, &[f64]),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdBuilt<'a>> {
    build(
        gpu,
        (f, true),
        weights,
        (h_mo, BMo::Host(b_mo)),
        strings,
        (vectors, parity),
        arrays,
        host,
        scratch,
    )
}

/// [`builders`]' and [`builders_streamed`]' body, the streamed layout
/// with `streamed`.
#[allow(
    clippy::too_many_arguments,
    reason = "the shared builders' arguments and the weights"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the shared arrays, the roots' RDMs, the pairs', γ_SA and ε, in order"
)]
#[track_caller]
fn build<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (f, streamed): (&Functional, bool),
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, BMo<'_>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdBuilt<'a>> {
    let n = weights.len();
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (len, _) = match streamed {
        true => streamed_lens(f, n),
        false => arrays_len(f, n),
    };
    if n == 0 || vectors.len() != n * n_det || arrays.len() < len {
        return Err(Error::config(format!(
            "nevpt2 QD builders: {n} roots take a vector of {n_det} determinants each and {len} \
             doubles of arrays, and are given {} and {} doubles",
            vectors.len(),
            arrays.len()
        )));
    }
    let b_host = match (streamed, b_mo) {
        (false, _) => None,
        (true, BMo::Host(b)) => Some(b),
        (true, BMo::Device(_)) => {
            return Err(Error::config(
                "nevpt2 QD streamed builders: B is whole on gpu0, not on its host end",
            ));
        }
    };
    let s = match streamed {
        true => Shape::of(f).holding(Holds::Streamed),
        false => Shape::of(f),
    };
    let a = s.a;
    let (n2, n6) = (a * a, a.pow(6));
    let shared_len: usize = s.lens().iter().sum();
    let own = own_len(a);
    let per_electron = 1.0 / f.electrons as f64;
    let vector = |r: usize| part(vectors, r * n_det, n_det);
    {
        let (mut shared, mut rest) = split_at_mut(arrays, shared_len);
        // The shared arrays with no state's RDMs: each root's own are
        // built below, and γ_SA's g and ε after them.
        let shared_scope = scope!("shared builders");
        let need = match streamed {
            true => f.streamed_scratch(1)?,
            false => f.builders_scratch(1)?,
        };
        super::adjoint::build(
            gpu,
            (f, s, need),
            (h_mo, b_mo),
            strings,
            None::<(&Part<'_, f64>, Parity)>,
            &mut shared,
            host,
            scratch,
        )
        .map(drop)?;
        {
            let get = |field: Field| {
                let (at, l) = s.run(field);
                part(&shared, at, l)
            };
            let (eri, delta) = (get(Field::Eri), get(Field::DeltaA));
            drop(shared_scope);
            // Each root's own RDMs.
            let own_scope = scope!("own rdms");
            for r in 0..n {
                let mut block = part_mut(&mut rest, r * own, own);
                let (mut dm12, mut rdms) = split_at_mut(&mut block, n2 + a.pow(4));
                let (mut dm3, mut f3) = split_at_mut(&mut rdms, n6);
                let (mut f3ca, mut f3ac) = split_at_mut(&mut f3, n6);
                rdm3(
                    gpu,
                    strings,
                    (&vector(r), parity),
                    &eri,
                    &mut dm3,
                    &mut f3ca,
                    &mut f3ac,
                    &mut tile_of(scratch, n_det, |w| rdm3_scratch_len(a, n_det, w)),
                )?;
                traces(
                    gpu,
                    (a, per_electron),
                    delta,
                    part(&dm3, 0, n6),
                    &mut dm12,
                    scratch,
                )?;
            }
            drop(own_scope);
            // Each ordered pair's transition RDMs: a pair (J, I) with
            // J > I its (I, J)'s dm3 reversed where the scratch holds the
            // reversal's a⁶, else built; the traces of either.
            let _pairs = scope!("transition rdms");
            let pair = transition_len(a);
            for (k, (bra, ket)) in off_diagonal(n).enumerate() {
                let (before, mut from_k) = split_at_mut(&mut rest, n * own + k * pair);
                let mut block = part_mut(&mut from_k, 0, pair);
                let (mut dm12, mut dm3) = split_at_mut(&mut block, n2 + a.pow(4));
                if bra > ket && scratch.len() >= n6 {
                    let mirror = n * own + (ket * (n - 1) + bra - 1) * pair + n2 + a.pow(4);
                    let from = part(&before, mirror, n6);
                    let mut tmp = part_mut(scratch, 0, n6);
                    let mut dm3 = part_mut(&mut dm3, 0, n6);
                    reversed(gpu, a, &from, &mut tmp, &mut dm3)?;
                } else {
                    let (mut dm1, mut dm2) = split_at_mut(&mut dm12, n2);
                    trans_rdm3(
                        gpu,
                        strings,
                        (&vector(bra), &vector(ket)),
                        (parity, parity),
                        (&mut dm1, &mut dm2, &mut dm3),
                        &mut tile_of(scratch, n_det, |w| rdm3_scratch_len(a, n_det, w)),
                    )?;
                }
                traces(
                    gpu,
                    (a, per_electron),
                    delta,
                    part(&dm3, 0, n6),
                    &mut dm12,
                    scratch,
                )?;
            }
        }
        // γ_SA in the shared dm1, and g and ε built again over it.
        let lens = s.lens();
        cut(
            part_mut(&mut shared, 0, shared_len),
            &lens,
            Vec::new(),
            |runs: &mut [PartMut<'_, f64>]| -> Status {
                let square = Block::whole(&[a, a]);
                {
                    let gamma = &mut runs[Field::Dm1 as usize];
                    gpu.stream().zero(gamma)?;
                    for (r, &w) in weights.iter().enumerate() {
                        let dm1 = part(&rest, r * own, n2);
                        permute(gpu, w, (&dm1, &square), 1.0, (gamma, &square))?;
                    }
                }
                for build in BUILDS
                    .iter()
                    .filter(|b| matches!(b.out, Field::G | Field::EpsC | Field::EpsV))
                {
                    build_forward(gpu, &s, build, runs, (h_mo, per_electron), scratch)?;
                }
                // Streamed, ε's terms over B_cc and B_cv again, by the
                // core's runs.
                if let Some(b) = b_host {
                    let eps = [Field::EpsC, Field::EpsV];
                    runs_forward(gpu, &s, (b, Some(&eps[..])), runs, host, scratch)?;
                }
                Ok(())
            },
        )?;
    }

    // ε_SA down to the host.
    let arrays: &'a _ = arrays;
    let view = part(arrays, 0, shared_len);
    let (at_c, len_c) = s.run(Field::EpsC);
    let (at_v, len_v) = s.run(Field::EpsV);
    let core = read(gpu, host, &part(&view, at_c, len_c))?;
    let virt = read(gpu, host, &part(&view, at_v, len_v))?;
    let active = std::iter::repeat_n(0.0, a);
    let epsilon = core.into_iter().chain(active).chain(virt).collect();
    Ok(view_of(s, n, arrays, len, epsilon))
}

/// The [`QdBuilt`] views of `arrays` as a QD forward's build left them
/// over `n` roots, streamed ([`builders_streamed`]') or resident
/// ([`builders`]'), with that build's ε_SA `epsilon`: what a later reader
/// of the same build takes in place of building again.
///
/// # Errors
/// `InvalidConfig` for `arrays` under the build's length or `epsilon` not
/// `n_mo`.
pub(super) fn held<'a>(
    f: &Functional,
    streamed: bool,
    n: usize,
    arrays: &'a impl DeviceSlice<f64>,
    epsilon: Vec<f64>,
) -> Result<QdBuilt<'a>> {
    let (s, (len, _)) = match streamed {
        true => (Shape::of(f).holding(Holds::Streamed), streamed_lens(f, n)),
        false => (Shape::of(f), arrays_len(f, n)),
    };
    if arrays.len() < len || epsilon.len() != f.n_mo() {
        return Err(Error::config(format!(
            "nevpt2 QD adjoint: the forward's arrays are {} doubles and its ε {}, for the {len} \
             and {} {n} roots take",
            arrays.len(),
            epsilon.len(),
            f.n_mo()
        )));
    }
    Ok(view_of(s, n, arrays, len, epsilon))
}

/// The [`QdBuilt`] views of `arrays` as [`build`] leaves them over `n`
/// roots in the layout `s`, its first `len` doubles, with its ε_SA.
fn view_of<'a>(
    s: Shape,
    n: usize,
    arrays: &'a impl DeviceSlice<f64>,
    len: usize,
    epsilon: Vec<f64>,
) -> QdBuilt<'a> {
    let shared_len: usize = s.lens().iter().sum();
    QdBuilt {
        built: Built {
            shape: s,
            arrays: part(arrays, 0, shared_len),
            epsilon,
        },
        rdms: part(arrays, shared_len, len - shared_len),
        roots: n,
    }
}

/// What [`qd_adjoint`] returns beside h̄, Λ and ȳ.
#[derive(Clone, Debug)]
pub struct QdAdjoint<T> {
    /// The walk's: its elements, as the forward gives them.
    pub walked: T,
    /// ε_SA over every orbital, [`QdBuilt::epsilon`]'s.
    pub epsilon: Vec<f64>,
    /// γ̄_SA = ∂E\[W\]/∂γ_SA, `n_act²` row-major: the shared dm1 bar.
    pub gamma_bar: Vec<f64>,
    /// ⟨γ̄_SA, γ_r⟩ a root: ∂E\[W\]/∂w_r at fixed `(h, B, c)`.
    pub weight_bars: Vec<f64>,
}

/// The hand-off a walk is given: `(bra, ket, [dm1, dm2, dm3])`, one
/// ordered pair's transition bars, to take onto ȳ_bra and ȳ_ket.
pub type Handoff<'h> = dyn FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status + 'h;

/// E\[W\]'s adjoint (the module's "The reverse pass"): [`builders`] into
/// `arrays` over the roots `vectors` at `weights`, then `walk`, a QD walk
/// backwards at H̄ = W, over the [`QdBuilt`] arrays onto the bars it is
/// handed, one [`EnergyBars`] a root (zeroed; root 0's the shared fields'
/// and its own RDMs', every other root's its own RDMs' and empty shared
/// fields), onto Λ at the frame's corner (`(lambda, frozen)`), and each
/// transition pair's bars through the hand-off, with the host end and the
/// scratch; then the builders backwards into `bars`, [`arrays_len`]'s
/// second count. It writes, each overwritten, `h_bar` = h̄ (`n_mo²`),
/// `lambda` = Λ (`n_aux n_mo²` in B_MO's layout), both symmetrized, and
/// `y` = ȳ, `vectors`' layout, every root's raw and unprojected; it
/// returns the walk's result, ε_SA, γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
/// `scratch` and the host end hold [`adjoint_scratch`]'s doubles at the
/// walk's.
///
/// SC's walk is
/// [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)
/// at W; PC's
/// [`pc_effective_hamiltonian_adjoint`](super::pc_adjoint::pc_effective_hamiltonian_adjoint)
/// the same way, its floor, `info` and `host_info` captured:
///
/// ```no_run
/// # use fb_core::error_handling::Result;
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_ci::rdm::Parity;
/// # use fb_ci::strings::DeviceStringSet;
/// # use fb_mcscf::nevpt2::adjoint::Functional;
/// # use fb_mcscf::nevpt2::qd_adjoint::{QdAdjoint, qd_adjoint};
/// # use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies};
/// # use fb_mcscf::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint;
/// # #[allow(clippy::too_many_arguments)]
/// # fn run(
/// #     gpu: &GpuResources,
/// #     f: &Functional,
/// #     integrals: (Part<'_, f64>, Part<'_, f64>),
/// #     strings: (&DeviceStringSet, &DeviceStringSet),
/// #     vectors: Part<'_, f64>,
/// #     parity: Parity,
/// #     buffers: (PartMut<'_, f64>, PartMut<'_, f64>),
/// #     out: (PartMut<'_, f64>, PartMut<'_, f64>, PartMut<'_, f64>),
/// #     host: &mut Option<PinnedBuf<f64>>,
/// #     scratch: &mut PartMut<'_, f64>,
/// # ) -> Result<QdAdjoint<Vec<ClassEnergies>>> {
/// // Two roots at equal weights, state 0's energy of a 2 × 2 H_eff.
/// let (weights, w) = ([0.5, 0.5], [0.64, 0.48, 0.48, 0.36]);
/// let (mut arrays, mut bars) = buffers;
/// let (mut h_bar, mut lambda, mut y) = out;
/// qd_adjoint(
///     gpu,
///     f,
///     &weights,
///     integrals,
///     strings,
///     (&vectors, parity),
///     |qd, bars, lambda, transition, host, scratch| {
///         sc_effective_hamiltonian_adjoint(
///             gpu, &f.counts, &qd.blocks(), &qd.pairs(), &w, Batch::Budget, bars, lambda,
///             transition, host, scratch,
///         )
///     },
///     (&mut arrays, &mut bars),
///     (&mut h_bar, &mut lambda, &mut y),
///     host,
///     scratch,
/// )
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `bars` under
/// [`arrays_len`]'s, `y` not `vectors`' length, or a `scratch` or a host
/// end under [`adjoint_scratch`]'s beside an empty walk at one
/// determinant; [`builders`]', the walk's, the hand-off's
/// (`trans_rdm3_adjoint`'s), `rdm3_adjoint`'s, and a permute's, an
/// einsum's or a copy's failure.
///
/// # Panics
/// [`builders`]'. If the host end is not home: an earlier read failed and
/// took it.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn qd_adjoint<'b, H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let len = lambda.len();
    adjoint_at(
        gpu,
        f,
        weights,
        integrals,
        strings,
        (vectors, parity),
        |qd, bars, onto, handoff, host, scratch| match onto {
            WalkOnto::Whole(lambda, frozen) => {
                walk(qd, bars, (lambda, frozen), handoff, host, scratch)
            }
            WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
        },
        buffers,
        (h_bar, LambdaAt::Device(part_mut(lambda, 0, len)), y),
        host,
        scratch,
    )
}

/// [`qd_adjoint`] with Λ on the host, never whole on gpu0, as
/// [`super::adjoint::sc_adjoint_rows`] is [`super::adjoint::sc_adjoint`]:
/// the walk and h2e's adjoint onto the builders' block bars over the
/// frame, every bar onto `lambda` (`n_aux n_mo²` on the host, B_MO's
/// layout) a run of its orbital rows at a time, and each Λ_L symmetrized
/// on the host. `scratch` and the host end hold one row of Λ,
/// `n_mo n_aux`, too.
///
/// # Errors
/// [`qd_adjoint`]'s, and `InvalidConfig` for a scratch or a host end under
/// one row of Λ.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn qd_adjoint_rows<'b, H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        &mut MoBlocks<PartMut<'_, f64>>,
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut [f64],
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    adjoint_at(
        gpu,
        f,
        weights,
        integrals,
        strings,
        (vectors, parity),
        |qd, bars, onto, handoff, host, scratch| match onto {
            WalkOnto::Bars(blocks) => walk(qd, bars, blocks, handoff, host, scratch),
            WalkOnto::Whole(..) | WalkOnto::Streamed(_) => Err(other_target()),
        },
        buffers,
        (h_bar, LambdaAt::Host(lambda), y),
        host,
        scratch,
    )
}

/// [`qd_adjoint`] at several W̄ in one walk (#4348): the builders once,
/// then `walk`, the QD walk backwards over every seed, handed each seed's
/// bar sets (as [`qd_adjoint`]'s, one a seed), its Λ target at the frame's
/// corner and the seeded hand-off `(seed, bra, ket, [dm1, dm2, dm3])`, each
/// seed's pairs folded onto its own ȳ; then each seed's builders backwards
/// in turn. `outs` are each seed's h̄, Λ and ȳ, [`qd_adjoint`]'s three
/// outputs; `bars` holds `outs.len()` times [`arrays_len`]'s second count.
/// It returns each seed's [`QdAdjoint`], the walk's result the same in
/// each. The walk is
/// [`sc_effective_hamiltonian_adjoint_seeds`](super::sc_adjoint::sc_effective_hamiltonian_adjoint_seeds)
/// or
/// [`pc_effective_hamiltonian_adjoint_seeds`](super::pc_adjoint::pc_effective_hamiltonian_adjoint_seeds)
/// over every seed's W̄, its scratch theirs at `outs.len()` seeds.
///
/// # Errors
/// [`qd_adjoint`]'s, and `InvalidConfig`, before anything is enqueued, for
/// no seed or `bars` under every seed's.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(
    outs.iter().all(|(h, l, _)| h.len() == f.n_mo() * f.n_mo()
        && l.len() == f.n_mo() * f.n_mo() * f.counts.aux),
    "each seed's h̄ is n_mo² and its Λ n_aux n_mo²"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the seeds' outputs"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn qd_adjoint_seeds<'b, H, T: Clone>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [&mut [EnergyBars<'_>]],
        &mut [(&mut PartMut<'_, f64>, usize)],
        &mut SeedHandoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    outs: &mut [(PartMut<'_, f64>, PartMut<'_, f64>, PartMut<'_, f64>)],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<QdAdjoint<T>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut seats: Vec<Out<'_>> = outs
        .iter_mut()
        .map(|(h, l, y)| {
            let (hl, ll, yl) = (h.len(), l.len(), y.len());
            (
                part_mut(h, 0, hl),
                LambdaAt::Device(part_mut(l, 0, ll)),
                part_mut(y, 0, yl),
            )
        })
        .collect();
    let got = adjoint_in_seeds(
        gpu,
        f,
        weights,
        (integrals.0, integrals.1.into()),
        strings,
        (vectors, parity),
        |qd, _, sets, ontos, handoff, host, scratch| {
            let mut targets = Vec::new();
            for onto in ontos {
                match onto {
                    WalkOnto::Whole(lambda, frozen) => targets.push((lambda, frozen)),
                    WalkOnto::Bars(_) | WalkOnto::Streamed(_) => return Err(other_target()),
                }
            }
            walk(qd, sets, &mut targets, handoff, host, scratch)
        },
        buffers,
        &mut seats,
        host,
        None,
        scratch,
        None,
    )?;
    Ok(each_seed(got))
}

/// [`qd_adjoint_seeds`] with Λ on the host, as [`qd_adjoint_rows`] is
/// [`qd_adjoint`]: each seed's walk onto its own builders' block bars over
/// the frame, its every bar onto its own `lambda` (`n_aux n_mo²` on the
/// host, B_MO's layout). `scratch` and the host end hold one row of Λ,
/// `n_mo n_aux`, too.
///
/// # Errors
/// [`qd_adjoint_seeds`]'.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(
    outs.iter().all(|(h, l, _)| h.len() == f.n_mo() * f.n_mo()
        && l.len() == f.n_mo() * f.n_mo() * f.counts.aux),
    "each seed's h̄ is n_mo² and its Λ n_aux n_mo²"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the seeds' outputs"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn qd_adjoint_rows_seeds<'b, H, T: Clone>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [&mut [EnergyBars<'_>]],
        &mut [&mut MoBlocks<PartMut<'_, f64>>],
        &mut SeedHandoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    outs: &mut [(PartMut<'_, f64>, &mut [f64], PartMut<'_, f64>)],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<QdAdjoint<T>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut seats: Vec<Out<'_>> = outs
        .iter_mut()
        .map(|(h, l, y)| {
            let (hl, yl) = (h.len(), y.len());
            (part_mut(h, 0, hl), LambdaAt::Host(l), part_mut(y, 0, yl))
        })
        .collect();
    let got = adjoint_in_seeds(
        gpu,
        f,
        weights,
        (integrals.0, integrals.1.into()),
        strings,
        (vectors, parity),
        |qd, _, sets, ontos, handoff, host, scratch| {
            let mut targets = Vec::new();
            for onto in ontos {
                match onto {
                    WalkOnto::Bars(blocks) => targets.push(blocks),
                    WalkOnto::Whole(..) | WalkOnto::Streamed(_) => return Err(other_target()),
                }
            }
            walk(qd, sets, &mut targets, handoff, host, scratch)
        },
        buffers,
        &mut seats,
        host,
        None,
        scratch,
        None,
    )?;
    Ok(each_seed(got))
}

/// Each seed's [`QdAdjoint`] of [`adjoint_in_seeds`]' answer, the walk's
/// result and ε_SA the same in each.
fn each_seed<T: Clone>((walked, epsilon, each): Seeded<T>) -> Vec<QdAdjoint<T>> {
    each.into_iter()
        .map(|(gamma_bar, weight_bars)| QdAdjoint {
            walked: walked.clone(),
            epsilon: epsilon.clone(),
            gamma_bar,
            weight_bars,
        })
        .collect()
}

/// [`qd_adjoint_rows`] with B_cv, B_vc and B_cc never on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds"), as
/// [`super::adjoint::sc_adjoint_streamed`] is
/// [`super::adjoint::sc_adjoint_rows`]: `b_mo` is B over every orbital on
/// the host, the arrays are [`builders_streamed`]' and the bars
/// [`streamed_lens`]' second count. The walk reads B_cv and B_vc from B's
/// host end through the [`Streamed`] source it is handed, over the
/// arrays' B_aa, B_ca and B_va, the first two of `stage`'s four device
/// slots and its first pinned end (each slot and end
/// `fb_mcscf::nevpt2::integrals::streamed_scratch`'s doubles); it adds
/// onto the [`StreamedBars`] target it is handed, B_aa's, B_ca's and
/// B_va's bars on gpu0 and B_cv's and B_vc's through the last two slots
/// and the second end onto Λ's host rows, flushed after the walk. The
/// table's terms over B_cv and B_cc run backwards first, a run
/// of the whole core's rows at a time, their bars on the run's B_cv and
/// B_cc added onto Λ's rows on the host; then everything is
/// [`qd_adjoint_rows`]', B_cc's diagonal's bar added onto Λ's on the
/// host. Each transition pair's bars are held as the walk hands them
/// over and folded onto ȳ after it (the module's "The reverse pass", step
/// 1). `scratch` and the host end hold [`streamed_scratch`]'s doubles at
/// `weights.len()` roots and the walk's.
///
/// # Errors
/// [`qd_adjoint_rows`]', [`builders_streamed`]' in place of [`builders`]',
/// the scratch and host end against [`streamed_scratch`]'s, and
/// `InvalidConfig` for a walk that hands over more pairs than the roots'
/// ordered pairs.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux) && eq!(b_mo.len(), lambda.len()),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(
    eq!(stage.0.len(), 4 * super::integrals::streamed_scratch(&f.counts))
        && le!(super::integrals::streamed_scratch(&f.counts), stage.1[0].as_ref().map_or(0, |h| h.len()))
        && le!(super::integrals::streamed_scratch(&f.counts), stage.1[1].as_ref().map_or(0, |h| h.len())),
    "the stage is four slots of streamed_scratch's and each end holds one"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars, the three adjoints and the stage"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn qd_adjoint_streamed<H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, &[f64]),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &Streamed<'_, H>,
        &mut [EnergyBars<'_>],
        &mut StreamedBars<'_, H>,
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut [f64],
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    stage: (&mut PartMut<'_, f64>, [&mut Option<H>; 2]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    adjoint_in(
        gpu,
        f,
        weights,
        (h_mo, BMo::Host(b_mo)),
        strings,
        (vectors, parity),
        |qd, source, bars, onto, handoff, host, scratch| match (onto, source) {
            (WalkOnto::Streamed(target), Some(source)) => {
                walk(qd, source, bars, target, handoff, host, scratch)
            }
            _ => Err(other_target()),
        },
        buffers,
        (h_bar, LambdaAt::Host(lambda), y),
        host,
        Some(stage),
        scratch,
        None,
    )
}

/// [`qd_adjoint_streamed`] at several W̄ in one walk, as
/// [`qd_adjoint_rows_seeds`] is [`qd_adjoint_rows`] (#4348): the streamed
/// builders once, then `walk` over every seed, handed the [`Streamed`]
/// source, each seed's bar sets and [`StreamedBars`] target, one a seed,
/// and the seeded hand-off; then each seed's builders backwards onto its
/// own h̄, Λ (on the host) and ȳ (`outs`). Each of `stage`'s two bar slots
/// is carved into `outs.len()` sub-slots, seed i's bars on B_cv and B_vc
/// in the i-th of each, so the stage's device bytes are the same at any
/// number of seeds; the source's two slots keep their length, each run of
/// B_cv's or B_vc's rows uploaded once for every seed, and its runs and
/// tiles are capped at a sub-slot's rows. The seeds' bars flush through
/// the one second host end in turn. `bars` holds `outs.len()` times
/// [`streamed_lens`]' second count; `scratch` and the host end hold
/// [`streamed_scratch`]'s at `outs.len()` seeds and the walk's. It returns
/// each seed's [`QdAdjoint`], the walk's result the same in each.
///
/// # Errors
/// [`qd_adjoint_streamed`]'s and [`qd_adjoint_seeds`]', and
/// `InvalidConfig`, before anything is enqueued, for a bar sub-slot under
/// one row of B_cv's or B_vc's.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(
    outs.iter().all(|(h, l, _)| h.len() == f.n_mo() * f.n_mo()
        && l.len() == f.n_mo() * f.n_mo() * f.counts.aux),
    "each seed's h̄ is n_mo² and its Λ n_aux n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(stage.0.len(), 4 * super::integrals::streamed_scratch(&f.counts))
        && le!(super::integrals::streamed_scratch(&f.counts), stage.1[0].as_ref().map_or(0, |h| h.len()))
        && le!(super::integrals::streamed_scratch(&f.counts), stage.1[1].as_ref().map_or(0, |h| h.len())),
    "the stage is four slots of streamed_scratch's and each end holds one"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars, the seeds' outputs and the stage"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn qd_adjoint_streamed_seeds<H, T: Clone>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, &[f64]),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &Streamed<'_, H>,
        &mut [&mut [EnergyBars<'_>]],
        &mut [&mut StreamedBars<'_, H>],
        &mut SeedHandoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    outs: &mut [(PartMut<'_, f64>, &mut [f64], PartMut<'_, f64>)],
    host: &mut Option<H>,
    stage: (&mut PartMut<'_, f64>, [&mut Option<H>; 2]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<QdAdjoint<T>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut seats: Vec<Out<'_>> = outs
        .iter_mut()
        .map(|(h, l, y)| {
            let (hl, yl) = (h.len(), y.len());
            (part_mut(h, 0, hl), LambdaAt::Host(l), part_mut(y, 0, yl))
        })
        .collect();
    let got = adjoint_in_seeds(
        gpu,
        f,
        weights,
        (h_mo, BMo::Host(b_mo)),
        strings,
        (vectors, parity),
        |qd, source, sets, ontos, handoff, host, scratch| {
            let source = source.ok_or_else(other_target)?;
            let mut targets = Vec::new();
            for onto in ontos {
                match onto {
                    WalkOnto::Streamed(target) => targets.push(target),
                    WalkOnto::Whole(..) | WalkOnto::Bars(_) => return Err(other_target()),
                }
            }
            walk(qd, source, sets, &mut targets, handoff, host, scratch)
        },
        buffers,
        &mut seats,
        host,
        Some(stage),
        scratch,
        None,
    )?;
    Ok(each_seed(got))
}

/// [`qd_adjoint`]'s and [`qd_adjoint_rows`]' body: the walk onto the whole
/// Λ where Λ is on gpu0, else onto the block bars.
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub(super) fn adjoint_at<'b, H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        WalkOnto<'_, '_, H>,
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        LambdaAt<'_>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    adjoint_in(
        gpu,
        f,
        weights,
        (integrals.0, integrals.1.into()),
        strings,
        (vectors, parity),
        |qd, _, bars, onto, handoff, host, scratch| walk(qd, bars, onto, handoff, host, scratch),
        (arrays, bars),
        (h_bar, lambda, y),
        host,
        None,
        scratch,
        None,
    )
}

/// [`adjoint_at`], or, with a `stage`, [`qd_adjoint_streamed`]'s: the
/// streamed builders, the walk handed the streamed source over the stage.
/// With `forward`, the ε_SA of a [`builders`] (or, streamed,
/// [`builders_streamed`]) call that left `arrays` as they are, over these
/// integrals, strings, vectors and weights, the arrays are read as that
/// call left them and not built again. [`adjoint_in_seeds`] at one seed.
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars, the three adjoints, the stage and the forward's"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub(super) fn adjoint_in<H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, BMo<'_>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        Option<&Streamed<'_, H>>,
        &mut [EnergyBars<'_>],
        WalkOnto<'_, '_, H>,
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        LambdaAt<'_>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    stage: Option<(&mut PartMut<'_, f64>, [&mut Option<H>; 2])>,
    scratch: &mut impl DeviceSliceMut<f64>,
    forward: Option<Vec<f64>>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (h_len, y_len) = (h_bar.len(), y.len());
    let mut outs = [(part_mut(h_bar, 0, h_len), lambda, part_mut(y, 0, y_len))];
    let (walked, epsilon, mut each) = adjoint_in_seeds(
        gpu,
        f,
        weights,
        integrals,
        strings,
        (vectors, parity),
        |qd, source, sets, ontos, handoff, host, scratch| {
            let onto = ontos.into_iter().next().ok_or_else(other_target)?;
            let bars = sets.first_mut().ok_or_else(other_target)?;
            let mut one =
                |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| handoff(0, bra, ket, got);
            walk(qd, source, bars, onto, &mut one, host, scratch)
        },
        buffers,
        &mut outs,
        host,
        stage,
        scratch,
        forward,
    )?;
    let (gamma_bar, weight_bars) = each.swap_remove(0);
    Ok(QdAdjoint {
        walked,
        epsilon,
        gamma_bar,
        weight_bars,
    })
}

/// What [`adjoint_in_seeds`] returns: the walk's result, ε_SA, and each
/// seed's γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
pub(super) type Seeded<T> = (T, Vec<f64>, Vec<(Vec<f64>, Vec<f64>)>);

/// The walk's result and each seed's γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
type SeedsBack<T> = (T, Vec<(Vec<f64>, Vec<f64>)>);

/// One seed's h̄, Λ and ȳ, [`qd_adjoint`]'s three outputs.
pub(super) type Out<'a> = (PartMut<'a, f64>, LambdaAt<'a>, PartMut<'a, f64>);

/// The hand-off a walk over several seeds is given: `(seed, bra, ket,
/// [dm1, dm2, dm3])`, one seed's ordered pair's transition bars, to take
/// onto that seed's ȳ_bra and ȳ_ket.
pub type SeedHandoff<'h> = dyn FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status + 'h;

/// [`adjoint_in`] over several seeds, one walk (#4348): the builders once,
/// then `walk` handed each seed's bar sets and Λ target, one a seed, and
/// the seeded hand-off, each seed's pairs folded onto its own ȳ; then each
/// seed's builders backwards in turn onto its own h̄, Λ and ȳ (`outs`, one
/// a seed, every Λ of one kind). `bars` holds `outs.len()` times
/// [`arrays_len`]'s second count (streamed, [`streamed_lens`]'), one
/// seed's after another. Streamed, each of the stage's two bar slots is
/// carved into a sub-slot a seed and the source's runs capped at one.
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars, the seeds' outputs, the stage and the forward's"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the checks, the zeroing, the builders and the seeds' runs, in order"
)]
#[track_caller]
pub(super) fn adjoint_in_seeds<H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, BMo<'_>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        Option<&Streamed<'_, H>>,
        &mut [&mut [EnergyBars<'_>]],
        Vec<WalkOnto<'_, '_, H>>,
        &mut SeedHandoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    outs: &mut [Out<'_>],
    host: &mut Option<H>,
    stage: Option<(&mut PartMut<'_, f64>, [&mut Option<H>; 2])>,
    scratch: &mut impl DeviceSliceMut<f64>,
    forward: Option<Vec<f64>>,
) -> Result<Seeded<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let streamed = stage.is_some();
    let k = outs.len();
    let device = |o: &Out<'_>| matches!(o.1, LambdaAt::Device(_));
    if k == 0 || outs.iter().any(|o| device(o) != device(&outs[0])) {
        return Err(Error::config(format!(
            "nevpt2 QD adjoint: {k} seeds, every Λ of one kind"
        )));
    }
    // Streamed, each seed's bar sub-slot, a k-th of a bar slot, holds a row
    // of B_cv's and of B_vc's.
    if let Some((slots, _)) = &stage {
        let c = &f.counts;
        let (sub, row) = (slots.len() / 4 / k, c.aux * c.core.max(c.virt));
        if sub < row {
            return Err(Error::config(format!(
                "nevpt2 QD streamed adjoint: {k} seeds' bar sub-slots of {sub} doubles, under \
                 one row of B_cv's or B_vc's {row}"
            )));
        }
    }
    let b_host = match (streamed, b_mo, &outs[0].1) {
        (false, ..) => None,
        (true, BMo::Host(b), LambdaAt::Host(_)) => Some(b),
        _ => {
            return Err(Error::config(
                "nevpt2 QD streamed adjoint: B or Λ is whole on gpu0, not on the host",
            ));
        }
    };
    let n = weights.len();
    let a = f.counts.act;
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (_, bars_len) = match streamed {
        true => streamed_lens(f, n),
        false => arrays_len(f, n),
    };
    let y_len = outs.iter().map(|o| o.2.len()).find(|&l| l != vectors.len());
    if bars.len() < k * bars_len || y_len.is_some() {
        return Err(Error::config(format!(
            "nevpt2 QD adjoint: the bars are {} doubles and a seed's ȳ {}, for the {k} seeds' \
             {bars_len} each and the vectors' {} {n} roots take",
            bars.len(),
            y_len.unwrap_or(vectors.len()),
            vectors.len()
        )));
    }
    // The hand-off's front of the scratch through the walk: streamed, every
    // pair's bars, folded after it in the walk's room; else its copies and
    // its work, each pair folded as it comes.
    let (handoff, need) = match streamed {
        true => {
            let held = k * held_len(a, n);
            let (need, pinned) = streamed_scratch(f, n, k, 1, (0, 0))?;
            let need = need
                .max(own_scratch(f, n_det, 1, true)?)
                .max(held + handoff_work(a, n_det)?);
            (held, (need, pinned))
        }
        false => {
            let handoff = handoff_len(a, n_det)?;
            let (need, pinned) = adjoint_scratch(f, 1, (0, 0))?;
            let need = need.max(handoff + own_scratch(f, n_det, 1, false)?);
            (handoff, (need, pinned))
        }
    };
    let (need, pinned) = need;
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 QD adjoint: the scratch is {} doubles and the host end {room}, under the \
             {need} and {pinned} a tile of one determinant takes",
            scratch.len()
        )));
    }
    let stream = gpu.stream();
    for (h_bar, lambda, y) in outs.iter_mut() {
        stream.zero(h_bar)?;
        match lambda {
            LambdaAt::Device(lambda) => stream.zero(lambda)?,
            // Streamed, the core's runs add onto Λ before its rows are formed.
            LambdaAt::Host(lambda) if streamed => lambda.fill(0.0),
            LambdaAt::Host(_) => {}
        }
        stream.zero(y)?;
    }
    let mut bars = part_mut(bars, 0, k * bars_len);
    stream.zero(&mut bars)?;
    let qd = match forward {
        Some(epsilon) => held(f, streamed, n, arrays, epsilon)?,
        None => {
            let _builders = scope!("qd builders");
            build(
                gpu,
                (f, streamed),
                weights,
                (h_mo, b_mo),
                strings,
                (vectors, parity),
                arrays,
                host,
                scratch,
            )?
        }
    };
    let shape = qd.built.shape;
    let lens: Vec<usize> = (0..k)
        .flat_map(|_| {
            shape
                .lens()
                .into_iter()
                .chain((0..n).flat_map(|_| own_lens(a)))
        })
        .collect();
    let at = Reverse {
        gpu,
        f,
        weights,
        strings,
        n_det,
        qd: &qd,
        b_host,
    };
    let epsilon = qd.built.epsilon.clone();
    let (walked, each) = cut(
        bars,
        &lens,
        Vec::new(),
        |runs: &mut [PartMut<'_, f64>]| {
            at.reverse(walk, runs, outs, (vectors, handoff), (host, stage), scratch)
        },
    )?;
    Ok((walked, epsilon, each))
}

/// What the reverse pass reads throughout.
struct Reverse<'r, 'a, 'd> {
    gpu: &'r GpuResources,
    f: &'r Functional,
    weights: &'r [f64],
    strings: (&'r DeviceStringSet<'d>, &'r DeviceStringSet<'d>),
    n_det: usize,
    qd: &'r QdBuilt<'a>,
    /// B over every orbital on the host, streamed.
    b_host: Option<&'r [f64]>,
}

impl Reverse<'_, '_, '_> {
    /// The walk over every seed, then each seed's builders backwards, over
    /// `runs`: each seed's shared arrays' bars, then each root's
    /// [`OWN_RUNS`], a seed after another; `outs` each seed's h̄, Λ and ȳ.
    /// Streamed, seed i's B_cv and B_vc bars take sub-slot i of each of the
    /// stage's two bar slots, a k-th of it. It returns the walk's result
    /// and each seed's γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
    #[allow(
        clippy::too_many_lines,
        reason = "each seed's bars and target, the hand-off, the walk and the streamed fold, in order"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    fn reverse<H, T>(
        &self,
        walk: impl FnOnce(
            &QdBuilt<'_>,
            Option<&Streamed<'_, H>>,
            &mut [&mut [EnergyBars<'_>]],
            Vec<WalkOnto<'_, '_, H>>,
            &mut SeedHandoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        runs: &mut [PartMut<'_, f64>],
        outs: &mut [Out<'_>],
        (vectors, handoff): (&impl DeviceSlice<f64>, usize),
        (host, mut stage): (
            &mut Option<H>,
            Option<(&mut PartMut<'_, f64>, [&mut Option<H>; 2])>,
        ),
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<SeedsBack<T>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Reverse {
            gpu,
            f,
            strings,
            n_det,
            qd,
            b_host,
            ..
        } = *self;
        let s = qd.built.shape;
        let streamed = b_host.is_some();
        let k = outs.len();
        let a = s.a;
        let (n2, n4, n6) = (a * a, a.pow(4), a.pow(6));
        let per_electron = 1.0 / f.electrons as f64;
        let vector = |r: usize| part(vectors, r * n_det, n_det);
        let delta = qd.built.get(Field::DeltaA);
        let per = runs.len() / k.max(1);
        if k == 0 || per * k != runs.len() {
            return Err(Error::config(format!(
                "nevpt2 QD adjoint: {k} seeds over {} runs of bars",
                runs.len()
            )));
        }

        // The walk backwards onto each seed's bars, each transition pair
        // handed over onto that seed's ȳ_bra and ȳ_ket.
        #[allow(
            clippy::disallowed_macros,
            reason = "the orbital energies' bars, a double an orbital"
        )]
        let mut energies: Vec<(Vec<f64>, Vec<f64>)> =
            (0..k).map(|_| (vec![0.0; s.c], vec![0.0; s.v])).collect();
        let walked = {
            let mut sets: Vec<Vec<EnergyBars<'_>>> = Vec::new();
            let mut ontos: Vec<WalkOnto<'_, '_, H>> = Vec::new();
            let mut ys: Vec<&mut PartMut<'_, f64>> = Vec::new();
            // Streamed, each seed's B_aa, B_ca and B_va bars and Λ.
            let mut streamed_at = Vec::new();
            let mut blocks_of: Vec<MoBlocks<PartMut<'_, f64>>> = Vec::new();
            let mut wholes: Vec<(PartMut<'_, f64>, usize)> = Vec::new();
            for ((chunk, out), (e_core, e_virt)) in runs
                .chunks_mut(per)
                .zip(outs.iter_mut())
                .zip(energies.iter_mut())
            {
                let (shared, own) = chunk.split_at_mut(Field::ALL.len());
                let shared: &mut [PartMut<'_, f64>; 27] = shared.try_into().map_err(|_| {
                    Error::config("nevpt2 QD adjoint: the shared bars are not laid out")
                })?;
                let [
                    aa_b,
                    ca_b,
                    va_b,
                    cv_b,
                    vc_b,
                    ..,
                    h2e_b,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    h1e_b,
                    sr_b,
                    _,
                    _,
                    _,
                    _,
                    si_b,
                    sir_b,
                ] = shared;
                let mut first = Some([h1e_b, h2e_b, sr_b, si_b, sir_b].map(|b| whole(b)));
                let mut energies = Some((&mut e_core[..], &mut e_virt[..]));
                let bars = own
                    .chunks_mut(OWN_RUNS)
                    .map(|chunk| {
                        let [dm1, dm2, dm3, f3ca, f3ac, x1, x2, x3, x4, x5] =
                            <&mut [PartMut<'_, f64>; OWN_RUNS]>::try_from(chunk).map_err(|_| {
                                Error::config("nevpt2 QD adjoint: a root's bars are not laid out")
                            })?;
                        let [h1e, h2e, h1e_v_sr, h1e_v_si, h1e_v_sir] = first
                            .take()
                            .unwrap_or_else(|| [x1, x2, x3, x4, x5].map(|b| whole(b)));
                        let (e_core, e_virt): (&mut [f64], &mut [f64]) =
                            energies.take().unwrap_or((&mut [], &mut []));
                        Ok(EnergyBars {
                            h1e,
                            h2e,
                            h1e_v_sr,
                            h1e_v_si,
                            h1e_v_sir,
                            dm1: whole(dm1),
                            dm2: whole(dm2),
                            dm3: whole(dm3),
                            f3ca: whole(f3ca),
                            f3ac: whole(f3ac),
                            e_core,
                            e_virt,
                        })
                    })
                    .collect::<Result<Vec<EnergyBars<'_>>>>()?;
                sets.push(bars);
                let (_, lambda, y) = out;
                ys.push(y);
                match lambda {
                    _ if streamed => streamed_at.push(([aa_b, ca_b, va_b], lambda)),
                    LambdaAt::Device(lambda) => {
                        let len = lambda.len();
                        wholes.push((part_mut(lambda, 0, len), f.frozen));
                    }
                    LambdaAt::Host(_) => {
                        blocks_of.push(frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]));
                    }
                }
            }
            let (mut pass, mut work) = split_at_mut(scratch, handoff);
            // A pair's bars folded onto ȳ_bra and ȳ_ket: dm1's and dm2's
            // into dm3's (`t2`, `t3`, copies), then dm3's by
            // `trans_rdm3_adjoint`, over `room`'s two vectors and one tile.
            let tile_len = handoff_tile(a, n_det)?;
            // dm1's and dm2's bars into dm3's, over `room`'s tile.
            let traced = |(bra, ket): (usize, usize),
                          dm1_b: Part<'_, f64>,
                          (t2, t3): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
                          room: &mut PartMut<'_, f64>|
             -> Status {
                let [_, dm2, dm3] = qd.pair(bra, ket);
                let mut tile = part_mut(room, 2 * n_det, tile_len);
                traces_adjoint(
                    gpu,
                    (a, per_electron),
                    delta,
                    (dm2, dm3),
                    dm1_b,
                    t2,
                    t3,
                    &mut tile,
                )
            };
            // dm3's bar by `trans_rdm3_adjoint` onto seed `seed`'s ȳ_bra
            // and ȳ_ket.
            let mut folded = |seed: usize,
                              (bra, ket): (usize, usize),
                              t3: &PartMut<'_, f64>,
                              room: &mut PartMut<'_, f64>|
             -> Status {
                let (mut bra_bar, mut rest) = split_at_mut(room, n_det);
                let (mut ket_bar, mut rest) = split_at_mut(&mut rest, n_det);
                let mut tile = part_mut(&mut rest, 0, tile_len);
                trans_rdm3_adjoint(
                    gpu,
                    strings,
                    (&vector(bra), &vector(ket)),
                    t3,
                    (&mut bra_bar, &mut ket_bar),
                    &mut tile,
                )?;
                let y = &mut *ys[seed];
                add(gpu, &bra_bar, &mut part_mut(y, bra * n_det, n_det))?;
                add(gpu, &ket_bar, &mut part_mut(y, ket * n_det, n_det))
            };
            // Streamed, each seed's pairs' bars held as handed over, in order.
            let plen = transition_len(a);
            let mut handed: Vec<(usize, (usize, usize))> = Vec::new();
            let mut transition =
                |seed: usize, bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    let _handoff = scope!("hand-off");
                    let [dm1_b, dm2_b, dm3_b] = got;
                    if streamed {
                        let k = handed.len();
                        if (k + 1) * plen > pass.len() {
                            return Err(Error::config(format!(
                                "nevpt2 QD adjoint: the walk hands over pair {k}, past the {} \
                                 its roots' ordered pairs hold",
                                pass.len() / plen.max(1)
                            )));
                        }
                        let mut slot = part_mut(&mut pass, k * plen, plen);
                        let (mut t1, mut rest) = split_at_mut(&mut slot, n2);
                        let (mut t2, mut t3) = split_at_mut(&mut rest, n4);
                        gpu.stream().copy_device(&mut t1, &dm1_b)?;
                        gpu.stream().copy_device(&mut t2, &dm2_b)?;
                        gpu.stream().copy_device(&mut t3, &dm3_b)?;
                        handed.push((seed, (bra, ket)));
                        return Ok(());
                    }
                    let (mut t2, mut rest) = split_at_mut(&mut pass, n4);
                    let (mut t3, mut room) = split_at_mut(&mut rest, n6);
                    gpu.stream().copy_device(&mut t2, &dm2_b)?;
                    gpu.stream().copy_device(&mut t3, &dm3_b)?;
                    traced((bra, ket), dm1_b, (&mut t2, &mut t3), &mut room)?;
                    folded(seed, (bra, ket), &t3, &mut room)
                };
            let walk_scope = scope!("qd walk backwards");
            let mut sets: Vec<&mut [EnergyBars<'_>]> =
                sets.iter_mut().map(Vec::as_mut_slice).collect();
            let got = match (&mut stage, b_host) {
                (Some((slots, [end, bars_end])), Some(b)) => {
                    // Each bar slot carved into k sub-slots, seed i's the
                    // i-th of each; the source's runs capped at one.
                    let slot = slots.len() / 4;
                    let sub = slot / k;
                    let (mut from, onto) = split_at_mut(*slots, 2 * slot);
                    let source = source(&s, &qd.built, b, &mut from, end).runs_within(sub);
                    let bars_end = Cell::from_mut(&mut **bars_end);
                    let lens: Vec<usize> = std::iter::repeat_n(sub, k)
                        .chain(std::iter::once(slot - k * sub))
                        .chain(std::iter::repeat_n(sub, k))
                        .collect();
                    cut(
                        onto,
                        &lens,
                        Vec::new(),
                        |subs: &mut [PartMut<'_, f64>]| {
                            let (cvs, vcs) = subs.split_at_mut(k);
                            let mut targets = Vec::new();
                            for ((resident, lambda), (cv, vc)) in streamed_at
                                .into_iter()
                                .zip(cvs.iter_mut().zip(vcs[1..].iter_mut()))
                            {
                                let LambdaAt::Host(lambda) = lambda else {
                                    return Err(other_target());
                                };
                                targets.push(frame_streamed(
                                    &s,
                                    resident,
                                    [whole(cv), whole(vc)],
                                    lambda,
                                    bars_end,
                                ));
                            }
                            let got = walk(
                                qd,
                                Some(&source),
                                &mut sets,
                                targets.iter_mut().map(WalkOnto::Streamed).collect(),
                                &mut transition,
                                host,
                                &mut work,
                            )?;
                            let _flush = scope!("bars flush");
                            for target in &mut targets {
                                target.flush(gpu)?;
                            }
                            Ok(got)
                        },
                    )?
                }
                _ => {
                    ontos.extend(
                        wholes
                            .iter_mut()
                            .map(|(l, frozen)| WalkOnto::Whole(l, *frozen)),
                    );
                    ontos.extend(blocks_of.iter_mut().map(WalkOnto::Bars));
                    if ontos.len() != k {
                        return Err(other_target());
                    }
                    walk(qd, None, &mut sets, ontos, &mut transition, host, &mut work)?
                }
            };
            drop(walk_scope);
            // Streamed, the held pairs folded in the walk's room, in order:
            // each pair's traces, then (J, I)'s dm3 bar reversed onto
            // (I, J)'s where the room holds the reversal's a⁶, so the two
            // take one `trans_rdm3_adjoint` ([`reversed`]).
            let _fold = scope!("hand-off");
            let merge = work.len() >= n6;
            for (i, &(seed, pair)) in handed.iter().enumerate() {
                let partner = handed
                    .iter()
                    .position(|&p| p == (seed, (pair.1, pair.0)))
                    .filter(|_| merge);
                if pair.0 > pair.1 && partner.is_some() {
                    continue;
                }
                let Some(j) = partner else {
                    let mut slot = part_mut(&mut pass, i * plen, plen);
                    let (t1, mut rest) = split_at_mut(&mut slot, n2);
                    let (mut t2, mut t3) = split_at_mut(&mut rest, n4);
                    traced(pair, part(&t1, 0, n2), (&mut t2, &mut t3), &mut work)?;
                    folded(seed, pair, &t3, &mut work)?;
                    continue;
                };
                // The two slots apart, (I, J)'s and (J, I)'s.
                let (lo, hi) = (i.min(j), i.max(j));
                let (mut front, mut back) = split_at_mut(&mut pass, hi * plen);
                let mut lo_slot = part_mut(&mut front, lo * plen, plen);
                let mut hi_slot = part_mut(&mut back, 0, plen);
                let (mine, theirs) = match i == lo {
                    true => (&mut lo_slot, &mut hi_slot),
                    false => (&mut hi_slot, &mut lo_slot),
                };
                let (m1, mut m_rest) = split_at_mut(mine, n2);
                let (mut m2, mut m3) = split_at_mut(&mut m_rest, n4);
                traced(pair, part(&m1, 0, n2), (&mut m2, &mut m3), &mut work)?;
                let (o1, mut o_rest) = split_at_mut(theirs, n2);
                let (mut o2, mut o3) = split_at_mut(&mut o_rest, n4);
                let other = (pair.1, pair.0);
                traced(other, part(&o1, 0, n2), (&mut o2, &mut o3), &mut work)?;
                let mut tmp = part_mut(&mut work, 0, n6);
                reverse_dm3_onto(gpu, a, &mut o3, &mut tmp, &mut m3)?;
                folded(seed, pair, &m3, &mut work)?;
            }
            got
        };

        // Each seed's builders backwards, in turn (#4348: B2 shares
        // `rdm3_adjoint`'s gathers).
        let mut got = Vec::new();
        for ((chunk, out), (e_core, e_virt)) in
            runs.chunks_mut(per).zip(outs.iter_mut()).zip(energies)
        {
            let (shared, own) = chunk.split_at_mut(Field::ALL.len());
            let shared: &mut [PartMut<'_, f64>; 27] = shared.try_into().map_err(|_| {
                Error::config("nevpt2 QD adjoint: the shared bars are not laid out")
            })?;
            let (h_bar, lambda, y) = out;
            let (gamma_bar, weight_bars) = self.back(
                (shared, own),
                (e_core, e_virt),
                (h_bar, lambda.reborrow(), y),
                vectors,
                host,
                scratch,
            )?;
            got.push((gamma_bar, weight_bars));
        }
        Ok((walked, got))
    }

    /// One seed's builders backwards after the walk, over its shared bars
    /// `shared` and its roots' `own`, the walk's orbital energies' bars,
    /// onto its h̄, Λ and ȳ: γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
    #[allow(
        clippy::too_many_lines,
        reason = "the frame, the table, the roots' own, the blocks and the symmetrization, in order"
    )]
    fn back<H>(
        &self,
        (shared, own): (&mut [PartMut<'_, f64>; 27], &mut [PartMut<'_, f64>]),
        (e_core, e_virt): (Vec<f64>, Vec<f64>),
        (h_bar, mut lambda, y): (&mut PartMut<'_, f64>, LambdaAt<'_>, &mut PartMut<'_, f64>),
        vectors: &impl DeviceSlice<f64>,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<(Vec<f64>, Vec<f64>)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Reverse {
            gpu,
            f,
            weights,
            strings,
            n_det,
            qd,
            b_host,
        } = *self;
        let s = qd.built.shape;
        let streamed = b_host.is_some();
        let (m, q, cw, a) = (s.m(), s.q, s.cw, s.a);
        let (n2, n4, n6) = (a * a, a.pow(4), a.pow(6));
        let per_electron = 1.0 / f.electrons as f64;
        let vector = |r: usize| part(vectors, r * n_det, n_det);
        let delta = qd.built.get(Field::DeltaA);
        let _builders = scope!("builders backwards");
        // 1. The frame backwards: the walk's h1e_v columns and ε's elements
        // at the correlated offsets of the whole core's.
        for (field, whole_core, rows) in
            [(Field::Si, Field::SiW, a), (Field::Sir, Field::SirW, s.v)]
        {
            let (bar, to) = read_write(shared, field, whole_core)?;
            let at = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
            permute(
                gpu,
                1.0,
                (&bar, &Block::whole(&[rows, s.c])),
                1.0,
                (to, &at),
            )?;
        }
        let frozen = std::iter::repeat_n(0.0, s.f);
        put(
            gpu,
            host,
            &mut shared[Field::EpsC as usize],
            frozen.chain(e_core),
        )?;
        put(
            gpu,
            host,
            &mut shared[Field::EpsV as usize],
            e_virt.into_iter(),
        )?;

        // 2. The table backwards, the last build first, but the traces,
        // which are each root's own: γ̄_SA collects in the shared dm1 bar.
        // Streamed, the terms over B_cv and B_cc first, by the core's runs,
        // their bars on B_cv and B_cc onto Λ's host rows.
        let built = &qd.built;
        if let (Some(b), LambdaAt::Host(lambda)) = (b_host, &mut lambda) {
            let _runs = scope!("core runs backwards");
            runs_backward(gpu, &s, (b, built), &mut shared[..], lambda, host, scratch)?;
        }
        for build in BUILDS
            .iter()
            .rev()
            .filter(|b| !matches!(b.out, Field::Dm1 | Field::Dm2))
        {
            let out_dims = s.dims(build.out);
            for t in terms(build, s.held) {
                let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
                let operands: Vec<(Part<'_, f64>, &[usize])> = t
                    .ops
                    .iter()
                    .zip(&dims)
                    .map(|(&o, d)| (built.get(o), d.s()))
                    .collect();
                let scale = match t.per_electron {
                    true => t.scale * per_electron,
                    false => t.scale,
                };
                let at_delta = t.delta.map_or(delta, |d| built.get(d));
                for (k, &op) in t.ops.iter().enumerate() {
                    // The streamed d's ones are no input.
                    if op == Field::DeltaC {
                        continue;
                    }
                    let (out_bar, to) = read_write(shared, build.out, op)?;
                    match t.batched {
                        true => term_adjoint(
                            gpu,
                            t.spec,
                            &operands,
                            k,
                            to,
                            (out_bar, at_delta),
                            scale,
                            scratch,
                        )?,
                        false => einsum_adjoint(
                            gpu,
                            t.spec,
                            &operands,
                            k,
                            to,
                            (out_bar, out_dims.s()),
                            at_delta,
                            scale,
                            scratch,
                        )?,
                    }
                }
            }
            let bar = &shared[build.out as usize];
            let bar = part(bar, 0, bar.len());
            match build.from {
                From::Zero => {}
                From::H(rows, cols) => {
                    let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
                    let at = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
                    permute(
                        gpu,
                        1.0,
                        (&bar, &Block::whole(&[nr, nk])),
                        1.0,
                        (h_bar, &at),
                    )?;
                }
                From::Diagonal(space) => {
                    let (p0, len) = s.space(space);
                    let at = Block::of(&[m, m + 1], &[p0, 0], &[len, 1]);
                    permute(
                        gpu,
                        1.0,
                        (&bar, &Block::whole(&[len, 1])),
                        1.0,
                        (h_bar, &at),
                    )?;
                }
            }
        }

        // 3. B_cc's diagonal's bar onto B_cc's diagonal; streamed, onto
        // the host Λ's.
        match (&mut lambda, streamed) {
            (LambdaAt::Host(lambda), true) => {
                let bar = &shared[Field::Ccd as usize];
                let end = crate::home(host, "nevpt2 QD builders backwards'");
                let end = turn_read!(gpu.stream().download(end, &part(bar, 0, cw * q))?)?;
                for i in 0..cw {
                    let at = (i * m + i) * q;
                    lambda[at..at + q]
                        .iter_mut()
                        .zip(&end[i * q..(i + 1) * q])
                        .for_each(|(l, b)| *l += b);
                }
                *host = Some(end);
            }
            _ => {
                let (bar, to) = read_write(shared, Field::Ccd, Field::Cc)?;
                let at = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
                permute(gpu, 1.0, (&bar, &Block::whole(&[cw, q])), 1.0, (to, &at))?;
            }
        }

        // γ̄_SA down, and ⟨γ̄_SA, γ_r⟩ a root.
        let gamma_bar = {
            let run = &shared[Field::Dm1 as usize];
            read(gpu, host, &part(run, 0, n2))?
        };
        let weight_bars = (0..weights.len())
            .map(|r| {
                let gamma = read(gpu, host, &qd.own(r, 0))?;
                Ok(gamma.iter().zip(&gamma_bar).map(|(g, b)| g * b).sum())
            })
            .collect::<Result<Vec<f64>>>()?;

        // 4. Each root's own: w_r γ̄_SA onto its dm1 bar, the traces
        // backwards, and its RDMs' bars onto ȳ_r and (tu|vw)'s bar.
        let square = Block::whole(&[a, a]);
        let own_scope = scope!("own rdms backwards");
        for (r, chunk) in own.chunks_mut(OWN_RUNS).enumerate() {
            let [dm1_b, dm2_b, dm3_b, f3ca_b, f3ac_b, ..] =
                <&mut [PartMut<'_, f64>; OWN_RUNS]>::try_from(chunk).map_err(|_| {
                    Error::config("nevpt2 QD adjoint: a root's bars are not laid out")
                })?;
            {
                let gamma = &shared[Field::Dm1 as usize];
                let gamma = part(gamma, 0, n2);
                permute(gpu, weights[r], (&gamma, &square), 1.0, (dm1_b, &square))?;
            }
            traces_adjoint(
                gpu,
                (a, per_electron),
                delta,
                (qd.own(r, 1), qd.own(r, 2)),
                part(dm1_b, 0, n2),
                dm2_b,
                dm3_b,
                scratch,
            )?;
            let (mut y_r, mut rest) = split_at_mut(scratch, n_det);
            let (mut eri_r, mut tile) = split_at_mut(&mut rest, n4);
            rdm3_adjoint(
                gpu,
                strings,
                &vector(r),
                &built.get(Field::Eri),
                &part(dm3_b, 0, n6),
                // The root's own dm3, the forward's: read, not summed again.
                Some((part(f3ca_b, 0, n6), part(f3ac_b, 0, n6), Some(qd.own(r, 2)))),
                &mut y_r,
                &mut eri_r,
                &mut tile_of(&mut tile, n_det, |w| rdm3_adjoint_scratch_len(a, w, true)),
            )?;
            add(gpu, &y_r, &mut part_mut(y, r * n_det, n_det))?;
            add(gpu, &eri_r, &mut shared[Field::Eri as usize])?;
        }

        drop(own_scope);
        // 5. (tu|vw)'s bar onto h2e's, and h2e's onto Λ.
        {
            let (eri_b, h2e_b) = read_write(shared, Field::Eri, Field::H2e)?;
            let from = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
            permute(
                gpu,
                1.0,
                (&eri_b, &from),
                1.0,
                (h2e_b, &Block::whole(&[a; 4])),
            )?;
            let [
                aa_b,
                ca_b,
                va_b,
                cv_b,
                vc_b,
                ..,
                h2e_b,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
            ] = shared;
            let h2e_b = part(&*h2e_b, 0, h2e_b.len());
            match &mut lambda {
                LambdaAt::Device(lambda) => h2e_adjoint(
                    gpu,
                    &f.counts,
                    &built.blocks(),
                    &h2e_b,
                    (lambda, f.frozen),
                    scratch,
                )?,
                // Streamed, B_cv's and B_vc's runs are empty: no slot.
                LambdaAt::Host(lambda) if streamed => h2e_adjoint(
                    gpu,
                    &f.counts,
                    &built.blocks(),
                    &h2e_b,
                    &mut frame_streamed(
                        &s,
                        [aa_b, ca_b, va_b],
                        [whole(cv_b), whole(vc_b)],
                        lambda,
                        Cell::from_mut(host),
                    ),
                    scratch,
                )?,
                LambdaAt::Host(_) => h2e_adjoint(
                    gpu,
                    &f.counts,
                    &built.blocks(),
                    &h2e_b,
                    &mut frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]),
                    scratch,
                )?,
            }
        }

        // 6. The builders' blocks onto Λ over the whole core; from the
        // host, a run of Λ's rows at a time, the walk's B_vc bar among them.
        if let LambdaAt::Host(lambda) = &mut lambda {
            match streamed {
                true => onto_rows(gpu, f, &shared[..], lambda, host, scratch, true)?,
                false => bars_onto_rows(gpu, f, &shared[..], lambda, host, scratch)?,
            }
        } else if let LambdaAt::Device(lambda) = &mut lambda {
            let whole_core = Counts {
                core: cw,
                ..f.counts
            };
            let get = |field: Field| {
                let r = &shared[field as usize];
                part(r, 0, r.len())
            };
            let block_bars = MoBlocks {
                aa: get(Field::Aa),
                ca: get(Field::Ca),
                va: get(Field::Va),
                cv: get(Field::Cv),
                vc: part(&shared[Field::Vc as usize], 0, 0),
            };
            mo_blocks_adjoint(
                gpu,
                &whole_core,
                &block_bars,
                &get(Field::Cc),
                &get(Field::Vvd),
                (lambda, 0),
            )?;
        }

        // 7. h̄ and each Λ_L symmetrized.
        symmetrize(gpu, h_bar, (m, 1), scratch)?;
        match lambda {
            LambdaAt::Device(mut lambda) => symmetrize(gpu, &mut lambda, (m, q), scratch)?,
            LambdaAt::Host(lambda) => symmetrize_host(lambda, (m, q)),
        }
        Ok((gamma_bar, weight_bars))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pairs_are_every_ordered_pair_off_the_diagonal_in_row_major_order() {
        let pairs: Vec<(usize, usize)> = off_diagonal(3).collect();
        assert_eq!(pairs, [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]);
        for (k, (bra, ket)) in pairs.into_iter().enumerate() {
            assert_eq!(bra * 2 + ket - usize::from(ket > bra), k);
        }
    }

    #[test]
    fn the_traces_are_the_builders() {
        assert_eq!(trace_spec(Field::Dm2), "pqrstt->pqrs");
        assert_eq!(trace_spec(Field::Dm1), "pqrr->pq");
    }
}
