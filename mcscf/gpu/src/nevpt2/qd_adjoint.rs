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
//! # The uniform perturber space
//!
//! Under `perturbers = "uniform"` (`docs/nevpt2.md`, "The uniform
//! perturber space") a class's off-root Dyall block reads every ordered
//! pair's transition f3ca and f3ac, and the solve the model-space h
//! whole. The forward is the builders as above, then [`uniform_f3s`],
//! the energy step's: (I, J), I < J, by `trans_rdm3_f3` and (J, I) by the
//! f3 reversal from them, over the shared (tu|vw) and (I, J)'s dm3
//! ([`QdBuilt::uniform_pairs`] the walk's inputs). **h_rs is ⟨c_r|H|c_s⟩
//! less the core energy** every root shares, which the solve's h less its
//! mean diagonal drops, over pair (r, s)'s entry ([`active_hamiltonian`]):
//! at the CASCI roots diag(E), the energy step's, to the CI's residual,
//! and off them h's frame turns with the roots', so the QD eigenvalues
//! hold under a rotation of the roots at fixed orbitals. h̄ whole reaches
//! (h, B, c) through the same arrays as every other bar: onto the shared
//! h1eff's and h2e's bars and each pair's dm1's and dm2's
//! ([`pc_effective_hamiltonian_uniform_adjoint`]).
//!
//! **The reverse** ([`qd_adjoint_uniform_streamed`]) holds, through the
//! walk, every ordered pair's f3s and one bar set a pair, h1eff, h2e,
//! dm1, dm2, dm3, f3ca and f3ac, which the walk adds onto in place of the
//! hand-off, and every other root's h1eff and h2e bars, all summed onto
//! the shared ones after it. Then
//! each unordered pair I < J is folded: both orders' dm1 and dm2 bars
//! into their dm3's by the traces' adjoint, (J, I)'s f3 bars by
//! [`reversed_f3_adjoint`] onto (I, J)'s dm3, f3ca and f3ac bars and
//! (tu|vw)'s, (J, I)'s dm3 bar reversed onto (I, J)'s, and (I, J)'s three
//! by `fb_ci::rdm::trans_rdm3_f3_adjoint` onto ȳ_I, ȳ_J and (tu|vw)'s
//! bar, which goes onto h2e's before the builders run backwards as above;
//! the fold past the traces is [`uniform_pair_fold`], a pair at a time.
//! Only the streamed form is built: at L-RSB's
//! CAS(12,12) SA-3 the resident one would hold Λ (`n_aux n_mo²`, 5.4 GiB)
//! and B_cv and B_vc whole on gpu0 beside the uniform solve's scratch,
//! over the card's cap (`docs/measured/nevpt2.md`, the uniform space's
//! entry).

use std::cell::Cell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{
    Parity, rdm3, rdm3_adjoint, rdm3_adjoint_scratch_len, rdm3_scratch_len, trans_rdm3,
    trans_rdm3_adjoint, trans_rdm3_f3, trans_rdm3_f3_adjoint,
};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{
    BMo, BUILDS, Build, Built, Dims, Field, From, Functional, Holds, LambdaAt, LambdaMo, Shape,
    WalkOnto, builders_backward, capped, frame_bars, frame_streamed, lent, other_target, put, read,
    runs_forward, source, split, terms, tile_of, whole,
};
use super::integrals::{
    BHost, BlockSource, LambdaRows, LambdaTarget, MoBlocks, Streamed, StreamedBars,
};
use super::intermediates::{
    F3AC_REVERSED, F3CA_REVERSED, Op, einsum, quadratic, reversed_f3, reversed_f3_scratch,
};
use super::pc;
use super::pc_adjoint::uniform_class_adjoint;
use super::sc::{Batch, Class, EnergyInputs};
use super::sc_adjoint::{EnergyBars, einsum_adjoint, einsum_adjoint_scratch, transition_len};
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
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::arrays_len;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 2, virt: 5 },
///     frozen: 0,
///     electrons: 2,
///     tile_bytes: TILE_BYTES,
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
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::{arrays_len, streamed_lens};
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 2, virt: 5 },
///     frozen: 1,
///     electrons: 2,
///     tile_bytes: TILE_BYTES,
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

/// The hand-off's doubles over `f`'s active orbitals and `n_det`
/// determinants: dm2's and dm3's bars, then [`handoff_work`]'s.
fn handoff_len(f: &Functional, n_det: usize) -> Result<usize> {
    let a = f.counts.act;
    Ok(a.pow(4) + a.pow(6) + handoff_work(f, n_det)?)
}

/// The hand-off's doubles past the bars it folds: the bra's and the
/// ket's, and the more of the traces' adjoints' and `trans_rdm3_adjoint`'s
/// at a tile of every determinant, capped as
/// [`Functional::adjoint_scratch`]'s, that tile [`handoff_tile`]'s.
fn handoff_work(f: &Functional, n_det: usize) -> Result<usize> {
    Ok(2 * n_det + handoff_tile(f, n_det)?)
}

/// The doubles of the hand-off's tile: the more of the traces' adjoints'
/// and `trans_rdm3_adjoint`'s at a tile of every determinant, capped.
fn handoff_tile(f: &Functional, n_det: usize) -> Result<usize> {
    let a = f.counts.act;
    let tile = capped(f.tile_bytes, n_det, |w| {
        rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, false)
    });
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
/// [`Functional::streamed_scratch`]'s at `parity`) and of `rdm3_adjoint`'s
/// with its two outputs at `parity`, at a tile of `width` determinants of
/// `n_det`, capped as [`Functional::adjoint_scratch`]'s: a build's check
/// at the parity it declares, and the plan's at the one its caller will.
fn own_scratch(
    f: &Functional,
    n_det: usize,
    width: usize,
    (streamed, parity): (bool, Parity),
) -> Result<usize> {
    let a = f.counts.act;
    let (adjoint, _) = match streamed {
        true => f.streamed_scratch(width, parity)?,
        false => f.adjoint_scratch(width)?,
    };
    let tile = capped(f.tile_bytes, width, |w| {
        rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
    });
    Ok(adjoint.max(n_det + a.pow(4) + tile))
}

/// The `(device, pinned)` doubles of scratch [`qd_adjoint`] takes over
/// CI vectors of `n_det` determinants, the walk's `walk` beside it: the
/// hand-off, held through the walk, and then the more of the walk's, the
/// forward's ([`Functional::builders_scratch`]) and the reverse's (the
/// builders' adjoints and `rdm3_adjoint`'s with its two outputs), each at
/// a tile of every determinant capped at the tile cap, never under one
/// determinant's, and unfolded, as its callers declare no parity; pinned,
/// the more of the walk's and [`Functional::adjoint_scratch`]'s.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::adjoint_scratch;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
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
        .max(own_scratch(f, n_det, n_det, (false, Parity::None))?);
    Ok((handoff_len(f, n_det)? + rest, walk.1.max(pinned)))
}

/// [`adjoint_scratch`] over the streamed builders ([`qd_adjoint_streamed`],
/// or [`qd_adjoint_streamed_seeds`] over `seeds` seeds) at `roots` roots,
/// each declared `parity`: the forward's and the builders' adjoints'
/// [`Functional::streamed_scratch`]'s at `parity`, and a root's
/// `rdm3_adjoint` there, in place of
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
/// use fb_ci::rdm::Parity;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::streamed_scratch;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let none = Parity::None;
/// let (device, pinned) = streamed_scratch(&f, 2, 1, (36, none), (1000, 7)).unwrap();
/// let held = 2 * (4 * 4 + 4usize.pow(4) + 4usize.pow(6));
/// assert!(device >= held + 1000 && pinned >= 7);
/// assert!(device >= f.streamed_scratch(36, none).unwrap().0);
/// // Two seeds hold each seed's pairs.
/// let (two, _) = streamed_scratch(&f, 2, 2, (36, none), (1 << 20, 7)).unwrap();
/// assert_eq!(two, 2 * held + (1 << 20));
/// // One root holds no pair: the walk's room alone, past the reverse's.
/// let (one, _) = streamed_scratch(&f, 1, 1, (36, none), (1 << 20, 7)).unwrap();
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
    (n_det, parity): (usize, Parity),
    walk: (usize, usize),
) -> Result<(usize, usize)> {
    let a = f.counts.act;
    let (forward, pinned) = f.streamed_scratch(n_det, parity)?;
    let own = own_scratch(f, n_det, n_det, (true, parity))?;
    let walked = seeds * held_len(a, roots) + walk.0.max(handoff_work(f, n_det)?);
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
/// reversal of the QD energy (`super::state`), its adjoint and its tangent.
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
pub(super) fn reverse_dm3_onto(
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

/// The tangent of [`reversed_f3`] at (I, J)'s `eri` and dm3 along
/// `dot`, the directions of `eri`, dm3, f3ca and f3ac in that order: (J,
/// I)'s f3ca and f3ac moved, into `to`, on `gpu`'s stream. The map is
/// linear in the f3s and bilinear in `eri` and dm3, so each of its rows
/// is summed once per operand, that operand's direction in its place and
/// the point's in the others'; the f3s at the point are not read.
/// `delta` is the `n_act²` identity; `scratch` holds
/// [`reversed_f3_scratch`]'s doubles, the forward's rows'. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under its need; a zero's, a permute's or
/// a gemm's failure.
#[debug_requires(
    eq!(eri.len(), n_act.pow(4)) && eq!(delta.len(), n_act.pow(2)) && eq!(dm3.len(), n_act.pow(6)),
    "eri is n_act⁴, delta n_act² and dm3 n_act⁶"
)]
#[debug_requires(
    eq!(dot.0.len(), n_act.pow(4))
        && eq!(dot.1.len(), n_act.pow(6))
        && eq!(dot.2.len(), n_act.pow(6))
        && eq!(dot.3.len(), n_act.pow(6))
        && eq!(to.0.len(), n_act.pow(6))
        && eq!(to.1.len(), n_act.pow(6)),
    "eri's direction is n_act⁴, the rest and the reversals' n_act⁶"
)]
#[allow(
    clippy::type_complexity,
    reason = "the four inputs' directions beside the two outputs"
)]
#[track_caller]
pub fn reversed_f3_tangent<T: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n_act: usize,
    (eri, delta): (Part<'_, f64>, Part<'_, f64>),
    dm3: Part<'_, f64>,
    dot: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    to: (&mut T, &mut T),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = reversed_f3_scratch(n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 f3 reversal's tangent: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let all = [n_act; 6];
    for (rows, out) in [(F3CA_REVERSED, &mut *to.0), (F3AC_REVERSED, &mut *to.1)] {
        gpu.stream().zero(out)?;
        for &(spec, ops, alpha) in rows {
            for (k, &moved) in ops.iter().enumerate() {
                if moved == Op::Delta {
                    continue;
                }
                let operands = ops
                    .iter()
                    .enumerate()
                    .map(|(j, &op)| match (op, j == k) {
                        (Op::Delta, _) => Ok((delta, &all[..2])),
                        (Op::H2e, false) => Ok((eri, &all[..4])),
                        (Op::H2e, true) => Ok((dot.0, &all[..4])),
                        (Op::Dm3, false) => Ok((dm3, &all[..])),
                        (Op::Dm3, true) => Ok((dot.1, &all[..])),
                        (Op::F3ca, true) => Ok((dot.2, &all[..])),
                        (Op::F3ac, true) => Ok((dot.3, &all[..])),
                        _ => Err(Error::config(format!(
                            "nevpt2 f3 reversal's tangent: {spec} reads {op:?} at the point"
                        ))),
                    })
                    .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
                einsum(
                    gpu,
                    spec,
                    &operands,
                    Some(delta),
                    alpha,
                    (&mut *out, &all[..]),
                    scratch,
                )?;
            }
        }
    }
    Ok(())
}

/// The adjoint of [`reversed_f3`] at (I, J)'s `eri` and dm3: the bars
/// `bar` of (J, I)'s f3ca and f3ac carried onto `onto`, the bars of
/// (I, J)'s `eri`, dm3, f3ca and f3ac in that order, each added to, raw
/// (`eri`'s unsymmetrized), on `gpu`'s stream. Each row's bar goes onto
/// each of its operands but δ by the einsum's adjoint; the f3s at the
/// point are not read. `delta` is the `n_act²` identity; `scratch` holds
/// [`reversed_f3_adjoint_scratch`]'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under its need; a zero's, a permute's or
/// a gemm's failure.
#[debug_requires(
    eq!(eri.len(), n_act.pow(4)) && eq!(delta.len(), n_act.pow(2)) && eq!(dm3.len(), n_act.pow(6)),
    "eri is n_act⁴, delta n_act² and dm3 n_act⁶"
)]
#[debug_requires(
    eq!(bar.0.len(), n_act.pow(6))
        && eq!(bar.1.len(), n_act.pow(6))
        && eq!(onto.0.len(), n_act.pow(4))
        && eq!(onto.1.len(), n_act.pow(6))
        && eq!(onto.2.len(), n_act.pow(6))
        && eq!(onto.3.len(), n_act.pow(6)),
    "the reversals' bars are n_act⁶, eri's n_act⁴ and the rest n_act⁶"
)]
#[allow(
    clippy::type_complexity,
    reason = "the two outputs' bars beside the four inputs'"
)]
#[track_caller]
pub fn reversed_f3_adjoint<T: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n_act: usize,
    (eri, delta): (Part<'_, f64>, Part<'_, f64>),
    dm3: Part<'_, f64>,
    bar: (Part<'_, f64>, Part<'_, f64>),
    onto: (&mut T, &mut T, &mut T, &mut T),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = reversed_f3_adjoint_scratch(n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 f3 reversal's adjoint: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let all = [n_act; 6];
    let (eri_bar, dm3_bar, f3ca_bar, f3ac_bar) = onto;
    for (rows, out_bar) in [(F3CA_REVERSED, bar.0), (F3AC_REVERSED, bar.1)] {
        for &(spec, ops, alpha) in rows {
            // An f3 is the one operand of its row: its bar's adjoint reads
            // its extents alone, which dm3's are.
            let operands = ops
                .iter()
                .map(|&op| match op {
                    Op::Delta => Ok((delta, &all[..2])),
                    Op::H2e => Ok((eri, &all[..4])),
                    Op::Dm3 => Ok((dm3, &all[..])),
                    Op::F3ca | Op::F3ac if ops.len() == 1 => Ok((dm3, &all[..])),
                    _ => Err(Error::config(format!(
                        "nevpt2 f3 reversal's adjoint: {spec} reads {op:?} beside another"
                    ))),
                })
                .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
            for (k, &op) in ops.iter().enumerate() {
                let to = match op {
                    Op::H2e => &mut *eri_bar,
                    Op::Dm3 => &mut *dm3_bar,
                    Op::F3ca => &mut *f3ca_bar,
                    Op::F3ac => &mut *f3ac_bar,
                    _ => continue,
                };
                einsum_adjoint(
                    gpu,
                    spec,
                    &operands,
                    k,
                    to,
                    (out_bar, &all[..]),
                    delta,
                    alpha,
                    scratch,
                )?;
            }
        }
    }
    Ok(())
}

/// The doubles of scratch [`reversed_f3_adjoint`] takes over `n_act`
/// active orbitals: the most any of its rows' adjoints takes, onto any
/// operand.
///
/// # Errors
/// A row whose adjoint the lowering refuses, `InvalidConfig`: none of the
/// tables' is.
pub fn reversed_f3_adjoint_scratch(n_act: usize) -> Result<usize> {
    let all = [n_act; 6];
    F3CA_REVERSED
        .iter()
        .chain(F3AC_REVERSED)
        .try_fold(0, |most, &(spec, ops, _)| {
            let (ins, out) = super::intermediates::terms(spec)?;
            let dims: Vec<&[usize]> = ins.iter().map(|t| &all[..t.len()]).collect();
            ops.iter()
                .enumerate()
                .filter(|&(_, &op)| op != Op::Delta)
                .try_fold(most, |most, (k, _)| {
                    Ok(most.max(einsum_adjoint_scratch(spec, &dims, k, &all[..out.len()])?))
                })
        })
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

    /// [`Self::pairs`] under the uniform perturber space (the module's
    /// "The uniform perturber space"): each transition entry's f3ca and
    /// f3ac its pair's, from `f3s` as [`uniform_f3s`] writes them.
    #[must_use]
    pub fn uniform_pairs<'s>(&'s self, f3s: &'s impl DeviceSlice<f64>) -> Vec<EnergyInputs<'s>> {
        let (n, a6) = (self.roots, self.built.shape.a.pow(6));
        let mut pairs = self.pairs();
        for (p, (bra, ket)) in off_diagonal(n).enumerate() {
            let entry = &mut pairs[bra * n + ket];
            entry.f3ca = part(f3s, 2 * p * a6, a6);
            entry.f3ac = part(f3s, (2 * p + 1) * a6, a6);
        }
        pairs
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
            true => f.streamed_scratch(1, parity)?,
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
            shared_scope.end([gpu.stream()])?;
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
                    &mut tile_of(f.tile_bytes, scratch, n_det, |w| {
                        rdm3_scratch_len(a, n_det, w, parity)
                    }),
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
            own_scope.end([gpu.stream()])?;
            // Each ordered pair's transition RDMs: a pair (J, I) with
            // J > I its (I, J)'s dm3 reversed where the scratch holds the
            // reversal's a⁶, else built; the traces of either.
            let pairs_scope = scope!("transition rdms");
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
                        &mut tile_of(f.tile_bytes, scratch, n_det, |w| {
                            rdm3_scratch_len(a, n_det, w, parity)
                        }),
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
            pairs_scope.end([gpu.stream()])?;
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
        (h_bar, LambdaAt::Rows(lambda.into()), y),
        host,
        scratch,
    )
}

/// [`qd_adjoint`] at several W̄ in one walk: the builders once,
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
        (integrals.0, Some(integrals.1.into())),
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
            (
                part_mut(h, 0, hl),
                LambdaAt::Rows(LambdaRows::from(&mut **l)),
                part_mut(y, 0, yl),
            )
        })
        .collect();
    let got = adjoint_in_seeds(
        gpu,
        f,
        weights,
        (integrals.0, Some(integrals.1.into())),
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
/// and the second end onto Λ's rows, flushed after the walk. `lambda` is
/// Λ by its rows, as [`super::adjoint::sc_adjoint_streamed`]'s. The
/// table's terms over B_cv and B_cc run backwards first, a run
/// of the whole core's rows at a time, their bars on the run's B_cv and
/// B_cc added onto Λ's rows; then everything is
/// [`qd_adjoint_rows`]', B_cc's diagonal's bar added onto Λ's. Each transition pair's bars are held as the walk hands them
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
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux)
        && le!(lambda.len(), b.as_ref().map_or(0, |h| h.len())),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(
    eq!(stage.0.len(), 4 * super::integrals::streamed_scratch(&f.counts, f.tile_bytes))
        && le!(super::integrals::streamed_scratch(&f.counts, f.tile_bytes), stage.1[0].as_ref().map_or(0, |h| h.len()))
        && le!(super::integrals::streamed_scratch(&f.counts, f.tile_bytes), stage.1[1].as_ref().map_or(0, |h| h.len())),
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
    (h_mo, b): (Part<'_, f64>, &mut Option<H>),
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
    (h_bar, mut lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        impl LambdaMo,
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
        (h_mo, None),
        strings,
        (vectors, parity),
        |qd, source, bars, onto, handoff, host, scratch| match (onto, source) {
            (WalkOnto::Streamed(target), Some(source)) => {
                walk(qd, source, bars, target, handoff, host, scratch)
            }
            _ => Err(other_target()),
        },
        buffers,
        (h_bar, lambda.at(), y),
        host,
        Some((stage.0, stage.1, b)),
        scratch,
        None,
    )
}

/// [`qd_adjoint_streamed`] at several W̄ in one walk, as
/// [`qd_adjoint_rows_seeds`] is [`qd_adjoint_rows`]: the streamed
/// builders once, then `walk` over every seed, handed the [`Streamed`]
/// source, each seed's bar sets and [`StreamedBars`] target, one a seed,
/// and the seeded hand-off; then each seed's builders backwards onto its
/// own h̄, Λ (by its rows) and ȳ (`outs`). Each of `stage`'s two bar slots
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
    le!(f.n_mo() * f.n_mo() * f.counts.aux, b.as_ref().map_or(0, |h| h.len())),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(stage.0.len(), 4 * super::integrals::streamed_scratch(&f.counts, f.tile_bytes))
        && le!(super::integrals::streamed_scratch(&f.counts, f.tile_bytes), stage.1[0].as_ref().map_or(0, |h| h.len()))
        && le!(super::integrals::streamed_scratch(&f.counts, f.tile_bytes), stage.1[1].as_ref().map_or(0, |h| h.len())),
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
pub fn qd_adjoint_streamed_seeds<H, T: Clone, L: LambdaMo>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b): (Part<'_, f64>, &mut Option<H>),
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
    outs: &mut [(PartMut<'_, f64>, L, PartMut<'_, f64>)],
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
            (part_mut(h, 0, hl), l.at(), part_mut(y, 0, yl))
        })
        .collect();
    let got = adjoint_in_seeds(
        gpu,
        f,
        weights,
        (h_mo, None),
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
        Some((stage.0, stage.1, b)),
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
        (integrals.0, Some(integrals.1.into())),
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
    integrals: (Part<'_, f64>, Option<BMo<'_>>),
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
    stage: Option<Stage<'_, '_, H>>,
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

/// [`adjoint_in`] over several seeds, one walk: the builders once,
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
    (h_mo, b_in): (Part<'_, f64>, Option<BMo<'_>>),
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
    stage: Option<Stage<'_, '_, H>>,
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
    if let Some((slots, ..)) = &stage {
        let c = &f.counts;
        let (sub, row) = (slots.len() / 4 / k, c.aux * c.core.max(c.virt));
        if sub < row {
            return Err(Error::config(format!(
                "nevpt2 QD streamed adjoint: {k} seeds' bar sub-slots of {sub} doubles, under \
                 one row of B_cv's or B_vc's {row}"
            )));
        }
    }
    if streamed && !matches!(outs[0].1, LambdaAt::Rows(_)) {
        return Err(Error::config(
            "nevpt2 QD streamed adjoint: Λ is whole on gpu0, not by its rows",
        ));
    }
    let b_len = f.counts.aux * f.n_mo() * f.n_mo();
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
            let (need, pinned) = streamed_scratch(f, n, k, (1, parity), (0, 0))?;
            let need = need
                .max(own_scratch(f, n_det, 1, (true, parity))?)
                .max(held + handoff_work(f, n_det)?);
            (held, (need, pinned))
        }
        false => {
            let handoff = handoff_len(f, n_det)?;
            let (need, pinned) = adjoint_scratch(f, 1, (0, 0))?;
            let need = need.max(handoff + own_scratch(f, n_det, 1, (false, parity))?);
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
            LambdaAt::Rows(lambda) if streamed => lambda.zero(gpu, f.n_mo() * f.counts.aux)?,
            LambdaAt::Rows(_) => {}
        }
        stream.zero(y)?;
    }
    let mut bars = part_mut(bars, 0, k * bars_len);
    stream.zero(&mut bars)?;
    let qd = match forward {
        Some(epsilon) => held(f, streamed, n, arrays, epsilon)?,
        None => {
            let _builders = scope!("qd builders");
            let b_mo = match (b_in, &stage) {
                (Some(b_mo), _) => b_mo,
                (None, Some((_, _, b))) => BMo::Host(lent(b, b_len)?),
                (None, None) => return Err(Error::config("nevpt2 QD adjoint: no B")),
            };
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
        parity,
        qd: &qd,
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
    /// The roots' swap parity, as `rdm3` was given it.
    parity: Parity,
    qd: &'r QdBuilt<'a>,
}

/// A streamed reverse's stage: four device slots, the two pinned ends, and
/// B's pinned host end, B over every orbital from its head, which the
/// walk's fetches hand to their copies by value.
pub(super) type Stage<'s, 'p, H> = (
    &'s mut PartMut<'p, f64>,
    [&'s mut Option<H>; 2],
    &'s mut Option<H>,
);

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
        (host, mut stage): (&mut Option<H>, Option<Stage<'_, '_, H>>),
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
            parity,
            qd,
            ..
        } = *self;
        let s = qd.built.shape;
        let streamed = stage.is_some();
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
                    LambdaAt::Rows(_) => {
                        blocks_of.push(frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]));
                    }
                }
            }
            let (mut pass, mut work) = split_at_mut(scratch, handoff);
            // A pair's bars folded onto ȳ_bra and ȳ_ket: dm1's and dm2's
            // into dm3's (`t2`, `t3`, copies), then dm3's by
            // `trans_rdm3_adjoint`, over `room`'s two vectors and one tile.
            let tile_len = handoff_tile(f, n_det)?;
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
                    (parity, parity),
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
                    let handoff = scope!("hand-off");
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
                        return handoff.end([gpu.stream()]);
                    }
                    let (mut t2, mut rest) = split_at_mut(&mut pass, n4);
                    let (mut t3, mut room) = split_at_mut(&mut rest, n6);
                    gpu.stream().copy_device(&mut t2, &dm2_b)?;
                    gpu.stream().copy_device(&mut t3, &dm3_b)?;
                    traced((bra, ket), dm1_b, (&mut t2, &mut t3), &mut room)?;
                    folded(seed, (bra, ket), &t3, &mut room)?;
                    handoff.end([gpu.stream()])
                };
            let walk_scope = scope!("qd walk backwards");
            let mut sets: Vec<&mut [EnergyBars<'_>]> =
                sets.iter_mut().map(Vec::as_mut_slice).collect();
            let got = match &mut stage {
                Some((slots, [end, bars_end], b)) => {
                    // Each bar slot carved into k sub-slots, seed i's the
                    // i-th of each; the source's runs capped at one.
                    let slot = slots.len() / 4;
                    let sub = slot / k;
                    let (mut from, onto) = split_at_mut(*slots, 2 * slot);
                    let source = source(&s, &qd.built, BHost::Owned(&mut **b), &mut from, end)
                        .runs_within(sub);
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
                                let LambdaAt::Rows(lambda) = lambda else {
                                    return Err(other_target());
                                };
                                targets.push(frame_streamed(
                                    &s,
                                    resident,
                                    [whole(cv), whole(vc)],
                                    lambda.reborrow(),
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
            walk_scope.end([gpu.stream()])?;
            // Streamed, the held pairs folded in the walk's room, in order:
            // each pair's traces, then (J, I)'s dm3 bar reversed onto
            // (I, J)'s where the room holds the reversal's a⁶, so the two
            // take one `trans_rdm3_adjoint` ([`reversed`]).
            let fold = scope!("hand-off");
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
            fold.end([gpu.stream()])?;
            got
        };

        // Each seed's builders backwards, in turn (#4348: B2 shares
        // `rdm3_adjoint`'s gathers), B home again from the walk's fetches.
        let b_len = f.counts.aux * f.n_mo() * f.n_mo();
        let b_host = match &stage {
            Some((_, _, b)) => Some(lent(b, b_len)?),
            None => None,
        };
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
                (vectors, b_host),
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
    fn back<H, S>(
        &self,
        (shared, own): (&mut [PartMut<'_, f64>; 27], &mut [PartMut<'_, f64>]),
        (e_core, e_virt): (Vec<f64>, Vec<f64>),
        (h_bar, lambda, y): (&mut PartMut<'_, f64>, LambdaAt<'_>, &mut PartMut<'_, f64>),
        (vectors, b_host): (&impl DeviceSlice<f64>, Option<&[f64]>),
        host: &mut Option<H>,
        scratch: &mut S,
    ) -> Result<(Vec<f64>, Vec<f64>)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        S: DeviceSliceMut<f64>,
    {
        let Reverse {
            gpu,
            f,
            weights,
            strings,
            n_det,
            parity,
            qd,
        } = *self;
        let a = qd.built.shape.a;
        let (n2, n4, n6) = (a * a, a.pow(4), a.pow(6));
        let per_electron = 1.0 / f.electrons as f64;
        let vector = |r: usize| part(vectors, r * n_det, n_det);
        let delta = qd.built.get(Field::DeltaA);
        let _builders = scope!("builders backwards");
        // The traces are each root's own: γ̄_SA collects in the shared dm1
        // bar, and the roots' own take it.
        let rdms = |shared: &mut [PartMut<'_, f64>; 27],
                    host: &mut Option<H>,
                    scratch: &mut S|
         -> Result<(Vec<f64>, Vec<f64>)> {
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

            // Each root's own: w_r γ̄_SA onto its dm1 bar, the traces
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
                    (&vector(r), parity),
                    &qd.built.get(Field::Eri),
                    &part(dm3_b, 0, n6),
                    // The root's own dm3, the forward's: read, not summed again.
                    Some((part(f3ca_b, 0, n6), part(f3ac_b, 0, n6), Some(qd.own(r, 2)))),
                    &mut y_r,
                    &mut eri_r,
                    &mut tile_of(f.tile_bytes, &mut tile, n_det, |w| {
                        rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
                    }),
                )?;
                add(gpu, &y_r, &mut part_mut(y, r * n_det, n_det))?;
                add(gpu, &eri_r, &mut shared[Field::Eri as usize])?;
            }
            own_scope.end([gpu.stream()])?;
            Ok((gamma_bar, weight_bars))
        };
        builders_backward(
            gpu,
            f,
            (&qd.built, b_host),
            shared,
            (e_core, e_virt),
            (&[Field::Dm1, Field::Dm2], rdms),
            (h_bar, lambda),
            host,
            scratch,
        )
    }
}

/// The doubles of every ordered pair's transition f3ca and f3ac over `a`
/// active orbitals and `roots` roots, [`uniform_f3s`]' output.
fn pairs_f3s_len(a: usize, roots: usize) -> usize {
    roots * roots.saturating_sub(1) * 2 * a.pow(6)
}

/// The doubles of one ordered pair's bars under the uniform space: its
/// h1eff's and h2e's, which a pair's walk adds onto, and its dm1's, dm2's,
/// dm3's, f3ca's and f3ac's.
fn uniform_pair_len(a: usize) -> usize {
    2 * (a * a + a.pow(4)) + 3 * a.pow(6)
}

/// The front of [`qd_adjoint_uniform_streamed`]'s scratch, held through
/// its walk: the pairs' share of ȳ, their f3s, their bars, every root's
/// but the first's h1eff and h2e bars, and the integrals' bar they
/// collect.
fn uniform_front(a: usize, roots: usize, n_det: usize) -> usize {
    let pairs = roots * roots.saturating_sub(1);
    let others = roots.saturating_sub(1) * (a * a + a.pow(4));
    roots * n_det + pairs_f3s_len(a, roots) + pairs * uniform_pair_len(a) + others + a.pow(4)
}

/// The doubles of [`uniform_f3s`]' scratch over `n_det` determinants at
/// `parity`, a tile under `f`'s cap: a pair's dm1, dm2 and dm3, which it
/// drops, beside `trans_rdm3_f3`'s tile, or the f3 reversal's.
///
/// # Errors
/// `InvalidConfig` for an f3 reversal row the lowering refuses: none of
/// the tables' is.
fn uniform_f3s_scratch(f: &Functional, n_det: usize, parity: Parity) -> Result<usize> {
    let a = f.counts.act;
    let tile = capped(f.tile_bytes, n_det, |w| {
        rdm3_scratch_len(a, n_det, w, parity)
    });
    Ok((a * a + a.pow(4) + a.pow(6) + tile).max(reversed_f3_scratch(a)?))
}

/// The doubles of the pairs' fold after the uniform walk over `n_det`
/// determinants at `parity`: the more of the traces' adjoints' and
/// [`uniform_pair_fold_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a trace's or an f3 reversal row's adjoint the
/// lowering refuses.
fn uniform_fold_scratch(f: &Functional, n_det: usize, parity: Parity) -> Result<usize> {
    Ok(trace_scratch(f.counts.act)?.max(uniform_pair_fold_scratch(f, n_det, parity)?))
}

/// The doubles of scratch [`uniform_pair_fold`] takes over `n_det`
/// determinants at `parity`: the more of the f3 reversal's adjoint's, the
/// dm3 reversal's `n_act⁶` and, beside the bra's, the ket's and the
/// integrals' bars, `trans_rdm3_f3_adjoint`'s tile under `f`'s cap.
///
/// ```
/// use fb_ci::rdm::Parity;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::uniform_pair_fold_scratch;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let need = uniform_pair_fold_scratch(&f, 36, Parity::None).unwrap();
/// assert!(need >= 4usize.pow(6) && need >= 2 * 36 + 4usize.pow(4));
/// ```
///
/// # Errors
/// `InvalidConfig` for an f3 reversal row's adjoint the lowering refuses:
/// none of the tables' is.
pub fn uniform_pair_fold_scratch(f: &Functional, n_det: usize, parity: Parity) -> Result<usize> {
    let a = f.counts.act;
    let tile = capped(f.tile_bytes, n_det, |w| {
        rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
    });
    Ok((2 * n_det + a.pow(4) + tile)
        .max(a.pow(6))
        .max(reversed_f3_adjoint_scratch(a)?))
}

/// One unordered pair I < J of the uniform reverse folded onto its roots
/// and the integrals (the module's "The uniform perturber space"), its
/// pairs' dm1 and dm2 bars already in their dm3's: (J, I)'s f3 bars
/// `theirs.1` and `theirs.2` by [`reversed_f3_adjoint`] at `eri` and
/// (I, J)'s transition `dm3` onto `mine` (dm3, f3ca, f3ac) and `onto.2`,
/// (J, I)'s dm3 bar `theirs.0` reversed onto `mine`'s, then `mine` by
/// `trans_rdm3_f3_adjoint` at `vectors` (c_I, c_J, of the swap `parity`)
/// onto `onto.0`, `onto.1` and `onto.2`, (tu|vw)'s bar raw. `onto` is
/// added to; `mine` and `theirs.0` are consumed, and `scratch` holds
/// [`uniform_pair_fold_scratch`]'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `scratch` under its
/// need; the reversals' and `trans_rdm3_f3_adjoint`'s failures.
#[debug_requires(
    eq!(eri.len(), f.counts.act.pow(4))
        && eq!(delta.len(), f.counts.act.pow(2))
        && eq!(dm3.len(), f.counts.act.pow(6)),
    "eri is n_act⁴, delta n_act² and dm3 n_act⁶"
)]
#[debug_requires(
    mine.iter().all(|m| m.len() == f.counts.act.pow(6))
        && eq!(theirs.0.len(), f.counts.act.pow(6))
        && eq!(theirs.1.len(), f.counts.act.pow(6))
        && eq!(theirs.2.len(), f.counts.act.pow(6)),
    "both orders' bars are n_act⁶"
)]
#[debug_requires(
    eq!(onto.0.len(), vectors.0.0.len())
        && eq!(onto.1.len(), vectors.0.1.len())
        && eq!(onto.2.len(), f.counts.act.pow(4)),
    "the vectors' bars are theirs and (tu|vw)'s n_act⁴"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the strings, the vectors, the point, both orders' bars, the three outputs and the work"
)]
#[allow(
    clippy::type_complexity,
    reason = "(J, I)'s consumed dm3 bar beside its two read f3 bars, and the three outputs"
)]
#[track_caller]
pub fn uniform_pair_fold(
    gpu: &GpuResources,
    f: &Functional,
    strings: (&DeviceStringSet, &DeviceStringSet),
    vectors: ((Part<'_, f64>, Part<'_, f64>), Parity),
    (eri, delta, dm3): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    mine: [&mut PartMut<'_, f64>; 3],
    theirs: (&mut PartMut<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    onto: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    let ((bra, ket), parity) = vectors;
    let a = f.counts.act;
    let (a4, a6) = (a.pow(4), a.pow(6));
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let need = uniform_pair_fold_scratch(f, n_det, parity)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 uniform pair fold: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let [m3, mca, mac] = mine;
    let (o3, oca, oac) = theirs;
    let (bra_out, ket_out, eri_out) = onto;
    {
        let mut eri_bar = part_mut(eri_out, 0, a4);
        reversed_f3_adjoint(
            gpu,
            a,
            (eri, delta),
            dm3,
            (oca, oac),
            (
                &mut eri_bar,
                &mut whole(m3),
                &mut whole(mca),
                &mut whole(mac),
            ),
            scratch,
        )?;
    }
    {
        let mut tmp = part_mut(scratch, 0, a6);
        reverse_dm3_onto(gpu, a, o3, &mut tmp, m3)?;
    }
    let (mut bra_bar, mut rest) = split_at_mut(scratch, n_det);
    let (mut ket_bar, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut eri_one, mut tile) = split_at_mut(&mut rest, a4);
    trans_rdm3_f3_adjoint(
        gpu,
        strings,
        (&bra, &ket),
        (parity, parity),
        &eri,
        &*m3,
        (part(mca, 0, a6), part(mac, 0, a6), Some(dm3)),
        (&mut bra_bar, &mut ket_bar),
        &mut eri_one,
        &mut tile_of(f.tile_bytes, &mut tile, n_det, |w| {
            rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
        }),
    )?;
    add(gpu, &bra_bar, bra_out)?;
    add(gpu, &ket_bar, ket_out)?;
    add(gpu, &eri_one, eri_out)
}

/// The `(device, pinned)` doubles of scratch [`qd_adjoint_uniform_streamed`]
/// takes over `roots` roots of `n_det` determinants at `parity`, the
/// uniform walk's `walk` beside it (`pc_adjoint::uniform_adjoint_scratch`'s):
/// its front, held through the walk, every ordered pair's f3s and their
/// bars, h1eff's and h2e's among them (`n (n − 1) (2 n_act² + 2 n_act⁴ +
/// 5 n_act⁶)`), every other root's h1eff and h2e bars, the pairs' share of
/// ȳ and the integrals' bar they collect, then [`streamed_scratch`]'s at one
/// seed, its walk's room the more of the walk's, the f3s' build and the
/// pairs' fold; pinned, the more of the walk's, [`streamed_scratch`]'s and
/// the model space's energies' read of h2e.
///
/// ```
/// use fb_ci::rdm::Parity;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::{streamed_scratch, uniform_streamed_scratch};
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let none = Parity::None;
/// let (device, pinned) = uniform_streamed_scratch(&f, 3, (36, none), (1 << 22, 7)).unwrap();
/// let (rest, _) = streamed_scratch(&f, 3, 1, (36, none), (1 << 22, 7)).unwrap();
/// // Six ordered pairs' f3s and bars, two roots' h1eff and h2e bars, three
/// // roots' vectors, (tu|vw)'s bar.
/// let a6 = 4usize.pow(6);
/// assert_eq!(device, rest + 6 * (2 * (16 + 256) + 5 * a6) + 2 * (16 + 256) + 3 * 36 + 256);
/// assert!(pinned >= 256);
/// ```
///
/// # Errors
/// [`streamed_scratch`]'s, and `InvalidConfig` for an f3 reversal row's
/// adjoint the lowering refuses.
pub fn uniform_streamed_scratch(
    f: &Functional,
    roots: usize,
    (n_det, parity): (usize, Parity),
    walk: (usize, usize),
) -> Result<(usize, usize)> {
    let a = f.counts.act;
    let room = walk
        .0
        .max(uniform_f3s_scratch(f, n_det, parity)?)
        .max(uniform_fold_scratch(f, n_det, parity)?);
    let (device, pinned) = streamed_scratch(f, roots, 1, (n_det, parity), (room, walk.1))?;
    Ok((
        uniform_front(a, roots, n_det) + device,
        pinned.max(a.pow(4)),
    ))
}

/// Every ordered pair's transition f3ca and f3ac over the roots `vectors`
/// (root r at `[r n_det, (r + 1) n_det)`, of the swap `parity`) into
/// `f3s`, pair after pair in [`QdBuilt::pairs`]' order without its
/// diagonal, over `qd`'s (tu|vw), the energy step's arithmetic
/// (`docs/nevpt2.md`, "The uniform perturber space"): (I, J), I < J, by
/// `trans_rdm3_f3`, its dm1, dm2 and dm3 dropped, and (J, I) by the f3
/// reversal from (I, J)'s, over `qd`'s dm3 of (I, J). `scratch` holds a
/// pair's dm1, dm2 and dm3 beside `trans_rdm3_f3`'s tile of one
/// determinant, and the reversal's. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `vectors` not one
/// vector a root or `f3s` under the pairs' `2 n (n − 1) n_act⁶`;
/// `trans_rdm3_f3`'s and the f3 reversal's.
#[track_caller]
pub fn uniform_f3s(
    gpu: &GpuResources,
    f: &Functional,
    qd: &QdBuilt<'_>,
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    f3s: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (a, n) = (qd.built.shape.a, qd.roots);
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    if vectors.len() != n * n_det || f3s.len() < pairs_f3s_len(a, n) {
        return Err(Error::config(format!(
            "nevpt2 uniform f3s: {n} roots take a vector of {n_det} determinants each and {} \
             doubles of f3s, and are given {} and {}",
            pairs_f3s_len(a, n),
            vectors.len(),
            f3s.len()
        )));
    }
    let vector = |r: usize| part(vectors, r * n_det, n_det);
    let (eri, delta) = (qd.built.get(Field::Eri), qd.built.get(Field::DeltaA));
    // (I, J)'s place among the ordered pairs, I < J: (J, I)'s mirror.
    let mirror = |bra: usize, ket: usize| ket * (n - 1) + bra - 1;
    for (p, (bra, ket)) in off_diagonal(n).enumerate() {
        let (before, mut from_p) = split_at_mut(f3s, 2 * p * a6);
        let (mut ca, mut rest) = split_at_mut(&mut from_p, a6);
        let mut ac = part_mut(&mut rest, 0, a6);
        if bra > ket {
            let at = mirror(bra, ket);
            let from = (
                qd.pair(ket, bra)[2],
                part(&before, 2 * at * a6, a6),
                part(&before, (2 * at + 1) * a6, a6),
            );
            reversed_f3(gpu, a, (eri, delta), from, (&mut ca, &mut ac), scratch)?;
        } else {
            let (mut j1, mut rest) = split_at_mut(scratch, a2);
            let (mut j2, mut rest) = split_at_mut(&mut rest, a4);
            let (mut j3, mut work) = split_at_mut(&mut rest, a6);
            trans_rdm3_f3(
                gpu,
                strings,
                (&vector(bra), &vector(ket)),
                (parity, parity),
                &eri,
                (&mut j1, &mut j2, &mut j3),
                (&mut ca, &mut ac),
                &mut tile_of(f.tile_bytes, &mut work, n_det, |w| {
                    rdm3_scratch_len(a, n_det, w, parity)
                }),
            )?;
        }
    }
    Ok(())
}

/// The model-space Hamiltonian over the n × n `pairs`, n × n row-major:
/// `h_rs = ½ (a_rs + a_sr)`, `a_rs = ⟨h1eff − ½ K, dm1⟩ + ½ ⟨(tu|vw),
/// dm2⟩` over pair (r, s)'s entry, `K_ps = Σ_k (pk|ks)` and dm2
/// `make_dm123`'s ⟨E_pq E_rs⟩, on the host through the host end:
/// ⟨c_r|H|c_s⟩ less the core energy every root shares, which the uniform
/// solve's h less its mean diagonal drops (`pc`'s "The uniform solve"),
/// symmetric to the bit. It waits on the stream.
///
/// # Errors
/// `InvalidConfig` for `pairs` not n × n for any n ≥ 1, or a host end
/// under `n_act⁴`; a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[track_caller]
pub fn active_hamiltonian<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    pairs: &[EnergyInputs<'_>],
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    let n = pairs.len().isqrt();
    let a4 = pairs.first().map_or(0, |p| p.h2e.len());
    let room = host.as_ref().map_or(0, |h| h.len());
    if n == 0 || n * n != pairs.len() || room < a4 {
        return Err(Error::config(format!(
            "nevpt2 uniform model space: {} pair inputs and a host end of {room} doubles, for n \
             × n and the {a4} of h2e",
            pairs.len()
        )));
    }
    let a = pairs[0].h1e.len().isqrt();
    let h1e = read(gpu, host, &pairs[0].h1e)?;
    let h2e = read(gpu, host, &pairs[0].h2e)?;
    let k = exchange(&h2e, a);
    let each: Vec<f64> = pairs
        .iter()
        .map(|pair| {
            let dm1 = read(gpu, host, &pair.dm1)?;
            let dm2 = read(gpu, host, &pair.dm2)?;
            let one: f64 = (h1e.iter().zip(&k))
                .zip(&dm1)
                .map(|((h, k), d)| (h - 0.5 * k) * d)
                .sum();
            // (tu|vw) = h2e[t, v, u, w].
            let two: f64 = (0..a.pow(4))
                .map(|k| {
                    let (t, u, v, w) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
                    h2e[((t * a + v) * a + u) * a + w] * dm2[k]
                })
                .sum();
            Ok(one + 0.5 * two)
        })
        .collect::<Result<_>>()?;
    Ok((0..n * n)
        .map(|at| 0.5 * (each[at] + each[(at % n) * n + at / n]))
        .collect())
}

/// `K_ps = Σ_k (pk|ks) = Σ_k h2e[p, k, k, s]`, `a × a` row-major.
fn exchange(h2e: &[f64], a: usize) -> Vec<f64> {
    (0..a * a)
        .map(|ps| {
            let (p, s) = (ps / a, ps % a);
            (0..a).map(|k| h2e[((p * a + k) * a + k) * a + s]).sum()
        })
        .collect()
}

/// PC's uniform couplings backwards at H̄ = W (`docs/nevpt2.md`, "The
/// uniform perturber space"): the raw partial derivatives of `Σ_MN W̄_MN
/// C_MN`, C the couplings
/// [`pc_effective_hamiltonian_uniform`](super::qd::pc_effective_hamiltonian_uniform)
/// gives for `pairs` (n × n row-major over `blocks` on gpu0, every entry
/// given, a transition entry's f3ca and f3ac its pair's) at h
/// [`active_hamiltonian`]'s over the same `pairs`, and `w_bar` n × n
/// symmetric: each class by `pc_adjoint::uniform_class_adjoint`, its bars
/// onto every pair's `bars` (n², the shared fields' and the orbital
/// energies' onto the first's) and onto Λ (`lambda`), then h̄ whole
/// through each h_rs onto the first's h1e and h2e bars and pair (r, s)'s
/// dm1 and dm2 bars. Every bar is added onto.
/// It returns the forward's n² elements. `scratch` and `host` hold
/// `pc_adjoint::uniform_adjoint_scratch`'s doubles, and `host` `n_act⁴`
/// besides; `info` and `host_info` one `i32` each.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n,
/// `w_bar` not n² long or `bars` not one a pair; [`active_hamiltonian`]'s,
/// `uniform_class_adjoint`'s, the first class's to fail, and a permute's
/// failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[allow(
    clippy::too_many_arguments,
    reason = "pc_effective_hamiltonian_adjoint's but the hand-off"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_uniform_adjoint<H, I>(
    gpu: &GpuResources,
    counts: &super::integrals::Counts,
    blocks: &impl BlockSource,
    pairs: &[EnergyInputs<'_>],
    w_bar: &[f64],
    batch: Batch,
    floor: f64,
    bars: &mut [EnergyBars<'_>],
    mut lambda: impl LambdaTarget,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<pc::ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = pairs.len().isqrt();
    if n == 0 || n * n != pairs.len() || w_bar.len() != pairs.len() || bars.len() != pairs.len() {
        return Err(Error::config(format!(
            "nevpt2 PC uniform reverse: {} pairs, {} of W̄ and {} bar sets, for n × n each",
            pairs.len(),
            w_bar.len(),
            bars.len()
        )));
    }
    let h = active_hamiltonian(gpu, pairs, host)?;
    let given: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    #[allow(clippy::disallowed_macros, reason = "h̄, n² doubles on the host")]
    let mut h_bar = vec![0.0; n * n];
    let mut columns: Vec<Vec<pc::ClassEnergy>> = Vec::new();
    for &class in &Class::ALL {
        columns.push(uniform_class_adjoint(
            gpu,
            class,
            counts,
            blocks,
            &given,
            (&h, w_bar),
            batch,
            floor,
            bars,
            &mut h_bar,
            &mut lambda,
            host,
            host_info,
            scratch,
            info,
        )?);
    }
    // h̄ through h_rs = ½ (a_rs + a_sr), a_rs = ⟨h1e − ½ K, dm1_rs⟩ + ½ Σ
    // h2e[t, v, u, w] dm2_rs[t, u, v, w]: pair (r, s)'s weight ½ (h̄_rs +
    // h̄_sr).
    let a = counts.act;
    let k = exchange(&read(gpu, host, &pairs[0].h2e)?, a);
    let square = Block::whole(&[a, a]);
    let four = Block::whole(&[a; 4]);
    let swapped = four.permuted(&[0, 2, 1, 3]);
    // Σ_rs weight_rs dm1_rs, the K term's onto h2e's bar.
    #[allow(clippy::disallowed_macros, reason = "n_act² doubles on the host")]
    let mut dm1_sum = vec![0.0; a * a];
    for (at, pair) in pairs.iter().enumerate() {
        let e_bar = 0.5 * (h_bar[at] + h_bar[(at % n) * n + at / n]);
        let first = &mut bars[0];
        permute(
            gpu,
            e_bar,
            (&pair.dm1, &square),
            1.0,
            (&mut first.h1e, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&pair.dm2, &swapped),
            1.0,
            (&mut first.h2e, &four),
        )?;
        let mine = &mut bars[at];
        permute(
            gpu,
            e_bar,
            (&pair.h1e, &square),
            1.0,
            (&mut mine.dm1, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&pair.h2e, &swapped),
            1.0,
            (&mut mine.dm2, &four),
        )?;
        // −½ ⟨K, dm1_rs⟩: onto dm1_rs's bar, on the host.
        let dm1 = read(gpu, host, &pair.dm1)?;
        for (sum, d) in dm1_sum.iter_mut().zip(&dm1) {
            *sum += e_bar * d;
        }
        let mut bar = read(gpu, host, &mine.dm1)?;
        for (b, k) in bar.iter_mut().zip(&k) {
            *b -= 0.5 * e_bar * k;
        }
        put(gpu, host, &mut mine.dm1, bar.into_iter())?;
    }
    // and onto h2e's: −½ Σ_rs weight_rs dm1_rs[p, s] δ_qr.
    let first = &mut bars[0];
    let mut bar = read(gpu, host, &first.h2e)?;
    for (at, b) in bar.iter_mut().enumerate() {
        let (p, q, r, s) = (at / a.pow(3), (at / (a * a)) % a, (at / a) % a, at % a);
        if q == r {
            *b -= 0.5 * dm1_sum[p * a + s];
        }
    }
    put(gpu, host, &mut first.h2e, bar.into_iter())?;
    (0..n * n)
        .map(|at| {
            let classes: Vec<pc::ClassEnergy> = columns.iter().map(|of| of[at].clone()).collect();
            let total = classes.iter().map(|c| c.energy).sum();
            let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                .map_err(|_| Error::config("nevpt2 PC uniform reverse: not eight classes"))?;
            Ok(pc::ClassEnergies { classes, total })
        })
        .collect()
}

/// [`qd_adjoint_streamed`] under the uniform perturber space
/// (`docs/nevpt2.md`, "The uniform perturber space"): after the streamed
/// builders, every ordered pair's f3s by [`uniform_f3s`] in the scratch's
/// front, then `walk` over the n × n [`QdBuilt::uniform_pairs`] and one
/// [`EnergyBars`] a pair (root r's own at `(r, r)`, the shared fields' on
/// `(0, 0)`'s, each transition pair's dm1, dm2, dm3, f3ca and f3ac zeroed
/// in the front with empty shared fields), with the [`Streamed`] source
/// and the [`StreamedBars`] target; its walk is
/// [`pc_effective_hamiltonian_uniform_adjoint`], `info` and `host_info`
/// captured. Then each unordered pair I < J folded: both orders' dm1 and
/// dm2 bars into their dm3's by the traces' adjoint, (J, I)'s f3 bars by
/// the f3 reversal's adjoint and its dm3 bar by the dm3 reversal onto
/// (I, J)'s, and (I, J)'s by `trans_rdm3_f3_adjoint` onto ȳ_I, ȳ_J and
/// (tu|vw)'s bar, which goes onto h2e's; then [`qd_adjoint_streamed`]'s
/// builders backwards. The outputs and the result are
/// [`qd_adjoint_streamed`]'s; `scratch` and the host end hold
/// [`uniform_streamed_scratch`]'s doubles at the walk's.
///
/// # Errors
/// [`qd_adjoint_streamed`]'s; `InvalidConfig`, before anything is
/// enqueued, for a scratch under the front; and [`uniform_f3s`]', `trans_rdm3_f3_adjoint`'s and the
/// reversals' adjoints'.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux)
        && le!(lambda.len(), b.as_ref().map_or(0, |h| h.len())),
    "B and Λ are n_aux n_mo²"
)]
#[allow(clippy::too_many_arguments, reason = "qd_adjoint_streamed's")]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the front, the walk over every pair's bars, then the pairs' fold, in order"
)]
#[track_caller]
pub fn qd_adjoint_uniform_streamed<H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b): (Part<'_, f64>, &mut Option<H>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &[EnergyInputs<'_>],
        &Streamed<'_, H>,
        &mut [EnergyBars<'_>],
        &mut StreamedBars<'_, H>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        impl LambdaMo,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    stage: (&mut PartMut<'_, f64>, [&mut Option<H>; 2]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (n, a) = (weights.len(), f.counts.act);
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let front = uniform_front(a, n, n_det);
    if scratch.len() < front || y.len() != n * n_det {
        return Err(Error::config(format!(
            "nevpt2 QD uniform adjoint: the scratch is {} doubles and ȳ {}, under the {front} \
             held through the walk, or not the {} of {n} roots",
            scratch.len(),
            y.len(),
            n * n_det
        )));
    }
    let per_electron = 1.0 / f.electrons as f64;
    let plen = uniform_pair_len(a);
    let (mut y_pairs, mut rest) = split_at_mut(scratch, n * n_det);
    let (mut f3s, mut rest) = split_at_mut(&mut rest, pairs_f3s_len(a, n));
    let others = n.saturating_sub(1) * (a2 + a4);
    let pairs_len = n * n.saturating_sub(1) * plen + others;
    let (mut held, mut rest) = split_at_mut(&mut rest, pairs_len);
    let (mut eri_bar, mut rest) = split_at_mut(&mut rest, a4);
    let got = qd_adjoint_streamed(
        gpu,
        f,
        weights,
        (h_mo, b),
        strings,
        (vectors, parity),
        |qd, source, bars, target, _, host, work| {
            let stream = gpu.stream();
            {
                let _f3s = scope!("uniform f3s");
                uniform_f3s(gpu, f, qd, strings, (vectors, parity), &mut f3s, work)?;
            }
            for run in [&mut y_pairs, &mut held, &mut eri_bar] {
                stream.zero(run)?;
            }
            let pairs = qd.uniform_pairs(&f3s);
            // Each transition pair's bars: five empty shared fields, then
            // its dm1, dm2, dm3, f3ca and f3ac.
            let lens: Vec<usize> = (0..n * n.saturating_sub(1))
                .flat_map(|_| [a2, a4, 0, 0, 0, a2, a4, a6, a6, a6])
                .chain((1..n).flat_map(|_| [a2, a4]))
                .collect();
            let walked = cut(
                part_mut(&mut held, 0, pairs_len),
                &lens,
                Vec::new(),
                |runs: &mut [PartMut<'_, f64>]| -> Result<T> {
                    let (runs, extra) = runs.split_at_mut(n * n.saturating_sub(1) * 10);
                    let walked = {
                        let mut chunks = runs.chunks_mut(10);
                        let mut extras = extra.chunks_mut(2);
                        let mut own = bars.iter_mut();
                        let mut sets: Vec<EnergyBars<'_>> = Vec::new();
                        for at in 0..n * n {
                            if at % (n + 1) == 0 {
                                let b = own.next().ok_or_else(other_target)?;
                                // Root r > 0's own h1eff and h2e bars, held
                                // here: its set's are empty.
                                let (h1e, h2e) = match at {
                                    0 => (whole(&mut b.h1e), whole(&mut b.h2e)),
                                    _ => {
                                        let [h1e, h2e] = <&mut [PartMut<'_, f64>; 2]>::try_from(
                                            extras.next().ok_or_else(other_target)?,
                                        )
                                        .map_err(|_| other_target())?;
                                        (whole(h1e), whole(h2e))
                                    }
                                };
                                sets.push(EnergyBars {
                                    h1e,
                                    h2e,
                                    h1e_v_sr: whole(&mut b.h1e_v_sr),
                                    h1e_v_si: whole(&mut b.h1e_v_si),
                                    h1e_v_sir: whole(&mut b.h1e_v_sir),
                                    dm1: whole(&mut b.dm1),
                                    dm2: whole(&mut b.dm2),
                                    dm3: whole(&mut b.dm3),
                                    f3ca: whole(&mut b.f3ca),
                                    f3ac: whole(&mut b.f3ac),
                                    e_core: &mut b.e_core[..],
                                    e_virt: &mut b.e_virt[..],
                                });
                            } else {
                                let chunk = chunks.next().ok_or_else(other_target)?;
                                let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] =
                                    <&mut [PartMut<'_, f64>; 10]>::try_from(chunk)
                                        .map_err(|_| other_target())?;
                                sets.push(EnergyBars {
                                    h1e: whole(h1e),
                                    h2e: whole(h2e),
                                    h1e_v_sr: whole(sr),
                                    h1e_v_si: whole(si),
                                    h1e_v_sir: whole(sir),
                                    dm1: whole(dm1),
                                    dm2: whole(dm2),
                                    dm3: whole(dm3),
                                    f3ca: whole(f3ca),
                                    f3ac: whole(f3ac),
                                    e_core: &mut [],
                                    e_virt: &mut [],
                                });
                            }
                        }
                        walk(qd, &pairs, source, &mut sets, target, host, work)?
                    };
                    // Every other set's h1eff and h2e bars onto the first's.
                    {
                        let first = bars.first_mut().ok_or_else(other_target)?;
                        let held = runs.chunks(10).map(|c| (&c[0], &c[1]));
                        for (h1e, h2e) in held.chain(extra.chunks(2).map(|c| (&c[0], &c[1]))) {
                            add(gpu, h1e, &mut first.h1e)?;
                            add(gpu, h2e, &mut first.h2e)?;
                        }
                    }

                    // Each unordered pair I < J folded onto ȳ_I, ȳ_J and
                    // (tu|vw)'s bar.
                    let _fold = scope!("uniform pairs backwards");
                    let (eri, delta) = (qd.built.get(Field::Eri), qd.built.get(Field::DeltaA));
                    let vector = |r: usize| part(vectors, r * n_det, n_det);
                    let index =
                        |bra: usize, ket: usize| bra * (n - 1) + ket - usize::from(ket > bra);
                    for (bra, ket) in off_diagonal(n).filter(|(i, j)| i < j) {
                        let (lo, hi) = (index(bra, ket), index(ket, bra));
                        let (front, back) = runs.split_at_mut(hi * 10);
                        let [.., m1, m2, m3, mca, mac] = <&mut [PartMut<'_, f64>; 10]>::try_from(
                            &mut front[lo * 10..lo * 10 + 10],
                        )
                        .map_err(|_| other_target())?;
                        let [.., o1, o2, o3, oca, oac] =
                            <&mut [PartMut<'_, f64>; 10]>::try_from(&mut back[..10])
                                .map_err(|_| other_target())?;
                        for (pair, d1, d2, d3) in [
                            ((bra, ket), m1, &mut *m2, &mut *m3),
                            ((ket, bra), o1, &mut *o2, &mut *o3),
                        ] {
                            let [_, dm2, dm3] = qd.pair(pair.0, pair.1);
                            traces_adjoint(
                                gpu,
                                (a, per_electron),
                                delta,
                                (dm2, dm3),
                                part(d1, 0, a2),
                                d2,
                                d3,
                                work,
                            )?;
                        }
                        let (mut y_bra, mut rest) = split_at_mut(&mut y_pairs, ket * n_det);
                        let mut y_ket = part_mut(&mut rest, 0, n_det);
                        uniform_pair_fold(
                            gpu,
                            f,
                            strings,
                            ((vector(bra), vector(ket)), parity),
                            (eri, delta, qd.pair(bra, ket)[2]),
                            [m3, mca, mac],
                            (o3, part(oca, 0, a6), part(oac, 0, a6)),
                            (
                                &mut part_mut(&mut y_bra, bra * n_det, n_det),
                                &mut y_ket,
                                &mut eri_bar,
                            ),
                            work,
                        )?;
                    }
                    Ok(walked)
                },
            )?;
            // (tu|vw)'s bar onto h2e's, h2e[t, u, v, w] = (tv|uw).
            let first = bars.first_mut().ok_or_else(other_target)?;
            let swapped = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
            permute(
                gpu,
                1.0,
                (&eri_bar, &swapped),
                1.0,
                (&mut first.h2e, &Block::whole(&[a; 4])),
            )?;
            Ok(walked)
        },
        buffers,
        (h_bar, lambda, &mut *y),
        host,
        stage,
        &mut rest,
    )?;
    add(gpu, &y_pairs, y)?;
    Ok(got)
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
