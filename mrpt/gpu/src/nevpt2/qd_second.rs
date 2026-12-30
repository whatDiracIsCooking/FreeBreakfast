//! Computes QD-NEVPT2's third order, SC's and PC's, for a QD state's cubic
//! (`docs/nevpt2_cubic.md`, "The second line tangent", "A QD state").
//!
//! It is the second derivative Ë of the couplings' bars along a line of
//! every pair's inputs, x(s) with x′(0) = ẋ and x″(0) = ẍ, forward over
//! forward over the QD reverse pass, one order past [`super::qd_hvp`]'s
//! pair walk, for a QD state's cubic (`docs/nevpt2_cubic.md`, "The second
//! line tangent", "A QD state"): SC's [`sc_effective_hamiltonian_second`]
//! over the reverse pass of
//! [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint),
//! over the scratch [`sc_effective_hamiltonian_second_scratch`] sizes, at
//! one root and W = 1 [`class_energy_second`] of every class; PC's
//! [`pc_effective_hamiltonian_second`] (the module's "PC-QD") over
//! [`pc_effective_hamiltonian_second_scratch`]'s.
//!
//! # The three terms, at every coupling
//!
//! L = Σ_IN W_IN C_IN, each perturber's coupling with ket N the one finish
//! g = −T̄ N / d, d = N Δ + H, over ket N's own tables (N, H, Δ), T̄ the
//! mean of the two ordered pairs' packed norms, T̄_NN = N ([`super::qd_hvp`],
//! "One finish for every coupling", `nevpt2.tex` eq. `qd-scfinish`). Its
//! multipliers are, with τ = Σ_I W_IN T̄_IN and c = −N / d,
//!
//! ```text
//! P = −τ H / d² + W_NN c     Q = τ N / d²     R = τ N² / d²      on N's own N, H, Δ
//! B_MN = ½ (W_MN c^N + W_NM c^M)                                  on each ordered norm of {M, N}
//! ```
//!
//! (a one-function class's c = −1 / (Δ + η), P = W_NN c, R = τ c² and η's
//! bar Σ R onto its blocks), so the bars are linear in m = (P, Q, R, B) at
//! the tables, and along the line, as [`super::sc_second`]'s,
//!
//! ```text
//! Ë = B(x; m̈) + 2 ∂_ẋ B(x; ṁ) + ∂²_ẋẋ B(x; m) + ∂_ẍ B(x; m)
//! ```
//!
//! - **The multipliers' second tangent** m̈, analytic: c, τ, P, Q, R and B
//!   carried as truncated Taylor series in s through products and 1/d from
//!   the tables' (F, Ḟ, F̈), τ's from each ket's own N and each ordered
//!   pair's T. Each ket's c reads its own tables alone, so its jet, and
//!   every B's, is known from the ket's own passes before any pair walks;
//!   τ's needs every pair's.
//! - **The bars at the multipliers' tangent**: each ket's six shifted own
//!   passes and each ordered pair's six shifted norm passes along ẋ at 2ṁ
//!   (2Ḃ), by [`super::sc_hvp`]'s first-derivative weights.
//! - **The bars at fixed multipliers**: each walk's six shifted passes along
//!   ẋ at m by the even stencil, its centre folded into the base pass's
//!   seed, and six along ẍ at m by the first-derivative weights.
//!
//! At fixed multipliers the bars and every N, H and T table are polynomials
//! along a straight line ([`super::sc_second`], "Exact by degree, not a
//! difference"), so each stencil is the derivative, its step for rounding
//! alone and each entry's its own; the tables' reads give Ḟ and ∂²F along
//! ẋ, ∂_ẍ F along ẍ. Euler's three zeros of the off-diagonal finish and its
//! rank-one (H, Δ) block (`nevpt2.tex`, "qd-scfinish") are identities of
//! these formulas, not separately formed.
//!
//! # The walk
//!
//! Each ket's own reads and each ordered pair's norms at zero multipliers,
//! then each ket's shifted own passes at its base multipliers (along ẋ by
//! the even stencil, along ẍ by the odd one), which give its c's jet; then
//! per ordered pair its passes along ẋ at 2Ḃ, which read Ṫ and ∂²T, along
//! ẋ at B by the even stencil, along ẍ at B, which read ∂_ẍ T, and its base
//! pass at B̈ and the even stencil's centre times B: its transition dm1, dm2
//! and dm3 bars' second tangent, which the pair's passes alone write,
//! handed to the callback before the next pair. Then each ket's passes
//! along ẋ at 2ṁ and its base pass at m̈ and the centre times m, and
//! Sijrs, which reads no RDM, as [`class_energy_second`] at weight tr W.
//! The shared fields' bars land on the first state's set, each state's own
//! RDMs' on its own, as the reverse pass lays them. Twenty walks of each
//! finished class a ket and an ordered pair, fourteen when ẍ moves none of
//! the entry's inputs.
//!
//! # Empty perturbers
//!
//! A ket's perturber its energy's guard drops (|N| ≤ 1e-14 on its own
//! tables) takes no multiplier at any order in any coupling with that ket,
//! as the energy leaves it: the ray's limit has no third-order form, and a
//! coordinate that populates one is refused by the cubic
//! (`docs/nevpt2_cubic.md`, "Where there is no cubic"). The call reports
//! each one's N̈ along the line, its population, and each coupling whose
//! bra's tuple is populated where its ket's is empty with the coupling's
//! first order there, Ṫ̄ (Eq. `qd-scfail`), for the caller's refusal
//! ([`QdSecondEmpty`]).
//!
//! # PC-QD
//!
//! PC's couplings read each ket's one solve ([`super::qd_hvp`], "PC-QD"),
//! so the line is per ket J [`class_couplings_second`] of each class with a
//! solve, J at `W_JJ` with its bras beside it, the pairs (J, I) at `W_IJ`,
//! over J's base walks and the kept span's rotation taken
//! ([`Rotation::In`]), every pair at the caller's floor: Ë of J's row of
//! couplings, its bras' transition dm1, dm2 and dm3 bars' second tangent
//! handed to the callback after J's classes. Then Sijrs, which reads no
//! RDM, as [`class_energy_second`] at weight tr W, as SC's. It is
//! [`super::qd_hvp`]'s `pc_effective_hamiltonian_hvp` with the class
//! product's second line tangent in its place; the lifts a cubic's caller
//! refuses by are the Hessian's
//! [`pc_effective_hamiltonian_lifts`](super::qd_hvp::pc_effective_hamiltonian_lifts),
//! unchanged.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::pc_adjoint::{Held, HeldField, matrices_len, transition_matrices_len};
use super::pc_hvp::{Rotation, couplings_hvp_scratch};
use super::pc_lift::kept_refusal;
use super::pc_second::class_couplings_second;
use super::qd::{eight, states};
use super::qd_adjoint::off_diagonal;
use super::qd_hvp::{ZERO, pair_rungs_into, with_pair};
use super::sc::{ClassEnergies, ClassEnergy, EnergyInputs, perturbers, walked};
use super::sc_adjoint::{
    EnergyBars, Report, Seed, fixed, joined, reverse_into, transition_len, whole_mut,
};
use super::sc_hvp::{LINE, class_energies_hvp_scratch, line_step, moved, shift, shifted_lens};
use super::sc_second::{
    Jet, Multipliers, Stencil, class_energy_second, combine, guarded, inv, lin, mul,
    second_scratch, walk,
};
use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};

const WHO: &str = "nevpt2::sc_effective_hamiltonian_second";
const PC_WHO: &str = "nevpt2::pc_effective_hamiltonian_second";

/// Returns the `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_second`] takes over `counts` at `batch` with
/// `frozen` frozen orbitals before the correlated frame.
///
/// They are one ordered pair's transition dm1, dm2 and dm3 bars, `n_act² +
/// n_act⁴ + n_act⁶`, beside the larger of
/// [`class_energies_hvp_scratch`]'s, whose shifted inputs and reverse
/// every finished class's walks take in turn, and Sijrs's
/// [`second_scratch`] beside a Λ of its own, `n_aux n_mo²`, which Sijrs's
/// bars land on before they are taken at tr W.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_scratch;
/// use fb_mrpt::nevpt2::qd_second::sc_effective_hamiltonian_second_scratch;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_second::second_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (hvp, _) = sc_effective_hamiltonian_hvp_scratch(&counts, Batch::Budget).unwrap();
/// let (sijrs, _) = second_scratch(Class::Sijrs, &counts, Batch::Budget).unwrap();
/// let (second, pinned) =
///     sc_effective_hamiltonian_second_scratch(&counts, Batch::Budget, 1).unwrap();
/// // One pair's transition bars, beside the walks' or Sijrs's and a Λ over
/// // one frozen and nine correlated orbitals.
/// let pair = 9 + 81 + 729;
/// assert!(second >= hvp && second >= pair + sijrs + 10 * 10 * 10 && pinned >= 8);
/// ```
///
/// # Errors
/// [`class_energies_hvp_scratch`]'s and [`second_scratch`]'s.
pub fn sc_effective_hamiltonian_second_scratch(
    counts: &Counts,
    batch: Batch,
    frozen: usize,
) -> Result<(usize, usize)> {
    let (walks, walks_pinned) = class_energies_hvp_scratch(counts, batch)?;
    let (sijrs, sijrs_pinned) = second_scratch(Class::Sijrs, counts, batch)?;
    let lambda = counts.aux * (frozen + counts.core + counts.act + counts.virt).pow(2);
    Ok((
        transition_len(counts.act) + walks.max(lambda + sijrs),
        walks_pinned.max(sijrs_pinned),
    ))
}

/// What [`sc_effective_hamiltonian_second`]'s line did with the empty
/// perturbers (the module's "Empty perturbers").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QdSecondEmpty {
    /// Per ket, in the states' order, each perturber its own tables' guard
    /// drops: its class, its index in the amplitudes' order and its N̈ along
    /// the line.
    pub kets: Vec<Vec<(Class, usize, f64)>>,
    /// Each coupling (bra, ket) whose bra's tuple is populated where its
    /// ket's is empty: the bra, the ket, the class, the tuple and Ṫ̄, the
    /// mean of the two ordered pairs' T tangents along the line.
    pub couplings: Vec<(usize, usize, Class, usize, f64)>,
}

/// Builds the second derivative of SC-QD-NEVPT2's couplings' bars along
/// the line whose first and second tangents are `line`'s (the module's
/// three terms).
///
/// It is the second derivative of every bar
/// [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major) over `pairs` (n
/// × n row-major over the MO blocks `blocks` on gpu0, every entry given),
/// each added onto, as that reverse pass lays them. Each tangent is its
/// blocks' and n² entries' tangents in `pairs`' layout (δ's unread, every
/// entry's shared fields the same, a transition's f3ca and f3ac unread);
/// the bars are `bars` (the shared fields' onto the first's, state J's own
/// RDMs' onto the J-th's), Λ's `lambda` (Λ's layout, the frozen orbitals
/// before the correlated frame), and each ordered pair's transition dm1,
/// dm2 and dm3 bars' second tangent is handed to `transition(bra, ket,
/// [dm1, dm2, dm3])`, in `scratch` and queued on `gpu`'s stream,
/// overwritten by the next pair. `scratch` and `host` hold
/// [`sc_effective_hamiltonian_second_scratch`]'s doubles at the frozen
/// count. It returns the forward's n² elements, as
/// [`sc_effective_hamiltonian`](super::qd::sc_effective_hamiltonian) gives
/// them, from the base reads, and the empty perturbers' report.
///
/// It walks each finished class twenty times a ket and twenty times an
/// ordered pair, and Sijrs twenty, synchronizing a few times a slab.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n for
/// any n ≥ 1 or an entry not sharing the first's integrals, δ and orbital
/// energies, `w` not n² long, a tangent not n² entries, `bars` not n sets,
/// or a `scratch` under one pair's transition bars and a Λ; `Numerical` when
/// a one-function class is one at some rung and not at another; the
/// reverse's errors, the first walk's to fail, and `transition`'s.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    pairs.iter().enumerate().all(|(at, p)| {
        let n = counts.act;
        let own = at % (pairs.len().isqrt() + 1) == 0;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && (!own || (p.f3ca.len() == n.pow(6) && p.f3ac.len() == n.pow(6)))
    }),
    "every entry's orbital energies are n_core and n_virt long, its dm1, dm2 and dm3 n_act², \
     n_act⁴ and n_act⁶, and a state's own f3ca and f3ac n_act⁶"
)]
#[debug_requires(
    [line.0, line.1].iter().all(|(b, d)| {
        b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
            && d.iter().zip(pairs).all(|(d, p)| {
                d.h1e.len() == p.h1e.len()
                    && d.h2e.len() == p.h2e.len()
                    && d.h1e_v_sr.len() == p.h1e_v_sr.len()
                    && d.h1e_v_si.len() == p.h1e_v_si.len()
                    && d.h1e_v_sir.len() == p.h1e_v_sir.len()
                    && d.dm1.len() == p.dm1.len()
                    && d.dm2.len() == p.dm2.len()
                    && d.dm3.len() == p.dm3.len()
                    && d.f3ca.len() == p.f3ca.len()
                    && d.f3ac.len() == p.f3ac.len()
                    && d.e_core.len() == p.e_core.len()
                    && d.e_virt.len() == p.e_virt.len()
            })
    }),
    "each tangent's blocks and entries are the point's lengths"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "sc_effective_hamiltonian_hvp's, the line in the directions' place"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the base reads, the kets' jets, the pairs, the kets' tangents and Sijrs, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's two tangents, each as sc_effective_hamiltonian_hvp's direction"
)]
#[expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "the call's few n- and class-long lists of reads, jets and multipliers, a double a \
              perturber, as the reverse's own finish"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_second<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    batch: Batch,
    line: (
        (&MoBlocks<D>, &[EnergyInputs<'_>]),
        (&MoBlocks<D>, &[EnergyInputs<'_>]),
    ),
    bars: &mut [EnergyBars<'_>],
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    mut transition: impl FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<ClassEnergies>, QdSecondEmpty)> {
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(WHO, &given)?;
    let (first, second) = line;
    if w.len() != n * n || bars.len() != n || first.1.len() != n * n || second.1.len() != n * n {
        return Err(Error::config(format!(
            "{WHO}: {n} states take W of {} and, per tangent, {} entries, and {n} bar sets; \
             given W of {}, tangents of {} and {} entries and {} bar sets",
            n * n,
            n * n,
            w.len(),
            first.1.len(),
            second.1.len(),
            bars.len()
        )));
    }
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let pair_len = transition_len(act);
    if scratch.len() < pair_len + lambda.len() {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under one pair's {pair_len} transition bars and \
             Sijrs's own Λ of {}",
            scratch.len(),
            lambda.len()
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, pair_len);
    let lens = shifted_lens(counts);
    let at = |i: usize, j: usize| i * n + j;
    let finished: Vec<Class> = Class::ALL
        .iter()
        .copied()
        .filter(|&c| c != Class::Sijrs && walked(c, counts))
        .collect();
    let sizes: Vec<usize> = finished.iter().map(|&c| perturbers(c, counts)).collect();
    let copy = |r: &Report| Report {
        norm: r.norm.clone(),
        h: r.h.clone(),
        delta: r.delta.clone(),
        eta: r.eta,
    };
    let zero = |base: &Report| Report {
        norm: vec![0.0; base.norm.len()],
        h: vec![0.0; base.norm.len()],
        delta: vec![0.0; base.norm.len()],
        eta: base.eta.map(|_| (0.0, 0.0)),
    };

    // The base reads: each ket's own tables and each ordered pair's norms,
    // at zero multipliers.
    let mut own: Vec<Vec<Report>> = Vec::with_capacity(n);
    for j in 0..n {
        let _ket = scope!("ket reads");
        let (head, rest) = bars.split_at_mut(1);
        let mut on = joined(&mut head[0], j.checked_sub(1).map(|r| &mut rest[r]));
        let mut reads = Vec::with_capacity(finished.len());
        for &class in &finished {
            reads.push(fixed(
                gpu,
                class,
                counts,
                blocks,
                &pairs[at(j, j)],
                batch,
                ZERO,
                &mut on,
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?);
        }
        own.push(reads);
    }
    // Each ordered pair's T and its tangent and second tangent, per class.
    let mut norms: Vec<[Vec<Vec<f64>>; 3]> = (0..n * n).map(|_| Default::default()).collect();
    for (bra, ket) in off_diagonal(n) {
        let _pair = scope!("pair reads");
        let got = with_pair(&mut bars[0], &mut pair_bars, act, |on| {
            let mut out = Vec::with_capacity(finished.len());
            for (&class, &count) in finished.iter().zip(&sizes) {
                let mut t = vec![0.0; count];
                reverse_into(
                    gpu,
                    class,
                    counts,
                    blocks,
                    (&pairs[at(bra, ket)], &mut t),
                    batch,
                    Seed::Transition(&[]),
                    on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
                out.push(t);
            }
            Ok(out)
        })?;
        norms[at(bra, ket)] = [
            got,
            sizes.iter().map(|&c| vec![0.0; c]).collect(),
            sizes.iter().map(|&c| vec![0.0; c]).collect(),
        ];
    }
    // τ's jet of ket j's class x: W_jj N + Σ_{i≠j} W_ij T̄_ij over the
    // orders `k` of its tables given so far.
    let tau = |j: usize, x: usize, jets: &[Report; 3], norms: &[[Vec<Vec<f64>>; 3]]| {
        (0..sizes[x])
            .map(|t| {
                std::array::from_fn::<f64, 3, _>(|k| {
                    let mut v = w[at(j, j)] * jets[k].norm[t];
                    for i in (0..n).filter(|&i| i != j) {
                        v += w[at(i, j)]
                            * 0.5
                            * (norms[at(i, j)][k][x][t] + norms[at(j, i)][k][x][t]);
                    }
                    v
                })
            })
            .collect::<Vec<Jet>>()
    };

    // Each ket's shifted own passes at its base multipliers: Ḟ and ∂²F along
    // ẋ by the even stencil, ∂_ẍ F along ẍ by the odd one; its c's jet.
    let mut jets: Vec<Vec<[Report; 3]>> = Vec::with_capacity(n);
    let mut steps = Vec::with_capacity(n);
    for j in 0..n {
        let _ket = scope!("ket shifted");
        let point = (blocks, &pairs[at(j, j)]);
        let (along1, along2) = (
            (first.0, &first.1[at(j, j)]),
            (second.0, &second.1[at(j, j)]),
        );
        let s1 = line_step(gpu, point, along1, false, host, &mut work)?;
        let s2 = line_step(gpu, point, along2, false, host, &mut work)?;
        let (head, rest) = bars.split_at_mut(1);
        let mut on = joined(&mut head[0], j.checked_sub(1).map(|r| &mut rest[r]));
        let mut ket = Vec::with_capacity(finished.len());
        for (x, &class) in finished.iter().enumerate() {
            let base = &own[j][x];
            let mut ket_jets = [copy(base), zero(base), zero(base)];
            let m = finish(&ket_jets, &tau(j, x, &ket_jets, &norms), w[at(j, j)])[0].clone();
            let [_, dot, ddot] = &mut ket_jets;
            if let Some(s) = s1 {
                let reads = walk(
                    gpu,
                    class,
                    counts,
                    point,
                    along1,
                    (batch, s, Stencil::Even),
                    &m,
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
                combine(class, base, &reads, s, Stencil::Odd, dot)?;
                combine(class, base, &reads, s, Stencil::Even, ddot)?;
            }
            if let Some(s) = s2 {
                let reads = walk(
                    gpu,
                    class,
                    counts,
                    point,
                    along2,
                    (batch, s, Stencil::Odd),
                    &m,
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
                combine(class, base, &reads, s, Stencil::Odd, ddot)?;
            }
            ket.push(ket_jets);
        }
        jets.push(ket);
        steps.push(s1);
    }
    // Each ket's amplitudes' jet, per class.
    let c: Vec<Vec<Vec<Jet>>> = jets
        .iter()
        .map(|ket| ket.iter().map(amplitudes).collect())
        .collect();

    // Each ordered pair: along ẋ at 2Ḃ, which reads Ṫ and ∂²T; along ẋ at B
    // by the even stencil; along ẍ at B, which reads ∂_ẍ T; its base pass
    // at B̈ and the centre times B; its transition bars handed over.
    for (bra, ket) in off_diagonal(n) {
        let _pair = scope!("pair second");
        let entry = &pairs[at(bra, ket)];
        let (along1, along2) = (
            (first.0, &first.1[at(bra, ket)]),
            (second.0, &second.1[at(bra, ket)]),
        );
        let s1 = line_step(gpu, (blocks, entry), along1, false, host, &mut work)?;
        let s2 = line_step(gpu, (blocks, entry), along2, false, host, &mut work)?;
        gpu.stream().zero(&mut pair_bars)?;
        let (base_t, rest) = norms[at(bra, ket)].split_at_mut(1);
        let (t_dot, t_ddot) = rest.split_at_mut(1);
        with_pair(&mut bars[0], &mut pair_bars, act, |on| {
            for (x, (&class, &count)) in finished.iter().zip(&sizes).enumerate() {
                // B's jet, ½ (W_{bra ket} c^ket + W_{ket bra} c^bra).
                let b: Vec<Jet> = (0..count)
                    .map(|t| {
                        lin(
                            c[ket][x][t],
                            0.5 * w[at(bra, ket)],
                            c[bra][x][t],
                            0.5 * w[at(ket, bra)],
                        )
                    })
                    .collect();
                let order = |k: usize| -> Vec<f64> { b.iter().map(|j| j[k]).collect() };
                let (mut read, mut scaled) = (vec![0.0; count], vec![0.0; count]);
                let mut centre = 0.0;
                if let Some(s) = s1 {
                    let twice: Vec<f64> = b.iter().map(|j| 2.0 * j[1]).collect();
                    pair_rungs_into(
                        gpu,
                        (class, counts, batch, &lens),
                        (blocks, entry),
                        (along1, s),
                        &twice,
                        (
                            &mut t_dot[0][x][..],
                            Some((&base_t[0][x][..], &mut t_ddot[0][x][..])),
                        ),
                        (&mut read, &mut scaled),
                        on,
                        (&mut *lambda, frozen),
                        host,
                        &mut work,
                    )?;
                    pair_even(
                        gpu,
                        (class, counts, batch, &lens),
                        (blocks, entry),
                        (along1, s),
                        (&order(0), &mut scaled),
                        on,
                        (&mut *lambda, frozen),
                        host,
                        &mut work,
                    )?;
                    centre = Stencil::centre(s);
                }
                if let Some(s) = s2 {
                    pair_rungs_into(
                        gpu,
                        (class, counts, batch, &lens),
                        (blocks, entry),
                        (along2, s),
                        &order(0),
                        (&mut t_ddot[0][x][..], None),
                        (&mut read, &mut scaled),
                        on,
                        (&mut *lambda, frozen),
                        host,
                        &mut work,
                    )?;
                }
                let seed: Vec<f64> = b.iter().map(|j| j[2] + centre * j[0]).collect();
                reverse_into(
                    gpu,
                    class,
                    counts,
                    blocks,
                    (entry, &mut []),
                    batch,
                    Seed::Transition(&seed),
                    on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
            }
            Ok(())
        })?;
        transition(
            bra,
            ket,
            [
                part(&pair_bars, 0, n2),
                part(&pair_bars, n2, n4),
                part(&pair_bars, n2 + n4, pair_len - n2 - n4),
            ],
        )?;
    }

    // Each ket's passes along ẋ at 2ṁ and its base pass at m̈ and the
    // centre times m.
    for j in 0..n {
        let _ket = scope!("ket second");
        let point = (blocks, &pairs[at(j, j)]);
        let along1 = (first.0, &first.1[at(j, j)]);
        let (head, rest) = bars.split_at_mut(1);
        let mut on = joined(&mut head[0], j.checked_sub(1).map(|r| &mut rest[r]));
        for (x, &class) in finished.iter().enumerate() {
            let m = finish(&jets[j][x], &tau(j, x, &jets[j][x], &norms), w[at(j, j)]);
            let mut seed = m[2].clone();
            if let Some(s) = steps[j] {
                walk(
                    gpu,
                    class,
                    counts,
                    point,
                    along1,
                    (batch, s, Stencil::Odd),
                    &m[1].scaled(2.0),
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
                seed.add(&m[0], Stencil::centre(s));
            }
            fixed(
                gpu,
                class,
                counts,
                blocks,
                &pairs[at(j, j)],
                batch,
                Seed::Fixed {
                    p: &seed.p,
                    q: &seed.q,
                    r: &seed.r,
                    eta: seed.eta,
                    one: None,
                },
                &mut on,
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?;
        }
    }

    // Sijrs, which reads no RDM, at tr W.
    let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
    let sijrs = sijrs_second_at_trace(
        gpu,
        counts,
        (blocks, &pairs[0]),
        ((first.0, &first.1[0]), (second.0, &second.1[0])),
        (batch, trace),
        &mut bars[0],
        (&mut *lambda, frozen),
        host,
        &mut work,
    )?;

    // The empty perturbers' report.
    let mut report = QdSecondEmpty {
        kets: vec![Vec::new(); n],
        couplings: Vec::new(),
    };
    for j in 0..n {
        for (x, &class) in finished.iter().enumerate() {
            let [base, _, ddot] = &jets[j][x];
            for t in (0..sizes[x]).filter(|&t| guarded(base, t)) {
                report.kets[j].push((class, t, ddot.norm[t]));
                for i in (0..n).filter(|&i| i != j && !guarded(&jets[i][x][0], t)) {
                    let t_bar = 0.5 * (norms[at(i, j)][1][x][t] + norms[at(j, i)][1][x][t]);
                    report.couplings.push((i, j, class, t, t_bar));
                }
            }
        }
    }

    // The elements, from the base reads: the diagonal's Σ N c, the
    // couplings' Σ T̄ c of their ket.
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let mut classes = Vec::with_capacity(Class::ALL.len());
            for &class in &Class::ALL {
                if class == Class::Sijrs {
                    classes.push(if i == j {
                        sijrs.clone()
                    } else {
                        ClassEnergy::none()
                    });
                    continue;
                }
                let Some(x) = finished.iter().position(|&f| f == class) else {
                    classes.push(ClassEnergy::none());
                    continue;
                };
                let cs = c[j][x].iter().map(|jet| jet[0]);
                let t: Vec<f64> = if i == j {
                    own[j][x].norm.clone()
                } else {
                    (norms[at(i, j)][0][x].iter())
                        .zip(&norms[at(j, i)][0][x])
                        .map(|(a, b)| 0.5 * (a + b))
                        .collect()
                };
                classes.push(ClassEnergy {
                    norm: t.iter().sum(),
                    energy: t.iter().zip(cs.clone()).map(|(t, c)| t * c).sum(),
                    amplitudes: if i == j { cs.collect() } else { Vec::new() },
                });
            }
            out.push(eight(classes)?);
        }
    }
    Ok((out, report))
}

/// Sijrs's second line tangent along `line` at weight `trace`, which reads
/// no RDM: [`class_energy_second`]'s bars onto a Λ and orbital energies of
/// its own in `work`, then taken at the trace onto `shared`'s and
/// `lambda`; none where the class has no perturber.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_second's, the trace and the shared set in its bars' place"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's two tangents, as class_energy_second takes them"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital energies' bars at tr W, a double an orbital"
)]
#[track_caller]
fn sijrs_second_at_trace<D, H>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    line: (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        (&MoBlocks<D>, &EnergyInputs<'_>),
    ),
    (batch, trace): (Batch, f64),
    shared: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy>
where
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    if !walked(Class::Sijrs, counts) {
        return Ok(ClassEnergy::none());
    }
    let _sijrs = scope!("sijrs");
    let (mut own_lambda, mut rest) = split_at_mut(work, lambda.len());
    gpu.stream().zero(&mut own_lambda)?;
    let (mut e_core, mut e_virt) = (vec![0.0; counts.core], vec![0.0; counts.virt]);
    let mut on = EnergyBars {
        h1e: whole_mut(&mut shared.h1e),
        h2e: whole_mut(&mut shared.h2e),
        h1e_v_sr: whole_mut(&mut shared.h1e_v_sr),
        h1e_v_si: whole_mut(&mut shared.h1e_v_si),
        h1e_v_sir: whole_mut(&mut shared.h1e_v_sir),
        dm1: whole_mut(&mut shared.dm1),
        dm2: whole_mut(&mut shared.dm2),
        dm3: whole_mut(&mut shared.dm3),
        f3ca: whole_mut(&mut shared.f3ca),
        f3ac: whole_mut(&mut shared.f3ac),
        e_core: &mut e_core,
        e_virt: &mut e_virt,
    };
    let (sijrs, _) = class_energy_second(
        gpu,
        Class::Sijrs,
        counts,
        blocks,
        inputs,
        line,
        batch,
        &mut on,
        (&mut own_lambda, frozen),
        host,
        &mut rest,
    )?;
    let whole = Block::whole(&[lambda.len()]);
    permute(
        gpu,
        trace,
        (&own_lambda, &whole),
        1.0,
        (&mut *lambda, &whole),
    )?;
    for (to, v) in shared.e_core.iter_mut().zip(&e_core) {
        *to += trace * v;
    }
    for (to, v) in shared.e_virt.iter_mut().zip(&e_virt) {
        *to += trace * v;
    }
    Ok(sijrs)
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_second`] takes over `counts` for `states`
/// states at `batch` with `frozen` frozen orbitals before the correlated
/// frame.
///
/// `lwork` is as [`couplings_hvp_scratch`]'s. They are every other state's
/// pair's transition dm1, dm2 and dm3 bars' second tangent, `(n − 1)
/// (n_act² + n_act⁴ + n_act⁶)`, held across a ket's classes, beside the
/// most of each class's [`couplings_hvp_scratch`] at its `n − 1` bras,
/// which [`class_couplings_second`] takes, and Sijrs's [`second_scratch`]
/// beside a Λ of its own, `n_aux n_mo²`.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_hvp::couplings_hvp_scratch;
/// use fb_mrpt::nevpt2::qd_second::pc_effective_hamiltonian_second_scratch;
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (three, _) =
///     pc_effective_hamiltonian_second_scratch(&counts, 3, Batch::Budget, 64, 0).unwrap();
/// let (sr, _) = couplings_hvp_scratch(Class::Sr, &counts, Batch::Budget, 64, 2).unwrap();
/// // Two bras' transition bars beside Sr's with its two bras.
/// assert!(three >= 2 * (9 + 81 + 729) + sr);
/// ```
///
/// # Errors
/// [`couplings_hvp_scratch`]'s and [`second_scratch`]'s.
pub fn pc_effective_hamiltonian_second_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
    frozen: usize,
) -> Result<(usize, usize)> {
    let bras = states.saturating_sub(1);
    let (sijrs, sijrs_pinned) = second_scratch(Class::Sijrs, counts, batch)?;
    let lambda = counts.aux * (frozen + counts.core + counts.act + counts.virt).pow(2);
    let (device, pinned) = Class::ALL.iter().filter(|&&c| c != Class::Sijrs).try_fold(
        (lambda + sijrs, sijrs_pinned),
        |(d, p), &class| {
            let (cd, cp) = couplings_hvp_scratch(class, counts, batch, lwork, bras)?;
            Ok::<_, Error>((d.max(cd), p.max(cp)))
        },
    )?;
    Ok((bras * transition_len(counts.act) + device, pinned))
}

/// Builds the second derivative of PC-QD-NEVPT2's couplings' bars along
/// the line whose first and second tangents are `line`'s (the module's
/// "PC-QD").
///
/// It is the second derivative of every bar
/// [`pc_effective_hamiltonian_adjoint`](super::pc_adjoint::pc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major) over `pairs` (n
/// × n row-major over the MO blocks `blocks` on gpu0, every entry given)
/// at `floor`, each added onto, as that reverse pass lays them. Each
/// tangent is its blocks' and n² entries' tangents in `pairs`' layout (δ's
/// unread); the bars are `bars` (the shared fields' onto the first's,
/// state J's own RDMs' onto the J-th's), Λ's `lambda` (Λ's layout, the
/// frozen orbitals before the correlated frame), and each ordered pair's
/// transition dm1, dm2 and dm3 bars' second tangent is handed to
/// `transition(J, I, [dm1, dm2, dm3])` after ket J's classes, the pair (J,
/// I)'s entry's, in `scratch` and queued on `gpu`'s stream, overwritten by
/// the next ket.
///
/// `bases` and `store` are
/// [`pc_effective_hamiltonian_hvp`](super::qd_hvp::pc_effective_hamiltonian_hvp)'s:
/// per ket J and class in [`Class::ALL`]'s order the [`Held`] that
/// [`class_couplings_walk`](super::pc_adjoint::class_couplings_walk)
/// reports of J at `W_JJ` with its bras at `W_IJ` at `floor` and `pairs`'
/// point (Sijrs's and a class with no perturber's unread), and the S, K
/// and S₁ each walk kept with its n − 1 bras' S^(J,I) and S₁^(J,I) after
/// them, ket after ket and class after class. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_second_scratch`]'s doubles at the frozen
/// count and syevd's work over the classes' orders, `info` and
/// `host_info` one `i32` each. **A ket kept below
/// [`KEPT`](super::pc_lift::KEPT)** of its metric's largest eigenvalue in a
/// class with a solve is refused before anything is enqueued, naming the
/// state, the class, its kept and the floor that would cut it.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n for
/// any n ≥ 1 or an entry not sharing the first's integrals, δ and orbital
/// energies, `w` not n² long, a tangent not n² entries, `bars` not n sets,
/// `bases` not eight a ket, `store` not n kets' matrices, or a `scratch`
/// under the `n − 1` pairs' transition bars and Sijrs's Λ; `Numerical`,
/// before anything is enqueued, for a ket kept below
/// [`KEPT`](super::pc_lift::KEPT); [`class_couplings_second`]'s, with the
/// ket's state in its context, the first to fail; Sijrs's and
/// `transition`'s.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(
    [line.0, line.1].iter().all(|(b, d)| {
        b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
            && d.iter().zip(pairs).all(|(d, p)| {
                d.h1e.len() == p.h1e.len()
                    && d.h2e.len() == p.h2e.len()
                    && d.h1e_v_sr.len() == p.h1e_v_sr.len()
                    && d.h1e_v_si.len() == p.h1e_v_si.len()
                    && d.h1e_v_sir.len() == p.h1e_v_sir.len()
                    && d.dm1.len() == p.dm1.len()
                    && d.dm2.len() == p.dm2.len()
                    && d.dm3.len() == p.dm3.len()
                    && d.f3ca.len() == p.f3ca.len()
                    && d.f3ac.len() == p.f3ac.len()
                    && d.e_core.len() == p.e_core.len()
                    && d.e_virt.len() == p.e_virt.len()
            })
    }),
    "each tangent's blocks and entries are the point's lengths"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "pc_effective_hamiltonian_hvp's, the line in the directions' place"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's two tangents, each as pc_effective_hamiltonian_hvp's direction"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the checks, then each ket's classes and its row's hand-off, and Sijrs"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_second<B, D, H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    (batch, floor): (Batch, f64),
    (bases, store): (&[Held<B>], Part<'_, f64>),
    line: (
        (&MoBlocks<D>, &[EnergyInputs<'_>]),
        (&MoBlocks<D>, &[EnergyInputs<'_>]),
    ),
    bars: &mut [EnergyBars<'_>],
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    mut transition: impl FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (scratch, info): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<i32>),
) -> Status
where
    B: HeldField,
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(PC_WHO, &given)?;
    let (first, second) = line;
    let mats: Vec<usize> = Class::ALL
        .iter()
        .map(|&c| {
            if c == Class::Sijrs {
                0
            } else {
                matrices_len(c, counts) + (n - 1) * transition_matrices_len(c, counts)
            }
        })
        .collect();
    let per_ket: usize = mats.iter().sum();
    if w.len() != n * n
        || bars.len() != n
        || first.1.len() != n * n
        || second.1.len() != n * n
        || bases.len() != n * Class::ALL.len()
        || store.len() != n * per_ket
    {
        return Err(Error::config(format!(
            "{PC_WHO}: {n} states take W of {} and, per tangent, {} entries, {n} bar sets, {} \
             base walks and a store of {}; given W of {}, tangents of {} and {} entries, {} bar \
             sets, {} base walks and a store of {}",
            n * n,
            n * n,
            n * Class::ALL.len(),
            n * per_ket,
            w.len(),
            first.1.len(),
            second.1.len(),
            bars.len(),
            bases.len(),
            store.len()
        )));
    }
    // A ket kept below 1e-10 has no second derivative: refused before
    // anything is enqueued.
    for j in 0..n {
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class != Class::Sijrs && walked(class, counts) {
                kept_refusal(class, &bases[j * Class::ALL.len() + x], Some(j))
                    .map_err(|e| e.with_context(PC_WHO))?;
            }
        }
    }
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let plen = transition_len(act);
    let held = (n - 1) * plen;
    if scratch.len() < held + lambda.len() {
        return Err(Error::config(format!(
            "{PC_WHO}: the scratch is {} doubles, under the {} pairs' {held} transition bars and \
             Sijrs's own Λ of {}",
            scratch.len(),
            n - 1,
            lambda.len()
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, held);
    let at = |i: usize, j: usize| i * n + j;
    let of_state = |j: usize| move |e: Error| e.with_context(format!("{PC_WHO}: state {j}"));
    for j in 0..n {
        let _ket = scope!("ket second");
        gpu.stream().zero(&mut pair_bars)?;
        let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
        // C_IJ reads the pair (J, I) and ket J.
        let bras: Vec<(&EnergyInputs<'_>, f64)> = others
            .iter()
            .map(|&i| (&pairs[at(j, i)], w[at(i, j)]))
            .collect();
        let [u_bras, a_bras]: [Vec<&EnergyInputs<'_>>; 2] =
            [first.1, second.1].map(|d| others.iter().map(|&i| &d[at(j, i)]).collect());
        let (head, rest) = bars.split_at_mut(1);
        let mut on = joined(&mut head[0], j.checked_sub(1).map(|r| &mut rest[r]));
        let mut offset = j * per_ket;
        for (x, &class) in Class::ALL.iter().enumerate() {
            let len = mats[x];
            if class == Class::Sijrs || !walked(class, counts) {
                offset += len;
                continue;
            }
            class_couplings_second(
                gpu,
                class,
                counts,
                blocks,
                ((&pairs[at(j, j)], w[at(j, j)]), &bras),
                (
                    (first.0, &first.1[at(j, j)], &u_bras),
                    (second.0, &second.1[at(j, j)], &a_bras),
                ),
                (batch, floor, Rotation::In),
                (&bases[j * Class::ALL.len() + x], part(&store, offset, len)),
                &mut on,
                &mut pair_bars,
                (&mut *lambda, frozen),
                (&mut *host, &mut *host_info),
                &mut work,
                &mut *info,
            )
            .map_err(of_state(j))?;
            offset += len;
        }
        for (b, &i) in others.iter().enumerate() {
            let base = b * plen;
            transition(
                j,
                i,
                [
                    part(&pair_bars, base, n2),
                    part(&pair_bars, base + n2, n4),
                    part(&pair_bars, base + n2 + n4, plen - n2 - n4),
                ],
            )?;
        }
    }
    let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
    sijrs_second_at_trace(
        gpu,
        counts,
        (blocks, &pairs[0]),
        ((first.0, &first.1[0]), (second.0, &second.1[0])),
        (batch, trace),
        &mut bars[0],
        (lambda, frozen),
        host,
        &mut work,
    )?;
    Ok(())
}

/// The jet of a ket's table `k` (N, H or Δ) at perturber `t` from its
/// tables' `[F, Ḟ, F̈]`.
fn table(jets: &[Report; 3], k: usize, t: usize) -> Jet {
    jets.each_ref().map(|r| match k {
        0 => r.norm[t],
        1 => r.h[t],
        _ => r.delta[t],
    })
}

/// A one-function class's η = ⟨X, Y⟩ / S and S, each as a jet, from its
/// tables' `[F, Ḟ, F̈]`; none for any other class.
fn one_function(jets: &[Report; 3]) -> Option<(Jet, Jet)> {
    let [a, b, c] = jets.each_ref().map(|r| r.eta);
    let ((x0, s0), (x1, s1), (x2, s2)) = (a?, b?, c?);
    let s = [s0, s1, s2];
    Some((mul([x0, x1, x2], inv(s)), s))
}

/// A ket's amplitudes' jet per perturber from its tables' `[F, Ḟ, F̈]`:
/// c = −N / d, d = N Δ + H, or a one-function class's −1 / (Δ + η); zero on
/// a guarded perturber.
fn amplitudes(jets: &[Report; 3]) -> Vec<Jet> {
    let one = one_function(jets);
    (0..jets[0].norm.len())
        .map(|t| match one {
            Some((eta, _)) => inv(lin(table(jets, 2, t), 1.0, eta, 1.0)).map(|x| -x),
            None if guarded(&jets[0], t) => [0.0; 3],
            None => {
                let n = table(jets, 0, t);
                mul(n, inv(denominator(jets, t))).map(|x| -x)
            }
        })
        .collect()
}

/// d = N Δ + H's jet at perturber `t`.
fn denominator(jets: &[Report; 3], t: usize) -> Jet {
    lin(
        mul(table(jets, 0, t), table(jets, 2, t)),
        1.0,
        table(jets, 1, t),
        1.0,
    )
}

/// A ket's multipliers on its own tables and their first and second
/// tangents along the line (the module's "The three terms"), from its
/// tables' `[F, Ḟ, F̈]`, τ's jet `tau` and its own weight `w`: P, Q, R and a
/// one-function class's (a, b); zero on a guarded perturber.
#[expect(
    clippy::disallowed_macros,
    reason = "the multipliers, a double a perturber, as the reverse's own finish"
)]
fn finish(jets: &[Report; 3], tau: &[Jet], w: f64) -> [Multipliers; 3] {
    let count = jets[0].norm.len();
    let mut out: [Multipliers; 3] = std::array::from_fn(|_| Multipliers {
        p: vec![0.0; count],
        q: vec![0.0; count],
        r: vec![0.0; count],
        eta: (0.0, 0.0),
    });
    let c = amplitudes(jets);
    let one = one_function(jets);
    let mut eta_bar = [0.0; 3];
    for t in 0..count {
        let (c, tau) = (c[t], tau[t]);
        let (p, q, r) = if one.is_some() {
            // P = W c, Q = 0, R = τ c².
            let r = mul(tau, mul(c, c));
            eta_bar = lin(eta_bar, 1.0, r, 1.0);
            (c.map(|x| w * x), [0.0; 3], r)
        } else if guarded(&jets[0], t) {
            continue;
        } else {
            // P = −τ H u² + W c, Q = τ N u², R = τ N² u², u = 1 / d.
            let (n, h) = (table(jets, 0, t), table(jets, 1, t));
            let u = inv(denominator(jets, t));
            let tau_u2 = mul(tau, mul(u, u));
            (
                lin(mul(tau_u2, h), -1.0, c, w),
                mul(tau_u2, n),
                mul(tau_u2, mul(n, n)),
            )
        };
        for (k, m) in out.iter_mut().enumerate() {
            m.p[t] = p[k];
            m.q[t] = q[k];
            m.r[t] = r[k];
        }
    }
    if let Some((eta, s)) = one {
        let a = mul(eta_bar, inv(s));
        let b = mul(eta, a).map(|x| -2.0 * x);
        for (k, m) in out.iter_mut().enumerate() {
            m.eta = (a[k], b[k]);
        }
    }
    out
}

/// One ordered pair's six shifted norm passes of `class` along `along` at
/// the step `s`, each seeded with `bar` at its rung's even-stencil weight
/// (the module's "The three terms"), over the pair's `entry` at `blocks`,
/// its seed scaled into `scaled` (at least `bar`'s length); the stencil's
/// centre is the caller's.
#[expect(
    clippy::too_many_arguments,
    reason = "the walk, the pair, the line, the seed and the reverse's"
)]
#[track_caller]
fn pair_even<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (class, counts, batch, lens): (Class, &Counts, Batch, &[usize; 15]),
    (blocks, entry): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (along, s): ((&MoBlocks<D>, &EnergyInputs<'_>), f64),
    (bar, scaled): (&[f64], &mut [f64]),
    on: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (mut held, mut rest) = split_at_mut(work, lens.iter().sum());
    let line = [(along, 1.0)];
    for (k, weight) in LINE {
        for sign in [1.0, -1.0] {
            let t = sign * k * s;
            let coefficient = Stencil::Even.coefficient(sign, k, weight, s);
            for (to, b) in scaled.iter_mut().zip(bar) {
                *to = coefficient * b;
            }
            let e_core = moved(entry.e_core, &line, t, |d| d.e_core);
            let e_virt = moved(entry.e_virt, &line, t, |d| d.e_virt);
            let (at_inputs, at_blocks) = shift(
                gpu,
                lens,
                (blocks, entry),
                &line,
                t,
                &mut held,
                (&e_core, &e_virt),
            )?;
            reverse_into(
                gpu,
                class,
                counts,
                &at_blocks,
                (&at_inputs, &mut []),
                batch,
                Seed::Transition(&scaled[..bar.len()]),
                on,
                (&mut *lambda, frozen),
                host,
                &mut rest,
            )?;
        }
    }
    Ok(())
}
