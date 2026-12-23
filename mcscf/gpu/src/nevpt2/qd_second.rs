//! SC-QD-NEVPT2's third order: the second derivative Ë of the couplings'
//! bars along a line of every pair's inputs, x(s) with x′(0) = ẋ and
//! x″(0) = ẍ, forward over forward over the reverse pass of
//! [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint),
//! one order past [`super::qd_hvp`]'s pair walk, for a QD state's cubic
//! (`docs/nevpt2_cubic.md`, "The second line tangent", "A QD state"):
//! [`sc_effective_hamiltonian_second`], over the scratch
//! [`sc_effective_hamiltonian_second_scratch`] sizes. At one root and W = 1
//! it is [`class_energy_second`] of every class.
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

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::integrals::{Counts, MoBlocks};
use super::qd::{eight, states};
use super::qd_adjoint::off_diagonal;
use super::qd_hvp::{ZERO, pair_rungs_into, with_pair};
use super::sc::{Batch, Class, ClassEnergies, ClassEnergy, EnergyInputs, perturbers, walked};
use super::sc_adjoint::{
    EnergyBars, Report, Seed, fixed, joined, reverse_into, transition_len, whole_mut,
};
use super::sc_hvp::{LINE, class_energies_hvp_scratch, line_step, moved, shift, shifted_lens};
use super::sc_second::{
    Jet, Multipliers, Stencil, class_energy_second, combine, guarded, inv, lin, mul,
    second_scratch, walk,
};

const WHO: &str = "nevpt2::sc_effective_hamiltonian_second";

/// The `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_second`] takes over `counts` at `batch` with
/// `frozen` frozen orbitals before the correlated frame: one ordered pair's
/// transition dm1, dm2 and dm3 bars, `n_act² + n_act⁴ + n_act⁶`, beside the
/// larger of [`class_energies_hvp_scratch`]'s, whose shifted inputs and
/// reverse every finished class's walks take in turn, and Sijrs's
/// [`second_scratch`] beside a Λ of its own, `n_aux n_mo²`, which Sijrs's
/// bars land on before they are taken at tr W.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_scratch;
/// use fb_mcscf::nevpt2::qd_second::sc_effective_hamiltonian_second_scratch;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
/// use fb_mcscf::nevpt2::sc_second::second_scratch;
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

/// The second derivative of SC-QD-NEVPT2's couplings' bars along the line
/// whose first and second tangents are `line`'s (the module's three terms):
/// of every bar
/// [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major) over `pairs`
/// (n × n row-major over the MO blocks `blocks` on gpu0, every entry
/// given), each added onto, as that reverse pass lays them. Each tangent is
/// its blocks' and n² entries' tangents in `pairs`' layout (δ's unread,
/// every entry's shared fields the same, a transition's f3ca and f3ac
/// unread); the bars are `bars` (the shared fields' onto the first's, state
/// J's own RDMs' onto the J-th's), Λ's `lambda` (Λ's layout, the frozen
/// orbitals before the correlated frame), and each ordered pair's
/// transition dm1, dm2 and dm3 bars' second tangent is handed to
/// `transition(bra, ket, [dm1, dm2, dm3])`, in `scratch` and queued on
/// `gpu`'s stream, overwritten by the next pair. `scratch` and `host` hold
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
#[allow(
    clippy::too_many_arguments,
    reason = "sc_effective_hamiltonian_hvp's, the line in the directions' place"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the base reads, the kets' jets, the pairs, the kets' tangents and Sijrs, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the line's two tangents, each as sc_effective_hamiltonian_hvp's direction"
)]
#[allow(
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
                },
                &mut on,
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?;
        }
    }

    // Sijrs, which reads no RDM, at tr W: its bars onto a Λ and orbital
    // energies of its own, then taken at the trace.
    let mut sijrs = ClassEnergy::none();
    if walked(Class::Sijrs, counts) {
        let _sijrs = scope!("sijrs");
        let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
        let (mut own_lambda, mut rest) = split_at_mut(&mut work, lambda.len());
        gpu.stream().zero(&mut own_lambda)?;
        let (mut e_core, mut e_virt) = (vec![0.0; counts.core], vec![0.0; counts.virt]);
        let shared = &mut bars[0];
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
        (sijrs, _) = class_energy_second(
            gpu,
            Class::Sijrs,
            counts,
            blocks,
            &pairs[0],
            ((first.0, &first.1[0]), (second.0, &second.1[0])),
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
    }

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
#[allow(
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
#[allow(
    clippy::too_many_arguments,
    reason = "the walk, the pair, the line, the seed and the reverse's"
)]
#[allow(
    clippy::type_complexity,
    reason = "the seed beside the row it is scaled into"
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
