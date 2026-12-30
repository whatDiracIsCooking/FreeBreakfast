//! Runs the partially contracted NEVPT2 of one state backwards, class by
//! class.
//!
//! It is the port of `pc_class_energies_adjoint`
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`, "The PC reverse pass"; the
//! energy README's "The PC reverse pass" and "The conditioning floor") at
//! one state, for the gradient (`docs/nevpt2_gradient.md`, "The module and
//! its edges"). One class's reverse is [`class_energy_adjoint`], over the
//! scratch [`adjoint_scratch`] sizes; the eight together are
//! [`class_energies_adjoint`], over [`class_energies_adjoint_scratch`]'s.
//! Each adds the class energy's raw partial derivatives onto
//! [`EnergyBars`] and onto Λ through each slab's adjoint
//! ([`slab_adjoint`]). PC-QD-NEVPT2's couplings backwards at H̄ = W are
//! [`pc_effective_hamiltonian_adjoint`], over
//! [`pc_effective_hamiltonian_adjoint_scratch`]'s: the same walk, each
//! ket's with its bras beside it ("PC-QD" below).
//! [`pc_effective_hamiltonian_adjoint_seeds`] is that walk at several W̄
//! at once: each class's intermediates, solve, bras' T, slabs and `y` and
//! the kept span's basis formed once, each seed's multipliers a sum of the
//! batch's terms at its weights ("PC-QD" below) and its bars its own, over
//! [`pc_effective_hamiltonian_adjoint_seeds_scratch`]'s.
//!
//! # The solve backwards
//!
//! A tuple's energy is `−c bᵀ A⁺ b`, `A = K + Δ S`, `b = S x + S₁ h1`,
//! run by [`super::pc`]'s solve in the eigenbasis U of K over S's kept
//! range: `y = Tᵀ x + t1ᵀ h1` with `T = S U` and `t1 = S₁ᵀ U`,
//! `g = y / (λ + Δ)` and `E = −c Σ_k y_k g_k`. With U held,
//! `dE = ⟨ȳ, dy⟩ + ⟨M, Uᵀ dA U⟩`, so **no eigenvalue or eigenvector
//! derivative appears**: exact where S's kept rank is locally constant and K
//! annihilates S's dropped modes; the kept span's rotation below is the
//! rest. Each tuple gives the host its multipliers, `ȳ = −2c g`, a weight
//! `w = c g` and `∂E/∂Δ = g·w`; Sijr's and Srsi's `2 direct − exchange`
//! `w = 2g − g′` and, on its own row, `ȳ = −(4g − 2g′)` (Sijr, the partner
//! `g′` a row of the same read) or `ȳ = −(4g − g_x)` and `x̄ = g` on the
//! exchange row (Srsi, `g_x` the SrsiT slab's). `M = Σ_t g_t w_tᵀ` and
//! `M_Δ = Σ_t Δ_t g_t w_tᵀ` accumulate on gpu0 by gemms over each read's
//! rows, `T̄ = Σ_t x_t ȳ_tᵀ` and `t̄1 = Σ_t h1_t ȳ_tᵀ` by each einsum's
//! adjoint, which also gives the slab's bar and so Λ's, and `h1e_v`'s
//! (Si's on the dense copy of its columns the forward reads, permuted back
//! into the strided block). After the walk
//!
//! ```text
//! ∂E/∂K = U M Uᵀ        ∂E/∂S = T̄ Uᵀ + U M_Δ Uᵀ + Y        ∂E/∂S₁ = U t̄1ᵀ
//! ```
//!
//! S's and K's each symmetrized, as the solve symmetrized S and K, and
//! `∂E/∂Δ` onto the orbital energies Δ reads, `+` a virtual's and `−` a
//! core's.
//!
//! **The kept span's rotation** (the C++'s `pc_span_bar`; its gradient
//! README's "The kept span's rotation"), Y, where the cut drops a
//! mode. U lies in S's kept span, which moves with S: `S = V σ Vᵀ`, V's
//! first `n_d` columns `V_n` dropped and the rest `V_k` kept, moves `V_k`
//! by `V_n Θ`, `Θ_nl = (V_nᵀ dS V_k)_nl / (σ_l − σ_n)`, and so U by
//! `V_n Θ V_kᵀ U`. With `Ū = ∂E/∂U` at fixed S, K and S₁,
//!
//! ```text
//! Ū = S T̄ + S₁ t̄1 + K U (M + Mᵀ)        Y = V_n [(V_nᵀ Ū Uᵀ V_k) ⊘ (σ_l − σ_n)] V_kᵀ
//! ```
//!
//! (`S U (M_Δ + M_Δᵀ)` has no dropped part.) A null mode, which K
//! annihilates and which no row reaches, gives Y at round-off; a real mode
//! a raised conditioning floor drops gives a Y of the order of the energy's
//! own derivative, since K's part along it is of order √σ_n. The division
//! is on the host; a pair within σ's round-off of each other, `ε √d` of
//! S's largest, is undetermined and rotates nothing. S, K and S₁ are built
//! again and S diagonalized again after the walk: the walk has spent the
//! solve's scratch, and the same matrices give the same eigenbasis.
//!
//! **The conditioning floor** is the forward's, an argument: the cut drops
//! S's modes at or below `max(1e-13, 100 ε √d, floor)` of its largest
//! eigenvalue ([`super::pc`], "The cut"), the one `solve_class` the energy
//! and its reverse both run, so each is the other's at any floor.
//!
//! **Onto SC's block bars.** K is SC's Dyall block, S and S₁ RDMs or SC's
//! metric blocks regrouped ([`super::pc`]'s table), so each bar goes back
//! through the regrouping that built its matrix: K̄ onto the Dyall block's
//! bar (Sir's four blocks onto a12's and a13's), S̄ onto the metric's (Srs's
//! through the inverse of its permute, Srsi's onto dm1's own, Sr's and
//! Si's through their regrouping's einsum adjoint onto dm3's and dm3_h's,
//! Sir's blocks onto dm2's and its `S₂₂`'s three rows onto dm1's and
//! dm2's), S̄₁ onto dm2's, dm2_h's or (Sir) dm1's; then the class's
//! intermediates run backwards by [`super::sc_adjoint`]'s sweep, the last
//! built first, onto `h1e`'s, `h2e`'s, the RDMs' and f3's bars.
//!
//! **Refusals.** The solve is the forward's, and its poles the forward's,
//! checked after the walk: a class the energy refuses is refused here with
//! the energy's error, never summed in as zero, and on an error the bars
//! are unspecified. A fixed walk (below) meets none: its bars divide by no
//! λ + Δ. Sijrs is SC's ([`super::sc_adjoint`]'s reverse, its
//! energy alone returned).
//!
//! # The fixed walk
//!
//! Given the solve, every bar above is a polynomial in the inputs: `T = S
//! U` and `t1 = S₁ᵀ U`, the slab einsums' adjoints against `ȳ`, `U M Uᵀ`
//! and `T̄ Uᵀ + U M_Δ Uᵀ` onto K and S, and the span bar `Y` over `V`, σ
//! and `Ū`. The *fixed walk* is that walk with no solve: U, λ, V and σ,
//! `ȳ`, M, M_Δ and the orbital energies' bars are a caller's [`Held`],
//! and S, K and S₁ either held too, the base build's (one set of
//! matrices at the base inputs, so the walks there read what U, V and σ
//! came from), or its own inputs', built and symmetrized as the solve
//! builds them. Its bars are linear in the held multipliers and, at held
//! U, polynomials along a line of the inputs, which is what the
//! Hessian-vector product differentiates (`docs/nevpt2_hessian.md`,
//! "The Hessian-vector product"). [`class_energy_walk`] runs it, and runs
//! the own walk with what it ran at and read reported (y and each
//! tuple's Δ beside the multipliers), its S, K and S₁ kept; at its own
//! multipliers and matrices the fixed walk is the own walk's arithmetic.
//! [`class_couplings_walk`] is the same of a ket with its bras ("PC-QD"
//! below): each bra's `ȳ` on `y_{I←J}` held beside the ket's, each bra's
//! T and t1 built from its own transition metrics, unsymmetrized, at the
//! held U, and each bra's `y_{I←J}` reported. A fixed walk's report
//! leaves U, V, M, M_Δ, ȳ and the bras' ȳ empty: it ran at the held
//! set's. The Hessian-vector product's fixed walks ([`super::pc_hvp`],
//! "What it holds") hold no row: each takes its `ȳ` and the bras' from
//! its caller and hands over its y, the bras' and Δ a batch of tuples at
//! a time, through its own host end, inside its one pass over the batches
//! (the walk's batch hooks, private to the module tree).
//!
//! # The held set's storage
//!
//! U (`d × m`), V, M and M_Δ (`d × d` at most, `m ≤ d`) are a report's
//! d²-sized fields, 2 MiB each at n_act = 8 (d = 512), and its rows, y,
//! Δ, ȳ and each bra's, `shares · tuples · m` a share or a bra, Srsi's
//! y about 2.7 GiB at L-RSB: past the allocation record a step's body is
//! held to, and large host data is a `HeapBuf` (`docs/memory.md`, "The
//! budget"). They are [`Held`]'s type parameter: a `Vec` by default, what [`class_energy_walk`] and
//! [`class_couplings_walk`] report, or [`Pooled`], what
//! [`class_couplings_walk_pooled`] reports, each field on a slab of a
//! [`HeldPool`] and back in it when the field drops. The slabs are
//! `HeapBuf`s a step's `mem_budget` made through its `Budget`, the heap
//! kind ("The budget" there), owned by its `Output` and lent
//! to its body, so a report allocates nothing past the record and a
//! replay reuses the same slabs. Either reads as `[f64]`. A fixed walk
//! takes a held set of either, or one whose four fields are on the
//! device, [`Part`]s of its caller's scratch, which it copies from
//! without a turn through the host ([`HeldField`]): the Hessian-vector
//! product's ([`super::pc_hvp`]), whose held sets are made on the device
//! and take their rows a batch at a time from their caller.
//!
//! # PC-QD
//!
//! The coupling of the pair (I, J), `C_IJ = −c Σ_tk y_{I←J,tk} g_{J,tk}`
//! ([`super::pc`], "A transition entry"), is bilinear in its two rows over
//! ket J's one solve, so it runs backwards in ket J's walk: per ket and
//! class, J's own S, K and S₁ are solved once, each bra I's T and t1
//! (`T = S^(J,I)ᵀ U_J`, `t1 = S₁^(J,I)ᵀ U_J`, the transition metrics
//! unsymmetrized) are built beside them, and each slab is contracted into
//! the ket's `y` and every bra's `y_{I←J}`. With `g_I = y_{I←J} / (λ + Δ)`,
//! `w` the ket's weight row above, at the ket's weight W̄_JJ and each bra's
//! W̄_IJ:
//!
//! ```text
//! on y_{I←J}:  −W̄_IJ w
//! on y_J:      W̄_JJ ȳ_own − c W̄_IJ g_I    (Sijr's and Srsi's: −2 W̄_IJ g_I, and W̄_IJ g_I
//!                                           on the partner's or the exchange row)
//! M:           Σ_t a_t w_tᵀ, a = W̄_JJ g + Σ_I W̄_IJ g_I, and Δ a on M_Δ and ∂L/∂Δ = a·w
//! ```
//!
//! Each is linear in the weights, so the host walks a batch's rows once for
//! every seed: its terms, the ket's `g` and `ȳ_own` and each bra's `g_I`
//! and its rows on y_J, beside `w` and Δ, go up once, and a seed's `a` and
//! `ȳ` on y_J are a gemm over them at its weights, Srsi's exchange rows its
//! `a`, `Δ a` a dgmm and each bra's `ȳ` `−W̄_IJ w`; the couplings and
//! `∂L/∂Δ`'s terms are summed on the host once, a seed's `∂L/∂Δ` their sum
//! at its weights. At one state and W̄ = 1 every multiplier is the
//! one-state pass's to the bit. Each bra's bars go through its slab einsums
//! onto the slabs (and so Λ), `h1e_v`'s and its T̄ and t̄1; after the walk
//! `∂L/∂S^(J,I) = U_J T̄_Iᵀ` and `∂L/∂S₁^(J,I) = U_J t̄1_Iᵀ`,
//! **unsymmetrized**, go back through the class's regrouping and the
//! transition's intermediates onto the pair (J, I)'s transition dm1, dm2
//! and dm3 bars, with no (I, J) / (J, I) mean. The ket's M, M_Δ and T̄
//! collect every bra's share and go onto its own blocks as at one state,
//! and the kept span's rotation reads every bra's row too, `Ū += Σ_I S^(J,I) T̄_I + S₁^(J,I) t̄1_I`. A ket
//! the energy refuses is refused with
//! [`pc_effective_hamiltonian`](super::qd::pc_effective_hamiltonian)'s
//! error, naming the class and the state. The bars of a ket's row of
//! pairs are handed to the caller after its eight classes, in row-major
//! pair order, as SC-QD's callback takes them.
//!
//! # The uniform solve backwards
//!
//! [`uniform_class_adjoint`] runs [`super::pc`]'s "The uniform solve"
//! backwards at a symmetric W̄ on C, over [`uniform_adjoint_scratch`]'s.
//! In h′'s frame (`h′ = V e Vᵀ`) the multipliers on C′ are `C̄′ = Vᵀ W̄ V`,
//! and every ket N is a PC-QD ket of the one stacked pencil at
//! `λ = ω − e_N`, its bras every root's `y`: with `w_N` the ket's weight
//! row (`c g`, or `2 g − g′` of the pair forms), `Q_N = Σ_P C̄′_PN y_P` and
//! `a_N = Q_N / (ω + Δ − e_N)`,
//!
//! ```text
//! ȳ_P −= Σ_N C̄′_PN w_N     ȳ_N −= c a_N (−2 a_N, + a_N on the partner's or the exchange row)
//! M = Σ_N Σ_t a wᵀ          M_Δ = Σ_N Σ_t (Δ_t − e_N) a wᵀ          ∂/∂Δ_t = Σ_N a·w
//! ```
//!
//! and the frame's whole dependence on h′, e and V together, is
//! `h̄′ = V H̄′ Vᵀ`, `H̄′_KN = −Σ_tλ a_K w_N`, the resolvent `(z − h′)⁻¹`'s
//! derivative, with no eigenvector derivative. The stack's bars follow
//! the solve's above at `n d`: `Ā = U M Uᵀ` and `S̄ = U M_Δ Uᵀ + Y`, each
//! symmetrized as the pencil read them, Y the kept span's rotation with
//! `Ū = Σ_r B_r T̄_r + S₁_r t̄1_r + A U (M + Mᵀ)`; `B̄_r = U T̄_rᵀ` and
//! `S̄₁_r = U t̄1_rᵀ`, unsymmetrized. Pair (a, b)'s K̄ is Ā's block, its S̄
//! `S̄_(a,b) + Σ_c h′_bc Ā_(a,c) + V_bc B̄_(a,c)` and its S̄₁
//! `Σ_c V_bc S̄₁_(c; a)`, each back through the regrouping and
//! `make_transition`'s reverse onto that pair's bars; h̄′ takes
//! `Σ_a ⟨Ā_(a,c), S_(a,b)⟩` beside the frame's, and h̄ is h̄′ symmetrized
//! less its mean diagonal. A mode the pole rule skips for ket N, its
//! numerator at round-off, still carries that ket's multipliers: its term
//! is nothing in C, but its first order, `a_N` onto `ȳ_N`, is not, since
//! a bra's numerator need not vanish with the ket's (a symmetry's zero,
//! the open-shell cation's). On a pole, `ω + Δ − e_N` at round-off of
//! its terms, it carries none. Sijrs is its SC energy's reverse at
//! `tr W̄`.
//!
//! The classes' homogeneity sums, which no consumer reads, are not formed.
//!
//! [`uniform_class_walk`] is its fixed walk ("The fixed walk" above, over
//! the stack): U, ω, the stacked metric's V and σ, every root's ȳ, M,
//! M_Δ, the orbital energies' bars and H̄′ held, the stack its own
//! inputs', for [`super::pc_hvp`]'s uniform product.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut, Range};
use std::sync::{Arc, Mutex, PoisonError};

use contracts::debug_requires;
use fb_ci::srsi;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{HeapBuf, widest};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    Stream, part, part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::pc::{
    ClassEnergies, ClassEnergy, Poles, S3_METRIC, S3_ONE_BODY, SIR_S22, Solved, Walk, dispatch,
    finish, finish_over, frame, h1e_v_dims, make_pair, matrices, regroup_scratch, right_sides,
    stack, transition_matrices, u_at,
};
use super::qd::states;
use super::sc::{EnergyInputs, without_overlap};
use super::sc_adjoint::{
    self, EnergyBars, Seed, builds_adjoint, einsum_adjoint, einsum_adjoint_scratch, joined,
    offsets, rows_adjoint_scratch, transition_len, whole_mut,
};
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::{BlockSource, Counts, LambdaTarget, slab, slab_adjoint};
use crate::intermediates::{
    Intermediate, einsum, einsum_scratch, make, make_transition_adjoint,
    transition_derivative_scratch,
};

/// A class's reverse walk: its step and its scratch.
#[derive(Clone, Copy)]
struct Plan {
    step: usize,
    device: usize,
    pinned: usize,
}

/// One bra of a ket's couplings (the module's "PC-QD"): the transition
/// entry of the pair (J, I), bra J and ket I, whose coupling `C_IJ` reads
/// ket J's solve, and the weight `W̄_IJ` on it.
struct Bra<'b, 'a> {
    inputs: &'b EnergyInputs<'a>,
    /// `W̄_IJ`, one a seed.
    weights: Vec<f64>,
}

/// `spec`, a two-operand einsum `"A,B->O"`, with the output and operand
/// `k` swapping roles: `"O,B->A"` or `"O,A->B"`, the string of operand
/// `k`'s bar for a bar on the output (the module's "The solve
/// backwards").
///
/// # Errors
/// `InvalidConfig` for a string of another shape.
fn swapped(spec: &str, k: usize) -> Result<String> {
    let shape = || Error::config(format!("nevpt2 PC reverse: {spec} is not \"A,B->O\""));
    let (ins, out) = spec.split_once("->").ok_or_else(shape)?;
    let (a, b) = ins.split_once(',').ok_or_else(shape)?;
    Ok(match k {
        0 => format!("{out},{b}->{a}"),
        1 => format!("{out},{a}->{b}"),
        _ => return Err(shape()),
    })
}

/// The scratch of the einsum `spec` over operands of extents `a` and `b`
/// into `out`, and of each operand's bar.
fn contraction_scratch(spec: &str, a: &[usize], b: &[usize], out: &[usize]) -> Result<usize> {
    Ok(einsum_scratch(spec, &[a, b], out)?
        .max(einsum_scratch(&swapped(spec, 0)?, &[out, b], a)?)
        .max(einsum_scratch(&swapped(spec, 1)?, &[out, a], b)?))
}

/// The scratch the bars on a class's S and S₁ take on their way back
/// through the regrouping that built them.
fn back_scratch(class: Class, n: usize) -> Result<usize> {
    let all = [n; 6];
    Ok(match class {
        Class::Sr | Class::Si => einsum_adjoint_scratch(S3_METRIC, &[&all], 0, &all)?.max(
            einsum_adjoint_scratch(S3_ONE_BODY, &[&all[..4]], 0, &all[..4])?,
        ),
        Class::Sir => SIR_S22.iter().try_fold(0, |most, &(spec, _)| {
            let got = if spec.contains(',') {
                einsum_adjoint_scratch(spec, &[&all[..2], &all[..2]], 1, &all[..4])?
            } else {
                einsum_adjoint_scratch(spec, &[&all[..4]], 0, &all[..4])?
            };
            Ok::<_, Error>(most.max(got))
        })?,
        _ => 0,
    })
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`class_energy_adjoint`] takes for `class` over `counts` at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one, and `lwork` is syevd's
/// work at every order up to the class's basis size,
/// `fb_core_gpu::device::syevd_lwork(1..=d, …)` as
/// [`super::pc::scratch`]'s: the class's intermediates and their bars, T,
/// U, T̄, M and M_Δ (`d²` each), t1 and t̄1, then the largest of the
/// intermediates' builds, the solve's, the walk's (its slabs and their
/// bars, Si's dense `h1e_v` and its bar, `y` and `ȳ`, the weights, the
/// multipliers' terms, and their contractions) and the matrices' bars
/// after it (four `d²`, S̄₁, then the larger of the kept span's rotation,
/// the regrouping backwards and the intermediates' reverse); pinned, U or
/// the largest batch's host copies, `y` and each bra's and the
/// multipliers' terms read from them, `w`, Δ and a seed's weights. Sijrs's
/// is [`sc_adjoint::adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::adjoint_scratch;
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = adjoint_scratch(Class::Sir, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = adjoint_scratch(Class::Sir, &counts, Batch::Budget, 64).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn adjoint_scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    with_bras(class, counts, batch, lwork, (0, 1))
}

/// [`adjoint_scratch`] of a ket walked with `bras` transition entries
/// beside it (the module's "PC-QD"), over `seeds` seeds.
fn with_bras(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
    (bras, seeds): (usize, usize),
) -> Result<(usize, usize)> {
    if class == Class::Sijrs {
        return sc_adjoint::adjoint_scratch(class, counts, batch);
    }
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    reverse_plan(class, counts, width, lwork, bras, seeds).map(|p| (p.device, p.pinned))
}

/// The doubles one bra holds across a class's walk over `seeds` seeds:
/// its intermediates, T (`d²`) and t1, and each seed's bars on them.
fn bra_len(class: Class, n: usize, d: usize, seeds: usize) -> usize {
    let made: usize = transition_matrices(class).iter().map(|b| b.len(n)).sum();
    (1 + seeds) * (made + d * d + d * n1(class, n))
}

/// The most plans [`PLANS`] keeps on a thread before it starts again:
/// a bound on its few kilobytes, never a tuning, since a run plans a
/// few classes at a few widths. The table is bounded only: no step's
/// end clears it, as one clears the einsum's lowerings.
const PLANS_KEPT: usize = 1 << 10;

thread_local! {
    /// Each [`reverse_plan`] made on this thread, by its arguments: a
    /// batch's fit asks for the same plans at every walk.
    #[expect(clippy::type_complexity, reason = "the plan's arguments, and the plan")]
    static PLANS: RefCell<HashMap<(Class, Counts, usize, usize, usize, usize), Plan>> =
        RefCell::new(HashMap::new());
}

/// The reverse walk of `class` at a batch of `width`, 0 the whole extent,
/// with `bras` transition entries.
fn reverse_plan(
    class: Class,
    counts: &Counts,
    width: usize,
    lwork: usize,
    bras: usize,
    seeds: usize,
) -> Result<Plan> {
    let key = (class, *counts, width, lwork, bras, seeds);
    if let Some(plan) = PLANS.with_borrow(|kept| kept.get(&key).copied()) {
        return Ok(plan);
    }
    let plan = (|| -> Result<Plan> {
        let n = counts.act;
        let (d, extent) = sizes(class, counts);
        let step = if width == 0 {
            extent
        } else {
            width.min(extent)
        }
        .max(1);
        if tuples(class, counts, extent) == 0 {
            return Ok(Plan {
                step,
                device: 0,
                pinned: 0,
            });
        }
        let n1 = n1(class, n);
        let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
        let mut build = 0;
        for &b in matrices(class) {
            build = build.max(b.scratch(n)?).max(rows_adjoint_scratch(b, n)?);
        }
        let two = [n; 2];
        build = build.max(einsum_scratch("il,jk->ijkl", &[&two, &two], &[n; 4])?);
        let work = lwork.max(regroup_scratch(class, n)?);
        let solve = 7 * d * d + 3 * d + d * n1 + work;
        let y = shares(class) * tuples(class, counts, step) * d;
        let rows = tuples(class, counts, step) * d;
        let out = y_dims(class, counts, step, d);
        let td = t_dims(class, n, d);
        let (mut slabs_len, mut contract) = (0, 0);
        for &(block, spec, _, _) in walked(class) {
            let dims = slab_dims(block, counts, step);
            slabs_len += dims.iter().product::<usize>();
            contract = contract
                .max(block.scratch(counts, step))
                .max(contraction_scratch(spec, &dims, &td, &out)?);
        }
        let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
        if let Some(spec) = one_body(class) {
            contract = contract.max(contraction_scratch(
                spec,
                &h1e_dims,
                &t1_dims(class, n, d),
                &out,
            )?);
        }
        // The multipliers' seed-free terms: a's and ȳ's own rows', the
        // ket's and each bra's, Δ and a seed's weights.
        let count = tuples(class, counts, step);
        let terms = 2 * (1 + bras) * rows + count + 1 + bras;
        // Srsi's finish and terms on the device: λ, the orbital energies
        // and the terms' running sums held through the walk, the kernels'
        // scratch in the contractions'.
        let (on_card, kernels) = match class {
            Class::Srsi => (
                d + counts.core + counts.virt + srsi::sums_len((counts.core, counts.virt), bras),
                (srsi::finish_workspace_len((counts.core, counts.virt), step)
                    + srsi::FINISH_FIELDS)
                    .max(srsi::dots_len(count, bras)),
            ),
            _ => (0, 0),
        };
        let walk = 2 * (slabs_len + copy + y)
            + (3 + 2 * bras) * rows
            + terms
            + contract.max(kernels)
            + on_card;
        let span = 4 * d * d + d * n1 + d + work;
        let mut after = 4 * d * d + d * n1 + build.max(back_scratch(class, n)?).max(span);
        let mut setup = 0;
        if bras > 0 {
            // A bra's S and S₁ regrouped beside a d² temporary: before the
            // walk for its T, and after it for the span's Ū, held beside it.
            setup = (2 * d * d + d * n1 + work).max(build);
            after = d * d + after.max(setup);
        }
        // The kept span's basis, held through every seed's bars after the
        // walk, its eigensolve beside it once (`span_basis`).
        after = span_len(class, counts) + after.max(2 * d * d + d + work);
        Ok(Plan {
            step,
            device: (1 + seeds) * made
                + (2 + 3 * seeds) * d * d
                + (1 + seeds) * d * n1
                + bras * bra_len(class, n, d, seeds)
                + after.max(solve).max(walk).max(setup),
            // The batch's host copies: y and each bra's, the multipliers'
            // terms and w; a fixed walk's ȳ and each bra's in y's place.
            pinned: (d * d).max(y + bras * rows + terms + rows),
        })
    })()?;
    PLANS.with_borrow_mut(|kept| {
        if kept.len() >= PLANS_KEPT {
            kept.clear();
        }
        kept.insert(key, plan);
    });
    Ok(plan)
}

/// Returns the PC energy, cut and amplitudes of `class` for the state
/// `inputs`, and adds the class energy's raw partial derivatives onto
/// `bars` and onto Λ (the module's "The solve backwards").
///
/// The energy is over the MO blocks `blocks` on gpu0, as
/// [`class_energy`](super::pc::class_energy) gives them at `floor`; the
/// derivatives have the kept span's rotation among them where the cut
/// drops a mode: `lambda` is the Λ target ([`LambdaTarget`]), Λ
/// `[p][q][Q]` over every orbital and the frozen orbitals before the
/// correlated frame `counts` counts, or the block bars. Its slabs are
/// walked `batch` of the batch axis at a time, each read back through the
/// host end `host`; `scratch` and `host` hold [`adjoint_scratch`]'s
/// doubles at syevd's work over the class's orders, which this queries on
/// `gpu`; `info` and `host_info` one `i32` each, the eigensolves' flag. It
/// synchronizes a few times for the solve, a few times a slab and, where
/// the cut drops a mode, a few times for the span's rotation. Sijrs is
/// [`sc_adjoint::class_energy_adjoint`]'s, its energy alone.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`adjoint_scratch`]'s, or
/// a contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; the forward's `Numerical` refusals, naming the class (a
/// failed eigensolve, a metric with no positive eigenvalue, an intruder or
/// a denominator at round-off), with the bars then unspecified; an
/// intermediate's, a slab's, a contraction's, a copy's or a gemm's
/// failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    inputs.h1e.len() == counts.act.pow(2)
        && inputs.h2e.len() == counts.act.pow(4)
        && inputs.dm1.len() == counts.act.pow(2)
        && inputs.dm2.len() == counts.act.pow(4)
        && inputs.delta.len() == counts.act.pow(2),
    "the active arrays are n_act², n_act⁴"
)]
#[debug_requires(
    matches!(class, Class::Sijrs | Class::Sijr | Class::Srsi)
        || inputs.dm3.len() == counts.act.pow(6),
    "Sr's, Si's, Srs's, Sij's and Sir's dm3 is n_act⁶"
)]
#[debug_requires(
    !matches!(class, Class::Sr | Class::Si)
        || (inputs.f3ca.len() == counts.act.pow(6) && inputs.f3ac.len() == counts.act.pow(6)),
    "Sr's and Si's f3ca and f3ac are n_act⁶"
)]
#[debug_requires(
    inputs.h1e_v_sr.len() == counts.virt * counts.act
        && inputs.h1e_v_si.len() == counts.act * counts.core
        && inputs.h1e_v_sir.len() == counts.virt * counts.core,
    "the h1e_v are n_virt n_act, n_act n_core and n_virt n_core"
)]
#[debug_requires(
    bars.h1e.len() == inputs.h1e.len()
        && bars.h2e.len() == inputs.h2e.len()
        && bars.h1e_v_sr.len() == inputs.h1e_v_sr.len()
        && bars.h1e_v_si.len() == inputs.h1e_v_si.len()
        && bars.h1e_v_sir.len() == inputs.h1e_v_sir.len()
        && bars.dm1.len() == inputs.dm1.len()
        && bars.dm2.len() == inputs.dm2.len()
        && bars.dm3.len() == inputs.dm3.len()
        && bars.f3ca.len() == inputs.f3ca.len()
        && bars.f3ac.len() == inputs.f3ac.len()
        && bars.e_core.len() == inputs.e_core.len()
        && bars.e_virt.len() == inputs.e_virt.len(),
    "each bar is its field's length"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the forward's, and the bars and Λ"
)]
#[track_caller]
pub fn class_energy_adjoint<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    if class == Class::Sijrs {
        let of_sc = sc_adjoint::class_energy_adjoint(
            gpu, class, counts, blocks, inputs, batch, bars, lambda, host, scratch,
        )?;
        return Ok(ClassEnergy {
            energy: of_sc.energy,
            ..none()
        });
    }
    let (mut no_bars, mut scratch) = split_at_mut(scratch, 0);
    let ket = Ket {
        inputs,
        weights: std::iter::once(1.0).collect(),
        bras: &[],
    };
    let mut lambda = lambda;
    let (own, _) = reverse(
        gpu,
        class,
        counts,
        blocks,
        &ket,
        batch,
        floor,
        std::slice::from_mut(bars),
        (&mut no_bars, 0),
        std::slice::from_mut(&mut lambda),
        (host, host_info),
        &mut scratch,
        info,
    )?;
    Ok(own)
}

/// Records what a class's walk ran at and read (the module's "The fixed
/// walk"): the held set a fixed walk takes in place of its own solve and
/// multipliers.
///
/// Rows are the whole extent's, each tuple's `m` modes in [`super::pc`]'s
/// tuple order, `m` the kept count. Its four d²-sized fields, U, V, M and
/// M_Δ, and its rows, y, Δ, ȳ and each bra's, are `B`'s: a `Vec` by
/// default, or a [`HeldPool`]'s slabs, [`Pooled`] (the module's "The held
/// set's storage"), either read as `[f64]`; a fixed walk also takes the
/// four on the device, as [`Part`]s ([`HeldField`]), and its rows then a
/// batch at a time from its caller.
#[derive(Clone, Debug)]
pub struct Held<B = Vec<f64>> {
    /// U, `d × m` column-major. A fixed walk reports it empty: it ran at
    /// the held set's.
    pub u: B,
    /// K′'s eigenvalues λ, ascending, `m` of them.
    pub lambda: Vec<f64>,
    /// S's eigenvectors V, `d × d` column-major, the dropped first. A
    /// fixed walk reports it empty: it ran at the held set's.
    pub v: B,
    /// S's eigenvalues σ, ascending, `d` of them.
    pub sigma: Vec<f64>,
    /// The read `y`, Srsi's exchange rows after its own.
    pub y: B,
    /// Each tuple's Δ.
    pub delta: B,
    /// `ȳ`, laid as `y`. A fixed walk reports it empty: it ran at the
    /// held set's.
    pub y_bar: B,
    /// `M = Σ_t a_t w_tᵀ`, `m × m` column-major. A fixed walk reports it
    /// empty: it ran at the held set's.
    pub m: B,
    /// `M_Δ = Σ_t Δ_t a_t w_tᵀ`, `m × m` column-major. A fixed walk
    /// reports it empty.
    pub m_delta: B,
    /// The bar on the core orbital energies.
    pub core_bar: Vec<f64>,
    /// The bar on the virtual orbital energies.
    pub virt_bar: Vec<f64>,
    /// Each bra's read `y_{I←J}`, laid as `y`'s own rows, one bra after
    /// another (the module's "PC-QD"); empty with no bra.
    pub ys: B,
    /// Each bra's `ȳ` on `y_{I←J}`, laid as `ys`: `−W̄_IJ w` at an own
    /// walk; empty with no bra, and from a fixed walk, which ran at the
    /// held set's.
    pub ys_bar: B,
    /// A uniform walk's bar on the eigenframe's h′ through its
    /// denominators, `H̄′_KN = −Σ_tλ a_K w_N`, `n × n` row-major (the
    /// module's "The uniform solve backwards"); empty otherwise.
    pub h_frame: Vec<f64>,
}

impl Default for Held {
    fn default() -> Held {
        Held::empty()
    }
}

impl<B: Default> Held<B> {
    /// Every field empty.
    pub(super) fn empty() -> Held<B> {
        Held {
            u: B::default(),
            lambda: Vec::new(),
            v: B::default(),
            sigma: Vec::new(),
            y: B::default(),
            delta: B::default(),
            y_bar: B::default(),
            m: B::default(),
            m_delta: B::default(),
            core_bar: Vec::new(),
            virt_bar: Vec::new(),
            ys: B::default(),
            ys_bar: B::default(),
            h_frame: Vec::new(),
        }
    }
}

impl<B: HeldField> Held<B> {
    /// `InvalidConfig` unless every field a fixed walk reads is its
    /// length for `class` over `counts`, and `mats`, the held matrices'
    /// length, [`matrices_len`], or that and `bras` bras'
    /// [`transition_matrices_len`].
    fn fits(
        &self,
        class: Class,
        counts: &Counts,
        mats: Option<usize>,
        (bras, rows_given): (usize, bool),
    ) -> Status {
        let (d, extent) = sizes(class, counts);
        // The ket's matrices, or the ket's and every bra's.
        let own = matrices_len(class, counts);
        let mats = mats.map(|l| {
            if l == own + bras * transition_matrices_len(class, counts) {
                own
            } else {
                l
            }
        });
        let m = self.lambda.len();
        // A walk given its rows a batch at a time holds no ȳ.
        let rows = if rows_given {
            0
        } else {
            shares(class) * tuples(class, counts, extent) * m
        };
        let want = [
            ("U", self.u.doubles(), d * m),
            ("V", self.v.doubles(), d * d),
            ("σ", self.sigma.len(), d),
            ("ȳ", self.y_bar.host().len(), rows),
            ("M", self.m.doubles(), m * m),
            ("M_Δ", self.m_delta.doubles(), m * m),
            ("the core bar", self.core_bar.len(), counts.core),
            ("the virtual bar", self.virt_bar.len(), counts.virt),
            (
                "the matrices",
                mats.unwrap_or(0),
                if mats.is_some() {
                    matrices_len(class, counts)
                } else {
                    0
                },
            ),
        ];
        if m == 0 || m > d {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} fixed walk: {m} kept modes of {d}"
            )));
        }
        match want.iter().find(|(_, got, len)| got != len) {
            Some((what, got, len)) => Err(Error::config(format!(
                "nevpt2 PC {class:?} fixed walk: {what} is {got} doubles, not {len}"
            ))),
            None => Ok(()),
        }
    }
}

/// Holds the heap slabs a walk's report keeps its d²-sized fields and its
/// rows on (the module's "The held set's storage").
///
/// They are slabs a step's `mem_budget` made through its `Budget`, each
/// lent whole to one field, the shortest free one that holds it, and back
/// when the field drops. An own walk's report takes four slabs of `d²` and
/// one a row field.
///
/// ```
/// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
/// use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
///
/// let cap = Cap { written: Some(1 << 30), used: 1 << 30, reading: None };
/// let caps = Caps { device: vec![cap], host: cap };
/// let ledger = Ledger::new(caps, Backing::Host, vec![0], false);
/// let budget = ledger.budget("a");
/// let pool = HeldPool::new((0..4).map(|_| budget.heap::<f64>(64)).collect());
/// assert_eq!(pool.free(), 4);
/// ```
#[derive(Clone)]
pub struct HeldPool(Arc<Mutex<Vec<HeapBuf<f64>>>>);

impl HeldPool {
    /// The pool of `slabs`.
    #[must_use]
    pub fn new(slabs: Vec<HeapBuf<f64>>) -> HeldPool {
        HeldPool(Arc::new(Mutex::new(slabs)))
    }

    /// The slabs not lent.
    #[must_use]
    pub fn free(&self) -> usize {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).len()
    }

    /// The shortest free slab that holds `len` doubles, read as its first
    /// `len`, its contents unspecified; none for none; `InvalidConfig`
    /// naming `what` when no free slab holds them.
    fn lend(&self, what: &str, len: usize) -> Result<Pooled> {
        if len == 0 {
            return Ok(Pooled::default());
        }
        let slab = {
            let mut free = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let at = free
                .iter()
                .enumerate()
                .filter(|(_, s)| s.len() >= len)
                .min_by_key(|(_, s)| s.len())
                .map(|(k, _)| k)
                .ok_or_else(|| {
                    Error::config(format!(
                        "nevpt2 PC report: no free slab of the pool holds {what}'s {len} doubles"
                    ))
                })?;
            free.swap_remove(at)
        };
        Ok(Pooled {
            slab: Some(slab),
            len,
            home: Some(self.clone()),
        })
    }
}

/// A field of a pooled report: a [`HeldPool`]'s slab, read as its first
/// `len` doubles, back in the pool when it drops.
#[derive(Default)]
pub struct Pooled {
    slab: Option<HeapBuf<f64>>,
    len: usize,
    home: Option<HeldPool>,
}

impl std::fmt::Debug for HeldPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HeldPool {{ free: {} }}", self.free())
    }
}

impl std::fmt::Debug for Pooled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl Deref for Pooled {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        self.slab.as_ref().map_or(&[], |s| &s[..self.len])
    }
}

impl DerefMut for Pooled {
    fn deref_mut(&mut self) -> &mut [f64] {
        let len = self.len;
        self.slab.as_mut().map_or(&mut [], |s| &mut s[..len])
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        if let (Some(slab), Some(home)) = (self.slab.take(), &self.home) {
            // The pool's `Vec` kept its capacity when the slab was taken,
            // so the push allocates nothing.
            home.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(slab);
        }
    }
}

/// Says where a held set's d²-sized fields, U, V, M and M_Δ, are read from
/// (the module's "The held set's storage").
///
/// It is the host, a `Vec` or a [`Pooled`], put through the walk's host
/// end, or the device, a [`Part`] of the caller's scratch, copied on the
/// device.
pub trait HeldField {
    /// The doubles it holds.
    fn doubles(&self) -> usize;

    /// Its doubles on the host, which a walk reads its held rows from
    /// when given no batch hooks: a device field's none.
    fn host(&self) -> &[f64];

    /// It into the head of `dst`, a host field through `host`, the walk's
    /// host end, which holds `dst`.
    ///
    /// # Errors
    /// The copy's failure.
    ///
    /// # Panics
    /// If `host` is not home (an earlier read failed and took it), or a
    /// host field's `dst` is longer than the host end.
    fn onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        dst: &mut impl DeviceSliceMut<f64>,
    ) -> Status;

    /// `len` doubles of the heap kind beside a held set of this storage,
    /// for the rows a Hessian-vector product carries from one fixed walk
    /// to the next ([`super::pc_hvp`], "What it holds"): a [`Pooled`]'s
    /// a free slab of its pool, its contents unspecified; `None` of any
    /// other storage, whose caller holds them itself.
    ///
    /// # Errors
    /// `InvalidConfig` when no free slab of the pool holds `len` doubles.
    fn lend(&self, len: usize) -> Result<Option<Pooled>> {
        let _ = len;
        Ok(None)
    }
}

/// `from` into the head of `dst` through the host end `host`.
#[track_caller]
fn put_host<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    from: &[f64],
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut end = fb_mcscf::home(host, "nevpt2 PC's");
    let len = dst.len().min(from.len());
    end[..len].copy_from_slice(&from[..len]);
    *host = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(dst, 0, len), end)?
    )?);
    Ok(())
}

impl HeldField for Vec<f64> {
    fn doubles(&self) -> usize {
        self.as_slice().len()
    }

    fn host(&self) -> &[f64] {
        self
    }

    #[track_caller]
    fn onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        dst: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        put_host(self, gpu, host, dst)
    }
}

impl HeldField for Pooled {
    fn doubles(&self) -> usize {
        self.deref().len()
    }

    fn host(&self) -> &[f64] {
        self
    }

    fn lend(&self, len: usize) -> Result<Option<Pooled>> {
        self.home
            .as_ref()
            .map(|pool| pool.lend("a Hessian-vector product's rows", len))
            .transpose()
    }

    #[track_caller]
    fn onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        dst: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        put_host(self, gpu, host, dst)
    }
}

impl HeldField for Part<'_, f64> {
    fn doubles(&self) -> usize {
        DeviceSlice::len(self)
    }

    fn host(&self) -> &[f64] {
        &[]
    }

    #[track_caller]
    fn onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        _: &mut Option<H>,
        dst: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let len = dst.len().min(DeviceSlice::len(self));
        gpu.stream()
            .copy_device(&mut part_mut(dst, 0, len), &part(self, 0, len))
    }
}

/// Where a walk's report goes: `false` none, `true` a `Vec` each field,
/// a [`HeldPool`] its d²-sized fields and its rows on the pool's slabs.
pub(super) trait Report {
    /// The storage of U, V, M, M_Δ and the rows.
    type Buf: DerefMut<Target = [f64]> + Default;
    /// Whether the walk reports.
    fn on(&self) -> bool;
    /// `len` zeros, the field `what`, held.
    fn lend(&self, what: &str, len: usize) -> Result<Self::Buf>;
    /// `from`, the field `what`, held.
    fn hold(&self, what: &str, from: &[f64]) -> Result<Self::Buf> {
        let mut held = self.lend(what, from.len())?;
        held.copy_from_slice(from);
        Ok(held)
    }
}

/// A fixed walk's rows a batch at a time, in place of its held set's `ȳ`
/// and its report's y (the module's "The fixed walk"): the walk asks for
/// each batch's `ȳ` before it walks the batch back, and hands over what
/// the batch read, so no row-long copy is formed on either side. A batch
/// is the tuples `ts`, a run of [`super::pc`]'s tuple order on whole
/// extent rows, so Sijr's partner rows and Srsi's exchange rows are in
/// it; its rows are laid as [`Held`]'s, `ts.len() · m` a share or a bra,
/// `m` the held set's kept count.
pub(super) trait Rows<H> {
    /// The batch's `ȳ`, share by share, into `y_bar`, and each bra's,
    /// bra by bra, into `ys_bar`.
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]);

    /// What the batch read: its y share by share, each bra's `y_{I←J}`
    /// and each tuple's Δ.
    fn read(&mut self, ts: Range<usize>, y: &[f64], ys: &[f64], delta: &[f64]);

    /// The same y and each bra's on the device, `y` and `ys`, the walk's
    /// host end `host` free to use; nothing by default.
    ///
    /// # Errors
    /// A copy's or a gemm's failure.
    fn on_device(
        &mut self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        ts: Range<usize>,
        (y, ys): (Part<'_, f64>, Part<'_, f64>),
    ) -> Status {
        let _ = (gpu, host, ts, y, ys);
        Ok(())
    }
}

impl Report for bool {
    type Buf = Vec<f64>;

    fn on(&self) -> bool {
        *self
    }

    #[expect(
        clippy::disallowed_macros,
        reason = "the Vec report of the layer's own callers; a step's report is a HeldPool's"
    )]
    fn lend(&self, _: &str, len: usize) -> Result<Vec<f64>> {
        Ok(vec![0.0; len])
    }

    fn hold(&self, _: &str, from: &[f64]) -> Result<Vec<f64>> {
        Ok(from.to_vec())
    }
}

impl Report for &HeldPool {
    type Buf = Pooled;

    fn on(&self) -> bool {
        true
    }

    fn lend(&self, what: &str, len: usize) -> Result<Pooled> {
        let mut held = HeldPool::lend(self, what, len)?;
        held.fill(0.0);
        Ok(held)
    }
}

impl Report for Option<&HeldPool> {
    type Buf = Pooled;

    fn on(&self) -> bool {
        self.is_some()
    }

    fn lend(&self, what: &str, len: usize) -> Result<Pooled> {
        match self {
            Some(pool) => <&HeldPool as Report>::lend(pool, what, len),
            None => Ok(Pooled::default()),
        }
    }
}

/// The doubles of a class's S, K and S₁ held one after another: `d²`
/// each of S and K, symmetrized, then S₁, row-major `d × n1`; none for
/// Sijrs.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::matrices_len;
/// use fb_mrpt::class::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// assert_eq!(matrices_len(Class::Sijr, &counts), 2 * 9);
/// assert_eq!(matrices_len(Class::Sr, &counts), 2 * 27 * 27 + 27 * 3);
/// ```
#[must_use]
pub fn matrices_len(class: Class, counts: &Counts) -> usize {
    let d = sizes(class, counts).0;
    2 * d * d + d * n1(class, counts.act)
}

/// Returns the doubles of one bra's transition metrics a walk with bras
/// keeps after the ket's [`matrices_len`]: S^(J,I), `d²` unsymmetrized,
/// then S₁^(J,I), row-major `d × n1`; none for Sijrs.
///
/// A walk at the base inputs reads them as it reads the ket's: a build's
/// atomics differ by their rounding, which the solve amplifies by 1 /
/// kept.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::{matrices_len, transition_matrices_len};
/// use fb_mrpt::class::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// assert_eq!(transition_matrices_len(Class::Sijr, &counts), 9);
/// assert_eq!(matrices_len(Class::Sr, &counts) - transition_matrices_len(Class::Sr, &counts), 27 * 27);
/// ```
#[must_use]
pub fn transition_matrices_len(class: Class, counts: &Counts) -> usize {
    let d = sizes(class, counts).0;
    d * d + d * n1(class, counts.act)
}

/// Runs [`class_energy_adjoint`] of `class` but Sijrs, through the walk
/// the fixed walk shares (the module's "The fixed walk").
///
/// With `held` none it is [`class_energy_adjoint`]'s walk at its own
/// solve, and its S, K and S₁ go into `keep`, [`matrices_len`] doubles,
/// when given. With `held`, it is the fixed walk at the held set and, when
/// given, the held matrices at the base inputs, else its own inputs' S, K
/// and S₁. It returns the class's energy at the multipliers it ran at,
/// and, with `report`, what it ran at and read, else an empty [`Held`].
/// Its scratch is [`adjoint_scratch`]'s.
///
/// # Errors
/// [`class_energy_adjoint`]'s; `InvalidConfig` for Sijrs (SC's, with no
/// solve) or a held set or matrices of the wrong lengths.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's, and the held set, the kept matrices and the report"
)]
#[track_caller]
pub fn class_energy_walk<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    (batch, floor): (Batch, f64),
    held: Option<(&Held, Option<Part<'_, f64>>)>,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    (keep, report): (Option<&mut PartMut<'_, f64>>, bool),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Held)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (mut no_bars, mut scratch) = split_at_mut(scratch, 0);
    class_couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, 1.0),
        &[],
        (batch, floor),
        held,
        bars,
        &mut no_bars,
        lambda,
        (keep, report),
        (host, host_info),
        &mut scratch,
        info,
    )
    .map(|(own, _, out)| (own, out))
}

/// Runs [`class_energy_walk`] of the ket `inputs` at its weight `W̄_JJ`
/// with its `bras` beside it, each the pair (J, I)'s transition entry and
/// its `W̄_IJ` (the module's "PC-QD").
///
/// With `held` none it is the ket's walk of
/// [`pc_effective_hamiltonian_adjoint`], its own solve's, and with `held`
/// the fixed walk at the held set, each bra's `ȳ` on `y_{I←J}` the held
/// [`Held::ys_bar`] (the bras' weights then unread). Either way each bra's
/// T and t1 are formed from its own entry's transition metrics,
/// unsymmetrized, at the held or solved U: a fixed walk reads them from
/// held matrices of [`matrices_len`] and a [`transition_matrices_len`] a
/// bra, the ket's and then each bra's in `bras`' order, as an own walk
/// keeps them in a `keep` that long (a walk at the base inputs reads the
/// base walk's), and else builds them, the bras' rows join Ū for the kept
/// span's rotation, and each bra's transition dm1, dm2 and dm3 bars are
/// added onto its set of `pair_bars`, `transition_len` doubles a bra laid
/// dm1, dm2, dm3, the rest onto `bars` and Λ. It returns the ket's class
/// energy, each bra's coupling `C_IJ` (an own walk's; zeros at a fixed
/// one) and, with `report`, what it ran at and read, each bra's `y_{I←J}`
/// and `ȳ` among it. With no bra it is [`class_energy_walk`].
/// [`pc_effective_hamiltonian_adjoint_scratch`]'s at the bras' count plus
/// one holds its scratch.
///
/// # Errors
/// [`class_energy_walk`]'s; `InvalidConfig` for `pair_bars` under the
/// bras' transition bars or a held set whose [`Held::ys_bar`] is not the
/// bras' rows.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_walk's, and the bras and their bars"
)]
#[track_caller]
pub fn class_couplings_walk<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, weight): (&EnergyInputs<'_>, f64),
    bras: &[(&EnergyInputs<'_>, f64)],
    (batch, floor): (Batch, f64),
    held: Option<(&Held, Option<Part<'_, f64>>)>,
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    lambda: impl LambdaTarget,
    (keep, report): (Option<&mut PartMut<'_, f64>>, bool),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<f64>, Held)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, floor),
        (held, None),
        bars,
        pair_bars,
        lambda,
        (keep, report),
        (host, host_info),
        scratch,
        info,
    )
}

/// Runs [`class_couplings_walk`] with its report on `pool`'s slabs (the
/// module's "The held set's storage").
///
/// They are U, V, M, M_Δ and the rows, y, Δ, ȳ and the bras', each a
/// [`Pooled`], back in the pool when it drops, λ, σ and the orbital-energy
/// bars `Vec`s as [`class_couplings_walk`]'s. The same arithmetic, so its
/// report is [`class_couplings_walk`]'s with `report` to the bit. `held`
/// may be either storage's.
///
/// # Errors
/// [`class_couplings_walk`]'s; `InvalidConfig` when no free slab of
/// `pool` holds a field.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "class_couplings_walk's, its report the pool"
)]
#[track_caller]
pub fn class_couplings_walk_pooled<B, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, weight): (&EnergyInputs<'_>, f64),
    bras: &[(&EnergyInputs<'_>, f64)],
    (batch, floor): (Batch, f64),
    held: Option<(&Held<B>, Option<Part<'_, f64>>)>,
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    lambda: impl LambdaTarget,
    (keep, pool): (Option<&mut PartMut<'_, f64>>, &HeldPool),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<f64>, Held<Pooled>)>
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, floor),
        (held, None),
        bars,
        pair_bars,
        lambda,
        (keep, pool),
        (host, host_info),
        scratch,
        info,
    )
}

/// [`class_couplings_walk`]'s body, its report `report`'s, its held set
/// `B`'s.
#[expect(clippy::too_many_arguments, reason = "class_couplings_walk's")]
#[expect(
    clippy::type_complexity,
    reason = "each bra's entry and weight, as the reverse takes them"
)]
#[track_caller]
pub(super) fn couplings_walk<B, R, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, weight): (&EnergyInputs<'_>, f64),
    bras: &[(&EnergyInputs<'_>, f64)],
    (batch, floor): (Batch, f64),
    (held, rows): (
        Option<(&Held<B>, Option<Part<'_, f64>>)>,
        Option<&mut dyn Rows<H>>,
    ),
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    lambda: impl LambdaTarget,
    (keep, report): (Option<&mut PartMut<'_, f64>>, R),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<f64>, Held<R::Buf>)>
where
    B: HeldField,
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    if class == Class::Sijrs {
        return Err(Error::config(
            "nevpt2 PC fixed walk: Sijrs is SC's, with no solve to hold",
        ));
    }
    if let Some(k) = &keep
        && k.len() < matrices_len(class, counts)
    {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} fixed walk: the kept matrices' buffer is {} doubles, under {}",
            k.len(),
            matrices_len(class, counts)
        )));
    }
    let plen = transition_len(counts.act);
    if pair_bars.len() < bras.len() * plen {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} walk: the pairs' bars are {} doubles, under {} bras' {plen}",
            pair_bars.len(),
            bras.len()
        )));
    }
    let bras: Vec<Bra<'_, '_>> = bras
        .iter()
        .map(|&(inputs, weight)| Bra {
            inputs,
            weights: std::iter::once(weight).collect(),
        })
        .collect();
    let ket = Ket {
        inputs,
        weights: std::iter::once(weight).collect(),
        bras: &bras,
    };
    let mut lambda = lambda;
    let (own, mut couplings, held) = walk_back(
        gpu,
        class,
        counts,
        blocks,
        &ket,
        (batch, floor),
        held,
        rows,
        std::slice::from_mut(bars),
        (pair_bars, plen),
        std::slice::from_mut(&mut lambda),
        (host, host_info),
        (keep, report),
        scratch,
        info,
    )?;
    Ok((own, couplings.swap_remove(0), held))
}

/// A class with no perturber, or Sijrs's walk but its energy.
fn none() -> ClassEnergy {
    ClassEnergy {
        energy: 0.0,
        dropped: 0,
        cut: 0.0,
        kept: 0.0,
        u: Vec::new(),
        g: Vec::new(),
    }
}

/// A ket's own entry, the weight `W̄_JJ` on its energy, one a seed, and
/// its bras.
struct Ket<'k, 'a> {
    inputs: &'k EnergyInputs<'a>,
    weights: Vec<f64>,
    bras: &'k [Bra<'k, 'a>],
}

/// The intermediates `built` of `lens` into `made`, each after those it
/// reads, over `inputs`; a transition entry's (`transition`) without the
/// terms that read no RDM. Enqueue-only.
#[track_caller]
fn build(
    gpu: &GpuResources,
    n: usize,
    inputs: &EnergyInputs<'_>,
    (built, lens, transition): (&[Intermediate], &[usize], bool),
    made: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let at = offsets(lens);
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(made, at[k]);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
            .iter()
            .zip(&at)
            .zip(lens)
            .map(|((&b, &o), &len)| (b, part(&done, o, len)))
            .collect();
        let mut out = part_mut(&mut tail, 0, lens[k]);
        make(gpu, which, n, inputs, &earlier, &mut out, region)?;
        if transition {
            without_overlap(gpu, which, n, inputs.delta, &mut out, region)?;
        }
    }
    Ok(())
}

/// The reverse of one class of the ket `ket` and its bras (the module's
/// "The solve backwards" and "PC-QD") over its seeds, one walk:
/// [`class_energy_adjoint`]'s at the ket's weight, and each bra's coupling
/// backwards at its own, seed `s`'s transition bars onto `pair_bars`' set
/// for that bra (`plen` doubles a bra: dm1, dm2, dm3 laid one after
/// another, seed `s`'s bras at `s` times theirs), the rest onto `bars[s]`
/// and `lambdas[s]`. The intermediates, the solve, the bras' T and each
/// batch's slabs and `y` are formed once for every seed; each seed's
/// multipliers, walk backwards and bars after it are its own, the kept
/// span's basis shared. It returns the ket's class energy and each
/// seed's bras' couplings. Its errors are [`class_energy_adjoint`]'s, and
/// `InvalidConfig` for `bars`, `lambdas` or a bra's weights not one a
/// seed.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's, the ket's bras and their bars"
)]
#[track_caller]
fn reverse<H, I, L>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    ket: &Ket<'_, '_>,
    batch: Batch,
    floor: f64,
    bars: &mut [EnergyBars<'_>],
    (pair_bars, plen): (&mut impl DeviceSliceMut<f64>, usize),
    lambdas: &mut [L],
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<Vec<f64>>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    L: LambdaTarget,
{
    let (own, couplings, _) = walk_back(
        gpu,
        class,
        counts,
        blocks,
        ket,
        (batch, floor),
        None::<(&Held, _)>,
        None,
        bars,
        (pair_bars, plen),
        lambdas,
        (host, host_info),
        (None, false),
        scratch,
        info,
    )?;
    Ok((own, couplings))
}

/// The walk [`reverse`] and [`class_energy_walk`] share: with `held` none,
/// [`reverse`]'s, at the multipliers its own solve gives; with `held`, the
/// fixed walk (the module's "The fixed walk"), each bra's `ȳ` the held
/// set's. Its
/// matrices go into `keep` (an own walk's, [`matrices_len`] doubles), and
/// with `report` what it ran at and read comes back filled; else the
/// returned [`Held`] is empty.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's, the ket's bras and their bars, and the held set"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the class's intermediates, its solve, its bras' T, its walk backwards and the bars after it, in order"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the couplings, the orbital energies' bars and a report's rows"
)]
#[expect(
    clippy::type_complexity,
    reason = "the ket's class energy, each seed's bras' couplings and the held set"
)]
#[track_caller]
fn walk_back<B, R, H, I, L>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    ket: &Ket<'_, '_>,
    (batch, floor): (Batch, f64),
    fixed: Option<(&Held<B>, Option<Part<'_, f64>>)>,
    mut batched: Option<&mut dyn Rows<H>>,
    bars: &mut [EnergyBars<'_>],
    (pair_bars, plen): (&mut impl DeviceSliceMut<f64>, usize),
    lambdas: &mut [L],
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (mut keep, rep): (Option<&mut PartMut<'_, f64>>, R),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<Vec<f64>>, Held<R::Buf>)>
where
    B: HeldField,
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    L: LambdaTarget,
{
    let report = rep.on();
    let inputs = ket.inputs;
    let nbra = ket.bras.len();
    let k = ket.weights.len();
    if k == 0
        || bars.len() != k
        || lambdas.len() != k
        || ket.bras.iter().any(|b| b.weights.len() != k)
        || (k > 1 && (fixed.is_some() || report))
        || (batched.is_some() && fixed.is_none())
    {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} reverse: {k} seeds take as many bar sets, Λ targets and weights \
             a bra, and are given {} and {}; a fixed or reported walk is one seed's, and rows a \
             batch at a time a fixed walk's",
            bars.len(),
            lambdas.len()
        )));
    }
    let (n, nc) = (counts.act, counts.core);
    let (d, extent) = sizes(class, counts);
    if tuples(class, counts, extent) == 0 {
        return Ok((none(), vec![vec![0.0; nbra]; k], Held::empty()));
    }
    if let Some((h, mats)) = &fixed {
        let given = batched.is_some();
        h.fits(
            class,
            counts,
            mats.as_ref().map(DeviceSlice::len),
            (nbra, given),
        )?;
        let rows = tuples(class, counts, extent) * h.lambda.len();
        if nbra > 0 && !given && h.ys_bar.host().len() != nbra * rows {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} fixed walk: the bras' ȳ is {} doubles, not {nbra} bras' {rows}",
                h.ys_bar.host().len()
            )));
        }
    }
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    // The widest batch whose plan fits the scratch and the host end.
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let least = reverse_plan(class, counts, 1, lwork, nbra, k)?;
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |x: usize| x.saturating_mul(size_of::<f64>());
            let room = (bytes(scratch.len()) as u64, bytes(host_len) as u64);
            widest(&widths, room, |w| {
                reverse_plan(class, counts, w, lwork, nbra, k)
                    .map_or((usize::MAX, usize::MAX), |p| {
                        (bytes(p.device), bytes(p.pinned))
                    })
            })
            .ok_or_else(|| {
                Error::config(format!(
                    "nevpt2 PC {class:?} reverse: a batch of one row takes {} doubles of scratch \
                     and {} of its host end, and the budget holds {} and {host_len}",
                    least.device,
                    least.pinned,
                    scratch.len()
                ))
            })?
        }
    };
    let plan = reverse_plan(class, counts, width, lwork, nbra, k)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} reverse: its scratch is {} doubles and its host end {}, under \
             the {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let step = plan.step;
    let n1 = n1(class, n);
    let di = dispatch(class, d)?;
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    let tbuilt = transition_matrices(class);
    let tlens: Vec<usize> = tbuilt.iter().map(|b| b.len(n)).collect();
    let tmade_len: usize = tlens.iter().sum();
    let (mut made, mut rest) = split_at_mut(scratch, made_len);
    // Each seed's bars past the one walk's: the intermediates', T̄, t̄1,
    // M and M_Δ, a seed's at `s` times its length.
    let (mut made_bar, mut rest) = split_at_mut(&mut rest, k * made_len);
    let (mut t, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t1, mut rest) = split_at_mut(&mut rest, d * n1);
    let (mut u, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t_bars, mut rest) = split_at_mut(&mut rest, k * d * d);
    let (mut t1_bars, mut rest) = split_at_mut(&mut rest, k * d * n1);
    let (mut mggs, mut rest) = split_at_mut(&mut rest, k * d * d);
    let (mut mgg_deltas, mut rest) = split_at_mut(&mut rest, k * d * d);
    // Each bra's intermediates, T and t1, and each seed's bars on them.
    let (mut b_made, mut rest) = split_at_mut(&mut rest, nbra * tmade_len);
    let (mut b_made_bar, mut rest) = split_at_mut(&mut rest, k * nbra * tmade_len);
    let (mut b_t, mut rest) = split_at_mut(&mut rest, nbra * d * d);
    let (mut b_t1, mut rest) = split_at_mut(&mut rest, nbra * d * n1);
    let (mut b_t_bar, mut rest) = split_at_mut(&mut rest, k * nbra * d * d);
    let (mut b_t1_bar, mut region) = split_at_mut(&mut rest, k * nbra * d * n1);

    // The intermediates, each after those it reads, as the forward's.
    build(
        gpu,
        n,
        inputs,
        (built, &lens, false),
        &mut made,
        &mut region,
    )?;
    let made = part(&made, 0, made_len);
    let offs = offsets(&lens);
    let get = |which: Intermediate| -> Part<'_, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(&made, offs[j], lens[j])
    };

    // The forward's solve: T and t1, and λ, the cut and U on the host.
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let mut seen = Held::empty();
    let d2 = d * d;
    let solved = match &fixed {
        None => {
            // U stays on the device, read into the report from its
            // tenant below: d·m doubles, past the allocation record at
            // n_act = 8.
            let solved = walk.solve_class(
                class,
                &get,
                d,
                floor,
                (&mut t, &mut t1),
                &mut region,
                false,
                info,
            )?;
            // The solve's S, K and S₁, V and σ, where `solve_class` left
            // them in its region: S and K symmetrized at 0 and d², V at
            // 2d², σ at 7d², S₁ at 7d² + 3d.
            if let Some(keep) = keep.as_deref_mut() {
                let on = gpu.stream();
                let s1_at = 7 * d2 + 3 * d;
                for (to, from, len) in [(0, 0, d2), (d2, d2, d2), (2 * d2, s1_at, d * n1)] {
                    let mut to = part_mut(keep, to, len);
                    on.copy_device(&mut to, &part(&region, from, len))?;
                }
            }
            if report {
                seen.v = walk.read(&part(&region, 2 * d2, d2), |x| rep.hold("V", x))??;
                seen.sigma = walk.read(&part(&region, 7 * d2, d), <[f64]>::to_vec)?;
            }
            solved
        }
        Some((h, _)) => {
            let m = h.lambda.len();
            let dropped = d - m;
            let s_max = h.sigma[d - 1];
            Solved {
                lambda: h.lambda.clone(),
                dropped,
                cut: if dropped > 0 {
                    h.sigma[dropped - 1] / s_max
                } else {
                    0.0
                },
                kept: h.sigma[dropped] / s_max,
                u: Vec::new(),
            }
        }
    };
    let m = solved.lambda.len();
    let mi = dispatch(class, m)?;
    let mut u = part_mut(&mut u, 0, d * m);
    match &fixed {
        Some((h, _)) => h.u.onto(gpu, walk.host, &mut u)?,
        None => gpu
            .stream()
            .copy_device(&mut u, &part(&region, u_at(d), d * m))?,
    }
    let u = part(&u, 0, d * m);
    if report && fixed.is_none() {
        seen.u = walk.read(&u, |x| rep.hold("U", x))??;
    }
    // A fixed walk's T = S U and t1 = S₁ᵀ U over the held matrices, or
    // its own inputs' (the module's "The fixed walk").
    if let Some((_, mats)) = &fixed {
        let (mut s_own, mut rest) = split_at_mut(&mut region, d2);
        let (mut k_own, mut rest) = split_at_mut(&mut rest, d2);
        let (mut s1_own, mut rest) = split_at_mut(&mut rest, d * n1);
        let (mut raw_s, mut rest) = split_at_mut(&mut rest, d2);
        let (mut raw_k, mut work) = split_at_mut(&mut rest, d2);
        let (s, s1) = match mats {
            Some(x) => (part(x, 0, d2), part(x, 2 * d2, d * n1)),
            None => {
                rebuilt(
                    &walk,
                    class,
                    &get,
                    (&mut s_own, &mut k_own, &mut s1_own),
                    (&mut raw_s, &mut raw_k),
                    &mut work,
                )?;
                (part(&s_own, 0, d2), part(&s1_own, 0, d * n1))
            }
        };
        let mut t = part_mut(&mut t, 0, d * m);
        gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &s, di, 0.0, &mut t, mi)?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let mut t1 = part_mut(&mut t1, 0, n1 * m);
            gpu.gemm(
                OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, &mut t1, mi,
            )?;
        }
    }
    let rows_all = tuples(class, counts, extent) * m;
    let sh_all = shares(class);
    if report {
        seen.y = rep.lend("y", sh_all * rows_all)?;
        seen.ys = rep.lend("the bras' y", nbra * rows_all)?;
        seen.delta = rep.lend("Δ", tuples(class, counts, extent))?;
        // A fixed walk ran at the held set's ȳ: its report leaves them
        // empty, not a row-long copy.
        if fixed.is_none() {
            seen.y_bar = rep.lend("ȳ", sh_all * rows_all)?;
            seen.ys_bar = rep.lend("the bras' ȳ", nbra * rows_all)?;
        }
    }
    let on = gpu.stream();
    on.zero(&mut made_bar)?;
    on.zero(&mut t_bars)?;
    on.zero(&mut t1_bars)?;
    on.zero(&mut mggs)?;
    on.zero(&mut mgg_deltas)?;

    // Each bra's T = Sᵀ U and t1 = S₁ᵀ U over its transition metrics, as
    // the forward's transition entry (`super::pc`, "A transition entry").
    let toffs = offsets(&tlens);
    on.zero(&mut b_made_bar)?;
    on.zero(&mut b_t_bar)?;
    on.zero(&mut b_t1_bar)?;
    // Each bra's S^(J,I) and S₁^(J,I) after the ket's matrices: read from
    // the held matrices when they hold them (a walk at the base inputs),
    // else built and, into `keep` when it holds them, kept.
    let (own_len, bra_len) = (
        matrices_len(class, counts),
        transition_matrices_len(class, counts),
    );
    let held_bras = match &fixed {
        Some((_, Some(x))) if x.len() == own_len + nbra * bra_len => Some(x),
        _ => None,
    };
    let mut keep_bras = keep.filter(|k| fixed.is_none() && k.len() >= own_len + nbra * bra_len);
    for (b, bra) in ket.bras.iter().enumerate() {
        let mut tmade = part_mut(&mut b_made, b * tmade_len, tmade_len);
        build(
            gpu,
            n,
            bra.inputs,
            (tbuilt, &tlens, true),
            &mut tmade,
            &mut region,
        )?;
        let tmade = part(&tmade, 0, tmade_len);
        let tget = |which: Intermediate| -> Part<'_, f64> {
            let j = tbuilt.iter().position(|&x| x == which).unwrap_or(0);
            part(&tmade, toffs[j], tlens[j])
        };
        let (mut s, mut rest) = split_at_mut(&mut region, d * d);
        let (mut no_k, mut rest) = split_at_mut(&mut rest, 0);
        let (mut tmp, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);
        let of_bra = Walk {
            gpu,
            counts,
            inputs: bra.inputs,
            host: &mut *walk.host,
            host_info: &mut *walk.host_info,
        };
        let at = own_len + b * bra_len;
        let (s, s1) = match held_bras {
            Some(x) => (part(x, at, d * d), part(x, at + d * d, d * n1)),
            None => {
                of_bra.regroup(
                    class,
                    &tget,
                    false,
                    (&mut s, &mut no_k, &mut s1),
                    &mut tmp,
                    &mut work,
                )?;
                if let Some(k) = keep_bras.as_deref_mut() {
                    let on = gpu.stream();
                    on.copy_device(&mut part_mut(k, at, d * d), &part(&s, 0, d * d))?;
                    on.copy_device(&mut part_mut(k, at + d * d, d * n1), &part(&s1, 0, d * n1))?;
                }
                (part(&s, 0, d * d), part(&s1, 0, d * n1))
            }
        };
        let mut tb = part_mut(&mut b_t, b * d * d, d * m);
        gpu.gemm(
            OP_T, OP_T, mi, di, di, 1.0, &u, di, &s, di, 0.0, &mut tb, mi,
        )?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let mut t1b = part_mut(&mut b_t1, b * d * n1, n1 * m);
            gpu.gemm(
                OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, &mut t1b, mi,
            )?;
        }
    }
    let b_t = part(&b_t, 0, nbra * d * d);
    let b_t1 = part(&b_t1, 0, nbra * d * n1);

    // The walk backwards. Sir's second slab reads T's second block.
    let td = t_dims(class, n, m);
    let t_len: usize = td.iter().product();
    let t = part(&t, 0, d * m);
    let t_block = |b: usize| part(&t, b * (d / 2) * m, t_len);
    let bra_block = |r: usize, b: usize| part(&b_t, r * d * d + b * (d / 2) * m, t_len);
    let t1d = t1_dims(class, n, m);
    let t1p = part(&t1, 0, n1 * m);
    let bra_t1 = |r: usize| part(&b_t1, r * d * n1, n1 * m);
    // Each seed's bras' weights, couplings and orbital energies' bars.
    let weights: Vec<Vec<f64>> = (0..k)
        .map(|s| ket.bras.iter().map(|b| b.weights[s]).collect())
        .collect();
    let mut energy = 0.0;
    let mut couplings = vec![vec![0.0; nbra]; k];
    // An own walk's seed-free sums (the module's "PC-QD"): the bras'
    // couplings, and the orbital energies' bars a term at a time, the
    // ket's own then each bra's, each seed's their sum at its weights.
    let terms = 1 + nbra;
    let mut shared_couplings = vec![0.0; nbra];
    let mut core_terms = vec![0.0; terms * nc];
    let mut virt_terms = vec![0.0; terms * counts.virt];
    let mut poles = Poles::new();
    let (mut core_bars, mut virt_bars) = match &fixed {
        None => (
            vec![vec![0.0; counts.core]; k],
            vec![vec![0.0; counts.virt]; k],
        ),
        Some((h, _)) => (vec![h.core_bar.clone()], vec![h.virt_bar.clone()]),
    };
    let slabs_len = |nb: usize| -> usize {
        walked(class)
            .iter()
            .map(|w| slab_dims(w.0, counts, nb).iter().product::<usize>())
            .sum()
    };
    // Srsi's finish and terms run on the device (`fb_ci::srsi`), so y
    // stays there but for a report or a caller's rows: λ, the orbital
    // energies and the terms' running sums at the region's tail.
    let (nv, on_card) = (counts.virt, class == Class::Srsi);
    let held_len = match on_card {
        true => m + nc + nv + srsi::sums_len((nc, nv), nbra),
        false => 0,
    };
    let cut = region.len() - held_len;
    let (mut walk_region, mut held_srsi) = split_at_mut(&mut region, cut);
    let (mut lambda_d, mut rest) = split_at_mut(&mut held_srsi, if on_card { m } else { 0 });
    let (mut ec_d, mut rest) = split_at_mut(&mut rest, if on_card { nc } else { 0 });
    let (mut ev_d, mut sums) = split_at_mut(&mut rest, if on_card { nv } else { 0 });
    if on_card {
        walk.put(&mut lambda_d, solved.lambda.iter().copied())?;
        walk.put(&mut ec_d, inputs.e_core.iter().copied())?;
        walk.put(&mut ev_d, inputs.e_virt.iter().copied())?;
        on.zero(&mut sums)?;
    }
    let (lambda_d, ec_d, ev_d) = (
        part(&lambda_d, 0, lambda_d.len()),
        part(&ec_d, 0, ec_d.len()),
        part(&ev_d, 0, ev_d.len()),
    );
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + step).min(extent);
        let nb = b1 - b0;
        let count = tuples(class, counts, nb);
        let rows = count * m;
        let sh = shares(class);
        let ci = dispatch(class, count)?;
        let out = y_dims(class, counts, nb, m);
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let (mut y, mut rest) = split_at_mut(&mut walk_region, sh * rows);
        let (mut y_bar, mut rest) = split_at_mut(&mut rest, sh * rows);
        let (mut gs, mut rest) = split_at_mut(&mut rest, rows);
        let (mut gd, mut rest) = split_at_mut(&mut rest, rows);
        let (mut ws, mut rest) = split_at_mut(&mut rest, rows);
        let (mut xs, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut x_bars, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
        let (mut h1e_bar, mut rest) = split_at_mut(&mut rest, copy);
        let (mut ys, mut rest) = split_at_mut(&mut rest, nbra * rows);
        let (mut ys_bar, mut rest) = split_at_mut(&mut rest, nbra * rows);
        // The seed-free terms of a and of ȳ's own rows, the ket's then
        // each bra's, Δ, and a seed's weights on them.
        let (mut a_terms, mut rest) = split_at_mut(&mut rest, terms * rows);
        let (mut y_terms, mut rest) = split_at_mut(&mut rest, terms * rows);
        let (mut delta, mut rest) = split_at_mut(&mut rest, count);
        let (mut seed_weights, mut work) = split_at_mut(&mut rest, terms);
        on.zero(&mut y)?;
        on.zero(&mut ys)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let mut x = part_mut(&mut xs, at, len);
            slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
            let x = part(&x, 0, len);
            let ops = [(x, &dims[..]), (t_block(tb), &td[..])];
            let mut yo = part_mut(&mut y, share * rows, rows);
            einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            // A bra's walk reads no exchange rows.
            if share == 0 {
                for r in 0..nbra {
                    let ops = [(x, &dims[..]), (bra_block(r, tb), &td[..])];
                    let mut yo = part_mut(&mut ys, r * rows, rows);
                    einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
                }
            }
            at += len;
        }
        // The batch's h1e_v, Si's columns laid dense, and its share of y.
        let block_si = || Block::of(&[n, nc], &[0, b0], &[n, nb]);
        let dense = Block::whole(&[n, nb]);
        if class == Class::Si {
            let from = (&inputs.h1e_v_si, &block_si());
            permute(gpu, 1.0, from, 0.0, (&mut h1e_copy, &dense))?;
        }
        let one = one_body(class).map(|spec| {
            let h1e_v = match class {
                Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                Class::Si => part(&h1e_copy, 0, copy),
                _ => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
            };
            (spec, h1e_v)
        });
        if let Some((spec, h1e_v)) = one {
            let ops = [(h1e_v, &h1e_dims[..]), (t1p, &t1d[..])];
            let mut yo = part_mut(&mut y, 0, rows);
            einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            for r in 0..nbra {
                let ops = [(h1e_v, &h1e_dims[..]), (bra_t1(r), &t1d[..])];
                let mut yo = part_mut(&mut ys, r * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            }
        }
        // The batch's host copies in the walk's host end (`reverse_plan`'s
        // pinned): y and each bra's y, read once for every seed, then the
        // multipliers' seed-free terms (a's, ȳ's own rows', w and Δ) and a
        // seed's weights, each uploaded from where it lies. A download
        // lands at the end's head, so the bras' y go down first and step
        // aside for y.
        let read = (sh + nbra) * rows;
        let (y_at, w_at) = (read + terms * rows, read + 2 * terms * rows);
        let (delta_at, weights_at) = (w_at + rows, w_at + rows + count);
        let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
        if on_card {
            // The batch's energy and poles: the kernel's fields down.
            let (mut partials, mut fields) =
                split_at_mut(&mut work, srsi::finish_workspace_len((nc, nv), nb));
            let mut fields = part_mut(&mut fields, 0, srsi::FINISH_FIELDS);
            let of_y = part(&y, 0, sh * rows);
            let energies = (&ec_d, &ev_d);
            srsi::finish(
                gpu,
                (nc, nv),
                (b0, b1),
                &of_y,
                &lambda_d,
                energies,
                None,
                &mut partials,
                &mut fields,
            )?;
            end = turn_read!(on.download(end, &part(&fields, 0, srsi::FINISH_FIELDS))?)?;
            let f = &end[..srsi::FINISH_FIELDS];
            energy -= f[0];
            poles.merge((f[3], f[4]), (f[5], f[6]), f[7]);
        }
        if !on_card || report || batched.is_some() {
            if nbra > 0 {
                end = turn_read!(on.download(end, &part(&ys, 0, nbra * rows))?)?;
                end.copy_within(..nbra * rows, sh * rows);
            }
            end = turn_read!(on.download(end, &part(&y, 0, sh * rows))?)?;
            // Δ in its place in the end, read there by the report,
            // `batched` and the multipliers' upload.
            deltas(
                (inputs.e_core, inputs.e_virt),
                class,
                (b0, b1),
                &mut end[delta_at..delta_at + count],
            );
        }
        let (yh, rest) = end.split_at_mut(sh * rows);
        let ysh = &rest[..nbra * rows];
        let delta_h = &rest[delta_at - sh * rows..][..count];
        if !on_card {
            finish(
                counts,
                inputs,
                class,
                (b0, b1),
                yh,
                &solved.lambda,
                &mut energy,
                None,
                &mut poles,
            );
        }
        // The batch's rows in the whole extent's, share by share.
        let first = tuples(class, counts, b0) * m;
        let whole = |s: usize| s * rows_all + first..s * rows_all + first + rows;
        let ts = tuples(class, counts, b0)..tuples(class, counts, b0) + count;
        if report {
            for s in 0..sh {
                seen.y[whole(s)].copy_from_slice(&yh[s * rows..(s + 1) * rows]);
            }
            seen.delta[ts.clone()].copy_from_slice(delta_h);
            for r in 0..nbra {
                seen.ys[whole(r)].copy_from_slice(&ysh[r * rows..(r + 1) * rows]);
            }
        }
        if let Some(to) = batched.as_deref_mut() {
            to.read(ts.clone(), yh, ysh, delta_h);
        }
        if fixed.is_none() && on_card {
            // The terms written where the seeds' gemms read them, their
            // sums onto the walk's running totals.
            let mut dots = part_mut(&mut work, 0, srsi::dots_len(count, nbra));
            let read = (part(&y, 0, sh * rows), part(&ys, 0, nbra * rows));
            srsi::terms(
                gpu,
                (nc, nv),
                (b0, b1),
                nbra,
                (&read.0, &read.1),
                &lambda_d,
                (&ec_d, &ev_d),
                (&mut a_terms, &mut y_terms),
                (&mut ws, &mut delta),
                &mut dots,
                &mut sums,
            )?;
        } else if fixed.is_none() {
            let (yh, rest) = end.split_at_mut(sh * rows);
            let (ysh, rest) = rest.split_at_mut(nbra * rows);
            let (g_h, rest) = rest.split_at_mut(rows);
            let (gb_h, rest) = rest.split_at_mut(nbra * rows);
            let (p_h, rest) = rest.split_at_mut(rows);
            let (q_h, rest) = rest.split_at_mut(nbra * rows);
            let (w_h, _) = rest.split_at_mut(rows);
            // Sijr's bras' terms add onto a partner's rows.
            if class == Class::Sijr {
                q_h.fill(0.0);
            }
            Terms {
                g: g_h,
                gb: gb_h,
                p: p_h,
                q: q_h,
                w: w_h,
                ys: ysh,
                couplings: &mut shared_couplings,
                core_bar: &mut core_terms,
                virt_bar: &mut virt_terms,
            }
            .walk(
                counts,
                (inputs.e_core, inputs.e_virt),
                class,
                (b0, b1),
                yh,
                &solved.lambda,
            );
            for (dst, from) in [
                (&mut a_terms, read),
                (&mut y_terms, y_at),
                (&mut ws, w_at),
                (&mut delta, delta_at),
            ] {
                end = up(on, dst, end, from)?;
            }
        }
        *walk.host = Some(end);
        if let Some(to) = batched.as_deref_mut() {
            let device = (part(&y, 0, sh * rows), part(&ys, 0, nbra * rows));
            to.on_device(gpu, walk.host, ts.clone(), device)?;
        }
        // Each seed in turn over the batch's one read: its multipliers, M
        // and M_Δ, and its walk backwards onto its own bars and Λ.
        for (s, (bars, lambda)) in bars.iter_mut().zip(lambdas.iter_mut()).enumerate() {
            let mut mgg = part_mut(&mut mggs, s * d * d, m * m);
            let mut mgg_delta = part_mut(&mut mgg_deltas, s * d * d, m * m);
            if let Some(given) = batched.as_deref_mut() {
                // The batch's ȳ and each bra's from the caller, in the
                // host end's head, each up from it in turn.
                let (own, theirs) = (sh * rows, nbra * rows);
                let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
                {
                    let (y_bar_h, rest) = end.split_at_mut(own);
                    given.bars(ts.clone(), y_bar_h, &mut rest[..theirs]);
                }
                end = turn_read!(on.upload(&mut part_mut(&mut y_bar, 0, own), end)?)?;
                if theirs > 0 {
                    end.copy_within(own..own + theirs, 0);
                    end = turn_read!(on.upload(&mut part_mut(&mut ys_bar, 0, theirs), end)?)?;
                }
                *walk.host = Some(end);
            } else if let Some((h, _)) = &fixed {
                let y_bar_of = (0..sh).flat_map(|s| h.y_bar.host()[whole(s)].iter().copied());
                walk.put(&mut y_bar, y_bar_of)?;
                if nbra > 0 {
                    let ys_bar_of =
                        (0..nbra).flat_map(|r| h.ys_bar.host()[whole(r)].iter().copied());
                    walk.put(&mut ys_bar, ys_bar_of)?;
                }
            } else {
                // The seed's multipliers from the batch's terms at its
                // weights: a and ȳ's own rows a gemm each over the terms,
                // Srsi's exchange rows a itself, Δ a, and each bra's ȳ
                // −W̄_IJ w.
                let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
                end[weights_at] = ket.weights[s];
                end[weights_at + 1..weights_at + terms].copy_from_slice(&weights[s]);
                end = up(on, &mut seed_weights, end, weights_at)?;
                *walk.host = Some(end);
                if rows > 0 {
                    let (ri, ti) = (dispatch(class, rows)?, dispatch(class, terms)?);
                    let of = part(&seed_weights, 0, terms);
                    let from = part(&a_terms, 0, terms * rows);
                    gpu.gemm(
                        OP_N, OP_N, ri, 1, ti, 1.0, &from, ri, &of, ti, 0.0, &mut gs, ri,
                    )?;
                    let from = part(&y_terms, 0, terms * rows);
                    let mut own = part_mut(&mut y_bar, 0, rows);
                    gpu.gemm(
                        OP_N, OP_N, ri, 1, ti, 1.0, &from, ri, &of, ti, 0.0, &mut own, ri,
                    )?;
                    let a = part(&gs, 0, rows);
                    if sh == 2 {
                        on.copy_device(&mut part_mut(&mut y_bar, rows, rows), &a)?;
                    }
                    let delta = part(&delta, 0, count);
                    gpu.dgmm(
                        fb_core_gpu::device::RIGHT,
                        mi,
                        ci,
                        &a,
                        mi,
                        &delta,
                        &mut gd,
                        mi,
                    )?;
                    let w_rows = part(&ws, 0, rows);
                    for (r, &wb) in weights[s].iter().enumerate() {
                        let mut to = part_mut(&mut ys_bar, r * rows, rows);
                        gpu.geam(
                            OP_N, OP_N, mi, ci, -wb, &w_rows, mi, 0.0, &w_rows, mi, &mut to, mi,
                        )?;
                    }
                }
                if report {
                    for x in 0..sh {
                        let from = part(&y_bar, x * rows, rows);
                        walk.read(&from, |v| seen.y_bar[whole(x)].copy_from_slice(v))?;
                    }
                    for r in 0..nbra {
                        let from = part(&ys_bar, r * rows, rows);
                        walk.read(&from, |v| seen.ys_bar[whole(r)].copy_from_slice(v))?;
                    }
                }
                // M += Σ_t a_t w_tᵀ and M_Δ += Σ_t Δ_t a_t w_tᵀ, each
                // row-major count × m read column-major as its m × count
                // transpose.
                let w_rows = part(&ws, 0, rows);
                for (of, to) in [
                    (part(&gs, 0, rows), &mut mgg),
                    (part(&gd, 0, rows), &mut mgg_delta),
                ] {
                    gpu.gemm(
                        OP_N, OP_T, mi, mi, ci, 1.0, &of, mi, &w_rows, mi, 1.0, to, mi,
                    )?;
                }
            }
            let mut t_bar = part_mut(&mut t_bars, s * d * d, d * m);
            let mut t1_bar = part_mut(&mut t1_bars, s * d * n1, n1 * m);
            // This seed's bras' T̄ and t̄1, bra r's at r.
            let mut bt_bar = part_mut(&mut b_t_bar, s * nbra * d * d, nbra * d * d);
            let mut bt1_bar = part_mut(&mut b_t1_bar, s * nbra * d * n1, nbra * d * n1);
            // The one-body einsum backwards: t̄1, and h1e_v's bar (Si's on
            // its dense copy, permuted back into the strided block); each
            // bra's t̄1 and its share of h1e_v's.
            if let Some((spec, h1e_v)) = one {
                let rows_of = swapped(spec, 0)?;
                let of_t1 = swapped(spec, 1)?;
                // (ȳ, t1, t̄1) of the ket, then of each bra.
                let sources = std::iter::once((part(&y_bar, 0, rows), t1p, None))
                    .chain((0..nbra).map(|r| (part(&ys_bar, r * rows, rows), bra_t1(r), Some(r))));
                if class == Class::Si {
                    on.zero(&mut h1e_bar)?;
                }
                for (bar, t1_of, which) in sources {
                    let bar = (bar, &out[..]);
                    let ops = [bar, (h1e_v, &h1e_dims[..])];
                    match which {
                        None => {
                            let to = (&mut t1_bar, &t1d[..]);
                            einsum(gpu, &of_t1, &ops, None, 1.0, to, &mut work)?;
                        }
                        Some(r) => {
                            let mut to = part_mut(&mut bt1_bar, r * d * n1, n1 * m);
                            einsum(gpu, &of_t1, &ops, None, 1.0, (&mut to, &t1d), &mut work)?;
                        }
                    }
                    let ops = [bar, (t1_of, &t1d[..])];
                    match class {
                        Class::Sr => {
                            let mut to = part_mut(&mut bars.h1e_v_sr, b0 * n, nb * n);
                            let to = (&mut to, &h1e_dims[..]);
                            einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut work)?;
                        }
                        Class::Si => {
                            let to = (&mut h1e_bar, &h1e_dims[..]);
                            einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut work)?;
                        }
                        _ => {
                            let mut to = part_mut(&mut bars.h1e_v_sir, b0 * nc, nb * nc);
                            let to = (&mut to, &h1e_dims[..]);
                            einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut work)?;
                        }
                    }
                }
                if class == Class::Si {
                    let from = (&h1e_bar, &dense);
                    permute(gpu, 1.0, from, 1.0, (&mut bars.h1e_v_si, &block_si()))?;
                }
            }
            // Each slab einsum backwards: T̄ and the slab's bar, and each
            // bra's T̄ and share of it, onto Λ.
            on.zero(&mut x_bars)?;
            let mut at = 0;
            for &(block, spec, share, tb) in walked(class) {
                let dims = slab_dims(block, counts, nb);
                let len = dims.iter().product::<usize>();
                let bar = (part(&y_bar, share * rows, rows), &out[..]);
                let x = (part(&xs, at, len), &dims[..]);
                let mut x_bar = part_mut(&mut x_bars, at, len);
                let mut tb_bar = part_mut(&mut t_bar, tb * (d / 2) * m, t_len);
                einsum(
                    gpu,
                    &swapped(spec, 1)?,
                    &[bar, x],
                    None,
                    1.0,
                    (&mut tb_bar, &td),
                    &mut work,
                )?;
                einsum(
                    gpu,
                    &swapped(spec, 0)?,
                    &[bar, (t_block(tb), &td[..])],
                    None,
                    1.0,
                    (&mut x_bar, &dims),
                    &mut work,
                )?;
                if share == 0 {
                    for r in 0..nbra {
                        let bar = (part(&ys_bar, r * rows, rows), &out[..]);
                        let mut tb_bar = part_mut(&mut bt_bar, r * d * d + tb * (d / 2) * m, t_len);
                        einsum(
                            gpu,
                            &swapped(spec, 1)?,
                            &[bar, x],
                            None,
                            1.0,
                            (&mut tb_bar, &td),
                            &mut work,
                        )?;
                        einsum(
                            gpu,
                            &swapped(spec, 0)?,
                            &[bar, (bra_block(r, tb), &td[..])],
                            None,
                            1.0,
                            (&mut x_bar, &dims),
                            &mut work,
                        )?;
                    }
                }
                slab_adjoint(
                    gpu,
                    counts,
                    blocks,
                    block,
                    b0..b1,
                    &part(&x_bar, 0, len),
                    &mut *lambda,
                    &mut work,
                )?;
                at += len;
            }
        }
        b0 = b1;
    }
    if on_card && fixed.is_none() {
        // The walk's sums down once: the ket's then each bra's core and
        // virtual bars' terms, then each bra's coupling.
        let (core_at, virt_at) = (terms * nc, terms * (nc + nv));
        let half = srsi::sums_len((nc, nv), nbra) / 2;
        walk.read(&part(&sums, 0, half), |x| {
            core_terms.copy_from_slice(&x[..core_at]);
            virt_terms.copy_from_slice(&x[core_at..virt_at]);
            shared_couplings.copy_from_slice(&x[virt_at..half]);
        })?;
    }
    if fixed.is_none() {
        for s in 0..k {
            let at = std::iter::once(ket.weights[s]).chain(weights[s].iter().copied());
            for (j, c) in at.enumerate() {
                let (core, virt) = (&core_terms[j * nc..][..nc], &virt_terms[j * counts.virt..]);
                for (to, v) in core_bars[s].iter_mut().zip(core) {
                    *to += c * v;
                }
                for (to, v) in virt_bars[s].iter_mut().zip(&virt[..counts.virt]) {
                    *to += c * v;
                }
            }
            couplings[s].copy_from_slice(&shared_couplings);
        }
    }
    // A fixed walk's bars divide by no λ + Δ: only a solve meets a pole.
    if fixed.is_none() {
        poles.check(class, d)?;
    }
    if let Some((h, _)) = &fixed {
        h.m.onto(gpu, walk.host, &mut part_mut(&mut mggs, 0, m * m))?;
        h.m_delta
            .onto(gpu, walk.host, &mut part_mut(&mut mgg_deltas, 0, m * m))?;
    }
    if report && fixed.is_none() {
        seen.m = walk.read(&part(&mggs, 0, m * m), |x| rep.hold("M", x))??;
        seen.m_delta = walk.read(&part(&mgg_deltas, 0, m * m), |x| rep.hold("M_Δ", x))??;
    }
    let b_made = part(&b_made, 0, nbra * tmade_len);
    let made = part(&made, 0, made_len);

    // The kept span's basis where the cut drops a mode, S, K, V, S₁ and
    // σ, once for every seed (the module's "The kept span's rotation").
    let spans = fixed.is_none() && solved.dropped > 0;
    let (mut basis, mut region) =
        split_at_mut(&mut region, if spans { span_len(class, counts) } else { 0 });
    let sigma = match spans {
        true => span_basis(&mut walk, class, &get, &mut basis, &mut region, info)?,
        false => Vec::new(),
    };
    let basis = part(&basis, 0, basis.len());
    let (n4, n6) = (n.pow(4), n.pow(6));
    let n2 = n * n;
    for (s, bars) in bars.iter_mut().enumerate() {
        let (t_bar, t1_bar, mgg, mgg_delta) = (
            part(&t_bars, s * d * d, d * m),
            part(&t1_bars, s * d * n1, n1 * m),
            part(&mggs, s * d * d, m * m),
            part(&mgg_deltas, s * d * d, m * m),
        );
        let b_t_bar = part(&b_t_bar, s * nbra * d * d, nbra * d * d);
        let b_t1_bar = part(&b_t1_bar, s * nbra * d * n1, nbra * d * n1);
        let mut made_bar = part_mut(&mut made_bar, s * made_len, made_len);

        // The bras' share of Ū for the kept span's rotation:
        // Σ_I S^(J,I) T̄_I + S₁^(J,I) t̄1_I, d × m column-major (S row-major
        // the column-major Sᵀ, T̄ row-major d × m the column-major T̄ᵀ).
        let held = if nbra > 0 && solved.dropped > 0 {
            d * m
        } else {
            0
        };
        let (mut u_bar, mut region) = split_at_mut(&mut region, held);
        if held > 0 {
            for (b, bra) in ket.bras.iter().enumerate() {
                let tmade = part(&b_made, b * tmade_len, tmade_len);
                let tget = |which: Intermediate| -> Part<'_, f64> {
                    let j = tbuilt.iter().position(|&x| x == which).unwrap_or(0);
                    part(&tmade, toffs[j], tlens[j])
                };
                let (mut s, mut rest) = split_at_mut(&mut region, d * d);
                let (mut no_k, mut rest) = split_at_mut(&mut rest, 0);
                let (mut tmp, mut rest) = split_at_mut(&mut rest, d * d);
                let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);
                let of_bra = Walk {
                    gpu,
                    counts,
                    inputs: bra.inputs,
                    host: &mut *walk.host,
                    host_info: &mut *walk.host_info,
                };
                let at = own_len + b * bra_len;
                let (s, s1) = match held_bras {
                    Some(x) => (part(x, at, d * d), part(x, at + d * d, d * n1)),
                    None => {
                        of_bra.regroup(
                            class,
                            &tget,
                            false,
                            (&mut s, &mut no_k, &mut s1),
                            &mut tmp,
                            &mut work,
                        )?;
                        (part(&s, 0, d * d), part(&s1, 0, d * n1))
                    }
                };
                let beta = if b == 0 { 0.0 } else { 1.0 };
                let tb_bar = part(&b_t_bar, b * d * d, d * m);
                gpu.gemm(
                    OP_T, OP_T, di, mi, di, 1.0, &s, di, &tb_bar, mi, beta, &mut u_bar, di,
                )?;
                if n1 > 0 {
                    let n1i = dispatch(class, n1)?;
                    let t1b_bar = part(&b_t1_bar, b * d * n1, n1 * m);
                    gpu.gemm(
                        OP_T, OP_T, di, mi, n1i, 1.0, &s1, n1i, &t1b_bar, mi, 1.0, &mut u_bar, di,
                    )?;
                }
            }
        }
        let u_bar = (held > 0).then(|| part(&u_bar, 0, held));

        // ∂E/∂K = U M Uᵀ and ∂E/∂S = T̄ Uᵀ + U M_Δ Uᵀ (T̄ row-major d × m,
        // the column-major m × d T̄ᵀ), and ∂E/∂S₁ = U t̄1ᵀ, row-major
        // d × n1 (t̄1 row-major n1 × m, the column-major m × n1 t̄1ᵀ).
        let (mut z, mut rest) = split_at_mut(&mut region, d * d);
        let (mut k_bar, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut s_bar, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut sym, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut s1_bar, mut work) = split_at_mut(&mut rest, d * n1);
        // A fixed walk's span bar, at the held V and σ, into `sym` while z
        // and K̄ are free.
        let held_span = match &fixed {
            Some((h, mats)) if solved.dropped > 0 => {
                span_at(
                    &mut walk,
                    class,
                    &get,
                    (u, m),
                    (t_bar, t1_bar, mgg),
                    u_bar,
                    (h, mats.as_ref()),
                    &mut sym,
                    (&mut z, &mut k_bar),
                    &mut work,
                )?;
                true
            }
            _ => false,
        };
        gpu.gemm(
            OP_N, OP_N, di, mi, mi, 1.0, &u, di, &mgg, mi, 0.0, &mut z, di,
        )?;
        gpu.gemm(
            OP_N, OP_T, di, di, mi, 1.0, &z, di, &u, di, 0.0, &mut k_bar, di,
        )?;
        matrix_bars(
            gpu,
            class,
            (u, d, m, n1),
            (t_bar, t1_bar),
            &mut s_bar,
            &mut s1_bar,
        )?;
        gpu.gemm(
            OP_N, OP_N, di, mi, mi, 1.0, &u, di, &mgg_delta, mi, 0.0, &mut z, di,
        )?;
        gpu.gemm(
            OP_N, OP_T, di, di, mi, 1.0, &z, di, &u, di, 1.0, &mut s_bar, di,
        )?;
        if held_span {
            gpu.geam(
                OP_N, OP_N, di, di, 1.0, &s_bar, di, 1.0, &sym, di, &mut z, di,
            )?;
            gpu.stream().copy_device(&mut s_bar, &z)?;
        } else if spans {
            span_bar(
                &mut walk,
                class,
                (u, m),
                (t_bar, t1_bar, mgg),
                u_bar,
                (basis, &sigma),
                &mut s_bar,
                &mut work,
            )?;
        }

        // K̄ and S̄ symmetrized, and S̄₁, back through the regrouping onto
        // the blocks' bars.
        fb_recipes::symmetrize(
            gpu,
            d,
            (0.5, fb_recipes::Parity::Symmetric),
            &k_bar,
            &mut sym,
        )?;
        dyall_back(
            gpu,
            class,
            n,
            part(&sym, 0, d * d),
            (built, &lens),
            &mut made_bar,
        )?;
        fb_recipes::symmetrize(
            gpu,
            d,
            (0.5, fb_recipes::Parity::Symmetric),
            &s_bar,
            &mut sym,
        )?;
        metric_back(
            gpu,
            class,
            n,
            inputs,
            (part(&sym, 0, d * d), part(&s1_bar, 0, d * n1)),
            (built, made, &lens),
            &mut made_bar,
            bars,
            (&mut z, &mut work),
        )?;
        builds_adjoint(
            gpu,
            n,
            inputs,
            built,
            made,
            &lens,
            &mut made_bar,
            bars,
            &mut work,
        )?;

        // Each bra's S̄ = T̄_I Uᵀ, unsymmetrized (column-major, the
        // row-major buffer's own bar), and S̄₁ = U t̄1_Iᵀ, back through its
        // regrouping and its intermediates onto this seed's transition
        // RDMs' bars for it.
        for (b, bra) in ket.bras.iter().enumerate() {
            let tb_bar = part(&b_t_bar, b * d * d, d * m);
            let t1b_bar = part(&b_t1_bar, b * d * n1, n1 * m);
            matrix_bars(
                gpu,
                class,
                (u, d, m, n1),
                (tb_bar, t1b_bar),
                &mut s_bar,
                &mut s1_bar,
            )?;
            let tmade = part(&b_made, b * tmade_len, tmade_len);
            let sb = s * nbra + b;
            let mut tmade_bar = part_mut(&mut b_made_bar, sb * tmade_len, tmade_len);
            let (mut dm1, mut rest) = split_at_mut(pair_bars, sb * plen + n2);
            let mut dm1 = part_mut(&mut dm1, sb * plen, n2);
            let (mut dm2, mut rest) = split_at_mut(&mut rest, n4);
            let mut dm3 = part_mut(&mut rest, 0, n6);
            let mut of_pair = EnergyBars {
                h1e: whole_mut(&mut bars.h1e),
                h2e: whole_mut(&mut bars.h2e),
                h1e_v_sr: whole_mut(&mut bars.h1e_v_sr),
                h1e_v_si: whole_mut(&mut bars.h1e_v_si),
                h1e_v_sir: whole_mut(&mut bars.h1e_v_sir),
                dm1: whole_mut(&mut dm1),
                dm2: whole_mut(&mut dm2),
                dm3: whole_mut(&mut dm3),
                f3ca: whole_mut(&mut bars.f3ca),
                f3ac: whole_mut(&mut bars.f3ac),
                e_core: &mut *bars.e_core,
                e_virt: &mut *bars.e_virt,
            };
            metric_back(
                gpu,
                class,
                n,
                bra.inputs,
                (part(&s_bar, 0, d * d), part(&s1_bar, 0, d * n1)),
                (tbuilt, tmade, &tlens),
                &mut tmade_bar,
                &mut of_pair,
                (&mut z, &mut work),
            )?;
            builds_adjoint(
                gpu,
                n,
                bra.inputs,
                tbuilt,
                tmade,
                &tlens,
                &mut tmade_bar,
                &mut of_pair,
                &mut work,
            )?;
        }
        for (to, v) in bars.e_core.iter_mut().zip(&core_bars[s]) {
            *to += v;
        }
        for (to, v) in bars.e_virt.iter_mut().zip(&virt_bars[s]) {
            *to += v;
        }
    }
    if report {
        seen.lambda.clone_from(&solved.lambda);
        seen.core_bar = core_bars.swap_remove(0);
        seen.virt_bar = virt_bars.swap_remove(0);
        if let Some((h, _)) = &fixed {
            seen.sigma.clone_from(&h.sigma);
        }
    }
    Ok((
        ClassEnergy {
            energy,
            dropped: solved.dropped,
            cut: solved.cut,
            kept: solved.kept,
            u: Vec::new(),
            g: Vec::new(),
        },
        couplings,
        seen,
    ))
}

/// K̄, the bar on a class's K (row-major `d × d`, as K was built), onto its
/// Dyall block's bar among the intermediates `built` (of `lens`) in
/// `made_bar` (Sir's four blocks onto a12's and a13's). Enqueue-only.
#[track_caller]
fn dyall_back(
    gpu: &GpuResources,
    class: Class,
    n: usize,
    k_bar: Part<'_, f64>,
    (built, lens): (&[Intermediate], &[usize]),
    made_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n2 = n * n;
    let d = k_bar.len().isqrt();
    let whole2 = Block::whole(&[d, d]);
    // Sir's block (x, y) of a d × d matrix.
    let square = |x: usize, y: usize| Block::of(&[2 * n2, 2 * n2], &[x * n2, y * n2], &[n2, n2]);
    let offs = offsets(lens);
    let dyall: &[(usize, usize, f64, Intermediate)] = match class {
        Class::Sr => &[(0, 0, 1.0, Intermediate::A16)],
        Class::Si => &[(0, 0, 1.0, Intermediate::A22)],
        Class::Sijr => &[(0, 0, 1.0, Intermediate::A3)],
        Class::Srsi => &[(0, 0, 1.0, Intermediate::K27)],
        Class::Srs => &[(0, 0, 1.0, Intermediate::A7)],
        Class::Sij => &[(0, 0, 1.0, Intermediate::A9)],
        // K₁₁ = 2 a12, K₁₂ = K₂₁ = −a12, K₂₂ = a13.
        Class::Sir => &[
            (0, 0, 2.0, Intermediate::A12),
            (0, 1, -1.0, Intermediate::A12),
            (1, 0, -1.0, Intermediate::A12),
            (1, 1, 1.0, Intermediate::A13),
        ],
        Class::Sijrs => &[],
    };
    for &(x, y, alpha, which) in dyall {
        let j = built.iter().position(|&b| b == which).ok_or_else(|| {
            Error::config(format!(
                "nevpt2 PC {class:?}: it reads {which:?}, not built"
            ))
        })?;
        let mut to = part_mut(made_bar, offs[j], lens[j]);
        if class == Class::Sir {
            let whole = Block::whole(&[n2, n2]);
            permute(gpu, alpha, (&k_bar, &square(x, y)), 1.0, (&mut to, &whole))?;
        } else {
            permute(gpu, alpha, (&k_bar, &whole2), 1.0, (&mut to, &whole2))?;
        }
    }
    Ok(())
}

/// Δ of each tuple of the batch `[b0, b1)` over the orbital energies
/// `(e_core, e_virt)` into `into`, in [`super::pc`]'s order.
fn deltas((ec, ev): (&[f64], &[f64]), class: Class, (b0, b1): (usize, usize), into: &mut [f64]) {
    fn fill(into: &mut [f64], values: impl Iterator<Item = f64>) {
        for (to, v) in into.iter_mut().zip(values) {
            *to = v;
        }
    }
    let (rv, rc) = (
        &ev[b0.min(ev.len())..b1.min(ev.len())],
        &ec[b0.min(ec.len())..b1.min(ec.len())],
    );
    match class {
        Class::Sr => fill(into, rv.iter().copied()),
        Class::Si => fill(into, rc.iter().map(|e| -e)),
        Class::Sijr => fill(
            into,
            rv.iter().flat_map(|&e_r| {
                ec.iter()
                    .flat_map(move |&e_j| ec.iter().map(move |&e_i| e_r - e_j - e_i))
            }),
        ),
        Class::Srsi => fill(
            into,
            rv.iter().flat_map(|&e_r| {
                ev.iter()
                    .flat_map(move |&e_s| ec.iter().map(move |&e_i| e_r + e_s - e_i))
            }),
        ),
        Class::Srs => fill(
            into,
            rv.iter()
                .flat_map(|&e_r| ev.iter().map(move |&e_s| e_r + e_s)),
        ),
        Class::Sij => fill(
            into,
            rc.iter()
                .flat_map(|&e_i| ec.iter().map(move |&e_j| -(e_i + e_j))),
        ),
        Class::Sir => fill(
            into,
            rv.iter()
                .flat_map(|&e_r| ec.iter().map(move |&e_i| e_r - e_i)),
        ),
        Class::Sijrs => {}
    }
}

/// The doubles of scratch [`class_matrices`] takes for `class` over
/// `counts`: the class's intermediates, then the larger of their builds
/// and the regrouping's three `d²` and its own.
pub(super) fn class_matrices_scratch(class: Class, counts: &Counts) -> Result<usize> {
    let n = counts.act;
    let d = sizes(class, counts).0;
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let mut build = einsum_scratch("il,jk->ijkl", &[&[n; 2], &[n; 2]], &[n; 4])?;
    for &b in matrices(class) {
        build = build.max(b.scratch(n)?);
    }
    Ok(made + build.max(3 * d * d + regroup_scratch(class, n)?))
}

/// The class's S and K, symmetrized, and its S₁ at `inputs`, built as its
/// solve builds them, into `out`, laid as [`matrices_len`] says; `region`
/// holds [`class_matrices_scratch`]'s doubles. For the Hessian-vector
/// product's line (`super::pc_hvp`). Enqueue-only.
#[track_caller]
pub(super) fn class_matrices<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    out: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = counts.act;
    let d = sizes(class, counts).0;
    let d2 = d * d;
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    let (mut made, mut region) = split_at_mut(region, made_len);
    build(
        gpu,
        n,
        inputs,
        (built, &lens, false),
        &mut made,
        &mut region,
    )?;
    let made = part(&made, 0, made_len);
    let offs = offsets(&lens);
    let get = |which: Intermediate| -> Part<'_, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(&made, offs[j], lens[j])
    };
    let walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let (mut s, mut rest) = split_at_mut(out, d2);
    let (mut k, mut rest) = split_at_mut(&mut rest, d2);
    let mut s1 = part_mut(&mut rest, 0, d * n1(class, n));
    let (mut raw_s, mut rest) = split_at_mut(&mut region, d2);
    let (mut raw_k, mut work) = split_at_mut(&mut rest, d2);
    rebuilt(
        &walk,
        class,
        &get,
        (&mut s, &mut k, &mut s1),
        (&mut raw_s, &mut raw_k),
        &mut work,
    )
}

/// The class's S and K, symmetrized, and its S₁, built from its
/// intermediates `get` as the solve builds them, into `s`, `k` and `s1`;
/// `raw` two `d²` temporaries, `work` the regrouping's scratch past a
/// third.
#[track_caller]
fn rebuilt<'m, H, I>(
    walk: &Walk<'_, '_, H, I>,
    class: Class,
    get: &impl Fn(Intermediate) -> Part<'m, f64>,
    (s, k, s1): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    (raw_s, raw_k): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    work: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let gpu = walk.gpu;
    let d = sizes(class, walk.counts).0;
    // A d past i32 refused as a value, before symmetrize's contract.
    dispatch(class, d)?;
    let (mut tmp, mut work) = split_at_mut(work, d * d);
    walk.regroup(class, get, true, (raw_s, raw_k, s1), &mut tmp, &mut work)?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &*raw_s, s)?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &*raw_k, k)
}

/// The fixed walk's span bar Y (the module's "The fixed walk"): the kept
/// span's rotation at the held V and σ, `span_bar`'s with no eigensolve,
/// over the held S, K and S₁ `mats` or the class's own, into `y` (`d²`),
/// `z` and `kb` two `d²` temporaries, `region` the rest.
#[expect(
    clippy::too_many_arguments,
    reason = "span_bar's, the held set and the tenants"
)]
#[track_caller]
fn span_at<'m, B, H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    get: &impl Fn(Intermediate) -> Part<'m, f64>,
    (u, m): (Part<'_, f64>, usize),
    (t_bar, t1_bar, mgg): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    extra: Option<Part<'_, f64>>,
    (h, mats): (&Held<B>, Option<&Part<'_, f64>>),
    y: &mut impl DeviceSliceMut<f64>,
    (z, kb): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let gpu = walk.gpu;
    let n1 = n1(class, walk.counts.act);
    let d = sizes(class, walk.counts).0;
    let nd = d - m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let d2 = d * d;
    let (mut s_own, mut rest) = split_at_mut(region, d2);
    let (mut k_own, mut rest) = split_at_mut(&mut rest, d2);
    let (mut s1_own, mut rest) = split_at_mut(&mut rest, d * n1);
    let (mut v, mut work) = split_at_mut(&mut rest, d2);
    let (s, k, s1) = match mats {
        Some(x) => (part(x, 0, d2), part(x, d2, d2), part(x, 2 * d2, d * n1)),
        None => {
            rebuilt(
                walk,
                class,
                get,
                (&mut s_own, &mut k_own, &mut s1_own),
                (&mut *z, &mut *kb),
                &mut work,
            )?;
            (
                part(&s_own, 0, d2),
                part(&k_own, 0, d2),
                part(&s1_own, 0, d * n1),
            )
        }
    };
    h.v.onto(gpu, walk.host, &mut v)?;
    let v_n = part(&v, 0, d * nd);
    let v_k = part(&v, d * nd, d * m);

    // Ū = S T̄ + S₁ t̄1 + K U (M + Mᵀ) and the bras' share, d × m, into
    // z; K U into kb.
    let beta = match extra {
        Some(x) => {
            let mut to = part_mut(z, 0, d * m);
            gpu.stream().copy_device(&mut to, &x)?;
            1.0
        }
        None => 0.0,
    };
    gpu.gemm(OP_N, OP_T, di, mi, di, 1.0, &s, di, &t_bar, mi, beta, z, di)?;
    if n1 > 0 {
        let n1i = dispatch(class, n1)?;
        gpu.gemm(
            OP_T, OP_T, di, mi, n1i, 1.0, &s1, n1i, &t1_bar, mi, 1.0, z, di,
        )?;
    }
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &k, di, &u, di, 0.0, kb, di)?;
    gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &*kb, di, &mgg, mi, 1.0, z, di)?;
    gpu.gemm(OP_N, OP_T, di, mi, mi, 1.0, &*kb, di, &mgg, mi, 1.0, z, di)?;
    // G = (V_nᵀ Ū) (Uᵀ V_k), n_d × m: V_nᵀ Ū into y, Uᵀ V_k into kb, G
    // into z.
    gpu.gemm(OP_T, OP_N, ndi, mi, di, 1.0, &v_n, di, &*z, di, 0.0, y, ndi)?;
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &u, di, &v_k, di, 0.0, kb, mi)?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, 1.0, &*y, ndi, &*kb, mi, 0.0, z, ndi,
    )?;
    // Ψ = G ⊘ (σ_l − σ_n), a pair within σ's round-off zero.
    let sigma = &h.sigma;
    let floor = f64::EPSILON * (d as f64).sqrt() * sigma[d - 1];
    let mut psi = part_mut(z, 0, nd * m);
    let divided = walk.read(&psi, |g| {
        let mut out = g.to_vec();
        for l in 0..m {
            for k in 0..nd {
                let gap = sigma[nd + l] - sigma[k];
                let e = &mut out[k + nd * l];
                *e = if gap > floor { *e / gap } else { 0.0 };
            }
        }
        out
    })?;
    walk.put(&mut psi, divided.into_iter())?;
    // Y = V_n Ψ V_kᵀ: V_n Ψ into kb.
    gpu.gemm(
        OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &psi, ndi, 0.0, kb, di,
    )?;
    gpu.gemm(OP_N, OP_T, di, di, mi, 1.0, &*kb, di, &v_k, di, 0.0, y, di)
}

/// `T̄ Uᵀ` into `s_bar` (column-major `d × d`: T̄ row-major `d × m` is the
/// column-major `m × d` T̄ᵀ) and, with an S₁, `U t̄1ᵀ` into `s1_bar`,
/// row-major `d × n1` (t̄1 row-major `n1 × m`): the bars on S, before any
/// symmetrization, and on S₁, through `T = Sᵀ U` and `t1 = S₁ᵀ U` at U
/// (`d × m` column-major) held. Enqueue-only.
#[track_caller]
fn matrix_bars(
    gpu: &GpuResources,
    class: Class,
    (u, d, m, n1): (Part<'_, f64>, usize, usize, usize),
    (t_bar, t1_bar): (Part<'_, f64>, Part<'_, f64>),
    s_bar: &mut impl DeviceSliceMut<f64>,
    s1_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (di, mi) = (dispatch(class, d)?, dispatch(class, m)?);
    gpu.gemm(
        OP_T, OP_T, di, di, mi, 1.0, &t_bar, mi, &u, di, 0.0, s_bar, di,
    )?;
    if n1 > 0 {
        let n1i = dispatch(class, n1)?;
        gpu.gemm(
            OP_T, OP_T, n1i, di, mi, 1.0, &t1_bar, mi, &u, di, 0.0, s1_bar, n1i,
        )?;
    }
    Ok(())
}

/// The bars `s_bar` on S (row-major `d × d`, as the matrix it is the bar
/// of was built) and `s1_bar` on S₁ back through the regrouping that
/// built them from `inputs`' RDMs and the intermediates `built` (`made`,
/// of `lens`): onto `made_bar`'s and `bars`' RDMs'. `z` holds `d²`
/// doubles, `work` the einsums' scratch. Enqueue-only.
#[expect(
    clippy::too_many_arguments,
    reason = "the class, its bars, its intermediates and their bars, the state's bars and the scratch"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "the regrouping's transpose, one arm a class over the same two bars"
)]
fn metric_back(
    gpu: &GpuResources,
    class: Class,
    n: usize,
    inputs: &EnergyInputs<'_>,
    (sym, s1_bar): (Part<'_, f64>, Part<'_, f64>),
    (built, made, lens): (&[Intermediate], Part<'_, f64>, &[usize]),
    made_bar: &mut PartMut<'_, f64>,
    bars: &mut EnergyBars<'_>,
    (z, work): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let all = [n; 6];
    let n2 = n * n;
    let d = sym.len().isqrt();
    let whole2 = Block::whole(&[d, d]);
    let whole4 = Block::whole(&[n; 4]);
    let offs = offsets(lens);
    // Sir's block (x, y) of a d × d matrix, and the same block with its
    // row index split (p, q).
    let square = |x: usize, y: usize| Block::of(&[2 * n2, 2 * n2], &[x * n2, y * n2], &[n2, n2]);
    let split =
        |x: usize, y: usize| Block::of(&[2 * n, n, 2 * n2], &[x * n, 0, y * n2], &[n, n, n2]);
    let at = |which: Intermediate| -> Result<usize> {
        built.iter().position(|&b| b == which).ok_or_else(|| {
            Error::config(format!(
                "nevpt2 PC {class:?}: it reads {which:?}, not built"
            ))
        })
    };
    match class {
        // Srsi's S is dm1 itself.
        Class::Srsi => permute(gpu, 1.0, (&sym, &whole2), 1.0, (&mut bars.dm1, &whole2))?,
        Class::Sijr | Class::Sij => {
            let which = if class == Class::Sijr {
                Intermediate::Hdm1
            } else {
                Intermediate::Hdm2
            };
            let j = at(which)?;
            let mut to = part_mut(made_bar, offs[j], lens[j]);
            permute(gpu, 1.0, (&sym, &whole2), 1.0, (&mut to, &whole2))?;
        }
        Class::Srs => {
            // S[pq, ab] = rm2[p, q, b, a]: the bar back through the swap
            // of the last two axes, its own inverse.
            let j = at(Intermediate::Rm2)?;
            let mut to = part_mut(made_bar, offs[j], lens[j]);
            let from = whole4.permuted(&[0, 1, 3, 2]);
            permute(gpu, 1.0, (&sym, &from), 1.0, (&mut to, &whole4))?;
        }
        Class::Sr => {
            let ops = [(inputs.dm3, &all[..])];
            einsum_adjoint(
                gpu,
                S3_METRIC,
                &ops,
                0,
                &mut bars.dm3,
                (sym, &all[..]),
                inputs.delta,
                1.0,
                work,
            )?;
            let ops = [(inputs.dm2, &all[..4])];
            einsum_adjoint(
                gpu,
                S3_ONE_BODY,
                &ops,
                0,
                &mut bars.dm2,
                (s1_bar, &all[..4]),
                inputs.delta,
                1.0,
                work,
            )?;
        }
        Class::Si => {
            for (which, spec, rank, from) in [
                (Intermediate::Dm3H, S3_METRIC, 6, sym),
                (Intermediate::Dm2H, S3_ONE_BODY, 4, s1_bar),
            ] {
                let j = at(which)?;
                let mut to = part_mut(made_bar, offs[j], lens[j]);
                let ops = [(part(&made, offs[j], lens[j]), &all[..rank])];
                einsum_adjoint(
                    gpu,
                    spec,
                    &ops,
                    0,
                    &mut to,
                    (from, &all[..rank]),
                    inputs.delta,
                    1.0,
                    work,
                )?;
            }
        }
        Class::Sir => {
            // S₁₁ = 2 dm2[q,p,a,b], S₁₂ = S₂₁ = −dm2[q,p,a,b], read
            // (p, q, ab).
            let dm2_qp = Block::whole(&[n, n, n2]).permuted(&[1, 0, 2]);
            for (x, y, alpha) in [(0, 0, 2.0), (0, 1, -1.0), (1, 0, -1.0)] {
                permute(
                    gpu,
                    alpha,
                    (&sym, &split(x, y)),
                    1.0,
                    (&mut bars.dm2, &dm2_qp),
                )?;
            }
            // S₂₂'s bar, then its three rows backwards.
            let mut s22 = part_mut(z, 0, n2 * n2);
            let whole = Block::whole(&[n2, n2]);
            permute(gpu, 1.0, (&sym, &square(1, 1)), 0.0, (&mut s22, &whole))?;
            let s22 = (part(&s22, 0, n2 * n2), &all[..4]);
            for (spec, alpha) in SIR_S22 {
                if spec.contains(',') {
                    let ops = [(inputs.delta, &all[..2]), (inputs.dm1, &all[..2])];
                    let to = &mut bars.dm1;
                    einsum_adjoint(gpu, spec, &ops, 1, to, s22, inputs.delta, alpha, work)?;
                } else {
                    let ops = [(inputs.dm2, &all[..4])];
                    let to = &mut bars.dm2;
                    einsum_adjoint(gpu, spec, &ops, 0, to, s22, inputs.delta, alpha, work)?;
                }
            }
            // S₁ = [2 dm1[q,p]; −dm1[q,p]].
            let dm1_t = Block::whole(&[n, n]).permuted(&[1, 0]);
            for (x, alpha) in [(0, 2.0), (1, -1.0)] {
                let from = Block::of(&[2 * n, n], &[x * n, 0], &[n, n]);
                permute(gpu, alpha, (&s1_bar, &from), 1.0, (&mut bars.dm1, &dm1_t))?;
            }
        }
        Class::Sijrs => {}
    }
    Ok(())
}

/// The doubles of the kept span's basis [`span_basis`] holds for `class`:
/// S, K and V, `d²` each, and S₁, `d n1`.
fn span_len(class: Class, counts: &Counts) -> usize {
    let d = sizes(class, counts).0;
    3 * d * d + d * n1(class, counts.act)
}

/// The kept span's basis (the module's "The kept span's rotation"), once
/// for every seed: S, K and S₁ built again as the solve built them, S and
/// K symmetrized, and S = V diag(σ) Vᵀ, σ ascending, into `basis`
/// ([`span_len`] doubles: S, K, V, then S₁), `region` the regrouping's
/// and the eigensolve's scratch. It returns σ.
///
/// # Errors
/// The regrouping's, the eigensolve's (`Numerical` for a failed one), a
/// geam's or a copy's failure.
#[track_caller]
fn span_basis<'m, H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    get: &impl Fn(Intermediate) -> Part<'m, f64>,
    basis: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<f64>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let gpu = walk.gpu;
    let d = sizes(class, walk.counts).0;
    // A d past i32 refused as a value, before symmetrize's contract.
    dispatch(class, d)?;
    let d2 = d * d;
    let (mut s, mut rest) = split_at_mut(basis, d2);
    let (mut k, mut rest) = split_at_mut(&mut rest, d2);
    let (mut v, mut s1) = split_at_mut(&mut rest, d2);
    let (mut raw_s, mut rest) = split_at_mut(region, d2);
    let (mut raw_k, mut rest) = split_at_mut(&mut rest, d2);
    let (mut sigma, mut work) = split_at_mut(&mut rest, d);
    walk.regroup(
        class,
        get,
        true,
        (&mut raw_s, &mut raw_k, &mut s1),
        &mut v,
        &mut work,
    )?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &raw_s, &mut s)?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &raw_k, &mut k)?;
    gpu.stream().copy_device(&mut v, &s)?;
    walk.eigensolve(class, d, &mut v, &mut sigma, &mut work, info)?;
    walk.eigen(class, "metric", &sigma, info)
}

/// The kept span's rotation (the module's "The kept span's rotation"): Y
/// added onto `s_bar`, the bar on the symmetrized S, column-major `d × d`,
/// for the class whose basis [`span_basis`] gave (`basis` and σ), its `U`
/// (`d × m` column-major, `m` kept), `T̄` (row-major `d × m`), `t̄1`
/// (row-major `n1 × m`) and M (`m × m`), and `extra`, the bras' share of
/// Ū (`d × m` column-major, the module's "PC-QD"), when given; `region`
/// holds three `d²`. It reads the coefficients back and puts Ψ up.
///
/// # Errors
/// A gemm's or a copy's failure.
#[expect(
    clippy::too_many_arguments,
    reason = "the class, its eigenbasis, the walk's bars, the bras' and the tenants"
)]
#[track_caller]
fn span_bar<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    (u, m): (Part<'_, f64>, usize),
    (t_bar, t1_bar, mgg): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    extra: Option<Part<'_, f64>>,
    (basis, sigma): (Part<'_, f64>, &[f64]),
    s_bar: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let gpu = walk.gpu;
    let n1 = n1(class, walk.counts.act);
    let d = sizes(class, walk.counts).0;
    let (di, mi) = (dispatch(class, d)?, dispatch(class, m)?);
    let d2 = d * d;
    let (s, k, v, s1) = (
        part(&basis, 0, d2),
        part(&basis, d2, d2),
        part(&basis, 2 * d2, d2),
        part(&basis, 3 * d2, d * n1),
    );
    let (mut a, mut rest) = split_at_mut(region, d2);
    let (mut b, mut rest) = split_at_mut(&mut rest, d2);
    let mut c = part_mut(&mut rest, 0, d2);

    // Ū = S T̄ + S₁ t̄1 + K U (M + Mᵀ) and the bras' share, d × m, into
    // b; K U into c.
    let beta = match extra {
        Some(x) => {
            let mut to = part_mut(&mut b, 0, d * m);
            gpu.stream().copy_device(&mut to, &x)?;
            1.0
        }
        None => 0.0,
    };
    gpu.gemm(
        OP_N, OP_T, di, mi, di, 1.0, &s, di, &t_bar, mi, beta, &mut b, di,
    )?;
    if n1 > 0 {
        let n1i = dispatch(class, n1)?;
        gpu.gemm(
            OP_T, OP_T, di, mi, n1i, 1.0, &s1, n1i, &t1_bar, mi, 1.0, &mut b, di,
        )?;
    }
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &k, di, &u, di, 0.0, &mut c, di)?;
    span_rotation(
        walk,
        class,
        (u, mgg),
        (v, sigma),
        (&mut a, &mut b, &mut c),
        s_bar,
    )
}

/// The kept span's rotation (the module's "The kept span's rotation") of
/// a basis of `d = σ.len()`, S = V diag(σ) Vᵀ (`v` `d × d` column-major,
/// σ ascending), its `U` (`d × m` column-major) and M (`m × m`): `b`
/// holds Ū's part at fixed M (`d × m`) and `c` K U (`d × m`) on entry,
/// and Ū's `K U (M + Mᵀ)` joins them; Y is added onto `s_bar`
/// (column-major `d × d`). `a`, `b` and `c` hold `d²` each and are spent.
/// It reads the coefficients back and puts Ψ up.
///
/// # Errors
/// A gemm's or a copy's failure.
#[track_caller]
fn span_rotation<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    (u, mgg): (Part<'_, f64>, Part<'_, f64>),
    (v, sigma): (Part<'_, f64>, &[f64]),
    (a, b, c): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    s_bar: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let gpu = walk.gpu;
    let d = sigma.len();
    let m = mgg.len().isqrt();
    let nd = d - m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let v_n = part(&v, 0, d * nd);
    let v_k = part(&v, d * nd, d * m);
    gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &*c, di, &mgg, mi, 1.0, b, di)?;
    gpu.gemm(OP_N, OP_T, di, mi, mi, 1.0, &*c, di, &mgg, mi, 1.0, b, di)?;
    // G = (V_nᵀ Ū) (Uᵀ V_k), n_d × m: V_nᵀ Ū into a, Uᵀ V_k into c.
    gpu.gemm(OP_T, OP_N, ndi, mi, di, 1.0, &v_n, di, &*b, di, 0.0, a, ndi)?;
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &u, di, &v_k, di, 0.0, c, mi)?;
    gpu.gemm(OP_N, OP_N, ndi, mi, mi, 1.0, &*a, ndi, &*c, mi, 0.0, b, ndi)?;
    // Ψ = G ⊘ (σ_l − σ_n), a pair within σ's round-off zero.
    let floor = f64::EPSILON * (d as f64).sqrt() * sigma[d - 1];
    let mut psi = part_mut(b, 0, nd * m);
    let divided = walk.read(&psi, |g| {
        let mut out = g.to_vec();
        for l in 0..m {
            for k in 0..nd {
                let gap = sigma[nd + l] - sigma[k];
                let e = &mut out[k + nd * l];
                *e = if gap > floor { *e / gap } else { 0.0 };
            }
        }
        out
    })?;
    walk.put(&mut psi, divided.into_iter())?;
    // Y = V_n Ψ V_kᵀ onto S's bar.
    gpu.gemm(
        OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &psi, ndi, 0.0, a, di,
    )?;
    gpu.gemm(
        OP_N, OP_T, di, di, mi, 1.0, &*a, di, &v_k, di, 1.0, s_bar, di,
    )
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`class_energies_adjoint`] takes over `counts` at `batch`.
///
/// They are the most of the eight classes' [`adjoint_scratch`], since each
/// class takes the one scratch in turn, `lwork` syevd's work at every
/// order up to the largest basis, `max(n_act³, 2 n_act²)`, as
/// [`super::pc::class_energies_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::{adjoint_scratch, class_energies_adjoint_scratch};
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_adjoint_scratch(&counts, Batch::Width(0), 64).unwrap();
/// let sr = adjoint_scratch(Class::Sr, &counts, Batch::Width(0), 64).unwrap();
/// assert!(sr.0 <= all.0 && sr.1 <= all.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn class_energies_adjoint_scratch(
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = adjoint_scratch(class, counts, batch, lwork)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

/// Runs the eight classes of the state `inputs` backwards, in
/// [`Class::ALL`]'s order.
///
/// It runs [`class_energy_adjoint`] of each in turn at `floor` over the
/// one `scratch` and `host`, which hold
/// [`class_energies_adjoint_scratch`]'s doubles, the PC correlation
/// energy's raw partial derivatives added onto `bars` and onto Λ; it
/// returns the forward's [`class_energies`](super::pc::class_energies),
/// each class's energy, cut and dropped count. A refused class is the
/// call's error, the energy's own.
///
/// # Errors
/// [`class_energy_adjoint`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's but the class"
)]
#[track_caller]
pub fn class_energies_adjoint<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergies>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let classes: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| {
            class_energy_adjoint(
                gpu,
                class,
                counts,
                blocks,
                inputs,
                batch,
                floor,
                bars,
                &mut lambda,
                host,
                host_info,
                scratch,
                info,
            )
        })
        .collect::<Result<_>>()?;
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2 PC reverse: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_adjoint`] takes over `counts` for `states`
/// states at `batch`, `lwork` as [`class_energies_adjoint_scratch`]'s.
///
/// They are every other state's pair's transition dm1, dm2 and dm3 bars,
/// `(n − 1) (n_act² + n_act⁴ + n_act⁶)`, held across a ket's eight
/// classes, beside the most of the classes' walks, each a ket's with its
/// `n − 1` bras (their intermediates and bars, their T, t1 and bars, their
/// `y` and `ȳ` a read). At one state it is
/// [`class_energies_adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::{
///     class_energies_adjoint_scratch, pc_effective_hamiltonian_adjoint_scratch,
/// };
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = class_energies_adjoint_scratch(&counts, Batch::Budget, 64).unwrap();
/// assert_eq!(pc_effective_hamiltonian_adjoint_scratch(&counts, 1, Batch::Budget, 64).unwrap(), one);
/// let three = pc_effective_hamiltonian_adjoint_scratch(&counts, 3, Batch::Budget, 64).unwrap();
/// assert!(three.0 >= one.0 + 2 * (9 + 81 + 729) && three.1 >= one.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn pc_effective_hamiltonian_adjoint_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    pc_effective_hamiltonian_adjoint_seeds_scratch(counts, states, batch, lwork, 1)
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_adjoint_seeds`] takes over `counts` for
/// `states` states at `batch` and `seeds` seeds.
///
/// `lwork` is as [`class_energies_adjoint_scratch`]'s. They are each
/// seed's `n − 1` pairs' transition bars beside the most of the classes'
/// walks, each seed's bars on the intermediates, T, t1, M and M_Δ, the
/// ket's and its bras', its own. At one seed it is
/// [`pc_effective_hamiltonian_adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::{
///     pc_effective_hamiltonian_adjoint_scratch, pc_effective_hamiltonian_adjoint_seeds_scratch,
/// };
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = pc_effective_hamiltonian_adjoint_scratch(&counts, 2, Batch::Budget, 64).unwrap();
/// let same = pc_effective_hamiltonian_adjoint_seeds_scratch(&counts, 2, Batch::Budget, 64, 1);
/// assert_eq!(same.unwrap(), one);
/// let two = pc_effective_hamiltonian_adjoint_seeds_scratch(&counts, 2, Batch::Budget, 64, 2);
/// let two = two.unwrap();
/// assert!(two.0 >= one.0 + 9 + 81 + 729 && two.1 == one.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn pc_effective_hamiltonian_adjoint_seeds_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
    seeds: usize,
) -> Result<(usize, usize)> {
    let bras = states.saturating_sub(1);
    let (device, pinned) = Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = with_bras(class, counts, batch, lwork, (bras, seeds))?;
        Ok::<_, Error>((d.max(cd), p.max(cp)))
    })?;
    Ok((seeds * bras * transition_len(counts.act) + device, pinned))
}

/// Runs PC-QD-NEVPT2's couplings backwards at H̄ = W
/// (`docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian").
///
/// They are the raw partial derivatives of `L = Σ_MN W̄_MN C_MN`, `C` the
/// couplings
/// [`pc_effective_hamiltonian`](super::qd::pc_effective_hamiltonian) gives
/// for `pairs` (n × n row-major over the MO blocks `blocks` on gpu0, every
/// entry given) at `floor`, and `w_bar` W̄, any n × n row-major, symmetric
/// or not. The port of `pc_couplings_adjoint`
/// (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "PC-QD"
/// under "The PC reverse pass"), its n = 1, W̄ = 1
/// [`class_energies_adjoint`] (the module's "PC-QD").
///
/// Per ket J and class, J's own solve runs backwards once, at W̄_JJ, with
/// every bra I's coupling `C_IJ` over the pair (J, I)'s transition entry
/// at W̄_IJ beside it in the one walk: each bra's bars onto the shared
/// fields, Λ and that pair's transition dm1, dm2 and dm3 bars, and its
/// share of M, M_Δ, the orbital energies' and the kept span's rotation
/// onto the ket's. After a ket's eight classes, its row's pairs (J, I),
/// I ≠ J, are handed to `transition(J, I, [dm1, dm2, dm3])` in row-major
/// order, queued on `gpu`'s stream (the callee works on that stream), and
/// zeroed again for the next ket, so `n − 1` pairs' bars are held at a
/// time. Sijrs reads no RDM: its bars are SC's at tr W̄, once.
///
/// **The bars**, each added onto, are
/// [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)'s:
/// the shared fields' onto `bars[0]`'s, every state J's own RDMs' onto
/// `bars[J]`'s, whose shared fields are not read (empty, say); Λ as
/// [`class_energies_adjoint`] takes it. A transition entry's f3ca and f3ac
/// are not read (empty, say). It returns the forward's n² elements, as
/// [`pc_effective_hamiltonian`](super::qd::pc_effective_hamiltonian)
/// gives them. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_adjoint_scratch`]'s doubles at syevd's work
/// over the classes' orders; `info` and `host_info` one `i32` each.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::pc::ClassEnergies;
/// use fb_mrpt::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::EnergyInputs;
/// use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;
///
/// // A state's energy at W = u uᵀ: each pair's bars kept as they come.
/// #[expect(clippy::too_many_arguments)]
/// fn state(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: &[EnergyInputs<'_>],
///     u: [f64; 2],
///     bars: &mut [EnergyBars<'_>],
///     lambda: &mut DeviceBuf<f64>,
///     kept: &mut [DeviceBuf<f64>],
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
/// ) -> Result<Vec<ClassEnergies>> {
///     let w = [u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]];
///     let (host, host_info) = host;
///     let (scratch, info) = scratch;
///     pc_effective_hamiltonian_adjoint(
///         gpu,
///         counts,
///         blocks,
///         pairs,
///         &w,
///         Batch::Budget,
///         0.0,
///         bars,
///         (lambda, 0),
///         |bra, ket, [_dm1, _dm2, dm3]| {
///             // The caller folds dm1's and dm2's into dm3's by the traces'
///             // adjoint, then takes dm3's through `trans_rdm3_adjoint`.
///             gpu.stream().copy_device(&mut kept[bra * 2 + ket], &dm3)
///         },
///         (host, host_info),
///         scratch,
///         info,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n
/// for any n ≥ 1 or an entry not sharing the first's integrals, δ and
/// orbital energies, `w_bar` not n² long or `bars` not n, or a `scratch`
/// under the `n − 1` pairs' transition bars; [`class_energy_adjoint`]'s,
/// the first walk's to fail, with the ket's state in its context as
/// [`pc_effective_hamiltonian`](super::qd::pc_effective_hamiltonian)
/// names it, and `transition`'s.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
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
    bars.iter().enumerate().all(|(j, b)| {
        let n = counts.act;
        b.dm1.len() == n.pow(2)
            && b.dm2.len() == n.pow(4)
            && b.dm3.len() == n.pow(6)
            && b.f3ca.len() == n.pow(6)
            && b.f3ac.len() == n.pow(6)
            && (j > 0
                || (b.h1e.len() == n.pow(2)
                    && b.h2e.len() == n.pow(4)
                    && b.h1e_v_sr.len() == counts.virt * n
                    && b.h1e_v_si.len() == n * counts.core
                    && b.h1e_v_sir.len() == counts.virt * counts.core
                    && b.e_core.len() == counts.core
                    && b.e_virt.len() == counts.virt))
    }),
    "every state's RDM bars are its RDMs' lengths, and the first's shared bars their fields'"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energies_adjoint's, W̄ and the pairs' hand-off"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_adjoint<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[EnergyInputs<'_>],
    w_bar: &[f64],
    batch: Batch,
    floor: f64,
    bars: &mut [EnergyBars<'_>],
    mut lambda: impl LambdaTarget,
    mut transition: impl FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    pc_effective_hamiltonian_adjoint_seeds(
        gpu,
        counts,
        blocks,
        pairs,
        &[w_bar],
        batch,
        floor,
        &mut [bars],
        std::slice::from_mut(&mut lambda),
        |_, bra, ket, rdms| transition(bra, ket, rdms),
        (host, host_info),
        scratch,
        info,
    )
}

/// Runs [`pc_effective_hamiltonian_adjoint`] at several W̄ in one walk.
///
/// Seed `s`'s bars of `L_s = Σ_MN W̄^s_MN C_MN` added onto `bars[s]`, n
/// sets each as the one-seed call's, and onto `lambdas[s]`, and each
/// ordered pair's transition bars handed to `transition(s, J, I, [dm1,
/// dm2, dm3])` for every seed in turn after ket J's classes. Each class's
/// intermediates, solve, bras' T and slabs, and the kept span's basis, are
/// formed once for every seed; each seed's multipliers, walk backwards and
/// bars after it are its own. Sijrs is SC's
/// [`reverse_seeds`](super::sc_adjoint) at each seed's tr W̄, a seed of
/// trace 0 taking no bar trip. Each class's batch is the widest its room
/// holds beside every seed's bars
/// ([`pc_effective_hamiltonian_adjoint_seeds_scratch`]). It returns the
/// forward's n² elements once, as the one-seed call does.
///
/// # Errors
/// [`pc_effective_hamiltonian_adjoint`]'s, and `InvalidConfig`, before
/// anything is enqueued, for no seed, `bars` or `lambdas` not one a seed,
/// or a `scratch` under every seed's transition bars.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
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
    bars.iter().all(|set| set.iter().enumerate().all(|(j, b)| {
        let n = counts.act;
        b.dm1.len() == n.pow(2)
            && b.dm2.len() == n.pow(4)
            && b.dm3.len() == n.pow(6)
            && b.f3ca.len() == n.pow(6)
            && b.f3ac.len() == n.pow(6)
            && (j > 0
                || (b.h1e.len() == n.pow(2)
                    && b.h2e.len() == n.pow(4)
                    && b.h1e_v_sr.len() == counts.virt * n
                    && b.h1e_v_si.len() == n * counts.core
                    && b.h1e_v_sir.len() == counts.virt * counts.core
                    && b.e_core.len() == counts.core
                    && b.e_virt.len() == counts.virt))
    })),
    "every seed's states' RDM bars are their RDMs' lengths, and its first's shared bars their \
     fields'"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energies_adjoint's, the seeds' W̄ and the pairs' hand-off"
)]
#[expect(
    clippy::too_many_lines,
    reason = "each ket's classes with its bras, its row's hand-off, then Sijrs"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the n² elements of eight classes, the call's answer, as the forward's"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_adjoint_seeds<H, I, L>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[EnergyInputs<'_>],
    w_bars: &[&[f64]],
    batch: Batch,
    floor: f64,
    bars: &mut [&mut [EnergyBars<'_>]],
    lambdas: &mut [L],
    mut transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    L: LambdaTarget,
{
    let who = "nevpt2::pc_effective_hamiltonian_adjoint";
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(who, &given)?;
    let k = w_bars.len();
    if k == 0 || bars.len() != k || lambdas.len() != k {
        return Err(Error::config(format!(
            "{who}: {k} seeds take as many bar sets and Λ targets, and are given {} and {}",
            bars.len(),
            lambdas.len()
        )));
    }
    for (s, (w_bar, set)) in w_bars.iter().zip(bars.iter()).enumerate() {
        if w_bar.len() != n * n || set.len() != n {
            return Err(Error::config(format!(
                "{who}: {n} states take W̄ of {} and {n} bar sets, and seed {s} is given {} and {}",
                n * n,
                w_bar.len(),
                set.len()
            )));
        }
    }
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let plen = transition_len(act);
    let held = k * (n - 1) * plen;
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under {k} seeds' {} pairs' {held} transition bars",
            scratch.len(),
            n - 1
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, held);
    let at = |i: usize, j: usize| i * n + j;
    // The forward's context, so a ket's refusal reads as the energy's.
    let of_state = |j: usize| {
        move |e: Error| e.with_context(format!("nevpt2::pc_effective_hamiltonian: state {j}"))
    };
    let mut elements: Vec<Vec<ClassEnergy>> = vec![Vec::new(); n * n];
    for j in 0..n {
        let _ket = scope!("ket backwards");
        gpu.stream().zero(&mut pair_bars)?;
        let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
        // C_IJ reads pair (J, I) and ket J.
        let bras: Vec<Bra<'_, '_>> = others
            .iter()
            .map(|&i| Bra {
                inputs: &pairs[at(j, i)],
                weights: w_bars.iter().map(|w| w[at(i, j)]).collect(),
            })
            .collect();
        let ket = Ket {
            inputs: &pairs[at(j, j)],
            weights: w_bars.iter().map(|w| w[at(j, j)]).collect(),
            bras: &bras,
        };
        {
            let mut on: Vec<EnergyBars<'_>> = bars
                .iter_mut()
                .map(|set| {
                    let (first, rest) = set.split_at_mut(1);
                    joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]))
                })
                .collect();
            for &class in &Class::ALL {
                // One scope a class, so the walk's time splits by class.
                let _class = match class {
                    Class::Sijrs => {
                        for i in 0..n {
                            elements[at(i, j)].push(none());
                        }
                        continue;
                    }
                    Class::Sr => scope!("sr backwards"),
                    Class::Si => scope!("si backwards"),
                    Class::Sijr => scope!("sijr backwards"),
                    Class::Srsi => scope!("srsi backwards"),
                    Class::Srs => scope!("srs backwards"),
                    Class::Sij => scope!("sij backwards"),
                    Class::Sir => scope!("sir backwards"),
                };
                let (own, couplings) = reverse(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &ket,
                    batch,
                    floor,
                    &mut on,
                    (&mut pair_bars, plen),
                    &mut *lambdas,
                    (&mut *host, &mut *host_info),
                    &mut work,
                    &mut *info,
                )
                .map_err(of_state(j))?;
                // The couplings are the forward's, every seed's the same.
                for (&i, &c) in others.iter().zip(&couplings[0]) {
                    elements[at(i, j)].push(ClassEnergy {
                        energy: c,
                        u: Vec::new(),
                        g: Vec::new(),
                        ..own
                    });
                }
                elements[at(j, j)].push(own);
            }
        }
        for s in 0..k {
            for (b, &i) in others.iter().enumerate() {
                let base = (s * (n - 1) + b) * plen;
                let parts = [
                    part(&pair_bars, base, n2),
                    part(&pair_bars, base + n2, n4),
                    part(&pair_bars, base + n2 + n4, plen - n2 - n4),
                ];
                transition(s, j, i, parts)?;
            }
        }
    }
    // Sijrs once, at each seed's tr W̄, onto its shared bars.
    let traces: Vec<Seed<'_>> = w_bars
        .iter()
        .map(|w| Seed::Own {
            weight: (0..n).map(|j| w[at(j, j)]).sum(),
            a: &[],
        })
        .collect();
    let _sijrs = scope!("sijrs backwards");
    let mut on: Vec<EnergyBars<'_>> = bars
        .iter_mut()
        .map(|set| joined(&mut set[0], None))
        .collect();
    let sijrs = sc_adjoint::reverse_seeds(
        gpu,
        Class::Sijrs,
        counts,
        blocks,
        &pairs[0],
        batch,
        &traces,
        &mut on,
        lambdas,
        host,
        &mut work,
    )
    .map_err(of_state(0))?
    .swap_remove(0);
    let c = Class::ALL
        .iter()
        .position(|&c| c == Class::Sijrs)
        .unwrap_or(2);
    elements
        .into_iter()
        .enumerate()
        .map(|(e, mut classes)| {
            if e % (n + 1) == 0 {
                classes[c].energy = sijrs.energy;
            }
            let total = classes.iter().map(|c| c.energy).sum();
            let classes = <[ClassEnergy; 8]>::try_from(classes)
                .map_err(|_| Error::config(format!("{who}: not eight classes")))?;
            Ok(ClassEnergies { classes, total })
        })
        .collect()
}

/// The run of `src` from `from`, `dst.len()` doubles, up into `dst` as
/// one row, and `src` back after it. Its errors are the copy's, and
/// `InvalidConfig` for a run past a 32-bit count.
#[track_caller]
fn up<H: HostSlice<f64>>(
    on: &Stream,
    dst: &mut impl DeviceSliceMut<f64>,
    src: H,
    from: usize,
) -> Result<H> {
    let len = dst.len();
    if len == 0 {
        return Ok(src);
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let n = i32::try_from(len).map_err(|_| {
        Error::config(format!(
            "nevpt2 PC reverse: a run of {len} doubles up passes a 32-bit count"
        ))
    })?;
    turn_read!(on.upload_2d(dst, n, (src, from), n, (n, 1))?)
}

/// One read's multipliers' seed-free terms on the host (the module's
/// "The solve backwards" and "PC-QD"), each row-major as the read's `y`:
/// a seed's `a` is `W̄_JJ g + Σ_I W̄_IJ g_I` and its `ȳ`'s own rows
/// `W̄_JJ p + Σ_I W̄_IJ q_I` (Srsi's exchange rows its `a`), its bras' `ȳ`
/// `−W̄_IJ w`, so a seed's multipliers are a sum on the device; the bras'
/// couplings, the same at every seed; and `∂L/∂Δ`'s terms, the ket's
/// then each bra's, summed onto the orbital energies' bars. Each lies in
/// the walk's host end, written once a row but Sijr's `q`, which a
/// partner's row adds onto and so is zeroed.
struct Terms<'b> {
    /// The ket's own amplitudes `g = y / (λ + Δ)`.
    g: &'b mut [f64],
    /// Each bra's `g_I`.
    gb: &'b mut [f64],
    /// The ket's `ȳ` on its own rows at a unit weight.
    p: &'b mut [f64],
    /// Each bra's term of it.
    q: &'b mut [f64],
    w: &'b mut [f64],
    /// Each bra's `y`, the read's rows each.
    ys: &'b [f64],
    couplings: &'b mut [f64],
    /// The core orbitals' bars, a term's at its index times their count.
    core_bar: &'b mut [f64],
    /// The virtual orbitals', laid as the core's.
    virt_bar: &'b mut [f64],
}

/// What a tuple's energy pairs its row with: nothing, at its scale `c`;
/// its partner's row of the same read (Sijr's); or its exchange row
/// (Srsi's).
#[derive(Clone, Copy)]
enum Pair {
    Single(f64),
    Row(usize),
    Exchange,
}

impl Terms<'_> {
    /// The read `y` of the batch `[b0, b1)` over the modes `λ`, its tuples
    /// in [`super::pc`]'s order.
    fn walk(
        &mut self,
        counts: &Counts,
        (ec, ev): (&[f64], &[f64]),
        class: Class,
        (b0, b1): (usize, usize),
        y: &[f64],
        lambda: &[f64],
    ) {
        let (nc, nv, m) = (counts.core, counts.virt, lambda.len());
        let rows = self.g.len();
        // A tuple's modes a loop each: the ket's own terms, then each
        // bra's, each sum over its modes in their order.
        let mut each = |t: usize, pair: Pair, delta: f64, virt: &[usize], core: &[usize]| {
            let o = t * m;
            let yo = &y[o..o + m];
            let w_out = &mut self.w[o..o + m];
            let (g_out, p_out) = (&mut self.g[o..o + m], &mut self.p[o..o + m]);
            let mut own = 0.0;
            for (k, &l) in lambda.iter().enumerate() {
                let den = l + delta;
                let g = yo[k] / den;
                // The ket's own energy's w and ȳ, at a unit weight.
                let (w, p) = match pair {
                    Pair::Single(c) => (c * g, -2.0 * c * g),
                    Pair::Row(partner) => {
                        let gp = y[partner * m + k] / den;
                        (2.0 * g - gp, -(4.0 * g - 2.0 * gp))
                    }
                    Pair::Exchange => {
                        let gx = y[rows + o + k] / den;
                        (2.0 * g - gx, -(4.0 * g - gx))
                    }
                };
                (g_out[k], w_out[k], p_out[k]) = (g, w, p);
                own += g * w;
            }
            for &v in virt {
                self.virt_bar[v] += own;
            }
            for &i in core {
                self.core_bar[i] -= own;
            }
            // Each bra's coupling −Σ y_I w, bilinear in the two rows.
            for r in 0..self.couplings.len() {
                let at = r * rows + o;
                let yb = &self.ys[at..at + m];
                let mut coupling = self.couplings[r];
                let mut bra = 0.0;
                for (k, &l) in lambda.iter().enumerate() {
                    let gb = yb[k] / (l + delta);
                    self.gb[at + k] = gb;
                    match pair {
                        Pair::Single(c) => self.q[at + k] = -c * gb,
                        Pair::Row(partner) => {
                            self.q[at + k] -= 2.0 * gb;
                            self.q[r * rows + partner * m + k] += gb;
                        }
                        Pair::Exchange => self.q[at + k] = -2.0 * gb,
                    }
                    coupling -= yb[k] * w_out[k];
                    bra += gb * w_out[k];
                }
                self.couplings[r] = coupling;
                for &v in virt {
                    self.virt_bar[(1 + r) * nv + v] += bra;
                }
                for &i in core {
                    self.core_bar[(1 + r) * nc + i] -= bra;
                }
            }
        };
        each_tuple(counts, (ec, ev), class, (b0, b1), &mut each);
    }
}

/// Each tuple of `class`'s batch `[b0, b1)` over the orbital energies
/// `(e_core, e_virt)`, in [`super::pc`]'s order, handed to `each` as its
/// index within the batch, what its energy pairs its row with, its Δ, and
/// the virtual and the core orbitals whose energies Δ adds and takes.
fn each_tuple(
    counts: &Counts,
    (ec, ev): (&[f64], &[f64]),
    class: Class,
    (b0, b1): (usize, usize),
    each: &mut impl FnMut(usize, Pair, f64, &[usize], &[usize]),
) {
    let (nc, nv) = (counts.core, counts.virt);
    let nb = b1 - b0;
    match class {
        Class::Sr => {
            for r in 0..nb {
                each(r, Pair::Single(1.0), ev[b0 + r], &[b0 + r], &[]);
            }
        }
        Class::Si => {
            for i in 0..nb {
                each(i, Pair::Single(1.0), -ec[b0 + i], &[], &[b0 + i]);
            }
        }
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for r in 0..nb {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let delta = ev[b0 + r] - e_j - e_i;
                        each(
                            at(r, j, i),
                            Pair::Row(at(r, i, j)),
                            delta,
                            &[b0 + r],
                            &[j, i],
                        );
                    }
                }
            }
        }
        Class::Srsi => {
            for r in 0..nb {
                for (s, &e_s) in ev.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let t = (r * nv + s) * nc + i;
                        let delta = ev[b0 + r] + e_s - e_i;
                        each(t, Pair::Exchange, delta, &[b0 + r, s], &[i]);
                    }
                }
            }
        }
        Class::Srs => {
            for r in 0..nb {
                for (s, &e_s) in ev.iter().enumerate() {
                    let delta = ev[b0 + r] + e_s;
                    each(r * nv + s, Pair::Single(0.5), delta, &[b0 + r, s], &[]);
                }
            }
        }
        Class::Sij => {
            for i in 0..nb {
                for (j, &e_j) in ec.iter().enumerate() {
                    let delta = -(ec[b0 + i] + e_j);
                    each(i * nc + j, Pair::Single(0.5), delta, &[], &[b0 + i, j]);
                }
            }
        }
        Class::Sir => {
            for r in 0..nb {
                for (i, &e_i) in ec.iter().enumerate() {
                    let delta = ev[b0 + r] - e_i;
                    each(r * nc + i, Pair::Single(1.0), delta, &[b0 + r], &[i]);
                }
            }
        }
        Class::Sijrs => {}
    }
}

/// A class's uniform reverse walk over `roots` states (the module's "The
/// uniform solve backwards") at a batch of `width`, 0 the whole extent:
/// every root's T and t1 and their bars at up to `n d` kept modes, the
/// stacked S, A, B and S₁, U, M and M_Δ, then the largest of one pair's
/// build, the pencil's, the walk's and the bars after it.
fn uniform_adjoint_plan(
    class: Class,
    counts: &Counts,
    roots: usize,
    width: usize,
    lwork: usize,
) -> Result<Plan> {
    let n = counts.act;
    let (d, extent) = sizes(class, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if class == Class::Sijrs || tuples(class, counts, extent) == 0 {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let n1 = n1(class, n);
    let big = roots * d;
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let mut build = 0;
    for &b in matrices(class) {
        build = build.max(b.scratch(n)?);
    }
    let pair = made + build.max(3 * d * d + d * n1 + regroup_scratch(class, n)?);
    let solve = 3 * big * big + 3 * big + lwork;
    let held = 2 * roots * (d + n1) * big + 6 * big * big + roots * big * n1;
    let count = tuples(class, counts, step);
    let rows = count * big;
    let sh = shares(class);
    let out = y_dims(class, counts, step, big);
    let td = t_dims(class, n, big);
    let (mut slabs_len, mut contract) = (0, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract
            .max(block.scratch(counts, step))
            .max(contraction_scratch(spec, &dims, &td, &out)?);
    }
    let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
    if let Some(spec) = one_body(class) {
        contract = contract.max(contraction_scratch(
            spec,
            &h1e_dims,
            &t1_dims(class, n, big),
            &out,
        )?);
    }
    // y and ȳ, every root's; a, w and (Δ − E_N) a, every ket's; and
    // Srsi's every ket's λ and the orbital energies, held for its poles on
    // the device, their kernel's scratch in the contractions'.
    let (on_card, kernels) = match class {
        Class::Srsi => (
            roots * big + counts.core + counts.virt,
            srsi::finish_workspace_len((counts.core, counts.virt), step)
                + roots * srsi::FINISH_FIELDS,
        ),
        _ => (0, 0),
    };
    let walk = 2 * (slabs_len + copy)
        + 2 * roots * sh * rows
        + 3 * roots * rows
        + contract.max(kernels)
        + on_card;
    let span = (2 * big * big).max(4 * big * big + big + lwork);
    let back = 2 * made
        + 3 * d * d
        + d * n1
        + build
            .max(back_scratch(class, n)?)
            .max(transition_derivative_scratch(matrices(class), n)?);
    let dots = 2 * d * d + roots * roots;
    let after = 3 * big * big + roots * big * n1 + span.max(back).max(dots);
    Ok(Plan {
        step,
        device: held + pair.max(solve).max(walk).max(after),
        pinned: (big * big).max(2 * roots * sh * rows + 3 * roots * rows),
    })
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`uniform_class_adjoint`] takes over `counts` and `roots` states at
/// `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one, and `lwork` is syevd's
/// work at every order up to `roots · max(n_act³, 2 n_act²)`: the most of
/// the eight classes', each taking the one scratch in turn. A class's is
/// every root's T, t1 and their bars at up to `roots · d` kept modes, the
/// stacked S, A, B (`(roots d)²` each) and S₁, U, M and M_Δ (`(roots d)²`
/// each), then the largest of one pair's intermediates and regrouping, the
/// pencil's (three `(roots d)²`, three vectors and the work), the walk's
/// (its slabs and their bars, every root's `y` and `ȳ`, every ket's
/// multipliers and their contractions) and the bars after it (the bars on
/// A, S and B, `(roots d)²` each, and on S₁, then the larger of the kept
/// span's rotation and a pair's intermediates, their bars and their
/// reverse); pinned, the larger of `(roots d)²` and a batch's host copies.
/// Sijrs's is [`sc_adjoint::adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc::uniform_scratch;
/// use fb_mrpt::nevpt2::pc_adjoint::uniform_adjoint_scratch;
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let forward = uniform_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// let reverse = uniform_adjoint_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// assert!(forward.0 < reverse.0);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn uniform_adjoint_scratch(
    counts: &Counts,
    roots: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = if class == Class::Sijrs {
            sc_adjoint::adjoint_scratch(class, counts, batch)?
        } else {
            let p = uniform_adjoint_plan(class, counts, roots, width, lwork)?;
            (p.device, p.pinned)
        };
        Ok((d.max(cd), p.max(cp)))
    })
}

/// Returns the uniform couplings of `class` over the n × n `pairs` and the
/// model-space Hamiltonian `h`, with the raw partial derivatives of `⟨W̄,
/// C⟩` (the module's "The uniform solve backwards").
///
/// `pairs[M n + N]` is bra M, ket N, and `h` is n × n symmetric; the
/// couplings are as [`super::qd::pc_effective_hamiltonian_uniform`]'s
/// class gives them, and `⟨W̄, C⟩`'s raw partial derivatives added onto
/// each pair's `bars` (the orbital energies' and the `h1e_v`'s onto the
/// first's, as the solve reads them from it), onto Λ (`lambda`,
/// [`LambdaTarget`]) and onto `h_bar`, symmetrized, at `w_bar` (n × n
/// symmetric) on C (the module's "The uniform solve backwards"). Its slabs
/// are walked `batch` of the batch axis at a time, each read back through
/// the host end `host`; `scratch` and `host` hold
/// [`uniform_adjoint_scratch`]'s doubles at syevd's work over every order
/// up to `n d`, which this queries on `gpu`; `info` and `host_info` one
/// `i32` each. Sijrs's is its SC energy's reverse at the weight `tr W̄`.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under the plan's, or a
/// contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; the forward's `Numerical` refusals, naming the class and the
/// state, with the bars then unspecified; an intermediate's, a slab's, a
/// contraction's, a copy's or a gemm's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    le!(1, pairs.len()) && eq!(pairs.len().isqrt().pow(2), pairs.len()),
    "pairs are n × n for some n ≥ 1"
)]
#[debug_requires(
    eq!(h.len(), pairs.len()) && eq!(w_bar.len(), pairs.len()),
    "h and W̄ are n × n"
)]
#[debug_requires(
    eq!(bars.len(), pairs.len()) && eq!(h_bar.len(), pairs.len()),
    "a bar set a pair, and h̄ n × n"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the forward's, W̄, and the bars, h̄ and Λ"
)]
#[track_caller]
pub fn uniform_class_adjoint<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, w_bar): (&[f64], &[f64]),
    batch: Batch,
    floor: f64,
    bars: &mut [EnergyBars<'_>],
    h_bar: &mut [f64],
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<ClassEnergy>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (out, _) = uniform_walk::<Vec<f64>, _, _, _>(
        gpu,
        class,
        counts,
        blocks,
        pairs,
        (h, w_bar),
        (batch, floor),
        (None, None),
        false,
        bars,
        h_bar,
        lambda,
        (host, host_info),
        scratch,
        info,
    )?;
    Ok(out)
}

/// Runs [`uniform_class_adjoint`] of `class` but Sijrs through the walk
/// the fixed walk shares (the module's "The fixed walk", over "The uniform
/// solve backwards").
///
/// With `held` none it is that adjoint at its own solve; with `held`, the
/// fixed walk at the held set: U, ω, S's V and σ, every root's ȳ, M, M_Δ,
/// the orbital energies' bars and H̄′ the held set's, and the stack its
/// own inputs'. It returns C at the multipliers it ran at, and, with
/// `report`, what it ran at and read, else an empty [`Held`]. A uniform
/// held set's U is `n d × m` column-major, ω its `lambda`, V and σ the
/// stacked metric's (empty where the cut drops nothing), `y` and `y_bar`
/// every root's rows, root by root and share by share over the whole
/// extent's tuples, `delta` each tuple's Δ, and `h_frame` H̄′. Its scratch
/// is [`uniform_adjoint_scratch`]'s.
///
/// # Errors
/// [`uniform_class_adjoint`]'s, but a fixed walk's poles, which it does
/// not check; `InvalidConfig` for Sijrs with a held set (SC's, with no
/// solve), or a held set of the wrong lengths.
///
/// # Panics
/// [`uniform_class_adjoint`]'s.
#[debug_requires(
    le!(1, pairs.len()) && eq!(pairs.len().isqrt().pow(2), pairs.len()),
    "pairs are n × n for some n ≥ 1"
)]
#[debug_requires(
    eq!(h.len(), pairs.len()) && eq!(w_bar.len(), pairs.len()),
    "h and W̄ are n × n"
)]
#[debug_requires(
    eq!(bars.len(), pairs.len()) && eq!(h_bar.len(), pairs.len()),
    "a bar set a pair, and h̄ n × n"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "uniform_class_adjoint's, and the held set and the report"
)]
#[track_caller]
pub fn uniform_class_walk<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, w_bar): (&[f64], &[f64]),
    (batch, floor): (Batch, f64),
    (held, report): (Option<&Held>, bool),
    bars: &mut [EnergyBars<'_>],
    h_bar: &mut [f64],
    lambda: impl LambdaTarget,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<ClassEnergy>, Held)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    uniform_walk(
        gpu,
        class,
        counts,
        blocks,
        pairs,
        (h, w_bar),
        (batch, floor),
        (held, None),
        report,
        bars,
        h_bar,
        lambda,
        (host, host_info),
        scratch,
        info,
    )
}

/// A uniform fixed walk's rows a batch at a time, in place of its held
/// set's `ȳ`: given the batch's tuples and what it read, every root's y
/// laid as the batch's (root by root, share by share, `ts.len() · m`
/// each), it writes the batch's ȳ, laid alike.
pub(super) type UniformRows<'r> = &'r mut dyn FnMut(Range<usize>, &[f64], &mut [f64]);

/// [`uniform_class_walk`]'s body, its held ȳ through `rows` when given,
/// its report where `rep` is on ([`Report`]: a `Vec` each field, or a
/// [`HeldPool`]'s slabs).
#[expect(
    clippy::too_many_arguments,
    reason = "uniform_class_walk's, and the rows' hook"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the stack, the pencil, the walk backwards and the bars after it, in order"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "C, the frame's matrices, a batch's multipliers, h̄ and the report on the host, n² or a batch's rows"
)]
#[track_caller]
pub(super) fn uniform_walk<B, R, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, w_bar): (&[f64], &[f64]),
    (batch, floor): (Batch, f64),
    (held, mut rows_of): (Option<&Held<B>>, Option<UniformRows<'_>>),
    rep: R,
    bars: &mut [EnergyBars<'_>],
    h_bar: &mut [f64],
    mut lambda: impl LambdaTarget,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<ClassEnergy>, Held<R::Buf>)>
where
    B: HeldField,
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let report = rep.on();
    let roots = pairs.len().isqrt();
    let first = pairs[0];
    let none_all = || (0..roots * roots).map(|_| none()).collect::<Vec<_>>();
    if class == Class::Sijrs {
        if held.is_some() {
            return Err(Error::config(
                "nevpt2 PC Sijrs uniform fixed walk: Sijrs has no solve to hold",
            ));
        }
        let weight = (0..roots).map(|k| w_bar[k * (roots + 1)]).sum();
        let seed = Seed::Own { weight, a: &[] };
        let of_sc = sc_adjoint::reverse(
            gpu,
            class,
            counts,
            blocks,
            first,
            batch,
            seed,
            &mut bars[0],
            lambda,
            host,
            scratch,
        )?;
        let mut out = none_all();
        for k in 0..roots {
            out[k * (roots + 1)].energy = of_sc.energy;
        }
        return Ok((out, Held::empty()));
    }
    let (d, extent) = sizes(class, counts);
    let total = tuples(class, counts, extent);
    if total == 0 {
        return Ok((none_all(), Held::empty()));
    }
    let (n, nc, nv) = (counts.act, counts.core, counts.virt);
    let n1 = n1(class, n);
    let big = roots * d;
    if let Some(held) = held {
        let m = held.lambda.len();
        let rows = if rows_of.is_some() {
            0
        } else {
            roots * shares(class) * total * m
        };
        let span = if m < big { (big * big, big) } else { (0, 0) };
        let want = [
            ("U", held.u.doubles(), big * m),
            ("V", held.v.doubles(), span.0),
            ("σ", held.sigma.len(), span.1),
            ("ȳ", held.y_bar.host().len(), rows),
            ("M", held.m.doubles(), m * m),
            ("M_Δ", held.m_delta.doubles(), m * m),
            ("the core bar", held.core_bar.len(), counts.core),
            ("the virtual bar", held.virt_bar.len(), counts.virt),
            ("H̄′", held.h_frame.len(), roots * roots),
        ];
        if m == 0 || m > big {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} uniform fixed walk: {m} kept modes of {big}"
            )));
        }
        if let Some((what, got, len)) = want.iter().find(|(_, got, len)| got != len) {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} uniform fixed walk: {what} is {got} doubles, not {len}"
            )));
        }
    }
    let lwork = syevd_lwork(1..=big, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let plan_at = |w: usize| uniform_adjoint_plan(class, counts, roots, w, lwork);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |x: usize| x.saturating_mul(size_of::<f64>());
            let room = (bytes(scratch.len()) as u64, bytes(host_len) as u64);
            widest(&widths, room, |w| {
                plan_at(w).map_or((usize::MAX, usize::MAX), |p| {
                    (bytes(p.device), bytes(p.pinned))
                })
            })
            .unwrap_or(1)
        }
    };
    let plan = plan_at(width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform reverse: its scratch is {} doubles and its host end {}, \
             under the {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let step = plan.step;
    let (bigi, di) = (dispatch(class, big)?, dispatch(class, d)?);
    let (hc, e, v) = frame(h, roots);
    // V_MN, column-major: column N the eigenvector of e_N.
    let vv = |m: usize, k: usize| v[k * roots + m];
    // C̄′ = Vᵀ W̄ V, the multipliers on the eigenframe's C′.
    let mut cb = vec![0.0; roots * roots];
    for p in 0..roots {
        for q in 0..roots {
            let mut sum = 0.0;
            for i in 0..roots {
                for j in 0..roots {
                    sum += vv(i, p) * w_bar[i * roots + j] * vv(j, q);
                }
            }
            cb[p * roots + q] = sum;
        }
    }
    let (mut ts, mut rest) = split_at_mut(scratch, roots * d * big);
    let (mut t1s, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (mut t_bars, mut rest) = split_at_mut(&mut rest, roots * d * big);
    let (mut t1_bars, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (mut s_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut a_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut b_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut s1_all, mut rest) = split_at_mut(&mut rest, roots * big * n1);
    let (mut u, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut mgg, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut mgg_delta, mut region) = split_at_mut(&mut rest, big * big);
    let on = gpu.stream();
    stack(
        gpu,
        class,
        counts,
        pairs,
        (&hc, &v),
        (&mut s_all, &mut a_all, &mut b_all, &mut s1_all),
        &mut region,
        (&mut *host, &mut *host_info),
    )?;

    // The forward's pencil over every root's span, and every root's T and
    // t1 against it.
    let mut walk = Walk {
        gpu,
        counts,
        inputs: first,
        host: &mut *host,
        host_info: &mut *host_info,
    };
    let solved = if let Some(held) = held {
        let m = held.lambda.len();
        held.u
            .onto(gpu, &mut *walk.host, &mut part_mut(&mut u, 0, big * m))?;
        Solved {
            lambda: held.lambda.clone(),
            dropped: big - m,
            cut: 0.0,
            kept: 0.0,
            u: Vec::new(),
        }
    } else {
        let solved = walk
            .pencil(
                class,
                (&s_all, &a_all, (0, big)),
                big,
                floor,
                &mut region,
                info,
            )
            .map_err(|e| e.with_context(format!("states 0..{roots}")))?;
        let m = solved.lambda.len();
        on.copy_device(
            &mut part_mut(&mut u, 0, big * m),
            &part(&region, 0, big * m),
        )?;
        solved
    };
    let m = solved.lambda.len();
    let mi = dispatch(class, m)?;
    let u = part(&u, 0, big * m);
    right_sides(
        gpu,
        class,
        (d, roots),
        (u, 0, m),
        (&b_all, &s1_all),
        (&mut ts, &mut t1s),
    )?;
    for x in [&mut t_bars, &mut t1_bars, &mut mgg, &mut mgg_delta] {
        on.zero(x)?;
    }
    if let Some(held) = held {
        held.m
            .onto(gpu, &mut *walk.host, &mut part_mut(&mut mgg, 0, m * m))?;
        let mut to = part_mut(&mut mgg_delta, 0, m * m);
        held.m_delta.onto(gpu, &mut *walk.host, &mut to)?;
    }
    let lambdas: Vec<Vec<f64>> = (0..roots)
        .map(|k| solved.lambda.iter().map(|w| w - e[k]).collect())
        .collect();

    // The walk backwards: every root's y, the forward's C′ and poles, then
    // every ket's multipliers onto every root's ȳ, M and M_Δ.
    let sh = shares(class);
    let td = t_dims(class, n, m);
    let t1d = t1_dims(class, n, m);
    let t_len: usize = td.iter().product();
    let energies = (first.e_core, first.e_virt);
    let mut c = vec![0.0; roots * roots];
    let mut poles: Vec<Poles> = (0..roots).map(|_| Poles::uniform(big)).collect();
    let dead = Poles::uniform(big);
    let mut h_frame = held.map_or_else(|| vec![0.0; roots * roots], |x| x.h_frame.clone());
    let mut core_bar = held.map_or_else(|| vec![0.0; nc], |x| x.core_bar.clone());
    let mut virt_bar = held.map_or_else(|| vec![0.0; nv], |x| x.virt_bar.clone());
    let row_len = if report { roots * sh * total * m } else { 0 };
    let (mut rep_y, mut rep_y_bar) = (rep.lend("y", row_len)?, rep.lend("ȳ", row_len)?);
    let mut rep_delta = rep.lend("Δ", if report { total } else { 0 })?;
    let slabs_len = |nb: usize| -> usize {
        walked(class)
            .iter()
            .map(|w| slab_dims(w.0, counts, nb).iter().product::<usize>())
            .sum()
    };
    let block_si = |b0: usize, nb: usize| Block::of(&[n, nc], &[0, b0], &[n, nb]);
    // Srsi's ket poles on the device (`fb_ci::srsi::finish`): every ket's
    // λ and the orbital energies at the region's tail.
    let on_card = class == Class::Srsi;
    let held_len = if on_card { roots * m + nc + nv } else { 0 };
    let cut = region.len() - held_len;
    let (mut walk_region, mut held_srsi) = split_at_mut(&mut region, cut);
    let (mut lambdas_d, mut rest) =
        split_at_mut(&mut held_srsi, if on_card { roots * m } else { 0 });
    let (mut ec_d, mut ev_d) = split_at_mut(&mut rest, if on_card { nc } else { 0 });
    if on_card {
        walk.put(&mut lambdas_d, lambdas.iter().flatten().copied())?;
        walk.put(&mut ec_d, first.e_core.iter().copied())?;
        walk.put(&mut ev_d, first.e_virt.iter().copied())?;
    }
    let (ec_d, ev_d) = (part(&ec_d, 0, ec_d.len()), part(&ev_d, 0, ev_d.len()));
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + step).min(extent);
        let nb = b1 - b0;
        let count = tuples(class, counts, nb);
        let rows = count * m;
        let out = y_dims(class, counts, nb, m);
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let dense = Block::whole(&[n, nb]);
        let (mut y, mut rest) = split_at_mut(&mut walk_region, roots * sh * rows);
        let (mut y_bar, mut rest) = split_at_mut(&mut rest, roots * sh * rows);
        let (mut a_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (mut w_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (mut ad_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (mut xs, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut x_bars, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
        let (mut h1e_bar, mut work) = split_at_mut(&mut rest, copy);
        on.zero(&mut y)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let mut x = part_mut(&mut xs, at, len);
            slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
            let x = part(&x, 0, len);
            for r in 0..roots {
                let t = part(&ts, r * d * m + tb * (d / 2) * m, t_len);
                let ops = [(x, &dims[..]), (t, &td[..])];
                let mut yo = part_mut(&mut y, (r * sh + share) * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            }
            at += len;
        }
        if class == Class::Si {
            let from = (&first.h1e_v_si, &block_si(b0, nb));
            permute(gpu, 1.0, from, 0.0, (&mut h1e_copy, &dense))?;
        }
        let one = one_body(class).map(|spec| {
            let h1e_v = match class {
                Class::Sr => part(&first.h1e_v_sr, b0 * n, nb * n),
                Class::Si => part(&h1e_copy, 0, copy),
                _ => part(&first.h1e_v_sir, b0 * nc, nb * nc),
            };
            (spec, h1e_v)
        });
        if let Some((spec, h1e_v)) = one {
            for r in 0..roots {
                let t1 = part(&t1s, r * n1 * m, n1 * m);
                let ops = [(h1e_v, &h1e_dims[..]), (t1, &t1d[..])];
                let mut yo = part_mut(&mut y, r * sh * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            }
        }

        // The batch's y on the host, the forward's C′ and poles from it,
        // and the multipliers after it in the host end, each up in turn.
        let all = roots * sh * rows;
        let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
        if on_card {
            // Every ket's poles: its fields a row each, down at once.
            let (mut partials, mut fields) =
                split_at_mut(&mut work, srsi::finish_workspace_len((nc, nv), nb));
            for (ket, of) in poles.iter().enumerate() {
                let own = part(&y, ket * sh * rows, sh * rows);
                let at = ket * srsi::FINISH_FIELDS;
                srsi::finish(
                    gpu,
                    (nc, nv),
                    (b0, b1),
                    &own,
                    &part(&lambdas_d, ket * m, m),
                    (&ec_d, &ev_d),
                    of.dead(),
                    &mut partials,
                    &mut part_mut(&mut fields, at, srsi::FINISH_FIELDS),
                )?;
            }
            let fields = part(&fields, 0, roots * srsi::FINISH_FIELDS);
            end = turn_read!(on.download(end, &fields)?)?;
            for (f, of) in end.chunks(srsi::FINISH_FIELDS).zip(poles.iter_mut()) {
                of.merge((f[3], f[4]), (f[5], f[6]), f[7]);
            }
        }
        end = turn_read!(on.download(end, &part(&y, 0, all))?)?;
        {
            let (yh, rest) = end.split_at_mut(all);
            for ket in 0..roots {
                let own = &yh[ket * sh * rows..(ket + 1) * sh * rows];
                let mut skip = 0.0;
                if !on_card {
                    finish_over(
                        counts,
                        energies,
                        class,
                        (b0, b1),
                        own,
                        &lambdas[ket],
                        &mut skip,
                        None,
                        None,
                        &mut poles[ket],
                    );
                }
                for bra in 0..roots {
                    let of = &yh[bra * sh * rows..bra * sh * rows + rows];
                    finish_over(
                        counts,
                        energies,
                        class,
                        (b0, b1),
                        own,
                        &lambdas[ket],
                        &mut skip,
                        None,
                        Some((of, &mut c[bra * roots + ket])),
                        &mut Poles::uniform(big),
                    );
                }
            }
            let (yb, rest) = rest.split_at_mut(all);
            let (ah, rest) = rest.split_at_mut(roots * rows);
            let (wh, rest) = rest.split_at_mut(roots * rows);
            let adh = &mut rest[..roots * rows];
            yb.fill(0.0);
            ah.fill(0.0);
            wh.fill(0.0);
            adh.fill(0.0);
            let yh = &*yh;
            let t0 = tuples(class, counts, b0);
            if report {
                each_tuple(
                    counts,
                    energies,
                    class,
                    (b0, b1),
                    &mut |t, _, delta, _, _| {
                        rep_delta[t0 + t] = delta;
                    },
                );
            }
            let (mut aw, mut ww) = (vec![0.0; roots], vec![0.0; roots]);
            let mut tuple = |t: usize, pair: Pair, delta: f64, virt: &[usize], core: &[usize]| {
                let o = t * m;
                let mut on_delta = 0.0;
                for k in 0..m {
                    for ket in 0..roots {
                        let yk = &yh[ket * sh * rows..];
                        let partner = match pair {
                            Pair::Single(_) => None,
                            Pair::Row(p) => Some(&yk[p * m..p * m + m]),
                            Pair::Exchange => Some(&yk[rows + o..rows + o + m]),
                        };
                        let own = &yk[o..o + m];
                        let scale = own
                            .iter()
                            .chain(partner.into_iter().flatten())
                            .fold(0.0_f64, |a, y| a.max(y.abs()));
                        (aw[ket], ww[ket]) = (0.0, 0.0);
                        let den = lambdas[ket][k] + delta;
                        // A round-off numerator's term carries nothing in
                        // C but its first order onto ȳ_N, a_N, whose bra
                        // numerators need not vanish with it; on a pole,
                        // λ + Δ − e_N at round-off of its terms, nothing.
                        let terms = solved.lambda[k].abs() + e[ket].abs() + delta.abs();
                        if !dead.live(own[k], partner.map(|p| p[k]), scale)
                            && !dead.live(den, None, terms)
                        {
                            continue;
                        }
                        let g = own[k] / den;
                        let w = match pair {
                            Pair::Single(c) => c * g,
                            Pair::Row(_) | Pair::Exchange => {
                                2.0 * g - partner.map_or(0.0, |p| p[k]) / den
                            }
                        };
                        let q: f64 = (0..roots)
                            .map(|bra| cb[bra * roots + ket] * yh[bra * sh * rows + o + k])
                            .sum();
                        let a = q / den;
                        (aw[ket], ww[ket]) = (a, w);
                        let at = ket * rows + o + k;
                        (ah[at], wh[at], adh[at]) = (a, w, (delta - e[ket]) * a);
                        for bra in 0..roots {
                            yb[bra * sh * rows + o + k] -= cb[bra * roots + ket] * w;
                        }
                        let own_at = ket * sh * rows + o + k;
                        match pair {
                            Pair::Single(c) => yb[own_at] -= c * a,
                            Pair::Row(p) => {
                                yb[own_at] -= 2.0 * a;
                                yb[ket * sh * rows + p * m + k] += a;
                            }
                            Pair::Exchange => {
                                yb[own_at] -= 2.0 * a;
                                yb[own_at + rows] += a;
                            }
                        }
                        on_delta += a * w;
                    }
                    for x in 0..roots {
                        for y in 0..roots {
                            h_frame[x * roots + y] -= aw[x] * ww[y];
                        }
                    }
                }
                for &i in virt {
                    virt_bar[i] += on_delta;
                }
                for &i in core {
                    core_bar[i] -= on_delta;
                }
            };
            match (held, rows_of.as_mut()) {
                (None, _) => each_tuple(counts, energies, class, (b0, b1), &mut tuple),
                (Some(_), Some(rows_of)) => rows_of(t0..t0 + count, yh, yb),
                (Some(held), None) => {
                    for (r, run) in yb.chunks_mut(rows).enumerate() {
                        let from = (r * total + t0) * m;
                        run.copy_from_slice(&held.y_bar.host()[from..from + rows]);
                    }
                }
            }
            if report {
                for (r, (got, bar)) in yh.chunks(rows).zip(yb.chunks(rows)).enumerate() {
                    let from = (r * total + t0) * m;
                    rep_y[from..from + rows].copy_from_slice(got);
                    rep_y_bar[from..from + rows].copy_from_slice(bar);
                }
            }
        }
        let ups = if held.is_some() { 1 } else { 4 };
        for (dst, from) in [
            (&mut y_bar, all),
            (&mut a_rows, 2 * all),
            (&mut w_rows, 2 * all + roots * rows),
            (&mut ad_rows, 2 * all + 2 * roots * rows),
        ]
        .into_iter()
        .take(ups)
        {
            end = up(on, dst, end, from)?;
        }
        *walk.host = Some(end);

        // M += Σ_N Σ_t a_t w_tᵀ and M_Δ += Σ_N Σ_t (Δ_t − E_N) a_t w_tᵀ,
        // every ket's rows one m × (n count) column-major run.
        if rows > 0 && held.is_none() {
            let ci = dispatch(class, roots * count)?;
            let w = part(&w_rows, 0, roots * rows);
            for (of, to) in [
                (part(&a_rows, 0, roots * rows), &mut mgg),
                (part(&ad_rows, 0, roots * rows), &mut mgg_delta),
            ] {
                gpu.gemm(OP_N, OP_T, mi, mi, ci, 1.0, &of, mi, &w, mi, 1.0, to, mi)?;
            }
        }
        // Every root's einsums backwards: its T̄ and t̄1, the slabs' bars
        // and h1e_v's (Si's on its dense copy, permuted back).
        if let Some((spec, h1e_v)) = one {
            let (rows_of, of_t1) = (swapped(spec, 0)?, swapped(spec, 1)?);
            if class == Class::Si {
                on.zero(&mut h1e_bar)?;
            }
            for r in 0..roots {
                let bar = (part(&y_bar, r * sh * rows, rows), &out[..]);
                let ops = [bar, (h1e_v, &h1e_dims[..])];
                let mut to = part_mut(&mut t1_bars, r * n1 * m, n1 * m);
                einsum(gpu, &of_t1, &ops, None, 1.0, (&mut to, &t1d), &mut work)?;
                let ops = [bar, (part(&t1s, r * n1 * m, n1 * m), &t1d[..])];
                match class {
                    Class::Sr => {
                        let mut to = part_mut(&mut bars[0].h1e_v_sr, b0 * n, nb * n);
                        einsum(
                            gpu,
                            &rows_of,
                            &ops,
                            None,
                            1.0,
                            (&mut to, &h1e_dims),
                            &mut work,
                        )?;
                    }
                    Class::Si => {
                        let to = (&mut h1e_bar, &h1e_dims[..]);
                        einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut work)?;
                    }
                    _ => {
                        let mut to = part_mut(&mut bars[0].h1e_v_sir, b0 * nc, nb * nc);
                        einsum(
                            gpu,
                            &rows_of,
                            &ops,
                            None,
                            1.0,
                            (&mut to, &h1e_dims),
                            &mut work,
                        )?;
                    }
                }
            }
            if class == Class::Si {
                let from = (&h1e_bar, &dense);
                permute(
                    gpu,
                    1.0,
                    from,
                    1.0,
                    (&mut bars[0].h1e_v_si, &block_si(b0, nb)),
                )?;
            }
        }
        on.zero(&mut x_bars)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let x = (part(&xs, at, len), &dims[..]);
            let mut x_bar = part_mut(&mut x_bars, at, len);
            for r in 0..roots {
                let bar = (part(&y_bar, (r * sh + share) * rows, rows), &out[..]);
                let block_at = r * d * m + tb * (d / 2) * m;
                let mut tb_bar = part_mut(&mut t_bars, block_at, t_len);
                einsum(
                    gpu,
                    &swapped(spec, 1)?,
                    &[bar, x],
                    None,
                    1.0,
                    (&mut tb_bar, &td),
                    &mut work,
                )?;
                let t = (part(&ts, block_at, t_len), &td[..]);
                einsum(
                    gpu,
                    &swapped(spec, 0)?,
                    &[bar, t],
                    None,
                    1.0,
                    (&mut x_bar, &dims),
                    &mut work,
                )?;
            }
            let x_bar = part(&x_bar, 0, len);
            slab_adjoint(
                gpu,
                counts,
                blocks,
                block,
                b0..b1,
                &x_bar,
                &mut lambda,
                &mut work,
            )?;
            at += len;
        }
        b0 = b1;
    }
    for (ket, poles) in poles.iter().enumerate().filter(|_| held.is_none()) {
        poles
            .check(class, big)
            .map_err(|e| e.with_context(format!("state {ket}")))?;
    }
    for (to, x) in bars[0].e_core.iter_mut().zip(&core_bar) {
        *to += x;
    }
    for (to, x) in bars[0].e_virt.iter_mut().zip(&virt_bar) {
        *to += x;
    }

    // The bars on the stacked A, S (symmetrized, as the pencil read them)
    // and B, and on S₁.
    let (mut a_bar, mut rest) = split_at_mut(&mut region, big * big);
    let (mut s_bar, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut b_bar, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut s1_bar, mut region) = split_at_mut(&mut rest, roots * big * n1);
    {
        // U M Uᵀ, symmetrized, into Ā; U M_Δ Uᵀ and the span's Y into B̄,
        // symmetrized into S̄.
        let (mut z, mut rest) = split_at_mut(&mut region, big * m);
        let mut g = part_mut(&mut rest, 0, big * big);
        let mgg = part(&mgg, 0, m * m);
        let mgg_delta = part(&mgg_delta, 0, m * m);
        gpu.gemm(
            OP_N, OP_N, bigi, mi, mi, 1.0, &u, bigi, &mgg, mi, 0.0, &mut z, bigi,
        )?;
        gpu.gemm(
            OP_N, OP_T, bigi, bigi, mi, 1.0, &z, bigi, &u, bigi, 0.0, &mut g, bigi,
        )?;
        fb_recipes::symmetrize(
            gpu,
            big,
            (0.5, fb_recipes::Parity::Symmetric),
            &g,
            &mut a_bar,
        )?;
        gpu.gemm(
            OP_N, OP_N, bigi, mi, mi, 1.0, &u, bigi, &mgg_delta, mi, 0.0, &mut z, bigi,
        )?;
        gpu.gemm(
            OP_N, OP_T, bigi, bigi, mi, 1.0, &z, bigi, &u, bigi, 0.0, &mut b_bar, bigi,
        )?;
    }
    let (mut rep_v, mut rep_sigma) = (R::Buf::default(), Vec::new());
    if solved.dropped > 0 {
        // S = V σ Vᵀ again, the pencil's metric; Ū = Σ_r B_r T̄_r + S₁_r
        // t̄1_r + A U (M + Mᵀ), the last by `span_rotation`.
        let mgg = part(&mgg, 0, m * m);
        {
            let (mut vs, mut rest) = split_at_mut(&mut region, big * big);
            let (mut sigma, mut rest) = split_at_mut(&mut rest, big);
            let (mut x, mut rest) = split_at_mut(&mut rest, big * big);
            let (mut ub, mut rest) = split_at_mut(&mut rest, big * big);
            let (mut ku, mut work) = split_at_mut(&mut rest, big * big);
            let sigma = if let Some(held) = held {
                held.v.onto(gpu, &mut *walk.host, &mut vs)?;
                held.sigma.clone()
            } else {
                fb_recipes::symmetrize(
                    gpu,
                    big,
                    (0.5, fb_recipes::Parity::Symmetric),
                    &s_all,
                    &mut vs,
                )?;
                walk.eigensolve(class, big, &mut vs, &mut sigma, &mut work, info)?;
                walk.eigen(class, "stacked metric", &sigma, info)?
            };
            if report {
                rep_v = walk.read(&vs, |x| rep.hold("V", x))??;
                rep_sigma.clone_from(&sigma);
            }
            let mut ub_m = part_mut(&mut ub, 0, big * m);
            on.zero(&mut ub_m)?;
            for r in 0..roots {
                let b = part(&b_all, r * d, big * big - r * d);
                let t_bar = part(&t_bars, r * d * m, d * m);
                gpu.gemm(
                    OP_T, OP_T, bigi, mi, di, 1.0, &b, bigi, &t_bar, mi, 1.0, &mut ub_m, bigi,
                )?;
                if n1 > 0 {
                    let n1i = dispatch(class, n1)?;
                    let s1 = part(&s1_all, r * big * n1, big * n1);
                    let t1_bar = part(&t1_bars, r * n1 * m, n1 * m);
                    gpu.gemm(
                        OP_T, OP_T, bigi, mi, n1i, 1.0, &s1, n1i, &t1_bar, mi, 1.0, &mut ub_m, bigi,
                    )?;
                }
            }
            // A U, A symmetrized as the pencil read it.
            gpu.gemm(
                OP_N, OP_N, bigi, mi, bigi, 0.5, &a_all, bigi, &u, bigi, 0.0, &mut ku, bigi,
            )?;
            gpu.gemm(
                OP_T, OP_N, bigi, mi, bigi, 0.5, &a_all, bigi, &u, bigi, 1.0, &mut ku, bigi,
            )?;
            span_rotation(
                &mut walk,
                class,
                (u, mgg),
                (part(&vs, 0, big * big), &sigma),
                (&mut x, &mut ub, &mut ku),
                &mut b_bar,
            )?;
        }
    }
    fb_recipes::symmetrize(
        gpu,
        big,
        (0.5, fb_recipes::Parity::Symmetric),
        &b_bar,
        &mut s_bar,
    )?;
    // B̄ = U T̄_rᵀ over B's column block r (row-major B's column-major
    // view, rows r d on, is the block's transpose), and S₁'s slab r's
    // U t̄1_rᵀ.
    for r in 0..roots {
        let t_bar = part(&t_bars, r * d * m, d * m);
        let mut to = part_mut(&mut b_bar, r * d, big * big - r * d);
        gpu.gemm(
            OP_T, OP_T, di, bigi, mi, 1.0, &t_bar, mi, &u, bigi, 0.0, &mut to, bigi,
        )?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let t1_bar = part(&t1_bars, r * n1 * m, n1 * m);
            let mut to = part_mut(&mut s1_bar, r * big * n1, big * n1);
            gpu.gemm(
                OP_T, OP_T, n1i, bigi, mi, 1.0, &t1_bar, mi, &u, bigi, 0.0, &mut to, n1i,
            )?;
        }
    }
    let (a_bar, s_bar, b_bar, s1_bar) = (
        part(&a_bar, 0, big * big),
        part(&s_bar, 0, big * big),
        part(&b_bar, 0, big * big),
        part(&s1_bar, 0, roots * big * n1),
    );
    let at = |x: usize, y: usize| Block::of(&[big, big], &[x * d, y * d], &[d, d]);
    let whole = Block::whole(&[d, d]);

    // h̄′ through A = K + S (h′ ⊗ 1): Σ_a ⟨Ā_(a,c), S_(a,b)⟩ onto (b, c).
    let d2i = dispatch(class, d * d)?;
    let mut h_dots = vec![0.0; roots * roots];
    {
        let (mut x, mut rest) = split_at_mut(&mut region, d * d);
        let (mut y, mut rest) = split_at_mut(&mut rest, d * d);
        let mut dots = part_mut(&mut rest, 0, roots * roots);
        on.zero(&mut dots)?;
        for a in 0..roots {
            for c in 0..roots {
                permute(gpu, 1.0, (&a_bar, &at(a, c)), 0.0, (&mut x, &whole))?;
                for b in 0..roots {
                    permute(gpu, 1.0, (&s_all, &at(a, b)), 0.0, (&mut y, &whole))?;
                    let mut to = part_mut(&mut dots, b * roots + c, 1);
                    gpu.gemm(
                        OP_T, OP_N, 1, 1, d2i, 1.0, &x, d2i, &y, d2i, 1.0, &mut to, 1,
                    )?;
                }
            }
        }
        walk.read(&dots, |x| h_dots.copy_from_slice(x))?;
    }
    // h̄′ through the frame, V (−Σ a ⊗ w) Vᵀ, and h̄ symmetrized, less its
    // trace's share on the diagonal: h′ is h less its mean diagonal.
    let mut h_prime = h_dots;
    for i in 0..roots {
        for j in 0..roots {
            let mut sum = 0.0;
            for x in 0..roots {
                for y in 0..roots {
                    sum += vv(i, x) * h_frame[x * roots + y] * vv(j, y);
                }
            }
            h_prime[i * roots + j] += sum;
        }
    }
    let trace = (0..roots).map(|k| h_prime[k * (roots + 1)]).sum::<f64>() / roots as f64;
    for i in 0..roots {
        for j in 0..roots {
            let sym = 0.5 * (h_prime[i * roots + j] + h_prime[j * roots + i]);
            h_bar[i * roots + j] += sym - if i == j { trace } else { 0.0 };
        }
    }

    // Each pair's K̄ = Ā_(a,b), S̄ = S̄_(a,b) + Σ_c h′_bc Ā_(a,c) + V_bc
    // B̄_(a,c) and S̄₁ = Σ_c V_bc S̄₁_(c; a), back through its regrouping
    // and its intermediates onto its bars.
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    for a in 0..roots {
        for b in 0..roots {
            let pair = pairs[a * roots + b];
            let overlap = if a == b { 1.0 } else { 0.0 };
            let (mut made, mut rest) = split_at_mut(&mut region, made_len);
            let (mut made_bar, mut rest) = split_at_mut(&mut rest, made_len);
            let (mut sb, mut rest) = split_at_mut(&mut rest, d * d);
            let (mut kb, mut rest) = split_at_mut(&mut rest, d * d);
            let (mut s1b, mut rest) = split_at_mut(&mut rest, d * n1);
            let (mut z, mut work) = split_at_mut(&mut rest, d * d);
            make_pair(gpu, n, class, (pair, overlap), &mut made, &mut work)?;
            let made = part(&made, 0, made_len);
            on.zero(&mut made_bar)?;
            permute(gpu, 1.0, (&a_bar, &at(a, b)), 0.0, (&mut kb, &whole))?;
            permute(gpu, 1.0, (&s_bar, &at(a, b)), 0.0, (&mut sb, &whole))?;
            if n1 > 0 {
                on.zero(&mut s1b)?;
            }
            for c in 0..roots {
                let (hbc, vbc) = (hc[b * roots + c], vv(b, c));
                if hbc != 0.0 {
                    permute(gpu, hbc, (&a_bar, &at(a, c)), 1.0, (&mut sb, &whole))?;
                }
                if vbc != 0.0 {
                    permute(gpu, vbc, (&b_bar, &at(a, c)), 1.0, (&mut sb, &whole))?;
                    if n1 > 0 {
                        let from = Block::of(&[roots, big, n1], &[c, a * d, 0], &[1, d, n1]);
                        let to = Block::whole(&[1, d, n1]);
                        permute(gpu, vbc, (&s1_bar, &from), 1.0, (&mut s1b, &to))?;
                    }
                }
            }
            let mut made_bar = part_mut(&mut made_bar, 0, made_len);
            dyall_back(
                gpu,
                class,
                n,
                part(&kb, 0, d * d),
                (built, &lens),
                &mut made_bar,
            )?;
            let of_pair = &mut bars[a * roots + b];
            metric_back(
                gpu,
                class,
                n,
                pair,
                (part(&sb, 0, d * d), part(&s1b, 0, d * n1)),
                (built, made, &lens),
                &mut made_bar,
                of_pair,
                (&mut z, &mut work),
            )?;
            make_transition_adjoint(gpu, n, pair, built, made, &mut made_bar, of_pair, &mut work)?;
        }
    }

    // C = V C′ Vᵀ, C′ the eigenframe's.
    let mut out = none_all();
    for i in 0..roots {
        for j in 0..roots {
            let mut sum = 0.0;
            for x in 0..roots {
                for y in 0..roots {
                    sum += vv(i, x) * c[x * roots + y] * vv(j, y);
                }
            }
            out[i * roots + j] = ClassEnergy {
                energy: sum,
                dropped: solved.dropped,
                cut: solved.cut,
                kept: solved.kept,
                ..none()
            };
        }
    }
    let report = if report {
        Held {
            u: walk.read(&u, |x| rep.hold("U", x))??,
            lambda: solved.lambda.clone(),
            v: rep_v,
            sigma: rep_sigma,
            y: rep_y,
            delta: rep_delta,
            y_bar: rep_y_bar,
            m: walk.read(&part(&mgg, 0, m * m), |x| rep.hold("M", x))??,
            m_delta: walk.read(&part(&mgg_delta, 0, m * m), |x| rep.hold("M_Δ", x))??,
            core_bar,
            virt_bar,
            ys: R::Buf::default(),
            ys_bar: R::Buf::default(),
            h_frame,
        }
    } else {
        Held::empty()
    };
    Ok((out, report))
}

#[cfg(test)]
mod tests;
