//! Partially contracted NEVPT2 of one state, class by class: the port of
//! the single-state half of `cpp-final:src/nevpt2/energy/pc.cpp`, its
//! README the spec, `docs/nevpt2/nevpt2.tex`'s "The PC energy" the
//! derivation. One class's energy, its cut and its amplitudes are
//! [`class_energy`], over the scratch [`scratch`] sizes; the eight and
//! their total are [`class_energies`], over [`class_energies_scratch`]'s.
//! A state's inputs are SC's [`EnergyInputs`], its classes SC's [`Class`]
//! and its widths SC's [`Batch`]; Sijrs has no active index, so its PC
//! energy is SC's, and [`class_energy`] of it is `sc::class_energy`'s.
//!
//! # The solve
//!
//! Each SC class takes two quadratic forms of a slab row `x_t` (and of
//! its one-body row `h1_t`) over the same matrices, `N_t = x_tᵀ S x_t` and
//! `H_t = x_tᵀ K x_t`; PC keeps the span they contract,
//! `E_t = −c b_tᵀ (K + Δ_t S)⁺ b_t` with `b_t = S x_t + S₁ h1_t`. S, K and
//! S₁ are the same for every tuple, so each class is solved once
//! (`solve_class`): S and K symmetrized, `S = V σ Vᵀ`, the cut,
//! `X = V_kept σ_kept^−½`, `K′ = Xᵀ K X = W λ Wᵀ`, `U = X W`, `T = S U`
//! and `t1 = S₁ᵀ U`. Each slab is then one einsum into that eigenbasis,
//! `y_t = Tᵀ x_t + t1ᵀ h1_t`, read back and finished on the host as
//! `E_t = −c Σ_k y_tk² / (λ_k + Δ_t)`. Every S and K is an
//! [`Intermediate`] SC has, or an RDM, regrouped; none is added, and SC's
//! one-body a17, a19, a23 and a25 are not read: the one-body part enters
//! through S₁ alone.
//!
//! **The cut** drops S's modes at or below `max(1e-13, 100 ε √d, floor)`
//! of its largest eigenvalue, `d` the class's basis size and `floor` the
//! caller's conditioning floor, 0 the round-off cut alone: there is no gap
//! test and no sign test (the C++ README's "The conditioning floor").
//! CASPT2 at an IPEA ε ≠ 0 cuts as OpenMolcas does instead, on S scaled by
//! its diagonal (`Cut::Scaled`; `docs/caspt2.md`, "IPEA").
//!
//! **Poles, not signs.** For an excited state a perturber may lie below
//! it, so `λ + Δ` may be negative, and the term is as well defined there.
//! A class is a `Numerical` error naming it when S has no positive
//! eigenvalue, or a ket meets a pole: an **intruder**, a mode whose
//! amplitude `|y_tk / (λ_k + Δ_t)|` exceeds 1, or a **denominator at
//! round-off**, `|λ + Δ|` at most `100 ε √d` of the class's largest (the
//! C++ README's "Poles, not signs"). Never a panic.
//!
//! | class | basis, `d` | S | K | S₁ | slabs | `y` | Δ | c |
//! |---|---|---|---|---|---|---|---|---|
//! | Sr | `(p, q, r)`, `n_act³` | `dm3[r,p,q,b,a,c]` | a16 | `dm2[r,p,q,a]` | `[r,a,b,c]` | `ipqr,pqrk->ik`, `ia,ak->ik` | `ε_r` | 1 |
//! | Si | `(p, q, r)`, `n_act³` | `dm3_h[r,p,q,b,a,c]` | a22 | `dm2_h[r,p,q,a]` | `[t,u,i,v]` | `qpir,pqrk->ik`, `ai,ak->ik` | `−ε_i` | 1 |
//! | Sijr | `p`, `n_act` | hdm1 | a3 | | `[r,p,j,i]` | `rpji,pk->rjik` | `ε_r − ε_j − ε_i` | 2 direct − exchange, `(r, i, j)` its partner |
//! | Srsi | `p`, `n_act` | dm1 | k27 | | `[r,s,i,p]`, `[s,r,i,p]` | `rsip,pk->rsik`, the exchange rows `srip,pk->rsik` | `ε_r + ε_s − ε_i` | 2 direct − exchange |
//! | Srs | `(p, q)`, `n_act²` | `rm2[p,q,b,a]` | a7 | | `[r,s,q,p]` | `rsqp,pqk->rsk` | `ε_r + ε_s` | ½ |
//! | Sij | `(p, q)`, `n_act²` | hdm2 | a9 | | `[q,p,i,j]` | `qpij,pqk->ijk` | `−ε_i − ε_j` | ½ |
//! | Sir | `(p, q) ⊕ (p, q)`, `2 n_act²` | the blocks below | the blocks below | `[2 dm1[q,p]; −dm1[q,p]]` | `[r,t,i,u]`, `[r,u,t,i]` | `rpiq,pqk->rik` over T's first block, `rpqi,pqk->rik` its second, `ri,k->rik` | `ε_r − ε_i` | 1 |
//!
//! Sir's basis is its two spin couplings, `(x, p, q)` with `x` the block:
//! `S₁₁ = 2 dm2[q,p,a,b]`, `S₁₂ = S₂₁ = −dm2[q,p,a,b]`,
//! `S₂₂ = 2 δ_pa dm1[q,b] − dm2[q,b,a,p] + δ_ab dm1[q,p]`; `K₁₁ = 2 a12`,
//! `K₁₂ = K₂₁ = −a12`, `K₂₂ = a13`; each block placed by a permute. The
//! C++ wrote them as `"xy,qpab->xpqyab"` over a 2 × 2 coefficient matrix;
//! the elements are the same.
//!
//! Each `y` string is the C++'s, T laid row-major `d × m` so its letters
//! read as the C++'s `t_operand`. Every tuple of a class is walked in
//! order (Sijr and Srsi over every ordered pair, as SC's "2 direct −
//! exchange"), so a class's amplitudes `g_tk = y_tk / (λ_k + Δ_t)` are
//! its tuples in its slab's row-major order, `m` a tuple.
//!
//! **The walk** builds the class's intermediates ([`make`]), the matrices
//! and their solve, then walks its batch axis a [`Batch`] at a time as
//! SC's: each step builds its slabs, contracts them (and its rows of
//! `h1e_v`, Si's columns laid dense first) against T and t1 into `y` and
//! reads `y` back. The finish is elementwise in the tuples, so a batch
//! only reassociates the class's sum. The batch is the caller's width, 0
//! the whole extent, or the widest the scratch and the host end hold
//! (`fb_core_gpu::budget::widest_in`), as SC's.
//!
//! # A transition entry
//!
//! QD-NEVPT2's coupling `C_IJ = ⟨I|V|Ψ_J⁽¹⁾⟩` of a class reads ket J's
//! own solve, U_J and its amplitudes `g_J`, and the pair (J, I)'s
//! transition RDMs (bra J, ket I): `b_{I←J,t} = S^(J,I) x_t + S₁^(J,I) h1_t`,
//! S and S₁ the class's over those RDMs, **unsymmetrized**, hdm1's `2 δ`
//! and hdm2's two `δ δ` rows dropped (their factor ⟨I|J⟩ = 0), and no K.
//! So `y_{I←J,t} = T_{I←J}ᵀ x_t + t1_{I←J}ᵀ h1_t` with `T = Sᵀ U_J` and
//! `t1 = S₁ᵀ U_J`, the walk's einsums unchanged, and
//!
//! ```text
//! C_IJ = −c Σ_tk y_{I←J,tk} g_{J,tk}
//! ```
//!
//! Sijr's and Srsi's `2 direct − exchange` the bilinear
//! `−Σ_tk y_{I←J,tk} (2 g_{J,tk} − g_{J,t′k})`, t′ the tuple's exchange
//! partner, so the walk reads no exchange slab. Nothing is averaged, so C
//! is not symmetric. Sijrs's is ⟨I|J⟩ = 0 times its energy. The coupling's
//! cut is the ket's, and its poles were the ket's walk's to refuse. The
//! QD walk over pairs of states is [`super::qd`]'s.
//!
//! **Inside the ket's walk** the same sum needs no held `g_J`
//! (`class_energies_coupled`): the ket's own walk contracts each
//! batch's slabs against a bra's T_{I←J} beside its own T, and the finish
//! sums `C_IJ` from the batch's own rows, `g_tk = y_tk / (λ_k + Δ_t)`, the
//! exchange partner's from its own row (Sijr's) or the exchange rows
//! (Srsi's) over the same Δ. The bras take turns, one T and t1 at a time,
//! so the ket's class walks once a bra; the state's energy and poles are
//! the first walk's. A caller that reads every amplitude as it is formed,
//! D^PT2's (`super::nac`), takes them from `class_energy_each`.
//!
//! # The uniform solve
//!
//! The uniform PC-QD-NEVPT2 (`tools/emit/qd_nevpt2_uniform.py`, its
//! RDM-level solve and the union brute force over every determinant it is
//! checked against) takes one perturber space for all n roots, the union of
//! their contracted functions, so H_eff's eigenvalues do not move under a
//! rotation of the roots. Per class with an active index every ordered
//! pair (M, M′)'s S, S₁ and Dyall block K^(M,M′) = ⟨M|μ† [H_act, ν]|M′⟩
//! are built by [`make_transition`] at ⟨M|M′⟩ = δ and stacked over the
//! compound index (M μ) into the `n d × n d` metric and
//! `A = K + S (h ⊗ 1_d)`, h the model-space Hamiltonian less its mean
//! diagonal (a shift that moves ω and every E_N alike). The one pencil is
//! the solve's above at `n d`: both symmetrized, S cut at
//! `max(1e-13, 100 ε √(n d), floor)`, `A U = S U ω`. Each root N's
//! right-hand side stacks the pairs' transition metrics over the span,
//! `T_N = Σ_M′ S^(M′,N)ᵀ U_M′` and `t1_N` alike, so one walk of a class's
//! slabs contracts every root's `y`, and
//!
//! ```text
//! C_MN = −c Σ_t Σ_λ y_{M,tλ} y_{N,tλ} / (ω_λ + Δ_t − E_N)
//! ```
//!
//! Sijr's and Srsi's `2 direct − exchange` as a transition entry's. With
//! h not diagonal, the frame-covariant form: `h = V e Vᵀ`, every T mixed
//! by V (`T′_N = Σ_M V_MN T_M`), C′ over the energies e, and `C = V C′
//! Vᵀ`. Sijrs has no active index: its C is its SC energy times 1_n. The
//! block restriction, one solve a ket over its own span `{N}`, is the
//! conventional theory above. A ket's poles are refused as a state's own
//! walk refuses them, over its own `y` and denominators at the span's
//! `n d`, but for a mode whose `y_{N,tλ}` (and its exchange partner's) is
//! at most `100 ε √(n d)` of the tuple's largest `|y_N|`: a mode built on
//! another root has `y_N` zero while `ω_λ + Δ_t − E_N` may cross zero, so
//! it is skipped, in the poles and in C. The walk is the private `uniform_class`'s, its scratch
//! [`uniform_scratch`]'s; QD's call is
//! [`super::qd::pc_effective_hamiltonian_uniform`].
//!
//! A class's scratch holds every root's T (`d × n d` at most, one (n d)²
//! in all) and t1, and the stacked S, A and B (three (n d)²) and S₁,
//! through the solve and the walk; past them the largest of a pair's
//! build, the pencil's and the walk's. The pencil reads S and A in place,
//! at the stack's leading dimension, and its matrices are three (n d)² by
//! their lifetimes: S's eigenvectors, then A X once X is formed, then U
//! once A′ is; A symmetrized, then A′ and its eigenvectors W; and X, read
//! to the end. The rest is three vectors and syevd's work at n d.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::dense::jacobi;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{chunk_ranges, max_abs};
use fb_core::{eq, le};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, RIGHT, part,
    part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};
use fb_recipes::{Parity, congruence, symmetrize, transpose};

use super::integrals::{BlockSource, Counts, ExtBlock, slab};
use super::intermediates::{Intermediate, einsum, einsum_scratch, make, make_transition};
use super::sc::{self, Batch, Class, EnergyInputs, without_overlap};

/// The cut's floor, relative to S's largest eigenvalue: the C++'s
/// `kPcTau`.
const TAU: f64 = 1e-13;
/// The cut's multiple of the eigenvalues' round-off `ε √d`, and the
/// denominators' at a pole: the C++'s `kPcNoise`.
const NOISE: f64 = 100.0;

/// The cut (the module's "The cut") of a basis of `d` at `floor`,
/// relative to S's largest eigenvalue: `max(1e-13, 100 ε √d, floor)`.
pub(crate) fn relative_cut(d: usize, floor: f64) -> f64 {
    TAU.max(NOISE * f64::EPSILON * (d as f64).sqrt()).max(floor)
}

/// OpenMolcas's `ThrsHN`: a function whose S_PP is at or below it is
/// dropped before the scaled cut.
const THRSHN: f64 = 1e-10;
/// OpenMolcas's `ThrsHS`: the scaled metric's eigenvalues at or below it
/// are cut.
const THRSHS: f64 = 1e-8;

/// How a solve cuts S (the module's "The cut").
#[derive(Clone, Copy, Debug)]
pub(crate) enum Cut<'a> {
    /// PC's, at the caller's floor.
    Relative(f64),
    /// PC's at the floor over the functions the slice marks 1 alone:
    /// those it marks 0, which S couples to none of them, have rows of
    /// exactly 0 in U.
    Projected(f64, &'a [f64]),
    /// OpenMolcas's (`sbdiag_ser.F90`, CASPT2's at IPEA ≠ 0): S scaled
    /// to `D^−½ S D^−½`, `D_p = m_p S_pp` with `m` the slice (each
    /// function's multiplicity in an over-complete basis, so the scaled
    /// spectrum is that of the distinct functions), a function with
    /// `D_p ≤ 1e-10` scaled by 0, the scaled eigenvalues at or below
    /// 1e-8 cut; at a multiplicity of 0 a function is projected out.
    Scaled(&'a [f64]),
}

/// One class's PC answer for one state.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergy {
    /// The class's correlation energy, hartree.
    pub energy: f64,
    /// S's modes the cut drops: `d − m`.
    pub dropped: usize,
    /// The largest dropped eigenvalue of S over its largest, 0 with none
    /// dropped.
    pub cut: f64,
    /// The smallest kept eigenvalue of S over its largest.
    pub kept: f64,
    /// U, the eigenbasis of K over S's kept range, `d × m`
    /// column-major: `K U = S U diag(λ)`, `Uᵀ S U = 1`. Empty for Sijrs,
    /// from a walk backwards (`pc_adjoint`), whose U stays on the
    /// device (a reported walk's is its [`Held`](super::pc_adjoint::Held)'s),
    /// and from a walk that read U into a caller's span (the `_into` forms
    /// of [`super::qd`] and [`super::nac`]).
    pub u: Vec<f64>,
    /// The amplitudes `g_tk = y_tk / (λ_k + Δ_t)`, `m` a tuple, the
    /// tuples in the module's order. Empty for Sijrs.
    pub g: Vec<f64>,
}

impl ClassEnergy {
    /// A class with no perturber.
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
}

/// The eight classes of one state and their total.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergies {
    /// Each class's, in [`Class::ALL`]'s order.
    pub classes: [ClassEnergy; 8],
    /// `Σ` of the classes' energies: the PC-NEVPT2 correlation energy,
    /// hartree.
    pub total: f64,
}

/// A class's walk: its step and its scratch.
struct Plan {
    /// The batch's width, at most the extent.
    step: usize,
    /// Doubles on gpu0 and pinned.
    device: usize,
    pinned: usize,
}

/// The class's basis size `d` and the extent of its batch axis; Sijrs,
/// SC's, has none.
pub(crate) fn sizes(class: Class, counts: &Counts) -> (usize, usize) {
    let n = counts.act;
    let d = match class {
        Class::Sr | Class::Si => n.pow(3),
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sir => 2 * n * n,
        Class::Sijrs => 0,
    };
    let first = walked(class)[0].0;
    (d, first.shape(counts)[first.batch_axis()])
}

/// The columns of a class's S₁, `d × n1` row-major: 0 with none.
pub(crate) fn n1(class: Class, n: usize) -> usize {
    match class {
        Class::Sr | Class::Si => n,
        Class::Sir => 1,
        _ => 0,
    }
}

/// The intermediates a class's S, K and S₁ are, or are built from, in
/// order.
pub(super) fn matrices(class: Class) -> &'static [Intermediate] {
    use Intermediate as I;
    match class {
        Class::Sr => &[I::A16],
        Class::Si => &[I::A22, I::Dm3H, I::Dm2H],
        Class::Sijr => &[I::Hdm1, I::A3],
        Class::Srsi => &[I::K27],
        Class::Srs => &[I::Rm2, I::Rm3, I::A7],
        Class::Sij => &[I::Dm2b, I::Hdm2, I::Hdm3, I::A9],
        Class::Sir => &[I::A12, I::A13],
        Class::Sijrs => &[],
    }
}

/// The intermediates a transition entry's S and S₁ are built from, in
/// order: [`matrices`]' less K's.
pub(super) fn transition_matrices(class: Class) -> &'static [Intermediate] {
    use Intermediate as I;
    match class {
        Class::Si => &[I::Dm3H, I::Dm2H],
        Class::Sijr => &[I::Hdm1],
        Class::Srs => &[I::Rm2],
        Class::Sij => &[I::Dm2b, I::Hdm2],
        Class::Sr | Class::Srsi | Class::Sir | Class::Sijrs => &[],
    }
}

/// `x` as the BLAS's 32-bit dispatch takes it.
///
/// # Errors
/// `InvalidConfig` naming the class past it.
pub(super) fn dispatch(class: Class, x: usize) -> Result<i32> {
    // Not `blas_extent`, whose refusal is `Unsupported`.
    i32::try_from(x).map_err(|_| {
        Error::config(format!(
            "nevpt2 PC {class:?}: a basis of {x} is past the BLAS's 32-bit dispatch"
        ))
    })
}

/// One slab of a class's walk: its block, the C++'s string contracting it
/// with T into `y`, the share of `y` it writes (Srsi's exchange rows the
/// second) and the block of T it reads (Sir's second spin coupling the
/// second).
pub(crate) type Walked = (ExtBlock, &'static str, usize, usize);

/// The slabs a class walks.
pub(crate) fn walked(class: Class) -> &'static [Walked] {
    match class {
        Class::Sr => &[(ExtBlock::Sr, "ipqr,pqrk->ik", 0, 0)],
        Class::Si => &[(ExtBlock::Si, "qpir,pqrk->ik", 0, 0)],
        Class::Sijr => &[(ExtBlock::Sijr, "rpji,pk->rjik", 0, 0)],
        Class::Srsi => &[
            (ExtBlock::Srsi, "rsip,pk->rsik", 0, 0),
            (ExtBlock::SrsiT, "srip,pk->rsik", 1, 0),
        ],
        Class::Srs => &[(ExtBlock::Srs, "rsqp,pqk->rsk", 0, 0)],
        Class::Sij => &[(ExtBlock::Sij, "qpij,pqk->ijk", 0, 0)],
        Class::Sir => &[
            (ExtBlock::Sir1, "rpiq,pqk->rik", 0, 0),
            (ExtBlock::Sir2, "rpqi,pqk->rik", 0, 1),
        ],
        Class::Sijrs => &[(ExtBlock::Sijrs, "", 0, 0)],
    }
}

/// The shares of `y` a class's walk writes.
pub(crate) fn shares(class: Class) -> usize {
    if class == Class::Srsi { 2 } else { 1 }
}

/// The C++'s string contracting a batch's `h1e_v` with t1 into `y`.
pub(crate) fn one_body(class: Class) -> Option<&'static str> {
    match class {
        Class::Sr => Some("ia,ak->ik"),
        Class::Si => Some("ai,ak->ik"),
        Class::Sir => Some("ri,k->rik"),
        _ => None,
    }
}

/// A batch's `h1e_v`'s extents at a batch of `nb`, and the doubles of
/// Si's dense copy of its columns.
pub(super) fn h1e_v_dims(class: Class, c: &Counts, nb: usize) -> ([usize; 2], usize) {
    match class {
        Class::Sr => ([nb, c.act], 0),
        Class::Si => ([c.act, nb], c.act * nb),
        _ => ([nb, c.core], 0),
    }
}

/// A slab's extents over a batch of `nb`.
pub(crate) fn slab_dims(block: ExtBlock, counts: &Counts, nb: usize) -> [usize; 4] {
    let mut shape = block.shape(counts);
    shape[block.batch_axis()] = nb;
    shape
}

/// `y`'s extents at a batch of `nb` and `m` kept modes: the tuples', then
/// `m`.
pub(crate) fn y_dims(class: Class, c: &Counts, nb: usize, m: usize) -> Vec<usize> {
    match class {
        Class::Sijr => [nb, c.core, c.core, m].to_vec(),
        Class::Srsi => [nb, c.virt, c.core, m].to_vec(),
        Class::Srs => [nb, c.virt, m].to_vec(),
        Class::Sij => [nb, c.core, m].to_vec(),
        Class::Sir => [nb, c.core, m].to_vec(),
        _ => [nb, m].to_vec(),
    }
}

/// The tuples of a batch of `nb`.
pub(crate) fn tuples(class: Class, c: &Counts, nb: usize) -> usize {
    y_dims(class, c, nb, 1).iter().product()
}

/// The extents of one block of T, row-major: its active indices, then
/// `m`.
pub(crate) fn t_dims(class: Class, n: usize, m: usize) -> Vec<usize> {
    match class {
        Class::Sijr | Class::Srsi => [n, m].to_vec(),
        Class::Sr | Class::Si => [n, n, n, m].to_vec(),
        _ => [n, n, m].to_vec(),
    }
}

/// t1's extents, row-major `n1 × m`: Sir's a vector.
pub(crate) fn t1_dims(class: Class, n: usize, m: usize) -> Vec<usize> {
    if class == Class::Sir {
        [m].to_vec()
    } else {
        [n1(class, n), m].to_vec()
    }
}

/// Srs's metric, `S[pq, ab] = rm2[p, q, b, a]`.
const SRS_METRIC: &str = "pqba->pqab";
/// Sr's and Si's metric over their three-index RDM, and S₁ over their
/// two-index one.
pub(super) const S3_METRIC: &str = "rpqbac->pqrabc";
pub(super) const S3_ONE_BODY: &str = "rpqa->pqra";
/// Sir's `S₂₂`'s three rows, each its scale, over (δ, dm1), dm2 and
/// (δ, dm1).
pub(super) const SIR_S22: [(&str, f64); 3] = [
    ("pa,qb->pqab", 2.0),
    ("qbap->pqab", -1.0),
    ("ab,qp->pqab", 1.0),
];

/// The doubles of scratch the regrouping of a class's S, K and S₁ takes
/// beside the solve's matrices.
pub(crate) fn regroup_scratch(class: Class, n: usize) -> Result<usize> {
    let all = [n; 6];
    Ok(match class {
        Class::Srs => einsum_scratch(SRS_METRIC, &[&all[..4]], &all[..4])?,
        Class::Sr | Class::Si => einsum_scratch(S3_METRIC, &[&all], &all)?.max(einsum_scratch(
            S3_ONE_BODY,
            &[&all[..4]],
            &all[..4],
        )?),
        Class::Sir => SIR_S22.iter().try_fold(0, |most, &(spec, _)| {
            let ops: &[&[usize]] = if spec.contains(',') {
                &[&all[..2], &all[..2]]
            } else {
                &[&all[..4]]
            };
            Ok::<_, Error>(most.max(einsum_scratch(spec, ops, &all[..4])?))
        })?,
        _ => 0,
    })
}

/// The `(device, pinned)` doubles of scratch [`class_energy`] takes for
/// `class` over `counts` at `batch` ([`Batch::Budget`]'s least, a batch
/// of one), `lwork` syevd's work at every order up to the class's basis
/// size (`n_act³` for Sr and Si, `n_act` for Sijr and Srsi, `n_act²` for
/// Srs and Sij, `2 n_act²` for Sir): `fb_core_gpu::device::syevd_lwork(1..=d, …)`.
/// On gpu0: the class's intermediates, T and t1, then the largest of their
/// builds' scratch, the solve's (S, K, V, X, K X, W and U, `d²` each, three
/// `d` vectors, S₁, and the larger of the work and the regrouping's) and
/// the walk's (its slabs, its `y` and their contraction); pinned, U or the
/// largest `y`. Beside them [`class_energy`] takes one `i32` on gpu0 and
/// one pinned, the eigensolves' flag. Sijrs's is `sc::scratch`'s.
///
/// ```
/// use fb_mrpt::nevpt2::integrals::Counts;
/// use fb_mrpt::nevpt2::pc::scratch;
/// use fb_mrpt::nevpt2::sc::{self, Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = scratch(Class::Sr, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = scratch(Class::Sr, &counts, Batch::Width(1), 64).unwrap();
/// assert!(one <= whole);
/// assert_eq!(scratch(Class::Sr, &counts, Batch::Budget, 64).unwrap().0, one);
/// // Sijrs is SC's.
/// assert_eq!(
///     scratch(Class::Sijrs, &counts, Batch::Width(0), 64).unwrap(),
///     sc::scratch(Class::Sijrs, &counts, Batch::Width(0)).unwrap()
/// );
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    if class == Class::Sijrs {
        return sc::scratch(class, counts, batch);
    }
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width, lwork, 0).map(|p| (p.device, p.pinned))
}

/// The `(device, pinned)` doubles of scratch [`class_energies`] takes
/// over `counts` at `batch`: the most of the eight classes' [`scratch`],
/// since each class takes the one scratch in turn, each with one bra's T,
/// t1 and `y` beside it, which a QD diagonal walk takes for the coupling
/// it sums inside the ket's walk
/// ([`super::qd::pc_effective_hamiltonian`]); `lwork` syevd's work at
/// every order up to the largest basis, `max(n_act³, 2 n_act²)`.
///
/// ```
/// use fb_mrpt::nevpt2::integrals::Counts;
/// use fb_mrpt::nevpt2::pc::{class_energies_scratch, scratch};
/// use fb_mrpt::nevpt2::sc::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_scratch(&counts, Batch::Width(0), 64).unwrap();
/// let sir = scratch(Class::Sir, &counts, Batch::Width(0), 64).unwrap();
/// assert!(sir.0 <= all.0 && sir.1 <= all.1);
/// ```
///
/// # Errors
/// [`scratch`]'s.
pub fn class_energies_scratch(
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = if class == Class::Sijrs {
            sc::scratch(class, counts, batch)?
        } else {
            let width = match batch {
                Batch::Width(w) => w,
                Batch::Budget => 1,
            };
            let p = plan(class, counts, width, lwork, 1)?;
            (p.device, p.pinned)
        };
        Ok((d.max(cd), p.max(cp)))
    })
}

/// A class's walk at a batch of `width`, 0 the whole extent, with `bras`
/// (0 or 1) bras' T, t1 and `y` beside its own: a ket's walk takes its
/// bras one at a time.
fn plan(class: Class, counts: &Counts, width: usize, lwork: usize, bras: usize) -> Result<Plan> {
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
    let build = matrices(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let work = lwork.max(regroup_scratch(class, n)?);
    let solve = 7 * d * d + 3 * d + d * n1 + work;
    let y = (shares(class) + bras) * tuples(class, counts, step) * d;
    let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
    let y_out = y_dims(class, counts, step, d);
    let (mut slabs_len, mut contract) = (copy, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract.max(block.scratch(counts, step));
        let ops: [&[usize]; 2] = [&dims, &t_dims(class, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    if let Some(spec) = one_body(class) {
        let ops: [&[usize]; 2] = [&h1e_dims, &t1_dims(class, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    let walk = slabs_len + y + contract;
    Ok(Plan {
        step,
        device: made + (1 + bras) * (d * d + d * n1) + build.max(solve).max(walk),
        pinned: (d * d).max(y),
    })
}

/// The widest batch whose [`plan`] fits `room`, `(device, pinned)`
/// doubles (SC's "The batch").
fn fit(
    class: Class,
    counts: &Counts,
    (lwork, bras): (usize, usize),
    room: (usize, usize),
) -> Result<usize> {
    let extent = sizes(class, counts).1;
    let fits = widest_in(1, extent.max(1), |w| {
        plan(class, counts, w, lwork, bras).is_ok_and(|p| p.device <= room.0 && p.pinned <= room.1)
    });
    fits.ok_or_else(|| {
        let least = plan(class, counts, 1, lwork, bras).map_or((0, 0), |p| (p.device, p.pinned));
        Error::config(format!(
            "nevpt2 PC {class:?}: a batch of one row takes {} doubles of scratch and {} of its \
             host end, and the budget holds {} and {}",
            least.0, least.1, room.0, room.1
        ))
    })
}

/// `class`'s PC energy, cut and amplitudes for the state `inputs` over the
/// MO blocks `blocks` on gpu0, its slabs `batch` of its batch axis at a
/// time, each read back through the host end `host` (the module's "The
/// walk"), S cut at `max(1e-13, 100 ε √d, floor)` of its largest
/// eigenvalue (the module's "The cut"; 0 the round-off cut alone).
/// `scratch` and `host` hold [`scratch`]'s doubles at syevd's work over
/// the class's orders, which this queries on `gpu`; `info` and `host_info`
/// one `i32` each, the eigensolves' flag. It synchronizes twice for the
/// solve and once a slab. Sijrs is `sc::class_energy`'s, its energy alone.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`scratch`]'s, or a
/// contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; `Numerical` naming the class for a failed eigensolve, a
/// metric with no positive eigenvalue, an intruder or a denominator at
/// round-off (the module's "Poles, not signs"); an intermediate's, a
/// slab's, a contraction's, a copy's or a gemm's failure.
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
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[allow(
    clippy::too_many_arguments,
    reason = "the blocks, the state, the floor and the four tenants"
)]
#[track_caller]
pub fn class_energy<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    own_class(
        gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
    )
    .map(|(energy, _)| energy)
}

/// [`class_energy`]'s body, and beside it the smallest denominator its
/// walk forms, `min |λ_k + Δ_t|` over every tuple and kept mode (the
/// poles' nearest), Sijrs's SC's ([`sc::sijrs_nearest`]); infinite with
/// no tuple, NaN where one is NaN.
#[allow(clippy::too_many_arguments, reason = "class_energy's")]
#[track_caller]
fn own_class<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    if class == Class::Sijrs {
        let of_sc = sc::class_energy(gpu, class, counts, blocks, inputs, batch, host, scratch)?;
        let nearest = match sc::walked(class, counts) {
            true => sc::sijrs_nearest(inputs.e_core, inputs.e_virt),
            false => f64::INFINITY,
        };
        let energy = ClassEnergy {
            energy: of_sc.energy,
            ..ClassEnergy::none()
        };
        return Ok((energy, nearest));
    }
    let extent = sizes(class, counts).1;
    if tuples(class, counts, extent) == 0 {
        return Ok((ClassEnergy::none(), f64::INFINITY));
    }
    let step = step(gpu, class, counts, batch, host, scratch, 0)?;
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let (energy, nearest, _) = walk.class(
        class,
        blocks,
        step,
        floor,
        (None, None),
        (&[], Amplitudes::Held),
        scratch,
        info,
    )?;
    Ok((energy, nearest))
}

/// The step of `class`'s walk at `batch` with `bras` (0 or 1) bras beside
/// it over `scratch` and `host`, [`plan`]'s at syevd's work over the
/// class's orders.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`scratch`]'s, or a
/// contraction past the BLAS's 32-bit dispatch.
fn step<H: HostSliceMut<f64>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    batch: Batch,
    host: &Option<H>,
    scratch: &impl DeviceSliceMut<f64>,
    bras: usize,
) -> Result<usize> {
    let d = sizes(class, counts).0;
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (lwork, bras), (scratch.len(), host_len))?,
    };
    let plan = plan(class, counts, width, lwork, bras)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?}: its scratch is {} doubles and its host end {}, under the {} and \
             {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    Ok(plan.step)
}

/// The coupling of `class`, `C_IJ`, of the transition entry `inputs`, the
/// pair (J, I)'s (bra J, ket I: `⟨J|E_pq|I⟩`), against the ket `ket`,
/// state J's own [`class_energy`] (the module's "A transition entry"):
/// its `energy` the coupling, its cut the ket's, its `u` and `g` empty.
/// Its scratch, host ends and `info` are [`class_energy`]'s; it reads no
/// eigensolve's flag and refuses no pole, the ket's walk having checked
/// them. Sijrs's is zero: ⟨I|J⟩ = 0.
///
/// # Errors
/// `InvalidConfig` naming the class, before anything is enqueued, when
/// the ket's U or amplitudes are not the class's basis by its perturbers
/// over some kept modes; [`class_energy`]'s otherwise but its
/// `Numerical`.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy's, the ket for the floor"
)]
#[track_caller]
pub(super) fn coupling<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    ket: &ClassEnergy,
    batch: Batch,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (d, extent) = sizes(class, counts);
    let perturbers = tuples(class, counts, extent);
    if class == Class::Sijrs || perturbers == 0 {
        return Ok(ClassEnergy {
            energy: 0.0,
            u: Vec::new(),
            g: Vec::new(),
            ..*ket
        });
    }
    let m = ket.u.len() / d.max(1);
    if m == 0 || m > d || ket.u.len() != d * m || ket.g.len() != perturbers * m {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?}: the ket's U holds {} doubles and its amplitudes {}, not a \
             basis of {d} by some kept modes and {perturbers} perturbers by them",
            ket.u.len(),
            ket.g.len()
        )));
    }
    let step = step(gpu, class, counts, batch, host, scratch, 0)?;
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let none = (&[][..], Amplitudes::Dropped);
    walk.class(
        class,
        blocks,
        step,
        0.0,
        (Some(ket), None),
        none,
        scratch,
        info,
    )
    .map(|(energy, ..)| energy)
}

/// The eight classes of the state `inputs`, in [`Class::ALL`]'s order,
/// and their total: [`class_energy`] of each in turn at `floor` over the
/// one `scratch` and `host`, which hold [`class_energies_scratch`]'s
/// doubles. A refused class is the call's error: a total without it is
/// not PC-NEVPT2.
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(clippy::too_many_arguments, reason = "class_energy's but the class")]
#[track_caller]
pub fn class_energies<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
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
            class_energy(
                gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
            )
        })
        .collect::<Result<_>>()?;
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}

/// [`class_energies`] of state J, `inputs`, and the couplings of the
/// bras `bras` against it (the module's "A transition entry"), each bra
/// the transition entry of a pair (J, I), bra J and ket I, whose coupling
/// `C_IJ` reads J's solve: each class walks J's slabs once a bra (once
/// with none), the bra's `y` contracted from the same slabs and its
/// coupling summed from the batch's amplitudes while they are on the
/// host, so no amplitude is held past its batch. With no bra each
/// class's amplitudes are held in its [`ClassEnergy::g`], the kets a later
/// [`coupling`] reads; with any, every `g` is empty. With `span`, each
/// class's U is read into its head, the class's and its bras' while the
/// class walks, and every [`ClassEnergy::u`] is empty. Beside them the
/// smallest denominator J's walks form, `min |λ_k + Δ_t|` over every
/// class's tuples and kept modes, Sijrs's SC's ([`sc::sijrs_nearest`]);
/// infinite with none, NaN where one is NaN. Each bra's element is its
/// eight classes, each `energy` the coupling, its cut the ket's and its U
/// and amplitudes empty, Sijrs's zero (⟨I|J⟩ = 0). QD's diagonal walk
/// ([`super::qd::pc_effective_hamiltonian_with_denominator`]).
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy's but the class, and the bras"
)]
#[track_caller]
pub(super) fn class_energies_coupled<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    bras: &[&EnergyInputs<'_>],
    batch: Batch,
    floor: f64,
    mut span: Option<&mut [f64]>,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergies, f64, Vec<ClassEnergies>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let mut nearest = f64::INFINITY;
    let mut classes = Vec::new();
    let mut coupled: Vec<Vec<ClassEnergy>> = bras.iter().map(|_| Vec::new()).collect();
    for &class in &Class::ALL {
        let extent = sizes(class, counts).1;
        let (energy, at, couplings) = if class == Class::Sijrs || tuples(class, counts, extent) == 0
        {
            let (energy, at) = own_class(
                gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
            )?;
            (energy, at, bras.iter().map(|_| 0.0).collect())
        } else {
            let slots = usize::from(!bras.is_empty());
            let step = step(gpu, class, counts, batch, host, scratch, slots)?;
            let mut walk = Walk {
                gpu,
                counts,
                inputs,
                host: &mut *host,
                host_info: &mut *host_info,
            };
            let kept = if bras.is_empty() {
                Amplitudes::Held
            } else {
                Amplitudes::Dropped
            };
            walk.class(
                class,
                blocks,
                step,
                floor,
                (None, span.as_deref_mut()),
                (bras, kept),
                scratch,
                info,
            )?
        };
        nearest = sc::nearer(nearest, at);
        for (to, c) in coupled.iter_mut().zip(couplings) {
            to.push(ClassEnergy {
                energy: c,
                dropped: energy.dropped,
                cut: energy.cut,
                kept: energy.kept,
                u: Vec::new(),
                g: Vec::new(),
            });
        }
        classes.push(energy);
    }
    let eight = |classes: Vec<ClassEnergy>| -> Result<ClassEnergies> {
        let total = classes.iter().map(|c| c.energy).sum();
        let classes = <[ClassEnergy; 8]>::try_from(classes)
            .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
        Ok(ClassEnergies { classes, total })
    };
    let bras = coupled.into_iter().map(eight).collect::<Result<_>>()?;
    Ok((eight(classes)?, nearest, bras))
}

/// `class`'s PC energy for the state `inputs`, as [`class_energy`] gives
/// it but with its amplitudes handed to `each` as its walk forms them,
/// `each(U, t, k, g_tk)`, U the class's `d × m` column-major and `t` the
/// tuple in the module's order, and none held: its `g` empty. With
/// `span`, U is read into its head, not the heap, and its `u` is empty.
/// Sijrs and a class with no tuple form none. Its scratch and host ends
/// are [`scratch`]'s, as [`class_energy`]'s.
///
/// # Errors
/// [`class_energy`]'s.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "class_energy's, and the hand-over, U and one amplitude"
)]
#[track_caller]
pub(super) fn class_energy_each<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    span: Option<&mut [f64]>,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    each: &mut dyn FnMut(&[f64], usize, usize, f64),
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let extent = sizes(class, counts).1;
    if class == Class::Sijrs || tuples(class, counts, extent) == 0 {
        return class_energy(
            gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
        );
    }
    let step = step(gpu, class, counts, batch, host, scratch, 0)?;
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let to = (&[][..], Amplitudes::Each(each));
    walk.class(class, blocks, step, floor, (None, span), to, scratch, info)
        .map(|(energy, ..)| energy)
}

/// What a state's own walk does with its amplitudes `g_tk` as its finish
/// forms them.
pub(super) enum Amplitudes<'e> {
    /// Held whole, the class's [`ClassEnergy::g`].
    Held,
    /// Dropped with their batch.
    Dropped,
    /// Handed over, `(U, t, k, g_tk)`, and dropped.
    #[allow(clippy::type_complexity, reason = "U and one amplitude")]
    Each(&'e mut dyn FnMut(&[f64], usize, usize, f64)),
}

/// Where [`Walk::solve_class`] leaves U in its region, `d × m`
/// column-major: past its six `d²` matrices.
pub(super) const fn u_at(d: usize) -> usize {
    6 * d * d
}

/// A class's solve, on the host: λ, the cut, and U (empty where the solve
/// left it on the device alone).
pub(crate) struct Solved {
    /// K′'s eigenvalues, ascending, `m` of them.
    pub(crate) lambda: Vec<f64>,
    pub(crate) dropped: usize,
    pub(crate) cut: f64,
    pub(crate) kept: f64,
    /// U, `d × m` column-major.
    pub(crate) u: Vec<f64>,
}

/// `built`'s intermediates of `inputs` into the head of `made`, each
/// after those it reads, a transition entry's (`transition`) without the
/// terms that read no RDM; `region` their scratch.
#[track_caller]
fn make_all(
    gpu: &GpuResources,
    n: usize,
    built: &[Intermediate],
    inputs: &EnergyInputs<'_>,
    transition: bool,
    made: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut at = 0;
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(made, at);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
            .iter()
            .scan(0, |offset, &b| {
                *offset += b.len(n);
                Some((b, part(&done, *offset - b.len(n), b.len(n))))
            })
            .collect();
        let mut out = part_mut(&mut tail, 0, which.len(n));
        make(gpu, which, n, inputs, &earlier, &mut out, region)?;
        if transition {
            without_overlap(gpu, which, n, inputs.delta, &mut out, region)?;
        }
        at += which.len(n);
    }
    Ok(())
}

/// `which` of `built`'s intermediates, laid in order at the head of
/// `made` ([`make_all`]'s).
pub(super) fn intermediate<'m>(
    built: &[Intermediate],
    n: usize,
    made: &'m impl DeviceSlice<f64>,
    which: Intermediate,
) -> Part<'m, f64> {
    let at: usize = built
        .iter()
        .take_while(|b| **b != which)
        .map(|b| b.len(n))
        .sum();
    part(made, at, which.len(n))
}

/// The ket a walk contracts against: a state's own solve, or of a
/// transition entry the ket state's [`ClassEnergy`] and its kept modes.
enum Ket<'k> {
    Own(Solved),
    Of(&'k ClassEnergy, usize),
}

/// A class's denominators `λ_k + Δ_t` over its walk, the C++'s
/// `PcDenominators`: the one nearest zero and the largest amplitude, each
/// `(λ + Δ, g)`, the largest `|λ + Δ|`, and in the uniform walk the
/// round-off level `100 ε √(n d)` of a numerator, relative to its tuple's
/// largest, at or below which a mode is skipped.
pub(crate) struct Poles {
    nearest: (f64, f64),
    strongest: (f64, f64),
    largest: f64,
    dead: Option<f64>,
}

impl Poles {
    /// A state's own walk's: every mode counts.
    pub(crate) fn new() -> Poles {
        Poles {
            nearest: (f64::INFINITY, 0.0),
            strongest: (0.0, 0.0),
            largest: 0.0,
            dead: None,
        }
    }

    /// The uniform walk's over a span of `dim` (the module's "The uniform
    /// solve"): a mode whose numerators are at round-off is skipped.
    pub(super) fn uniform(dim: usize) -> Poles {
        Poles {
            dead: Some(NOISE * f64::EPSILON * (dim as f64).sqrt()),
            ..Poles::new()
        }
    }

    /// Whether a mode of numerator `y`, and `partner` its exchange
    /// partner's where the class pairs, counts in a tuple whose largest
    /// numerator is `scale`: always but in the uniform walk, where both at
    /// round-off of `scale` make it carry nothing.
    pub(super) fn live(&self, y: f64, partner: Option<f64>, scale: f64) -> bool {
        self.dead.is_none_or(|dead| {
            let floor = dead * scale;
            y.abs() > floor || partner.is_some_and(|p| p.abs() > floor) || y.is_nan()
        })
    }

    /// The smallest `|λ + Δ|` added, infinite with none, NaN where one
    /// was NaN.
    pub(super) fn nearest(&self) -> f64 {
        self.nearest.0.abs()
    }

    /// One mode of one tuple: its denominator and its amplitude, a NaN
    /// taken as the nearest and the strongest, so it is refused.
    pub(super) fn add(&mut self, den: f64, g: f64) {
        if den.is_nan() || den.abs() < self.nearest.0.abs() {
            self.nearest = (den, g);
        }
        if g.is_nan() || g.abs() > self.strongest.1.abs() {
            self.strongest = (den, g);
        }
        self.largest = self.largest.max(den.abs());
    }

    /// The round-off level of a numerator in the uniform walk, `None` in
    /// every other.
    pub(super) fn dead(&self) -> Option<f64> {
        self.dead
    }

    /// A batch's poles formed on the device, [`fb_ci::srsi::finish`]'s
    /// fields: its nearest and its strongest `(λ + Δ, g)` and its largest
    /// `|λ + Δ|`, taken as [`Poles::add`] takes a mode's.
    pub(super) fn merge(&mut self, nearest: (f64, f64), strongest: (f64, f64), largest: f64) {
        if nearest.0.is_nan() || nearest.0.abs() < self.nearest.0.abs() {
            self.nearest = nearest;
        }
        if strongest.1.is_nan() || strongest.1.abs() > self.strongest.1.abs() {
            self.strongest = strongest;
        }
        self.largest = self.largest.max(largest);
    }

    /// The smallest `|λ + Δ|`, the largest `|g|` and the largest `|λ + Δ|`.
    #[cfg(test)]
    pub(super) fn bounds(&self) -> (f64, f64, f64) {
        (self.nearest.0.abs(), self.strongest.1.abs(), self.largest)
    }

    /// The C++'s `pc_intruder_check` over a basis of `d`: a denominator at
    /// round-off, at most `100 ε √d` of the largest, or an amplitude past
    /// 1 in magnitude, is `Numerical` naming the class.
    pub(crate) fn check(&self, class: Class, d: usize) -> Status {
        let floor = NOISE * f64::EPSILON * (d as f64).sqrt() * self.largest;
        let (den, g) = self.nearest;
        if den.is_nan() || den.abs() <= floor {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: a denominator λ + Δ = {den:.3e} is at round-off (at most \
                 {floor:.3e}, 100 ε √d of its largest), amplitude {g:.3e}"
            )));
        }
        let (den, g) = self.strongest;
        if g.is_nan() || g.abs() > 1.0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: an intruder, amplitude y / (λ + Δ) = {g:.3e} at λ + Δ = \
                 {den:.3e}, beyond 1"
            )));
        }
        Ok(())
    }
}

/// What every step of a walk reads.
pub(crate) struct Walk<'w, 'a, H, I> {
    pub(crate) gpu: &'w GpuResources,
    pub(crate) counts: &'w Counts,
    pub(crate) inputs: &'w EnergyInputs<'a>,
    pub(crate) host: &'w mut Option<H>,
    pub(crate) host_info: &'w mut Option<I>,
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// `f` of `src` read back through the host end.
    #[track_caller]
    pub(crate) fn read<R>(
        &mut self,
        src: &impl DeviceSlice<f64>,
        f: impl FnOnce(&[f64]) -> R,
    ) -> Result<R> {
        let end = fb_mcscf::home(self.host, "nevpt2 PC's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = f(&end[..src.len()]);
        *self.host = Some(end);
        Ok(out)
    }

    /// An eigensolve's values `src` read back with its flag `info`, a
    /// failed one `Numerical` naming the class and `what` it solved.
    #[track_caller]
    pub(crate) fn eigen(
        &mut self,
        class: Class,
        what: &str,
        src: &impl DeviceSlice<f64>,
        info: &impl DeviceSlice<i32>,
    ) -> Result<Vec<f64>> {
        let end = fb_mcscf::home(self.host, "nevpt2 PC's");
        let flag = fb_mcscf::home(self.host_info, "nevpt2 PC's flag");
        let on = self.gpu.stream();
        let read = on
            .download(end, src)?
            .join(on.download(flag, &part(info, 0, 1))?)?;
        let (end, flag) = turn_read!(read)?;
        let (values, failed) = (end[..src.len()].to_vec(), flag[0]);
        *self.host = Some(end);
        *self.host_info = Some(flag);
        if failed != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: the syevd of its {what} returned flag {failed}"
            )));
        }
        Ok(values)
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    pub(crate) fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = fb_mcscf::home(self.host, "nevpt2 PC's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// The class: its intermediates, its solve (or, of a transition
    /// entry, the ket's), then its walk and its poles (of a transition
    /// entry, its coupling); beside it the poles' [`Poles::nearest`],
    /// infinite of a transition entry, and each bra's coupling against a
    /// state's own solve. A state's own walk runs once a bra, once with
    /// none, each bra's T and t1 built in turn from its own inputs and its
    /// `y` contracted from the walk's slabs beside the state's own; its
    /// energy, poles and amplitudes are the first pass's. A state's own U
    /// is read into the head of `span` when one is given (its `u` then
    /// empty), else onto the heap.
    #[allow(
        clippy::too_many_arguments,
        reason = "the class, its walk, its floor or its ket, its bras, and its tenants"
    )]
    #[track_caller]
    fn class(
        &mut self,
        class: Class,
        blocks: &impl BlockSource,
        step: usize,
        floor: f64,
        (ket, span): (Option<&ClassEnergy>, Option<&mut [f64]>),
        (bras, mut amplitudes): (&[&EnergyInputs<'_>], Amplitudes<'_>),
        scratch: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<(ClassEnergy, f64, Vec<f64>)> {
        let gpu = self.gpu;
        let counts = self.counts;
        let (n, nc) = (counts.act, counts.core);
        let (d, extent) = sizes(class, counts);
        let n1 = n1(class, n);
        let inputs = *self.inputs;
        let own = ket.is_none();
        let built = if own {
            matrices(class)
        } else {
            transition_matrices(class)
        };
        let made_len: usize = built.iter().map(|b| b.len(n)).sum();
        // A bra's T and t1 at a time.
        let slots = usize::from(!bras.is_empty());
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (mut t, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut t1, mut rest) = split_at_mut(&mut rest, d * n1);
        let (mut bt, mut rest) = split_at_mut(&mut rest, slots * d * d);
        let (mut bt1, mut region) = split_at_mut(&mut rest, slots * d * n1);

        make_all(gpu, n, built, &inputs, !own, &mut made, &mut region)?;
        let solve = scope!(info, "solve");
        let ket = {
            let made = part(&made, 0, made_len);
            let get = |which: Intermediate| intermediate(built, n, &made, which);
            match ket {
                None => Ket::Own(self.solve_class(
                    class,
                    &get,
                    d,
                    floor,
                    (&mut t, &mut t1),
                    &mut region,
                    span.is_none(),
                    info,
                )?),
                Some(ket) => {
                    let m = ket.u.len() / d;
                    self.transition(class, &get, (d, m), &ket.u, (&mut t, &mut t1), &mut region)?;
                    Ket::Of(ket, m)
                }
            }
        };
        let m = match &ket {
            Ket::Own(solved) => solved.lambda.len(),
            Ket::Of(_, m) => *m,
        };
        // A state's own U, the caller's span's head or the heap's.
        let u: &[f64] = match (&ket, span) {
            (Ket::Own(_), Some(span)) => {
                let len = d * m;
                let Some(to) = span.get_mut(..len) else {
                    return Err(Error::config(format!(
                        "nevpt2 PC {class:?}: its span is {} doubles, under the {len} of its U",
                        span.len()
                    )));
                };
                self.read(&part(&region, u_at(d), len), |u| to.copy_from_slice(u))?;
                to
            }
            (Ket::Own(solved), None) => &solved.u,
            (Ket::Of(..), _) => &[],
        };
        solve.end([gpu.stream()])?;

        // The walk; a transition entry's, and a bra's, reads no exchange
        // rows.
        let td = t_dims(class, n, m);
        let t1d = t1_dims(class, n, m);
        let sh = shares(class);
        // The ket's amplitudes held whole only where asked, reserved at
        // their exact length: grown push by push, the capacity doubles up
        // to twice it (#4349).
        #[allow(
            clippy::disallowed_methods,
            reason = "a ket's amplitudes, held whole only by a lone state's walk whose caller reads them; sized once, not doubled"
        )]
        let mut g = match (&ket, &amplitudes) {
            (Ket::Own(_), Amplitudes::Held) => {
                Vec::with_capacity(tuples(class, counts, extent) * m)
            }
            _ => Vec::new(),
        };
        let mut energy = 0.0;
        let mut poles = Poles::new();
        let mut couplings = Vec::new();
        for pass in 0..bras.len().max(1) {
            let bra = bras.get(pass).copied();
            if let Some(bra) = bra {
                let Ket::Own(_) = &ket else {
                    return Err(Error::config(format!(
                        "nevpt2 PC {class:?}: a transition entry's walk takes no bra"
                    )));
                };
                let of = transition_matrices(class);
                let of_len: usize = of.iter().map(|b| b.len(n)).sum();
                make_all(gpu, n, of, bra, true, &mut made, &mut region)?;
                let made = part(&made, 0, of_len);
                let get = |which: Intermediate| intermediate(of, n, &made, which);
                let mut of_bra = Walk {
                    gpu,
                    counts,
                    inputs: bra,
                    host: &mut *self.host,
                    host_info: &mut *self.host_info,
                };
                of_bra.transition(class, &get, (d, m), u, (&mut bt, &mut bt1), &mut region)?;
            }
            let by = usize::from(bra.is_some());
            let first = pass == 0;
            let (mut skip_energy, mut skip_poles) = (0.0, Poles::new());
            let mut coupled = 0.0;
            let mut b0 = 0;
            while b0 < extent {
                let b1 = (b0 + step).min(extent);
                let nb = b1 - b0;
                let count = tuples(class, counts, nb) * m;
                let out = y_dims(class, counts, nb, m);
                // The state's own shares, then the bra's.
                let (mut y, mut rest) = split_at_mut(&mut region, (sh + by) * count);
                gpu.stream().zero(&mut y)?;
                for &(block, spec, share, tb) in walked(class).iter().filter(|w| own || w.2 == 0) {
                    let dims = slab_dims(block, counts, nb);
                    let len = dims.iter().product();
                    let (mut x, mut work) = split_at_mut(&mut rest, len);
                    slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
                    let x = part(&x, 0, len);
                    let (t_at, t_len) = (tb * (d / 2) * m, td.iter().product());
                    let ops = [(x, &dims[..]), (part(&t, t_at, t_len), &td[..])];
                    let mut ys = part_mut(&mut y, share * count, count);
                    einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
                    if by == 1 && share == 0 {
                        let ops = [(x, &dims[..]), (part(&bt, t_at, t_len), &td[..])];
                        let mut ys = part_mut(&mut y, sh * count, count);
                        einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
                    }
                }
                if let Some(spec) = one_body(class) {
                    let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
                    let (mut h1e_copy, mut work) = split_at_mut(&mut rest, copy);
                    // The batch's h1e_v: Si's columns laid dense, the
                    // others' rows.
                    let h1e_v = match class {
                        Class::Si => {
                            let from = Block::of(&[n, nc], &[0, b0], &[n, nb]);
                            let to = Block::whole(&[n, nb]);
                            permute(
                                gpu,
                                1.0,
                                (&inputs.h1e_v_si, &from),
                                0.0,
                                (&mut h1e_copy, &to),
                            )?;
                            part(&h1e_copy, 0, copy)
                        }
                        Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                        _ => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
                    };
                    for (of, at) in [(&t1, 0)]
                        .into_iter()
                        .chain((by == 1).then_some((&bt1, sh)))
                    {
                        let ops = [(h1e_v, &h1e_dims[..]), (part(of, 0, n1 * m), &t1d[..])];
                        let mut ys = part_mut(&mut y, at * count, count);
                        einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
                    }
                }
                let inputs = self.inputs;
                let ket = &ket;
                let amplitudes = &mut amplitudes;
                let (energy, poles, g) = match first {
                    true => (&mut energy, &mut poles, &mut g),
                    false => (&mut skip_energy, &mut skip_poles, &mut Vec::new()),
                };
                let coupled = &mut coupled;
                self.read(&part(&y, 0, (sh + by) * count), |y| match ket {
                    Ket::Own(solved) => {
                        let (yo, yb) = y.split_at(sh * count);
                        let bra = (by == 1).then_some((yb, coupled));
                        let base = tuples(class, counts, b0);
                        let at = (b0, b1);
                        let energies = (inputs.e_core, inputs.e_virt);
                        let lambda = &solved.lambda[..];
                        match amplitudes {
                            Amplitudes::Held if first => {
                                let mut push = |_: usize, _: usize, v: f64| g.push(v);
                                finish_over(
                                    counts,
                                    energies,
                                    class,
                                    at,
                                    yo,
                                    lambda,
                                    energy,
                                    Some(&mut push),
                                    bra,
                                    poles,
                                );
                            }
                            Amplitudes::Each(each) if first => {
                                let mut hand = |t: usize, k: usize, v: f64| each(u, base + t, k, v);
                                finish_over(
                                    counts,
                                    energies,
                                    class,
                                    at,
                                    yo,
                                    lambda,
                                    energy,
                                    Some(&mut hand),
                                    bra,
                                    poles,
                                );
                            }
                            _ => finish_over(
                                counts, energies, class, at, yo, lambda, energy, None, bra, poles,
                            ),
                        }
                    }
                    Ket::Of(ket, m) => *energy += couple(counts, class, (b0, b1), y, *m, &ket.g),
                })?;
                b0 = b1;
            }
            if bra.is_some() {
                couplings.push(coupled);
            }
        }
        match ket {
            Ket::Own(solved) => {
                poles.check(class, d)?;
                let energy = ClassEnergy {
                    energy,
                    dropped: solved.dropped,
                    cut: solved.cut,
                    kept: solved.kept,
                    u: solved.u,
                    g,
                };
                Ok((energy, poles.nearest(), couplings))
            }
            Ket::Of(ket, _) => {
                let energy = ClassEnergy {
                    energy,
                    u: Vec::new(),
                    g: Vec::new(),
                    ..*ket
                };
                Ok((energy, f64::INFINITY, couplings))
            }
        }
    }

    /// The C++'s `solve_class` (the module's "The solve"): the class's S,
    /// K and S₁ from its intermediates `get` and the inputs (the module's
    /// table), S cut at `floor` and the rest, into T, row-major `d × m`,
    /// and t1, row-major `n1 × m`; `region` the rest of the scratch. It
    /// reads σ and λ back, and U too with `host_u`; without it the
    /// returned U is empty and U stays in `region` at [`u_at`]`(d)`, the
    /// d·m doubles a host copy would put on the plain heap. A metric of
    /// exactly zero, which [`Self::solve_class_dressed`] keeps as an empty
    /// range, is refused here.
    #[allow(
        clippy::too_many_arguments,
        reason = "the class, its matrices, its floor and its tenants"
    )]
    #[track_caller]
    pub(crate) fn solve_class<'m>(
        &mut self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        d: usize,
        floor: f64,
        tenants: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        region: &mut impl DeviceSliceMut<f64>,
        host_u: bool,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Solved> {
        let cut = Cut::Relative(floor);
        let solved =
            self.solve_class_dressed(class, get, d, cut, None, tenants, region, host_u, info)?;
        if solved.lambda.is_empty() {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its metric has no positive eigenvalue (the largest is 0e0)"
            )));
        }
        Ok(solved)
    }

    /// [`Self::solve_class`] at `cut` with `k_diagonal`, `d` doubles,
    /// added to K's diagonal once K is symmetrized (CASPT2's IPEA term on
    /// a block whose K is regrouped here, Sir's); `None` at
    /// [`Cut::Relative`] is [`Self::solve_class`], bitwise, but at a
    /// metric of exactly zero, a class with no function by its particle
    /// count, whose kept range is empty: no mode, no U. At
    /// [`Cut::Scaled`] so is a metric none of whose functions passes
    /// 1e-10, and the reported cut and kept values are the scaled
    /// metric's eigenvalues.
    #[debug_requires(
        k_diagonal.is_none_or(|x| x.len() == d),
        "the diagonal holds d doubles"
    )]
    #[debug_requires(
        match cut {
            Cut::Scaled(m) | Cut::Projected(_, m) => m.len() == d,
            Cut::Relative(_) => true,
        },
        "the multiplicities, or the projection's marks, hold d"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the class, its matrices, its cut, K's diagonal and its tenants"
    )]
    #[track_caller]
    pub(crate) fn solve_class_dressed<'m>(
        &mut self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        d: usize,
        cut: Cut<'_>,
        k_diagonal: Option<&[f64]>,
        (t, t1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        region: &mut impl DeviceSliceMut<f64>,
        host_u: bool,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Solved> {
        let gpu = self.gpu;
        let n = self.counts.act;
        let n1 = n1(class, n);
        let dispatch = |x: usize| dispatch(class, x);
        let di = dispatch(d)?;
        let d2 = d * d;
        let (mut s_sym, mut rest) = split_at_mut(region, d2);
        let (mut k_sym, mut rest) = split_at_mut(&mut rest, d2);
        let (mut v, mut rest) = split_at_mut(&mut rest, d2);
        let (mut x, mut rest) = split_at_mut(&mut rest, d2);
        let (mut kx, mut rest) = split_at_mut(&mut rest, d2);
        let (mut w, mut rest) = split_at_mut(&mut rest, d2);
        // U at `u_at(d)`, past the six d² matrices above.
        let (mut u, mut rest) = split_at_mut(&mut rest, d2);
        let (mut sigma, mut rest) = split_at_mut(&mut rest, d);
        let (mut lambda, mut rest) = split_at_mut(&mut rest, d);
        let (mut inv, mut rest) = split_at_mut(&mut rest, d);
        let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);

        // S and K row-major d × d into v and w, S₁ into s1.
        self.regroup(
            class,
            get,
            true,
            (&mut v, &mut w, &mut s1),
            &mut x,
            &mut work,
        )?;

        // S and K symmetrized: ½ (A + Aᵀ), which row-major is its
        // column-major self.
        symmetrize(gpu, d, (0.5, Parity::Symmetric), &v, &mut s_sym)?;
        symmetrize(gpu, d, (0.5, Parity::Symmetric), &w, &mut k_sym)?;
        if let Some(diagonal) = k_diagonal {
            // K += diag(δ): δ up into λ's slot, which K′'s eigensolve
            // writes later, and K's diagonal, stride d + 1, through kx,
            // which K X writes later.
            let mut delta = part_mut(&mut lambda, 0, d);
            self.put(&mut delta, diagonal.iter().copied())?;
            let stride = dispatch(d + 1)?;
            gpu.geam(
                OP_N, OP_N, 1, di, 1.0, &k_sym, stride, 1.0, &delta, 1, &mut kx, 1,
            )?;
            gpu.stream().copy_2d(&mut k_sym, stride, &kx, 1, 1, di)?;
        }

        // At the scaled cut, D^−½ over the functions that pass 1e-10 and
        // 0 elsewhere, from S's diagonal (stride d + 1) read through inv;
        // at a projected one, its marks.
        let scale: Option<Vec<f64>> = match cut {
            Cut::Relative(_) => None,
            Cut::Projected(_, keep) => Some(keep.to_vec()),
            Cut::Scaled(multiplicity) => {
                let stride = dispatch(d + 1)?;
                let mut diagonal = part_mut(&mut inv, 0, d);
                gpu.stream()
                    .copy_2d(&mut diagonal, 1, &s_sym, stride, 1, di)?;
                let diagonal = self.read(&diagonal, <[f64]>::to_vec)?;
                Some(
                    diagonal
                        .iter()
                        .zip(multiplicity)
                        .map(|(s, m)| {
                            let x = s * m;
                            if x > THRSHN { 1.0 / x.sqrt() } else { 0.0 }
                        })
                        .collect(),
                )
            }
        };

        // S, or D^−½ S D^−½, into v: S D^−½ into x, its transpose into kx,
        // and that times D^−½ into v.
        if let Some(scale) = &scale {
            let mut by = part_mut(&mut inv, 0, d);
            self.put(&mut by, scale.iter().copied())?;
            gpu.dgmm(RIGHT, di, di, &s_sym, di, &by, &mut x, di)?;
            transpose(gpu, (d, d, 1), &x, &mut kx)?;
            gpu.dgmm(RIGHT, di, di, &kx, di, &by, &mut v, di)?;
        } else {
            gpu.stream().copy_device(&mut v, &s_sym)?;
        }
        // = V diag(σ) Vᵀ, σ ascending, so the dropped modes are a prefix.
        self.eigensolve(class, d, &mut v, &mut sigma, &mut work, info)?;
        let sigma = self.eigen(class, "metric", &sigma, info)?;
        let s_max = sigma[d - 1];
        if s_max == 0.0 {
            // S is exactly zero only where the class has no function by
            // its particle count (Srs over one active electron), its
            // scaled form also where no function passes 1e-10, and its
            // projected one where none is kept: an empty kept range, no
            // mode and no U.
            return Ok(Solved {
                lambda: Vec::new(),
                dropped: d,
                cut: 0.0,
                kept: 0.0,
                u: Vec::new(),
            });
        }
        if s_max.is_nan() || s_max < 0.0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its metric has no positive eigenvalue (the largest is \
                 {s_max:e})"
            )));
        }
        // The scaled cut's eigenvalues are its own, not over the largest.
        let (threshold, norm) = match cut {
            Cut::Relative(floor) | Cut::Projected(floor, _) => {
                (relative_cut(d, floor) * s_max, s_max)
            }
            Cut::Scaled(_) => (THRSHS, 1.0),
        };
        let dropped = sigma.iter().take_while(|&&e| e <= threshold).count();
        let m = d - dropped;
        if m == 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its cut at {threshold:e} drops every mode of its metric"
            )));
        }
        let mi = dispatch(m)?;

        // X = V_kept diag(σ_kept^−½), d × m column-major: V's last m
        // columns. Not `Eigensolver::inverse_root`: its cut and its
        // σ^−½ are the host's, from the eigenvalues already read.
        let kept = &sigma[dropped..];
        let mut inv_kept = part_mut(&mut inv, 0, m);
        self.put(&mut inv_kept, kept.iter().map(|e| 1.0 / e.sqrt()))?;
        let v_kept = part(&v, dropped * d, d * m);
        gpu.dgmm(RIGHT, di, mi, &v_kept, di, &inv_kept, &mut x, di)?;
        if let Some(scale) = &scale {
            // X = D^−½ X: Xᵀ into kx, times D^−½ into w, back into x.
            let mut by = part_mut(&mut inv, 0, d);
            self.put(&mut by, scale.iter().copied())?;
            transpose(gpu, (d, m, 1), &x, &mut kx)?;
            gpu.dgmm(RIGHT, mi, di, &kx, mi, &by, &mut w, mi)?;
            transpose(gpu, (m, d, 1), &w, &mut x)?;
        }

        // K′ = Xᵀ K X, m × m, then K′ = W diag(λ) Wᵀ in place.
        let mut w = part_mut(&mut w, 0, m * m);
        congruence(
            gpu,
            (m, d, d, m),
            (OP_T, &x),
            &k_sym,
            (OP_N, &x),
            (1.0, 0.0),
            &mut kx,
            &mut w,
        )?;
        let mut lambda = part_mut(&mut lambda, 0, m);
        self.eigensolve(class, m, &mut w, &mut lambda, &mut work, info)?;

        // U = X W, d × m column-major; T = S U, laid row-major d × m: the
        // column-major m × d Uᵀ S; t1 = S₁ᵀ U, laid row-major n1 × m: the
        // column-major m × n1 Uᵀ S₁, S₁ row-major d × n1 the column-major
        // n1 × d S₁ᵀ.
        gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &x, di, &w, mi, 0.0, &mut u, di)?;
        gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &s_sym, di, 0.0, t, mi)?;
        if n1 > 0 {
            let n1i = dispatch(n1)?;
            gpu.gemm(OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, t1, mi)?;
        }
        let lambda = self.eigen(class, "Dyall block over the kept metric", &lambda, info)?;
        let u = if host_u {
            self.read(&part(&u, 0, d * m), <[f64]>::to_vec)?
        } else {
            Vec::new()
        };
        Ok(Solved {
            lambda,
            dropped,
            cut: if dropped > 0 {
                sigma[dropped - 1] / norm
            } else {
                0.0
            },
            kept: sigma[dropped] / norm,
            u,
        })
    }

    /// The class's S, row-major `d × d`, into `s`, its K into `k` when
    /// `own` (a state's own entry; a transition's has none), and its S₁,
    /// row-major `d × n1`, into `s1`, from its intermediates `get` and the
    /// inputs (the module's table), unsymmetrized; `tmp` holds `d²`
    /// doubles, `work` the einsums' scratch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the class, its matrices and its tenants"
    )]
    #[track_caller]
    pub(crate) fn regroup<'m>(
        &self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        own: bool,
        (s, k, s1): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        tmp: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        use Intermediate as I;
        let gpu = self.gpu;
        let on = gpu.stream();
        let inputs = *self.inputs;
        let all = [self.counts.act; 6];
        let (metric, dyall) = match class {
            Class::Sijr => (Some(get(I::Hdm1)), I::A3),
            Class::Srsi => (Some(inputs.dm1), I::K27),
            Class::Sij => (Some(get(I::Hdm2)), I::A9),
            Class::Srs => {
                on.zero(s)?;
                let ops = [(get(I::Rm2), &all[..4])];
                einsum(gpu, SRS_METRIC, &ops, None, 1.0, (s, &all[..4]), work)?;
                (None, I::A7)
            }
            Class::Sr | Class::Si => {
                let (dm3, dm2, k) = if class == Class::Sr {
                    (inputs.dm3, inputs.dm2, I::A16)
                } else {
                    (get(I::Dm3H), get(I::Dm2H), I::A22)
                };
                on.zero(s)?;
                on.zero(s1)?;
                let ops = [(dm3, &all[..])];
                einsum(gpu, S3_METRIC, &ops, None, 1.0, (s, &all), work)?;
                let ops = [(dm2, &all[..4])];
                einsum(gpu, S3_ONE_BODY, &ops, None, 1.0, (s1, &all[..4]), work)?;
                (None, k)
            }
            Class::Sir => {
                let k = own.then(|| (k, [get(I::A12), get(I::A13)]));
                return self.sir((s, s1), k, tmp, work);
            }
            Class::Sijrs => return Ok(()),
        };
        if let Some(metric) = metric {
            on.copy_device(s, &metric)?;
        }
        if own {
            on.copy_device(k, &get(dyall))?;
        }
        Ok(())
    }

    /// A transition entry's T and t1 against the ket's U `u_ket` (the
    /// module's "A transition entry"): S and S₁ of the entry,
    /// unsymmetrized, from its intermediates `get`; U, `d × m`
    /// column-major, put up;
    /// `T = Sᵀ U` laid row-major `d × m` (the column-major `m × d`
    /// `Uᵀ S`) and `t1 = S₁ᵀ U` laid row-major `n1 × m`. `region` the
    /// rest of the scratch.
    #[track_caller]
    fn transition<'m>(
        &mut self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        (d, m): (usize, usize),
        u_ket: &[f64],
        (t, t1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        region: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let gpu = self.gpu;
        let n1 = n1(class, self.counts.act);
        let (di, mi) = (dispatch(class, d)?, dispatch(class, m)?);
        let d2 = d * d;
        let (mut s, mut rest) = split_at_mut(region, d2);
        let (mut k, mut rest) = split_at_mut(&mut rest, d2);
        let (mut tmp, mut rest) = split_at_mut(&mut rest, d2);
        let (mut u, mut rest) = split_at_mut(&mut rest, d * m);
        let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);
        self.regroup(
            class,
            get,
            false,
            (&mut s, &mut k, &mut s1),
            &mut tmp,
            &mut work,
        )?;
        self.put(&mut u, u_ket.iter().copied())?;
        // S row-major is Sᵀ column-major: Uᵀ S is (OP_T U)(OP_T Sᵀ).
        gpu.gemm(OP_T, OP_T, mi, di, di, 1.0, &u, di, &s, di, 0.0, t, mi)?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            gpu.gemm(OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, t1, mi)?;
        }
        Ok(())
    }

    /// Sir's S and S₁ (the module's "Sir's basis"), row-major, into `s`
    /// and `s1`, and its K from a12 and a13 into `k` when given, its `S₂₂`
    /// built in `tmp` first, the einsums' scratch `work`.
    #[track_caller]
    fn sir<K: DeviceSliceMut<f64>>(
        &self,
        (s, s1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        k: Option<(&mut K, [Part<'_, f64>; 2])>,
        tmp: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let gpu = self.gpu;
        let inputs = self.inputs;
        let n = self.counts.act;
        let n2 = n * n;
        let all = [n; 4];
        // Block (x, y) of a d × d matrix, rows x n² on, columns y n² on;
        // and the same block with its row index split (p, q).
        let square =
            |x: usize, y: usize| Block::of(&[2 * n2, 2 * n2], &[x * n2, y * n2], &[n2, n2]);
        let split =
            |x: usize, y: usize| Block::of(&[2 * n, n, 2 * n2], &[x * n, 0, y * n2], &[n, n, n2]);
        let whole = Block::whole(&[n2, n2]);
        // S₁₁, S₁₂ and S₂₁: dm2[q,p,a,b], read (p, q, ab).
        let dm2_qp = Block::whole(&[n, n, n2]).permuted(&[1, 0, 2]);
        for (x, y, alpha) in [(0, 0, 2.0), (0, 1, -1.0), (1, 0, -1.0)] {
            permute(gpu, alpha, (&inputs.dm2, &dm2_qp), 0.0, (s, &split(x, y)))?;
        }
        // S₂₂.
        let mut s22 = part_mut(tmp, 0, n2 * n2);
        gpu.stream().zero(&mut s22)?;
        for (spec, alpha) in SIR_S22 {
            let two = [(inputs.delta, &all[..2]), (inputs.dm1, &all[..2])];
            let one = [(inputs.dm2, &all[..])];
            let ops: &[(Part<'_, f64>, &[usize])] = if spec.contains(',') { &two } else { &one };
            einsum(gpu, spec, ops, None, alpha, (&mut s22, &all), work)?;
        }
        permute(gpu, 1.0, (&s22, &whole), 0.0, (s, &square(1, 1)))?;
        // K: a12's blocks and a13.
        if let Some((k, [a12, a13])) = k {
            for (x, y, alpha, from) in [
                (0, 0, 2.0, a12),
                (0, 1, -1.0, a12),
                (1, 0, -1.0, a12),
                (1, 1, 1.0, a13),
            ] {
                permute(gpu, alpha, (&from, &whole), 0.0, (k, &square(x, y)))?;
            }
        }
        // S₁ = [2 dm1[q,p]; −dm1[q,p]], d × 1.
        let dm1_t = Block::whole(&[n, n]).permuted(&[1, 0]);
        for (x, alpha) in [(0, 2.0), (1, -1.0)] {
            let to = Block::of(&[2 * n, n], &[x * n, 0], &[n, n]);
            permute(gpu, alpha, (&inputs.dm1, &dm1_t), 0.0, (s1, &to))?;
        }
        Ok(())
    }

    /// `a = V diag(w) Vᵀ` in place at order `order`, its work checked
    /// against the solver's query first.
    #[track_caller]
    pub(crate) fn eigensolve(
        &self,
        class: Class,
        order: usize,
        a: &mut impl DeviceSliceMut<f64>,
        w: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Status {
        let need = self.gpu.syevd_lwork(order)?;
        if work.len() < need {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?}: syevd at order {order} takes {need} doubles of work, and \
                 its scratch holds {}",
                work.len()
            )));
        }
        self.gpu.syevd(order, a, w, work, info)
    }
}

/// One read's share of a class: its `y` rows (Srsi's exchange rows after
/// them), each tuple's Δ over the batch `[b0, b1)`, the class's sum
/// `−c Σ_k y_tk² / (λ_k + Δ_t)` (Sijr's and Srsi's `2 y_t² − y_t y_t′`)
/// added into `energy`, each amplitude appended to `g` where one is given
/// (a walk backwards keeps none) and each mode added to `poles`.
#[allow(
    clippy::too_many_arguments,
    reason = "the class, its read and what it sums into"
)]
pub(super) fn finish(
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    class: Class,
    (b0, b1): (usize, usize),
    y: &[f64],
    lambda: &[f64],
    energy: &mut f64,
    g: Option<&mut Vec<f64>>,
    poles: &mut Poles,
) {
    let energies = (inputs.e_core, inputs.e_virt);
    let mut push = g.map(|g| move |_: usize, _: usize, v: f64| g.push(v));
    let push = push
        .as_mut()
        .map(|p| p as &mut dyn FnMut(usize, usize, f64));
    finish_over(
        counts,
        energies,
        class,
        (b0, b1),
        y,
        lambda,
        energy,
        push,
        None,
        poles,
    );
}

/// [`finish`] over the orbital energies `(e_core, e_virt)`, each
/// amplitude handed to `g` as `(t, k, g_tk)`, `t` the tuple within the
/// batch, and, with a bra's `y` rows `bra.0` (the module's "A transition
/// entry"), its coupling `−c Σ_tk y_{bra,tk} g_tk` (Sijr's and Srsi's
/// `−Σ_tk y_{bra,tk} (2 g_tk − g_t′k)`, the partner's amplitude from its
/// own row and the tuple's Δ, which it shares) added into `bra.1`. A
/// mode `poles` holds dead ([`Poles::uniform`]) adds nothing, its
/// amplitude 0.
#[allow(clippy::too_many_arguments, reason = "finish's, and the bra")]
pub(crate) fn finish_over(
    counts: &Counts,
    energies: (&[f64], &[f64]),
    class: Class,
    batch: (usize, usize),
    y: &[f64],
    lambda: &[f64],
    energy: &mut f64,
    g: Option<&mut dyn FnMut(usize, usize, f64)>,
    bra: Option<(&[f64], &mut f64)>,
    poles: &mut Poles,
) {
    finish_shifted(
        counts, energies, class, batch, y, lambda, energy, g, bra, None, poles,
    );
}

/// [`finish_over`] with each denominator `D = λ_k + Δ_t` moved by a
/// shift `σ(D)` where `shift` gives one (`docs/caspt2.md`, "The
/// shifts"): the energy, the amplitudes, the bra's coupling and `poles`
/// read `D + σ(D)`, and `c σ(D) g_tk²` (Sijr's and Srsi's
/// `σ(D) (2 g_tk² − g_tk g_t′k)`) is added into the shift's sum.
#[allow(clippy::too_many_arguments, reason = "finish_over's, and the shift")]
pub(crate) fn finish_shifted(
    counts: &Counts,
    (ec, ev): (&[f64], &[f64]),
    class: Class,
    (b0, b1): (usize, usize),
    y: &[f64],
    lambda: &[f64],
    energy: &mut f64,
    mut g: Option<&mut dyn FnMut(usize, usize, f64)>,
    mut bra: Option<(&[f64], &mut f64)>,
    mut shift: Option<(&dyn Fn(f64) -> f64, &mut f64)>,
    poles: &mut Poles,
) {
    let (nc, nv, m) = (counts.core, counts.virt, lambda.len());
    let row = |t: usize| &y[t * m..(t + 1) * m];
    let mut add = |t: usize, partner: Option<usize>, c: f64, delta: f64| {
        let own = row(t);
        let partner = partner.map(row);
        let scale = max_abs(own).max(partner.map_or(0.0, max_abs));
        let mut coupled = 0.0;
        for (k, (&yk, &l)) in own.iter().zip(lambda).enumerate() {
            if !poles.live(yk, partner.map(|p| p[k]), scale) {
                if let Some(g) = g.as_deref_mut() {
                    g(t, k, 0.0);
                }
                continue;
            }
            let mut den = l + delta;
            let sigma = shift.as_ref().map(|(sigma, _)| sigma(den));
            if let Some(sigma) = sigma {
                den += sigma;
            }
            *energy -= match partner {
                Some(p) => (2.0 * yk * yk - yk * p[k]) / den,
                None => c * yk * yk / den,
            };
            let gk = yk / den;
            if let (Some(sigma), Some((_, sum))) = (sigma, shift.as_mut()) {
                **sum += sigma
                    * match partner {
                        Some(p) => 2.0 * gk * gk - gk * p[k] / den,
                        None => c * gk * gk,
                    };
            }
            if let Some(g) = g.as_deref_mut() {
                g(t, k, gk);
            }
            poles.add(den, gk);
            if let Some((yb, _)) = &bra {
                coupled -= yb[t * m + k]
                    * match partner {
                        Some(p) => 2.0 * gk - p[k] / den,
                        None => c * gk,
                    };
            }
        }
        if let Some((_, sum)) = bra.as_mut() {
            **sum += coupled;
        }
    };
    match class {
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        add(at(r, j, i), Some(at(r, i, j)), 1.0, e_r - e_j - e_i);
                    }
                }
            }
        }
        Class::Srsi => {
            let exchange = (b1 - b0) * nv * nc;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let t = (r * nv + s) * nc + i;
                        add(t, Some(exchange + t), 1.0, e_r + e_s - e_i);
                    }
                }
            }
        }
        Class::Srs => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    add(r * nv + s, None, 0.5, e_r + e_s);
                }
            }
        }
        Class::Sij => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    add(i * nc + j, None, 0.5, -(e_i + e_j));
                }
            }
        }
        Class::Sr => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                add(r, None, 1.0, e_r);
            }
        }
        Class::Si => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                add(i, None, 1.0, -e_i);
            }
        }
        Class::Sir => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (i, &e_i) in ec.iter().enumerate() {
                    add(r * nc + i, None, 1.0, e_r - e_i);
                }
            }
        }
        Class::Sijrs => {}
    }
}

/// One read's share of a transition entry's coupling against the ket's
/// amplitudes `g` (`m` modes a perturber, the tuples in the module's
/// order): `−c Σ_tk y_tk g_tk` over the batch `[b0, b1)`, Sijr's and
/// Srsi's `−Σ_tk y_tk (2 g_tk − g_t′k)`, t′ the exchange partner, (r, i, j)
/// of (r, j, i) and (s, r, i) of (r, s, i).
fn couple(
    counts: &Counts,
    class: Class,
    (b0, b1): (usize, usize),
    y: &[f64],
    m: usize,
    g: &[f64],
) -> f64 {
    let (nc, nv) = (counts.core, counts.virt);
    let first = b0 * tuples(class, counts, 1);
    let count = (b1 - b0) * tuples(class, counts, 1);
    let dot =
        |t: usize, at: &dyn Fn(usize) -> f64| -> f64 { (0..m).map(|k| y[t * m + k] * at(k)).sum() };
    let gk = |t: usize, k: usize| g[t * m + k];
    let mut sum = 0.0;
    for t in 0..count {
        sum -= match class {
            Class::Sijr => {
                // t = (r, j, i) globally; its partner (r, i, j).
                let (r, j, i) = ((first + t) / (nc * nc), (t / nc) % nc, t % nc);
                let own = first + t;
                let partner = (r * nc + i) * nc + j;
                dot(t, &|k| 2.0 * gk(own, k) - gk(partner, k))
            }
            Class::Srsi => {
                // t = (r, s, i) globally; its partner (s, r, i).
                let at = first + t;
                let (r, s, i) = (at / (nv * nc), (at / nc) % nv, at % nc);
                let partner = (s * nv + r) * nc + i;
                dot(t, &|k| 2.0 * gk(at, k) - gk(partner, k))
            }
            Class::Srs | Class::Sij => 0.5 * dot(t, &|k| gk(first + t, k)),
            _ => dot(t, &|k| gk(first + t, k)),
        };
    }
    sum
}

/// A class's uniform solve over `roots` states (the module's "The uniform
/// solve") at a batch of `width`, 0 the whole extent: every root's T and
/// t1 at up to `n d` kept modes, then the stacked S, A, the right-hand
/// sides' metric B and S₁, then the largest of one pair's build, the
/// solve's matrices and the walk's.
fn uniform_plan(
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
    let build = matrices(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let pair = made + build.max(3 * d * d + d * n1 + regroup_scratch(class, n)?);
    let solve = 3 * big * big + 3 * big + lwork;
    let stacked = 3 * big * big + roots * big * n1;
    let held = roots * (d + n1) * big;
    let y = roots * shares(class) * tuples(class, counts, step) * big;
    let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
    let y_out = y_dims(class, counts, step, big);
    let (mut slabs_len, mut contract) = (copy, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract.max(block.scratch(counts, step));
        let ops: [&[usize]; 2] = [&dims, &t_dims(class, n, big)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    if let Some(spec) = one_body(class) {
        let ops: [&[usize]; 2] = [&h1e_dims, &t1_dims(class, n, big)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    let walk = slabs_len + y + contract;
    Ok(Plan {
        step,
        device: held + stacked + pair.max(solve).max(walk),
        pinned: big.max(y),
    })
}

/// The `(device, pinned)` doubles of scratch
/// [`super::qd::pc_effective_hamiltonian_uniform`] takes over `counts`
/// and `roots` states at `batch` ([`Batch::Budget`]'s least, a batch of
/// one), `lwork` syevd's work at every order up to `roots` times the
/// largest basis, `roots · max(n_act³, 2 n_act²)`: the most of the eight
/// classes', each taking the one scratch in turn. A class's is every
/// root's T and t1 at up to `roots · d` kept modes, the stacked S, A and
/// right-hand-side metric (`(roots d)²` each) and S₁, then the largest of
/// one pair's intermediates and regrouping, the solve's (three
/// `(roots d)²` matrices, three vectors and the work) and the walk's
/// (its slabs, every root's `y` and their contraction); pinned, the
/// larger of `roots d` and every root's `y`. Sijrs's is `sc::scratch`'s.
///
/// ```
/// use fb_mrpt::nevpt2::integrals::Counts;
/// use fb_mrpt::nevpt2::pc::{class_energies_scratch, uniform_scratch};
/// use fb_mrpt::nevpt2::sc::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = uniform_scratch(&counts, 1, Batch::Width(0), 64).unwrap();
/// let two = uniform_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// assert!(one.0 < two.0);
/// assert!(class_energies_scratch(&counts, Batch::Width(0), 64).unwrap().0 < two.0);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn uniform_scratch(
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
            sc::scratch(class, counts, batch)?
        } else {
            let p = uniform_plan(class, counts, roots, width, lwork)?;
            (p.device, p.pinned)
        };
        Ok((d.max(cd), p.max(cp)))
    })
}

/// The step of `class`'s uniform walk over `roots` states at `batch` over
/// `scratch` and `host`, [`uniform_plan`]'s at syevd's work over every
/// order up to `roots d`.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under the plan's, or a
/// contraction past the BLAS's 32-bit dispatch.
fn uniform_step<H: HostSliceMut<f64>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    roots: usize,
    batch: Batch,
    host: &Option<H>,
    scratch: &impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let d = sizes(class, counts).0;
    let lwork = syevd_lwork(1..=roots * d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let plan_at = |w: usize| uniform_plan(class, counts, roots, w, lwork);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let extent = sizes(class, counts).1;
            widest_in(1, extent.max(1), |w| {
                plan_at(w).is_ok_and(|p| p.device <= scratch.len() && p.pinned <= host_len)
            })
            .unwrap_or(1)
        }
    };
    let plan = plan_at(width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?}: the uniform solve's scratch is {} doubles and its host end {}, \
             under the {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    Ok(plan.step)
}

/// `matrices(class)` of the pair `inputs` at `overlap` = ⟨I|J⟩ into the
/// head of `made` by [`make_transition`], each after those it reads;
/// `region` their scratch.
#[track_caller]
pub(super) fn make_pair(
    gpu: &GpuResources,
    n: usize,
    class: Class,
    (inputs, overlap): (&EnergyInputs<'_>, f64),
    made: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let built = matrices(class);
    let mut at = 0;
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(made, at);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
            .iter()
            .scan(0, |offset, &b| {
                *offset += b.len(n);
                Some((b, part(&done, *offset - b.len(n), b.len(n))))
            })
            .collect();
        let mut out = part_mut(&mut tail, 0, which.len(n));
        make_transition(gpu, which, n, (inputs, overlap), &earlier, &mut out, region)?;
        at += which.len(n);
    }
    Ok(())
}

/// Each pair's S, K and S₁ of `class` (`pairs[M n + N]` bra M, ket N, at
/// ⟨M|N⟩ = δ) into the stacked S, A = K + S (h ⊗ 1), B = S (V ⊗ 1) and
/// S₁ (V ⊗ 1) (the module's "The uniform solve"), each `n d × n d`
/// row-major but S₁, row-major `n × n d × n1`, its slab N the stack over
/// M of `Σ_M′ V_M′N S₁^(M,M′)`; `h` is h′ and `v` its eigenvectors
/// ([`frame`]'s), `region` a pair's build, its regrouping and a `d²`
/// temporary. Enqueue-only.
#[allow(
    clippy::too_many_arguments,
    reason = "the pairs, h′ and V, the four stacked matrices, the region and the host ends"
)]
#[track_caller]
pub(super) fn stack<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    pairs: &[&EnergyInputs<'_>],
    (h, v): (&[f64], &[f64]),
    (s_all, a_all, b_all, s1_all): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    region: &mut impl DeviceSliceMut<f64>,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let roots = pairs.len().isqrt();
    let n = counts.act;
    let d = sizes(class, counts).0;
    let n1 = n1(class, n);
    let big = roots * d;
    let made_len: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let on = gpu.stream();
    on.zero(&mut *a_all)?;
    on.zero(&mut *b_all)?;
    if n1 > 0 {
        on.zero(&mut *s1_all)?;
    }

    // Each pair's S, K and S₁ into the stacked S, A = K + S (h ⊗ 1),
    // B = S (V ⊗ 1) and S₁ (V ⊗ 1), the last one row-major
    // `roots × big × n1`, its slab N the stack over M of S₁^(M,N).
    let at = |x: usize, y: usize| Block::of(&[big, big], &[x * d, y * d], &[d, d]);
    let whole = Block::whole(&[d, d]);
    for a in 0..roots {
        for b in 0..roots {
            let pair = pairs[a * roots + b];
            let overlap = if a == b { 1.0 } else { 0.0 };
            let (mut made, mut tail) = split_at_mut(&mut *region, made_len);
            make_pair(gpu, n, class, (pair, overlap), &mut made, &mut tail)?;
            let made = part(&made, 0, made_len);
            let get = |which: Intermediate| intermediate(matrices(class), n, &made, which);
            let (mut s, mut tail) = split_at_mut(&mut tail, d * d);
            let (mut k, mut tail) = split_at_mut(&mut tail, d * d);
            let (mut s1, mut tail) = split_at_mut(&mut tail, d * n1);
            let (mut tmp, mut work) = split_at_mut(&mut tail, d * d);
            let walk = Walk {
                gpu,
                counts,
                inputs: pair,
                host: &mut *host,
                host_info: &mut *host_info,
            };
            walk.regroup(
                class,
                &get,
                true,
                (&mut s, &mut k, &mut s1),
                &mut tmp,
                &mut work,
            )?;
            permute(gpu, 1.0, (&s, &whole), 0.0, (&mut *s_all, &at(a, b)))?;
            permute(gpu, 1.0, (&k, &whole), 1.0, (&mut *a_all, &at(a, b)))?;
            for c in 0..roots {
                let (hbc, vbc) = (h[b * roots + c], v[c * roots + b]);
                if hbc != 0.0 {
                    permute(gpu, hbc, (&s, &whole), 1.0, (&mut *a_all, &at(a, c)))?;
                }
                if vbc != 0.0 {
                    permute(gpu, vbc, (&s, &whole), 1.0, (&mut *b_all, &at(a, c)))?;
                    if n1 > 0 {
                        let to = Block::of(&[roots, big, n1], &[c, a * d, 0], &[1, d, n1]);
                        let from = Block::whole(&[1, d, n1]);
                        permute(gpu, vbc, (&s1, &from), 1.0, (&mut *s1_all, &to))?;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Every root's right-hand side against the span's solve U (`dim × m`
/// column-major, its rows the stack's from `s0 d`, `dim` its rows' count):
/// `T_r = Bᵀ U` over B's column block r and `t1_r = S₁ᵀ U` over S₁'s slab
/// r, the stacked `b_all` and `s1_all` of [`stack`], into `ts` (`d × m`
/// row-major a root, one after another) and `t1s` (`n1 × m` a root).
/// Enqueue-only.
#[track_caller]
pub(super) fn right_sides(
    gpu: &GpuResources,
    class: Class,
    (d, roots): (usize, usize),
    (u, s0, m): (Part<'_, f64>, usize, usize),
    (b_all, s1_all): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (ts, t1s): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let big = roots * d;
    let dim = u.len() / m.max(1);
    let n1 = s1_all.len() / big.max(1) / roots.max(1);
    let (di, mi, dimi, bigi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, dim)?,
        dispatch(class, big)?,
    );
    for r in 0..roots {
        // T_r = Bᵀ U over the span's rows of B's column block r:
        // row-major B's column-major view at (s0 d, r d) is that
        // block's transpose, of leading dimension `big`.
        let from = s0 * d * big + r * d;
        let b = part(b_all, from, b_all.len() - from);
        let mut t = part_mut(ts, r * d * m, d * m);
        gpu.gemm(
            OP_T, OP_T, mi, di, dimi, 1.0, &u, dimi, &b, bigi, 0.0, &mut t, mi,
        )?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let from = (r * big + s0 * d) * n1;
            let s1 = part(s1_all, from, dim * n1);
            let mut t1 = part_mut(t1s, r * n1 * m, n1 * m);
            gpu.gemm(
                OP_T, OP_T, mi, n1i, dimi, 1.0, &u, dimi, &s1, n1i, 0.0, &mut t1, mi,
            )?;
        }
    }
    Ok(())
}

/// h less its mean diagonal, h′, and its eigenframe, `(h′, e, V)`, V
/// column-major `n × n` with column k the eigenvector of `e[k]`:
/// `(diag h′, 1)` when h is diagonal. The shift moves ω and every E_N by
/// the same constant, so ω − E_N does not, and A's S h term rounds at the
/// roots' spread, not at their total energies.
pub(super) fn frame(h: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let shift = (0..n).map(|k| h[k * (n + 1)]).sum::<f64>() / n as f64;
    let h: Vec<f64> = (0..n * n)
        .map(|at| h[at] - if at % (n + 1) == 0 { shift } else { 0.0 })
        .collect();
    let diagonal = (0..n * n).all(|at| at % (n + 1) == 0 || h[at] == 0.0);
    let mut a = h.clone();
    let mut v: Vec<f64> = (0..n * n).map(|_| 0.0).collect();
    if diagonal {
        for k in 0..n {
            v[k * (n + 1)] = 1.0;
        }
    } else {
        jacobi(&mut a, &mut v, n);
    }
    let e = (0..n).map(|k| a[k * (n + 1)]).collect();
    (h, e, v)
}

/// The uniform couplings of `class` over the n × n `pairs` (`pairs[M n +
/// N]` bra M, ket N, every entry given) and the model-space Hamiltonian
/// `h`, n × n symmetric (the module's "The uniform solve"), one solve
/// over every root's span, or with `block` one a ket over its own; each
/// element `(M, N)` C_MN in h's frame, its cut ket N's span's, its U and
/// amplitudes empty. Sijrs's is its SC energy times 1_n. Its scratch and
/// host ends are [`uniform_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`uniform_scratch`]'s,
/// or a contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; `Numerical` naming the class and the state for a failed
/// eigensolve, a stacked metric with no positive eigenvalue, an intruder
/// or a denominator at round-off; an intermediate's, a slab's, a
/// contraction's, a copy's or a gemm's failure.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy's over every pair, h and the switch"
)]
#[track_caller]
pub(super) fn uniform_class<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, block): (&[f64], bool),
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<ClassEnergy>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    uniform_class_each(
        gpu,
        class,
        counts,
        blocks,
        pairs,
        (h, block),
        batch,
        floor,
        host,
        host_info,
        scratch,
        info,
        None,
    )
}

/// [`uniform_class`], each ket's amplitude handed to `each` as the walk
/// forms it, `(U, ket, t, λ, g)`: U the span's solve, `dim × m`
/// column-major, read back through the host end a part at a time, the
/// ket h's eigenframe's ([`frame`]'s V), `t` the tuple over the class's
/// whole extent and `g = y_{ket,tλ} / (ω_λ + Δ_t − e_ket)`, 0 at a mode
/// the poles skip. Its scratch and host ends are [`uniform_scratch`]'s
/// with or without `each`.
///
/// # Errors
/// [`uniform_class`]'s.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    reason = "class_energy's over every pair, h and the switch, and the hand-over; the stack, the solve and the walk in one pass"
)]
#[track_caller]
pub(super) fn uniform_class_each<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, block): (&[f64], bool),
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    mut each: Option<&mut dyn FnMut(&[f64], usize, usize, usize, f64)>,
) -> Result<Vec<ClassEnergy>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let roots = pairs.len().isqrt();
    let first = pairs[0];
    let none = || (0..roots * roots).map(|_| ClassEnergy::none()).collect();
    if class == Class::Sijrs {
        let (own, _) = own_class(
            gpu, class, counts, blocks, first, batch, floor, host, host_info, scratch, info,
        )?;
        let mut out: Vec<ClassEnergy> = none();
        for k in 0..roots {
            out[k * (roots + 1)].energy = own.energy;
        }
        return Ok(out);
    }
    let (d, extent) = sizes(class, counts);
    if tuples(class, counts, extent) == 0 {
        return Ok(none());
    }
    let step = uniform_step(gpu, class, counts, roots, batch, host, scratch)?;
    let (n, nc) = (counts.act, counts.core);
    let n1 = n1(class, n);
    let big = roots * d;
    let (h, e, v) = frame(h, roots);
    let (mut ts, mut rest) = split_at_mut(scratch, roots * d * big);
    let (mut t1s, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (mut s_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut a_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut b_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut s1_all, mut region) = split_at_mut(&mut rest, roots * big * n1);
    let on = gpu.stream();
    let stage = scope!(info, "stack");
    stack(
        gpu,
        class,
        counts,
        pairs,
        (&h, &v),
        (&mut s_all, &mut a_all, &mut b_all, &mut s1_all),
        &mut region,
        (&mut *host, &mut *host_info),
    )?;
    stage.end([on])?;

    // One solve a span, every root's T and t1 against it, then the walk.
    let spans: Vec<(usize, usize)> = if block {
        (0..roots).map(|j| (j, j + 1)).collect()
    } else {
        [(0, roots)].to_vec()
    };
    let mut c = (0..roots * roots).map(|_| 0.0).collect::<Vec<f64>>();
    let mut cuts = (0..roots).map(|_| (0, 0.0, 0.0)).collect::<Vec<_>>();
    let energies = (first.e_core, first.e_virt);
    let sh = shares(class);
    for &(s0, s1g) in &spans {
        let dim = (s1g - s0) * d;
        let of_span = |e: Error| e.with_context(format!("states {s0}..{s1g}"));
        let mut walk = Walk {
            gpu,
            counts,
            inputs: first,
            host: &mut *host,
            host_info: &mut *host_info,
        };
        let sub = (s0 * d * big + s0 * d, big);
        let stage = scope!(info, "solve");
        let solved = walk
            .pencil(class, (&s_all, &a_all, sub), dim, floor, &mut region, info)
            .map_err(of_span)?;
        let m = solved.lambda.len();
        right_sides(
            gpu,
            class,
            (d, roots),
            (part(&region, 0, dim * m), s0, m),
            (&b_all, &s1_all),
            (&mut ts, &mut t1s),
        )?;
        // U read back for the hand-over before the walk takes its place,
        // a host end's length at a time, as a lone state's walk holds its
        // U (`Solved::u`).
        let len = if each.is_some() { dim * m } else { 0 };
        #[allow(
            clippy::disallowed_methods,
            reason = "the span's U, held through the walk only for a caller's hand-over, as a lone state's walk holds its U; sized once, not doubled"
        )]
        let mut u_host: Vec<f64> = Vec::with_capacity(len);
        let chunk = walk.host.as_ref().map_or(1, |e| e.len().max(1));
        for run in chunk_ranges(0..len, chunk) {
            let piece = part(&region, run.start, run.len());
            #[allow(
                clippy::disallowed_methods,
                reason = "into u_host's reserved capacity, never past it"
            )]
            walk.read(&piece, |u| u_host.extend_from_slice(u))?;
        }
        stage.end([on])?;
        let stage = scope!(info, "walk");
        let lambdas: Vec<Vec<f64>> = (0..roots)
            .map(|k| solved.lambda.iter().map(|w| w - e[k]).collect())
            .collect();
        let mut poles: Vec<Poles> = (0..roots).map(|_| Poles::uniform(dim)).collect();
        let td = t_dims(class, n, m);
        let t1d = t1_dims(class, n, m);
        let t_len: usize = td.iter().product();
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            let nb = b1 - b0;
            let count = tuples(class, counts, nb) * m;
            let out = y_dims(class, counts, nb, m);
            let (mut y, mut rest) = split_at_mut(&mut region, roots * sh * count);
            on.zero(&mut y)?;
            for &(block, spec, share, tb) in walked(class) {
                let dims = slab_dims(block, counts, nb);
                let len = dims.iter().product();
                let (mut x, mut work) = split_at_mut(&mut rest, len);
                slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
                let x = part(&x, 0, len);
                for r in 0..roots {
                    let t = part(&ts, r * d * m + tb * (d / 2) * m, t_len);
                    let ops = [(x, &dims[..]), (t, &td[..])];
                    let mut ys = part_mut(&mut y, (r * sh + share) * count, count);
                    einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
                }
            }
            if let Some(spec) = one_body(class) {
                let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
                let (mut h1e_copy, mut work) = split_at_mut(&mut rest, copy);
                let h1e_v = match class {
                    Class::Si => {
                        let from = Block::of(&[n, nc], &[0, b0], &[n, nb]);
                        let to = Block::whole(&[n, nb]);
                        permute(
                            gpu,
                            1.0,
                            (&first.h1e_v_si, &from),
                            0.0,
                            (&mut h1e_copy, &to),
                        )?;
                        part(&h1e_copy, 0, copy)
                    }
                    Class::Sr => part(&first.h1e_v_sr, b0 * n, nb * n),
                    _ => part(&first.h1e_v_sir, b0 * nc, nb * nc),
                };
                for r in 0..roots {
                    let t1 = part(&t1s, r * n1 * m, n1 * m);
                    let ops = [(h1e_v, &h1e_dims[..]), (t1, &t1d[..])];
                    let mut ys = part_mut(&mut y, r * sh * count, count);
                    einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
                }
            }
            let (c, poles, lambdas) = (&mut c, &mut poles, &lambdas);
            let (each, u_host) = (&mut each, &u_host[..]);
            let base = tuples(class, counts, b0);
            walk.read(&part(&y, 0, roots * sh * count), |y| {
                for ket in s0..s1g {
                    let own = &y[ket * sh * count..(ket + 1) * sh * count];
                    let lambda = &lambdas[ket][..];
                    let mut skip = 0.0;
                    let mut hand = each.as_deref_mut().map(|each| {
                        move |t: usize, k: usize, g: f64| each(u_host, ket, base + t, k, g)
                    });
                    finish_over(
                        counts,
                        energies,
                        class,
                        (b0, b1),
                        own,
                        lambda,
                        &mut skip,
                        hand.as_mut()
                            .map(|h| h as &mut dyn FnMut(usize, usize, f64)),
                        None,
                        &mut poles[ket],
                    );
                    for bra in 0..roots {
                        let of = &y[bra * sh * count..bra * sh * count + count];
                        finish_over(
                            counts,
                            energies,
                            class,
                            (b0, b1),
                            own,
                            lambda,
                            &mut skip,
                            None,
                            Some((of, &mut c[bra * roots + ket])),
                            &mut Poles::uniform(dim),
                        );
                    }
                }
            })?;
            b0 = b1;
        }
        stage.end([on])?;
        for ket in s0..s1g {
            poles[ket]
                .check(class, dim)
                .map_err(|e| e.with_context(format!("state {ket}")))?;
            cuts[ket] = (solved.dropped, solved.cut, solved.kept);
        }
    }

    // C = V C′ Vᵀ, C′ the eigenframe's.
    let mut out: Vec<ClassEnergy> = none();
    for i in 0..roots {
        for j in 0..roots {
            let mut sum = 0.0;
            for a in 0..roots {
                for b in 0..roots {
                    sum += v[a * roots + i] * c[a * roots + b] * v[b * roots + j];
                }
            }
            let (dropped, cut, kept) = cuts[j];
            out[i * roots + j] = ClassEnergy {
                energy: sum,
                dropped,
                cut,
                kept,
                u: Vec::new(),
                g: Vec::new(),
            };
        }
    }
    Ok(out)
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// The stacked pencil's solve (the module's "The uniform solve"): the
    /// `dim × dim` block at `from` of the stacked `s` and `a`, of leading
    /// dimension `ld`, symmetrized, S cut at `max(1e-13, 100 ε √dim,
    /// floor)` of its largest eigenvalue, `A′ = Xᵀ A X = W ω Wᵀ` and
    /// `U = X W`, left `dim × m` column-major at the head of `region`,
    /// which takes three `dim²` matrices, three vectors and syevd's work;
    /// ω, ascending, and the cut read back, U not.
    #[track_caller]
    pub(super) fn pencil(
        &mut self,
        class: Class,
        (s, a, (from, ld)): (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            (usize, usize),
        ),
        dim: usize,
        floor: f64,
        region: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Solved> {
        let gpu = self.gpu;
        let (di, ldi) = (dispatch(class, dim)?, dispatch(class, ld)?);
        let d2 = dim * dim;
        let (mut v, mut rest) = split_at_mut(region, d2);
        let (mut a_sym, mut rest) = split_at_mut(&mut rest, d2);
        let (mut x, mut rest) = split_at_mut(&mut rest, d2);
        let (mut sigma, mut rest) = split_at_mut(&mut rest, dim);
        let (mut omega, mut rest) = split_at_mut(&mut rest, dim);
        let (mut inv, mut work) = split_at_mut(&mut rest, dim);

        // Read in place: the block's column-major view at `ld` is its
        // transpose, which the symmetrization does not see. A `geam`, not
        // `fb_recipes::symmetrize`: the block's leading dimension is `ld`.
        let s = part(s, from, s.len() - from);
        let a = part(a, from, a.len() - from);
        gpu.geam(OP_N, OP_T, di, di, 0.5, &s, ldi, 0.5, &s, ldi, &mut v, di)?;
        gpu.geam(
            OP_N, OP_T, di, di, 0.5, &a, ldi, 0.5, &a, ldi, &mut a_sym, di,
        )?;

        self.eigensolve(class, dim, &mut v, &mut sigma, &mut work, info)?;
        let sigma = self.eigen(class, "stacked metric", &sigma, info)?;
        let s_max = sigma[dim - 1];
        if s_max.is_nan() || s_max <= 0.0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its stacked metric has no positive eigenvalue (the \
                 largest is {s_max:e})"
            )));
        }
        let cut = relative_cut(dim, floor) * s_max;
        let dropped = sigma.iter().take_while(|&&e| e <= cut).count();
        let m = dim - dropped;
        if m == 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its cut at {cut:e} drops every mode of its stacked metric"
            )));
        }
        let mi = dispatch(class, m)?;
        let kept = &sigma[dropped..];
        let mut inv = part_mut(&mut inv, 0, m);
        self.put(&mut inv, kept.iter().map(|e| 1.0 / e.sqrt()))?;
        let v_kept = part(&v, dropped * dim, dim * m);
        // Not `Eigensolver::inverse_root`: its cut and its σ^−½ are the
        // host's, from the eigenvalues already read.
        gpu.dgmm(RIGHT, di, mi, &v_kept, di, &inv, &mut x, di)?;
        // A X over the eigenvectors, then A′ = W over A's symmetrization,
        // then U over A X; not `fb_recipes::congruence`, whose out cannot
        // be A's own storage.
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &a_sym, di, &x, di, 0.0, &mut v, di,
        )?;
        let mut w = part_mut(&mut a_sym, 0, m * m);
        gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &x, di, &v, di, 0.0, &mut w, mi)?;
        let mut omega = part_mut(&mut omega, 0, m);
        self.eigensolve(class, m, &mut w, &mut omega, &mut work, info)?;
        gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &x, di, &w, mi, 0.0, &mut v, di)?;
        let omega = self.eigen(class, "stacked pencil over the kept metric", &omega, info)?;
        Ok(Solved {
            lambda: omega,
            dropped,
            cut: if dropped > 0 {
                sigma[dropped - 1] / s_max
            } else {
                0.0
            },
            kept: sigma[dropped] / s_max,
            u: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Class, Counts, Poles, couple, finish_over, sizes, tuples};

    /// The coupling summed inside the ket's walk is the one a
    /// transition entry's walk sums against the ket's held amplitudes
    /// (`couple`), at 1e-12 relative, for every class with tuples: Sijr's
    /// and Srsi's partner amplitudes formed from the ket's own rows and
    /// Srsi's exchange rows, which the held ones were.
    #[test]
    fn a_coupling_in_the_kets_walk_is_the_one_against_its_held_amplitudes() {
        let counts = Counts {
            aux: 0,
            core: 3,
            act: 2,
            virt: 2,
        };
        let (nc, nv) = (counts.core, counts.virt);
        let (ec, ev) = ([-1.3, -0.6, -0.2], [0.3, 0.9]);
        let lambda = [0.45, 0.7, 1.8];
        let m = lambda.len();
        let value = |k: usize, salt: f64| ((k as f64 + 1.0) * salt).sin() * 1e-2;
        for class in Class::ALL.into_iter().filter(|&c| c != Class::Sijrs) {
            let extent = sizes(class, &counts).1;
            let rows = tuples(class, &counts, extent) * m;
            let mut y: Vec<f64> = (0..rows).map(|k| value(k, 0.37)).collect();
            if class == Class::Srsi {
                // The exchange rows: at (r, s, i), the direct row of (s, r, i).
                let exchange: Vec<f64> = (0..rows)
                    .map(|at| {
                        let (t, k) = (at / m, at % m);
                        let (r, s, i) = (t / (nv * nc), (t / nc) % nv, t % nc);
                        y[((s * nv + r) * nc + i) * m + k]
                    })
                    .collect();
                y.extend(exchange);
            }
            let bra: Vec<f64> = (0..rows).map(|k| value(k, 0.91)).collect();
            let at = (0, extent);
            let e = (&ec[..], &ev[..]);
            let (mut energy, mut g, mut poles) = (0.0, Vec::new(), Poles::new());
            let mut push = |_: usize, _: usize, v: f64| g.push(v);
            let mut coupled = 0.0;
            let with = Some((&bra[..], &mut coupled));
            finish_over(
                &counts,
                e,
                class,
                at,
                &y,
                &lambda,
                &mut energy,
                Some(&mut push),
                with,
                &mut poles,
            );
            let want = couple(&counts, class, at, &bra, m, &g);
            assert!(
                (coupled - want).abs() <= 1e-12 * want.abs(),
                "{class:?}: {coupled:e} in the walk against {want:e}"
            );
        }
    }

    /// PC's smallest denominator: the poles' nearest
    /// after the finish equals a host recomputation of `min |λ_k + Δ_t|`
    /// over every tuple and kept mode, at 1e-12 relative, of Sir (Δ =
    /// ε_r − ε_i) and Sijr (Δ = ε_r − ε_j − ε_i, every ordered pair), some
    /// denominators negative; a NaN one is kept.
    #[test]
    fn the_smallest_denominator_is_the_poles_nearest() {
        let counts = Counts {
            aux: 0,
            core: 3,
            act: 2,
            virt: 2,
        };
        let (ec, ev) = ([-1.3, -0.6, -0.2], [0.3, 0.9]);
        let lambda = [-0.45, 0.2, 0.8, 1.7];
        let m = lambda.len();
        for (class, tuples) in [(Class::Sir, 2 * 3), (Class::Sijr, 2 * 3 * 3)] {
            let y: Vec<f64> = (0..tuples * m).map(|t| 1e-3 * (t as f64 + 1.0)).collect();
            let (mut energy, mut g, mut poles) = (0.0, Vec::new(), Poles::new());
            let at = (0, counts.virt);
            let (e, l) = ((&ec[..], &ev[..]), &lambda[..]);
            let mut push = |_: usize, _: usize, v: f64| g.push(v);
            finish_over(
                &counts,
                e,
                class,
                at,
                &y,
                l,
                &mut energy,
                Some(&mut push),
                None,
                &mut poles,
            );
            let mut want = f64::INFINITY;
            for e_r in ev {
                for (j, e_j) in ec.iter().enumerate() {
                    for e_i in ec {
                        let delta = match class {
                            Class::Sir if j == 0 => e_r - e_i,
                            Class::Sir => continue,
                            _ => e_r - e_j - e_i,
                        };
                        for l in lambda {
                            want = want.min((l + delta).abs());
                        }
                    }
                }
            }
            let got = poles.nearest();
            assert!(
                (got - want).abs() < 1e-12 * want,
                "{class:?} {got} against {want}"
            );
        }
        let mut poles = Poles::new();
        assert_eq!(poles.nearest(), f64::INFINITY);
        poles.add(f64::NAN, 0.0);
        poles.add(0.5, 0.1);
        assert!(poles.nearest().is_nan());
    }

    /// `test_frame.py`'s pole case: a ket whose mode 0 has a numerator of
    /// zero (one tuple's at 1e-17, round-off), that mode's `λ_0 + Δ_t`
    /// exactly zero at some tuple, of Sir and of Sijr (both orders of its
    /// pair at the pole): a state's own poles refuse it, the uniform walk's
    /// pass it, and its coupling to a live bra is the one with mode 0
    /// removed, at 1e-13 relative.
    #[test]
    fn a_dead_mode_on_a_kets_pole_is_skipped_and_couples_nothing() {
        let counts = Counts {
            aux: 0,
            core: 3,
            act: 2,
            virt: 2,
        };
        let e = (&[-1.25, -0.5, -0.25][..], &[0.25, 1.0][..]);
        let dim = 12;
        // Sir's (r, i) = (0, 1), Δ = 0.75; Sijr's (0, 1, 2) and (0, 2, 1), Δ = 1.
        for (class, pole, at) in [(Class::Sir, -0.75, 1), (Class::Sijr, -1.0, 5)] {
            let lambda = [pole, 0.5, 2.0];
            let m = lambda.len();
            let rows = tuples(class, &counts, counts.virt);
            let value = |k: usize, salt: f64| ((k as f64 + 1.0) * salt).sin() * 1e-2;
            let mut ket: Vec<f64> = (0..rows * m).map(|k| value(k, 0.37)).collect();
            for t in 0..rows {
                ket[t * m] = 0.0;
            }
            ket[at * m] = 1e-17;
            let bra: Vec<f64> = (0..rows * m).map(|k| value(k, 0.91)).collect();
            let walk = |y: &[f64], b: &[f64], l: &[f64], poles: &mut Poles| {
                let (mut energy, mut coupled) = (0.0, 0.0);
                let with = Some((b, &mut coupled));
                let span = (0, counts.virt);
                finish_over(
                    &counts,
                    e,
                    class,
                    span,
                    y,
                    l,
                    &mut energy,
                    None,
                    with,
                    poles,
                );
                coupled
            };
            let mut own = Poles::new();
            walk(&ket, &bra, &lambda, &mut own);
            assert!(own.check(class, dim).is_err(), "{class:?}: not refused");
            let mut uniform = Poles::uniform(dim);
            let got = walk(&ket, &bra, &lambda, &mut uniform);
            uniform
                .check(class, dim)
                .unwrap_or_else(|e| panic!("{class:?}: refused, {e}"));
            let drop =
                |y: &[f64]| -> Vec<f64> { y.chunks(m).flat_map(|row| row[1..].to_vec()).collect() };
            let want = walk(&drop(&ket), &drop(&bra), &lambda[1..], &mut Poles::new());
            assert!(
                (got - want).abs() <= 1e-13 * want.abs(),
                "{class:?}: {got:e} with the skip against {want:e} without the mode"
            );
        }
    }
}
