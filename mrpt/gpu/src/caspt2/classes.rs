//! Computes the eight CASPT2 classes (`docs/caspt2.md`, "The classes").
//!
//! The module builds each one's metric S and Fock block A
//! ([`class_block`]), its uncoupled energy and amplitudes
//! ([`class_energy`]), and the paired classes' ± coordinates ([`paired`]),
//! over a state's [`Inputs`].
//!
//! **S, b and the walk are PC-NEVPT2's** (`class_solve`, "The solve"): the
//! metric's intermediates by `crate::intermediates::make`, its regrouping,
//! cut and eigenbasis by PC's solve, and the right-hand side walked over
//! the external slabs a batch at a time into `y_t = Tᵀ x_t + t1ᵀ h1_t`
//! and finished by PC's finish, so a class's basis, its tuples' order and
//! its weights (Sijr's and Srsi's `2 direct − exchange`, Srs's and Sij's
//! ½) are PC's. Only K changes: the solve reads A in its place. The
//! oracle's metric at a tuple of distinct external indices, its direct
//! block S_d, is 2 S for Sijr and Srsi, 4 for Sijrs and S for the rest
//! ("The ± coordinates" has the exchange blocks). The one-body rows h1_t of Sr, Si and Sir are PC's
//! `h1e_v_*` out of [`Inputs::inactive`]: F^I's virtual–active block less
//! `Σ_b (rb|ba)` over B_va and B_aa, and its active–core and virtual–core
//! blocks.
//!
//! **A** (`docs/caspt2.md`, "The classes") is S's RDM expression with
//! each `⟨X⟩` replaced by `⟨X F⟩` and each constant by E0^act, less
//! E0^act S, plus the label dressing. The expression is linear in its
//! constant and its RDMs, so the first two terms are one evaluation of it
//! at the constant 0 over the connected RDMs
//!
//! ```text
//! d1′ = dm2f − E0^act dm1,   d2′ = dm3f − E0^act dm2
//! ```
//!
//! which is `make_transition` of S's intermediates at overlap 0 (its rows
//! of δ alone scaled by the overlap), d1′ and d2′ in place of dm1 and dm2;
//! Sr's, Si's and Sir's S has no row of δ alone, and theirs is PC's
//! regrouping of S over d1′, d2′ and
//!
//! ```text
//! d3′ = dm4f − E0^act dm3
//! ```
//!
//! The dressing `Σ_λ s_λ Σ_w f_{q_λ w} S_{P, Q[q_λ → w]}` acts on Ω_Q's
//! active labels, S's column indices: created into (+1) by Sijr's one
//! and Sij's two, annihilated from (−1) by Srsi's one and Srs's two. PC's
//! column `(a, b, c)` of Sr is `E_rb E_ac`, of Si `E_bi E_ac`, so their
//! signs are `(+, −, −)` and `(+, +, −)`; Sir's `(a, b)` in either block
//! is `E_ri E_ab` or `E_ai E_rb`, `(+, −)`. Each label is one gemm over S
//! against f_tu, the last plain and any other a strided batch over the
//! columns before it. A is left unsymmetrized; the solve symmetrizes it.
//! Sir's A keeps S's block pattern, `[2 Z, −Z; −Z, W]`, so PC's solve
//! reads Z and W where it reads a12 and a13. Sijrs has no active label: S
//! is 1 a function, A is 0, and its energy is SC's over the canonical
//! orbital energies.
//!
//! **The denominators** are `λ_k + Δ_t`, λ A's eigenvalues over S's kept
//! range and Δ_t the tuple's virtual less its core orbital energies, the
//! canonical ones of [`Inputs::canonical`]. The cut is PC's,
//! `max(1e-13, 100 ε √d)` of S's largest eigenvalue, or a solve's floor.
//! At an IPEA ε ≠ 0, A carries [`super::ipea`]'s term before the solve,
//! Sir's on the solve's K, whose regrouping from Z and W cannot hold it,
//! and the cut is OpenMolcas's (`class_solve::Cut::Scaled`;
//! `docs/caspt2.md`, "IPEA"): on S of Si, Sr, Sir, Sijr and Srsi (whose ± blocks, S and
//! 3 S, scale alike), and on each of Srs's and Sij's ± blocks over its
//! distinct functions, their per-tuple S keeping PC's.
//!
//! **Over a core-excited reference** the functions that refill the core
//! are struck (`docs/caspt2.md`, "The classes"; [`super::Refilling`]):
//! their rows and columns of S and A are 0, and the solve, which reads its
//! metric from the intermediates, projects them
//! (`class_solve::Cut::Projected`, or a multiplicity of 0 at the scaled cut), so their rows of U are 0 and,
//! through U, b and both sides of every coupling have none of them.
//!
//! # The ± coordinates
//!
//! **PC's per-tuple coordinates** are a class's [`ClassEnergy::g`]: m a
//! tuple over U's columns, the tuples in PC's order, Sijr's `(r, j, i)`
//! (the function `E_ti E_rj`), Srsi's `(r, s, i)`, Srs's `(r, s)`, Sij's
//! `(i, j)` and Sir's `(r, i)` over its basis `(κ, t, u)`; Sijrs's, which
//! has no U, `(i, r, j, s)`, the slab's order, m = 1. Its functions are
//! the oracle's `Ω_t U` (Sijrs's `E_ri E_sj`), and the uncoupled first
//! order is `−Σ_t g_t Ω_t U`, Srs's and Sij's `−½ Σ_t g_t Ω_t U`. Their
//! metric is over-complete: a tuple t and its exchange partner t′ (the
//! like pair swapped: Sijr's `(r, i, j)`, Srsi's `(s, r, i)`, Srs's
//! `(s, r)`, Sij's `(j, i)`, Sijrs's `(i, s, j, r)`) overlap by
//!
//! ```text
//! ⟨Ω_t | Ω_t⟩ = S_d,   ⟨Ω_t | Ω_t′⟩ = S_x,   ⟨Ω_t | Ω_t⟩ = S_d + S_x at t = t′
//! Sijr, Srsi:  S_d = 2 S,  S_x = −S          Sijrs:  S_d = 4,  S_x = −2
//! Srs, Sij:    S_d = S,    S_x = S P         P the swap of the two active labels
//! ```
//!
//! and Sijrs's `E_ri E_sj = E_sj E_ri`, so `(j, s, i, r)` is `(i, r, j, s)`
//! again.
//!
//! **The ± blocks** ([`Paired`]): over each like pair p ≤ q of the
//! tuple, the + block, and over p < q the − block, of the functions
//! `(Ω_t ± Ω_t′) / √2` (`Ω_t` alone where t = t′), whose metric is
//! `S_± = S_d ± S_x`, solved as PC's solve with S_± and A_± in S's and
//! A's place: `U_±ᵀ S_± U_± = 1` on S_±'s kept range, H0 − E0 there
//! `λ_k + Δ`. Sijr's and Srsi's S_± are S and 3 S, so U_± is PC's U over
//! `√(1, 3)` and λ PC's; Srs's and Sij's are `S (1 ± P)`, each its own
//! solve over the walk's scratch, cut at `max(1e-13, 100 ε √d)` of the
//! larger of the two blocks' largest eigenvalues, `2 σ_max(S)`, which is
//! PC's cut of S; Sijrs's are 2 and 6 at p < q on both pairs, and it has
//! no U. The pairs run in the per-tuple order of their first tuple
//! (Sijr's `(r, p ≤ q)`, Srsi's `(r ≤ s, i)`, Srs's `(r ≤ s)`, Sij's
//! `(i ≤ j)`, Sijrs's `(i ≤ j)` outer and `(r ≤ s)` inner), each
//! block's `m_±` modes a pair, the + block then the −.
//!
//! **T** maps ± coordinates z to per-tuple ones, the same function:
//! `y_t = c K_± z`, `K_± = Uᵀ S U_±`, c = `1/√2` at the pair's first tuple
//! and `±1/√2` at its partner, 1 at t = t′; Sijrs's `c` at each of
//! `(i, r, j, s)`, `(j, s, i, r)`, `(i, s, j, r)` and `(j, r, i, s)` is
//! `¼ 2^(−δ/2)` for the + block (δ the pair's diagonals, i = j and r = s)
//! and `±1/(4√3)` for the −. So a per-tuple covariant (`⟨Ω_t U| ·⟩`) is the
//! ± one by Tᵀ, and a per-tuple σ wraps as `σ_± = Tᵀ σ T`
//! ([`Paired::to_tuples`], [`Paired::to_pm`]). The ± amplitudes are
//! `g_± = Tᵀ c_t / (λ_k + Δ)` over PC's covariant right-hand side `c_t`:
//! `y_t = g_t (λ_k + Δ_t)` for Srs and Sij, `2 y_t − y_t′` for Sijr and
//! Srsi; Sijrs's `b_+ = 2^(−δ/2) (g_irjs + g_isjr)` and
//! `b_− = √3 (g_irjs − g_isjr)` over its slab. The uncoupled energy
//! `−Σ (λ_k + Δ) g_±²` is PC's, the same terms reassociated.

mod block;
mod energy;
mod layout;
mod metric;
mod pairs;

pub use self::block::class_block;
pub(crate) use self::block::fill_rows;
pub(super) use self::block::{delta_up, one_body_rows, read_front, regroup, rows_of};
pub(crate) use self::energy::{Held, Level, run};
pub use self::energy::{class_energy, shifted_class_energy};
pub use self::layout::{block_scratch, class_scratch};
pub(super) use self::layout::{
    build_len, empty, labels, made_len, reads_dm3, reads_dm4f, rows_block,
};
pub(crate) use self::layout::{front_len, rows_len, rows_scratch, zeros_len};
pub(super) use self::metric::{Metric, none_struck};
pub(crate) use self::pairs::{OrbitalEnergies, paired_shifted, pairs_up, tuple_delta};
pub use self::pairs::{Paired, paired};
pub(super) use self::pairs::{exchanged, tuple_orbitals};
#[cfg(doc)]
use super::Inputs;
use super::ipea;
#[cfg(doc)]
use crate::class_solve::ClassEnergy;
