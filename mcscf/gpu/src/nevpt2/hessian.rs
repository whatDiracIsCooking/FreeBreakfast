//! The NEVPT2 Hessian's own parts, for the steps to assemble
//! (`docs/nevpt2_hessian.md`, "The single-state assembly", "The QD
//! Hessian"): the port of the
//! crate half of `cpp-final:src/hessian/df_sc_nevpt2.cpp`'s assembly and its
//! README's "The SC-NEVPT2 Hessian" ("E_corr + Φ: what the HVP leaves", "The κ_oo
//! rows", "Coordinates, and the empty perturbers", "Mixing inactive
//! pairs"). Each part is over any adjoint (h̄, Λ) and source term X, so the
//! QD Lagrangian's serves as well; and of
//! `cpp-final:src/hessian/df_qd_eigenvector_response.cpp`'s closed forms,
//! a QD state's term (ii).
//!
//! # Coordinates
//!
//! The Hessian is in k coordinates q_i = Σ_x Q_ix R_x ([`Coordinates`]:
//! orthonormal rows, k at most the Cartesians', the Cartesian ones when
//! none), every bilinear part Q P Qᵀ ([`Coordinates::to_coordinates`]),
//! reported in Cartesians as Qᵀ H Q ([`Coordinates::to_cartesian`]: over
//! the rows' span where they are fewer), and the product along each
//! coordinate's own t_i = Σ_x Q_ix t_x. That is not bookkeeping: an empty
//! SC perturber a direction populates takes the ray's limit at that
//! direction's η, so the product is not linear in the direction there.
//! [`accumulate`] takes the tangents' chunks of Cartesian coordinates
//! (`hessian_tangents::tangents`' stacks) into the coordinates' stacks.
//!
//! # Σ ⟨t_A, product(t_B)⟩ and the partnered pairs
//!
//! [`sc_product_terms`] runs [`sc_hessian_product`] along every
//! coordinate's t, pairs each product with every t_i (three gemvs: h̄'s,
//! Λ's and y's), and reads each direction's [`EmptyReport`]. A coordinate
//! **breaks the symmetry** when it populates an empty perturber against
//! the **largest** population scale over the coordinates, not its own
//! ([`breaking_pairs`]): the rows are orthonormal, so every coordinate has
//! one size, and one that moves nothing (a rigid translation) has a
//! round-off scale against which round-off populates everything. Every
//! pair of breaking coordinates is taken again as each other's partners
//! (the ray's limit at the pair's mean η, element (i, j) from the product
//! along t_j partnered by t_i). A pair the walk refuses (its weighted ρ_τ
//! past 1e-6) is collected, and when any is the call is `Numerical`,
//! naming every refused pair: refused, never reported.
//!
//! # The rotation cross terms and the κ_oo rows
//!
//! Write N for the functional, I = (h_MO, B_MO) and O(M, κ) = κᵀ M + M κ.
//! Along the one path C(R) exp(K), K = κ_nr + κ_oo, the product leaves
//!
//! ```text
//! τκ_AB = ⟨N_I, O(I^A, κ^B) + O(I^B, κ^A)⟩
//! κκ_AB = ⟨N_I, ½ O(O(I, κ^A), κ^B) + (A ↔ B)⟩
//! ```
//!
//! For symmetric M, h̄ and Λ, ⟨N_I, O(M, κ)⟩ = ⟨κ, X(M)⟩ with
//! X(M) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q), X_N = X(I) the source term. Per
//! coordinate: X(t_A) from t's ḣ and Ḃ; Y_A = X(O(I, κ^A)) =
//! κᵀ X_N + 2 h κ h̄ + 2 Σ_Q B_Q κ Λ_Q; and X(I^A) = X(t_A) − Y_A. Then
//!
//! ```text
//! τκ_AB = ⟨κ^B, X(I^A)⟩ + ⟨κ^A, X(I^B)⟩      κκ_AB = ½ (⟨κ^B, Y_A⟩ + ⟨κ^A, Y_B⟩)
//! κ_oo row_AB = ½ (⟨κ_oo^B, [X_N, κ_nr^A]⟩ + ⟨κ_oo^A, [X_N, κ_nr^B]⟩)
//! ```
//!
//! κ the total, each a Gram matrix of `n_mo²` stacks ([`rotation_terms`]).
//! The κ_oo rows are Z · g's, by BCH's term on the mixed pairs and the
//! Z-vector equation; E_cas's are zero at the converged CASSCF, and N's own
//! κ_oo terms are in t's κ, so the product, τκ and κκ carry them. Each is
//! symmetric by construction.
//!
//! # Mixing inactive pairs
//!
//! SC-NEVPT2 is not invariant to rotations among the core or among the
//! virtual orbitals, and its energy is not smooth where a displacement
//! mixes a near-degenerate inactive pair. A pair's 2 × 2 block
//! [[ε_p, F t], [F t, ε_q]] has the half-width t_mix = g / 2|F| =
//! 1 / 2|κ_oo,pq| of its avoided crossing. [`mixing_step`] refuses a
//! coordinate with t_mix under [`MIX_STEP`], `Numerical`, naming the
//! coordinate, its pair, the gap and t_mix, and saying "use PC-NEVPT2":
//! closer than that the surface switches branch inside a vibrational or
//! finite-difference step, and one analytic Hessian does not represent it.
//! It reads κ_oo = κ − κ_nr and ε, before the product.
//!
//! # A degenerate inactive pair
//!
//! PC is invariant to a rotation within the core or within the virtuals,
//! so where `hessian_tangents`' rule leaves a pair P = (p, q) under the
//! gap floor unrotated (κ_oo^x_pq = 0) the energy along the path is the
//! functional N, which reads f's diagonal alone, plus the Taylor terms of
//! the resolvent Ẽ in the pair's off-diagonal δ_P = f_pq
//! (`docs/nevpt2_hessian.md`, "A degenerate inactive pair"):
//!
//! ```text
//! H_ij += Σ_P (φ^P_i K^P_j + φ^P_j K^P_i) + Σ_PP' M_PP' φ^P_i φ^P'_j
//! φ^P_i = f^(i)_pq      K^P_j = ∂_t_j (∂Ẽ/∂δ_P) at fixed δ      M_PP' = ∂²Ẽ/∂δ_P ∂δ_P'
//! ```
//!
//! [`degenerate_terms`] reads each term by PC's product at z = 0 in a
//! basis C U turned within the pair, the point (Uᵀ h U, Uᵀ B_Q U), along
//! the h direction +1 at p′p′ and −1 at q′q′, a unit step in the pair's
//! split d′ = d cos 2θ + δ sin 2θ there, d = (f_pp − f_qq) / 2: by π/4 it
//! reads M_PP from the split of h̄'s change, and paired with each t_j
//! turned back (U · Uᵀ on h̄ and on each Λ_Q) G^P_j = K^P_j − M^dP d^P_j +
//! M_PP φ^P_j, d^P_j the split's change; by π/8 and 0 the splits give
//! M^dP = ∂²Ẽ/∂δ_P ∂d_P. Disjoint pairs' M_PP' are the split of P′ along
//! P's in a basis turning both by π/4; two sharing an orbital s, P = (a,
//! s) and P′ = (s, b), take the polarization (Y·Y − M_PP − M_P′P′) / 2 of
//! Y = δ_P + δ_P′, read along Y in the basis that diagonalizes it within
//! (a, s, b). Nothing divides by the gap: the terms are exact at a
//! degenerate pair and O(gap) off one. The pairs are the tangents' PC
//! rule's, every pair under its 1e-4 Eh reach and every pair of a cluster
//! they chain together ([`super::hessian_tangents::taken_pairs`]);
//! [`degenerate_pairs`] gathers their records, [`clusters`] the orbitals
//! each cluster joins, and a cluster past
//! [`super::hessian_tangents::CLUSTER`] orbitals, which only pairs under
//! the 1e-6 Eh floor still join after the fallback to disjoint pairs, is
//! refused. Each turned basis's E_corr against the canonical one is
//! reported, round-off where PC is invariant. At a QD state every H_eff
//! element is such a resolvent in f^SA's blocks, so the same readings of
//! the QD product at term (i)'s W take the pair in tr(W H_eff) (#4215).
//! At dynamic weights t_j carries the weight slot ẇ^j, whose share of
//! f^SA's tangent φ^P_j and d^P_j already hold, so each π/4 reading's
//! G^P_j gains ⟨ẇ^j, ṗ⟩, ṗ = ∂p/∂δ_P the reading's own weight row (#4275).
//!
//! # Dynamic weights
//!
//! With `[casscf] dynamic_weights_beta` term (i) is eq. `hess` over the
//! augmented parameters, the weights among them under ω = w(E), and what
//! that adds past the fixed-weight pieces (`docs/nevpt2_hessian.md`,
//! "Dynamic weights": the second derivative) is two rank-`nroots`
//! corrections over per-root scalars and covectors, the weights' slot
//! ẇ^x = W′ dE/dx of each t_x
//! ([`super::hessian_tangents::weight_tangents`]) among them:
//!
//! ```text
//! dynamic_first   H′_xy = Σ_r (ẇ^x_r D_y a_r + ẇ^y_r D_x a_r) + Σ_r ẇ^x_r Ṅ_r(t_y)
//! dynamic_second  H″_xy = Σ_rst W″_rst (a_r + p_r) dE_s/dx dE_t/dy
//! ```
//!
//! a_r = z·g_r, p_r = N_r = ∂(E\[W\] + Φ^SA)/∂w_r and Ṅ(t_y) its tangent
//! along t_y, the QD product's weight row. [`dynamic_first`] is the W′
//! cross terms of zᵀ Σ_r ω_r g_r and Ẽ's weight row ⟨ẇ^x, Ṅ(t_y)⟩, taken
//! once; [`dynamic_second`] the W″ terms of the multipliers' and of
//! Σ_r N_r ẅ_r. ẅ's W′ part is not here: it joins the mix
//! v = ρ + q + u, at which the steps run E_ρ's three places. ẇ's and H″'s
//! calls refuse a converged weight under
//! [`super::hessian_tangents::WEIGHT_FLOOR`], naming β; at fixed weights
//! (no β) ẇ is 0 and neither correction adds anything. New: the C++ tree
//! had no dynamically weighted NEVPT2 Hessian.
//!
//! # Term (ii)
//!
//! A QD state P's Hessian is term (i), eq. `hess` at W^P, plus term (ii)
//! from the couplings h_PQ = R_Pᵀ (dH_eff/dq) R_Q (`docs/nevpt2_hessian.md`,
//! "The QD Hessian"; `nevpt2.tex` Eqs. `qd-hess`, `qd-dR`, `qd-sum`):
//!
//! ```text
//! term_P,ij = 2 Σ_{Q≠P} h_PQ,i h_PQ,j / (E_P − E_Q)
//! dR_P/dq_i = Σ_{Q≠P} R_Q h_PQ,i / (E_P − E_Q)        R_Pᵀ dR_P = 0
//! ```
//!
//! h_QP = h_PQ, since W^PQ is symmetric, so each pair's term enters
//! term_P and term_Q with opposite signs and Σ_P term_P = 0 term by term:
//! [`eigenvector_response`] reports that sum's largest element, a check
//! of the construction and never gated. It takes the couplings in
//! whatever coordinates the caller's are; their passes are the step's.
//! Two QD states under the root-gap floor, 1e-8 Eh, apart are refused,
//! `Numerical` naming both: term (ii) divides by their gap, and a
//! symmetry-degenerate E_P has no Hessian of this form.
//!
//! | C++ (`free_breakfast::hessian`) | Here |
//! |---|---|
//! | `df_qd_eigenvector_response`'s gap check and closed forms | [`eigenvector_response`], [`EigenvectorResponse`] |
//! | the coordinates' checks and `to_coordinates` | [`Coordinates`] |
//! | `accumulate` over `df_nevpt2_tangents`' chunks | [`accumulate`] |
//! | step 4, the product and the pairs, `pair_with` | [`sc_product_terms`], [`breaking_pairs`] |
//! | step 7, `x_of`, the Gram matrices | [`rotation_terms`] |
//! | the mixing check, `kScNevpt2MixStep` | [`mixing_step`], [`MIX_STEP`] |
//! | `kScNevpt2OrthonormalTolerance` | the module's private constant |
//! | `df_pc_nevpt2`'s step 4b, `degenerate_pair_blocks` | [`degenerate_pairs`], [`clusters`] |
//! | `degenerate_pair_part`, `DegeneratePairPart`, `kPcNevpt2PairTurn`, `kPcNevpt2PairHalfTurn` | [`degenerate_terms`], [`DegenerateTerms`], its private turns |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use fb_core_gpu::turn_read;

use super::adjoint::{Functional, read};
use super::hessian_product::{
    pc_hessian_product, product_len, qd_pc_hessian_product, sc_hessian_product,
    sc_hessian_product_scratch,
};
use super::hessian_tangents::{CLUSTER, Degenerate, weight_floor};
use super::pc_adjoint::HeldPool;
use super::sc::Batch;
use super::sc_hvp::{EmptyReport, POPULATED};
use crate::dynamic_weights::DynamicWeights;
use crate::root_rotation::GAP_FLOOR as ROOT_GAP_FLOOR;
use crate::{OP_N, OP_T};

/// The coordinates' rows are orthonormal to this (Q Qᵀ = 1), so that
/// Q H Qᵀ is the Hessian in them.
const ORTHONORMAL: f64 = 1e-10;

/// The displacement, in bohr along a coordinate, within which a canonical
/// inactive pair may not mix (t_mix = 1 / 2|κ_oo|, the module's "Mixing
/// inactive pairs"): `cpp-final`'s `kScNevpt2MixStep`, #817's convention.
pub const MIX_STEP: f64 = 1e-3;

/// k coordinates q_i = Σ_x Q_ix R_x over `n_x` Cartesian ones, their rows
/// orthonormal (the module's "Coordinates").
///
/// ```
/// use fb_mcscf::nevpt2::hessian::Coordinates;
///
/// let c = Coordinates::cartesian(3);
/// assert_eq!(c.k(), 3);
/// let s = std::f64::consts::FRAC_1_SQRT_2;
/// let q = Coordinates::new(vec![s, s, 0.0, s, -s, 0.0], 3).unwrap();
/// // Q P Qᵀ of the identity is the identity.
/// let p = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
/// let h = q.to_coordinates(&p);
/// assert!((h[0] - 1.0).abs() < 1e-15 && h[1].abs() < 1e-15 && (h[3] - 1.0).abs() < 1e-15);
/// assert!(Coordinates::new(vec![1.0, 1.0, 0.0], 3).is_err());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Coordinates {
    rows: Vec<f64>,
    n_x: usize,
}

impl Coordinates {
    /// The `n_x` Cartesian coordinates, Q the identity.
    #[must_use]
    pub fn cartesian(n_x: usize) -> Coordinates {
        #[allow(clippy::disallowed_methods, reason = "Q, n_x² doubles on the host")]
        let rows = (0..n_x * n_x)
            .map(|k| f64::from(u8::from(k / n_x == k % n_x)))
            .collect();
        Coordinates { rows, n_x }
    }

    /// The coordinates whose rows are `rows`, row i at `i n_x`.
    ///
    /// # Errors
    /// `InvalidConfig` for rows that are not whole rows of `n_x`, none, or
    /// not orthonormal within 1e-10, naming the pair.
    pub fn new(rows: Vec<f64>, n_x: usize) -> Result<Coordinates> {
        if n_x == 0 || rows.is_empty() || !rows.len().is_multiple_of(n_x) {
            return Err(Error::config(format!(
                "nevpt2 Hessian: {} coordinate doubles are not whole rows of {n_x}",
                rows.len()
            )));
        }
        let k = rows.len() / n_x;
        for i in 0..k {
            for j in 0..=i {
                let s: f64 = (0..n_x)
                    .map(|x| rows[i * n_x + x] * rows[j * n_x + x])
                    .sum();
                let want = f64::from(u8::from(i == j));
                if (s - want).abs() > ORTHONORMAL || s.is_nan() {
                    return Err(Error::config(format!(
                        "nevpt2 Hessian: coordinates {i} and {j} have overlap {s:.3e}: not \
                         orthonormal rows"
                    )));
                }
            }
        }
        Ok(Coordinates { rows, n_x })
    }

    /// The coordinates' count, k.
    #[must_use]
    pub fn k(&self) -> usize {
        self.rows.len() / self.n_x
    }

    /// Q, row i at `i n_x`: as a column-major `n_x × k` matrix, Qᵀ, the
    /// operand [`accumulate`] takes.
    #[must_use]
    pub fn rows(&self) -> &[f64] {
        &self.rows
    }

    /// Q P Qᵀ of a Cartesian `n_x × n_x` matrix `p` (column-major), `k × k`
    /// column-major.
    #[must_use]
    #[debug_requires(eq!(p.len(), self.n_x * self.n_x), "P is n_x²")]
    pub fn to_coordinates(&self, p: &[f64]) -> Vec<f64> {
        let (k, n) = (self.k(), self.n_x);
        let q = &self.rows;
        #[allow(clippy::disallowed_macros, reason = "two k-sized products on the host")]
        let mut qp = vec![0.0; k * n];
        for y in 0..n {
            for x in 0..n {
                let pxy = p[x + n * y];
                for i in 0..k {
                    qp[i + k * y] += q[i * n + x] * pxy;
                }
            }
        }
        #[allow(clippy::disallowed_macros, reason = "two k-sized products on the host")]
        let mut out = vec![0.0; k * k];
        for j in 0..k {
            for y in 0..n {
                let qjy = q[j * n + y];
                for i in 0..k {
                    out[i + k * j] += qp[i + k * y] * qjy;
                }
            }
        }
        out
    }

    /// Qᵀ H Q of a `k × k` matrix `h` in the coordinates (column-major),
    /// `n_x × n_x` column-major: H reported in Cartesians. At k = n_x it
    /// undoes [`Self::to_coordinates`]; at fewer rows it is H embedded
    /// in the rows' span, Q (Qᵀ H Q) Qᵀ = H, and zero on what they leave.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::hessian::Coordinates;
    ///
    /// let s = std::f64::consts::FRAC_1_SQRT_2;
    /// // One coordinate, (x₀ + x₁) / √2, of three Cartesians.
    /// let q = Coordinates::new(vec![s, s, 0.0], 3).unwrap();
    /// let p = q.to_cartesian(&[2.0]);
    /// assert!((p[0] - 1.0).abs() < 1e-15 && (p[1] - 1.0).abs() < 1e-15 && p[2] == 0.0);
    /// assert!((q.to_coordinates(&p)[0] - 2.0).abs() < 1e-15);
    /// ```
    #[must_use]
    #[debug_requires(eq!(h.len(), self.k() * self.k()), "H is k²")]
    pub fn to_cartesian(&self, h: &[f64]) -> Vec<f64> {
        let (k, n) = (self.k(), self.n_x);
        let q = &self.rows;
        #[allow(
            clippy::disallowed_macros,
            reason = "two n_x-sized products on the host"
        )]
        let mut hq = vec![0.0; k * n];
        for y in 0..n {
            for j in 0..k {
                let qjy = q[j * n + y];
                for i in 0..k {
                    hq[i + k * y] += h[i + k * j] * qjy;
                }
            }
        }
        #[allow(
            clippy::disallowed_macros,
            reason = "two n_x-sized products on the host"
        )]
        let mut out = vec![0.0; n * n];
        for y in 0..n {
            for i in 0..k {
                let hiy = hq[i + k * y];
                for x in 0..n {
                    out[x + n * y] += q[i * n + x] * hiy;
                }
            }
        }
        out
    }
}

/// `stack += chunk · Qᵀ[x0 .. x0 + count]`: a chunk of `count` Cartesian
/// coordinates' columns of `rows` doubles each (from `x0`, column-major,
/// as `hessian_tangents::tangents` writes them) into the k coordinates'
/// stack, `rows × k` column-major (the module's "Coordinates"). `q_t` is
/// [`Coordinates::rows`] on gpu0, Qᵀ an `n_x × k` column-major matrix. One
/// gemm on `gpu`'s stream.
///
/// # Errors
/// `InvalidConfig` for an extent past the BLAS's 32-bit dispatch; the
/// gemm's failure.
#[debug_requires(eq!(q_t.len() % n_x, 0), "Qᵀ is whole columns of n_x")]
#[debug_requires(le!(x0 + count, n_x), "the chunk is within the coordinates")]
#[debug_requires(eq!(chunk.len(), rows * count), "the chunk is count columns")]
#[debug_requires(eq!(stack.len(), rows * (q_t.len() / n_x)), "the stack is k columns")]
pub fn accumulate(
    gpu: &GpuResources,
    (q_t, n_x): (Part<'_, f64>, usize),
    (x0, count): (usize, usize),
    (chunk, rows): (Part<'_, f64>, usize),
    stack: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let k = q_t.len() / n_x;
    if count == 0 || k == 0 {
        return Ok(());
    }
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 Hessian: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (ri, ki, ci, ni) = (
        blas("a stack's rows", rows)?,
        blas("k", k)?,
        blas("a chunk", count)?,
        blas("n_x", n_x)?,
    );
    let q = part(&q_t, x0, (k - 1) * n_x + count);
    gpu.gemm(
        OP_N, OP_N, ri, ki, ci, 1.0, &chunk, ri, &q, ni, 1.0, stack, ri,
    )
}

/// The smallest t_mix = 1 / 2|κ_oo,pq| over every coordinate and every
/// core–core and virtual–virtual pair, κ_oo = κ − κ_nr (the module's
/// "Mixing inactive pairs"): `kappa` and `kappa_nr` k stacks of `n_mo²`
/// column-major (κ_pq at `p + n_mo q`) on the host, `epsilon` the orbital
/// energies over every orbital, the core the first `core` orbitals and the
/// active the next `act`. Infinite where nothing mixes.
///
/// ```
/// use fb_mcscf::nevpt2::hessian::mixing_step;
///
/// // Three orbitals, one core and one active: the virtual alone has no
/// // pair, so nothing mixes.
/// let kappa = vec![0.0, 1.0, 2.0, -1.0, 0.0, 3.0, -2.0, -3.0, 0.0];
/// assert!(mixing_step(&kappa, &kappa, &[-1.0, 0.0, 1.0], (1, 1)).unwrap().is_infinite());
/// ```
///
/// # Errors
/// `Numerical` naming every coordinate whose t_mix is under [`MIX_STEP`],
/// with its pair, the pair's gap and t_mix, saying "use PC-NEVPT2".
#[debug_requires(
    eq!(kappa.len(), kappa_nr.len()) && eq!(kappa.len() % (epsilon.len() * epsilon.len()), 0),
    "κ and κ_nr are whole n_mo² stacks"
)]
#[debug_requires(le!(core + act, epsilon.len()), "the spaces are within the orbitals")]
pub fn mixing_step(
    kappa: &[f64],
    kappa_nr: &[f64],
    epsilon: &[f64],
    (core, act): (usize, usize),
) -> Result<f64> {
    let m = epsilon.len();
    let k = kappa.len() / (m * m);
    let space = |p: usize| match p {
        p if p < core => 0,
        p if p < core + act => 1,
        _ => 2,
    };
    let mut step = f64::INFINITY;
    let mut refused = String::new();
    for i in 0..k {
        let (mut worst, mut at) = (0.0_f64, (0, 0));
        for q in 0..m {
            for p in 0..q {
                if space(p) != space(q) || space(p) == 1 {
                    continue;
                }
                let x = i * m * m + p + m * q;
                let oo = (kappa[x] - kappa_nr[x]).abs();
                if oo > worst {
                    (worst, at) = (oo, (p, q));
                }
            }
        }
        let t_mix = 0.5 / worst;
        step = step.min(t_mix);
        if t_mix < MIX_STEP {
            let (p, q) = at;
            refused.push_str(&format!(
                "; coordinate {i}: orbitals ({p}, {q}), gap {:.3e} Eh, t_mix {t_mix:.3e} bohr",
                (epsilon[p] - epsilon[q]).abs()
            ));
        }
    }
    match refused.is_empty() {
        true => Ok(step),
        false => Err(Error::numerical(format!(
            "nevpt2 SC Hessian: SC-NEVPT2 has no Hessian along these coordinates: each mixes a \
             canonical inactive pair within {MIX_STEP:e} bohr (t_mix = gap / 2|F^i_pq|), and SC \
             is not invariant to that rotation, so its surface switches branch inside a \
             vibrational or finite-difference step and one analytic Hessian does not represent \
             it; use PC-NEVPT2{refused}"
        ))),
    }
}

/// The pairs (i, j), i < j, of coordinates that both break the symmetry
/// (the module's "Σ ⟨t_A, product(t_B)⟩ and the partnered pairs"): a
/// coordinate breaks it when its report's population is past
/// [`POPULATED`] of the **largest** scale over every coordinate's report.
///
/// ```
/// use fb_mcscf::nevpt2::hessian::breaking_pairs;
/// use fb_mcscf::nevpt2::sc_hvp::EmptyReport;
///
/// let report = |population: f64, scale: f64| EmptyReport { population, scale, ..EmptyReport::default() };
/// // A translation's round-off population against its own round-off
/// // scale breaks nothing against the vibrations' scale.
/// let reports = [report(1.0, 2.0), report(1e-29, 1e-28), report(0.5, 1.0), report(0.0, 1.0)];
/// assert_eq!(breaking_pairs(&reports), vec![(0, 2)]);
/// ```
#[must_use]
pub fn breaking_pairs(reports: &[EmptyReport]) -> Vec<(usize, usize)> {
    let scale = reports.iter().fold(0.0_f64, |s, r| s.max(r.scale));
    let breaks: Vec<bool> = reports
        .iter()
        .map(|r| r.population > POPULATED * scale)
        .collect();
    #[allow(clippy::disallowed_methods, reason = "a pair of coordinates each")]
    let mut pairs = Vec::new();
    for j in 0..reports.len() {
        for i in 0..j {
            if breaks[i] && breaks[j] {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

/// What [`sc_product_terms`] returns.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ProductTerms {
    /// Σ ⟨t_i, product(t_j)⟩, `k × k` column-major, (i, j) at `i + k j`,
    /// not symmetrized.
    pub hvp: Vec<f64>,
    /// The pairs taken again as each other's partners.
    pub pairs: Vec<(usize, usize)>,
    /// The largest accepted pair's weighted defect, 0 when none.
    pub defect: f64,
    /// Each coordinate's own report.
    pub reports: Vec<EmptyReport>,
}

/// The `(device, pinned, host work)` doubles [`sc_product_terms`] takes
/// over `k` coordinates: every coordinate's product, a pair's two
/// directions and two partners and its two products, and the pairing's
/// `k × k`, beside [`sc_hessian_product_scratch`]'s over the more of k and
/// four sets; the host end holding at least `k²`.
///
/// # Errors
/// [`sc_hessian_product_scratch`]'s.
pub fn sc_product_terms_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    k: usize,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(CiLayout::Full);
    let (device, pinned, work) = sc_hessian_product_scratch(f, sigma, k.max(4), batch)?;
    Ok((terms_held(f, n_det, k) + device, pinned.max(k * k), work))
}

/// The device doubles one direction of the product's chunk adds to
/// [`sc_product_terms_scratch`]: its set of [`sc_hessian_product`]'s held
/// head, its tangent and its projected u. [`sc_product_terms_scratch`]
/// holds the more of k and four of them; a caller charging the product at
/// a chunk of w directions takes the difference off, since the product
/// takes its directions in chunks of the most its scratch holds.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::hessian::sc_product_terms_direction;
/// use fb_mcscf::nevpt2::hessian_product::sc_hessian_product_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4 };
/// let at = |w| sc_hessian_product_scratch(&f, &sigma, w, Batch::Budget).unwrap().0;
/// assert_eq!(at(3) - at(2), sc_product_terms_direction(&f, &sigma));
/// ```
#[must_use]
pub fn sc_product_terms_direction(f: &Functional, sigma: &SigmaSpans) -> usize {
    f.outputs_len() + sigma.dim(CiLayout::Full)
}

/// [`sc_product_terms`]'s held head.
fn terms_held(f: &Functional, n_det: usize, k: usize) -> usize {
    let (m2, bq) = (f.n_mo() * f.n_mo(), f.counts.aux * f.n_mo() * f.n_mo());
    let len = product_len(f, n_det);
    k * len + 4 * (m2 + bq + n_det) + 2 * len + k * k
}

/// Σ ⟨t_i, product(t_j)⟩ over the k coordinates' tangents (the module's
/// "Σ ⟨t_A, product(t_B)⟩ and the partnered pairs"), SC's product at the
/// point `(h_mo, b_mo, vector)` and the fixed multipliers `z` as
/// [`sc_hessian_product`] takes them; `stacks` the coordinates' ḣ, Ḃ and
/// ċ, `n_mo²`, `n_aux n_mo²` and `n_det` a coordinate, on gpu0. Each
/// product is paired with every t_i by three gemvs; every pair of
/// [`breaking_pairs`] is taken again as each other's partners. `scratch`,
/// the host end and `work` hold [`sc_product_terms_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch under [`sc_product_terms_scratch`]'s held
/// head or a host end under k², or an extent past the BLAS's 32-bit
/// dispatch; [`sc_hessian_product`]'s, but a pair's `Numerical`, which is
/// collected: `Numerical` naming every refused pair with its message.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(stacks.1.len(), stacks.0.len() * f.counts.aux)
        && eq!(stacks.2.len() * f.n_mo() * f.n_mo(), stacks.0.len() * vector.len()),
    "the stacks are whole coordinates"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "sc_hessian_product's, the stacks in place of the directions"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the products, their pairing, and the pairs, in order"
)]
#[track_caller]
pub fn sc_product_terms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, z, batch): (Part<'_, f64>, Part<'_, f64>, Batch),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ProductTerms> {
    let (m2, bq, n_det) = (
        f.n_mo() * f.n_mo(),
        f.counts.aux * f.n_mo() * f.n_mo(),
        vector.len(),
    );
    let k = stacks.0.len() / m2;
    let held = terms_held(f, n_det, k);
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < held || room < k * k {
        return Err(Error::config(format!(
            "nevpt2 SC Hessian: the scratch is {} doubles and the host end {room}, under the \
             {held} and {} its head and its pairing hold",
            scratch.len(),
            k * k
        )));
    }
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 SC Hessian: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (m2i, bqi, ni, ki) = (
        blas("n_mo²", m2)?,
        blas("n_aux n_mo²", bq)?,
        blas("n_det", n_det)?,
        blas("k", k)?,
    );
    let len = product_len(f, n_det);
    let (mut all, mut rest) = split_at_mut(scratch, k * len);
    let (mut two, mut rest) = split_at_mut(&mut rest, 2 * (m2 + bq + n_det));
    let (mut swap, mut rest) = split_at_mut(&mut rest, 2 * (m2 + bq + n_det));
    let (mut pair_product, mut rest) = split_at_mut(&mut rest, 2 * len);
    let (mut paired, mut work_d) = split_at_mut(&mut rest, k * k);
    let none = part(&stacks.0, 0, 0);

    let sizes = ((m2, bq, n_det), (m2i, bqi, ni, ki));

    // Every coordinate's product, paired.
    let whole = sc_hessian_product(
        gpu,
        f,
        integrals,
        (&mut *sigma, strings),
        vector,
        z,
        batch,
        stacks,
        (none, none, none),
        (&mut all, false),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    #[allow(clippy::disallowed_macros, reason = "the k × k pairing on the host")]
    let mut hvp = vec![0.0; k * k];
    for j in 0..k {
        let mut column = part_mut(&mut paired, 0, k);
        pair_with(
            gpu,
            &stacks,
            sizes,
            (&part(&all, 0, k * len), (j, k)),
            &mut column,
        )?;
        let got = read(gpu, host, &column)?;
        hvp[k * j..k * (j + 1)].copy_from_slice(&got);
    }

    // The pairs, as each other's partners: directions (t_j, t_i), partners
    // (t_i, t_j).
    let pairs = breaking_pairs(&whole.reports);
    let mut defect = 0.0_f64;
    let mut refused = String::new();
    for &(i, j) in &pairs {
        {
            let (mut th, mut rest) = split_at_mut(&mut two, 2 * m2);
            let (mut tb, mut tc) = split_at_mut(&mut rest, 2 * bq);
            let (mut sh, mut rest) = split_at_mut(&mut swap, 2 * m2);
            let (mut sb, mut sc) = split_at_mut(&mut rest, 2 * bq);
            let stream = gpu.stream();
            for (stack, l, t, s) in [
                (&stacks.0, m2, &mut th, &mut sh),
                (&stacks.1, bq, &mut tb, &mut sb),
                (&stacks.2, n_det, &mut tc, &mut sc),
            ] {
                stream.copy_device(&mut part_mut(t, 0, l), &part(stack, j * l, l))?;
                stream.copy_device(&mut part_mut(t, l, l), &part(stack, i * l, l))?;
                stream.copy_device(&mut part_mut(s, 0, l), &part(stack, i * l, l))?;
                stream.copy_device(&mut part_mut(s, l, l), &part(stack, j * l, l))?;
            }
        }
        let directions = (
            part(&two, 0, 2 * m2),
            part(&two, 2 * m2, 2 * bq),
            part(&two, 2 * (m2 + bq), 2 * n_det),
        );
        let partners = (
            part(&swap, 0, 2 * m2),
            part(&swap, 2 * m2, 2 * bq),
            part(&swap, 2 * (m2 + bq), 2 * n_det),
        );
        let got = sc_hessian_product(
            gpu,
            f,
            integrals,
            (&mut *sigma, strings),
            vector,
            z,
            batch,
            directions,
            partners,
            (&mut pair_product, false),
            (&mut *host, &mut *work),
            &mut work_d,
        );
        let got = match got {
            Ok(got) => got,
            Err(e) if e.kind == ErrorKind::Numerical => {
                refused.push_str(&format!("; ({i}, {j}): {}", e.message));
                continue;
            }
            Err(e) => return Err(e),
        };
        for report in &got.reports {
            defect = report.defects.iter().fold(defect, |d, &x| d.max(x));
        }
        let product = part(&pair_product, 0, 2 * len);
        for (u, (row, column)) in [(0, (i, j)), (1, (j, i))] {
            let mut col = part_mut(&mut paired, 0, k);
            pair_with(gpu, &stacks, sizes, (&product, (u, 2)), &mut col)?;
            hvp[row + k * column] = read(gpu, host, &col)?[row];
        }
    }
    if !refused.is_empty() {
        return Err(Error::numerical(format!(
            "nevpt2 SC Hessian: SC-NEVPT2 has no Hessian on these coordinate pairs: their empty \
             perturbers' energy is not a quadratic form on the pair{refused}"
        )));
    }
    Ok(ProductTerms {
        hvp,
        pairs,
        defect,
        reports: whole.reports,
    })
}

/// `column` = ⟨t_i, P_j⟩ over every coordinate i: three gemvs over the
/// `stacks` of ḣ, Ḃ and ċ against direction `j`'s h̄, Λ and y of a product
/// of `count` directions laid out field by field.
#[allow(
    clippy::type_complexity,
    reason = "the stacks, their sizes and the product, each spelled out once"
)]
fn pair_with(
    gpu: &GpuResources,
    stacks: &(Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ((m2, bq, n_det), (m2i, bqi, ni, ki)): ((usize, usize, usize), (i32, i32, i32, i32)),
    (product, (j, count)): (&Part<'_, f64>, (usize, usize)),
    column: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (h_at, l_at, y_at) = (j * m2, count * m2 + j * bq, count * (m2 + bq) + j * n_det);
    gpu.gemv(
        OP_T,
        m2i,
        ki,
        1.0,
        &stacks.0,
        m2i,
        &part(product, h_at, m2),
        0.0,
        column,
    )?;
    gpu.gemv(
        OP_T,
        bqi,
        ki,
        1.0,
        &stacks.1,
        bqi,
        &part(product, l_at, bq),
        1.0,
        column,
    )?;
    gpu.gemv(
        OP_T,
        ni,
        ki,
        1.0,
        &stacks.2,
        ni,
        &part(product, y_at, n_det),
        1.0,
        column,
    )
}

/// The rotation cross terms and the κ_oo rows (the module's "The rotation
/// cross terms and the κ_oo rows"), each `k × k` column-major and
/// symmetric by construction.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RotationTerms {
    /// τκ.
    pub tau: Vec<f64>,
    /// κκ.
    pub kappa: Vec<f64>,
    /// The κ_oo rows.
    pub kappa_oo: Vec<f64>,
}

/// The `(device, pinned)` doubles [`rotation_terms`] takes over `k`
/// coordinates: X_N, X(t), Y, V and κ_oo (`n_mo²` a coordinate), a work
/// `n_mo²`, κ Λ (`n_aux n_mo²`) and a Gram matrix; and a host end of k².
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::hessian::rotation_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4 };
/// assert_eq!(rotation_scratch(&f, 3), (2 * 121 + 4 * 3 * 121 + 10 * 121 + 9, 9));
/// ```
#[must_use]
pub fn rotation_scratch(f: &Functional, k: usize) -> (usize, usize) {
    let m2 = f.n_mo() * f.n_mo();
    (2 * m2 + 4 * k * m2 + f.counts.aux * m2 + k * k, k * k)
}

/// The rotation cross terms τκ and κκ and the κ_oo rows over the k
/// coordinates (the module's "The rotation cross terms and the κ_oo
/// rows"), at the adjoint `(h_bar, lambda)` (`n_mo²` and `n_aux n_mo²`,
/// symmetric, in `sc_adjoint`'s layouts: E_corr's and Φ's summed, or the
/// QD Lagrangian's) and the point `(h_mo, b_mo)`; `stacks` the
/// coordinates' ḣ and Ḃ (the total tangent's, `n_mo²` and `n_aux n_mo²` a
/// coordinate) and κ (the total) and κ_nr (`n_mo²` column-major each), on
/// gpu0. Per coordinate five gemms and a strided-batched one, then three
/// Gram matrices, each down through the host end. `scratch` and the host
/// end hold [`rotation_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under [`rotation_scratch`]'s
/// or an extent past the BLAS's 32-bit dispatch; a gemm's, a copy's, a
/// permute's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(adjoint.0.len(), f.n_mo() * f.n_mo()),
    "h and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()) && eq!(adjoint.1.len(), b_mo.len()),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(
    eq!(stacks.0.len() % h_mo.len(), 0)
        && eq!(stacks.1.len() * h_mo.len(), stacks.0.len() * b_mo.len())
        && eq!(stacks.2.len(), stacks.0.len())
        && eq!(stacks.3.len(), stacks.0.len()),
    "the stacks are whole coordinates"
)]
#[allow(
    clippy::too_many_lines,
    reason = "X_N, the per-coordinate stacks, and the three Gram matrices, in order"
)]
#[allow(clippy::type_complexity, reason = "the four stacks, spelled out once")]
#[track_caller]
pub fn rotation_terms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    adjoint: (Part<'_, f64>, Part<'_, f64>),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<RotationTerms> {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq) = (m * m, q * m * m);
    let k = stacks.0.len() / m2;
    let (need, pinned) = rotation_scratch(f, k);
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 rotation terms: the scratch is {} doubles and the host end {room}, under the \
             {need} and {pinned} they take",
            scratch.len()
        )));
    }
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 rotation terms: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, qi, qmi, m2i, ki) = (
        blas("n_mo", m)?,
        blas("n_aux", q)?,
        blas("n_aux n_mo", q * m)?,
        blas("n_mo²", m2)?,
        blas("k", k)?,
    );
    let stride = (q * m) as i64;
    let (h_bar, lambda) = adjoint;
    let (t_h, t_b, kappa, kappa_nr) = stacks;

    let (mut x_n, mut rest) = split_at_mut(scratch, m2);
    let (mut x_t, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut y, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut v, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut t_oo, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut work, mut rest) = split_at_mut(&mut rest, m2);
    let (mut kl, mut gram_out) = split_at_mut(&mut rest, bq);

    // X(M) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q), M_B read as the (n_aux n_mo) × n_mo
    // matrix of rows (Q, r) by its symmetry in the pair.
    let x_of = |m_h: &Part<'_, f64>, m_b: &Part<'_, f64>, out: &mut PartMut<'_, f64>| -> Status {
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, m_h, mi, &h_bar, mi, 0.0, out, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, m_b, qmi, &lambda, qmi, 1.0, out, mi,
        )
    };
    x_of(&h_mo, &b_mo, &mut x_n)?;
    let x_n = part(&x_n, 0, m2);
    for i in 0..k {
        let ki_ = part(&kappa, i * m2, m2);
        let nr = part(&kappa_nr, i * m2, m2);
        x_of(
            &part(&t_h, i * m2, m2),
            &part(&t_b, i * bq, bq),
            &mut part_mut(&mut x_t, i * m2, m2),
        )?;
        // Y_i = κᵀ X_N + 2 h κ h̄ + 2 Σ_Q B_Q κ Λ_Q, (Λ_Q κᵀ) per slab as
        // Λ's [Q, q] slab times κᵀ.
        let mut yi = part_mut(&mut y, i * m2, m2);
        gpu.gemm(
            OP_T, OP_N, mi, mi, mi, 1.0, &ki_, mi, &x_n, mi, 0.0, &mut yi, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &h_mo, mi, &ki_, mi, 0.0, &mut work, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &work, mi, &h_bar, mi, 1.0, &mut yi, mi,
        )?;
        gpu.gemm_strided_batched(
            OP_N, OP_T, qi, mi, mi, 1.0, &lambda, qi, stride, &ki_, mi, 0, 0.0, &mut kl, qi,
            stride, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, &b_mo, qmi, &kl, qmi, 1.0, &mut yi, mi,
        )?;
        // V_i = X_N κ_nr − κ_nr X_N.
        let mut vi = part_mut(&mut v, i * m2, m2);
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &x_n, mi, &nr, mi, 0.0, &mut vi, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, -1.0, &nr, mi, &x_n, mi, 1.0, &mut vi, mi,
        )?;
    }
    // X(I^i) = X(t_i) − Y_i, and κ_oo = κ − κ_nr.
    let flat = Block::whole(&[k * m2]);
    permute(gpu, -1.0, (&y, &flat), 1.0, (&mut x_t, &flat))?;
    gpu.stream().copy_device(&mut t_oo, &kappa)?;
    permute(gpu, -1.0, (&kappa_nr, &flat), 1.0, (&mut t_oo, &flat))?;

    // (i, j) = ⟨a_i, b_j⟩ over two stacks of k columns of n_mo².
    let mut gram = |a: &Part<'_, f64>, b: &Part<'_, f64>| -> Result<Vec<f64>> {
        let mut out = part_mut(&mut gram_out, 0, k * k);
        gpu.gemm(
            OP_T, OP_N, ki, ki, m2i, 1.0, a, m2i, b, m2i, 0.0, &mut out, ki,
        )?;
        read(gpu, host, &out)
    };
    let g_tau = gram(&kappa, &part(&x_t, 0, k * m2))?;
    let g_kappa = gram(&kappa, &part(&y, 0, k * m2))?;
    let g_oo = gram(&part(&t_oo, 0, k * m2), &part(&v, 0, k * m2))?;
    let sym = |g: &[f64], scale: f64| -> Vec<f64> {
        (0..k * k)
            .map(|at| scale * (g[at] + g[(at % k) * k + at / k]))
            .collect()
    };
    Ok(RotationTerms {
        tau: sym(&g_tau, 1.0),
        kappa: sym(&g_kappa, 0.5),
        kappa_oo: sym(&g_oo, 0.5),
    })
}

/// The orbitals each cluster of `pairs` joins, the pairs chained by a
/// shared orbital, each ascending, the clusters in the order of their
/// first pair; a lone pair is a cluster of two (the module's "A
/// degenerate inactive pair").
///
/// ```
/// use fb_mcscf::nevpt2::hessian::clusters;
///
/// let got = clusters(&[[10, 9], [15, 14], [11, 10], [15, 13]]);
/// assert_eq!(got, [vec![9, 10, 11], vec![13, 14, 15]]);
/// ```
#[must_use]
pub fn clusters(pairs: &[[usize; 2]]) -> Vec<Vec<usize>> {
    #[allow(clippy::disallowed_macros, reason = "a flag a pair on the host")]
    let mut seen = vec![false; pairs.len()];
    let mut out = Vec::new();
    for start in 0..pairs.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut orbitals = Vec::from(pairs[start]);
        let mut grew = true;
        while grew {
            grew = false;
            for (at, pair) in pairs.iter().enumerate() {
                if !seen[at] && pair.iter().any(|o| orbitals.contains(o)) {
                    (seen[at], grew) = (true, true);
                    for &o in pair {
                        if !orbitals.contains(&o) {
                            orbitals.push(o);
                        }
                    }
                }
            }
        }
        orbitals.sort_unstable();
        out.push(orbitals);
    }
    out
}

/// The pairs `records` hold (`hessian_tangents::tangents`' PC records,
/// every coordinate's), each once in the order first recorded, `[p, q]`
/// with q < p.
///
/// ```
/// use fb_mcscf::nevpt2::hessian::degenerate_pairs;
/// use fb_mcscf::nevpt2::hessian_tangents::Degenerate;
///
/// let at = |coordinate, p, q| Degenerate { coordinate, p, q, gap: 0.0, f: 0.1, split: 0.0 };
/// let pairs = degenerate_pairs(&[at(0, 10, 9), at(0, 12, 11), at(1, 10, 9)]).unwrap();
/// assert_eq!(pairs, [[10, 9], [12, 11]]);
/// // A chain of six pairs joins seven orbitals: one cluster past six.
/// let chain: Vec<_> = (1..7).map(|p| at(0, p, p - 1)).collect();
/// assert!(degenerate_pairs(&chain).unwrap_err().to_string().contains("0, 1, 2, 3, 4, 5, 6"));
/// ```
///
/// # Errors
/// `Unsupported` for a cluster ([`clusters`]) of more than
/// [`CLUSTER`] orbitals, naming them: the tangents' rule takes a larger
/// one as disjoint pairs, so only pairs under the 1e-6 Eh floor join it.
pub fn degenerate_pairs(records: &[Degenerate]) -> Result<Vec<[usize; 2]>> {
    let mut pairs: Vec<[usize; 2]> = Vec::new();
    for d in records {
        if !pairs.contains(&[d.p, d.q]) {
            pairs.push([d.p, d.q]);
        }
    }
    if let Some(past) = clusters(&pairs).into_iter().find(|c| c.len() > CLUSTER) {
        let named: Vec<String> = past.iter().map(ToString::to_string).collect();
        return Err(Error::unsupported(format!(
            "nevpt2 PC Hessian: a cluster of {} near-degenerate inactive orbitals ({}) is \
             past the {CLUSTER} the pairs' terms take, joined by pairs under the 1e-6 Eh \
             floor: their cross terms grow as the fourth power of its size",
            past.len(),
            named.join(", ")
        )));
    }
    Ok(pairs)
}

/// What [`degenerate_terms`] returns.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DegenerateTerms {
    /// The pairs' part, `k × k` column-major, (i, j) at `i + k j`,
    /// symmetric by construction.
    pub part: Vec<f64>,
    /// The largest |E_corr(C U) − E_corr(C)| over every turned basis,
    /// hartree: round-off, PC being invariant to the turns.
    pub rotation_shift: f64,
}

/// The `(device, pinned)` doubles [`degenerate_terms`] takes beside
/// [`pc_hessian_product`]'s scratch, over `n_det` determinants and `k`
/// coordinates: U and the direction (`n_mo²` each), the turned point and
/// the product turned back (`n_mo² + n_aux n_mo² + n_det`), a turn's work
/// (`n_aux n_mo²`, zeroed as Ḃ = 0), z = 0 and ċ = 0, one direction's
/// product ([`product_len`]) and a column of `k`; the host end reads
/// h̄'s change and the column and takes U and the direction up.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::hessian::degenerate_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4 };
/// assert_eq!(degenerate_scratch(&f, 36, 9), (7 * 121 + 3 * 10 * 121 + 3 * 36 + 9, 2 * 121));
/// ```
#[must_use]
pub fn degenerate_scratch(f: &Functional, n_det: usize, k: usize) -> (usize, usize) {
    let m2 = f.n_mo() * f.n_mo();
    let bq = f.counts.aux * m2;
    (
        2 * m2 + (m2 + bq + n_det) + bq + (m2 + n_det) + product_len(f, n_det) + k,
        (2 * m2).max(k),
    )
}

/// The turn by π/4 that reads a pair's δ as its split.
const TURN: f64 = std::f64::consts::FRAC_PI_4;
/// The turn by π/8 that reads (d + δ) / √2.
const HALF_TURN: f64 = std::f64::consts::FRAC_PI_8;

/// U, `n_mo²` column-major, turning `pair` = (p, q) by `angle`: column p′
/// = cos p + sin q, column q′ = −sin p + cos q; the rest as it stands.
fn turn(u: &mut [f64], m: usize, [p, q]: [usize; 2], angle: f64) {
    let (sin, cos) = angle.sin_cos();
    (u[p + m * p], u[q + m * p]) = (cos, sin);
    (u[p + m * q], u[q + m * q]) = (-sin, cos);
}

/// The identity, `n_mo²` column-major.
fn identity(m: usize) -> Vec<f64> {
    (0..m * m)
        .map(|at| f64::from(u8::from(at % (m + 1) == 0)))
        .collect()
}

/// A degenerate inactive pair's own terms (the module's "A degenerate
/// inactive pair") over the k coordinates: `pairs` [`degenerate_pairs`]',
/// `phi` and `split` φ^P_i and d^P_i, `i + k P`, the coordinates' f^(i)_pq
/// and split change; `energy` E_corr at the point `(h_mo, b_mo, vector)`,
/// `stacks` the coordinates' ḣ, Ḃ and ċ (the total tangent's) that each
/// π/4 reading is paired with. Each reading is one [`pc_hessian_product`]
/// at z = 0 and one direction, at `batch`, the floor `floor` and `lwork`,
/// in its scratch, host end, `work`, `pool` and `info`; `held` holds
/// [`degenerate_scratch`]'s device doubles and the host end the more of
/// its pinned ones and the product's. Three products a pair, one a group
/// of disjoint partners, one a pair sharing an orbital with it.
///
/// **At a QD state** `qd` is the roots' weights and W (`n × n`,
/// symmetric, term (i)'s), `vector` every root's CI vector, root after
/// root, `stacks`' ċ every root's, and `energy` E_corr\[W\] = Σ W_rs
/// H_eff,rs at the point: each reading is one [`qd_pc_hessian_product`]
/// at z = 0 along (diag, 0, 0) with no partners and no weight slot, the
/// same terms of tr(W H_eff), every element a resolvent in f^SA's blocks
/// (`docs/nevpt2_hessian.md`, "A degenerate inactive pair"); its scratch
/// is that product's, `n_det` in [`degenerate_scratch`] every root's.
/// At dynamic weights `qd`'s third entry is the coordinates' weight slot,
/// ẇ^j_r at `r + n j` (the stacks' ẇ, whose share of f^SA's tangent
/// `phi` and `split` hold), and each π/4 reading's pairing gains
/// ⟨ẇ^j, ṗ⟩ over the reading's ṗ = ∂p/∂δ_P; `None` at fixed weights.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`degenerate_scratch`]'s or an extent past the BLAS's 32-bit dispatch;
/// [`pc_hessian_product`]'s or [`qd_pc_hessian_product`]'s; a gemm's, a
/// copy's, a zero's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(phi.len(), pairs.len() * (stacks.0.len() / h_mo.len()))
        && eq!(split.len(), phi.len()),
    "φ and d are k a pair"
)]
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h is n_mo²")]
#[debug_requires(eq!(b_mo.len(), f.counts.aux * h_mo.len()), "B is n_aux n_mo²")]
#[debug_requires(
    qd.is_none_or(|(weights, w, _)| w.len() == weights.len() * weights.len()
        && vector.len() % weights.len().max(1) == 0),
    "W is n × n and the vectors a root each"
)]
#[debug_requires(
    qd.and_then(|(_, _, w_dot)| w_dot).is_none_or(|w_dot| qd.is_some_and(|(weights, _, _)| {
        w_dot.len() * h_mo.len() == weights.len() * stacks.0.len()
    })),
    "ẇ is one number a root and coordinate"
)]
#[debug_requires(
    eq!(stacks.0.len() % h_mo.len(), 0)
        && eq!(stacks.1.len() * h_mo.len(), stacks.0.len() * b_mo.len())
        && eq!(stacks.2.len() * h_mo.len(), stacks.0.len() * vector.len()),
    "the stacks are whole coordinates"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "pc_hessian_product's, with the pairs, the stacks and the call's own scratch"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the turned product, then each pair's three readings, the partners' and the sum"
)]
#[allow(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
#[track_caller]
pub fn degenerate_terms<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, qd): (Part<'_, f64>, Option<(&[f64], &[f64], Option<&[f64]>)>),
    (batch, floor, lwork): (Batch, f64, usize),
    (pairs, phi, split, energy): (&[[usize; 2]], &[f64], &[f64], f64),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    held: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<DegenerateTerms>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (m, q, n_det) = (f.n_mo(), f.counts.aux, vector.len());
    let (m2, bq) = (m * m, q * m * m);
    let k = stacks.0.len() / m2;
    let np = pairs.len();
    #[allow(clippy::disallowed_macros, reason = "the part, k² on the host")]
    let mut out = DegenerateTerms {
        part: vec![0.0; k * k],
        rotation_shift: 0.0,
    };
    if np == 0 {
        return Ok(out);
    }
    let (need, pinned) = degenerate_scratch(f, n_det, k);
    let room = host.as_ref().map_or(0, |h| h.len());
    if held.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 degenerate pairs: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} they take",
            held.len()
        )));
    }
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 degenerate pairs: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, qi, qmi) = (
        blas("n_mo", m)?,
        blas("n_aux", q)?,
        blas("n_aux n_mo", q * m)?,
    );
    let dims = (
        (m2, bq, n_det),
        (
            blas("n_mo²", m2)?,
            blas("n_aux n_mo²", bq)?,
            blas("n_det", n_det)?,
            blas("k", k)?,
        ),
    );
    let stride = i64::from(qmi);
    let (mut ud, mut rest) = split_at_mut(held, 2 * m2);
    let (mut point, mut rest) = split_at_mut(&mut rest, m2 + bq + n_det);
    let (mut w, mut rest) = split_at_mut(&mut rest, bq);
    let (mut zero, mut rest) = split_at_mut(&mut rest, m2 + n_det);
    let (mut product, mut column) = split_at_mut(&mut rest, product_len(f, n_det));
    gpu.stream().zero(&mut zero)?;

    // The product at C U along diag(along) there: h̄'s change's diagonal,
    // and with `paired` ⟨t_j, U P Uᵀ⟩ over every j.
    let mut product_in = |u: &[f64], along: &[f64], paired: bool| -> Result<(Vec<f64>, Vec<f64>)> {
        let mut end = crate::home(host, "nevpt2 degenerate pairs'");
        end[..m2].copy_from_slice(u);
        end[m2..2 * m2].fill(0.0);
        for (r, a) in along.iter().enumerate() {
            end[m2 + r * (m + 1)] = *a;
        }
        *host = Some(turn_read!(gpu.stream().upload(&mut ud, end)?)?);
        let (u, direction) = (part(&ud, 0, m2), part(&ud, m2, m2));
        // (Uᵀ h U, Uᵀ B_Q U): B U as rows (Q, p), then each r slab by U.
        gpu.gemm(
            OP_T, OP_N, mi, mi, mi, 1.0, &u, mi, &h_mo, mi, 0.0, &mut w, mi,
        )?;
        let mut turned_h = part_mut(&mut point, 0, m2);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            mi,
            mi,
            1.0,
            &w,
            mi,
            &u,
            mi,
            0.0,
            &mut turned_h,
            mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, qmi, mi, mi, 1.0, &b_mo, qmi, &u, mi, 0.0, &mut w, qmi,
        )?;
        let mut turned_b = part_mut(&mut point, m2, bq);
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            mi,
            mi,
            1.0,
            &w,
            qi,
            stride,
            &u,
            mi,
            0,
            0.0,
            &mut turned_b,
            qi,
            stride,
            mi,
        )?;
        gpu.stream().zero(&mut w)?;
        let turned = (part(&point, 0, m2), part(&point, m2, bq));
        let along = (direction, part(&w, 0, bq), part(&zero, m2, n_det));
        let (total, p_dot) = match qd {
            None => (
                pc_hessian_product(
                    gpu,
                    f,
                    turned,
                    (&mut *sigma, strings),
                    part(&vector, 0, n_det),
                    part(&zero, 0, m2),
                    (batch, floor, lwork),
                    along,
                    &mut product,
                    (&mut *host, &mut *host_info, &mut *work, pool),
                    &mut *scratch,
                    &mut *info,
                )?
                .energies
                .total,
                Vec::new(),
            ),
            Some((weights, w_qd, _)) => {
                let none = part(&zero, 0, 0);
                let got = qd_pc_hessian_product(
                    gpu,
                    f,
                    turned,
                    (&mut *sigma, strings),
                    (weights, part(&vector, 0, n_det)),
                    (w_qd, part(&zero, 0, m2)),
                    (batch, floor, lwork),
                    (along.0, along.1, along.2, None),
                    (none, none, none),
                    &mut product,
                    (&mut *host, &mut *host_info, &mut *work, pool),
                    &mut *scratch,
                    &mut *info,
                )?;
                let total = (w_qd.iter().zip(&got.adjoint.walked))
                    .map(|(w, e)| w * e.total)
                    .sum();
                (total, got.p_dot)
            }
        };
        out.rotation_shift = out.rotation_shift.max((total - energy).abs());
        let h_bar = read(gpu, host, &part(&product, 0, m2))?;
        let diagonal = (0..m).map(|r| h_bar[r * (m + 1)]).collect();
        if !paired {
            return Ok((diagonal, Vec::new()));
        }
        // U · Uᵀ on h̄'s and each Λ_Q's change, into the point's place; ẏ
        // as it stands beside them.
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &u, mi, &product, mi, 0.0, &mut w, mi,
        )?;
        let mut back_h = part_mut(&mut point, 0, m2);
        gpu.gemm(
            OP_N,
            OP_T,
            mi,
            mi,
            mi,
            1.0,
            &w,
            mi,
            &u,
            mi,
            0.0,
            &mut back_h,
            mi,
        )?;
        let lambda = part(&product, m2, bq);
        gpu.gemm(
            OP_N, OP_T, qmi, mi, mi, 1.0, &lambda, qmi, &u, mi, 0.0, &mut w, qmi,
        )?;
        let mut back_b = part_mut(&mut point, m2, bq);
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            mi,
            mi,
            1.0,
            &w,
            qi,
            stride,
            &u,
            mi,
            0,
            0.0,
            &mut back_b,
            qi,
            stride,
            mi,
        )?;
        let y = part(&product, m2 + bq, n_det);
        gpu.stream()
            .copy_device(&mut part_mut(&mut point, m2 + bq, n_det), &y)?;
        let back = part(&point, 0, m2 + bq + n_det);
        pair_with(gpu, &stacks, dims, (&back, (0, 1)), &mut column)?;
        let mut paired = read(gpu, host, &part(&column, 0, k))?;
        // The weight slot's share, ⟨ẇ^j, ṗ⟩, ṗ the reading's ∂p/∂δ_P.
        if let Some(w_dot) = qd.and_then(|(_, _, w_dot)| w_dot) {
            let n = p_dot.len();
            for (j, g) in paired.iter_mut().enumerate() {
                *g += (w_dot[j * n..(j + 1) * n].iter().zip(&p_dot))
                    .map(|(w, p)| w * p)
                    .sum::<f64>();
            }
        }
        Ok((diagonal, paired))
    };
    let split_in = |diagonal: &[f64], [p, q]: [usize; 2]| diagonal[p] - diagonal[q];
    let split_of = |[p, q]: [usize; 2]| {
        #[allow(clippy::disallowed_macros, reason = "n_mo doubles on the host")]
        let mut along = vec![0.0; m];
        (along[p], along[q]) = (1.0, -1.0);
        along
    };

    #[allow(
        clippy::disallowed_macros,
        reason = "np², np and np k doubles on the host"
    )]
    let (mut mm, mut mixed, mut g) = (vec![0.0; np * np], vec![0.0; np], vec![0.0; np * k]);
    for (at, &pair) in pairs.iter().enumerate() {
        let along = split_of(pair);
        let mut u = identity(m);
        let dd = split_in(&product_in(&u, &along, false)?.0, pair);
        turn(&mut u, m, pair, TURN);
        let (diagonal, paired) = product_in(&u, &along, true)?;
        mm[at * (np + 1)] = split_in(&diagonal, pair);
        g[at * k..(at + 1) * k].copy_from_slice(&paired);
        turn(&mut u, m, pair, HALF_TURN);
        let half = split_in(&product_in(&u, &along, false)?.0, pair);
        mixed[at] = half - 0.5 * (dd + mm[at * (np + 1)]);
    }
    // The orbital two pairs share, none when they are disjoint.
    let shared = |a: usize, b: usize| (pairs[a].iter()).find(|o| pairs[b].contains(o)).copied();
    // M_PP' of disjoint pairs: P with as many of its partners not yet read
    // as are disjoint from each other, turned by π/4 at once.
    #[allow(clippy::disallowed_macros, reason = "np² flags on the host")]
    let mut known = vec![false; np * np];
    for at in 0..np {
        loop {
            let mut group: Vec<usize> = Vec::new();
            for other in 0..np {
                if other == at
                    || known[at + np * other]
                    || shared(at, other).is_some()
                    || group.iter().any(|&g0| shared(g0, other).is_some())
                {
                    continue;
                }
                group.push(other);
            }
            if group.is_empty() {
                break;
            }
            let mut u = identity(m);
            for &p in std::iter::once(&at).chain(&group) {
                turn(&mut u, m, pairs[p], TURN);
            }
            let diagonal = product_in(&u, &split_of(pairs[at]), false)?.0;
            for other in group {
                let s = split_in(&diagonal, pairs[other]);
                (mm[at + np * other], mm[other + np * at]) = (s, s);
                (known[at + np * other], known[other + np * at]) = (true, true);
            }
        }
    }
    // M_PP' of pairs sharing orbital s, P = (a, s) and P' = (s, b): Y = δ_P
    // + δ_P' is [[0, 1, 0], [1, 0, 1], [0, 1, 0]] over (a, s, b), whose
    // eigenvectors (1, √2, 1) / 2, (1, 0, −1) / √2 and (1, −√2, 1) / 2
    // (eigenvalues √2, 0, −√2) are U's columns a, s and b; along
    // diag(√2, 0, −√2) there Y·Y = √2 (h̄_aa − h̄_bb).
    let (root, half_root) = (std::f64::consts::SQRT_2, std::f64::consts::FRAC_1_SQRT_2);
    for at in 0..np {
        for other in 0..at {
            let Some(s) = shared(at, other) else {
                continue;
            };
            let end = |pair: [usize; 2]| if pair[0] == s { pair[1] } else { pair[0] };
            let (a, b) = (end(pairs[at]), end(pairs[other]));
            let mut u = identity(m);
            for (col, va, vs, vb) in [
                (a, 0.5, half_root, 0.5),
                (s, half_root, 0.0, -half_root),
                (b, 0.5, -half_root, 0.5),
            ] {
                (u[a + m * col], u[s + m * col], u[b + m * col]) = (va, vs, vb);
            }
            #[allow(clippy::disallowed_macros, reason = "n_mo doubles on the host")]
            let mut along = vec![0.0; m];
            (along[a], along[b]) = (root, -root);
            let diagonal = product_in(&u, &along, false)?.0;
            let yy = root * (diagonal[a] - diagonal[b]);
            let value = 0.5 * (yy - mm[at * (np + 1)] - mm[other * (np + 1)]);
            (mm[at + np * other], mm[other + np * at]) = (value, value);
        }
    }
    // K^P_j = G^P_j + M^dP d^P_j − M_PP φ^P_j, then the terms.
    let kk: Vec<f64> = (0..np * k)
        .map(|at| g[at] + mixed[at / k] * split[at] - mm[(at / k) * (np + 1)] * phi[at])
        .collect();
    for j in 0..k {
        for i in 0..k {
            let mut sum = 0.0;
            for at in 0..np {
                sum += phi[at * k + i] * kk[at * k + j] + phi[at * k + j] * kk[at * k + i];
                for other in 0..np {
                    sum += mm[at + np * other] * phi[at * k + i] * phi[other * k + j];
                }
            }
            out.part[i + k * j] = sum;
        }
    }
    Ok(out)
}

/// What [`eigenvector_response`] returns for QD state P.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EigenvectorResponse {
    /// Term (ii) of P, `k × k` column-major, (i, j) at `i + k j`,
    /// symmetric by construction.
    pub term: Vec<f64>,
    /// dR_P/dq_i in the gauge R_Pᵀ dR_P = 0, `n` a coordinate, component
    /// r of coordinate i at `r + n i`.
    pub dr: Vec<f64>,
    /// The largest element of Σ_Q term_Q over every state, zero but for
    /// round-off: a diagnostic, never gated.
    pub sum_rule: f64,
    /// The smallest |E_Q − E_R| over every pair of states, infinite at
    /// one state.
    pub qd_gap: f64,
    /// max |term (ii)| of P.
    pub largest: f64,
}

/// Term (ii) and dR_P of QD state `state` (the module's "Term (ii)"):
/// `energies` H_eff's n eigenvalues, `eigenvectors` its R, column Q at
/// `Q n`, signed as the couplings sign them, and `couplings` h_PQ for
/// every pair P < Q in row order ((0, 1), (0, 2), …, (1, 2), …), `k` a
/// pair, in the caller's coordinates. Every state's term is formed, for
/// the sum rule.
///
/// ```
/// use fb_mcscf::nevpt2::hessian::eigenvector_response;
///
/// // Two states one hartree apart, coupled by h_01 = (1, 2): the lower
/// // state's curvature goes down by 2 h h^T, the upper's up.
/// let r = [1.0, 0.0, 0.0, 1.0];
/// let lower = eigenvector_response(&[0.0, 1.0], &r, (&[1.0, 2.0], 2), 0).unwrap();
/// assert_eq!(lower.term, [-2.0, -4.0, -4.0, -8.0]);
/// // dR_0 = R_1 h_01 / (E_0 − E_1).
/// assert_eq!(lower.dr, [0.0, -1.0, 0.0, -2.0]);
/// assert_eq!((lower.sum_rule, lower.qd_gap, lower.largest), (0.0, 1.0, 8.0));
/// let upper = eigenvector_response(&[0.0, 1.0], &r, (&[1.0, 2.0], 2), 1).unwrap();
/// assert_eq!(upper.term, [2.0, 4.0, 4.0, 8.0]);
/// // Under the floor apart, refused naming both.
/// let e = eigenvector_response(&[0.0, 5e-9], &r, (&[1.0, 2.0], 2), 0).unwrap_err();
/// assert!(e.to_string().contains("QD states 0 and 1"));
/// ```
///
/// # Errors
/// `Numerical` for two states under 1e-8 Eh apart, or an energy that is
/// not finite, naming both states and their gap.
#[debug_requires(lt!(state, energies.len()), "the state is one of H_eff's")]
#[debug_requires(
    eq!(eigenvectors.len(), energies.len() * energies.len()),
    "R is n columns of n"
)]
#[debug_requires(
    eq!(couplings.len(), energies.len() * energies.len().saturating_sub(1) / 2 * k),
    "every pair has k couplings"
)]
pub fn eigenvector_response(
    energies: &[f64],
    eigenvectors: &[f64],
    (couplings, k): (&[f64], usize),
    state: usize,
) -> Result<EigenvectorResponse> {
    let n = energies.len();
    let mut qd_gap = f64::INFINITY;
    for p in 0..n {
        for q in p + 1..n {
            let gap = (energies[q] - energies[p]).abs();
            if !gap.is_finite() || gap < ROOT_GAP_FLOOR {
                return Err(Error::numerical(format!(
                    "nevpt2 QD Hessian: QD states {p} and {q} are {gap:.3e} Eh apart, under \
                     {ROOT_GAP_FLOOR:.0e}: term (ii) divides by their gap, and a degenerate \
                     state has no Hessian of this form"
                )));
            }
            qd_gap = qd_gap.min(gap);
        }
    }
    // Pair (lo, hi)'s place in row order.
    let pair = |a: usize, b: usize| {
        let (lo, hi) = (a.min(b), a.max(b));
        lo * n - lo * (lo + 1) / 2 + (hi - lo - 1)
    };
    #[allow(clippy::disallowed_macros, reason = "k² and n k doubles on the host")]
    let (mut term, mut dr, mut sum) = (vec![0.0; k * k], vec![0.0; n * k], vec![0.0; k * k]);
    #[allow(clippy::disallowed_macros, reason = "one state's k² on the host")]
    let mut other = vec![0.0; k * k];
    for p in 0..n {
        let into: &mut [f64] = if p == state { &mut term } else { &mut other };
        into.fill(0.0);
        for q in (0..n).filter(|&q| q != p) {
            let h = &couplings[pair(p, q) * k..][..k];
            let inverse = 1.0 / (energies[p] - energies[q]);
            for j in 0..k {
                for i in 0..k {
                    into[i + k * j] += 2.0 * h[i] * h[j] * inverse;
                }
            }
            if p == state {
                let r_q = &eigenvectors[q * n..][..n];
                for i in 0..k {
                    for r in 0..n {
                        dr[r + n * i] += r_q[r] * h[i] * inverse;
                    }
                }
            }
        }
        for (s, t) in sum.iter_mut().zip(into.iter()) {
            *s += t;
        }
    }
    let max = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    Ok(EigenvectorResponse {
        sum_rule: max(&sum),
        qd_gap,
        largest: max(&term),
        term,
        dr,
    })
}

/// H′, the dynamic weights' first-order terms of a QD state's Hessian
/// (the module's "Dynamic weights"), added into `hessian` (`P × P` at
/// `x + P y`): from each coordinate's weight slot `w_dot`, ẇ^x_r
/// ([`super::hessian_tangents::weight_tangents`]), the total derivative
/// `moved` of each root's multiplier dot, D_x a_r = z·g_r^(x) + z·H_r·λ^x,
/// and the weight derivative's tangent `n_dot`, Ṅ_r(t_y) = d p_r along t_y
/// (the QD product's weight row), each `R × P` at `r + R x`:
///
/// ```text
/// H′_xy = Σ_r (ẇ^x_r D_y a_r + ẇ^y_r D_x a_r) + Σ_r ẇ^x_r Ṅ_r(t_y)
/// ```
///
/// ⟨ẇ, Ṅ⟩ taken once, never with (x ↔ y) added: the product along t_y,
/// its weight slot ẇ^y included, already gives ẇ^y's cross terms in its
/// other rows, so H′ alone is not symmetric, the assembled Hessian is.
///
/// ```
/// use fb_mcscf::nevpt2::hessian::dynamic_first;
///
/// // One coordinate, two roots: ẇ sums to 0.
/// let mut h = [0.0];
/// dynamic_first((&[0.5, -0.5], &[1.0, 3.0], &[2.0, 0.0]), &mut h);
/// assert_eq!(h, [2.0 * (0.5 - 1.5) + 1.0]);
/// ```
#[debug_requires(
    le!(1, hessian.len())
        && eq!(hessian.len().isqrt().pow(2), hessian.len())
        && eq!(w_dot.len() % hessian.len().isqrt(), 0)
        && eq!(moved.len(), w_dot.len())
        && eq!(n_dot.len(), w_dot.len()),
    "ẇ, D a and Ṅ are R × P and the Hessian P × P"
)]
pub fn dynamic_first((w_dot, moved, n_dot): (&[f64], &[f64], &[f64]), hessian: &mut [f64]) {
    let p = hessian.len().isqrt();
    let r = w_dot.len() / p;
    // Σ_r a[r + R i] b[r + R j], columns i and j of two R × P stacks.
    let dot = |(a, i): (&[f64], usize), (b, j): (&[f64], usize)| -> f64 {
        (0..r).map(|k| a[k + r * i] * b[k + r * j]).sum()
    };
    for y in 0..p {
        for x in 0..p {
            hessian[x + p * y] += dot((w_dot, x), (moved, y))
                + dot((w_dot, y), (moved, x))
                + dot((w_dot, x), (n_dot, y));
        }
    }
}

/// H″, the dynamic weights' W″ term of a QD state's Hessian (the module's
/// "Dynamic weights"), added into `hessian` (`P × P` at `x + P y`,
/// symmetric): with W″ the weights' Hessian at the roots' `energies`,
/// `b` each root's a_r + p_r (its multiplier dot z·g_r and the weight
/// derivative p_r = ∂(E\[W\] + Φ^SA)/∂w_r) and `total` each root's total
/// first derivative dE_s/dx at `s + R x`,
///
/// ```text
/// H″_xy = Σ_rst W″_rst (a_r + p_r) dE_s/dx dE_t/dy
/// ```
///
/// `dynamic_hessian`'s H″ with a_r + p_r in a_r's place: Σ_r p_r ẅ_r's W″
/// part beside z's. With no dynamic `weights`, W″ = 0 and nothing is
/// added.
///
/// ```
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// use fb_mcscf::nevpt2::hessian::dynamic_second;
///
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let mut h = [0.0];
/// // Two roots moving together: no weight moves at any order.
/// dynamic_second(Some(dw), (&[-1.2, -1.0], &[0.3, 0.7], &[1.0, 1.0]), &mut h).unwrap();
/// assert!(h[0].abs() < 1e-14);
/// ```
///
/// # Errors
/// `Numerical` for a converged weight under
/// [`super::hessian_tangents::WEIGHT_FLOOR`], naming the root, its weight
/// and β.
#[debug_requires(
    le!(1, energies.len())
        && eq!(b.len(), energies.len())
        && eq!(total.len() % energies.len(), 0)
        && eq!(hessian.len(), (total.len() / energies.len()).pow(2)),
    "a root, a_r + p_r a root, dE/dx R × P and the Hessian P × P"
)]
pub fn dynamic_second(
    weights: Option<DynamicWeights>,
    (energies, b, total): (&[f64], &[f64], &[f64]),
    hessian: &mut [f64],
) -> Status {
    let Some(weights) = weights else {
        return Ok(());
    };
    weight_floor(weights, energies)?;
    let r = energies.len();
    let p = total.len() / r;
    // K_st = Σ_r b_r W″_rst: H″_xy = Σ_st K_st dE_s/dx dE_t/dy.
    let w2 = weights.hessian(energies);
    let k: Vec<f64> = (0..r * r)
        .map(|st| (0..r).map(|q| b[q] * w2[q + r * st]).sum())
        .collect();
    for y in 0..p {
        for x in 0..p {
            let (tx, ty) = (&total[r * x..][..r], &total[r * y..][..r]);
            hessian[x + p * y] += (0..r * r)
                .map(|st| k[st] * tx[st % r] * ty[st / r])
                .sum::<f64>();
        }
    }
    Ok(())
}
