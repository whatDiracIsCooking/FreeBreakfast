//! Builds the NEVPT2 Hessian's own parts, for the steps to assemble
//! (`docs/nevpt2_hessian.md`, "The single-state assembly", "The QD
//! Hessian").
//!
//! They are the port of the crate half of
//! `cpp-final:src/hessian/df_sc_nevpt2.cpp`'s assembly and its README's
//! "The SC-NEVPT2 Hessian" ("E_corr + Φ: what the HVP leaves", "The κ_oo
//! rows", "Coordinates, and the empty perturbers", "Mixing inactive
//! pairs"). Each part is over any adjoint (h̄, Λ) and source term X, so
//! the QD Lagrangian's serves as well; and of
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

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, OP_N, Part, part};

mod degenerate;
mod dynamic;
mod eigenvector;
mod product_terms;
mod rotation;
mod w_pass;

pub use degenerate::{
    DegenerateTerms, PairReadings, QdReading, ReadingPoint, ReadingRun, clusters,
    degenerate_pairing, degenerate_pairs, degenerate_part, degenerate_readings,
    degenerate_readings_scratch, degenerate_scratch, degenerate_terms,
};
pub use dynamic::{dynamic_first, dynamic_second};
pub use eigenvector::{EigenvectorResponse, eigenvector_response};
pub use product_terms::{
    ProductTerms, breaking_pairs, sc_product_terms, sc_product_terms_direction,
    sc_product_terms_scratch,
};
pub use rotation::{RotationTerms, rotation_scratch, rotation_terms, rotation_x};
pub use w_pass::{WRows, WRun, WSource, w_pass, w_pass_scratch};

/// The coordinates' rows are orthonormal to this (Q Qᵀ = 1), so that
/// Q H Qᵀ is the Hessian in them.
const ORTHONORMAL: f64 = 1e-10;

/// The displacement, in bohr along a coordinate, within which a canonical
/// inactive pair may not mix (t_mix = 1 / 2|κ_oo|, the module's "Mixing
/// inactive pairs"): `cpp-final`'s `kScNevpt2MixStep`.
pub const MIX_STEP: f64 = 1e-3;

/// k coordinates q_i = Σ_x Q_ix R_x over `n_x` Cartesian ones, their rows
/// orthonormal (the module's "Coordinates").
///
/// ```
/// use fb_mrpt::nevpt2::hessian::Coordinates;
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
    pub fn cartesian(n_x: usize) -> Self {
        let rows = (0..n_x * n_x)
            .map(|k| f64::from(u8::from(k / n_x == k % n_x)))
            .collect();
        Self { rows, n_x }
    }

    /// The coordinates whose rows are `rows`, row i at `i n_x`.
    ///
    /// # Errors
    /// `InvalidConfig` for rows that are not whole rows of `n_x`, none, or
    /// not orthonormal within 1e-10, naming the pair.
    pub fn new(rows: Vec<f64>, n_x: usize) -> Result<Self> {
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
        Ok(Self { rows, n_x })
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
        #[expect(clippy::disallowed_macros, reason = "two k-sized products on the host")]
        let mut qp = vec![0.0; k * n];
        for y in 0..n {
            for x in 0..n {
                let pxy = p[x + n * y];
                for i in 0..k {
                    qp[i + k * y] += q[i * n + x] * pxy;
                }
            }
        }
        #[expect(clippy::disallowed_macros, reason = "two k-sized products on the host")]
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
    /// use fb_mrpt::nevpt2::hessian::Coordinates;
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
        #[expect(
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
        #[expect(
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

/// Adds a chunk of `count` Cartesian coordinates' columns, times Qᵀ, into
/// the k coordinates' stack (the module's "Coordinates").
///
/// `stack += chunk · Qᵀ[x0 .. x0 + count]`: the chunk's columns are `rows`
/// doubles each (from `x0`, column-major, as `hessian_tangents::tangents`
/// writes them) and the stack is `rows × k` column-major. `q_t` is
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
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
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

/// Returns the smallest mixing step t_mix = 1 / 2|κ_oo,pq| over every
/// coordinate and every core–core and virtual–virtual pair, κ_oo = κ −
/// κ_nr (the module's "Mixing inactive pairs").
///
/// `kappa` and `kappa_nr` are k stacks of `n_mo²` column-major (κ_pq at
/// `p + n_mo q`) on the host, `epsilon` the orbital energies over every
/// orbital, the core the first `core` orbitals and the active the next
/// `act`. Infinite where nothing mixes.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::mixing_step;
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
