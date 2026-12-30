//! Computes what dynamic weights add to the cubic past the fixed-weight
//! pieces at the converged weights, Eq. dw3 (`docs/nevpt2_cubic.md`,
//! "Dynamic weights").
//!
//! The terms are the W′ term's mix v and the Hessian's
//! [`crate::nevpt2::hessian::dynamic_first`] at each first-order
//! multiplier z^C (eq. dw3's ẇ^A z^C·D_B g_r), on the host: the
//! rank-`nroots` products
//!
//! ```text
//! Σ_(AB|C) Σ_r [ ẇ^C_r D_AB a_r + b_r Σ_st W″_rst D_AB E_s D_C E_t − μ^C_r ẅ^AB_r ]
//!   + Σ_r b_r Σ_stu W‴_rstu D_A E_s D_B E_t D_C E_u
//! ```
//!
//! with ẇ^A = W′ D_A E, ẅ^AB_r = Σ_s W′_rs D_AB E_s + Σ_st W″_rst D_A E_s
//! D_B E_t, b_r = a_r + p_r = −μ_r and eq. muA's closed form
//! μ^A_r = −(ṗ^A_r + p^Φ_r\[z^c,A\] + D_A a_r), D_A a_r = z·D_A g_r +
//! z^A·g_r. W′, W″ and W‴ are
//! [`fb_mcscf::dynamic_weights::DynamicWeights`]' at the roots' energies, so
//! each sums to 0 over r and over s.

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};

use crate::nevpt2::hessian_tangents::weight_floor;
use fb_mcscf::dynamic_weights::DynamicWeights;

/// The per-root scalars of [`dynamic_third`], R roots and n coordinates,
/// each in the caller's coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Roots<'a> {
    /// The roots' energies E_s, hartree.
    pub energies: &'a [f64],
    /// D_A E_s, each root's total first derivative, `R × n` at `s + R A`.
    pub total: &'a [f64],
    /// D_AB E_s, each root's second derivative along the first-order
    /// path, `R × n²` at `s + R (A + n B)`, symmetric in (A, B).
    pub second: &'a [f64],
    /// b_r = a_r + p_r: the multiplier dot z·g_r and the weight derivative
    /// p_r = ∂(E\[W\] + Φ^SA)/∂w_r.
    pub b: &'a [f64],
    /// D_AB a_r at the converged z, `R × n²` at `r + R (A + n B)`,
    /// symmetric in (A, B).
    pub a_second: &'a [f64],
    /// ṗ^A_r + p^Φ_r\[z^c,A\], the weight derivative's first derivative
    /// with Φ^SA's at z^c,A, `R × n` at `r + R A`.
    pub p_dot: &'a [f64],
    /// D_A a_r = z·D_A g_r + z^A·g_r, `R × n` at `r + R A`.
    pub a_dot: &'a [f64],
}

/// The module's products at `weights`, added into `cubic` (`n³` at
/// `(A n + B) n + C`, symmetric in (A, B, C)). With no dynamic `weights`
/// nothing is added.
///
/// ```
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// use fb_mrpt::nevpt2::cubic::dynamic::{Roots, dynamic_third};
///
/// // Two roots moving together, one coordinate: no weight moves at any
/// // order, and the multipliers' terms vanish with them.
/// let roots = Roots {
///     energies: &[-1.2, -1.0],
///     total: &[0.3, 0.3],
///     second: &[0.7, 0.7],
///     b: &[0.4, -0.1],
///     a_second: &[0.2, 0.5],
///     p_dot: &[0.1, 0.6],
///     a_dot: &[-0.3, 0.2],
/// };
/// let mut cubic = [0.0];
/// dynamic_third(Some(DynamicWeights::new(3.0).unwrap()), &roots, &mut cubic).unwrap();
/// assert!(cubic[0].abs() < 1e-14);
/// ```
///
/// # Errors
/// `Numerical` for a converged weight under
/// [`crate::nevpt2::hessian_tangents::WEIGHT_FLOOR`], naming the root, its
/// weight and β; nothing is added.
#[debug_requires(
    le!(1, roots.energies.len())
        && eq!(roots.b.len(), roots.energies.len())
        && eq!(roots.total.len() % roots.energies.len(), 0)
        && eq!(roots.p_dot.len(), roots.total.len())
        && eq!(roots.a_dot.len(), roots.total.len())
        && eq!(roots.second.len(), roots.total.len() * roots.total.len() / roots.energies.len())
        && eq!(roots.a_second.len(), roots.second.len())
        && eq!(cubic.len(), (roots.total.len() / roots.energies.len()).pow(3)),
    "a root, b a root, the first derivatives R × n, the second R × n² and the cubic n³"
)]
pub fn dynamic_third(
    weights: Option<DynamicWeights>,
    roots: &Roots<'_>,
    cubic: &mut [f64],
) -> Status {
    let Some(weights) = weights else {
        return Ok(());
    };
    let e = roots.energies;
    weight_floor(weights, e)?;
    let (total, second, b) = (roots.total, roots.second, roots.b);
    let r = e.len();
    let n = total.len() / r;
    let (w1, w2, w3) = (weights.jacobian(e), weights.hessian(e), weights.third(e));
    // ẇ^A_r and μ^A_r at r + R A.
    let w_dot: Vec<f64> = (0..r * n)
        .map(|i| {
            (0..r)
                .map(|s| w1[i % r + r * s] * total[s + r * (i / r)])
                .sum()
        })
        .collect();
    let mu: Vec<f64> = (roots.p_dot.iter().zip(roots.a_dot))
        .map(|(p, a)| -(p + a))
        .collect();
    // ẅ^AB_r at r + R (A + n B).
    let w_ddot: Vec<f64> = (0..r * n * n)
        .map(|i| {
            let (q, ab) = (i % r, i / r);
            let (da, db) = (&total[r * (ab % n)..][..r], &total[r * (ab / n)..][..r]);
            (0..r)
                .map(|s| {
                    w1[q + r * s] * second[s + r * ab]
                        + (0..r)
                            .map(|t| w2[q + r * (s + r * t)] * da[s] * db[t])
                            .sum::<f64>()
                })
                .sum()
        })
        .collect();
    // K_st = Σ_r b_r W″_rst and L_stu = Σ_r b_r W‴_rstu, symmetric.
    let k: Vec<f64> = (0..r * r)
        .map(|st| (0..r).map(|q| b[q] * w2[q + r * st]).sum())
        .collect();
    let l: Vec<f64> = (0..r * r * r)
        .map(|stu| (0..r).map(|q| b[q] * w3[q + r * stu]).sum())
        .collect();
    // Σ_s K_st D_AB E_s and Σ_st L_stu D_A E_s D_B E_t at t (or u) + R (A + n B).
    let ke: Vec<f64> = (0..r * n * n)
        .map(|i| {
            let (t, ab) = (i % r, i / r);
            (0..r).map(|s| k[s + r * t] * second[s + r * ab]).sum()
        })
        .collect();
    let le: Vec<f64> = (0..r * n * n)
        .map(|i| {
            let (u, ab) = (i % r, i / r);
            let (da, db) = (&total[r * (ab % n)..][..r], &total[r * (ab / n)..][..r]);
            (0..r * r)
                .map(|st| l[st + r * r * u] * da[st % r] * db[st / r])
                .sum()
        })
        .collect();
    // One split, (AB|C), at ab = A + n B.
    let split = |ab: usize, c: usize| -> f64 {
        (0..r)
            .map(|q| {
                w_dot[q + r * c] * roots.a_second[q + r * ab] - mu[q + r * c] * w_ddot[q + r * ab]
                    + ke[q + r * ab] * total[q + r * c]
            })
            .sum()
    };
    for (i, out) in cubic.iter_mut().enumerate() {
        let (a, bb, c) = (i / (n * n), (i / n) % n, i % n);
        let third: f64 = (0..r)
            .map(|u| le[u + r * (a + n * bb)] * total[u + r * c])
            .sum();
        *out += split(a + n * bb, c) + split(a + n * c, bb) + split(bb + n * c, a) + third;
    }
    Ok(())
}
