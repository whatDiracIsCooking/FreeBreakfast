//! The atom's spin-free X2C, one radial block per angular momentum l, in
//! the shape `fb-stamps` would carry it (#5449; `notes/atomic.md` is the
//! account and the derivations).
//!
//! An atom at the origin in an uncontracted set: each shell one primitive
//! `c r^l e^{−α r²} Y_lm`, `c` its coefficient over the normalized
//! primitive (a basis document's, not
//! [`ShellStamp::primitive_normalized`]'s). The nucleus is a point charge
//! or a normalized Gaussian one at the origin ([`Nucleus`], #5646). Every
//! one-centre one-electron operator of such a nucleus is `δ_ll' δ_mm'` times a radial `n_l × n_l`
//! matrix over the l's exponents, the same for each of the `2l + 1` m's, so
//! the whole X2C is done per l:
//!
//! - [`radial_block`]: the radial `S`, `T`, `V` and `W = p·Vp`, each in
//!   closed form (`notes/atomic.md`, "The radial integrals" and "A Gaussian
//!   nucleus").
//! - [`x2c_block`]: the modified Dirac problem of dimension `2 n_l` and its
//!   decoupling, the block's `X`, `R`, `h_X2C` and its `n_l`
//!   positive-energy eigenvalues.
//! - [`atomic_x2c`]: every l of an element's shells, and
//!   [`AtomicX2c::expand`], any per-l matrix expanded to the atom's
//!   spherical AO block in the shells' order (each l block repeated over
//!   its `2l + 1` m's, zero between different l or m).
//!
//! Matrices are column-major `n × n` `Vec<f64>`, as [`crate::linalg`]'s.

use contracts::debug_requires;
use faer::linalg::solvers::Solve;
use faer::{Mat, MatRef};
use fb_basis::ShellStamp;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::{double_factorial_odd, factorial};

use crate::linalg::{eigh, eigh_generalized, inverse_sqrt};

/// The atom's nuclear charge distribution, of total charge `Z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nucleus {
    /// A point charge, the kernel `−Z / r`.
    Point,
    /// The normalized Gaussian `Z (ζ/π)^{3/2} e^{−ζ r²}`, the kernel
    /// `−Z erf(√ζ r) / r` (`crate::gaussian_nucleus`'s model, `ζ` its
    /// [`crate::gaussian_nucleus::zeta`]).
    Gaussian {
        /// The exponent `ζ`, bohr⁻².
        zeta: f64,
    },
}

/// One l's radial one-electron matrices over its exponents, each
/// column-major `n × n`, `n = exponents.len()`.
#[derive(Clone, Debug)]
pub struct RadialBlock {
    /// The angular momentum.
    pub l: i32,
    /// The exponents, in the shells' order.
    pub exponents: Vec<f64>,
    /// Each function's coefficient over its normalized primitive.
    pub coefficients: Vec<f64>,
    /// The overlap.
    pub s: Vec<f64>,
    /// The kinetic energy, `−½ ∇²`.
    pub t: Vec<f64>,
    /// The attraction to the nucleus, `−Z / r` for a point one.
    pub v: Vec<f64>,
    /// `W = p·Vp = ⟨∇μ| V |∇ν⟩`.
    pub w: Vec<f64>,
}

impl RadialBlock {
    /// The number of functions, `n_l`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.exponents.len()
    }

    /// Whether the block has no function.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.exponents.is_empty()
    }
}

/// One l's spin-free X2C: its radial integrals and decoupling, each matrix
/// column-major `n_l × n_l`.
#[derive(Clone, Debug)]
pub struct X2cBlock {
    /// The radial S, T, V and W the block is built from.
    pub radial: RadialBlock,
    /// The decoupling `X = C_S C_L⁻¹` of the positive-energy solutions.
    pub x: Vec<f64>,
    /// The renormalization `R = S^{−1/2} (S^{−1/2} S̃ S^{−1/2})^{−1/2}
    /// S^{1/2}`, `S̃ = S + Xᵀ T X / 2c²`.
    pub r: Vec<f64>,
    /// `h_X2C = Rᵀ [V + T X + Xᵀ T + Xᵀ (W/4c² − T) X] R`.
    pub h: Vec<f64>,
    /// The `n_l` positive-energy eigenvalues of the `2 n_l` problem,
    /// ascending: the spectrum of `(h, S)`.
    pub energies: Vec<f64>,
}

/// An atom's spin-free X2C over its shells: one [`X2cBlock`] per l
/// present, l ascending, and where each shell sits in its block.
#[derive(Clone, Debug)]
pub struct AtomicX2c {
    /// The nuclear charge.
    pub z: i32,
    /// One block per l present, l ascending.
    pub blocks: Vec<X2cBlock>,
    /// Per shell, in the given order: its block in `blocks` and its index
    /// in that block.
    shells: Vec<(usize, usize)>,
}

impl AtomicX2c {
    /// The block of angular momentum `l`, if the shells have one.
    #[must_use]
    pub fn block(&self, l: i32) -> Option<&X2cBlock> {
        self.blocks.iter().find(|b| b.radial.l == l)
    }

    /// The number of spherical AOs, `Σ (2l + 1)` over the shells.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.shells
            .iter()
            .map(|&(b, _)| self.function_count(b))
            .sum()
    }

    /// The per-l matrix `pick` chooses (say `|b| &b.h`, or
    /// `|b| &b.radial.s`) expanded to the atom's spherical AO block,
    /// column-major `nao × nao`, the AOs shell by shell in the given order,
    /// each shell's `2l + 1` m's together: `(μ, ν)` is the block's
    /// `(i, j)` where μ and ν are the same m of the block's shells `i` and
    /// `j`, and zero otherwise. A non-symmetric `pick` (`X`, `R`) keeps
    /// its orientation.
    #[must_use]
    pub fn expand(&self, pick: impl Fn(&X2cBlock) -> &[f64]) -> Vec<f64> {
        let nao = self.nao();
        let mut offsets = Vec::with_capacity(self.shells.len());
        let mut offset = 0;
        for &(b, _) in &self.shells {
            offsets.push(offset);
            offset += self.function_count(b);
        }
        let mut out = vec![0.0; nao * nao];
        for (&(bj, j), &oj) in self.shells.iter().zip(&offsets) {
            for (&(bi, i), &oi) in self.shells.iter().zip(&offsets) {
                if bi != bj {
                    continue;
                }
                let block = &self.blocks[bi];
                let value = pick(block)[i + j * block.radial.len()];
                for m in 0..self.function_count(bi) {
                    out[(oi + m) + (oj + m) * nao] = value;
                }
            }
        }
        out
    }

    /// `2l + 1` of block `b`.
    fn function_count(&self, b: usize) -> usize {
        let l = usize::try_from(self.blocks[b].radial.l).unwrap_or_default();
        2 * l + 1
    }
}

/// The radial S, T, V and W of angular momentum `l` over the functions
/// `coefficient · N(α) r^l e^{−α r²}`, `N(α)` the radial norm, of a
/// nucleus of charge `z`, each in closed form (`notes/atomic.md`): with
/// `p = α + β`, `S = (2√(αβ)/p)^{l+3/2}`, `T = S (2l+3) αβ/p`, the point
/// charge's `V₀ = −Z S κ_l √(p/π)`, `κ_l = l! 2^{l+1}/(2l+1)!!`, and
/// `W = V₀ (p [l > 0] + 4(l+1) αβ/p)`, each times the two coefficients.
/// A [`Nucleus::Gaussian`] scales each power of the radial integrals by
/// `g_m = F_m(s) / F_m(1)`, `F_m(s) = ∫₀^s (1 − u²)^m du`,
/// `s = √(ζ/(p + ζ))`: `V = V₀ g_l` and
/// `W = V₀ (p [l > 0] ((2l+1) g_{l−1} − 2l g_l) + 4(l+1) αβ/p g_{l+1})`.
/// [`Nucleus::Point`] is the point charge's arithmetic as it was.
#[debug_requires(l >= 0, "l is an angular momentum")]
#[debug_requires(eq!(exponents.len(), coefficients.len()), "one coefficient per exponent")]
#[debug_requires(exponents.iter().all(|&a| a > 0.0), "every exponent is positive")]
#[debug_requires(
    match nucleus { Nucleus::Point => true, Nucleus::Gaussian { zeta } => zeta > 0.0 },
    "a Gaussian nucleus's exponent is positive"
)]
#[must_use]
pub fn radial_block(
    z: f64,
    l: i32,
    exponents: &[f64],
    coefficients: &[f64],
    nucleus: Nucleus,
) -> RadialBlock {
    let n = exponents.len();
    let lf = f64::from(l);
    let kappa = factorial(l) * 2.0_f64.powi(l + 1) / double_factorial_odd(2 * l + 1);
    let mut s = vec![0.0; n * n];
    let mut t = vec![0.0; n * n];
    let mut v = vec![0.0; n * n];
    let mut w = vec![0.0; n * n];
    for (j, (&b, &cb)) in exponents.iter().zip(coefficients).enumerate() {
        for (i, (&a, &ca)) in exponents.iter().zip(coefficients).enumerate() {
            let p = a + b;
            let ab = a * b;
            let overlap = (2.0 * ab.sqrt() / p).powf(lf + 1.5);
            let attraction = -z * overlap * kappa * (p / std::f64::consts::PI).sqrt();
            let centrifugal = if l > 0 { p } else { 0.0 };
            let cc = ca * cb;
            let k = i + j * n;
            s[k] = cc * overlap;
            t[k] = cc * overlap * (2.0 * lf + 3.0) * ab / p;
            match nucleus {
                Nucleus::Point => {
                    v[k] = cc * attraction;
                    w[k] = cc * attraction * (centrifugal + 4.0 * (lf + 1.0) * ab / p);
                }
                Nucleus::Gaussian { zeta } => {
                    let [below, at, above] = screening(l, p, zeta);
                    let centrifugal = if l > 0 {
                        p * ((2.0 * lf + 1.0) * below - 2.0 * lf * at)
                    } else {
                        0.0
                    };
                    v[k] = cc * attraction * at;
                    w[k] = cc * attraction * (centrifugal + 4.0 * (lf + 1.0) * ab / p * above);
                }
            }
        }
    }
    RadialBlock {
        l,
        exponents: exponents.to_vec(),
        coefficients: coefficients.to_vec(),
        s,
        t,
        v,
        w,
    }
}

/// `[g_{l−1}, g_l, g_{l+1}]` of a pair of exponent sum `p` in the Gaussian
/// nucleus of exponent `zeta`: `g_m = F_m(s) / F_m(1)`,
/// `F_m(s) = ∫₀^s (1 − u²)^m du`, `s² = ζ/(p + ζ)`, each the ratio of
/// `∫₀^∞ r^{2m+1} e^{−p r²} erf(√ζ r) dr` to its point limit
/// (`notes/atomic.md`, "A Gaussian nucleus"). Both `F`s by the upward
/// recurrence `F_m = (s (1 − s²)^m + 2m F_{m−1}) / (2m + 1)`, `F_0 = s`,
/// every term positive, with `1 − s² = p/(p + ζ)` formed directly. `g_{−1}`
/// (l = 0) is returned as 0: its coefficient is.
fn screening(l: i32, p: f64, zeta: f64) -> [f64; 3] {
    let s = (zeta / (p + zeta)).sqrt();
    let cos2 = p / (p + zeta);
    let (mut f, mut f1, mut power) = (s, 1.0, 1.0);
    let mut g = vec![f / f1];
    for m in 1..=l + 1 {
        let mf = f64::from(m);
        power *= cos2;
        f = (s * power + 2.0 * mf * f) / (2.0 * mf + 1.0);
        f1 = 2.0 * mf * f1 / (2.0 * mf + 1.0);
        g.push(f / f1);
    }
    let at = usize::try_from(l).unwrap_or_default();
    let below = if at > 0 { g[at - 1] } else { 0.0 };
    [below, g[at], g[at + 1]]
}

/// The spin-free X2C of one radial block at speed of light `c`: the
/// modified Dirac problem
/// `[[V, T], [T, W/4c² − T]] C = [[S, 0], [0, T/2c²]] C ε` of dimension
/// `2 n_l`, its upper `n_l` (positive-energy) solutions `[C_L; C_S]`, and
/// from them `X`, `R` and `h_X2C` ([`X2cBlock`]).
///
/// # Errors
///
/// [`Error::numerical`] if the metric or S is not positive definite, an
/// eigendecomposition does not converge, or `C_L` is singular.
#[debug_requires(!radial.is_empty(), "the block has a function")]
#[debug_requires(c > 0.0, "c is a speed")]
pub fn x2c_block(radial: RadialBlock, c: f64) -> Result<X2cBlock> {
    let n = radial.len();
    let m = |a: &[f64]| MatRef::from_column_major_slice(a, n, n).to_owned();
    let (s, t, v, w) = (m(&radial.s), m(&radial.t), m(&radial.v), m(&radial.w));
    let c2 = c * c;
    let n2 = 2 * n;
    let lower = &w * faer::Scale(0.25 / c2) - &t;
    let small_metric = &t * faer::Scale(0.5 / c2);
    let hamiltonian = Mat::from_fn(n2, n2, |i, j| match (i < n, j < n) {
        (true, true) => v[(i, j)],
        (true, false) => t[(i, j - n)],
        (false, true) => t[(i - n, j)],
        (false, false) => lower[(i - n, j - n)],
    });
    let metric = Mat::from_fn(n2, n2, |i, j| match (i < n, j < n) {
        (true, true) => s[(i, j)],
        (false, false) => small_metric[(i - n, j - n)],
        _ => 0.0,
    });
    let (values, vectors) = eigh_generalized(&to_vec(&hamiltonian), &to_vec(&metric), n2)?;
    let vectors = MatRef::from_column_major_slice(&vectors, n2, n2);
    let large = vectors.submatrix(0, n, n, n);
    let small = vectors.submatrix(n, n, n, n);
    // X C_L = C_S, as C_Lᵀ Xᵀ = C_Sᵀ.
    let lu = large.transpose().partial_piv_lu();
    let x = lu.solve(small.transpose()).transpose().to_owned();
    if !x.as_ref().is_all_finite() {
        return Err(Error::numerical(format!(
            "the l = {} block's C_L is singular",
            radial.l
        )));
    }
    let tx = &t * &x;
    let modified = &s + x.transpose() * &tx * faer::Scale(0.5 / c2);
    let r = Renormalization::new(&radial.s, &modified)?.r;
    let h_fw = &v + &tx + tx.transpose() + x.transpose() * &lower * &x;
    let h = r.transpose() * &h_fw * &r;
    Ok(X2cBlock {
        x: to_vec(&x),
        r: to_vec(&r),
        h: to_vec(&h),
        energies: values[n..].to_vec(),
        radial,
    })
}

/// The renormalization `R = S^{−1/2} (S^{−1/2} S̃ S^{−1/2})^{−1/2} S^{1/2}`,
/// formed in S's eigenbasis, `S = U diag(λ) Uᵀ`:
/// `R = U [λ_i^{−1/2} (M^{−1/2})_ij λ_j^{1/2}] Uᵀ`,
/// `M = λ^{−1/2} Uᵀ S̃ U λ^{−1/2}`, the form the spin-free X2C modules take.
///
/// Formed as a product of dense `S^{−1/2}`, `M^{−1/2}` and `S^{1/2}`, R loses
/// its small elements to the rounding of `S^{−1/2}`'s largest: 9e-4 hartree
/// of Au's contracted `h_X2C`, whose uncontracted p set has cond(S) = 6.6e12
/// (#6168, #6427).
pub(crate) struct Renormalization {
    /// S's eigenvalues, ascending, all positive.
    pub lambda: Vec<f64>,
    /// S's eigenvectors, `U`.
    pub u: Mat<f64>,
    /// `M`, over S's eigenvectors, column-major.
    pub middle: Vec<f64>,
    /// `M^{−1/2}`, over S's eigenvectors.
    pub middle_inverse_half: Mat<f64>,
    /// `R`, over the basis.
    pub r: Mat<f64>,
}

impl Renormalization {
    /// `R` of the overlap `s`, column-major, and `modified = S̃`.
    ///
    /// # Errors
    ///
    /// A numerical one when S has an eigenvalue that is not positive;
    /// [`eigh`]'s and [`inverse_sqrt`]'s.
    pub(crate) fn new(s: &[f64], modified: &Mat<f64>) -> Result<Self> {
        let n = modified.nrows();
        let m = |a: &[f64]| MatRef::from_column_major_slice(a, n, n).to_owned();
        let (lambda, u) = eigh(s, n)?;
        if lambda[0] <= 0.0 {
            return Err(Error::numerical(format!(
                "S has the eigenvalue {:e}",
                lambda[0]
            )));
        }
        let u = m(&u);
        let rotated = u.transpose() * modified * &u;
        let middle = to_vec(&Mat::from_fn(n, n, |i, j| {
            rotated[(i, j)] / (lambda[i].sqrt() * lambda[j].sqrt())
        }));
        let middle_inverse_half = m(&inverse_sqrt(&middle, n)?);
        let scaled = Mat::from_fn(n, n, |i, j| {
            middle_inverse_half[(i, j)] * lambda[j].sqrt() / lambda[i].sqrt()
        });
        let r = &u * &scaled * u.transpose();
        Ok(Self {
            lambda,
            u,
            middle,
            middle_inverse_half,
            r,
        })
    }
}

/// The spin-free X2C of an atom of charge `z` at the origin over `shells`,
/// each one primitive (an uncontracted set, its coefficients over the
/// normalized primitive as a basis document gives them), at speed of light
/// `c`, its nucleus `nucleus`: one [`x2c_block`] per l present.
///
/// # Errors
///
/// [`x2c_block`]'s, for any l.
#[debug_requires(shells.iter().all(|s| s.nprimitives() == 1), "every shell is one primitive")]
pub fn atomic_x2c(z: i32, shells: &[ShellStamp], c: f64, nucleus: Nucleus) -> Result<AtomicX2c> {
    let mut momenta: Vec<i32> = shells.iter().map(ShellStamp::angular_momentum).collect();
    momenta.sort_unstable();
    momenta.dedup();
    let mut placed = vec![(0, 0); shells.len()];
    let blocks = momenta
        .iter()
        .enumerate()
        .map(|(b, &l)| {
            let (mut exponents, mut coefficients) = (Vec::new(), Vec::new());
            for (k, shell) in shells.iter().enumerate() {
                if shell.angular_momentum() == l {
                    placed[k] = (b, exponents.len());
                    exponents.push(shell.primitives()[0].exponent);
                    coefficients.push(shell.primitives()[0].coefficient);
                }
            }
            x2c_block(
                radial_block(f64::from(z), l, &exponents, &coefficients, nucleus),
                c,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(AtomicX2c {
        z,
        blocks,
        shells: placed,
    })
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
