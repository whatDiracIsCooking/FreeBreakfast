//! The analytic nuclear Hessian of the DF-CCSD energy, in the MO basis, on
//! one GPU: the 2n+1 form of the gradient's Lagrangian, as
//! `docs/mp2_hessian.md` writes the DF-MP2 one, with CCSD's Λ in place of
//! MP2's Hylleraas functional.
//!
//! # The Lagrangian and its second derivative
//!
//! With the unrelaxed densities of [`crate::rdm`] at the converged Λ, and
//! z̄ and W of [`crate::response`], the gradient is the partial derivative
//! in a coordinate of
//!
//! ```text
//! L(t, C; R) = Σ h D(t) + ½ Σ (pq|rs) Γ(t) + Σ z̄_ai f_ai − Σ W (S − 1) + V_nn
//! ```
//!
//! linear in the MO-basis integrals `h`, `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`,
//! `f = h + G(D_HF)` and S, a polynomial in the amplitudes t, and
//! stationary in t (Λ's equations) and in every variation of the orbitals,
//! unitary or not (z̄'s and W's). Its value is the energy wherever t
//! solves the amplitude equations and the orbitals are orthonormal RHF
//! ones. So the second derivative is the mixed derivative of L along the
//! linear path
//!
//! ```text
//! t = t0 + Σ_x ξ_x t^x,    C = C0 (1 + Σ_x ξ_x U^x)
//! ```
//!
//! at Λ, z̄ and W fixed: the path's second-order part multiplies L's
//! gradient in t and C, which is zero, and the multipliers' first-order
//! parts multiply their constraints' first derivatives, which are zero
//! when t^x and U^x are the exact first-order responses. **U^x** is the
//! RHF's (the CPHF on its virtual-occupied block; `U + Uᵀ = −S^[x]`;
//! `U_oo′ = −½ S^[x]_oo′`, `U_vv′ = −½ S^[x]_vv′`, the orbitals'
//! invariance making either block free) and **t^x** solves the
//! first-order amplitude equations in the orbitals the path moves to,
//! whose first-order Fock matrix is not diagonal:
//!
//! ```text
//! J t^x = −R(t0; I^x),    J = ∂N/∂t − D
//! ```
//!
//! R the residual, linear in the integrals I, so that its first-order part
//! at fixed t0 is the residual at the first-order integrals I^x: the
//! numerator of [`crate::ccsd::numerator`] at the blocks of `(pq|rs)^x`
//! plus the Fock terms at `f^x`'s occupied and virtual blocks (its
//! virtual-occupied block is the CPHF's residual, zero).
//!
//! # The first-order quantities
//!
//! Brackets are fixed-orbital derivatives at C0 (from
//! [`crate::derivatives`]), B^[x] in the half gauge, `r^x = B^[x] − ½ m^x B`
//! the fit's whole response, `m^x = L⁻¹ M^x L⁻ᵀ`; for X a matrix or each
//! Q's slice of a three-index one, `ρ^x[X] = U^xᵀ X + X U^x`.
//!
//! ```text
//! F^[x] = h^[x] + G^[x](D_HF)          G^[x] the G of (pq|rs)^[x] = B^[x]·B + B·B^[x]
//! (ε_a − ε_i) U_ai + Σ_bj [4 (ai|bj) − (ab|ij) − (aj|bi)] U_bj
//!       = −F^[x]_ai + ε_i S^[x]_ai + G(2 S^[x]_oo)_ai            the CPHF
//! f^x = F^[x] + U^xᵀ f + f U^x + G(Y^x),  Y^x_rs = 2 (U^x_rs [s occ] + U^x_sr [r occ])
//! h^x = h^[x] + ρ^x[h],   B̃^x = B^[x] + ρ^x[B],   (pq|rs)^x = B̃^x·B + B·B̃^x
//! ```
//!
//! # The Hessian
//!
//! With `Γ·X` for `Σ_rs Γ_pqrs X_Q,rs`, Γ3 = Γ·B, and D, Γ, W a set's
//! relaxed densities (the reference's and z̄'s parts in them):
//!
//! ```text
//! H_xy = explicit                     every integral's second derivative at fixed D, Γ, W
//!      + Σ_Q r^x·(Γ·r^y)              the fit's cross term
//!      + D·rot^xy(h) − W·rot^xy(S)
//!      + B^[x]·(P^y + Γ·ρ^y) + B^[y]·(P^x + Γ·ρ^x) + ρ^x·(Γ·ρ^y) + 2 U^x·K^y
//!      + [amplitudes]
//! rot^xy(A) = U^xᵀ A^[y] + A^[y] U^x + U^yᵀ A^[x] + A^[x] U^y + U^xᵀ A U^y + U^yᵀ A U^x
//! P^y = U^y Γ3 + Γ3 U^yᵀ,   K^y_tp = Σ_Q (B U^y Γ3)_Q,tp,   ρ^x = ρ^x[B]
//! [amplitudes] = h^y·D^(x) + B̃^y·Γ3^(x) + h^x·D^(y) + B̃^x·Γ3^(y) + t^x·L_tt·t^y
//! ```
//!
//! the third and fourth lines the orbitals' rotations of `h`, S and
//! `(pq|rs)` at second order (single-index rotations of the first-order
//! integrals and two-index ones of the zeroth), and the last the
//! amplitudes' part, D^(x), Γ^(x) the first derivatives of the unrelaxed
//! densities along t^x at fixed Λ, Γ3^(x) = Γ^(x)·B. The SCF's Hessian is
//! the same at its own densities, with no amplitudes' part: the run's
//! `hessian.npy` checks every line but the last.
//!
//! **The densities' derivatives in t are taken exactly.** D(t), Γ(t), the
//! numerator N(t) and the energy Φ(t) = Σ h D(t) + ½ Σ (pq|rs) Γ(t) are
//! polynomials in t, of degree at most four in N; their derivatives along
//! a direction are taken by the central stencil over ±1…±4 steps, exact
//! for a polynomial of degree eight (first) or nine (second), so it carries
//! no step error, only rounding; the stencil over ±1…±3 beside it, exact
//! to six and seven, is the check that the degree is within them.
//! `t^x·L_tt·t^y` is polarized: `½ [Φ″(t^x + t^y) − Φ″(t^x) − Φ″(t^y)]`.

use crate::ccsd::{Diis, Eris, add_symmetrized, numerator};
use crate::derivatives::{Explicit, FirstOrder};
use crate::gpu::{Gpu, Result, Tensor};
use crate::rdm;
use crate::response::{Kept, Zeroth, g_of, three_index, z_vector};

/// The stencils' weights over `k = 1..=m` for the first derivative
/// (`Σ c_k (f_k − f_−k)`) and the second (`c_0 f_0 + Σ c_k (f_k + f_−k)`).
const FIRST: [&[f64]; 2] = [
    &[3.0 / 4.0, -3.0 / 20.0, 1.0 / 60.0],
    &[4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0],
];
const SECOND: [(f64, &[f64]); 2] = [
    (-49.0 / 18.0, &[3.0 / 2.0, -3.0 / 20.0, 1.0 / 90.0]),
    (
        -205.0 / 72.0,
        &[8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0],
    ),
];

/// The step along a direction whose largest element is `max`: about the
/// size of the zeroth-order amplitudes, so every term of the polynomial
/// is of one size.
fn step_for(max: f64) -> f64 {
    if max > 0.0 { 0.05 / max } else { 1.0 }
}

/// `y += alpha x`, any rank up to four.
fn axpy(gpu: &Gpu, alpha: f64, x: &Tensor<'_>, y: &mut Tensor<'_>) -> Result<()> {
    let axes = &"pqrs"[..x.dims.len()];
    gpu.add_permuted(alpha, &format!("{axes}->{axes}"), x, 1.0, y)
}

/// `Σ x y` over every element, any rank up to four.
fn dot(gpu: &Gpu, x: &Tensor<'_>, y: &Tensor<'_>) -> Result<f64> {
    let axes = &"pqrs"[..x.dims.len()];
    let mut s = gpu.zeros(&[])?;
    gpu.einsum(1.0, &format!("{axes},{axes}->"), x, y, 0.0, &mut s)?;
    Ok(gpu.download(&s)?[0])
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The amplitudes `(t1, t2)` with `w · (d1, d2)` added.
fn shifted<'g>(
    gpu: &'g Gpu,
    (t1, t2): (&Tensor<'_>, &Tensor<'_>),
    (d1, d2): (&Tensor<'_>, &Tensor<'_>),
    w: f64,
) -> Result<(Tensor<'g>, Tensor<'g>)> {
    let mut a = gpu.copy(t1)?;
    axpy(gpu, w, d1, &mut a)?;
    let mut b = gpu.copy(t2)?;
    axpy(gpu, w, d2, &mut b)?;
    Ok((a, b))
}

/// The first derivative at `w = 0` of `f(w)`, a list of tensors, by the
/// stencil `m` (0: ±3 steps, 1: ±4) at step `h`.
fn first_derivative<'g>(
    gpu: &'g Gpu,
    m: usize,
    h: f64,
    mut f: impl FnMut(f64) -> Result<Vec<Tensor<'g>>>,
) -> Result<Vec<Tensor<'g>>> {
    let mut out: Option<Vec<Tensor<'g>>> = None;
    for (k, &c) in FIRST[m].iter().enumerate() {
        let w = (k + 1) as f64 * h;
        for (sign, at) in [(1.0, w), (-1.0, -w)] {
            let values = f(at)?;
            match &mut out {
                None => {
                    let mut acc = Vec::new();
                    for v in &values {
                        let mut z = gpu.zeros(&v.dims)?;
                        axpy(gpu, sign * c / h, v, &mut z)?;
                        acc.push(z);
                    }
                    out = Some(acc);
                }
                Some(acc) => {
                    for (a, v) in acc.iter_mut().zip(&values) {
                        axpy(gpu, sign * c / h, v, a)?;
                    }
                }
            }
        }
    }
    Ok(out.expect("a stencil has steps"))
}

/// The second derivative at `w = 0` of a scalar `f(w)`, `f0 = f(0)`, by
/// the stencil `m` at step `h`.
fn second_derivative(
    m: usize,
    h: f64,
    f0: f64,
    mut f: impl FnMut(f64) -> Result<f64>,
) -> Result<f64> {
    let (c0, cs) = SECOND[m];
    let mut s = c0 * f0;
    for (k, &c) in cs.iter().enumerate() {
        let w = (k + 1) as f64 * h;
        s += c * (f(w)? + f(-w)?);
    }
    Ok(s / (h * h))
}

/// `M = L Lᵀ`, L lower, row-major `n × n`.
fn cholesky(n: usize, m: &[f64]) -> Result<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = m[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            if i == j {
                if s <= 0.0 {
                    return Err(format!("the metric is not positive definite at {i}"));
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// `L⁻¹ X`, X `n × n` row-major, L lower.
fn forward(n: usize, l: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = x.to_vec();
    for c in 0..n {
        for i in 0..n {
            let s: f64 = (0..i).map(|k| l[i * n + k] * y[k * n + c]).sum();
            y[i * n + c] = (y[i * n + c] - s) / l[i * n + i];
        }
    }
    y
}

fn transpose(n: usize, x: &[f64]) -> Vec<f64> {
    (0..n * n).map(|k| x[(k % n) * n + k / n]).collect()
}

/// `A B` of two `n × n` row-major matrices; `Aᵀ B` with `ta`.
fn matmul(n: usize, a: &[f64], ta: bool, b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = if ta { a[k * n + i] } else { a[i * n + k] };
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    c
}

fn frobenius(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `Uᵀ A + A U`, n × n row-major.
fn rotated(n: usize, u: &[f64], a: &[f64]) -> Vec<f64> {
    let x = matmul(n, u, true, a);
    let y = matmul(n, a, false, u);
    x.iter().zip(&y).map(|(p, q)| p + q).collect()
}

/// `ρ[X] = Uᵀ X_Q + X_Q U` for every Q of `x`, `[Q][p][q]`.
fn rotate_three<'g>(gpu: &'g Gpu, u: &Tensor<'_>, x: &Tensor<'_>) -> Result<Tensor<'g>> {
    let mut out = gpu.empty(&x.dims)?;
    gpu.einsum(1.0, "tp,Qtq->Qpq", u, x, 0.0, &mut out)?;
    gpu.einsum(1.0, "Qpt,tq->Qpq", x, u, 1.0, &mut out)?;
    Ok(out)
}

/// `Γ·X`: `Σ_rs Γ_pqrs X_Q,rs`.
fn gamma_on<'g>(gpu: &'g Gpu, gamma: &Tensor<'_>, x: &Tensor<'_>) -> Result<Tensor<'g>> {
    three_index(gpu, x, gamma)
}

/// The G of the integrals `a·b + b·a` at X:
/// `Σ_Q [a_Q (b_Q·X) + b_Q (a_Q·X)] − ½ Σ_Q (a_Q X b_Q + b_Q X a_Q)`.
fn g_pair<'g>(gpu: &'g Gpu, a: &Tensor<'_>, b: &Tensor<'_>, x: &Tensor<'_>) -> Result<Tensor<'g>> {
    let (q, n) = (a.dims[0], a.dims[1]);
    let mut g = gpu.zeros(&[n, n])?;
    for (l, r) in [(a, b), (b, a)] {
        let mut d = gpu.empty(&[q])?;
        gpu.einsum(1.0, "Qrs,rs->Q", r, x, 0.0, &mut d)?;
        gpu.einsum(1.0, "Qpq,Q->pq", l, &d, 1.0, &mut g)?;
        let mut y = gpu.empty(&[q, n, n])?;
        gpu.einsum(1.0, "Qpr,rs->Qps", l, x, 0.0, &mut y)?;
        gpu.einsum(-0.5, "Qps,Qsq->pq", &y, r, 1.0, &mut g)?;
    }
    Ok(g)
}

/// The seven blocks of `a·b + b·a`, `a` and `b` whole `[Q][p][q]`, as
/// [`Eris`] (its B blocks `a`'s).
fn eris_pair<'g>(gpu: &'g Gpu, a: &Tensor<'_>, b: &Tensor<'_>, o: usize) -> Result<Eris<'g>> {
    let (q, n) = (a.dims[0], a.dims[1]);
    let v = n - o;
    let blocks = |x: &Tensor<'_>| -> Result<[Tensor<'g>; 3]> {
        Ok([
            gpu.block(x, &[0, 0, 0], &[q, o, o])?,
            gpu.block(x, &[0, 0, o], &[q, o, v])?,
            gpu.block(x, &[0, o, o], &[q, v, v])?,
        ])
    };
    let [aoo, aov, avv] = blocks(a)?;
    let [boo, bov, bvv] = blocks(b)?;
    let pair = |spec: &str,
                (al, ar): (&Tensor<'_>, &Tensor<'_>),
                (bl, br): (&Tensor<'_>, &Tensor<'_>),
                dims: &[usize]| {
        let mut t = gpu.empty(dims)?;
        gpu.einsum(1.0, spec, al, br, 0.0, &mut t)?;
        gpu.einsum(1.0, spec, bl, ar, 1.0, &mut t)?;
        Ok::<_, String>(t)
    };
    Ok(Eris {
        oooo: pair("Qij,Qkl->ijkl", (&aoo, &aoo), (&boo, &boo), &[o, o, o, o])?,
        ovoo: pair("Qia,Qjk->iajk", (&aov, &aoo), (&bov, &boo), &[o, v, o, o])?,
        oovv: pair("Qij,Qab->ijab", (&aoo, &avv), (&boo, &bvv), &[o, o, v, v])?,
        ovvo: pair("Qia,Qjb->iabj", (&aov, &aov), (&bov, &bov), &[o, v, v, o])?,
        ovov: pair("Qia,Qjb->iajb", (&aov, &aov), (&bov, &bov), &[o, v, o, v])?,
        ovvv: pair("Qia,Qbc->iabc", (&aov, &avv), (&bov, &bvv), &[o, v, v, v])?,
        vvvv: pair("Qab,Qcd->abcd", (&avv, &avv), (&bvv, &bvv), &[v, v, v, v])?,
        boo: aoo,
        bov: aov,
        bvv: avv,
    })
}

/// The residual's Fock terms at a Fock matrix with no
/// virtual-occupied block: `f_ac t_ic − f_ki t_ka` and
/// `P(ij,ab) [f_ac t_ijcb − f_ki t_kjab]`, added into `(r1, r2)`.
fn add_fock_terms(
    gpu: &Gpu,
    f: &Tensor<'_>,
    (t1, t2): (&Tensor<'_>, &Tensor<'_>),
    (r1, r2): (&mut Tensor<'_>, &mut Tensor<'_>),
) -> Result<()> {
    let (o, v) = (t1.dims[0], t1.dims[1]);
    let f_oo = gpu.block(f, &[0, 0], &[o, o])?;
    let f_vv = gpu.block(f, &[o, o], &[v, v])?;
    gpu.einsum(1.0, "ac,ic->ia", &f_vv, t1, 1.0, r1)?;
    gpu.einsum(-1.0, "ki,ka->ia", &f_oo, t1, 1.0, r1)?;
    let mut tmp = gpu.empty(&t2.dims)?;
    gpu.einsum(1.0, "ac,ijcb->ijab", &f_vv, t2, 0.0, &mut tmp)?;
    gpu.einsum(-1.0, "ki,kjab->ijab", &f_oo, t2, 1.0, &mut tmp)?;
    add_symmetrized(gpu, 1.0, &tmp, r2)
}

/// The zeroth order the Hessian reads beside [`Zeroth`].
pub struct Ground<'a, 'g> {
    pub e: &'a Eris<'g>,
    pub eps: &'a [f64],
    pub eps_dev: &'a Tensor<'g>,
    pub t1: &'a Tensor<'g>,
    pub t2: &'a Tensor<'g>,
    pub l1: &'a Tensor<'g>,
    pub l2: &'a Tensor<'g>,
    pub zeroth: &'a Zeroth<'g>,
}

/// The fit: each aux function's atom, and the metric `(P|Q)`, `n_aux ×
/// n_aux` row-major.
pub struct Fit {
    pub aux_atoms: Vec<usize>,
    pub metric: Vec<f64>,
}

/// The tolerances.
pub struct Tolerances {
    /// The CPHF's residual norm, each coordinate.
    pub cphf: f64,
    /// The first-order amplitudes' update norm.
    pub amplitudes: f64,
}

/// The two Hessians and their parts, `3 n_atom × 3 n_atom` at `x 3 n_atom
/// + y`, and what the solves and checks found.
pub struct Outcome {
    pub ccsd: Vec<f64>,
    pub hf: Vec<f64>,
    /// The CCSD Hessian's parts: the explicit, the fit's cross term, the
    /// orbitals' rotations (one- and two-electron) and the amplitudes'.
    pub parts: [Vec<f64>; 5],
    pub report: Report,
}

pub struct Report {
    /// The CPHF's most sweeps and largest true residual.
    pub cphf: (usize, f64),
    /// The largest `|f^x_ai|`: the first-order Brillouin condition.
    pub brillouin: f64,
    /// The first-order amplitudes' most iterations and largest last
    /// update norm.
    pub amplitudes: (usize, f64),
    /// The largest difference of the two stencils, over the Jacobian's
    /// products, the first-order densities and Φ″, each over its own size.
    pub stencil: f64,
    /// The largest `|∂Φ/∂t · t^x|`: Λ's stationarity along each t^x.
    pub stationarity: f64,
    /// Seconds: the response (every coordinate), the pairs.
    pub time_response: f64,
    pub time_pairs: f64,
}

/// One coordinate's first-order quantities, on the device but U and the
/// one-electron matrices.
struct Coordinate<'g> {
    /// U^x, `n × n` row-major, on the host and the device.
    u: Vec<f64>,
    u_dev: Tensor<'g>,
    /// h^[x], S^[x] on the host.
    hx: Vec<f64>,
    sx: Vec<f64>,
    /// h^x on the device.
    h_tot: Tensor<'g>,
    /// B^[x], r^x, ρ^x = ρ^x[B] and B̃^x.
    bx: Tensor<'g>,
    r: Tensor<'g>,
    rho: Tensor<'g>,
    b_tot: Tensor<'g>,
    /// t^x.
    t1: Tensor<'g>,
    t2: Tensor<'g>,
    /// D^(x), Γ3^(x) = Γ^(x)·B.
    d1: Tensor<'g>,
    g3: Tensor<'g>,
}

/// The unrelaxed densities at `t`, Λ fixed: D and Γ.
fn densities<'g>(
    gpu: &'g Gpu,
    g: &Ground<'_, '_>,
    (t1, t2): (&Tensor<'_>, &Tensor<'_>),
) -> Result<(Tensor<'g>, Tensor<'g>)> {
    let d = rdm::one_particle(gpu, t1, t2, g.l1, g.l2)?;
    let gamma = rdm::two_particle(gpu, t1, t2, g.l1, g.l2, &d)?;
    Ok((d, gamma))
}

/// `Φ(t) = Σ h D(t) + ½ Σ_Q B·(Γ(t)·B)`, less its value at `D_HF`, `Γ_HF`
/// so that the stencil differences small numbers.
fn phi(gpu: &Gpu, g: &Ground<'_, '_>, (t1, t2): (&Tensor<'_>, &Tensor<'_>)) -> Result<f64> {
    let z = g.zeroth;
    let (mut d, mut gamma) = densities(gpu, g, (t1, t2))?;
    axpy(gpu, -1.0, &z.hf.d, &mut d)?;
    axpy(gpu, -1.0, &z.hf.gamma, &mut gamma)?;
    let g3 = gamma_on(gpu, &gamma, &z.b)?;
    Ok(dot(gpu, &z.h, &d)? + 0.5 * dot(gpu, &z.b, &g3)?)
}

/// The Hessian of both sets of densities.
#[allow(clippy::too_many_lines)]
pub fn hessian(
    gpu: &Gpu,
    g: &Ground<'_, '_>,
    first: &FirstOrder,
    explicit: [&Explicit; 2],
    fit: &Fit,
    tol: &Tolerances,
    mut log: impl FnMut(&str),
) -> Result<Outcome> {
    let start = std::time::Instant::now();
    let z = g.zeroth;
    let (q, n) = (z.b.dims[0], z.b.dims[1]);
    let o = g.t1.dims[0];
    let v = n - o;
    let n3 = first.h.len() / (n * n);
    let eps = g.eps;

    // L of the metric, and B on the host for m^x B's products.
    let l = cholesky(q, &fit.metric)?;

    let mut d_hf_host = vec![0.0; n * n];
    for i in 0..o {
        d_hf_host[i * n + i] = 2.0;
    }
    let d_hf = gpu.upload(&[n, n], &d_hf_host)?;
    let f0: Vec<f64> = (0..n * n)
        .map(|k| if k / n == k % n { eps[k / n] } else { 0.0 })
        .collect();

    let mut report = Report {
        cphf: (0, 0.0),
        brillouin: 0.0,
        amplitudes: (0, 0.0),
        stencil: 0.0,
        stationarity: 0.0,
        time_response: 0.0,
        time_pairs: 0.0,
    };

    // The first-order amplitudes' Jacobian product ∂N/∂t · δ, by the
    // stencil `m`.
    let jacobian = |m: usize, d1: &Tensor<'_>, d2: &Tensor<'_>| {
        let h = step_for(max_abs(&gpu.download(d1)?).max(max_abs(&gpu.download(d2)?)));
        first_derivative(gpu, m, h, |w| {
            let (a, b) = shifted(gpu, (g.t1, g.t2), (d1, d2), w)?;
            let (n1, n2) = numerator(gpu, g.e, &a, &b)?;
            Ok(vec![n1, n2])
        })
    };

    let mut coords: Vec<Coordinate<'_>> = Vec::with_capacity(n3);
    for x in 0..n3 {
        let hx = first.h[x * n * n..(x + 1) * n * n].to_vec();
        let sx = first.s[x * n * n..(x + 1) * n * n].to_vec();
        // B^[x]: the slab's [p][q][Q] to [Q][p][q].
        let raw = gpu.upload(&[n, n, q], &first.bx[x * q * n * n..(x + 1) * q * n * n])?;
        let mut bx = gpu.empty(&[q, n, n])?;
        gpu.add_permuted(1.0, "pqQ->Qpq", &raw, 0.0, &mut bx)?;
        drop(raw);

        // m^x = L⁻¹ M^x L⁻ᵀ, and r^x = B^[x] − ½ m^x B.
        let (atom, k) = (x / 3, x % 3);
        let m1 = &first.m1[k * q * q..(k + 1) * q * q];
        let mut mx = vec![0.0; q * q];
        for p in 0..q {
            for r in 0..q {
                let mut val = 0.0;
                if fit.aux_atoms[p] == atom {
                    val += m1[p + q * r];
                }
                if fit.aux_atoms[r] == atom {
                    val += m1[r + q * p];
                }
                mx[p * q + r] = val;
            }
        }
        let y = forward(q, &l, &mx);
        let small_m = forward(q, &l, &transpose(q, &y));
        let small_m = gpu.upload(&[q, q], &small_m)?;
        let mut r = gpu.copy(&bx)?;
        gpu.einsum(-0.5, "QR,Rpq->Qpq", &small_m, &z.b, 1.0, &mut r)?;

        // The CPHF.
        let fx = {
            let mut f = gpu.upload(&[n, n], &hx)?;
            let gx = g_pair(gpu, &bx, &z.b, &d_hf)?;
            axpy(gpu, 1.0, &gx, &mut f)?;
            gpu.download(&f)?
        };
        let mut ds = vec![0.0; n * n];
        for i in 0..o {
            for j in 0..o {
                ds[i * n + j] = 2.0 * sx[i * n + j];
            }
        }
        let g_s = gpu.download(&g_of(gpu, &z.b, &gpu.upload(&[n, n], &ds)?)?)?;
        let rhs: Vec<f64> = (0..o * v)
            .map(|kk| {
                let (i, a) = (kk / v, o + kk % v);
                -fx[a * n + i] + eps[i] * sx[a * n + i] + g_s[a * n + i]
            })
            .collect();
        let (sol, sweeps, residual) = z_vector(gpu, g.e, eps, &rhs, tol.cphf)?;
        report.cphf.0 = report.cphf.0.max(sweeps);
        report.cphf.1 = report.cphf.1.max(residual);
        let mut u = vec![0.0; n * n];
        for p in 0..n {
            for s in 0..n {
                let (po, so) = (p < o, s < o);
                u[p * n + s] = match (po, so) {
                    (false, true) => sol[s * v + (p - o)],
                    (true, false) => -sol[p * v + (s - o)] - sx[p * n + s],
                    _ => -0.5 * sx[p * n + s],
                };
            }
        }
        let u_dev = gpu.upload(&[n, n], &u)?;

        // f^x, h^x, ρ^x and B̃^x.
        let mut yx = vec![0.0; n * n];
        for rr in 0..n {
            for s in 0..n {
                let mut val = 0.0;
                if s < o {
                    val += 2.0 * u[rr * n + s];
                }
                if rr < o {
                    val += 2.0 * u[s * n + rr];
                }
                yx[rr * n + s] = val;
            }
        }
        let g_y = gpu.download(&g_of(gpu, &z.b, &gpu.upload(&[n, n], &yx)?)?)?;
        let rot_f = rotated(n, &u, &f0);
        let f_tot: Vec<f64> = (0..n * n).map(|kk| fx[kk] + rot_f[kk] + g_y[kk]).collect();
        for i in 0..o {
            for a in o..n {
                report.brillouin = report.brillouin.max(f_tot[a * n + i].abs());
            }
        }
        let f_tot = gpu.upload(&[n, n], &f_tot)?;
        let mut h_tot = gpu.upload(&[n, n], &hx)?;
        gpu.einsum(1.0, "tp,tq->pq", &u_dev, &z.h, 1.0, &mut h_tot)?;
        gpu.einsum(1.0, "pt,tq->pq", &z.h, &u_dev, 1.0, &mut h_tot)?;
        let rho = rotate_three(gpu, &u_dev, &z.b)?;
        let mut b_tot = gpu.copy(&bx)?;
        axpy(gpu, 1.0, &rho, &mut b_tot)?;

        // t^x: J t^x = −R(t0; I^x), Jacobi on −D with DIIS.
        let ex = eris_pair(gpu, &b_tot, &z.b, o)?;
        let (mut r1, mut r2) = numerator(gpu, &ex, g.t1, g.t2)?;
        drop(ex);
        add_fock_terms(gpu, &f_tot, (g.t1, g.t2), (&mut r1, &mut r2))?;
        let mut x1 = gpu.copy(&r1)?;
        let mut x2 = gpu.copy(&r2)?;
        gpu.divide_by_denominators(g.eps_dev, &mut x1, &mut x2)?;
        let mut diis = Diis::new(8);
        let (n1, n2) = (o * v, o * o * v * v);
        let mut it = 0;
        let mut norm = f64::INFINITY;
        while it < 100 {
            it += 1;
            let jn = jacobian(1, &x1, &x2)?;
            if it == 1 {
                let check = jacobian(0, &x1, &x2)?;
                for (a, b) in jn.iter().zip(&check) {
                    let (a, b) = (gpu.download(a)?, gpu.download(b)?);
                    let diff = a
                        .iter()
                        .zip(&b)
                        .fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
                    report.stencil = report.stencil.max(diff / max_abs(&a).max(1e-300));
                }
            }
            let mut y1 = gpu.copy(&jn[0])?;
            axpy(gpu, 1.0, &r1, &mut y1)?;
            let mut y2 = gpu.copy(&jn[1])?;
            axpy(gpu, 1.0, &r2, &mut y2)?;
            gpu.divide_by_denominators(g.eps_dev, &mut y1, &mut y2)?;
            let old = [gpu.download(&x1)?, gpu.download(&x2)?].concat();
            let new = [gpu.download(&y1)?, gpu.download(&y2)?].concat();
            let err: Vec<f64> = new.iter().zip(&old).map(|(a, b)| a - b).collect();
            norm = err.iter().map(|d| d * d).sum::<f64>().sqrt();
            let next = diis.push(new, err);
            x1 = gpu.upload(&[o, v], &next[..n1])?;
            x2 = gpu.upload(&[o, o, v, v], &next[n1..n1 + n2])?;
            if norm < tol.amplitudes {
                break;
            }
        }
        report.amplitudes.0 = report.amplitudes.0.max(it);
        report.amplitudes.1 = report.amplitudes.1.max(norm);
        drop((r1, r2));

        // D^(x) and Γ^(x) along t^x, and Γ3^(x).
        let hstep = step_for(max_abs(&gpu.download(&x1)?).max(max_abs(&gpu.download(&x2)?)));
        let along = |m: usize| {
            first_derivative(gpu, m, hstep, |w| {
                let (a, b) = shifted(gpu, (g.t1, g.t2), (&x1, &x2), w)?;
                let (d, gamma) = densities(gpu, g, (&a, &b))?;
                Ok(vec![d, gamma])
            })
        };
        let mut dens = along(1)?;
        if x == 0 {
            let check = along(0)?;
            for (a, b) in dens.iter().zip(&check) {
                let (a, b) = (gpu.download(a)?, gpu.download(b)?);
                let diff = a
                    .iter()
                    .zip(&b)
                    .fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
                report.stencil = report.stencil.max(diff / max_abs(&a).max(1e-300));
            }
        }
        let gamma1 = dens.pop().expect("Γ^(x)");
        let d1 = dens.pop().expect("D^(x)");
        let g3 = gamma_on(gpu, &gamma1, &z.b)?;
        drop(gamma1);
        let slope = dot(gpu, &z.h, &d1)? + 0.5 * dot(gpu, &z.b, &g3)?;
        report.stationarity = report.stationarity.max(slope.abs());

        log(&format!(
            "coordinate {x}: CPHF {sweeps} sweeps, residual {residual:.1e} | \
             t^x {it} iterations, |dt| {norm:.1e} | dPhi.t^x {slope:+.1e}"
        ));
        coords.push(Coordinate {
            u,
            u_dev,
            hx,
            sx,
            h_tot,
            bx,
            r,
            rho,
            b_tot,
            t1: x1,
            t2: x2,
            d1,
            g3,
        });
    }
    gpu.sync()?;
    report.time_response = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();

    // t^x·L_tt·t^y, polarized from Φ″ along t^x, t^y and t^x + t^y.
    let phi0 = phi(gpu, g, (g.t1, g.t2))?;
    let curvature = |m: usize, d1: &Tensor<'_>, d2: &Tensor<'_>| -> Result<f64> {
        let h = step_for(max_abs(&gpu.download(d1)?).max(max_abs(&gpu.download(d2)?)));
        second_derivative(m, h, phi0, |w| {
            let (a, b) = shifted(gpu, (g.t1, g.t2), (d1, d2), w)?;
            phi(gpu, g, (&a, &b))
        })
    };
    let mut single = vec![0.0; n3];
    for (x, c) in coords.iter().enumerate() {
        single[x] = curvature(1, &c.t1, &c.t2)?;
        if x == 0 {
            let check = curvature(0, &c.t1, &c.t2)?;
            report.stencil = report
                .stencil
                .max((single[x] - check).abs() / single[x].abs().max(1e-300));
        }
    }
    let mut ltt = vec![0.0; n3 * n3];
    for x in 0..n3 {
        ltt[x * n3 + x] = single[x];
        for y in 0..x {
            let (cx, cy) = (&coords[x], &coords[y]);
            let mut s1 = gpu.copy(&cx.t1)?;
            axpy(gpu, 1.0, &cy.t1, &mut s1)?;
            let mut s2 = gpu.copy(&cx.t2)?;
            axpy(gpu, 1.0, &cy.t2, &mut s2)?;
            let both = curvature(1, &s1, &s2)?;
            let val = 0.5 * (both - single[x] - single[y]);
            ltt[x * n3 + y] = val;
            ltt[y * n3 + x] = val;
        }
    }

    // Each set's pairs.
    let mut sets = Vec::new();
    for (k, set) in [&z.ccsd, &z.hf].into_iter().enumerate() {
        let parts = pairs(gpu, z, set, &coords, n3)?;
        sets.push((k, parts));
    }
    let mut amplitudes = vec![0.0; n3 * n3];
    for x in 0..n3 {
        for y in 0..n3 {
            let (cx, cy) = (&coords[x], &coords[y]);
            let a = dot(gpu, &cy.h_tot, &cx.d1)?
                + dot(gpu, &cy.b_tot, &cx.g3)?
                + dot(gpu, &cx.h_tot, &cy.d1)?
                + dot(gpu, &cx.b_tot, &cy.g3)?;
            amplitudes[x * n3 + y] = a + ltt[x * n3 + y];
        }
    }
    report.time_pairs = start.elapsed().as_secs_f64();

    let mut ccsd = vec![0.0; n3 * n3];
    let mut hf = vec![0.0; n3 * n3];
    let mut parts: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; n3 * n3]);
    for (k, (cross, one, two)) in sets {
        let ex = explicit[k].total();
        let out = if k == 0 { &mut ccsd } else { &mut hf };
        for i in 0..n3 * n3 {
            out[i] = ex[i] + cross[i] + one[i] + two[i];
            if k == 0 {
                out[i] += amplitudes[i];
                parts[0][i] = ex[i];
                parts[1][i] = cross[i];
                parts[2][i] = one[i];
                parts[3][i] = two[i];
                parts[4][i] = amplitudes[i];
            }
        }
    }
    Ok(Outcome {
        ccsd,
        hf,
        parts,
        report,
    })
}

/// One set's fixed-density terms past the explicit part: the fit's cross
/// term, the one-electron rotations and the two-electron ones.
fn pairs(
    gpu: &Gpu,
    z: &Zeroth<'_>,
    set: &Kept<'_>,
    coords: &[Coordinate<'_>],
    n3: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = z.b.dims[1];
    let d = gpu.download(&set.d)?;
    let w = &set.w;
    let h0 = gpu.download(&z.h)?;
    let g3 = gamma_on(gpu, &set.gamma, &z.b)?;
    // Per coordinate: Γ·r^y, Γ·ρ^y, P^y + Γ·ρ^y and K^y.
    let mut g_r = Vec::with_capacity(n3);
    let mut g_rho = Vec::with_capacity(n3);
    let mut p_plus = Vec::with_capacity(n3);
    let mut kk = Vec::with_capacity(n3);
    for c in coords {
        g_r.push(gamma_on(gpu, &set.gamma, &c.r)?);
        let gr = gamma_on(gpu, &set.gamma, &c.rho)?;
        let mut p = gpu.copy(&gr)?;
        gpu.einsum(1.0, "tp,Qpq->Qtq", &c.u_dev, &g3, 1.0, &mut p)?;
        gpu.einsum(1.0, "Qpq,tq->Qpt", &g3, &c.u_dev, 1.0, &mut p)?;
        p_plus.push(p);
        g_rho.push(gr);
        let mut bu = gpu.empty(&z.b.dims)?;
        gpu.einsum(1.0, "Qts,sq->Qtq", &z.b, &c.u_dev, 0.0, &mut bu)?;
        let mut k = gpu.empty(&[n, n])?;
        gpu.einsum(1.0, "Qtq,Qpq->tp", &bu, &g3, 0.0, &mut k)?;
        kk.push(gpu.download(&k)?);
    }
    let mut cross = vec![0.0; n3 * n3];
    let mut one = vec![0.0; n3 * n3];
    let mut two = vec![0.0; n3 * n3];
    for x in 0..n3 {
        let cx = &coords[x];
        for y in 0..n3 {
            let cy = &coords[y];
            cross[x * n3 + y] = dot(gpu, &cx.r, &g_r[y])?;
            // D·rot^xy(h) − W·rot^xy(S), S's zeroth order the unit matrix.
            let rot = |ax: &[f64], ay: &[f64], a0: Option<&[f64]>| {
                let mut m = rotated(n, &cx.u, ay);
                for (t, s) in m.iter_mut().zip(rotated(n, &cy.u, ax)) {
                    *t += s;
                }
                let uxu = match a0 {
                    Some(a) => matmul(n, &cx.u, true, &matmul(n, a, false, &cy.u)),
                    None => matmul(n, &cx.u, true, &cy.u),
                };
                for i in 0..n {
                    for j in 0..n {
                        m[i * n + j] += uxu[i * n + j] + uxu[j * n + i];
                    }
                }
                m
            };
            one[x * n3 + y] = frobenius(&d, &rot(&cx.hx, &cy.hx, Some(&h0)))
                - frobenius(w, &rot(&cx.sx, &cy.sx, None));
            two[x * n3 + y] = dot(gpu, &cx.bx, &p_plus[y])?
                + dot(gpu, &cy.bx, &p_plus[x])?
                + dot(gpu, &cx.rho, &g_rho[y])?
                + 2.0 * frobenius(&cx.u, &kk[y]);
        }
    }
    Ok((cross, one, two))
}
