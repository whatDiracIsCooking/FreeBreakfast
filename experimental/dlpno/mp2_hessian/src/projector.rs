//! The redundant PAOs to first order, and their adjoint's tangent (#6100;
//! `../README.md`, "The Hessian"): `fb_dlpno_mp2::pao::Paos::from_fock`,
//! `(C_occ, S, F_ao) → (P̃, S̃, F̃)`, and
//! `fb_dlpno_mp2_gradient::pao::projector_adjoint` along one direction v.
//!
//! - [`projector_tangent`]: with `p₀ = 1 − C Cᵀ S` and `p_μ = N_μ p₀_μ`, a
//!   column at a time `p_μ^v = N_μ p₀_μ^v + (N^v/N)_μ p_μ`; `S̃^v` and `F̃^v`
//!   are the product rule;
//! - [`projector_adjoint_tangent`]: the product rule over the adjoint's own
//!   closed-form lines, every argument moving.
//!
//! C is not assumed orthonormal in S. `notes/projector.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2_gradient::pao::{PaosAdjoint, ReferenceAdjoint};

use crate::pno::{add, dot, symmetrized};

/// The derivatives along v of [`Paos::from_fock`]'s three arguments, each in
/// that argument's own layout.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceTangent<'a> {
    /// `C_occ^v`, `nao × n_occupied`: the core's columns, then the
    /// valence's.
    pub c_occ: &'a [f64],
    /// `S^v`, `nao × nao`, symmetric.
    pub s: &'a [f64],
    /// `F_ao^v`, `nao × nao`, symmetric.
    pub f_ao: &'a [f64],
}

/// A [`Paos`]' derivative along v, with the normalization its adjoint's
/// tangent reads.
#[derive(Clone, Debug)]
pub struct PaosTangent {
    /// `P̃^v`, `nao × nao`.
    pub coefficients: Vec<f64>,
    /// `S̃^v`, `nao × nao`, symmetric to the bit; its diagonal is zero to
    /// rounding.
    pub overlap: Vec<f64>,
    /// `F̃^v`, `nao × nao`, symmetric to the bit.
    pub fock: Vec<f64>,
    /// `N_μ = (p₀_μᵀ S p₀_μ)^{-1/2}`, one per PAO.
    pub norms: Vec<f64>,
    /// `(N^v / N)_μ`, one per PAO.
    pub growths: Vec<f64>,
}

/// The derivative of `Paos::from_fock(s, c_occ, f_ao, ..)`, whose result
/// `paos` is, along `inputs_v`.
#[debug_requires(eq!(s.len(), paos.nao * paos.nao), "s is nao × nao")]
#[debug_requires(eq!(f_ao.len(), paos.nao * paos.nao), "f_ao is nao × nao")]
#[debug_requires(eq!(c_occ.len() % paos.nao.max(1), 0), "c_occ is nao × n_occupied")]
#[debug_requires(eq!(inputs_v.c_occ.len(), c_occ.len()), "C_occ^v is C_occ's")]
#[debug_requires(eq!(inputs_v.s.len(), s.len()), "S^v is S's")]
#[debug_requires(eq!(inputs_v.f_ao.len(), f_ao.len()), "F_ao^v is F_ao's")]
#[must_use]
pub fn projector_tangent(
    paos: &Paos,
    s: &[f64],
    c_occ: &[f64],
    f_ao: &[f64],
    inputs_v: &ReferenceTangent<'_>,
) -> PaosTangent {
    let n = paos.nao;
    let (nn, no) = ((n, n), (n, c_occ.len() / n.max(1)));
    let p = &paos.coefficients;
    let s_p = matmul(s, nn, false, p, nn, false);
    let s_v_p = matmul(inputs_v.s, nn, false, p, nn, false);
    let s_c = matmul(s, nn, false, c_occ, no, false);
    let s_c_v = overlap_with_orbitals_tangent(s, c_occ, inputs_v, n);

    // P₀^v = −(C^v (S C)ᵀ + C (S C)^vᵀ), normalized as P̃ is.
    let mut p_v = matmul(inputs_v.c_occ, no, false, &s_c, no, true);
    add(&mut p_v, 1.0, &matmul(c_occ, no, false, &s_c_v, no, true));
    let norms = norms(p, &s_p, &s_c, c_occ, n);
    let mut growths = Vec::with_capacity(n);
    for (mu, norm) in norms.iter().enumerate() {
        let column = mu * n..(mu + 1) * n;
        let (p, q) = (&p[column.clone()], &mut p_v[column.clone()]);
        q.iter_mut().for_each(|x| *x *= -norm);
        // N^v = −N³ (p₀ᵀ S p₀^v + ½ p₀ᵀ S^v p₀).
        let growth = -(dot(&s_p[column.clone()], q) + 0.5 * dot(p, &s_v_p[column]));
        add(q, growth, p);
        growths.push(growth);
    }

    // (P̃ᵀ M P̃)^v = P̃ᵀ M^v P̃ + 2 sym(P̃^vᵀ M P̃).
    let sandwiched = |m_p: &[f64], m_v_p: &[f64]| {
        let mut out = matmul(p, nn, true, m_v_p, nn, false);
        add(&mut out, 2.0, &matmul(&p_v, nn, true, m_p, nn, false));
        symmetrized(&out, n)
    };
    let f_p = matmul(f_ao, nn, false, p, nn, false);
    let f_v_p = matmul(inputs_v.f_ao, nn, false, p, nn, false);
    PaosTangent {
        overlap: sandwiched(&s_p, &s_v_p),
        fock: sandwiched(&f_p, &f_v_p),
        coefficients: p_v,
        norms,
        growths,
    }
}

/// The derivative along v of
/// `projector_adjoint(paos, s, c_occ, f_ao, bar, out)`: the arguments move by
/// `inputs_v`, `paos` with them by `paos_v`, [`projector_tangent`]'s of the
/// same `inputs_v`, and `bar` by `bar_v`. What `out` gains along v
/// accumulates into `out_v`, symmetric for S and `F_ao`. Neither `bar`'s
/// overlap and Fock nor `bar_v`'s need be symmetric.
#[expect(
    clippy::too_many_arguments,
    reason = "projector_adjoint's arguments, each with its tangent"
)]
#[debug_requires(eq!(s.len(), paos.nao * paos.nao), "s is nao × nao")]
#[debug_requires(eq!(f_ao.len(), paos.nao * paos.nao), "f_ao is nao × nao")]
#[debug_requires(eq!(inputs_v.c_occ.len(), c_occ.len()), "C_occ^v is C_occ's")]
#[debug_requires(eq!(inputs_v.s.len(), s.len()), "S^v is S's")]
#[debug_requires(eq!(inputs_v.f_ao.len(), f_ao.len()), "F_ao^v is F_ao's")]
#[debug_requires(eq!(paos_v.norms.len(), paos.nao), "paos_v is for paos")]
#[debug_requires(eq!(bar.coefficients.len(), paos.nao * paos.nao), "bar is for paos")]
#[debug_requires(eq!(bar_v.coefficients.len(), paos.nao * paos.nao), "bar_v is for paos")]
#[debug_requires(eq!(out_v.c_occ.len(), c_occ.len()), "out_v is for c_occ's orbitals")]
#[debug_requires(eq!(out_v.s.len(), paos.nao * paos.nao), "out_v is for paos' AOs")]
pub fn projector_adjoint_tangent(
    paos: &Paos,
    s: &[f64],
    c_occ: &[f64],
    f_ao: &[f64],
    inputs_v: &ReferenceTangent<'_>,
    paos_v: &PaosTangent,
    bar: &PaosAdjoint,
    bar_v: &PaosAdjoint,
    out_v: &mut ReferenceAdjoint,
) {
    let n = paos.nao;
    let (nn, no) = ((n, n), (n, c_occ.len() / n.max(1)));
    let (p, p_v) = (&paos.coefficients, &paos_v.coefficients);
    // (M P̃)^v = M^v P̃ + M P̃^v.
    let applied = |m: &[f64], m_v: &[f64]| {
        let mut m_p_v = matmul(m_v, nn, false, p, nn, false);
        add(&mut m_p_v, 1.0, &matmul(m, nn, false, p_v, nn, false));
        [matmul(m, nn, false, p, nn, false), m_p_v]
    };
    let [s_p, s_p_v] = applied(s, inputs_v.s);
    let [f_p, f_p_v] = applied(f_ao, inputs_v.f_ao);

    // P̃̄ += 2 M P̃ M̄̃ and M̄ += P̃ M̄̃ P̃ᵀ, for M = S and F_ao.
    let mut p_bar = bar.coefficients.clone();
    let mut p_bar_v = bar_v.coefficients.clone();
    for ([m_p, m_p_v], m_bar, m_bar_v, middle_bar_v) in [
        ([&s_p, &s_p_v], &bar.overlap, &bar_v.overlap, &mut out_v.s),
        ([&f_p, &f_p_v], &bar.fock, &bar_v.fock, &mut out_v.f_ao),
    ] {
        let [m_bar, m_bar_v] = [m_bar, m_bar_v].map(|m| symmetrized(m, n));
        add(&mut p_bar, 2.0, &matmul(m_p, nn, false, &m_bar, nn, false));
        add(
            &mut p_bar_v,
            2.0,
            &matmul(m_p_v, nn, false, &m_bar, nn, false),
        );
        add(
            &mut p_bar_v,
            2.0,
            &matmul(m_p, nn, false, &m_bar_v, nn, false),
        );
        // P̃^v M̄̃ P̃ᵀ and its transpose, about P̃ M̄̃^v P̃ᵀ.
        let mut half = matmul(p, nn, false, &m_bar_v, nn, false);
        add(&mut half, 2.0, &matmul(p_v, nn, false, &m_bar, nn, false));
        let middle = matmul(&half, nn, false, p, nn, true);
        add(middle_bar_v, 1.0, &symmetrized(&middle, n));
    }

    // The normalization: p̄₀ = N (p̄ − g S p), g = p̄ᵀ p, S̄ −= ½ g p pᵀ.
    let mut shrink_v = Vec::with_capacity(n * n);
    for (mu, (norm, growth)) in paos_v.norms.iter().zip(&paos_v.growths).enumerate() {
        let column = mu * n..(mu + 1) * n;
        let [p, p_v, s_p, s_p_v] = [p, p_v, &s_p, &s_p_v].map(|m: &Vec<f64>| &m[column.clone()]);
        let (x, x_v) = (&mut p_bar[column.clone()], &mut p_bar_v[column.clone()]);
        let g = dot(x, p);
        let g_v = dot(x_v, p) + dot(x, p_v);
        // g p pᵀ along v is sym((g^v p + 2 g p^v) pᵀ).
        shrink_v.extend(p.iter().zip(p_v).map(|(p, p_v)| g_v * p + 2.0 * g * p_v));
        for k in 0..n {
            x[k] = norm * (x[k] - g * s_p[k]);
            x_v[k] = growth * x[k] + norm * (x_v[k] - g_v * s_p[k] - g * s_p_v[k]);
        }
    }
    let shrink_v = matmul(&shrink_v, nn, false, p, nn, true);
    add(&mut out_v.s, -0.5, &symmetrized(&shrink_v, n));

    // P₀ = 1 − C Cᵀ S: C̄ −= P̄₀ S C + S P̄₀ᵀ C, S̄ −= C (P̄₀ᵀ C)ᵀ.
    let s_c = matmul(s, nn, false, c_occ, no, false);
    let s_c_v = overlap_with_orbitals_tangent(s, c_occ, inputs_v, n);
    let back = matmul(&p_bar, nn, true, c_occ, no, false);
    let mut back_v = matmul(&p_bar_v, nn, true, c_occ, no, false);
    add(
        &mut back_v,
        1.0,
        &matmul(&p_bar, nn, true, inputs_v.c_occ, no, false),
    );
    for (m, c) in [
        (p_bar_v.as_slice(), &s_c),
        (&p_bar, &s_c_v),
        (inputs_v.s, &back),
        (s, &back_v),
    ] {
        add(&mut out_v.c_occ, -1.0, &matmul(m, nn, false, c, no, false));
    }
    let mut c_back_v = matmul(inputs_v.c_occ, no, false, &back, no, true);
    add(
        &mut c_back_v,
        1.0,
        &matmul(c_occ, no, false, &back_v, no, true),
    );
    add(&mut out_v.s, -1.0, &symmetrized(&c_back_v, n));
}

/// `(S C_occ)^v`.
fn overlap_with_orbitals_tangent(
    s: &[f64],
    c_occ: &[f64],
    inputs_v: &ReferenceTangent<'_>,
    n: usize,
) -> Vec<f64> {
    let (nn, no) = ((n, n), (n, c_occ.len() / n.max(1)));
    let mut out = matmul(inputs_v.s, nn, false, c_occ, no, false);
    add(
        &mut out,
        1.0,
        &matmul(s, nn, false, inputs_v.c_occ, no, false),
    );
    out
}

/// `N_μ` of each column of `p = p₀ N`: `p₀ᵀ S p₀ = N⁻²`, so
/// `N = pᵀ S p / pᵀ S p₀`, and `p₀_μ = e_μ − C (S C)ᵀ_μ` needs no second
/// projector.
fn norms(p: &[f64], s_p: &[f64], s_c: &[f64], c_occ: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|mu| {
            let column = mu * n..(mu + 1) * n;
            let s_p = &s_p[column.clone()];
            let occupied: f64 = c_occ
                .chunks_exact(n)
                .enumerate()
                .map(|(i, c)| s_c[mu + i * n] * dot(s_p, c))
                .sum();
            dot(s_p, &p[column]) / (s_p[mu] - occupied)
        })
        .collect()
}
