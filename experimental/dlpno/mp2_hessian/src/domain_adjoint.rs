//! The tangent of the fixed-rank domain's invariant adjoint (#6109;
//! `../README.md`, "The Hessian", "The reverse tangents"): the derivative
//! along v of `fb_dlpno_mp2_gradient::pao::invariant_domain_adjoint`.
//!
//! At one geometry, with `M = T̄ + 2 F̃_D T φ̄` and `S̃_D = V s Vᵀ`, k the
//! kept and x the dropped eigenvectors, `T = V_k R`,
//!
//! `F̄̃_D = T φ̄ Tᵀ`, `S̄̃_D = −½ T sym(Tᵀ M) Tᵀ + sym(V_x Y V_kᵀ)`,
//!
//! Y the solution of `Y N_k − N_x Y = V_xᵀ M Rᵀ`, `N_k = V_kᵀ S̃_D V_k` and
//! `N_x = V_xᵀ S̃_D V_x`. As `subspace`'s, the derivative is the same equation
//! with another right-hand side, so `Y^v` divides by `s_k − s_x` once more
//! and by nothing else.
//!
//! `notes/domain_adjoint.md` is the account.

use contracts::debug_requires;
use fb_core::{eq, lt};
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::pao::{Domain, Paos};
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;

use crate::domain::{DomainTangent, Span, block};
use crate::pno::{add, over_gaps, symmetrized};

/// Adds the derivative along v of what `invariant_domain_adjoint` adds:
/// `S̄̃^v` and `F̄̃^v` of `domain`'s block, into `out_v`'s `overlap` and
/// `fock`. `paos_v` is `[S̃^v, F̃^v]` and `domain_v` `domain_tangent`'s of
/// them; `transform_bar` is `[T̄, T̄^v]`, `T̄` at fixed φ, and `fock_bar`
/// `[φ̄, φ̄^v]`, each the whole block's and symmetrized here, both derivatives
/// in `domain_v`'s frame.
///
/// Returns the largest element of the antisymmetric part of
/// `(Tᵀ M)^v = (Tᵀ T̄)^v + (2 Tᵀ F̃_D T φ̄)^v` over the largest of its two
/// terms and of the same two undifferentiated: zero to rounding for an
/// energy that a rotation of the domain's PAOs leaves alone, and an error of
/// the result otherwise, so the caller asserts it. The undifferentiated
/// terms are there for a v the energy does not see, a translation: every
/// tangent is then rounding, and has no size of its own to be held to.
#[debug_requires(eq!(paos_v[0].len(), paos.nao * paos.nao), "S̃^v is nao × nao")]
#[debug_requires(eq!(paos_v[1].len(), paos.nao * paos.nao), "F̃^v is nao × nao")]
#[debug_requires(domain.paos.iter().all(|&mu| lt!(mu, paos.nao)), "the domain is of these PAOs")]
#[debug_requires(eq!(domain_v.transform.len(), domain.transform.len()), "domain_v is domain's")]
#[debug_requires(eq!(transform_bar[0].len(), domain.transform.len()), "T̄ is T's size")]
#[debug_requires(eq!(transform_bar[1].len(), domain.transform.len()), "T̄^v is T's size")]
#[debug_requires(eq!(fock_bar[0].len(), domain.len() * domain.len()), "φ̄ is the whole block's")]
#[debug_requires(eq!(fock_bar[1].len(), domain.len() * domain.len()), "φ̄^v is the whole block's")]
#[debug_requires(eq!(out_v.overlap.len(), paos.nao * paos.nao), "out_v is for paos")]
pub fn invariant_domain_adjoint_tangent(
    paos: &Paos,
    paos_v: [&[f64]; 2],
    domain: &Domain,
    domain_v: &DomainTangent,
    transform_bar: [&[f64]; 2],
    fock_bar: [&[f64]; 2],
    out_v: &mut PaosAdjoint,
) -> f64 {
    let (d, m) = (domain.paos.len(), domain.len());
    if m == 0 {
        return 0.0;
    }
    let (dd, dm, mm) = ((d, d), (d, m), (m, m));
    let (t, t_v) = (&domain.transform, &domain_v.transform);
    let [overlap_v, fock_v] = paos_v.map(|full| block(full, paos.nao, &domain.paos));
    let fock = block(&paos.fock, paos.nao, &domain.paos);
    let [bar, bar_v] = fock_bar.map(|bar| symmetrized(bar, m));

    // F̄̃ = T φ̄ Tᵀ, and M's Fock term 2 F̃_D (T φ̄).
    let fock_out = symmetrized(&congruence_tangent([t, t_v], [&bar, &bar_v], dm), d);
    let t_phi = matmul(t, dm, false, &bar, mm, false);
    let mut t_phi_v = matmul(t_v, dm, false, &bar, mm, false);
    add(&mut t_phi_v, 1.0, &matmul(t, dm, false, &bar_v, mm, false));
    let mut of_fock = matmul(&fock, dd, false, &t_phi, dm, false);
    let mut of_fock_v = matmul(&fock_v, dd, false, &t_phi, dm, false);
    add(
        &mut of_fock_v,
        1.0,
        &matmul(&fock, dd, false, &t_phi_v, dm, false),
    );
    of_fock.iter_mut().for_each(|x| *x *= 2.0);
    of_fock_v.iter_mut().for_each(|x| *x *= 2.0);

    // Tᵀ M, its two terms apart, and M.
    let inside = |a: &[f64], b: &[f64]| matmul(a, dm, true, b, dm, false);
    let first_v = plus(inside(t_v, transform_bar[0]), &inside(t, transform_bar[1]));
    let second_v = plus(inside(t_v, &of_fock), &inside(t, &of_fock_v));
    let (first, second) = (inside(t, transform_bar[0]), inside(t, &of_fock));
    let scale = [&first_v, &second_v, &first, &second]
        .iter()
        .fold(0.0_f64, |s, term| s.max(max_abs(term)));
    let total_v = plus(first_v, &second_v);
    let (big_m, big_m_v) = (
        plus(of_fock, transform_bar[0]),
        plus(of_fock_v, transform_bar[1]),
    );

    // Inside the span: −½ T sym(Tᵀ M) Tᵀ.
    let at = symmetrized(&plus(first, &second), m);
    let at_v = symmetrized(&total_v, m);
    let mut overlap_out = congruence_tangent([t, t_v], [&at, &at_v], dm);
    overlap_out.iter_mut().for_each(|x| *x *= -0.5);
    if let Some(span) = &domain_v.span {
        let across = across(span, &domain_v.metric, &overlap_v, [&big_m, &big_m_v]);
        add(&mut overlap_out, 1.0, &across);
    }
    let overlap_out = symmetrized(&overlap_out, d);

    for (q, &nu) in domain.paos.iter().enumerate() {
        for (p, &mu) in domain.paos.iter().enumerate() {
            out_v.overlap[mu + nu * paos.nao] += overlap_out[p + q * d];
            out_v.fock[mu + nu * paos.nao] += fock_out[p + q * d];
        }
    }
    let asymmetry = max_abs(
        &(0..m * m)
            .map(|k| 0.5 * (total_v[k] - total_v[k / m + (k % m) * m]))
            .collect::<Vec<f64>>(),
    );
    if scale > 0.0 { asymmetry / scale } else { 0.0 }
}

/// `(V_x Y V_kᵀ)^v`, `V_k^v = V_x η`, `V_x^v = −V_k ηᵀ`, from
///
/// `Y^v N_k − N_x Y^v = (V_xᵀ M Rᵀ)^v − Y N_k^v + N_x^v Y`,
///
/// `R^v = −½ R` times `metric`, `Tᵀ S̃^v T`.
fn across(
    span: &Span,
    metric: &[f64],
    overlap_v: &[f64],
    [big_m, big_m_v]: [&[f64]; 2],
) -> Vec<f64> {
    let (d, x) = (span.values.len(), span.dropped());
    let m = d - x;
    let (dd, dm, dx, mm, xm) = ((d, d), (d, m), (d, x), (m, m), (x, m));
    let (dropped, kept) = span.split();
    let eta = &span.turn;

    // M Rᵀ, and Y.
    let r = &span.within;
    let turned = matmul(big_m, dm, false, r, mm, true);
    let r_v = matmul(r, mm, false, metric, mm, false);
    let mut turned_v = matmul(big_m_v, dm, false, r, mm, true);
    add(
        &mut turned_v,
        -0.5,
        &matmul(big_m, dm, false, &r_v, mm, true),
    );
    let mut y = matmul(dropped, dx, true, &turned, dm, false);
    over_gaps(&span.values, x, &mut y);

    // The right-hand side, and Y^v.
    let along = matmul(kept, dm, true, &turned, dm, false);
    let n_k = matmul(overlap_v, dd, false, kept, dm, false);
    let n_k = matmul(kept, dm, true, &n_k, dm, false);
    let n_x = matmul(overlap_v, dd, false, dropped, dx, false);
    let n_x = matmul(dropped, dx, true, &n_x, dx, false);
    let mut y_v = matmul(dropped, dx, true, &turned_v, dm, false);
    add(&mut y_v, -1.0, &matmul(eta, xm, false, &along, mm, false));
    add(&mut y_v, -1.0, &matmul(&y, xm, false, &n_k, mm, false));
    add(&mut y_v, 1.0, &matmul(&n_x, (x, x), false, &y, xm, false));
    over_gaps(&span.values, x, &mut y_v);

    // (V_x Y^v − V_k ηᵀ Y) V_kᵀ + V_x Y ηᵀ V_xᵀ.
    let mut left = matmul(dropped, dx, false, &y_v, xm, false);
    let eta_y = matmul(eta, xm, true, &y, xm, false);
    add(&mut left, -1.0, &matmul(kept, dm, false, &eta_y, mm, false));
    let y_eta = matmul(&y, xm, false, eta, xm, true);
    let right = matmul(dropped, dx, false, &y_eta, (x, x), false);
    plus(
        matmul(&left, dm, false, kept, dm, true),
        &matmul(&right, dx, false, dropped, dx, true),
    )
}

/// `(T A Tᵀ)^v` of `[T, T^v]`, `d × m`, and `[A, A^v]`.
fn congruence_tangent(
    [t, t_v]: [&[f64]; 2],
    [a, a_v]: [&[f64]; 2],
    dm: (usize, usize),
) -> Vec<f64> {
    let mm = (dm.1, dm.1);
    let mut out = vec![0.0; dm.0 * dm.0];
    for (left, middle, right) in [(t_v, a, t), (t, a_v, t), (t, a, t_v)] {
        let half = matmul(left, dm, false, middle, mm, false);
        add(&mut out, 1.0, &matmul(&half, dm, false, right, dm, true));
    }
    out
}

/// `a + b`.
fn plus(mut a: Vec<f64>, b: &[f64]) -> Vec<f64> {
    add(&mut a, 1.0, b);
    a
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}
