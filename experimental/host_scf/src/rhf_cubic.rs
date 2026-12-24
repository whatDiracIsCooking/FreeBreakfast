//! The nuclear cubic of the DF-RHF along two directions.
//!
//! [`rhf_cubic`] is the third derivative of the energy of a converged
//! [`crate::rhf::Scf`] contracted with two displacements `a` and `b` of the
//! atoms, the third coordinate `x` free, at the SCF's own fraction of exact
//! exchange. It is the derivative along `a` of [`crate::rhf_hessian`]'s
//! matrix times `b`, by the 2n + 1 rule: the `3N` first-order responses the
//! Hessian solves and nothing of second order.
//!
//! **The derivation.** The energy with the orbitals' orthonormality is the
//! Lagrangian
//!
//! ```text
//! L(C, λ; R) = Σ D h + E₂[D] + E_nuc − tr λ (Cᵀ S C − 1),   D = 2 C Cᵀ,
//! ```
//!
//! `C` the occupied orbitals and `λ` a symmetric `nocc × nocc` matrix,
//! `2 ε_occ` at the SCF's orbitals. It is stationary in `C` and `λ` at every
//! geometry, so its third derivative needs their first ones alone: it is the
//! mixed third derivative of `L` along the straight lines `C + t_x C_x + t_a
//! C_a + t_b C_b` and the same of `λ`, the second derivatives `C_xa` meeting
//! `∂L/∂C`'s own first derivative, which is 0. A subscript is the full
//! first derivative of a quantity by a coordinate or along a direction, a
//! superscript one of the integrals alone, and `(i, j, k)` runs over the
//! three ways to take one of `x`, `a`, `b` as `k` and the other two as `i`
//! and `j`.
//!
//! The first-order quantities, for each coordinate, a direction's their sum:
//!
//! ```text
//! C_x = C_vir U_x − ½ C S^x_oo,        D_x = 2 (C_x Cᵀ + C C_xᵀ),
//! F_x = F^x + G[D_x],                  F^x = h^x + G^x[D],
//! λ_x = 2 (C_xᵀ F C + Cᵀ F_x C + Cᵀ F C_x),
//! W_x = C λ_x Cᵀ + C_x λ Cᵀ + C λ C_xᵀ,
//! ```
//!
//! `U_x` the solution of [`crate::rhf_hessian`]'s equations and `G = J −
//! (x/2) K`. Along the lines `D` has the mixed second derivative `D_ij = 2
//! (C_i C_jᵀ + C_j C_iᵀ)`, `C λ Cᵀ` has `W_ij = C_i λ C_jᵀ + C_j λ C_iᵀ`, and
//! `W = C λ Cᵀ` is the energy-weighted density. By the order of the
//! integrals' derivative:
//!
//! ```text
//! E_xab =  Σ D h^xab + E₂^xab[D] − Σ W S^xab + E_nuc^xab                  (3)
//!   + Σ_k  Σ D_k (h^ij + G^ij[D]) − Σ W_k S^ij                            (2)
//!   + Σ_k  Σ D_i G^k[D_j] − Σ W_ij S^k                                    (1)
//!   + Σ_k  Σ D_ij F_k − tr λ_k (N_ij + N_ijᵀ),                            (0)
//!
//! N_ij = C_iᵀ (S^j C + S C_j) + C_jᵀ S^i C.
//! ```
//!
//! `N + Nᵀ` is the mixed second derivative of `Cᵀ S C` along the lines but
//! for its `Cᵀ S^ij C`, which is in `W_k`; its first derivative is 0. `F_k`
//! holds `D_ij`'s `h^k`, `G^k[D]` and `G[D_k]` together.
//!
//! **How each is taken.** Where `x` is in the integral the term is a
//! contraction with it free: (3) by [`crate::two_electron_cubic`] and
//! `fb_integrals_host`'s cubics; (2)'s `k = a` and `b` by the contracted
//! Hessians, the two-electron one between two densities by polarization,
//! `Σ D_a G^xb[D] = ½ (E₂^xb[D + D_a] − E₂^xb[D − D_a])`; (1)'s `k = x` by
//! [`crate::jk_derivative::jk_gradient_pair`]. Where `x` is in a response,
//! the matrices `h^ab`, `S^ab` ([`crate::one_electron_second`]), `G^ab[D]`
//! ([`crate::jk_derivative::second`]), `G^a[D_b]` and `G^b[D_a]` are built
//! once, and each coordinate traces its own `D_x`, `C_x` and `λ_x` with them.
//!
//! **A caller's term** `E_term[D]` of the SCF ([`crate::hook`], "The cubic's
//! terms") is a further part of `E₂` that need not be quadratic: along the
//! lines it adds
//!
//! ```text
//! E^xab + Σ_k Σ D_k V^ij + Σ_k Σ D_i κ^k[D_j] + Σ D_x κ'[D_a, D_b],
//! ```
//!
//! `κ` its kernel and `κ'` that one's derivative by `D`, 0 for a quadratic
//! term; `V^k` and `κ[D_k]` are in `F_k`, as in the Hessian.
//!
//! The result is linear in `a` and in `b` and symmetric in the two to the
//! residuals of the SCF and of the response, in which its error is first
//! order.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_cubic};
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::s_overlap_cubic::overlap_cubic;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic;

use crate::cphf::{self, Kernel, solve_right_hand_sides};
use crate::hook::CubicHook;
use crate::jk_derivative::{self, JkDerivative, jk_gradient_pair};
use crate::linalg::unpack_lower;
use crate::one_electron_second::one_electron_second;
use crate::rhf::{Scf, to_vec, trace_product, view};
use crate::rhf_gradient::energy_weighted;
use crate::rhf_hessian::{Channel, FirstDerivatives, Restricted, add, one_electron_hessian};
use crate::two_electron_cubic::{times, two_electron_cubic};
use crate::two_electron_hessian::two_electron_hessian;

/// The third nuclear derivative of the energy of `scf`, [`crate::rhf::rhf`]'s
/// of `molecule` in `basis` and `aux`, contracted with the displacements `a`
/// and `b` of the atoms, `3N` values each: `3N` values, `3 A + k`,
/// hartree/bohr³ times the two. The exchange fraction is the one `scf`
/// converged with, and the responses are solved to `options`. Its error is
/// first order in the SCF's and in the responses' residuals.
///
/// `hook` is the term the SCF ran with beside `core_hamiltonian`
/// ([`crate::hook`]'s contract, "The cubic's terms"), `None` if nothing.
///
/// # Panics
///
/// If an array that `hook` returns has another size than its contract's.
///
/// # Errors
///
/// [`solve_right_hand_sides`]'s: the SCF is not a minimum, or a
/// coordinate's equations did not converge.
#[debug_requires(eq!(scf.fit.nao(), basis.nao_sphe() as usize), "basis is the SCF's")]
#[debug_requires(eq!(scf.fit.naux(), aux.nao_sphe() as usize), "aux is the SCF's")]
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[debug_requires(eq!(aux.natoms(), molecule.natoms()), "aux is placed on the molecule")]
#[debug_requires(scf.long_range.is_none(), "the SCF ran without a long-range exchange")]
#[debug_requires(eq!(a.len(), 3 * molecule.natoms() as usize), "a is 3N")]
#[debug_requires(eq!(b.len(), 3 * molecule.natoms() as usize), "b is 3N")]
#[allow(
    clippy::too_many_arguments,
    reason = "rhf_hessian's, and the two directions"
)]
pub fn rhf_cubic(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    scf: &Scf,
    a: &[f64],
    b: &[f64],
    mut hook: Option<CubicHook<'_>>,
    options: &cphf::Options,
) -> Result<Vec<f64>> {
    let term = hook.as_mut().map(|hook| (hook.term)(&scf.density, a, b));
    let point = Point::new(basis, scf);
    let mut first = FirstDerivatives::new(
        molecule,
        basis,
        JkDerivative::new(basis, aux, &scf.fit, &scf.density, scf.exchange),
        0.5 * scf.exchange,
    );
    if let Some(term) = &term {
        first.add_potentials([&term.potentials]);
    }
    let kernel = hook.as_mut().and_then(|hook| hook.kernel.as_mut());
    let response = kernel.map(|kernel| &mut *kernel.response);
    let responses = point.responses(&first, response, options)?;
    let (along_a, along_b) = (point.along(&responses, a), point.along(&responses, b));

    let mut out = fixed_density(molecule, basis, aux, scf, a, b);
    // Where the free coordinate is in the integral.
    for (response, direction) in [(&along_a, b), (&along_b, a)] {
        let dw = point.weighted(response);
        let one = one_electron_hessian(molecule, basis, &response.d, &dw);
        add(&mut out, &times(&one, direction));
        let two = polarized_hessian(basis, aux, scf, &response.d);
        add(&mut out, &times(&two, direction));
    }
    let pair = jk_gradient_pair(basis, aux, &scf.fit, &along_a.d, &along_b.d, scf.exchange);
    add(&mut out, &pair);

    // Where it is in a response.
    let (s_ab, mut f_ab) = one_electron_second(molecule, basis, a, b);
    let (fit, x) = (&scf.fit, scf.exchange);
    let second = jk_derivative::second(basis, aux, fit, &scf.density, x, a, b);
    add(&mut f_ab, &second.combined(x));
    // `G^a[D_b] + G^b[D_a]`.
    let mut crossed = jk_derivative::along(basis, aux, fit, &along_b.d, x, a).combined(x);
    let other = jk_derivative::along(basis, aux, fit, &along_a.d, x, b).combined(x);
    add(&mut crossed, &other);
    if let (Some(hook), Some(term)) = (&mut hook, &term) {
        add_checked(&mut out, &term.third);
        add_checked(&mut f_ab, &term.second);
        let densities = [&along_a.d[..], &along_b.d];
        add_hook(hook, [a, b], densities, &mut out, &mut crossed);
    }
    for (out, response) in out.iter_mut().zip(&responses) {
        *out += trace_product(&response.d, &f_ab) - trace_product(&point.weighted(response), &s_ab)
            + trace_product(&response.d, &crossed)
            + point.lines(response, &along_a, &along_b);
    }
    Ok(out)
}

/// Adds a hook's terms between the responses' densities `D_a` and `D_b`: to
/// `out` those whose free coordinate is in the integral, to `crossed`, the
/// matrix `D_x` is traced with, those of its response.
fn add_hook(
    hook: &mut CubicHook<'_>,
    [a, b]: [&[f64]; 2],
    [d_a, d_b]: [&[f64]; 2],
    out: &mut [f64],
    crossed: &mut [f64],
) {
    add_checked(out, &(hook.potential_gradient)(d_a, b));
    add_checked(out, &(hook.potential_gradient)(d_b, a));
    if let Some(kernel) = &mut hook.kernel {
        add_checked(out, &(kernel.gradient)(d_a, d_b));
        add_checked(crossed, &(kernel.derivative)(d_b, a));
        add_checked(crossed, &(kernel.derivative)(d_a, b));
        add_checked(crossed, &(kernel.second)(d_a, d_b));
    }
}

/// `a += b`, `b` a caller's.
fn add_checked(a: &mut [f64], b: &[f64]) {
    assert_eq!(b.len(), a.len(), "the hook's array has the contract's size");
    add(a, b);
}

/// The derivation's (3): `D`, `W` and the orbitals held.
fn fixed_density(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    scf: &Scf,
    a: &[f64],
    b: &[f64],
) -> Vec<f64> {
    let weighted = energy_weighted(&scf.density, &scf.fock);
    let mut third = kinetic_cubic(basis, &scf.density);
    let potential = potential_en_cubic(basis, &point_charges(molecule), &scf.density);
    add(&mut third, &potential);
    add(&mut third, &nuclear_repulsion_cubic(molecule));
    for (t, s) in third.iter_mut().zip(overlap_cubic(basis, &weighted)) {
        *t -= s;
    }
    let mut out = times(&times(&third, b), a);
    let two = two_electron_cubic(basis, aux, &scf.fit, &scf.density, scf.exchange, a, b);
    add(&mut out, &two);
    out
}

/// `Σ dd G^xy[D]` over every pair of coordinates, `3N × 3N`, by
/// polarization of the energy's Hessian, which is quadratic in the density.
fn polarized_hessian(basis: &BasisSet, aux: &BasisSet, scf: &Scf, dd: &[f64]) -> Vec<f64> {
    let at = |sign: f64| {
        let moved: Vec<f64> = scf
            .density
            .iter()
            .zip(dd)
            .map(|(d, x)| d + sign * x)
            .collect();
        two_electron_hessian(basis, aux, &scf.fit, &moved, scf.exchange)
    };
    let (up, down) = (at(1.0), at(-1.0));
    let parts = |h: crate::two_electron_hessian::TwoElectronHessian| {
        h.coulomb.into_iter().zip(h.exchange).map(|(j, k)| j + k)
    };
    parts(up)
        .zip(parts(down))
        .map(|(u, d)| 0.5 * (u - d))
        .collect()
}

/// The full first derivatives at one geometry, by a coordinate or along a
/// direction, linear in it.
struct FirstOrder {
    /// `C_x`, the occupied orbitals' (`nao × nocc`).
    c: Mat<f64>,
    /// `D_x`, column-major `nao × nao`.
    d: Vec<f64>,
    /// `F_x`.
    f: Mat<f64>,
    /// `S^x`.
    s: Mat<f64>,
    /// `λ_x`, `nocc × nocc`.
    lambda: Mat<f64>,
}

/// The converged SCF as the derivation reads it.
struct Point<'a> {
    scf: &'a Scf,
    occupied: MatRef<'a, f64>,
    virtual_: MatRef<'a, f64>,
    /// `λ = 2 Cᵀ F C`.
    lambda: Mat<f64>,
    overlap: Mat<f64>,
}

impl<'a> Point<'a> {
    fn new(basis: &BasisSet, scf: &'a Scf) -> Point<'a> {
        let n = scf.fit.nao();
        let c = view(&scf.c, n, scf.nmo());
        let (occupied, virtual_) = c.split_at_col(scf.occupied);
        Point {
            scf,
            occupied,
            virtual_,
            lambda: occupied.transpose() * view(&scf.fock, n, n) * occupied * 2.0,
            overlap: view(&unpack_lower(n, &overlap(basis)), n, n).to_owned(),
        }
    }

    /// Every coordinate's first derivatives, by the Hessian's equations over
    /// its `first` ones, with a hook's `kernel`.
    fn responses(
        &self,
        first: &FirstDerivatives<1>,
        kernel: Option<&mut Kernel<'_>>,
        options: &cphf::Options,
    ) -> Result<Vec<FirstOrder>> {
        let scf = self.scf;
        let channel = Channel::of(scf);
        let mut equations = Restricted {
            scf,
            kernel,
            options,
        };
        let n3 = first.coordinates();
        let (mut densities, mut right) = (Vec::new(), Vec::new());
        for x in 0..n3 {
            let d_oo = [channel.occupied_response(first.overlap(x))];
            let [df] = first.fock_response(x, &d_oo, &mut equations);
            right.push(channel.right_hand_side(first.overlap(x), &df));
            densities.push(d_oo);
        }
        let right: Vec<&[f64]> = right.iter().map(Vec::as_slice).collect();
        let kernel = equations.kernel.as_deref_mut();
        let solved = solve_right_hand_sides(scf, &right, kernel, options)?;

        let n = scf.fit.nao();
        let (nocc, nvir) = (scf.occupied, scf.nmo() - scf.occupied);
        let fock = view(&scf.fock, n, n);
        let by_coordinate = densities.into_iter().zip(solved.densities);
        Ok(by_coordinate
            .zip(&solved.solutions)
            .enumerate()
            .map(|(x, ((mut d, d_ov), u))| {
                add(&mut d[0], &d_ov);
                let [f] = first.fock_response(x, &d, &mut equations);
                let (f, s) = (view(&f, n, n).to_owned(), view(first.overlap(x), n, n));
                let occupied = self.occupied;
                let s_oo = occupied.transpose() * s * occupied;
                let c = self.virtual_ * view(u, nvir, nocc) - occupied * s_oo * 0.5;
                let half = c.transpose() * fock * occupied;
                let lambda =
                    (&half + half.transpose() + occupied.transpose() * &f * occupied) * 2.0;
                let [d] = d;
                let s = s.to_owned();
                FirstOrder { c, d, f, s, lambda }
            })
            .collect())
    }

    /// The first derivatives along `direction`, the `responses`' sum.
    fn along(&self, responses: &[FirstOrder], direction: &[f64]) -> FirstOrder {
        let sum = |of: fn(&FirstOrder) -> &Mat<f64>| {
            let first = of(&responses[0]);
            let mut sum = Mat::<f64>::zeros(first.nrows(), first.ncols());
            for (response, &x) in responses.iter().zip(direction) {
                sum += of(response) * x;
            }
            sum
        };
        let mut d = vec![0.0; self.scf.density.len()];
        for (response, &x) in responses.iter().zip(direction) {
            for (d, r) in d.iter_mut().zip(&response.d) {
                *d += x * r;
            }
        }
        FirstOrder {
            c: sum(|r| &r.c),
            d,
            f: sum(|r| &r.f),
            s: sum(|r| &r.s),
            lambda: sum(|r| &r.lambda),
        }
    }

    /// `W_x = C λ_x Cᵀ + C_x λ Cᵀ + C λ C_xᵀ`.
    fn weighted(&self, x: &FirstOrder) -> Vec<f64> {
        let half =
            (&x.c * &self.lambda + self.occupied * &x.lambda * 0.5) * self.occupied.transpose();
        to_vec((&half + half.transpose()).as_ref())
    }

    /// The derivation's (0) and (1)'s `−Σ W_ij S^k`, summed over the three
    /// ways: the terms of two responses along the lines and of the third
    /// first derivative.
    fn lines(&self, x: &FirstOrder, a: &FirstOrder, b: &FirstOrder) -> f64 {
        [[x, a, b], [b, x, a], [a, b, x]]
            .into_iter()
            .map(|[i, j, k]| {
                // `Σ D_ij F_k = 4 tr C_iᵀ F_k C_j`, and `Σ W_ij S^k = 2 tr λ
                // C_iᵀ S^k C_j`.
                let by_fock = 4.0 * inner(&i.c, &(&k.f * &j.c));
                let by_overlap = 2.0 * inner(&(&i.c * &self.lambda), &(&k.s * &j.c));
                let n = i.c.transpose() * (&j.s * self.occupied + &self.overlap * &j.c)
                    + j.c.transpose() * (&i.s * self.occupied);
                by_fock - by_overlap - 2.0 * inner(&k.lambda, &n)
            })
            .sum()
    }
}

/// `Σ_ij A_ij B_ij`.
fn inner(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let columns = a.col_iter().zip(b.col_iter());
    columns
        .flat_map(|(a, b)| a.iter().zip(b.iter()))
        .fold(0.0, |s, (a, b)| a.mul_add(*b, s))
}
