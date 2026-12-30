//! The DF-CASSCF Hessian's total on the host (`docs/casscf_hessian.md`,
//! "The state-specific Hessian", "The state-averaged Hessian", "The
//! dipole derivative"): E_xy from the host terms
//! ([`whole_terms`](fb_integrals_host::df_hessian::whole_terms)'s) and
//! The CASSCF's `df_hessian`'s pieces, the response added, its parts by name,
//! its asymmetry, symmetrized form and sum rule ([`total`]); and the
//! dipole derivative from the dipole integrals' derivative, the field's
//! connection and the response's field block ([`dipole_derivative`]). The
//! step forms the host terms, reads its pieces and calls these in turn;
//! the harmonic analysis stays its own.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::eq;
use fb_core::primitives::{sum_rule, symmetrize};
use fb_integrals_host::df_hessian::sum;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::r_moment_gradient::moment_gradient;

/// The dipole's three components a coordinate.
const DIPOLE: usize = 3;

/// Writes the total of one root into `total` and its parts by name into
/// `table`, and returns its asymmetry and its sum rule.
///
/// `total` is `x × x` at `x = 3 n_atom` in hartree/bohr² at `x 3 n_atom +
/// y`, symmetrized; the asymmetry is `max |H − Hᵀ|` before the symmetrizing
/// and the sum rule `max |Σ_A H[3 A + k][y]|` after:
///
/// ```text
/// explicit   = Σ D (T + V)^xy + Σ W_PQ (P|Q)^xy + V_nn^xy + the explicit pass's four pieces
/// connection = −Σ W S^xy + the connection's three pieces
/// total      = explicit + connection + response
/// ```
///
/// `host` is [`whole_terms`](fb_integrals_host::df_hessian::whole_terms)'
/// five at the root's D, W and W_PQ, `[Σ D d²T, Σ D d²V, −Σ W d²S,
/// d²V_nn, Σ W_PQ d²(P|Q)]`; `pieces` the CASSCF's `df_hessian`'s seven in
/// their order, the explicit pass's `three_center`, `coulomb_cross`,
/// `exchange_cross` and `active_cross`, then the connection's
/// `connection_second`, `connection_fock` and `connection_twice`;
/// `response` `casscf_hessian_response`'s whole and, of a state average,
/// its terms by name. `table` is the names and their blocks, `x²` apart:
/// `explicit`, `connection` and `response` the three above, `exy`
/// explicit plus connection, and any other name the response's term of
/// that name, 0 where it has none.
#[debug_requires(
    host.iter().chain(&pieces).all(|t| t.len() == total.len()),
    "every term is the total's length"
)]
#[debug_requires(eq!(response.0.len(), total.len()), "the response is the total's length")]
#[debug_requires(
    eq!(Some(total.len()), x.checked_mul(x)),
    "total is x × x"
)]
#[debug_requires(
    table.as_ref().is_none_or(|(names, t)| t.len() == names.len() * total.len()),
    "the table holds every name"
)]
pub fn total(
    x: usize,
    host: [&[f64]; 5],
    pieces: [&[f64]; 7],
    response: (&[f64], &[(&str, &[f64])]),
    total: &mut [f64],
    table: Option<(&[&str], &mut [f64])>,
) -> (f64, f64) {
    let [kinetic, potential, overlap, nuclear, metric] = host;
    let [three_center, coulomb, exchange, active, second, fock, twice] = pieces;
    let explicit = [
        kinetic,
        potential,
        metric,
        nuclear,
        three_center,
        coulomb,
        exchange,
        active,
    ];
    let connection = [overlap, second, fock, twice];
    let (whole, terms) = response;
    let parts: [&[&[f64]]; 3] = [&explicit, &connection, &[whole]];
    sum(parts, total, None);
    if let Some((names, table)) = table {
        let part = |t: usize, i: usize| -> f64 { parts[t].iter().map(|p| p[i]).sum() };
        for (name, block) in names.iter().zip(table.chunks_exact_mut(total.len().max(1))) {
            let term = terms.iter().find(|(n, _)| n == name).map(|(_, t)| *t);
            for (i, v) in block.iter_mut().enumerate() {
                *v = match *name {
                    "explicit" => part(0, i),
                    "connection" => part(1, i),
                    "response" => part(2, i),
                    "exy" => part(0, i) + part(1, i),
                    _ => term.map_or(0.0, |t| t[i]),
                };
            }
        }
    }
    let asymmetry = symmetrize(total, x);
    (asymmetry, sum_rule(total, x))
}

/// The dipole derivative into `into`, `3 n_atom × 3` at `3 x + c` in
/// e (`docs/casscf_hessian.md`, "The dipole derivative"):
///
/// ```text
/// ∂μ_c/∂x = Z_A δ_kc − (Σ D ∂μ_c/∂x + connection + field)
/// ```
///
/// at `x = 3 A + k`: the dipole integrals' derivative about `origin` over
/// `basis` on `molecule` at the spherical D, `nao_sphe × nao_sphe`
/// column-major, inside `pool`; `connection` the CASSCF's `df_hessian`'s field
/// connection and `field` `casscf_hessian_response`'s field block, each
/// laid out as `into`.
#[debug_requires(
    eq!(basis.natoms(), molecule.natoms()),
    "the basis is placed on the molecule"
)]
#[debug_requires(
    eq!(into.len(), DIPOLE * 3 * molecule.natoms() as usize),
    "into is 3 n_atom × 3"
)]
#[debug_requires(
    eq!(connection.len(), into.len()) && eq!(field.len(), into.len()),
    "the connection and the field are laid out as into"
)]
pub fn dipole_derivative(
    (basis, molecule): (&BasisSet, &Molecule),
    pool: &HostPool,
    (d, origin): (&[f64], [f64; 3]),
    (connection, field): (&[f64], &[f64]),
    into: &mut [f64],
) {
    let explicit = pool.install(|| moment_gradient(basis, origin, 1, d));
    let atoms = molecule.atoms();
    for (i, derivative) in into.iter_mut().enumerate() {
        let (coordinate, c) = (i / DIPOLE, i % DIPOLE);
        let nucleus = if coordinate % 3 == c {
            f64::from(nuclear_charge(&atoms[coordinate / 3]))
        } else {
            0.0
        };
        *derivative = nucleus - (explicit[i] + connection[i] + field[i]);
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_macros,
    reason = "a test's host data, outside any step's body"
)]
mod tests {
    use super::total;

    /// The table's names: `exy` is explicit plus connection, a response
    /// term by its name, an unknown name 0; the total is their sum,
    /// symmetrized, with its asymmetry.
    #[test]
    fn the_table_is_the_parts_by_name() {
        // x = 3: one atom.
        let x = 3;
        let n = x * x;
        let ramp = |s: f64| -> Vec<f64> { (0..n).map(|i| s * i as f64).collect() };
        let (one, zero) = (ramp(1.0), vec![0.0; n]);
        let host = [&one[..], &zero, &zero, &zero, &zero];
        let pieces = [&zero[..], &zero, &zero, &zero, &one, &zero, &zero];
        let lambda = ramp(0.5);
        let named = [("lxlambda_lambda", &lambda[..])];
        let mut h = vec![0.0; n];
        let names = ["exy", "lxlambda_lambda", "none"];
        let mut table = vec![1.0; names.len() * n];
        let (asymmetry, _) = total(
            x,
            host,
            pieces,
            (&lambda, &named),
            &mut h,
            Some((&names, &mut table)),
        );
        for i in 0..n {
            assert_eq!(table[i], 2.0 * i as f64);
            assert_eq!(table[n + i], 0.5 * i as f64);
            assert_eq!(table[2 * n + i], 0.0);
        }
        // H[r][c] = 2.5 (3 r + c): the pair (0, 2) is 5 against 15, the
        // largest gap; the pair (0, 1) is 2.5 against 7.5.
        assert_eq!(asymmetry, 10.0);
        assert_eq!(h[1], h[3]);
        assert_eq!(h[1], 0.5 * (2.5 + 7.5));
    }
}
