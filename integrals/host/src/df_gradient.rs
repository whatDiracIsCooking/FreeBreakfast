//! The DF gradient's host terms and their sum, which every DF gradient
//! step forms the same way from its own densities and its pass
//! (`docs/gradient.md`, "Steps"; `docs/step.tmp.md`, "The step's side
//! and the method crate's": a helper is written once):
//!
//! ```text
//! dE/dR = Σ D dT + Σ D dV − Σ W dS + (three-center + Σ W_PQ d(P|Q)/dR) + dV_nn
//! ```
//!
//! the two-electron part once per W the pass returns (the Coulomb's and,
//! split, the exchange's). Each term arrives here signed as it adds into
//! the total: the overlap's is `−Σ W dS`, negated once, in
//! [`one_electron_terms`], as `fb-steps`' `one_electron_gradient` stores
//! it.
//!
//! - [`TERMS`]: the six terms' names, in the order a table holds them.
//! - [`one_electron_terms`]: the kinetic, potential, overlap and nuclear
//!   repulsion terms at a D and a W.
//! - [`two_electron_term`]: a pass's three-center term plus the metric's
//!   `Σ W_PQ d(P|Q)/dR` at its W, by the integrals or from a stored M¹.
//! - [`sum`]: the terms into the total and, where asked, a table of them.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_gradient};
use fb_core::eq;

use crate::df_metric_gradient::metric_gradient;
use crate::df_metric_hessian::metric_first_contract;
use crate::s_overlap_gradient::overlap_gradient;
use crate::t_kinetic_gradient::kinetic_gradient;
use crate::v_potential_en::point_charges;
use crate::v_potential_en_gradient::potential_en_gradient;

/// The six terms by name, in the order a table of them holds them: each
/// gradient's `gradient.json` keys, and PySCF's `df.grad.rhf`'s split.
pub const TERMS: [&str; 6] = [
    "kinetic",
    "potential",
    "overlap",
    "coulomb",
    "exchange",
    "nuclear_repulsion",
];

/// `[Σ D dT, Σ D dV, −Σ W dS, dV_nn]` over `basis` on `molecule`, each
/// `n_atom × 3` at `3 A + k`, for the spherical `d` and `w`, `nao_sphe ×
/// nao_sphe` column-major: [`TERMS`]' kinetic, potential, overlap and
/// nuclear repulsion, the overlap's negated. The integrals' rayon tasks
/// run in the pool this is called in.
///
/// ```
/// use fb_integrals_host::df_gradient::one_electron_terms;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// // Each term is translationally invariant: opposite on the two atoms.
/// for term in one_electron_terms(&basis, &h2, &[1.0; 4], &[0.5; 4]) {
///     assert_eq!(term.len(), 6);
///     assert!((term[2] + term[5]).abs() <= 1e-14);
/// }
/// ```
#[debug_requires(
    eq!(basis.natoms(), molecule.natoms()),
    "the basis is placed on the molecule"
)]
#[debug_requires(
    eq!(Some(d.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "d is nao_sphe × nao_sphe"
)]
#[debug_requires(eq!(w.len(), d.len()), "w is nao_sphe × nao_sphe")]
#[must_use]
pub fn one_electron_terms(
    basis: &BasisSet,
    molecule: &Molecule,
    d: &[f64],
    w: &[f64],
) -> [Vec<f64>; 4] {
    let charges = point_charges(molecule);
    let mut overlap = overlap_gradient(basis, w);
    for x in &mut overlap {
        *x = -*x;
    }
    [
        kinetic_gradient(basis, d),
        potential_en_gradient(basis, &charges, d),
        overlap,
        nuclear_repulsion_gradient(molecule),
    ]
}

/// `three_center + Σ W_PQ d(P|Q)/dR` over the placed `aux`, `n_atom × 3`
/// at `3 A + k`, for the spherical `w`, `naux_sphe × naux_sphe`
/// column-major: one W's two-electron term, the Coulomb's or the
/// exchange's. The metric's part is
/// [`metric_first_contract`] of `metric_first` where the caller holds M¹
/// ([`metric_first_into`](crate::df_metric_hessian::metric_first_into)'s
/// store), else [`metric_gradient`]; its rayon tasks run in the pool this
/// is called in.
///
/// ```
/// use fb_integrals_host::df_gradient::two_electron_term;
/// use fb_integrals_host::df_metric_gradient::metric_gradient;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let w = vec![1.0; n * n];
/// let three_center = [0.0, 0.0, 1.0, 0.0, 0.0, -1.0];
/// let term = two_electron_term(&aux, None, &three_center, &w);
/// let metric = metric_gradient(&aux, &w);
/// assert_eq!(term[2], 1.0 + metric[2]);
/// ```
#[debug_requires(
    eq!(Some(three_center.len()), (aux.natoms() as usize).checked_mul(3)),
    "three_center is n_atom × 3"
)]
#[must_use]
pub fn two_electron_term(
    aux: &BasisSet,
    metric_first: Option<&[f64]>,
    three_center: &[f64],
    w: &[f64],
) -> Vec<f64> {
    let mut term = match metric_first {
        Some(store) => metric_first_contract(aux, store, w),
        None => metric_gradient(aux, w),
    };
    for (x, g) in term.iter_mut().zip(three_center) {
        *x += g;
    }
    term
}

/// `total = Σ_t terms[t]`, in the order `terms` holds them, a `None` term
/// zero; and, where `table` is given, each term into its row of
/// `total.len()`, `table[t · len + i]`, a `None` term's row zeroed. Each
/// term arrives signed as it adds.
///
/// ```
/// use fb_integrals_host::df_gradient::sum;
///
/// let (a, b) = ([1.0, 2.0], [0.5, -2.0]);
/// let mut total = [0.0; 2];
/// let mut table = [9.0; 6];
/// sum(&[Some(&a), None, Some(&b)], &mut total, Some(&mut table));
/// assert_eq!(total, [1.5, 0.0]);
/// assert_eq!(table, [1.0, 2.0, 0.0, 0.0, 0.5, -2.0]);
/// ```
#[debug_requires(
    terms.iter().flatten().all(|t| t.len() == total.len()),
    "every term is the total's length"
)]
#[debug_requires(
    table.as_ref().is_none_or(|t| Some(t.len()) == terms.len().checked_mul(total.len())),
    "the table is a row of the total's length per term"
)]
pub fn sum(terms: &[Option<&[f64]>], total: &mut [f64], table: Option<&mut [f64]>) {
    for (i, x) in total.iter_mut().enumerate() {
        *x = terms.iter().map(|t| t.map_or(0.0, |t| t[i])).sum();
    }
    if let Some(table) = table {
        for (row, t) in table.chunks_exact_mut(total.len().max(1)).zip(terms) {
            match t {
                Some(t) => row.copy_from_slice(t),
                None => row.fill(0.0),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::sum;

    /// The sum's identity on a seeded input: the total is its terms' sum
    /// at 1e-14 of the largest term (a few roundings of six terms), and
    /// the table holds each term as given, `None`'s row zero.
    #[test]
    fn terms_sum_to_the_total() {
        let len = 3 * 7;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let terms: Vec<Vec<f64>> = (0..5).map(|_| (0..len).map(|_| next()).collect()).collect();
        let given: Vec<Option<&[f64]>> = Vec::from([
            Some(terms[0].as_slice()),
            Some(&terms[1]),
            Some(&terms[2]),
            Some(&terms[3]),
            None,
            Some(&terms[4]),
        ]);
        let mut total = vec![0.0; len];
        let mut table = vec![f64::NAN; given.len() * len];
        sum(&given, &mut total, Some(&mut table));
        let largest = terms.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
        for (i, x) in total.iter().enumerate() {
            let reference: f64 = terms.iter().map(|t| t[i]).sum();
            assert!(
                (x - reference).abs() <= 1e-14 * largest,
                "{i}: {x} {reference}"
            );
            let rows: f64 = table.chunks_exact(len).map(|row| row[i]).sum();
            assert!((x - rows).abs() <= 1e-14 * largest, "{i}: {x} {rows}");
        }
        for (row, t) in table.chunks_exact(len).zip(&given) {
            match t {
                Some(t) => assert_eq!(row, *t),
                None => assert!(row.iter().all(|&x| x == 0.0)),
            }
        }
    }
}
