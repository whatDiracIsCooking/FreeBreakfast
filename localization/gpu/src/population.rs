//! Spin-resolved populations and charges over the intrinsic atomic
//! orbitals (Knizia, J. Chem. Theory Comput. 9, 4834 (2013), eq. 3),
//! host arithmetic over `C_IAO = IAOᵀ S C` ([`iao`](crate::iao)), the
//! occupied orbitals over the orthonormal IAOs, `m × n_alpha`:
//!
//! ```text
//! α_A = Σ_{r ∈ A} Σ_{i < n_alpha} C_IAO,ri²    β_A = Σ_{r ∈ A} Σ_{i < n_beta} C_IAO,ri²
//! q_A = Z_A − α_A − β_A                       s_A = α_A − β_A
//! ```
//!
//! IAO `r` owned by its MINAO function's atom. ROHF's C is the doubly
//! occupied block then the singly occupied one, so Dβ is the first
//! `n_beta` columns and Dα every `n_alpha`. At a closed shell
//! (`n_beta = n_alpha`) α and β are one sum, the spin populations exactly
//! zero and the charges `Z − 2 Σ_i n_A(i)`. Neither the IAOs' construction
//! nor a rotation within either block moves them.
//!
//! cpp-final:src/analysis/population

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_charge};

/// What [`populations`] fills, one double per atom in atom order each.
pub struct Populations<'o> {
    /// `α_A`.
    pub alpha: &'o mut [f64],
    /// `β_A`.
    pub beta: &'o mut [f64],
    /// `q_A = Z_A − α_A − β_A`.
    pub charges: &'o mut [f64],
    /// `α_A − β_A`.
    pub spin: &'o mut [f64],
}

/// The module doc's sums over `c_iao`, column-major over `minimal`
/// (MINAO over `molecule`), into `out`.
#[debug_requires(n_beta <= n_alpha, "the doubly occupied columns lead")]
#[debug_requires(
    c_iao.len() == minimal.nao_sphe() as usize * n_alpha,
    "c_iao is MINAO's functions by the occupied columns"
)]
#[debug_requires(
    minimal.natoms() as usize == molecule.atoms().len()
        && [&out.alpha, &out.beta, &out.charges, &out.spin]
            .iter()
            .all(|o| o.len() == molecule.atoms().len()),
    "one of each a molecule's atom"
)]
pub fn populations(
    (molecule, minimal): (&Molecule, &BasisSet),
    c_iao: &[f64],
    (n_beta, n_alpha): (usize, usize),
    out: Populations<'_>,
) {
    let (m, n_shells) = (minimal.nao_sphe() as usize, minimal.nshells());
    // Atom A's rows start at its first shell's function, the last's end at m.
    let start = |shell: u32| match shell < n_shells {
        true => minimal.ao_offset_sphe(shell) as usize,
        false => m,
    };
    for (a, atom) in molecule.atoms().iter().enumerate() {
        // In range: a < natoms, a u32.
        let first = minimal.atom_shell_offset(a as u32);
        let rows = start(first)..start(first + minimal.atom_shell_count(a as u32));
        let on = |i: usize| -> f64 { c_iao[m * i..][rows.clone()].iter().map(|c| c * c).sum() };
        // One running sum: β its first n_beta columns, α all, so a closed
        // shell's are the same bits.
        let beta: f64 = (0..n_beta).map(on).sum();
        let alpha = (n_beta..n_alpha).map(on).fold(beta, |s, q| s + q);
        out.alpha[a] = alpha;
        out.beta[a] = beta;
        out.charges[a] = f64::from(nuclear_charge(atom)) - (alpha + beta);
        out.spin[a] = alpha - beta;
    }
}

#[cfg(test)]
mod tests {
    //! The C++ module's `PartialChargesAreZLessTheOccupiedPopulations`
    //! (`cpp-final:test/gtest/analysis_host.cpp`), its populations the
    //! squared entries of a hand-written `C_IAO` over OH's MINAO.

    use super::{Populations, populations};
    use crate::iao::Minimal;

    /// OH's MINAO (O 1s 2s 2p, H 1s: six functions), and a `C_IAO` of
    /// `cols` columns: one all on O's 1s, one 0.75 on O and 0.25 on H,
    /// then one on O's 2p_z, each of exact squares.
    fn case(cols: usize) -> (fb_basis::molecule::Molecule, Minimal, Vec<f64>) {
        let molecule = fb_io::xyz::parse_xyz("2\n\nO 0 0 0\nH 0 0 0.97\n", 0, 2).unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let stamp = fb_io::basis::resolve_basis("minao").unwrap();
        let minimal = Minimal::new(stamp, &molecule, &basis, cols, "test").unwrap();
        assert_eq!(minimal.n(), 6, "OH's MINAO");
        let columns = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5, 0.5, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ];
        (molecule, minimal, columns[..cols].concat())
    }

    /// `(α, β, charges, spin)` of the case's `n_alpha` columns, `n_beta`
    /// of them doubly occupied.
    fn of(n_beta: usize, n_alpha: usize) -> [Vec<f64>; 4] {
        let (molecule, minimal, c_iao) = case(n_alpha);
        let mut out = [(); 4].map(|()| vec![f64::NAN; 2]);
        let [alpha, beta, charges, spin] = &mut out;
        let into = Populations {
            alpha,
            beta,
            charges,
            spin,
        };
        populations((&molecule, &minimal.basis), &c_iao, (n_beta, n_alpha), into);
        out
    }

    /// The closed shell's charges are Z less twice the populations,
    /// the C++ case's numbers exactly, with α and β the same bits and no
    /// spin; one singly occupied column added moves α alone, by its
    /// weights, exactly.
    #[test]
    fn partial_charges_are_z_less_the_occupied_populations() {
        let [alpha, beta, charges, spin] = of(2, 2);
        assert_eq!(alpha, [1.75, 0.25]);
        assert_eq!(beta, alpha);
        assert_eq!(charges, [8.0 - 2.0 * 1.75, 1.0 - 2.0 * 0.25]);
        assert_eq!(spin, [0.0, 0.0]);

        let [alpha, beta, charges, spin] = of(2, 3);
        assert_eq!(alpha, [2.75, 0.25]);
        assert_eq!(beta, [1.75, 0.25]);
        assert_eq!(charges, [8.0 - 2.75 - 1.75, 0.5]);
        assert_eq!(spin, [1.0, 0.0]);
    }
}
