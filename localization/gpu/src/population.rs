//! Spin-resolved populations and charges over the intrinsic atomic
//! orbitals (Knizia, J. Chem. Theory Comput. 9, 4834 (2013), eq. 3).
//!
//! Host arithmetic over `C_IAO = IAOᵀ S C` ([`iao`](crate::iao)), the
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
//! **The d block** of a 3d atom A (§3.3 of the same paper, after Sit et
//! al.): d the five rows of its MINAO d shell, the eigenvalues of each
//! spin's `Dσ_d = C_IAO[d, :n_σ] C_IAO[d, :n_σ]ᵀ`, a gemm and a 5 × 5
//! syevd each on gpu0 ([`d_blocks`]); those above a threshold are the
//! atom's d electrons, and `(Z_A − 18)` less their count its oxidation
//! state, the 4s and 3d electrons of the neutral atom less the d ones
//! ([`DBlock::new`]). At a closed shell the two spins' are one gemm's
//! operands and their eigenvalues the same bits.
//!
//! cpp-final:src/analysis/population

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, blas_extent, part, part_mut};

use crate::{GPU0, OP_N, OP_T};

/// A d shell's functions.
const D: usize = 5;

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
    for ((a, atom), index) in molecule.atoms().iter().enumerate().zip(0u32..) {
        let first = minimal.atom_shell_offset(index);
        let rows = start(first)..start(first + minimal.atom_shell_count(index));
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

/// The first of atom `atom`'s MINAO d functions in `minimal`, its one
/// shell of l = 2; `None` where it has none or several.
#[must_use]
pub fn d_shell(minimal: &BasisSet, atom: usize) -> Option<usize> {
    let atom = u32::try_from(atom).ok()?;
    let first = minimal.atom_shell_offset(atom);
    let mut d = (first..first + minimal.atom_shell_count(atom))
        .filter(|&s| minimal.shells()[s as usize].angular_momentum() == 2);
    match (d.next(), d.next()) {
        (Some(s), None) => Some(minimal.ao_offset_sphe(s) as usize),
        _ => None,
    }
}

/// One atom's d block: each spin's five eigenvalues, ascending, the
/// counts above the threshold, and the oxidation state they give.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DBlock {
    /// The atom's index, 0-based.
    pub atom: usize,
    /// `Dα_d`'s eigenvalues.
    pub alpha_occupations: [f64; 5],
    /// `Dβ_d`'s eigenvalues.
    pub beta_occupations: [f64; 5],
    /// `Dα_d`'s eigenvalues above the threshold.
    pub alpha_count: usize,
    /// `Dβ_d`'s.
    pub beta_count: usize,
    /// The two counts' sum, the atom's d electrons.
    pub d_count: usize,
    /// `(Z − 18) − d_count`.
    pub oxidation_state: i32,
}

impl DBlock {
    /// The d block of atom `atom` of atomic number `z` from its two
    /// spins' eigenvalues, counted above `threshold`.
    #[must_use]
    pub fn new(
        (atom, z): (usize, i32),
        (alpha, beta): ([f64; 5], [f64; 5]),
        threshold: f64,
    ) -> DBlock {
        let count = |w: &[f64; 5]| w.iter().filter(|&&v| v > threshold).count();
        let (alpha_count, beta_count) = (count(&alpha), count(&beta));
        let d_count = alpha_count + beta_count;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "a count among two spins' five eigenvalues"
        )]
        let oxidation_state = z - 18 - d_count as i32;
        DBlock {
            atom,
            alpha_occupations: alpha,
            beta_occupations: beta,
            alpha_count,
            beta_count,
            d_count,
            oxidation_state,
        }
    }
}

/// [`d_blocks`]' tenants at `atoms` d blocks and syevd's `lwork` at
/// order 5, appended to `dev`.
pub struct DBlockSpans {
    /// The `2 · atoms` blocks, 5 × 5 each, α then β an atom; the
    /// eigenvectors after.
    blocks: Span<f64>,
    /// Their eigenvalues, five a block.
    values: Span<f64>,
    work: Span<f64>,
    /// syevd's flag a block.
    info: Span<i32>,
}

/// [`DBlockSpans`] appended to `dev`.
pub fn d_block_layout(dev: &mut Layout, atoms: usize, lwork: usize) -> DBlockSpans {
    DBlockSpans {
        blocks: dev.span(2 * atoms * D * D),
        values: dev.span(2 * atoms * D),
        work: dev.span(lwork),
        info: dev.span(2 * atoms),
    }
}

/// Each atom's `Dα_d` then `Dβ_d` from `c_iao`, and their eigenvalues
/// ascending, enqueued on gpu0's stream.
///
/// `c_iao` is `m × n_alpha` at leading
/// dimension `m`, an atom's d functions from row `rows[a]` ([`d_shell`]).
/// Returned are the
/// eigenvalues, five a block, and the solver's flags, one a block, for
/// the caller to read after its last enqueue.
///
/// # Errors
/// A BLAS or solver call's refusal.
#[debug_requires(
    m * n_alpha <= c_iao.len() && rows.iter().all(|&r| r + D <= m),
    "c_iao is m × n_alpha, each atom's d functions among its rows"
)]
#[debug_requires(n_beta <= n_alpha, "the doubly occupied columns lead")]
pub fn d_blocks<'l>(
    gpu: &GpuResources,
    scratch: &'l Lease<'_>,
    spans: DBlockSpans,
    (c_iao, m): (&impl DeviceSlice<f64>, usize),
    rows: &[usize],
    (n_beta, n_alpha): (usize, usize),
) -> Result<(DeviceScratch<'l, f64>, DeviceScratch<'l, i32>)> {
    let dev = |span| scratch.device(GPU0, span);
    let (mut blocks, mut values) = (dev(spans.blocks), dev(spans.values));
    let (mut work, mut info) = (dev(spans.work), scratch.device(GPU0, spans.info));
    let (di, mi) = (blas_extent("D", D)?, blas_extent("m", m)?);
    let counts = [
        blas_extent("n_alpha", n_alpha)?,
        blas_extent("n_beta", n_beta)?,
    ];
    for (a, &row) in rows.iter().enumerate() {
        let d = part(c_iao, row, c_iao.len() - row);
        for (s, ni) in counts.into_iter().enumerate() {
            let b = 2 * a + s;
            let mut block = part_mut(&mut blocks, D * D * b, D * D);
            gpu.gemm(
                OP_N, OP_T, di, di, ni, 1.0, &d, mi, &d, mi, 0.0, &mut block, di,
            )?;
            let mut w = part_mut(&mut values, D * b, D);
            let mut flag = part_mut(&mut info, b, 1);
            gpu.syevd(D, &mut block, &mut w, &mut work, &mut flag)?;
        }
    }
    Ok((values, info))
}

#[cfg(test)]
mod tests {
    //! The C++ module's `PartialChargesAreZLessTheOccupiedPopulations`
    //! (`cpp-final:test/gtest/analysis_host.cpp`), its populations the
    //! squared entries of a hand-written `C_IAO` over OH's MINAO.

    use super::{DBlock, Populations, d_shell, populations};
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

    /// High-spin Fe(III)'s d block, the counts above 0.8 five α and no β
    /// and its oxidation state `(26 − 18) − 5 = +3`; a threshold is
    /// strict; and OH's MINAO, with no d shell, has none.
    #[test]
    fn the_d_count_gives_the_oxidation_state() {
        let (alpha, beta) = ([1.0; 5], [0.025, 0.025, 0.025, 0.127, 0.127]);
        let fe = DBlock::new((0, 26), (alpha, beta), 0.8);
        let counts = (fe.alpha_count, fe.beta_count, fe.d_count);
        assert_eq!((counts, fe.oxidation_state), ((5, 0, 5), 3));
        let at = DBlock::new((0, 26), (alpha, beta), 0.127);
        assert_eq!((at.beta_count, at.oxidation_state), (0, 3));
        let (_, minimal, _) = case(1);
        assert_eq!(d_shell(&minimal.basis, 0), None);
    }
}
