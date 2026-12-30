//! `:basis_set`: an ordered collection of shells with its two AO layouts,
//! and the Cartesian-to-spherical transform built from it.

use contracts::debug_requires;
use fb_core::error_handling::{Error, check_or_abort};
use fb_core::primitives::double_factorial_odd;

use crate::{Shell, solid_harmonic_block};

/// An ordered collection of shells with atomic-orbital indexing:
/// `BasisSet`.
///
/// **Two parallel AO layouts.** The AOs are each shell's functions
/// concatenated in shell order: shell 0 owns `[0, n0)`, shell 1
/// `[n0, n0 + n1)`, and so on. In the Cartesian layout the kernels evaluate
/// ([`BasisSet::nao_cart`], [`BasisSet::ao_offset_cart`]) `n` is
/// `(l+1)(l+2)/2`; in the spherical layout the basis means ([`BasisSet::nao_sphe`], [`BasisSet::ao_offset_sphe`])
/// it is `2l+1`. [`spherical_transform_matrix`] bridges the two.
///
/// A basis made by [`crate::BasisStamp::place`] also records which atom owns
/// which shells, so per-atom work reads the grouping rather than re-deriving
/// it from centers.
///
/// Construction aborts if the Cartesian AO count passes `i32::MAX`, so every
/// count and offset fits the `int32_t` the kernels' AO offsets and 32-bit
/// BLAS dimensions take. `Default` is the empty basis.
#[derive(Clone, Debug, Default)]
pub struct BasisSet {
    shells: Vec<Shell>,
    // One offset per shell plus a trailing total, in each layout; empty
    // only for the default basis.
    ao_offsets_cart: Vec<u32>,
    ao_offsets_sphe: Vec<u32>,
    // One offset per atom plus a trailing total; empty with no per-atom map.
    atom_shell_offsets: Vec<u32>,
    name: String,
}

impl BasisSet {
    /// The basis over `shells`, whose order fixes the AO layout, with no
    /// per-atom shell map ([`BasisSet::natoms`] is 0) and no name.
    #[track_caller]
    pub fn new(shells: Vec<Shell>) -> BasisSet {
        BasisSet::build(shells, Vec::new(), String::new())
    }

    /// The basis over `shells`, grouped by atom: atom `a` owns shells
    /// `[atom_shell_offsets[a], atom_shell_offsets[a + 1])`, so the offsets
    /// must start at 0, never decrease and end at `shells.len()`; anything
    /// else aborts at the caller, since the one producer,
    /// [`crate::BasisStamp::place`], builds them in the loop that builds
    /// `shells`. `name` is the compiled-in set the shells were placed from,
    /// or empty ([`BasisSet::name`]).
    #[track_caller]
    pub fn with_atoms(
        shells: Vec<Shell>,
        atom_shell_offsets: Vec<u32>,
        name: impl Into<String>,
    ) -> BasisSet {
        let valid = atom_shell_offsets.first() == Some(&0)
            && atom_shell_offsets.last().map(|&n| n as usize) == Some(shells.len())
            && atom_shell_offsets.is_sorted()
            && u32::try_from(atom_shell_offsets.len()).is_ok();
        if !valid {
            check_or_abort::<()>(Err(Error::config(
                "BasisSet: atom shell offsets do not partition the shells",
            )));
        }
        BasisSet::build(shells, atom_shell_offsets, name.into())
    }

    /// Lays out both AO layouts over `shells`, aborting past `i32::MAX`
    /// Cartesian AOs.
    #[track_caller]
    fn build(shells: Vec<Shell>, atom_shell_offsets: Vec<u32>, name: String) -> BasisSet {
        let mut ao_offsets_cart = Vec::with_capacity(shells.len() + 1);
        let mut ao_offsets_sphe = Vec::with_capacity(shells.len() + 1);
        let (mut offset, mut spherical_offset) = (0u32, 0u32);
        for shell in &shells {
            ao_offsets_cart.push(offset);
            ao_offsets_sphe.push(spherical_offset);
            offset += shell.function_count_cart();
            spherical_offset += shell.function_count_sphe();
            // Per shell, so a u32 wrap cannot hide an oversized basis: one
            // shell adds far less than 2^31.
            if offset > i32::MAX as u32 {
                check_or_abort::<()>(Err(Error::config(format!(
                    "BasisSet: more than {} Cartesian AOs does not fit a 32-bit AO offset",
                    i32::MAX
                ))));
            }
        }
        ao_offsets_cart.push(offset);
        ao_offsets_sphe.push(spherical_offset);
        BasisSet {
            shells,
            ao_offsets_cart,
            ao_offsets_sphe,
            atom_shell_offsets,
            name,
        }
    }

    /// The number of atoms the shells are grouped by: the molecule's for a
    /// placed basis, 0 for one built from a bare shell list.
    pub fn natoms(&self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "with_atoms refuses more offsets than a u32 counts"
        )]
        let natoms = self.atom_shell_offsets.len().saturating_sub(1) as u32;
        natoms
    }

    /// The first shell atom `atom` owns. An atom not below
    /// [`BasisSet::natoms`] aborts at the caller.
    #[track_caller]
    pub fn atom_shell_offset(&self, atom: u32) -> u32 {
        if atom >= self.natoms() {
            check_or_abort::<()>(Err(Error::config(
                "BasisSet::atom_shell_offset: atom index out of range",
            )));
        }
        self.atom_shell_offsets[atom as usize]
    }

    /// The number of shells atom `atom` owns. An atom not below
    /// [`BasisSet::natoms`] aborts at the caller.
    #[track_caller]
    pub fn atom_shell_count(&self, atom: u32) -> u32 {
        if atom >= self.natoms() {
            check_or_abort::<()>(Err(Error::config(
                "BasisSet::atom_shell_count: atom index out of range",
            )));
        }
        self.atom_shell_offsets[atom as usize + 1] - self.atom_shell_offsets[atom as usize]
    }

    /// The canonical name of the compiled-in set the shells were placed
    /// from ([`crate::BasisStamp::name`]), or empty: set only where the
    /// shells are known to be that set's, since the SAD guess looks its
    /// baked densities up by it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The shells, in the order supplied.
    pub fn shells(&self) -> &[Shell] {
        &self.shells
    }

    /// The number of shells.
    pub fn nshells(&self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "build refuses more Cartesian AOs than an i32 counts, and a shell holds one at least"
        )]
        let nshells = self.shells.len() as u32;
        nshells
    }

    /// The number of AOs in the Cartesian layout.
    pub fn nao_cart(&self) -> u32 {
        self.ao_offsets_cart.last().copied().unwrap_or(0)
    }

    /// The first Cartesian AO shell `shell_index` owns. An index not below
    /// [`BasisSet::nshells`] aborts at the caller, as `std::vector::at`
    /// would throw: every caller loops over the basis's own shells.
    #[track_caller]
    pub fn ao_offset_cart(&self, shell_index: u32) -> u32 {
        if shell_index >= self.nshells() {
            check_or_abort::<()>(Err(Error::config(
                "BasisSet::ao_offset_cart: shell index out of range",
            )));
        }
        self.ao_offsets_cart[shell_index as usize]
    }

    /// The number of AOs in the spherical layout; [`BasisSet::nao_cart`]
    /// exactly when no shell is above p.
    pub fn nao_sphe(&self) -> u32 {
        self.ao_offsets_sphe.last().copied().unwrap_or(0)
    }

    /// The first spherical AO shell `shell_index` owns. An index not below
    /// [`BasisSet::nshells`] aborts at the caller.
    #[track_caller]
    pub fn ao_offset_sphe(&self, shell_index: u32) -> u32 {
        if shell_index >= self.nshells() {
            check_or_abort::<()>(Err(Error::config(
                "BasisSet::ao_offset_sphe: shell index out of range",
            )));
        }
        self.ao_offsets_sphe[shell_index as usize]
    }
}

/// The Cartesian-to-spherical transform `U` for `basis`, written into `u`,
/// every element of it: `spherical_transform_matrix`.
///
/// `U` is `nao_cart` × `nao_sphe`, column-major (`(i, j)` at
/// `i + j * nao_cart`, ready for a BLAS call), so that `Uᵀ M U` turns a
/// Cartesian-AO matrix `M` into the same quantity over the spherical layout.
///
/// Block-diagonal, one block per shell at
/// ([`BasisSet::ao_offset_cart`], [`BasisSet::ao_offset_sphe`]): the shell's
/// [`solid_harmonic_block`] scaled by `sqrt((2l-1)!!)`.
///
/// **Why that scale, and nothing else.** Every Cartesian component of a shell
/// shares one radial contraction, so the harmonic block combines them
/// whatever that radial part's normalization. The block is orthonormal under
/// the raw monomial moments, while this tree's Cartesian AOs carry
/// [`crate::ShellStamp::primitive_normalized`]'s `(l,0,0)` scale on every
/// component; `(2l-1)!!` is exactly the ratio of the two. So for one
/// normalized primitive, `Uᵀ S U` is the identity on the shell's block, and
/// for a contraction (never renormalized) a uniform scalar times it, every
/// cross-`m` entry zero either way.
///
/// `U`'s columns are orthonormal under the Cartesian overlap, not the plain
/// dot product: `Uᵀ U` is not the identity.
///
/// It writes into a slice, so a step computes `U` straight into the buffer
/// it is bound for (`docs/memory.md`, "The budget").
#[debug_requires(
    u.len() == basis.nao_cart() as usize * basis.nao_sphe() as usize,
    "u holds nao_cart × nao_sphe"
)]
pub fn spherical_transform_matrix(basis: &BasisSet, u: &mut [f64]) {
    let nrow = basis.nao_cart() as usize;
    u.fill(0.0);
    for (s, shell) in (0u32..).zip(basis.shells()) {
        let l = shell.angular_momentum();
        let row0 = basis.ao_offset_cart(s) as usize;
        let col0 = basis.ao_offset_sphe(s) as usize;
        let ncart = shell.function_count_cart() as usize;
        let nsph = shell.function_count_sphe() as usize;
        let block = solid_harmonic_block(l);
        let scale = double_factorial_odd(2 * l - 1).sqrt();
        for i in 0..ncart {
            for j in 0..nsph {
                u[row0 + i + (col0 + j) * nrow] = block[i + j * ncart] * scale;
            }
        }
    }
}

/// `cpp-final:test/basis/basis_set_host.cpp`, one test per case, each named
/// after it, and the acceptance check on a basis through f. The abort cases are
/// `tests/basis_abort.rs`.
#[cfg(test)]
#[expect(clippy::cast_sign_loss, reason = "test sizes are literals")]
mod tests;
