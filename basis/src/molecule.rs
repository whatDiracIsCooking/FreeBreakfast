//! `cpp-final:src/molecule` (module `free_breakfast.molecule`), its host
//! half: a geometry as host data, its electron count, and the nuclear
//! repulsion energy; and `cpp-final:src/atom`, the element and one positioned
//! atom, as the module [`atom`].
//!
//! Everything is in atomic units: positions in bohr, energies in hartree,
//! a nucleus named by its element (Z). In Hartree atomic units the Coulomb
//! prefactor is exactly 1, so the repulsion is a bare `Σ Z_A Z_B / R_AB`.
//!
//! | C++ (`free_breakfast`) | Here |
//! |---|---|
//! | `distance` | [`distance`] |
//! | `nuclear_charge` | [`nuclear_charge`] |
//! | `Molecule(res, atoms, charge = 0, multiplicity = 1)` | [`Molecule::new`]`(atoms, charge, multiplicity)`, aborting on the same inputs |
//! | `atoms`, `natoms`, `charge`, `multiplicity`, `total_nuclear_charge`, `electron_count` | the [`Molecule`] methods of those names |
//! | the masses and positions `cpp-final:src/geometry/frequencies.cpp` gathers | [`Molecule::masses`], the most abundant isotope's, and [`Molecule::positions`], each a `Vec` in the atoms' order |
//! | `nuclear_repulsion_energy` | [`nuclear_repulsion_energy`] |
//! | the nuclear repulsion gradient and Hessian | [`nuclear_repulsion_gradient`] and [`nuclear_repulsion_hessian`] |
//! | the nuclei on the device (`Molecule`'s `upload`, `view`, `device_stream`), `nuclei_view.h`'s `NucleiView` | nothing: the nuclei stay on the host, below |
//! | `molecule_footprint` | nothing: there is no device copy to count |
//! | the re-export of `free_breakfast.atom` and `free_breakfast.core.types` | nothing: a dependent names [`atom`] and `fb_core::types` itself |
//!
//! **The nuclei stay on the host.** The C++ `Molecule` uploads Z and the
//! positions at construction, from buffers it allocates itself, so building
//! one needs a GPU and the type is movable, not copyable. Here a `Molecule`
//! is host data alone, `Clone`, built on a device-less box, and this crate
//! links nothing. No step needs the nuclei on the device: the core
//! Hamiltonian step reads them on the host
//! (`fb_integrals_host::v_potential_en::point_charges`).
//!
//! **No default arguments.** Rust has none, so [`Molecule::new`] takes the
//! charge and multiplicity every time; a neutral singlet is `(atoms, 0, 1)`.
//!
//! The distance and the repulsion energy run the C++ loops in the same
//! order, so each result is the same double; the repulsion's gradient and
//! Hessian sum over the atoms in their order, so each is the same double on
//! any machine.

pub mod atom;

use contracts::debug_requires;
use fb_core::eq;

use crate::molecule::atom::Atom;
use fb_core::constants::ISOTOPE_MASSES;
use fb_core::error_handling::{Error, check_or_abort};
use fb_core::types::Double3;

/// The Euclidean distance between two points, in bohr: `distance`.
pub fn distance(a: Double3, b: Double3) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    ((dx * dx) + (dy * dy) + (dz * dz)).sqrt()
}

/// The atomic number Z of `atom`, its nuclear charge: `nuclear_charge`.
pub fn nuclear_charge(atom: &Atom) -> i32 {
    i32::from(atom.element.z())
}

/// Atoms with a net charge and a spin multiplicity, fixed at construction:
/// `Molecule`, without its nuclei on the device (the module doc says where
/// they go).
///
/// `charge` is in units of the elementary charge, positive for a cation;
/// `multiplicity` is 2S + 1.
#[derive(Clone, Debug)]
pub struct Molecule {
    atoms: Vec<Atom>,
    charge: i32,
    multiplicity: i32,
}

impl Molecule {
    /// Hold `atoms` (positions in bohr), with `charge` and `multiplicity`.
    ///
    /// No atoms, or more than an `i32` counts, aborts at the caller with a
    /// critical line, as the C++ constructor does. Input that can be empty,
    /// an XYZ file, is refused as an [`Error`] by its reader before a
    /// `Molecule` is built.
    #[track_caller]
    pub fn new(atoms: Vec<Atom>, charge: i32, multiplicity: i32) -> Molecule {
        if atoms.is_empty() || i32::try_from(atoms.len()).is_err() {
            check_or_abort::<()>(Err(Error::config(format!(
                "Molecule: a molecule of {} atoms",
                atoms.len()
            ))));
        }
        Molecule {
            atoms,
            charge,
            multiplicity,
        }
    }

    /// The atoms, in the order supplied.
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// The atoms' masses in daltons, in their order: each element's most
    /// abundant isotope's, [`ISOTOPE_MASSES`], a ghost's 0. The harmonic
    /// analysis's (`fb_recipes::harmonic`).
    pub fn masses(&self) -> Vec<f64> {
        self.atoms
            .iter()
            .map(|a| ISOTOPE_MASSES[a.element as usize])
            .collect()
    }

    /// The atoms' positions in bohr, in their order.
    pub fn positions(&self) -> Vec<Double3> {
        self.atoms.iter().map(|a| a.position).collect()
    }

    /// The number of nuclei.
    pub fn natoms(&self) -> u32 {
        // In range: `new` refuses more than an `i32` counts.
        self.atoms.len() as u32
    }

    /// The net charge, in units of the elementary charge.
    pub fn charge(&self) -> i32 {
        self.charge
    }

    /// The spin multiplicity, 2S + 1.
    pub fn multiplicity(&self) -> i32 {
        self.multiplicity
    }

    /// The total nuclear charge, `Σ Z_A`.
    pub fn total_nuclear_charge(&self) -> i32 {
        self.atoms.iter().map(nuclear_charge).sum()
    }

    /// The number of electrons, `Σ Z_A - charge`: removing an electron
    /// leaves a cation of charge +1, so the count falls as the charge rises.
    pub fn electron_count(&self) -> i32 {
        self.total_nuclear_charge() - self.charge
    }
}

/// The product of two atoms' charges, `Z_A Z_B`, as the C++ forms it.
fn charge_product(a: &Atom, b: &Atom) -> f64 {
    f64::from(nuclear_charge(a)) * f64::from(nuclear_charge(b))
}

/// The nuclear repulsion energy `E_nn = Σ_{A<B} Z_A Z_B / R_AB`, in
/// hartree: `nuclear_repulsion_energy`.
///
/// Each unordered pair is counted once; one atom has no pairs, and zero
/// energy.
pub fn nuclear_repulsion_energy(molecule: &Molecule) -> f64 {
    let atoms = molecule.atoms();
    let mut energy = 0.0;
    for (a, atom_a) in atoms.iter().enumerate() {
        for atom_b in &atoms[a + 1..] {
            let r = distance(atom_a.position, atom_b.position);
            energy += charge_product(atom_a, atom_b) / r;
        }
    }
    energy
}

/// `∂E_nn/∂R_Ak`, the nuclear repulsion's gradient, `n_atom × 3` at
/// `3 A + k` in hartree/bohr:
/// `−Σ_{B ≠ A} Z_A Z_B (R_A − R_B)_k / |R_A − R_B|³`, each atom's row
/// summed over the other atoms in their order.
///
/// ```
/// use fb_basis::molecule::{Molecule, nuclear_repulsion_gradient};
/// use fb_basis::molecule::atom::{Atom, Element};
/// use fb_core::types::Double3;
///
/// let at = |z| Atom { position: Double3 { x: 0.0, y: 0.0, z }, element: Element::H };
/// let h2 = Molecule::new(vec![at(0.0), at(1.4)], 0, 1);
/// // The repulsion pushes the atoms apart: down the gradient.
/// let g = nuclear_repulsion_gradient(&h2);
/// assert_eq!(g, [0.0, 0.0, 1.0 / (1.4 * 1.4), 0.0, 0.0, -1.0 / (1.4 * 1.4)]);
/// ```
pub fn nuclear_repulsion_gradient(molecule: &Molecule) -> Vec<f64> {
    let atoms = molecule.atoms();
    let mut g = vec![0.0; 3 * atoms.len()];
    for (a, atom_a) in atoms.iter().enumerate() {
        let mut row = [0.0; 3];
        for (b, atom_b) in atoms.iter().enumerate() {
            if a == b {
                continue;
            }
            let r = separation(atom_a, atom_b);
            let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            let scale = charge_product(atom_a, atom_b) / (d2 * d2.sqrt());
            for k in 0..3 {
                row[k] -= scale * r[k];
            }
        }
        g[3 * a..3 * a + 3].copy_from_slice(&row);
    }
    g
}

/// `∂²E_nn/∂R_Ak ∂R_Bl`, the nuclear repulsion's Hessian,
/// `3 n_atom × 3 n_atom` at `(3 A + k) 3 n_atom + 3 B + l` in
/// hartree/bohr²: for `A ≠ B` the block
/// `Z_A Z_B (δ_kl / r³ − 3 r_k r_l / r⁵)`, `r = R_A − R_B`, and on the
/// diagonal minus the sum of its row's other blocks, summed in the atoms'
/// order. Exactly symmetric, and each row sums to zero, to rounding.
///
/// ```
/// use fb_basis::molecule::{Molecule, nuclear_repulsion_hessian};
/// use fb_basis::molecule::atom::{Atom, Element};
/// use fb_core::types::Double3;
///
/// let at = |z| Atom { position: Double3 { x: 0.0, y: 0.0, z }, element: Element::H };
/// let h2 = Molecule::new(vec![at(0.0), at(2.0)], 0, 1);
/// let h = nuclear_repulsion_hessian(&h2);
/// // Along the bond, d²(1/r)/dr² = 2 / r³; across it, -1 / r³.
/// assert_eq!(h[2 * 6 + 2], 0.25);
/// assert_eq!(h[0], -0.125);
/// assert_eq!(h[2 * 6 + 5], -0.25);
/// ```
pub fn nuclear_repulsion_hessian(molecule: &Molecule) -> Vec<f64> {
    let atoms = molecule.atoms();
    let n3 = 3 * atoms.len();
    let mut h = vec![0.0; n3 * n3];
    for (a, atom_a) in atoms.iter().enumerate() {
        for (b, atom_b) in atoms.iter().enumerate().take(a) {
            let r = separation(atom_a, atom_b);
            let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            let inverse3 = charge_product(atom_a, atom_b) / (d2 * d2.sqrt());
            for k in 0..3 {
                for l in 0..3 {
                    let delta = if k == l { inverse3 } else { 0.0 };
                    // r_k r_l first, so the block is symmetric to the bit.
                    let v = delta - 3.0 * inverse3 * (r[k] * r[l]) / d2;
                    h[(3 * a + k) * n3 + 3 * b + l] = v;
                    h[(3 * b + k) * n3 + 3 * a + l] = v;
                    h[(3 * a + k) * n3 + 3 * a + l] -= v;
                    h[(3 * b + k) * n3 + 3 * b + l] -= v;
                }
            }
        }
    }
    h
}

/// `∂³E_nn/∂R_Ak ∂R_Bl ∂R_Cm`, the nuclear repulsion's third derivative,
/// `(3 n_atom)³` at `((3 A + k) 3 n_atom + 3 B + l) 3 n_atom + 3 C + m` in
/// hartree/bohr³. A pair of atoms `A ≠ B` adds
/// `X_klm = Z_A Z_B (3 (δ_kl r_m + δ_km r_l + δ_lm r_k) / r⁵ − 15 r_k r_l r_m / r⁷)`,
/// `r = R_A − R_B`, the third derivative of `Z_A Z_B / r` by `R_A`, to
/// each of its eight blocks with the sign `(−1)^q`, `q` the indices on
/// `B`: written where the block mixes the two atoms, summed into
/// `(A, A, A)` and `(B, B, B)` in the atoms' order. Exactly symmetric
/// under every permutation of the three indices, and summing to zero over
/// the atoms on each index, to rounding.
///
/// ```
/// use fb_basis::molecule::{Molecule, nuclear_repulsion_cubic};
/// use fb_basis::molecule::atom::{Atom, Element};
/// use fb_core::types::Double3;
///
/// let at = |z| Atom { position: Double3 { x: 0.0, y: 0.0, z }, element: Element::H };
/// let h2 = Molecule::new(vec![at(0.0), at(2.0)], 0, 1);
/// let c = nuclear_repulsion_cubic(&h2);
/// // r = R_0 - R_1 = (0, 0, -2). Along the bond, d³(1/|z|)/dz³ = 6 / z⁴
/// // for z < 0; across it, d³(1/r)/dx² dz = 3 r_z / r⁵.
/// let at = |a: usize, k: usize, b: usize, l: usize, c: usize, m: usize| {
///     ((3 * a + k) * 6 + 3 * b + l) * 6 + 3 * c + m
/// };
/// assert_eq!(c[at(0, 2, 0, 2, 0, 2)], 0.375);
/// assert_eq!(c[at(0, 2, 0, 2, 1, 2)], -0.375);
/// assert_eq!(c[at(0, 0, 0, 0, 0, 2)], -0.1875);
/// ```
pub fn nuclear_repulsion_cubic(molecule: &Molecule) -> Vec<f64> {
    let mut c = vec![0.0; (3 * molecule.natoms() as usize).pow(3)];
    nuclear_repulsion_cubic_into(molecule, &mut c);
    c
}

/// [`nuclear_repulsion_cubic`] written into `out`, every value of it, the
/// `(3 n_atom)³` tensor in the same order: bitwise the same tensor, which
/// [`nuclear_repulsion_cubic`] makes by calling this.
///
/// ```
/// use fb_basis::molecule::{Molecule, nuclear_repulsion_cubic, nuclear_repulsion_cubic_into};
/// use fb_basis::molecule::atom::{Atom, Element};
/// use fb_core::types::Double3;
///
/// let at = |x, z, element| Atom { position: Double3 { x, y: 0.0, z }, element };
/// let m = Molecule::new(vec![at(0.0, 0.0, Element::O), at(1.4, 1.1, Element::H)], 0, 2);
/// let mut out = vec![f64::NAN; 216];
/// nuclear_repulsion_cubic_into(&m, &mut out);
/// let c = nuclear_repulsion_cubic(&m);
/// assert!(c.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()));
/// ```
#[debug_requires(
    eq!(Some(out.len()), (3 * molecule.natoms() as usize).checked_pow(3)),
    "out is (3 n_atom)³"
)]
pub fn nuclear_repulsion_cubic_into(molecule: &Molecule, out: &mut [f64]) {
    let atoms = molecule.atoms();
    let n3 = 3 * atoms.len();
    let c = out;
    c.fill(0.0);
    for (a, atom_a) in atoms.iter().enumerate() {
        for (b, atom_b) in atoms.iter().enumerate().take(a) {
            let r = separation(atom_a, atom_b);
            let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            let inverse5 = charge_product(atom_a, atom_b) / (d2 * d2 * d2.sqrt());
            // Each value from its axes in ascending order, so every
            // permutation of them is the same bits.
            let x = |k: usize, l: usize, m: usize| {
                let mut s = [k, l, m];
                s.sort_unstable();
                let [k, l, m] = s;
                let delta = |i: usize, j: usize, o: usize| if i == j { r[o] } else { 0.0 };
                let deltas = delta(k, l, m) + delta(k, m, l) + delta(l, m, k);
                inverse5 * (3.0 * deltas - 15.0 * (r[k] * r[l] * r[m]) / d2)
            };
            let pair = [a, b];
            // Bit q of `sides` puts index q on B.
            for sides in 0..8_usize {
                let at = [0, 1, 2].map(|q| 3 * pair[(sides >> q) & 1]);
                let odd = sides.count_ones() % 2 == 1;
                for k in 0..3 {
                    for l in 0..3 {
                        for m in 0..3 {
                            let v = if odd { -x(k, l, m) } else { x(k, l, m) };
                            let o = &mut c[((at[0] + k) * n3 + at[1] + l) * n3 + at[2] + m];
                            if sides == 0 || sides == 7 {
                                *o += v;
                            } else {
                                *o = v;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// `R_A − R_B` of two atoms, bohr.
fn separation(a: &Atom, b: &Atom) -> [f64; 3] {
    [
        a.position.x - b.position.x,
        a.position.y - b.position.y,
        a.position.z - b.position.z,
    ]
}

/// `cpp-final:test/gtest/molecule_host.cpp`, and the cases of
/// `cpp-final:test/gtest/molecule_gpu.cpp` that need no device here, each named
/// after its C++ case. The abort case is `tests/molecule_abort.rs`.
#[cfg(test)]
mod tests;
