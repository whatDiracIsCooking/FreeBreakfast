//! A carried NEVPT2 Hessian golden's reference point
//! (`docs/nevpt2_hessian.md`, "The parameter response and the tangent"),
//! which a test of a Hessian part along a real nuclear coordinate starts
//! from.
//!
//! - **The point** ([`Golden::load`]): the golden's molecule
//!   (`tests/data/nevpt2_hessian/<case>.json`, bohr) in its basis over
//!   cc-pVDZ-JKFIT, the AO core Hamiltonian from the host's integrals, and
//!   the committed start `nevpt2_point_<case>_c.npy`
//!   (`tools/emit/nevpt2_reference_point.py`: PySCF's DF-CASSCF at the
//!   golden's `active`, polished to |g| < 1e-10, in PySCF's AO order, its
//!   rows taken to the tree's by [`super::pyscf_rows`]). The test converges
//!   the one-root DF-CASSCF again from it with this tree's solver
//!   ([`super::water::Sa`] at weight 1, from
//!   [`super::water::Sa::started_at`]), the CI the solver's own lowest
//!   root, and canonicalizes the core and the virtuals over f.
//! - **The gauge is the point's** ([`super::water::Sa::gauged`] at [`GAUGE`]):
//!   each canonical orbital's sign and the root's are read off fixed
//!   random vectors before the integrals at the canonical orbitals are
//!   taken, an active orbital's carried into the root and the RDMs so the
//!   point stays the solve's, so h_MO, B_MO, λ^x and t are the
//!   same on every card, and a
//!   consumer's committed reference holds on both.

use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_core::primitives::unpack_lower;
use fb_core::types::Double3;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use serde_json::Value;

use super::pyscf_rows;
use super::water::{Shared, Water};

/// The gauge's seeds: the orbitals' reference vector over the AOs, the
/// root's over its determinants.
pub const GAUGE: [u64; 2] = [40_310, 40_311];

/// Holds a carried golden's case.
///
/// That is its document, the basis's name, the CASSCF energy it records and
/// that energy's bar (its `tolerances.analytic`), and its coordinates' rows
/// over the `3 n_atom` Cartesians, with their labels and irreps.
pub struct Golden {
    /// The case.
    pub name: String,
    /// Its document.
    pub doc: Value,
    /// The basis's name.
    pub basis: String,
    /// The CASSCF energy the document records.
    pub energy: f64,
    /// That energy's bar, the document's `tolerances.analytic`.
    pub bar: f64,
    /// The coordinates' rows over the `3 n_atom` Cartesians.
    pub coordinates: Vec<Vec<f64>>,
    /// The coordinates' labels.
    pub labels: Vec<String>,
    /// The coordinates' irreps.
    pub irreps: Vec<String>,
}

impl Golden {
    /// `name`'s golden and its point as a [`Water`]: the molecule, the
    /// sizes, the committed start in the tree's AO order, h and E_nuc.
    ///
    /// # Panics
    /// If a file or a key is missing, or the start's extent is not the
    /// golden's.
    pub fn load(name: &str) -> (Golden, Water) {
        let path = super::data_dir().join(format!("nevpt2_hessian/{name}.json"));
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("the golden"))
            .expect("the golden's JSON");
        let floats = |v: &Value| -> Vec<f64> {
            v.as_array()
                .expect("an array")
                .iter()
                .map(|x| x.as_f64().expect("a number"))
                .collect()
        };
        let atoms: Vec<Atom> = (doc["atoms"].as_array().expect("atoms").iter())
            .map(|a| {
                let at = floats(&a["coord"]);
                Atom {
                    position: Double3 {
                        x: at[0],
                        y: at[1],
                        z: at[2],
                    },
                    element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
                }
            })
            .collect();
        let molecule = Molecule::new(atoms, 0, 1);
        let basis_name = doc["basis"]["name"]
            .as_str()
            .expect("a basis")
            .to_lowercase();
        let basis = fb_io::basis::resolve_basis(&basis_name)
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let size = |key: &str| usize::try_from(doc[key].as_u64().expect("a size")).expect("a size");
        let (n, n_core, n_act, electrons) =
            (size("nao"), size("ncore"), size("ncas"), size("nelecas"));
        let pyscf =
            fb_io::npy::read_npy(&super::data_dir().join(format!("nevpt2_point_{name}_c.npy")))
                .expect("the committed start")
                .data;
        assert_eq!(pyscf.len(), n * n, "the start is n_ao × n_mo");
        let mut c = pyscf.clone();
        for (to, &from) in pyscf_rows(&basis).iter().enumerate() {
            for i in 0..n {
                c[to + n * i] = pyscf[from + n * i];
            }
        }
        let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
        let charges = point_charges(&molecule);
        let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
        let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
        h.resize(n * n, 0.0);
        unpack_lower(n, &mut h);
        let coordinates = &doc["coordinates"];
        let strings = |v: &Value| -> Vec<String> {
            (v.as_array().expect("an array").iter())
                .map(|x| x.as_str().expect("a string").to_owned())
                .collect()
        };
        let golden = Golden {
            name: name.to_owned(),
            energy: doc["energies"]["casscf"]
                .as_f64()
                .expect("the CASSCF energy"),
            bar: doc["tolerances"]["analytic"].as_f64().expect("the bar"),
            coordinates: (coordinates["vectors"].as_array().expect("the rows").iter())
                .map(floats)
                .collect(),
            labels: strings(&coordinates["labels"]),
            irreps: strings(&coordinates["irreps"]),
            basis: basis_name,
            doc,
        };
        let e_nuc = nuclear_repulsion_energy(&molecule);
        let water = Water {
            molecule,
            n_mo: n,
            n_core,
            n_act,
            c,
            h,
            e_nuc,
            electrons: (electrons / 2, electrons - electrons / 2),
        };
        (golden, water)
    }
}

/// The first derivatives of S and of `T + V` over every atom.
pub fn one_electron<E>(s: &Shared<E>) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.water.molecule.natoms() as usize;
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.water.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
}
