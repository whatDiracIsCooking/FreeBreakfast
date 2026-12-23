//! A closed-shell Kohn-Sham SCF (#5788): `fb_host_scf::rhf` with
//! `fb_grid::ks::vxc` through its Fock hook, `lda,vwn` and `pbe,pbe`, on
//! water and formaldehyde in the tree's cc-pVDZ fitted in cc-pVDZ-JKFIT, on
//! the SSF grid, against PySCF's `dft.RKS(mol).density_fit` on the same
//! grid (`tools/grid/reference_kohn_sham.py`).
//!
//! `rhf` builds `F = h + J − K/2 + V[D]`. A pure functional has no exact
//! exchange, so the hook returns `V = V_xc[D] + K[D]/2` and its energy
//! `E_xc[D] + tr(D K[D])/4`: `F = h + J + V_xc` and
//! `E = tr(D h) + tr(D J)/2 + E_xc + E_nuc`. K is `fb_host_scf::jk`'s over
//! the same fit, so the two cancel to rounding.
//!
//! **The bars** are `fb_host_scf::rhf`'s, at converged points: the energy
//! 1e-8 hartree, second order in either side's stopping commutator (1e-9 or
//! tighter), and D 1e-6 of its largest element, first order in it. Under
//! both, E_xc and V_xc at one D agree with `nr_rks` to 1e-10
//! (`tests/ks.rs`).

use std::path::PathBuf;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::vxc;
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;
use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use serde_json::Value;

const ENERGY_BAR: f64 = 1e-8;
const DENSITY_BAR: f64 = 1e-6;
/// `Scf::fock − (h + J + V_xc[D])`, of the largest element: K/2 subtracted
/// and added back, and one more evaluation of each term at the same D.
const FOCK_BAR: f64 = 1e-12;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// A case's molecule, from its header.
fn molecule(case: &Value) -> Molecule {
    let z = case["z"].as_array().expect("z");
    let coords = case["coords_bohr"].as_array().expect("coords");
    let atoms = z
        .iter()
        .zip(coords)
        .map(|(z, r)| {
            let r = |i: usize| r[i].as_f64().expect("a coordinate");
            Atom {
                position: Double3 {
                    x: r(0),
                    y: r(1),
                    z: r(2),
                },
                element: Element::from_z(z.as_u64().expect("a charge") as u8).expect("an element"),
            }
        })
        .collect();
    Molecule::new(atoms, 0, 1)
}

/// The orbital and the fitting set on `molecule`, primitive-normalised.
fn bases(molecule: &Molecule) -> (BasisSet, BasisSet) {
    let orbital = fb_io::basis::resolve_basis("cc-pVDZ").expect("cc-pVDZ is compiled in");
    let aux = fb_io::basis::resolve_aux_basis("cc-pVDZ-JKFIT").expect("the JKFIT is compiled in");
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(molecule)
            .expect("the basis places")
    };
    (place(orbital), place(aux))
}

/// The largest `|a_i − b_i|` over the largest `|b_i|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    worst / scale
}

fn matches_density_fitted_rks(key: &str, functional: Functional) {
    let text = std::fs::read_to_string(data("kohn_sham.json")).expect("the header reads");
    let header: Value = serde_json::from_str(&text).expect("the header is JSON");
    let level = header["level"].as_u64().expect("a level") as usize;
    let cases = header["cases"].as_array().expect("cases");
    let mut seen = 0;
    for case in cases.iter().filter(|c| c["functional"] == key) {
        seen += 1;
        let name = case["name"].as_str().expect("a name");
        let molecule = molecule(case);
        let (basis, aux) = bases(&molecule);
        let charges: Vec<u32> = case["z"]
            .as_array()
            .expect("z")
            .iter()
            .map(|z| z.as_u64().expect("a charge") as u32)
            .collect();
        let nuclei: Vec<[f64; 3]> = molecule
            .atoms()
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf).expect("the grid");
        assert_eq!(
            Some(grid.points.len() as u64),
            case["n_points"].as_u64(),
            "{name}"
        );
        let ao = Ao::new(&basis);
        let nao = ao.nao();
        let core = core_hamiltonian(&basis, &molecule);
        let fit = Fit::new(&basis, &aux).expect("the metric factors");

        let mut exc = 0.0;
        let mut hook = |d: &[f64]| {
            let xc = vxc(&grid, &ao, d, functional).expect("V_xc");
            let (_, k) = jk(&fit, d);
            exc = xc.exc;
            let exchange: f64 = d.iter().zip(&k).map(|(d, k)| d * k).sum();
            let v = xc.matrix.iter().zip(&k).map(|(v, k)| v + 0.5 * k).collect();
            (v, xc.exc + 0.25 * exchange)
        };
        let start = Instant::now();
        let scf = rhf(
            &molecule,
            &basis,
            &aux,
            &core,
            Some(&mut hook),
            &Options::default(),
        )
        .expect("the SCF converges");
        let seconds = start.elapsed().as_secs_f64();

        let energy = case["energy"].as_f64().expect("an energy");
        let energy_error = (scf.energy - energy).abs();
        let exc_error = (exc - case["exc"].as_f64().expect("exc")).abs();
        let file = case["dm_file"].as_str().expect("a file name");
        let want = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
        assert_eq!(want.shape, [nao, nao]);
        let density_error = relative(&scf.density, &want.data);

        let (j, _) = jk(&fit, &scf.density);
        let xc = vxc(&grid, &ao, &scf.density, functional).expect("V_xc");
        let fock: Vec<f64> = (0..nao * nao)
            .map(|i| core[i] + j[i] + xc.matrix[i])
            .collect();
        let fock_error = relative(&scf.fock, &fock);

        println!(
            "{key:7} {name:12} E {:.12}  ΔE {energy_error:.1e}  ΔE_xc {exc_error:.1e}  \
             D {density_error:.1e}  F {fock_error:.1e}  {} builds  {seconds:.2} s",
            scf.energy, scf.iterations
        );
        assert!(
            energy_error <= ENERGY_BAR,
            "{key} {name}: the energy is {energy_error:e} hartree off"
        );
        assert!(
            density_error <= DENSITY_BAR,
            "{key} {name}: D is {density_error:e} of its largest element off"
        );
        assert!(
            fock_error <= FOCK_BAR,
            "{key} {name}: F is not h + J + V_xc, by {fock_error:e} of its largest element"
        );
    }
    assert_eq!(seen, 2, "water and formaldehyde");
}

#[test]
fn lda_matches_density_fitted_rks() {
    matches_density_fitted_rks("lda_vwn", Functional::SlaterVwn5);
}

#[test]
fn pbe_matches_density_fitted_rks() {
    matches_density_fitted_rks("pbe", Functional::Pbe);
}
