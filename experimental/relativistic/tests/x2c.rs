//! The molecular spin-free X2C (#5452) on water, H2S, HBr and formaldehyde
//! of `molecules.json` in cc-pVDZ, against PySCF (`reference/x2c.py`) and
//! two identities:
//!
//! - `h = Pᵀ h_X2C P` within 1e-8, relative to its largest element, of
//!   `sfx2c1e`'s core Hamiltonian in the contracted set, and `h_X2C` of the
//!   same in the set given uncontracted (the contraction matrix itself
//!   checked first: `Pᵀ S P` is the contracted set's own overlap, to 1e-12);
//! - the same of Au and Tl in contracted x2c-SVPall-2c (#6427), their
//!   uncontracted p sets all but dependent, cond(S) of 1e12;
//! - the `N` positive-energy eigenvalues of the `2N` problem are the
//!   spectrum of `(h_X2C, S)` to 1e-9, each relative to itself (exact
//!   decoupling in the basis);
//! - at `c × 1e4`, `h` is `T + V` of the contracted set to 1e-7 relative to
//!   its largest element (the nonrelativistic limit).

use fb_basis::BasisStamp;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_relativistic::linalg::{eigh_generalized, unpack_lower};
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::x2c::{X2cParts, uncontraction, x2c_core_hamiltonian, x2c_parts};

const MOLECULES: [&str; 4] = ["water", "h2s", "hbr", "formaldehyde"];
const HEAVY_ATOMS: [&str; 2] = ["au", "tl"];
const HEAVY_SET: BasisName = BasisName::X2cSvpAll2c;
const HAMILTONIAN_BAR: f64 = 1e-8;
const CONTRACTION_BAR: f64 = 1e-12;
const SPECTRUM_BAR: f64 = 1e-9;
const LIMIT_BAR: f64 = 1e-7;
const LIMIT_SCALE: f64 = 1e4;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// The molecule `name` and its carried (contracted) basis stamp.
fn molecule(name: &str) -> (TestMolecule, BasisStamp) {
    let test = molecules::load(name).unwrap();
    let stamp = fb_io::basis::resolve_basis(&test.basis_name).unwrap();
    (test, stamp)
}

/// `got` against `reference/data/x2c/<case>_h.npy`.
fn check(case: &str, got: &[f64], n: usize) -> f64 {
    let file = format!("x2c/{case}_h");
    let want = molecules::read_reference(&file).unwrap();
    assert_eq!(want.shape, [n, n], "{file}");
    let error = relative_error(got, &want.data);
    println!("{file:36} n {n:3}  {error:.2e}");
    assert!(
        error <= HAMILTONIAN_BAR,
        "{file}: {error:e} of the largest element"
    );
    error
}

#[test]
fn core_hamiltonian_matches_pyscf() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let unc = uncontraction(&stamp, &test.molecule).unwrap();
        let n = unc.n_contracted;

        // P first: Pᵀ S_uncontracted P is the contracted set's own S.
        let s_unc = unpack_lower(unc.n_uncontracted, &overlap(&unc.basis));
        let s_con = unpack_lower(n, &overlap(&test.basis(Contraction::Contracted).unwrap()));
        let error = relative_error(&unc.contract(&s_unc), &s_con);
        println!("{name:14} Pᵀ S P vs S  n {n:3}  {error:.2e}");
        assert!(error <= CONTRACTION_BAR, "{name}: Pᵀ S P off by {error:e}");

        let parts = x2c_parts(&unc.basis, &point_charges(&test.molecule), c).unwrap();
        worst = worst.max(check(
            &format!("{name}_{}", Contraction::Uncontracted.label()),
            &parts.h,
            unc.n_uncontracted,
        ));
        let h = x2c_core_hamiltonian(&stamp, &test.molecule, c).unwrap();
        assert_eq!(h, unc.contract(&parts.h), "{name}: one path");
        worst = worst.max(check(
            &format!("{name}_{}", Contraction::Contracted.label()),
            &h,
            n,
        ));
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn heavy_atoms_match_pyscf() {
    let c = molecules::light_speed().unwrap();
    let stamp = HEAVY_SET.stamp().unwrap();
    for name in HEAVY_ATOMS {
        let test = molecules::load(name).unwrap();
        let n = uncontraction(&stamp, &test.molecule).unwrap().n_contracted;
        let h = x2c_core_hamiltonian(&stamp, &test.molecule, c).unwrap();
        check(&test.case(HEAVY_SET, Contraction::Contracted), &h, n);
    }
}

/// The uncontracted set's [`X2cParts`] of `name` at speed of light `c`.
fn parts(name: &str, c: f64) -> X2cParts {
    let (test, stamp) = molecule(name);
    let unc = uncontraction(&stamp, &test.molecule).unwrap();
    x2c_parts(&unc.basis, &point_charges(&test.molecule), c).unwrap()
}

#[test]
fn decoupling_is_exact_in_the_basis() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let x2c = parts(name, c);
        let (values, _) = eigh_generalized(&x2c.h, &x2c.s, x2c.n).unwrap();
        let error = values
            .iter()
            .zip(&x2c.energies)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs() / b.abs()));
        let lowest = x2c
            .energies
            .iter()
            .fold(f64::INFINITY, |m, e| m.min(e.abs()));
        println!(
            "{name:14} N {:3}  spectrum {error:.2e} (smallest |ε| {lowest:.3e})",
            x2c.n
        );
        assert!(error <= SPECTRUM_BAR, "{name}: spectrum off by {error:e}");
        worst = worst.max(error);
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn large_c_is_the_nonrelativistic_hamiltonian() {
    let c = molecules::light_speed().unwrap() * LIMIT_SCALE;
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let basis = test.basis(Contraction::Contracted).unwrap();
        let n = basis.nao_sphe() as usize;
        let t = unpack_lower(n, &kinetic(&basis));
        let v = unpack_lower(n, &potential_en(&basis, &point_charges(&test.molecule)));
        let tv: Vec<f64> = t.iter().zip(&v).map(|(a, b)| a + b).collect();
        let h = x2c_core_hamiltonian(&stamp, &test.molecule, c).unwrap();
        let error = relative_error(&h, &tv);
        println!("{name:14} n {n:3}  h − (T + V) {error:.2e}");
        assert!(
            error <= LIMIT_BAR,
            "{name}: {error:e} of the largest element"
        );
        worst = worst.max(error);
    }
    println!("largest: {worst:.2e}");
}
