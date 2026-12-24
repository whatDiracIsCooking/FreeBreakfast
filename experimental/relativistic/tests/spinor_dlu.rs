//! The atom-by-atom two-component X2C (#6171) on water and HBr in cc-pVDZ
//! and HI in x2c-SVPall-2c, against `reference/spinor_dlu.py` and
//! identities, each error relative to the largest element:
//!
//! - `h` within 1e-8 of the numpy assembly of PySCF's atomic `X` and `R`,
//!   and HBr's screened `h` the same;
//! - for one atom, `crate::spinor_x2c`'s `h` to 1e-12;
//! - at `c × 100`, the spin-dependent part is `(i/2) Σ_k σ_k ⊗ h^k` of
//!   `x2c_soc`'s DLU operator to `max T / c²`;
//! - bare and screened, Hermitian and time-reversal even to 1e-12.

use faer::c64;
use fb_relativistic::dlu::Decoupling;
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::spinor_dlu::{SpinorDlu, screening, spinor_dlu_parts};
use fb_relativistic::spinor_x2c::{
    NuclearModel, add_spin_orbit, spin_block, spin_diagonal, spinor_core_hamiltonian, time_reversed,
};
use fb_relativistic::x2c_soc::{Scaling, Source, x2c_soc};

const REFERENCE_BAR: f64 = 1e-8;
const IDENTITY_BAR: f64 = 1e-12;
const LIMIT_SCALE: f64 = 100.0;

const CASES: [(&str, BasisName); 3] = [
    ("water", BasisName::CcPvdz),
    ("hbr", BasisName::CcPvdz),
    ("hi", BasisName::X2cSvpAll2c),
];

fn largest(m: &[c64]) -> f64 {
    m.iter().fold(0.0, |a, z| a.max(z.re.hypot(z.im)))
}

/// `max |got − want| / max |want|`.
fn relative_error(got: &[c64], want: &[c64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let difference: Vec<c64> = got.iter().zip(want).map(|(g, w)| g - w).collect();
    largest(&difference) / largest(want)
}

fn parts(name: &str, set: BasisName, c: f64, model: NuclearModel) -> (TestMolecule, SpinorDlu) {
    let test = molecules::load(name).unwrap();
    let parts = spinor_dlu_parts(&set.stamp().unwrap(), &test.molecule, c, model).unwrap();
    (test, parts)
}

/// The molecule's screening at its atoms' baked cc-pVDZ stamps.
fn baked_screening(test: &TestMolecule, c: f64) -> [Vec<f64>; 3] {
    let density = fb_stamps::sad_density(
        &test.basis(Contraction::Contracted).unwrap(),
        test.molecule.atoms(),
        Some(fb_io::sad::builtin_sad_density),
    )
    .unwrap();
    let stamp = BasisName::CcPvdz.stamp().unwrap();
    screening(&stamp, &test.molecule, c, &density).unwrap()
}

/// `reference/data/spinor_dlu/<stem>_{re,im}.npy`.
fn reference(stem: &str) -> Vec<c64> {
    let part = |label| {
        molecules::read_reference(&format!("spinor_dlu/{stem}_{label}"))
            .unwrap()
            .data
    };
    part("re")
        .iter()
        .zip(&part("im"))
        .map(|(&re, &im)| c64::new(re, im))
        .collect()
}

#[test]
fn core_hamiltonian_matches_the_numpy_assembly() {
    let c = molecules::light_speed().unwrap();
    for (name, set) in CASES {
        let (test, parts) = parts(name, set, c, NuclearModel::Point);
        let stem = format!("{}_h", test.case(set, Contraction::Contracted));
        let error = relative_error(&parts.core_hamiltonian(), &reference(&stem));
        println!("{stem}: {error:.2e}");
        assert!(error <= REFERENCE_BAR, "{stem}: {error:e}");
    }
}

#[test]
fn screened_hamiltonian_matches_the_numpy_assembly() {
    let c = molecules::light_speed().unwrap();
    let (test, parts) = parts("hbr", BasisName::CcPvdz, c, NuclearModel::Point);
    let h = parts.screened(&baked_screening(&test, c));
    let want = reference("hbr_contracted_screened_h");
    let error = relative_error(&h, &want);
    // The screening alone, of its own largest element: beside the bare h it
    // is small.
    let bare = reference("hbr_contracted_h");
    let added =
        |h: &[c64], bare: &[c64]| -> Vec<c64> { h.iter().zip(bare).map(|(a, b)| a - b).collect() };
    let (got, want) = (added(&h, &parts.core_hamiltonian()), added(&want, &bare));
    let alone = relative_error(&got, &want);
    println!(
        "HBr screened: {error:.2e}; the screening ({:.3e} hartree) {alone:.2e}",
        largest(&want)
    );
    assert!(error.max(alone) <= REFERENCE_BAR, "{error:e}, {alone:e}");
}

#[test]
fn one_atom_is_the_molecular_hamiltonian() {
    let c = molecules::light_speed().unwrap();
    for (name, set, model) in [
        ("br", BasisName::CcPvdz, NuclearModel::Point),
        ("br", BasisName::CcPvdz, NuclearModel::Gaussian),
        ("i", BasisName::X2cSvpAll2c, NuclearModel::Point),
    ] {
        let (test, parts) = parts(name, set, c, model);
        let want =
            spinor_core_hamiltonian(&set.stamp().unwrap(), &test.molecule, c, model).unwrap();
        let error = relative_error(&parts.core_hamiltonian(), &want);
        println!("{name} {model:?}: {error:.2e}");
        assert!(error <= IDENTITY_BAR, "{name} {model:?}: {error:e}");
    }
}

#[test]
fn large_c_spin_orbit_is_the_first_order_operator() {
    let c = LIMIT_SCALE * molecules::light_speed().unwrap();
    for (name, set) in CASES {
        let (test, parts) = parts(name, set, c, NuclearModel::Point);
        let h = parts.core_hamiltonian();
        let n = parts.uncontraction.n_contracted;
        // The spin-dependent part: h less the mean of its two spin-diagonal
        // blocks on the diagonal.
        let (aa, bb) = (spin_block(&h, n, 0, 0), spin_block(&h, n, 1, 1));
        let mean: Vec<f64> = aa
            .iter()
            .zip(&bb)
            .map(|(a, b)| 0.5 * (a.re + b.re))
            .collect();
        let got: Vec<c64> = h
            .iter()
            .zip(&spin_diagonal(&mean, n))
            .map(|(h, m)| h - m)
            .collect();
        let first = x2c_soc(
            &set.stamp().unwrap(),
            &test.molecule,
            c,
            Source::Atomic(Decoupling::Dlu),
            Scaling::Bare,
        )
        .unwrap();
        let mut want = vec![c64::new(0.0, 0.0); 4 * n * n];
        add_spin_orbit(&mut want, n, &first.contracted());
        let t = parts
            .integrals
            .t
            .iter()
            .fold(0.0_f64, |m, t| m.max(t.abs()));
        let bar = t / (c * c);
        let error = relative_error(&got, &want);
        println!("{name}: {error:.2e}, max T/c² {bar:.2e}");
        assert!(error <= bar, "{name}: {error:e} over {bar:e}");
    }
}

#[test]
fn hermitian_and_time_reversal_even() {
    let c = molecules::light_speed().unwrap();
    for (name, set) in CASES {
        let (test, parts) = parts(name, set, c, NuclearModel::Point);
        let n = parts.uncontraction.n_contracted;
        let mut cases = vec![("bare", parts.core_hamiltonian())];
        if set == BasisName::CcPvdz {
            cases.push(("screened", parts.screened(&baked_screening(&test, c))));
        }
        for (label, h) in cases {
            let m = 2 * n;
            let adjoint: Vec<c64> = (0..m * m).map(|k| h[k / m + k % m * m].conj()).collect();
            let hermitian = relative_error(&h, &adjoint);
            let reversal = relative_error(&h, &time_reversed(&h, n));
            println!("{name} {label}: Hermitian {hermitian:.2e}, reversal {reversal:.2e}");
            assert!(hermitian <= IDENTITY_BAR, "{name} {label}: {hermitian:e}");
            assert!(reversal <= IDENTITY_BAR, "{name} {label}: {reversal:e}");
        }
    }
}
