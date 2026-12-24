//! The two-component X2C core Hamiltonian (#6164) against PySCF
//! (`reference/spinor_x2c.py`) and its identities, on water and HBr in
//! cc-pVDZ and HI in x2c-SVPall-2c, HI with point and Gaussian nuclei:
//!
//! - `h` within 1e-8 of its largest element of
//!   `scf.GHF(mol).x2c1e().get_hcore()`;
//! - with `pV×p` zero, `1 ⊗ h` of `crate::x2c` to 1e-10;
//! - Hermitian and time-reversal even to 1e-12;
//! - at `c × 100`, its spin-dependent part is `(i/2) Σ_k σ_k ⊗ h^k` of
//!   `x2c_soc` over the molecule's spin-free decoupling, to `max T / c²` of
//!   its largest element: the factor and the signs of `add_spin_orbit`.
//!
//! TlH (`-- --ignored`) is the size measurement of `notes/spinor_x2c.md`.

use std::time::Instant;

use faer::c64;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::gaussian_nucleus;
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::spinor_x2c::{
    NuclearModel, SpinorX2c, add_spin_orbit, contract, decouple, integrals, spin_block,
    spin_diagonal, spinor_core_hamiltonian, time_reversed,
};
use fb_relativistic::x2c::{Uncontraction, uncontraction, x2c_parts, x2c_parts_gaussian};
use fb_relativistic::x2c_soc::{Scaling, Source, x2c_soc};

const REFERENCE_BAR: f64 = 1e-8;
const SPIN_FREE_BAR: f64 = 1e-10;
const SYMMETRY_BAR: f64 = 1e-12;
const LIMIT_SCALE: f64 = 100.0;

type Case = (&'static str, BasisName, NuclearModel);

const CASES: [Case; 4] = [
    ("water", BasisName::CcPvdz, NuclearModel::Point),
    ("hbr", BasisName::CcPvdz, NuclearModel::Point),
    ("hi", BasisName::X2cSvpAll2c, NuclearModel::Point),
    ("hi", BasisName::X2cSvpAll2c, NuclearModel::Gaussian),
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

/// The molecule, its uncontraction and the decoupling at `c`, `pV×p`
/// dropped if not `spin_orbit`.
fn solve(
    (name, set, model): Case,
    c: f64,
    spin_orbit: bool,
) -> (TestMolecule, Uncontraction, SpinorX2c) {
    let test = molecules::load(name).unwrap();
    let unc = uncontraction(&set.stamp().unwrap(), &test.molecule).unwrap();
    let mut ints = integrals(&unc.basis, &test.molecule, model).unwrap();
    if !spin_orbit {
        ints.pvxp.iter_mut().for_each(|h| h.fill(0.0));
    }
    let x2c = decouple(ints, c).unwrap();
    (test, unc, x2c)
}

/// `h` of `case` against its reference: the relative error, printed.
fn reference_error((name, set, model): Case) -> f64 {
    let c = molecules::light_speed().unwrap();
    let test = molecules::load(name).unwrap();
    let start = Instant::now();
    let h = spinor_core_hamiltonian(&set.stamp().unwrap(), &test.molecule, c, model).unwrap();
    let seconds = start.elapsed().as_secs_f64();
    let nucleus = match model {
        NuclearModel::Point => "",
        NuclearModel::Gaussian => "_gaussian",
    };
    let stem = format!(
        "spinor_x2c/{}{nucleus}_h",
        test.case(set, Contraction::Contracted)
    );
    let part = |label| molecules::read_reference(&format!("{stem}_{label}")).unwrap();
    let (re, im) = (part("re"), part("im"));
    let want: Vec<c64> = re
        .data
        .iter()
        .zip(&im.data)
        .map(|(&re, &im)| c64::new(re, im))
        .collect();
    let error = relative_error(&h, &want);
    println!(
        "{stem:45} 2n {:3}  {error:.2e}  {seconds:.1} s",
        re.shape[0]
    );
    error
}

#[test]
fn core_hamiltonian_matches_pyscf() {
    for case in CASES {
        let error = reference_error(case);
        assert!(error <= REFERENCE_BAR, "{case:?}: {error:e}");
    }
}

/// The note's error and time, no bar: the uncontracted set's `cond(S)` is
/// 4.2e12, and PySCF's own `h` moves by 6e-9 when its integrals change in
/// their last bit (`notes/spinor_x2c.md`, "TlH").
#[test]
#[ignore = "a measurement for the note, no bar"]
fn tlh_error_and_time() {
    reference_error(("tlh", BasisName::X2cSvpAll2c, NuclearModel::Point));
}

#[test]
fn without_spin_orbit_it_is_the_spin_free_hamiltonian() {
    let c = molecules::light_speed().unwrap();
    for case in CASES {
        let (test, unc, spinor) = solve(case, c, false);
        let spin_free = match case.2 {
            NuclearModel::Point => {
                let charges = point_charges(&test.molecule);
                x2c_parts(&unc.basis, &charges, c)
            }
            NuclearModel::Gaussian => {
                let charges = gaussian_nucleus::nuclei(&test.molecule).unwrap();
                x2c_parts_gaussian(&unc.basis, &charges, c)
            }
        }
        .unwrap();
        let uncontracted = relative_error(&spinor.h, &spin_diagonal(&spin_free.h, spin_free.n));
        let contracted = relative_error(
            &contract(&unc, &spinor.h),
            &spin_diagonal(&unc.contract(&spin_free.h), unc.n_contracted),
        );
        println!("{case:?}: uncontracted {uncontracted:.2e}, contracted {contracted:.2e}");
        assert!(uncontracted.max(contracted) <= SPIN_FREE_BAR, "{case:?}");
    }
}

#[test]
fn hermitian_and_time_reversal_even() {
    let c = molecules::light_speed().unwrap();
    for case in CASES {
        let (_, unc, spinor) = solve(case, c, true);
        let contracted = contract(&unc, &spinor.h);
        for (label, h, n) in [
            ("uncontracted", &spinor.h, unc.n_uncontracted),
            ("contracted", &contracted, unc.n_contracted),
        ] {
            let m = 2 * n;
            let adjoint: Vec<c64> = (0..m * m).map(|k| h[k / m + k % m * m].conj()).collect();
            let hermitian = relative_error(h, &adjoint);
            let reversal = relative_error(h, &time_reversed(h, n));
            println!("{case:?} {label}: Hermitian {hermitian:.2e}, reversal {reversal:.2e}");
            assert!(hermitian <= SYMMETRY_BAR, "{case:?} {label}: {hermitian:e}");
            assert!(reversal <= SYMMETRY_BAR, "{case:?} {label}: {reversal:e}");
        }
    }
}

#[test]
fn large_c_spin_orbit_is_the_first_order_operator() {
    let c = LIMIT_SCALE * molecules::light_speed().unwrap();
    for case in &CASES[..3] {
        let (test, unc, spinor) = solve(*case, c, true);
        let h = contract(&unc, &spinor.h);
        let n = unc.n_contracted;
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
            &case.1.stamp().unwrap(),
            &test.molecule,
            c,
            Source::Molecular,
            Scaling::Bare,
        )
        .unwrap();
        let mut want = vec![c64::new(0.0, 0.0); 4 * n * n];
        add_spin_orbit(&mut want, n, &first.contracted());
        let t = spinor
            .integrals
            .t
            .iter()
            .fold(0.0_f64, |m, t| m.max(t.abs()));
        let bar = t / (c * c);
        let error = relative_error(&got, &want);
        println!("{case:?}: {error:.2e}, max T/c² {bar:.2e}");
        assert!(error <= bar, "{case:?}: {error:e} over {bar:e}");
    }
}
