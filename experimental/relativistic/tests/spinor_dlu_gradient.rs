//! The two-component DLU core Hamiltonian's gradient (#6176) at a seeded
//! random Hermitian density, errors relative to the gradient's largest
//! element:
//!
//! - against a central difference of `crate::spinor_dlu`'s `h`, bare and
//!   screened, everything rebuilt at each geometry: water, H2S and HBr in
//!   contracted cc-pVDZ, HI in contracted x2c-SVPall-2c, to 1e-7. The
//!   difference is at 1e-3 bohr with one Richardson level, `dlu_gradient`'s;
//! - `Σ_A g_A = 0` to 1e-10;
//! - the screening is the same at two geometries, to 1e-13;
//! - without spin-orbit coupling, at `D = 1 ⊗ D_sf / 2`, it is
//!   `dlu_gradient` to 1e-11;
//! - Gaussian nuclei are refused.

use std::time::Instant;

use faer::c64;
use fb_basis::BasisStamp;
use fb_basis::molecule::Molecule;
use fb_relativistic::dlu::{Decoupling, dlu_parts};
use fb_relativistic::dlu_gradient::dlu_gradient;
use fb_relativistic::molecules::{self, BasisName};
use fb_relativistic::pvp::{components, pvp};
use fb_relativistic::spinor_dlu::{SpinorDlu, screening, spinor_dlu_parts};
use fb_relativistic::spinor_dlu_gradient::spinor_dlu_gradient;
use fb_relativistic::spinor_x2c::{Integrals, NuclearModel, spin_diagonal};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const STEP: f64 = 1e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-10;
const SPIN_FREE_BAR: f64 = 1e-11;
const FIXED_BAR: f64 = 1e-13;

/// A seeded random Hermitian `m × m` column-major matrix, parts in `[−1, 1)`.
fn random_hermitian(rng: &mut ChaCha8Rng, m: usize) -> Vec<c64> {
    let mut d = vec![c64::new(0.0, 0.0); m * m];
    for j in 0..m {
        for i in 0..=j {
            let im = if i == j {
                0.0
            } else {
                rng.random_range(-1.0..1.0)
            };
            let value = c64::new(rng.random_range(-1.0..1.0), im);
            d[i + m * j] = value;
            d[j + m * i] = value.conj();
        }
    }
    d
}

/// `molecule` with atom `atom`'s coordinate `k` moved by `shift`.
fn moved(molecule: &Molecule, (atom, k, shift): (usize, usize, f64)) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    match k {
        0 => r.x += shift,
        1 => r.y += shift,
        _ => r.z += shift,
    }
    Molecule::new(atoms, molecule.charge(), molecule.multiplicity())
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `max |a − b|`.
fn gap(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `Re Σ_ij D_ij h_ji`, `h` Hermitian.
fn energy(d: &[c64], h: &[c64]) -> f64 {
    d.iter()
        .zip(h)
        .map(|(d, h)| d.re * h.re + d.im * h.im)
        .sum()
}

/// The molecule's screening at its atoms' SAD densities, built there.
fn screening_at(stamp: &BasisStamp, molecule: &Molecule, c: f64) -> [Vec<f64>; 3] {
    let basis = stamp.primitive_normalized().place(molecule).unwrap();
    let density = fb_stamps::sad_density(
        &basis,
        molecule.atoms(),
        Some(fb_io::sad::builtin_sad_density),
    )
    .unwrap();
    screening(stamp, molecule, c, &density).unwrap()
}

/// The gradient of `name` in `set` against the difference, the sum rule and
/// the screening's stillness.
fn check(name: &str, set: BasisName, seed: u64) {
    let c = molecules::light_speed().unwrap();
    let molecule = molecules::load(name).unwrap().molecule;
    let stamp = set.stamp().unwrap();
    let parts = spinor_dlu_parts(&stamp, &molecule, c, NuclearModel::Point).unwrap();
    let n = parts.uncontraction.n_contracted;
    let d = random_hermitian(&mut ChaCha8Rng::seed_from_u64(seed), 2 * n);
    let start = Instant::now();
    let analytic = spinor_dlu_gradient(&parts, &molecule, c, &d).unwrap();
    let took = start.elapsed();
    let scale = largest(&analytic);

    // [bare, screened] at a displaced geometry, and its Richardson step below.
    let start = Instant::now();
    let energies = |at: (usize, usize, f64)| -> [f64; 2] {
        let molecule = moved(&molecule, at);
        let parts = spinor_dlu_parts(&stamp, &molecule, c, NuclearModel::Point).unwrap();
        [
            energy(&d, &parts.core_hamiltonian()),
            energy(&d, &parts.screened(&screening_at(&stamp, &molecule, c))),
        ]
    };
    let mut numeric = [Vec::new(), Vec::new()];
    for i in 0..analytic.len() {
        let at = |shift| energies((i / 3, i % 3, shift));
        let (p1, m1) = (at(STEP), at(-STEP));
        let (p2, m2) = (at(2.0 * STEP), at(-2.0 * STEP));
        for (k, numeric) in numeric.iter_mut().enumerate() {
            let near = (p1[k] - m1[k]) / (2.0 * STEP);
            let far = (p2[k] - m2[k]) / (4.0 * STEP);
            numeric.push((4.0 * near - far) / 3.0);
        }
    }
    let differenced = start.elapsed();
    let [bare, screened] = numeric.map(|numeric| gap(&analytic, &numeric) / scale);

    let natoms = molecule.atoms().len();
    let sum = (0..3)
        .map(|k| (0..natoms).map(|a| analytic[3 * a + k]).sum::<f64>().abs())
        .fold(0.0_f64, f64::max)
        / scale;

    let here = screening_at(&stamp, &molecule, c).concat();
    let there = screening_at(&stamp, &moved(&molecule, (1, 2, 0.1)), c).concat();
    let still = gap(&here, &there) / largest(&here);
    println!(
        "{name:6} n {n:3} N {:3}  bare {bare:.2e}  screened {screened:.2e}  sum rule {sum:.2e}  \
         screening moves {still:.1e}  largest {scale:.3e}  gradient {took:.2?} \
         difference {differenced:.2?}",
        parts.uncontraction.n_uncontracted
    );
    assert!(bare <= DIFFERENCE_BAR, "{name} bare: {bare:e}");
    assert!(screened <= DIFFERENCE_BAR, "{name} screened: {screened:e}");
    assert!(sum <= SUM_RULE_BAR, "{name}: sum rule {sum:e}");
    assert!(
        still <= FIXED_BAR,
        "{name}: the screening moved by {still:e}"
    );
}

#[test]
fn gradient_matches_a_central_difference_in_cc_pvdz() {
    for (seed, name) in (6176..).zip(["water", "h2s", "hbr"]) {
        check(name, BasisName::CcPvdz, seed);
    }
}

#[test]
fn gradient_matches_a_central_difference_for_hi() {
    check("hi", BasisName::X2cSvpAll2c, 6179);
}

#[test]
fn without_spin_orbit_it_is_the_spin_free_gradient() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(6180);
    for (name, set) in [
        ("water", BasisName::CcPvdz),
        ("h2s", BasisName::CcPvdz),
        ("hbr", BasisName::CcPvdz),
        ("hi", BasisName::X2cSvpAll2c),
    ] {
        let molecule = molecules::load(name).unwrap().molecule;
        let stamp = set.stamp().unwrap();
        let spin_free = dlu_parts(&stamp, &molecule, c, Decoupling::Dlu).unwrap();
        let (big, n) = (spin_free.n, spin_free.uncontraction.n_contracted);
        // spinor_dlu's parts with pV×p zero everywhere: 1 ⊗ the spin-free
        // atoms' X and R.
        let charges = fb_integrals_host::v_potential_en::point_charges(&molecule);
        let parts = SpinorDlu {
            model: NuclearModel::Point,
            integrals: Integrals {
                n: big,
                s: spin_free.s.clone(),
                t: spin_free.t.clone(),
                v: spin_free.v.clone(),
                pvp: pvp(&components(&spin_free.uncontraction.basis, &charges)),
                pvxp: [0, 1, 2].map(|_| vec![0.0; big * big]),
            },
            x: spin_diagonal(&spin_free.x, big),
            r: spin_diagonal(&spin_free.r, big),
            h: spin_diagonal(&spin_free.h, big),
            uncontraction: spin_free.uncontraction.clone(),
        };
        let d: Vec<f64> = random_hermitian(&mut rng, n).iter().map(|z| z.re).collect();
        let half: Vec<f64> = d.iter().map(|d| 0.5 * d).collect();
        let want = dlu_gradient(&spin_free, &molecule, c, &d).unwrap();
        let got = spinor_dlu_gradient(&parts, &molecule, c, &spin_diagonal(&half, n)).unwrap();
        let error = gap(&got, &want) / largest(&want);
        println!("{name}: vs dlu_gradient {error:.2e}");
        assert!(error <= SPIN_FREE_BAR, "{name}: {error:e}");
    }
}

#[test]
fn gaussian_nuclei_are_refused() {
    let c = molecules::light_speed().unwrap();
    let molecule = molecules::load("water").unwrap().molecule;
    let stamp = BasisName::CcPvdz.stamp().unwrap();
    let parts = spinor_dlu_parts(&stamp, &molecule, c, NuclearModel::Gaussian).unwrap();
    let n = parts.uncontraction.n_contracted;
    let d = vec![c64::new(0.0, 0.0); 4 * n * n];
    let error = spinor_dlu_gradient(&parts, &molecule, c, &d).unwrap_err();
    assert!(error.to_string().contains("Gaussian"), "{error}");
}
