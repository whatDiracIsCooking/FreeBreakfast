//! `fb_host_scf::three_center` (#5658): the tensor `(μν|P)` of every
//! molecule of `molecules.json` in cc-pVDZ against cc-pVDZ-JKFIT, of a
//! seeded all-s set at off-atom centres, and of water in sets of
//! `reference/three_center.py`'s own through g and l = 8, each against
//! PySCF's `int3c2e`; and the two contractions without the tensor against
//! the tensor contracted at seeded random `D` and `q`.
//!
//! The bars are of each array's largest element: 1e-10 against PySCF,
//! rounding through the Hermite and Boys recurrences (the bar
//! `experimental/relativistic`'s `pvp` holds); 1e-12 for the contractions,
//! the same sums in another order.
//!
//! Under `erf(ω r) / r` (#6526), the tensor and the metric `(P|Q)` of water
//! against PySCF's `int3c2e` and `int2c2e` in `with_range_coulomb(ω)`
//! (`reference/attenuated.py`), to 1e-12 absolute (the largest integral is
//! of order ten, so tens of roundings), and at ω = 1e6 against the Coulomb
//! ones, to 1e-9 of the largest element: `θ = 1 − α / ω²`, so an integral
//! moves by `(L + 1/2) α / ω²` of itself, `α` under the tightest fitting
//! exponent, 1.5e3 on oxygen, whose shells are s.

use std::time::Instant;

use fb_basis::{BasisSet, ShellStamp};
use fb_core::primitives::lower_index;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::three_center::{
    Operator, contract_aux, contract_density, metric_with, pair_count, tensor_into,
    tensor_into_with,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

const BAR: f64 = 1e-10;
const CONTRACTION_BAR: f64 = 1e-12;
/// The attenuated integrals', absolute.
const ATTENUATED_BAR: f64 = 1e-12;
/// The operator's limit at ω = 1e6.
const LIMIT_BAR: f64 = 1e-9;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// The tensor of `basis` and `aux`, and the seconds it took.
fn tensor(basis: &BasisSet, aux: &BasisSet) -> (Vec<f64>, f64) {
    let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let mut out = vec![f64::NAN; pair_count(n) * naux];
    let start = Instant::now();
    tensor_into(basis, aux, &mut out);
    (out, start.elapsed().as_secs_f64())
}

/// The tensor of `basis` and `aux` against `reference/data/<file>.npy`.
fn check(file: &str, basis: &BasisSet, aux: &BasisSet) -> f64 {
    let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let want = molecules::read_reference(file).unwrap();
    assert_eq!(want.shape, [naux, pair_count(n)], "{file}");
    let (got, seconds) = tensor(basis, aux);
    let error = relative_error(&got, &want.data);
    println!("{file:36} nao {n:3} naux {naux:4}  {error:.2e}  {seconds:.3} s");
    assert!(error <= BAR, "{file}: {error:e} of the largest element");
    error
}

/// A shell of `(l, exponents, coefficients)` at `at`, primitive-normalized.
fn shell(l: i32, exponents: &[f64], coefficients: &[f64], at: [f64; 3]) -> fb_basis::Shell {
    let [x, y, z] = at;
    ShellStamp::zipped(l, exponents, coefficients)
        .primitive_normalized()
        .place(Double3 { x, y, z })
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn position(test: &TestMolecule, atom: usize) -> [f64; 3] {
    let r = test.molecule.atoms()[atom].position;
    [r.x, r.y, r.z]
}

/// The seeded all-s set of `reference/data/three_center/<name>_points.json`:
/// one primitive of coefficient 1 per centre.
fn points(name: &str) -> BasisSet {
    let table = molecules::read_json(&format!("three_center/{name}_points.json")).unwrap();
    let shells = table["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|point| {
            let r = numbers(&point["center"]);
            let exponent = point["exponent"].as_f64().unwrap();
            shell(0, &[exponent], &[1.0], [r[0], r[1], r[2]])
        })
        .collect();
    BasisSet::new(shells)
}

/// One of `high_l.json`'s sets (`orbital` or `aux`) on its molecule's
/// atoms, atom by atom, each element's shells in the file's order.
fn high_l(test: &TestMolecule, which: &str) -> BasisSet {
    let table = molecules::read_json("three_center/high_l.json").unwrap();
    let mut shells = Vec::new();
    for (atom, a) in test.molecule.atoms().iter().enumerate() {
        for entry in table[which][a.element.symbol()].as_array().unwrap() {
            let l = entry[0].as_i64().unwrap() as i32;
            shells.push(shell(
                l,
                &numbers(&entry[1]),
                &numbers(&entry[2]),
                position(test, atom),
            ));
        }
    }
    BasisSet::new(shells)
}

#[test]
fn the_tensor_matches_pyscf() {
    let mut worst = (0.0_f64, String::new());
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let file = format!("three_center/{}_eri3", test.name);
        let error = check(&file, &basis, &test.aux().unwrap());
        if error > worst.0 {
            worst = (error, file);
        }
    }
    println!("largest: {:.2e} ({})", worst.0, worst.1);
}

#[test]
fn an_all_s_set_off_the_atoms_matches_pyscf() {
    for test in molecules::all().unwrap() {
        let file = format!("three_center/{}_points_eri3", test.name);
        check(&file, &test.basis().unwrap(), &points(&test.name));
    }
}

#[test]
fn every_class_through_g_and_l8_matches_pyscf() {
    let table = molecules::read_json("three_center/high_l.json").unwrap();
    let test = molecules::load(table["molecule"].as_str().unwrap()).unwrap();
    let (basis, aux) = (high_l(&test, "orbital"), high_l(&test, "aux"));
    let top = |b: &BasisSet| b.shells().iter().map(|s| s.angular_momentum()).max();
    assert_eq!((top(&basis), top(&aux)), (Some(4), Some(8)));
    check("three_center/high_l_eri3", &basis, &aux);
}

#[test]
fn the_contractions_match_the_tensor_contracted() {
    let mut rng = ChaCha8Rng::seed_from_u64(5658);
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let (eri3, _) = tensor(&basis, &aux);
        // Not symmetric: the contraction takes D as it is.
        let d: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
        let q: Vec<f64> = (0..naux).map(|_| rng.random_range(-1.0..1.0)).collect();

        let mut v_want = vec![0.0; naux];
        let mut f_want = vec![0.0; n * n];
        for mu in 0..n {
            for nu in 0..n {
                let k = lower_index(mu.max(nu), mu.min(nu));
                let row = &eri3[k * naux..(k + 1) * naux];
                for (p, x) in row.iter().enumerate() {
                    v_want[p] += d[mu + n * nu] * x;
                    f_want[mu + n * nu] += x * q[p];
                }
            }
        }
        let start = Instant::now();
        let v = contract_density(&basis, &aux, &d);
        let v_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let f = contract_aux(&basis, &aux, &q);
        let f_seconds = start.elapsed().as_secs_f64();
        let (v_error, f_error) = (relative_error(&v, &v_want), relative_error(&f, &f_want));
        println!(
            "{:13} v {v_error:.2e} ({v_seconds:.3} s)  F {f_error:.2e} ({f_seconds:.3} s)",
            test.name
        );
        assert!(v_error <= CONTRACTION_BAR, "{}: v {v_error:e}", test.name);
        assert!(f_error <= CONTRACTION_BAR, "{}: F {f_error:e}", test.name);
    }
}

/// The tensor and the packed metric of water under `operator`.
fn under(test: &TestMolecule, operator: Operator) -> (Vec<f64>, Vec<f64>) {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let mut eri3 = vec![f64::NAN; pair_count(n) * naux];
    tensor_into_with(&basis, &aux, operator, &mut eri3);
    (eri3, metric_with(&aux, operator))
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

#[test]
fn the_attenuated_integrals_match_pyscf() {
    let test = molecules::load("water").unwrap();
    for (omega, name) in [(0.3, "w030"), (0.33, "w033")] {
        let (eri3, metric) = under(&test, Operator::LongRange { omega });
        let read = |what: &str| {
            molecules::read_reference(&format!("attenuated/water_{name}_{what}")).unwrap()
        };
        let want = read("eri3");
        assert_eq!(want.data.len(), eri3.len());
        let tensor_error = largest(eri3.iter().zip(&want.data).map(|(g, w)| g - w));
        let want = read("metric");
        let naux = want.shape[0];
        assert_eq!(pair_count(naux), metric.len());
        let metric_error = largest((0..naux).flat_map(|p| {
            let (metric, want) = (&metric, &want.data);
            (0..=p).map(move |q| metric[lower_index(p, q)] - want[p + naux * q])
        }));
        println!(
            "omega {omega}: tensor {tensor_error:.2e} (largest {:.2})  metric {metric_error:.2e} \
             (largest {:.2})",
            largest(eri3.iter().copied()),
            largest(metric.iter().copied())
        );
        assert!(tensor_error <= ATTENUATED_BAR, "{omega}: {tensor_error:e}");
        assert!(metric_error <= ATTENUATED_BAR, "{omega}: {metric_error:e}");
    }
}

#[test]
fn a_large_omega_is_the_coulomb_operator() {
    let test = molecules::load("water").unwrap();
    let (eri3, metric) = under(&test, Operator::LongRange { omega: 1e6 });
    let (eri3_coulomb, metric_coulomb) = under(&test, Operator::Coulomb);
    let tensor_error = relative_error(&eri3, &eri3_coulomb);
    let metric_error = relative_error(&metric, &metric_coulomb);
    println!("omega 1e6: tensor {tensor_error:.2e}  metric {metric_error:.2e}");
    assert!(tensor_error <= LIMIT_BAR, "{tensor_error:e}");
    assert!(metric_error <= LIMIT_BAR, "{metric_error:e}");
}
