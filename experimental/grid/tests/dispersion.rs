//! `fb_grid::dispersion` against the `dftd3` package's D3(BJ) without its
//! three-body term (`tests/data/README.md`, "`d3`"), on water, formaldehyde,
//! H2S and a seeded 12-atom H/C/N/O/S cluster, B3LYP's and PBE's parameters:
//!
//! - every coordination number and every pair's C6 to 1e-10 relative;
//! - every energy to 1e-12 hartree;
//! - every gradient to 1e-10 hartree/bohr, and against a five-point difference
//!   of `d3bj` on the cluster; its sum over the atoms, zero to 1e-13;
//! - B3LYP-D3(BJ)'s SCF on water, energy and gradient, against PySCF's B3LYP
//!   plus the package's D3, and no Hessian nor cubic of it;
//! - far from every reference, where the weights' exponentials underflow, the
//!   C6 is the nearest reference's.

use fb_grid::dispersion::{Parameters, coordination_numbers, d3bj, d3bj_gradient, pair_c6};
use fb_grid::ks_scf::{HessianOptions, Options, cubic, gradient, hessian, rks};
use fb_grid::xc::Functional;
use fb_host_scf::{cphf, molecules, rhf};

#[path = "common/d3.rs"]
mod golden;
#[path = "common/ks_scf.rs"]
mod ks_scf;

const PIECE_BAR: f64 = 1e-10;
const ENERGY_BAR: f64 = 1e-12;
const GRADIENT_BAR: f64 = 1e-10;
const TRANSLATION_BAR: f64 = 1e-13;
/// A self-consistent energy's and gradient's, `tests/ks_scf.rs`' and
/// `tests/ks_scf_gradient.rs`'.
const SCF_ENERGY_BAR: f64 = 1e-8;
const SCF_GRADIENT_BAR: f64 = 1e-7;
/// The five-point rule's step, bohr.
const STEP: f64 = 1e-3;

fn parameters(method: &str) -> Parameters {
    match method {
        "b3lyp" => Parameters::b3lyp(),
        "pbe" => Parameters::pbe(),
        other => panic!("no parameters for {other}"),
    }
}

/// The largest `|got / want − 1|`.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let one = |(g, w): (&f64, &f64)| (g / w - 1.0).abs();
    got.iter().zip(want).map(one).fold(0.0, f64::max)
}

#[test]
fn the_pieces_and_the_energy_are_the_packages() {
    for case in golden::cases() {
        let cn = coordination_numbers(&case.charges, &case.nuclei);
        let c6 = pair_c6(&case.charges, &cn);
        let cn_error = relative(&cn, &case.coordination_numbers);
        let c6_error = relative(&c6, &case.c6);
        println!("{:12} CN {cn_error:.1e}  C6 {c6_error:.1e}", case.name);
        assert!(cn_error <= PIECE_BAR, "{}: {cn_error:e}", case.name);
        assert!(c6_error <= PIECE_BAR, "{}: {c6_error:e}", case.name);
        for row in &case.dispersion {
            let energy = d3bj(&case.charges, &case.nuclei, &parameters(&row.method));
            let error = (energy - row.energy).abs();
            println!("    {:5} E {energy:+.12}  {error:.1e}", row.method);
            assert!(
                error <= ENERGY_BAR,
                "{} {}: {error:e}",
                case.name,
                row.method
            );
        }
    }
}

#[test]
fn far_from_every_reference_the_nearest_one_is_all() {
    // H's references are a free atom and the one in H2: past the second by
    // 20, where exp(−4 · 20²) is zero.
    let near = pair_c6(&[1], &[6.0]);
    let far = pair_c6(&[1], &[21.0]);
    assert!(far[0].is_finite() && far[0] > 0.0);
    assert!((far[0] / near[0] - 1.0).abs() < 1e-14);
}

/// The largest `|got − want|`.
fn off(got: &[f64], want: &[[f64; 3]]) -> f64 {
    let want = want.as_flattened();
    assert_eq!(got.len(), want.len());
    let one = |(g, w): (&f64, &f64)| (g - w).abs();
    got.iter().zip(want).map(one).fold(0.0, f64::max)
}

#[test]
fn the_gradient_is_the_packages() {
    for case in golden::cases() {
        for row in &case.dispersion {
            let g = d3bj_gradient(&case.charges, &case.nuclei, &parameters(&row.method));
            let error = off(&g, &row.gradient);
            let sum = |k: usize| g.iter().skip(k).step_by(3).sum::<f64>().abs();
            let sum = (0..3).map(sum).fold(0.0, f64::max);
            let what = format!("{} {}", case.name, row.method);
            println!("{what:18} gradient {error:.1e}  sum {sum:.1e}");
            assert!(error <= GRADIENT_BAR, "{what}: {error:e}");
            assert!(sum <= TRANSLATION_BAR, "{what}: {sum:e}");
        }
    }
}

/// Every coordinate of the cluster. The five-point rule at `h` is off by
/// `h⁴E⁽⁵⁾/30` and the one at `2h` by 16 times that, so the two's distance is
/// 15 times the first's truncation, and bounds it; the energies' rounding is
/// under an ulp a pair of the largest, `66 ε |E|`, and the rule carries 1.5
/// times a value's over `h`.
#[test]
fn the_gradient_is_the_energys_difference() {
    let cases = golden::cases();
    let cluster = cases.iter().find(|c| c.name == "cluster").expect("it");
    let pairs = cluster.charges.len() * (cluster.charges.len() - 1) / 2;
    for method in golden::METHODS {
        let p = parameters(method);
        let gradient = d3bj_gradient(&cluster.charges, &cluster.nuclei, &p);
        let energy = d3bj(&cluster.charges, &cluster.nuclei, &p);
        let rounding = 1.5 * pairs as f64 * f64::EPSILON * energy.abs() / STEP;
        let (mut worst, mut largest_bar) = (0.0_f64, 0.0_f64);
        for (i, g) in gradient.iter().enumerate() {
            let at = |by: f64| {
                let mut nuclei = cluster.nuclei.clone();
                nuclei[i / 3][i % 3] += by;
                d3bj(&cluster.charges, &nuclei, &p)
            };
            let half = |h: f64| (at(h) - at(-h)) / (2.0 * h);
            let five = |h: f64| (4.0 * half(h) - half(2.0 * h)) / 3.0;
            let difference = five(STEP);
            let bar = (difference - five(2.0 * STEP)).abs() + rounding;
            let error = (g - difference).abs();
            assert!(error <= bar, "{method} {i}: {error:e} over {bar:e}");
            worst = worst.max(error);
            largest_bar = largest_bar.max(bar);
        }
        println!("{method:5} difference {worst:.1e}, bars up to {largest_bar:.1e}");
        // The bars mean something: a thousandth of what they hold.
        let largest = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        assert!(largest_bar < 1e-3 * largest, "{largest_bar:e} {largest:e}");
    }
}

#[test]
fn b3lyp_d3_on_water_is_b3lyp_plus_d3() {
    let cases = golden::cases();
    let d3 = cases.iter().find(|c| c.name == "water").expect("it");
    let d3 = d3.dispersion.iter().find(|d| d.method == "b3lyp");
    let d3 = d3.expect("B3LYP's row");
    let scf = ks_scf::scf("water", "b3lyp", 1);
    let bare = ks_scf::gradient("water", "b3lyp");

    let test = molecules::load("water").unwrap();
    let options = Options {
        scf: rhf::Options::default(),
        dispersion: Some(Parameters::b3lyp()),
    };
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let run = rks(&test.molecule, &basis, &aux, 1, Functional::B3lyp, options).unwrap();
    let energy = (run.scf.energy - (scf.energy + d3.energy)).abs();
    let got = gradient(&run).unwrap();
    let want: Vec<[f64; 3]> = (bare.total.iter().zip(&d3.gradient))
        .map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
        .collect();
    let error = off(&got.total, &want);
    println!("energy {energy:.1e}, gradient {error:.1e}");
    assert!(energy <= SCF_ENERGY_BAR, "{energy:e}");
    assert!(error <= SCF_GRADIENT_BAR, "{error:e}");
    assert!(off(&got.dispersion, &d3.gradient) <= GRADIENT_BAR);
    // Its own bar is far over the term's size here unless this holds.
    assert!(d3.energy.abs() > 1e4 * SCF_ENERGY_BAR);
    assert!(hessian(&run, &HessianOptions::default()).is_err());
    let unit = [1.0; 9];
    assert!(cubic(&run, &unit, &unit, &cphf::Options::default()).is_err());
}
