//! `fb_grid::dispersion` against the `dftd3` package's D3(BJ) without its
//! three-body term (`tests/data/README.md`, "`d3`"), on water, formaldehyde,
//! H2S and a seeded 12-atom H/C/N/O/S cluster, B3LYP's and PBE's parameters:
//!
//! - every coordination number and every pair's C6 to 1e-10 relative;
//! - every energy to 1e-12 hartree;
//! - far from every reference, where the weights' exponentials underflow, the
//!   C6 is the nearest reference's.

use fb_grid::dispersion::{Parameters, coordination_numbers, d3bj, pair_c6};

#[path = "common/d3.rs"]
mod golden;

const PIECE_BAR: f64 = 1e-10;
const ENERGY_BAR: f64 = 1e-12;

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
