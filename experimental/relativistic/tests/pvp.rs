//! `fb_relativistic::pvp` (#5448): the nine `G_ab = <∂_a μ| V |∂_b ν>`
//! of every molecule of the issue, in cc-pVDZ contracted and uncontracted,
//! folded into `p·Vp` and `pV×p` and held against PySCF's `int1e_pnucp`
//! and `int1e_pnucxp` (`reference/pvp.py`), and the symmetry the folds
//! rest on, `G_ab(μ, ν) = G_ba(ν, μ)`.
//!
//! The bars are of each matrix's largest element: 1e-10 against PySCF,
//! the Hermite recursions' rounding at the uncontracted sets' tightest
//! exponents, as `tests/harness.rs`'s V; 1e-13 for the symmetry, the
//! same recursions run from either end of a pair.

use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::pvp::{components, index, pvp, pvxp};

const MOLECULES: [&str; 4] = ["water", "h2s", "hbr", "formaldehyde"];
const BAR: f64 = 1e-10;
const SYMMETRY_BAR: f64 = 1e-13;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// The column-major `n × n` transpose of `m`.
fn transpose(m: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|k| m[(k % n) * n + k / n]).collect()
}

#[test]
fn folds_match_pyscf_and_the_components_are_symmetric() {
    let mut worst = (0.0_f64, String::new());
    let mut worst_symmetry = (0.0_f64, String::new());
    for name in MOLECULES {
        let test = molecules::load(name).unwrap();
        let charges = point_charges(&test.molecule);
        for contraction in Contraction::ALL {
            let basis = test.basis(contraction).unwrap();
            let n = basis.nao_sphe() as usize;
            let g = components(&basis, &charges);
            let stem = format!("pvp/{name}_{}", contraction.label());

            let [x, y, z] = pvxp(&g);
            for (label, got) in [
                ("pvp", pvp(&g)),
                ("pvxp_x", x),
                ("pvxp_y", y),
                ("pvxp_z", z),
            ] {
                let file = format!("{stem}_{label}");
                let want = molecules::read_reference(&file).unwrap();
                assert_eq!(want.shape, [n, n], "{file}");
                let error = relative_error(&got, &want.data);
                println!("{file:36} n {n:3}  {error:.2e}");
                assert!(error <= BAR, "{file}: {error:e} of the largest element");
                if error > worst.0 {
                    worst = (error, file);
                }
            }

            for a in 0..3 {
                for b in 0..3 {
                    let error = relative_error(&transpose(&g[index(b, a)], n), &g[index(a, b)]);
                    let label = format!("{stem} G_{a}{b}");
                    assert!(error <= SYMMETRY_BAR, "{label}: {error:e}");
                    if error > worst_symmetry.0 {
                        worst_symmetry = (error, label);
                    }
                }
            }
        }
    }
    println!("largest against PySCF: {:.2e} ({})", worst.0, worst.1);
    println!(
        "largest G_ab(μν) - G_ba(νμ): {:.2e} ({})",
        worst_symmetry.0, worst_symmetry.1
    );
}

/// The one-nucleus variant: each nucleus's term alone, the charges a slice
/// of one, and the terms sum to the whole.
#[test]
fn nuclei_terms_sum_to_the_whole() {
    let test = molecules::load("hbr").unwrap();
    let charges = point_charges(&test.molecule);
    let basis = test.basis(Contraction::Contracted).unwrap();
    let whole = components(&basis, &charges);
    let terms: Vec<[Vec<f64>; 9]> = charges
        .iter()
        .map(|c| components(&basis, std::slice::from_ref(c)))
        .collect();
    for (c, matrix) in whole.iter().enumerate() {
        let sum: Vec<f64> = (0..matrix.len())
            .map(|k| terms.iter().map(|t| t[c][k]).sum())
            .collect();
        let error = relative_error(&sum, matrix);
        assert!(error <= 1e-14, "G component {c}: {error:e}");
    }
}
