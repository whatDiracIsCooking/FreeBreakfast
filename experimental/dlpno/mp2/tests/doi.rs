//! `doi` (#5527): the AO values against PySCF's `eval_gto`, the DOI
//! against numpy's on the same quadrature, the level-3 grid's overlap
//! against the host one, and the DOI's exact properties.
//!
//! The bars, by the issue:
//! - **AO values** at 1e-12 relative to each AO's largest magnitude on the
//!   points: both sides are the same Gaussians and harmonics, and what
//!   differs is rounding (a contraction's terms cancel near its nodes, so
//!   a per-value relative bar would measure the node, not the code).
//! - **The DOI** at 1e-12 relative per entry, on `reference/doi.py`'s
//!   points, weights and coefficients: the same sum, rounding apart.
//! - **`∫ φ_μ φ_ν` on butane's level-3 grid** against
//!   `fb_integrals_host::s_overlap` at 1e-4 absolute: the grid's
//!   quadrature error. `experimental/grid/README.md`'s electron-count
//!   table puts level 3's molecular error at 2e-7 to 3e-7 electrons on the
//!   SAD density, a sum the partition's errors partly cancel in; one
//!   product `φ_μ φ_ν` has no such cancellation. The worst element is the
//!   middle carbons' second p shell's diagonal, 9.37e-5, and it is the
//!   grid's: PySCF's own level-3 grid on the same 154552 points
//!   (`gen_grid.Grids`, `original_becke`) gives 9.3715e-5 there (`notes/doi.md`).
//!   The margin under the bar is thin; the error is printed beside it.
//! - **Exact properties** at seeded inputs, bitwise: `DOI ≥ 0`, symmetric
//!   when X = Y, unchanged by a sign flip of any column.

use fb_dlpno_mp2::doi::{ao_values, doi, grid};
use fb_dlpno_mp2::linalg::{matmul, unpack_lower};
use fb_dlpno_mp2::molecules::{self, read_reference};
use fb_integrals_host::s_overlap::overlap;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const AO_BAR: f64 = 1e-12;
const DOI_BAR: f64 = 1e-12;
const OVERLAP_BAR: f64 = 1e-4;

/// An `n × 3` column-major array as points.
fn points(data: &[f64]) -> Vec<[f64; 3]> {
    let n = data.len() / 3;
    (0..n)
        .map(|k| [data[k], data[k + n], data[k + 2 * n]])
        .collect()
}

#[test]
fn ao_values_match_eval_gto() {
    for name in ["h2o", "butane"] {
        let basis = molecules::load(name).unwrap().basis().unwrap();
        let nao = basis.nao_sphe() as usize;
        let at = read_reference(&format!("doi/{name}/points")).unwrap();
        let want = read_reference(&format!("doi/{name}/ao")).unwrap();
        let p = points(&at.data);
        let n = p.len();
        assert_eq!(want.shape, [n, nao]);
        let got = ao_values(&basis, &p);
        assert_eq!(got.len(), n * nao);
        let mut worst = (0.0_f64, 0, 0);
        for mu in 0..nao {
            let column = &want.data[mu * n..][..n];
            let largest = column.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            assert!(largest > 0.0, "{name}: AO {mu} vanishes at every point");
            for k in 0..n {
                let error = (got[k + mu * n] - column[k]).abs() / largest;
                if error > worst.0 {
                    worst = (error, k, mu);
                }
            }
        }
        println!(
            "{name} AO values ({n} points × {nao}): max |Δ| / max |φ_μ| {:.2e} at (point {}, AO {}), bar {AO_BAR:.0e}",
            worst.0, worst.1, worst.2
        );
        assert!(worst.0 <= AO_BAR, "{name}: relative {:e}", worst.0);
    }
}

#[test]
fn doi_matches_numpy_on_the_golden_quadrature() {
    let basis = molecules::load("butane").unwrap().basis().unwrap();
    let nao = basis.nao_sphe() as usize;
    let p = points(&read_reference("doi/butane/doi_points").unwrap().data);
    let w = read_reference("doi/butane/doi_weights").unwrap().data;
    let x = read_reference("doi/butane/x").unwrap();
    let y = read_reference("doi/butane/y").unwrap();
    let want = read_reference("doi/butane/doi").unwrap();
    let (nx, ny) = (x.shape[1], y.shape[1]);
    assert_eq!((x.shape[0], y.shape[0]), (nao, nao));
    assert_eq!(want.shape, [nx, ny]);
    let got = doi(&basis, &p, &w, &x.data, &y.data);
    let error = got
        .iter()
        .zip(&want.data)
        .map(|(g, v)| (g - v).abs() / v.abs())
        .fold(0.0_f64, f64::max);
    println!(
        "butane DOI ({nx} × {ny}, {} points): max relative {error:.2e}, bar {DOI_BAR:.0e}",
        p.len()
    );
    assert!(error <= DOI_BAR, "relative {error:e}");
}

#[test]
fn level_three_grid_reproduces_the_host_overlap() {
    let test = molecules::load("butane").unwrap();
    let basis = test.basis().unwrap();
    let nao = basis.nao_sphe() as usize;
    let g = grid(&test.molecule).unwrap();
    let mut s = vec![0.0; nao * nao];
    for (p, w) in g.points.chunks(8192).zip(g.weights.chunks(8192)) {
        let n = p.len();
        let phi = ao_values(&basis, p);
        let mut weighted = phi.clone();
        for mu in 0..nao {
            for k in 0..n {
                weighted[k + mu * n] *= w[k];
            }
        }
        let part = matmul(&phi, (n, nao), true, &weighted, (n, nao), false);
        s.iter_mut().zip(&part).for_each(|(a, b)| *a += b);
    }
    let host = unpack_lower(nao, &overlap(&basis));
    let (mut error, mut at) = (0.0_f64, 0);
    for (i, (a, b)) in s.iter().zip(&host).enumerate() {
        if (a - b).abs() > error {
            error = (a - b).abs();
            at = i;
        }
    }
    println!(
        "butane level 3 ({} points): max |∫φφ − S| {error:.2e} at (μ {}, ν {}), bar {OVERLAP_BAR:.0e}",
        g.points.len(),
        at % nao,
        at / nao
    );
    assert!(error <= OVERLAP_BAR, "max |Δ| {error:e}");
}

#[test]
fn doi_is_nonnegative_symmetric_and_sign_blind() {
    let basis = molecules::load("h2o").unwrap().basis().unwrap();
    let nao = basis.nao_sphe() as usize;
    let mut rng = XorShiftRng::seed_from_u64(5527);
    for case in 0..200 {
        let n = rng.random_range(1..300);
        let p: Vec<[f64; 3]> = (0..n)
            .map(|_| {
                let mut v = || rng.random_range(-4.0..4.0);
                [v(), v(), v()]
            })
            .collect();
        let w: Vec<f64> = (0..n).map(|_| rng.random_range(0.0..1.0)).collect();
        let (nx, ny) = (rng.random_range(1..6), rng.random_range(1..6));
        let x: Vec<f64> = (0..nao * nx).map(|_| rng.random_range(-1.0..1.0)).collect();
        let y: Vec<f64> = (0..nao * ny).map(|_| rng.random_range(-1.0..1.0)).collect();

        let d = doi(&basis, &p, &w, &x, &y);
        assert_eq!(d.len(), nx * ny);
        assert!(d.iter().all(|v| *v >= 0.0), "case {case}: a negative DOI");

        let dxx = doi(&basis, &p, &w, &x, &x);
        for l in 0..nx {
            for m in 0..nx {
                assert_eq!(
                    dxx[l + nx * m],
                    dxx[m + nx * l],
                    "case {case}: asymmetric at ({l}, {m})"
                );
            }
        }

        let (fx, fy) = (rng.random_range(0..nx), rng.random_range(0..ny));
        let mut xf = x.clone();
        xf[fx * nao..][..nao].iter_mut().for_each(|v| *v = -*v);
        let mut yf = y.clone();
        yf[fy * nao..][..nao].iter_mut().for_each(|v| *v = -*v);
        assert_eq!(
            doi(&basis, &p, &w, &xf, &yf),
            d,
            "case {case}: a sign flip moved a DOI"
        );
    }
}
