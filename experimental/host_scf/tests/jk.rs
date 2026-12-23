//! `fb_host_scf::jk` (#5659): the fitted J and K of every molecule of
//! `molecules.json` in cc-pVDZ fitted in cc-pVDZ-JKFIT, at
//! `reference/jk.py`'s seeded random symmetric densities (not positive),
//! against PySCF's `df.DF.get_jk`.
//!
//! The bar is 1e-8 of each matrix's largest element: the metric's
//! conditioning times the working precision, `κ(P|Q) ε`, which at
//! cc-pVDZ-JKFIT's `κ ≈ 1e8` is 1e-8 (#5659); each molecule's κ is printed.
//! Exact symmetry of both matrices is held too: it is the module's
//! promise, which the goldens imply only to their bar.

use std::time::Instant;

use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::linalg::{eigh, unpack_lower};
use fb_host_scf::molecules;
use fb_integrals_host::df_metric::metric;

const BAR: f64 = 1e-8;

/// The densities per molecule `jk.py` writes.
const DENSITIES: usize = 2;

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

fn is_symmetric(a: &[f64], n: usize) -> bool {
    (0..n).all(|j| (0..n).all(|i| a[i + n * j] == a[j + n * i]))
}

#[test]
fn j_and_k_match_pyscf() {
    let mut worst = (0.0_f64, String::new());
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let (values, _) = eigh(&unpack_lower(naux, &metric(&aux)), naux).unwrap();
        let kappa = values[naux - 1] / values[0];

        let start = Instant::now();
        let fit = Fit::new(&basis, &aux).unwrap();
        let fit_seconds = start.elapsed().as_secs_f64();
        assert_eq!((fit.nao(), fit.naux()), (n, naux));
        println!(
            "{:13} nao {n:3} naux {naux:4}  κ(P|Q) {kappa:.2e}  fit {fit_seconds:.3} s",
            test.name
        );

        for i in 0..DENSITIES {
            let read = |what: &str| {
                let file = format!("jk/{}_{what}{i}", test.name);
                let array = molecules::read_reference(&file).unwrap();
                assert_eq!(array.shape, [n, n], "{file}");
                array.data
            };
            let (d, j_want, k_want) = (read("d"), read("j"), read("k"));
            let start = Instant::now();
            let (j, k) = jk(&fit, &d);
            let seconds = start.elapsed().as_secs_f64();
            assert!(is_symmetric(&j, n) && is_symmetric(&k, n), "{}", test.name);
            for (label, got, want) in [("j", &j, &j_want), ("k", &k, &k_want)] {
                let error = relative_error(got, want);
                let file = format!("jk/{}_{label}{i}", test.name);
                println!("  {file:22} {error:.2e}  ({seconds:.3} s for both)");
                assert!(error <= BAR, "{file}: {error:e} of the largest element");
                if error > worst.0 {
                    worst = (error, file);
                }
            }
        }
    }
    println!("largest: {:.2e} ({})", worst.0, worst.1);
}

/// Only the lower triangle is read: a density whose upper triangle is
/// garbage gives the symmetric density's J and K exactly.
#[test]
fn only_the_lower_triangle_is_read() {
    let test = molecules::load("water").unwrap();
    let fit = Fit::new(&test.basis().unwrap(), &test.aux().unwrap()).unwrap();
    let n = fit.nao();
    let d = molecules::read_reference("jk/water_d0").unwrap().data;
    let mut lower = d.clone();
    for j in 0..n {
        for i in 0..j {
            lower[i + n * j] = f64::NAN;
        }
    }
    assert_eq!(jk(&fit, &d), jk(&fit, &lower));
}
