//! The one-centre scalar small-component two-electron integrals (#5645)
//! against the traces of libcint's `int2e_ipvip1`, `int2e_ipvip1ipvip2` and
//! `int2e_ip1ip2` (`reference/scalar2e.py` writes them):
//!
//! - every element of the three arrays of O and S in uncontracted cc-pVDZ,
//!   within 1e-10 of each array's largest, and the symmetries each class
//!   keeps to 1e-12;
//! - each class's J, J^bra and K at a seeded random D, by [`contract`] (no
//!   `n⁴` array held), for O, S, Br (uncontracted cc-pVDZ) and I
//!   (uncontracted x2c-SVPall), within 1e-10 of each matrix's largest.
//!
//! The reference carries each class's canonical elements past 1e-14 of its
//! largest; every other element is rebuilt here by the class's symmetries,
//! or is zero to that 1e-14, so every element is compared. The bar is the
//! one-centre radial recurrences' rounding, `so2e`'s (#5451).

use std::time::Instant;

use fb_basis::BasisSet;
use fb_relativistic::molecules::{self, BasisName, Contraction};
use fb_relativistic::scalar2e::{Class, contract, one_center};

const BAR: f64 = 1e-10;
const SYMMETRY_BAR: f64 = 1e-12;

fn basis(name: &str, set: BasisName) -> (BasisSet, String) {
    let test = molecules::load(name).unwrap();
    let basis = test.basis_in(set, Contraction::Uncontracted).unwrap();
    (basis, test.case(set, Contraction::Uncontracted))
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The images of `[μ, ν, λ, σ]` under `class`'s symmetries.
fn images(class: Class, [m, v, l, s]: [usize; 4]) -> Vec<[usize; 4]> {
    match class {
        Class::SlSl => vec![[m, v, l, s], [l, s, m, v]],
        Class::SsLl => vec![[m, v, l, s], [v, m, l, s], [m, v, s, l], [v, m, s, l]],
        Class::SsSs => {
            let mut out = images(Class::SsLl, [m, v, l, s]);
            out.extend(images(Class::SsLl, [l, s, m, v]));
            out
        }
    }
}

#[test]
fn arrays_match_pyscf() {
    for name in ["o", "s"] {
        let (basis, case) = basis(name, BasisName::CcPvdz);
        let start = Instant::now();
        let g = one_center(basis.shells());
        let seconds = start.elapsed().as_secs_f64();
        let n = g.n;
        assert_eq!(n, basis.nao_sphe() as usize);
        let flat = |[m, v, l, s]: [usize; 4]| m + (n * (v + (n * (l + (n * s)))));
        for class in Class::ALL {
            let stem = format!("scalar2e/{case}_{}", class.label());
            let index = molecules::read_reference(&format!("{stem}_index")).unwrap();
            let value = molecules::read_reference(&format!("{stem}_value")).unwrap();
            assert_eq!(index.data.len(), value.data.len(), "{stem}");
            let mut want = vec![0.0; n.pow(4)];
            let mut listed = vec![false; n.pow(4)];
            for (&at, &v) in index.data.iter().zip(&value.data) {
                let mut at = at as usize;
                let mut idx = [0; 4];
                for x in &mut idx {
                    *x = at % n;
                    at /= n;
                }
                for image in images(class, idx) {
                    want[flat(image)] = v;
                    listed[flat(image)] = true;
                }
            }
            let got = &g.g[class as usize];
            let scale = largest(&want);
            // The listed elements' worst, and the dropped ones' (each below
            // 1e-14 of the largest in PySCF's array).
            let (mut worst, mut dropped) = (0.0_f64, 0.0_f64);
            for ((a, b), &l) in got.iter().zip(&want).zip(&listed) {
                let e = (a - b).abs();
                if l {
                    worst = worst.max(e);
                } else {
                    dropped = dropped.max(e);
                }
            }
            let mut symmetry = 0.0_f64;
            for s in 0..n {
                for l in 0..n {
                    for v in 0..n {
                        for m in 0..n {
                            let x = got[flat([m, v, l, s])];
                            for image in images(class, [m, v, l, s]) {
                                symmetry = symmetry.max((x - got[flat(image)]).abs());
                            }
                        }
                    }
                }
            }
            let (error, dropped, symmetry) = (worst / scale, dropped / scale, symmetry / scale);
            println!(
                "{stem:28} n {n:2}  {error:.2e}  dropped {dropped:.2e}  symmetry {symmetry:.1e}  \
                 (max {scale:.3e}, the three arrays {seconds:.2} s)"
            );
            assert!(error <= BAR, "{stem}: {error:e} of the largest element");
            assert!(
                dropped <= BAR,
                "{stem}: a dropped element {dropped:e} of the largest"
            );
            assert!(
                symmetry <= SYMMETRY_BAR,
                "{stem}: symmetry broken by {symmetry:e}"
            );
        }
    }
}

#[test]
fn contractions_match_pyscf() {
    for (name, set) in [
        ("o", BasisName::CcPvdz),
        ("s", BasisName::CcPvdz),
        ("br", BasisName::CcPvdz),
        ("i", BasisName::X2cSvpAll),
    ] {
        let (basis, case) = basis(name, set);
        let n = basis.nao_sphe() as usize;
        let d = molecules::read_reference(&format!("scalar2e/{case}_density")).unwrap();
        assert_eq!(d.shape, [n, n]);
        let start = Instant::now();
        let got = contract(basis.shells(), &d.data);
        let seconds = start.elapsed().as_secs_f64();
        for class in Class::ALL {
            let c = &got[class as usize];
            for (label, value) in [("j", &c.j), ("j_bra", &c.j_bra), ("k", &c.k)] {
                let file = format!("scalar2e/{case}_{}_{label}", class.label());
                let want = molecules::read_reference(&file).unwrap();
                assert_eq!(want.shape, [n, n], "{file}");
                let worst = value
                    .iter()
                    .zip(&want.data)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                let error = worst / largest(&want.data);
                println!("{file:40} n {n:3}  {error:.2e}  (contract {seconds:.2} s)");
                assert!(error <= BAR, "{file}: {error:e} of the largest element");
            }
        }
    }
}
