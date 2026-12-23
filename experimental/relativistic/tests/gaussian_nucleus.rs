//! `fb_relativistic::gaussian_nucleus` (#5636): V, `p·Vp` and each
//! `pV×p` of HBr and HI in x2c-SVPall, contracted and uncontracted, with
//! every nucleus a Visscher–Dyall Gaussian charge, against PySCF's
//! `int1e_nuc`, `int1e_pnucp` and `int1e_pnucxp` under `nucmod = 'G'`
//! (`reference/gaussian_nucleus.py`); the exponents against PySCF's
//! `dyall_nuc_mod`; and the point limit, each ζ × 1e12, against the point
//! charges' V and `pvp::components`.
//!
//! The bars are of each matrix's largest element: 1e-10 against PySCF,
//! `tests/pvp.rs`'s, the rounding of the same recurrences; 1e-12 at the
//! point limit, where `q = p ζ / (p + ζ)` is `p` to `p / ζ`, under 1e-13
//! at the tightest pair (`p` 4e6, ζ 1.8e20), and the rest is the two
//! routes' rounding.

use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_relativistic::gaussian_nucleus::{
    GaussianCharge, components, mass_number, nuclei, potential, zeta,
};
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, BasisName, Contraction};
use fb_relativistic::pvp::{self, pvxp};

const MOLECULES: [&str; 2] = ["hbr", "hi"];
const SET: BasisName = BasisName::X2cSvpAll;
const BAR: f64 = 1e-10;
const POINT_BAR: f64 = 1e-12;
/// The exponents against PySCF's, relative: the same formula in the same
/// order, a few ulps.
const ZETA_BAR: f64 = 1e-14;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

#[test]
fn exponents_match_pyscf() {
    let table = molecules::read_json("gaussian_nucleus/zeta.json").unwrap();
    for (symbol, z) in [("H", 1), ("Br", 35), ("I", 53)] {
        let entry = &table[symbol];
        let mass = mass_number(z).unwrap();
        assert_eq!(
            Some(u64::from(mass)),
            entry["mass_number"].as_u64(),
            "{symbol}"
        );
        let want = entry["zeta"].as_f64().unwrap();
        let error = (zeta(mass) - want).abs() / want;
        println!("{symbol:2} A {mass:3}  ζ {want:.6e}  {error:.1e}");
        assert!(error <= ZETA_BAR, "{symbol}: ζ {error:e}");
    }
}

#[test]
fn matches_pyscf() {
    let mut worst = (0.0_f64, String::new());
    for name in MOLECULES {
        let test = molecules::load(name).unwrap();
        let charges = nuclei(&test.molecule).unwrap();
        for contraction in Contraction::ALL {
            let basis = test.basis_in(SET, contraction).unwrap();
            let n = basis.nao_sphe() as usize;
            let g = components(&basis, &charges);
            let [x, y, z] = pvxp(&g);
            let stem = format!("gaussian_nucleus/{}", test.case(SET, contraction));
            for (label, got) in [
                ("v", potential(&basis, &charges)),
                ("pvp", pvp::pvp(&g)),
                ("pvxp_x", x),
                ("pvxp_y", y),
                ("pvxp_z", z),
            ] {
                let file = format!("{stem}_{label}");
                let want = molecules::read_reference(&file).unwrap();
                assert_eq!(want.shape, [n, n], "{file}");
                let error = relative_error(&got, &want.data);
                println!("{file:58} n {n:3}  {error:.2e}");
                assert!(error <= BAR, "{file}: {error:e} of the largest element");
                if error > worst.0 {
                    worst = (error, file);
                }
            }
        }
    }
    println!("largest against PySCF: {:.2e} ({})", worst.0, worst.1);
}

#[test]
fn point_limit_is_the_point_charge() {
    let mut worst = (0.0_f64, String::new());
    for name in MOLECULES {
        let test = molecules::load(name).unwrap();
        let points = point_charges(&test.molecule);
        let charges: Vec<GaussianCharge> = nuclei(&test.molecule)
            .unwrap()
            .into_iter()
            .map(|g| GaussianCharge {
                zeta: g.zeta * 1e12,
                ..g
            })
            .collect();
        for contraction in Contraction::ALL {
            let basis = test.basis_in(SET, contraction).unwrap();
            let n = basis.nao_sphe() as usize;
            let case = test.case(SET, contraction);
            let v = unpack_lower(n, &potential_en(&basis, &points));
            let mut pairs = vec![("V".to_owned(), potential(&basis, &charges), v)];
            let gauss = components(&basis, &charges);
            let point = pvp::components(&basis, &points);
            for (c, (got, want)) in gauss.into_iter().zip(point).enumerate() {
                pairs.push((format!("G_{}{}", c / 3, c % 3), got, want));
            }
            for (label, got, want) in pairs {
                let error = relative_error(&got, &want);
                let label = format!("{case} {label}");
                assert!(error <= POINT_BAR, "{label}: {error:e}");
                if error > worst.0 {
                    worst = (error, label);
                }
            }
        }
    }
    println!("largest at ζ × 1e12: {:.2e} ({})", worst.0, worst.1);
}
