//! `fb_relativistic::amf_x2c::correction` (#5654), the molecule's
//! two-electron picture-change correction, against
//! `reference/amf_x2c_molecule.py` (`notes/amf_x2c.md`):
//!
//! - **The assembly**: the molecular `Δ` of water, H2S, HBr (contracted
//!   cc-pVDZ, the baked SAD stamps, through `correction`) and HBr, HI
//!   (contracted x2c-SVPall, the committed atomic densities, through
//!   `correction_at`) equals the atoms' blocks placed on the diagonal
//!   (#5651's committed blocks for O, S, Br in cc-pVDZ and I, the
//!   generator's for H and Br in x2c-SVPall), within 1e-12 of the
//!   atoms' largest `|J[D] − ½K[D]|`.
//! - **First order**: `⟨D, Δ⟩` at the committed X2C RHF density is within
//!   5 % of the committed RHF shift `E[h + Δ] − E[h]`.

use std::time::Instant;

use fb_relativistic::amf_x2c::{correction, correction_at};
use fb_relativistic::molecules::{self, BasisName, Contraction};

const ASSEMBLY_BAR: f64 = 1e-12;
const FIRST_ORDER_BAR: f64 = 0.05;

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn read(case: &str, what: &str, n: usize) -> Vec<f64> {
    let array = molecules::read_reference(&format!("amf_x2c_molecule/{case}_{what}")).unwrap();
    assert_eq!(array.shape, [n, n], "{case}_{what}");
    array.data
}

fn check(name: &str, set: BasisName) {
    let test = molecules::load(name).unwrap();
    let basis = test.basis_in(set, Contraction::Contracted).unwrap();
    let case = test.case(set, Contraction::Contracted);
    let n = basis.nao_sphe() as usize;
    let c = molecules::light_speed().unwrap();
    let start = Instant::now();
    let got = match set {
        BasisName::CcPvdz => correction(&basis, &test.molecule, c).unwrap(),
        BasisName::X2cSvpAll | BasisName::X2cSvpAll2c => {
            let guess = read(&case, "guess_density", n);
            correction_at(&basis, &test.molecule, &guess, c).unwrap()
        }
    };
    let seconds = start.elapsed().as_secs_f64();
    let want = read(&case, "delta", n);
    let summary = molecules::read_json("amf_x2c_molecule/summary.json").unwrap();
    let entry = &summary[&case];
    let scale = entry["largest_two_component"].as_f64().unwrap();
    let error = largest(got.iter().zip(&want).map(|(a, b)| a - b)) / scale;
    let density = read(&case, "x2c_density", n);
    let first: f64 = density.iter().zip(&got).map(|(d, x)| d * x).sum();
    let shift = entry["shift"].as_f64().unwrap();
    let ratio = first / shift;
    println!(
        "{case}: n {n:3}, |Δ| {:.3e}, |J − K/2| {scale:.3e}; vs assembly {error:.2e}; \
         ⟨D, Δ⟩ {first:.6e}, shift {shift:.6e}, ratio {ratio:.5} ({seconds:.2} s)",
        largest(want.iter().copied()),
    );
    assert!(error <= ASSEMBLY_BAR, "{case}: {error:e}");
    assert!(
        (ratio - 1.0).abs() <= FIRST_ORDER_BAR,
        "{case}: ratio {ratio}"
    );
}

#[test]
fn water_matches_assembly() {
    check("water", BasisName::CcPvdz);
}

#[test]
fn h2s_matches_assembly() {
    check("h2s", BasisName::CcPvdz);
}

#[test]
fn hbr_matches_assembly() {
    check("hbr", BasisName::CcPvdz);
}

#[test]
fn hbr_x2c_svpall_matches_assembly() {
    check("hbr", BasisName::X2cSvpAll);
}

#[test]
fn hi_x2c_svpall_matches_assembly() {
    check("hi", BasisName::X2cSvpAll);
}
