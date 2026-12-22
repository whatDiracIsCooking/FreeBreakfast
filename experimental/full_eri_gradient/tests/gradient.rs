//! [`two_electron`] on the device against the reference's two-electron
//! term (`reference/README.md`, "What it writes"), by each layout: water
//! and benzene in cc-pVDZ and water in cc-pVTZ, at screen 0, from the
//! reference density, the basis placed at the reference's atoms. Every
//! element is within 1e-9 Eh/bohr of the reference, and so is
//! `|Σ_A g[A, k]|`: the kernel's 1e-10 relative path bar on integrals of
//! O(1) weight, summed with signs over at most 4e7 products, stays under
//! it, whichever layout sums them. Layout A runs each system at a second
//! budget too, its difference from the first printed, not gated.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::GpuResources;
use fb_full_eri_gradient::cuts::Layout;
use fb_full_eri_gradient::two_electron;
use fb_integrals_sys::check_library;

/// The bar on every element and on the sum over atoms, Eh/bohr.
const BAR: f64 = 1e-9;
/// The budgets layout A runs each system at: the first gated, the second
/// printed. Layout B runs the first alone.
const BUDGETS: [usize; 2] = [32 << 20, 8 << 20];

fn reference(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference/data")
        .join(name)
}

/// The reference's JSON, its basis placed at its atoms (bohr),
/// primitive-normalized as the pipeline does, and its density.
fn system(name: &str) -> (serde_json::Value, BasisSet, Vec<f64>) {
    let text = std::fs::read_to_string(reference(&format!("{name}.json"))).expect("the reference");
    let json: serde_json::Value = serde_json::from_str(&text).expect("the reference parses");
    let atoms = json["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let z = a["z"].as_u64().expect("z") as u8;
            let c = |k: usize| a["coord"][k].as_f64().expect("a coordinate");
            let mut atom = Atom {
                element: Element::from_z(z).expect("an element"),
                ..Atom::default()
            };
            (atom.position.x, atom.position.y, atom.position.z) = (c(0), c(1), c(2));
            atom
        })
        .collect();
    let basis = fb_io::basis::resolve_basis(json["basis"].as_str().expect("a basis"))
        .expect("a carried basis")
        .primitive_normalized()
        .place(&Molecule::new(atoms, 0, 1))
        .expect("the basis covers the molecule");
    let n_ao = basis.nao_sphe() as usize;
    assert_eq!(n_ao as u64, json["nao"].as_u64().unwrap(), "{name}: nao");
    let mut density = vec![0.0; n_ao * n_ao];
    fb_io::npy::read_npy_c_into(
        &reference(&format!("{name}_density.npy")),
        &[n_ao, n_ao],
        &mut density,
    )
    .expect("the density reads");
    (json, basis, density)
}

/// `name` in `layout` at each of `budgets`, the first held to [`BAR`].
fn check(name: &str, layout: Layout, budgets: &[usize]) {
    check_library().expect("the library is the bindings'");
    let (json, basis, density) = system(name);
    let want: Vec<[f64; 3]> = json["two_electron"]
        .as_array()
        .expect("two_electron")
        .iter()
        .map(|r| std::array::from_fn(|k| r[k].as_f64().unwrap()))
        .collect();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut first: Option<Vec<[f64; 3]>> = None;
    for &bytes in budgets {
        let start = Instant::now();
        let run = two_electron(&gpu, &budget, &basis, &density, layout, bytes, 0.0)
            .expect("the gradient");
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(run.gradient.len(), want.len(), "{name}: the atoms");
        let worst = run
            .gradient
            .iter()
            .flatten()
            .zip(want.iter().flatten())
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f64::max);
        let sum: [f64; 3] = std::array::from_fn(|k| run.gradient.iter().map(|g| g[k]).sum());
        let drift = sum.iter().fold(0.0f64, |m, s| m.max(s.abs()));
        let budgets = first.as_ref().map(|f| {
            f.iter()
                .flatten()
                .zip(run.gradient.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        });
        println!(
            "{name}, {layout:?}, at {} KiB: {} tiles, {} launches, {seconds:.2} s; largest difference \
             {worst:e}, |Σ_A g| {drift:e}{}",
            bytes >> 10,
            run.tiles,
            run.launches,
            budgets.map_or(String::new(), |d| format!(", {d:e} from the first budget"))
        );
        if first.is_none() {
            assert!(
                worst.is_finite() && worst <= BAR,
                "{name}: {worst:e} over {BAR:e}"
            );
            assert!(drift <= BAR, "{name}: |Σ_A g| {drift:e} over {BAR:e}");
            first = Some(run.gradient);
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_matches_the_reference() {
    check("h2o_ccpvdz", Layout::Triangle, &BUDGETS);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn benzene_in_cc_pvdz_matches_the_reference() {
    check("benzene_ccpvdz", Layout::Triangle, &BUDGETS);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvtz_matches_the_reference() {
    check("h2o_ccpvtz", Layout::Triangle, &BUDGETS);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_by_the_whole_square_matches_the_reference() {
    check("h2o_ccpvdz", Layout::Square, &BUDGETS[..1]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn benzene_in_cc_pvdz_by_the_whole_square_matches_the_reference() {
    check("benzene_ccpvdz", Layout::Square, &BUDGETS[..1]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvtz_by_the_whole_square_matches_the_reference() {
    check("h2o_ccpvtz", Layout::Square, &BUDGETS[..1]);
}
