//! A one-root SC- and PC-NEVPT2 gradient with no core orbital on a card
//! (tier 4; `docs/nevpt2_gradient.md`, "What it holds"): `[gradient]`
//! beside `[nevpt2]` on skew H₂, CAS(2,2) in 6-31G over cc-pVDZ-JKFIT,
//! whose two electrons are all active, so B_cv and B_vc are empty and the
//! streamed walk's stage is one row of B_vc's a slot
//! (`fb_mcscf::nevpt2::integrals::streamed_scratch`).
//!
//! **The bar, by analysis, one run** (`docs/testing.md`, "Acceptance
//! criteria: one run, a bar from analysis"): each contraction's gradient
//! along two seeded unit directions v of both atoms at once against the
//! committed central difference of the step's NEVPT2 energy,
//! `(E(+h v) − E(−h v)) / 2h` at h = 1e-3 bohr, **within 5e-6
//! hartree/bohr**. The difference's truncation is `h²/6` times the
//! energy's third derivative along v: H₂'s stretch is a Morse curve at
//! D ≈ 0.17 Eh and a ≈ 1.0 bohr⁻¹, `6 D a³` ≈ 1 hartree/bohr³, which a
//! unit v of two atoms reaches at most `2^{3/2}` times, and the bar allows
//! ten times that, 30, for the bends the curve does not see:
//! `1e-6 / 6 · 30 = 5e-6`. Each energy is the CASSCF's at ‖g‖ ≤ 1e-10,
//! first order in it, and at `conv_tol` 1e-12, a few 1e-11 over `2h`,
//! about 1e-8, far under it; the gradient's own Z-vector at 1e-10 less.
//! The difference is not taken here: `writes_the_difference_references`
//! takes it once and commits it to
//! `tests/data/nevpt2_empty_core_gradient_device_fd.json`, the energy at
//! the undisplaced geometry beside it (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"). The
//! check holds the gradient run's own energy to that copy first, the
//! guard, within 1e-9 hartree, two converged chains' bar
//! (`common::ENERGY_BAR`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;
use crate::common::fd;

use std::collections::BTreeMap;
use std::marker::PhantomData;

use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, Config, Gradient, Nevpt2Step, run};
use serde_json::{Value, json};

/// The central difference's step, bohr.
const STEP: f64 = 1e-3;
/// The gradient against the difference, hartree/bohr.
const DIFFERENCE_BAR: f64 = 5e-6;
/// The seeds of the two directions.
const DIRECTIONS: [u64; 2] = [0x6068_0001, 0x6068_0002];
/// This file's reference.
const TEST: &str = "nevpt2_empty_core_gradient_device";
/// What the reference was taken at: no Γ, the whole calculation.
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: DIRECTIONS,
};
/// The contractions, each a case of the reference.
const CONTRACTIONS: [&str; 2] = ["sc", "pc"];

/// Skew H₂, the issue's geometry (H 0 0 0, H 0.05 0.1 0.74 Å), in bohr.
fn case() -> Value {
    let angstrom = [[0.0, 0.0, 0.0], [0.05, 0.1, 0.74]];
    let atoms: Vec<Value> = (angstrom.iter())
        .map(|r| json!({"symbol": "H", "coord": r.map(|x| x / common::ANGSTROM_PER_BOHR)}))
        .collect();
    json!({
        "name": "h2_skew",
        "atoms": atoms,
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    })
}

/// `case` with its atoms moved by `by` along `v`, bohr, named `name`.
fn displaced(case: &Value, by: f64, v: &[f64], name: &str) -> Value {
    let mut moved = case.clone();
    for (x, step) in v.iter().enumerate() {
        let coord = &mut moved["atoms"][x / 3]["coord"][x % 3];
        *coord = (coord.as_f64().unwrap() + by * step).into();
    }
    moved["name"] = name.into();
    moved
}

/// `case`'s chain to `[nevpt2]` at `contraction`, its CASSCF at the run
/// directories' tight convergence, with `[gradient]` when `gradient`.
// FULL CHAIN: a finite-difference case, its displaced geometries no run
// directory holds, and the check's chain the generator's at the same
// tolerances, which its guard holds.
fn config(case: &Value, contraction: &str, gradient: bool) -> Config {
    let mut config = common::reference_config(case, "nevpt2_empty_core_");
    config
        .set_table(
            "casscf",
            "ncas = 2\nnelecas = 2\nconv_tol = 1e-12\nconv_tol_grad = 1e-10\n",
        )
        .unwrap();
    config
        .set_table("nevpt2", &format!("contraction = \"{contraction}\"\n"))
        .unwrap();
    if gradient {
        config.set_table("gradient", "").unwrap();
    }
    config
}

/// The step's NEVPT2 energy at `case`, the step's contraction the one
/// asked.
fn energy(case: &Value, contraction: &str) -> f64 {
    let ran = run(config(case, contraction, false), Backing::Real).expect("the energy's run");
    let out = ran.plan.output(Nevpt2Step);
    let ran_at = format!("{:?}", out.contraction()).to_lowercase();
    assert_eq!(ran_at, contraction, "the contraction asked");
    println!("{contraction}: classes {:?}", out.class_energies(0));
    out.energies()[0]
}

/// SC and PC: each gradient along each direction against the committed
/// difference within [`DIFFERENCE_BAR`], after the energy's guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gradient_with_no_core_matches_a_central_difference_of_the_energy() {
    let case = case();
    let n = 3 * case["atoms"].as_array().unwrap().len();
    for contraction in CONTRACTIONS {
        let reference = fd::read(TEST, &TAKEN, contraction);
        let ran = run(config(&case, contraction, true), Backing::Real).expect("the gradient's run");
        let out = ran.plan.output(Gradient::<Casscf>(PhantomData));
        let e = out.casscf().expect("the CASSCF's record").energy(0);
        let moved_by = fd::guard(TEST, &reference, &[e], common::ENERGY_BAR);
        let g = out.total();
        assert_eq!(g.len(), n, "3 n_atom");
        for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
            let v = fd::direction(seed, n);
            let got: f64 = g.iter().zip(&v).map(|(a, b)| a * b).sum();
            let miss = (got - want[0]).abs();
            let report = format!(
                "{contraction} along {seed:#x}: {got:.10} against {:.10}, |d| {miss:.1e} \
                 (bar {DIFFERENCE_BAR:e}); guard moved {moved_by:.1e}",
                want[0]
            );
            println!("{report}");
            assert!(miss <= DIFFERENCE_BAR, "{report}");
        }
    }
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): each contraction's energy at the
/// undisplaced geometry, the guard's value, and its central difference
/// along each direction, each displaced energy the whole chain, written to
/// `tests/data/nevpt2_empty_core_gradient_device_fd.json`. It runs only
/// under `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns
/// at once, so no gate takes a difference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let case = case();
    let n = 3 * case["atoms"].as_array().unwrap().len();
    let cases = (CONTRACTIONS.iter())
        .map(|&contraction| {
            let difference = (DIRECTIONS.iter().enumerate())
                .map(|(d, &seed)| {
                    let v = fd::direction(seed, n);
                    let [plus, minus] = [1.0, -1.0].map(|sign: f64| {
                        let name = format!("h2_{contraction}_{d}_{sign}");
                        energy(&displaced(&case, sign * STEP, &v, &name), contraction)
                    });
                    Vec::from([(plus - minus) / (2.0 * STEP)])
                })
                .collect();
            let value = Vec::from([energy(&case, contraction)]);
            (contraction.to_owned(), fd::Case { value, difference })
        })
        .collect::<BTreeMap<_, _>>();
    fd::write(TEST, &TAKEN, &cases);
}
