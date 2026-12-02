//! B's file on a card (tier 4): the ERI's round trip through
//! `common::round_trip` in water's DF-RHF, cc-pVDZ over cc-pVDZ-JKFIT, with
//! the SCF downstream of the loaded B, with B's fp32 copy and without; and
//! `b.npy`'s shape at two `[eri] schwarz_threshold`s (`docs/step_files.md`,
//! "B's layout", "The round-trip tests").
//!
//! The bars are fixed by analysis, one run each. B's slab and its fp32 copy
//! are bitwise: the loaded B is the bytes the first run wrote, `b.npy` the
//! slab's bytes as they are, and the copy is each element's `f32` cast on
//! both sides, one correctly rounded conversion an element. The SCF energy
//! from the loaded B, which a GPU step recomputes (each GPU's resident rows
//! filled from the slab rather than placed by the build, and the metric's
//! factor formed again), is held at the chain's own bar, 1e-9
//! (`common::ENERGY_BAR`, `chain_device.rs`'s analysis), not bitwise. Each
//! run under the NaN fill, so a row of the slab the run did not land would
//! show.
//!
//! These are their family's representatives, the cases of a loaded B, so
//! they are no slow cases (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host data, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{EriStep, Run, ScfStep};

use common::ENERGY_BAR;

/// Water's chain to the SCF under the NaN fill, `[eri]` last with
/// `keys`.
fn text(keys: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[scf]\n\
         [resources]\nnan_fill = true\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{keys}"
    )
}

/// Whether `a` and `b` hold the same bits.
fn bitwise<T: Copy + Into<f64>>(a: &[T], b: &[T]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (*x).into().to_bits() == (*y).into().to_bits())
}

/// B's slab, and its fp32 copy where there is one, of `run`.
fn b_of(run: &Run) -> (Vec<f64>, Option<Vec<f32>>) {
    let eri = run.plan.output(EriStep);
    let b = eri.b().expect("with B on disk the slab is whole").to_vec();
    (b, eri.b32().map(|b32| b32.to_vec()))
}

/// Water's chain with B written, then loaded, with the fp32 copy and
/// without: `b.npy` is `[n_aux, n_col]` and the slab's bytes in C order,
/// with no NaN; the loaded slab and its fp32 copy are the run's bitwise;
/// the two plans are budgeted alike; and the SCF energy from the loaded
/// B is the run's at the chain's bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_b_gives_the_same_energy() {
    for (what, keys) in [("fp64", ""), ("fp32 copy", "fp32_copy = true\n")] {
        let (ran, loaded) = common::round_trip::<EriStep>(
            &text(keys),
            Backing::Real,
            &format!("eri_files_device_{}", what.replace(' ', "_")),
            &["b.npy"],
        );
        let eri = ran.plan.output(EriStep);
        let (q, n_col) = (eri.n_aux(), eri.n_col());
        println!(
            "{what}: B {q} x {n_col}, {:?} rows resident, {:?} loaded",
            eri.resident_rows(),
            loaded.plan.output(EriStep).resident_rows()
        );
        let (b, b32) = b_of(&ran);
        assert!(b.iter().all(|v| v.is_finite()), "{what}: B is whole");
        let file = ran
            .plan
            .bus()
            .shared()
            .config
            .output
            .clone()
            .unwrap()
            .join("b.npy");
        assert_eq!(fb_io::npy::read_npy_shape(&file).unwrap(), [q, n_col]);
        let mut read = vec![f64::NAN; q * n_col];
        fb_io::npy::read_npy_c_into(&file, &[q, n_col], &mut read).unwrap();
        assert!(bitwise(&read, &b), "{what}: b.npy is the slab");

        let (got, got32) = b_of(&loaded);
        assert!(bitwise(&got, &b), "{what}: the loaded B is the run's");
        assert_eq!(got32.is_some(), !keys.is_empty(), "{what}: the copy");
        if let (Some(want), Some(got)) = (b32, got32) {
            assert!(bitwise(&got, &want), "{what}: the loaded copy is the run's");
        }
        let (a, c) = (ran.plan.bus().ledger(), loaded.plan.bus().ledger());
        assert_eq!(
            a.device_total(0),
            c.device_total(0),
            "{what}: gpu0's budget"
        );
        assert_eq!(a.heap_total(), c.heap_total(), "{what}: the heap's budget");

        let (want, got) = (ran.plan.output(ScfStep), loaded.plan.output(ScfStep));
        assert!(want.converged() && got.converged());
        let error = (got.energy() - want.energy()).abs();
        println!(
            "water, {what}: E = {:.12}, from the loaded B {:.12} ({error:.1e}, bar {ENERGY_BAR:e})",
            want.energy(),
            got.energy()
        );
        assert!(error <= ENERGY_BAR, "{what}: {error:e} > {ENERGY_BAR:e}");
    }
}

/// `b.npy`'s shape is the two bases' alone: benzene's B, written at
/// `[eri] schwarz_threshold` 0, which drops no pair, and at the default,
/// which drops some on benzene (`schwarz_device.rs`), is `[n_aux, n_col]`
/// both times, `n_col` the unscreened pair columns.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn b_npys_shape_is_the_same_at_two_thresholds() {
    let mut shapes = Vec::new();
    for threshold in ["0.0", "default"] {
        let dir = common::fresh_output(&format!("eri_files_device_threshold_{threshold}"));
        let key = match threshold {
            "default" => String::new(),
            t => format!("schwarz_threshold = {t}\n"),
        };
        let config = format!(
            "[molecule]\nxyz = \"benzene.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{key}write = true\n"
        );
        let mut config = fb_steps::Config::parse(&config, &common::geometry("")).unwrap();
        config.output = Some(dir.clone());
        let run = fb_steps::run(config, Backing::Real).unwrap();
        let eri = run.plan.output(EriStep);
        let dropped = eri.dropped_pairs();
        let shape = fb_io::npy::read_npy_shape(&dir.join("b.npy")).unwrap();
        println!("schwarz_threshold {threshold}: {dropped} pairs dropped, b.npy {shape:?}");
        assert_eq!(shape, [eri.n_aux(), eri.n_col()], "{threshold}");
        assert_eq!(dropped > 0, threshold != "0.0", "{threshold}: the screen");
        shapes.push(shape);
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert_eq!(shapes[0], shapes[1], "the shape is the bases' alone");
}
