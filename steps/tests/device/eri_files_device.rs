//! B's file on a card (tier 4): the ERI's round trip through
//! `common::round_trip` in water's DF-RHF, cc-pVDZ over cc-pVDZ-JKFIT, with
//! the SCF downstream of the loaded B, with B's fp32 copy and without; and
//! `b.npy`'s shape at two `[eri] schwarz_threshold`s (`docs/step_files.md`,
//! "B's layout", "The round-trip tests"), and that a build with B on disk
//! leaves the state a load does. The conventional mode's files the same
//! way: `g.npy` for water's RHF, `g.npy` and `x.npy` for its cation's
//! ROHF (`docs/step_files.md`, "The conventional slabs' layout"), each
//! slab's host rows bitwise after the load and the SCF energy at the
//! chain's bar.
//!
//! The bars are fixed by analysis, one run each. B's slab and its fp32 copy
//! are bitwise: the loaded B is the bytes the first run wrote, `b.npy` the
//! slab's bytes as they are, and the copy is each element's `f32` cast on
//! both sides, one correctly rounded conversion an element. The SCF energy
//! from the loaded B, which a GPU step recomputes (the metric's factor
//! formed again), is held at the chain's own bar, 1e-9
//! (`common::ENERGY_BAR`, `chain_device.rs`'s analysis), not bitwise. Each
//! run under the NaN fill, so a row of the slab the run did not land would
//! show.
//!
//! These are their family's representatives, the cases of a loaded B, so
//! they are no slow cases (`docs/testing.md`, "Slow cases").

#![expect(
    clippy::disallowed_macros,
    reason = "a test's host data, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_integrals::conventional::Slab;
use fb_steps::{Eri, EriStep, Run, ScfStep};

use common::ENERGY_BAR;
use fb_core::primitives::triangle_len;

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
    let eri = eri.fitted().unwrap();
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
        let eri = eri.fitted().unwrap();
        let (q, n_col) = (eri.n_aux(), eri.n_col());
        println!(
            "{what}: B {q} x {n_col}, {:?} rows resident, {:?} loaded",
            eri.resident_rows(),
            loaded
                .plan
                .output(EriStep)
                .fitted()
                .unwrap()
                .resident_rows()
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

/// A build with B on disk leaves a load's state, on the card tier 4 runs
/// on: water's run writing `b.npy` and the run loading it hold the same
/// slab, bitwise, and the first reader after each fills every column of
/// each GPU's resident rows from it, no GPU's own columns placed by the
/// build (`columns` empty, `placed` false, "The whole slab", on
/// `EriManager`), the same bytes; the SCF energy after each at the chain's
/// bar. The state is the same code on any GPU count by construction, so
/// this one-GPU case stands for every count.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_whole_build_leaves_a_loads_state() {
    let (ran, loaded) = common::round_trip::<EriStep>(
        &text(""),
        Backing::Real,
        "eri_files_device_whole_state",
        &["b.npy"],
    );
    let (a, c) = (ran.plan.output(EriStep), loaded.plan.output(EriStep));
    let (a, c) = (a.fitted().unwrap(), c.fitted().unwrap());
    let rows = a.resident_rows();
    assert!(rows.iter().any(|&r| r > 0), "a resident row to place");
    assert_eq!(rows, c.resident_rows(), "the same resident rows");
    assert!(bitwise(&b_of(&ran).0, &b_of(&loaded).0), "the same slab");
    let every: Vec<_> = (rows.iter())
        .map(|&r| (r * a.n_col() * size_of::<f64>(), 0..0))
        .collect();
    let (built, load) = (a.filled(), c.filled());
    println!(
        "water: {rows:?} resident rows of {}, filled after the build {built:?}, after the \
         load {load:?}",
        a.n_aux()
    );
    assert_eq!(load, every, "the load placed nothing");
    assert_eq!(built, load, "the build placed nothing, as the load");

    let (want, got) = (ran.plan.output(ScfStep), loaded.plan.output(ScfStep));
    assert!(want.converged() && got.converged());
    let error = (got.energy() - want.energy()).abs();
    println!("water: E {:.12}, loaded {error:.1e}", want.energy());
    assert!(error <= ENERGY_BAR, "{error:e} > {ENERGY_BAR:e}");
}

/// `b.npy`'s shape is the two bases' alone: the B of two waters 20 Å
/// apart, written at `[eri] schwarz_threshold` 0, which drops no pair, and
/// at the default, which drops the pairs across the two (a bound of
/// `exp(-μ R²)` at R of 38 bohr), is `[n_aux, n_col]` both times, `n_col`
/// the unscreened pair columns.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn b_npys_shape_is_the_same_at_two_thresholds() {
    let xyz = common::fresh_output("eri_files_device_two_waters.xyz");
    std::fs::write(
        &xyz,
        "6\ntwo waters 20 Angstrom apart\n\
         O 0.000 0.000 0.000\nH 0.757 0.586 0.000\nH -0.757 0.586 0.000\n\
         O 0.000 0.000 20.000\nH 0.757 0.586 20.000\nH -0.757 0.586 20.000\n",
    )
    .unwrap();
    let mut shapes = Vec::new();
    for threshold in ["0.0", "default"] {
        let dir = common::fresh_output(&format!("eri_files_device_threshold_{threshold}"));
        let key = match threshold {
            "default" => String::new(),
            t => format!("schwarz_threshold = {t}\n"),
        };
        let config = format!(
            "[molecule]\nxyz = {xyz:?}\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{key}write = true\n"
        );
        let mut config = fb_steps::Config::parse(&config, &common::geometry("")).unwrap();
        config.output = Some(dir.clone());
        let run = fb_steps::run(config, Backing::Real).unwrap();
        let eri = run.plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        let dropped = eri.dropped_pairs();
        let shape = fb_io::npy::read_npy_shape(&dir.join("b.npy")).unwrap();
        println!("schwarz_threshold {threshold}: {dropped} pairs dropped, b.npy {shape:?}");
        assert_eq!(shape, [eri.n_aux(), eri.n_col()], "{threshold}");
        assert_eq!(dropped > 0, threshold != "0.0", "{threshold}: the screen");
        shapes.push(shape);
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::remove_file(&xyz).unwrap();
    assert_eq!(shapes[0], shapes[1], "the shape is the bases' alone");
}

/// The conventional mode's round trip through `common::round_trip`, which
/// holds its refusals (no `input`, each file missing and one element
/// longer): water's closed shell writes and loads `g.npy` alone, its
/// cation's open shell `g.npy` and `x.npy`, and water with `[eri]
/// fp32_copy` `g.npy` alone, its fp32 copy cast from the loaded slab.
/// Each file is `[n_pp (n_pp + 1) / 2]` and the slab's host rows, which
/// hold every row with the key on, the resident ones too; the loaded
/// slabs' host rows are the run's bitwise; and the SCF energy from the
/// loaded slabs is the run's at the chain's bar, with the fp32 copy after
/// as many fp32 turns as the run's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_conventional_slabs_round_trip() {
    for (what, spin, fp32, files) in [
        ("water", "", "", &["g.npy"][..]),
        (
            "the water cation",
            "charge = 1\nmultiplicity = 2\n",
            "",
            &["g.npy", "x.npy"][..],
        ),
        (
            "water with the fp32 copy",
            "",
            "fp32_copy = true\n",
            &["g.npy"][..],
        ),
    ] {
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n{spin}[basis]\nname = \"cc-pvdz\"\n[scf]\n\
             [resources]\nnan_fill = true\n[eri]\nmode = \"conventional\"\n{fp32}"
        );
        let (ran, loaded) = common::round_trip::<EriStep>(
            &text,
            Backing::Real,
            &format!(
                "eri_files_device_conventional_{}{}",
                files.len(),
                if fp32.is_empty() { "" } else { "_fp32" }
            ),
            files,
        );
        let (Eri::Conventional(a), Eri::Conventional(c)) =
            (&*ran.plan.output(EriStep), &*loaded.plan.output(EriStep))
        else {
            panic!("{what}: the conventional manager");
        };
        let n_pp = a.n_pp();
        let len = triangle_len(n_pp);
        let dir = ran.plan.bus().shared().config.output.clone().unwrap();
        println!(
            "{what}: {files:?}, {len} doubles each, {:?} rows resident",
            a.resident_rows()
        );
        for (file, slab) in files.iter().zip([Slab::G, Slab::X]) {
            let host = a
                .host(slab)
                .expect("with the key the slab is whole")
                .to_vec();
            assert!(
                host.iter().all(|v| v.is_finite()),
                "{what}: {file} is whole"
            );
            let path = dir.join(file);
            assert_eq!(fb_io::npy::read_npy_shape(&path).unwrap(), [len]);
            let mut read = vec![f64::NAN; len];
            fb_io::npy::read_npy_c_into(&path, &[len], &mut read).unwrap();
            assert!(bitwise(&read, &host), "{what}: {file} is the slab");
            let got = c.host(slab).expect("a loaded slab is whole").to_vec();
            assert!(
                bitwise(&got, &host),
                "{what}: the loaded {file} is the run's"
            );
        }
        assert_eq!(a.holds(Slab::X), files.len() == 2, "{what}: X");
        let (want, got) = (ran.plan.output(ScfStep), loaded.plan.output(ScfStep));
        assert!(want.converged() && got.converged());
        assert_eq!(
            got.fp32_iterations(),
            want.fp32_iterations(),
            "{what}: the fp32 turns"
        );
        assert_eq!(want.fp32_iterations() > 0, !fp32.is_empty(), "{what}");
        let error = (got.energy() - want.energy()).abs();
        println!(
            "{what}: E = {:.12}, from the loaded slabs {:.12} ({error:.1e}, bar {ENERGY_BAR:e})",
            want.energy(),
            got.energy()
        );
        assert!(error <= ENERGY_BAR, "{what}: {error:e} > {ENERGY_BAR:e}");
    }
}
