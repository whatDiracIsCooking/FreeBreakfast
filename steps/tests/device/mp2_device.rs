//! `[mp2]` through the steps (`docs/mp2.md`, "The bars"): the closed-shell
//! DF-MP2 energy's wrapper. The numbers are fb-mp2's
//! (`mp2/gpu/tests/mp2_device.rs`: against PySCF, at every placement and
//! on two GPUs, at committed orbitals); here, each step's round trip
//! through its files, the file's one chain run of `mp2`, and two dry
//! budgets: the frozen-core key's count and the pair phase's scratch on
//! every GPU. A run loads its SCF from the case's committed run directory
//! (`common::loaded`), converged to 1e-12 Eh and a commutator of 1e-10.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The gradient's chain against the energy's run, 1e-11 Eh** on every
//!   energy of `mp2.json` and every pair energy of `pair_energies.npy`:
//!   the chain's `mp2` takes them from `mp2_density`'s walk, the same
//!   pairs summed in the same order from the density phase's tiles, whose
//!   worst-case rounding is `o² v² ε |E_corr|`, 4e-13 Eh on water. It is
//!   no bitwise check.
//! - **The round trips**: what a load reads bitwise, and the energy
//!   downstream of a loaded B_ia within the same 1e-11 Eh.
//!
//! `frozen_core = true` is the count it resolves to and nothing else
//! (`Mp2Table::frozen`, which `mp2_host.rs` holds), so the plan under
//! `true` and the plan under water's `1` are one plan, the same bytes
//! charged and the same pair phase.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, EriManager, EriStep, Mp2PairsStep, Mp2Step, Run, ScfStep, run};
use serde_json::Value;

/// The bar between two placements of one calculation, hartree.
const PLACEMENT_BAR: f64 = 1e-11;

/// The MP2 calculation over the run directory `fixture`, its SCF loaded,
/// `frozen_core` as given (`None` is `true`).
fn mp2(fixture: &str, frozen_core: Option<usize>) -> Config {
    let mut config = common::loaded(fixture, "[mp2]\n");
    config.options_mut::<Mp2Step>().frozen_core = frozen_core;
    config
}

/// What a run found: E_scf, E_os, E_ss and E_corr.
fn energies(run: &Run) -> [f64; 4] {
    let out = run.plan.output(Mp2Step);
    [
        run.plan.output(ScfStep).energy(),
        out.opposite_spin(),
        out.same_spin(),
        out.correlation(),
    ]
}

/// `config` run on the card.
fn ran(config: Config) -> Run {
    run(config, Backing::Real).expect("the MP2 calculation runs")
}

/// `found` against `widest`, E_os, E_ss and E_corr at [`PLACEMENT_BAR`].
fn same(what: &str, found: &[f64; 4], widest: &[f64; 4]) {
    for (name, i) in [("E_os", 1), ("E_ss", 2), ("E_corr", 3)] {
        let miss = (found[i] - widest[i]).abs();
        println!(
            "{what} {name}: {:.14}, {miss:.1e} from the widest",
            found[i]
        );
        assert!(miss <= PLACEMENT_BAR, "{what} {name}: {miss:e}");
    }
}

/// Water under `frozen_core = true` (the table's `None`) and under its
/// count, 1: one plan, the same bytes charged, the same frozen count and
/// the same pair phase, from dry budgets. `false` parses to the count 0
/// itself (`mp2_host.rs`). Carbon monoxide's two cores under `true`, from
/// a dry setup of its run directory's config: the count fb-mp2's
/// `mp2_device.rs` takes from `mp2.json`.
#[test]
fn the_chemical_core_is_its_count() {
    let co = fb_steps::MainBus::setup(mp2("co_ccpvtz", None), Backing::Dry).unwrap();
    let shared = co.shared();
    let cores = shared.config.options::<Mp2Step>().frozen(&shared.dims);
    assert_eq!(cores, 2, "carbon's and oxygen's 1s");
    let plan = |frozen_core| {
        let dry = run(mp2("h2o_ccpvdz", frozen_core), Backing::Dry).unwrap();
        let (ledger, out) = (dry.plan.bus().ledger(), dry.plan.output(Mp2Step));
        let charged = (ledger.heap_total(), ledger.device_total(0));
        (charged, out.frozen(), out.block_width(), out.resident())
    };
    let (keyed, counted) = (plan(None), plan(Some(1)));
    assert_eq!(keyed.1, 1, "oxygen's 1s");
    assert_eq!(keyed, counted, "frozen_core = true against 1: one plan");
}

/// Water's dimensions under the MP2 config: `(n_aux, n_occ, n_vir)`.
fn water() -> (usize, usize, usize) {
    let bus = fb_steps::MainBus::setup(mp2("h2o_ccpvdz", Some(0)), Backing::Dry).unwrap();
    let d = &bus.shared().dims;
    (d.eri.n_aux, d.n_beta, d.n_ao - d.n_beta)
}

/// The `mp2` step's scratch on two GPUs, from dry budgets of water at
/// three `[mp2] mem_per_gpu`: the default, one block pair; and pair blocks
/// of two occupied orbitals with B_ia resident and streamed. Each is one
/// declaration on every GPU of the run, device and pinned bytes on each,
/// gpu0's on every other, and one phase for every GPU. The energies these
/// placements give are fb-mp2's (`mp2_device.rs`).
#[test]
fn the_pair_phases_scratch_is_one_declaration_on_every_gpu() {
    let (q, o, v) = water();
    let block = (2 * v) * (2 * v);
    let limits = [
        (None, (o, true)),
        (Some(8 * (q * o * v + block) as u64), (2, true)),
        (Some(8 * (4 * q * v + block) as u64), (2, false)),
    ];
    for (limit, cut) in limits {
        let mut config = mp2("h2o_ccpvdz", Some(0));
        config.resources.devices = vec![0, 0];
        config.options_mut::<Mp2Step>().mem_per_gpu = limit;
        let dry = run(config, Backing::Dry).unwrap();
        let mut regions: Vec<_> = (dry.plan.bus().ledger().regions().into_iter())
            .filter(|r| r.step == "mp2")
            .map(|r| (r.gpu, r.kind == Kind::Pinned, r.bytes))
            .collect();
        regions.sort_unstable();
        let want: Vec<_> = (0..2)
            .flat_map(|g| [(g, false, regions[0].2), (g, true, regions[1].2)])
            .collect();
        assert_eq!(regions, want, "the pair phase's scratch at {limit:?}");
        assert!(regions[0].2 > 0 && regions[1].2 > 0, "{regions:?}");
        let out = dry.plan.output(Mp2Step);
        assert_eq!((out.block_width(), out.resident()), cut, "at {limit:?}");
    }
}

/// gpu0's resident rows of B under `[eri] mem_per_gpu = limit`, from a dry
/// budget of water's MP2; `None` for a limit the plan refuses.
fn resident_at(limit: u64) -> Option<usize> {
    let mut config = mp2("h2o_ccpvdz", Some(0));
    config.options_mut::<EriStep>().mem_per_gpu = Some(limit);
    let dry = run(config, Backing::Dry).ok()?;
    let eri = dry.plan.output(EriStep);
    Some(eri.fitted().unwrap().resident_rows()[0])
}

/// The `eri` step sized for `mp2_pairs`' transform: the least `[eri]
/// mem_per_gpu` water's MP2 takes, by bisection over dry budgets, is the
/// larger of the manager's own least and the transform's at aux batches
/// of one row ([`EriManager::transform_least`]), and holds no resident
/// row. What the transform at that limit gives is fb-mp2's
/// (`mp2_device.rs`).
#[test]
fn the_eri_step_holds_the_transform_at_its_least() {
    let (mut lo, mut hi) = (0u64, 1u64 << 36);
    assert!(resident_at(hi).is_some(), "64 GiB holds the plan");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if resident_at(mid).is_some() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let bus = fb_steps::MainBus::setup(mp2("h2o_ccpvdz", Some(0)), Backing::Dry).unwrap();
    let d = &bus.shared().dims;
    let (o, v) = (d.n_beta, d.n_ao - d.n_beta);
    let transform = EriManager::transform_least(&d.eri, (o, v)).0 as u64;
    let want = EriStep::least_mem_per_gpu(d, 2).max(transform);
    println!("the least [eri] mem_per_gpu: {hi}, the transform's least {transform}");
    assert_eq!(hi, want, "the eri step's least is the transform's");
    assert_eq!(resident_at(hi), Some(0), "no row resident at the least");
}

/// The round trips of the two steps through their files
/// (`docs/step_files.md`, "The round-trip tests"): `mp2_pairs`' B_ia
/// bitwise and the energy downstream of the loaded B_ia at the placement
/// bar; `mp2`'s pair energies and scalars bitwise, a step nothing reads.
// FULL CHAIN: the round trips run the calculation they write and load.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_steps_round_trip_through_their_files() {
    let _card = common::hold_the_card();
    let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \
                \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
    let bits = |a: &[f64]| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let (first, loaded) = common::round_trip::<Mp2PairsStep>(
        &format!("{base}[mp2]\n[mp2_pairs]\n"),
        Backing::Real,
        "mp2_device_pairs",
        &["mp2_pairs.json", "b_occupied_virtual.npy"],
    );
    let b = |run: &Run| bits(run.plan.output(Mp2PairsStep).b());
    assert_eq!(b(&loaded), b(&first), "B_ia");
    let width = |run: &Run| run.plan.output(Mp2PairsStep).aux_batch_width();
    assert_eq!(width(&loaded), width(&first), "the aux batch");
    same(
        "downstream of the loaded B_ia",
        &energies(&loaded),
        &energies(&first),
    );

    let (first, loaded) = common::round_trip::<Mp2Step>(
        &format!("{base}[mp2]\n"),
        Backing::Real,
        "mp2_device_mp2",
        &["mp2.json", "pair_energies.npy"],
    );
    let pairs = |run: &Run| bits(run.plan.output(Mp2Step).pair_energies());
    assert_eq!(pairs(&loaded), pairs(&first), "the pair energies");
    let scalars = |run: &Run| {
        let out = run.plan.output(Mp2Step);
        bits(&[out.opposite_spin(), out.same_spin(), out.energy()])
    };
    assert_eq!(scalars(&loaded), scalars(&first), "E_os, E_ss and E");
}

/// The gradient's chain walks the pairs once (`docs/mp2_gradient.md`,
/// "Steps"): water with its core frozen, its SCF loaded from the
/// `h2o_skew_ccpvdz` run directory, under `"mp2_gradient"` and under
/// `"mp2"`, each writing its files, under `sync_stages`. The chain's `mp2`
/// takes the energy from `mp2_density`'s walk: its report line says so
/// and its timing row holds none of the pair phase's stages, which the
/// `"mp2"` run's holds. Its `mp2.json` and `pair_energies.npy` are the
/// `"mp2"` run's, the energies and every pair energy at
/// [`PLACEMENT_BAR`], since the density phase's walk sums the same pairs
/// in the same order from another gemm's tiles, and every other field
/// equal: the two runs' files are not compared bitwise.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gradients_chain_takes_the_energy_from_mp2_density() {
    let _card = common::hold_the_card();
    let written = |gradient: bool, name: &str| {
        let mut config = common::loaded("h2o_skew_ccpvdz", "[mp2]\n");
        if gradient {
            if !config.written::<fb_steps::Mp2Step>() {
                config.set_table("mp2", "").unwrap();
            }
            config.set_table("gradient", "").unwrap();
            *config.options_mut::<fb_steps::Gradient<fb_steps::Scf>>() =
                fb_steps::GradientTable::default();
        }
        config.sync_stages = true;
        let dir = common::fresh_output(name);
        config.output = Some(dir.clone());
        (ran(config), dir)
    };
    let (energy, energy_dir) = written(false, "mp2_device_energy_files");
    let (chain, chain_dir) = written(true, "mp2_device_chain_files");

    let stages = |run: &Run| {
        let mp2 = (run.steps.iter())
            .find(|t| t.name == "mp2")
            .expect("mp2 ran");
        mp2.scopes.iter().map(|r| r.name).collect::<Vec<_>>()
    };
    assert!(stages(&energy).contains(&"pairs"), "{:?}", stages(&energy));
    assert!(stages(&chain).is_empty(), "the chain's mp2 walks no pairs");
    let report = chain.report();
    assert!(
        report
            .iter()
            .any(|l| l.starts_with("mp2: ")
                && l.ends_with("the energy taken from mp2_density's walk")),
        "{report:#?}"
    );

    let record = |dir: &std::path::Path| -> Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join("mp2.json")).unwrap()).unwrap()
    };
    let (want, got) = (record(&energy_dir), record(&chain_dir));
    let fields = want.as_object().expect("mp2.json is an object");
    assert_eq!(fields.len(), got.as_object().unwrap().len(), "{got}");
    for (key, value) in fields {
        if value.is_f64() {
            let miss = (got[key].as_f64().unwrap() - value.as_f64().unwrap()).abs();
            println!("mp2.json {key}: {miss:.1e} off the energy's run");
            assert!(miss <= PLACEMENT_BAR, "{key}: {got} against {want}");
        } else {
            assert_eq!(got[key], *value, "{key}");
        }
    }
    let pairs =
        |dir: &std::path::Path| fb_io::npy::read_npy(&dir.join("pair_energies.npy")).unwrap();
    let (want, got) = (pairs(&energy_dir), pairs(&chain_dir));
    assert_eq!(got.shape, want.shape, "pair_energies.npy's shape");
    let off = common::max_abs_difference(&got.data, &want.data);
    println!("pair_energies.npy: {off:.1e} off the energy's run");
    assert!(off <= PLACEMENT_BAR, "a pair energy off by {off:e}");
}
