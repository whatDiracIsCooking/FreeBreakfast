//! `[mp2]` on a card (tier 4, `docs/mp2.md`, "The bars"):
//! the closed-shell DF-MP2 energy against PySCF's `mp.dfmp2.DFMP2` over
//! the SCF's own fit, `data/mp2.json` (written by `data/mp2_reference.py`
//! over the tree's own basis documents), and water's energy at every
//! placement against the widest run. Each case loads its SCF from the
//! case's committed run directory (`common::loaded`), converged to 1e-12
//! Eh and a commutator of 1e-10, and builds B, transforms it and runs the
//! pair phase.
//!
//! **The bars, by analysis, one run.**
//!
//! - **Against PySCF, 1e-9 Eh** on E_scf, E_os, E_ss and E_corr. The MP2
//!   energy is not stationary in the orbitals, so its error is first order
//!   in theirs: a commutator of 1e-10 puts it near 1e-10 Eh, and the bar is
//!   ten times that. The frozen counts are PySCF's `frozen`, reached here
//!   as `frozen_core = false` (water, all electrons, in cc-pVDZ and in the
//!   core-valence cc-pCVDZ over cc-pCVDZ-acCD-6-6), `true` (water's and
//!   carbon monoxide's chemical cores, 1 and 2) and an integer (ammonium's
//!   0).
//! - **Between placements, 1e-11 Eh** on E_os, E_ss and E_corr, each
//!   against the widest one-GPU run (every row of B resident, one aux
//!   batch, B_ia resident, one pair block). A placement changes only the
//!   order sums are taken in: the transform's batches leave each B_ia
//!   element the same double sum, and the pair blocks reassociate the pair
//!   sum, whose worst-case rounding is `o² v² ε |E_corr|`, 4e-13 Eh on
//!   water. The bar sits above that; it is no bitwise check.
//!
//! - **Between GPU counts, 1e-11 Eh** on E_os, E_ss and every pair energy,
//!   the pair phase dealt over two GPUs against the one-GPU run at the same
//!   `[mp2] mem_per_gpu`: two logical GPUs of one card (tier 4) and two
//!   devices (tier 5). The deal moves a block pair to another GPU and
//!   changes nothing in it, and the host adds the gathered pair energies
//!   in one order by pair index, so the total is independent of the deal
//!   by construction; what differs is the transform's B_ia, whose rows
//!   part across the GPUs, at rounding, under the same worst case of the
//!   pair sum. It is no bitwise check.
//!
//! - **The gradient's chain against the energy's run, 1e-11 Eh** on every
//!   energy of `mp2.json` and every pair energy of `pair_energies.npy`:
//!   the chain's `mp2` takes them from `mp2_density`'s walk, the same
//!   pairs summed in the same order from the density phase's tiles, a
//!   placement's difference under the same worst case. It is no bitwise
//!   check.
//!
//! `frozen_core = true` is the count it resolves to and nothing else
//! (`Mp2Table::frozen`, which `mp2_host.rs` holds), so the run under `true`
//! and the run under water's `1` are one plan; they are compared here at
//! the placement bar, two runs of one plan on one card.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs and host reads, outside any step's body"
)]

mod common;

use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, EriStep, Mp2PairsStep, Mp2Step, Run, ScfStep, run};
use serde_json::Value;

/// The bar against PySCF, hartree.
const BAR: f64 = 1e-9;
/// The bar between two placements of one calculation, hartree.
const PLACEMENT_BAR: f64 = 1e-11;

/// The case `name` of `data/mp2.json`.
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data("mp2.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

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

/// The reference case `name` over `fixture` at `frozen_core`, held to
/// PySCF's four energies at [`BAR`], its frozen count and aux functions
/// the reference's.
fn check(name: &str, fixture: &str, frozen_core: Option<usize>) {
    let _card = common::hold_the_card();
    let case = case(name);
    let run = ran(mp2(fixture, frozen_core));
    let shared = run.plan.bus().shared();
    assert_eq!(
        shared.dims.eri.n_aux as u64,
        case["naux"].as_u64().unwrap(),
        "{name}: the aux functions"
    );
    let out = run.plan.output(Mp2Step);
    assert_eq!(
        out.frozen() as u64,
        case["frozen"].as_u64().unwrap(),
        "{name}: the frozen orbitals"
    );
    let found = energies(&run);
    for (what, got, key) in [
        ("E_scf", found[0], "scf_energy"),
        ("E_os", found[1], "e_os"),
        ("E_ss", found[2], "e_ss"),
        ("E_corr", found[3], "e_corr"),
    ] {
        let want = case[key].as_f64().unwrap();
        let miss = (got - want).abs();
        println!("{name} {what}: {got:.12} against {want:.12}, {miss:.1e}");
        assert!(miss <= BAR, "{name} {what}: {got} against {want}");
    }
    println!(
        "{name}: SCS E_corr = {:.12}, {} frozen; aux batches of {}, pair blocks of {} ({})",
        out.scs_correlation(),
        out.frozen(),
        run.plan.output(Mp2PairsStep).aux_batch_width(),
        out.block_width(),
        if out.resident() {
            "resident"
        } else {
            "streamed"
        }
    );
}

/// Water in cc-pVDZ, every electron correlated: `frozen_core = false`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_all_electrons_matches_pyscf() {
    check("h2o_ccpvdz", "h2o_ccpvdz", Some(0));
}

/// Water in cc-pVDZ, oxygen's 1s frozen by `frozen_core = true`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_its_core_frozen_matches_pyscf() {
    check("h2o_ccpvdz_fc", "h2o_ccpvdz", None);
}

/// Water in cc-pCVDZ over cc-pCVDZ-acCD-6-6, the core-valence set with
/// every electron correlated: `frozen_core = false`, the oxygen 1s pairs
/// the tight functions are there for.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_the_core_valence_set_with_all_electrons_matches_pyscf() {
    check("h2o_ccpcvdz_ae", "h2o_ccpcvdz_accd", Some(0));
}

/// The ammonium cation in cc-pVDZ, `frozen_core = 0`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonium_with_all_electrons_matches_pyscf() {
    check("nh4_ccpvdz", "nh4_ccpvdz", Some(0));
}

/// Carbon monoxide in cc-pVTZ, f shells reached, both 1s cores frozen by
/// `frozen_core = true`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxide_with_its_cores_frozen_matches_pyscf() {
    check("co_ccpvtz", "co_ccpvtz", None);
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
/// count, 1: one plan, the energies of two runs of it at the placement
/// bar. `false` parses to the count 0 itself (`mp2_host.rs`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_chemical_core_is_its_count() {
    let _card = common::hold_the_card();
    let keyed = ran(mp2("h2o_ccpvdz", None));
    let counted = ran(mp2("h2o_ccpvdz", Some(1)));
    assert_eq!(keyed.plan.output(Mp2Step).frozen(), 1, "oxygen's 1s");
    same(
        "frozen_core = true against 1",
        &energies(&keyed),
        &energies(&counted),
    );
}

/// Water's widest run, every electron correlated: every row of B resident
/// on gpu0, B_ia resident and one pair block.
fn widest() -> [f64; 4] {
    let run = ran(mp2("h2o_ccpvdz", Some(0)));
    let dims = &run.plan.bus().shared().dims;
    let out = run.plan.output(Mp2Step);
    let eri = run.plan.output(EriStep);
    let rows = eri.fitted().unwrap().resident_rows().to_vec();
    assert_eq!(rows, [dims.eri.n_aux], "every row of B resident");
    assert!(
        out.resident() && out.block_width() == dims.n_beta,
        "one block"
    );
    energies(&run)
}

/// Water's dimensions under the MP2 config: `(n_aux, n_occ, n_vir)`.
fn water() -> (usize, usize, usize) {
    let bus = fb_steps::MainBus::setup(mp2("h2o_ccpvdz", Some(0)), Backing::Dry).unwrap();
    let d = &bus.shared().dims;
    (d.eri.n_aux, d.n_beta, d.n_ao - d.n_beta)
}

/// gpu0's resident rows of B under `[eri] mem_per_gpu = limit`, from a dry
/// budget; `None` for a limit the plan refuses.
fn resident_at(limit: u64) -> Option<usize> {
    let mut config = mp2("h2o_ccpvdz", Some(0));
    config.options_mut::<EriStep>().mem_per_gpu = Some(limit);
    let dry = run(config, Backing::Dry).ok()?;
    let eri = dry.plan.output(EriStep);
    Some(eri.fitted().unwrap().resident_rows()[0])
}

/// The least `[eri] mem_per_gpu` at which gpu0 holds `rows` resident rows
/// of B or more, by bisection over dry budgets.
fn limit_holding(rows: usize) -> u64 {
    let holds = |limit| resident_at(limit).is_some_and(|r| r >= rows);
    let (mut lo, mut hi) = (0u64, 1u64 << 36);
    assert!(holds(hi), "64 GiB holds every row");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if holds(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Water with `[eri] mem_per_gpu = limit`, run; its energies, gpu0's
/// resident rows of B and the transform's aux batch.
fn at_eri_limit(limit: u64) -> ([f64; 4], usize, usize) {
    let mut config = mp2("h2o_ccpvdz", Some(0));
    config.options_mut::<EriStep>().mem_per_gpu = Some(limit);
    let run = ran(config);
    let rows = run.plan.output(EriStep).fitted().unwrap().resident_rows()[0];
    let width = run.plan.output(Mp2PairsStep).aux_batch_width();
    (energies(&run), rows, width)
}

/// The SCF's rows of B resident (the widest run), half resident and
/// streamed, the last at the least `[eri] mem_per_gpu` the plan takes,
/// where the transform runs in batches of a few aux rows.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rows_of_b_resident_half_resident_and_streamed_give_one_energy() {
    let _card = common::hold_the_card();
    let widest = widest();
    let (q, _, _) = water();

    // The least limit the plan takes: no row resident, a few rows a batch.
    let least = limit_holding(0);
    let (found, rows, width) = at_eri_limit(least);
    println!("[eri] mem_per_gpu = {least}: {rows} rows resident, aux batches of {width}");
    assert_eq!(rows, 0, "every row streamed");
    assert!(
        width >= 1 && width < q / 4,
        "a few aux rows a batch: {width} of {q}"
    );
    same("streamed, batches of a few aux rows", &found, &widest);

    let half = limit_holding(q / 2);
    let (found, rows, width) = at_eri_limit(half);
    println!("[eri] mem_per_gpu = {half}: {rows} rows resident, aux batches of {width}");
    assert!(
        rows >= q / 2 && rows < q,
        "half the rows resident: {rows} of {q}"
    );
    same("half resident", &found, &widest);
}

/// Pair blocks of two occupied orbitals, with B_ia resident and streamed,
/// each cut by `[mp2] mem_per_gpu`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pair_blocks_of_two_resident_and_streamed_give_one_energy() {
    let _card = common::hold_the_card();
    let widest = widest();
    let (q, o, v) = water();
    let block = (2 * v) * (2 * v);
    // B_ia whole beside a block pair of two; two blocks of two beside it.
    for (resident, doubles) in [(true, q * o * v + block), (false, 4 * q * v + block)] {
        let mut config = mp2("h2o_ccpvdz", Some(0));
        let limit = (8 * doubles) as u64;
        config.options_mut::<Mp2Step>().mem_per_gpu = Some(limit);
        let run = ran(config);
        let out = run.plan.output(Mp2Step);
        println!(
            "[mp2] mem_per_gpu = {limit}: pair blocks of {}, B_ia {}",
            out.block_width(),
            if out.resident() {
                "resident"
            } else {
                "streamed"
            }
        );
        assert_eq!((out.block_width(), out.resident()), (2, resident));
        let what = if resident { "resident" } else { "streamed" };
        same(
            &format!("pair blocks of two, {what}"),
            &energies(&run),
            &widest,
        );
    }
}

/// Water, every electron correlated, on `devices` with the pair phase cut
/// from `[mp2] mem_per_gpu = limit` (`None` the default): its energies, its
/// pair energies and the phase's block width and regime. The `mp2` step's
/// scratch is held to one declaration on every GPU of the run: device and
/// pinned bytes on each, gpu0's on every other.
fn pair_phase_on(devices: &[i32], limit: Option<u64>) -> ([f64; 4], Vec<f64>, (usize, bool)) {
    let mut config = mp2("h2o_ccpvdz", Some(0));
    config.resources.devices = devices.to_vec();
    config.options_mut::<Mp2Step>().mem_per_gpu = limit;
    let run = ran(config);
    let mut regions: Vec<_> = (run.plan.bus().ledger().regions().into_iter())
        .filter(|r| r.step == "mp2")
        .map(|r| (r.gpu, r.kind == Kind::Pinned, r.bytes))
        .collect();
    regions.sort_unstable();
    let want: Vec<_> = (0..devices.len())
        .flat_map(|g| [(g, false, regions[0].2), (g, true, regions[1].2)])
        .collect();
    assert_eq!(regions, want, "the pair phase's scratch on every GPU");
    assert!(regions[0].2 > 0 && regions[1].2 > 0, "{regions:?}");
    let out = run.plan.output(Mp2Step);
    (
        energies(&run),
        out.pair_energies().to_vec(),
        (out.block_width(), out.resident()),
    )
}

/// The pair phase dealt over `devices` against the one-GPU run, E_os, E_ss,
/// E_corr and every pair energy at [`PLACEMENT_BAR`], at three limits: the
/// default, one block pair, which leaves every GPU past gpu0 no share;
/// and pair blocks of two occupied orbitals with B_ia resident and
/// streamed, six block pairs of water's five orbitals dealt in turn,
/// the ragged last block's among them.
fn against_one_gpu(devices: &[i32]) {
    let (q, o, v) = water();
    let block = (2 * v) * (2 * v);
    let limits = [
        (None, (o, true)),
        (Some(8 * (q * o * v + block) as u64), (2, true)),
        (Some(8 * (4 * q * v + block) as u64), (2, false)),
    ];
    for (limit, cut) in limits {
        let (one, one_pairs, one_cut) = pair_phase_on(&[0], limit);
        let (many, many_pairs, many_cut) = pair_phase_on(devices, limit);
        assert_eq!(one_cut, cut, "the phase on one GPU at {limit:?}");
        assert_eq!(many_cut, cut, "one phase for every GPU on {devices:?}");
        let what = format!("{devices:?}, pair blocks of {}, resident {}", cut.0, cut.1);
        same(&what, &many, &one);
        let off = common::max_abs_difference(&many_pairs, &one_pairs);
        println!("{what}: max |pair energy against one GPU| = {off:.1e}");
        assert!(off <= PLACEMENT_BAR, "{what}: a pair energy off by {off:e}");
    }
}

/// The pair phase on two logical GPUs of one card against one GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_give_one_gpus_pair_energies() {
    let _card = common::hold_the_card();
    against_one_gpu(&[0, 0]);
}

/// Needs two GPUs. The pair phase on devices 0 and 1 against one GPU.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_pair_energies() {
    let _card = common::hold_the_card();
    let n = fb_core_gpu::device::device_count().unwrap();
    assert!(n >= 2, "{n} devices");
    against_one_gpu(&[0, 1]);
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
            *config.options_mut::<fb_steps::GradientStep>() = fb_steps::GradientTable::default();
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
