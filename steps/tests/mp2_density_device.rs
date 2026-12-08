//! `mp2_density`, `mp2_lagrangian` and `mp2_response` as steps on a card
//! (tier 4): what the steps add to `fb-mp2`'s code. The method's numbers
//! against PySCF and the host's dense formulas are `fb-mp2`'s
//! `tests/mp2_density_device.rs`, on committed orbitals and z (#2884);
//! here are the two cases whose subject is the steps':
//!
//! - **The round trip** through the three steps' files
//!   (`docs/step_files.md`, "The round-trip tests"), every array bitwise.
//! - **`[eri] fp32_copy` reaching the Z-vector's solve**: the step's first
//!   sweeps make fp32 J/K passes, then restart from z and finish in fp64
//!   (`docs/mp2_gradient.md`, "The Z-vector"), and the relaxed density and
//!   the true residual meet the fp64 solve's bars.
//!
//! Each case builds the graph itself, the chain to the SCF, `mp2_pairs`,
//! `mp2` and the three, under `calculation = "mp2_gradient"`, which sizes
//! the ERI buffer for them. The SCF is loaded from water's committed run
//! directory, `h2o_skew_ccpvdz` (`common::loaded`), converged to 1e-12 Eh
//! and a commutator of 1e-10, whose geometry is the gradient reference's
//! skew one.
//!
//! **The bars, by analysis, one run** (`docs/mp2_gradient.md`, "The
//! bars"; the `fb-mp2` case's header derives each):
//!
//! - **The relaxed density in the AO basis against PySCF's, 1e-8** on its
//!   largest element, the step's `P_AO`; PySCF's from
//!   `data/mp2_gradient.json` (`data/mp2_gradient_reference.py`).
//! - **The Z-vector's true residual `‖M z − ℓ‖`, 1e-9**: ten times
//!   `[mp2] response_tolerance`'s default, for the recurrence's drift.
//! - **The relaxed density in the MO basis carried to the AO one against
//!   the step's `P_AO`, `2 n_ao² ε max|C|² max|P|`**.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host sums, outside any step's run; the harness waits"
)]

mod common;

use std::sync::Arc;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Calculation, Config, CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep,
    Mp2DensityStep, Mp2LagrangianStep, Mp2PairsStep, Mp2ResponseStep, Mp2Step, OrthogonalizerStep,
    OverlapStep, ScfStep, StepTable,
};
use serde_json::Value;

/// The bar on the relaxed density against PySCF's.
const DENSITY_BAR: f64 = 1e-8;
/// The bar on the Z-vector's true residual.
const RESIDUAL_BAR: f64 = 1e-9;

/// The case `name` of `data/mp2_gradient.json`.
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data("mp2_gradient.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The config over the run directory `fixture`, its SCF loaded, with
/// `frozen` orbitals out of the correlation and `calculation =
/// "mp2_gradient"`, so the ERI buffer holds the Lagrangian's passes.
fn loaded(fixture: &str, frozen: usize) -> Config {
    let mut config = common::loaded(fixture, Calculation::Mp2);
    config.mp2.as_mut().expect("[mp2] is filled in").frozen_core = Some(frozen);
    config.calculation = Some(Calculation::Mp2Gradient);
    config
}

/// The plan of `config`, a caller's: the chain to the SCF, `mp2_pairs`,
/// `mp2`, `mp2_density`, `mp2_lagrangian` and `mp2_response`, budgeted and
/// run on the card.
// FULL CHAIN: the graph of a config its caller built, each loaded from water's run directory (`loaded`).
fn ran(config: Config) -> Plan<MainBus> {
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(Mp2PairsStep)
        .add(Mp2Step)
        .add(Mp2DensityStep)
        .add(Mp2LagrangianStep)
        .add(Mp2ResponseStep);
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Real).expect("setup");
    // Setup takes a fresh `output`; the run's record, which makes the
    // directory, is `run`'s, so a case that writes makes it here.
    if let Some(dir) = &bus.shared().config.output {
        std::fs::create_dir_all(dir).unwrap();
    }
    let plan = dag.build(bus).expect("the graph builds");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    plan
}

/// The orbital counts of `plan`: `(n_ao, n_aux, frozen, n_act, n_vir)`.
fn counts(plan: &Plan<MainBus>) -> (usize, usize, usize, usize, usize) {
    let shared = plan.bus().shared();
    let d = &shared.dims;
    let frozen = shared.config.mp2.as_ref().unwrap().frozen(d);
    (
        d.n_ao,
        d.eri.n_aux,
        frozen,
        d.n_beta - frozen,
        d.n_ao - d.n_beta,
    )
}

/// `c[.., first..first + k] p c[.., first..first + k]ᵀ` added into `into`,
/// `n × n`: a `k × k` block of a density carried to the AO basis.
fn add_block(n: usize, c: &[f64], first: usize, k: usize, p: &[f64], into: &mut [f64]) {
    let c = &c[n * first..n * (first + k)];
    let mut half = vec![0.0; n * k];
    for q in 0..k {
        for r in 0..k {
            for m in 0..n {
                half[m + n * q] += c[m + n * r] * p[r + k * q];
            }
        }
    }
    for nn in 0..n {
        for q in 0..k {
            for m in 0..n {
                into[m + n * nn] += half[m + n * q] * c[nn + n * q];
            }
        }
    }
}

/// The three steps through their files (`docs/step_files.md`, "The round-trip
/// tests"), by hand, since no `calculation` plans them for
/// `common::round_trip`: a run writing them, then a plan loading the SCF
/// and the three steps from that directory, every array of the three
/// `Output`s bitwise, the response's record with them, and each file
/// written again as read.
// FULL CHAIN: a round trip runs the chain it writes, the SCF among its files.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_steps_round_trip_through_their_files() {
    let _card = common::hold_the_card();
    let files = [
        "mp2_gamma.npy",
        "mp2_density_occupied.npy",
        "mp2_density_virtual.npy",
        "mp2_lagrangian.npy",
        "mp2_unrelaxed_occupied.npy",
        "mp2_unrelaxed_density.npy",
        "mp2_unrelaxed_response.npy",
        "mp2_y_oo.npy",
        "mp2_y_ov.npy",
        "mp2_y_vv.npy",
        "mp2_response.json",
        "mp2_z_vector.npy",
        "mp2_relaxed_density.npy",
        "mp2_energy_weighted_density.npy",
    ];
    let table = |load| {
        Some(StepTable {
            load,
            write: Some(true),
        })
    };
    let config = |load: bool, dir: &str| {
        let mut config = loaded("h2o_skew_ccpvdz", 1);
        let out = common::fresh_output(dir);
        config.output = Some(out.clone());
        (config.mp2_density, config.mp2_lagrangian) = (table(load), table(load));
        config.mp2_response = table(load);
        (config, out)
    };
    let (first, ran_dir) = config(false, "mp2_density_device_ran");
    let wrote = ran(first);
    for file in files {
        assert!(ran_dir.join(file).is_file(), "{file} is written");
    }
    // The SCF's files are in the run's directory too: one `input` for all.
    let (mut second, loaded_dir) = config(true, "mp2_density_device_loaded");
    second.input = Some(ran_dir.clone());
    let read = ran(second);
    for file in files {
        assert_eq!(
            std::fs::read(loaded_dir.join(file)).unwrap(),
            std::fs::read(ran_dir.join(file)).unwrap(),
            "the loaded step writes {file}'s bytes as read"
        );
    }
    let bits = |a: &[f64]| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (a, b) = (wrote.output(Mp2DensityStep), read.output(Mp2DensityStep));
    assert_eq!(bits(b.gamma()), bits(a.gamma()), "Γ");
    assert_eq!(bits(b.p_ij()), bits(a.p_ij()), "P_ij");
    assert_eq!(bits(b.p_ab()), bits(a.p_ab()), "P_ab");
    let (a, b) = (
        wrote.output(Mp2LagrangianStep),
        read.output(Mp2LagrangianStep),
    );
    assert_eq!(bits(b.lagrangian()), bits(a.lagrangian()), "ℓ");
    assert_eq!(bits(b.p_occupied()), bits(a.p_occupied()), "P⁰'s block");
    assert_eq!(bits(b.p_ao()), bits(a.p_ao()), "P⁰_AO");
    assert_eq!(bits(b.g_ao()), bits(a.g_ao()), "G");
    assert_eq!(bits(b.y_oo()), bits(a.y_oo()), "Y^oo");
    assert_eq!(bits(b.y_ov()), bits(a.y_ov()), "Y^ov");
    assert_eq!(bits(b.y_vv()), bits(a.y_vv()), "Y^vv");
    let (a, b) = (wrote.output(Mp2ResponseStep), read.output(Mp2ResponseStep));
    assert_eq!(bits(b.z()), bits(a.z()), "z");
    assert_eq!(bits(b.p_mo()), bits(a.p_mo()), "P in the MO basis");
    assert_eq!(bits(b.p_ao()), bits(a.p_ao()), "P_AO");
    assert_eq!(bits(b.w_ao()), bits(a.w_ao()), "W");
    assert_eq!(b.residual().to_bits(), a.residual().to_bits(), "residual");
    assert_eq!(b.sweeps(), a.sweeps(), "sweeps");
    assert!(a.sweeps() >= 1, "the run solved");
}

/// The plan's response against the reference case `name`: the relaxed
/// density in the AO basis within [`DENSITY_BAR`] of PySCF's, the
/// Z-vector's true residual within [`RESIDUAL_BAR`] in at least one sweep,
/// z the occupied-virtual block of the relaxed density in the MO basis,
/// and that density carried to the AO basis the step's `P_AO` (the
/// header's bar).
fn check_relaxed(name: &str, plan: &Plan<MainBus>) {
    let case = case(name);
    let (n, _, frozen, a, v) = counts(plan);
    let o = frozen + a;
    assert_eq!(
        frozen as u64,
        case["frozen"].as_u64().unwrap(),
        "{name}: frozen"
    );
    let scf = plan.output(ScfStep);
    let c = &scf.c()[..n * n];
    let out = plan.output(Mp2ResponseStep);

    let mut reference = vec![0.0; n * n];
    let file = common::data(case["relaxed"].as_str().unwrap());
    fb_io::npy::read_npy_into(&file, &[n, n], &mut reference).unwrap();
    let off = common::max_abs_difference(out.p_ao(), &reference);
    println!(
        "{name}: the relaxed density, largest {:.3e}, {off:.2e} off PySCF's; max |z| {:.3e}, {} \
         sweeps, true residual {:.2e}",
        common::max_abs(&reference),
        common::max_abs(out.z()),
        out.sweeps(),
        out.residual()
    );
    assert!(out.p_ao().iter().all(|x| x.is_finite()), "{name}: finite");
    assert!(off <= DENSITY_BAR, "{name}: the relaxed density, {off:e}");
    assert!(out.sweeps() >= 1, "{name}: the solve takes a sweep");
    assert!(
        out.residual() <= RESIDUAL_BAR,
        "{name}: the true residual {:e}",
        out.residual()
    );

    // The MO basis's copy: z in both blocks, and C P Cᵀ the AO one.
    let p_mo = out.p_mo();
    assert_eq!(
        (out.z().len(), p_mo.len()),
        (v * o, n * n),
        "{name}: shapes"
    );
    for i in 0..o {
        for b in 0..v {
            let z = out.z()[b + v * i];
            assert_eq!(p_mo[o + b + n * i].to_bits(), z.to_bits(), "{name}: z_ai");
            assert_eq!(p_mo[i + n * (o + b)].to_bits(), z.to_bits(), "{name}: z_ia");
        }
    }
    let mut carried = vec![0.0; n * n];
    add_block(n, c, 0, n, p_mo, &mut carried);
    let bar =
        2.0 * (n * n) as f64 * f64::EPSILON * common::max_abs(c).powi(2) * common::max_abs(p_mo);
    let off = common::max_abs_difference(&carried, out.p_ao());
    println!("{name}: C P Cᵀ from the MO basis, {off:.2e} off P_AO, bar {bar:.2e}");
    assert!(off <= bar, "{name}: the MO basis's density, {off:e}");
}

/// Water, every electron correlated, with `[eri] fp32_copy`: the Z-vector's
/// first sweeps make fp32 J/K passes, then restart from z and finish in
/// fp64 (`docs/mp2_gradient.md`, "The Z-vector"), and the relaxed density
/// and the true residual meet the fp64 solve's bars, 1e-8 and 1e-9: what
/// the solve stops on and the residual it returns are the fp64
/// recurrence's from the restart.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_relaxed_density_with_fp32_early_sweeps_matches_pyscf() {
    let _card = common::hold_the_card();
    let mut config = loaded("h2o_skew_ccpvdz", 0);
    config.eri.as_mut().expect("[eri] is filled in").fp32_copy = true;
    let plan = ran(config);
    let fp32 = plan.output(Mp2ResponseStep).fp32_sweeps();
    println!("water: {fp32} fp32 sweeps");
    assert!(fp32 >= 1, "the first sweeps are fp32");
    check_relaxed("h2o_ccpvdz", &plan);
}
