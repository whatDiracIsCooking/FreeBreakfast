//! `casscf_df_hessian` on a card (tier 4, `docs/casscf_hessian.md`,
//! "The bars"): the stretched water of `fb-mcscf`'s `casscf_hessian.json`,
//! 6-31G / cc-pVDZ-JKFIT CAS(4,4) state-specific, through the steps from
//! the run's own RHF, the CASSCF started from the fixture's orbitals and
//! CI (`[casscf] start = "input"`), in a plan built by hand: no table
//! plans the step yet.
//!
//! - **E_xy against the fixture's `exy`**: the step's seven device pieces
//!   summed with the host's one-electron terms at D (`Σ D (T + V)^xy`), its
//!   overlap term at W (`−Σ W S^xy`), the metric's at W_PQ and V_nn^xy,
//!   each by the host function `one_electron_hessian` and `fb-mcscf`'s
//!   test use, within 1e-7 hartree/bohr²: the run re-converges the
//!   CASSCF to its own `conv_tol_grad`, so the fixture's 1e-8 of the
//!   pieces at its own orbitals loosens to the loop's first-order bar (the
//!   CASSCF Hessian's, `docs/casscf_hessian.md`, "The bars").
//! - **A run of one atom at a time gives a run of all**: the same chain at
//!   the plan's least `[eri] mem_per_gpu`, where the derivative's runs are
//!   of one atom, the CASSCF loaded from the first run's files (`[casscf]
//!   load`, so both are at one solution), against the default's one run of
//!   every atom, every piece and stack within 1e-10 of its largest
//!   element: the J/K derivative's summation order is all that differs.
//! - **Its round trip** (`docs/step_files.md`, "The round-trip tests"), by
//!   hand, since no table plans the step for `common::round_trip`: the
//!   first run writes the step's files, a third plan loads the step and
//!   the CASSCF from them, and every array of the loaded `Output` is the
//!   writer's bitwise. Nothing reads the step yet, so there is no
//!   downstream product.
//!
//! It is its family's only case, so no slow case: one run of three plans.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs, plans and host sums, outside any step's body; the harness waits"
)]

mod common;

use std::path::Path;
use std::sync::Arc;

use fb_basis::molecule::nuclear_repulsion_hessian;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_steps::{
    CasscfDfHessianStep, CasscfStep, Config, CoreHamiltonianStep, EriStep, GuessStep,
    HessianShellStep, MainBus, MetricStep, OrthogonalizerStep, OverlapStep, ScfStep,
};

/// E_xy against the fixture's, hartree/bohr².
const EXY_BAR: f64 = 1e-7;
/// A run of one atom against one of all, of each array's largest.
const RUNS_BAR: f64 = 1e-10;
/// `[casscf] conv_tol_grad`.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The fixture's case.
const CASE: &str = "h2o_631g";

/// `fb-mcscf`'s test data file `file`'s path.
fn mcscf_data(file: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(file)
}

/// The fixture's case.
fn case() -> serde_json::Value {
    let text = std::fs::read_to_string(mcscf_data("casscf_hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == CASE)
        .expect("the case")
        .clone();
    assert_eq!(case["weights"], serde_json::json!([1.0]));
    case
}

/// How a run of the chain meets the first run's directory.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The first: the CASSCF from the fixture's start, the step written.
    Write,
    /// The CASSCF loaded from the first run's files, the step computed.
    Again,
    /// The CASSCF and the step loaded from them.
    Load,
}

/// The case's config at `[eri]`'s further keys `eri`, meeting the first
/// run's directory `output` by `mode`; the CASSCF's start the fixture's
/// orbitals, in the tree's AO order, and CI.
// FULL CHAIN: the fixture's stretched water has no committed run directory;
// its CASSCF starts from the fixture's orbitals and CI.
fn config(case: &serde_json::Value, eri: &str, (output, mode): (&Path, Mode)) -> Config {
    let reference = serde_json::json!({
        "name": CASE,
        "atoms": case["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_hessian_");
    let read = |key: &str| {
        let file = case["arrays"][key].as_str().unwrap();
        fb_io::npy::read_npy(&mcscf_data(file)).unwrap()
    };
    let (c, ci) = (read("c"), read("ci"));
    let n = c.shape[0];
    // The tree keeps the BSE document's shells, PySCF sorts each atom's by
    // l: 6-31G O is 1s 2s 2p 3s 3p here, 1s 2s 3s 2p 3p there.
    let tree = [0, 1, 3, 4, 5, 2, 6, 7, 8, 9, 10, 11, 12];
    assert_eq!(n, tree.len(), "6-31G water's AOs");
    let mut start = vec![0.0; n * n];
    for (to, &from) in tree.iter().enumerate() {
        for k in 0..n {
            start[to + n * k] = c.data[from + n * k];
        }
    }
    let start_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("casscf_hessian_start");
    std::fs::create_dir_all(&start_dir).unwrap();
    fb_io::npy::write_npy(&start_dir.join("casscf_orbitals.npy"), &[n, n], &start).unwrap();
    fb_io::npy::write_npy(&start_dir.join("casscf_ci.npy"), &ci.shape, &ci.data).unwrap();
    let (input, output, start) = match mode {
        Mode::Write => (start_dir, Some(output.to_path_buf()), "start = \"input\""),
        _ => (output.to_path_buf(), None, "load = true"),
    };
    config.input = Some(input);
    config.output = output;
    let files = match mode {
        Mode::Write => "write = true\n",
        Mode::Again => "",
        Mode::Load => "load = true\n",
    };
    config.set_table("casscf_df_hessian", files).unwrap();
    let casscf = format!(
        "ncas = 4\nnelecas = 4\n{start}\nconv_tol = 1e-12\nconv_tol_grad = {CONV_TOL_GRAD:e}\n"
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    if !eri.is_empty() {
        let aux = "aux_basis = \"cc-pvdz-jkfit\"\n";
        config.set_table("eri", &format!("{aux}{eri}")).unwrap();
    }
    config
}

/// The chain to `casscf_df_hessian`, by hand, budgeted on `backing`.
// FULL CHAIN: the fixture's stretched water has no committed run directory;
// its CASSCF starts from the fixture's orbitals and CI.
fn budgeted(config: Config, backing: Backing) -> Result<(Plan<MainBus>, Executor)> {
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(HessianShellStep)
        .add(CasscfDfHessianStep);
    let bus: Arc<MainBus> = MainBus::setup(config, backing)?;
    // The run's record, which makes the output directory, is `run`'s.
    if let (Some(dir), Backing::Real) = (&bus.shared().config.output, backing) {
        std::fs::create_dir_all(dir).unwrap();
    }
    let plan = dag.build(bus)?;
    plan.budget(&executor)?;
    Ok((plan, executor))
}

/// The plan's least `[eri] mem_per_gpu`, from the refusals' sizes on a
/// dry budget.
fn least(case: &serde_json::Value, loaded: &Path) -> u64 {
    let mut limit = 1;
    for _ in 0..4 {
        let eri = format!("mem_per_gpu = {limit}\n");
        let Err(error) = budgeted(config(case, &eri, (loaded, Mode::Again)), Backing::Dry) else {
            return limit;
        };
        let text = error.to_string();
        let words: Vec<&str> = text.split_whitespace().collect();
        limit = (words.windows(2))
            .filter(|w| w[1].starts_with("bytes"))
            .filter_map(|w| w[0].parse::<u64>().ok())
            .max()
            .unwrap_or_else(|| panic!("a size in {error}"));
    }
    panic!("no least within four refusals: {limit}")
}

/// Every array of the step's `Output`, named.
type Arrays = Vec<(String, Vec<f64>)>;

/// The run's pieces and stacks, each named, and the run's width.
fn ran(config: Config) -> (Arrays, usize, Plan<MainBus>) {
    let (plan, executor) = budgeted(config, Backing::Real).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    let out = plan.output(CasscfDfHessianStep);
    let mut arrays: Vec<(String, Vec<f64>)> = (out.terms())
        .map(|(name, t)| (name.to_owned(), t.to_vec()))
        .collect();
    for (name, a) in [
        ("w_pq", out.w()),
        ("d", out.d()),
        ("energy_weighted", out.energy_weighted()),
        ("fock_x", out.fock()),
        ("rhs_orbital", out.rhs_orbital()),
        ("rhs_ci", out.rhs_ci()),
        ("hamiltonian", out.hamiltonian()),
    ] {
        arrays.push((name.to_owned(), a.to_vec()));
    }
    let atoms = out.atoms();
    drop(out);
    (arrays, atoms, plan)
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

fn gap(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths");
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// Both checks of the module's list, over two runs.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stretched_waters_exy_matches_the_fixture_in_runs_of_any_width() {
    let _card = common::hold_the_card();
    let case = case();
    let first = common::fresh_output("casscf_hessian_first");
    let (whole, atoms, plan) = ran(config(&case, "", (&first, Mode::Write)));
    let shared = plan.bus().shared();
    let n3 = 3 * shared.dims.n_atom;
    assert_eq!(atoms, shared.dims.n_atom, "unset, one run of every atom");
    let get = |name: &str| &whole.iter().find(|(n, _)| n == name).unwrap().1;
    let aux = shared.aux.as_ref().unwrap();
    let charges = point_charges(&shared.molecule);
    let (d, w) = (get("d"), get("energy_weighted"));
    let host = [
        kinetic_hessian(&shared.basis, d),
        potential_en_hessian(&shared.basis, &charges, d),
        overlap_hessian(&shared.basis, w)
            .iter()
            .map(|v| -v)
            .collect(),
        metric_hessian(aux, get("w_pq")),
        nuclear_repulsion_hessian(&shared.molecule),
    ];
    let exy: Vec<f64> = (0..n3 * n3)
        .map(|at| {
            let device: f64 = (whole.iter().take(7)).map(|(_, t)| t[at]).sum();
            device + host.iter().map(|h| h[at]).sum::<f64>()
        })
        .collect();
    let file = case["roots"][0]["arrays"]["exy"].as_str().unwrap();
    let fixture = fb_io::npy::read_npy(&mcscf_data(file)).unwrap().data;
    // The fixture's (x, y) at x + n3 y; ours at x n3 + y.
    let want: Vec<f64> = (0..n3 * n3)
        .map(|at| fixture[at / n3 + n3 * (at % n3)])
        .collect();
    let off = gap(&exy, &want);
    println!(
        "E_xy: {off:.3e} of max {:.4e} hartree/bohr² (bar {EXY_BAR:.0e})",
        largest(&want)
    );
    assert!(off <= EXY_BAR, "E_xy is off by {off:e}");
    drop(plan);

    let least = least(&case, &first);
    let eri = format!("mem_per_gpu = {least}\n");
    let (ones, atoms, _) = ran(config(&case, &eri, (&first, Mode::Again)));
    assert_eq!(
        atoms, 1,
        "at the least [eri] mem_per_gpu = {least}, runs of one atom"
    );
    for ((name, a), (_, b)) in whole.iter().zip(&ones) {
        let (off, top) = (gap(a, b), largest(a));
        println!("{name}: runs of one off by {off:.3e} of max {top:.4e}");
        assert!(off <= RUNS_BAR * top, "{name}: runs of one off by {off:e}");
    }

    // The round trip: the step loaded beside the CASSCF from the first
    // run's files.
    let (loaded, _, _) = ran(config(&case, "", (&first, Mode::Load)));
    for ((name, a), (_, b)) in whole.iter().zip(&loaded) {
        let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(
            same && a.len() == b.len(),
            "{name}: the loaded array is the writer's"
        );
    }
}
