//! The CASSCF Hessian's steps on a card (tier 4, `docs/casscf_hessian.md`,
//! "The bars"): the stretched water of `fb-mcscf`'s `casscf_hessian.json`,
//! 6-31G / cc-pVDZ-JKFIT CAS(4,4) state-specific, through the steps from
//! the run's own RHF, the CASSCF started from the fixture's orbitals and
//! CI (`[casscf] start = "input"`), and H₂CO CAS(4,3) cc-pVDZ along the
//! committed direction of `casscf_hessian_directional.json`.
//!
//! - **E_xy against the fixture's `exy`**, `DfHessian<Casscf>` in a plan
//!   built by hand: the step's seven device pieces summed with the host's
//!   one-electron terms at D (`Σ D (T + V)^xy`), its overlap term at W
//!   (`−Σ W S^xy`), the metric's at W_PQ and V_nn^xy, each by the host
//!   function `one_electron_hessian` and `fb-mcscf`'s test use, within
//!   1e-7 hartree/bohr²: the run re-converges the CASSCF to its own
//!   `conv_tol_grad`, so the fixture's 1e-8 of the pieces at its own
//!   orbitals loosens to the loop's first-order bar (the CASSCF Hessian's,
//!   `docs/casscf_hessian.md`, "The bars").
//! - **A run at the least gives a run of all**: the same chain at the
//!   plan's least `[eri] mem_per_gpu`, where the derivative's runs are the
//!   widest whose J/K run fits within it (`DfHessian<Casscf>`'s `atoms`),
//!   the CASSCF loaded from the first run's files (`[casscf] load`, so
//!   both are at one solution), against the default's one run of every
//!   atom, every piece and stack within 1e-10 of its largest element: the
//!   J/K derivative's summation order is all that differs. Another tenant
//!   may set the least above a run of one atom's, so the width is not
//!   asserted to be one; `fb-mcscf`'s `casscf_hessian_roots_device` holds
//!   a run of one atom.
//! - **`DfHessian<Casscf>`'s round trip** (`docs/step_files.md`, "The
//!   round-trip tests"), by hand in that plan: the first run writes the
//!   step's files, a third plan loads the step and the CASSCF from them,
//!   and every array of the loaded `Output` is the writer's bitwise.
//! - **The total against the fixture's `hessian`**, `[hessian]` beside
//!   `[casscf]` through `plan`: within 1e-7 hartree/bohr², the response
//!   against `response` within 1e-7, the asymmetry before symmetrizing
//!   under 1e-8 and the sum over the atoms per axis under 1e-7 (the CP
//!   residuals' and the loop's convergence through the first-order form),
//!   and every CP column's unreduced residual under `[casscf]
//!   response_tolerance` ("The bound on the response tolerance"); the
//!   rigid-body eigenvalues are not gated, the water not at a minimum.
//!   Its round trip: a second run loads the CASSCF and the three steps
//!   from the first's files, and the loaded response's and Hessian's
//!   `Output`s are the writer's bitwise.
//! - **A state average's root through the steps**, (0.4, 0.4, 0.2)'s
//!   root 0, `[hessian] root` beside `[casscf]` through `plan`, which
//!   plans `casscf_response`: the state-averaged Hessian's one chain run,
//!   the total against `hessian` within 1e-7 hartree/bohr² and against
//!   `relaxed_fd` within 1e-6, the asymmetry under 1e-8, the sum rule under
//!   1e-7, every CP column's unreduced residual under the response
//!   tolerance, the field block the sum of its five terms and the dipole
//!   derivative against `casscf_dipole_derivative.json`'s
//!   `h2o_631g_sa3_mixed`. Every average's roots, this one's among them
//!   since its case carries z, are `fb-mcscf`'s
//!   `casscf_hessian_roots_device`, composed from the three steps' crate
//!   functions at the fixture's orbitals, roots and z.
//! - **The dipole derivative of one root** (`docs/casscf_hessian.md`,
//!   "The dipole derivative"), on the stretched water's run above: the
//!   field's F^\[F\] against h^F γ at the run's orbitals and
//!   `DfHessian<Casscf>`'s D within 1e-12 of its largest element; the
//!   relaxed dipole at that D against `casscf_dipole_relaxed.json`'s
//!   within twice its error estimate plus 1e-7 e; λ^F's unreduced
//!   residuals under the response tolerance; for every (x, c) the field
//!   second and first, G^x·λ^F and G^F·λ^x, within ‖λ^x‖ ‖r^F‖ + ‖λ^F‖
//!   ‖r^x‖ plus 1e-12 of the larger; and the dipole derivative against
//!   `casscf_dipole_derivative.json`'s `h2o_631g` within twice each
//!   element's recorded error estimate plus 1e-7 e, its sum over the
//!   atoms per axis under 1e-7 e; its round trip with the steps'. H₂CO's
//!   state-specific case checks the same against `h2co_ccpvdz`, slow.
//! - **The IR intensities of one root** (`docs/casscf_hessian.md`,
//!   "Intensities"), on the stretched water's run above: an intensity a
//!   frequency, each within 0.1 km/mol of `casscf_dipole_derivative.json`'s
//!   `h2o_631g` `harmonic.intensities` (`docs/hessian.md`'s intensities
//!   bar: the dipole derivative's error and the modes' turn by the
//!   Hessian's 1e-7), and a loaded step's, formed again from the
//!   `dipole_derivative` it read, bitwise the writer's.
//! - **H₂CO's H·d**, slow: CAS(4,3) from the file's orbitals and CI,
//!   state-specific and both roots of SA-2 (an equal pair), against the
//!   committed difference of PySCF's gradient within twice its recorded
//!   error estimate plus 1e-7, the two codes' solves, and every CP
//!   column's unreduced residual under the response tolerance;
//!   `the_stretched_waters_hessian_matches_the_fixture` and the equal
//!   pairs' water are its fast representatives.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs, plans and host sums, outside any step's body; the harness waits"
)]

use crate::common;

use std::path::Path;
use std::sync::Arc;

use fb_basis::molecule::nuclear_repulsion_hessian;
use fb_core::error_handling::Result;
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Backing, widest};
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use std::marker::PhantomData;

use fb_core::primitives::max_abs;
use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfStep, Config, CoreHamiltonianStep, DfHessian, EriStep,
    GuessStep, Hessian, HessianShellStep, MainBus, MetricStep, OrthogonalizerStep, OverlapStep,
    ScfStep,
};

/// E_xy against the fixture's, hartree/bohr².
const EXY_BAR: f64 = 1e-7;
/// A run at the least against one of all, of each array's largest.
const RUNS_BAR: f64 = 1e-10;
/// The total and the response against the fixture's, hartree/bohr².
const TOTAL_BAR: f64 = 1e-7;
/// The asymmetry before symmetrizing, hartree/bohr².
const ASYMMETRY_BAR: f64 = 1e-8;
/// The sum over the atoms per axis, hartree/bohr².
const SUM_RULE_BAR: f64 = 1e-7;
/// `[casscf] response_tolerance`'s default.
const RESPONSE_TOLERANCE: f64 = 1e-10;
/// The two codes' solves, beside the difference's error, hartree/bohr².
const DIRECTIONAL_BAR: f64 = 1e-7;
/// A root's energy against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-8;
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
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the reference took.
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
    config.set_table("df_hessian", files).unwrap();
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

/// The chain to `DfHessian<Casscf>`, by hand, budgeted on `backing`.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the reference took.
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
        .add(DfHessian::<Casscf>(PhantomData));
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
    let out = plan.output(DfHessian::<Casscf>(PhantomData));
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
        ("field_connection", out.field_connection()),
    ] {
        arrays.push((name.to_owned(), a.to_vec()));
    }
    let atoms = out.atoms();
    drop(out);
    (arrays, atoms, plan)
}

fn gap(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths");
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// Both checks of the module's list, over two runs.
///
/// Slow: `the_stretched_waters_hessian_matches_the_fixture` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stretched_waters_exy_matches_the_fixture_in_runs_of_any_width() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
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
        max_abs(&want)
    );
    assert!(off <= EXY_BAR, "E_xy is off by {off:e}");
    drop(plan);

    let least = least(&case, &first);
    let eri = format!("mem_per_gpu = {least}\n");
    let (runs, atoms, plan) = ran(config(&case, &eri, (&first, Mode::Again)));
    let shared = plan.bus().shared();
    let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    // One root: the derivative J/K's run alone sets the width, at two
    // columns, its stacks' `3 s n_ao²` a 32-bit extent.
    let admissible: Vec<usize> = (1..=dims.n_atom)
        .filter(|&s| i32::try_from(3 * s * dims.n_ao * dims.n_ao).is_ok())
        .collect();
    let fits = widest(&admissible, (least, least), |s| {
        EriManager::jk_derivative_least(&dims.eri, aux, 2, s)
    });
    println!("at the least [eri] mem_per_gpu = {least}: runs of {atoms} atom(s)");
    assert_eq!(
        Some(atoms),
        fits,
        "at the least [eri] mem_per_gpu = {least}, the widest run that fits"
    );
    drop(plan);
    for ((name, a), (_, b)) in whole.iter().zip(&runs) {
        let (off, top) = (gap(a, b), max_abs(a));
        println!("{name}: runs of {atoms} off by {off:.3e} of max {top:.4e}");
        assert!(
            off <= RUNS_BAR * top,
            "{name}: runs of {atoms} off by {off:e}"
        );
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

/// The fixture's root-0 array `key`, `3 n_atom × 3 n_atom` at `(x, y)`
/// `x + n3 y`, read at ours, `x n3 + y`.
fn fixture_square(case: &serde_json::Value, key: &str, n3: usize) -> Vec<f64> {
    let file = case["roots"][0]["arrays"][key].as_str().unwrap();
    let fixture = fb_io::npy::read_npy(&mcscf_data(file)).unwrap().data;
    (0..n3 * n3)
        .map(|at| fixture[at / n3 + n3 * (at % n3)])
        .collect()
}

/// The response's and the Hessian's `Output`s, every array and record of
/// them, named, as a round trip compares them.
fn hessian_arrays(plan: &Plan<MainBus>) -> Arrays {
    let response = plan.output(CasscfHessianResponseStep);
    let hessian = plan.output(Hessian::<Casscf>(PhantomData));
    let (orbital, ci, _) = response.lambda();
    let products: Vec<f64> = response.products().iter().map(|&p| p as f64).collect();
    let (energy, norm) = hessian.casscf().expect("the CASSCF's record").energy();
    Vec::from([
        ("lambda_orbital".to_owned(), orbital.to_vec()),
        ("lambda_ci".to_owned(), ci.to_vec()),
        ("response".to_owned(), response.response().to_vec()),
        ("field".to_owned(), response.field().to_vec()),
        (
            "dipole_derivative".to_owned(),
            hessian.dipole_derivative().to_vec(),
        ),
        ("intensities".to_owned(), hessian.intensities().to_vec()),
        ("products".to_owned(), products),
        ("residuals".to_owned(), response.residuals().to_vec()),
        ("rho".to_owned(), Vec::from([response.rho()])),
        ("total".to_owned(), hessian.total().to_vec()),
        (
            "checks".to_owned(),
            Vec::from([hessian.asymmetry(), hessian.sum_rule(), energy, norm]),
        ),
    ])
}

/// The rest of the module's list: `[hessian]` beside `[casscf]` against
/// the fixture, then its round trip.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the reference took.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stretched_waters_hessian_matches_the_fixture() {
    let _card = common::hold_the_card();
    let case = case();
    let first = common::fresh_output("casscf_hessian_total");
    let mut writing = config(&case, "", (&first, Mode::Write));
    writing.set_table("hessian", "").unwrap();
    writing
        .set_table("casscf_hessian_response", "write = true\n")
        .unwrap();
    let run = fb_steps::run(writing, Backing::Real).expect("the run");
    let plan = &run.plan;
    let n3 = 3 * plan.bus().shared().dims.n_atom;
    let (response, hessian) = (
        plan.output(CasscfHessianResponseStep),
        plan.output(Hessian::<Casscf>(PhantomData)),
    );
    println!(
        "CP: {} columns in batches of {}, products {:?}, residuals {:?}, ρ {:.3e}",
        response.products().len(),
        response.columns(),
        response.products(),
        response.residuals(),
        response.rho()
    );
    for (name, got, want) in [
        (
            "response",
            response.response(),
            fixture_square(&case, "response", n3),
        ),
        (
            "hessian",
            hessian.total(),
            fixture_square(&case, "hessian", n3),
        ),
    ] {
        let off = gap(got, &want);
        println!(
            "{name}: {off:.3e} of max {:.4e} hartree/bohr² (bar {TOTAL_BAR:.0e})",
            max_abs(&want)
        );
        assert!(off <= TOTAL_BAR, "{name} is off by {off:e}");
    }
    let (asymmetry, sum_rule) = (hessian.asymmetry(), hessian.sum_rule());
    println!("asymmetry {asymmetry:.3e}, sum rule {sum_rule:.3e}");
    assert!(asymmetry < ASYMMETRY_BAR, "asymmetry {asymmetry:e}");
    assert!(sum_rule < SUM_RULE_BAR, "sum rule {sum_rule:e}");
    for (x, r) in response.residuals().iter().enumerate() {
        assert!(*r < RESPONSE_TOLERANCE, "column {x}: residual {r:e}");
    }
    println!("frequencies {:?} cm⁻¹", hessian.frequencies());
    let df = plan.output(DfHessian::<Casscf>(PhantomData));
    field_matches_its_definitions(plan, &first, (&df, &response));
    dipole_derivative_matches(CASE, 0, hessian.dipole_derivative());
    intensities_match(CASE, hessian.frequencies(), hessian.intensities());
    drop((response, hessian, df));
    let wrote = hessian_arrays(plan);
    drop(run);

    // The round trip: the CASSCF and the three steps loaded from the first
    // run's files.
    let mut loading = config(&case, "", (&first, Mode::Load));
    for table in ["casscf_hessian_response", "hessian"] {
        loading.set_table(table, "load = true\n").unwrap();
    }
    let run = fb_steps::run(loading, Backing::Real).expect("the loading run");
    for step in ["casscf", "df_hessian", "casscf_hessian_response", "hessian"] {
        assert!(run.loaded(step), "{step} loaded");
    }
    for ((name, a), (_, b)) in wrote.iter().zip(&hessian_arrays(&run.plan)) {
        let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(
            same && a.len() == b.len(),
            "{name}: the loaded array is the writer's"
        );
    }
}

/// H₂CO's state-specific H·d against the committed difference (the
/// module's list), slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_hessian_along_the_direction_matches_pyscfs_difference() {
    if fast_tests() {
        return;
    }
    formaldehyde_along_the_direction("h2co_ccpvdz", 0);
}

/// H₂CO SA-2's both roots, an equal pair, H·d against the committed
/// difference (the module's list), slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_hessian_along_the_direction_matches_pyscfs_difference() {
    if fast_tests() {
        return;
    }
    formaldehyde_along_the_direction("h2co_ccpvdz_sa2", 0);
    formaldehyde_along_the_direction("h2co_ccpvdz_sa2", 1);
}

/// The file's case `name`'s root `root`: H·d against the committed
/// difference within twice its error estimate plus 1e-7, the root's
/// energy against the file's and every CP column's unreduced residual
/// under the response tolerance.
// FULL CHAIN: a warm start: the CASSCF starts from the file's orbitals
// and CI, the start the reference took.
fn formaldehyde_along_the_direction(name: &str, root: usize) {
    let _card = common::hold_the_card();
    let path = mcscf_data("casscf_hessian_directional.json");
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (file["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    let want_root = &case["roots"][root];
    let reference = serde_json::json!({
        "name": name,
        "atoms": case["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_hessian_");
    // The file's orbitals are in the tree's AO order, its CI α by β
    // row-major: `[casscf] start = "input"`'s two files as they are.
    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("casscf_hessian_{name}_start"));
    std::fs::create_dir_all(&input).unwrap();
    for (key, to) in [("c", "casscf_orbitals.npy"), ("ci", "casscf_ci.npy")] {
        let a = fb_io::npy::read_npy(&mcscf_data(case["arrays"][key].as_str().unwrap())).unwrap();
        fb_io::npy::write_npy(&input.join(to), &a.shape, &a.data).unwrap();
    }
    config.input = Some(input);
    let weights: Vec<String> = (case["weights"].as_array().unwrap().iter())
        .map(|w| format!("{}", w.as_f64().unwrap()))
        .collect();
    let average = if weights.len() > 1 {
        format!(
            "nroots = {}\nweights = [{}]\n",
            weights.len(),
            weights.join(", ")
        )
    } else {
        String::new()
    };
    let casscf = format!(
        "ncas = {}\nnelecas = {}\n{average}start = \"input\"\nconv_tol = 1e-12\n\
         conv_tol_grad = {CONV_TOL_GRAD:e}\n",
        case["ncas"], case["nelecas"]
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    let table = if weights.len() > 1 {
        format!("root = {root}\n")
    } else {
        String::new()
    };
    config.set_table("hessian", &table).unwrap();
    let run = fb_steps::run(config, Backing::Real).expect("the run");
    let hessian = run.plan.output(Hessian::<Casscf>(PhantomData));
    let (energy, _) = hessian.casscf().expect("the CASSCF's record").energy();
    let want_energy = want_root["energy"].as_f64().unwrap();
    assert!(
        (energy - want_energy).abs() < ENERGY_BAR,
        "E {energy} against the file's {want_energy}"
    );
    let flat = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect()
    };
    let (d, want) = (
        flat(&case["direction"]),
        flat(&want_root["hessian_direction"]),
    );
    let n3 = d.len();
    let h = hessian.total();
    let hd: Vec<f64> = (0..n3)
        .map(|x| (0..n3).map(|y| h[x * n3 + y] * d[y]).sum())
        .collect();
    let off = gap(&hd, &want);
    let estimate = want_root["error_estimate"].as_f64().unwrap();
    let bar = 2.0 * estimate + DIRECTIONAL_BAR;
    println!(
        "{name} root {root}: H·d {off:.3e} of max {:.4e} (bar {bar:.3e}, the estimate \
         {estimate:.1e}); asymmetry {:.2e}, sum rule {:.2e}",
        max_abs(&want),
        hessian.asymmetry(),
        hessian.sum_rule()
    );
    assert!(off <= bar, "H·d is off by {off:e}");
    dipole_derivative_matches(name, root, hessian.dipole_derivative());
    let response = run.plan.output(CasscfHessianResponseStep);
    let residual = (response.residuals().iter()).fold(0.0_f64, |l, r| l.max(*r));
    println!("{name} root {root}: the largest unreduced residual {residual:.2e}");
    for (x, r) in response.residuals().iter().enumerate() {
        assert!(*r < RESPONSE_TOLERANCE, "column {x}: residual {r:e}");
    }
}

/// The dipole derivative against the references, e: beside twice each
/// element's recorded error estimate, the two codes' solves through dipole
/// integrals of a few bohr (`docs/casscf_hessian.md`, "The bars").
const DIPOLE_BAR: f64 = 1e-7;
/// The dipole derivative's sum over the atoms per axis, less the charge
/// times the identity, e.
const DIPOLE_SUM_BAR: f64 = 1e-7;
/// F^\[F\] against h^F γ, of its largest element: one product, rounding
/// alone between them.
const FIELD_FOCK_BAR: f64 = 1e-12;

/// The bar on each IR intensity against the reference's, km/mol
/// (`docs/hessian.md`'s intensities bar: the dipole derivative's error
/// and the modes' turn by the Hessian's 1e-7).
const INTENSITY_BAR: f64 = 0.1;

/// Case `name`'s intensities against `casscf_dipole_derivative.json`'s
/// `harmonic.intensities`, an intensity a frequency, each within
/// [`INTENSITY_BAR`].
fn intensities_match(name: &str, frequencies: &[f64], got: &[f64]) {
    let case = dipole_case("casscf_dipole_derivative.json", name).expect("the case");
    let want: Vec<f64> = (case["harmonic"]["intensities"].as_array().unwrap().iter())
        .map(|i| i.as_f64().unwrap())
        .collect();
    assert_eq!(got.len(), frequencies.len(), "an intensity a frequency");
    assert_eq!(got.len(), want.len(), "{name}: an intensity a mode");
    let worst = gap(got, &want);
    println!("{name}: intensities {got:?} km/mol, {worst:.2e} off (bar {INTENSITY_BAR})");
    assert!(worst <= INTENSITY_BAR, "{name}: intensities {worst:e} off");
}

/// `file`'s case `name`, `casscf_dipole_derivative.json` or
/// `casscf_dipole_relaxed.json`, if it holds one.
fn dipole_case(file: &str, name: &str) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(mcscf_data(file)).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    (json["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .cloned()
}

/// `casscf_dipole_derivative.json`'s case `name`'s root `root`.
fn dipole_reference(name: &str, root: usize) -> serde_json::Value {
    let case = dipole_case("casscf_dipole_derivative.json", name).expect("the case");
    let at = case["roots"][root].clone();
    assert_eq!(at["root"], root, "the case's roots in order");
    at
}

/// The rows of `value`, flattened.
fn flat_rows(value: &serde_json::Value) -> Vec<f64> {
    (value.as_array().unwrap().iter())
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The module's dipole checks of case `name`'s `got`, `3 n_atom × 3`: each
/// element against the reference within twice its error estimate plus
/// 1e-7 e, and the sum over the atoms per axis, the molecule neutral,
/// under 1e-7 e.
fn dipole_derivative_matches(name: &str, root: usize, got: &[f64]) {
    let want = dipole_reference(name, root);
    let (reference, estimate) = (
        flat_rows(&want["dipole_derivative"]),
        flat_rows(&want["error_estimate"]),
    );
    assert_eq!(got.len(), reference.len(), "3 n_atom rows of three");
    let mut worst = (0.0_f64, 0.0_f64);
    for (at, ((g, w), e)) in got.iter().zip(&reference).zip(&estimate).enumerate() {
        let (off, bar) = ((g - w).abs(), 2.0 * e + DIPOLE_BAR);
        assert!(
            off <= bar,
            "{name} root {root}: dμ element {at} off by {off:e}, bar {bar:e}"
        );
        if off > worst.0 {
            worst = (off, bar);
        }
    }
    let atoms = got.len() / 9;
    let sum = (0..9)
        .map(|kc| (0..atoms).map(|a| got[9 * a + kc]).sum::<f64>().abs())
        .fold(0.0_f64, f64::max);
    println!(
        "{name} root {root}: dμ/dx off by {:.3e} at most (its bar {:.3e}), max |dμ| {:.4e}; sum \
         over atoms {sum:.2e} e",
        worst.0,
        worst.1,
        max_abs(&reference)
    );
    assert!(
        sum < DIPOLE_SUM_BAR,
        "{name} root {root}: the sum over atoms {sum:e}"
    );
}

/// The relaxed dipole Σ_A Z_A R_Ac − Σ D r_c of case `name`'s root
/// `root` at `d`, `DfHessian<Casscf>`'s D^AO, against
/// `casscf_dipole_relaxed.json`'s within twice its estimate plus 1e-7 e:
/// that E_xF takes the relaxed density.
fn relaxed_dipole_matches(plan: &Plan<MainBus>, (name, root): (&str, usize), d: &[f64]) {
    let shared = plan.bus().shared();
    let n2 = shared.dims.n_ao * shared.dims.n_ao;
    let mut r = vec![0.0; 3 * n2];
    fb_integrals_host::r_moment::moment_into(&shared.basis, [0.0; 3], 1, &mut r);
    let case = dipole_case("casscf_dipole_relaxed.json", name).expect("the case");
    let nuclear: Vec<f64> = (case["nuclear"].as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap())
        .collect();
    let at = &case["roots"][root];
    assert_eq!(at["root"], root, "the case's roots in order");
    for k in 0..3 {
        let electrons: f64 = d.iter().zip(&r[k * n2..][..n2]).map(|(d, r)| d * r).sum();
        let mu = nuclear[k] - electrons;
        let want = at["dipole"][k].as_f64().unwrap();
        let bar = 2.0 * at["error_estimate"][k].as_f64().unwrap() + DIPOLE_BAR;
        println!("{name} root {root}: μ_{k} at D {mu:.12} against {want:.12} (bar {bar:.2e})");
        assert!(
            (mu - want).abs() <= bar,
            "{name} root {root}: μ_{k} at D off by {:e}",
            mu - want
        );
    }
}

/// `op(a) op(b)` of two `n × n` column-major matrices, `t` a transpose.
fn product(n: usize, (a, ta): (&[f64], bool), (b, tb): (&[f64], bool)) -> Vec<f64> {
    let at = |m: &[f64], t: bool, i: usize, j: usize| if t { m[j + n * i] } else { m[i + n * j] };
    let mut c = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            c[i + n * j] = (0..n).map(|k| at(a, ta, i, k) * at(b, tb, k, j)).sum();
        }
    }
    c
}

/// The field's per-step checks on the stretched water's run, of the
/// `df_hessian` and response steps' outputs: F^\[F\] against h^F γ, h^F = Cᵀ r_c C and γ =
/// C⁻¹ D C⁻ᵀ at the run's orbitals (`first`'s `casscf_orbitals.npy`) and
/// `DfHessian<Casscf>`'s D, within 1e-12 of its largest; the relaxed dipole
/// Σ_A Z_A R_Ac − Σ D r_c at that D against `casscf_dipole_relaxed.json`'s
/// within twice its estimate plus 1e-7 e; λ^F's residuals under the
/// response tolerance; and for every (x, c) |G^x·λ^F − G^F·λ^x| within
/// ‖λ^x‖ ‖r^F‖ + ‖λ^F‖ ‖r^x‖ plus 1e-12 of the larger product, the two
/// slots' difference at true residuals by Cauchy–Schwarz
/// (`docs/casscf_hessian.md`, "The dipole derivative", its "Why the two
/// slots agree").
fn field_matches_its_definitions(
    plan: &Plan<MainBus>,
    first: &Path,
    (df, response): (
        &fb_steps::DfHessianOutput,
        &fb_steps::CasscfHessianResponseOutput,
    ),
) {
    let shared = plan.bus().shared();
    let (n, n3) = (shared.dims.n_ao, 3 * shared.dims.n_atom);
    let n2 = n * n;
    let c = fb_io::npy::read_npy(&first.join("casscf_orbitals.npy"))
        .unwrap()
        .data;
    assert_eq!(c.len(), n2, "C is n_ao × n_mo, square here");
    let s = common::unpack(&fb_integrals_host::s_overlap::overlap(&shared.basis), n);
    let d = df.d();
    let mut r = vec![0.0; 3 * n2];
    fb_integrals_host::r_moment::moment_into(&shared.basis, [0.0; 3], 1, &mut r);
    let sc = product(n, (&s, false), (&c, false));
    // The run's C is orthonormal to about 1e-10 alone, so γ is C⁻¹ D C⁻ᵀ,
    // C⁻¹ = M⁻¹ Cᵀ S with M = Cᵀ S C, M⁻¹ = 2 − M to O(|M − 1|²): Cᵀ S D
    // S C would carry M's defect into γ at 1e-10, past the bar.
    let csc = product(n, (&c, true), (&sc, false));
    let identity = |at: usize| if at.is_multiple_of(n + 1) { 1.0 } else { 0.0 };
    let ortho = (0..n2)
        .map(|at| (csc[at] - identity(at)).abs())
        .fold(0.0_f64, f64::max);
    let inverse: Vec<f64> = (0..n2).map(|at| 2.0 * identity(at) - csc[at]).collect();
    let left = product(n, (&inverse, false), (&sc, true));
    let gamma = product(
        n,
        (&left, false),
        (&product(n, (d, false), (&left, true)), false),
    );
    let mut worst = 0.0_f64;
    for k in 0..3 {
        let rk = &r[k * n2..][..n2];
        let h = product(
            n,
            (&c, true),
            (&product(n, (rk, false), (&c, false)), false),
        );
        let want = product(n, (&h, false), (&gamma, false));
        let got = &df.fock()[(n3 + k) * n2..][..n2];
        let (off, top) = (gap(got, &want), max_abs(&want));
        worst = worst.max(off / top);
        assert!(
            off <= FIELD_FOCK_BAR * top,
            "F^[F_{k}] off by {off:e} of {top:e}"
        );
    }
    println!(
        "F^[F] against h^F γ: {worst:.2e} of the largest (bar {FIELD_FOCK_BAR:.0e}), at \
         max |Cᵀ S C − 1| = {ortho:.2e}"
    );

    // The relaxed dipole at the D E_xF takes.
    relaxed_dipole_matches(plan, (CASE, 0), d);

    // λ^F's residuals and the two slots.
    let residuals = response.residuals();
    assert_eq!(residuals.len(), n3 + 3, "the field's three columns last");
    let field_residual = residuals[n3..].iter().fold(0.0_f64, |l, r| l.max(*r));
    println!("λ^F's unreduced residuals {:?}", &residuals[n3..]);
    assert!(
        field_residual < RESPONSE_TOLERANCE,
        "λ^F's residual {field_residual:e}"
    );
    let (orbital, ci, _) = response.lambda();
    let (count, dim) = (orbital.len() / (n3 + 3), ci.len() / (n3 + 3));
    let (g_o, g_c) = (df.rhs_orbital(), df.rhs_ci());
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
    let g_lambda = |x: usize, y: usize| {
        dot(&g_o[x * count..][..count], &orbital[y * count..][..count])
            + dot(&g_c[x * dim..][..dim], &ci[y * dim..][..dim])
    };
    let norm = |y: usize| {
        (dot(
            &orbital[y * count..][..count],
            &orbital[y * count..][..count],
        ) + dot(&ci[y * dim..][..dim], &ci[y * dim..][..dim]))
        .sqrt()
    };
    let mut worst = 0.0_f64;
    for x in 0..n3 {
        for k in 0..3 {
            let f = n3 + k;
            let (second, first) = (response.field()[3 * x + k], g_lambda(f, x));
            assert_eq!(
                second.to_bits(),
                g_lambda(x, f).to_bits(),
                "the field's response"
            );
            let bound = norm(x) * residuals[f]
                + norm(f) * residuals[x]
                + 1e-12 * second.abs().max(first.abs());
            let off = (second - first).abs();
            worst = worst.max(off);
            assert!(
                off <= bound,
                "({x}, {k}): the slots differ by {off:e}, bound {bound:e}"
            );
        }
    }
    println!("the two slots differ by {worst:.2e} at most");
}

/// The fixture's case `name`.
fn sa_case(name: &str) -> serde_json::Value {
    let text = std::fs::read_to_string(mcscf_data("casscf_hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    (json["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone()
}

/// The fixture's `arrays[key]`.
fn fixture_array(arrays: &serde_json::Value, key: &str) -> Vec<f64> {
    fixture_optional(arrays, key).unwrap_or_else(|| panic!("{key}"))
}

/// The fixture's `arrays[key]`, None where the case has none (Θ's at a
/// pair of equal weights, `rot` at distinct ones).
fn fixture_optional(arrays: &serde_json::Value, key: &str) -> Option<Vec<f64>> {
    let file = arrays[key].as_str()?;
    Some(fb_io::npy::read_npy(&mcscf_data(file)).unwrap().data)
}

/// The state average `case`'s config for its root `root`: the CASSCF from
/// the fixture's orbitals and CI at its weights, `[hessian] root` the
/// root, with its terms.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the reference took.
fn sa_config(case: &serde_json::Value, root: usize) -> Config {
    let name = case["name"].as_str().unwrap();
    let reference = serde_json::json!({
        "name": name,
        "atoms": case["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_hessian_");
    let c = fixture_array(&case["arrays"], "c");
    let ci = fb_io::npy::read_npy(&mcscf_data(case["arrays"]["ci"].as_str().unwrap())).unwrap();
    // The tree's 6-31G O shells against PySCF's, as `config`'s.
    let tree = [0, 1, 3, 4, 5, 2, 6, 7, 8, 9, 10, 11, 12];
    let n = tree.len();
    let mut start = vec![0.0; n * n];
    for (to, &from) in tree.iter().enumerate() {
        for k in 0..n {
            start[to + n * k] = c[from + n * k];
        }
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("casscf_hessian_{name}_start"));
    std::fs::create_dir_all(&dir).unwrap();
    fb_io::npy::write_npy(&dir.join("casscf_orbitals.npy"), &[n, n], &start).unwrap();
    fb_io::npy::write_npy(&dir.join("casscf_ci.npy"), &ci.shape, &ci.data).unwrap();
    config.input = Some(dir);
    config.output = Some(common::fresh_output(&format!(
        "casscf_hessian_{name}_{root}"
    )));
    let weights: Vec<String> = (case["weights"].as_array().unwrap().iter())
        .map(|w| format!("{}", w.as_f64().unwrap()))
        .collect();
    let casscf = format!(
        "ncas = 4\nnelecas = 4\nnroots = {}\nweights = [{}]\nstart = \"input\"\n\
         conv_tol = 1e-12\nconv_tol_grad = {CONV_TOL_GRAD:e}\n",
        weights.len(),
        weights.join(", ")
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    config
        .set_table("hessian", &format!("root = {root}\nterms = true\n"))
        .unwrap();
    config
}

/// A state average's field block (`n3 × 3`) against the sum of its five
/// terms by name, exactly, and its `rotation` zero where no pair of
/// `weights` is equal.
fn field_block_is_its_terms(
    response: &fb_steps::CasscfHessianResponseOutput,
    n3: usize,
    weights: &[f64],
) {
    let named: Vec<&str> = response.field_terms().map(|(n, _)| n).collect();
    assert_eq!(
        named,
        [
            "lxlambda_lambda",
            "lambda_lxf",
            "root_hessian",
            "third",
            "rotation"
        ],
        "the field's terms by name"
    );
    let sum: Vec<f64> = (0..n3 * 3)
        .map(|at| response.field_terms().map(|(_, t)| t[at]).sum())
        .collect();
    assert_eq!(gap(&sum, response.field()), 0.0, "the field block's terms");
    let distinct = (0..weights.len()).all(|r| weights[r + 1..].iter().all(|w| *w != weights[r]));
    if distinct {
        let (_, rotation) = (response.field_terms().last()).expect("the rotation term");
        assert!(rotation.iter().all(|v| *v == 0.0), "no pair is equal");
    }
}

/// A state average's total against the fixture's difference of its
/// analytic gradient, hartree/bohr² (the fixture's bar).
const FD_BAR: f64 = 1e-6;

/// `case`'s root `root` through `plan` with `[hessian]`, the case
/// carrying only `hessian` and `relaxed_fd` (the partly equal average):
/// the total against both, the asymmetry, the sum rule and every CP
/// column's unreduced residual under the response tolerance.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the reference took.
fn sa_total_matches_the_fixture(name: &str, root: usize) {
    let _card = common::hold_the_card();
    let case = sa_case(name);
    let run = fb_steps::run(sa_config(&case, root), Backing::Real).expect("the run");
    let hessian = run.plan.output(Hessian::<Casscf>(PhantomData));
    let n3 = 3 * run.plan.bus().shared().dims.n_atom;
    let arrays = &case["roots"][root]["arrays"];
    let square = |key: &str| -> Vec<f64> {
        let f = fixture_array(arrays, key);
        (0..n3 * n3).map(|at| f[at / n3 + n3 * (at % n3)]).collect()
    };
    let (want, fd) = (square("hessian"), square("relaxed_fd"));
    let (off, off_fd) = (gap(hessian.total(), &want), gap(hessian.total(), &fd));
    let rotation = (hessian.terms().find(|(n, _)| *n == "rotation")).expect("the term");
    let (asymmetry, sum_rule) = (hessian.asymmetry(), hessian.sum_rule());
    println!(
        "{name} root {root}: total {off:.3e} of max {:.4e} (bar {TOTAL_BAR:.0e}), against \
         `relaxed_fd` {off_fd:.3e} (bar {FD_BAR:.0e}); the rotation term's largest {:.3e}; \
         asymmetry {asymmetry:.3e}, sum rule {sum_rule:.3e}",
        max_abs(&want),
        max_abs(rotation.1)
    );
    let response = run.plan.output(CasscfHessianResponseStep);
    let residual = (response.residuals().iter()).fold(0.0_f64, |l, r| l.max(*r));
    println!("{name} root {root}: the largest unreduced residual {residual:.2e}");
    for (x, r) in response.residuals().iter().enumerate() {
        assert!(*r < RESPONSE_TOLERANCE, "column {x}: residual {r:e}");
    }
    assert!(off <= TOTAL_BAR, "the total is off by {off:e}");
    assert!(
        off_fd <= FD_BAR,
        "the total is off the difference by {off_fd:e}"
    );
    assert!(asymmetry < ASYMMETRY_BAR, "asymmetry {asymmetry:e}");
    assert!(sum_rule < SUM_RULE_BAR, "sum rule {sum_rule:e}");
    // The dipole derivative, the field's eliminated pair (0, 1) among its
    // terms, against the reference.
    let weights: Vec<f64> = (case["weights"].as_array().unwrap().iter())
        .map(|w| w.as_f64().unwrap())
        .collect();
    field_block_is_its_terms(&response, n3, &weights);
    dipole_derivative_matches(name, root, hessian.dipole_derivative());
    assert_eq!(
        hessian.intensities().len(),
        hessian.frequencies().len(),
        "an intensity a frequency"
    );
}

/// (0.4, 0.4, 0.2)'s root 0 through the steps: the state-averaged
/// Hessian's one chain run, `casscf_response` planned beside the three
/// Hessian steps (the module's list). Every root's numbers are
/// `fb-mcscf`'s `casscf_hessian_roots_device`.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain at three roots;
/// `the_stretched_waters_hessian_matches_the_fixture` and
/// `an_equal_pairs_root_matches_the_fixture` are its family's representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_partly_equal_averages_total_matches_the_fixture() {
    if fb_core::testing::fast_tests() {
        return;
    }
    sa_total_matches_the_fixture("h2o_631g_sa3_mixed", 0);
}
