//! The `stability` step on the card (tier 4): water's lowest singlet and
//! triplet orbital Hessian eigenvalues against PySCF's, stretched F2's two
//! RHF solutions told apart and its lower one's triplet instability
//! against PySCF's, water again at nine roots, where the Davidson's
//! projected problem goes to the vendor's syevd, the water cation's and
//! triplet methylene's lowest ROHF and ROHF → UHF eigenvalues against
//! PySCF's, and the
//! step's file round trip; and its Davidson's host waits, one an
//! iteration, counted on a probe of its own.
//!
//! **The bar, by analysis, one run.** An eigenvalue the Davidson returns
//! with residual `‖r‖` is within `‖r‖² / gap` of the operator's, `gap` its
//! distance to the rest of the spectrum (the reference's). The operator
//! is taken at each code's converged orbitals, which differ from the
//! exact ones by a rotation `κ ≤ g / λ_min`, `g` the SCF's stopping
//! gradient (1e-10 in both, the commutator here, `conv_tol_grad` in
//! PySCF) and `λ_min` the singlet M's lowest eigenvalue (the SCF's
//! rotation is M⁻¹ g); M, or the triplet `M_T`, moves under it by at most
//! `4 ‖M‖ κ` (the rotation of its two index pairs, and of the integrals',
//! each `2 ‖κ‖ ‖M‖`), `‖M‖` its largest eigenvalue. Each eigenvalue is
//! held to `‖r‖² / gap + 4 ‖M‖ (κ + κ_PySCF)`. A lowest Ritz value θ under
//! `−tolerance` stops the Davidson before its residual converges
//! (`fb_recipes::davidson::Davidson`'s early exit); θ still bounds the lowest eigenvalue
//! λ from above (Cauchy interlacing) and is within `‖r‖² / (λ_2 − θ)` of
//! it (Kato–Temple, `λ_2` the next eigenvalue), so an unstable check is
//! held to `−4 ‖M‖ (κ + κ_PySCF) ≤ θ − λ ≤ ‖r‖² / (λ_2 − θ) + 4 ‖M‖ (κ +
//! κ_PySCF)`.

use std::sync::Arc;

use common::converged;
use fb_core::error_handling::{Result, Status};
use fb_core::testing::bits;
use fb_core_gpu::budget::{
    Backing, Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, sync_meter, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_recipes::davidson::{Davidson, Start};
use fb_scf::Accelerator;
use fb_steps::{Config, ScfStep, StabilityCheck, StabilityStep};

use crate::common;

/// The chain's config of `xyz` with `[scf.stability]` at its defaults but
/// `extra`, and the SCF's tolerances `scf`.
fn with_stability(xyz: &str, extra: &str, scf: &str) -> Config {
    common::chain_with(xyz, &format!("[scf]\n{scf}[scf.stability]\n{extra}"))
}

/// `orbital_hessian.json`'s case `name`
/// (`tests/data/orbital_hessian_reference.py`).
fn reference(name: &str) -> serde_json::Value {
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("orbital_hessian.json")).unwrap(),
    )
    .unwrap();
    reference["cases"][name].clone()
}

/// The reference's `key` of `kind`, an array of floats.
fn floats(case: &serde_json::Value, kind: &str, key: &str) -> Vec<f64> {
    case[kind][key]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_f64().unwrap())
        .collect()
}

/// The orbitals' term of the module's bar for `kind`'s operator, `4 ‖M‖
/// (κ + κ_PySCF)`, each κ at most 1e-10 over the singlet's lowest
/// eigenvalue.
fn orbitals(case: &serde_json::Value, kind: &str) -> f64 {
    let largest = case[kind]["largest"].as_f64().unwrap();
    4.0 * largest * (1e-10 + 1e-10) / floats(case, "singlet", "eigenvalues")[0]
}

/// Water's lowest three eigenvalues of the singlet orbital Hessian M and
/// of the triplet `M_T` (`kind = "both"`), cc-pVDZ over cc-pVDZ-JKFIT,
/// against PySCF's dense DF ones (`tests/data/orbital_hessian_reference.py`,
/// `orbital_hessian.json`) at the module's bar, every residual at or under
/// the tolerance, and the solution stable in both. Catches a product off M
/// or `M_T` (a wrong factor on J or K, a Coulomb term left in the
/// triplet's, a transposed left factor), a Ritz value or a residual formed
/// wrong, and a preconditioner or start that converges to a higher root.
/// Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_lowest_eigenvalues_match_pyscf() {
    let _card = common::hold_the_card();
    let case = reference("h2o_ccpvdz");
    let config = with_stability(
        case["xyz"].as_str().unwrap(),
        "roots = 3\nkind = \"both\"\n",
        "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
    );
    let tolerance = config.options::<StabilityStep>().tolerance;
    let run = converged(config);
    let out = run.plan.output(StabilityStep);
    println!(
        "water: SCF E {:.12} (PySCF {:.12})",
        run.plan.output(ScfStep).energy(),
        case["energy"].as_f64().unwrap()
    );
    for (kind, check) in [("singlet", out.singlet()), ("triplet", out.triplet())] {
        let check = check.expect("kind = \"both\" makes both checks");
        let (want, gaps) = (
            floats(&case, kind, "eigenvalues"),
            floats(&case, kind, "gaps"),
        );
        let orbitals = orbitals(&case, kind);
        println!(
            "water, {kind}: {} Davidson iterations, {} J/K calls",
            check.iterations(),
            check.passes()
        );
        let roots = check.eigenvalues().iter().zip(check.residuals());
        for (j, (&got, &r)) in roots.enumerate() {
            let bar = r * r / gaps[j] + orbitals;
            println!(
                "{kind} root {j}: {got:.12} against PySCF {:.12}, |r| {r:.2e}, |off| {:.2e} \
                 against {bar:.2e}",
                want[j],
                (got - want[j]).abs()
            );
            assert!(r <= tolerance, "{kind} root {j}: |r| {r:e}");
            assert!(
                (got - want[j]).abs() <= bar,
                "{kind} root {j}: {got} against {} at {bar:e}",
                want[j]
            );
        }
        assert!(check.stable(), "{kind}");
    }
    assert!(out.stable());
}

/// The open shell `case`, ROHF: its committed run directory's SCF loaded
/// (`tests/data/runs/<case>`, converged to a commutator of 1e-10), and
/// `[scf.stability]` at three roots and `kind = "both"`, ROHF → ROHF then
/// ROHF → UHF there; NaN-filled.
fn rohf(case: &str) -> Config {
    let runs = common::runs();
    let fixture = common::fixture_scf(case);
    let text =
        format!("input = \"{case}\"\n{fixture}[scf.stability]\nroots = 3\nkind = \"both\"\n");
    let mut config = Config::parse(&text, &runs).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    config.options_mut::<ScfStep>().load = true;
    config
}

/// The open shell `case`'s three lowest ROHF orbital Hessian eigenvalues
/// against PySCF's dense DF ones of `gen_g_hop_rohf`'s product, and
/// ROHF → UHF's, of UHF's Hessian at the same orbitals, against
/// `gen_g_hop_uhf`'s (`tests/data/rohf_stability_reference.py`,
/// `rohf_stability.json`, where our products' layouts and spin Fock
/// matrices are checked against PySCF's in numpy) at the module's bar,
/// the orbitals' term at each Hessian's largest eigenvalue over `M_RO`'s
/// lowest (the SCF's rotation is ROHF's), every residual at or under the
/// tolerance, and the solution stable in both.
fn rohfs_lowest_eigenvalues_match_pyscf(name: &str) {
    let _card = common::hold_the_card();
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("rohf_stability.json")).unwrap(),
    )
    .unwrap();
    let case = &reference["cases"][name];
    let config = rohf(name);
    let tolerance = config.options::<StabilityStep>().tolerance;
    let run = converged(config);
    let dims = &run.plan.bus().shared().dims;
    assert_eq!(
        (dims.n_alpha, dims.n_beta),
        (
            case["n_alpha"].as_u64().unwrap() as usize,
            case["n_beta"].as_u64().unwrap() as usize
        ),
        "{name}: the occupations"
    );
    let out = run.plan.output(StabilityStep);
    let lowest = floats(case, "rohf", "eigenvalues")[0];
    for (kind, check) in [("rohf", out.singlet()), ("uhf", out.triplet())] {
        let check = check.expect("kind = \"both\" makes both checks");
        let (want, gaps) = (
            floats(case, kind, "eigenvalues"),
            floats(case, kind, "gaps"),
        );
        let largest = case[kind]["largest"].as_f64().unwrap();
        let orbitals = 4.0 * largest * (1e-10 + 1e-10) / lowest;
        println!(
            "{name}, {kind}: {} Davidson iterations, {} J/K calls",
            check.iterations(),
            check.passes()
        );
        let roots = check.eigenvalues().iter().zip(check.residuals());
        for (j, (&got, &r)) in roots.enumerate() {
            let bar = r * r / gaps[j] + orbitals;
            println!(
                "{name} {kind} root {j}: {got:.12} against PySCF {:.12}, |r| {r:.2e}, |off| \
                 {:.2e} against {bar:.2e}",
                want[j],
                (got - want[j]).abs()
            );
            assert!(r <= tolerance, "{name} {kind} root {j}: |r| {r:e}");
            assert!(
                (got - want[j]).abs() <= bar,
                "{name} {kind} root {j}: {got} against {} at {bar:e}",
                want[j]
            );
        }
        assert!(check.stable(), "{name}, {kind}");
    }
    assert!(out.stable(), "{name}");
}

/// The water cation, a doublet (one open orbital), at
/// `rohfs_lowest_eigenvalues_match_pyscf`'s bar, ROHF's and ROHF → UHF's.
/// Catches an open or external product off PySCF's (a spin's Fock block
/// or J/K weight wrong, a class's rotation dropped or summed twice, a
/// layout's offset or leading dimension), a mode's solve in another's
/// tenants, and a preconditioner or start that converges to a higher
/// root. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cations_rohf_eigenvalues_match_pyscf() {
    rohfs_lowest_eigenvalues_match_pyscf("h2o_cation_ccpvdz");
}

/// Triplet methylene, two open orbitals, whose open-open rotations are no
/// variable, at the same bar. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triplet_methylenes_rohf_eigenvalues_match_pyscf() {
    rohfs_lowest_eigenvalues_match_pyscf("ch2_ccpvdz");
}

/// Water's singlet check at `roots = 9`, the reference case of
/// `waters_lowest_eigenvalues_match_pyscf`: a subspace of 72, above the
/// Jacobi kernel's 64, so the Davidson diagonalizes its projected problem
/// by the vendor's syevd, the flag in the iteration's read. Each of the
/// nine residuals at or under the tolerance, the three lowest eigenvalues
/// against PySCF's at the module's bar, the nine ascending, and the
/// solution stable. Catches a syevd path whose pairs are not the lowest
/// (a descending or unsorted spectrum, the columns of another order), a
/// work buffer or a flag missing from the layout, and a flag never read.
/// Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_nine_roots_take_the_syevd_path() {
    let _card = common::hold_the_card();
    let case = reference("h2o_ccpvdz");
    let config = with_stability(
        case["xyz"].as_str().unwrap(),
        "roots = 9\n",
        "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
    );
    let tolerance = config.options::<StabilityStep>().tolerance;
    let started = std::time::Instant::now();
    let run = converged(config);
    let dims = &run.plan.bus().shared().dims;
    let vo = (dims.n_ao - dims.n_beta) * dims.n_beta;
    assert!(vo >= 72, "{vo} rotations hold the subspace of 72");
    let out = run.plan.output(StabilityStep);
    let check = out.singlet().expect("the default kind");
    let (want, gaps) = (
        floats(&case, "singlet", "eigenvalues"),
        floats(&case, "singlet", "gaps"),
    );
    let orbitals = orbitals(&case, "singlet");
    println!(
        "water at nine roots: {} Davidson iterations, {} J/K calls, {:.1} s with the SCF",
        check.iterations(),
        check.passes(),
        started.elapsed().as_secs_f64()
    );
    let (values, residuals) = (check.eigenvalues(), check.residuals());
    assert_eq!(values.len(), 9);
    for (j, (&got, &r)) in values.iter().zip(residuals).enumerate() {
        println!("root {j}: {got:.12}, |r| {r:.2e} against {tolerance:.1e}");
        assert!(r <= tolerance, "root {j}: |r| {r:e}");
    }
    assert!(values.windows(2).all(|p| p[0] <= p[1]), "ascending");
    for j in 0..3 {
        let (got, r) = (values[j], residuals[j]);
        let bar = r * r / gaps[j] + orbitals;
        println!(
            "root {j}: {got:.12} against PySCF {:.12}, |off| {:.2e} against {bar:.2e}",
            want[j],
            (got - want[j]).abs()
        );
        assert!(
            (got - want[j]).abs() <= bar,
            "root {j}: {got} against {} at {bar:e}",
            want[j]
        );
    }
    assert!(check.stable() && out.stable());
}

/// F2 at 3.0 Å's lower RHF solution, `"ediis+cdiis"`'s, at `kind =
/// "both"`: the same solution as PySCF's followed one (its energy within
/// 1e-6 Eh of the reference's; the other solution is 24 mEh away), singlet
/// stable and triplet unstable (an RHF solution above a UHF one), its
/// lowest triplet eigenvalue against PySCF's `stability(external=True)`
/// operator's at the module's bar for an unstable check. Catches a
/// triplet product with the Coulomb term left in, which leaves this
/// solution triplet stable, or with a wrong sign or factor on K. Needs a
/// GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_f2s_triplet_instability_matches_pyscf() {
    let _card = common::hold_the_card();
    let case = reference("f2_stretched_ccpvdz");
    let mut config = with_stability(
        case["xyz"].as_str().unwrap(),
        "kind = \"both\"\n",
        "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
    );
    config.options_mut::<ScfStep>().accelerator = Accelerator::EdiisCdiis;
    let tolerance = config.options::<StabilityStep>().tolerance;
    let run = converged(config);
    let out = run.plan.output(StabilityStep);
    let (energy, want_energy) = (
        run.plan.output(ScfStep).energy(),
        case["energy"].as_f64().unwrap(),
    );
    let report = |kind: &str, c: &StabilityCheck| {
        println!(
            "f2, {kind}: eigenvalues {:?}, residuals {:?}, {} iterations, {} J/K calls, \
             stable {}",
            c.eigenvalues(),
            c.residuals(),
            c.iterations(),
            c.passes(),
            c.stable()
        );
    };
    let (singlet, triplet) = (out.singlet().unwrap(), out.triplet().unwrap());
    report("singlet", singlet);
    report("triplet", triplet);
    println!("f2: SCF E {energy:.12} (PySCF {want_energy:.12})");
    assert!(
        (energy - want_energy).abs() <= 1e-6,
        "another solution than PySCF's: {energy} against {want_energy}"
    );
    assert!(singlet.stable(), "the lower solution is singlet stable");
    let (got, r) = (triplet.eigenvalues()[0], triplet.residuals()[0]);
    let want = floats(&case, "triplet", "eigenvalues");
    let orbitals = orbitals(&case, "triplet");
    let above = r * r / (want[1] - got) + orbitals;
    println!(
        "f2, triplet: {got:.12} against PySCF {:.12}, |r| {r:.2e}, off {:.2e} within \
         [-{orbitals:.2e}, {above:.2e}]",
        want[0],
        got - want[0]
    );
    assert!(got < -tolerance && !triplet.stable() && !out.stable());
    assert!(
        got - want[0] >= -orbitals && got - want[0] <= above,
        "triplet: {got} against {} in [-{orbitals:e}, {above:e}]",
        want[0]
    );
}

/// F2 at 3.0 Å (`tests/data/f2_stretched.xyz`): from SAD the default
/// loop converges to an RHF solution 24 mEh above the one `"ediis+cdiis"`
/// reaches (`chain_device.rs`), and that higher one is a saddle point: the
/// orbital Hessian's lowest eigenvalue is negative, below `−tolerance`,
/// and the step calls it unstable. The lower one has no negative
/// eigenvalue. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_f2s_higher_solution_is_unstable() {
    let _card = common::hold_the_card();
    let xyz = "f2_stretched.xyz";
    let mut lowest = Vec::new();
    for accelerator in [Accelerator::Cdiis, Accelerator::EdiisCdiis] {
        let mut config = with_stability(xyz, "", "");
        config.options_mut::<ScfStep>().accelerator = accelerator;
        let tolerance = config.options::<StabilityStep>().tolerance;
        let run = converged(config);
        let out = run.plan.output(StabilityStep);
        let out = out.singlet().unwrap();
        println!(
            "{xyz}, {accelerator:?}: E {:.10}, eigenvalues {:?}, residuals {:?}, {} iterations, \
             stable {}",
            run.plan.output(ScfStep).energy(),
            out.eigenvalues(),
            out.residuals(),
            out.iterations(),
            out.stable()
        );
        assert!(out.residuals().iter().all(|&r| r <= tolerance) || !out.stable());
        lowest.push((out.eigenvalues()[0], out.stable(), tolerance));
    }
    let [(cdiis, cdiis_stable, tolerance), (ediis, ediis_stable, _)] = lowest[..] else {
        unreachable!("two runs");
    };
    assert!(
        cdiis < -tolerance && !cdiis_stable,
        "the default's: {cdiis}"
    );
    assert!(ediis > -tolerance && ediis_stable, "EDIIS's: {ediis}");
}

/// gly10 (`tests/data/gly10.xyz`) at the `[scf.stability]` defaults, one
/// root: the Davidson converges its lowest eigenvalue within the default
/// `max_iterations` (63 iterations on the GH200 from the block of four at
/// a subspace of 24; its next roots are a band within 0.9 mEh that
/// converged in none of 100 when three were asked for) and the solution
/// is stable. A heavy case (`docs/testing.md`, "Heavy cases"): over the
/// bar on the gfx1200, and a guard on a default with no number held
/// against a reference, so the weekly's run of it is enough. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gly10s_check_converges_at_the_defaults() {
    if fb_core::testing::fast_tests() || !fb_core::testing::heavy_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let config = with_stability("gly10.xyz", "", "");
    let tolerance = config.options::<StabilityStep>().tolerance;
    let run = converged(config);
    let out = run.plan.output(StabilityStep);
    let out = out.singlet().unwrap();
    println!(
        "gly10: eigenvalues {:?}, residuals {:?}, {} iterations, stable {}",
        out.eigenvalues(),
        out.residuals(),
        out.iterations(),
        out.stable()
    );
    assert_eq!(out.eigenvalues().len(), 1, "the default is one root");
    assert!(out.residuals()[0] <= tolerance);
    assert!(out.stable());
}

/// The step's file round trip (`docs/step_files.md`, "The round-trip
/// tests"): water's `stability.json` at `kind = "both"` written, loaded
/// in a fresh plan and written again byte for byte, the loaded `Output` the
/// run's bitwise in both kinds, and the load's refusals. Nothing reads the
/// step, so no downstream product. Needs a GPU.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain run twice, to write and to
/// load; `waters_lowest_eigenvalues_match_pyscf` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stability_files_round_trip() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[scf.stability]\nkind = \"both\"\n";
    let (ran, loaded) =
        common::round_trip::<StabilityStep>(text, Backing::Real, "stability", &["stability.json"]);
    let (a, b) = (
        ran.plan.output(StabilityStep),
        loaded.plan.output(StabilityStep),
    );
    for (a, b) in [(a.singlet(), b.singlet()), (a.triplet(), b.triplet())] {
        let (a, b) = (a.unwrap(), b.unwrap());
        assert_eq!(bits(a.eigenvalues()), bits(b.eigenvalues()));
        assert_eq!(bits(a.residuals()), bits(b.residuals()));
        assert_eq!(
            (a.iterations(), a.passes(), a.stable()),
            (b.iterations(), b.passes(), b.stable())
        );
    }
}

/// The probe's operator's order, pairs, subspaces and tolerance: a
/// subspace a side of the Jacobi kernel's 64, so a solve by each of the
/// Davidson's two solvers of its projected problem.
const N: usize = 96;
const K: usize = 3;
const SUBSPACES: [usize; 2] = [24, 72];
const TOLERANCE: f64 = 1e-8;

/// The probe's bus: one GPU, its locks shared for the budget's size query.
struct Waits {
    ledger: Ledger,
    locks: Locks,
    probe: Slot<WaitsOutput>,
}

impl Bus for Waits {
    type Shared = Locks;
    fn shared(&self) -> &Locks {
        &self.locks
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// A solve's iterations, the host waits it made, and its residuals.
type Solve = (usize, u64, Vec<f64>);

struct WaitsOutput {
    a: DeviceBuf<f64>,
    diagonal: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    davidson: Vec<Davidson>,
    solves: Vec<Solve>,
}

/// The probe: at each of [`SUBSPACES`], two solves of the lowest K pairs
/// of a dense symmetric operator on gpu0, its product one GEMM, each
/// solve's host waits counted by `sync_meter` from its call to its
/// return.
#[derive(Clone, Copy)]
struct WaitsProbe;

/// The operator, column-major: `1 + i` on the diagonal, coupled by up to
/// 0.05 off it, so its lowest pairs lie near the first unit vectors and
/// the Davidson takes several iterations to them.
fn operator() -> Vec<f64> {
    #[expect(clippy::disallowed_macros, reason = "the probe's host operator")]
    let mut a = vec![0.0; N * N];
    for j in 0..N {
        for i in 0..N {
            a[i + N * j] = if i == j {
                1.0 + i as f64
            } else {
                0.05 * (((i + j) * 7 + i * j) % 11) as f64 / 11.0
            };
        }
    }
    a
}

impl Step<Waits> for WaitsProbe {
    const NAME: &'static str = "waits";
    type Output = WaitsOutput;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Waits) -> &Slot<WaitsOutput> {
        &bus.probe
    }

    fn placement(_: &Locks) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(locks: &Locks, budget: &Budget<'_>) -> Result<WaitsOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let mut davidson = Vec::new();
        for subspace in SUBSPACES {
            let lwork = |s| locks.query(budget, 0, |gpu0| gpu0.syevd_lwork(s));
            davidson.push(Davidson::new(
                &mut device,
                &mut pinned,
                N,
                K,
                subspace,
                lwork,
            )?);
        }
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks(std::iter::once(LockId::Gpu(0)));
        Ok(WaitsOutput {
            a: budget.device(0, N * N),
            diagonal: budget.device(0, N),
            vectors: budget.device(0, N * K),
            staging: Some(budget.pinned(0, N * N)),
            davidson,
            solves: Vec::new(),
        })
    }

    #[expect(
        clippy::disallowed_macros,
        clippy::disallowed_methods,
        reason = "a probe's own host arrays and its operator's upload, before what it counts"
    )]
    fn compute(
        out: &mut WaitsOutput,
        _: &View<'_, Waits, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let a = operator();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&a);
        staging = held.gpu(0).stream().upload(&mut out.a, staging)?.sync()?;
        for i in 0..N {
            staging[i] = 1.0 / a[i + N * i];
        }
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.diagonal, staging)?
            .sync()?;
        out.staging = Some(staging);
        let (a, n) = (&out.a, N as i32);
        let op_n = wwr_blas_operation::WWR_BLAS_OP_N;
        let solvers = out.davidson.drain(..).map(|d| d.carve(scratch));
        for mut solver in solvers.collect::<Vec<_>>() {
            for _ in 0..2 {
                let (mut values, mut residuals) = (vec![0.0; K], vec![0.0; K]);
                let (before, _) = sync_meter();
                let iterations = solver.solve(
                    held,
                    Self::NAME,
                    &out.diagonal,
                    Start::Units(&[0, 1, 2], None),
                    (TOLERANCE, 100, f64::NEG_INFINITY),
                    (&mut values, &mut residuals),
                    &mut out.vectors,
                    |held, input, output| {
                        let m = (input.len() / N) as i32;
                        held.gpu(0)
                            .gemm(op_n, op_n, n, m, n, 1.0, a, n, input, n, 0.0, output, n)
                    },
                )?;
                let (after, _) = sync_meter();
                out.solves.push((iterations, after - before, residuals));
            }
        }
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Waits, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Waits, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The Davidson's host waits are one an iteration, by construction: the
/// norms', S's and the Ritz values' read joined with the new block's
/// transform's upload, and above a subspace of 64 with the syevd flag's
/// (`fb_recipes::davidson`'s module doc, `docs/gpu_layer.md`, "The
/// runtime"); the projected problem is diagonalized on gpu0, and the 1.0
/// the start is cut from goes up once a run and is no wait. Two solves a
/// layout in one run, at a subspace of 24 (the Jacobi kernel's) and of 72
/// (syevd's), so a second has the 1.0 resident. Each takes several
/// iterations, so the new block's path runs, and converges. One process
/// holds the card, so nothing else waits while it counts. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_davidson_iteration_makes_one_host_wait() {
    let _card = common::hold_the_card();
    let bus = Arc::new(Waits {
        ledger: fb_core_gpu::testing::ledger(&[0]).unwrap(),
        locks: Locks::new(&[0]),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(WaitsProbe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(1);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let solves = &plan.output(WaitsProbe).solves;
    assert_eq!(solves.len(), 2 * SUBSPACES.len());
    for (solve, (iterations, waits, residuals)) in solves.iter().enumerate() {
        println!(
            "solve {solve}: {iterations} iterations, {waits} host waits, residuals {residuals:?}"
        );
        assert!(*iterations >= 2, "solve {solve}: the new block's path runs");
        assert!(residuals.iter().all(|&r| r <= TOLERANCE), "solve {solve}");
        assert_eq!(
            *waits, *iterations as u64,
            "solve {solve}: one host wait an iteration"
        );
    }
}
