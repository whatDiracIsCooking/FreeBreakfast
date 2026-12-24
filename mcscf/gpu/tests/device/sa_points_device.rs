//! The state-averaged water's committed starts: `common::water`'s
//! [`Sa`] starts its solve from the converged point [`SA_POINTS`] names for
//! its weights, so a case runs the solve's last macro iteration or two
//! rather than the hundred-odd from the mixed one-root orbitals. This file
//! writes those points and holds the full solve to them.
//!
//! **The generator** (`writes_the_sa_points`, only under `common::fd`'s
//! guard, [`fd::WRITE`]): each row of [`SA_POINTS`] solved from the mixed
//! one-root orbitals ([`Sa::full_solve`]) to [`SA_POINT_TOL_GRAD`], its
//! C before the canonicalization written as `<stem>_c.npy` and its roots
//! as `<stem>_ci.npy`.
//!
//! **The check** (`the_equal_weight_sa3_reaches_its_committed_point`, a
//! slow case): the equal-weight SA3, the slowest of the points, solved from
//! the one-root orbitals in full and from its committed start, each to the
//! cases' tolerance and its own convergence assert; their state-averaged
//! energies agree to [`ENERGY_BAR`]. Every case over a committed point
//! keeps the solve's assert, so the gate holds the files too.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::dynamic_weights::DynamicWeights;

use crate::common::{self, fd};

use common::water::{self, Cas, EriS, Run, SA_POINT_TOL_GRAD, SA_POINTS, Sa, Shared};

/// The state-averaged energies' bar. Both solves stop under the cases'
/// |g| < 1e-8, and E_SA = Σ_r w_r E_r is stationary in the orbitals and
/// the roots, so the two differ at second order, |g|² over the Hessian's
/// lowest eigenvalue: 1e-16 over any eigenvalue above 1e-6 is under 1e-10,
/// and the summation's ulps at E −76 are 1.4e-14.
const ENERGY_BAR: f64 = 1e-10;

/// The row of [`SA_POINTS`] the check solves: the equal-weight SA3.
const CHECKED: usize = 1;

/// Which point, whether from the one-root orbitals, and the solve's
/// tolerance in place of the cases' when given.
type Extra = (usize, bool, Option<f64>);

/// What the solve reached: the weights, the roots' energies, the solve's
/// C and the roots.
#[derive(Clone, Default)]
struct Got {
    weights: Vec<f64>,
    energies: Vec<f64>,
    c: Vec<f64>,
    roots: Vec<f64>,
}

struct ProbeOutput {
    sa: Sa,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Extra>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (row, from_one_root, tolerance) = s.extra;
        let (_, weights, beta) = SA_POINTS[row];
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let mut sa = Sa::new(s, budget, (&mut device, &mut pinned), weights)?;
        if beta > 0.0 {
            sa = sa.dynamic(DynamicWeights::new(beta)?);
        }
        if from_one_root {
            sa = sa.full_solve();
        }
        if let Some(tolerance) = tolerance {
            sa = sa.converged_to(tolerance);
        }
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            got: Got::default(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let got = &mut out.got;
        out.sa.run(s, manager, held, lease, |held, p| {
            let len = p.weights.len() * s.dim();
            let end = p.staging.take().expect("the staging is home");
            let end = (held.gpu(0).stream())
                .download(end, &part(&p.roots, 0, len))?
                .sync()?;
            let roots = end[..len].to_vec();
            *p.staging = Some(end);
            *got = Got {
                weights: p.weights.to_vec(),
                energies: p.energies.clone(),
                c: p.c_solved,
                roots,
            };
            Ok(())
        })
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `extra`'s solve, what it reached.
fn solved(extra: Extra) -> Got {
    water::run(Probe, extra).output(Probe).got.clone()
}

/// E_SA, the energies at the weights.
fn averaged(got: &Got) -> f64 {
    got.weights
        .iter()
        .zip(&got.energies)
        .map(|(w, e)| w * e)
        .sum()
}

/// The slow case: the equal-weight SA3 from the one-root orbitals in full
/// reaches the committed point's energy. Every case over that point,
/// `nevpt2_nac_antisymmetry_device`'s among them, is its fast
/// representative: each solves from the committed start under its assert.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_weight_sa3_reaches_its_committed_point() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let full = solved((CHECKED, true, None));
    let committed = solved((CHECKED, false, None));
    let off = (averaged(&full) - averaged(&committed)).abs();
    println!(
        "{}: E_SA {:.12} from the one-root orbitals, {:.12} from the committed point, off by \
         {off:.1e}",
        SA_POINTS[CHECKED].0,
        averaged(&full),
        averaged(&committed)
    );
    assert!(
        off <= ENERGY_BAR,
        "the full solve's E_SA is {off:e} off the committed point's (bar {ENERGY_BAR:e})"
    );
}

/// The generator: every row of [`SA_POINTS`] from the one-root orbitals to
/// [`SA_POINT_TOL_GRAD`], its C and its roots written beside the crate.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_sa_points() {
    if !fd::writing() {
        return;
    }
    let n_mo = water::Water::load().n_mo;
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    for (row, (stem, ..)) in SA_POINTS.iter().enumerate() {
        let got = solved((row, true, Some(SA_POINT_TOL_GRAD)));
        let roots = got.weights.len();
        for (suffix, shape, values) in [
            ("c", [got.c.len() / n_mo, n_mo], &got.c),
            ("ci", [got.roots.len() / roots, roots], &got.roots),
        ] {
            let path = data.join(format!("{stem}_{suffix}.npy"));
            fb_io::npy::write_npy(&path, &shape, values).unwrap();
            println!("wrote {}", path.display());
        }
    }
}
