//! The right sigma's turn on a card (tier 4), on the frozen-core water of
//! `tests/data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), its B formed
//! from the tree's own AO B and the JSON's orbitals as `common::eom`
//! builds it (the integration tests' fixture, shared by a `#[path]`
//! module, its chain run by the dev-dependency's copy of this crate), at
//! the JSON's t1 and t2 and the script's probe pair: on one logical GPU
//! at an unbounded grant, and on two of one card at a sigma's least, every
//! phase streamed and dealt by task. Each run is a bus of its own, two
//! probe steps on every GPU: the turn's σ, and the `ccsd` step's own
//! residual turn at `t ± h R`. And, with no device, the refusal of a
//! grant under a sigma's least.
//!
//! **The central difference, 1e-7 relative.** `[Ω(t + hR) − Ω(t − hR)] /
//! 2h` at h = 1e-4 is σ to the truncation `h²`, ~1e-8 of Ω's third
//! derivative, and the device residual's rounding over h, `ε ‖Ω‖ / h`
//! ~1e-12/1e-4: the tree against itself (`docs/eom_ccsd.md`, "The bars").
//!
//! **Against the script, 1e-10 relative**, the reference's own input
//! error: the script's B is PySCF's, which the tree's B meets to 1e-10 of
//! B's largest element (`steps/tests/chain_device.rs`,
//! `waters_b_matches_pyscf`), and every term is at most bilinear in B̃ and
//! B̃ˣ, each linear in B. σ1 in full, on the 2-norm of the difference; σ2
//! on its summary, as `common::eom::misses` reads it.
//!
//! Not gated, implied by sums by task index and never by GPU: σ's
//! equality across GPU counts beyond these two placements.

#![cfg(test)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test's own bus and host data: it builds its inputs on the plain heap and reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Caps, DeviceBuf, Kind, Ledger, LockId, PinnedBuf};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Bus, Dag, Executor, Locks, Placement, Slot, Step, View};
use serde_json::Value;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Layout, Lease};
use fb_core_gpu::flow::{Held, StepStreams};
use fb_core_gpu::turn_read;

use super::*;
use crate::steps::ccsd::buffers::home;
use crate::steps::ccsd::buffers::{self, carve, carve_gpu0, energy_and_phi};
use crate::steps::ccsd::cut;
use crate::steps::ccsd::turn::Context;

/// The integration tests' EOM-CCSD fixture. Its `cfg` repeats the file's
/// own, which the steps' executor scan (`steps/tests/chain_host.rs`) reads
/// in this outer form alone.
#[cfg(test)]
#[path = "../../../../tests/common/eom.rs"]
mod eom;

/// What the fixture reads of its parent: a file of `tests/data`.
fn data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// The committed run directories.
fn runs() -> PathBuf {
    data("runs")
}

/// The central difference's step.
const H: f64 = 1e-4;
/// The central difference's bar, relative.
const DIFFERENCE: f64 = 1e-7;
/// The script's bar, relative.
const SCRIPT: f64 = 1e-10;
/// The `ccsd` turn's DIIS pairs, which its layout holds and nothing reads.
const SPACE: usize = 2;

/// What both probes read: the water's cut, the sigma's grant, the
/// orbital energies, the MO store, the amplitudes and the probe pair.
struct Case {
    cut: Cut,
    limit: u64,
    eps: Vec<f64>,
    store: [Vec<f64>; 3],
    t1: Vec<f64>,
    t2: Vec<f64>,
    r1: Vec<f64>,
    r2: Vec<f64>,
}

impl Case {
    fn store(&self) -> [&[f64]; 3] {
        [&self.store[0], &self.store[1], &self.store[2]]
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    case: Case,
    residuals: Slot<Residuals>,
    sigma: Slot<Sigmas>,
}

impl Bus for Run {
    type Shared = Case;
    fn shared(&self) -> &Case {
        &self.case
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The `ccsd` turn's Ω at `t + hR` and `t − hR`, each `[Ω2, Ω1]`.
struct Residuals {
    phases: cut::Phases,
    work: buffers::Work,
    points: [(Vec<f64>, Vec<f64>); 2],
    omega: [Vec<f64>; 2],
}

/// The turn's σ at t along R, `[σ2, σ1]`.
struct Sigmas {
    phases: Phases,
    work: Work,
    r: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    got: Vec<f64>,
}

/// Every GPU's lock and its scratch of `device` and `pinned` bytes, on
/// gpu0 its own beside.
fn declare(budget: &Budget<'_>, (device, pinned): (&Layout, &Layout), common: (usize, usize)) {
    for gpu in 0..budget.gpus() {
        let (d, p) = if gpu == 0 {
            (device.bytes(), pinned.bytes())
        } else {
            common
        };
        budget.scratch(gpu, Kind::Device, d);
        budget.scratch(gpu, Kind::Pinned, p);
    }
    budget.locks((0..budget.gpus()).map(LockId::Gpu));
}

#[derive(Clone, Copy)]
struct ResidualProbe;

impl Step<Run> for ResidualProbe {
    const NAME: &'static str = "ccsd residual probe";
    const STREAMS: usize = 1;
    type Output = Residuals;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Residuals> {
        &bus.residuals
    }

    fn placement(_: &Case) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(case: &Case, budget: &Budget<'_>) -> Result<Residuals> {
        let phases = case.cut.phases(u64::MAX)?;
        let t = cut::tenants(&case.cut, &phases, SPACE);
        declare(
            budget,
            (&t.device, &t.pinned),
            (t.device_common, t.pinned_common),
        );
        let lens = buffers::Work::lens(&case.cut, &phases, budget.gpus());
        let point = |sign: f64| {
            let at =
                |x: &[f64], r: &[f64]| x.iter().zip(r).map(|(x, r)| x + sign * H * r).collect();
            (at(&case.t1, &case.r1), at(&case.t2, &case.r2))
        };
        Ok(Residuals {
            phases,
            work: buffers::Work::budget(lens, budget),
            points: [point(1.0), point(-1.0)],
            omega: [Vec::new(), Vec::new()],
        })
    }

    /// At each point: the dress and the start, as the `ccsd` step's; then
    /// gpu0's amplitudes, u and Φ at the point, as its update leaves them;
    /// then the turn, and Ω read.
    fn compute(
        out: &mut Residuals,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let (c, p, n) = (case.cut, out.phases, streams.gpus().len());
        let (l2, column) = (c.l2(), c.column());
        let layout = || cut::tenants(&c, &p, SPACE);
        let mut gpus: Vec<_> = (0..n).map(|k| carve(scratch, k, layout())).collect();
        let mut zero = carve_gpu0(scratch, layout());
        let ctx = Context {
            cut: c,
            p,
            n,
            eps: &case.eps,
            store: case.store(),
        };
        for (at, (t1, t2)) in out.points.iter().enumerate() {
            ctx.dress(held, streams, &mut gpus, t1, &mut out.work)?;
            ctx.start(held, streams, &mut gpus, &mut zero, &out.work)?;
            {
                let gpu = held.gpu(GPU0);
                let on = &mut gpus[GPU0];
                let mut h = home(&mut on.h_amps)?;
                h[..l2].copy_from_slice(t2);
                h[l2..].copy_from_slice(t1);
                let up = gpu.stream().upload(&mut on.amps, h)?;
                p.residual.form_u(gpu, &part(&on.amps, 0, l2), &mut on.u)?;
                energy_and_phi(gpu, (&c, &p), on, &mut zero)?;
                let down = (gpu.stream()).download(home(&mut zero.h_scalars)?, &zero.scalars)?;
                let (h_scalars, h_amps) = turn_read!(down.join(up)?)?;
                (zero.h_scalars, on.h_amps) = (Some(h_scalars), Some(h_amps));
            }
            ctx.turn(
                held,
                streams,
                &mut gpus,
                &mut zero,
                &mut out.work,
                false,
                (t1, t2),
            )?;
            let gpu = held.gpu(GPU0);
            let down = (gpu.stream()).download(home(&mut gpus[GPU0].h_out)?, &zero.omega)?;
            let h = turn_read!(down)?;
            out.omega[at] = h[..column].to_vec();
            gpus[GPU0].h_out = Some(h);
        }
        Ok(())
    }

    fn load(
        _: &mut Residuals,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Residuals,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct SigmaProbe;

impl Step<Run> for SigmaProbe {
    const NAME: &'static str = "eom sigma probe";
    const STREAMS: usize = 1;
    type Output = Sigmas;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Sigmas> {
        &bus.sigma
    }

    fn placement(_: &Case) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(case: &Case, budget: &Budget<'_>) -> Result<Sigmas> {
        let phases = Phases::new(&case.cut, case.limit)?;
        let t = tenants(&case.cut, &phases);
        declare(
            budget,
            (&t.device, &t.pinned),
            (t.device_common, t.pinned_common),
        );
        let column = case.cut.column();
        Ok(Sigmas {
            phases,
            work: Work::budget(Work::lens(&case.cut, &phases), budget),
            r: budget.device(0, column),
            sigma: budget.device(0, column),
            staging: Some(budget.pinned(0, column)),
            got: Vec::new(),
        })
    }

    /// The start at the JSON's amplitudes, R up, one sigma, σ read.
    fn compute(
        out: &mut Sigmas,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let c = case.cut;
        let n = streams.gpus().len();
        let Sigmas {
            phases,
            work,
            r,
            sigma,
            staging,
            got,
        } = out;
        let reads = (&case.eps[..], case.store(), &case.t1[..]);
        let mut turn = Sigma::new((c, *phases), n, scratch, reads, work);
        turn.start(held, streams, &case.t2)?;
        let mut h = staging.take().expect("the staging is home");
        h[..c.l2()].copy_from_slice(&case.r2);
        h[c.l2()..].copy_from_slice(&case.r1);
        let h = turn_read!(held.gpu(GPU0).stream().upload(r, h)?)?;
        turn.apply(held, streams, r, sigma)?;
        let h = turn_read!(held.gpu(GPU0).stream().download(h, &*sigma)?)?;
        *got = h.to_vec();
        *staging = Some(h);
        Ok(())
    }

    fn load(
        _: &mut Sigmas,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Sigmas,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The water's JSON case and its [`Case`] at the sigma's grant `limit`
/// (`None` for its least).
fn water(limit: Option<u64>) -> (Value, Case) {
    let case = eom::case();
    let (f, o, v, q) = eom::dims(&case);
    let cut = Cut::extents(q, (f, o, v)).expect("the water's cut");
    let (r1, r2) = eom::probes(o, v);
    let store = eom::store(&case, "eom_right_turn");
    let limit = limit.unwrap_or_else(|| Phases::least(&cut));
    let p = Phases::new(&cut, limit).unwrap();
    let widths = (p.dress.width(), p.ladder.width(), p.right.width());
    if limit == Phases::least(&cut) {
        // The least: the right phase an occupied orbital a task, both
        // virtual slabs streamed through the ladder and the right phase,
        // the dress in several batches.
        assert!(widths.0 < cut.q && widths.2 == 1, "{widths:?}");
        assert!(!p.ladder.resident() && p.right.vir_width() < cut.v);
    }
    println!("dress, ladder and right phase widths {widths:?} at {limit} B");
    let water = Case {
        cut,
        limit,
        eps: eom::flat(&case["arrays"]["eps"]["values"]),
        store,
        t1: eom::flat(&case["arrays"]["t1"]["values"]),
        t2: eom::flat(&case["arrays"]["t2"]),
        r1,
        r2,
    };
    (case, water)
}

/// σ, and the `ccsd` turn's Ω at `t ± hR`, of `case` over the logical
/// GPUs `devices` of card 0.
fn run(case: Case, devices: &[i32]) -> (Vec<f64>, [Vec<f64>; 2]) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let nones = vec![None; devices.len()];
    let caps = Caps::read(devices, &nones, None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), true),
        locks: Locks::new(devices),
        case,
        residuals: Slot::new(),
        sigma: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(ResidualProbe);
    dag.add(SigmaProbe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let omega = plan.output(ResidualProbe).omega.clone();
    (plan.output(SigmaProbe).got.clone(), omega)
}

/// `‖got − want‖ / ‖want‖`, each finite.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().all(|x| x.is_finite()),
        "an element no task wrote"
    );
    let diff: f64 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

/// The placements: one logical GPU at an unbounded grant, and two of one
/// card at a sigma's least.
const PLACEMENTS: [(&[i32], Option<u64>); 2] = [(&[0], Some(u64::MAX)), (&[0, 0], None)];

/// σ against the `ccsd` turn's own central difference at [`DIFFERENCE`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_sigma_is_the_residual_turns_central_difference() {
    let _card = fb_core_gpu::device::hold_the_card();
    for (devices, limit) in PLACEMENTS {
        let (_, case) = water(limit);
        let (sigma, [plus, minus]) = run(case, devices);
        let difference: Vec<f64> = (plus.iter().zip(&minus))
            .map(|(p, m)| (p - m) / (2.0 * H))
            .collect();
        let miss = relative(&sigma, &difference);
        println!("{devices:?}: σ against the difference, {miss:.1e} relative");
        assert!(miss <= DIFFERENCE, "{devices:?}: {miss:e}");
    }
}

/// σ1 and σ2 against the dense script's at [`SCRIPT`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_sigma_matches_the_dense_scripts() {
    let _card = fb_core_gpu::device::hold_the_card();
    for (devices, limit) in PLACEMENTS {
        let (json, case) = water(limit);
        let l2 = case.cut.l2();
        let (sigma, _) = run(case, devices);
        let (sigma2, sigma1) = sigma.split_at(l2);
        let right = &json["arrays"]["at_probes"]["right"];
        let miss1 = relative(sigma1, &eom::flat(&right["sigma1"]["values"]));
        let misses2 = eom::misses(sigma2, &right["sigma2"]);
        println!(
            "{devices:?}: σ1 {miss1:.1e} relative; σ2's norm, largest and probe off by {:.1e} \
             {:.1e} {:.1e} relative",
            misses2[0], misses2[1], misses2[2]
        );
        assert!(miss1 <= SCRIPT, "{devices:?}: σ1 {miss1:e}");
        let worst = misses2.iter().fold(0.0, |m: f64, x| m.max(*x));
        assert!(worst <= SCRIPT, "{devices:?}: σ2 {worst:e}");
    }
}

/// A grant a byte under a sigma's least is refused, naming `[ccsd]
/// mem_per_gpu` and the least; the least itself is taken.
#[test]
fn a_grant_under_a_sigmas_least_is_refused_naming_the_bytes() {
    let cut = Cut::extents(116, (1, 4, 19)).unwrap();
    let least = Phases::least(&cut);
    assert!(Phases::new(&cut, least).is_ok());
    let refused = Phases::new(&cut, least - 1).unwrap_err();
    assert_eq!(refused.kind, ErrorKind::InvalidConfig);
    let message = refused.to_string();
    assert!(message.contains("[ccsd] mem_per_gpu"), "{message}");
    assert!(message.contains(&least.to_string()), "{message}");
}
