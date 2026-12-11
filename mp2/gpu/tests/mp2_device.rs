//! The closed-shell DF-MP2 energy on a card (tier 4, `docs/mp2.md`, "The
//! bars"): E_os, E_ss and E_corr against PySCF's `mp.dfmp2.DFMP2` over the
//! SCF's own fit, `data/mp2.json` (written by `data/mp2_reference.py` over
//! the tree's own basis documents).
//!
//! **The fixture.** Each case is a plan of two steps (`tests/common`): one
//! that builds the manager's B from the host's metric, unscreened, with
//! the transform's least handed to it, and a probe that runs, at the
//! committed orbitals, what the `mp2_pairs` and `mp2` steps run:
//! [`EriManager::transform`] to B_ia, then the pair phase's block pairs
//! dealt across the plan's GPUs ([`PairPhase::run_share`]), gathered by
//! pair ([`PairPhase::gather`]) and summed in the one order
//! ([`fb_mp2::sum`]). The orbitals are committed: `mp2_density.json`'s
//! `energy_cases` names each case's C and ε, the tree's own converged
//! DF-RHF at 1e-12 Eh and a commutator of 1e-10, copied from fb-steps'
//! run directories (or, for carbon monoxide, the gradient's system at the
//! same geometry) by `data/mp2_density_reference.py`; no SCF converges
//! here. Every case first holds the committed C to the tree, the staleness
//! guard `max |F C − S C ε|` under 1e-8 (`tests/common`).
//!
//! **The bar, by analysis, one run: 1e-9 Eh against PySCF** on E_os, E_ss
//! and E_corr. The MP2 energy is not stationary in the orbitals, so its
//! error is first order in theirs: a commutator of 1e-10 puts it near
//! 1e-10 Eh, and the bar is ten times that. The frozen counts are PySCF's
//! `frozen`: water's all-electron runs in cc-pVDZ and in the core-valence
//! cc-pCVDZ over cc-pCVDZ-acCD-6-6, water's and carbon monoxide's chemical
//! cores, 1 and 2, and ammonium's 0. E_scf is the SCF's number, not this
//! crate's, and fb-steps' `runs_device` holds the run directories it comes
//! from; it is not compared here.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host arrays; it reads its results back, the harness waits"
)]

mod common;

use common::{EriS, GPU0, System, check_guard, guard, lock_eri_and_every_gpu, reference_case};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Bus, Held, Placement, Plan, Slot, Step, StepStreams, View, fan_out};
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager};
use fb_mp2::{PairPhase, sum};
use serde_json::Value;

/// The bar against PySCF, hartree.
const BAR: f64 = 1e-9;

/// This file's own input beside the system: the pair phase's grant.
struct Own {
    /// The pair phase's grant, unset the larger of the default and its
    /// least, as `[mp2] mem_per_gpu`.
    grant: Option<usize>,
}

/// What every step of a plan reads.
type Shared = common::Shared<Own>;
/// The plan's bus.
type Run = common::Run<Own, Found>;

impl Shared {
    /// The pair phase cut from the grant.
    fn phase(&self) -> PairPhase {
        let (_, q, _, a, v) = self.counts();
        let least = PairPhase::least_bytes(q, a, v);
        let grant = self
            .own
            .grant
            .unwrap_or((DEFAULT_MEM_PER_GPU as usize).max(least));
        PairPhase::new(q, a, v, grant).expect("the grant holds a block")
    }
}

/// The probe's tenants of its lease on each GPU, as the `mp2` step's: the
/// active orbital energies, the phase's scratch and the pair energies on
/// the device; pinned, the energies' and the pair energies' host ends and
/// the phase's staging.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// The active occupied orbitals' energies, then the virtuals'.
    eps: Span<f64>,
    scratch: Span<f64>,
    pairs: Span<f64>,
    h_eps: Span<f64>,
    h_pairs: Span<f64>,
    staging: Span<f64>,
}

fn tenants(phase: &PairPhase, a: usize, v: usize) -> Tenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    Tenants {
        eps: device.span(a + v),
        scratch: device.span(phase.device_len()),
        pairs: device.span(2 * a * a),
        h_eps: pinned.span(a + v),
        h_pairs: pinned.span(2 * a * a),
        staging: pinned.span(phase.staging_len()),
        device,
        pinned,
    }
}

/// What the probe leaves: its gpu0 buffers, then every host result.
struct Found {
    /// C and the guard's G, on gpu0, and their staging.
    c: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    /// The guard's `max |F C − S C ε|`.
    roothaan: f64,
    /// B_ia, `n_aux × n_vir × n_act`.
    b_ia: Vec<f64>,
    /// The pair energies, `2 n_act²`, gathered by pair, and E_os and E_ss.
    pairs: Vec<f64>,
    energy: [f64; 2],
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "mp2 probe";
    /// The ring stream a GPU's share of the pair phase uploads B_ia's
    /// blocks on.
    const STREAMS: usize = 1;
    type Output = Found;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Found> {
        bus.probe()
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Found> {
        let (n, q, _, a, v) = s.counts();
        let t = tenants(&s.phase(), a, v);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        Ok(Found {
            c: budget.device(GPU0, n * n),
            g: budget.device(GPU0, n * n),
            staging: Some(budget.pinned(GPU0, n * n)),
            roothaan: f64::NAN,
            b_ia: vec![f64::NAN; q * v * a],
            pairs: vec![f64::NAN; 2 * a * a],
            energy: [f64::NAN; 2],
        })
    }

    fn compute(
        out: &mut Found,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, _, frozen, a, v) = s.counts();
        let o = s.o;
        let manager = &view.read(EriS).manager;

        // C up, and the guard: G of the committed orbitals' density.
        let staging = out.staging.take().expect("the staging is home");
        let (roothaan, staging) = guard(manager, s, held, (&mut out.c, &mut out.g), staging)?;
        out.roothaan = roothaan;
        out.staging = Some(staging);

        // B_ia, the active occupied block on the left, as `mp2_pairs`.
        manager.transform(
            &s.dims,
            &s.basis,
            held,
            (part(&out.c, n * frozen, n * a), a),
            (part(&out.c, n * o, n * v), v),
            &mut out.b_ia,
        )?;

        // The pair phase dealt across the GPUs, as `mp2`: each GPU's share
        // on its thread of the fan-out, its pair energies read once after
        // its last enqueue.
        let eps_host = &s.eps[frozen..frozen + a + v];
        let phase = s.phase();
        let b_ia = &out.b_ia[..];
        let work: Vec<_> = held.all_gpus().into_iter().zip(streams.gpus()).collect();
        let count = work.len();
        let shares = fan_out(work, |(gpu, its)| {
            let k = gpu.gpu();
            let t = tenants(&phase, a, v);
            let ring = (its.streams().first())
                .ok_or_else(|| Error::config("the probe has a ring stream a GPU"))?;
            let mut staged = scratch.pinned(k, t.h_eps);
            staged.copy_from_slice(eps_host);
            let mut eps = scratch.device(k, t.eps);
            drop(gpu.stream().upload(&mut eps, staged)?);
            let mut on_device = scratch.device(k, t.pairs);
            // The staging comes home, its last copy waited for by the
            // phase.
            phase.run_share(
                (k, count),
                gpu,
                ring,
                scratch.pinned(k, t.staging),
                b_ia,
                &part(&eps, 0, a),
                &part(&eps, a, v),
                &mut scratch.device(k, t.scratch),
                &mut on_device,
            )?;
            let host = gpu
                .stream()
                .download(scratch.pinned(k, t.h_pairs), &on_device)?
                .sync()?;
            Ok(host[..2 * a * a].to_vec())
        })?;
        phase.gather(&shares, &mut out.pairs);
        out.energy = sum(&out.pairs, a);
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The case `name` of `data/mp2.json`, and its row of `mp2_density.json`'s
/// `energy_cases`, which names its committed C and ε.
fn case(name: &str) -> (Value, Value) {
    let text = std::fs::read_to_string(common::data("mp2_density.json")).unwrap();
    let manifest: Value = serde_json::from_str(&text).unwrap();
    let row = manifest["energy_cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == name)
        .unwrap_or_else(|| {
            panic!(
                "no committed orbitals for {name}; write them with {}",
                common::REGENERATE
            )
        })
        .clone();
    (reference_case("mp2.json", name), row)
}

/// The plan of `mp2.json`'s case `name` over `devices` logical GPUs of
/// card 0, the manager at `[eri] mem_per_gpu = eri_limit` and the pair
/// phase at `grant` (each `None` its default), budgeted and run, its
/// staleness guard on the committed orbitals held.
fn ran(name: &str, devices: usize, eri_limit: Option<u64>, grant: Option<usize>) -> Plan<Run> {
    let (case, row) = case(name);
    let system = System::new(
        &case,
        row["c"].as_str().unwrap(),
        row["epsilon"].as_str().unwrap(),
    );
    let (_, _, _, a, v) = system.counts();
    // The transform's batch of one row, as the `eri` step folds it for
    // `mp2_pairs`.
    let eri_least = EriManager::transform_least(&system.dims, (a, v));
    let shared = Shared {
        system,
        eri_limit,
        eri_least,
        own: Own { grant },
    };
    let plan = common::ran(shared, devices, Probe);
    check_guard(name, plan.output(Probe).roothaan);
    plan
}

/// The reference case `name` on one GPU at the defaults, E_os, E_ss and
/// E_corr held to PySCF's at [`BAR`].
fn check(name: &str) {
    let _card = fb_core_gpu::device::hold_the_card();
    let plan = ran(name, 1, None, None);
    let (case, _) = case(name);
    let [os, ss] = plan.output(Probe).energy;
    for (what, got, key) in [
        ("E_os", os, "e_os"),
        ("E_ss", ss, "e_ss"),
        ("E_corr", os + ss, "e_corr"),
    ] {
        let want = case[key].as_f64().unwrap();
        let miss = (got - want).abs();
        println!("{name} {what}: {got:.12} against {want:.12}, {miss:.1e}");
        assert!(miss <= BAR, "{name} {what}: {got} against {want}");
    }
    let phase = plan.bus().shared().phase();
    println!(
        "{name}: {} frozen; pair blocks of {} ({})",
        plan.bus().shared().frozen,
        phase.width(),
        if phase.resident() {
            "resident"
        } else {
            "streamed"
        }
    );
}

/// Water in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_all_electrons_matches_pyscf() {
    check("h2o_ccpvdz");
}

/// Water in cc-pVDZ, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_its_core_frozen_matches_pyscf() {
    check("h2o_ccpvdz_fc");
}

/// Water in cc-pCVDZ over cc-pCVDZ-acCD-6-6, the core-valence set with
/// every electron correlated: the oxygen 1s pairs the tight functions are
/// there for.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_the_core_valence_set_with_all_electrons_matches_pyscf() {
    check("h2o_ccpcvdz_ae");
}

/// The ammonium cation in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonium_with_all_electrons_matches_pyscf() {
    check("nh4_ccpvdz");
}

/// Carbon monoxide in cc-pVTZ, f shells reached, both 1s cores frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxide_with_its_cores_frozen_matches_pyscf() {
    check("co_ccpvtz");
}
