//! The analysis of PySCF's DF-RHF Hessians (`tests/data/frequencies.json`,
//! a copy of `fb-steps`' written by its `frequencies_reference.py`) on
//! gpu0 (tier 4), by a probe step on a bus of its own; the rigid basis
//! on the host.
//!
//! **The bar, by analysis, one run.** The Hessian in is PySCF's, so a
//! frequency's distance from PySCF's is the two eigensolves' rounding,
//! about `n ε max|λ|`, a relative 1e-14 of the largest mode carried to a
//! wavenumber through `√λ`, under 1e-9 cm⁻¹ here, and the two codes'
//! CODATA years, about 1e-8 of the frequency, 4e-5 cm⁻¹ at 4000: both
//! far under the 1e-3 cm⁻¹ `docs/hessian.md`, "The bars", sets for the
//! end-to-end Hessian. The projected modes' eigenvalues are the
//! projection's rounding, `ε` of the largest times the order, held under
//! 1e-10 of it.
use std::sync::Arc;

use fb_core::constants::ISOTOPE_MASSES;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Backing, Budget, Caps, Kind, Ledger, LockId};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use serde_json::Value;

use super::*;

/// A frequency's distance from PySCF's, cm⁻¹.
const FREQUENCY_TOLERANCE: f64 = 1e-3;
/// The projected modes' largest |λ| over the largest of all.
const PROJECTED_TOLERANCE: f64 = 1e-10;

/// One case of the reference.
struct Case {
    /// The atoms' masses, daltons, the most abundant isotope's.
    masses: Vec<f64>,
    /// The atoms' positions, bohr.
    positions: Vec<Double3>,
    /// The Hessian, `3 n_atom` square, hartree/bohr².
    hessian: Vec<f64>,
    /// PySCF's frequencies, cm⁻¹, ascending.
    frequencies: Vec<f64>,
}

/// Case `name` of `frequencies.json`.
fn case(name: &str) -> Case {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/frequencies.json");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap();
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    let atoms = case["atoms"].as_array().unwrap();
    let masses = atoms
        .iter()
        .map(|a| ISOTOPE_MASSES[usize::try_from(a["z"].as_u64().unwrap()).unwrap()])
        .collect();
    let positions = atoms
        .iter()
        .map(|a| {
            let p = floats(&a["bohr"]);
            Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            }
        })
        .collect();
    Case {
        masses,
        positions,
        hessian: floats(&case["hessian"]),
        frequencies: floats(&case["frequencies"]),
    }
}

/// The probe's bus: the case and gpu0.
struct Run {
    ledger: Ledger,
    case: Probed,
    probe: Slot<Analysed>,
}

/// What the probe reads: the case, and the locks its budget queries.
struct Probed {
    case: Case,
    locks: Locks,
}

impl Bus for Run {
    type Shared = Probed;
    fn shared(&self) -> &Probed {
        &self.case
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.case.locks
    }
}

/// What the analysis left.
struct Analysed {
    vibrations: Option<Vibrations>,
    frequencies: Vec<f64>,
    /// L, `3 n_atom` doubles a mode.
    modes: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The analysis's layouts at syevd's `lwork`, and the pinned span V
/// comes down into.
fn layouts(n_atom: usize, lwork: usize) -> (Layout, Layout, Harmonic, Span<f64>) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let harmonic = Harmonic::new(&mut device, &mut pinned, n_atom, lwork);
    let v = pinned.span(9 * n_atom * n_atom);
    (device, pinned, harmonic, v)
}

impl Step<Run> for Probe {
    const NAME: &'static str = "harmonic probe";
    type Output = Analysed;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Analysed> {
        &bus.probe
    }

    fn placement(_: &Probed) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(probed: &Probed, budget: &Budget<'_>) -> Result<Analysed> {
        let n_atom = probed.case.masses.len();
        let lwork = probed
            .locks
            .query(budget, GPU0, |gpu0| gpu0.syevd_lwork(3 * n_atom))?;
        let (device, pinned, _, _) = layouts(n_atom, lwork);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(Analysed {
            vibrations: None,
            frequencies: vec![0.0; 3 * n_atom],
            modes: vec![0.0; 9 * n_atom * n_atom],
        })
    }

    fn compute(
        out: &mut Analysed,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let case = &view.shared().case;
        let gpu = held.gpu(GPU0);
        let n_atom = case.masses.len();
        let (_, _, harmonic, v) = layouts(n_atom, gpu.syevd_lwork(3 * n_atom)?);
        out.vibrations = Some(harmonic.analyse(
            gpu,
            scratch,
            (&case.masses, &case.positions),
            &case.hessian,
            &mut out.frequencies,
            None,
            Some((v, &mut out.modes)),
        )?);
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The analysis of `case` on device 0, NaN-filled: what it found, its
/// frequencies and its modes L.
fn analyse(case: Case) -> (Vibrations, Vec<f64>, Vec<f64>) {
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), true),
        case: Probed {
            case,
            locks: Locks::new(&devices),
        },
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(Probe);
    let vibrations = out.vibrations.unwrap();
    let frequencies = out.frequencies[..vibrations.modes].to_vec();
    let n = out.frequencies.len();
    let modes = out.modes[..n * vibrations.modes].to_vec();
    (vibrations, frequencies, modes)
}

/// Each frequency within the module's bar of PySCF's, the projected
/// modes' eigenvalues within theirs, and each mode's column of V,
/// `√m L`, signed by [`orient_columns`]' convention: its first element
/// within `10⁻⁶` of its largest magnitude positive.
fn check(name: &str, modes: usize) {
    let case = case(name);
    let reference = case.frequencies.clone();
    let masses = case.masses.clone();
    let (vibrations, frequencies, l) = analyse(case);
    println!(
        "{name}: {frequencies:?} against {reference:?}; projected |λ| {:.1e} of the largest",
        vibrations.projected
    );
    assert_eq!(vibrations.modes, modes, "{name}");
    assert_eq!(reference.len(), modes, "{name}");
    for (ours, theirs) in frequencies.iter().zip(&reference) {
        assert!(
            (ours - theirs).abs() <= FREQUENCY_TOLERANCE,
            "{name}: {ours} cm⁻¹ against PySCF's {theirs}"
        );
    }
    assert!(
        vibrations.projected <= PROJECTED_TOLERANCE,
        "{name}: projected {:e}",
        vibrations.projected
    );
    let n = 3 * masses.len();
    for (j, mode) in l.chunks_exact(n).enumerate() {
        let v: Vec<f64> = (0..n).map(|x| mode[x] * masses[x / 3].sqrt()).collect();
        let largest = v.iter().fold(0.0_f64, |a, e| a.max(e.abs()));
        let sign = v
            .iter()
            .find(|e| e.abs() >= (1.0 - 1e-6) * largest)
            .copied()
            .unwrap_or(0.0);
        assert!(
            sign > 0.0,
            "{name}: mode {j}'s sign element {sign} of {v:?}"
        );
    }
}

/// Water at its DF-RHF/cc-pVDZ minimum: PySCF's Hessian in, its three
/// frequencies out within 1e-3 cm⁻¹ of `thermo.harmonic_analysis`'s at
/// the same masses, and the six projected modes' eigenvalues under
/// 1e-10 of the largest, each mode signed by the recipes' convention.
/// Catches a wrong mass, a wrong conversion, a projection that leaves a
/// rigid motion or drops an internal one, a mode taken for the wrong
/// one, and a mode left with the solver's sign. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_frequencies_at_its_minimum_match_pyscfs() {
    check("h2o", 3);
}

/// Carbon dioxide along (1, 2, 2) / 3, off every axis: `3 n_atom − 5`
/// frequencies, four, the bend twice, each within 1e-3 cm⁻¹ of PySCF's,
/// and the five projected modes' eigenvalues under 1e-10 of the
/// largest. Catches a linear molecule's sixth rigid motion kept, which
/// would drop a real mode. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_linear_molecule_keeps_3_n_atom_less_5_frequencies() {
    check("co2", 4);
}

/// The rigid basis on the host: six vectors for bent water, five for
/// linear carbon dioxide off every axis, three for one atom, each set
/// orthonormal within 1e-14.
#[test]
fn the_rigid_basis_is_orthonormal_and_drops_a_linear_axis() {
    let (h2o, co2) = (case("h2o"), case("co2"));
    for (masses, positions, count) in [
        (&h2o.masses[..], &h2o.positions[..], 6),
        (&co2.masses[..], &co2.positions[..], 5),
        (&h2o.masses[..1], &h2o.positions[..1], 3),
    ] {
        let n = 3 * masses.len();
        let mut q = vec![f64::NAN; RIGID * n];
        let k = rigid_basis(masses, positions, &mut q);
        assert_eq!(k, count, "{} atoms", masses.len());
        for a in 0..k {
            for b in 0..k {
                let dot: f64 = (0..n).map(|i| q[a * n + i] * q[b * n + i]).sum();
                let expected = f64::from(u8::from(a == b));
                assert!((dot - expected).abs() <= 1e-14, "{a}, {b}: {dot}");
            }
        }
    }
}
