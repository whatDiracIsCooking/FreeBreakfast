//! The DF-RHF gradient's two-electron terms (tier 4) against PySCF's
//! `df.grad.rhf` over the same documents and geometry, the `df_rhf` cases
//! of fb-integrals-host's `tests/data/gradient.json` (written by
//! `tools/emit/gradient_reference.py`, its provenance inside): H₂O, NH₄⁺
//! and a distorted H₂O in cc-pVDZ / cc-pVDZ-JKFIT, H₂O in cc-pVDZ /
//! cc-pVDZ-acCD-6-6 and in cc-pVTZ / cc-pVTZ-JKFIT, and a skew ZnH₂ in
//! cc-pVTZ / cc-pVTZ-acCD-6-6, g shells on the zinc and l = 7 and 8 in
//! its fitting set, a slow case (`docs/testing.md`, "Slow cases"). Each at
//! the tree's own converged DF-RHF orbitals, which fb-integrals-host
//! commits (its `tests/data/orbitals_reference.py`, from fb-steps' run
//! directories), unscreened (`schwarz_threshold = 0`) as their runs were.
//! Each run is a plan of two steps on GPU 0, as the steps run them: one
//! that builds the manager's B from the host's metric, and a probe that
//! makes the guard's J/K call and then `EriManager::gradient`, split, at
//! `D = 2 C_o C_oᵀ` and `C_o`. Coulomb's term is the pass's Coulomb
//! three-center term plus the host's `Σ Wᴶ d(P|Q)/dR`, exchange's its
//! exchange three-center term plus `Σ Wᴷ d(P|Q)/dR`
//! (`fb_integrals_host::df_gradient::two_electron_term`). The total is
//! composed as the `gradient` step composes it, from crate functions
//! alone: `fb_integrals_host::df_gradient`'s one-electron terms at D and
//! `W = 2 C_o ε_o C_oᵀ`, the two terms above and its sum. The one-electron
//! terms apart are fb-integrals-host's (`tests/gradient.rs`); the total
//! through the chain, water's in cc-pVDZ, fb-steps'.
//!
//! **The bars, one run, the C++ `df_rhf` test's.** Every component of each
//! term and of the total within 1e-8 hartree/bohr of PySCF's, set by the
//! SCF's tolerance: a term is not stationary in the orbitals, so it moves
//! at first order in their residual, a commutator of 1e-10 through
//! derivative integrals of a few hartree/bohr, and the two integral codes
//! agree to about 1e-12. The total's sum over the atoms, per axis, within
//! 1e-9: zero by translational invariance in exact arithmetic, the terms'
//! residual errors cancelling but for the three-center term's, whose aux
//! centre is derived on its own (`docs/gradient.md`, "Which centre is
//! derived").
//!
//! **The staleness guard.** Before the pass, one J/K call at the committed
//! C builds `G = J − K/2` of D, and with the host's `H = T + V` and S,
//! `max |F C − S C ε|`, `F = H + G`, is held under 1e-8, the generator's
//! own check of the arrays: the SCF stopped at a commutator of 1e-10,
//! times about `‖C⁻¹‖ < 1e2`. A tree whose integrals, normalization or AO
//! order moved fails it, naming the command that writes the arrays again.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::lower_index;
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{Density, EriDims, EriManager, GradientInto, JkSum};
use fb_integrals_host::df_gradient::{one_electron_terms, sum, two_electron_term};
use serde_json::Value;

/// The bar on each component of a term, hartree/bohr.
const TERM_BAR: f64 = 1e-8;
/// The bar on the total's sum over the atoms, per axis, hartree/bohr.
const SUM_BAR: f64 = 1e-9;
/// The staleness guard's bar on `max |F C − S C ε|`.
const ROOTHAAN_BAR: f64 = 1e-8;
/// The command that writes the committed orbitals again.
const REGENERATE: &str = "OMP_NUM_THREADS=6 uv run --frozen --group tools python \
                          integrals/host/tests/data/orbitals_reference.py";

struct Shared {
    molecule: Molecule,
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// The committed C, `n × n` column-major, and ε.
    c: Vec<f64>,
    eps: Vec<f64>,
    /// The doubly occupied orbitals.
    nocc: usize,
    /// The host's core Hamiltonian and overlap, `n × n` column-major.
    h: Vec<f64>,
    s: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Probed>,
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The manager and the metric it is built from.
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's, which a builder and a reader of it
/// declare.
fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

#[derive(Clone, Copy)]
struct EriS;

impl Step<Run> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        // `[eri]` as the runs that wrote the orbitals had it: no Schwarz
        // screen, a ring of two.
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), (0, 0), budget);
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager,
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = held.gpu(g).stream().upload(metric, staging)?.sync()?;
        }
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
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

/// The probe's buffers and what it leaves on the host.
struct Probed {
    c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    /// The guard's `max |F C − S C ε|`.
    roothaan: f64,
    /// The fitted pairs the pass leaves, `n_aux × n_occ²`.
    pairs: Vec<f64>,
    /// Coulomb's three-center term and Wᴶ, then exchange's and Wᴷ.
    three_center: [Vec<f64>; 2],
    w: [Vec<f64>; 2],
}

#[derive(Clone, Copy)]
struct Probe;

/// `a b`, both `n × n` column-major.
fn product(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    (0..n * n)
        .map(|at| {
            let (i, j) = (at % n, at / n);
            (0..n).map(|k| a[i + n * k] * b[k + n * j]).sum()
        })
        .collect()
}

/// `max |F C − S C ε|`, `F = H + G`, all `n × n` column-major.
fn roothaan(s: &Shared, g: &[f64]) -> f64 {
    let n = s.dims.n_ao;
    let f: Vec<f64> = s.h.iter().zip(g).map(|(h, g)| h + g).collect();
    let fc = product(n, &f, &s.c);
    let sc = product(n, &s.s, &s.c);
    (0..n * n)
        .map(|at| (fc[at] - sc[at] * s.eps[at / n]).abs())
        .fold(0.0, f64::max)
}

impl Step<Run> for Probe {
    const NAME: &'static str = "gradient probe";
    type Output = Probed;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Probed> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probed> {
        let (n, q, o, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.nocc, s.basis.natoms() as usize);
        let (device, pinned) = EriManager::gradient_scratch(&s.dims, n_atom);
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        Ok(Probed {
            c: budget.device(0, n * n),
            d: budget.device(0, n * n),
            g: budget.device(0, n * n),
            staging: Some(budget.pinned(0, n * n)),
            roothaan: f64::NAN,
            pairs: vec![0.0; q * o * o],
            three_center: [vec![0.0; 3 * n_atom], vec![0.0; 3 * n_atom]],
            w: [vec![0.0; q * q], vec![0.0; q * q]],
        })
    }

    fn compute(
        out: &mut Probed,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, o) = (s.dims.n_ao, s.nocc);
        let manager = &view.read(EriS).manager;

        // The guard: G of the committed orbitals' density, one pass.
        let density: Vec<f64> = (0..n * n)
            .map(|at| {
                let (a, b) = (at % n, at / n);
                2.0 * (0..o).map(|i| s.c[a + n * i] * s.c[b + n * i]).sum::<f64>()
            })
            .collect();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.c);
        staging = (held.gpu(0).stream()).upload(&mut out.c, staging)?.sync()?;
        staging.copy_from_slice(&density);
        staging = (held.gpu(0).stream()).upload(&mut out.d, staging)?.sync()?;
        let (j_weight, k_weight) = ([1.0], [-0.5]);
        let mut sums = [JkSum {
            j: &j_weight,
            k: &k_weight,
            into: part_mut(&mut out.g, 0, n * n),
        }];
        let d = [Density::Dense(part(&out.d, 0, n * n))];
        manager.build_jk(&s.dims, &s.basis, held, (&d, false), &mut sums)?;
        staging = held.gpu(0).stream().download(staging, &out.g)?.sync()?;
        out.roothaan = roothaan(s, &staging);
        out.staging = Some(staging);

        // The pass, split, as the `df_gradient` step calls it.
        let [three_center, g_k] = &mut out.three_center;
        let [w, w_k] = &mut out.w;
        manager.gradient(
            &s.dims,
            (&s.basis, &s.aux),
            held,
            scratch,
            part(&out.d, 0, n * n),
            &[(part(&out.c, 0, n * o), o, -1.0)],
            None,
            &mut out.pairs,
            GradientInto {
                three_center,
                w,
                exchange: Some((g_k.as_mut_slice(), w_k.as_mut_slice())),
            },
        )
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

/// `file` of fb-integrals-host's `tests/data/`, where the gradient's
/// reference and the committed orbitals live.
fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../host/tests/data")
        .join(file)
}

/// The committed array `<stem>_<key>.npy` of `shape`.
fn read(stem: &str, key: &str, shape: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_into(&data(&format!("{stem}_{key}.npy")), shape, &mut out)
        .unwrap_or_else(|e| panic!("{e}; write it again with {REGENERATE}"));
    out
}

/// A packed lower triangle `n (n + 1) / 2` as the full `n × n`.
fn unpack(n: usize, packed: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = packed[lower_index(p, r)];
            full[p + n * r] = v;
            full[r + n * p] = v;
        }
    }
    full
}

/// The case `name` of `gradient.json`'s `df_rhf`.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(data("gradient.json")).unwrap()).unwrap();
    json["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// An `n_atom × 3` reference, its rows in turn.
fn rows(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The bus of `case` on GPU 0, with its committed orbitals.
fn bus(case: &Value) -> Arc<Run> {
    let name = case["name"].as_str().unwrap();
    let charge = case["charge"].as_i64().unwrap() as i32;
    let m = fb_io::xyz::read_xyz(&data(&format!("{name}.xyz")), charge, 1).unwrap();
    let basis = fb_io::basis::resolve_basis(case["basis"].as_str().unwrap())
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis(case["aux_basis"].as_str().unwrap())
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    assert_eq!(n, case["nao"].as_u64().unwrap() as usize, "{name}: nao");
    let metric = unpack(q, &fb_integrals_host::df_metric::metric(&aux));
    let charges = fb_integrals_host::v_potential_en::point_charges(&m);
    let t = fb_integrals_host::t_kinetic::kinetic(&basis);
    let v = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let h = unpack(n, &t.iter().zip(&v).map(|(t, v)| t + v).collect::<Vec<_>>());
    let s = unpack(n, &fb_integrals_host::s_overlap::overlap(&basis));
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        shared: Shared {
            molecule: m,
            basis,
            aux,
            dims,
            metric,
            c: read(name, "c", &[n, n]),
            eps: read(name, "epsilon", &[n]),
            nocc: case["electrons"].as_u64().unwrap() as usize / 2,
            h,
            s,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    })
}

/// `name`'s Coulomb and exchange terms against PySCF's within
/// [`TERM_BAR`], after the guard.
fn check(name: &str) {
    let case = case(name);
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus(&case)).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(Probe);
    let aux = &plan.bus().shared().aux;
    assert!(
        out.roothaan <= ROOTHAAN_BAR,
        "{name}: max |F C − S C ε| = {:e}: the committed orbitals are stale; write them again \
         with {REGENERATE}",
        out.roothaan
    );
    let mut report = format!("{name}: F C − S C ε {:.1e}", out.roothaan);
    let mut worst_all = 0.0_f64;
    let mut held = |key: &str, got: &[f64], want: &[f64]| {
        assert_eq!(got.len(), want.len(), "{name} {key}: n_atom × 3");
        let worst = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    };
    let [coulomb, exchange] =
        [0, 1].map(|t| two_electron_term(aux, None, &out.three_center[t], &out.w[t]));
    held("coulomb", &coulomb, &rows(&case["terms"]["coulomb"]));
    held("exchange", &exchange, &rows(&case["terms"]["exchange"]));
    // The total, composed as the `gradient` step composes it: the
    // one-electron terms at D and W, the two passes' terms, the sum.
    let s = plan.bus().shared();
    let n = s.dims.n_ao;
    let weighted = |w: &dyn Fn(usize) -> f64| -> Vec<f64> {
        (0..n * n)
            .map(|at| {
                let (a, b) = (at % n, at / n);
                (0..s.nocc)
                    .map(|i| w(i) * s.c[a + n * i] * s.c[b + n * i])
                    .sum()
            })
            .collect()
    };
    let d = weighted(&|_| 2.0);
    let w = weighted(&|i| 2.0 * s.eps[i]);
    let [kinetic, potential, overlap, nuclear] = one_electron_terms(&s.basis, &s.molecule, &d, &w);
    let mut total = vec![0.0; kinetic.len()];
    sum(
        &[
            Some(kinetic.as_slice()),
            Some(&potential),
            Some(&overlap),
            Some(&coulomb),
            Some(&exchange),
            Some(&nuclear),
        ],
        &mut total,
        None,
    );
    held("total", &total, &rows(&case["total"]));
    let n_atom = total.len() / 3;
    let drift = (0..3)
        .map(|k| (0..n_atom).map(|a| total[3 * a + k]).sum::<f64>().abs())
        .fold(0.0, f64::max);
    report += &format!("; sum over atoms {drift:.1e}");
    println!("{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
    assert!(drift <= SUM_BAR, "{report}");
}

/// Water in cc-pVDZ / cc-pVDZ-JKFIT.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o_ccpvdz");
}

/// The ammonium cation in cc-pVDZ / cc-pVDZ-JKFIT: a charge, five atoms.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonium_in_cc_pvdz_matches_pyscf() {
    check("nh4_ccpvdz");
}

/// A distorted water in cc-pVDZ / cc-pVDZ-JKFIT: no symmetry to hide a
/// sign.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn distorted_water_in_cc_pvdz_matches_pyscf() {
    check("h2o_distorted_ccpvdz");
}

/// Water in cc-pVDZ over the generated cc-pVDZ-acCD-6-6 aux set, general
/// contractions, oxygen's through g.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_over_cc_pvdz_accd_matches_pyscf() {
    check("h2o_ccpvdz_accd");
}

/// Water in cc-pVTZ / cc-pVTZ-JKFIT: f orbital shells.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvtz_matches_pyscf() {
    check("h2o_ccpvtz");
}

/// A skew ZnH₂ in cc-pVTZ / cc-pVTZ-acCD-6-6: g orbital shells on the
/// zinc, the first through the derivative integrals, and its fitting set's
/// l = 7 and 8. Slow: the pass over the larger sets.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn zinc_hydride_in_cc_pvtz_matches_pyscf() {
    if fast_tests() {
        return;
    }
    check("znh2_ccpvtz_accd");
}
