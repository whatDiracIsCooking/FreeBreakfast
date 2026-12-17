//! The `df_cubic` step on a card (tier 4): the skew water in cc-pVDZ over
//! cc-pVDZ-JKFIT, the SCF loaded from the case's run directory
//! (`common::loaded`), then `hessian_shell`, `hessian_response` with the
//! first-order stacks the cubic requests, `df_gradient` and the step.
//!
//! **The perturbation.** The step's first-order orbitals are replaced by a
//! given perturbation along one coordinate z: a first run writes
//! `hessian_response`'s files (the unperturbed chain with the step, run
//! once a process and shared with the E1 case, `wide`), U and S^x are set to zero in them for every
//! coordinate but z, and a second run loads them. So the step's `C^w = C
//! U^w_o` is the response's own `C^z` at w = z and zero elsewhere, while
//! each coordinate's fit still moves with the integrals.
//!
//! **What it is the derivative of.** Let `H_xy(R, C)` be the Hessian's fit
//! part at fixed orbitals: `df_hessian`'s three-centre and cross terms and
//! the `hessian` step's metric term `Σ W d²(P|Q)`, the fit relaxed, at
//! orbitals C (D = 2 C Cᵀ). Along `δ ↦ (R + δ e_z, C + δ C^z)` its
//! derivative is, by the 2n + 1 rule in the fit alone (c and d are
//! stationary; the orbitals' path is given and linear, so it has no second
//! order), every term of the page's E3, E2 and E1 fit parts in which the
//! orbitals move along z only. For x, y ≠ z that is the step's symmetrized
//! element `(x, y, z)` exactly: its splits `(xz|y)` and `(yz|x)` take the
//! fit's first order along y and x, which is the integrals' alone since
//! `C^x = C^y = 0`, and every orbital first order the element reads is z's.
//! Where x or y is z the symmetrized element also takes the orbitals'
//! motion along the geometric index that is z, which the difference holds
//! fixed, so those elements are not compared; the symmetrized sum is the
//! page's, and it is held whole by the references of #2796 (`cubic`).
//!
//! **The difference.** It is committed (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"):
//! `tests/data/df_cubic_device_fd.json`, written by
//! `writes_the_difference_references` (`common::fd::command`). It holds
//! the Hessian's fit part, Coulomb's and exchange's, at the undisplaced
//! point (the guard's value), their central difference `(f(h) − f(−h)) /
//! 2h`, h = 1e-4 bohr, and their third difference `(f(2a) − 2 f(a) + 2
//! f(−a) − f(−2a)) / 2a³` at a = 2e-2, each evaluated by a probe of a
//! manager built at the displaced geometry: the pairs fitted at the
//! displaced orbitals by `EriManager::transform` and `EriManager::fit`,
//! `EriManager::hessian`'s explicit and cross terms, and the metric's
//! `metric_hessian` at Wᴶ and Wᴷ. The step is held to it within twice the
//! difference's error, bounded by:
//!
//! - **Truncation** `h² max|f‴| / 6`, f‴ from the third difference.
//! - **Rounding** `ε_f / h` and, on the step's side, `ε_f`, with `ε_f =
//!   n_aux n_ao ε κ(L) max|f|`: every term is a sum over the fit, whose
//!   rounding the triangular solves carry through `L⁻¹`, κ(L) the metric's
//!   Cholesky factor's condition number (computed here), the bound
//!   `cubic_first_order_device.rs` holds the same passes to.
//!
//! The guard holds the probe's undisplaced terms to `ε_f`.
//!
//! Beside them, the step's placement (`docs/cubic.md`, "Steps"): the
//! manager's lock. NaN-filled, under the allocation record (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;
use std::marker::PhantomData;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use common::{fd, max_abs};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{CrossSide, EriDims, EriManager, HessianInto, ResidentScratch, Store};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_steps::{
    CoreHamiltonianStep, DfCubicStep, DfGradient, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep, Scf,
    ScfStep,
};

/// The difference's step and the third difference's, bohr.
const H: f64 = 1e-4;
const A: f64 = 2e-2;
/// The coordinate the perturbation is along: the first hydrogen's y.
const Z: usize = 4;
/// The test's name, its reference's file.
const TEST: &str = "df_cubic_device";
/// The orbital and aux sets of the case.
const SETS: (&str, &str) = ("cc-pvdz", "cc-pvdz-jkfit");

/// The chain to the SCF, loaded, then `hessian_shell`, `hessian_response`
/// with the first-order stacks the cubic requests (asked by hand, for the
/// plan without the step), `df_gradient` and, with `cubic`, the step;
/// `edit` applied to the config.
fn executed(cubic: bool, edit: impl FnOnce(&mut fb_steps::Config)) -> Plan<MainBus> {
    let (plan, executor) = budgeted(cubic, edit, Backing::Real).unwrap();
    // A plan of the test's own makes the directory `fb_steps::run` would,
    // after setup, which refuses one that exists.
    if let Some(dir) = &plan.bus().shared().config.output {
        std::fs::create_dir_all(dir).unwrap();
    }
    let times = plan.execute(&executor).expect("the chain runs");
    assert!(plan.output(ScfStep).converged());
    if cubic {
        let step = times
            .iter()
            .find(|t| t.name == "df_cubic")
            .expect("the step ran");
        assert!(
            step.locks.contains(&LockId::Manager(ManagerId::Eri)),
            "it took {:?}",
            step.locks
        );
    }
    plan
}

/// [`executed`]'s plan, budgeted on `backing` and not run, or its
/// refusal.
fn budgeted(
    cubic: bool,
    edit: impl FnOnce(&mut fb_steps::Config),
    backing: Backing,
) -> Result<(Plan<MainBus>, Executor)> {
    let mut config = common::loaded("h2o_skew_ccpvdz", "[hessian]\n");
    edit(&mut config);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(HessianShellStep)
        .add(HessianResponseStep)
        .add(DfGradient::<Scf>(PhantomData))
        .request(
            HessianResponseStep,
            fb_steps::ResponseRequest {
                first_order: true,
                ..Default::default()
            },
        );
    if cubic {
        dag.add(DfCubicStep);
    }
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag.build(MainBus::setup(config, backing)?)?;
    plan.budget(&executor)?;
    Ok((plan, executor))
}

/// `hessian_response`'s files written into a fresh directory, beside the
/// SCF's, then U and S^x zeroed there for every coordinate but [`Z`]: the
/// directory the perturbed runs load from.
fn perturbed_input() -> std::path::PathBuf {
    let wide = wide();
    let dir = common::fresh_output("df_cubic_device_perturbed");
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(&wide.dir).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
        }
    }
    let (n, o, x) = wide.shape;
    for (file, shape) in [
        ("orbital_response.npy", [x, o, n - o]),
        ("overlap_derivative_whole_mo.npy", [x, n, n]),
    ] {
        let path = dir.join(file);
        let mut data = vec![0.0; shape.iter().product()];
        fb_io::npy::read_npy_c_into(&path, &shape, &mut data).unwrap();
        let per = shape[1] * shape[2];
        for (w, slab) in data.chunks_mut(per).enumerate() {
            if w != Z {
                slab.fill(0.0);
            }
        }
        fb_io::npy::write_npy_c(&path, &shape, &data).unwrap();
    }
    dir
}

/// The unperturbed chain with the step, run once a process and shared by
/// the cases: the directory it wrote `hessian_response`'s files into,
/// beside the SCF's; the step's six groups, E3's, E2's then E1's, each
/// Coulomb's then exchange's; its width; the key its widest run takes;
/// and `(n_ao, n_occ, 3 n_atom)`.
struct Wide {
    dir: std::path::PathBuf,
    groups: Vec<Vec<f64>>,
    width: usize,
    widest: u64,
    shape: (usize, usize, usize),
}

fn wide() -> &'static Wide {
    static WIDE: std::sync::OnceLock<Wide> = std::sync::OnceLock::new();
    WIDE.get_or_init(|| {
        let dir = common::fresh_output("df_cubic_device_wide");
        let written = dir.clone();
        let plan = executed(true, move |c| {
            c.output = Some(written);
            c.options_mut::<HessianResponseStep>().write = Some(true);
        });
        let out = plan.output(DfCubicStep);
        let shared = plan.bus().shared();
        let dims = &shared.dims;
        let x = 3 * dims.n_atom;
        let aux = shared.aux.as_ref().unwrap();
        Wide {
            groups: [out.e3(), out.e2(), out.e1()]
                .into_iter()
                .flatten()
                .map(<[f64]>::to_vec)
                .collect(),
            width: out.width(),
            widest: DfCubicStep::mem_per_gpu(dims, aux, shared.num_gpus(), x),
            shape: (dims.n_ao, dims.n_beta, x),
            dir,
        }
    })
}

/// The step over the perturbed input.
fn perturbed(input: &Path) -> Plan<MainBus> {
    let input = input.to_path_buf();
    executed(true, move |c| {
        c.input = Some(input);
        c.options_mut::<HessianResponseStep>().load = true;
    })
}

// ---- The probe: the Hessian's fit part at a store, at a geometry. ----

/// What the probe's plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    least: (usize, usize),
    n_occ: usize,
    /// The orbitals, `n_ao × n_occ`.
    orbitals: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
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

struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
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
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), s.least, budget);
        lock_eri_and_gpu0(budget);
        Ok(Eri {
            manager,
            metric: budget.device(0, q * q),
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
        out.staging = Some(
            held.gpu(0)
                .stream()
                .upload(&mut out.metric, staging)?
                .sync()?,
        );
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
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

/// The probe's buffers and its result: the Hessian's fit part, Coulomb's
/// then exchange's, `(3 n_atom)²` each, one after the other.
struct ProbeOutput {
    c_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    m1: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    terms: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The Hessian's scratch at one pair, the fit's past it.
fn pasts(s: &Shared) -> [(usize, usize); 2] {
    let n_atom = s.basis.natoms() as usize;
    let h = EriManager::hessian_scratch(&s.dims, n_atom, 1, (0, 0));
    [h, EriManager::fit_scratch(&s.dims, h)]
}

fn up(
    gpu: &fb_core_gpu::device::GpuResources,
    (to, staging): &mut (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    data: &[f64],
) -> Status {
    let mut h = staging.take().expect("the staging is home");
    h.copy_from_slice(data);
    *staging = Some(gpu.stream().upload(to, h)?.sync()?);
    Ok(())
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, s.n_occ);
        let [_, end] = pasts(s);
        budget.scratch(0, Kind::Device, end.0);
        budget.scratch(0, Kind::Pinned, end.1);
        lock_eri_and_gpu0(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(ProbeOutput {
            c_dev: staged(n * o),
            d_dev: staged(n * n),
            m1: staged(3 * q * q),
            terms: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (dims, b) = (&s.dims, (&s.basis, &s.aux));
        let (n, q, o) = (dims.n_ao, dims.n_aux, s.n_occ);
        let x = 3 * s.basis.natoms() as usize;
        let eri = &view.read(EriS).manager;
        let [h_end, _] = pasts(s);
        let mut h_scratch = ResidentScratch::new(scratch, (0, 0));
        let mut f_scratch = ResidentScratch::new(scratch, h_end);

        // The pairs fitted at the orbitals, and Wᴷ = Σ c cᵀ.
        up(held.gpu(0), &mut out.c_dev, &s.orbitals)?;
        let cp = part(&out.c_dev.0, 0, n * o);
        let mut c = vec![0.0; q * o * o];
        eri.transform(dims, &s.basis, held, (cp, o), (cp, o), &mut c)?;
        let partner = c.clone();
        let mut wk = vec![0.0; q * q];
        eri.fit(
            dims,
            held,
            &mut f_scratch,
            usize::MAX,
            &mut c,
            &partner,
            &mut wk,
        )?;
        let d: Vec<f64> = (0..q)
            .map(|p| 2.0 * (0..o).map(|i| c[p + q * (i + o * i)]).sum::<f64>())
            .collect();
        let wj: Vec<f64> = (0..q * q).map(|e| -0.5 * d[e % q] * d[e / q]).collect();
        let mut density = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                density[i + n * j] = 2.0
                    * (0..o)
                        .map(|k| s.orbitals[i + n * k] * s.orbitals[j + n * k])
                        .sum::<f64>();
            }
        }
        up(held.gpu(0), &mut out.d_dev, &density)?;
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        up(held.gpu(0), &mut out.m1, &m1)?;

        // The explicit and cross terms, Coulomb's and exchange's apart.
        let (cp, dp) = (part(&out.c_dev.0, 0, n * o), part(&out.d_dev.0, 0, n * n));
        let mut t = [vec![0.0; x * x], vec![0.0; x * x]];
        let mut cross = [vec![0.0; x * x], vec![0.0; x * x]];
        let side = CrossSide {
            slab: &c[..],
            left: cp,
            right: cp,
            coulomb: (&d[..], dp),
        };
        {
            let [tj, tk] = &mut t;
            let [cj, ck] = &mut cross;
            eri.hessian(
                dims,
                b,
                held,
                &mut h_scratch,
                &[(&d[..], dp)],
                Store {
                    slab: &c[..],
                    left: cp,
                    right: cp,
                    scale: -1.0,
                },
                HessianInto {
                    three_center: &mut tj[..],
                    exchange: Some(&mut tk[..]),
                    gradient: None,
                    cross: Some((
                        part(&out.m1.0, 0, 3 * q * q),
                        &[[side, side]],
                        [&mut cj[..], &mut ck[..]],
                    )),
                    localized: None,
                },
            )?;
        }
        let metric = [metric_hessian(&s.aux, &wj), metric_hessian(&s.aux, &wk)];
        out.terms = (0..2)
            .flat_map(|k| (0..x * x).map(move |e| (k, e)))
            .map(|(k, e)| t[k][e] + cross[k][e] + metric[k][e])
            .collect();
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

fn moved(m: &Molecule, z: usize, delta: f64) -> Molecule {
    let atoms = (m.atoms().iter().enumerate())
        .map(|(a, atom)| {
            let mut atom = *atom;
            let p = &mut atom.position;
            let mut at = [p.x, p.y, p.z];
            if a == z / 3 {
                at[z % 3] += delta;
            }
            *p = Double3 {
                x: at[0],
                y: at[1],
                z: at[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

fn bases(m: &Molecule) -> (BasisSet, BasisSet) {
    let basis = fb_io::basis::resolve_basis(SETS.0)
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis(SETS.1)
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    (basis, aux)
}

/// The metric (P|Q), square, column-major.
fn metric(aux: &BasisSet) -> Vec<f64> {
    let packed = fb_integrals_host::df_metric::metric(aux);
    let q = aux.nao_sphe() as usize;
    let mut m = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            m[p + q * r] = v;
            m[r + q * p] = v;
        }
    }
    m
}

/// κ(L) of the metric `m`, `q × q`: `√(λ_max / λ_min)`, each by 300 power
/// iterations, `λ_min`'s through solves by a host Cholesky factor.
fn kappa_l(m: &[f64], q: usize) -> f64 {
    let mut l = m.to_vec();
    for j in 0..q {
        let s: f64 = (0..j).map(|k| l[j + q * k] * l[j + q * k]).sum();
        l[j + q * j] = (l[j + q * j] - s).sqrt();
        for i in j + 1..q {
            let s: f64 = (0..j).map(|k| l[i + q * k] * l[j + q * k]).sum();
            l[i + q * j] = (l[i + q * j] - s) / l[j + q * j];
        }
    }
    let solve = |b: &mut [f64]| {
        for i in 0..q {
            let s: f64 = (0..i).map(|k| l[i + q * k] * b[k]).sum();
            b[i] = (b[i] - s) / l[i + q * i];
        }
        for i in (0..q).rev() {
            let s: f64 = (i + 1..q).map(|k| l[k + q * i] * b[k]).sum();
            b[i] = (b[i] - s) / l[i + q * i];
        }
    };
    let power = |apply: &dyn Fn(&[f64]) -> Vec<f64>| {
        let mut v = vec![1.0; q];
        let mut lambda = 0.0;
        for _ in 0..300 {
            let w = apply(&v);
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            lambda = norm / v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v = w.iter().map(|x| x / norm).collect();
        }
        lambda
    };
    let max = power(&|v| {
        (0..q)
            .map(|i| (0..q).map(|j| m[i + q * j] * v[j]).sum())
            .collect()
    });
    let inv = power(&|v| {
        let mut b = v.to_vec();
        solve(&mut b);
        b
    });
    (max * inv).sqrt()
}

/// The probe at `m` and `orbitals`: the Hessian's fit part, Coulomb's then
/// exchange's.
fn probe(m: &Molecule, orbitals: &[f64], n_occ: usize) -> Vec<f64> {
    let (basis, aux) = bases(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let least = [
        EriManager::cubic_first_order_least(&dims, &aux, n_occ, 1),
        EriManager::transform_least(&dims, (n_occ, n_occ)),
    ]
    .into_iter()
    .fold((0, 0), |(a, b), (x, y)| (a.max(x), b.max(y)));
    let bus = Arc::new(Run {
        ledger: Ledger::new(
            Caps::read(&[0], &[None], None, Backing::Real).unwrap(),
            Backing::Real,
            vec![0],
            false,
        ),
        locks: Locks::new(&[0]),
        shared: Shared {
            metric: metric(&aux),
            basis,
            aux,
            dims,
            least,
            n_occ,
            orbitals: orbitals.to_vec(),
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan.output(Probe).terms.clone()
}

/// The SCF's occupied C and the perturbation `C^z = C U^z_o`, each
/// `n_ao × n_occ`, the molecule and the occupied count, from a plan of
/// the perturbed input.
fn path_of(plan: &Plan<MainBus>) -> (Vec<f64>, Vec<f64>, Molecule, usize) {
    let shared = plan.bus().shared();
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    let v = n - o;
    let scf = plan.output(ScfStep);
    let c = scf.c();
    let response = plan.output(HessianResponseStep);
    let [s_first, _] = response.first_order();
    let u = response.u();
    let u_o = |p: usize, i: usize| {
        if p < o {
            -0.5 * s_first[n * n * Z + p + n * i]
        } else {
            u[v * o * Z + (p - o) + v * i]
        }
    };
    let mut cz = vec![0.0; n * o];
    for i in 0..o {
        for r in 0..n {
            cz[r + n * i] = (0..n).map(|p| c[r + n * p] * u_o(p, i)).sum();
        }
    }
    (c[..n * o].to_vec(), cz, shared.molecule.clone(), o)
}

/// What the reference is taken at: the step, no seed, and the coordinate.
fn taken() -> fd::Taken {
    fd::Taken {
        h: H,
        seed: 0,
        directions: [Z as u64, 0],
    }
}

/// The generator: the Hessian's fit part, Coulomb's and exchange's, at the
/// undisplaced point (the guard's value), their central difference along
/// the perturbation at h, then their third difference at a.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let input = perturbed_input();
    let plan = executed(false, |c| {
        c.input = Some(input.clone());
        c.options_mut::<HessianResponseStep>().load = true;
    });
    let (c0, cz, m, o) = path_of(&plan);
    drop(plan);
    let start = std::time::Instant::now();
    let at = |delta: f64| {
        let orbitals: Vec<f64> = c0.iter().zip(&cz).map(|(c, d)| c + delta * d).collect();
        probe(&moved(&m, Z, delta), &orbitals, o)
    };
    let f: Vec<Vec<f64>> = [0.0, H, -H, A, -A, 2.0 * A, -2.0 * A]
        .into_iter()
        .map(at)
        .collect();
    println!("the seven probes: {:.1} s", start.elapsed().as_secs_f64());
    let len = f[0].len();
    let difference = vec![
        (0..len).map(|e| (f[1][e] - f[2][e]) / (2.0 * H)).collect(),
        (0..len)
            .map(|e| (f[5][e] - 2.0 * f[3][e] + 2.0 * f[4][e] - f[6][e]) / (2.0 * A.powi(3)))
            .collect(),
    ];
    let mut cases = BTreeMap::new();
    cases.insert(
        "water".to_owned(),
        fd::Case {
            value: f[0].clone(),
            difference,
        },
    );
    fd::write(TEST, &taken(), &cases);
}

/// Element `(x, y, z)` of the step's groups summed, kind `k` (0 Coulomb, 1
/// exchange), as slice z: `(3 n_atom)²` at `x 3 n_atom + y`.
fn slice(plan: &Plan<MainBus>, k: usize) -> Vec<f64> {
    let out = plan.output(DfCubicStep);
    let x = 3 * plan.bus().shared().dims.n_atom;
    let groups = [out.e3()[k], out.e2()[k], out.e1()[k]];
    (0..x * x)
        .map(|e| groups.iter().map(|g| g[Z * x * x + e]).sum())
        .collect()
}

/// The step's elements `x, y ≠ z` against the difference of the Hessian's
/// fit part, Coulomb's and exchange's; the guard.
///
/// Slow (#4103): `cubic_device.rs`' `the_skew_water_matches_the_hessians_difference` is its
/// fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_waters_fit_part_is_the_hessians_difference_along_one_coordinate() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = fd::read(TEST, &taken(), "water");
    let input = perturbed_input();
    let start = std::time::Instant::now();
    let wide = perturbed(&input);
    println!("the plan: {:.1} s", start.elapsed().as_secs_f64());
    let out = wide.output(DfCubicStep);
    let shared = wide.bus().shared();
    let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let (n, q, o, x) = (dims.n_ao, dims.eri.n_aux, dims.n_beta, 3 * dims.n_atom);
    let kappa = kappa_l(&metric(aux), q);
    let unit = (q * n) as f64 * f64::EPSILON * kappa;
    println!(
        "n_ao {n}, n_aux {q}, n_occ {o}, κ(L) {kappa:.3e}, width {}",
        out.width()
    );
    assert_eq!(out.width(), x, "the widest run is every coordinate");

    // The guard: the probe's undisplaced fit part, computed again.
    let (c0, _, m, _) = path_of(&wide);
    let value = probe(&m, &c0, o);
    let max_f = max_abs(&value);
    let moved_by = fd::guard(TEST, &reference, &value, unit * max_f);
    println!(
        "the guard moved by {moved_by:.2e}, bar {:.2e}",
        unit * max_f
    );

    let compared = |e: usize| e / x != Z && e % x != Z;
    for (k, name) in ["Coulomb's", "exchange's"].into_iter().enumerate() {
        let analytic = slice(&wide, k);
        let fd_z = &reference.difference[0][k * x * x..(k + 1) * x * x];
        let third = &reference.difference[1][k * x * x..(k + 1) * x * x];
        let max_f = max_abs(&reference.value[k * x * x..(k + 1) * x * x]);
        let truncation = H * H * max_abs(third) / 6.0;
        let rounding = unit * max_f / H + unit * max_abs(&analytic);
        let bar = 2.0 * (truncation + rounding);
        let (mut off, mut big) = (0.0_f64, 0.0_f64);
        for e in (0..x * x).filter(|&e| compared(e)) {
            off = off.max((analytic[e] - fd_z[e]).abs());
            big = big.max(analytic[e].abs());
        }
        println!(
            "{name}: x, y ≠ z max {big:.3e}, against the difference {off:.2e}, bar {bar:.2e} \
             (truncation {truncation:.2e} at max|f'''| {:.3e}, rounding {rounding:.2e} at \
             max|f| {max_f:.3e})",
            max_abs(third)
        );
        assert!(big > 10.0 * bar, "{name}: the elements are above their bar");
        assert!(off <= bar, "{name}: {off:e} over {bar:e}");
    }
}

/// E1's fit terms' first-order bar, of the largest element: the CPHF
/// residual and the SCF's commutator through the first-order quantities.
const FIRST_ORDER_BAR: f64 = 1e-8;

/// The step's E1 fit terms, Coulomb's and exchange's, against
/// `tests/pytest/test_cubic_formula.py`'s `e1_fit` evaluated by
/// `tools/emit/df_cubic_reference.py` on PySCF's converged quantities over
/// the same sets: the unperturbed chain, every coordinate's own U^x.
///
/// **The bar**, twice the sum of each side's error:
///
/// - **First order in the solves**: both sides' U^x off the exact ones by
///   their CPHF residuals over M's smallest eigenvalue (the step's at
///   `common::TIGHT_CPHF`, 1e-10), both orbitals by their SCF's stopping
///   commutator, 1e-10; at O(1) contractions, `1e-8` of the largest
///   element (#2804's acceptance). A residual of 1e-10 on every column
///   moves the reference's terms by 7e-11, measured.
/// - **Rounding through the fit**: the terms are products such as
///   `d^yᵀ M^x d^c`, each first-order fit `M⁻¹ (·)`, so each float64
///   evaluation carries `ε κ(M)` (2.4e6 here) times the products' scale
///   before they cancel. The reference records it as `rounding`, the
///   largest difference of its two evaluations, M⁻¹ by inversion and by
///   Cholesky solves; the step's solves through L are of the same
///   conditioning, so its rounding is counted as the same again.
///
/// #2804's first bar, 1e-8 of the largest element, counted the first term
/// alone: the step is about 1e-8 off the reference, the size of the
/// reference's own rounding. A dropped or
/// mis-signed term moves an element by O(1e-2).
///
/// **At the narrowest width.** The step again, `hessian_response` loaded
/// from the first run's files and `[eri] mem_per_gpu` at the least the
/// chain is budgeted at, found dry by bisection: several runs, each later
/// run's fits formed again for its pairs, against the widest's one run.
/// The key cannot give a width of one here: the Hessian's least batch
/// takes more of the buffer than the step's run of two coordinates. The
/// two differ by which coordinates share a derivative transform or a
/// pass, and by the gradient pass's batches, so only by the order of the
/// kernels' atomic adds and of the sums over the batches. Each run's
/// terms carry that rounding through the fit's `M⁻¹`, `ε κ(M)` of their
/// scale, `κ(M) = κ(L)²`, so every group, Coulomb's and exchange's, is
/// held to the widest within twice that, `2 ε κ(L)²` of its largest
/// element: 1.1e-9 here. #2826 asked for 1e-10, which is no bound: one
/// run measured 2.3e-10 of E1's Coulomb part and another 2.8e-11.
///
/// Slow (#4250, `docs/testing.md`, "Slow cases"): several runs of the
/// chain at bisected widths, 4.9 s on the gfx1200;
/// `cubic_device.rs`' `the_skew_water_matches_the_hessians_difference` is
/// its family's representative (#4103).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_waters_e1_fit_terms_match_the_reference() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let Wide {
        dir,
        groups: wide,
        width,
        widest,
        shape: (_, _, x),
    } = wide();
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("df_cubic.json")).unwrap())
            .unwrap();
    let e1 = fb_io::npy::read_npy(&common::data(reference["e1_fit"].as_str().unwrap()))
        .unwrap()
        .data;
    let len = wide[4].len();
    assert_eq!(e1.len(), 2 * len, "Coulomb's then exchange's");
    for (k, name) in ["Coulomb's", "exchange's"].into_iter().enumerate() {
        let want = &e1[k * len..(k + 1) * len];
        let (largest, off) = (
            max_abs(want),
            common::max_abs_difference(&wide[4 + k], want),
        );
        let rounding = reference["rounding"][k].as_f64().unwrap();
        let bar = 2.0 * (FIRST_ORDER_BAR * largest + 2.0 * rounding);
        println!(
            "E1 fit, {name}: off {off:.2e} of max {largest:.6e}, bar {bar:.2e} (the \
             reference's rounding {rounding:.2e}), width {width}"
        );
        assert!(largest > 1e-2, "the reference is not empty");
        assert!(off <= bar, "{name}: {off:e} over {bar:e}");
    }
    assert_eq!(*width, *x, "the widest run is every coordinate");

    // The narrowest: the least `[eri] mem_per_gpu` the chain is budgeted
    // at, dry, by bisection from the widest run's.
    let edit = |dir: std::path::PathBuf, limit: u64| {
        move |c: &mut fb_steps::Config| {
            c.input = Some(dir);
            c.options_mut::<HessianResponseStep>().load = true;
            c.options_mut::<EriStep>().mem_per_gpu = Some(limit);
        }
    };
    let accepted = |limit| budgeted(true, edit(dir.clone(), limit), Backing::Dry).is_ok();
    let (widest, x) = (*widest, *x);
    assert!(accepted(widest), "the widest run's key is accepted");
    let (mut low, mut high) = (0, widest);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if accepted(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    let start = std::time::Instant::now();
    let narrow = executed(true, edit(dir.clone(), high));
    let out = narrow.output(DfCubicStep);
    println!(
        "a width of {} at [eri] mem_per_gpu = {high}: {:.1} s",
        out.width(),
        start.elapsed().as_secs_f64()
    );
    assert!(out.width() < x, "the narrowest is several runs");
    let names = [
        "E3's Coulomb",
        "E3's exchange",
        "E2's Coulomb",
        "E2's exchange",
    ]
    .into_iter()
    .chain(["E1's Coulomb", "E1's exchange"]);
    let shared = narrow.bus().shared();
    let kappa = kappa_l(&metric(shared.aux.as_ref().unwrap()), shared.dims.eri.n_aux);
    let unit = 2.0 * f64::EPSILON * kappa * kappa;
    let groups = [out.e3(), out.e2(), out.e1()].into_iter().flatten();
    for ((name, got), want) in names.zip(groups).zip(wide) {
        let (largest, off) = (max_abs(want), common::max_abs_difference(got, want));
        println!(
            "{name}: the narrowest off the widest by {off:.2e} of max {largest:.3e}, bar {:.2e}",
            unit * largest
        );
        assert!(largest > 0.0, "{name} is not empty");
        assert!(off <= unit * largest, "{name}: {off:e} of {largest:e}");
    }
}
