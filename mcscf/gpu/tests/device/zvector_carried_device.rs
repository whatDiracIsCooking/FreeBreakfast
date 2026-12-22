//! `fb_mcscf::zvector::BlockTenants::solve` from a carried start (tier
//! 4): the stretched water's SA-3 at (0.5, 0.3, 0.2) (6-31G /
//! cc-pVDZ-JKFIT CAS(4,4), `casscf_hessian.json`'s
//! `h2o_631g_sa3_unequal`) at two geometries one MD step apart, the
//! second's hydrogens moved by 0.015 and 0.010 bohr. Each point is this
//! tree's CASSCF from the fixture's orbitals and roots, the second's from
//! the first's, then H and H̃ (its CI response at
//! `response_tolerance_for(1e-10)`) and two columns at the tolerance
//! 1e-10, roots 0's and 1's orbital gradients g_0 and g_1 at the averaged
//! orbitals with no CI or rotation rows. At the first point they are
//! solved cold; at the second cold, then from the first's λ carried by
//! `fb_mcscf::transport::transport` and its ρ (`RelaxedHessian::probed`):
//!
//! - each carried column's unreduced residual at or under the tolerance;
//! - its λ, every row, within `2 t / ρ` of the cold solve's, ρ the second
//!   point's cold probe's: two solves of one system, each to t;
//! - no probe column: the carried call's products of H̃
//!   (`ResponseCounts::columns`) are its columns' alone;
//! - and fewer than the cold call's, its probe's among them (counted, not
//!   timed).
//!
//! Printed, not gated: ρ at both points, and `‖λ − T(λ₁)‖ / ‖λ‖` a column.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::solve::{self, Options};
use fb_mcscf::transport::{transport, work_len};
use fb_mcscf::zvector::{BlockSpans, Lambda, response_tolerance_for, rotating_pairs};

use crate::common;
use common::pyscf_rows;

/// Each column's tolerance.
const TOLERANCE: f64 = 1e-10;
/// The columns a batch, both.
const K: usize = 2;
/// The CASSCF's convergence, `cpp-final`'s.
const CONV_TOL_GRAD: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The fixture's case.
const CASE: &str = "h2o_631g_sa3_unequal";
/// The roots whose gradients are the columns.
const COLUMNS: [usize; K] = [0, 1];
/// The step: the two hydrogens' moves, bohr, (atom, axis, by).
const STEP: [(usize, usize, f64); 2] = [(1, 0, 0.015), (2, 2, -0.010)];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// λ's three stacks.
#[derive(Clone, Default)]
struct Stacks {
    orbital: Vec<f64>,
    ci: Vec<f64>,
    theta: Vec<f64>,
}

impl Stacks {
    fn zeros(count: usize, rows: usize, p: usize) -> Stacks {
        Stacks {
            orbital: vec![0.0; K * count],
            ci: vec![0.0; K * rows],
            theta: vec![0.0; K * p],
        }
    }

    /// Column `x`'s rows, orbital, CI and rotation, side by side.
    fn column(&self, x: usize) -> Vec<f64> {
        let at = |v: &[f64]| v[x * v.len() / K..][..v.len() / K].to_vec();
        [at(&self.orbital), at(&self.ci), at(&self.theta)].concat()
    }
}

/// One block solve: λ, each column's products and unreduced residual,
/// ρ, and the products of H̃ the call took.
#[derive(Clone, Default)]
struct Solved {
    lambda: Stacks,
    products: Vec<usize>,
    residuals: Vec<f64>,
    rho: f64,
    applied: usize,
}

/// A point: its orbitals (the tree's AO order), roots, cold solve, and at
/// the second the start and the carried solve.
#[derive(Clone, Default)]
struct Got {
    c: Vec<f64>,
    roots: Vec<f64>,
    cold: Solved,
    start: Option<Stacks>,
    carried: Option<Solved>,
}

/// What the plan reads: the point, the orbitals and roots it starts from,
/// and at the second the first point to carry from with S here.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    overlap: Vec<f64>,
    e_nuc: f64,
    space: (usize, usize, usize),
    weights: Vec<f64>,
    guess: (Vec<f64>, Vec<f64>),
    from: Option<Got>,
    alpha: StringSet,
    beta: StringSet,
    lwork: usize,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    point: Slot<PointOutput>,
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
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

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
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            None,
            (0.0, false, false),
            (demand.device, demand.pinned),
            budget,
        );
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

struct PointOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    tables: Option<common::Tables>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    guess: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    layouts: Option<(solve::Spans, Response, BlockSpans)>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    got: Got,
}

#[derive(Clone, Copy)]
struct Point;

fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    mut staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    staging[..host.len()].copy_from_slice(host);
    held.gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), staging)?
        .sync()
}

fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let staging = held
        .gpu(0)
        .stream()
        .download(staging, &part(device, 0, len))?
        .sync()?;
    Ok((staging[..len].to_vec(), staging))
}

impl Step<Run> for Point {
    const NAME: &'static str = "point";
    type Output = PointOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PointOutput> {
        &bus.point
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.space;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), (2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.space;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = s.weights.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let sigma = &sizing;
        let lwork = |order| match order <= m {
            true => Ok(s.lwork),
            false => Err(Error::config(format!("no syevd at order {order}"))),
        };
        let casscf = solve::Spans::new(
            &mut device,
            &mut pinned,
            &s.dims,
            (sigma, &s.alpha, &s.beta),
            (m, nc, a),
            roots,
            lwork,
        )?;
        let response = Response::new(
            &mut device,
            &mut pinned,
            sigma,
            (&s.alpha, &s.beta),
            (m, nc, a),
            (roots, K),
        )
        .deflating(&mut device, &mut pinned);
        let block = BlockSpans::new(&mut device, &mut pinned, (count, roots, dim), K);
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(PointOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            store: budget.device(0, store_len(n, m, nc, a)),
            roots: budget.device(0, dim * roots),
            guess: budget.device(0, dim * roots),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        host_len(m, nc, a),
                        sigma.staging_len(),
                        dim * roots,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            layouts: Some((casscf, response, block)),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            got: Got::default(),
            tables: Some(tables),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the point, step by step")]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut t = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let (n, (m, nc, a)) = (s.dims.n_ao, s.space);
        let pairs = Pairs::new(m, nc, a)?;
        let count = pairs.count();
        let roots = s.weights.len();
        let block = s.alpha.count() * s.beta.count() * roots;
        let p = rotating_pairs(&s.weights).filter(|&q| q).count();
        let manager = &view.read(EriS).manager;
        let (casscf, response, spans) = out.layouts.take().expect("the layouts are home");
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.guess.0, &mut out.c, staging)?;
        staging = upload(held, &s.guess.1, &mut out.guess, staging)?;

        // The CASSCF from the guess.
        let options = Options {
            conv_tol_grad: CONV_TOL_GRAD,
            ..Options::default()
        };
        let solution = casscf.carve(lease).solve(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), s.e_nuc),
            (&mut t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&s.weights, &options),
            Some(part(&out.guess, 0, block)),
            (&mut out.c, &mut out.roots),
        )?;
        println!(
            "E {:?}, |g| {:.1e} in {} macro iterations",
            solution.roots.energies,
            solution.gradient_norm,
            solution.iterations.len()
        );
        let energies = solution.roots.energies.clone();
        let mut got = Got::default();
        (got.c, staging) = download(held, &out.c, n * m, staging)?;
        (got.roots, staging) = download(held, &out.roots, block, staging)?;

        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a * a * a * a),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let (h_eff, back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = download(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;

        // The Fock at the RDMs of `weights`, its orbital gradient back.
        let mut fock_at = |held: &mut Held<'_>,
                           weights: &[f64],
                           staging: PinnedBuf<f64>|
         -> Result<(Vec<f64>, PinnedBuf<f64>)> {
            let len = out.rdm_scratch.len();
            rdm::rdm12(
                held.gpu(0),
                (&t.sets.0, &t.sets.1),
                CiLayout::Full,
                weights,
                &part(&out.roots, 0, block),
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                &mut part_mut(&mut out.rdm_scratch, 0, len),
            )?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            let (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                (e_core, &into),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            download(held, &matrices.gradient, count, staging)
        };
        // The columns: each root's g_I, no CI or rotation rows.
        let mut rhs = Stacks::zeros(count, block, p);
        for (x, &root) in COLUMNS.iter().enumerate() {
            let mut one_hot = vec![0.0; roots];
            one_hot[root] = 1.0;
            let g;
            (g, staging) = fock_at(held, &one_hot, staging)?;
            rhs.orbital[x * count..][..count].copy_from_slice(&g);
        }
        (_, staging) = fock_at(held, &s.weights, staging)?;
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };

        // H, H̃ and the solves.
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;
        let mut responding = response.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&energies, &s.weights, part(&out.roots, 0, block)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(TOLERANCE));
        let mut tenants = spans.carve(lease);
        let mut solve = |held: &mut Held<'_>,
                         relaxed: &mut RelaxedHessian<'_, '_>,
                         start: Option<&Stacks>|
         -> Result<Solved> {
            let mut solved = Solved {
                lambda: Stacks::zeros(count, block, p),
                products: vec![0; K],
                residuals: vec![0.0; K],
                ..Solved::default()
            };
            let applied = relaxed.counts().columns;
            solved.rho = tenants.solve(
                held,
                relaxed,
                (&rhs.orbital, &rhs.ci, &rhs.theta),
                &diagonal,
                TOLERANCE,
                None,
                start.map(|x| (&x.orbital[..], &x.ci[..], &x.theta[..])),
                &mut Lambda {
                    orbital: &mut solved.lambda.orbital,
                    ci: &mut solved.lambda.ci,
                    theta: &mut solved.lambda.theta,
                    products: &mut solved.products,
                    residuals: &mut solved.residuals,
                },
            )?;
            solved.applied = relaxed.counts().columns - applied;
            Ok(solved)
        };
        got.cold = solve(held, &mut relaxed, None)?;

        // From the first point: its λ carried here, and its ρ.
        if let Some(from) = &s.from {
            let mut start = from.cold.lambda.clone();
            let mut work = vec![0.0; work_len(n, m)];
            let mut overlaps = vec![0.0; roots];
            transport(
                (&from.c, &got.c),
                &s.overlap,
                (&from.roots, &got.roots),
                (&pairs, &s.weights),
                &[None; K],
                (&mut start.orbital, &mut start.ci, &mut start.theta),
                (&mut work, &mut overlaps),
            );
            println!("the roots' overlaps {overlaps:?}");
            relaxed = relaxed.probed(from.cold.rho);
            got.carried = Some(solve(held, &mut relaxed, Some(&start))?);
            got.start = Some(start);
        }
        out.got = got;
        out.staging = Some(staging);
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

/// One point's plan at `atoms`, from `guess` (orbitals in the tree's AO
/// order, roots), carried from `from` when given; its point back.
fn point(
    atoms: Vec<Atom>,
    space: (usize, usize, usize),
    (electrons, weights): ((usize, usize), &[f64]),
    guess: (Vec<f64>, Vec<f64>),
    from: Option<Got>,
) -> Got {
    let molecule = Molecule::new(atoms, 0, 1);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let square = |packed: &[f64], k: usize| {
        let mut full = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..=i {
                let v = packed[i * (i + 1) / 2 + j];
                full[i + k * j] = v;
                full[j + k * i] = v;
            }
        }
        full
    };
    let metric = square(&fb_integrals_host::df_metric::metric(&aux), q);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let core: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    let overlap = square(&fb_integrals_host::s_overlap::overlap(&basis), n);
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        let (m, nc, a) = space;
        let orders = [m, nc, m - nc - a].into_iter().filter(|&k| k > 0);
        fb_core_gpu::device::syevd_lwork(orders, |k| gpu.syevd_lwork(k)).unwrap()
    };
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            h: square(&core, n),
            overlap,
            e_nuc: nuclear_repulsion_energy(&molecule),
            basis,
            aux,
            dims,
            metric,
            space,
            weights: weights.to_vec(),
            guess,
            from,
            alpha: StringSet::new(space.2, electrons.0).unwrap(),
            beta: StringSet::new(space.2, electrons.1).unwrap(),
            lwork,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Point);
    let plan: Plan<Run> = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan.output(Point).got.clone()
}

/// Two points one step apart, the second's Z-vector from the first's ρ
/// and λ (the module's list).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_step_on_the_carried_rho_and_lambda_runs_no_probe_and_fewer_products() {
    fb_core_gpu::check_library().unwrap();
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data().join("casscf_hessian.json")).unwrap())
            .unwrap();
    let all = doc["cases"].as_array().unwrap();
    let case = all.iter().find(|c| c["name"] == CASE).unwrap();
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let size = |key: &str| all[0][key].as_u64().unwrap() as usize;
    let space = (size("nmo"), size("ncore"), size("ncas"));
    let half = floats(&all[0]["nelecas"]);
    let electrons = (half[0] as usize, half[1] as usize);
    let weights = floats(&case["weights"]);
    let read = |key: &str| {
        let file = case["arrays"][key].as_str().unwrap();
        fb_io::npy::read_npy(&data().join(file)).unwrap().data
    };
    let atoms: Vec<Atom> = (all[0]["atoms"].as_array().unwrap().iter())
        .map(|a| {
            let at = floats(&a["coord"]);
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().unwrap()),
            }
        })
        .collect();
    // The fixture's orbitals in the tree's AO order.
    let pyscf = read("c");
    let molecule = Molecule::new(atoms.clone(), 0, 1);
    let basis = fb_io::basis::resolve_basis("6-31g")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap();
    let order = pyscf_rows(&basis);
    let rows = order.len();
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..pyscf.len() / rows {
            c[to + rows * i] = pyscf[from + rows * i];
        }
    }

    let frame = (electrons, &weights[..]);
    let first = point(atoms.clone(), space, frame, (c, read("ci")), None);
    let mut moved = atoms;
    for (atom, axis, by) in STEP {
        let at = &mut moved[atom].position;
        *[&mut at.x, &mut at.y, &mut at.z][axis] += by;
    }
    let guess = (first.c.clone(), first.roots.clone());
    let second = point(moved, space, frame, guess, Some(first));
    let (cold, carried) = (&second.cold, second.carried.as_ref().unwrap());
    let start = second.start.as_ref().unwrap();

    let columns = |s: &Solved| s.products.iter().sum::<usize>();
    println!(
        "cold: ρ {:.4e}, products {:?}, {} of H̃ with its probe's; carried: ρ handed {:.4e}, \
         products {:?}, {} of H̃; unreduced residuals {:?}",
        cold.rho,
        cold.products,
        cold.applied,
        carried.rho,
        carried.products,
        carried.applied,
        carried.residuals
    );
    let bar = 2.0 * TOLERANCE / cold.rho;
    for x in 0..K {
        let (want, got) = (cold.lambda.column(x), carried.lambda.column(x));
        let started: Vec<f64> = (start.column(x).iter().zip(&want))
            .map(|(a, b)| a - b)
            .collect();
        let gap: Vec<f64> = got.iter().zip(&want).map(|(a, b)| a - b).collect();
        println!(
            "column {x}: ‖λ − T(λ₁)‖ / ‖λ‖ {:.3e}; ‖λ − λ_cold‖ {:.3e} against 2 t / ρ {bar:.3e}",
            norm(&started) / norm(&want),
            norm(&gap)
        );
        assert!(
            carried.residuals[x] <= TOLERANCE,
            "column {x}'s unreduced residual {:e}",
            carried.residuals[x]
        );
        assert!(
            norm(&gap) <= bar,
            "column {x}: λ off the cold one's by {:e}",
            norm(&gap)
        );
    }
    assert_eq!(carried.applied, columns(carried), "no probe column");
    assert!(
        carried.applied < cold.applied,
        "carried {} products of H̃ against cold {}",
        carried.applied,
        cold.applied
    );
}
