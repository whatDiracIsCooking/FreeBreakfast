//! `fb_mcscf::cubic::response::solve` (tier 4, `docs/casscf_cubic.md`,
//! "A state average's root", "The bars"): b^x and z^x (eq. zx) on
//! `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4)
//! over 3 core orbitals, at the committed orbitals and roots (rows into
//! the tree's AO order, `pyscf_rows`), against the CASSCF cubic's harness
//! (`casscf_cubic.json`, `tools/emit/casscf_cubic_prototype.py`). Its λ^x
//! and z are the harness's, loaded, not solved, so b^x is evaluated at the
//! point the harness evaluated it. One plan of three steps on GPU 0: the
//! manager's B, the CASSCF's `df_hessian` body for root I's stacks, then
//! the response over every coordinate in one batch, as
//! `casscf_cubic_response` would call it.
//!
//! - **At (0.7, 0.3), root 1**: b^x against `b_*` within twice
//!   `b_error_bar`, the CI rows by their singlet parts (the fixture's roots
//!   carry a quintet part under 1e-6 that its covectors leave out, as
//!   `casscf_hessian_roots_device` reads them); z^x against `zx_*` within
//!   twice its error bar, `a_inv_norm` times the harness's `solve_residual`
//!   (its dense solve's residual against the exact operator), plus the
//!   solve's bound `‖A⁻¹‖ τ` at τ = [`RESPONSE_TOLERANCE`]; every column's
//!   unreduced residual under τ.
//! - **At (0.5, 0.5), root 1, and (0.4, 0.4, 0.2), root 0**, one pair of
//!   equal weights each, (0, 1): b^x and z^x as at unequal weights, b^x
//!   with eq. bphi's source, and the block's ℍ^x against `block_h_x` and
//!   φ^x_Is against `phi_x` within twice their error bars, ℍ^x's diagonal
//!   with V_nn^x added back.
//! - **State-specific** (`h2o_631g`, root 0): g_I = F = 0, so b^x and z^x
//!   are zero, to 1e-10 of the largest element of G^x, the case's
//!   right-hand sides, and no product is taken.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy, nuclear_repulsion_gradient};
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::cubic::response::{self, Response};
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodySpans, CpInputs, CpStacks, CpTenants, CpZ, FirstDerivatives,
    HessianStacks, ResponseZ, body, cp_layout, stack_columns,
};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::{Lambda, rotating_pairs};
use fb_mcscf::{derivative, exy, hessian_explicit, sa_terms};

use crate::common;
use common::{pyscf_rows, singlet};

/// `[casscf] response_tolerance`, the cubic's ceiling
/// (`docs/casscf_cubic.md`, "The residuals").
const RESPONSE_TOLERANCE: f64 = 1e-10;
/// State-specific b^x and z^x, of G^x's largest element.
const ZERO_BAR: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the file"))
        .expect("the file")
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// `case`'s `vectors[key]`, or None where it has none.
fn vector(case: &serde_json::Value, key: &str) -> Option<Vec<f64>> {
    case["vectors"][key].as_str().map(read)
}

/// The harness's case, its arrays in the tree's layouts.
struct Job {
    /// The harness's case.
    harness: serde_json::Value,
    weights: Vec<f64>,
    energies: Vec<f64>,
    /// C in the tree's AO order, and the roots.
    c: Vec<f64>,
    ci: Vec<f64>,
    root: usize,
    /// z: the packed pairs, `dim × nroots`, every pair's Θ.
    z: (Vec<f64>, Vec<f64>, Vec<f64>),
    /// λ^x: packed pairs, CI rows and rotating Θ, a coordinate a column.
    lambda: [Vec<f64>; 3],
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    molecule: Molecule,
    /// `(n_mo, n_core, n_act)`.
    orbitals: (usize, usize, usize),
    sets: (StringSet, StringSet),
    job: Job,
    pool: HostPool,
}

impl Shared {
    fn n_atom(&self) -> usize {
        self.molecule.natoms() as usize
    }
    fn dim(&self) -> usize {
        self.sets.0.count() * self.sets.1.count()
    }
    fn count(&self) -> usize {
        let (n, nc, a) = self.orbitals;
        Pairs::new(n, nc, a).expect("the space fits").count()
    }
    fn pairs(&self) -> usize {
        rotating_pairs(&self.job.weights).filter(|&p| p).count()
    }
    fn one_hot(&self) -> Vec<f64> {
        let mut one_hot = vec![0.0; self.job.weights.len()];
        one_hot[self.job.root] = 1.0;
        one_hot
    }
    /// A (K, CI, Θ) stack of the harness's layouts, `columns` of them, in
    /// the tree's: K's packed pairs, the CI rows as they are, Θ at the
    /// rotating pairs (r < s at `theta[s + R r]`).
    fn tree(&self, (k, ci, theta): (&[f64], &[f64], &[f64]), columns: usize) -> [Vec<f64>; 3] {
        let (m, nc, a) = self.orbitals;
        let o = nc + a;
        let r = self.job.weights.len();
        let mut orbital = Vec::new();
        for x in 0..columns {
            for q in 0..o {
                for p in (if q < nc { nc } else { o })..m {
                    orbital.push(k[p + m * (q + m * x)]);
                }
            }
        }
        let rotating: Vec<(usize, usize)> = (0..r)
            .flat_map(|p| (p + 1..r).map(move |q| (p, q)))
            .zip(rotating_pairs(&self.job.weights))
            .filter_map(|(pair, rotates)| rotates.then_some(pair))
            .collect();
        let theta = (0..columns)
            .flat_map(|x| (rotating.iter()).map(move |&(p, q)| theta[q + r * (p + r * x)]))
            .collect();
        [orbital, ci.to_vec(), theta]
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    body: Slot<Body>,
    zx: Slot<Zx>,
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

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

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

/// Every step's `load` and `write`: the bus neither loads nor writes.
macro_rules! no_files {
    () => {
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
    };
}

/// The manager and, on gpu0, the metric, h, C, the roots and z_o and z_c.
struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    z: [DeviceBuf<f64>; 2],
    staging: Option<PinnedBuf<f64>>,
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
        let (q, n) = (s.dims.n_aux, s.dims.n_ao);
        let (dim, r) = (s.dim(), s.job.weights.len());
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
            metric: budget.device(0, q * q),
            h: budget.device(0, n * n),
            c: budget.device(0, n * n),
            roots: budget.device(0, dim * r),
            z: [budget.device(0, s.count()), budget.device(0, dim * r)],
            staging: Some(budget.pinned(0, (q * q).max(n * n).max(dim * r).max(s.count()))),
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
        let j = &s.job;
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.metric, &mut out.metric, staging)?;
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &j.c, &mut out.c, staging)?;
        staging = upload(held, &j.ci, &mut out.roots, staging)?;
        let [z_o, z_c] = &mut out.z;
        staging = upload(held, &j.z.0, z_o, staging)?;
        out.staging = Some(upload(held, &j.z.1, z_c, staging)?);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }

    no_files!();
}

/// The host's first derivatives over every atom.
struct Built<'a>(&'a Shared);

impl FirstDerivatives for Built<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        let s = self.0;
        metric_derivative_into(&s.aux, m1);
        overlap_derivative_into(&s.basis, 0..s.n_atom(), s_x);
    }

    fn core(&self, atoms: &std::ops::Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let s = self.0;
        kinetic_derivative_into(&s.basis, atoms.clone(), hx);
        let charges = point_charges(&s.molecule);
        potential_en_derivative_into(&s.basis, &charges, atoms.clone(), vx);
        hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
    }
}

/// The calls' least of the ERI buffer.
fn least(s: &Shared, gpus: usize) -> (usize, usize) {
    let (d, (n, nc, a)) = (&s.dims, s.orbitals);
    let nx = stack_columns(s.n_atom());
    let calls = [
        EriManager::active_space_least(d, (n, a), RING),
        EriManager::jk_least(d, (Some(nc + a), 1), (2, RING)),
        derivative::least(d, &s.aux, (n, nc, a)),
        EriManager::jk_derivative_least(d, &s.aux, 2, s.n_atom()),
        hessian_explicit::least(d, &s.aux, (nc, a), gpus),
        hessian_explicit::rotated_least(d, &s.aux, (n, nc, a), gpus),
        exy::least(d, n),
        EriManager::jk_least(d, (Some(nc + a), 1), (2 * nx, RING)),
        sa_terms::least(d, &s.aux, n),
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// The CASSCF's `df_hessian`'s stacks: F^\[x\], the average's orbital, CI
/// and Θ right-hand sides, the root's own three.
struct Body {
    stacks: [Vec<f64>; 7],
    hamiltonian: Vec<f64>,
    field_connection: Vec<f64>,
    pieces: Vec<f64>,
    w_pq: Vec<f64>,
    densities: Vec<f64>,
    /// The gradient's store and its partner, one root's.
    store: [Vec<f64>; 2],
    spans: Option<BodySpans>,
}

#[derive(Clone, Copy)]
struct BodyS;

impl Step<Run> for BodyS {
    const NAME: &'static str = "df_hessian";
    type Output = Body;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Body> {
        &bus.body
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Body> {
        let (n, nc, a) = s.orbitals;
        let (n_atom, j) = (s.n_atom(), &s.job);
        let spans = BodySpans::new(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, n_atom),
            (nc, a),
            &s.sets,
            n_atom,
            (&j.weights, false),
        )?;
        let (device, pinned) = spans.bytes();
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        let (nx, n3) = (stack_columns(n_atom), 3 * n_atom);
        let (count, dim, r) = (s.count(), s.dim(), j.weights.len());
        Ok(Body {
            stacks: [
                nx * n * n,
                nx * count,
                nx * dim * r,
                nx * s.pairs(),
                nx * count,
                nx * dim * r,
                nx * rotating_pairs(&s.one_hot()).filter(|&p| p).count(),
            ]
            .map(|len| vec![0.0; len]),
            hamiltonian: vec![0.0; nx * r * r],
            field_connection: vec![0.0; 3 * n3],
            pieces: vec![0.0; 7 * n3 * n3],
            w_pq: vec![0.0; s.dims.n_aux * s.dims.n_aux],
            densities: vec![0.0; 2 * n * n],
            store: [(); 2].map(|()| {
                let len = if r == 1 {
                    s.dims.n_aux * (nc + a) * (nc + a)
                } else {
                    0
                };
                vec![0.0; len]
            }),
            spans: Some(spans),
        })
    }

    fn compute(
        out: &mut Body,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, j) = (view.read(EriS), &s.job);
        let (n, nc, a) = s.orbitals;
        let (n_atom, dim, r) = (s.n_atom(), s.dim(), j.weights.len());
        let one_hot = s.one_hot();
        let Body {
            stacks,
            hamiltonian,
            field_connection,
            pieces,
            w_pq,
            densities,
            store: [store, partner],
            spans,
        } = out;
        let [fock, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = stacks;
        let into = BodyOut {
            stacks: HessianStacks {
                fock,
                rhs_orbital: rhs_o,
                rhs_ci: rhs_c,
                rhs_theta: rhs_t,
                hamiltonian,
                root_rhs: [root_o, root_c, root_t],
                roots: [&mut [], &mut [], &mut [], &mut []],
                n_roots: r,
                walked: false,
                z_g_x: &mut [],
                energy_x: &mut [],
                field_connection,
            },
            terms: pieces,
            w_pq,
            densities,
            store: (store, partner),
        };
        let input = BodyInputs {
            basis: (&s.basis, &s.aux),
            molecule: &s.molecule,
            space: (nc, a),
            sets: &s.sets,
            most: n_atom,
            h_c: (part(&eri.h, 0, n * n), part(&eri.c, 0, n * n)),
            roots: (part(&eri.roots, 0, dim * r), &j.weights, &j.energies),
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            origin: [0.0; 3],
            metric: part(&eri.metric, 0, s.dims.n_aux * s.dims.n_aux),
            one_hot: &one_hot,
            dynamic: false,
            z: (r > 1).then(|| ResponseZ {
                device: (&eri.z[0], &eri.z[1]),
                theta: &j.z.2,
            }),
            mix: None,
        };
        let spans = spans.take().expect("the spans are home");
        body(
            &eri.manager,
            (&s.dims, n_atom),
            held,
            (spans, lease),
            (&s.pool, &Built(s)),
            &input,
            into,
        )
    }

    no_files!();
}

/// `casscf_cubic_response`'s z^x: b^x and z^x's three stacks, each
/// column's products and residual, the block's ℍ^x and φ^x, and the
/// probe's ρ.
struct Zx {
    b: [Vec<f64>; 3],
    /// g_s·λ^x and D_x a_r, zero at fixed weights.
    scalars: [Vec<f64>; 2],
    zx: [Vec<f64>; 3],
    block: [Vec<f64>; 2],
    products: Vec<usize>,
    residuals: Vec<f64>,
    rho: f64,
    spans: Option<CpTenants>,
}

#[derive(Clone, Copy)]
struct ZxS;

impl Step<Run> for ZxS {
    const NAME: &'static str = "casscf_cubic_response";
    type Output = Zx;
    type Reads = (EriS, BodyS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Zx> {
        &bus.zx
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = least(s, gpus);
        on.bytes(EriS, device, pinned);
    }

    /// Every coordinate's column in one batch, every atom in one run.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Zx> {
        let n_atom = s.n_atom();
        let n3 = 3 * n_atom;
        let spans = cp_layout(
            (&mut Layout::new(), &mut Layout::new()),
            &s.dims,
            s.orbitals,
            &s.sets,
            (&s.job.weights, false),
            (n3, (n_atom, n_atom), n_atom),
        )?;
        budget.scratch(0, Kind::Device, spans.device.bytes());
        budget.scratch(0, Kind::Pinned, spans.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let lens = [
            n3 * s.count(),
            n3 * s.dim() * s.job.weights.len(),
            n3 * s.pairs(),
        ];
        Ok(Zx {
            b: lens.map(|len| vec![0.0; len]),
            zx: lens.map(|len| vec![0.0; len]),
            block: [(); 2].map(|()| vec![0.0; n3 * s.job.weights.len().pow(2)]),
            scalars: [(); 2].map(|()| vec![0.0; n3 * s.job.weights.len()]),
            products: vec![0; n3],
            residuals: vec![0.0; n3],
            rho: 0.0,
            spans: Some(spans),
        })
    }

    fn compute(
        out: &mut Zx,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (eri, stacks, j) = (view.read(EriS), view.read(BodyS), &s.job);
        let (n, n_atom) = (s.dims.n_ao, s.n_atom());
        let (dim, r) = (s.dim(), j.weights.len());
        let one_hot = s.one_hot();
        let [_, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = &stacks.stacks;
        let x = CpInputs {
            basis: &s.basis,
            aux: &s.aux,
            dims: &s.dims,
            manager: &eri.manager,
            e_nuc: nuclear_repulsion_energy(&s.molecule),
            pool: &s.pool,
            origin: [0.0; 3],
            n_atom,
            orbitals: s.orbitals,
            sets: &s.sets,
            h: part(&eri.h, 0, n * n),
            c: part(&eri.c, 0, n * n),
            vectors: part(&eri.roots, 0, dim * r),
            energies: &j.energies,
            weights: &j.weights,
            one_hot: &one_hot,
            tolerance: RESPONSE_TOLERANCE,
            dynamic: None,
            corrections: true,
            stacks: CpStacks {
                rhs: [rhs_o, rhs_c, rhs_t],
                root_rhs: [root_o, root_c, root_t],
                hamiltonian: &stacks.hamiltonian,
                energy_x: &[],
                z_g_x: &[],
            },
            z: (r > 1).then(|| CpZ {
                z_o: part(&eri.z[0], 0, s.count()),
                z_c: part(&eri.z[1], 0, dim * r),
                theta: &j.z.2,
                mix: &[],
                roots: [&[], &[], &[], &[]],
            }),
        };
        let first = |(m1, s_x, hx, vx): (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
            let built = Built(s);
            s.pool.install(|| {
                built.metric_and_overlap(m1, s_x);
                built.core(&(0..n_atom), hx, vx);
            });
        };
        let Zx {
            b: [b_o, b_c, b_t],
            zx: [z_o, z_c, z_t],
            block: [coupling, phi],
            scalars: [g_lambda, moved],
            products,
            residuals,
            rho,
            spans,
        } = out;
        let spans = spans.take().expect("the spans are home");
        let [l_o, l_c, l_t] = &j.lambda;
        let mut into = Response {
            b: [b_o, b_c, b_t],
            zx: Lambda {
                orbital: z_o,
                ci: z_c,
                theta: z_t,
                products,
                residuals,
            },
            coupling,
            phi,
            g_lambda,
            moved,
        };
        let lambda = [&l_o[..], &l_c[..], &l_t[..]];
        *rho = response::solve(
            x,
            (lambda, 3 * n_atom),
            held,
            (spans, lease),
            first,
            &mut into,
        )?;
        Ok(())
    }

    no_files!();
}

/// The harness's case `name` as a plan, budgeted and run.
fn run(name: &str) -> Plan<Run> {
    let hessian = json("casscf_hessian.json");
    let first = &hessian["cases"][0];
    let atoms = (first["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at = floats(&a["coord"]);
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
            }
        })
        .collect();
    let molecule = Molecule::new(atoms, 0, 1);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let electrons = floats(&first["nelecas"]);
    let orbitals = (size("nmo"), size("ncore"), size("ncas"));
    let m = orbitals.0;

    let cubic = json("casscf_cubic.json");
    let harness = (cubic["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    let point = (hessian["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == harness["point"]["case"])
        .expect("the point");
    let pyscf = read(point["arrays"]["c"].as_str().expect("C"));
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + m * i] = pyscf[from + m * i];
        }
    }
    let ci = read(point["arrays"]["ci"].as_str().expect("the roots"));
    let weights = floats(&harness["weights"]);
    let r = weights.len();
    let n3 = 3 * molecule.natoms() as usize;
    let sets = (
        StringSet::new(orbitals.2, electrons[0] as usize).unwrap(),
        StringSet::new(orbitals.2, electrons[1] as usize).unwrap(),
    );
    let job = Job {
        weights,
        energies: floats(&harness["energies"]),
        c,
        ci,
        root: harness["root"].as_u64().expect("the root") as usize,
        z: (Vec::new(), Vec::new(), Vec::new()),
        lambda: [Vec::new(), Vec::new(), Vec::new()],
        harness,
    };

    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for s in 0..=p {
            let v = packed[p * (p + 1) / 2 + s];
            metric[p + q * s] = v;
            metric[s + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for s in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + s] + potential[p * (p + 1) / 2 + s];
            h[p + n * s] = v;
            h[s + n * p] = v;
        }
    }
    let mut shared = Shared {
        basis,
        aux,
        dims,
        metric,
        h,
        molecule,
        orbitals,
        sets,
        job,
        pool: HostPool::new(2).unwrap(),
    };
    let h = &shared.job.harness;
    let orb = |key: &str| vector(h, &format!("{key}_orb"));
    let ci = |key: &str| vector(h, &format!("{key}_ci")).expect(key);
    let theta = |key: &str| vector(h, &format!("{key}_theta")).unwrap_or_default();
    let lambda = shared.tree(
        (
            &orb("lambda").expect("λ^x"),
            &ci("lambda"),
            &theta("lambda"),
        ),
        n3,
    );
    let z = match orb("z") {
        Some(z_orb) => {
            let [z_o, z_c, _] = shared.tree((&z_orb, &ci("z"), &theta("z")), 1);
            // Every pair's Θ, zero where no pair rotates.
            let every = Some(theta("z"))
                .filter(|every| !every.is_empty())
                .unwrap_or_else(|| vec![0.0; r * r]);
            let z_t = (0..r)
                .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
                .map(|(low, high)| every[high + r * low])
                .collect();
            (z_o, z_c, z_t)
        }
        None => (
            vec![0.0; shared.count()],
            vec![0.0; shared.dim() * r],
            Vec::new(),
        ),
    };
    shared.job.lambda = lambda;
    shared.job.z = z;

    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        body: Slot::new(),
        zx: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(BodyS).add(ZxS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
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

/// b^x within twice its error bar, the CI rows by their singlet parts,
/// and z^x within twice its error bar plus the solve's bound; every
/// column's unreduced residual under τ.
fn b_and_zx_match(plan: &Plan<Run>) {
    let (s, zx) = (&plan.bus().shared, plan.output(ZxS));
    let h = &s.job.harness;
    let n3 = 3 * s.n_atom();
    let number = |key: &str| h[key].as_f64().expect(key);
    let pick = |key: &str| {
        s.tree(
            (
                &vector(h, &format!("{key}_orb")).expect(key),
                &vector(h, &format!("{key}_ci")).expect(key),
                &vector(h, &format!("{key}_theta")).unwrap_or_default(),
            ),
            n3,
        )
    };
    let spin = |x: &[f64]| singlet(&s.sets.0, &s.sets.1, x);
    let bars = [
        ("b", &zx.b, 2.0 * number("b_error_bar")),
        (
            "zx",
            &zx.zx,
            number("a_inv_norm") * (2.0 * number("solve_residual") + RESPONSE_TOLERANCE),
        ),
    ];
    for (key, got, bar) in bars {
        let want = pick(key);
        for (part, (got, want)) in ["orb", "ci", "theta"].iter().zip(got.iter().zip(&want)) {
            let off = if *part == "ci" {
                gap(&spin(got), &spin(want))
            } else {
                gap(got, want)
            };
            println!(
                "{key}_{part}: off {off:.3e} of {:.3e}, bar {bar:.3e}",
                largest(want)
            );
            assert!(off <= bar, "{key}_{part}: off {off:.3e} past {bar:.3e}");
        }
    }
    let worst = largest(&zx.residuals);
    println!(
        "z^x's unreduced residual {worst:.3e}, products {:?}, ρ {:.3e}",
        zx.products, zx.rho
    );
    assert!(
        worst <= RESPONSE_TOLERANCE,
        "z^x's unreduced residual {worst:.3e}"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn b_and_zx_match_the_harness_at_unequal_weights() {
    b_and_zx_match(&run("h2o_631g_sa2_unequal"));
}

/// Slow (`docs/testing.md`, "Slow cases"): the equal-weight block's solves;
/// `b_and_zx_match_the_harness_at_unequal_weights` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_block_b_and_zx_match_the_harness_at_equal_weights() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    for name in ["h2o_631g_sa2", "h2o_631g_sa3_mixed"] {
        let plan = run(name);
        let (s, zx) = (&plan.bus().shared, plan.output(ZxS));
        let h = &s.job.harness;
        let (n3, r, root) = (3 * s.n_atom(), s.job.weights.len(), s.job.root);
        let block: Vec<usize> = (h["block"].as_array().expect("the block").iter())
            .map(|s| s.as_u64().expect("a root") as usize)
            .collect();
        let others: Vec<usize> = block.iter().copied().filter(|&s| s != root).collect();
        let array = |key: &str| {
            let entry = &h["arrays"][key];
            let bar = 2.0 * entry["error_bar"].as_f64().expect(key);
            (read(entry["file"].as_str().expect(key)), bar)
        };
        let nuclear = nuclear_repulsion_gradient(&s.molecule);
        let [coupling, phi] = &zx.block;
        let (want, bar) = array("block_h_x");
        let m = block.len();
        let mut off = 0.0_f64;
        for x in 0..n3 {
            for (j, &t) in block.iter().enumerate() {
                for (i, &u) in block.iter().enumerate() {
                    let shift = if t == u { nuclear[x] } else { 0.0 };
                    let got = coupling[u + r * (t + r * x)] + shift;
                    off = off.max((got - want[i + m * (j + m * x)]).abs());
                }
            }
        }
        println!(
            "{name} ℍ^x: off {off:.3e} of {:.3e}, bar {bar:.3e}",
            largest(&want)
        );
        assert!(off <= bar, "{name} ℍ^x: off {off:.3e} past {bar:.3e}");
        let (want, bar) = array("phi_x");
        let mut off = 0.0_f64;
        for x in 0..n3 {
            for (k, &t) in others.iter().enumerate() {
                let got = phi[t + r * (root + r * x)];
                off = off.max((got - want[k + others.len() * x]).abs());
            }
        }
        println!(
            "{name} φ^x: off {off:.3e} of {:.3e}, bar {bar:.3e}",
            largest(&want)
        );
        assert!(off <= bar, "{name} φ^x: off {off:.3e} past {bar:.3e}");
        b_and_zx_match(&plan);
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_single_roots_b_and_zx_are_zero_with_no_solve() {
    let plan = run("h2o_631g");
    let (s, zx, body) = (&plan.bus().shared, plan.output(ZxS), plan.output(BodyS));
    let n3 = 3 * s.n_atom();
    // G^x: the case's right-hand sides over the coordinates.
    let g =
        largest(&body.stacks[1][..n3 * s.count()]).max(largest(&body.stacks[2][..n3 * s.dim()]));
    let worst = (zx.b.iter().chain(&zx.zx)).fold(0.0_f64, |l, v| l.max(largest(v)));
    println!("b^x and z^x at most {worst:.3e}, of G^x's {g:.3e}");
    assert!(worst <= ZERO_BAR * g, "b^x or z^x {worst:.3e}");
    assert!(zx.products.iter().all(|&p| p == 0), "no product");
}
