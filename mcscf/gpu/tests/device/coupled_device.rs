//! `fb_mcscf::coupled::Tenants::solve` (tier 4), the coupled orbital–CI
//! solve, one column a call and three in one call, against the block
//! solve, `zvector::BlockTenants::solve`, on the same H̃ and the same
//! columns; and `RelaxedHessian::apply_coupled` over a block of three
//! against each column alone.
//!
//! **The points**: this tree's converged SA-CASSCF at equal weights,
//! cc-pVDZ / cc-pVDZ-JKFIT, committed as `tests/data/coupled_<case>_c.npy`
//! (C), `_ci.npy` (the roots) and `.json` (the roots' energies, the
//! weights and the space), and H₀, H and H̃ built over them in the test,
//! H lent a block of three (`Hessian::block`), H̃'s response at
//! `response_tolerance_for(1e-10)` and laid out for three columns:
//!
//! - **the skew water** (`examples/water_cs.xyz`), SA(3)-CAS(4,4), on the
//!   push gate;
//! - **decapentaene** (`tests/data/decapentaene.xyz`), SA(2)-CAS(10,10)
//!   over its π space, a slow case.
//!
//! **The columns**, in the energy's rows, as
//! `experimental/zvector_solves`' harness takes them: root 1's g_1 at the
//! point with seeded CI rows, the coupling's g^(01)
//! (`nac::transition_gradient`) with none at `nac::tolerance`'s
//! gap-scaled tolerance, and seeded orbital and CI rows; the seeded rows
//! of norm 0.1 in the pairs and in the CI rows, the CI rows symmetric
//! under the swap of the α and β strings (N_α = N_β: the response is over
//! that space) and off every root.
//!
//! **The bars**, each column at its tolerance t_j:
//!
//! - the λ of the block solve, of the coupled solve one column a call and
//!   of the coupled solve of the three in one call each have an unreduced
//!   residual in the block solve's coordinates at or under t_j, by one
//!   `RelaxedHessian::apply_coupled` at it, the test's own. All are then
//!   solutions of one system to t_j. Their distance is not gated: it is
//!   `A_s⁻¹` of the residuals' difference, and `‖A_s⁻¹‖` is the coupled
//!   operator's, its CI blocks' gaps among it, which ρ, H̃'s Rayleigh
//!   quotient, does not bound (decapentaene's λ differ by 2.9e-10 at
//!   2 t / ρ = 8.3e-10, 1.9e-9 of ‖λ‖);
//! - the call of three makes at most 2 J/K calls a product, its
//!   `apply_coupled` calls (H's block shares its core and its active
//!   call over the columns), where a call a column makes 2 a column's
//!   product (counted, not timed);
//! - `apply_coupled` over three seeded columns (x_o, x_c) is each column
//!   alone within 1e-12 of the largest element, of the orbital and of the
//!   CI rows each: the same fp64 products, H's J/K sums in another batch
//!   order.
//!
//! And ρ is the block solve's, which the coupled solve takes from H̃ with
//! no product (`fb_mcscf::zvector`, "The block solve", 2.). Printed, not
//! gated: each solve's products, ‖Δλ‖ and 2 t / ρ.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Block, Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::zvector::{BlockSpans, Lambda, response_tolerance_for};
use fb_mcscf::{coupled, nac};

use crate::common::{Tables, fd};

/// The tolerance of the solves, the coupling's gap-scaled from it.
const TOLERANCE: f64 = 1e-10;
/// The columns of the block, of H's and of the coupled solve's call.
const K: usize = 3;
/// `apply_coupled` over the block against each column alone, of the
/// largest element.
const BLOCK_BAR: f64 = 1e-12;
/// Each column's norm over its pairs and over its CI rows.
const SIZE: f64 = 0.1;
/// The seeds: g_1's CI rows, the third column's orbital and CI rows, and
/// the product's columns' orbital and CI rows.
const SEEDS: [u64; 5] = [4844, 4845, 4846, 4982, 4983];
/// The ring of the manager's passes.
const RING: usize = 2;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// What every step reads: the bases, the manager's dimensions and metric,
/// h, the point and its strings.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    /// C (`n_ao × n_mo`), the roots side by side in the full layout, their
    /// energies and weights, and `(n_core, n_act)`.
    c: Vec<f64>,
    ci: Vec<f64>,
    energies: Vec<f64>,
    weights: Vec<f64>,
    space: (usize, usize),
    alpha: StringSet,
    beta: StringSet,
}

impl Shared {
    /// The packed pairs and the CI's dimension.
    fn sizes(&self) -> (usize, usize) {
        let (nc, a) = self.space;
        let count = Pairs::new(self.dims.n_ao, nc, a)
            .expect("the pairs")
            .count();
        (count, self.alpha.count() * self.beta.count())
    }

    /// The point `stem` names, in its xyz under the checkout.
    fn load(stem: &str, xyz: &str) -> Shared {
        let molecule = fb_io::xyz::read_xyz(&root().join(xyz), 0, 1).expect("the xyz");
        let place =
            |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
        let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
        let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
        let dims = EriDims::count(&basis, Some(&aux));
        let (n, q) = (dims.n_ao, dims.n_aux);
        let packed = fb_integrals_host::df_metric::metric(&aux);
        let mut metric = vec![0.0; q * q];
        for p in 0..q {
            for r in 0..=p {
                let v = packed[p * (p + 1) / 2 + r];
                metric[p + q * r] = v;
                metric[r + q * p] = v;
            }
        }
        let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
        let potential =
            fb_integrals_host::v_potential_en::potential_en(&basis, &point_charges(&molecule));
        let mut h = vec![0.0; n * n];
        for p in 0..n {
            for r in 0..=p {
                let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
                h[p + n * r] = v;
                h[r + n * p] = v;
            }
        }
        let doc: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(data(&format!("coupled_{stem}.json"))).expect("the point"),
        )
        .expect("the point");
        let floats = |key: &str| -> Vec<f64> {
            (doc[key].as_array().expect("an array").iter())
                .map(|v| v.as_f64().expect("a number"))
                .collect()
        };
        let size = |key: &str| doc[key].as_u64().expect("a size") as usize;
        let (nc, a, electrons) = (size("n_core"), size("ncas"), size("nelecas") / 2);
        let npy = |suffix: &str| {
            fb_io::npy::read_npy(&data(&format!("coupled_{stem}_{suffix}.npy")))
                .expect("the committed point")
                .data
        };
        let (c, ci) = (npy("c"), npy("ci"));
        let alpha = StringSet::new(a, electrons).unwrap();
        let beta = StringSet::new(a, electrons).unwrap();
        let (energies, weights) = (floats("energies"), floats("weights"));
        assert_eq!(c.len(), n * n, "C is n_ao × n_mo");
        assert_eq!(
            ci.len(),
            weights.len() * alpha.count() * beta.count(),
            "a root a weight"
        );
        Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc: nuclear_repulsion_energy(&molecule),
            c,
            ci,
            energies,
            weights,
            space: (nc, a),
            alpha,
            beta,
        }
    }
}

/// The bus: the manager, and the probe's results.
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

/// The manager and the metric it is built from.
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
        _: &mut Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A solve's results for one column: its products, its reported and the
/// test's unreduced residual, and its λ (the pairs, then the CI rows).
#[derive(Debug, Default)]
struct Solve {
    products: usize,
    reported: f64,
    residual: f64,
    lambda: Vec<f64>,
}

/// One column's tolerance and its three solves: the block solve's, the
/// coupled solve's alone and in the call of three.
#[derive(Debug, Default)]
struct Column {
    name: &'static str,
    tolerance: f64,
    block: Solve,
    single: Solve,
    joint: Solve,
}

/// What the probe saw: ρ by the block solve, the coupled solve alone and
/// in the call of three; each column's results; the J/K calls of the
/// calls a column and of the call of three; and `apply_coupled` over the
/// block and each column alone, the orbital rows then the CI rows.
#[derive(Default)]
struct Got {
    rho: [f64; 3],
    columns: Vec<Column>,
    passes: (usize, usize),
    block: [Vec<f64>; 2],
    single: [Vec<f64>; 2],
}

struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    /// h_eff, (tu|vw), ppaa and papa.
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    /// g_1 and g^(01), side by side.
    gradients: DeviceBuf<f64>,
    /// diag(H₀), and the checks' x_o, x_c, y_o and y_c, K columns each.
    ci_diagonal: DeviceBuf<f64>,
    check: [DeviceBuf<f64>; 4],
    layouts: Option<(Tables, Response, BlockSpans, coupled::Spans, Block)>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// The seeded CI rows a root over `roots` (`dim` each), symmetric under
/// the swap of the `strings` α and β strings, off every root, of norm
/// [`SIZE`] in all.
fn ci_rows(seed: u64, roots: &[f64], dim: usize, strings: usize) -> Vec<f64> {
    let mut rows = fd::direction(seed, roots.len());
    for block in rows.chunks_mut(dim) {
        for ia in 0..strings {
            for ib in 0..ia {
                let mean = 0.5 * (block[ia * strings + ib] + block[ib * strings + ia]);
                block[ia * strings + ib] = mean;
                block[ib * strings + ia] = mean;
            }
        }
        for c in roots.chunks(dim) {
            let along: f64 = block.iter().zip(c).map(|(x, y)| x * y).sum();
            for (x, y) in block.iter_mut().zip(c) {
                *x -= along * y;
            }
        }
    }
    let scale = SIZE / norm(&rows);
    rows.iter_mut().for_each(|v| *v *= scale);
    rows
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// `device`'s head `len` down through `staging`, and the staging back.
fn read(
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

/// `host` up into `device`'s head through `staging`, and the staging back.
fn write(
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

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (nc, a) = s.space;
        let m = s.dims.n_ao;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), (2 * K, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let n = s.dims.n_ao;
        let (m, (nc, a), nr) = (n, s.space, s.weights.len());
        let (count, dim) = s.sizes();
        let rows = nr * dim;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let tables = Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        let response = Response::new(
            &mut device,
            &mut pinned,
            &tables.sigmas.0,
            (&s.alpha, &s.beta),
            (m, nc, a),
            (nr, K),
        )
        .deflating(&mut device, &mut pinned);
        let block = BlockSpans::new(&mut device, &mut pinned, (count, nr, dim), 1);
        let solve = coupled::Spans::new(&mut device, &mut pinned, (count, nr, dim), K);
        let h_block = Block::new(&mut device, (n, m, nc, a), K);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let staging = [
            n * n,
            host_len(m, nc, a),
            tables.sigmas.0.staging_len(),
            K * rows,
            2 * count,
            a.pow(4),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            c: dev(n * m),
            h: dev(n * n),
            roots: dev(rows),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            store: dev(store_len(n, m, nc, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            gradients: dev(2 * count),
            ci_diagonal: dev(dim),
            check: [count, rows, count, rows].map(|len| dev(K * len)),
            layouts: Some((tables, response, block, solve, h_block)),
            staging: Some(budget.pinned(0, staging)),
            strings: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; s.dims.n_aux * a * m],
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the point, the solves and the check")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let n = s.dims.n_ao;
        let (m, (nc, a)) = (n, s.space);
        let (count, dim) = s.sizes();
        let rows = s.weights.len() * dim;
        let (tables, response, block, solve, h_block) = out.layouts.take().expect("laid out once");
        let mut t = tables.carve(lease, (&s.alpha, &s.beta));
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = write(held, &s.h, &mut out.h, staging)?;
        staging = write(held, &s.c, &mut out.c, staging)?;
        staging = write(held, &s.ci, &mut out.roots, staging)?;

        // H₀ at the point and its diagonal, the RDMs at the weights, the
        // Fock, H and H̃.
        let [h_eff, eri, ppaa, papa] = &mut out.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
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
        let (h_host, back) = read(held, &into.h_eff, a * a, staging)?;
        let (eri_host, back) = read(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_host, &eri_host, back)?
            .sync()?;
        t.sigma.diagonal(
            held.gpu(0),
            &t.sets.0,
            &t.sets.1,
            &mut part_mut(&mut out.ci_diagonal, 0, dim),
        )?;
        let h0;
        (h0, staging) = read(held, &out.ci_diagonal, dim, staging)?;

        // g_1 at root 1's RDMs and g^(01) at the pair's symmetrized
        // transition RDMs, the harness's.
        let mut one_hot = vec![0.0; s.weights.len()];
        one_hot[1] = 1.0;
        for transition in [false, true] {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let sets = (&t.sets.0, &t.sets.1);
            if transition {
                let (bra, ket) = (part(&out.roots, 0, dim), part(&out.roots, dim, dim));
                rdm::trans_rdm12(
                    gpu,
                    sets,
                    CiLayout::Full,
                    &bra,
                    &ket,
                    gamma,
                    gamma2,
                    &mut out.rdm_scratch,
                )?;
            } else {
                let vectors = part(&out.roots, 0, rows);
                rdm::rdm12(
                    gpu,
                    sets,
                    CiLayout::Full,
                    &one_hot,
                    &vectors,
                    gamma,
                    gamma2,
                    &mut out.rdm_scratch,
                )?;
            }
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            (_, staging) = fock::build(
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
            let gpu = held.gpu(0);
            if transition {
                nac::transition_gradient(
                    gpu,
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut out.gradients, count, count),
                )?;
            } else {
                gpu.stream().copy_device(
                    &mut part_mut(&mut out.gradients, 0, count),
                    &part(&matrices.gradient, 0, count),
                )?;
            }
        }
        let gradients;
        (gradients, staging) = read(held, &out.gradients, 2 * count, staging)?;
        let (g1, g01) = gradients.split_at(count);
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            &s.weights,
            &part(&out.roots, 0, rows),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut out.rdm_scratch,
        )?;
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        (_, staging) = fock::build(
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
        let (g, back) = read(held, &matrices.gradient, count, staging)?;
        println!("the SA point: |g_SA| {:.1e}", norm(&g));
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, back),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;
        let mut responding = response.carve(lease);
        let mut blocking = h_block.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian.block(&mut blocking),
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&s.energies, &s.weights, part(&out.roots, 0, rows)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(TOLERANCE));

        // The three columns, in the energy's rows, and their tolerances.
        let orbital = |seed| -> Vec<f64> {
            (fd::direction(seed, count).iter())
                .map(|v| v * SIZE)
                .collect()
        };
        let strings = s.alpha.count();
        let gap = s.energies[1] - s.energies[0];
        let columns = [
            (
                "g_1 + seeded CI rows",
                g1.to_vec(),
                ci_rows(SEEDS[0], &s.ci, dim, strings),
                TOLERANCE,
            ),
            (
                "the coupling g^(01)",
                g01.to_vec(),
                vec![0.0; rows],
                nac::tolerance(TOLERANCE, gap),
            ),
            (
                "seeded, both kinds",
                orbital(SEEDS[1]),
                ci_rows(SEEDS[2], &s.ci, dim, strings),
                TOLERANCE,
            ),
        ];
        let (mut block, mut solve) = (block.carve(lease), solve.carve(lease));
        let lambda = |o: &[f64], c: &[f64]| o.iter().chain(c).copied().collect::<Vec<f64>>();
        // Each column by the block solve, then by the coupled solve alone.
        let mut single_passes = 0;
        for (name, b_o, b_c, tolerance) in &columns {
            let (mut l_o, mut l_c) = (vec![0.0; count], vec![0.0; rows]);
            let (mut products, mut residuals) = ([0], [0.0]);
            out.got.rho[0] = block.solve(
                held,
                &mut relaxed,
                (b_o, b_c, &[]),
                &diagonal,
                *tolerance,
                None,
                None,
                &mut Lambda {
                    orbital: &mut l_o,
                    ci: &mut l_c,
                    theta: &mut [],
                    products: &mut products,
                    residuals: &mut residuals,
                },
            )?;
            let by_block = Solve {
                products: products[0],
                reported: residuals[0],
                residual: 0.0,
                lambda: lambda(&l_o, &l_c),
            };
            let before = manager.passes();
            out.got.rho[1] = solve.solve(
                held,
                &mut relaxed,
                (b_o, b_c),
                (&part(&out.roots, 0, rows), &s.energies),
                (&diagonal, &h0),
                &[*tolerance],
                &mut Lambda {
                    orbital: &mut l_o,
                    ci: &mut l_c,
                    theta: &mut [],
                    products: &mut products,
                    residuals: &mut residuals,
                },
            )?;
            single_passes += manager.passes() - before;
            out.got.columns.push(Column {
                name,
                tolerance: *tolerance,
                block: by_block,
                single: Solve {
                    products: products[0],
                    reported: residuals[0],
                    residual: 0.0,
                    lambda: lambda(&l_o, &l_c),
                },
                joint: Solve::default(),
            });
        }

        // The three in one call.
        let b_o: Vec<f64> = columns.iter().flat_map(|c| c.1.clone()).collect();
        let b_c: Vec<f64> = columns.iter().flat_map(|c| c.2.clone()).collect();
        let tolerances: Vec<f64> = columns.iter().map(|c| c.3).collect();
        let (mut l_o, mut l_c) = (vec![0.0; K * count], vec![0.0; K * rows]);
        let (mut products, mut residuals) = ([0; K], [0.0; K]);
        let before = manager.passes();
        out.got.rho[2] = solve.solve(
            held,
            &mut relaxed,
            (&b_o, &b_c),
            (&part(&out.roots, 0, rows), &s.energies),
            (&diagonal, &h0),
            &tolerances,
            &mut Lambda {
                orbital: &mut l_o,
                ci: &mut l_c,
                theta: &mut [],
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        out.got.passes = (single_passes, manager.passes() - before);
        for (j, column) in out.got.columns.iter_mut().enumerate() {
            column.joint = Solve {
                products: products[j],
                reported: residuals[j],
                residual: 0.0,
                lambda: lambda(&l_o[j * count..][..count], &l_c[j * rows..][..rows]),
            };
        }

        // Each λ's unreduced residual, the test's own: one coupled
        // product, its CI rows unweighted, against b in the block solve's
        // coordinates, the CI rows over 2 w_r.
        for (column, (_, b_o, b_c, _)) in out.got.columns.iter_mut().zip(&columns) {
            for solved in [&mut column.block, &mut column.single, &mut column.joint] {
                let [x_o, x_c, y_o, y_c] = &mut out.check;
                let (o, c) = solved.lambda.split_at(count);
                staging = write(held, o, x_o, staging)?;
                staging = write(held, c, x_c, staging)?;
                relaxed.apply_coupled(
                    held,
                    1,
                    (&part(x_o, 0, count), &part(x_c, 0, rows), &[]),
                    (
                        &mut part_mut(y_o, 0, count),
                        &mut part_mut(y_c, 0, rows),
                        &mut [],
                    ),
                )?;
                let (y, back) = read(held, y_o, count, staging)?;
                let r_o: f64 = y.iter().zip(b_o).map(|(y, b)| (y + b).powi(2)).sum();
                let (y, back) = read(held, y_c, rows, back)?;
                staging = back;
                let r_c: f64 = (y.iter().zip(b_c).enumerate())
                    .map(|(at, (y, b))| (y + b / (2.0 * s.weights[at / dim])).powi(2))
                    .sum();
                solved.residual = (r_o + r_c).sqrt();
            }
        }

        // apply_coupled over K seeded columns in one call, then each alone.
        let x_o: Vec<f64> = (0..K).flat_map(|j| orbital(SEEDS[3] + j as u64)).collect();
        let x_c: Vec<f64> = (0..K)
            .flat_map(|j| ci_rows(SEEDS[4] + j as u64, &s.ci, dim, strings))
            .collect();
        let [dx_o, dx_c, y_o, y_c] = &mut out.check;
        staging = write(held, &x_o, dx_o, staging)?;
        staging = write(held, &x_c, dx_c, staging)?;
        for alone in [false, true] {
            if alone {
                for j in 0..K {
                    relaxed.apply_coupled(
                        held,
                        1,
                        (
                            &part(dx_o, j * count, count),
                            &part(dx_c, j * rows, rows),
                            &[],
                        ),
                        (
                            &mut part_mut(y_o, j * count, count),
                            &mut part_mut(y_c, j * rows, rows),
                            &mut [],
                        ),
                    )?;
                }
            } else {
                relaxed.apply_coupled(
                    held,
                    K,
                    (&part(dx_o, 0, K * count), &part(dx_c, 0, K * rows), &[]),
                    (
                        &mut part_mut(y_o, 0, K * count),
                        &mut part_mut(y_c, 0, K * rows),
                        &mut [],
                    ),
                )?;
            }
            let (orbital, back) = read(held, y_o, K * count, staging)?;
            let (ci, back) = read(held, y_c, K * rows, back)?;
            staging = back;
            let into = if alone {
                &mut out.got.single
            } else {
                &mut out.got.block
            };
            *into = [orbital, ci];
        }
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut ProbeOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &ProbeOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The point `stem` names, both solves over its two columns, against the
/// module's bars.
fn check(stem: &str, xyz: &str) {
    fb_core_gpu::check_library().unwrap();
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared::load(stem, xyz),
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan: Plan<Run> = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let got = &plan.output(Probe).got;
    let [rho, single_rho, joint_rho] = got.rho;
    println!(
        "{stem}: ρ {rho:.4e} (the coupled solve's {single_rho:.4e} alone, {joint_rho:.4e} in the \
         call of {K})"
    );
    assert!(
        rho == single_rho && rho == joint_rho,
        "the coupled solve takes H̃'s ρ"
    );
    for column in &got.columns {
        let figure = 2.0 * column.tolerance / rho;
        let difference: Vec<f64> = (column.joint.lambda.iter())
            .zip(&column.single.lambda)
            .map(|(x, y)| x - y)
            .collect();
        let delta = norm(&difference);
        println!(
            "  {} at t {:.2e}: block {} products, residual {:.3e} (reported {:.3e}); coupled \
             alone {} products, residual {:.3e} (reported {:.3e}); in the call of {K} {} \
             products, residual {:.3e} (reported {:.3e}); ‖Δλ‖ alone to in the call {delta:.3e}, \
             relative {:.3e}, 2 t / ρ {figure:.2e} (not gated)",
            column.name,
            column.tolerance,
            column.block.products,
            column.block.residual,
            column.block.reported,
            column.single.products,
            column.single.residual,
            column.single.reported,
            column.joint.products,
            column.joint.residual,
            column.joint.reported,
            delta / norm(&column.single.lambda),
        );
    }
    for column in &got.columns {
        for (solve, solved) in [
            ("block", &column.block),
            ("coupled", &column.single),
            ("coupled call of three's", &column.joint),
        ] {
            assert!(
                solved.residual <= column.tolerance,
                "{stem} {}: the {solve} solve's unreduced residual {:e} is above {:e}",
                column.name,
                solved.residual,
                column.tolerance
            );
        }
    }

    // The J/K calls: the call of three's products are its calls of
    // apply_coupled, the most any column took.
    let (single, joint) = got.passes;
    let alone: usize = got.columns.iter().map(|c| c.single.products).sum();
    let calls = got
        .columns
        .iter()
        .map(|c| c.joint.products)
        .max()
        .unwrap_or(0);
    println!(
        "{stem}: J/K calls: {single} over {alone} products a column alone ({:.2} a product); \
         {joint} over the call of {K}'s {calls} products of the block ({:.2} a product, bar 2)",
        single as f64 / alone as f64,
        joint as f64 / calls as f64
    );
    assert!(
        joint <= 2 * calls,
        "{stem}: the call of {K} made {joint} J/K calls over {calls} products"
    );

    // apply_coupled over the block against each column alone.
    for (rows, (block, single)) in ["orbital", "CI"]
        .iter()
        .zip(got.block.iter().zip(&got.single))
    {
        let scale = single.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let gap = (block.iter().zip(single)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        println!(
            "{stem}: apply_coupled over {K} columns, its {rows} rows off each column alone \
             {gap:.2e} of max {scale:.4e} (bar {BLOCK_BAR:.0e} relative)"
        );
        assert!(
            gap <= BLOCK_BAR * scale,
            "{stem}: apply_coupled over the block is off each column alone by {gap:e} in its \
             {rows} rows"
        );
    }
}

/// The skew water's SA(3) (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_waters_coupled_solve_is_the_block_solves() {
    check("water_cs", "examples/water_cs.xyz");
}

/// Decapentaene's SA(2) over its π space (the module's doc), a slow case.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn decapentaenes_coupled_solve_is_the_block_solves() {
    if fast_tests() {
        println!("decapentaene's coupled solve: a slow case, skipped");
        return;
    }
    check("decapentaene", "tests/data/decapentaene.xyz");
}
