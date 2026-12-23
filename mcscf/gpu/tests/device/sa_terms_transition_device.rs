//! `fb_mcscf::sa_terms::Tenants::transition` (tier 4), a transition's
//! densities and F^\[x\] at a caller's orbitals and vectors, on
//! `casscf_cubic.json`'s `h2o_631g_sa2_unequal`: `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals,
//! two roots at the average's weights (0.7, 0.3), its orbitals (rows into
//! the tree's AO order, `pyscf_rows`) and roots, the case's multipliers z
//! and its seeded unit vector a (`random_*`), loaded, never solved.
//!
//! - **Check (a)**, at the seeded inputs: K is a's pairs unpacked, and the
//!   vectors are [`ci_rows`]' `2 R` along a's CI rows and Θ and z's, at the
//!   weights `w_r / 2` twice over. The s-derivative of `transition`'s
//!   F^\[x\] at C (1 + s K), the active space formed there, by
//!   [`STENCIL`]'s nine-point weights at h = 0.05, against
//!   `derivative::Tenants::fock_rotated` along K at the two signs' RDMs at
//!   C, their difference, plus `F^[x] K − K F^[x]`, its outer index's
//!   (`rotation_device.rs`). F^\[x\] at C (1 + s K) is a polynomial in s
//!   of degree at most eight (C on four indices of an integral and the
//!   core density's two, and S^x's pair against them), which the stencil
//!   takes exactly, so the bar is the evaluations' rounding: the fit's,
//!   ε κ(M) of the largest F^\[x\], κ(M) = 2e6 for the JKFIT metric, over
//!   the stencil's `Σ |w_k| / h`, and `fock_rotated`'s once more.
//! - **Path agreement**, at the point's C and roots: `transition` at
//!   `c_r ± ½ dc_r` with the active space formed in its own tenants against
//!   `z_c` at z, the point's integrals given, within 1e-10 of each array's
//!   largest element (`docs/testing.md`, "Acceptance criteria: one run, a
//!   bar from analysis"): the same arithmetic, the integrals made twice.
//!
//! The stencil is over parameters at one geometry, nine calls in about two
//! seconds, so it is taken here and not committed (`rotation_device.rs`'s
//! reason). Measured on the A100 (CUDA): the derivative within 3.4e-14 of
//! `fock_rotated`'s largest 2.6e-3 (bar 6.6e-11), path agreement within
//! 5.6e-16 of F^\[x\]_T's largest 5.9e-3, the RDMs to the bit; 3.6 s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::cubic::densities::{STENCIL, ci_rows, displace};
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::sa_terms::{self, Transition};
use fb_mcscf::zvector::rotating_pairs;

use crate::common;
use common::pyscf_rows;

/// The ring of the manager's passes.
const RING: usize = 2;
/// The two-root case at unequal weights.
const CASE: &str = "h2o_631g_sa2_unequal";
/// Path agreement, relative to an array's largest element.
const AGREEMENT: f64 = 1e-10;
/// κ(M), the JKFIT metric's condition number the fit's rounding carries.
const METRIC_CONDITION: f64 = 2e6;
/// The stencil's step.
const STEP: f64 = 0.05;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    molecule: Molecule,
    orbitals: (usize, usize, usize),
    alpha: StringSet,
    beta: StringSet,
    /// C, the tree's AO rows.
    c: Vec<f64>,
    /// Every root, side by side.
    ci: Vec<f64>,
    /// The average's weights.
    weights: Vec<f64>,
    /// z, the case's multipliers in the operator's layout at the weights.
    z: Vec<f64>,
    /// The seeded unit vector's packed pairs, K's.
    pairs: Vec<f64>,
    /// [`ci_rows`]' `2 R` vectors `plus` and `minus` along the seeded
    /// vector's CI rows and Θ and z's.
    vectors: (Vec<f64>, Vec<f64>),
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Probe>,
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
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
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
            metric: budget.device(0, q * q),
            m1: budget.device(0, 3 * q * q),
            staging: Some(budget.pinned(0, 3 * q * q)),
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
        staging = upload(held, &s.metric, &mut out.metric, staging)?;
        let mut m1 = vec![0.0; 3 * s.dims.n_aux * s.dims.n_aux];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload(held, &m1, &mut out.m1, staging)?;
        out.staging = Some(staging);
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

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

/// The first derivatives of S and of `T + V` over every atom.
fn one_electron(s: &Shared) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.molecule.natoms() as usize;
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
}

/// γ_T, Γ_T and F^\[x\]_T.
type Densities = [Vec<f64>; 3];

struct Probe {
    /// `transition` at each of [`STENCIL`]'s points, then at C.
    stencil: Vec<Densities>,
    /// `fock_rotated` at the plus sign's RDMs less at the minus sign's.
    rotated: Vec<f64>,
    /// K, `n_mo²`.
    kappa_host: Vec<f64>,
    /// `z_c` at z, then `transition` at `c ± ½ dc` with its own integrals.
    path: Vec<Densities>,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at the average.
    matrices: [DeviceBuf<f64>; 4],
    /// γ and Γ at the average, then at the vectors' plus and minus.
    gamma: [DeviceBuf<f64>; 3],
    gamma2: [DeviceBuf<f64>; 3],
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    spans: Option<(derivative::Spans, sa_terms::Spans, common::Tables)>,
    c: DeviceBuf<f64>,
    /// C (1 + s K).
    moved: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    /// The `2 R` vectors of a sign.
    vectors: DeviceBuf<f64>,
    packed: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct ProbeS;

/// A [`Densities`]' host ends for `(n_act, n_mo, 3 n_atom)`.
fn densities((a, m, n3): (usize, usize, usize)) -> Densities {
    [vec![0.0; a * a], vec![0.0; a.pow(4)], vec![0.0; n3 * m * m]]
}

fn download(
    held: &mut Held<'_>,
    from: &DeviceBuf<f64>,
    len: usize,
    staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let staging = held
        .gpu(0)
        .stream()
        .download(staging, &part(from, 0, len))?
        .sync()?;
    Ok((staging[..len].to_vec(), staging))
}

impl Step<Run> for ProbeS {
    const NAME: &'static str = "probe";
    type Output = Probe;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Probe> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, _, a) = s.orbitals;
        let calls = [
            derivative::least(&s.dims, &s.aux, s.orbitals),
            sa_terms::least(&s.dims, &s.aux, m),
            EriManager::active_space_least(&s.dims, (m, a), RING),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        sa_terms::fits(&s.dims, &s.aux, m, None)?;
        let (q, count) = (s.dims.n_aux, Pairs::new(m, nc, a)?.count());
        let (dim, r) = (ci_dim(s), s.weights.len());
        let atoms = s.molecule.natoms() as usize;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (m, nc, a),
            (r, atoms),
        )
        .with_rotation((&mut device, &mut pinned));
        let terms = sa_terms::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (m, nc, a),
            (dim, &s.weights),
            (atoms, 0),
        )?
        .with_z((&mut device, &mut pinned), atoms)
        .with_orbitals((&mut device, &mut pinned), &s.dims, 2 * r);
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            stencil: Vec::new(),
            rotated: Vec::new(),
            kappa_host: Vec::new(),
            path: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            gamma: [a * a; 3].map(dev),
            gamma2: [a.pow(4); 3].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            slab: vec![f64::NAN; q * a * m],
            spans: Some((walk, terms, tables)),
            c: dev(n * m),
            moved: dev(n * m),
            h: dev(n * n),
            roots: dev(dim * r),
            vectors: dev(2 * dim * r),
            packed: dev(count),
            kappa: dev(m * m),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, 2 * dim * r, a.pow(4), m * m]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the point, then the stencil and the path"
    )]
    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (walk, terms, tables) = out.spans.take().expect("laid out once");
        let mut walk = walk.carve(lease);
        let mut terms = terms.carve(lease);
        let tables = tables.carve(lease, (&s.alpha, &s.beta));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (dim, r) = (ci_dim(s), s.weights.len());
        let (lr, count) = (dim * r, Pairs::new(m, nc, a)?.count());
        let n3 = 3 * s.molecule.natoms() as usize;
        let shape = (a, m, n3);
        let bases = (&s.dims, (&s.basis, &s.aux));
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let (sx, hx) = one_electron(s);
        let mut sets = tables.sets;
        let mut response = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.ci, &mut out.roots, staging)?;
        // The average's point: the active space, its RDMs and Fock.
        let [h_eff, eri_aa, ppaa, papa] = &mut out.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri_aa, 0, a.pow(4)),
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
            (&mut work, &mut out.slab),
            &mut into,
        )?;
        // The average's RDMs, then each sign's of the vectors at w / 2 twice.
        let halves: Vec<f64> = (0..2)
            .flat_map(|_| s.weights.iter().map(|w| w / 2.0))
            .collect();
        for k in 0..3 {
            let (weights, len) = if k == 0 {
                (&s.weights[..], lr)
            } else {
                let from = if k == 1 { &s.vectors.0 } else { &s.vectors.1 };
                staging = upload(held, from, &mut out.vectors, staging)?;
                (&halves[..], 2 * lr)
            };
            let vectors = if k == 0 { &out.roots } else { &out.vectors };
            rdm::rdm12(
                held.gpu(0),
                (&sets.0, &sets.1),
                CiLayout::Full,
                weights,
                &part(vectors, 0, len),
                &mut part_mut(&mut out.gamma[k], 0, a * a),
                &mut part_mut(&mut out.gamma2[k], 0, a.pow(4)),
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
        let (_, back) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            (e_core, &into),
            (
                part(&out.gamma[0], 0, a * a),
                part(&out.gamma2[0], 0, a.pow(4)),
            ),
            (&mut out.fock_scratch, staging),
            &mut matrices,
        )?;
        staging = back;
        let point_at = |k: usize| Point {
            c: part(&out.c, 0, n * m),
            h: part(&out.h, 0, n * n),
            fock: &matrices,
            integrals: (
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            rdms: (
                part(&out.gamma[k], 0, a * a),
                part(&out.gamma2[k], 0, a.pow(4)),
            ),
            roots: part(&out.roots, 0, lr),
            weights: &s.weights,
        };
        let point = point_at(0);
        // K from a's pairs, on the device and the host.
        staging = upload(held, &s.pairs, &mut out.packed, staging)?;
        Pairs::new(m, nc, a)?.unpack(held.gpu(0), &out.packed, &mut out.kappa)?;
        let (kappa_host, back) = download(held, &out.kappa, m * m, staging)?;
        staging = back;
        out.staging = Some(staging);
        out.kappa_host = kappa_host;
        let kappa = part(&out.kappa, 0, m * m);
        // Check (a): transition at each C (1 + s_k K), then at C.
        let started = Instant::now();
        let at_s = STENCIL.iter().map(|&(k, _, _)| k * STEP).chain([0.0]);
        for step in at_s {
            displace(
                held.gpu(0),
                (part(&out.c, 0, n * m), kappa),
                step,
                &mut part_mut(&mut out.moved, 0, n * m),
            )?;
            let mut got = densities(shape);
            let [gamma, gamma2, fock_t] = &mut got;
            terms.transition(
                manager,
                bases,
                held,
                (&mut walk, &mut response, (&sets.0, &sets.1)),
                (&sx, &hx),
                m1,
                &point,
                (part(&out.moved, 0, n * m), None),
                (&halves, &s.vectors.0, &s.vectors.1),
                Transition {
                    gamma,
                    gamma2,
                    fock: fock_t,
                },
            )?;
            out.stencil.push(got);
        }
        println!(
            "transition at {} orbital sets: {:.1} s",
            STENCIL.len() + 1,
            started.elapsed().as_secs_f64()
        );
        let mut rotated = [vec![0.0; n3 * m * m], vec![0.0; n3 * m * m]];
        for (k, to) in rotated.iter_mut().enumerate() {
            walk.fock_rotated(
                manager,
                bases,
                held,
                0..n3 / 3,
                &hx,
                m1,
                &point_at(k + 1),
                kappa,
                to,
            )?;
        }
        let [plus, minus] = rotated;
        out.rotated = plus.iter().zip(&minus).map(|(p, q)| p - q).collect();
        // Path agreement: z_c at z, then transition at c ± ½ dc with its own
        // integrals.
        let mut got = densities(shape);
        {
            let [gamma, gamma2, fock_t] = &mut got;
            terms.z_c(
                manager,
                bases,
                held,
                (&mut walk, &mut response, (&sets.0, &sets.1)),
                (&sx, &hx),
                m1,
                &point,
                (e_core, &into),
                &s.z,
                Transition {
                    gamma,
                    gamma2,
                    fock: fock_t,
                },
            )?;
        }
        out.path.push(got);
        let (plus, minus) = halves_of(s, &s.z);
        let mut got = densities(shape);
        {
            let [gamma, gamma2, fock_t] = &mut got;
            terms.transition(
                manager,
                bases,
                held,
                (&mut walk, &mut response, (&sets.0, &sets.1)),
                (&sx, &hx),
                m1,
                &point,
                (part(&out.c, 0, n * m), None),
                (&s.weights, &plus, &minus),
                Transition {
                    gamma,
                    gamma2,
                    fock: fock_t,
                },
            )?;
        }
        out.path.push(got);
        Ok(())
    }

    no_files!();
}

/// `c_r ± ½ dc_r` at z (`z_c`'s change of the roots), the test's own.
fn halves_of(s: &Shared, z: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (m, nc, a) = s.orbitals;
    let (dim, r) = (ci_dim(s), s.weights.len());
    let count = Pairs::new(m, nc, a).unwrap().count();
    let c = &s.ci;
    let mut dc = z[count..count + dim * r].to_vec();
    for root in 0..r {
        for other in 0..r {
            let cs = &c[other * dim..][..dim];
            let overlap: f64 = cs
                .iter()
                .zip(&dc[root * dim..][..dim])
                .map(|(x, y)| x * y)
                .sum();
            for (d, x) in dc[root * dim..][..dim].iter_mut().zip(cs) {
                *d -= overlap * x;
            }
        }
    }
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    let rotating = pairs
        .zip(rotating_pairs(&s.weights))
        .filter_map(|(p, on)| on.then_some(p));
    for ((low, high), theta) in rotating.zip(&z[count + dim * r..]) {
        for i in 0..dim {
            dc[low * dim + i] += theta * c[high * dim + i];
            dc[high * dim + i] -= theta * c[low * dim + i];
        }
    }
    let plus = c.iter().zip(&dc).map(|(x, d)| x + 0.5 * d).collect();
    let minus = c.iter().zip(&dc).map(|(x, d)| x - 0.5 * d).collect();
    (plus, minus)
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the fixture"))
        .expect("the fixture")
}

/// The harness's case `name`, then the point's.
fn cases(name: &str) -> (serde_json::Value, serde_json::Value) {
    let harness = json("casscf_cubic.json");
    let case = (harness["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    let doc = json("casscf_hessian.json");
    let point = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == case["point"]["case"])
        .expect("the point")
        .clone();
    (case, point)
}

/// The plan on gpu0, budgeted and run.
#[allow(
    clippy::too_many_lines,
    reason = "the point, the inputs, then the plan"
)]
fn run(case: &serde_json::Value, point: &serde_json::Value) -> Plan<Run> {
    assert_eq!(point["basis"], "6-31g");
    assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
    let atoms = (point["atoms"].as_array().expect("atoms").iter())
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
    let size = |key: &str| point[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = floats(&point["nelecas"]);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let file = |key: &str| read(point["arrays"][key].as_str().expect("an array"));
    let pyscf = file("c");
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let dim = size("na") * size("nb");
    let weights = floats(&case["weights"]);
    let r = weights.len();
    let ci = file("ci")[..dim * r].to_vec();
    // A column's K (its lower pairs packed), CI rows and R × R Θ, the
    // harness's `theta[s + R r]` at r < s.
    let array = |holder: &str, key: &str| read(case[holder][key].as_str().expect("an array"));
    let o = nc + a;
    let packed = |k: &[f64]| {
        let mut out = Vec::new();
        for col in 0..o {
            for row in (if col < nc { nc } else { o })..m {
                out.push(k[row + m * col]);
            }
        }
        out
    };
    let z_theta = array("vectors", "z_theta");
    let mut z = packed(&array("vectors", "z_orb")[..m * m]);
    z.extend_from_slice(&array("vectors", "z_ci")[..dim * r]);
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for ((low, high), rotates) in pairs.zip(rotating_pairs(&weights)) {
        if rotates {
            z.push(z_theta[high + r * low]);
        }
    }
    let pairs = packed(&array("inputs", "random_orb")[..m * m]);
    let mut vectors = (vec![0.0; 2 * dim * r], vec![0.0; 2 * dim * r]);
    ci_rows(
        &ci,
        (
            &array("inputs", "random_ci")[..dim * r],
            &array("inputs", "random_theta")[..r * r],
        ),
        (&array("vectors", "z_ci")[..dim * r], &z_theta[..r * r]),
        (&mut vectors.0, &mut vectors.1),
    );
    let packed_metric = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for t in 0..=p {
            let v = packed_metric[p * (p + 1) / 2 + t];
            metric[p + q * t] = v;
            metric[t + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for t in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + t] + potential[p * (p + 1) / 2 + t];
            h[p + n * t] = v;
            h[t + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&molecule);
    let alpha = StringSet::new(a, electrons[0] as usize).unwrap();
    let beta = StringSet::new(a, electrons[1] as usize).unwrap();
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            molecule,
            orbitals: (m, nc, a),
            alpha,
            beta,
            c,
            ci,
            weights,
            z,
            pairs,
            vectors,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(ProbeS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

fn off(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()))
}

/// Check (a), then path agreement, over one plan.
///
/// Slow (`docs/testing.md`, "Slow cases"): a difference along the orbitals;
/// `z_c_at_every_pair_agrees_with_the_rotating_pairs_layout` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn transition_moves_with_its_orbitals_as_fock_rotated_and_is_z_c_at_the_point() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let (case, point) = cases(CASE);
    let plan = run(&case, &point);
    let probe = plan.output(ProbeS);
    let m = probe.kappa_host.len().isqrt();
    // The stencil's derivative of F^[x]_T, then `fock_rotated`'s difference
    // plus `F^[x] K − K F^[x]` at C.
    let fock = |k: usize| &probe.stencil[k][2];
    let mut derivative = vec![0.0; fock(0).len()];
    for (k, &(_, _, weight)) in STENCIL.iter().enumerate() {
        for (to, f) in derivative.iter_mut().zip(fock(k)) {
            *to += weight / STEP * f;
        }
    }
    let k = &probe.kappa_host;
    let mut want = probe.rotated.clone();
    for (block, f) in want
        .chunks_mut(m * m)
        .zip(fock(STENCIL.len()).chunks(m * m))
    {
        for qq in 0..m {
            for p in 0..m {
                block[p + m * qq] += (0..m)
                    .map(|r| f[p + m * r] * k[r + m * qq] - k[p + m * r] * f[r + m * qq])
                    .sum::<f64>();
            }
        }
    }
    let sum: f64 = STENCIL.iter().map(|&(_, _, w)| w.abs()).sum();
    let size = (0..probe.stencil.len())
        .map(|k| largest(fock(k)))
        .fold(0.0, f64::max);
    let bar = (sum / STEP + 1.0) * f64::EPSILON * METRIC_CONDITION * size;
    let gap = off(&derivative, &want);
    println!(
        "d/ds F^[x]_T: off fock_rotated by {gap:.2e} of max {:.3e} (bar {bar:.2e}, F^[x]_T max {size:.3e})",
        largest(&want)
    );
    assert!(
        largest(&want) > 0.0 && gap <= bar,
        "check (a): off by {gap:e}"
    );
    for (k, name) in ["γ_T", "Γ_T", "F^[x]_T"].into_iter().enumerate() {
        let (z_c, formed) = (&probe.path[0][k], &probe.path[1][k]);
        let gap = off(formed, z_c);
        let top = largest(z_c);
        println!("{name}: transition off z_c by {gap:.2e} of max {top:.3e}");
        assert!(
            top > 0.0 && gap <= AGREEMENT * top,
            "{name}: off z_c by {gap:e} of {top:e}"
        );
    }
}
