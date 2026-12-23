//! `fb_mcscf::zeta_terms` (tier 4): ζ's skeleton share ∂²T/∂R∂R and mixed
//! share ∂²T/∂R∂λ of T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ at fixed parameters, the
//! port of `cpp-final:src/hessian/df_qd_zeta.cpp`'s `lxy` and `lxlambda`
//! (its README, "The zeta
//! term"; `docs/nevpt2_hessian.md`, "The Z terms"), on `casscf_hessian.json`'s
//! stretched water at `h2o_631g_sa2` and `h2o_631g_sa3`, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, their orbitals (rows into
//! the tree's AO order, `pyscf_rows`) and roots loaded, at
//! `zeta_terms.json`'s seeded ζ.
//!
//! One step builds the manager's B; a second makes the active space, the
//! average's RDMs and Fock matrices, and runs `zeta_terms::Tenants::lxy`
//! then `zeta_terms::Tenants::lxl` at its polarized halves, a run of two
//! atoms at a time, as a caller would, once an evaluation; a
//! third folds the reference ζ's transition RDMs by
//! `gradient::Tenants::pair_rdms` at its pair matrix ½ 𝒵. Checked:
//!
//! - **∂²T/∂R∂R** against the committed mixed difference of T itself
//!   (`tools/emit/casscf_hessian_prototype.py --zeta`: T along the displaced
//!   Löwdin path C(R) = C (Cᵀ S(R) C)^−½ at fixed roots, H without E_core
//!   and V_nn), to 1e-7 hartree/bohr² absolute on every element
//!   (`docs/nevpt2_hessian.md`, "The bars": ζ's three shares); the
//!   generator refuses an entry whose error estimate is past a tenth of
//!   that.
//! - **∂²T/∂R∂λ**, each coordinate's covector contracted with each of the
//!   reference's columns Λ_j, and with Λ_j restricted to the packed pairs,
//!   the CI rows and the Θ slots, against its `lxl`, `lxl_orbital`,
//!   `lxl_ci` and `lxl_theta` at the same bar on every element.
//! - **The polarized RDMs**, ½ (RDM(+) − RDM(−)) at c ± C S, against
//!   `pair_rdms` at ½ 𝒵, within 1e-12 of the largest element.
//! - **On `h2o_631g_sa3`, four lines at 1e-12 absolute**: (a) ζ = 0 gives
//!   zeros; (b) the share at ζ₁ + ζ₂ less the shares at ζ₁ and ζ₂, ζ₁ the
//!   reference's and ζ₂ a second fixed one; (c) roots 0 and 2 swapped,
//!   their CI vectors and ζ re-indexed; (d) root 1's sign flipped with
//!   every ζ on a pair holding it. For ∂²T/∂R∂λ, each line for both
//!   shares, (c) and (d) after the layout's permutation and sign: the CI
//!   blocks re-indexed and every Θ slot negated where the relabelling
//!   reverses its pair; root 1's CI rows and the Θ slots on a pair holding
//!   it negated.
//!
//! Every input is the fixture's or fixed here, none from a backend's
//! eigensolver or generator, so the reference holds on either card.
//!
//! Measured on the RTX 3080 (CUDA): ∂²T/∂R∂R within 3.0e-11 of a largest
//! 1.8e-2 on SA2 and 1.8e-10 of 3.4e-2 on SA3, ∂²T/∂R∂λ's four blocks
//! within 6.5e-12 of 1.4e-2 on SA2 and 1.3e-11 of 2.4e-2 on SA3, the
//! polarized RDMs within 1.1e-15 of `pair_rdms`, the eight lines under
//! 3e-14; 3.3 s for both.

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
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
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
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::gradient;
use fb_mcscf::hessian_explicit::{self, Pieces};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zeta_terms::{self, Polarized};

use crate::common;
use common::pyscf_rows;

/// ∂²T/∂R∂R against its difference, hartree/bohr² absolute.
const BAR: f64 = 1e-7;
/// The four lines and the polarized RDMs, absolute and of the largest.
const EXACT: f64 = 1e-12;
/// ζ₂ of line (b), a value a pair of three roots.
const SECOND: [f64; 3] = [-0.31, 0.27, 0.18];
/// The ring of the manager's passes.
const RING: usize = 2;
/// The derivative's run, in atoms.
const ATOMS: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

/// One evaluation of the share: the roots and ζ.
struct Evaluation {
    roots: Vec<f64>,
    zeta: Vec<f64>,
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
    /// The average's weights.
    weights: Vec<f64>,
    /// The fixture's roots, side by side.
    ci: Vec<f64>,
    /// The reference ζ.
    zeta: Vec<f64>,
    evaluations: Vec<Evaluation>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Probe>,
    pairs: Slot<PairsOut>,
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

fn download(
    held: &mut Held<'_>,
    device: &DeviceBuf<f64>,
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

/// One evaluation's results: ∂²T/∂R∂R, ∂²T/∂R∂λ, γ^ζ and Γ^ζ.
struct Share {
    lxy: Vec<f64>,
    /// A column a coordinate in the operator's layout at every pair's
    /// rotation.
    lxl: Vec<f64>,
    gamma: Vec<f64>,
    gamma2: Vec<f64>,
}

struct Probe {
    shares: Vec<Share>,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at the average.
    matrices: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    layouts: Option<(
        derivative::Spans,
        exy::Spans,
        hessian_explicit::Spans,
        zeta_terms::Spans,
    )>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

#[derive(Clone, Copy)]
struct ProbeS;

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
        let (m, nc, a) = s.orbitals;
        let calls = [
            derivative::least(&s.dims, &s.aux, (m, nc, a)),
            EriManager::active_space_least(&s.dims, (m, a), RING),
            exy::least(&s.dims, m),
            hessian_explicit::least(&s.dims, &s.aux, (nc, a), 1),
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
        exy::fits(&s.dims, m, None)?;
        hessian_explicit::fits(&s.dims, &s.aux, (nc, a), 1, None)?;
        let count = Pairs::new(m, nc, a)?.count();
        let (dim, nr) = (ci_dim(s), s.weights.len());
        let atoms = s.molecule.natoms() as usize;
        let explicit = hessian_explicit::Spans::new(&s.dims, atoms, (m, nc, a), 1);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (m, nc, a),
            (nr, ATOMS),
        );
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a), 1);
        let share = zeta_terms::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (m, nc, a),
            (dim, nr),
            (ATOMS, atoms),
        )?;
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            shares: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            slab: vec![f64::NAN; s.dims.n_aux * a * m],
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            roots: budget.device(0, dim * nr),
            layouts: Some((walk, connection, explicit, share)),
            tables: Some(tables),
            staging: Some(
                budget.pinned(0, [n * m, n * n, dim * nr].into_iter().max().unwrap_or(0)),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the point, then the share once an evaluation"
    )]
    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let tables = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let (dim, nr) = (ci_dim(s), s.weights.len());
        let n_atom = s.molecule.natoms() as usize;
        let n3 = 3 * n_atom;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let (sx, hx) = one_electron(s);
        let charges = point_charges(&s.molecule);
        let mut sets = tables.sets;
        let mut response = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let (walk, connection, explicit, share) = out.layouts.take().expect("the layout is home");
        let mut walk = walk.carve(lease);
        let mut connection = connection.carve(lease);
        let mut explicit = explicit.carve(lease);
        let mut share = share.carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.ci, &mut out.roots, staging)?;
        // The point: the active space, the average's RDMs and Fock.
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
        rdm::rdm12(
            held.gpu(0),
            (&sets.0, &sets.1),
            CiLayout::Full,
            &s.weights,
            &part(&out.roots, 0, dim * nr),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut out.rdm_scratch,
        )?;
        let count = Pairs::new(m, nc, a)?.count();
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
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            (&mut out.fock_scratch, staging),
            &mut matrices,
        )?;
        staging = back;
        let (nn, n2) = (n3 * n3, n * n);
        for evaluation in &s.evaluations {
            staging = upload(held, &evaluation.roots, &mut out.roots, staging)?;
            let point = Point {
                c: part(&out.c, 0, n * m),
                h: part(&out.h, 0, n * n),
                fock: &matrices,
                integrals: (
                    part(&into.ppaa, 0, m * m * a * a),
                    part(&into.papa, 0, m * m * a * a),
                ),
                rdms: (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                roots: part(&out.roots, 0, dim * nr),
                weights: &s.weights,
            };
            let mut gamma = vec![f64::NAN; a * a];
            let mut gamma2 = vec![f64::NAN; a.pow(4)];
            let mut fock_x = vec![f64::NAN; n3 * m * m];
            let mut orbital = vec![f64::NAN; n3 * count];
            let mut ci = vec![f64::NAN; n3 * dim * nr];
            let mut hamiltonian = vec![f64::NAN; n3 * nr * nr];
            let mut polarized = Polarized {
                gamma: &mut gamma,
                gamma2: &mut gamma2,
                stacks: Stacks {
                    fock: &mut fock_x,
                    rhs_orbital: &mut orbital,
                    rhs_ci: &mut ci,
                    rhs_theta: &mut [],
                    hamiltonian: &mut hamiltonian,
                },
            };
            let mut terms = vec![f64::NAN; 3 * nn + 2 * n2];
            let (second, rest) = terms.split_at_mut(nn);
            let (fock_term, rest) = rest.split_at_mut(nn);
            let (twice, rest) = rest.split_at_mut(nn);
            let (density, weight) = rest.split_at_mut(n2);
            let mut blocks = vec![f64::NAN; 4 * nn + q * q];
            let (three_center, rest) = blocks.split_at_mut(nn);
            let (cross_coulomb, rest) = rest.split_at_mut(nn);
            let (cross_exchange, rest) = rest.split_at_mut(nn);
            let (cross_active, w) = rest.split_at_mut(nn);
            let mut lxy = vec![f64::NAN; nn];
            share.lxy(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                (&mut walk, &mut response, (&sets.0, &sets.1)),
                (&mut connection, &mut explicit),
                (&sx, &hx, &charges),
                (part(&eri.metric, 0, q * q), m1),
                &point,
                (e_core, &into),
                &evaluation.zeta,
                (
                    &mut polarized,
                    (
                        Connection {
                            second,
                            fock: fock_term,
                            twice,
                            density,
                            weight,
                        },
                        Pieces {
                            three_center,
                            cross_coulomb,
                            cross_exchange,
                            cross_active,
                            w,
                        },
                    ),
                ),
                &mut lxy,
            )?;
            let mut lxl = vec![f64::NAN; n3 * (count + dim * nr + nr * (nr - 1) / 2)];
            share.lxl(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                (&mut walk, &mut response, (&sets.0, &sets.1)),
                (&sx, &hx),
                m1,
                &point,
                &evaluation.zeta,
                &polarized,
                &mut lxl,
            )?;
            out.shares.push(Share {
                lxy,
                lxl,
                gamma,
                gamma2,
            });
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// `pair_rdms`' tenants and the two string sets' spans.
type PairsLayout = (gradient::Spans, (Span<u64>, Span<u64>));

/// The reference ζ's folded transition RDMs by `pair_rdms`.
struct PairsOut {
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    folded: [Vec<f64>; 2],
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    layout: Option<PairsLayout>,
}

#[derive(Clone, Copy)]
struct PairsS;

impl Step<Run> for PairsS {
    const NAME: &'static str = "pairs";
    type Output = PairsOut;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PairsOut> {
        &bus.pairs
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PairsOut> {
        let (m, nc, a) = s.orbitals;
        let (dim, nr) = (ci_dim(s), s.weights.len());
        let grad = gradient::Spans::lagrangian(
            &s.dims,
            s.molecule.natoms() as usize,
            (m, nc, a),
            (nr, dim),
            1,
        );
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let (d, p) = grad.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        budget.locks(std::iter::once(LockId::Gpu(0)));
        Ok(PairsOut {
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            roots: budget.device(0, dim * nr),
            folded: [Vec::new(), Vec::new()],
            staging: Some(budget.pinned(0, (dim * nr).max(a.pow(4)))),
            strings_staging: Some(budget.pinned(0, strings)),
            layout: Some((grad, sets)),
        })
    }

    fn compute(
        out: &mut PairsOut,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let a = s.orbitals.2;
        let (dim, nr) = (ci_dim(s), s.weights.len());
        let (grad, sets) = out.layout.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, sets.0), &s.alpha),
            DeviceStringSet::new(lease.device(0, sets.1), &s.beta),
        );
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.ci, &mut out.roots, staging)?;
        let mut lagrange = grad.carve(lease)?;
        lagrange.pair_rdms(
            held,
            ((&sets.0, &sets.1), part(&out.roots, 0, dim * nr)),
            &pair_matrix(&s.zeta, nr),
            (&mut out.gamma, &mut out.gamma2),
        )?;
        let (g1, g2);
        (g1, staging) = download(held, &out.gamma, a * a, staging)?;
        (g2, staging) = download(held, &out.gamma2, a.pow(4), staging)?;
        out.folded = [g1, g2];
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// ζ's pair matrix ½ 𝒵, `n × n` column-major: ζ_sr / 2 at (r, s) and (s, r).
fn pair_matrix(zeta: &[f64], n: usize) -> Vec<f64> {
    let mut p = vec![0.0; n * n];
    let pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    for ((r, s), z) in pairs.zip(zeta) {
        p[r + n * s] = 0.5 * z;
        p[s + n * r] = 0.5 * z;
    }
    p
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The reference's `[row][column]` values row-major.
fn matrix(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("rows").iter())
        .flat_map(floats)
        .collect()
}

fn reference() -> serde_json::Value {
    serde_json::from_str(
        &std::fs::read_to_string(data().join("zeta_terms.json")).expect("the reference"),
    )
    .expect("the reference")
}

/// The plan on gpu0 for the case `name` at the evaluations `of` makes of
/// its roots and the reference ζ, budgeted and run.
fn run(
    name: &str,
    zeta: &[f64],
    of: impl Fn(&[f64], &[f64], usize) -> Vec<Evaluation>,
) -> Plan<Run> {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let weights = floats(&case["weights"]);
    let atoms = (case["atoms"].as_array().expect("atoms").iter())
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
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = floats(&case["nelecas"]);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let arrays = &case["arrays"];
    let file = |key: &str| read(arrays[key].as_str().expect("an array"));
    let pyscf = file("c");
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let ci = file("ci");
    let dim = size("na") * size("nb");
    assert_eq!(ci.len(), dim * weights.len(), "a root a weight");
    assert_eq!(
        zeta.len(),
        weights.len() * (weights.len() - 1) / 2,
        "ζ is a value a pair"
    );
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
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&molecule);
    let alpha = StringSet::new(a, electrons[0] as usize).unwrap();
    let beta = StringSet::new(a, electrons[1] as usize).unwrap();
    let evaluations = of(&ci, zeta, dim);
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
            weights,
            ci,
            zeta: zeta.to_vec(),
            evaluations,
        },
        eri: Slot::new(),
        probe: Slot::new(),
        pairs: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(ProbeS).add(PairsS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

fn off(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "the shapes agree");
    got.iter()
        .zip(want)
        .fold(0.0_f64, |w, (g, f)| w.max((g - f).abs()))
}

/// ∂²T/∂R∂λ's covectors `lxl` (a column of `size` a coordinate) against
/// `case`'s `lxl` and its three restrictions at [`BAR`], Λ_j masked to
/// the packed pairs (`count` of them), the CI rows (`ci`) and the Θ slots.
fn check_lxl(name: &str, lxl: &[f64], case: &serde_json::Value, (count, ci): (usize, usize)) {
    let columns: Vec<Vec<f64>> = (case["columns"].as_array().expect("columns").iter())
        .map(floats)
        .collect();
    let size = columns[0].len();
    let n3 = lxl.len() / size;
    assert_eq!(n3 * size, lxl.len(), "a column a coordinate");
    let blocks = [
        ("lxl", 0..size),
        ("lxl_orbital", 0..count),
        ("lxl_ci", count..count + ci),
        ("lxl_theta", count + ci..size),
    ];
    for (key, rows) in blocks {
        let want = matrix(&case[key]["value"]);
        let k = columns.len();
        let mut got = vec![0.0; n3 * k];
        for x in 0..n3 {
            let covector = &lxl[x * size..][..size];
            for (j, column) in columns.iter().enumerate() {
                got[x * k + j] = rows.clone().map(|i| covector[i] * column[i]).sum();
            }
        }
        let (gap, top) = (off(&got, &want), largest(&want));
        println!(
            "{name} ∂²T/∂R∂λ {key}: off the difference by {gap:.2e} of max {top:.3e} (bar {BAR:.0e})"
        );
        assert!(
            top > 0.0 && gap <= BAR,
            "{name} ∂²T/∂R∂λ {key}: off by {gap:e}"
        );
    }
}

/// ∂²T/∂R∂R and ∂²T/∂R∂λ against the reference at [`BAR`], and the
/// polarized RDMs against `pair_rdms` within [`EXACT`] of their largest
/// element.
fn check_reference(name: &str, plan: &Plan<Run>, case: &serde_json::Value) {
    let probe = plan.output(ProbeS);
    let share = &probe.shares[0];
    let want = matrix(&case["lxy"]["value"]);
    let (gap, top) = (off(&share.lxy, &want), largest(&want));
    println!("{name} ∂²T/∂R∂R: off the difference by {gap:.2e} of max {top:.3e} (bar {BAR:.0e})");
    assert!(top > 0.0 && gap <= BAR, "{name} ∂²T/∂R∂R: off by {gap:e}");
    let s = plan.bus().shared();
    let (m, nc, a) = s.orbitals;
    let count = Pairs::new(m, nc, a).expect("the pairs").count();
    check_lxl(name, &share.lxl, case, (count, ci_dim(s) * s.weights.len()));
    let folded = &plan.output(PairsS).folded;
    for (what, got, want) in [
        ("γ^ζ", &share.gamma, &folded[0]),
        ("Γ^ζ", &share.gamma2, &folded[1]),
    ] {
        let (gap, top) = (off(got, want), largest(want));
        println!("{name} {what}: off pair_rdms by {gap:.2e} of max {top:.3e}");
        assert!(
            top > 0.0 && gap <= EXACT * top,
            "{name} {what}: off by {gap:e}"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn zeta_lxy_on_sa2_is_ts_mixed_difference() {
    let doc = reference();
    let case = &doc["cases"]["h2o_631g_sa2"];
    let zeta = floats(&case["zeta"]);
    let plan = run("h2o_631g_sa2", &zeta, |ci, zeta, _| {
        vec![Evaluation {
            roots: ci.to_vec(),
            zeta: zeta.to_vec(),
        }]
    });
    check_reference("h2o_631g_sa2", &plan, case);
}

/// Slow: `zeta_lxy_on_sa2_is_ts_mixed_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn zeta_lxy_on_sa3_is_ts_mixed_difference_and_holds_its_four_lines() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let doc = reference();
    let case = &doc["cases"]["h2o_631g_sa3"];
    let zeta = floats(&case["zeta"]);
    let plan = run("h2o_631g_sa3", &zeta, |ci, z, dim| {
        let root = |r: usize| &ci[r * dim..(r + 1) * dim];
        let negated = |r: usize| root(r).iter().map(|x| -x).collect::<Vec<_>>();
        // Pairs (0, 1), (0, 2), (1, 2).
        vec![
            Evaluation {
                roots: ci.to_vec(),
                zeta: z.to_vec(),
            },
            Evaluation {
                roots: ci.to_vec(),
                zeta: vec![0.0; 3],
            },
            Evaluation {
                roots: ci.to_vec(),
                zeta: SECOND.to_vec(),
            },
            Evaluation {
                roots: ci.to_vec(),
                zeta: z.iter().zip(&SECOND).map(|(x, y)| x + y).collect(),
            },
            // Roots 0 and 2 swapped: (0, 1) ↔ (1, 2), (0, 2) kept.
            Evaluation {
                roots: [root(2), root(1), root(0)].concat(),
                zeta: vec![z[2], z[1], z[0]],
            },
            // Root 1's sign flipped with ζ on (0, 1) and (1, 2).
            Evaluation {
                roots: [root(0).to_vec(), negated(1), root(2).to_vec()].concat(),
                zeta: vec![-z[0], z[1], -z[2]],
            },
        ]
    });
    check_reference("h2o_631g_sa3", &plan, case);
    let shares = &plan.output(ProbeS).shares;
    let lxy = |k: usize| &shares[k].lxy;
    let line = |what: &str, gap: f64| {
        println!("h2o_631g_sa3 ({what}): {gap:.2e} (bar {EXACT:.0e})");
        assert!(gap <= EXACT, "h2o_631g_sa3 ({what}): {gap:e}");
    };
    line("a, ζ = 0", largest(lxy(1)));
    let sum: Vec<f64> = (lxy(0).iter().zip(lxy(2))).map(|(x, y)| x + y).collect();
    line("b, linear in ζ", off(lxy(3), &sum));
    line("c, roots 0 and 2 swapped", off(lxy(4), lxy(0)));
    line("d, root 1's sign", off(lxy(5), lxy(0)));
    // ∂²T/∂R∂λ's four lines, (c) and (d) after the layout's permutation
    // and sign.
    let s = plan.bus().shared();
    let (m, nc, a) = s.orbitals;
    let count = Pairs::new(m, nc, a).expect("the pairs").count();
    let dim = ci_dim(s);
    let size = count + 3 * dim + 3;
    let lxl = |k: usize| &shares[k].lxl;
    let line = |what: &str, gap: f64| {
        println!("h2o_631g_sa3 ∂²T/∂R∂λ ({what}): {gap:.2e} (bar {EXACT:.0e})");
        assert!(gap <= EXACT, "h2o_631g_sa3 ∂²T/∂R∂λ ({what}): {gap:e}");
    };
    line("a, ζ = 0", largest(lxl(1)));
    let sum: Vec<f64> = (lxl(0).iter().zip(lxl(2))).map(|(x, y)| x + y).collect();
    line("b, linear in ζ", off(lxl(3), &sum));
    // Each column of `of` in the reference labelling: its CI block of root
    // r from `roots[r]`'s, negated by `ci_sign[r]`, its Θ slot p from
    // `slots[p]`'s, signed.
    let relabel = |of: &[f64], roots: [usize; 3], ci_sign: [f64; 3], slots: [(usize, f64); 3]| {
        let mut to = of.to_vec();
        for (column, from) in to.chunks_exact_mut(size).zip(of.chunks_exact(size)) {
            for r in 0..3 {
                for i in 0..dim {
                    column[count + roots[r] * dim + i] = ci_sign[r] * from[count + r * dim + i];
                }
            }
            for (p, &(q, sign)) in slots.iter().enumerate() {
                column[count + 3 * dim + q] = sign * from[count + 3 * dim + p];
            }
        }
        to
    };
    // Swapped: new root r is old 2 − r; new (0, 1) is old (1, 2) reversed,
    // (0, 2) old (0, 2) reversed, (1, 2) old (0, 1) reversed.
    let swapped = relabel(
        lxl(4),
        [2, 1, 0],
        [1.0; 3],
        [(2, -1.0), (1, -1.0), (0, -1.0)],
    );
    line("c, roots 0 and 2 swapped", off(&swapped, lxl(0)));
    let flipped = relabel(
        lxl(5),
        [0, 1, 2],
        [1.0, -1.0, 1.0],
        [(0, -1.0), (1, 1.0), (2, -1.0)],
    );
    line("d, root 1's sign", off(&flipped, lxl(0)));
}
