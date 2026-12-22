//! `EriManager::hessian`, the Hessian's explicit pass and its cross terms
//! (tier 4), on a skew water and a skew formaldehyde (no symmetry to hide a
//! sign) in cc-pVDZ / cc-pVDZ-JKFIT, unscreened (`schwarz_threshold = 0`).
//! The pass's own cases are at a fixed `C`, a fixed `n_ao × 5` of mixed
//! sign, and the fitted pairs the gradient pass leaves at it on the
//! undisplaced water; the explicit part's cases are at PySCF's converged
//! DF-RHF occupied orbitals (`data/df_hessian_reference.py`) and the pairs
//! and W the gradient pass leaves at them. Each run is a plan of two steps
//! on one GPU, or on every GPU of a list, as the steps run them: one that
//! builds the manager's B from the host's metric, and a probe that calls
//! the gradient pass (for the pairs and W) or the explicit pass. A lease's
//! records are carved once a run, so each plan's probe makes one manager's
//! call.
//!
//! - **Against the gradient's difference.** The pass's term,
//!   `Σ Γ d²(mn|P)/dR_x dR_y`, against a central difference (h = 1e-4
//!   bohr) of the gradient's three-center term `Σ Γ d(mn|P)/dR` at the
//!   same fixed Γ inputs (C and the pairs), which the pass leaves beside
//!   its own (`HessianInto::gradient`), the manager built again at each
//!   displaced geometry, along two seeded random unit directions v of all
//!   the atoms at once, `H v` against the difference of the gradient along
//!   v: within 1e-7 hartree/bohr². The second-order difference's
//!   truncation is `h² g‴(v, v) / 6`, about 2e-9 at an O(10) third
//!   derivative of the gradient along a unit direction (the gradient's own
//!   case measured its energy's at this C and found the second-order
//!   difference within 1.6e-9); its rounding, about `ε |g| / h`, is 1e-11,
//!   and the analytic side's far below. So the bar holds the second-order
//!   difference with room: no truncation to remove. Measured per
//!   coordinate (RTX 3080): 4.1e-9. The difference is not taken here:
//!   `writes_the_difference_references` takes it once and commits it,
//!   with the gradient's term at the undisplaced geometry beside it, to
//!   `tests/data/df_hessian_device_fd.json` (`docs/testing.md`,
//!   "Finite-difference references are generated, not recomputed"). The
//!   check holds that term to the copy first, the guard, within 1e-11 of
//!   its largest element: the same arithmetic but for the order of the
//!   kernel's atomic adds, `√N ε`, as below.
//! - **Narrowest and split against widest and fused.** The same pass at
//!   the narrowest aux batches a limit gives, the least `[eri]
//!   mem_per_gpu` (a J/K width of a few rows, which caps the pass's), and
//!   split into its Coulomb and exchange terms (summed on the host), at
//!   the narrowest and at the default limit, each against the fused pass
//!   at the default limit, within 1e-11 of its largest element: the same
//!   arithmetic but for the order of the kernel's atomic adds into the
//!   accumulator, about `√N ε` over N of them, and of the aux sum across
//!   batches.
//! - **Two GPUs of one card against one.** The pass over two logical GPUs
//!   of one card, each GPU over its run of the batches, D and C crossing
//!   through the host and the terms summed on the host, against the same
//!   plan on one GPU, fused and split at the narrowest batches, within
//!   1e-11 of the largest element, for the same reason.
//! - **The explicit part against PySCF.** Coulomb's and exchange's
//!   explicit two-electron terms, each the pass's three-center term at its
//!   own Γ, its cross term, and the host's `Σ W d²(P|Q)` at its own W
//!   (`fb_integrals_host`'s `metric_hessian`), against PySCF's
//!   `df.hessian.rhf._partial_hess_ejk`'s `ej` and `−ek` within 1e-9
//!   hartree/bohr², and the cross terms alone against the reference's own
//!   (`g^xᵀ M⁻¹ g^y` and `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij` over libcint's
//!   derivatives) at the same bar: the two codes' fits differ by the
//!   rounding of their solves, which the JKFIT metric's conditioning
//!   (about 1e5 to 1e6 here) carries from ε to about 1e-10 of elements of
//!   a few units to tens. Each term's asymmetry is within 1e-12 of its
//!   largest element: every piece is symmetric but for rounding.
//! - **One occupied column a batch against one walk.** The cross terms
//!   with the ERI buffer sized for one column (`EriManager::hessian_least`
//!   at one, the limit no wider), so each column j is a batch of its own
//!   and walks the aux atoms again, against every column in one walk,
//!   within 1e-10 of each term's largest element: the same arithmetic but
//!   for the order of the sums (the trsm's and the Gram product's columns,
//!   exchange's Gram matrix and t summed over the batches).
//! - **U held against formed every walk.** The cross terms with the ERI
//!   buffer at `EriManager::hessian_held_least` at every column, one walk
//!   holding the swapped half's U, against one column a batch forming it
//!   every walk, within 1e-10 of each term's largest element, as above.
//! - **Every GPU against one.** The explicit pass and the cross terms at
//!   PySCF's C on the water over two and three logical GPUs of one card
//!   (tier 4) and two devices (tier 5), split at the widest batches (at
//!   least one a GPU) and fused at one column a batch, against the same
//!   plan on one GPU, within 1e-10 of each term's largest element. The
//!   explicit pass is the two-GPU case above; each GPU builds its batches
//!   against its own L, C and `M¹` (copies, bitwise gpu0's), and their
//!   Gram matrix and t are summed onto gpu0, so a term differs from one
//!   GPU's only by the kernel's atomic adds into X and the order of the
//!   sums: `√N ε` relative, far under the bar the page's "The bars" sets
//!   for the order of the sums.
//! - **A store and its partner.** The cross terms over a store and a
//!   partner of their own at every orbital (k = `n_mo`), whose right
//!   factors are C times two `n_occ × n_mo` matrices V and W with `V Wᵀ =
//!   1`, so the two-sided products reduce to the DF-RHF ones the
//!   reference holds; and one column a batch and two logical GPUs against
//!   one walk on one, within 1e-10 of each term's largest element.
//! - **No Coulomb pair**. The explicit pass, split, with the
//!   gradient's term beside it, with an empty list of pairs against the
//!   same pass with one all-zero pair, within 1e-11 of the largest
//!   element: the two differ only by adding zeros and by the order of the
//!   kernels' atomic adds, `√N ε`, as above.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

// The references alone, not `common`: its allocation record would watch
// the probes' bodies, which stage on the heap as a test's may.
use crate::common::fd;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::device::{part, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{
    CrossSide, EriDims, EriManager, GradientInto, HessianInto, Localized, ResidentScratch, Store,
};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2506_0001, 0x2506_0002];
/// This file's reference, `tests/data/df_hessian_device_fd.json`.
const TEST: &str = "df_hessian_device";
/// What the reference was taken at: no random Γ, the C is [`c_of`]'s and
/// the pairs the gradient pass leaves at it.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: 0,
    directions: DIRECTIONS,
};
/// The reference's one case.
const KEY: &str = "h2o/cc-pvdz/cc-pvdz-jkfit";
/// The bar against the difference, hartree/bohr².
const BAR: f64 = 1e-7;
/// The bar of the narrowest, split and two-GPU passes against the widest
/// fused one on one GPU, relative to its largest element.
const SAME_BAR: f64 = 1e-11;
/// The occupied columns of the fixed C.
const N_OCC: usize = 5;
/// The bar of the explicit part's terms against PySCF, hartree/bohr².
const PYSCF_BAR: f64 = 1e-9;
/// The bar of each term's asymmetry, relative to its largest element.
const ASYMMETRY_BAR: f64 = 1e-12;
/// The bar of one occupied column a batch against one walk, relative.
const BATCH_BAR: f64 = 1e-10;
/// The bar of several GPUs against one, explicit and cross terms,
/// relative to each term's largest element.
const GPUS_BAR: f64 = 1e-10;

/// What a plan's probe calls.
#[derive(Clone, Copy, PartialEq)]
enum Job {
    /// The gradient pass, split, which leaves the fitted pairs and W.
    Gradient,
    /// The explicit pass at the shared pairs, fused or split, and the
    /// gradient's term at the same Γ beside it; with `cross`, the cross
    /// terms too, the ERI buffer sized for that many occupied columns a
    /// batch.
    Hessian { split: bool, cross: Option<usize> },
    /// The explicit pass, fused, and the cross terms over a store and a
    /// partner of every orbital ([`partner_factors`]), the ERI buffer
    /// sized for that many columns a batch; `pairs` the pairs of sides
    /// the pass takes ([`Crossed`]); `held`, sized to hold both sides' U
    /// over the walks too (`EriManager::hessian_held_least` at twice the
    /// left columns, which bounds two sides' U and blocks).
    Partner {
        columns: usize,
        pairs: Crossed,
        held: bool,
    },
    /// The cross terms as `Hessian { split: false, cross: Some(n_occ) }`,
    /// the ERI buffer sized to hold U over the walks
    /// (`EriManager::hessian_held_least`).
    Held,
    /// The explicit pass at the shared pairs, split, and the gradient's
    /// term beside it, with no Coulomb pair, or with `zero` one all-zero
    /// pair.
    NoPair { zero: bool },
}

/// The cross terms' pairs of sides a [`Job::Partner`] pass takes, of the
/// sides `S V` against `C V` (v) and `S W` against `C W` (w): the first
/// pair `[v, w]`, the second `[w, w]` (each over its own Coulomb pair,
/// v's `(d, D)` and w's `(2 d, 2 D)`), or both in one pass.
#[derive(Clone, Copy, PartialEq)]
enum Crossed {
    First,
    Second,
    Both,
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `[eri] mem_per_gpu`, unset the default.
    mem_per_gpu: Option<u64>,
    /// C, `n_ao × n_occ`, and `n_occ`.
    c: Vec<f64>,
    n_occ: usize,
    job: Job,
    /// The fitted pairs the explicit pass reads: empty for the gradient.
    pairs: Vec<f64>,
    /// The cross terms over localized pairs ([`Localized`]): U, `n_occ²`,
    /// and τ; the factors `C U`.
    localized: Option<(Vec<f64>, f64)>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
    /// The store probes' ([`StoreProbe`]), by `WHICH`.
    store: [Slot<StoreOutput>; 5],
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

/// The manager and the metric it is built from, on every GPU.
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's.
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
        let least = match s.job {
            Job::Hessian {
                cross: Some(columns),
                ..
            } => EriManager::hessian_least(&s.dims, &s.aux, s.n_occ, columns),
            // A store with a partner takes twice a column's blocks.
            Job::Partner {
                columns,
                pairs,
                held,
            } => {
                let one = if held {
                    EriManager::hessian_held_least(&s.dims, &s.aux, 2 * s.n_occ, columns)
                } else {
                    EriManager::hessian_least(&s.dims, &s.aux, s.n_occ, 2 * columns)
                };
                if pairs == Crossed::Both {
                    let two =
                        EriManager::hessian_two_pairs_least(&s.dims, &s.aux, s.n_occ, columns);
                    (one.0.max(two.0), one.1.max(two.1))
                } else {
                    one
                }
            }
            Job::Held => EriManager::hessian_held_least(&s.dims, &s.aux, s.n_occ, s.n_occ),
            _ => (0, 0),
        };
        // And the probes' declared demands: pass two's alone.
        let demand = budget.demand();
        let least = (least.0.max(demand.device), least.1.max(demand.pinned));
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, false, false),
            least,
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

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    h_m1: Option<PinnedBuf<f64>>,
    /// The gradient pass's pairs, and its three-center terms and W,
    /// Coulomb's then exchange's.
    pairs: Vec<f64>,
    three_center: [Vec<f64>; 2],
    w: [Vec<f64>; 2],
    /// The explicit pass's terms: fused, the first; split, Coulomb's then
    /// exchange's; the gradient's term at the same Γ; and the cross terms,
    /// Coulomb's then exchange's.
    hessian: [Vec<f64>; 2],
    gradient: Vec<f64>,
    cross: [Vec<f64>; 2],
    jk_width: usize,
    /// For [`Job::Partner`]: the store's and the partner's right factors,
    /// `n_ao × n_ao` each, the partner's density, `n_ao²`, and the
    /// factors' staging.
    partner: Option<[DeviceBuf<f64>; 3]>,
    h_partner: Option<PinnedBuf<f64>>,
    /// Localized: the cross terms' factors `C U`, and the pairs they kept.
    c_loc: Option<DeviceBuf<f64>>,
    kept: usize,
}

#[derive(Clone, Copy)]
struct Probe;

/// C, a fixed `n × n_occ` of mixed sign.
fn c_of(n: usize, n_occ: usize) -> Vec<f64> {
    (0..n * n_occ)
        .map(|i| ((i * 7919 % 1013) as f64 / 1013.0 - 0.5) * 0.4)
        .collect()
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
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        let (device, pinned) = match s.job {
            Job::Gradient => EriManager::gradient_scratch(&s.dims, n_atom),
            Job::Hessian { .. } | Job::Partner { .. } | Job::Held => {
                EriManager::hessian_scratch(&s.dims, n_atom, 1, (0, 0))
            }
            Job::NoPair { zero } => {
                EriManager::hessian_scratch(&s.dims, n_atom, usize::from(zero), (0, 0))
            }
        };
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let (n3, o) = (3 * n_atom, s.n_occ);
        Ok(ProbeOutput {
            c: budget.device(0, n * o),
            d: budget.device(0, n * n),
            m1: budget.device(0, 3 * q * q),
            h_c: Some(budget.pinned(0, n * o)),
            h_m1: Some(budget.pinned(0, 3 * q * q)),
            pairs: vec![0.0; q * o * o],
            three_center: [vec![0.0; n3], vec![0.0; n3]],
            w: [vec![0.0; q * q], vec![0.0; q * q]],
            hessian: [vec![0.0; n3 * n3], vec![0.0; n3 * n3]],
            gradient: vec![0.0; n3],
            cross: [vec![0.0; n3 * n3], vec![0.0; n3 * n3]],
            jk_width: 0,
            partner: matches!(s.job, Job::Partner { .. })
                .then(|| std::array::from_fn(|_| budget.device(0, n * n))),
            h_partner: matches!(s.job, Job::Partner { .. }).then(|| budget.pinned(0, n * n)),
            c_loc: s.localized.as_ref().map(|_| budget.device(0, n * o)),
            kept: 0,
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
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, s.n_occ);
        let ni = n as i32;
        let mut h_c = out.h_c.take().expect("C's staging is home");
        h_c.copy_from_slice(&s.c);
        let gpu = held.gpu(0);
        let mut h_c = gpu.stream().upload(&mut out.c, h_c)?.sync()?;
        if let (Some((u, _)), Some(c_loc)) = (&s.localized, out.c_loc.as_mut()) {
            for j in 0..o {
                for m in 0..n {
                    h_c[m + n * j] = (0..o).map(|i| s.c[m + n * i] * u[i + o * j]).sum();
                }
            }
            h_c = gpu.stream().upload(c_loc, h_c)?.sync()?;
        }
        out.h_c = Some(h_c);
        let eri = view.read(EriS);
        out.jk_width = eri.manager.jk_width();
        let c = part(&out.c, 0, n * o);
        // D = 2 C Cᵀ, the gradient's Coulomb density and the explicit
        // pass's pair's.
        let (op_n, op_t) = (
            wwr_blas_operation::WWR_BLAS_OP_N,
            wwr_blas_operation::WWR_BLAS_OP_T,
        );
        gpu.gemm(
            op_n, op_t, ni, ni, o as i32, 2.0, &out.c, ni, &out.c, ni, 0.0, &mut out.d, ni,
        )?;
        match s.job {
            Job::Gradient => eri.manager.gradient(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                scratch,
                part(&out.d, 0, n * n),
                &[(c, o, -1.0)],
                None,
                &mut out.pairs,
                {
                    let ([gj, gk], [wj, wk]) = (&mut out.three_center, &mut out.w);
                    GradientInto {
                        three_center: gj,
                        w: wj,
                        exchange: Some((gk, wk)),
                    }
                },
            ),
            Job::NoPair { zero } => {
                let [three_center, h_k] = &mut out.hessian;
                let nothing = vec![0.0; q];
                let pair = (&nothing[..], part(&out.d, 0, n * n));
                let pairs: &[_] = if zero { &[pair] } else { &[] };
                eri.manager.hessian(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    &mut ResidentScratch::new(scratch, (0, 0)),
                    pairs,
                    Store {
                        slab: &s.pairs,
                        left: c,
                        right: c,
                        scale: -1.0,
                    },
                    HessianInto {
                        three_center,
                        exchange: Some(h_k),
                        gradient: Some(&mut out.gradient),
                        cross: None,
                        localized: None,
                    },
                )
            }
            Job::Partner { pairs: crossed, .. } => {
                let mut h_m1 = out.h_m1.take().expect("M¹'s staging is home");
                metric_derivative_into(&s.aux, &mut h_m1);
                out.h_m1 = Some(gpu.stream().upload(&mut out.m1, h_m1)?.sync()?);
                let [cv, cw, d2] = out.partner.as_mut().expect("the partner's buffers");
                // The partner's density 2D = 4 C Cᵀ, and the two right
                // factors C V and C W.
                gpu.gemm(
                    op_n, op_t, ni, ni, o as i32, 4.0, &out.c, ni, &out.c, ni, 0.0, d2, ni,
                )?;
                let (v, w) = partner_factors(o, n);
                let mut home = out.h_partner.take().expect("the factors' staging is home");
                for (to, f) in [(&mut *cv, &v), (&mut *cw, &w)] {
                    home.copy_from_slice(&right_of(&s.c, f, n, o));
                    home = gpu.stream().upload(to, home)?.sync()?;
                }
                out.h_partner = Some(home);
                let d = fitted_coulomb(&s.pairs, q, o);
                let d2h: Vec<f64> = d.iter().map(|x| 2.0 * x).collect();
                let (sv, sw) = (
                    store_of(&s.pairs, &v, q, o, n),
                    store_of(&s.pairs, &w, q, o, n),
                );
                let pair = (&d[..], part(&out.d, 0, n * n));
                let [cj, ck] = &mut out.cross;
                let side_v = CrossSide {
                    slab: &sv[..],
                    left: c,
                    right: part(&*cv, 0, n * n),
                    coulomb: pair,
                };
                let side_w = CrossSide {
                    slab: &sw[..],
                    left: c,
                    right: part(&*cw, 0, n * n),
                    coulomb: (&d2h[..], part(&*d2, 0, n * n)),
                };
                let both = [[side_v, side_w], [side_w, side_w]];
                let pairs = match crossed {
                    Crossed::First => &both[..1],
                    Crossed::Second => &both[1..],
                    Crossed::Both => &both[..],
                };
                eri.manager.hessian(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    &mut ResidentScratch::new(scratch, (0, 0)),
                    &[pair],
                    Store {
                        slab: &s.pairs,
                        left: c,
                        right: c,
                        scale: -1.0,
                    },
                    HessianInto {
                        three_center: &mut out.hessian[0],
                        exchange: None,
                        gradient: None,
                        cross: Some((
                            part(&out.m1, 0, 3 * q * q),
                            pairs,
                            [&mut cj[..], &mut ck[..]],
                        )),
                        localized: None,
                    },
                )
            }
            Job::Hessian { .. } | Job::Held => {
                let (split, cross) = match s.job {
                    Job::Hessian { split, cross } => (split, cross),
                    _ => (false, Some(o)),
                };
                if cross.is_some() {
                    let mut h_m1 = out.h_m1.take().expect("M¹'s staging is home");
                    metric_derivative_into(&s.aux, &mut h_m1);
                    out.h_m1 = Some(gpu.stream().upload(&mut out.m1, h_m1)?.sync()?);
                }
                let [three_center, h_k] = &mut out.hessian;
                let [cj, ck] = &mut out.cross;
                // The DF-RHF store: the pairs against C on both sides, and
                // its one pair, d = 2 Σ_i c_ii against D.
                let d = fitted_coulomb(&s.pairs, q, o);
                let pair = (&d[..], part(&out.d, 0, n * n));
                let factor = out.c_loc.as_ref().map_or(c, |c_loc| part(c_loc, 0, n * o));
                let side = CrossSide {
                    slab: &s.pairs[..],
                    left: factor,
                    right: factor,
                    coulomb: pair,
                };
                let sides = [[side, side]];
                eri.manager.hessian(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    &mut ResidentScratch::new(scratch, (0, 0)),
                    &[pair],
                    Store {
                        slab: &s.pairs,
                        left: c,
                        right: c,
                        scale: -1.0,
                    },
                    HessianInto {
                        three_center,
                        exchange: split.then_some(h_k.as_mut_slice()),
                        gradient: Some(&mut out.gradient),
                        cross: cross.map(|_| {
                            (
                                part(&out.m1, 0, 3 * q * q),
                                &sides[..],
                                [&mut cj[..], &mut ck[..]],
                            )
                        }),
                        localized: s.localized.as_ref().map(|(u, tau)| Localized {
                            rotation: u,
                            threshold: *tau,
                            kept: &mut out.kept,
                        }),
                    },
                )
            }
        }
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

/// The DF-RHF pass's fitted Coulomb vector, `d = 2 Σ_i c_ii` over the
/// fitted pairs `pairs`, `n_aux = q` rows of `o²` pairs.
fn fitted_coulomb(pairs: &[f64], q: usize, o: usize) -> Vec<f64> {
    (0..q)
        .map(|row| 2.0 * (0..o).map(|i| pairs[q * (i + o * i) + row]).sum::<f64>())
        .collect()
}

/// The partner case's two `n_occ × n_mo` matrices V and W (`n_mo =
/// n_ao`), column-major: V's rows orthonormal and W = V + N, N seeded with
/// its rows orthogonal to V's, so `V Wᵀ = 1` while W is no multiple of V.
/// The store `S V` against `C V` and the partner `S W` against `C W`, both
/// over the left factor C, leave exchange's cross term `−2 Σ_ij r^x_ij
/// (V Wᵀ) r^y_ij`, the DF-RHF one.
fn partner_factors(o: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let at = |i: usize, p: usize| i + o * p;
    let dot = |a: &[f64], i: usize, b: &[f64], j: usize| {
        (0..n).map(|p| a[at(i, p)] * b[at(j, p)]).sum::<f64>()
    };
    let mut v = seeded(o, n, 3);
    for i in 0..o {
        for j in 0..i {
            let s = dot(&v, i, &v, j);
            for p in 0..n {
                v[at(i, p)] -= s * v[at(j, p)];
            }
        }
        let norm = dot(&v, i, &v, i).sqrt();
        for p in 0..n {
            v[at(i, p)] /= norm;
        }
    }
    let mut w = seeded(o, n, 11);
    for i in 0..o {
        for j in 0..o {
            let s = dot(&w, i, &v, j);
            for p in 0..n {
                w[at(i, p)] -= s * v[at(j, p)];
            }
        }
    }
    for (x, y) in w.iter_mut().zip(&v) {
        *x += y;
    }
    (v, w)
}

/// The right factor `C F`, `n × n_mo`, of C (`n × o`) and F (`o × n_mo`),
/// column-major.
fn right_of(c: &[f64], f: &[f64], n: usize, o: usize) -> Vec<f64> {
    let k = f.len() / o;
    (0..n * k)
        .map(|e| {
            let (m, p) = (e % n, e / n);
            (0..o).map(|j| c[m + n * j] * f[j + o * p]).sum()
        })
        .collect()
}

/// The store `S F`, `n_aux × o × n_mo` at `Q + q (i + o p)`, of the fitted
/// pairs S (`Q + q (i + o j)`) and F (`o × n_mo`).
fn store_of(pairs: &[f64], f: &[f64], q: usize, o: usize, k: usize) -> Vec<f64> {
    (0..q * o * k)
        .map(|e| {
            let (qi, p) = (e % (q * o), e / (q * o));
            (0..o).map(|j| pairs[qi + q * o * j] * f[j + o * p]).sum()
        })
        .collect()
}

/// A water with no symmetry, bohr: `fb-integrals-host`'s gradients' own.
fn water() -> Molecule {
    let at = |element, [x, y, z]: [f64; 3]| Atom {
        position: Double3 { x, y, z },
        element,
    };
    Molecule::new(
        Vec::from([
            at(Element::O, [0.0, 0.0, 0.0]),
            at(Element::H, [1.43, 0.21, -1.07]),
            at(Element::H, [-1.38, 0.35, -1.12]),
        ]),
        0,
        1,
    )
}

/// The atoms of `m` moved by `by` along `v`, `3 A + k`, bohr.
fn displaced(m: &Molecule, by: f64, v: &[f64]) -> Molecule {
    let mut atoms = m.atoms().to_vec();
    for (a, atom) in atoms.iter_mut().enumerate() {
        let p = &mut atom.position;
        p.x += by * v[3 * a];
        p.y += by * v[3 * a + 1];
        p.z += by * v[3 * a + 2];
    }
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// What a plan left: the probe's results, outside the plan.
struct Found {
    pairs: Vec<f64>,
    /// The gradient pass's W, Coulomb's then exchange's.
    w: [Vec<f64>; 2],
    /// The explicit pass's term, split summed on the host, and its two
    /// terms as the probe left them.
    hessian: Vec<f64>,
    terms: [Vec<f64>; 2],
    gradient: Vec<f64>,
    cross: [Vec<f64>; 2],
    jk_width: usize,
    /// Localized, the pairs the cross terms kept.
    kept: usize,
    /// The cross terms' store columns a batch.
    columns: usize,
}

/// The plan of `job` on `m` at `mem_per_gpu` and C (`c`, the fixed C of
/// [`c_of`] when `None`) with the explicit pass's `pairs`, on a GPU on
/// each device of `devices`.
fn run_on(
    devices: &[i32],
    m: &Molecule,
    c: Option<&[f64]>,
    mem_per_gpu: Option<u64>,
    job: Job,
    pairs: &[f64],
) -> Found {
    run_full(devices, m, c, mem_per_gpu, job, pairs, None)
}

/// [`run_on`] with the cross terms over localized pairs, `(U, τ)`.
fn run_full(
    devices: &[i32],
    m: &Molecule,
    c: Option<&[f64]>,
    mem_per_gpu: Option<u64>,
    job: Job,
    pairs: &[f64],
    localized: Option<(Vec<f64>, f64)>,
) -> Found {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let c = c.map_or_else(|| c_of(n, N_OCC), <[f64]>::to_vec);
    let n_occ = c.len() / n;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            mem_per_gpu,
            c,
            n_occ,
            job,
            pairs: pairs.to_vec(),
            localized,
        },
        eri: Slot::new(),
        probe: Slot::new(),
        store: std::array::from_fn(|_| Slot::new()),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let columns = plan.output(EriS).manager.hessian_columns();
    let probe = plan.output(Probe);
    Found {
        pairs: probe.pairs.clone(),
        w: probe.w.clone(),
        hessian: (probe.hessian[0].iter().zip(&probe.hessian[1]))
            .map(|(a, b)| a + b)
            .collect(),
        terms: probe.hessian.clone(),
        gradient: probe.gradient.clone(),
        cross: probe.cross.clone(),
        jk_width: probe.jk_width,
        kept: probe.kept,
        columns,
    }
}

/// The plan on GPU 0 at the fixed C.
fn run(m: &Molecule, mem_per_gpu: Option<u64>, job: Job, pairs: &[f64]) -> Found {
    run_on(&[0], m, None, mem_per_gpu, job, pairs)
}

/// The fitted pairs the gradient pass leaves at C on `m`.
fn pairs_of(m: &Molecule) -> Vec<f64> {
    run(m, None, Job::Gradient, &[]).pairs
}

/// The largest difference of `a` from `b`, and the largest `|b|`.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert!(a.iter().all(|v| v.is_finite()), "not finite: {a:?}");
    let off = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (off, b.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
}

/// The least `[eri] mem_per_gpu` of water's plan.
fn least(m: &Molecule) -> u64 {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    EriManager::least_mem_per_gpu(&EriDims::count(&basis, Some(&aux)), 1, 2)
}

/// The explicit pass alone, fused, at the pairs `pairs` on `m`.
const EXPLICIT: Job = Job::Hessian {
    split: false,
    cross: None,
};

/// The pass's term along each direction against the committed central
/// difference of the gradient's three-center term at the same C and
/// pairs, within 1e-7 hartree/bohr², after that term's guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_matches_the_gradients_difference_on_a_skew_water() {
    let reference = fd::read(TEST, &TAKEN, KEY);
    let m = water();
    let pairs = pairs_of(&m);
    let plain = run(&m, None, EXPLICIT, &pairs);
    let guard_bar = SAME_BAR * worst(&plain.gradient, &plain.gradient).1;
    let moved_by = fd::guard(TEST, &reference, &plain.gradient, guard_bar);
    let mut off = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, plain.gradient.len());
        off = off.max(worst(&fd::along(&plain.hessian, &v), want).0);
    }
    let largest = worst(&plain.hessian, &plain.hessian).1;
    println!(
        "directions {DIRECTIONS:#x?}: guard moved {moved_by:.2e} of {guard_bar:.2e}; max |H| = \
         {largest:.3e}, max |H v − difference| = {off:.2e}"
    );
    assert!(largest > 1e-1, "the term is not empty");
    assert!(
        off <= BAR,
        "H v misses the difference by {off:e}: {:?}",
        plain.hessian
    );
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): the gradient's three-center term at the
/// skew water, the guard's value, and its central difference along each
/// direction at the undisplaced geometry's pairs,
/// `(g(+h v) - g(-h v)) / 2h`, written to
/// `tests/data/df_hessian_device_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let m = water();
    let pairs = pairs_of(&m);
    let g = |by: f64, v: &[f64]| run(&displaced(&m, by, v), None, EXPLICIT, &pairs).gradient;
    let value = run(&m, None, EXPLICIT, &pairs).gradient;
    let difference = DIRECTIONS
        .iter()
        .map(|&seed| {
            let v = fd::direction(seed, value.len());
            let (up, down) = (g(H, &v), g(-H, &v));
            up.iter()
                .zip(&down)
                .map(|(u, d)| (u - d) / (2.0 * H))
                .collect()
        })
        .collect();
    let cases =
        std::collections::BTreeMap::from([(KEY.to_owned(), fd::Case { value, difference })]);
    fd::write(TEST, &TAKEN, &cases);
}

/// The pass at the narrowest batches the ERI buffer admits, and split into
/// its two terms there and at the widest, against the widest fused pass,
/// within 1e-11 of its largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): three more passes at the narrowest
/// batches; `the_pass_matches_the_gradients_difference_on_a_skew_water` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn narrowest_and_split_passes_agree_with_the_widest_fused_one() {
    if fast_tests() {
        return;
    }
    let m = water();
    let pairs = pairs_of(&m);
    let fused = run(
        &m,
        None,
        Job::Hessian {
            split: false,
            cross: None,
        },
        &pairs,
    );
    let least = least(&m);
    for (what, mem, split) in [
        ("narrowest", Some(least), false),
        ("split", None, true),
        ("narrowest split", Some(least), true),
    ] {
        let out = run(&m, mem, Job::Hessian { split, cross: None }, &pairs);
        println!(
            "{what}: mem_per_gpu {mem:?}, aux batches of at most {} rows (the J/K width)",
            out.jk_width
        );
        if mem.is_some() {
            assert!(out.jk_width <= 3, "{what}: the J/K width caps the batches");
        }
        let (off, largest) = worst(&out.hessian, &fused.hessian);
        println!(
            "{what}: max |against widest fused| = {off:.2e} of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(
            off <= SAME_BAR * largest,
            "{what}: {:?} against {:?}",
            out.hessian,
            fused.hessian
        );
    }
}

/// Two logical GPUs of one card against one GPU: each GPU over its run of
/// the batches, the terms summed on the host.
///
/// Slow (`docs/testing.md`, "Slow cases"): the pass on two GPUs and one, fused
/// and split; `the_pass_matches_the_gradients_difference_on_a_skew_water` is
/// its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_hessian() {
    if fast_tests() {
        return;
    }
    let m = water();
    let pairs = pairs_of(&m);
    let least = least(&m);
    for (what, mem, split) in [
        ("fused", None, false),
        ("narrowest split", Some(least), true),
    ] {
        let job = Job::Hessian { split, cross: None };
        let one = run(&m, mem, job, &pairs);
        let many = run_on(&[0, 0], &m, None, mem, job, &pairs);
        let (off, largest) = worst(&many.hessian, &one.hessian);
        println!(
            "{what} on two GPUs: max |against one GPU| = {off:.2e} of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(
            off <= SAME_BAR * largest,
            "{what}: {:?} against {:?}",
            many.hessian,
            one.hessian
        );
    }
}

/// The explicit pass with no Coulomb pair against the same pass with one
/// all-zero pair, at the gradient pass's fitted pairs, split, with the
/// gradient's term beside it: each term within 1e-11 of the store's
/// term's largest element (the gradient's, of its own), the bar of two
/// runs of one pass, since the two differ only by adding zeros and by the
/// order of the kernels' atomic adds.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_with_no_pair_is_the_pass_with_a_zero_pair() {
    let m = water();
    let pairs = pairs_of(&m);
    let [none, zero] = [false, true].map(|zero| run(&m, None, Job::NoPair { zero }, &pairs));
    let store = worst(&zero.terms[1], &zero.terms[1]).1;
    let gradient = worst(&zero.gradient, &zero.gradient).1;
    assert!(store > 1e-1 && gradient > 1e-2, "the terms are not empty");
    for (what, got, want, largest) in [
        ("Coulomb's term", &none.terms[0], &zero.terms[0], store),
        ("exchange's term", &none.terms[1], &zero.terms[1], store),
        (
            "the gradient's term",
            &none.gradient,
            &zero.gradient,
            gradient,
        ),
    ] {
        let off = worst(got, want).0;
        println!("{what}: max |no pair − zero pair| = {off:.2e} of {largest:.3e}");
        assert!(
            off <= SAME_BAR * largest,
            "{what}: {got:?} against {want:?}"
        );
    }
}

/// One case of the PySCF reference (`data/df_hessian_reference.py`).
struct Case {
    molecule: Molecule,
    /// The occupied orbitals, `n_ao × n_occ`, in the tree's normalization.
    c: Vec<f64>,
    /// `ej` and `−ek`, then the cross terms alone, each `3 n_atom × 3
    /// n_atom` at `x 3 n_atom + y`.
    coulomb: Vec<f64>,
    exchange: Vec<f64>,
    cross_coulomb: Vec<f64>,
    cross_exchange: Vec<f64>,
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The case `name` of `df_hessian.json`.
fn case(name: &str) -> Case {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("df_hessian.json")).expect("the manifest"),
    )
    .expect("the manifest is JSON");
    let c = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name)
        .expect("the case");
    let atoms = c["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let at: Vec<f64> = a["coord"]
                .as_array()
                .expect("a coordinate")
                .iter()
                .map(|v| v.as_f64().expect("a number"))
                .collect();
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
    let read = |key: &str| {
        fb_io::npy::read_npy(&data().join(c[key].as_str().expect("a file")))
            .expect("the array")
            .data
    };
    Case {
        molecule: Molecule::new(atoms, 0, 1),
        c: read("c"),
        coulomb: read("coulomb"),
        exchange: read("exchange"),
        cross_coulomb: read("cross_coulomb"),
        cross_exchange: read("cross_exchange"),
    }
}

/// The aux basis on `m`.
fn aux_of(m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap()
}

/// The largest `|a − aᵀ|` of a square `n × n`.
fn asymmetry(a: &[f64], n: usize) -> f64 {
    (0..n)
        .flat_map(|x| (0..n).map(move |y| (x, y)))
        .fold(0.0_f64, |m, (x, y)| {
            m.max((a[x * n + y] - a[y * n + x]).abs())
        })
}

/// Coulomb's and exchange's explicit two-electron terms against PySCF's,
/// and the cross terms alone against the reference's, within 1e-9
/// hartree/bohr²; each term's asymmetry within 1e-12 of its largest
/// element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde() {
    for name in ["h2o", "h2co"] {
        let case = case(name);
        let m = &case.molecule;
        let n_atom = m.atoms().len();
        let n3 = 3 * n_atom;
        let fit = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]);
        let aux = aux_of(m);
        // Every occupied column in one walk.
        let o = (fit.pairs.len() / aux.nao_sphe() as usize).isqrt();
        let job = Job::Hessian {
            split: true,
            cross: Some(o),
        };
        let out = run_on(&[0], m, Some(&case.c), None, job, &fit.pairs);
        for (k, what, want, cross_want) in [
            (0, "coulomb", &case.coulomb, &case.cross_coulomb),
            (1, "exchange", &case.exchange, &case.cross_exchange),
        ] {
            let metric = metric_hessian(&aux, &fit.w[k]);
            let term: Vec<f64> = (0..n3 * n3)
                .map(|i| out.terms[k][i] + out.cross[k][i] + metric[i])
                .collect();
            let (off, largest) = worst(&term, want);
            let (cross_off, cross_largest) = worst(&out.cross[k], cross_want);
            let asym = asymmetry(&term, n3);
            println!(
                "{name} {what}: max |term| {largest:.3e}, against PySCF {off:.2e}; max |cross| \
                 {cross_largest:.3e}, against the reference {cross_off:.2e}; asymmetry \
                 {:.2e} of the largest",
                asym / largest
            );
            assert!(
                largest > 1e-1 && cross_largest > 1e-2,
                "{name} {what}: not empty"
            );
            assert!(off <= PYSCF_BAR, "{name} {what}: {term:?} against {want:?}");
            assert!(
                cross_off <= PYSCF_BAR,
                "{name} {what}'s cross term: {:?} against {cross_want:?}",
                out.cross[k]
            );
            assert!(
                asym <= ASYMMETRY_BAR * largest,
                "{name} {what}: asymmetry {asym:.2e}"
            );
        }
    }
}

/// The cross terms with the ERI buffer sized for one occupied column, one
/// column a batch, against every column in one walk, within 1e-10 of each
/// term's largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): a batch for each occupied column;
/// `explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_occupied_column_a_batch_matches_one_walk() {
    if fast_tests() {
        return;
    }
    for name in ["h2o", "h2co"] {
        let case = case(name);
        let m = &case.molecule;
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(m)
            .unwrap();
        let aux = aux_of(m);
        let dims = EriDims::count(&basis, Some(&aux));
        let o = case.c.len() / dims.n_ao;
        // A limit that holds one column and no second: the buffer is no
        // wider than the limit or the least, so each batch is one column.
        let one = EriManager::hessian_least(&dims, &aux, o, 1).0 as u64;
        let two = EriManager::hessian_least(&dims, &aux, o, 2).0 as u64;
        let mem = EriManager::least_mem_per_gpu(&dims, 1, 2).max(one);
        assert!(
            two > mem,
            "{name}: a second column fits {mem} bytes ({two})"
        );
        let pairs = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]).pairs;
        let walk = run_on(
            &[0],
            m,
            Some(&case.c),
            None,
            Job::Hessian {
                split: false,
                cross: Some(o),
            },
            &pairs,
        );
        let batched = run_on(
            &[0],
            m,
            Some(&case.c),
            Some(mem),
            Job::Hessian {
                split: false,
                cross: Some(1),
            },
            &pairs,
        );
        for (k, what) in [(0, "coulomb"), (1, "exchange")] {
            let (off, largest) = worst(&batched.cross[k], &walk.cross[k]);
            println!(
                "{name} {what}'s cross term, one column a batch ({mem} bytes): {off:.2e} of \
                 {largest:.3e}, {:.2e}",
                off / largest
            );
            assert!(largest > 1e-2, "{name} {what}: not empty");
            assert!(
                off <= BATCH_BAR * largest,
                "{name} {what}: {:?} against {:?}",
                batched.cross[k],
                walk.cross[k]
            );
        }
    }
}

/// The cross terms with U held over the walks
/// (`EriManager::hessian_held_least` at every column, one walk) against
/// U formed every walk (the buffer at `EriManager::hessian_least`, which
/// holds no U and one column a batch), on the water, within 1e-10 of each
/// term's largest element: the same products, in another order.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_held_u_matches_it_formed_every_walk() {
    let case = case("h2o");
    let m = &case.molecule;
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = aux_of(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let o = case.c.len() / dims.n_ao;
    let one = EriManager::hessian_least(&dims, &aux, o, 1).0 as u64;
    let held = EriManager::hessian_held_least(&dims, &aux, o, o).0 as u64;
    let floor = EriManager::least_mem_per_gpu(&dims, 1, 2);
    let mem = floor.max(one);
    // The narrow buffer holds neither U nor a second column; the wide one
    // holds U at every column, so its one walk takes it.
    assert!(held > mem, "U held fits the narrow limit {mem} ({held})");
    let pairs = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]).pairs;
    let kept = run_on(
        &[0],
        m,
        Some(&case.c),
        Some(floor.max(held)),
        Job::Held,
        &pairs,
    );
    let formed = run_on(
        &[0],
        m,
        Some(&case.c),
        Some(mem),
        Job::Hessian {
            split: false,
            cross: Some(1),
        },
        &pairs,
    );
    for (k, what) in [(0, "coulomb"), (1, "exchange")] {
        let (off, largest) = worst(&kept.cross[k], &formed.cross[k]);
        println!(
            "{what}'s cross term, U held against formed every walk: {off:.2e} of {largest:.3e}, \
             {:.2e}",
            off / largest
        );
        assert!(largest > 1e-2, "{what}: not empty");
        assert!(
            off <= BATCH_BAR * largest,
            "{what}: {:?} against {:?}",
            kept.cross[k],
            formed.cross[k]
        );
    }
}

/// The cross terms over a store and its partner, two sides, with both
/// sides' U held over the walks against U formed every walk, at the same
/// batches, on the water, within 1e-12 of each term's largest element: the
/// same sums in the same order. Each run's `[eri] mem_per_gpu` is its
/// job's least, so the ERI buffer is that least and the plan the same on
/// any card: half the water's 24 columns a batch, two walks, the held
/// run's buffer at `EriManager::hessian_held_least` of twice the left
/// columns, which holds both sides' U at that width, and the formed run's
/// at `EriManager::hessian_least` of twice the batch, which holds no U.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_store_and_its_partner_with_u_held_over_two_walks_match_u_formed_every_walk() {
    let case = case("h2o");
    let m = &case.molecule;
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = aux_of(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let (o, columns) = (case.c.len() / dims.n_ao, dims.n_ao / 2);
    let floor = EriManager::least_mem_per_gpu(&dims, 1, 2);
    let fit = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]);
    let run = |held| {
        let job = Job::Partner {
            columns,
            pairs: Crossed::First,
            held,
        };
        let least = if held {
            EriManager::hessian_held_least(&dims, &aux, 2 * o, columns)
        } else {
            EriManager::hessian_least(&dims, &aux, o, 2 * columns)
        };
        let mem = floor.max(least.0 as u64);
        run_on(&[0], m, Some(&case.c), Some(mem), job, &fit.pairs)
    };
    let (kept, formed) = (run(true), run(false));
    assert_eq!(
        (kept.columns, formed.columns),
        (columns, columns),
        "both runs take two walks of {columns} columns"
    );
    for (k, what) in [(0, "coulomb"), (1, "exchange")] {
        let (off, largest) = worst(&kept.cross[k], &formed.cross[k]);
        println!(
            "{what}'s cross term over a store and its partner, U held over two walks against \
             formed every walk: {off:.2e} of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(largest > 1e-2, "{what}: not empty");
        assert!(
            off <= 1e-12 * largest,
            "{what}: {:?} against {:?}",
            kept.cross[k],
            formed.cross[k]
        );
    }
}

/// The explicit pass and the cross terms on a GPU on each of `devices`
/// against the same plan on one GPU, at PySCF's C on the skew water, within
/// 1e-10 of each term's largest element: split at the widest batches (one
/// walk on one GPU, at least one batch a GPU on several), and fused with
/// the ERI buffer sized for one occupied column (one column a batch, so
/// the water's five batches dealt to the GPUs).
fn across_gpus_against_one(devices: &[i32]) {
    let case = case("h2o");
    let m = &case.molecule;
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = aux_of(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let o = case.c.len() / dims.n_ao;
    let one = EriManager::hessian_least(&dims, &aux, o, 1).0 as u64;
    let narrow = EriManager::least_mem_per_gpu(&dims, 1, 2).max(one);
    let pairs = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]).pairs;
    for (what, mem, split, columns) in [
        ("widest batches, split", None, true, o),
        ("one column a batch, fused", Some(narrow), false, 1),
    ] {
        let job = Job::Hessian {
            split,
            cross: Some(columns),
        };
        let one = run_on(&[0], m, Some(&case.c), mem, job, &pairs);
        let many = run_on(devices, m, Some(&case.c), mem, job, &pairs);
        let terms = [
            ("three-center", &many.hessian, &one.hessian),
            ("cross coulomb", &many.cross[0], &one.cross[0]),
            ("cross exchange", &many.cross[1], &one.cross[1]),
        ];
        for (term, got, want) in terms {
            let (off, largest) = worst(got, want);
            println!(
                "{what}, {term} on {devices:?}: max |against one GPU| = {off:.2e} of \
                 {largest:.3e}, {:.2e}",
                off / largest
            );
            assert!(largest > 1e-2, "{what} {term}: not empty");
            assert!(
                off <= GPUS_BAR * largest,
                "{what} {term}: {got:?} against {want:?}"
            );
        }
    }
}

/// Two and three logical GPUs of one card against one GPU: the explicit
/// pass's batches and the cross terms' batches of occupied columns dealt
/// to the GPUs, the explicit terms summed on the host and the cross
/// terms' Gram matrix and t onto gpu0.
///
/// Slow (`docs/testing.md`, "Slow cases"): the explicit pass and the cross
/// terms on two and three GPUs and one;
/// `explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gpus_of_one_card_give_one_gpus_explicit_and_cross_terms() {
    if fast_tests() {
        return;
    }
    across_gpus_against_one(&[0, 0]);
    across_gpus_against_one(&[0, 0, 0]);
}

/// And two devices.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_explicit_and_cross_terms() {
    across_gpus_against_one(&[0, 1]);
}

/// What a store probe computes ([`StoreProbe`]'s `WHICH`): the explicit
/// pass over the seeded store and both Coulomb pairs, with the gradient's
/// term at the same Γ beside it (`HessianInto::gradient`).
const WHOLE: usize = 0;
/// The store alone, beside a pair of a zero vector.
const STORE: usize = 1;
/// The first Coulomb pair alone, beside a zero store.
const FIRST: usize = 2;
/// The second Coulomb pair alone, beside a zero store.
const SECOND: usize = 3;
/// `EriManager::three_center` at the whole's store and pairs.
const THREE_CENTER: usize = 4;

/// What a store probe leaves: its right factor and two densities on gpu0,
/// their staging, and on the host the explicit pass's term, the
/// gradient's term at the same Γ, and the J/K width its batches keep.
struct StoreOutput {
    r: DeviceBuf<f64>,
    d1: DeviceBuf<f64>,
    d2: DeviceBuf<f64>,
    h_n2: Option<PinnedBuf<f64>>,
    hessian: Vec<f64>,
    gradient: Vec<f64>,
    jk_width: usize,
}

/// A seeded `q × m` of mixed sign, column-major.
fn seeded(q: usize, m: usize, seed: usize) -> Vec<f64> {
    (0..q * m)
        .map(|i| (((i + seed) * 6007 % 1009) as f64 / 1009.0 - 0.5) * 0.6)
        .collect()
}

/// The second Coulomb pair's density, `n × n` of mixed sign, not
/// symmetric: Γ need not be.
fn density_of(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| ((i * 4999 % 997) as f64 / 997.0 - 0.5) * 0.3)
        .collect()
}

/// A reader of the manager that calls the explicit pass, or
/// `EriManager::three_center`, at the piece `WHICH` names, on a seeded
/// store of `N_OCC × n_mo` columns: the left factor the fixed C
/// ([`c_of`]), the right one an `n_ao × n_mo` whose first columns are C,
/// the scale −1, and the pairs a seeded vector against `2 C Cᵀ` and another
/// against [`density_of`]. A step each, since a call carves its scratch
/// once a step.
#[derive(Clone, Copy)]
struct StoreProbe<const WHICH: usize>;

impl<const WHICH: usize> Step<Run> for StoreProbe<WHICH> {
    const NAME: &'static str = ["whole", "store", "first", "second", "three_center"][WHICH];
    type Output = StoreOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<StoreOutput> {
        &bus.store[WHICH]
    }

    /// Pass two's least where the probe makes it, at its store of `n_occ`
    /// by `n_mo` and two Coulomb pairs; the explicit pass checks none.
    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        if WHICH == THREE_CENTER {
            let n = s.dims.n_ao;
            let (device, pinned) =
                EriManager::three_center_least(&s.dims, &s.aux, (N_OCC, n), 2, 1);
            on.bytes(EriS, device, pinned);
        }
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<StoreOutput> {
        let (n, n_atom) = (s.dims.n_ao, s.basis.natoms() as usize);
        let pairs = if matches!(WHICH, WHOLE | THREE_CENTER) {
            2
        } else {
            1
        };
        let (device, pinned) = if WHICH == THREE_CENTER {
            EriManager::three_center_scratch(&s.dims, n_atom, pairs, (0, 0))
        } else {
            EriManager::hessian_scratch(&s.dims, n_atom, pairs, (0, 0))
        };
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let n3 = 3 * n_atom;
        Ok(StoreOutput {
            r: budget.device(0, n * n),
            d1: budget.device(0, n * n),
            d2: budget.device(0, n * n),
            h_n2: Some(budget.pinned(0, n * n)),
            hessian: vec![0.0; n3 * n3],
            gradient: vec![0.0; n3],
            jk_width: 0,
        })
    }

    fn compute(
        out: &mut StoreOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, N_OCC);
        let ni = n as i32;
        let gpu = held.gpu(0);
        let mut h = out.h_n2.take().expect("the staging is home");
        h.copy_from_slice(&c_of(n, n));
        let mut h = gpu.stream().upload(&mut out.r, h)?.sync()?;
        h.copy_from_slice(&density_of(n));
        out.h_n2 = Some(gpu.stream().upload(&mut out.d2, h)?.sync()?);
        // The first pair's density, 2 C Cᵀ at the left factor.
        let (op_n, op_t) = (
            wwr_blas_operation::WWR_BLAS_OP_N,
            wwr_blas_operation::WWR_BLAS_OP_T,
        );
        gpu.gemm(
            op_n,
            op_t,
            ni,
            ni,
            o as i32,
            2.0,
            &out.r,
            ni,
            &out.r,
            ni,
            0.0,
            &mut out.d1,
            ni,
        )?;
        let (d1, d2, zero) = (seeded(q, 1, 1), seeded(q, 1, 3), vec![0.0; q]);
        let first = (&d1[..], part(&out.d1, 0, n * n));
        let second = (&d2[..], part(&out.d2, 0, n * n));
        // The store, `(Q, i, p)` at `Q + q (i + o p)`, or zeros.
        let mut store = seeded(q, o * n, 5);
        if matches!(WHICH, FIRST | SECOND) {
            store.fill(0.0);
        }
        let pairs: &[_] = match WHICH {
            STORE => &[(&zero[..], part(&out.d1, 0, n * n))],
            FIRST => &[first],
            SECOND => &[second],
            _ => &[first, second],
        };
        let (left, right) = (part(&out.r, 0, n * o), part(&out.r, 0, n * n));
        let manager = &view.read(EriS).manager;
        out.jk_width = manager.jk_width();
        if WHICH == THREE_CENTER {
            return manager.three_center(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                &mut ResidentScratch::new(scratch, (0, 0)),
                pairs,
                Store {
                    slab: &store,
                    left,
                    right,
                    scale: -1.0,
                },
                &mut out.gradient,
                None,
            );
        }
        manager.hessian(
            &s.dims,
            (&s.basis, &s.aux),
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            pairs,
            Store {
                slab: &store,
                left,
                right,
                scale: -1.0,
            },
            HessianInto {
                three_center: &mut out.hessian,
                exchange: None,
                gradient: (WHICH == WHOLE).then_some(out.gradient.as_mut_slice()),
                cross: None,
                localized: None,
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

/// What a plan of the store probes left, by `WHICH`: each explicit term
/// and each gradient term (empty where its probe did not run), and the
/// whole's J/K width with the aux functions.
struct StoreFound {
    hessian: [Vec<f64>; 5],
    gradient: [Vec<f64>; 5],
    jk_width: usize,
    n_aux: usize,
}

/// The store probes on the skew water, on a GPU on each device of
/// `devices`, at `mem_per_gpu`: all five with `pieces`, else the whole
/// alone.
fn store_on(devices: &[i32], mem_per_gpu: Option<u64>, pieces: bool) -> StoreFound {
    let m = water();
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&m).unwrap();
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
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            mem_per_gpu,
            c: c_of(n, N_OCC),
            n_occ: N_OCC,
            job: EXPLICIT,
            pairs: Vec::new(),
            localized: None,
        },
        eri: Slot::new(),
        probe: Slot::new(),
        store: std::array::from_fn(|_| Slot::new()),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(StoreProbe::<WHOLE>);
    if pieces {
        dag.add(StoreProbe::<STORE>)
            .add(StoreProbe::<FIRST>)
            .add(StoreProbe::<SECOND>)
            .add(StoreProbe::<THREE_CENTER>);
    }
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let mut found = StoreFound {
        hessian: std::array::from_fn(|_| Vec::new()),
        gradient: std::array::from_fn(|_| Vec::new()),
        jk_width: plan.output(StoreProbe::<WHOLE>).jk_width,
        n_aux: q,
    };
    let mut keep = |which: usize, out: &StoreOutput| {
        found.hessian[which].clone_from(&out.hessian);
        found.gradient[which].clone_from(&out.gradient);
    };
    keep(WHOLE, &plan.output(StoreProbe::<WHOLE>));
    if pieces {
        keep(STORE, &plan.output(StoreProbe::<STORE>));
        keep(FIRST, &plan.output(StoreProbe::<FIRST>));
        keep(SECOND, &plan.output(StoreProbe::<SECOND>));
        keep(THREE_CENTER, &plan.output(StoreProbe::<THREE_CENTER>));
    }
    found
}

/// The bar of the store's pass against its pieces, the narrowest batches
/// and two logical GPUs against the plain run, hartree/bohr², and of its
/// gradient against `EriManager::three_center`'s, hartree/bohr: `√N ε` of
/// the kernels' atomic adds over terms of a few units.
const STORE_BAR: f64 = 1e-11;

/// The explicit pass on the skew water at a seeded store of `k = n_mo`
/// columns and two Coulomb pairs (`docs/mp2_hessian.md`, "The Hessian"),
/// each within 1e-11, `√N ε` of the atomic adds:
///
/// - against the sum of its pieces, the store alone (beside a pair of a
///   zero vector) and each pair alone (beside a zero store), a call each:
///   Γ is linear, and so is `ssd2eri3` in it, so the split is exact but
///   for the order of the sums;
/// - its gradient at the same Γ (`HessianInto::gradient`), hartree/bohr,
///   against `EriManager::three_center`'s at the same store and pairs:
///   the same second pass at `ssgeri3`, but at the J/K width.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn explicit_pass_over_a_store_of_every_orbital_is_the_sum_of_its_pieces() {
    let plain = store_on(&[0], None, true);
    let whole = &plain.hessian[WHOLE];
    let size = worst(whole, whole).1;
    println!(
        "max |H| = {size:.3e}, max |g| = {:.3e}; batches of at most {} rows of {}",
        worst(&plain.gradient[WHOLE], &plain.gradient[WHOLE]).1,
        plain.jk_width,
        plain.n_aux
    );
    assert!(size > 1e-2, "the term is not empty: {whole:?}");
    for piece in [STORE, FIRST, SECOND] {
        let largest = worst(&plain.hessian[piece], &plain.hessian[piece]).1;
        assert!(largest > 1e-3, "piece {piece} is not empty");
    }
    let pieces: Vec<f64> = (0..whole.len())
        .map(|i| plain.hessian[STORE][i] + plain.hessian[FIRST][i] + plain.hessian[SECOND][i])
        .collect();
    for (what, got, want) in [
        ("the sum of the pieces", &pieces, whole),
        (
            "the gradient beside it against three_center's",
            &plain.gradient[WHOLE],
            &plain.gradient[THREE_CENTER],
        ),
    ] {
        let (off, largest) = worst(got, want);
        println!("{what}: max |difference| = {off:.2e} of {largest:.3e}");
        assert!(largest > 1e-3, "{what}: not empty");
        assert!(off <= STORE_BAR, "{what}: {got:?} against {want:?}");
    }
}

/// The store's pass at the narrowest batches the least `[eri]
/// mem_per_gpu` gives, many of them, and on two logical GPUs of one card,
/// against the plain run, within 1e-11 hartree/bohr²: the whole store's
/// pass alone in each plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stores_pass_at_the_narrowest_batches_and_on_two_gpus_is_the_plain_ones() {
    let plain = store_on(&[0], None, false);
    let narrow = store_on(&[0], Some(least(&water())), false);
    let two = store_on(&[0, 0], None, false);
    assert!(
        8 * narrow.jk_width < narrow.n_aux,
        "the narrowest batches are many: {} rows of {}",
        narrow.jk_width,
        narrow.n_aux
    );
    for (what, found) in [("narrowest", &narrow), ("two logical GPUs", &two)] {
        let (off, largest) = worst(&found.hessian[WHOLE], &plain.hessian[WHOLE]);
        println!(
            "{what}: batches of at most {} rows of {}, max |against the plain run| = {off:.2e} \
             of {largest:.3e}",
            found.jk_width, found.n_aux
        );
        assert!(off <= STORE_BAR, "{what}: off the plain run by {off:e}");
    }
}

/// The cross terms over a store and a partner of every orbital (`k =
/// n_mo`, [`partner_factors`]) at PySCF's C on the skew water: the store
/// `S V` against C and `C V` with the pair `(d, D)`, the partner `S W`
/// against C and `C W` with `(2 d, 2 D)`, two sides of their own (no slab
/// or factor shared). Exchange's `−Σ (r_Sᵀ r_T + r_Tᵀ r_S)` is then
/// `−2 Σ_ij r^xᵀ_ij (V Wᵀ) r^y_ij`, the DF-RHF one, and Coulomb's `½ (t_Sᵀ
/// t_T + t_Tᵀ t_S)` twice the DF-RHF one: each against the reference's
/// cross term (`g^xᵀ M⁻¹ g^y` and `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij` over
/// libcint's derivatives, `data/df_hessian_reference.py`), Coulomb's
/// doubled, within the bar of the DF-RHF case, 1e-9 hartree/bohr² of
/// elements of a few tenths (Coulomb's 2e-9, its terms doubled): the two
/// codes' fits differ by the rounding of their solves, the JKFIT metric's
/// conditioning (about 1e5 to 1e6) carrying ε to about 1e-10, and `V Wᵀ`
/// is the unit matrix to a few ε. It reaches every piece the DF-RHF case
/// does not: a right factor that is not the left one, `k` past `n_occ`,
/// two slabs, two Coulomb pairs and the two-sided products.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_store_and_its_partner_of_every_orbital_match_pyscf() {
    let case = case("h2o");
    let m = &case.molecule;
    let fit = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]);
    let q = aux_of(m).nao_sphe() as usize;
    let n_ao = case.c.len() / (fit.pairs.len() / q).isqrt();
    let job = Job::Partner {
        columns: n_ao,
        pairs: Crossed::First,
        held: false,
    };
    let out = run_on(&[0], m, Some(&case.c), None, job, &fit.pairs);
    for (k, what, scale, bar) in [
        (0, "coulomb", 2.0, 2.0 * PYSCF_BAR),
        (1, "exchange", 1.0, PYSCF_BAR),
    ] {
        let want: Vec<f64> = [&case.cross_coulomb, &case.cross_exchange][k]
            .iter()
            .map(|x| scale * x)
            .collect();
        let (off, largest) = worst(&out.cross[k], &want);
        println!(
            "{what}'s cross term over a store and its partner of {n_ao} columns: max |term| \
             {largest:.3e}, against the reference {off:.2e}"
        );
        assert!(largest > 1e-2, "{what}: not empty");
        assert!(off <= bar, "{what}: {:?} against {want:?}", out.cross[k]);
    }
}

/// Two pairs of sides in one pass ([`Crossed`]) against the sum of the
/// two one-pair passes, on one GPU and over two logical GPUs of one card
/// (the second pair's factors crossing through the host), each term
/// within 1e-12 of its largest element: the same derivative integrals and
/// arithmetic but for the order of the Gram matrices' sums. The pairs differ in their products, `−(r_vᵀ r_w + r_wᵀ r_v)` against
/// `−2 r_wᵀ r_w`, and in their Coulomb pairs.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_pairs_in_one_pass_are_the_sum_of_two_passes() {
    let case = case("h2o");
    let m = &case.molecule;
    let fit = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]);
    let q = aux_of(m).nao_sphe() as usize;
    let n_ao = case.c.len() / (fit.pairs.len() / q).isqrt();
    let job = |pairs| Job::Partner {
        columns: n_ao,
        pairs,
        held: false,
    };
    let alone = |pairs, devices: &[i32]| {
        run_on(devices, m, Some(&case.c), None, job(pairs), &fit.pairs).cross
    };
    let (first, second) = (alone(Crossed::First, &[0]), alone(Crossed::Second, &[0]));
    for devices in [&[0][..], &[0, 0][..]] {
        let both = alone(Crossed::Both, devices);
        for (k, what) in [(0, "coulomb"), (1, "exchange")] {
            let sum: Vec<f64> = first[k]
                .iter()
                .zip(&second[k])
                .map(|(a, b)| a + b)
                .collect();
            let (off, largest) = worst(&both[k], &sum);
            let (apart, _) = worst(&first[k], &second[k]);
            println!(
                "{what}'s cross term, two pairs on {} GPU(s) against two passes: {off:.2e} of \
                 {largest:.3e}, {:.2e}; the pairs apart by {apart:.2e}",
                devices.len(),
                off / largest
            );
            assert!(largest > 1e-2, "{what}: not empty");
            assert!(
                apart > 1e-2 * largest,
                "{what}: the pairs are not different"
            );
            assert!(
                off <= 1e-12 * largest,
                "{what}: {:?} against {sum:?}",
                both[k]
            );
        }
    }
}

/// The cross terms over a store and its partner, as above, with the ERI
/// buffer sized for one column of both sides (`EriManager::hessian_least`
/// at two), so each column p is a batch of its own, and over two logical
/// GPUs of one card at the same limit (the batches dealt to them, the
/// factors and `M¹` crossing through the host), each against the plain
/// run, every column in one walk on one GPU, within 1e-10 of each term's
/// largest element: the same arithmetic but for the order of the sums
/// (the trsm's and the Gram product's columns, the Gram matrix summed over
/// the batches and the GPUs).
///
/// Slow (`docs/testing.md`, "Slow cases"): a batch for each of the
/// water's 24 orbitals, twice;
/// `a_store_and_its_partner_of_every_orbital_match_pyscf` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_store_and_its_partner_one_column_a_batch_and_on_two_gpus_is_the_plain_run() {
    if fast_tests() {
        return;
    }
    let case = case("h2o");
    let m = &case.molecule;
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = aux_of(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let o = case.c.len() / dims.n_ao;
    let fit = run_on(&[0], m, Some(&case.c), None, Job::Gradient, &[]);
    let plain = run_on(
        &[0],
        m,
        Some(&case.c),
        None,
        Job::Partner {
            columns: dims.n_ao,
            pairs: Crossed::First,
            held: false,
        },
        &fit.pairs,
    );
    let one = EriManager::hessian_least(&dims, &aux, o, 2).0 as u64;
    let narrow = EriManager::least_mem_per_gpu(&dims, 1, 2).max(one);
    let job = Job::Partner {
        columns: 1,
        pairs: Crossed::First,
        held: false,
    };
    for (what, devices) in [("one column a batch", &[0][..]), ("two GPUs", &[0, 0][..])] {
        let got = run_on(devices, m, Some(&case.c), Some(narrow), job, &fit.pairs);
        for (k, term) in [(0, "coulomb"), (1, "exchange")] {
            let (off, largest) = worst(&got.cross[k], &plain.cross[k]);
            println!(
                "{what}, {term}'s cross term over a store and its partner ({narrow} bytes): \
                 {off:.2e} of {largest:.3e}, {:.2e}",
                off / largest
            );
            assert!(largest > 1e-2, "{what} {term}: not empty");
            assert!(
                off <= BATCH_BAR * largest,
                "{what} {term}: {:?} against {:?}",
                got.cross[k],
                plain.cross[k]
            );
        }
    }
}

/// The skew water beside itself moved `shift` bohr along z, and a C of
/// ten columns local to one water each: [`c_of`]'s values on the first
/// water's AOs in columns 0 to 4 and on the second's in 5 to 9, zero
/// elsewhere, so a pair across the waters has an overlap density only
/// through the tails of their AOs.
fn local_dimer(shift: f64) -> (Molecule, Vec<f64>) {
    let mut atoms = water().atoms().to_vec();
    atoms.extend(water().atoms().iter().map(|a| {
        let mut b = *a;
        b.position.z += shift;
        b
    }));
    let m = Molecule::new(atoms, 0, 1);
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let n = EriDims::count(&basis, None).n_ao;
    let half = n / 2;
    let pattern = c_of(n, 10);
    let mut c = vec![0.0; n * 10];
    for j in 0..10 {
        let rows = if j < 5 { 0..half } else { half..n };
        for r in rows {
            c[r + n * j] = pattern[r + n * j];
        }
    }
    (m, c)
}

/// The permutation U of `o` orbitals that keeps each run of `columns`
/// (a batch's, the last full one the last) whole and interleaves the first
/// half of the full runs with the second, a short run left last: run
/// order `0, h, 1, h + 1, …` at h half the full runs rounded up, so a
/// batch's orbitals are its own at U = 1 and the rows of one water fall
/// apart. Column b of `C U` is C's column `π(b)`.
fn shuffled(o: usize, columns: usize) -> Vec<f64> {
    let full = o / columns;
    let h = full.div_ceil(2);
    let order = (0..h).flat_map(|i| [Some(i), (h + i < full).then_some(h + i)]);
    let mut from: Vec<usize> = order
        .flatten()
        .flat_map(|run| run * columns..(run + 1) * columns)
        .collect();
    from.extend(full * columns..o);
    let mut u = vec![0.0; o * o];
    for (b, &i) in from.iter().enumerate() {
        u[i + o * b] = 1.0;
    }
    u
}

/// A product of Givens rotations of `o` orbitals, every pair turned by
/// its own angle: orthogonal, mixing every column with every other.
fn rotation(o: usize) -> Vec<f64> {
    let mut u = vec![0.0; o * o];
    for i in 0..o {
        u[i + o * i] = 1.0;
    }
    for i in 0..o {
        for j in i + 1..o {
            let t = 0.3 + 0.1 * (i * o + j) as f64;
            let (cs, sn) = (t.cos(), t.sin());
            for r in 0..o {
                let (a, b) = (u[r + o * i], u[r + o * j]);
                u[r + o * i] = cs * a - sn * b;
                u[r + o * j] = sn * a + cs * b;
            }
        }
    }
    u
}

/// The cross terms over localized pairs (`Localized`) against the plain
/// ones, on a water dimer 12 bohr apart at a C of columns local to one
/// water each ([`local_dimer`]), the ERI buffer sized for the fewest
/// occupied columns a batch the plan allows (at most five), so a batch
/// can leave rows out.
///
/// - **Rotated, every pair kept** (a Givens product U mixing all ten
///   orbitals, τ = 0): the factors `C U` and the store rotated in the
///   pass give the plain run's Gram matrices within 1e-10 of each term's
///   largest element: exchange's sum over the pairs and Coulomb's t are
///   invariant under U, so only the order of the sums moves them.
/// - **Local, distant pairs dropped** (U = 1, τ = 3.2e-6, the count's):
///   fewer pairs than `n_occ²`, and each element within the bar of
///   `docs/hessian.md`, "The bars", 1e-6 hartree/bohr², the first-order
///   estimate the count fixed.
/// - **The same batches shuffled** (U the permutation that interleaves
///   the first half of the batches with the second ([`shuffled`]), τ =
///   3.2e-6): every batch holds the same orbitals as at U = 1, its rows
///   now spread among the other batches', so the gathered rows keep
///   exactly the pairs U = 1 kept, where one window a batch would span
///   the rows between, and both terms within 1e-10 of each term's largest
///   element of U = 1's.
/// - **U held, read a run at a time** (the shuffled U, τ = 3.2e-6, a GPU
///   of one card a batch, so that U is held at the narrow batch): the ERI
///   buffer at `EriManager::hessian_held_least` holds U over the walks
///   and reads a batch's gathered rows through it a run at a time; at
///   `EriManager::hessian_least` it forms U each walk over them. The
///   same pairs kept as U = 1's, and both terms within 1e-10 of each
///   term's largest element of the formed run's.
///
/// Slow (`docs/testing.md`, "Slow cases"): seven plans of the dimer, about
/// 10 s in the nightly's debug build.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn localized_cross_terms_hold_to_the_canonical_ones() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (m, c) = local_dimer(12.0);
    let o = 10;
    // The narrowest batch the plan's least leaves, at most five columns,
    // the ERI buffer no wider: one water's orbitals or fewer a batch.
    let place = |aux: bool| {
        let name = if aux { "cc-pvdz-jkfit" } else { "cc-pvdz" };
        let set = if aux {
            fb_io::basis::resolve_aux_basis(name)
        } else {
            fb_io::basis::resolve_basis(name)
        };
        set.unwrap().primitive_normalized().place(&m).unwrap()
    };
    let aux = place(true);
    let dims = EriDims::count(&place(false), Some(&aux));
    let floor = EriManager::least_mem_per_gpu(&dims, 1, 2);
    let columns = (2..=5)
        .find(|&k| EriManager::hessian_least(&dims, &aux, o, k).0 as u64 >= floor)
        .expect("a batch of at most five columns holds the plan's least");
    let mem = EriManager::hessian_least(&dims, &aux, o, columns).0 as u64;
    let gradient = run_full(&[0], &m, Some(&c), None, Job::Gradient, &[], None);
    let job = Job::Hessian {
        split: false,
        cross: Some(columns),
    };
    let at = |localized| {
        run_full(
            &[0],
            &m,
            Some(&c),
            Some(mem),
            job,
            &gradient.pairs,
            localized,
        )
    };
    let plain = at(None);
    let turned = at(Some((rotation(o), 0.0)));
    let mut identity = vec![0.0; o * o];
    for i in 0..o {
        identity[i + o * i] = 1.0;
    }
    let dropped = at(Some((identity, 3.2e-6)));
    let spread = at(Some((shuffled(o, columns), 3.2e-6)));
    let mut report = format!(
        "water dimer 12 bohr apart, {columns} columns a batch: rotated keeps {}, τ = 3.2e-6 \
         keeps {} of {}, shuffled {}",
        turned.kept,
        dropped.kept,
        o * o,
        spread.kept
    );
    let mut fails = Vec::new();
    for (t, name) in ["coulomb", "exchange"].iter().enumerate() {
        let (miss, largest) = worst(&turned.cross[t], &plain.cross[t]);
        let (gone, _) = worst(&dropped.cross[t], &plain.cross[t]);
        let (moved, _) = worst(&spread.cross[t], &dropped.cross[t]);
        report += &format!(
            "; {name}: rotated {miss:.1e} of {largest:.3}, dropped {gone:.1e}, shuffled \
             {moved:.1e}"
        );
        if miss > 1e-10 * largest {
            fails.push(format!("{name} rotated"));
        }
        if gone > 1e-6 {
            fails.push(format!("{name} dropped"));
        }
        if moved > 1e-10 * largest {
            fails.push(format!("{name} shuffled"));
        }
    }
    assert_eq!(turned.kept, o * o, "{report}");
    assert!(dropped.kept < o * o, "nothing dropped: {report}");
    assert_eq!(spread.kept, dropped.kept, "{report}");
    // U held against formed every walk: a GPU a batch, since the plan
    // holds U only at no more walks than without it, and the walks are
    // never fewer than the GPUs.
    let (free, held) = (
        EriManager::hessian_least(&dims, &aux, o, columns).0 as u64,
        EriManager::hessian_held_least(&dims, &aux, o, columns).0 as u64,
    );
    assert!(held > free, "U held fits the narrow limit {free} ({held})");
    let devices = vec![0; o.div_ceil(columns)];
    let on_each = |mem| {
        run_full(
            &devices,
            &m,
            Some(&c),
            Some(mem),
            job,
            &gradient.pairs,
            Some((shuffled(o, columns), 3.2e-6)),
        )
    };
    let (formed, kept) = (on_each(free), on_each(held));
    report += &format!(
        "; shuffled on {} GPUs: formed keeps {}, held {}",
        devices.len(),
        formed.kept,
        kept.kept
    );
    for (t, name) in ["coulomb", "exchange"].iter().enumerate() {
        let (off, largest) = worst(&kept.cross[t], &formed.cross[t]);
        report += &format!("; {name}: held {off:.1e} of {largest:.3}");
        if off > 1e-10 * largest {
            fails.push(format!("{name} held"));
        }
    }
    println!("{report}");
    assert_eq!(formed.kept, dropped.kept, "{report}");
    assert_eq!(kept.kept, dropped.kept, "{report}");
    assert!(fails.is_empty(), "{fails:?}: {report}");
}
