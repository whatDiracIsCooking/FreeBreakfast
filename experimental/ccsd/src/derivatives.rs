//! The integrals' derivatives, contracted with the densities of
//! [`crate::response`]: the one place this crate links the workspace.
//!
//! For each set of densities, in the AO basis through the run's C
//! (`D = C D_MO Cᵀ`, `W = C W_MO Cᵀ`):
//!
//! ```text
//! dE/dR = Σ D dT + Σ D dV − Σ W dS                          fb-integrals-host
//!       + Σ_P,mn Ĝ_P,mn d(mn|P)  − ½ Σ_PQ W[Γ3, B]_PQ d(P|Q)  EriManager's fit and pass two
//!       + dV_nn
//! ```
//!
//! with `Ĝ_P,mn = Σ_ip (L⁻ᵀ Γ3)_P,ip C_mi C_np` and
//! `W[A, B] = ½ L⁻ᵀ (A Bᵀ + B Aᵀ) L⁻¹` (`docs/mp2_gradient.md`, "The
//! store"): `EriManager::fit` fits the store `Γ3` against its partner, the
//! fitted tensor B in the same layout, and `EriManager::three_center` takes
//! the fitted store with both factors C and the scale `s = ½`, since it
//! forms `Γ_P,mn = 2 s Σ S_P,ip L_mi R_np`. Its one Coulomb pair is zero:
//! the whole of Γ is in the store. The derivation behind the factors is
//! ½ Σ Γ (mn|ls)^x over `(mn|ls) = Σ_PQ (mn|P) M⁻¹_PQ (Q|ls)`.
//!
//! **For the Hessian** ([`crate::hessian`]) the same plan also gives, with
//! `hessian` set:
//!
//! - each set's explicit part, every integral's second derivative at the
//!   set's fixed densities: the one-electron terms and V_nn's on the host,
//!   `EriManager::hessian`'s explicit pass over the same fitted store at
//!   the same scale (`Σ Ĝ d²(mn|P)`), and `−½ Σ W[Γ3, B] d²(P|Q)` on the
//!   host at the gradient's weight;
//! - the fixed-orbital first derivatives every coordinate's response
//!   reads, in the MO basis: `h^[x] = Cᵀ (T^x + V^x) C`, `S^[x] = Cᵀ S^x C`
//!   on the host, and B's fitted derivative in the half gauge,
//!   `B^[x] = L⁻¹ (T^[x] − ½ M^x c)`, from `EriManager::transform_derivative`
//!   over every atom at both factors C, with `M¹`, the metric's derivative
//!   by the centre of its first index, that call's input.
//!
//! The plan is the device tests' (`steps/tests/df_gradient_device.rs`,
//! `integrals/gpu/tests/transform_derivative_device.rs`): a step that
//! builds the manager, one that fits every set's store and runs pass two
//! (and the explicit pass) once over all of them, its densities one after
//! the other, and, for the Hessian, one that runs the derivative
//! transform.

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result as FbResult, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_integrals::df_eri::{
    Bases, Columns, EriDims, EriManager, FitOf, HessianInto, Past, ResidentScratch, RunDensity,
    Store, ThreeCenterInto,
};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;

use crate::response::Densities;

type Result<T> = std::result::Result<T, String>;

/// The molecule and the two bases, placed as the binary places them.
pub struct System {
    pub molecule: fb_basis::molecule::Molecule,
    pub basis: BasisSet,
    pub aux: BasisSet,
}

impl System {
    /// `xyz` in Angstrom, a neutral singlet, the bases by name.
    pub fn read(xyz: &std::path::Path, basis: &str, aux: &str) -> Result<Self> {
        let e = |x: fb_core::error_handling::Error| x.to_string();
        let molecule = fb_io::xyz::read_xyz(xyz, 0, 1).map_err(e)?;
        let basis = fb_io::basis::resolve_basis(basis)
            .map_err(e)?
            .primitive_normalized()
            .place(&molecule)
            .map_err(e)?;
        let aux = fb_io::basis::resolve_aux_basis(aux)
            .map_err(e)?
            .primitive_normalized()
            .place(&molecule)
            .map_err(e)?;
        Ok(System {
            molecule,
            basis,
            aux,
        })
    }

    pub fn n_atom(&self) -> usize {
        self.basis.natoms() as usize
    }

    /// Each aux function's atom, in the basis's order.
    pub fn aux_atoms(&self) -> Vec<usize> {
        let shells = self.aux.shells();
        let mut out = Vec::new();
        for a in 0..self.aux.natoms() {
            let first = self.aux.atom_shell_offset(a) as usize;
            let count = self.aux.atom_shell_count(a) as usize;
            for shell in &shells[first..first + count] {
                out.extend(std::iter::repeat_n(
                    a as usize,
                    shell.function_count_sphe() as usize,
                ));
            }
        }
        out
    }
}

/// One set's gradient, `n_atom × 3` each, hartree/bohr.
pub struct Terms {
    pub kinetic: Vec<f64>,
    pub potential: Vec<f64>,
    pub overlap: Vec<f64>,
    pub three_center: Vec<f64>,
    pub metric: Vec<f64>,
    pub nuclear_repulsion: Vec<f64>,
}

impl Terms {
    pub fn total(&self) -> Vec<f64> {
        (0..self.kinetic.len())
            .map(|i| {
                self.kinetic[i]
                    + self.potential[i]
                    + self.overlap[i]
                    + self.three_center[i]
                    + self.metric[i]
                    + self.nuclear_repulsion[i]
            })
            .collect()
    }
}

/// One set's explicit part of the Hessian, `3 n_atom × 3 n_atom` each at
/// `x 3 n_atom + y`, hartree/bohr²: every integral's second derivative at
/// the set's fixed densities.
pub struct Explicit {
    /// `Σ D (d²T + d²V)`.
    pub one_electron: Vec<f64>,
    /// `−Σ W d²S`.
    pub overlap: Vec<f64>,
    /// `Σ Ĝ d²(mn|P)`.
    pub three_center: Vec<f64>,
    /// `−½ Σ W[Γ3, B] d²(P|Q)`.
    pub metric: Vec<f64>,
    pub nuclear_repulsion: Vec<f64>,
}

impl Explicit {
    pub fn total(&self) -> Vec<f64> {
        (0..self.one_electron.len())
            .map(|i| {
                self.one_electron[i]
                    + self.overlap[i]
                    + self.three_center[i]
                    + self.metric[i]
                    + self.nuclear_repulsion[i]
            })
            .collect()
    }
}

/// The fixed-orbital first derivatives every coordinate's response reads,
/// coordinate `x = 3 A + k`.
pub struct FirstOrder {
    /// `h^[x]` and `S^[x]` in the MO basis, `3 n_atom` matrices of
    /// `n_mo × n_mo`, row-major.
    pub h: Vec<f64>,
    pub s: Vec<f64>,
    /// `B^[x]` in the half gauge, `3 n_atom` blocks of `n_aux × n_mo ×
    /// n_mo`, element `(Q, q, p)` of block x at `Q + n_aux (q + n_mo p)`;
    /// each block is symmetric in p and q.
    pub bx: Vec<f64>,
    /// `M¹`, `3 n_aux²`: `∂(P|Q)/∂A_k`, A the centre of P, at
    /// `k n_aux² + P + n_aux Q`.
    pub m1: Vec<f64>,
}

/// What every step reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// C, `n_ao × n_mo`, column-major.
    c: Vec<f64>,
    /// Each set's store and the partner they share, both in the store's
    /// layout, `n_aux × n_mo × n_mo`.
    stores: Vec<Vec<f64>>,
    partner: Vec<f64>,
    /// Whether the plan also runs the Hessian's integrals.
    hessian: bool,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    pass: Slot<PassOutput>,
    transform: Slot<TransformOutput>,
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

/// The elementwise larger of two `(device, pinned)` byte counts.
fn larger(a: (usize, usize), b: (usize, usize)) -> (usize, usize) {
    (a.0.max(b.0), a.1.max(b.1))
}

/// The manager and the metric it is built from.
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

#[derive(Clone, Copy)]
struct EriStep;

impl Step<Run> for EriStep {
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

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> FbResult<Eri> {
        let q = s.dims.n_aux;
        let n_mo = s.c.len() / s.dims.n_ao;
        // The fold of the calls' least, each checked against it in a debug
        // build: `three_center` at the n_mo × n_mo store and its one zero
        // pair, and with the Hessian `transform_derivative` at both factors
        // C. `hessian`'s explicit pass, asked for no cross terms, has none.
        let mut least =
            EriManager::three_center_least(&s.dims, &s.aux, Columns::new(n_mo, n_mo), 1, 1);
        if s.hessian {
            least = larger(
                least,
                EriManager::transform_derivative_least(&s.dims, &s.aux, (n_mo, n_mo)),
            );
        }
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), least, budget);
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
            Bases::new(&s.basis, &s.aux),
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Every set's three-center term and metric weight, and with the Hessian
/// each set's explicit three-center term.
struct PassOutput {
    c: DeviceBuf<f64>,
    zero: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    h_n2: Option<PinnedBuf<f64>>,
    three_center: Vec<f64>,
    w: Vec<Vec<f64>>,
    explicit: Vec<Vec<f64>>,
}

#[derive(Clone, Copy)]
struct PassStep;

impl Step<Run> for PassStep {
    const NAME: &'static str = "ccsd_df_gradient";
    type Output = PassOutput;
    type Reads = (EriStep,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PassOutput> {
        &bus.pass
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> FbResult<PassOutput> {
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        let fit = EriManager::fit_scratch(&s.dims, Past::NONE);
        let mut bytes = EriManager::three_center_scratch(&s.dims, n_atom, 1, fit);
        if s.hessian {
            // The explicit pass's tenants past pass two's, which stay
            // carved in the lease.
            bytes = EriManager::hessian_scratch(&s.dims, n_atom, 1, bytes);
        }
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, bytes.device);
            budget.scratch(gpu, Kind::Pinned, bytes.pinned);
        }
        lock_eri_and_every_gpu(budget);
        let sets = s.stores.len();
        Ok(PassOutput {
            c: budget.device(0, s.c.len()),
            zero: budget.device(0, n * n),
            h_c: Some(budget.pinned(0, s.c.len())),
            h_n2: Some(budget.pinned(0, n * n)),
            three_center: vec![0.0; 3 * n_atom * sets],
            w: vec![vec![0.0; q * q]; sets],
            explicit: if s.hessian {
                vec![vec![0.0; 9 * n_atom * n_atom]; sets]
            } else {
                Vec::new()
            },
        })
    }

    fn compute(
        out: &mut PassOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let mut h = out.h_c.take().expect("C's staging is home");
        h.copy_from_slice(&s.c);
        out.h_c = Some(held.gpu(0).stream().upload(&mut out.c, h)?.sync()?);
        let mut h = out.h_n2.take().expect("the staging is home");
        h.fill(0.0);
        out.h_n2 = Some(held.gpu(0).stream().upload(&mut out.zero, h)?.sync()?);
        let manager = &view.read(EriStep).manager;

        // Each store fitted, L⁻ᵀ Γ3, with its weight W[Γ3, B].
        let fit = EriManager::fit_scratch(&s.dims, Past::NONE);
        let mut fitted: Vec<f64> = Vec::with_capacity(s.stores.len() * s.partner.len());
        {
            let mut fit_scratch = ResidentScratch::new(scratch, Past::NONE);
            for (store, w) in s.stores.iter().zip(out.w.iter_mut()) {
                let mut store = store.clone();
                manager.fit(
                    &s.dims,
                    held,
                    &mut fit_scratch,
                    usize::MAX,
                    FitOf::host(&mut store, &s.partner),
                    w,
                )?;
                fitted.extend_from_slice(&store);
            }
        }
        let zero_d = vec![0.0; q];
        let c = part(&out.c, 0, s.c.len());
        manager.three_center(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
            held,
            &mut ResidentScratch::new(scratch, fit),
            RunDensity {
                coulomb: &[(&zero_d[..], part(&out.zero, 0, n * n))],
                store: Store {
                    slab: &fitted,
                    left: c,
                    right: c,
                    scale: 0.5,
                },
            },
            ThreeCenterInto {
                three_center: &mut out.three_center,
                exchange: None,
            },
        )?;
        if s.hessian {
            // The explicit pass at the same store, scale and zero pair.
            let n_atom = s.basis.natoms() as usize;
            let past = EriManager::three_center_scratch(&s.dims, n_atom, 1, fit);
            let mut resident = ResidentScratch::new(scratch, past);
            for (k, explicit) in out.explicit.iter_mut().enumerate() {
                let store = &fitted[k * s.partner.len()..][..s.partner.len()];
                manager.hessian(
                    &s.dims,
                    Bases::new(&s.basis, &s.aux),
                    held,
                    &mut resident,
                    &[(&zero_d[..], part(&out.zero, 0, n * n))],
                    Store {
                        slab: store,
                        left: c,
                        right: c,
                        scale: 0.5,
                    },
                    HessianInto {
                        three_center: explicit,
                        exchange: None,
                        gradient: None,
                        cross: None,
                        localized: None,
                    },
                )?;
            }
        }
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

/// Every coordinate's `B^[x]` at both factors C, and `M¹`.
struct TransformOutput {
    c: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    slab: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    h_m1: Option<PinnedBuf<f64>>,
    h_slab: Option<PinnedBuf<f64>>,
    m1_host: Vec<f64>,
    bx: Vec<f64>,
}

#[derive(Clone, Copy)]
struct TransformStep;

impl Step<Run> for TransformStep {
    const NAME: &'static str = "ccsd_transform_derivative";
    type Output = TransformOutput;
    type Reads = (EriStep,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<TransformOutput> {
        &bus.transform
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> FbResult<TransformOutput> {
        let (q, n_atom) = (s.dims.n_aux, s.basis.natoms() as usize);
        let n_mo = s.c.len() / s.dims.n_ao;
        let Past { device, pinned } = EriManager::transform_derivative_scratch(&s.dims, Past::NONE);
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        EriManager::transform_derivative_fits(&s.dims, &s.aux, (n_mo, n_mo), None)?;
        let slab = 3 * n_atom * q * n_mo * n_mo;
        Ok(TransformOutput {
            c: budget.device(0, s.c.len()),
            m1: budget.device(0, 3 * q * q),
            slab: budget.device(0, slab),
            h_c: Some(budget.pinned(0, s.c.len())),
            h_m1: Some(budget.pinned(0, 3 * q * q)),
            h_slab: Some(budget.pinned(0, slab)),
            m1_host: vec![0.0; 3 * q * q],
            bx: vec![0.0; slab],
        })
    }

    fn compute(
        out: &mut TransformOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let q = s.dims.n_aux;
        let n_atom = s.basis.natoms() as usize;
        let n_mo = s.c.len() / s.dims.n_ao;
        let gpu = held.gpu(0);
        let mut h = out.h_c.take().expect("C's staging is home");
        h.copy_from_slice(&s.c);
        out.h_c = Some(gpu.stream().upload(&mut out.c, h)?.sync()?);
        let mut h_m1 = out.h_m1.take().expect("M¹'s staging is home");
        metric_derivative_into(&s.aux, &mut h_m1);
        out.m1_host.copy_from_slice(&h_m1);
        out.h_m1 = Some(gpu.stream().upload(&mut out.m1, h_m1)?.sync()?);
        let manager = &view.read(EriStep).manager;
        let (bx, h_slab) = (&mut out.bx, &mut out.h_slab);
        let len = bx.len();
        manager.transform_derivative(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
            held,
            &mut ResidentScratch::new(scratch, Past::NONE),
            0..n_atom,
            (part(&out.c, 0, s.c.len()), n_mo),
            (part(&out.c, 0, s.c.len()), n_mo),
            part(&out.m1, 0, 3 * q * q),
            (&mut out.slab, n_atom),
            |gpu, atoms, blocks| {
                let h = h_slab.take().expect("the slab's staging is home");
                let h = gpu.stream().download(h, &blocks)?.sync()?;
                let at = 3 * atoms.start * q * n_mo * n_mo;
                let run = (3 * atoms.len() * q * n_mo * n_mo).min(len - at);
                bx[at..at + run].copy_from_slice(&h[..run]);
                *h_slab = Some(h);
                Ok(())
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `X_AO = C X_MO Cᵀ`, X `n_mo × n_mo` row-major, C `[m][p]` row-major;
/// the result `n_ao × n_ao`, symmetric where X is.
fn to_ao(c: &[f64], n_ao: usize, n_mo: usize, x: &[f64]) -> Vec<f64> {
    let mut cx = vec![0.0; n_ao * n_mo];
    for m in 0..n_ao {
        for p in 0..n_mo {
            let cmp = c[m * n_mo + p];
            for q in 0..n_mo {
                cx[m * n_mo + q] += cmp * x[p * n_mo + q];
            }
        }
    }
    let mut out = vec![0.0; n_ao * n_ao];
    for m in 0..n_ao {
        for l in 0..n_ao {
            out[m * n_ao + l] = (0..n_mo).map(|q| cx[m * n_mo + q] * c[l * n_mo + q]).sum();
        }
    }
    out
}

/// `X_MO = Cᵀ X_AO C`, X `n_ao × n_ao` (symmetric, so either order),
/// C `[m][p]` row-major; the result `n_mo × n_mo` row-major.
fn to_mo(c: &[f64], n_ao: usize, n_mo: usize, x: &[f64]) -> Vec<f64> {
    let mut xc = vec![0.0; n_ao * n_mo];
    for m in 0..n_ao {
        for l in 0..n_ao {
            let xml = x[m * n_ao + l];
            for q in 0..n_mo {
                xc[m * n_mo + q] += xml * c[l * n_mo + q];
            }
        }
    }
    let mut out = vec![0.0; n_mo * n_mo];
    for p in 0..n_mo {
        for q in 0..n_mo {
            out[p * n_mo + q] = (0..n_ao).map(|m| c[m * n_mo + p] * xc[m * n_mo + q]).sum();
        }
    }
    out
}

/// Everything the derivative integrals give: each set's gradient, and
/// with the Hessian each set's explicit part and the first derivatives.
pub struct Derivatives {
    pub gradients: Vec<Terms>,
    pub explicit: Vec<Explicit>,
    pub first: Option<FirstOrder>,
}

/// The gradient of each set of densities, and with `hessian` the
/// Hessian's integrals. `c` is the run's C, `[m][p]` row-major; `partner`
/// the fitted tensor B in the store's layout
/// ([`crate::response::store_layout`]), the fit's partner of every store.
#[allow(clippy::too_many_lines)]
pub fn derivatives(
    sys: &System,
    c: &[f64],
    partner: Vec<f64>,
    sets: &[&Densities],
    hessian: bool,
) -> Result<Derivatives> {
    let e = |x: fb_core::error_handling::Error| x.to_string();
    fb_core_gpu::check_library().map_err(|x| x.to_string())?;
    let dims = EriDims::count(&sys.basis, Some(&sys.aux));
    let (n_ao, q) = (dims.n_ao, dims.n_aux);
    let n_mo = c.len() / n_ao;
    let packed = fb_integrals_host::df_metric::metric(&sys.aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let mut c_col = vec![0.0; n_ao * n_mo];
    for m in 0..n_ao {
        for p in 0..n_mo {
            c_col[m + n_ao * p] = c[m * n_mo + p];
        }
    }

    if partner.len() != q * n_mo * n_mo {
        return Err(format!(
            "the partner holds {} doubles, not n_aux n_mo² = {}",
            partner.len(),
            q * n_mo * n_mo
        ));
    }
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).map_err(e)?;
    let shared = Shared {
        basis: sys.basis.clone(),
        aux: sys.aux.clone(),
        dims,
        metric,
        c: c_col,
        stores: sets.iter().map(|d| d.gamma.clone()).collect(),
        partner,
        hessian,
    };
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        pass: Slot::new(),
        transform: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriStep).add(PassStep);
    if hessian {
        dag.add(TransformStep);
    }
    let plan = dag.build(bus).map_err(e)?;
    let executor = Executor::new(2);
    plan.budget(&executor).map_err(e)?;
    plan.execute(&executor).map_err(e)?;
    let pass = plan.output(PassStep);

    let n_atom = sys.n_atom();
    let charges = fb_integrals_host::v_potential_en::point_charges(&sys.molecule);
    let nuclear = fb_basis::molecule::nuclear_repulsion_gradient(&sys.molecule);
    let mut gradients = Vec::new();
    let mut explicit = Vec::new();
    for (k, set) in sets.iter().enumerate() {
        let d = to_ao(c, n_ao, n_mo, &set.d);
        let w = to_ao(c, n_ao, n_mo, &set.w);
        let half_w: Vec<f64> = pass.w[k].iter().map(|x| -0.5 * x).collect();
        gradients.push(Terms {
            kinetic: fb_integrals_host::t_kinetic_gradient::kinetic_gradient(&sys.basis, &d),
            potential: fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
                &sys.basis, &charges, &d,
            ),
            overlap: fb_integrals_host::s_overlap_gradient::overlap_gradient(&sys.basis, &w)
                .iter()
                .map(|x| -x)
                .collect(),
            three_center: pass.three_center[3 * n_atom * k..][..3 * n_atom].to_vec(),
            metric: fb_integrals_host::df_metric_gradient::metric_gradient(&sys.aux, &half_w),
            nuclear_repulsion: nuclear.clone(),
        });
        if hessian {
            let kinetic = fb_integrals_host::t_kinetic_hessian::kinetic_hessian(&sys.basis, &d);
            let potential = fb_integrals_host::v_potential_en_hessian::potential_en_hessian(
                &sys.basis, &charges, &d,
            );
            explicit.push(Explicit {
                one_electron: kinetic.iter().zip(&potential).map(|(a, b)| a + b).collect(),
                overlap: fb_integrals_host::s_overlap_hessian::overlap_hessian(&sys.basis, &w)
                    .iter()
                    .map(|x| -x)
                    .collect(),
                three_center: pass.explicit[k].clone(),
                metric: fb_integrals_host::df_metric_hessian::metric_hessian(&sys.aux, &half_w),
                nuclear_repulsion: fb_basis::molecule::nuclear_repulsion_hessian(&sys.molecule),
            });
        }
    }

    let first = if hessian {
        let transform = plan.output(TransformStep);
        let n3 = 3 * n_atom;
        let mut s_ao = vec![0.0; n3 * n_ao * n_ao];
        let mut t_ao = vec![0.0; n3 * n_ao * n_ao];
        let mut v_ao = vec![0.0; n3 * n_ao * n_ao];
        use fb_integrals_host::one_electron_derivative as one;
        one::overlap_derivative_into(&sys.basis, 0..n_atom, &mut s_ao);
        one::kinetic_derivative_into(&sys.basis, 0..n_atom, &mut t_ao);
        one::potential_en_derivative_into(&sys.basis, &charges, 0..n_atom, &mut v_ao);
        let (mut h, mut s) = (Vec::new(), Vec::new());
        for x in 0..n3 {
            let at = x * n_ao * n_ao..(x + 1) * n_ao * n_ao;
            // Each matrix is symmetric, so column-major reads as row-major.
            let hx: Vec<f64> = t_ao[at.clone()]
                .iter()
                .zip(&v_ao[at.clone()])
                .map(|(a, b)| a + b)
                .collect();
            h.extend(to_mo(c, n_ao, n_mo, &hx));
            s.extend(to_mo(c, n_ao, n_mo, &s_ao[at]));
        }
        Some(FirstOrder {
            h,
            s,
            bx: transform.bx.clone(),
            m1: transform.m1_host.clone(),
        })
    } else {
        None
    };
    Ok(Derivatives {
        gradients,
        explicit,
        first,
    })
}
