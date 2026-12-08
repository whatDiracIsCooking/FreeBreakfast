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
//! The plan is the device tests' (`steps/tests/df_gradient_device.rs`):
//! a step that builds the manager, and one that fits every set's store
//! and runs pass two once over all of them, its densities one after the
//! other.

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result as FbResult, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch};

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
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    pass: Slot<PassOutput>,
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

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> FbResult<Eri> {
        let q = s.dims.n_aux;
        let n_mo = s.c.len() / s.dims.n_ao;
        let least = EriManager::three_center_least(&s.dims, &s.aux, (n_mo, n_mo), 1, 1);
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

    fn run(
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
}

/// Every set's three-center term and metric weight.
struct PassOutput {
    c: DeviceBuf<f64>,
    zero: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    h_n2: Option<PinnedBuf<f64>>,
    three_center: Vec<f64>,
    w: Vec<Vec<f64>>,
}

#[derive(Clone, Copy)]
struct PassStep;

impl Step<Run> for PassStep {
    const NAME: &'static str = "ccsd_df_gradient";
    type Output = PassOutput;
    type Reads = (EriStep,);

    fn slot(bus: &Run) -> &Slot<PassOutput> {
        &bus.pass
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> FbResult<PassOutput> {
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        let fit = EriManager::fit_scratch(&s.dims, (0, 0));
        let (device, pinned) = EriManager::three_center_scratch(&s.dims, n_atom, 1, fit);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        Ok(PassOutput {
            c: budget.device(0, s.c.len()),
            zero: budget.device(0, n * n),
            h_c: Some(budget.pinned(0, s.c.len())),
            h_n2: Some(budget.pinned(0, n * n)),
            three_center: vec![0.0; 3 * n_atom * s.stores.len()],
            w: vec![vec![0.0; q * q]; s.stores.len()],
        })
    }

    fn run(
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
        let fit = EriManager::fit_scratch(&s.dims, (0, 0));
        let mut fitted: Vec<f64> = Vec::with_capacity(s.stores.len() * s.partner.len());
        {
            let mut fit_scratch = ResidentScratch::new(scratch, (0, 0));
            for (store, w) in s.stores.iter().zip(out.w.iter_mut()) {
                let mut store = store.clone();
                manager.fit(
                    &s.dims,
                    held,
                    &mut fit_scratch,
                    usize::MAX,
                    &mut store,
                    &s.partner,
                    w,
                )?;
                fitted.extend_from_slice(&store);
            }
        }
        let zero_d = vec![0.0; q];
        let c = part(&out.c, 0, s.c.len());
        manager.three_center(
            &s.dims,
            (&s.basis, &s.aux),
            held,
            &mut ResidentScratch::new(scratch, fit),
            &[(&zero_d[..], part(&out.zero, 0, n * n))],
            (&fitted, c, c, 0.5),
            &mut out.three_center,
            None,
        )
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

/// The gradient of each set of densities. `c` is the run's C, `[m][p]`
/// row-major; `partner` the fitted tensor B in the store's layout
/// ([`crate::response::store_layout`]), the fit's partner of every store.
pub fn gradients(
    sys: &System,
    c: &[f64],
    partner: Vec<f64>,
    sets: &[&Densities],
) -> Result<Vec<Terms>> {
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
    };
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        pass: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriStep).add(PassStep);
    let plan = dag.build(bus).map_err(e)?;
    let executor = Executor::new(2);
    plan.budget(&executor).map_err(e)?;
    plan.execute(&executor).map_err(e)?;
    let pass = plan.output(PassStep);

    let n_atom = sys.n_atom();
    let charges = fb_integrals_host::v_potential_en::point_charges(&sys.molecule);
    let nuclear = fb_basis::molecule::nuclear_repulsion_gradient(&sys.molecule);
    let mut out = Vec::new();
    for (k, set) in sets.iter().enumerate() {
        let d = to_ao(c, n_ao, n_mo, &set.d);
        let w = to_ao(c, n_ao, n_mo, &set.w);
        let half_w: Vec<f64> = pass.w[k].iter().map(|x| -0.5 * x).collect();
        out.push(Terms {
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
    }
    Ok(out)
}
