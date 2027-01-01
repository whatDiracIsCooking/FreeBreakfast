//! `densities` (`docs/derivatives.md`, "Two slots"): D and W, the density
//! contract's zeroth order, `n_ao²` each, column-major, on the host and on
//! gpu0, which the one-electron steps read alone. The methods are unit
//! structs, [`Scf`], [`Mp2`], [`Ccsd`] and [`Casscf`], each a [`Method`], and each
//! fills the slot with an impl of its own of [`Densities<M>`], with its
//! own `Reads` (`docs/derivatives.md`, "The property steps"), one to a
//! file (`scf.rs`, `mp2.rs`, `ccsd.rs`, `casscf.rs`):
//!
//! - **`Densities<Scf>`**: the SCF's D, copied, since an `Output` holds no
//!   lease, and W = 2 C_occ diag(ε_occ) C_occᵀ formed on the host from its
//!   orbitals and energies (`docs/gradient.md`, "The equations"); refused
//!   for an open shell, whose W this is not.
//! - **`Densities<Mp2>`**: D_rel = D + P_AO, the SCF's density and
//!   `mp2_response`'s correction, and `mp2_response`'s W
//!   (`docs/mp2_gradient.md`, "The energy-weighted density").
//! - **`Densities<Ccsd>`**: `ccsd_response`'s D_rel,AO and W_AO
//!   (`docs/ccsd_gradient.md`, "The relaxed densities and W").
//! - **`Densities<Casscf>`**: `DfGradient<Casscf>`'s D and W of its first
//!   pass, which [`fb_mcscf::gradient`]'s body builds with the store, at
//!   `casscf_response`'s or `nevpt2_response`'s multipliers where planned
//!   (`docs/casscf_gradient.md`, "The gradient"); also the other QD states'
//!   of `[gradient] roots` and with `[gradient]` beside the QD-NEVPT2
//!   coupling the coupling's passes' D and W, after the first state's, so
//!   `one_electron_gradient` sweeps the potential once for all and `nac`
//!   takes its one-electron terms from there.
//!
//! Each is a gpu0 step with no lock: the two products are formed or
//! copied on the host, into the `Output`'s heap copies, then staged in the
//! step's pinned scratch and uploaded to gpu0.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `density.npy` and `energy_weighted_density.npy`, D and W, each
//! `n_ao × n_ao` in Fortran order, written from the host copies by the
//! generic write. The generic load reads them into the host copies in
//! place of the method's work, and the step uploads them as a run does.
//! The other passes' D and W are in no file: a load copies them from
//! `DfGradient<Casscf>`, as a run does.

use std::marker::PhantomData;

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::flow::{Step, StepStreams, upload};

use crate::bus::{Dims, MainBus, Shared};
use crate::files::{File, HostArray};
use crate::steps::GPU0;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::casscf::CasscfStep;
use crate::steps::ccsd::CcsdStep;
use crate::steps::mp2::Mp2Step;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::scf::ScfStep;

mod casscf;
mod ccsd;
mod mp2;
mod scf;

/// A method a property step is generic over (`docs/derivatives.md`, "The
/// property steps"): a unit struct, one a method table.
pub trait Method: Copy + Send + Sync + 'static {
    /// The `NAME` of the method's energy step, which is the run's method
    /// (`Config::method`) where its table tops the config's: the
    /// registry plans this method's instantiation of a property's steps
    /// in such a run.
    const ENERGY: &'static str;
}

/// The SCF, closed-shell DF-RHF.
#[derive(Clone, Copy)]
pub struct Scf;

/// DF-MP2.
#[derive(Clone, Copy)]
pub struct Mp2;

/// DF-CCSD.
#[derive(Clone, Copy)]
pub struct Ccsd;

/// The DF-CASSCF, whose impls NEVPT2's gradient takes behind
/// `nevpt2_response` (`docs/derivatives.md`, "One registry row an
/// instantiation").
#[derive(Clone, Copy)]
pub struct Casscf;

/// NEVPT2, for what it implements apart from the CASSCF's rows: its
/// coupling, `Nac<Nevpt2>` (`docs/derivatives.md`, "The property steps").
#[derive(Clone, Copy)]
pub struct Nevpt2;

/// CASPT2, for what it implements apart from the CASSCF's rows: its
/// coupling, `Nac<Caspt2>` (`docs/derivatives.md`, "The property steps").
#[derive(Clone, Copy)]
pub struct Caspt2;

impl Method for Scf {
    const ENERGY: &'static str = <ScfStep as Step<MainBus>>::NAME;
}

impl Method for Mp2 {
    const ENERGY: &'static str = <Mp2Step as Step<MainBus>>::NAME;
}

impl Method for Ccsd {
    const ENERGY: &'static str = <CcsdStep as Step<MainBus>>::NAME;
}

impl Method for Casscf {
    const ENERGY: &'static str = <CasscfStep as Step<MainBus>>::NAME;
}

impl Method for Nevpt2 {
    const ENERGY: &'static str = <Nevpt2Step as Step<MainBus>>::NAME;
}

impl Method for Caspt2 {
    const ENERGY: &'static str = <Caspt2Step as Step<MainBus>>::NAME;
}

/// The `densities` step of method `M`, one impl a method.
#[derive(Clone, Copy)]
pub struct Densities<M>(pub PhantomData<M>);

/// D and W, `n_ao²` each, column-major, on the host and on gpu0.
pub struct DensitiesOutput {
    d: HeapBuf<f64>,
    w: HeapBuf<f64>,
    d_gpu0: DeviceBuf<f64>,
    w_gpu0: DeviceBuf<f64>,
    coupling: HeapBuf<f64>,
}

impl DensitiesOutput {
    /// D, the method's density, on the host.
    #[must_use]
    pub fn d(&self) -> &[f64] {
        &self.d
    }

    /// W, the method's energy-weighted density, on the host.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w
    }

    /// The CASSCF's passes' D and W on the host past the first, `(D, W)`
    /// a pass: the other QD states' of `[gradient] roots`, then with
    /// `[gradient]` beside a multistate coupling its passes'; none
    /// otherwise.
    pub fn coupling(&self) -> impl Iterator<Item = (&[f64], &[f64])> {
        let len = self.d.len();
        (self.coupling.chunks_exact(2 * len.max(1))).map(move |pass| pass.split_at(len))
    }

    /// D on gpu0.
    #[must_use]
    pub fn d_gpu0(&self) -> &DeviceBuf<f64> {
        &self.d_gpu0
    }

    /// W on gpu0.
    #[must_use]
    pub fn w_gpu0(&self) -> &DeviceBuf<f64> {
        &self.w_gpu0
    }
}

/// The two files, D's then W's.
const FILES: [&str; 2] = ["density.npy", "energy_weighted_density.npy"];

/// The pinned staging of the two uploads, one layout for `mem_budget`'s
/// declaration and the upload's carving: D's span, then W's.
fn staging(n: usize) -> (Layout, [Span<f64>; 2]) {
    let mut l = Layout::new();
    let spans = [l.span(n * n), l.span(n * n)];
    (l, spans)
}

/// Every method's `Output`: D and W on the heap and on gpu0, and the
/// pinned staging of their uploads.
fn budget_of(shared: &Shared, budget: &Budget<'_>) -> DensitiesOutput {
    let n = shared.dims.n_ao;
    budget.scratch(GPU0, Kind::Pinned, staging(n).0.bytes());
    DensitiesOutput {
        d: budget.heap(n * n),
        w: budget.heap(n * n),
        d_gpu0: budget.device(GPU0, n * n),
        w_gpu0: budget.device(GPU0, n * n),
        coupling: budget.heap(0),
    }
}

/// The host copies, filled, staged and uploaded to gpu0.
///
/// # Errors
/// [`upload`]'s.
fn upload_both(
    out: &mut DensitiesOutput,
    shared: &Shared,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let [d, w] = staging(shared.dims.n_ao).1;
    let mut staged = scratch.pinned(GPU0, d);
    staged.copy_from_slice(&out.d);
    upload(streams, std::slice::from_mut(&mut out.d_gpu0), staged)?;
    let mut staged = scratch.pinned(GPU0, w);
    staged.copy_from_slice(&out.w);
    upload(streams, std::slice::from_mut(&mut out.w_gpu0), staged)
}

/// The two files (the module doc's "Its files"), each in Fortran order.
fn files_of(dims: &Dims) -> Vec<File<DensitiesOutput>> {
    let shape = Vec::from([dims.n_ao, dims.n_ao]);
    let arrays: [HostArray<DensitiesOutput>; 2] =
        [(|o| &o.d, |o| &mut o.d), (|o| &o.w, |o| &mut o.w)];
    (FILES.into_iter().zip(arrays))
        .map(|(file, access)| File::host(file, shape.clone(), false, access))
        .collect()
}
