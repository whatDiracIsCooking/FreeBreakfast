//! `casscf_cubic_roots` (`docs/casscf_cubic.md`, "Dynamic weights"):
//! each root's D_xyz E_s at z = 0, the third derivative of its own energy
//! along the average's path, which eq. dw sums beside root I's term. On
//! gpu0 under the manager's lock and every GPU's, a root at a time: the
//! state-specific `df_hessian` body at root s alone, weight 1 over its CI
//! vector ([`fb_mcscf::df_hessian::body`]), which `DfHessian<Casscf>` at
//! dynamic weights keeps for no root; the group k = 3 at that body's store
//! and root s's γ and Γ ([`fb_mcscf::df_cubic::k3`]); then k = 2, 1 and
//! 0 at root s's one-hot weights beside the converged average, over
//! `casscf_hessian_response`'s λ^x at z = z^x = 0
//! ([`fb_mcscf::df_cubic::response_averaged`], through
//! `casscf_cubic_response`'s point). Then root s's scalars eq. dw's
//! products read: D_xy E_s, a_{s,xy} and a_{s,x} through its path
//! (`path`'s, [`fb_mcscf::df_hessian::root_path`]), and D_x E_s and a_s
//! on the host. Each root's passes have their own scratch on gpu0, root
//! 1's past root 0's, since a lease carves a byte once; the host ends a
//! body leaves for its k = 3 and its path are one root's, reused by the
//! next. Beside a QD `[nevpt2]` the path is at its Lagrangian's z, z^x = 0
//! (`docs/nevpt2_cubic.md`, "Dynamic weights"): Y = [Λ, 0], a_{s,x}
//! `casscf_hessian_response`'s z·D_x g_s and a_s `nevpt2_response`'s.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::df_cubic::{k3_least, response_least};
use fb_mcscf::{derivative, exy, gradient, hessian_explicit, sa_terms};

use super::response::CasscfCubicResponseStep;
use super::{Average, average};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::casscf::hessian::hessian_least;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

mod body;
mod path;
mod spans;
use spans::Laying;

/// The step.
#[derive(Clone, Copy)]
pub struct CasscfCubicRootsStep;

/// Holds each root's third derivative D_xyz E_s at z = 0 on the host.
///
/// It is `(3 n_atom)³` a root at `(x 3 n_atom + y) 3 n_atom + z` past root
/// s's `s (3 n_atom)³`, hartree/bohr³. Beside it are each root's scalars eq.
/// dw's products read, and the atoms a run of the `df_hessian` body's walk
/// and of the response's walks took.
pub struct CasscfCubicRootsOutput {
    de_xyz: HeapBuf<f64>,
    de_x: HeapBuf<f64>,
    de_xy: HeapBuf<f64>,
    a: HeapBuf<f64>,
    a_x: HeapBuf<f64>,
    a_xy: HeapBuf<f64>,
    atoms: (usize, usize),
}

impl CasscfCubicRootsOutput {
    /// Every root's D_xyz E_s, root s's `(3 n_atom)³` at `s (3 n_atom)³`.
    #[must_use]
    pub fn de_xyz(&self) -> &[f64] {
        &self.de_xyz
    }

    /// Every root's D_x E_s = E_s^(x) + V_nn^x + g_s·λ^x at `s + R x`, R
    /// the roots, hartree/bohr.
    #[must_use]
    pub fn de_x(&self) -> &[f64] {
        &self.de_x
    }

    /// Every root's D_xy E_s at `s + R (x + 3 n_atom y)`, hartree/bohr².
    #[must_use]
    pub fn de_xy(&self) -> &[f64] {
        &self.de_xy
    }

    /// Every root's a_s = z·g_s, z the mix's, beside a QD `[nevpt2]` the
    /// Lagrangian's.
    #[must_use]
    pub fn a(&self) -> &[f64] {
        &self.a
    }

    /// Every root's a_{s,x} = D_x a_s + z^x·g_s at `s + R x`.
    #[must_use]
    pub fn a_x(&self) -> &[f64] {
        &self.a_x
    }

    /// Every root's a_{s,xy} at `s + R (x + 3 n_atom y)`.
    #[must_use]
    pub fn a_xy(&self) -> &[f64] {
        &self.a_xy
    }

    /// The atoms a run of the body's walk took, then of the response's.
    #[must_use]
    pub fn atoms(&self) -> (usize, usize) {
        self.atoms
    }
}

/// The run's [`Average`] at dynamic weights, `converged` as
/// [`average`] takes them.
///
/// # Errors
/// [`average`]'s, and `Unsupported` for one root or fixed weights, for
/// which eq. dw has no per-root sum.
fn dynamic(shared: &Shared, converged: Option<&[f64]>) -> Result<Average> {
    match average(shared, converged)? {
        Some(s) if s.dynamic.is_some() => Ok(s),
        _ => Err(Error::unsupported(format!(
            "the {} step is eq. dw's per-root sum, of a state average at [casscf] \
             dynamic_weights_beta alone",
            <CasscfCubicRootsStep as Step<MainBus>>::NAME
        ))),
    }
}

impl Step<MainBus> for CasscfCubicRootsStep {
    const NAME: &'static str = "casscf_cubic_roots";
    type Output = CasscfCubicRootsOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        CasscfHessianResponseStep,
        DfHessian<Casscf>,
        Option<CasscfResponseStep>,
        Option<CasscfCubicResponseStep>,
        Option<Nevpt2ResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfCubicRootsOutput> {
        &bus.casscf_cubic_roots
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The `df_hessian` body's least (`hessian_least`), k = 3's
    /// ([`k3_least`]), the response's ([`response_least`]) and its
    /// point's active-space integrals'.
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let (Ok((space, _)), Some(aux), Some(body)) =
            (space_of(shared), &shared.aux, hessian_least(shared, gpus))
        else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let orbitals = (d.n_ao, space.n_core, space.n_act);
        let calls = [
            body,
            k3_least(d, aux, orbitals, gpus),
            response_least(d, aux, orbitals, gpus),
            EriManager::active_space_least(d, (d.n_ao, space.n_act), eri.ring),
        ];
        let (device, pinned) = calls
            .iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// Every root's D_xyz E_s and scalars on the heap, `nroots (3 n_atom)³`
    /// doubles and less; on gpu0 every root's passes' scratch, one past another, and
    /// one root's host ends past them (`Carry`), on every other GPU the
    /// passes' resident scratch; the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first; for one
    /// root or fixed weights; beside every method but
    /// `[nevpt2]` for a multiplicity above 1 (`docs/casscf_cubic.md`,
    /// "Closed and open shells"); for a basis past the cubic or the
    /// derivative kernels, and the passes' refusals of a set
    /// `[eri] mem_per_gpu` under a call's least, naming the key.
    /// `InvalidConfig` with no `[eri]` and `[casscf]`'s refusals.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfCubicRootsOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        if shared.options::<CasscfCubicResponseStep>().load {
            return Err(Error::config(format!(
                "[casscf_cubic_response] load = true: the {} step reads z^x and its products \
                 with each root's gradient, which no file holds; remove the key",
                Self::NAME
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let average = dynamic(shared, None)?;
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta && !shared.config.written::<crate::Nevpt2Step>() {
            return Err(Error::unsupported(format!(
                "the {} step takes a singlet CASSCF, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        EriManager::cubic_reach(&dims.eri)?;
        EriManager::derivatives_reach(&dims.eri)?;
        let (space, sets) = space_of(shared)?;
        let (n, nc, a) = (dims.n_ao, space.n_core, space.n_act);
        let limit = shared.options::<EriStep>().mem_per_gpu;
        derivative::fits(&dims.eri, aux, (n, nc, a), limit)?;
        sa_terms::fits(&dims.eri, aux, n, limit)?;
        exy::fits(&dims.eri, n, limit)?;
        hessian_explicit::fits(&dims.eri, aux, (nc, a), budget.gpus(), limit)?;
        gradient::fits(&dims.eri, aux, nc + a, budget.gpus(), limit)?;
        let (mut laying, _) = Laying::new(shared, (&space, &sets), &average)?;
        let mut others = (0, 0);
        for s in 0..average.weights.len() {
            let t = laying.root(s)?;
            let path = t.path.0.others();
            for o in [
                t.body.others(),
                t.third.k3.others(),
                t.response.0.others(),
                path,
            ] {
                others = (others.0.max(o.0), others.1.max(o.1));
            }
        }
        let bytes = laying.bytes();
        budget.scratch(GPU0, Kind::Device, bytes.0);
        budget.scratch(GPU0, Kind::Pinned, bytes.1);
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, others.0);
            budget.scratch(gpu, Kind::Pinned, others.1);
        }
        lock_eri_and_every_gpu(budget);
        let (x, r) = (3 * dims.n_atom, average.weights.len());
        Ok(CasscfCubicRootsOutput {
            de_xyz: budget.heap(r * x * x * x),
            de_x: budget.heap(r * x),
            de_xy: budget.heap(r * x * x),
            a: budget.heap(r),
            a_x: budget.heap(r * x),
            a_xy: budget.heap(r * x * x),
            atoms: laying.atoms,
        })
    }

    /// At the CASSCF's C and converged weights, root by root: the
    /// state-specific body at root s (its scope `body`), root s's γ and Γ
    /// on gpu0 read back and k = 3 at the body's store (`k3`), then k = 2,
    /// 1 and 0 at root s's one-hot weights beside the average over λ^x
    /// at z = z^x = 0 (`response`), their sum root s's D_xyz E_s; then
    /// the body at e_s with the mix's z (`path body`) and root s's terms
    /// over [Λ, Z^x] (`path`), summed with E_xy on the host; beside a QD
    /// `[nevpt2]` at its Lagrangian's z over [Λ, 0]. The scopes are each
    /// root's.
    ///
    /// # Errors
    /// An enqueue's, a launch's, a copy's or a read's failure, and the
    /// three bodies'; before any device work `average`'s refusals of the
    /// converged weights (`Numerical` for one under the floor, naming the
    /// root and β; `Unsupported` for two alike, naming the pair);
    /// `InvalidConfig` with a plan holding neither the CASSCF's z and z^x
    /// nor a QD `nevpt2_response`.
    fn compute(
        out: &mut CasscfCubicRootsOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body::compute(out, view, held, scratch)
    }

    fn load(
        out: &mut CasscfCubicRootsOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfCubicRootsOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// No files, so no load: the per-root sums are `cubic`'s to record.
impl Entry for CasscfCubicRootsStep {
    type Options = crate::StepTable;

    fn files(_: &Config, _: &Dims) -> Vec<File<CasscfCubicRootsOutput>> {
        Vec::new()
    }
}
