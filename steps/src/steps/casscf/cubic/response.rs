//! `casscf_cubic_response` (`docs/casscf_cubic.md`, "Steps"), one root's:
//! the groups k = 2, 1 and 0 of the state-specific cubic, each `(3
//! n_atom)³` in hartree/bohr³ at `(x 3 n_atom + y) 3 n_atom + z`, by
//! [`fb_mcscf::df_cubic::response`]. On gpu0 under the manager's lock and
//! every GPU's, the J/K and the derivative walks through the manager on
//! every GPU.
//!
//! The body is the method crate's; this step is its wrapper: the root's
//! point at the CASSCF's orbitals (the active-space integrals, the root's
//! γ and Γ, F^I, F^A and F), M¹, S^x and h^x from `hessian_shell`'s store,
//! and `casscf_hessian_response`'s λ^x laid out a column a coordinate, the
//! packed pairs and then the root's CI part. The walks' runs of atoms are
//! the widest whose scratch is within `[eri] mem_per_gpu` (unset, the
//! manager's default), one atom when none is.
//!
//! At a state average's root at fixed weights (`docs/casscf_cubic.md`,
//! "A state average's root") it first solves z^x, 3 n_atom more columns
//! of the Hessian's block solve on the same operator, each column's
//! unreduced residual under `[casscf] response_tolerance` ([`zx`]); the
//! groups are then [`fb_mcscf::df_cubic::response_averaged`]'s at the
//! root's and the average's points, `casscf_response`'s z and z^x, and
//! at an equal-weight block holding the root the solve's ℍ^x and φ^x
//! for eq. elim. At dynamic weights (`docs/casscf_cubic.md`, "Dynamic
//! weights") z^x is the Woodbury step's on Jᵀ, its right-hand side eq.
//! bdw's, and the groups, at the converged weights and the mix's z, are
//! root I's term T_I's past k = 3; the solve's g_s·λ^x and D_x a_s are
//! kept for each root's scalars.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, each a
//! group `(3 n_atom)³` in C order as held: `casscf_cubic_response_e2.npy`,
//! `casscf_cubic_response_e1.npy` and `casscf_cubic_response_e0.npy`,
//! written under `[casscf_cubic_response] write` and read into the groups
//! by its load, which makes no pass; and at a state average's root
//! `casscf_cubic_response.json`, ‖z‖, z^x's products and residuals and the
//! block's φ and χ, which the load reads too.

mod body;
mod record;
mod zx;

pub(super) use body::{At, Averaged, InputSpans, PointSpans, atoms, groups, pack, past};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::df_cubic::response_least;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{derivative, exy, hessian_explicit, sa_terms};

use super::{Average, average, no_z};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::casscf::hessian::block_pass_least;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::cubes::cube_files;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The step.
#[derive(Clone, Copy)]
pub struct CasscfCubicResponseStep;

/// Holds the groups k = 2, 1 and 0 of the cubic on the host, with what the
/// response found beside them.
///
/// Each group is `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`,
/// hartree/bohr³. Beside them are the atoms a run of the walks took, and at a
/// state average's root z^x, a column a coordinate in λ^x's parts (orbital,
/// CI, Θ), its columns' products and unreduced residuals, ‖z‖, each root's
/// g_s·λ^x and D_x a_s, and beside an eliminated pair the block's φ and χ.
pub struct CasscfCubicResponseOutput {
    e2: HeapBuf<f64>,
    e1: HeapBuf<f64>,
    e0: HeapBuf<f64>,
    atoms: usize,
    zx: [HeapBuf<f64>; 3],
    zx_products: HeapBuf<usize>,
    zx_residuals: HeapBuf<f64>,
    g_lambda: HeapBuf<f64>,
    moved: HeapBuf<f64>,
    z_norm: f64,
    weights_residual: f64,
    phi: Option<f64>,
    chi: Option<f64>,
}

impl CasscfCubicResponseOutput {
    /// k = 2, `Σ_(xy|z) ⟨E^(xy), 𝔡^z⟩` at the first-order densities
    /// (`docs/casscf_cubic.md`, "The state-specific cubic").
    #[must_use]
    pub fn e2(&self) -> &[f64] {
        &self.e2
    }

    /// k = 1, `Σ_(xy|z) λ^x·𝒜_I^z λ^y`.
    #[must_use]
    pub fn e1(&self) -> &[f64] {
        &self.e1
    }

    /// k = 0, `𝒯_I(λ^x, λ^y, λ^z)`.
    #[must_use]
    pub fn e0(&self) -> &[f64] {
        &self.e0
    }

    /// The atoms a run of the walks took (the module doc's).
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }

    /// z^x, a column a coordinate in λ^x's parts, the packed pairs, every
    /// root's CI part and Θ at the rotating pairs; empty for one root, and
    /// in no file: at dynamic weights, where `casscf_cubic_roots` reads it,
    /// the step's load is refused.
    #[must_use]
    pub fn zx(&self) -> [&[f64]; 3] {
        self.zx.each_ref().map(|part| &part[..])
    }

    /// Each root's g_s·λ^x at `s + nroots x`, from z^x's solve; empty for
    /// one root, and in no file, as [`Self::zx`] is.
    #[must_use]
    pub fn g_lambda(&self) -> &[f64] {
        &self.g_lambda
    }

    /// Each root's D_x a_s at `s + nroots x`, a_s = z·g_s's derivative
    /// along the path (`docs/casscf_cubic.md`, "Dynamic weights"), from
    /// z^x's solve; empty for one root, and in no file, as [`Self::zx`] is.
    #[must_use]
    pub fn moved(&self) -> &[f64] {
        &self.moved
    }

    /// z^x's columns' unreduced residuals, empty for one root.
    #[must_use]
    pub fn zx_residuals(&self) -> &[f64] {
        &self.zx_residuals
    }

    /// ‖z‖, the gradient's multiplier's norm, 0 for one root.
    #[must_use]
    pub fn z_norm(&self) -> f64 {
        self.z_norm
    }

    /// At dynamic weights `‖Σ_r (w_r(E) − w_r) g_r‖`, what the weights the
    /// CASSCF held, `w_r`, leave of the orbital gradient at its energies'
    /// own, `w_r(E)` (`docs/casscf_cubic.md`, "The residuals"); 0 at fixed
    /// weights.
    #[must_use]
    pub fn weights_residual(&self) -> f64 {
        self.weights_residual
    }

    /// z^x's columns' products of H̃, empty for one root.
    #[must_use]
    pub fn zx_products(&self) -> &[usize] {
        &self.zx_products
    }

    /// The block's φ, the largest `|φ^x_Is|` (`docs/casscf_cubic.md`,
    /// "The pair bound"), beside an eliminated pair.
    #[must_use]
    pub fn phi(&self) -> Option<f64> {
        self.phi
    }

    /// The block's χ, the largest `|ℍ^xy_Is| / |E_I − E_s|`
    /// (`docs/casscf_cubic.md`, "The pair bound"), 0 with no eliminated
    /// pair holding root I, beside an eliminated pair.
    #[must_use]
    pub fn chi(&self) -> Option<f64> {
        self.chi
    }
}

impl Step<MainBus> for CasscfCubicResponseStep {
    const NAME: &'static str = "casscf_cubic_response";
    type Output = CasscfCubicResponseOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        DfHessian<Casscf>,
        CasscfHessianResponseStep,
        Option<CasscfResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfCubicResponseOutput> {
        &bus.casscf_cubic_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The point's active-space integrals and the Fock's pass of one
    /// density ([`EriManager::active_space_least`]), and the body's
    /// ([`response_least`]); at a state average's root z^x's, H̃'s pass a
    /// block of the Hessian's batch and [`sa_terms::least`].
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let (Ok((space, _)), Some(aux)) = (space_of(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let orbitals = (d.n_ao, space.n_core, space.n_act);
        let averaged = shared.options::<CasscfStep>().nroots > 1;
        let solve = |least: (usize, usize)| if averaged { least } else { (0, 0) };
        let calls = [
            EriManager::active_space_least(d, (d.n_ao, space.n_act), eri.ring),
            response_least(d, aux, orbitals, gpus),
            solve(block_pass_least(
                &shared.dims,
                &space,
                zx::columns(shared),
                eri.ring,
            )),
            solve(sa_terms::least(d, aux, d.n_ao)),
        ];
        let (device, pinned) = calls
            .iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// The three groups on the heap, `(3 n_atom)³` doubles each, and at a
    /// state average's root z^x, `n_param` doubles a coordinate, with its
    /// columns' records; its scratch on gpu0 (the body's layout or z^x's
    /// solve's, the larger, and the point's past it, the module doc's),
    /// the body's on every other GPU, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and the
    /// derivative passes'
    /// refusals (a basis past the derivative kernels and a set `[eri]
    /// mem_per_gpu` under a call's least, naming the key);
    /// `InvalidConfig` with no `[eri]` and `[casscf]`'s refusals.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfCubicResponseOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let average = average(shared, None)?;
        let (space, sets) = space_of(shared)?;
        let dims = &shared.dims;
        let (n, nc, a) = (dims.n_ao, space.n_core, space.n_act);
        let limit = shared.options::<EriStep>().mem_per_gpu;
        derivative::fits(&dims.eri, aux, (n, nc, a), limit)?;
        sa_terms::fits(&dims.eri, aux, n, limit)?;
        exy::fits(&dims.eri, n, limit)?;
        hessian_explicit::fits(&dims.eri, aux, (nc, a), budget.gpus(), limit)?;
        let most = atoms(shared, (&space, &sets), average.as_ref());
        let t = body::spans(shared, (&space, &sets), most, average.as_ref())?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        let (device, pinned) = t.body.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * dims.n_atom;
        // z^x a column a coordinate in λ^x's parts, past one root alone.
        let columns = match &average {
            None => [0; 3],
            Some(s) => {
                let count = Pairs::new(n, nc, a)?.count();
                [
                    count,
                    sets.0.count() * sets.1.count() * s.weights.len(),
                    s.slots(),
                ]
            }
        };
        let solved = if average.is_some() { x } else { 0 };
        let roots = average.as_ref().map_or(0, |s| s.weights.len());
        Ok(CasscfCubicResponseOutput {
            e2: budget.heap(x * x * x),
            e1: budget.heap(x * x * x),
            e0: budget.heap(x * x * x),
            atoms: most,
            zx: columns.map(|rows| budget.heap(x * rows)),
            zx_products: budget.heap(solved),
            zx_residuals: budget.heap(solved),
            g_lambda: budget.heap(solved * roots),
            moved: budget.heap(solved * roots),
            z_norm: 0.0,
            weights_residual: 0.0,
            phi: None,
            chi: None,
        })
    }

    /// At the CASSCF's C: the active-space integrals, the root's γ and Γ,
    /// and F^I, F^A, F and g ([`fb_mcscf::fock::build`]); M¹, S^x and h^x from
    /// `hessian_shell`'s store, or built past its host cap; λ^x a column a
    /// coordinate; then [`fb_mcscf::df_cubic::response`] into the three groups.
    /// At a state average's root z^x first, by
    /// [`fb_mcscf::cubic::response::solve`], at dynamic weights its
    /// Woodbury step at the converged weights, then the average's γ, Γ and
    /// Fock beside the root's, z and z^x a column a coordinate, and
    /// [`fb_mcscf::df_cubic::response_averaged`].
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls', the
    /// solve's as it gave them (an unreduced residual over the tolerance,
    /// `Divergence`; an eliminated pair under 1e-8 hartree apart or mixing
    /// past 1 per bohr, `Numerical`; at dynamic weights a singular
    /// 1 + M W′ᵀ, naming β) and the body's; at dynamic weights first
    /// `df_hessian`'s refusals of the converged weights (`Numerical` for
    /// one under the floor, naming the root and β; `Unsupported` for two
    /// alike, naming the pair).
    fn compute(
        out: &mut CasscfCubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body::compute(out, view, held, scratch)
    }

    fn load(
        out: &mut CasscfCubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfCubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Its groups' files and record (the module doc's "Its files").
impl Entry for CasscfCubicResponseStep {
    type Options = crate::StepTable;

    fn files(config: &Config, dims: &Dims) -> Vec<File<CasscfCubicResponseOutput>> {
        let groups: [(&str, HostArray<CasscfCubicResponseOutput>); 3] = [
            ("casscf_cubic_response_e2.npy", (|o| &o.e2, |o| &mut o.e2)),
            ("casscf_cubic_response_e1.npy", (|o| &o.e1, |o| &mut o.e1)),
            ("casscf_cubic_response_e0.npy", (|o| &o.e0, |o| &mut o.e0)),
        ];
        let mut files = cube_files(dims, groups);
        files.extend((config.options::<CasscfStep>().nroots > 1).then(record::record));
        files
    }

    /// Beside an eliminated pair, the block's φ and χ (`docs/casscf_cubic.md`,
    /// "The pair bound"), NaN where not computed.
    fn lines(out: &CasscfCubicResponseOutput, shared: &Shared) -> Vec<String> {
        let eliminates = average(shared, None).ok().flatten();
        if !eliminates.is_some_and(|s| s.eliminates()) {
            return Vec::new();
        }
        let [phi, chi] = [out.phi, out.chi].map(|v| v.unwrap_or(f64::NAN));
        Vec::from([format!(
            "{}: the block's φ = {phi:.3e} per bohr, χ = {chi:.3e} per bohr²",
            <Self as Step<MainBus>>::NAME
        )])
    }
}
