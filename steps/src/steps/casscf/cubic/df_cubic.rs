//! `DfCubic<Casscf>`, the CASSCF's `df_cubic`, an impl of its own beside
//! the SCF's (`docs/casscf_cubic.md`, "Steps"): the group k = 3, eq. exyz
//! at the root's density `𝔡_I = (γ, Γ, 1)` less the moved term, on every
//! GPU under the manager's lock. The body is [`fb_mcscf::df_cubic::k3`],
//! over `DfHessian<Casscf>`'s store, its partner, W_PQ, D, W and F^\[x\],
//! and `hessian_shell`'s first derivatives; this step forms the root's γ
//! and Γ on gpu0 for it and is its wrapper. At a state average's root it
//! is [`fb_mcscf::df_cubic::k3_averaged`] at the relaxed density
//! `𝔡_I + 𝔡_z`, z's share formed from `casscf_response`'s z by
//! [`fb_mcscf::df_cubic::k3_average`]; at dynamic weights z is the mix's
//! and the weights the converged ones, root I's share of T_I. Beside
//! `[nevpt2]` (`docs/nevpt2_cubic.md`, "Steps") it is the same path at the
//! Lagrangian's relaxed density, `nevpt2_response`'s (Z, {z_r}, Θ; ζ) in
//! `casscf_response`'s place: `𝔡_I + 𝔡_Z` at one root of weight 1, at a QD
//! state `Σ_r ρ_r 𝔡_r + 𝔡_Z + 𝔡_ζ`, ρ the mix `df_hessian`'s F^\[x\] is at.
//!
//! **Its file**, off by default under `[df_cubic]`: `casscf_df_cubic_e3.npy`,
//! the group, `(3 n_atom)³` in C order as held (`docs/step_files.md`, "Files").

use std::marker::PhantomData;

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::df_cubic::{K3Inputs, k3, k3_least};
#[cfg(doc)]
use fb_mcscf::df_cubic::{k3_average, k3_averaged};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::cubes::cube_files;
use crate::steps::densities::{Casscf, Method};
use crate::steps::df_cubic::{DfCubic, DfCubicOutput};
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

mod averaged;
mod tenants;
use averaged::{Reads, Spans, averaged};
use tenants::relaxed;
pub(super) use tenants::{FromStore, Tenants, tenants};

/// The step's file (the module doc's "Its file").
const FILE: &str = "casscf_df_cubic_e3.npy";

impl Step<MainBus> for DfCubic<Casscf> {
    const NAME: &'static str = "df_cubic";
    type Output = DfCubicOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        DfHessian<Casscf>,
        Option<CasscfResponseStep>,
        Option<Nevpt2ResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<DfCubicOutput> {
        &bus.df_cubic
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer, [`k3_least`].
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let (Ok((space, _)), Some(aux)) = (space_of(shared), &shared.aux) else {
            return;
        };
        let d = &shared.dims;
        let orbitals = (d.n_ao, space.n_core, space.n_act);
        let (device, pinned) = k3_least(&d.eri, aux, orbitals, gpus);
        on.bytes(EriStep, device, pinned);
    }

    /// The group on the heap, `(3 n_atom)³` doubles; its scratch on gpu0
    /// ([`K3Spans`](fb_mcscf::df_cubic::K3Spans)' and the root's RDMs past it), the passes' resident
    /// scratch on every other GPU ([`K3Spans::others`](fb_mcscf::df_cubic::K3Spans::others)), and the file's
    /// staging; the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first; beside
    /// every method but `[nevpt2]` for a multiplicity above 1
    /// (`docs/casscf_cubic.md`, "Closed and open shells"); for a basis past
    /// the cubic or the derivative kernels
    /// ([`EriManager::cubic_reach`], [`EriManager::derivatives_reach`]).
    /// `InvalidConfig` with no `[eri]` and `[casscf]`'s refusals.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfCubicOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta && !shared.config.written::<crate::Nevpt2Step>() {
            return Err(Error::unsupported(format!(
                "the {} step takes a singlet CASSCF, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        let average = relaxed(shared, None)?;
        EriManager::cubic_reach(&dims.eri)?;
        EriManager::derivatives_reach(&dims.eri)?;
        let (space, sets) = space_of(shared)?;
        let t = tenants(
            shared,
            (&space, &sets),
            average.as_ref(),
            (&mut Layout::new(), &mut Layout::new()),
        )?;
        budget.scratch(GPU0, Kind::Device, t.bytes.0);
        budget.scratch(GPU0, Kind::Pinned, t.bytes.1);
        let (device, pinned) = t.k3.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let empty = || budget.heap(0);
        Ok(DfCubicOutput {
            e3: [empty(), empty()],
            e2: [empty(), empty()],
            e1: [empty(), empty()],
            k3: budget.heap((3 * dims.n_atom).pow(3)),
            width: dims.n_atom,
        })
    }

    /// At the CASSCF's C and root: γ and Γ on gpu0
    /// ([`rdm12`](fb_ci::rdm::rdm12)), read to the host; then [`k3`] over
    /// `DfHessian<Casscf>`'s products and `hessian_shell`'s M¹, S^x and
    /// h^x (built here past its host cap), into the group. Its scopes
    /// `rdms` and `k3`. At a state average's root, z's share by
    /// [`k3_average`] from `casscf_response`'s z (its scope `z's share`),
    /// then [`k3_averaged`] at root I's γ and Γ, the Hessian's F\[I^(x)\]
    /// root I's; at a QD state at ρ's γ and Γ, the Hessian's F\[I^(x)\] ρ's.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure, and [`k3`]'s; at
    /// dynamic weights, before any device work, `df_hessian`'s refusals of
    /// the converged weights (`Numerical` for one under the floor, naming
    /// the root and β; `Unsupported` for two alike, naming the pair) and
    /// `Unsupported` where `df_hessian` walked the roots one at a time,
    /// keeping no root I's own F^\[x\].
    fn compute(
        out: &mut DfCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (space, sets) = space_of(shared)?;
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let average = relaxed(shared, Some(casscf.weights()))?;
        let t = tenants(
            shared,
            (&space, &sets),
            average.as_ref(),
            (&mut Layout::new(), &mut Layout::new()),
        )?;
        let (n, q) = (dims.n_ao, dims.eri.n_aux);
        let (m, n3) = (n, 3 * dims.n_atom);
        let dim = sets.0.count() * sets.1.count();
        let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
        let manager = eri.fitted()?;
        let hessian = view.read(DfHessian::<Casscf>(PhantomData));
        let store = view.read(HessianShellStep);

        let rdms = scope!(info, "rdms");
        let strings = (t.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
        let on = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let first = FromStore {
            shared,
            aux,
            store: &store,
            charges: (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule)),
        };
        let (h_c, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
        if let (Some(s), Some(former)) = (&average, t.former) {
            drop(rdms);
            let at = Reads {
                shared,
                aux,
                manager,
                space: &space,
                average: s,
                h_c,
                c,
                metric: part(&metric.gpus()[GPU0], 0, q * q),
                sets: on,
                vectors: casscf.vectors(),
                dim,
                first: &first,
                hessian: &hessian,
            };
            let spans = Spans {
                k3: t.k3,
                former,
                z: t.z,
                host: [t.h_gamma, t.h_gamma2],
                share: t.share,
                kappa: t.kappa,
                rdms: [t.gamma, t.gamma2, t.rdm],
            };
            return averaged(&at, view, held, scratch, spans, &mut out.k3);
        }
        let (mut gamma, mut gamma2) = (
            scratch.device(GPU0, t.gamma),
            scratch.device(GPU0, t.gamma2),
        );
        rdm::rdm12(
            held.gpu(GPU0),
            on,
            CiLayout::Full,
            &[1.0],
            &part(casscf.vectors(), 0, dim),
            &mut gamma,
            &mut gamma2,
            &mut scratch.device(GPU0, t.rdm),
        )?;
        let stream = held.gpu(GPU0).stream();
        let reads = stream
            .download(scratch.pinned(GPU0, t.h_gamma), &gamma)?
            .join(stream.download(scratch.pinned(GPU0, t.h_gamma2), &gamma2)?)?;
        let (h_gamma, h_gamma2) = turn_read!(reads)?;
        drop(rdms);

        let _k3 = scope!(info, "k3");
        let input = K3Inputs {
            basis: (&shared.basis, aux),
            molecule: &shared.molecule,
            h_c: (h_c, c),
            metric: part(&metric.gpus()[GPU0], 0, q * q),
            rdms: (&h_gamma, &h_gamma2, 1.0),
            store: (&hessian.store, &hessian.partner),
            w_pq: hessian.w(),
            densities: &hessian.densities,
            fock_x: &hessian.fock()[..n3 * m * m],
        };
        k3(
            manager,
            &dims.eri,
            held,
            (t.k3, scratch),
            (shared.host_pool(), &first),
            &input,
            0..n3,
            &mut out.k3,
        )
    }

    fn load(
        out: &mut DfCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &DfCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The module doc's "Its file", and the group's largest element.
impl Entry for DfCubic<Casscf> {
    type Options = crate::StepTable;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    fn files(_: &Config, dims: &Dims) -> Vec<File<DfCubicOutput>> {
        let group: HostArray<DfCubicOutput> = (|o| &o.k3, |o| &mut o.k3);
        cube_files(dims, [(FILE, group)])
    }

    fn lines(out: &DfCubicOutput, _: &Shared) -> Vec<String> {
        let largest = max_abs(out.k3());
        Vec::from([format!(
            "{}: k = 3 at the root's density, max |E3| = {largest:.6e} hartree/bohr³",
            <Self as Step<MainBus>>::NAME
        )])
    }
}
