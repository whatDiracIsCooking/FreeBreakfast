//! `DfCubic<Casscf>`, the CASSCF's `df_cubic`, an impl of its own beside
//! the SCF's (`docs/casscf_cubic.md`, "Steps"): the group k = 3, eq. exyz
//! at the root's density `𝔡_I = (γ, Γ, 1)` less the moved term, on every
//! GPU under the manager's lock. The body is [`fb_mcscf::df_cubic::k3`],
//! over `DfHessian<Casscf>`'s store, its partner, W_PQ, D, W and F^\[x\],
//! and `hessian_shell`'s first derivatives; this step forms the root's γ
//! and Γ on gpu0 for it and is its wrapper.
//!
//! **Its file**, off by default under `[df_cubic]`:
//! `casscf_df_cubic_e3.npy`, the group, `(3 n_atom)³` in C order as held
//! (`docs/step_files.md`, "Files").

use std::marker::PhantomData;
use std::ops::Range;

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_mcscf::df_cubic::{K3Inputs, K3Spans, k3, k3_least};
use fb_mcscf::df_hessian::FirstDerivatives;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::cubes::cube_files;
use crate::steps::densities::{Casscf, Method};
use crate::steps::df_cubic::{DfCubic, DfCubicOutput};
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::{HessianShellOutput, HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The step's file (the module doc's "Its file").
const FILE: &str = "casscf_df_cubic_e3.npy";

/// The step's scratch on gpu0: [`K3Spans`]' first, then the root's
/// strings, γ, Γ and the RDMs' work on the device and γ's and Γ's host
/// ends.
struct Tenants {
    k3: K3Spans,
    strings: StringSpans,
    gamma: Span<f64>,
    gamma2: Span<f64>,
    rdm: Span<f64>,
    h_gamma: Span<f64>,
    h_gamma2: Span<f64>,
    bytes: (usize, usize),
}

/// [`Tenants`] at the space and its strings, the walk a run of every atom:
/// a narrower run holds no less, k = 3's every-coordinate S^x and W^z
/// being its largest tenants.
///
/// # Errors
/// [`K3Spans::new`]'s.
fn tenants(shared: &Shared, space: &Space, sets: &(StringSet, StringSet)) -> Result<Tenants> {
    let dims = &shared.dims;
    let (n, nc, a) = (dims.n_ao, space.n_core, space.n_act);
    let dim = sets.0.count() * sets.1.count();
    let k3 = K3Spans::new((&dims.eri, dims.n_atom), (n, nc, a), sets, dims.n_atom)?;
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(k3.bytes().0);
    let _: Span<u8> = pinned.span(k3.bytes().1);
    let strings = StringSpans::new(&mut device, &mut pinned, sets, true);
    let mut t = Tenants {
        k3,
        strings,
        gamma: device.span(a * a),
        gamma2: device.span(a.pow(4)),
        rdm: device.span(rdm::scratch_len(a, dim)),
        h_gamma: pinned.span(a * a),
        h_gamma2: pinned.span(a.pow(4)),
        bytes: (0, 0),
    };
    t.bytes = (device.bytes(), pinned.bytes());
    Ok(t)
}

/// The host's first derivatives from `hessian_shell`'s store, or built
/// past its host cap (`charges` given), as [`k3`] reads them.
struct FromStore<'a> {
    shared: &'a Shared,
    aux: &'a BasisSet,
    store: &'a HessianShellOutput,
    charges: Option<Vec<PointCharge>>,
}

impl FirstDerivatives for FromStore<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        let atoms = 0..self.shared.dims.n_atom;
        metric_first_gather(self.aux, self.store.metric_first(), m1);
        match self.charges {
            Some(_) => overlap_derivative_into(&self.shared.basis, atoms, s_x),
            None => (self.store.layout()).gather_invariant(self.store.overlap_first(), atoms, s_x),
        }
    }

    fn core(&self, atoms: &Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let basis = &self.shared.basis;
        match &self.charges {
            Some(charges) => {
                kinetic_derivative_into(basis, atoms.clone(), hx);
                potential_en_derivative_into(basis, charges, atoms.clone(), vx);
            }
            None => {
                let layout = self.store.layout();
                layout.gather_invariant(self.store.kinetic_first(), atoms.clone(), hx);
                layout.gather_potential_en(self.store.potential_first(), atoms.clone(), vx);
            }
        }
        hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
    }
}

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
    /// ([`K3Spans`]' and the root's RDMs past it), the passes' resident
    /// scratch on every other GPU ([`K3Spans::others`]), and the file's
    /// staging; the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first; for a
    /// multiplicity above 1, for a `[casscf]` of more than one root, and
    /// for a basis past the cubic or the derivative kernels
    /// ([`EriManager::cubic_reach`], [`EriManager::derivatives_reach`]).
    /// `InvalidConfig` with no `[eri]` and `[casscf]`'s refusals.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfCubicOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step takes a singlet CASSCF, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        let roots = shared.options::<CasscfStep>().nroots;
        if roots > 1 {
            return Err(Error::unsupported(format!(
                "the {} step takes one root's cubic, not [casscf] nroots = {roots}'s",
                Self::NAME
            )));
        }
        EriManager::cubic_reach(&dims.eri)?;
        EriManager::derivatives_reach(&dims.eri)?;
        let (space, sets) = space_of(shared)?;
        let t = tenants(shared, &space, &sets)?;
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
    /// `rdms` and `k3`.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure, and [`k3`]'s.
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
        let t = tenants(shared, &space, &sets)?;
        let (n, q) = (dims.n_ao, dims.eri.n_aux);
        let (m, n3) = (n, 3 * dims.n_atom);
        let dim = sets.0.count() * sets.1.count();
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
        let manager = eri.fitted()?;
        let hessian = view.read(DfHessian::<Casscf>(PhantomData));
        let store = view.read(HessianShellStep);

        let rdms = scope!(info, "rdms");
        let strings = (t.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
        let on = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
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
        let first = FromStore {
            shared,
            aux,
            store: &store,
            charges: (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule)),
        };
        let input = K3Inputs {
            basis: (&shared.basis, aux),
            molecule: &shared.molecule,
            h_c: (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m)),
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
        scratch: &Lease<'_>,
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
        let largest = out.k3().iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        Vec::from([format!(
            "{}: k = 3 at the root's density, max |E3| = {largest:.6e} hartree/bohr³",
            <Self as Step<MainBus>>::NAME
        )])
    }
}
