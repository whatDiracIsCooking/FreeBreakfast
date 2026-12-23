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
//! `casscf_cubic_response`'s point). Each root's three passes have their
//! own scratch on gpu0, root 1's past root 0's, since a lease carves a
//! byte once; the host ends a body leaves for its k = 3 are one root's,
//! reused by the next. At most two roots, as `df_hessian`'s path terms at
//! a root's one-hot weights take.

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::df_cubic::ResponseSpans;
use fb_mcscf::df_cubic::{K3Inputs, k3, k3_least, response_least};
use fb_mcscf::df_hessian::{self, BodyInputs, BodyOut, BodySpans, HessianStacks};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{derivative, exy, gradient, hessian_explicit, sa_terms};

use super::df_cubic::Tenants;
use super::df_cubic::{FromStore, tenants};
use super::response::{
    At, Averaged, InputSpans, PointSpans, atoms as response_atoms, groups, pack, past,
};
use super::{Average, average};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::casscf::hessian::{
    TERMS, atoms as hessian_atoms, every_first, hessian_least, stack_columns,
};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The step.
#[derive(Clone, Copy)]
pub struct CasscfCubicRootsStep;

/// Each root's D_xyz E_s at z = 0 on the host, `(3 n_atom)³` a root at
/// `(x 3 n_atom + y) 3 n_atom + z` past root s's `s (3 n_atom)³`,
/// hartree/bohr³, and the atoms a run of the `df_hessian` body's walk
/// and of the response's walks took.
pub struct CasscfCubicRootsOutput {
    de_xyz: HeapBuf<f64>,
    atoms: (usize, usize),
}

impl CasscfCubicRootsOutput {
    /// Every root's D_xyz E_s, root s's `(3 n_atom)³` at `s (3 n_atom)³`.
    #[must_use]
    pub fn de_xyz(&self) -> &[f64] {
        &self.de_xyz
    }

    /// The atoms a run of the body's walk took, then of the response's.
    #[must_use]
    pub fn atoms(&self) -> (usize, usize) {
        self.atoms
    }
}

/// One root's host ends past the three passes' scratch, pinned, held from
/// its `df_hessian` body to its k = 3: F\[I^(x)\] and the right-hand
/// sides' orbital and CI stacks, the Hamiltonian's, the field's
/// connection, the pieces, W_PQ, D and W, the store and its partner; and
/// the groups k = 2, 1 and 0, which the response adds into; and the root's
/// one-hot weights.
struct Carry {
    stacks: [Span<f64>; 3],
    hamiltonian: Span<f64>,
    field_connection: Span<f64>,
    pieces: Span<f64>,
    w_pq: Span<f64>,
    densities: Span<f64>,
    store: [Span<f64>; 2],
    groups: [Span<f64>; 3],
    one_hot: Span<f64>,
}

/// A root's regions on gpu0, each pass's past the one before: the
/// state-specific `df_hessian` body's, k = 3's with root s's strings, γ
/// and Γ, and the response's with its point and host inputs.
struct RootSpans {
    body: BodySpans,
    third: Tenants,
    response: (ResponseSpans, PointSpans, InputSpans),
}

/// The roots the step takes: `df_hessian`'s path terms at a root's
/// one-hot weights, which eq. dw's scalars read, refuse more.
const MOST_ROOTS: usize = 2;

/// The step's layouts on gpu0 at `average`, laid a root at a time: [`Carry`]
/// first, which every root reuses, then each root's [`RootSpans`] past the
/// root before, since a lease carves a byte once; the `(body, response)`
/// runs of atoms.
struct Laying<'a> {
    shared: &'a Shared,
    space: (&'a Space, &'a Sets),
    average: &'a Average,
    layouts: (Layout, Layout),
    atoms: (usize, usize),
}

impl<'a> Laying<'a> {
    /// The layouts with [`Carry`] laid, and the carry.
    ///
    /// # Errors
    /// [`Pairs::new`]'s.
    fn new(
        shared: &'a Shared,
        (space, sets): (&'a Space, &'a Sets),
        average: &'a Average,
    ) -> Result<(Laying<'a>, Carry)> {
        let dims = &shared.dims;
        let (n, q, n3) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        let (nc, a) = (space.n_core, space.n_act);
        let mut pinned = Layout::new();
        let nx = stack_columns(dims.n_atom);
        let count = Pairs::new(n, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let store = q * (nc + a).pow(2);
        let carry = Carry {
            stacks: [nx * n * n, nx * count, nx * dim].map(|l| pinned.span(l)),
            hamiltonian: pinned.span(nx),
            field_connection: pinned.span(DIPOLE * n3),
            pieces: pinned.span(TERMS.len() * n3 * n3),
            w_pq: pinned.span(q * q),
            densities: pinned.span(2 * n * n),
            store: [store; 2].map(|l| pinned.span(l)),
            groups: [(); 3].map(|()| pinned.span(n3.pow(3))),
            one_hot: pinned.span(average.weights.len()),
        };
        let atoms = (
            hessian_atoms(shared),
            response_atoms(shared, (space, sets), Some(average)),
        );
        let laying = Laying {
            shared,
            space: (space, sets),
            average,
            layouts: (Layout::new(), pinned),
            atoms,
        };
        Ok((laying, carry))
    }

    /// Root `s`'s [`RootSpans`], past every root laid before.
    ///
    /// # Errors
    /// [`BodySpans::new`]'s, [`tenants`]' and [`past`]'.
    fn root(&mut self, s: usize) -> Result<RootSpans> {
        let (shared, (space, sets)) = (self.shared, self.space);
        let dims = &shared.dims;
        let (device, pinned) = (&mut self.layouts.0, &mut self.layouts.1);
        let body = BodySpans::new(
            (&mut *device, &mut *pinned),
            (&dims.eri, dims.n_atom),
            (space.n_core, space.n_act),
            sets,
            self.atoms.0,
            (&[1.0], false),
        )?;
        let third = tenants(shared, (space, sets), None, (&mut *device, &mut *pinned))?;
        let at = Average {
            root: s,
            ..self.average.clone()
        };
        let layouts = (&mut *device, &mut *pinned);
        let response = past(shared, (space, sets), self.atoms.1, &at, layouts)?;
        Ok(RootSpans {
            body,
            third,
            response,
        })
    }

    /// The `(device, pinned)` bytes on gpu0 laid so far.
    fn bytes(&self) -> (usize, usize) {
        (self.layouts.0.bytes(), self.layouts.1.bytes())
    }
}

/// The root's strings.
type Sets = (fb_ci::strings::StringSet, fb_ci::strings::StringSet);

/// The run's [`Average`] at dynamic weights, `converged` as
/// [`average`] takes them.
///
/// # Errors
/// [`average`]'s, and `Unsupported` for one root or fixed weights, for
/// which eq. dw has no per-root sum.
fn dynamic(shared: &Shared, converged: Option<&[f64]>) -> Result<Average> {
    match average(shared, converged)? {
        Some(s) if s.dynamic.is_some() && s.weights.len() > MOST_ROOTS => {
            Err(Error::unsupported(format!(
                "the {} step at [casscf] nroots = {}: a root's path terms at its one-hot \
                 weights take at most {MOST_ROOTS} roots",
                <CasscfCubicRootsStep as Step<MainBus>>::NAME,
                s.weights.len()
            )))
        }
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
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfCubicRootsOutput> {
        &bus.casscf_cubic_roots
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The `df_hessian` body's least ([`hessian_least`]), k = 3's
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

    /// Every root's D_xyz E_s on the heap, `nroots (3 n_atom)³` doubles;
    /// on gpu0 every root's three passes' scratch, one past another, and
    /// one root's host ends past them ([`Carry`]), on every other GPU the
    /// passes' resident scratch; the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first; for one
    /// root, fixed weights or more than two roots; for a multiplicity above 1, a basis past the
    /// cubic or the derivative kernels, and the passes' refusals of a set
    /// `[eri] mem_per_gpu` under a call's least, naming the key.
    /// `InvalidConfig` with no `[eri]` and `[casscf]`'s refusals.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfCubicRootsOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let average = dynamic(shared, None)?;
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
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
            for o in [t.body.others(), t.third.k3.others(), t.response.0.others()] {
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
        let x = 3 * dims.n_atom;
        Ok(CasscfCubicRootsOutput {
            de_xyz: budget.heap(average.weights.len() * x * x * x),
            atoms: laying.atoms,
        })
    }

    /// At the CASSCF's C and converged weights, root by root: the
    /// state-specific body at root s (its scope `body`), root s's γ and Γ
    /// on gpu0 read back and k = 3 at the body's store (`k3`), then k = 2,
    /// 1 and 0 at root s's one-hot weights beside the average over λ^x
    /// at z = z^x = 0 (`response`), their sum root s's D_xyz E_s. The
    /// scopes are each root's.
    ///
    /// # Errors
    /// An enqueue's, a launch's, a copy's or a read's failure, and the
    /// three bodies'; before any device work [`average`]'s refusals of the
    /// converged weights (`Numerical` for one under the floor, naming the
    /// root and β; `Unsupported` for two alike, naming the pair).
    #[allow(
        clippy::too_many_lines,
        reason = "the three passes a root, each its inputs off the bus"
    )]
    fn compute(
        out: &mut CasscfCubicRootsOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (space, sets) = space_of(shared)?;
        let (casscf, core) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let average = dynamic(shared, Some(casscf.weights()))?;
        let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
        let manager = eri.fitted()?;
        let store = view.read(HessianShellStep);
        let response = view.read(CasscfHessianResponseStep);
        let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
        let (m, nc, a) = (n, space.n_core, space.n_act);
        let (r, n3) = (average.weights.len(), 3 * n_atom);
        let dim = sets.0.count() * sets.1.count();
        let count = Pairs::new(m, nc, a)?.count();
        let (mut laying, carry) = Laying::new(shared, (&space, &sets), &average)?;
        let atoms = laying.atoms;
        let pin = |span| scratch.pinned(GPU0, span);
        let [mut fock, mut rhs_o, mut rhs_c] = carry.stacks.map(pin);
        let (mut hamiltonian, mut field_connection) =
            (pin(carry.hamiltonian), pin(carry.field_connection));
        let (mut pieces, mut w_pq, mut densities) =
            (pin(carry.pieces), pin(carry.w_pq), pin(carry.densities));
        let [mut h_store, mut partner] = carry.store.map(pin);
        let [mut e2, mut e1, mut e0] = carry.groups.map(pin);
        let first = FromStore {
            shared,
            aux,
            store: &store,
            charges: (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule)),
        };
        let (h, c) = (part(core.h(), 0, n * n), part(casscf.c(), 0, n * m));
        let metric_0 = part(&metric.gpus()[GPU0], 0, q * q);
        let pool = shared.host_pool();
        let (l_o, l_c, l_t) = response.lambda();
        let mut one_hot = pin(carry.one_hot);
        for (s, slab) in out.de_xyz.chunks_exact_mut(n3.pow(3)).enumerate() {
            let RootSpans {
                body: body_spans,
                third: t,
                response: (body, point, inputs),
            } = laying.root(s)?;
            let vector = part(casscf.vectors(), s * dim, dim);
            {
                let _body = scope!(info, "body");
                let input = BodyInputs {
                    basis: (&shared.basis, aux),
                    molecule: &shared.molecule,
                    space: (nc, a),
                    sets: &sets,
                    most: atoms.0,
                    h_c: (h, c),
                    roots: (vector, &[1.0], &casscf.energies()[s..=s]),
                    e_nuc: shared.e_nuc,
                    origin: ORIGIN,
                    metric: metric_0,
                    one_hot: &[1.0],
                    dynamic: false,
                    z: None,
                    mix: None,
                };
                let into = BodyOut {
                    stacks: HessianStacks {
                        fock: &mut fock,
                        rhs_orbital: &mut rhs_o,
                        rhs_ci: &mut rhs_c,
                        rhs_theta: &mut [],
                        hamiltonian: &mut hamiltonian,
                        root_rhs: [&mut [], &mut [], &mut []],
                        roots: [&mut [], &mut [], &mut [], &mut []],
                        n_roots: 1,
                        walked: false,
                        z_g_x: &mut [],
                        energy_x: &mut [],
                        field_connection: &mut field_connection,
                    },
                    terms: &mut pieces,
                    w_pq: &mut w_pq,
                    densities: &mut densities,
                    store: (&mut h_store, &mut partner),
                };
                df_hessian::body(
                    manager,
                    (&dims.eri, n_atom),
                    held,
                    (body_spans, scratch),
                    (pool, &first),
                    &input,
                    into,
                )?;
            }
            {
                let _k3 = scope!(info, "k3");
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
                    &vector,
                    &mut gamma,
                    &mut gamma2,
                    &mut scratch.device(GPU0, t.rdm),
                )?;
                let stream = held.gpu(GPU0).stream();
                let reads = stream
                    .download(scratch.pinned(GPU0, t.h_gamma), &gamma)?
                    .join(stream.download(scratch.pinned(GPU0, t.h_gamma2), &gamma2)?)?;
                let (h_gamma, h_gamma2) = turn_read!(reads)?;
                let input = K3Inputs {
                    basis: (&shared.basis, aux),
                    molecule: &shared.molecule,
                    h_c: (h, c),
                    metric: metric_0,
                    rdms: (&h_gamma, &h_gamma2, 1.0),
                    store: (&h_store, &partner),
                    w_pq: &w_pq,
                    densities: &densities,
                    fock_x: &fock[..n3 * m * m],
                };
                k3(
                    manager,
                    &dims.eri,
                    held,
                    (t.k3, scratch),
                    (pool, &first),
                    &input,
                    slab,
                )?;
            }
            let _response = scope!(info, "response");
            let theta = average.slots();
            let mut host_m1 = scratch.pinned(GPU0, inputs.host_m1);
            let [mut s_x, mut h_x, mut v_x] = inputs.first.map(|s| scratch.pinned(GPU0, s));
            every_first(
                shared,
                aux,
                &store,
                (&mut host_m1, &mut s_x, &mut h_x, &mut v_x),
            );
            let columns = (&l_o[..n3 * count], &l_c[..n3 * dim * r], &l_t[..n3 * theta]);
            let mut lambda = scratch.pinned(GPU0, inputs.lambda);
            pack(&mut lambda, columns, n3);
            let [mut z, _, _] = inputs.z.map(|s| scratch.pinned(GPU0, s));
            let mut zx = scratch.pinned(GPU0, inputs.zx);
            z.fill(0.0);
            zx.fill(0.0);
            one_hot.fill(0.0);
            one_hot[s] = 1.0;
            let at = At {
                aux,
                reads: (&casscf, &core, &metric, manager),
                space: (&space, &sets),
                one_hot: &one_hot,
                first: (host_m1, &s_x, &h_x),
                lambda: &lambda,
                averaged: Some(Averaged {
                    weights: &average.weights,
                    z: &z,
                    zx: &zx,
                    block: None,
                }),
            };
            for group in [&mut e2, &mut e1, &mut e0] {
                group.fill(0.0);
            }
            groups(
                shared,
                held,
                (body, point, scratch),
                at,
                [&mut e2, &mut e1, &mut e0],
            )?;
            for (i, to) in slab.iter_mut().enumerate() {
                *to += e2[i] + e1[i] + e0[i];
            }
        }
        Ok(())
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
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// No files: the per-root sums are `cubic`'s to record.
impl Entry for CasscfCubicRootsStep {
    type Options = crate::StepTable;

    fn files(_: &Config, _: &Dims) -> Vec<File<CasscfCubicRootsOutput>> {
        Vec::new()
    }
}
