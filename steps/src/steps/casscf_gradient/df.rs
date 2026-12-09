//! `casscf_df_gradient` (`docs/casscf_gradient.md`, "Steps"): at the
//! CASSCF's solution, the active-space integrals, the root's RDMs and its
//! generalized Fock on gpu0, then [`fb_mcscf::gradient::build`]'s D, W,
//! store, pairs and one [`EriManager::gradient_stores`] pass.
//!
//! **Its files** (the parent module's "Their files"), off by default:
//! `casscf_three_center_gradient.npy`, `n_atom × 3`;
//! `casscf_metric_weight.npy`, W_PQ, `n_aux × n_aux`; and
//! `casscf_densities.npy`, D then W, `2 × n_ao × n_ao`, what
//! `casscf_gradient` contracts the one-electron derivatives with.
//!
//! [`EriManager`]: crate::EriManager

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager, GradientInto};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

use super::tenants::{layout, space_of};

/// The `casscf_df_gradient` step: all-GPU under the manager's lock and
/// every GPU's, reading the manager, H and the CASSCF's solution.
#[derive(Clone, Copy)]
pub struct CasscfDfGradientStep;

/// The CASSCF gradient's two-electron pass and its one-electron densities
/// on the host (`docs/casscf_gradient.md`, "The gradient"), at the
/// functional of the root, `E_1(γ, Γ)`:
///
/// ```text
/// D = D_c + D_a      W = C sym(F) Cᵀ
/// Σ Γ_P,mn d(mn|P)/dR,   W_PQ = Wᴷ + Wᴶ
/// ```
///
/// the store and the Coulomb pairs [`fb_mcscf::gradient`]'s, its store
/// and partner, `n_aux × n_occ × n_occ` each, charged on the heap.
pub struct CasscfDfGradientOutput {
    three_center: HeapSlab<f64>,
    w_pq: HeapSlab<f64>,
    /// D at `[0, n_ao²)`, W at `[n_ao², 2 n_ao²)`.
    densities: HeapSlab<f64>,
    store: HeapSlab<f64>,
    partner: HeapSlab<f64>,
    /// The active space's strings on gpu0, α then β.
    sets: (StringSet, StringSet),
    strings: (DeviceStringSet, DeviceStringSet),
    /// [`EriManager::active_space`]'s scratch, which it takes as a buffer.
    work: DeviceBuf<u8>,
}

impl CasscfDfGradientOutput {
    /// `Σ Γ_P,mn d(mn|P)/dR`, the pass's three-center term.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// W_PQ, `n_aux × n_aux`, which the metric's derivative contracts.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w_pq
    }

    /// D, `n_ao × n_ao`, the one-electron density `D_c + D_a`.
    #[must_use]
    pub fn d(&self) -> &[f64] {
        &self.densities[..self.densities.len() / 2]
    }

    /// W, `n_ao × n_ao`, the energy-weighted density `C sym(F) Cᵀ`.
    #[must_use]
    pub fn energy_weighted(&self) -> &[f64] {
        &self.densities[self.densities.len() / 2..]
    }
}

/// The three-center term's file, `n_atom × 3`.
const THREE_CENTER: &str = "casscf_three_center_gradient.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT: &str = "casscf_metric_weight.npy";
/// D and W's file, `2 × n_ao × n_ao`.
const DENSITIES: &str = "casscf_densities.npy";

impl Step<MainBus> for CasscfDfGradientStep {
    const NAME: &'static str = "casscf_df_gradient";
    type Output = CasscfDfGradientOutput;
    type Reads = (EriStep, CoreHamiltonianStep, CasscfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfDfGradientOutput> {
        &bus.casscf_df_gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer: the active-space integrals'
    /// ([`EriManager::active_space_least`]), the Fock's pass of two
    /// densities over the occupied orbitals ([`EriManager::jk_least`]) and
    /// the gradient's transform, fitted Coulomb vector, fit and pass two at
    /// its `n_occ × n_occ` store ([`gradient::least`]).
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let (Ok((space, _)), Some(aux)) = (space_of(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let o = space.n_core + space.n_act;
        let (device, pinned) = [
            EriManager::active_space_least(d, (d.n_ao, space.n_act), eri.ring),
            EriManager::jk_least(d, (Some(o), 1), (2, eri.ring)),
            gradient::least(d, aux, o, gpus),
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// On the heap the terms, W_PQ, D and W, the store and its partner;
    /// on gpu0 the strings and [`EriManager::active_space`]'s scratch.
    /// Its scratch on gpu0 (the `tenants` module's layout), the manager's tenants
    /// on every other GPU ([`gradient::Spans::others`]), and the files'
    /// staging; the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first.
    /// `InvalidConfig` with no `[eri]`, and `[casscf]`'s refusals.
    /// `Unsupported`: [`gradient::fits`]'s, a basis past the derivative
    /// kernels and a set `[eri] mem_per_gpu` under its calls' least,
    /// naming the key; the store and its partner past the host cap.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfDfGradientOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let (space, sets) = space_of(shared)?;
        let dims = &shared.dims;
        let (n, q, o) = (dims.n_ao, dims.eri.n_aux, space.n_core + space.n_act);
        let eri = shared.options::<EriStep>();
        gradient::fits(&dims.eri, aux, o, budget.gpus(), eri.mem_per_gpu)?;
        let len = q.checked_mul(o).and_then(|len| len.checked_mul(o));
        let bytes = len.and_then(|len| len.checked_mul(2 * size_of::<f64>()));
        let Some(len) = len.filter(|_| bytes.is_some_and(|b| b as u64 <= shared.host_cap)) else {
            return Err(Error::unsupported(format!(
                "[casscf]: the gradient's store and its partner, {q} aux functions × {o} \
                 occupied orbitals squared each, pass the host cap's {} bytes; there is no \
                 disk-backed store",
                shared.host_cap
            )));
        };
        let t = layout(dims, &space, &sets)?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        let (device, pinned) = t.body.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let strings = (
            DeviceStringSet::new(budget, GPU0, &sets.0),
            DeviceStringSet::new(budget, GPU0, &sets.1),
        );
        Ok(CasscfDfGradientOutput {
            three_center: budget.heap(3 * dims.n_atom),
            w_pq: budget.heap(q * q),
            densities: budget.heap(2 * n * n),
            store: budget.heap(len),
            partner: budget.heap(len),
            work: budget.device(
                GPU0,
                EriManager::active_space_scratch(&dims.eri, (n, space.n_act)),
            ),
            sets,
            strings,
        })
    }

    /// At the CASSCF's canonical C and its root's CI vector: the
    /// active-space integrals ([`EriManager::active_space`]), γ and Γ
    /// ([`rdm::rdm12`]), the generalized Fock ([`fock::build`]), then γ
    /// and Γ read to the host and [`gradient::build`] at ω = 1, D and W
    /// read back; its scopes `integrals` and `pass`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, and the manager calls'.
    #[allow(
        clippy::too_many_lines,
        reason = "the solution's pieces, then the pass"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    fn compute(
        out: &mut CasscfDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (space, _) = space_of(shared)?;
        let t = layout(dims, &space, &out.sets)?;
        let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
        let m = n;
        let dim = out.sets.0.count() * out.sets.1.count();
        let count = Pairs::new(m, nc, a)?.count();
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let eri = view.read(EriStep);
        let manager = eri.fitted()?;
        let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));

        let integrals = scope!(info, "integrals");
        {
            let stream = held.gpu(GPU0).stream();
            // Each copy is dropped: its host end is a tenant of the lease,
            // and what reads it is on the same stream.
            let staging = scratch.pinned(GPU0, t.h_strings.0);
            drop(out.strings.0.upload(stream, &out.sets.0, staging)?);
            let staging = scratch.pinned(GPU0, t.h_strings.1);
            drop(out.strings.1.upload(stream, &out.sets.1, staging)?);
        }
        let (mut h_eff, mut eri_act) = (scratch.device(GPU0, t.h_eff), scratch.device(GPU0, t.eri));
        let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut h_eff, 0, a * a),
            eri: part_mut(&mut eri_act, 0, a.pow(4)),
            ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
            papa: part_mut(&mut papa, 0, m * m * a * a),
        };
        let mut slab = scratch.pinned(GPU0, t.h_slab);
        let e_core = manager.active_space(
            &dims.eri,
            &shared.basis,
            held,
            (h, c, m),
            (nc, a),
            shared.e_nuc,
            (&mut out.work, &mut slab),
            &mut into,
        )?;
        let (mut gamma, mut gamma2) = (
            scratch.device(GPU0, t.gamma),
            scratch.device(GPU0, t.gamma2),
        );
        rdm::rdm12(
            held.gpu(GPU0),
            (&out.strings.0, &out.strings.1),
            CiLayout::Full,
            &[1.0],
            &part(casscf.vectors(), 0, dim),
            &mut gamma,
            &mut gamma2,
            &mut scratch.device(GPU0, t.rdm),
        )?;
        let [inactive, active, generalized, g_packed] = t.matrices;
        let mut generalized = scratch.device(GPU0, generalized);
        {
            let (mut inactive, mut active) =
                (scratch.device(GPU0, inactive), scratch.device(GPU0, active));
            let mut g_packed = scratch.device(GPU0, g_packed);
            let mut matrices = Matrices {
                inactive: part_mut(&mut inactive, 0, m * m),
                active: part_mut(&mut active, 0, m * m),
                generalized: part_mut(&mut generalized, 0, m * m),
                gradient: part_mut(&mut g_packed, 0, count),
            };
            fock::build(
                manager,
                (&dims.eri, &shared.basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, &into),
                (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
                (
                    &mut scratch.device(GPU0, t.fock),
                    scratch.pinned(GPU0, t.h_energy),
                ),
                &mut matrices,
            )?;
        }
        // γ and Γ on the host, which the store is built from.
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(scratch.pinned(GPU0, t.h_gamma), &gamma)?
            .join(on.download(scratch.pinned(GPU0, t.h_gamma2), &gamma2)?)?;
        let (h_gamma, h_gamma2) = turn_read!(reads)?;
        drop(integrals);

        let pass = scope!(info, "pass");
        let (mut d, mut w) = (scratch.device(GPU0, t.d), scratch.device(GPU0, t.w));
        gradient::build(
            manager,
            (&dims.eri, (&shared.basis, aux)),
            held,
            (scratch, t.body),
            (c, m),
            (nc, a),
            (&h_gamma, &h_gamma2, 1.0),
            part(&generalized, 0, m * m),
            (&mut out.store, &mut out.partner),
            (&mut d, &mut w),
            GradientInto {
                three_center: &mut out.three_center,
                w: &mut out.w_pq,
                exchange: None,
            },
        )?;
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(scratch.pinned(GPU0, t.h_d), &d)?
            .join(on.download(scratch.pinned(GPU0, t.h_w), &w)?)?;
        let (h_d, h_w) = turn_read!(reads)?;
        let (to_d, to_w) = out.densities.split_at_mut(n * n);
        to_d.copy_from_slice(&h_d);
        to_w.copy_from_slice(&h_w);
        drop(pass);
        Ok(())
    }

    fn load(
        out: &mut CasscfDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `casscf_three_center_gradient.npy`, `casscf_metric_weight.npy` and
/// `casscf_densities.npy` (the module doc's "Its files").
impl Entry for CasscfDfGradientStep {
    type Options = crate::StepTable;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CasscfDfGradientOutput>> {
        let (n, q) = (dims.n_ao, dims.eri.n_aux);
        let three_center: HostArray<CasscfDfGradientOutput> =
            (|out| &out.three_center, |out| &mut out.three_center);
        let w: HostArray<CasscfDfGradientOutput> = (|out| &out.w_pq, |out| &mut out.w_pq);
        let densities: HostArray<CasscfDfGradientOutput> =
            (|out| &out.densities, |out| &mut out.densities);
        Vec::from([
            File::host(
                THREE_CENTER,
                Vec::from([dims.n_atom, 3]),
                true,
                three_center,
            ),
            File::host(METRIC_WEIGHT, Vec::from([q, q]), false, w),
            File::host(DENSITIES, Vec::from([n, n, 2]), false, densities),
        ])
    }
}
