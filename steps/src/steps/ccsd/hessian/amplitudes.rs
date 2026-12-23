//! The DF-CCSD Hessian's amplitudes' step (`docs/ccsd_hessian.md`,
//! "Steps", "The first-order quantities"): `ccsd_hessian_amplitudes`, the
//! loop over batches of atoms from the first-order blocks to t^x. This
//! module is private, so rustdoc publishes no page for this header; the
//! spec is on [`CcsdHessianAmplitudesStep`]'s page.
//!
//! It requests `hessian_response`'s whole stacks at the CPHF's ceiling of
//! 1e-10 ([`REQUEST`]) and demands the derivative transform's least of
//! the `eri` step. No config plans it yet: `[ccsd]` with `[hessian]` is
//! refused until its sum lands.
//!
//! **Its file** (`docs/step_files.md`, "Files"), off by default:
//! `ccsd_hessian_amplitudes.json`, the solves' `iterations` and worst
//! `update` and the batch's `atoms`. t^x is in no file, so a load is
//! refused at setup until the step's rows are formed
//! ([`CcsdHessianAmplitudesTable`]).

use fb_cc::eom::solve::{Phases, Work};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, read_back};
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::{Cut, cut_of};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::ResponseRequest;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

mod body;
mod cut;
pub(crate) mod options;

use cut::{layout, sizing};
use options::CcsdHessianAmplitudesTable;

/// The step's record.
const RECORD: &str = "ccsd_hessian_amplitudes.json";

/// What the step requests of `hessian_response`: the whole stacks, U's
/// frozen-active block among them, and the CPHF's tolerance at most 1e-10
/// where `[scf.response] tolerance` is not set: the form is first order in
/// the CPHF's residual, 3.1e-3 τ an element at a residual of norm τ on
/// every column (`docs/ccsd_hessian.md`, "The bars"), 3e-13 hartree/bohr²
/// here.
pub(crate) const REQUEST: ResponseRequest = ResponseRequest {
    stacks: true,
    first_order: false,
    tolerance: Some(1e-10),
};

/// The `ccsd_hessian_amplitudes` step: all-GPU under the manager's lock,
/// reading the manager, the SCF, its core Hamiltonian, the MO store, the
/// amplitudes, `hessian_shell`'s M¹ and `hessian_response`'s U and whole
/// stacks.
///
/// With x a nuclear coordinate `3 A + k`, U^x the orbitals' first-order
/// response over every orbital pair (`docs/mp2_hessian.md`, "The
/// first-order response", the frozen-active block
/// `hessian_response`'s), h and B the core Hamiltonian and the MO store
/// in the SCF's orbitals, the step forms for each coordinate
///
/// ```text
/// B^x = B^[x] + U^xᵀ B + B U^x        B^[x] the half gauge's, every MO pair
/// h^x = h^[x] + U^xᵀ h + h U^x        h^[x] = Cᵀ (T^x + V^x) C
/// ξ^x                                 Ω's tangent in (h^x, B^x) at t
/// A t^x = −ξ^x                        A EOM's right sigma at t
/// ```
///
/// (`docs/ccsd_hessian.md`, "Conventions", "The first-order
/// quantities"), B^x packed in the MO store's `[oo, vo, vv]` layouts.
/// One sigma over every GPU ([`Sigma`](fb_cc::eom::solve::Sigma)) is started once at the converged
/// amplitudes and serves every coordinate's ξ^x ([`Sigma::xi`](fb_cc::eom::solve::Sigma::xi)) and its
/// solve ([`fb_cc::ccsd::hessian::amplitudes::solve`]), a column at a time to
/// `[ccsd_hessian_amplitudes] tolerance`.
///
/// **A batch of atoms at a time**, s of them, `3 s` coordinates: the
/// widest whose first-order blocks on gpu0, `3 s n_aux n_mo²` doubles,
/// leave the solve its least within `[ccsd] mem_per_gpu`, the sigma's
/// phases cut from the rest. For each batch:
///
/// 1. `B^[x]`, [`EriManager::transform_derivative`] over the batch's
///    atoms at C on both sides, carried to the host, and T^x + V^x on the
///    host pool;
/// 2. for each coordinate, U^x from the stacks, h^x and the rotation of
///    B, a row Q of the store at a time, on the host;
/// 3. ξ^x on every GPU, down, and t^x's solve, kept on the host.
///
/// Nothing of `3 n_atom × n_aux n_mo²` is held (`docs/ccsd_hessian.md`,
/// "What it holds").
#[derive(Clone, Copy)]
pub struct CcsdHessianAmplitudesStep;

/// t^x of every coordinate on the host, and the loop's working slabs.
pub struct CcsdHessianAmplitudesOutput {
    /// t^x, a column a coordinate.
    t_x: HeapBuf<f64>,
    /// ξ^x of a coordinate.
    xi: HeapBuf<f64>,
    /// A batch's `B^[x]`, `3 s n_aux n_mo²`, the transform's layout.
    fixed: HeapBuf<f64>,
    /// A coordinate's B^x in the store's three layouts.
    first: [HeapBuf<f64>; 3],
    /// A batch's T^x, then `T^x + V^x`; and its V^x: `3 s n_ao²` each.
    one: [HeapBuf<f64>; 2],
    /// U^x, h, h^x, a row of B and its product with U^x: `n_mo²` each.
    squares: [HeapBuf<f64>; 5],
    /// The sigma's host buffers.
    work: Work,
    cut: Cut,
    phases: Phases,
    atoms: usize,
    iterations: usize,
    update: f64,
}

impl CcsdHessianAmplitudesOutput {
    /// t^x, `(o² v² + o v) × 3 n_atom` column-major: column x
    /// `[t2^x, t1^x]` in the amplitudes' layout, `t2^x[i, j, a, b]` then
    /// `t1^x[i, a]`, each row-major over the active occupied orbitals and
    /// the virtuals, in the SCF's orbitals' gauge.
    #[must_use]
    pub fn t_x(&self) -> &[f64] {
        &self.t_x
    }

    /// The atoms a batch.
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }

    /// The most iterations a coordinate's solve took and the largest of
    /// their last updates' largest elements.
    #[must_use]
    pub fn convergence(&self) -> (usize, f64) {
        (self.iterations, self.update)
    }

    /// `ccsd_hessian_amplitudes.json` (the module doc's "Its file").
    fn record(&self) -> Value {
        json!({
            "iterations": self.iterations,
            "update": self.update,
            "atoms": self.atoms,
        })
    }

    /// The fields of the record a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them.
    fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<CcsdHessianAmplitudesStep, _>(RECORD, record)?;
        (self.iterations, self.update) = (r.iterations, r.update);
        Ok(())
    }
}

/// The fields of the record a load reads.
#[derive(Deserialize)]
struct Record {
    iterations: usize,
    update: f64,
}

impl Step<MainBus> for CcsdHessianAmplitudesStep {
    const NAME: &'static str = "ccsd_hessian_amplitudes";
    /// The ring stream each phase of the sigma stages and lands its blocks
    /// on.
    const STREAMS: usize = 1;
    type Output = CcsdHessianAmplitudesOutput;
    type Reads = (
        EriStep,
        ScfStep,
        CoreHamiltonianStep,
        MoStoreStep,
        CcsdStep,
        HessianShellStep,
        HessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdHessianAmplitudesOutput> {
        &bus.ccsd_hessian_amplitudes
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The derivative transform's least of the ERI buffer at C on both
    /// sides, and of `hessian_response` its whole stacks and a tighter
    /// tolerance (`REQUEST`).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some(aux), Ok(())) = (&shared.aux, EriManager::derivatives_reach(&d.eri)) else {
            return;
        };
        let (device, pinned) =
            EriManager::transform_derivative_least(&d.eri, aux, (d.n_ao, d.n_ao));
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, REQUEST);
    }

    /// The batch and the sigma's phases from `[ccsd] mem_per_gpu`
    /// (`sizing`). On every GPU the sigma's tenants; on gpu0 beside them
    /// the solve's, ξ^x's column, the batch's `B^[x]`, M¹ and their host
    /// ends with h's, then the transform's records. On the heap t^x, `3
    /// n_atom (o² v² + o v)` doubles, a batch's `B^[x]`, `3 s n_aux
    /// n_mo²`, and its T^x and V^x, a coordinate's B^x in the store's
    /// layouts and ξ^x, five `n_mo²` squares and the sigma's host buffers.
    /// The manager's lock and every GPU's.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`, and for a set `[ccsd] mem_per_gpu`
    /// under one atom's spans and the solve's least. `Unsupported`: a
    /// basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu`
    /// under the transform's least batch
    /// ([`EriManager::transform_derivative_fits`]); dimensions past the
    /// 32-bit extents; the heap past the host cap, naming its bytes and
    /// the cap's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdHessianAmplitudesOutput> {
        let dims = &shared.dims;
        let aux = aux_basis::<Self>(shared)?;
        let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
        EriManager::derivatives_reach(&dims.eri)?;
        let eri = shared.options::<EriStep>();
        EriManager::transform_derivative_fits(&dims.eri, aux, (n, n), eri.mem_per_gpu)?;
        let cut = cut_of(shared)?;
        let (s, phases) = sizing(shared, &cut)?;
        let space = shared.options::<CcsdStep>().diis_space;
        let (l, _) = layout(&cut, &phases, space, (q, n, s));
        let t = &l.tenants;
        let past = (t.device.bytes(), t.pinned.bytes());
        let records = EriManager::transform_derivative_scratch(&dims.eri, past);
        for gpu in 0..budget.gpus() {
            let (device, pinned) = if gpu == GPU0 {
                records
            } else {
                (t.device_common, t.pinned_common)
            };
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let [oo, vo, vv, _] = EriManager::mo_store_lens(q, (dims.n_beta, n - dims.n_beta))
            .ok_or_else(|| {
                Error::unsupported(format!(
                    "the {} step's MO store is past a usize",
                    Self::NAME
                ))
            })?;
        let store = [oo, vo, vv];
        let lens = Work::lens(&cut, &phases);
        let column = cut.column();
        let words = [
            3 * n_atom * column,
            column,
            3 * s * q * n * n,
            store.iter().sum(),
            6 * s * n * n,
            5 * n * n,
            lens.iter().sum(),
        ]
        .iter()
        .try_fold(0_usize, |sum, len| sum.checked_add(*len));
        let bytes = words.and_then(|w| w.checked_mul(size_of::<f64>()));
        if !bytes.is_some_and(|b| b as u64 <= shared.host_cap) {
            return Err(Error::unsupported(format!(
                "the {} step's t^x and host buffers take {} bytes of the host heap, past the \
                 host cap's {}",
                Self::NAME,
                bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
                shared.host_cap
            )));
        }
        Ok(CcsdHessianAmplitudesOutput {
            t_x: budget.heap(3 * n_atom * column),
            xi: budget.heap(column),
            fixed: budget.heap(3 * s * q * n * n),
            first: store.map(|len| budget.heap(len)),
            one: [budget.heap(3 * s * n * n), budget.heap(3 * s * n * n)],
            squares: [(); 5].map(|()| budget.heap(n * n)),
            work: Work::budget(lens, budget),
            cut,
            phases,
            atoms: s,
            iterations: 0,
            update: 0.0,
        })
    }

    /// The loop of the struct's doc.
    ///
    /// # Errors
    /// The manager's, a phase's, a copy's or a DIIS step's failure;
    /// `MaxIterationsExceeded` for a coordinate's solve past
    /// `[ccsd_hessian_amplitudes] max_iterations`, naming the coordinate;
    /// `InvalidConfig` with no `[eri]` or a GPU with no ring stream.
    fn compute(
        out: &mut CcsdHessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body::compute(out, view, held, streams, scratch)
    }

    fn load(
        out: &mut CcsdHessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CcsdHessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The record (the module doc's "Its file"). Its report: the batch and
/// the solves' end.
impl Entry for CcsdHessianAmplitudesStep {
    type Options = CcsdHessianAmplitudesTable;

    fn files(_: &Config, _: &Dims) -> Vec<File<CcsdHessianAmplitudesOutput>> {
        Vec::from([File::<CcsdHessianAmplitudesOutput>::record(
            RECORD,
            |out, _| out.record(),
            |out, _, record| out.read(record),
        )])
    }

    fn lines(out: &CcsdHessianAmplitudesOutput, shared: &Shared) -> Vec<String> {
        Vec::from([format!(
            "ccsd_hessian_amplitudes: batches of {} of {} atoms; the first-order amplitudes in \
             at most {} iterations (max |dt| = {:.1e})",
            out.atoms, shared.dims.n_atom, out.iterations, out.update
        )])
    }
}
