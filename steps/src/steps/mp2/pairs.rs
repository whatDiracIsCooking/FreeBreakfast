//! The `mp2_pairs` step (`docs/mp2.md`, "Steps"): the [`EriManager`]'s
//! orbital-block transform of B at the SCF's C into the (active occupied,
//! virtual) block, on every GPU, its `Output` B_ia on the host heap.
//!
//! **Their files** (the parent's "Their files"), off by default:
//! `b_occupied_virtual.npy`, B_ia, `n_aux × n_vir × n_occ` in Fortran
//! order, the slab's bytes as they are, `n_occ` the active occupied
//! orbitals; and `mp2_pairs.json`, `aux_batch_width`, the transform's aux
//! batch.
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use serde::Deserialize;
use serde_json::json;

use super::{orbitals, orbitals_of};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Entry, aux_basis, lock_eri_and_every_gpu, log_widths, read_file, read_record, table, write_file,
};
use crate::write::write_json;

/// The `mp2_pairs` step: all-GPU, reading the manager and the SCF.
#[derive(Clone, Copy)]
pub struct Mp2PairsStep;

/// B in the (active occupied, virtual) block on the host heap,
/// `B_Q,ia = (C_occᵀ B_Q C_vir)_ia` at `Q + n_aux (a + n_vir i)`: each
/// occupied orbital's `n_aux × n_vir` matrix one contiguous run, so a
/// block of occupied orbitals is one slice. With it,
/// `(ia|jb) = Σ_Q B_Q,ia B_Q,jb`.
pub struct Mp2PairsOutput {
    b: HeapSlab<f64>,
    width: usize,
}

impl Mp2PairsOutput {
    /// B_ia, `n_aux × n_vir × n_occ` column-major.
    #[must_use]
    pub fn b(&self) -> &[f64] {
        &self.b
    }

    /// The aux batch the transform ran at, in rows of B: a measurement.
    #[must_use]
    pub fn aux_batch_width(&self) -> usize {
        self.width
    }
}

/// `mp2_pairs.json`'s name.
const PAIRS_RECORD: &str = "mp2_pairs.json";
/// B_ia's file, `n_aux × n_vir × n_occ`.
const B_FILE: &str = "b_occupied_virtual.npy";

/// The field of `mp2_pairs.json` a load reads.
#[derive(Deserialize)]
struct PairsRecord {
    aux_batch_width: usize,
}

/// B_ia's shape at `dims` under `config`: `n_aux × n_vir × n_occ`.
fn b_shape(config: &Config, dims: &Dims) -> Vec<usize> {
    let (_, o, v) = orbitals(config, dims).unwrap_or_default();
    Vec::from([dims.eri.n_aux, v, o])
}

/// `mp2_pairs`' files into `output` when it writes, at its end. Nothing
/// with `output` unset.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_pairs_files(out: &Mp2PairsOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(Mp2PairsStep::NAME))
    else {
        return Ok(());
    };
    let shape = b_shape(config, &shared.dims);
    write_file::<Mp2PairsStep>(shared, B_FILE, &shape, &out.b)?;
    write_json(
        &dir.join(PAIRS_RECORD),
        &json!({ "aux_batch_width": out.width }),
    )
}

impl Step<MainBus> for Mp2PairsStep {
    const NAME: &'static str = "mp2_pairs";
    type Output = Mp2PairsOutput;
    type Reads = (EriStep, ScfStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2PairsOutput> {
        &bus.mp2_pairs
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The transform's least batch of the ERI buffer and its staging,
    /// [`EriManager::transform_least`] of the (active occupied, virtual)
    /// blocks: `eri` makes the manager at it. Nothing without `[mp2]` or an
    /// aux basis, which `mem_budget` refuses.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        if let (Some((_, o, v)), Some(_)) = (orbitals(&shared.config, &shared.dims), &shared.aux) {
            let (device, pinned) = EriManager::transform_least(&shared.dims.eri, (o, v));
            on.bytes(EriStep, device, pinned);
        }
    }

    /// B_ia on the heap, charged whole; the manager's lock and every
    /// GPU's, as any reader of the manager. No scratch of its own: the
    /// transform's batches are tenants of the ERI buffer, which the `eri`
    /// step makes at the least this step demands of it.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`, and for an
    /// `mp2_pairs.json` that is not the record. `Unsupported`:
    /// [`EriManager::transform_fits`]'s, a set `[eri] mem_per_gpu` under
    /// the transform's least; and a B_ia past the host cap, naming its
    /// bytes and the cap's, so `--budget-only` says so before the SCF.
    /// There is no disk-backed slab.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2PairsOutput> {
        let (_, o, v) = orbitals_of::<Self>(shared)?;
        aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
        let dims = &shared.dims;
        if shared.config.loads(Self::NAME) {
            read_record::<Self, PairsRecord>(shared, PAIRS_RECORD)?;
        }
        EriManager::transform_fits(&dims.eri, (o, v), eri.mem_per_gpu)?;
        let q = dims.eri.n_aux;
        let len = q.checked_mul(o).and_then(|len| len.checked_mul(v));
        let bytes = len.and_then(|len| len.checked_mul(size_of::<f64>()));
        let Some((len, _)) = len
            .zip(bytes)
            .filter(|&(_, bytes)| bytes as u64 <= shared.host_cap)
        else {
            return Err(Error::unsupported(format!(
                "[mp2]: B_ia, {q} aux functions × {o} occupied × {v} virtual orbitals, takes {} \
                 bytes of the host heap, past the host cap's {}; it has no disk-backed slab",
                bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
                shared.host_cap
            )));
        };
        lock_eri_and_every_gpu(budget);
        Ok(Mp2PairsOutput {
            b: budget.heap(len),
            width: 0,
        })
    }

    /// The transform at the SCF's C: the active occupied columns on the
    /// left, the smaller block, and the virtual ones on the right; or,
    /// loading, the step's files in its place.
    ///
    /// # Errors
    /// The transform's ([`EriManager::transform`]); the wrapper names the
    /// step. A file's `Io`.
    fn compute(
        out: &mut Mp2PairsOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (frozen, o, v) = orbitals_of::<Self>(shared)?;
        if shared.loads(Self::NAME) {
            let shape = b_shape(&shared.config, dims);
            read_file::<Self>(shared, B_FILE, &shape, &mut out.b)?;
            out.width = read_record::<Self, PairsRecord>(shared, PAIRS_RECORD)?.aux_batch_width;
            return write_pairs_files(out, shared);
        }
        let n = dims.n_ao;
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        out.width = manager.fitted()?.transform(
            &dims.eri,
            &shared.basis,
            held,
            (part(scf.c_device(), n * frozen, n * o), o),
            (part(scf.c_device(), n * dims.n_beta, n * v), v),
            &mut out.b[..],
        )?;
        let (w, q) = (out.width, dims.eri.n_aux);
        log_widths::<Self>(
            format_args!("one transform, its aux batches of at most {w} of the {q} rows"),
            w == 1 && w < q,
        );
        write_pairs_files(out, shared)
    }
}

/// `mp2_pairs.json` and `b_occupied_virtual.npy` (the module doc's "Their
/// files").
impl Entry for Mp2PairsStep {
    type Options = crate::StepTable;
    fn files(config: &Config, dims: &Dims) -> Vec<crate::files::File<Self::Output>> {
        crate::files::own(Vec::from([
            (PAIRS_RECORD, Vec::new()),
            (B_FILE, b_shape(config, dims)),
        ]))
    }

    fn lines(out: &Mp2PairsOutput, shared: &Shared) -> Vec<String> {
        let (_, o, v) = orbitals(&shared.config, &shared.dims).unwrap_or_default();
        Vec::from([format!(
            "mp2_pairs: B_ia is {} aux x {v} virtual x {o} occupied on the host, transformed in \
             aux batches of at most {} rows",
            shared.dims.eri.n_aux, out.width
        )])
    }
}
