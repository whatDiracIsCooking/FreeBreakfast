//! `response_hessian` on gpu0 (`docs/hessian.md`, "Steps";
//! `docs/derivatives.md`, "The Hessian's steps"): stage 4 of the
//! response part, the SCF's own step, its group 0 term. Its body is
//! [`ProductSpans::run`], `fb-scf`'s; the step keeps the batch's width, the
//! budget and the file.
//!
//! **Its file** (`docs/step_files.md`, "Files"), off by default:
//! `response_hessian.npy`, H_resp, `3 n_atom × 3 n_atom` in C order as the
//! `Output` holds it, written at the step's end when it writes, under a
//! temporary name then renamed, and read in place of the work by its load.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease, LockId, widest};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_scf::hessian_response::{ProductSpans, ProductStacks};

use super::eri_limit;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::hessian_response::{HessianResponseStep, side};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0};

/// Forms the response part of the closed-shell DF-RHF Hessian, H_resp
/// (`docs/hessian.md`, "The equations").
///
/// The step is `response_hessian`, on gpu0 under its lock, after
/// `hessian_response`, the closing products over its U, `B̃` and MO stacks on
/// the host heap ([`ProductSpans::run`]), in scratch of its own. It is the
/// SCF's group 0 term (`docs/derivatives.md`, "The layout"); only the
/// `hessian` step reads it.
///
/// **A batch of atoms at a time.** Column and row batches of `s` atoms,
/// the widest whose scratch is within the Hessian's limit (`[eri]
/// mem_per_gpu`, or unset the larger of its default and the least the
/// Hessian's steps run at), every extent a 32-bit index; a batch's U or
/// `B̃` and its packed occupied blocks are on the device, the stacks over
/// every coordinate on the host (`docs/memory.md`, "Batched only").
#[derive(Clone, Copy)]
pub struct ResponseHessianStep;

/// H_resp on the host.
pub struct ResponseHessianOutput {
    response: HeapBuf<f64>,
    atoms: usize,
}

impl ResponseHessianOutput {
    /// `H_resp`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)` at
    /// `x 3 n_atom + y`, exactly symmetric.
    #[must_use]
    pub fn response(&self) -> &[f64] {
        &self.response
    }
}

/// The atoms a batch of the products over `n_atom` atoms at `n` AOs and
/// `o` occupied orbitals: the widest whose [`ProductSpans`] is within
/// `limit`, device and pinned, every extent of it a 32-bit index; `None`
/// when no batch of one atom is.
fn atom_batch((n, o, n_atom): (usize, usize, usize), limit: u64) -> Option<usize> {
    let fits_i32 = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    let x = 3 * n_atom;
    let admissible: Vec<usize> = (1..=n_atom)
        .filter(|&s| fits_i32(x.checked_mul(x)) && fits_i32((3 * s).checked_mul(n * o)))
        .collect();
    widest(&admissible, (limit, limit), |s| {
        let spans = ProductSpans::new(fb_scf::Dims { n, o }, n_atom, s);
        (spans.device_bytes(), spans.pinned_bytes())
    })
}

impl Step<MainBus> for ResponseHessianStep {
    const NAME: &'static str = "response_hessian";
    type Output = ResponseHessianOutput;
    type Reads = (ScfStep, HessianResponseStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<ResponseHessianOutput> {
        &bus.response_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// Its scratch on gpu0 ([`ProductSpans`] at the batch) and gpu0's
    /// lock; H_resp on the heap.
    ///
    /// # Errors
    /// `Unsupported` with no virtual orbital, and, naming `[eri]
    /// mem_per_gpu` and its value, when no batch of one atom is within the
    /// Hessian's limit.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<ResponseHessianOutput> {
        let dims = &shared.dims;
        let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
        if o == 0 || o >= n {
            return Err(Error::unsupported(format!(
                "{}: {o} occupied orbitals of {n} leave no rotation to respond",
                Self::NAME
            )));
        }
        let limit = eri_limit(shared);
        let atoms = atom_batch((n, o, dims.n_atom), limit).ok_or_else(|| {
            Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: no {} batch of one atom, its products' blocks and \
                 the three (3 n_atom)² products, is within it; raise it",
                Self::NAME
            ))
        })?;
        let spans = ProductSpans::new(fb_scf::Dims { n, o }, dims.n_atom, atoms);
        budget.scratch(GPU0, Kind::Device, spans.device_bytes());
        budget.scratch(GPU0, Kind::Pinned, spans.pinned_bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(ResponseHessianOutput {
            response: budget.heap(x * x),
            atoms,
        })
    }

    /// [`ProductSpans::run`] at the plan's batch, over `hessian_response`'s
    /// stacks and the SCF's orbital energies.
    ///
    /// # Errors
    /// `InvalidConfig` when the step has no stream on gpu0; the body's.
    fn compute(
        out: &mut ResponseHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let side = side(streams, Self::NAME)?;
        let dims = &shared.dims;
        let response = view.read(HessianResponseStep);
        let (n, o) = (dims.n_ao, dims.n_beta);
        let stacks = ProductStacks {
            s_po: &response.s_po,
            f_po: &response.f_po,
            g_po: &response.g_po,
            u: response.u(),
            stationary: &response.stationary,
        };
        ProductSpans::new(fb_scf::Dims { n, o }, dims.n_atom, out.atoms).run(
            held,
            side,
            scratch,
            view.read(ScfStep).epsilon(),
            stacks,
            &mut out.response,
        )
    }

    fn load(
        out: &mut ResponseHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &ResponseHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `response_hessian.npy` (the module doc's "Its file").
impl Entry for ResponseHessianStep {
    type Options = crate::StepTable;
    const TABLE: &'static str = "scf.response_hessian";
    fn files(_: &Config, dims: &Dims) -> Vec<File<ResponseHessianOutput>> {
        let x = 3 * dims.n_atom;
        let response: HostArray<ResponseHessianOutput> = (|o| &o.response, |o| &mut o.response);
        Vec::from([File::host(
            "response_hessian.npy",
            Vec::from([x, x]),
            true,
            response,
        )])
    }
}

#[cfg(test)]
mod tests {
    use fb_core_gpu::budget::Backing;
    use fb_core_gpu::flow::Bus;

    use super::*;

    /// The check of `docs/rules/steps.md`'s stage-4 row
    /// (`docs/derivatives.md`, "The Hessian's steps"): under `[scf]` with
    /// `[hessian]` the plan holds `response_hessian` on gpu0, reading `scf`
    /// and `hessian_response` alone, with scratch of its own there (its
    /// lock, gpu0's alone, is the dry budgets' `locks declared` line), and
    /// `hessian` is the one step that reads it;
    /// under `[mp2]` with `[hessian]`, whose group 0 is
    /// `mp2_hessian_response`'s, it is not planned.
    #[test]
    fn stage_4_is_the_scfs_own_gpu0_step() {
        let plan = |method: &str| {
            let text = format!(
                "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
                 aux_basis = \"cc-pvdz-jkfit\"\n[{method}]\n[hessian]\n"
            );
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
            let mut config = Config::parse(&text, &dir).unwrap();
            config.output = None;
            crate::plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap()
        };
        let scf = plan("scf");
        let edges = scf.edges();
        let name = ResponseHessianStep::NAME;
        let reads = edges.iter().find(|(n, _)| *n == name).map(|(_, r)| r);
        assert_eq!(reads, Some(&Vec::from(["scf", "hessian_response"])));
        let readers: Vec<_> = (edges.iter())
            .filter(|(_, r)| r.contains(&name))
            .map(|(n, _)| *n)
            .collect();
        assert_eq!(readers, ["hessian"], "the SCF's sum alone reads it");
        let shared = scf.bus().shared();
        assert_eq!(ResponseHessianStep::placement(shared), Placement::Gpu0);
        let budget = scf.bus().ledger().budget(name);
        let out = ResponseHessianStep::mem_budget(shared, &budget).unwrap();
        let dims = &shared.dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let spans = ProductSpans::new(fb_scf::Dims { n, o }, dims.n_atom, out.atoms);
        assert!(spans.device_bytes() > 0 && spans.pinned_bytes() > 0);
        let mp2 = plan("mp2").edges();
        assert!(
            !mp2.iter().any(|(n, _)| *n == name),
            "MP2's group 0 is its own"
        );
    }
}
