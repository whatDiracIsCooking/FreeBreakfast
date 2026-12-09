//! The `ccsd_df_gradient` step (`docs/ccsd_gradient.md`, "The store",
//! "Steps"): the DF-CCSD gradient's two-electron terms, the store
//! `S⁰ = −½ Γ3_rel` against the fitted MO B, both factors C, fitted with
//! its metric weight and swept by pass two once, one
//! [`EriManager::gradient_stores`] call. The two slabs' layout is
//! `layout.rs`'s.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! from its `Output` by the generic write at the step's end and read into
//! it by the generic load in place of the pass:
//! `ccsd_three_center_gradient.npy`, `n_atom × 3` in C order;
//! `ccsd_metric_weight.npy`, W_PQ, `n_aux × n_aux`; and
//! `ccsd_df_gradient.json`, `aux_batch_width`, which a load reads. The
//! store is in no file: nothing downstream reads it. A write or a load
//! beside `[gradient] terms` is refused at setup, as `mp2_df_gradient`'s
//! is.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriManager, GradientInto, Store};
use serde::Deserialize;
use serde_json::json;

use super::CcsdResponseStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::ccsd::cut::{Cut, cut_of};
use crate::steps::eri::EriStep;
use crate::steps::gradient::terms;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::mp2::gradient::{fit_least, refuse_beside_terms};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, aux_basis, lock_eri_and_every_gpu, log_widths};

mod layout;

use layout::{partner_of, store_of};

/// `ccsd_df_gradient.json`'s name.
const RECORD: &str = "ccsd_df_gradient.json";
/// The three-center term's file, `n_atom × 3`.
const THREE_CENTER_FILE: &str = "ccsd_three_center_gradient.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT_FILE: &str = "ccsd_metric_weight.npy";

/// The `ccsd_df_gradient` step: all-GPU under the manager's lock, reading
/// the manager, the SCF, the MO store and the relaxed densities.
#[derive(Clone, Copy)]
pub struct CcsdDfGradientStep;

/// The DF-CCSD gradient's two-electron part (`docs/ccsd_gradient.md`,
/// "The store"), over every orbital p and q, `n = n_mo`:
///
/// ```text
/// S⁰_Q,pq = −½ Γ3_rel,Q,pq       partner B_Q,pq       s = −1       no Coulomb pair
/// Γ_P,mn = Σ_pq (L⁻ᵀ Γ3_rel)_P,pq C_mp C_nq       W_PQ = W[S⁰, B]
/// ```
///
/// The three-center term `Σ Γ d(mn|P)/dR` and W_PQ on the host, fused or,
/// under `[gradient] terms`, exchange's apart beside an empty Coulomb's:
/// with no pair, the store is the whole two-electron part.
pub struct CcsdDfGradientOutput {
    three_center: HeapSlab<f64>,
    w: HeapSlab<f64>,
    exchange: Option<(HeapSlab<f64>, HeapSlab<f64>)>,
    /// S⁰ in the store's layout, `(Q, p, q)` at `Q + n_aux (p + n q)`,
    /// then the fitted store.
    store: HeapSlab<f64>,
    /// B in the store's layout, unpacked from the MO store.
    partner: HeapSlab<f64>,
    width: usize,
    cut: Cut,
}

impl CcsdDfGradientOutput {
    /// The three-center term, `n_atom × 3`: the store's, or under
    /// `[gradient] terms` the Coulomb pairs', zero, with none.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// W_PQ, `n_aux × n_aux` column-major: `W[S⁰, B]`, or under
    /// `[gradient] terms` the pairs' `Wᴶ`, zero.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w
    }

    /// Exchange's three-center term and `Wᴷ`, the store's whole, under
    /// `[gradient] terms`.
    pub(crate) fn exchange(&self) -> Option<(&[f64], &[f64])> {
        self.exchange.as_ref().map(|(g, w)| (&g[..], &w[..]))
    }

    /// The widest aux batch of pass two, in rows: a measurement.
    #[must_use]
    pub fn aux_batch_width(&self) -> usize {
        self.width
    }
}

/// The field of `ccsd_df_gradient.json` a load reads.
#[derive(Deserialize)]
struct DfRecord {
    aux_batch_width: usize,
}

/// The `(device, pinned)` scratch every GPU declares: pass two's
/// tenants past the fit's ([`EriManager::three_center_scratch`] at no
/// Coulomb pair past [`EriManager::fit_scratch`]).
fn manager_scratch(dims: &Dims) -> (usize, usize) {
    EriManager::three_center_scratch(
        &dims.eri,
        dims.n_atom,
        0,
        EriManager::fit_scratch(&dims.eri, (0, 0)),
    )
}

impl Step<MainBus> for CcsdDfGradientStep {
    const NAME: &'static str = "ccsd_df_gradient";
    type Output = CcsdDfGradientOutput;
    type Reads = (EriStep, ScfStep, MoStoreStep, CcsdResponseStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdDfGradientOutput> {
        &bus.ccsd_df_gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its call's least of the ERI buffer: the fit's column of the store
    /// and its partner, and pass two's at a store of `n_mo × n_mo` and no
    /// Coulomb pair (`docs/ccsd_gradient.md`, "What it holds").
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let Some(aux) = &shared.aux else {
            return;
        };
        let n = d.n_ao;
        let fit = fit_least(d);
        let pass_two = if EriManager::derivatives_reach(&d.eri).is_ok() {
            EriManager::three_center_least(&d.eri, aux, (n, n), 0, gpus)
        } else {
            (0, 0)
        };
        on.bytes(EriStep, fit.max(pass_two.0), fit.max(pass_two.1));
    }

    /// On the heap S⁰ (then the fitted store) and its partner, `n_aux
    /// n_mo²` each, the terms and W_PQ; on every GPU the fit's and pass
    /// two's scratch; the manager's lock and every GPU's. The fit's and
    /// pass two's batches are tenants of the ERI buffer, which the `eri`
    /// step makes at the least this step demands of it.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first.
    /// `InvalidConfig` with no `[eri]`, and for a write or a load beside
    /// `[gradient] terms`. `Unsupported`: a basis past the derivative
    /// kernels ([`EriManager::derivatives_reach`]); a set `[eri]
    /// mem_per_gpu` under pass two's least batch
    /// ([`EriManager::three_center_fits`]) or the fit's column; past the
    /// 32-bit extents; the store and its partner, beside `ccsd_density`'s
    /// Γ3 and `ccsd_response`'s Γ3_rel, past the host cap, naming their
    /// bytes and the cap's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdDfGradientOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let config = &shared.config;
        refuse_beside_terms::<Self>(config, true)?;
        let aux = aux_basis::<Self>(shared)?;
        let cut = cut_of(shared)?;
        let eri = config.options::<EriStep>();
        let dims = &shared.dims;
        let (n, q) = (dims.n_ao, dims.eri.n_aux);
        EriManager::derivatives_reach(&dims.eri)?;
        EriManager::three_center_fits(&dims.eri, aux, (n, n), 0, budget.gpus(), eri.mem_per_gpu)?;
        let fit = fit_least(dims);
        if let Some(limit) = eri.mem_per_gpu.filter(|&limit| limit < fit as u64) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the fit over the gradient's store takes {fit} \
                 bytes of the ERI buffer, a column of the store and of its partner; raise it"
            )));
        }
        // S⁰ and its partner beside Γ3 and Γ3_rel: four slabs of q n².
        let len = q.saturating_mul(n).saturating_mul(n);
        let bytes = (len as u64).saturating_mul(4 * 8);
        if bytes > shared.host_cap {
            return Err(Error::unsupported(format!(
                "the ccsd_df_gradient step's store and its partner, {} bytes, beside Γ3 and \
                 Γ3_rel take {bytes} bytes of the host heap, past the host cap's {}",
                bytes / 2,
                shared.host_cap
            )));
        }
        let (device, pinned) = manager_scratch(dims);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let atoms = 3 * dims.n_atom;
        Ok(CcsdDfGradientOutput {
            three_center: budget.heap(atoms),
            w: budget.heap(q * q),
            exchange: terms(config).then(|| (budget.heap(atoms), budget.heap(q * q))),
            store: budget.heap(len),
            partner: budget.heap(len),
            width: 0,
            cut,
        })
    }

    /// S⁰ from `ccsd_response`'s Γ3_rel and B from the MO store's blocks,
    /// both into the store's layout on the host; then
    /// [`EriManager::gradient_stores`] once, both factors the SCF's C on
    /// gpu0, the scale −1 and no Coulomb pair: the fit, S⁰ fitted in place
    /// and `W[S⁰, B]`, then pass two.
    ///
    /// # Errors
    /// The manager's failure; the wrapper names the step.
    fn compute(
        out: &mut CcsdDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let aux = aux_basis::<Self>(shared)?;
        let Cut { q, f, o, v } = out.cut;
        let n = f + o + v;
        let (scf, store) = (view.read(ScfStep), view.read(MoStoreStep));
        let response = view.read(CcsdResponseStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let c = part(scf.c_device(), 0, n * n);

        let stage = scope!("store");
        store_of(response.gamma3(), (q, n), &mut out.store);
        partner_of(
            [store.oo(), store.vo(), store.vv()],
            (q, f + o, v),
            &mut out.partner,
        );
        drop(stage);
        manager.gradient_stores(
            &dims.eri,
            (&shared.basis, aux),
            held,
            scratch,
            &[],
            Store::new(&mut out.store[..], c, c, -1.0),
            &out.partner,
            GradientInto {
                three_center: &mut out.three_center,
                w: &mut out.w,
                exchange: out.exchange.as_mut().map(|(g, w)| (&mut g[..], &mut w[..])),
            },
        )?;
        out.width = manager.gradient_width();
        let w = out.width;
        log_widths::<Self>(
            format_args!("pass two's aux batches of at most {w} of the {q} rows"),
            w == 1 && 1 < q,
        );
        Ok(())
    }

    fn load(
        out: &mut CcsdDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CcsdDfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `ccsd_df_gradient.json` and the two arrays (the module doc's "Its
/// files"). Its report: pass two's widest batch and whether the terms are
/// apart.
impl Entry for CcsdDfGradientStep {
    type Options = crate::StepTable;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CcsdDfGradientOutput>> {
        let q = dims.eri.n_aux;
        let three_center: HostArray<CcsdDfGradientOutput> =
            (|out| &out.three_center, |out| &mut out.three_center);
        let w: HostArray<CcsdDfGradientOutput> = (|out| &out.w, |out| &mut out.w);
        Vec::from([
            File::<CcsdDfGradientOutput>::record(
                RECORD,
                |out, _| json!({ "aux_batch_width": out.width }),
                |out, _, record| {
                    let r: DfRecord = read_back::<Self, _>(RECORD, record)?;
                    out.width = r.aux_batch_width;
                    Ok(())
                },
            ),
            File::host(
                THREE_CENTER_FILE,
                Vec::from([dims.n_atom, 3]),
                true,
                three_center,
            ),
            File::host(METRIC_WEIGHT_FILE, Vec::from([q, q]), false, w),
        ])
    }

    fn lines(out: &CcsdDfGradientOutput, shared: &Shared) -> Vec<String> {
        Vec::from([format!(
            "ccsd_df_gradient: aux batches of at most {} of {} rows, {}",
            out.width,
            shared.dims.eri.n_aux,
            if out.exchange.is_some() {
                "Coulomb and exchange apart"
            } else {
                "fused"
            }
        )])
    }
}
