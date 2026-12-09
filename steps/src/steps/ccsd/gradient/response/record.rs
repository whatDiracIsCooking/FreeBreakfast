//! `ccsd_response`'s host end after the device's, D_rel and Γ3_rel
//! ([`relax`]), its files and its report (the parent's "Its files").

use fb_cc::ccsd::relaxation::{relaxed_mo, separable};
use fb_core_gpu::flow::View;
use serde::Deserialize;
use serde_json::json;

use super::{CcsdResponseOutput, CcsdResponseStep};
use crate::bus::Dims;
use crate::bus::MainBus;
use crate::files::{File, HostArray, read_back};
use crate::steps::ccsd::cut::Cut;
use crate::steps::ccsd::gradient::CcsdDensityStep;
use crate::steps::mo_store::MoStoreStep;

/// `ccsd_response.json`'s name.
const RECORD: &str = "ccsd_response.json";

/// The fields of `ccsd_response.json` a load reads.
#[derive(Deserialize)]
struct Record {
    residual: f64,
    sweeps: usize,
}

/// The step's files at `dims`.
pub(super) fn files(dims: &Dims) -> Vec<File<CcsdResponseOutput>> {
    let (n, n_occ, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
    let v = n.saturating_sub(n_occ);
    let arrays: [(&str, Vec<usize>, bool, HostArray<CcsdResponseOutput>); 5] = [
        (
            "ccsd_response_z.npy",
            Vec::from([v, n_occ]),
            false,
            (|o| &o.z, |o| &mut o.z),
        ),
        (
            "ccsd_response_relaxed.npy",
            Vec::from([n, n]),
            true,
            (|o| &o.d_mo, |o| &mut o.d_mo),
        ),
        (
            "ccsd_response_relaxed_ao.npy",
            Vec::from([n, n]),
            true,
            (|o| &o.d_ao, |o| &mut o.d_ao),
        ),
        (
            "ccsd_response_energy_weighted.npy",
            Vec::from([n, n]),
            true,
            (|o| &o.w_ao, |o| &mut o.w_ao),
        ),
        (
            "ccsd_response_gamma3.npy",
            Vec::from([q, n, n]),
            true,
            (|o| &o.g3, |o| &mut o.g3),
        ),
    ];
    let mut files = Vec::from([File::<CcsdResponseOutput>::record(
        RECORD,
        |out, _| json!({ "residual": out.residual, "sweeps": out.sweeps }),
        |out, _, record| {
            let r: Record = read_back::<CcsdResponseStep, _>(RECORD, record)?;
            (out.residual, out.sweeps) = (r.residual, r.sweeps);
            Ok(())
        },
    )]);
    files.extend(
        (arrays.into_iter()).map(|(name, shape, c, access)| File::host(name, shape, c, access)),
    );
    files
}

/// The step's report.
pub(super) fn lines(out: &CcsdResponseOutput) -> Vec<String> {
    let largest = out.z.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    Vec::from([format!(
        "ccsd_response: the Z-vector in {} sweeps ({} fp32), true residual {:.2e}; max |z| = \
         {largest:.6e}",
        out.sweeps, out.fp32_sweeps, out.residual
    )])
}

/// D_rel in the MO basis and Γ3_rel on the host, from `out`'s z and
/// `ccsd_density`'s D, x and Γ3 ([`relaxed_mo`], [`separable`]).
pub(super) fn relax(out: &mut CcsdResponseOutput, view: &View<'_, MainBus, CcsdResponseStep>) {
    let (density, store) = (view.read(CcsdDensityStep), view.read(MoStoreStep));
    let Cut { q, f, o, v, .. } = out.cut;
    let (d, x) = (density.d(), density.x());
    relaxed_mo((f + o + v, f, o), (d, x, &out.z), &mut out.d_mo);
    out.g3.copy_from_slice(density.gamma3());
    separable(
        (q, f, o, v),
        (store.oo(), store.vo()),
        (x, &out.z),
        &mut out.g3,
    );
}
