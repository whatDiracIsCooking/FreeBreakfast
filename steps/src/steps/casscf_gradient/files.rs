//! The file lists of `casscf_df_gradient` and `casscf_response` (each
//! step module's "Its files"), which their `Entry::files` return, the
//! latter's line, `casscf_df_gradient`'s accessors and the plan's count of
//! roots, in a module of their own beside the steps, which would pass
//! their length's cap with them.

use fb_ci::strings::StringSet;
use fb_core::error_handling::Error;
use fb_core_gpu::flow::Step;
use fb_mcscf::orbital_pairs::Pairs;
use serde::{Deserialize, Serialize};

use super::df::CasscfDfGradientOutput;
use super::response::{CasscfResponseOutput, CasscfResponseStep, root};
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;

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

/// `[casscf] nroots`: past one, the plan holds `casscf_response`.
pub(super) fn roots(shared: &Shared) -> usize {
    shared.options::<CasscfStep>().nroots
}

/// The three-center term's file, `n_atom × 3`.
const THREE_CENTER: &str = "casscf_three_center_gradient.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT: &str = "casscf_metric_weight.npy";
/// D and W's file, `2 × n_ao × n_ao`.
const DENSITIES: &str = "casscf_densities.npy";

/// `casscf_df_gradient`'s files: `casscf_three_center_gradient.npy`,
/// `casscf_metric_weight.npy` and `casscf_densities.npy` ([`df`](super::df)'s
/// "Its files").
pub(super) fn df_files(_: &Config, dims: &Dims) -> Vec<File<CasscfDfGradientOutput>> {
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

/// `casscf_response.json`.
const RECORD: &str = "casscf_response.json";
/// z_o's file, over the packed pairs.
const Z_ORBITAL: &str = "casscf_z_orbital.npy";
/// z_c's file, `dim × nroots`.
const Z_CI: &str = "casscf_z_ci.npy";

/// `casscf_response.json`'s fields, every one a load's.
#[derive(Serialize, Deserialize)]
struct Record {
    residual: f64,
    products: usize,
    theta: Vec<f64>,
}

/// `casscf_response`'s files: `casscf_response.json`,
/// `casscf_z_orbital.npy` and `casscf_z_ci.npy`
/// ([`response`](super::response)'s "Its files").
pub(super) fn response_files(config: &Config, dims: &Dims) -> Vec<File<CasscfResponseOutput>> {
    let table = config.options::<CasscfStep>();
    let space = table.space(config, dims).ok();
    let (count, dim) = space.as_ref().map_or((0, 0), |s| {
        let pairs = Pairs::new(dims.n_ao, s.n_core, s.n_act).map_or(0, |p| p.count());
        let (na, nb) = s.electrons;
        let strings = |k| StringSet::new(s.n_act, k).map_or(0, |set| set.count());
        (pairs, strings(na) * strings(nb))
    });
    Vec::from([
        File::<CasscfResponseOutput>::record(
            RECORD,
            |out, _| {
                let record = Record {
                    residual: out.residual,
                    products: out.products,
                    theta: out.theta.to_vec(),
                };
                serde_json::to_value(record).expect("the record is plain numbers")
            },
            |out, _, value| {
                let r: Record = read_back::<CasscfResponseStep, _>(RECORD, value)?;
                if r.theta.len() != out.theta.len() {
                    return Err(Error::config(format!(
                        "[{}] load = true: '{RECORD}' holds {} rotations, not the {} of \
                         [casscf]'s roots",
                        CasscfResponseStep::NAME,
                        r.theta.len(),
                        out.theta.len()
                    )));
                }
                out.theta.copy_from_slice(&r.theta);
                (out.residual, out.products) = (r.residual, r.products);
                Ok(())
            },
        ),
        File::device(
            Z_ORBITAL,
            Vec::from([count]),
            |out| std::slice::from_ref(&out.z_o),
            |out| std::slice::from_mut(&mut out.z_o),
        ),
        File::device(
            Z_CI,
            Vec::from([dim, table.nroots]),
            |out| std::slice::from_ref(&out.z_c),
            |out| std::slice::from_mut(&mut out.z_c),
        ),
    ])
}

/// `casscf_response`'s line: the root, H̃'s products and the true residual.
pub(super) fn response_lines(out: &CasscfResponseOutput, shared: &Shared) -> Vec<String> {
    Vec::from([format!(
        "casscf_response: root {}'s Z-vector, {} products of the CI-relaxed Hessian, true \
         residual {:.2e}",
        root(&shared.config),
        out.products,
        out.residual
    )])
}
