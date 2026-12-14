//! What `Gradient<Casscf>`'s load reads of `gradient.json` (its module's
//! "Its files"), and the fields the run's plan writes, which it requires:
//! of a state average `casscf_response`'s, beside `[nevpt2]` the NEVPT2
//! record's ([`read`]), in a module of their own beside the step, which
//! would pass its length's cap with them.

use fb_core::error_handling::Result;
use fb_core_gpu::flow::Step;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::response::CasscfResponseStep;
use super::tenants::multipliers;
use crate::bus::Shared;
use crate::files::read_back;
use crate::steps::Entry;
use crate::steps::gradient::{RECORD, require_fields};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;

/// What `gradient.json` holds of the NEVPT2 gradient beside `[nevpt2]`
/// (`docs/nevpt2_gradient.md`, "Config"): its `contraction`, the CASSCF's
/// root energy `e_casscf` and `e_corr` (their sum is the record's
/// `energy`), z^c's `max_zc` and `min_inactive_gap`, the gate's six
/// `asymmetry` blocks and PC's `dropped` counts; of a QD state its
/// `state`, H_eff's `eigenvalues`, `max_zeta`, `root_gap` and `heff_gap`,
/// `e_casscf` then Σ_M ρ_M E_M and `energy` the state's eigenvalue.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Nevpt2Record {
    pub(super) contraction: String,
    pub(super) e_casscf: f64,
    pub(super) e_corr: f64,
    pub(super) max_zc: f64,
    pub(super) min_inactive_gap: f64,
    pub(super) asymmetry: [f64; 6],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) dropped: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) state: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) eigenvalues: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) max_zeta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) root_gap: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) heff_gap: Option<f64>,
}

/// The fields of `gradient.json` a load reads.
#[derive(Deserialize)]
pub(super) struct GradientRecord {
    pub(super) energy: f64,
    pub(super) gradient_norm: f64,
    pub(super) root: usize,
    pub(super) weights: Vec<f64>,
    pub(super) response_residual: Option<f64>,
    pub(super) response_products: Option<usize>,
    pub(super) dynamic_weights_beta: Option<f64>,
    #[serde(default)]
    pub(super) mix: Vec<f64>,
    #[serde(default)]
    pub(super) response_residuals: Vec<f64>,
    #[serde(default, flatten)]
    pub(super) nevpt2: Option<Nevpt2Record>,
}

/// `record` as step `S`'s load reads it, requiring the fields the run's
/// plan writes: where the pass takes `casscf_response`'s multipliers, a
/// state average's, `response_residual` and `response_products`; where it
/// takes `nevpt2_response`'s, beside `[nevpt2]`, the NEVPT2 record
/// ([`Nevpt2Record`]); at one root none.
///
/// # Errors
/// `InvalidConfig` naming `S`'s table, the file and the first required
/// field the record lacks, as [`require_fields`] and serde refuse; a
/// record that is not one ([`read_back`]).
pub(super) fn read<S: Entry>(shared: &Shared, record: Value) -> Result<GradientRecord> {
    let mut r: GradientRecord = read_back::<S, _>(RECORD, record.clone())?;
    match multipliers(shared) {
        Some(name) if name == Nevpt2ResponseStep::NAME => {
            r.nevpt2 = Some(read_back::<S, Nevpt2Record>(RECORD, record)?);
        }
        Some(name) if name == CasscfResponseStep::NAME => require_fields::<S>([
            ("response_residual", r.response_residual.is_none()),
            ("response_products", r.response_products.is_none()),
        ])?,
        _ => {}
    }
    Ok(r)
}
