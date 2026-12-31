//! `casscf_cubic_response.json` (its step's "Its files"): what `cubic`
//! reports of z^x's solve, so past a loaded response it reports the same.

use fb_core::error_handling::Error;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{CasscfCubicResponseOutput, CasscfCubicResponseStep};
use crate::files::{File, read_back};
use crate::steps::Entry;

/// The record's name.
const RECORD: &str = "casscf_cubic_response.json";

/// The record's fields, every one read by a load; one of another count of
/// columns is refused.
#[derive(Serialize, Deserialize)]
struct Record {
    /// ‖z‖.
    z_norm: f64,
    /// z^x's products of H̃, one a column.
    products: Vec<usize>,
    /// z^x's unreduced residuals, one a column.
    residuals: Vec<f64>,
    /// The block's φ and χ beside an eliminated pair, null without one.
    phi: Option<f64>,
    chi: Option<f64>,
}

/// The record's file.
pub(super) fn record() -> File<CasscfCubicResponseOutput> {
    File::<CasscfCubicResponseOutput>::record(
        RECORD,
        |out, _| {
            json!(Record {
                z_norm: out.z_norm,
                products: out.zx_products.to_vec(),
                residuals: out.zx_residuals.to_vec(),
                phi: out.phi,
                chi: out.chi,
            })
        },
        |out, _, record| {
            let r: Record = read_back::<CasscfCubicResponseStep, _>(RECORD, record)?;
            let columns = out.zx_residuals.len();
            if r.products.len() != columns || r.residuals.len() != columns {
                return Err(Error::config(format!(
                    "[{}] load = true: '{RECORD}' holds {} products and {} residuals, not one \
                     of each a coordinate, {columns}",
                    CasscfCubicResponseStep::TABLE,
                    r.products.len(),
                    r.residuals.len()
                )));
            }
            out.zx_products.copy_from_slice(&r.products);
            out.zx_residuals.copy_from_slice(&r.residuals);
            (out.z_norm, out.phi, out.chi) = (r.z_norm, r.phi, r.chi);
            Ok(())
        },
    )
}
