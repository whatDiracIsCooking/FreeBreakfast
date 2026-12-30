//! `casscf_hessian_response`'s files (its module's "Its files").

use fb_core::error_handling::Error;
use fb_mcscf::df_hessian::DYNAMIC_TERMS;
use fb_mcscf::hessian_response::RESPONSE_TERMS;
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;
use serde::Deserialize;
use serde_json::json;

use super::super::beside_qd;
use super::super::files::{CasscfHessianResponseOutput, FIELD_TERMS};
use super::super::response::CasscfHessianResponseStep;
use super::Extents;
use crate::bus::{Config, Dims};
use crate::files::{File, HostArray, read_back};
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::hessian_response::DIPOLE;

/// The fields of `casscf_hessian_response.json` a load reads; a record
/// of another count of columns is refused.
#[derive(Deserialize)]
struct Record {
    rho: f64,
    products: Vec<usize>,
    residuals: Vec<f64>,
}

/// The record's name.
const RECORD: &str = "casscf_hessian_response.json";

/// One host array of the step's `Output`.
type Held = HostArray<CasscfHessianResponseOutput>;

/// `casscf_hessian_response`'s files (its module's "Its files"), none
/// where `[casscf]` names no space, which setup refuses first.
pub(in super::super) fn response_files(
    config: &Config,
    dims: &Dims,
) -> Vec<File<CasscfHessianResponseOutput>> {
    let casscf = config.options::<CasscfStep>();
    let Some(e) = Extents::new(config, dims) else {
        return Vec::new();
    };
    let &Extents {
        x: n3,
        nx,
        r,
        dim,
        count,
        ..
    } = &e;
    let response: Held = (|o| &o.response, |o| &mut o.response);
    let orbital: Held = (|o| &o.lambda_orbital, |o| &mut o.lambda_orbital);
    let ci: Held = (|o| &o.lambda_ci, |o| &mut o.lambda_ci);
    let mut files = Vec::from([
        record_file(),
        File::host(
            "casscf_response_hessian.npy",
            Vec::from([n3, n3]),
            true,
            response,
        ),
        File::host(
            "casscf_lambda_orbital.npy",
            Vec::from([count, nx]),
            false,
            orbital,
        ),
        File::host("casscf_lambda_ci.npy", Vec::from([dim, r, nx]), false, ci),
    ]);
    let field: Held = (|o| &o.field, |o| &mut o.field);
    files.push(File::host(
        "casscf_response_field.npy",
        Vec::from([n3, DIPOLE]),
        true,
        field,
    ));
    if r > 1 {
        let Ok(weights) = resolved(&casscf.weights, r, None) else {
            return files;
        };
        // With dynamic weights every pair rotates: the converged weights
        // differ wherever the energies do.
        let dynamic = casscf.dynamic_weights_beta.is_some();
        let theta = if dynamic {
            r * (r - 1) / 2
        } else {
            rotating_pairs(&weights).filter(|&p| p).count()
        };
        files.extend(average_files(&e, theta, dynamic));
        if dynamic {
            files.extend(dynamic_files(&e, beside_qd(config)));
        }
    }
    files
}

/// The record's file: ρ, and each column's products and residual.
fn record_file() -> File<CasscfHessianResponseOutput> {
    File::<CasscfHessianResponseOutput>::record(
        RECORD,
        |out, _| {
            json!({
                "rho": out.rho,
                "products": out.products.to_vec(),
                "residuals": out.residuals.to_vec(),
            })
        },
        |out, _, record| {
            let r: Record = read_back::<CasscfHessianResponseStep, _>(RECORD, record)?;
            if r.products.len() != out.products.len() || r.residuals.len() != out.residuals.len() {
                return Err(Error::config(format!(
                    "[{}] load = true: '{RECORD}' holds {} columns, not the stacks' {}",
                    CasscfHessianResponseStep::TABLE,
                    r.products.len(),
                    out.products.len()
                )));
            }
            out.rho = r.rho;
            out.products.copy_from_slice(&r.products);
            out.residuals.copy_from_slice(&r.residuals);
            Ok(())
        },
    )
}

/// A state average's files: λ^x's Θ rows', `theta` pairs, and the
/// Hessian's and the field's named terms', the dynamic ones among them
/// at `dynamic` weights.
fn average_files(
    e: &Extents,
    theta: usize,
    dynamic: bool,
) -> [File<CasscfHessianResponseOutput>; 3] {
    let (n3, nx) = (e.x, e.nx);
    let lambda_theta: Held = (|o| &o.lambda_theta, |o| &mut o.lambda_theta);
    let terms: Held = (|o| &o.terms, |o| &mut o.terms);
    let named = RESPONSE_TERMS.len() + if dynamic { DYNAMIC_TERMS.len() } else { 0 };
    let field_terms: Held = (|o| &o.field_terms, |o| &mut o.field_terms);
    let field_named = FIELD_TERMS.len() + if dynamic { DYNAMIC_TERMS.len() } else { 0 };
    [
        File::host(
            "casscf_lambda_theta.npy",
            Vec::from([theta, nx]),
            false,
            lambda_theta,
        ),
        File::host(
            "casscf_response_terms.npy",
            Vec::from([named, n3, n3]),
            true,
            terms,
        ),
        File::host(
            "casscf_response_field_terms.npy",
            Vec::from([field_named, n3, DIPOLE]),
            true,
            field_terms,
        ),
    ]
}

/// Dynamic weights' files: g_s·λ^x's, beside a QD `[nevpt2]` (`qd`) each
/// root's D_x a_r past it, and under `CouplingPairs` each pair's
/// z·H_r·λ^x, then the state's.
fn dynamic_files(e: &Extents, qd: bool) -> [File<CasscfHessianResponseOutput>; 2] {
    let (nx, r) = (e.nx, e.r);
    let g_lambda: Held = (|o| &o.g_lambda, |o| &mut o.g_lambda);
    // Beside a QD [nevpt2] each root's D_x a_r past g_s·λ^x.
    let shape = match qd {
        true => Vec::from([r, nx, 2]),
        false => Vec::from([r, nx]),
    };
    // Under CouplingPairs each pair's z·H_r·λ^x, then the state's.
    let pairs: Held = (|o| &o.pairs_h_lambda, |o| &mut o.pairs_h_lambda);
    let pairs_shape = Vec::from([r, nx, r * (r - 1) / 2 + 1]);
    [
        File::host("casscf_g_lambda.npy", shape, false, g_lambda),
        File::host("casscf_pairs_h_lambda.npy", pairs_shape, false, pairs)
            .kept(|o| !o.pairs_h_lambda.is_empty()),
    ]
}
