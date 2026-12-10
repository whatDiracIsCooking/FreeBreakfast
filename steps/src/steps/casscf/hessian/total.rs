//! `casscf_hessian`'s files, `hessian.json` and `hessian.npy` (its
//! module's "Its files"), in a module of their own beside the step, which
//! would pass its length's cap with them.

use fb_core::error_handling::Error;
use serde::Deserialize;
use serde_json::{Value, json};

use super::files::CasscfHessianOutput;
use super::sum::CasscfHessianStep;
use crate::bus::{Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::registry::Entry;
use crate::steps::hessian::rows;
use crate::steps::hessian_response::DIPOLE;

/// `hessian.json`'s `notice` of a state average's root, which writes no
/// dipole derivative yet.
const NOTICE: &str = "a state average's root writes no dipole_derivative yet: at distinct \
                      weights it is #3443, at equal ones #3301 and with dynamic_weights_beta #3117";

/// `hessian.json`'s name.
const TOTAL_RECORD: &str = "hessian.json";
/// The Hessian's file, `3 n_atom × 3 n_atom`.
const FILE: &str = "hessian.npy";

/// The fields of `hessian.json` a load reads.
#[derive(Deserialize)]
struct TotalRecord {
    asymmetry: f64,
    sum_rule: f64,
    energy: f64,
    gradient_norm: f64,
    root: usize,
    weights: Vec<f64>,
    z: Option<ZRecord>,
    dynamic_weights_beta: Option<f64>,
    #[serde(default)]
    mix: Vec<f64>,
    #[serde(default)]
    dipole_derivative: Vec<[f64; DIPOLE]>,
}

/// `hessian.json`'s `z`, a state average's.
#[derive(Deserialize)]
struct ZRecord {
    residual: f64,
    products: usize,
}

/// `hessian.json` and `hessian.npy` (`casscf_hessian`'s module doc's "Its
/// files").
pub(super) fn total_files(dims: &Dims) -> Vec<File<CasscfHessianOutput>> {
    let x = 3 * dims.n_atom;
    let total: HostArray<CasscfHessianOutput> = (|out| &out.total, |out| &mut out.total);
    Vec::from([
        File::<CasscfHessianOutput>::record(TOTAL_RECORD, record, |out, _, record| {
            let r: TotalRecord = read_back::<CasscfHessianStep, _>(TOTAL_RECORD, record)?;
            if r.root != out.root || r.weights.len() != out.weights.len() {
                return Err(Error::config(format!(
                    "[{}] load = true: '{TOTAL_RECORD}' is root {} of {} roots, not [hessian] \
                     root = {} of [casscf]'s {}",
                    CasscfHessianStep::TABLE,
                    r.root,
                    r.weights.len(),
                    out.root,
                    out.weights.len()
                )));
            }
            if r.dynamic_weights_beta != out.beta || r.mix.len() != out.mix.len() {
                return Err(Error::config(format!(
                    "[{}] load = true: '{TOTAL_RECORD}' is at dynamic_weights_beta = {:?}, not \
                     [casscf]'s {:?}",
                    CasscfHessianStep::TABLE,
                    r.dynamic_weights_beta,
                    out.beta
                )));
            }
            if r.dipole_derivative.len() * DIPOLE != out.dipole_derivative.len() {
                return Err(Error::config(format!(
                    "[{}] load = true: '{TOTAL_RECORD}' holds {} rows of dipole_derivative, not \
                     {}",
                    CasscfHessianStep::TABLE,
                    r.dipole_derivative.len(),
                    out.dipole_derivative.len() / DIPOLE
                )));
            }
            (out.dipole_derivative.iter_mut())
                .zip(r.dipole_derivative.iter().flatten())
                .for_each(|(d, r)| *d = *r);
            out.mix.copy_from_slice(&r.mix);
            (out.asymmetry, out.sum_rule) = (r.asymmetry, r.sum_rule);
            (out.energy, out.gradient_norm) = (r.energy, r.gradient_norm);
            out.weights.copy_from_slice(&r.weights);
            out.z = r.z.map(|z| (z.residual, z.products));
            Ok(())
        }),
        File::host(FILE, Vec::from([x, x]), false, total),
    ])
}

/// `hessian.json` from the `Output` (the module doc's "Its files").
fn record(out: &CasscfHessianOutput, shared: &Shared) -> Value {
    let x = 3 * shared.dims.n_atom;
    let (products, residual, rho) = out.cp;
    let mut record = json!({
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "energy": out.energy,
        "gradient_norm": out.gradient_norm,
        "root": out.root,
        "weights": out.weights.to_vec(),
        "cp": { "products": products, "residual": residual, "rho": rho },
        "frequencies": out.frequencies(),
    });
    if let Some((beta, mix)) = out.dynamic() {
        record["dynamic_weights_beta"] = beta.into();
        record["mix"] = mix.into();
    }
    if let Some((residual, products)) = out.z {
        record["z"] = json!({ "products": products, "residual": residual });
    }
    if out.dipole_derivative.is_empty() {
        record["notice"] = NOTICE.into();
    } else {
        record["dipole_derivative"] = rows(&out.dipole_derivative, DIPOLE);
    }
    if out.terms.is_some() {
        record["terms"] = out
            .terms()
            .map(|(name, t)| (name.to_owned(), rows(t, x)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    record
}
