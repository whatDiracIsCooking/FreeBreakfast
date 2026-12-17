//! `Hessian<Casscf>`'s files, `hessian.json` and `hessian.npy` (`sum`'s
//! "Its files"), in a module of their own beside the step, which would
//! pass its length's cap with them.

use fb_core::error_handling::Error;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::registry::Entry;
use crate::steps::densities::Casscf;
use crate::steps::hessian::rows;
use crate::steps::hessian::sum::{FILE, Hessian, HessianOutput, RECORD as TOTAL_RECORD};
use crate::steps::hessian_response::DIPOLE;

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

/// `hessian.json` and `hessian.npy` (`sum`'s module doc's "Its files").
pub(super) fn total_files(dims: &Dims) -> Vec<File<HessianOutput>> {
    let x = 3 * dims.n_atom;
    let total: HostArray<HessianOutput> = (|out| &out.total, |out| &mut out.total);
    Vec::from([
        File::<HessianOutput>::record(TOTAL_RECORD, casscf_record, |out, _, record| {
            let r: TotalRecord = read_back::<Hessian<Casscf>, _>(TOTAL_RECORD, record)?;
            let Some(c) = out.casscf.as_mut() else {
                return Ok(());
            };
            let table = Hessian::<Casscf>::TABLE;
            if r.root != c.root || r.weights.len() != c.weights.len() {
                return Err(Error::config(format!(
                    "[{table}] load = true: '{TOTAL_RECORD}' is root {} of {} roots, not \
                     [hessian] root = {} of [casscf]'s {}",
                    r.root,
                    r.weights.len(),
                    c.root,
                    c.weights.len()
                )));
            }
            if r.dynamic_weights_beta != c.beta || r.mix.len() != c.mix.len() {
                return Err(Error::config(format!(
                    "[{table}] load = true: '{TOTAL_RECORD}' is at dynamic_weights_beta = {:?}, \
                     not [casscf]'s {:?}",
                    r.dynamic_weights_beta, c.beta
                )));
            }
            let dipole = &mut out.derivatives[0];
            if r.dipole_derivative.len() * DIPOLE != dipole.len() {
                return Err(Error::config(format!(
                    "[{table}] load = true: '{TOTAL_RECORD}' holds {} rows of \
                     dipole_derivative, not {}",
                    r.dipole_derivative.len(),
                    dipole.len() / DIPOLE
                )));
            }
            (dipole.iter_mut())
                .zip(r.dipole_derivative.iter().flatten())
                .for_each(|(d, r)| *d = *r);
            c.mix.copy_from_slice(&r.mix);
            (out.asymmetry, out.sum_rule) = (r.asymmetry, r.sum_rule);
            (c.energy, c.gradient_norm) = (r.energy, r.gradient_norm);
            c.weights.copy_from_slice(&r.weights);
            c.z = r.z.map(|z| (z.residual, z.products));
            Ok(())
        }),
        File::host(FILE, Vec::from([x, x]), false, total),
    ])
}

/// `hessian.json` from the `Output` (the module doc's "Its files").
fn casscf_record(out: &HessianOutput, shared: &Shared) -> Value {
    let x = 3 * shared.dims.n_atom;
    let mut record = json!({ "asymmetry": out.asymmetry, "sum_rule": out.sum_rule });
    if let Some(c) = &out.casscf {
        let (products, residual, rho) = c.cp;
        record["energy"] = c.energy.into();
        record["gradient_norm"] = c.gradient_norm.into();
        record["root"] = c.root.into();
        record["weights"] = c.weights.to_vec().into();
        record["cp"] = json!({ "products": products, "residual": residual, "rho": rho });
        if let Some((beta, mix)) = c.dynamic() {
            record["dynamic_weights_beta"] = beta.into();
            record["mix"] = mix.into();
        }
        if let Some((residual, products)) = c.z {
            record["z"] = json!({ "products": products, "residual": residual });
        }
    }
    record["frequencies"] = out.frequencies().into();
    record["dipole_derivative"] = rows(out.dipole_derivative(), DIPOLE);
    record["intensities"] = out.intensities().into();
    if out.terms.is_some() {
        record["terms"] = out
            .terms()
            .map(|(name, t)| (name.to_owned(), rows(t, x)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    record
}
