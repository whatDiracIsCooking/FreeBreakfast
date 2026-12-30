//! `multipoles.json`, the record of [`Multipoles`]' moments: built
//! from the `Output` for the write, read back into it for the load, and
//! held to the config's `origin` and `max_order` at setup; and the names
//! its lines share. In a module of its own, so that `multipoles.rs` stays
//! within a step file's length.

use fb_core::error_handling::{Error, Result, Status};
use fb_integrals_host::r_moment::{MAX_ORDER, components};
use serde::Deserialize;
use serde_json::json;

use super::{Moments, Multipoles, MultipolesOutput, at};
use crate::bus::Shared;
use crate::steps::densities::Scf;

/// Each order's name in `multipoles.json`, from the first.
pub(super) const ORDERS: [&str; MAX_ORDER] = ["dipole", "quadrupole", "octupole"];

/// A power's name, `[1, 1, 0]` as `"xy"`.
pub(super) fn label(power: [usize; 3]) -> String {
    let mut name = String::new();
    for (axis, n) in ['x', 'y', 'z'].into_iter().zip(power) {
        name.extend(std::iter::repeat_n(axis, n));
    }
    name
}

/// `multipoles.json`'s record of `out`'s method read back into `out`.
///
/// # Errors
/// [`parse`]'s.
pub(super) fn set_record(
    out: &mut MultipolesOutput,
    shared: &Shared,
    json: serde_json::Value,
) -> Status {
    let orders = parse(shared, json, out.method)?;
    let moments = &mut out.moments;
    for (k, order) in orders.iter().enumerate() {
        let range = at(k + 1);
        moments.electronic[range.clone()].copy_from_slice(&order.electronic);
        moments.nuclear[range.clone()].copy_from_slice(&order.nuclear);
        moments.total[range].copy_from_slice(&order.total);
    }
    Ok(())
}

/// Buckingham's traceless form of the quadrupole `q`, six components in
/// [`components`]`(2)`'s order: `Θ_ab = (3 Q_ab − δ_ab tr Q) / 2`.
fn traceless(q: &[f64]) -> [f64; 6] {
    let trace = q[0] + q[3] + q[5];
    let diagonal = [true, false, false, true, false, true];
    std::array::from_fn(|c| (3.0 * q[c] - if diagonal[c] { trace } else { 0.0 }) / 2.0)
}

/// `multipoles.json`'s name.
pub(super) const RECORD: &str = "multipoles.json";

/// The parts of one order in a record of `multipoles.json` a load reads.
#[derive(Deserialize)]
struct OrderRecord {
    electronic: Vec<f64>,
    nuclear: Vec<f64>,
    total: Vec<f64>,
}

/// The record of `method` in `multipoles.json`'s `json`, an order each
/// from the first, at `[multipoles]`' origin and `max_order`.
///
/// # Errors
/// `InvalidConfig`, naming `[multipoles]` and the file, for a `json` that
/// does not parse as the record,
/// is taken about another origin or to another order, holds other than an
/// order's components a part, or has no record of `method`.
#[expect(
    clippy::float_cmp,
    reason = "a record is loaded only for the origin it was written about, digit for digit"
)]
fn parse(shared: &Shared, json: serde_json::Value, method: &str) -> Result<Vec<OrderRecord>> {
    let options = shared.options::<Multipoles<Scf>>();
    let refused = |why: String| Error::config(format!("[multipoles] load = true: {why}"));
    let origin: [f64; 3] = serde_json::from_value(json["origin"].clone())
        .map_err(|e| refused(format!("'{RECORD}': origin: {e}")))?;
    let max_order = json["max_order"].as_u64();
    if origin != options.origin || max_order != Some(options.max_order as u64) {
        return Err(refused(format!(
            "'{RECORD}' is the record about {origin:?} to max_order {}, not about {:?} to {}",
            json["max_order"], options.origin, options.max_order
        )));
    }
    ORDERS
        .iter()
        .enumerate()
        .take(options.max_order)
        .map(|(k, name)| {
            let order: OrderRecord = serde_json::from_value(json[method][name].clone())
                .map_err(|e| refused(format!("'{RECORD}': {method}.{name}: {e}")))?;
            let want = components(k + 1).len();
            let lengths = [&order.electronic, &order.nuclear, &order.total].map(Vec::len);
            if lengths != [want; 3] {
                return Err(refused(format!(
                    "'{RECORD}': {method}.{name} holds {lengths:?} components a part, not {want}"
                )));
            }
            Ok(order)
        })
        .collect()
}

/// A load's `multipoles.json` read from `input` and held to the config
/// at setup, its record of `method`.
///
/// # Errors
/// [`parse`]'s, and the read's.
pub(super) fn check(shared: &Shared, method: &str) -> Status {
    parse(
        shared,
        crate::steps::read_record::<Multipoles<Scf>, _>(shared, RECORD)?,
        method,
    )
    .map(|_| ())
}

/// `moments`' record in `multipoles.json`: an object per order held, and
/// the traceless quadrupole from the second order on.
fn record_of(moments: &Moments) -> serde_json::Value {
    let mut record = json!({});
    for (k, name) in ORDERS.iter().enumerate().take(moments.max_order) {
        let order = k + 1;
        let labels: Vec<String> = components(order).into_iter().map(label).collect();
        record[name] = json!({
            "components": labels,
            "electronic": moments.electronic(order),
            "nuclear": moments.nuclear(order),
            "total": moments.total(order),
        });
    }
    if moments.max_order >= 2 {
        record["traceless_quadrupole"] = json!(traceless(moments.total(2)));
    }
    record
}

/// `multipoles.json` built from `out` and the table, its record keyed by
/// `out`'s method.
pub(super) fn record(out: &MultipolesOutput, shared: &Shared) -> serde_json::Value {
    let options = shared.options::<Multipoles<Scf>>();
    let mut record = json!({
        "origin": options.origin,
        "max_order": options.max_order,
    });
    record[out.method] = record_of(&out.moments);
    record
}
