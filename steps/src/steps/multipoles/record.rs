//! `multipoles.json`, the record of [`MultipolesStep`]'s moments: built
//! from the `Output` for the write, read back into it for the load, and
//! held to the config's `origin` and `max_order` at setup; and the names
//! its lines share. In a module of its own, so that `multipoles.rs` stays
//! within a step file's length.

use fb_core::error_handling::{Error, Result, Status};
use fb_integrals_host::r_moment::{MAX_ORDER, components};
use serde::Deserialize;
use serde_json::json;

use super::{Moments, MultipolesOutput, MultipolesStep, at};
use crate::bus::Shared;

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

/// `multipoles.json`'s records read back into `out`'s, its `mp2` record
/// where `out` holds one.
///
/// # Errors
/// [`parse`]'s.
pub(super) fn set_record(
    out: &mut MultipolesOutput,
    shared: &Shared,
    json: serde_json::Value,
) -> Status {
    let record = parse(shared, json, out.mp2.is_some())?;
    let pairs = [
        Some((&mut out.scf, record.scf)),
        out.mp2.as_mut().zip(record.mp2),
    ];
    for (moments, orders) in pairs.into_iter().flatten() {
        for (k, order) in orders.iter().enumerate() {
            let range = at(k + 1);
            moments.electronic[range.clone()].copy_from_slice(&order.electronic);
            moments.nuclear[range.clone()].copy_from_slice(&order.nuclear);
            moments.total[range].copy_from_slice(&order.total);
        }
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

/// The fields of `multipoles.json` a load reads beside the origin and
/// `max_order` it holds to the config's: the SCF's record and, read for
/// [`Mp2MultipolesStep`](crate::Mp2MultipolesStep), the MP2 one, an order each from the first.
struct Record {
    scf: Vec<OrderRecord>,
    mp2: Option<Vec<OrderRecord>>,
}

/// `multipoles.json`'s `json` read as [`Record`] at `[multipoles]`' origin
/// and `max_order`, its `mp2` record with `mp2`.
///
/// # Errors
/// `InvalidConfig`, naming `[multipoles]` and the file, for a `json` that
/// does not parse as the record,
/// is taken about another origin or to another order, holds other than an
/// order's components a part, or, with `mp2`, has no `mp2` record.
fn parse(shared: &Shared, json: serde_json::Value, mp2: bool) -> Result<Record> {
    let options = shared.options::<MultipolesStep>();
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
    let orders = |part: &str| {
        ORDERS
            .iter()
            .enumerate()
            .take(options.max_order)
            .map(|(k, name)| {
                let order: OrderRecord = serde_json::from_value(json[part][name].clone())
                    .map_err(|e| refused(format!("'{RECORD}': {part}.{name}: {e}")))?;
                let want = components(k + 1).len();
                let lengths = [&order.electronic, &order.nuclear, &order.total].map(Vec::len);
                if lengths != [want; 3] {
                    return Err(refused(format!(
                        "'{RECORD}': {part}.{name} holds {lengths:?} components a part, not {want}"
                    )));
                }
                Ok(order)
            })
            .collect::<Result<Vec<_>>>()
    };
    Ok(Record {
        scf: orders("scf")?,
        mp2: if mp2 { Some(orders("mp2")?) } else { None },
    })
}

/// A load's `multipoles.json` read from `input` and held to the config
/// at setup, its `mp2` record with `mp2`.
///
/// # Errors
/// [`parse`]'s, and the read's.
pub(super) fn check(shared: &Shared, mp2: bool) -> Status {
    parse(
        shared,
        crate::steps::read_record::<MultipolesStep, _>(shared, RECORD)?,
        mp2,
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

/// `multipoles.json` built from `out` and the table.
pub(super) fn record(out: &MultipolesOutput, shared: &Shared) -> serde_json::Value {
    let options = shared.options::<MultipolesStep>();
    let mut record = json!({
        "origin": options.origin,
        "max_order": options.max_order,
        "scf": record_of(&out.scf),
    });
    if let Some(mp2) = &out.mp2 {
        record["mp2"] = record_of(mp2);
    }
    record
}
