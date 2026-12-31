//! The frames `[nevpt2_response] start = "input"` reads (`docs/nevpt2_gradient.md`,
//! "Config"): the shape of this run's columns ([`shape`]), a directory's
//! files and record checked against them ([`held`]), and the earlier points
//! the start is extrapolated over ([`earlier`]): with `[casscf]
//! earlier_input`'s directories holding a `nevpt2_response.json`, each
//! column starts from Σ_j w_j T(λ_j), the first `input`'s, each carried
//! straight to this geometry. Without one, the first two steps of a
//! trajectory among them, the start is `input`'s alone.

use std::path::{Path, PathBuf};

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_mcscf::orbital_pairs::Pairs;
use serde_json::Value;

use super::super::coupling::{HPQ_Z_CI, HPQ_Z_ORBITAL};
use super::super::files::{RECORD, Z_CI, Z_ORBITAL};
use super::super::options::Nevpt2ResponseStart;
use super::super::qd::states;
use super::super::{Nevpt2ResponseStep, nac};
use super::CI;
use crate::bus::{Config, Dims};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::options::ORBITALS;
use crate::steps::{check_file, read_json};

/// `n_ao`, the packed pairs and one root's CI length over `config`'s
/// `[casscf]` space; none where it does not fit (the CASSCF's refusal).
pub(super) fn shape(config: &Config, dims: &Dims) -> Option<(usize, usize, usize)> {
    let space = config.options::<CasscfStep>().space(config, dims).ok()?;
    let count = Pairs::new(dims.n_ao, space.n_core, space.n_act)
        .ok()?
        .count();
    let set = |k: usize| StringSet::new(space.n_act, k).map_or(0, |s| s.count());
    let dim = set(space.electrons.0) * set(space.electrons.1);
    Some((dims.n_ao, count, dim))
}

/// The earlier points' directories, `[casscf] earlier_input`'s, the later
/// run's first, under `start = "input"`: those before the first that holds
/// no `nevpt2_response.json`, since the weights are of consecutive points.
pub(super) fn earlier(config: &Config) -> &[PathBuf] {
    if config.options::<Nevpt2ResponseStep>().start != Nevpt2ResponseStart::Input {
        return &[];
    }
    let dirs = &config.options::<CasscfStep>().earlier_input;
    let held = dirs.iter().take_while(|d| d.join(RECORD).is_file());
    &dirs[..held.count()]
}

/// `dir`'s record, its files checked of this run's frame: the CASSCF's
/// orbitals and CI, each column's Z and z over `(n, count, dim)` and the
/// record's columns `config`'s; each refusal `refused`'s.
pub(super) fn held(
    config: &Config,
    (n, count, dim): (usize, usize, usize),
    dir: &Path,
    refused: impl Fn(String) -> Error + Copy,
) -> Result<Value> {
    let roots = config.options::<CasscfStep>().nroots;
    let states = states(config);
    let each = |len: usize| match states.len() {
        1 => Vec::from([len]),
        k => Vec::from([len, k]),
    };
    check_file(dir, ORBITALS, &[n, n], refused)?;
    check_file(dir, CI, &[dim, roots], refused)?;
    if nac::solves_state(config) {
        check_file(dir, Z_ORBITAL, &each(count), refused)?;
        check_file(dir, Z_CI, &each(roots * dim), refused)?;
    }
    if nac::states(config).is_some() {
        check_file(dir, HPQ_Z_ORBITAL, &[count], refused)?;
        check_file(dir, HPQ_Z_CI, &[roots * dim], refused)?;
    }
    let path = dir.join(RECORD);
    check_file(dir, RECORD, &[], refused)?;
    let record: Value = read_json(&path, refused)?;
    let (got, want) = (frame_of(&record), wanted(config));
    if got != want {
        return Err(refused(format!(
            "'{}' is of {got}, not the config's {want}",
            path.display()
        )));
    }
    Ok(record)
}

/// The columns a record holds, as [`wanted`] spells the config's.
fn frame_of(record: &Value) -> String {
    let qd = &record["quasi_degenerate"];
    let states = match &record["states"] {
        Value::Null => qd["state"].as_u64().map(|k| Vec::from([k])),
        s => s
            .as_array()
            .map(|s| s.iter().filter_map(Value::as_u64).collect()),
    };
    // A coupling alone's QD part holds no state's mix.
    let mix = |m: &Value| m.as_array().is_some_and(|m| !m.is_empty());
    let solved = states.filter(|_| mix(&qd["mix"]));
    let coupling = &record["coupling"];
    let coupling =
        (!coupling.is_null()).then(|| (coupling["states"].clone(), coupling["pieces"].clone()));
    spelled(solved, coupling.map(|(s, p)| (s.to_string(), p.as_bool())))
}

/// The columns `config` solves.
fn wanted(config: &Config) -> String {
    let solved =
        nac::solves_state(config).then(|| states(config).iter().map(|&k| k as u64).collect());
    let pieces = config
        .options::<crate::steps::nac::Nac<crate::steps::densities::Nevpt2>>()
        .pieces;
    let coupling = nac::states(config).map(|(p, q)| (format!("[{p},{q}]"), Some(pieces)));
    spelled(solved, coupling)
}

/// The QD states `solved` and the coupling, its pair and `pieces`.
fn spelled(solved: Option<Vec<u64>>, coupling: Option<(String, Option<bool>)>) -> String {
    let states = solved.map_or("no state's column".to_owned(), |s| format!("states {s:?}"));
    let coupling = coupling.map_or("no coupling".to_owned(), |(s, p)| {
        format!("the coupling {s} at pieces = {p:?}")
    });
    format!("{states} and {coupling}")
}
