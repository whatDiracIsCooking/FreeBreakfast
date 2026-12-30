//! The NEVPT2 Hessian's fixtures, as its device cases and the cubic's
//! refusals on them read them: a fixture's directory and reference, a
//! reference matrix by rows, and `[hessian] coordinates` as a TOML line.

use std::path::Path;

/// The light fixtures, the push gate's chain cases: their references
/// `light_nevpt2_hessian_reference.py`'s, beside their configs in
/// `tests/data/nevpt2_hessian_light/`.
const LIGHT: [&str; 2] = ["h4_skew_sto3g", "h3p_skew_631g_sa2"];

/// The directory under `tests/data/` holding `name`'s config.
pub(crate) fn fixtures(name: &str) -> &'static str {
    if LIGHT.contains(&name) {
        "nevpt2_hessian_light"
    } else {
        "nevpt2_hessian"
    }
}

/// `name`'s reference `<name>.json`: a light fixture's beside its config,
/// else `fb-mcscf`'s carried one.
pub(crate) fn reference(name: &str) -> serde_json::Value {
    let path = if LIGHT.contains(&name) {
        super::data(fixtures(name)).join(format!("{name}.json"))
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../mcscf/gpu/tests/data/nevpt2_hessian/{name}.json"
        ))
    };
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A reference matrix, by rows.
pub(crate) fn rows(value: &serde_json::Value) -> Vec<Vec<f64>> {
    (value.as_array().unwrap().iter())
        .map(|row| {
            (row.as_array().unwrap().iter())
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect()
}

/// `coordinates = q` as a TOML line, each double as Rust spells it, which
/// TOML reads back exactly.
pub(crate) fn key(q: &[Vec<f64>]) -> String {
    let rows: Vec<String> = (q.iter())
        .map(|row| {
            let r: Vec<String> = row.iter().map(|v| format!("{v:?}")).collect();
            format!("[{}]", r.join(", "))
        })
        .collect();
    format!("coordinates = [{}]\n", rows.join(", "))
}
