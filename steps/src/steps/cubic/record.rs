//! The `cubic` step's record and its groups' accessors, the pieces of its
//! file list (the parent's "Its files"), apart from the step's work so
//! `cubic.rs` stays within its length's ceiling.

use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::error_handling::{Error, Status};
use serde_json::{Value, json};

use super::{CubicOutput, CubicStep, GROUPS, RECORD, Record};
use crate::bus::Shared;
use crate::steps::Entry;

/// `Φ_ijk` of hartree/(bohr³ Da^(3/2)) in the reduced coordinates, cm⁻¹,
/// at the modes' wavenumbers `w` in cm⁻¹: `Φ / (m_u/m_e)^(3/2) / √|ω_i ω_j
/// ω_k|` in hartree, ω in hartree, times the wavenumbers a hartree.
fn reduced(phi: f64, w: [f64; 3]) -> f64 {
    let per = WAVENUMBERS_PER_HARTREE;
    let omega = w.iter().map(|f| f.abs() / per).product::<f64>().sqrt();
    phi / ELECTRON_MASSES_PER_DALTON.powf(1.5) / omega * per
}

/// `a`, `rows × cols` row by row, as nested rows.
fn rows(a: &[f64], cols: usize) -> Value {
    Value::from(
        a.chunks_exact(cols.max(1))
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>(),
    )
}

/// Group `G` of `out` under `[cubic] terms` (the module doc's "Its
/// files"), as summed; empty without it.
pub(super) fn group<const G: usize>(out: &CubicOutput) -> &[f64] {
    let x3 = out.total.len();
    out.groups.as_deref().map_or(&[], |g| &g[G * x3..][..x3])
}

/// Group `G` of `out`, for the load, which `[cubic] terms` refuses.
pub(super) fn group_mut<const G: usize>(out: &mut CubicOutput) -> &mut [f64] {
    let x3 = out.total.len();
    out.groups
        .as_deref_mut()
        .map_or(&mut [], |g| &mut g[G * x3..][..x3])
}

/// `cubic.json` from `out` (`docs/step_files.md`, "Files"): `asymmetry`,
/// `sum_rule`, `max_abs`, `normal_modes` (`frequencies` in cm⁻¹, `modes`,
/// L as `3 n_atom` rows of a value a mode in Da^(−1/2), `phi` and
/// `phi_cm`, each `n_modes` nested thrice, and `units`), and under
/// `[cubic] terms` `terms`, each group's Frobenius norm, for E3, E2 and
/// E1 `df_cubic`'s Coulomb and exchange parts' too.
pub(super) fn build(out: &CubicOutput, shared: &Shared) -> Value {
    let x = 3 * shared.dims.n_atom;
    let m = out.n_modes;
    let w = out.frequencies();
    let phi = out.normal_mode_constants();
    let phi_cm: Vec<f64> = (0..m * m * m)
        .map(|n| reduced(phi[n], [w[n / (m * m)], w[(n / m) % m], w[n % m]]))
        .collect();
    let cube = |a: &[f64]| {
        Value::from(
            a.chunks_exact((m * m).max(1))
                .map(|s| rows(s, m))
                .collect::<Vec<_>>(),
        )
    };
    // L, x × m column after column, as x rows of m.
    let modes: Vec<f64> = (0..x * m).map(|n| out.modes[n / m + x * (n % m)]).collect();
    let mut record = json!({
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "max_abs": out.total.iter().fold(0.0_f64, |a, e| a.max(e.abs())),
        "normal_modes": {
            "frequencies": w,
            "modes": rows(&modes, m),
            "phi": cube(phi),
            "phi_cm": cube(&phi_cm),
            "units": {
                "frequencies": "cm^-1",
                "modes": "Da^-1/2",
                "phi": "hartree/(bohr^3 Da^3/2)",
                "phi_cm": "cm^-1",
            },
        },
    });
    if let Some(groups) = out.groups.as_ref() {
        let mut terms = serde_json::Map::new();
        for (g, (name, group)) in GROUPS
            .iter()
            .zip(groups.chunks_exact(x * x * x))
            .enumerate()
        {
            let mut term = json!({ "norm": group.iter().map(|e| e * e).sum::<f64>().sqrt() });
            if let Some([coulomb, exchange]) = out.parts.get(g) {
                (term["coulomb"], term["exchange"]) = (json!(coulomb), json!(exchange));
            }
            terms.insert((*name).to_owned(), term);
        }
        record["terms"] = terms.into();
    }
    record
}

/// `cubic.json`'s `asymmetry` and `sum_rule` into `out`, the fields a
/// load reads; the rest are a report's.
///
/// # Errors
/// `InvalidConfig`, naming `[cubic]` and the file, for a record that is
/// not the record.
pub(super) fn set(out: &mut CubicOutput, _: &Shared, record: Value) -> Status {
    let record: Record = serde_json::from_value(record).map_err(|e| {
        Error::config(format!(
            "[{}] load = true: '{RECORD}': {e}",
            CubicStep::TABLE
        ))
    })?;
    (out.asymmetry, out.sum_rule) = (record.asymmetry, record.sum_rule);
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's run"
    )]

    use super::reduced;
    use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};

    /// The reduced constant of a mode at 1 hartree of ω in atomic units:
    /// Φ in hartree/(bohr³ m_e^(3/2)), so φ in cm⁻¹ is Φ's hartree times
    /// the wavenumbers a hartree.
    #[test]
    fn the_reduced_constant_at_one_hartree_is_phi_in_atomic_units() {
        let w = WAVENUMBERS_PER_HARTREE;
        let phi = ELECTRON_MASSES_PER_DALTON.powf(1.5);
        let got = reduced(phi, [w, -w, w]);
        assert!((got / w - 1.0).abs() < 1e-14, "{got}");
    }
}
