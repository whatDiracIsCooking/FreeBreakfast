//! The `cubic` step's record and its groups' accessors, the pieces of its
//! file list (the parent's "Its files"), apart from the step's work so
//! `cubic.rs` stays within its length's ceiling.

use fb_core::error_handling::Status;
use fb_core::primitives::max_abs;
use fb_scf::cubic::reduced_constant;
use serde_json::{Value, json};

use super::{Cubic, CubicOutput, RECORD, Record};
use crate::bus::{Config, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::nevpt2::cubic::terms;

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

/// The groups' files under `[cubic] terms`, `cubic_<group>.npy`, `x³`
/// each: the four groups', or beside `[nevpt2]` its terms'.
pub(super) fn group_files(config: &Config, x: usize) -> Vec<File<CubicOutput>> {
    let arrays: [HostArray<CubicOutput>; 15] = [
        (group::<0>, group_mut::<0>),
        (group::<1>, group_mut::<1>),
        (group::<2>, group_mut::<2>),
        (group::<3>, group_mut::<3>),
        (group::<4>, group_mut::<4>),
        (group::<5>, group_mut::<5>),
        (group::<6>, group_mut::<6>),
        (group::<7>, group_mut::<7>),
        (group::<8>, group_mut::<8>),
        (group::<9>, group_mut::<9>),
        (group::<10>, group_mut::<10>),
        (group::<11>, group_mut::<11>),
        (group::<12>, group_mut::<12>),
        (group::<13>, group_mut::<13>),
        (group::<14>, group_mut::<14>),
    ];
    let casscf = config.options::<CasscfStep>();
    let dynamic = casscf.dynamic_weights_beta.is_some();
    let names: &[&'static str] = match config.written::<crate::steps::nevpt2::Nevpt2Step>() {
        true if casscf.nroots > 1 && dynamic => &terms::QD_DYNAMIC_FILES,
        true if casscf.nroots > 1 => &terms::QD_FILES,
        true => &terms::FILES,
        false => &[
            "cubic_e3.npy",
            "cubic_e2.npy",
            "cubic_e1.npy",
            "cubic_e0.npy",
        ],
    };
    let shape = Vec::from([x, x, x]);
    (names.iter().zip(arrays))
        .map(|(name, g)| File::host(name, shape.clone(), true, g))
        .collect()
}

/// `cubic.json` from `out` (`docs/step_files.md`, "Files"): `asymmetry`,
/// `sum_rule`, `max_abs`, `normal_modes` (`frequencies` in cm⁻¹, `modes`,
/// L as `3 n_atom` rows of a value a mode in Da^(−1/2), `phi` and
/// `phi_cm`, each `n_modes` nested thrice, and `units`), and under
/// `[cubic] terms` `terms`, each group's Frobenius norm, for E3, E2 and
/// E1 of the SCF's `df_cubic`'s Coulomb and exchange parts' too; beside
/// `[casscf]`, `root`, at a state average `weights`, and computed,
/// `response_residual` and `residual_estimate`, at a state average's root
/// `response_products` and beside an eliminated pair `phi` and `chi`;
/// beside `[nevpt2]` its keys (`nevpt2::cubic::sum`'s).
pub(super) fn build(out: &CubicOutput, shared: &Shared) -> Value {
    let x = 3 * shared.dims.n_atom;
    let m = out.n_modes;
    let w = out.frequencies();
    let phi = out.normal_mode_constants();
    let phi_cm: Vec<f64> = (0..m * m * m)
        .map(|n| reduced_constant(phi[n], [w[n / (m * m)], w[(n / m) % m], w[n % m]]))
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
        "max_abs": max_abs(&out.total),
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
        for (g, (name, group)) in (out.names.iter())
            .zip(groups.chunks_exact(x * x * x))
            .enumerate()
        {
            let mut term = json!({ "norm": group.iter().map(|e| e * e).sum::<f64>().sqrt() });
            if let Some([coulomb, exchange]) = out.parts.as_ref().and_then(|p| p.get(g)) {
                (term["coulomb"], term["exchange"]) = (json!(coulomb), json!(exchange));
            }
            terms.insert((*name).to_owned(), term);
        }
        record["terms"] = terms.into();
    }
    if let Some(root) = out.root {
        record["root"] = json!(root);
        let weights = &shared.options::<CasscfStep>().weights;
        if !weights.is_empty() {
            record["weights"] = json!(weights);
        }
    }
    if let Some((beta, weights)) = &out.dynamic {
        record["beta"] = json!(beta);
        record["weights"] = json!(&weights[..]);
    }
    if let Some([residual, estimate]) = out.residuals {
        record["response_residual"] = json!(residual);
        record["residual_estimate"] = json!(estimate);
    }
    if let Some((products, block)) = out.averaged {
        record["response_products"] = json!(products);
        if let Some((phi, chi)) = block {
            (record["phi"], record["chi"]) = (json!(phi), json!(chi));
        }
    }
    for (key, value) in out.nevpt2.iter().flatten() {
        record[key] = value.clone();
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
    let record: Record = files::read_back::<Cubic<Scf>, _>(RECORD, record)?;
    (out.asymmetry, out.sum_rule) = (record.asymmetry, record.sum_rule);
    Ok(())
}
