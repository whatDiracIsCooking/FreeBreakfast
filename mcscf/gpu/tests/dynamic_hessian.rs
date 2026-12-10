//! The dynamic weights' Hessian corrections (`fb_mcscf::dynamic_hessian`)
//! on the dense prototype's per-root inputs: host arithmetic, no GPU.
//!
//! `tests/data/dw_casscf_hessian_corrections.json` is
//! `tools/emit/casscf_hessian_prototype.py --fixture`'s: the skew H₂CO
//! SA-2 CAS(4,3), STO-3G, root 0 at β = 3 and 10 Eh⁻¹, its per-root
//! scalars over the 12 coordinates and the three field components, and the
//! W′ and W″ terms the prototype assembles from them term by term.

use fb_mcscf::dynamic_hessian::{Roots, corrections, right_hand_side};
use fb_mcscf::dynamic_weights::DynamicWeights;
use serde_json::Value;

/// The fixture's cases.
fn cases() -> Vec<Value> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/dw_casscf_hessian_corrections.json"
    );
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    doc["cases"].as_array().unwrap().clone()
}

/// A flat array of `case[key]`, its first index fastest: `[r][x]` to
/// `r + R x`, `[r][s][t]` to `r + R s + R² t`.
fn flat(case: &Value, key: &str) -> Vec<f64> {
    fn values(v: &Value, out: &mut Vec<f64>) {
        match v.as_array() {
            Some(items) => items.iter().for_each(|item| values(item, out)),
            None => out.push(v.as_f64().unwrap()),
        }
    }
    let mut shape = Vec::new();
    let mut at = &case[key];
    while let Some(items) = at.as_array() {
        shape.push(items.len());
        at = &items[0];
    }
    let mut row_major = Vec::new();
    values(&case[key], &mut row_major);
    // Each place, first index fastest, from its row-major place.
    (0..row_major.len())
        .map(|to| {
            let (mut rest, mut from) = (to, 0);
            for (i, n) in shape.iter().enumerate() {
                from += (rest % n) * shape[i + 1..].iter().product::<usize>();
                rest /= n;
            }
            row_major[from]
        })
        .collect()
}

/// The largest |a − b| over the largest |b|.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

/// Each case's per-root scalars, and the weights at its β.
fn inputs(case: &Value) -> (DynamicWeights, [Vec<f64>; 6]) {
    let beta = case["beta"].as_f64().unwrap();
    let keys = [
        "energies",
        "energy_x",
        "z_g",
        "z_g_x",
        "g_lambda",
        "z_h_lambda",
    ];
    (
        DynamicWeights::new(beta).unwrap(),
        keys.map(|k| flat(case, k)),
    )
}

fn roots(arrays: &[Vec<f64>; 6]) -> Roots<'_> {
    Roots {
        energies: &arrays[0],
        energy_x: &arrays[1],
        z_g: &arrays[2],
        z_g_x: &arrays[3],
        g_lambda: &arrays[4],
        z_h_lambda: &arrays[5],
    }
}

/// W′, W″, the right-hand side's coefficients and each correction term
/// against the prototype's, to 1e-12 of its largest element: the same
/// arithmetic, summed in another order (the prototype's terms are L_xy's,
/// L_xλ λ's and λᵀ L_λλ λ's apart), so rounding apart, about 1e-16 of
/// the pieces, which are at most a few times the sum. And the mix's u,
/// the Z-vector's, is W′ᵀ a at the fixture's a = z·g, to 1e-12: the
/// prototype's u is of a from its `R × R` solve, the fixture's a of the
/// z that solve gives, two routes apart by the solves' rounding.
#[test]
fn the_corrections_match_the_prototypes() {
    for case in cases() {
        let name = case["name"].as_str().unwrap().to_owned();
        let (dw, arrays) = inputs(&case);
        let energies = &arrays[0];
        let r = energies.len();
        let jacobian = dw.jacobian(energies);
        let hessian = dw.hessian(energies);
        for (got, key) in [(&jacobian, "jacobian"), (&hessian, "second_derivative")] {
            let off = relative(got, &flat(&case, key));
            assert!(off <= 1e-12, "{name}: {key} {off:e}");
        }
        let rhs = right_hand_side(dw, energies, &arrays[1]);
        let off = relative(&rhs, &flat(&case, "rhs"));
        assert!(off <= 1e-12, "{name}: rhs {off:e}");
        let h = corrections(dw, &roots(&arrays));
        for (got, key) in [
            (&h.w_prime, "w_prime"),
            (&h.w_double_prime, "w_double_prime"),
        ] {
            let off = relative(got, &flat(&case, key));
            assert!(off <= 1e-12, "{name}: {key} {off:e}");
        }
        let u: Vec<f64> = (0..r)
            .map(|s| (0..r).map(|k| jacobian[k + r * s] * arrays[2][k]).sum())
            .collect();
        let off = relative(&u, &flat(&case, "u"));
        assert!(off <= 1e-12, "{name}: u {off:e}");
    }
}

/// At β → 0 (1e-6 Eh⁻¹) every correction is under 1e-10 of the
/// fixed-weight Hessian's largest element: W′ and W″ carry β² and the
/// gaps a few tenths of a hartree, so the terms are some 1e-13 of the
/// prototype's scalars, which are of the Hessian's size.
#[test]
fn the_corrections_vanish_as_beta_does() {
    for case in cases() {
        let name = case["name"].as_str().unwrap().to_owned();
        let (_, arrays) = inputs(&case);
        let dw = DynamicWeights::new(1e-6).unwrap();
        let fixed = flat(&case, "fixed");
        let scale = fixed.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let h = corrections(dw, &roots(&arrays));
        let rhs = right_hand_side(dw, &arrays[0], &arrays[1]);
        for (got, what) in [
            (&h.w_prime, "W′"),
            (&h.w_double_prime, "W″"),
            (&rhs, "the right-hand side"),
        ] {
            let largest = got.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(
                largest <= 1e-10 * scale,
                "{name}: {what} {largest:e} at max |H| {scale:e}"
            );
        }
    }
}
