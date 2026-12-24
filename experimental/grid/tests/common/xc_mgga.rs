//! What the meta-GGAs' tests (`tests/xc_tpss.rs`, `tests/xc_r2scan.rs`)
//! share: the `mgga` goldens by row (`tests/data/README.md`, "The
//! meta-GGAs"), and the two checks each functional owes. A test takes this
//! file by path, as `common/xc_spin.rs`.

use std::f64::consts::PI;
use std::path::PathBuf;

use fb_grid::xc::{Functional, XcTau};

/// The golden's `s` and α ladders; its rows leave out (0, 0).
const S: [f64; 6] = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0];
const ALPHA: [f64; 8] = [0.0, 0.25, 0.5, 1.0, 1.5, 2.25, 3.0, 5.0];

/// `[e, vrho, vsigma, vtau]`, [`values`]' order.
pub const NAMES: [&str; 4] = ["e", "vrho", "vsigma", "vtau"];

/// One row of a golden: the point, its place on the ladders, and libxc's
/// values by [`NAMES`].
pub struct Row {
    pub rho: f64,
    pub sigma: f64,
    /// The σ libxc evaluated: `sigma`, at least its `sigma_threshold²`.
    pub clamped: f64,
    pub tau: f64,
    pub s: f64,
    pub alpha: f64,
    pub values: [f64; 4],
}

impl Row {
    /// What turns each of [`NAMES`] into an energy density: 1, `ρ`, `σ` at
    /// `s = 1`, `τ_unif` (both finite at `s = 0`, as `tests/xc_pbe.rs`'s σ₁).
    pub fn units(&self) -> [f64; 4] {
        let k_f2 = (3.0 * PI * PI).powf(2.0 / 3.0);
        let r23 = self.rho.powf(2.0 / 3.0);
        [
            1.0,
            self.rho,
            4.0 * k_f2 * self.rho * self.rho * r23,
            0.3 * k_f2 * self.rho * r23,
        ]
    }
}

pub fn values(xc: XcTau) -> [f64; 4] {
    [xc.e, xc.vrho, xc.vsigma, xc.vtau]
}

/// The rows of `xc_mgga_<name>.npy`, in its order; `sigma_threshold` is
/// libxc's for the functional (`xc.json`).
pub fn golden(name: &str, sigma_threshold: f64) -> Vec<Row> {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(format!("xc_mgga_{name}.npy"));
    let array = fb_io::npy::read_npy(&file).expect("the golden reads");
    let n = array.shape[0];
    let ladder: Vec<(f64, f64)> = S
        .iter()
        .flat_map(|&s| ALPHA.map(|a| (s, a)))
        .skip(1)
        .collect();
    assert_eq!((n % ladder.len(), array.shape[1]), (0, 7), "{name}");
    // First axis fastest: column c is data[c * n..].
    let at = |c: usize, i: usize| array.data[c * n + i];
    (0..n)
        .map(|i| {
            let (s, alpha) = ladder[i % ladder.len()];
            Row {
                rho: at(0, i),
                sigma: at(1, i),
                clamped: at(1, i).max(sigma_threshold * sigma_threshold),
                tau: at(2, i),
                s,
                alpha,
                values: [3, 4, 5, 6].map(|c| at(c, i)),
            }
        })
        .collect()
}

/// `functional` at every row of `rows`, each of its four values within
/// `bar(row)` of libxc's, at the σ libxc took; the largest error over its bar, by value.
pub fn check_golden(functional: Functional, rows: &[Row], bar: impl Fn(&Row) -> [f64; 4]) {
    let mut worst = [0.0f64; 4];
    for row in rows {
        let got = values(functional.eval_tau(row.rho, row.clamped, row.tau));
        let bar = bar(row);
        for c in 0..4 {
            let error = (got[c] - row.values[c]).abs();
            assert!(
                error <= bar[c],
                "{functional:?} rho {:e} s {} alpha {}: {} {} vs {} (off by {error:.1e}, bar {:.1e})",
                row.rho,
                row.s,
                row.alpha,
                NAMES[c],
                got[c],
                row.values[c],
                bar[c]
            );
            if bar[c] > 0.0 {
                worst[c] = worst[c].max(error / bar[c]);
            }
        }
    }
    println!(
        "{functional:?}: worst error over its bar, {NAMES:?}: {:?}, {} rows",
        worst.map(|w| format!("{w:.1e}")),
        rows.len()
    );
}

/// The step of [`check_partials`], relative to `ρ`, to `σ` and to `τ_unif`.
const ETA: f64 = 1e-4;

/// Check (a): `vrho`, `vsigma` and `vtau` at the golden's points against
/// five-point central differences `D(h)` of `e` in ρ, σ and τ, each at the
/// other two fixed. A point at `α = 0` has none, `τ` being at its bound, and
/// at `s = 0` none in `σ`; at the others `2h` stays inside: it moves α by at
/// most `(5/3)(s² + α) 2η`, 0.01.
///
/// The bar at each point is the sum of
///
/// - truncation, from the difference itself, as `tests/ks.rs`' check (a):
///   `D(2h) − D(h) = 15 K h⁴ + O(h⁶)`, taken whole, 15 times `K h⁴`;
/// - rounding: `e` to four ulps of `scale(row)`, the size of the terms it is
///   summed from, times the stencil's `18/12`, over `h`.
///
/// The bar is itself held to
/// `1e-6` of `|e|` over the variable, so that it says something.
pub fn check_partials(functional: Functional, rows: &[Row], scale: impl Fn(&Row) -> f64) {
    let (mut worst, mut largest, mut checked) = ([0.0f64; 3], 0.0f64, 0);
    for row in rows.iter().filter(|r| r.alpha > 0.0) {
        let units = row.units();
        let got = values(functional.eval_tau(row.rho, row.sigma, row.tau));
        let point = [row.rho, row.sigma, row.tau];
        let steps = [ETA * row.rho, ETA * row.sigma, ETA * units[3]];
        for v in 0..3 {
            if steps[v] == 0.0 {
                continue;
            }
            let difference = |h: f64| {
                super::common::five_point(h, |x| {
                    let mut at = point;
                    at[v] += x;
                    functional.eval_tau(at[0], at[1], at[2]).e
                })
            };
            let d = difference(steps[v]);
            let rounding = 4.0 * f64::EPSILON * 1.5 * scale(row) / steps[v];
            let bar = (difference(2.0 * steps[v]) - d).abs() + rounding;
            let error = (d - got[v + 1]).abs();
            assert!(
                error <= bar,
                "{functional:?} rho {:e} s {} alpha {}: {} {} vs {d} (off by {error:.1e}, bar {bar:.1e})",
                row.rho,
                row.s,
                row.alpha,
                NAMES[v + 1],
                got[v + 1]
            );
            worst[v] = worst[v].max(error / bar);
            // σ's step is over σ, not its unit: s² of it.
            let size = if v == 1 { row.sigma } else { units[v + 1] };
            largest = largest.max(bar * size / row.values[0].abs());
            checked += 1;
        }
    }
    println!(
        "{functional:?}: worst error over its bar, vrho, vsigma, vtau {:?}, the largest \
         bar {largest:.1e} of e, {checked} differences",
        worst.map(|w| format!("{w:.1e}"))
    );
    assert!(largest <= 1e-6, "{functional:?}: a bar of {largest:.1e}");
}

/// Every value of `functional` is finite at a density decaying as a
/// molecule's does, down past the least one evaluated: `ρ` from 1e-300 to
/// 1e3, `|∇ρ|/ρ` of 0 and 1e-3 to 1e4 per bohr, `τ` 0 and from half its bound
/// `σ/(8ρ)` up to 1e8 ρ; and is zero at ρ <= 0.
pub fn check_finite(functional: Functional) {
    for k in -300..=3 {
        let rho = 10f64.powi(k);
        for slope in [0.0, 1e-3, 0.1, 1.0, 10.0, 1e4] {
            let sigma = (slope * rho) * (slope * rho);
            let bound = slope * slope / 8.0 * rho;
            for tau in [0.0, 0.5 * bound, bound, 1.5 * bound, rho, 1e8 * rho] {
                let got = functional.eval_tau(rho, sigma, tau);
                assert!(
                    values(got).iter().all(|v| v.is_finite()),
                    "{functional:?} rho {rho:e} sigma {sigma:e} tau {tau:e}: {got:?}"
                );
            }
        }
    }
    for rho in [0.0, -1e-14, -3.0] {
        assert_eq!(functional.eval_tau(rho, 1.0, 1.0), XcTau::default());
    }
}

/// `functional` needs τ, and every entry point but `eval_tau` refuses it by
/// its name.
pub fn check_refusals(functional: Functional) {
    assert!(functional.needs_tau());
    let (rho, sigma) = ([0.2, 0.1], [0.1, 0.0, 0.1]);
    let entries: [&dyn Fn() -> f64; 5] = [
        &|| functional.eval(0.3, 0.2).e,
        &|| functional.eval2(0.3, 0.2).0.e,
        &|| functional.eval3(0.3, 0.2).0.e,
        &|| functional.eval_spin(rho, sigma).e,
        &|| functional.eval_spin2(rho, sigma).0.e,
    ];
    for entry in entries {
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(entry));
        let payload = refused.expect_err("a refusal");
        let message = payload.downcast_ref::<String>().expect("a message");
        assert!(
            message.contains(&format!("{functional:?} is a meta-GGA")),
            "{message}"
        );
    }
}
