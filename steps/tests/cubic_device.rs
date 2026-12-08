//! `calculation = "cubic"` on a card (tier 4): the whole DF-RHF cubic
//! force constants against #2796's generated references, Richardson central
//! differences of this tree's own analytic Hessian
//! (`tools/emit/rhf_cubic_reference.py`; `tests/data/cubic_reference.json`
//! and `cubic_reference_{h2o,h2co}.npy`, loaded, never recomputed,
//! `docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"; `cubic_reference_guard.rs` holds their inputs' hash):
//!
//! - the skew water in cc-pVDZ / cc-pVDZ-JKFIT, the full tensor, the
//!   family's representative;
//! - the skew formaldehyde in cc-pVTZ / cc-pVTZ-JKFIT, f orbital shells and
//!   g aux shells, `Σ_x E^xyz v_x` along each of the json's three unit
//!   directions v, a slow case (`docs/testing.md`, "Slow cases").
//!
//! Each runs the case's own config from the json, `calculation = "cubic"`
//! prepended, unscreened as the reference is, at the reference's `[scf]`
//! and `[hessian]` tolerances divided by [`TIGHT`], 30: the generator's own
//! tight pair, which it reached on both molecules. Each holds its run's
//! Hessian to the json's `hessian` first, the guard, within twice the
//! json's `epsilon`: that is the centre's Hessian error the reference
//! measured against a run at these same tolerances, and a run at them is
//! off its own exact Hessian by a thirtieth of it, so two such Hessians are
//! within `2 ε`; a change to the chain past that is one the reference has
//! not seen.
//!
//! **The bar, one run, by analysis** (`docs/cubic.md`, "The bars"), twice
//! the sum of each side's error bound, per element:
//!
//! - **The reference's** is its json's `bound`, the Richardson
//!   difference's truncation and its Hessians' error over h (4.3e-9 on the
//!   water, 3.5e-9 along a direction on the formaldehyde).
//! - **The analytic tensor's solves.** The 2n + 1 cubic is first order in
//!   the CPHF's residual τ, `12 τ ‖B^yz‖ / λ_min(M)`, the page's
//!   [`PER_UNIT`] = 600 per unit residual at `‖B^yz‖` of a few
//!   hartree/bohr² and `λ_min` near 0.1 hartree (`docs/cubic.md`, "The
//!   CPHF's residual"). The SCF's stopping commutator g leaves an orbital
//!   gradient of `√2 g` (`common::dimer::convergence_error`), which the
//!   form does not make stationary either: it reaches the tensor through
//!   the third-order response as τ reaches it through the second, the same
//!   estimate per unit. So `600 (τ + √2 g)`, τ the run's largest column
//!   residual and g its commutator, about 5e-9 at the 3.3e-12 of each the
//!   tight pair asks: the reference's own size, which the CPHF's linear
//!   rate makes the cheapest place to stop (the SCF stalls near 1.3e-12 on
//!   the formaldehyde).
//! - **The fit's rounding.** E1's fit terms are products such as `d^yᵀ M^x
//!   d^z`, each first-order fit `M⁻¹ (·)`, so a float64 evaluation carries
//!   `ε κ(M)` times the products' scale before they cancel (#2804):
//!   `tests/data/df_cubic.json` records it on this same water and sets,
//!   1.0e-8 and 1.4e-8 for Coulomb's and exchange's parts at its `κ(M)` of
//!   2.4e6. The products' scale per unit `ε κ(M)` is read from it and
//!   carried to each case's metric, `κ(M)` estimated by power iterations
//!   on the run's own aux set: `ε κ(M) s`, about 2.5e-8 on the water.
//! - **The kernels' rounding**, `ε √N κ t` (`cubic_explicit_device.rs`):
//!   N = `n_ao² n_aux` terms an element sums, κ the product of the solid
//!   harmonics' column norms at the highest orbital l twice and the
//!   highest aux l (1.7, 3.9 and 6.9 at d, f and g), the largest over
//!   every triple of atoms, one all on one atom among them, and t the
//!   largest term an element's atomic adds carry. That is a centres' term,
//!   not an element (#2835): the kernels add each centre's component of a
//!   cell atomically, the bra's, the ket's and the aux centre's, which is
//!   minus the other two, and where an element's indices share an atom translational
//!   invariance cancels them down to the element only after they are
//!   added. So t is estimated as `ρ Σ_g max|E_g|`:
//!   - `Σ_g max|E_g|`, the device groups' largest elements summed, each
//!     group's adds a walk of its own: `df_cubic`'s E3, E2 and E1 fit
//!     parts, Coulomb's and exchange's, and `cubic_response`'s E1 and E0.
//!     They cancel in the sum, so they are 11 and 22 times `max|E|` (20.9
//!     on the water, 35.7 on the formaldehyde), where #2807's analysis took
//!     t at `max|E|` itself.
//!   - ρ, the largest centres' term over the largest element, the larger
//!     of the Hessian's and the cubic's order (E1's walk is a first
//!     derivative, one order below both), read off `common::centres` at a
//!     seeded Γ of the DF-RHF form on the case's own sets and geometry: 11
//!     on the water and 12 on the formaldehyde. A seeded Γ stands in for
//!     the run's, since the cancellation is the integrals', set by tight
//!     primitives on one atom; it is an estimate, and neither molecule
//!     has a heavy atom (ZnH2's is 840 at `cubic_explicit_device`'s Γ).
//!
//!   About 1.6e-10 an element on the water and 1.3e-8 on the
//!   formaldehyde, 0.6% and 25% of the analytic side's bound; #2807's
//!   estimate was about 1e-11 and 5e-10.
//!
//! Along a unit direction the analytic side's element bound grows by
//! `√(3 n_atom)` (`|Σ_x e_x v_x| ≤ ‖e‖₂`); the reference's is already a
//! direction's. A dropped or mis-signed term moves an element by O(1e-2)
//! (the model's E0 alone is 0.16).
//!
//! Taken on the RTX 3080 (debug): the water within 2.6e-9 of its reference
//! against a bar of 6.2e-8, the formaldehyde within 5.4e-10 along a
//! direction against 3.7e-7.
//!
//! **At the default screen** (`docs/cubic.md`, "The bars"): the stretched
//! water dimer's cubic at the default `[eri] schwarz_threshold` against the
//! unscreened one, at the bar [`the_default_screen_keeps_the_cubic`]
//! derives from the runs' own quantities, the Hessian's screen bar one
//! derivative on (`hessian_device.rs`).
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use std::f64::consts::SQRT_2;
use std::path::Path;

use fb_basis::{BasisSet, SolidHarmonics};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{
    Calculation, Config, CubicResponseStep, CubicStep, CubicTable, DfCubicStep, EriStep,
    GradientTable, HessianResponseStep, HessianStep, HessianTable, ScfStep, run,
};
use serde_json::Value;

use common::centres::{centres, gamma, seeded_factors};
use common::dimer::{
    REDUCED_EXPONENT, TIGHT_COMMUTATOR, at_defaults, column_sensitivities, largest_distance,
    orbital_hessian_bounds, stretched_dimer,
};
use common::{fast_tests, max_abs, max_abs_difference};

/// The run's tolerances over the reference's: the generator's `TIGHT`.
const TIGHT: f64 = 30.0;
/// The cubic's first-order coefficient on a unit residual of the CPHF or
/// orbital gradient of the SCF, `12 ‖B^yz‖ / λ_min`, per element
/// (`docs/cubic.md`, "The CPHF's residual").
const PER_UNIT: f64 = 600.0;
/// `‖B^yz‖`, hartree/bohr²: the page's "a few", 600 τ's `‖B^yz‖` at its
/// `λ_min` of 0.1 hartree.
const B_SECOND: f64 = 5.0;
/// The seed of the probe's Γ, `cubic_explicit_device`'s.
const SEED: u64 = 0x2802;

/// The committed reference.
fn reference() -> Value {
    serde_json::from_str(&std::fs::read_to_string(common::data("cubic_reference.json")).unwrap())
        .unwrap()
}

/// The floats of a JSON array, its rows' flattened.
fn flattened(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|x| match x.as_array() {
            Some(row) => row.iter().map(|e| e.as_f64().unwrap()).collect(),
            None => vec![x.as_f64().unwrap()],
        })
        .collect()
}

/// The case `name`'s config, its xyz written to a directory of the
/// target's scratch, `calculation = "cubic"` prepended, its `[scf]` and
/// `[scf.response]` tolerances divided by [`TIGHT`], writing nothing. The
/// reference's config is spelled as at its revision, the CPHF's keys in
/// `[hessian]`, which they have left for `[scf.response]`; it is read in
/// today's spelling, the same keys and values.
fn config(case: &Value, name: &str) -> Config {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cubic_device_{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("molecule.xyz"), case["xyz"].as_str().unwrap()).unwrap();
    // FULL CHAIN: the reference's own config at tighter tolerances, an
    // SCF no run directory holds, and the chain whole is the subject.
    let spelled = case["config"].as_str().unwrap();
    let text = format!(
        "calculation = \"cubic\"\n{}",
        spelled.replace("[hessian]\n", "[scf.response]\n")
    );
    let mut config = Config::parse(&text, &dir).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    let scf = config.options_mut::<ScfStep>();
    scf.commutator_tolerance /= TIGHT;
    scf.energy_tolerance /= TIGHT;
    let hessian = config.options_mut::<fb_steps::HessianResponseStep>();
    hessian.tolerance = Some(hessian.tolerance.unwrap_or(1e-10) / TIGHT);
    config
}

/// The metric (P|Q) of `aux`, square, column-major.
fn metric(aux: &BasisSet) -> Vec<f64> {
    let packed = fb_integrals_host::df_metric::metric(aux);
    let q = aux.nao_sphe() as usize;
    let mut m = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            m[p + q * r] = v;
            m[r + q * p] = v;
        }
    }
    m
}

/// κ(M) of the metric `m`, `q × q`: `λ_max / λ_min`, each by 300 power
/// iterations, `λ_min`'s through solves by a host Cholesky factor.
fn kappa_m(m: &[f64], q: usize) -> f64 {
    let mut l = m.to_vec();
    for j in 0..q {
        let s: f64 = (0..j).map(|k| l[j + q * k] * l[j + q * k]).sum();
        l[j + q * j] = (l[j + q * j] - s).sqrt();
        for i in j + 1..q {
            let s: f64 = (0..j).map(|k| l[i + q * k] * l[j + q * k]).sum();
            l[i + q * j] = (l[i + q * j] - s) / l[j + q * j];
        }
    }
    let solve = |b: &mut [f64]| {
        for i in 0..q {
            let s: f64 = (0..i).map(|k| l[i + q * k] * b[k]).sum();
            b[i] = (b[i] - s) / l[i + q * i];
        }
        for i in (0..q).rev() {
            let s: f64 = (i + 1..q).map(|k| l[k + q * i] * b[k]).sum();
            b[i] = (b[i] - s) / l[i + q * i];
        }
    };
    let power = |apply: &dyn Fn(&[f64]) -> Vec<f64>| {
        let mut v = vec![1.0; q];
        let mut lambda = 0.0;
        for _ in 0..300 {
            let w = apply(&v);
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            lambda = norm / v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v = w.iter().map(|x| x / norm).collect();
        }
        lambda
    };
    let max = power(&|v| {
        (0..q)
            .map(|i| (0..q).map(|j| m[i + q * j] * v[j]).sum())
            .collect()
    });
    let inv = power(&|v| {
        let mut b = v.to_vec();
        solve(&mut b);
        b
    });
    max * inv
}

/// `κ_l`, the largest 2-norm of a column of the solid harmonics at `l`
/// over its Cartesian functions.
fn kappa_l(l: i32) -> f64 {
    let v = SolidHarmonics::new(l);
    (0..v.nsph())
        .map(|m| v.column(m).iter().map(|t| t.c * t.c).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max)
}

/// The highest momentum of `basis`.
fn highest(basis: &BasisSet) -> i32 {
    basis
        .shells()
        .iter()
        .map(fb_basis::Shell::angular_momentum)
        .max()
        .unwrap()
}

/// The case `name`'s cubic at the run's own guard, against the reference
/// element by element (water) or along each of its directions
/// (formaldehyde), at the bar of the module docs.
fn check(name: &str) {
    let reference = reference();
    let case = &reference["cases"][name];
    let run = run(config(case, name), Backing::Real).expect("the cubic runs");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let n = 3 * case["atoms"].as_array().unwrap().len();

    // The guard: the run's Hessian against the reference's centre.
    let epsilon = case["epsilon"].as_f64().unwrap();
    let moved = max_abs_difference(
        run.plan.output(HessianStep).total(),
        &flattened(&case["hessian"]),
    );
    assert!(
        moved <= 2.0 * epsilon,
        "{name}: the Hessian moved by {moved:.2e} from the reference's, over 2 ε {:.2e}",
        2.0 * epsilon
    );

    // The analytic side's bound, per element.
    let tau = max_abs(run.plan.output(HessianResponseStep).residuals());
    let g = scf.residual();
    let solves = PER_UNIT * (tau + SQRT_2 * g);
    let df: Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("df_cubic.json")).unwrap())
            .unwrap();
    let rounding = flattened(&df["rounding"]).iter().sum::<f64>();
    let scale = rounding / (f64::EPSILON * df["kappa_metric"].as_f64().unwrap());
    let shared = run.plan.bus().shared();
    let aux = shared.aux.as_ref().expect("a fitted run");
    let (n_ao, n_aux) = (shared.basis.nao_sphe() as f64, aux.nao_sphe() as f64);
    let kappa = kappa_m(&metric(aux), aux.nao_sphe() as usize);
    let fit = f64::EPSILON * kappa * scale;
    let e = run.plan.output(CubicStep).total().to_vec();
    let harmonics = kappa_l(highest(&shared.basis)).powi(2) * kappa_l(highest(aux));
    // The device groups' largest elements, each group's adds its own walk.
    let (df, response) = (
        run.plan.output(DfCubicStep),
        run.plan.output(CubicResponseStep),
    );
    let groups: f64 = (df.e3().into_iter().chain(df.e2()).chain(df.e1()))
        .chain([response.e1(), response.e0()])
        .map(max_abs)
        .sum();
    let (basis, aux, n_occ) = (shared.basis.clone(), aux.clone(), shared.dims.n_alpha);
    drop((scf, df, response));
    drop(run);
    // ρ, the largest centres' term over the largest element, each order's
    // probe at a seeded Γ of the DF-RHF form on the case's own sets.
    let sizes = (basis.nao_sphe() as usize, aux.nao_sphe() as usize, n_occ);
    let (orbitals, pairs) = seeded_factors(SEED, sizes);
    let rho = centres(&basis, &aux, &gamma(&pairs, &orbitals, sizes))
        .iter()
        .map(|c| max_abs(&c.largest) / max_abs(&c.sum))
        .fold(0.0_f64, f64::max);
    let kernels = f64::EPSILON * (n_ao * n_ao * n_aux).sqrt() * harmonics * rho * groups;
    let element = solves + fit + kernels;

    let bound = case["bound"].as_f64().unwrap();
    let (miss, bar, largest) = match case.get("directions") {
        None => {
            let want = fb_io::npy::read_npy(&common::data("cubic_reference_h2o.npy"))
                .unwrap()
                .data;
            assert_eq!(want.len(), n * n * n);
            // The reference's first axis fastest, the run's last: the
            // run's tensor is exactly symmetric, so either reads it.
            (
                max_abs_difference(&e, &want),
                2.0 * (bound + element),
                max_abs(&want),
            )
        }
        Some(vs) => {
            let want = fb_io::npy::read_npy(&common::data(&format!("cubic_reference_{name}.npy")))
                .unwrap()
                .data;
            let vs = vs.as_array().unwrap();
            assert_eq!(want.len(), vs.len() * n * n);
            let mut miss = 0.0_f64;
            for (d, v) in vs.iter().enumerate() {
                let v = flattened(v);
                for z in 0..n {
                    for y in 0..n {
                        let got: f64 = (0..n).map(|x| e[(x * n + y) * n + z] * v[x]).sum();
                        let r = want[d + vs.len() * (y + n * z)];
                        miss = miss.max((got - r).abs());
                    }
                }
            }
            (
                miss,
                2.0 * (bound + (n as f64).sqrt() * element),
                max_abs(&want),
            )
        }
    };
    let report = format!(
        "{name}: max |ΔE| {miss:.2e} of max |E| {largest:.4}, bar {bar:.2e}: the reference's \
         bound {bound:.2e}; the run's solves {solves:.2e} (τ {tau:.1e}, g {g:.1e}), fit \
         {fit:.2e} (κ(M) {kappa:.2e}), kernels {kernels:.1e} (ρ {rho:.1}, the groups' \
         largest elements summed {groups:.3}); the guard's Hessian moved {moved:.1e} of 2 ε \
         {:.1e}",
        2.0 * epsilon
    );
    println!("{report}");
    assert!(largest > 0.1, "{name}: the reference is not empty");
    assert!(miss <= bar, "{report}");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_matches_the_hessians_difference() {
    let _card = common::hold_the_card();
    check("h2o");
}

/// A slow case (`docs/testing.md`, "Slow cases"): the cubic over
/// cc-pVTZ's f shells and the JKFIT set's g, the whole chain;
/// [`the_skew_water_matches_the_hessians_difference`] is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehyde_in_cc_pvtz_matches_the_hessians_difference() {
    if fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    check("h2co");
}

/// The stretched water dimer's cubic at `[eri] schwarz_threshold` `t`, or
/// its default for `None`, at the Hessian's screen case's tolerances (the
/// tight commutator, the CPHF at `common::TIGHT_CPHF`): the tensor, the
/// CPHF's largest column residual and the SCF's commutator.
fn dimer_cubic(t: Option<f64>) -> (Vec<f64>, f64, f64) {
    // FULL CHAIN: the screen is what the case compares, so each run builds
    // its own ERI and converges its own SCF under it.
    let mut config = common::reference_config(&stretched_dimer(), "dimer_");
    config.calculation = Some(Calculation::Cubic);
    // What a parsed `calculation = "cubic"` sets, set after the parse.
    *config.options_mut::<fb_steps::GradientStep>() = GradientTable::default();
    *config.options_mut::<fb_steps::HessianStep>() = HessianTable::default();
    config.options_mut::<HessianResponseStep>().tolerance = Some(common::TIGHT_CPHF);
    *config.options_mut::<fb_steps::CubicStep>() = CubicTable::default();
    if let Some(t) = t {
        config.options_mut::<EriStep>().schwarz_threshold = t;
    }
    let scf = config.options_mut::<ScfStep>();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = TIGHT_COMMUTATOR;
    let run = run(config, Backing::Real).expect("the dimer's cubic runs");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let e = run.plan.output(CubicStep).total().to_vec();
    assert!(e.iter().all(|x| x.is_finite()));
    let tau = max_abs(run.plan.output(HessianResponseStep).residuals());
    (e, tau, scf.residual())
}

/// The default screen against none on the stretched water dimer of the
/// Hessian's screen case (`tests/common/dimer.rs`), whose default screen
/// drops shell pairs.
///
/// **The bar**, per element, first order in what moves, the Hessian's
/// (`hessian_device.rs::the_default_screen_keeps_the_hessian_and_u_sums_to_zero_over_the_atoms`)
/// one derivative on. β is the dropped columns' bound the build measures,
/// `S_E` and `S_F` the energy's and the Fock matrix's sensitivity to a
/// dropped column (`column_sensitivities`), μ [`REDUCED_EXPONENT`], R the
/// dimer's largest distance, u the largest `‖U^x‖_F`, `‖C‖` `‖C_o‖₂
/// ‖C_v‖₂`, `λ_min` the floor of the CPHF's M (`orbital_hessian_bounds`),
/// each read from a Hessian of the dimer at the same tolerances
/// (`common::dimer::at_defaults`), and `K = 12 ‖B^yz‖ / λ_min` the 2n + 1
/// form's first-order coefficient (`docs/cubic.md`, "The CPHF's residual"),
/// `‖B^yz‖` the page's [`B_SECOND`] and `λ_min` the dimer's.
///
/// - **E3, the dropped columns' third derivative** through the energy's
///   sensitivity: `∂³/∂x∂y∂z` of the Gaussian product `exp(−μR²)` is
///   `(−8 μ³ R_x R_y R_z + 4 μ² (δ_xy R_z + δ_xz R_y + δ_yz R_x))` of it,
///   so `S_E (8 μ³ R³ + 12 μ² R) β`.
/// - **E2, their second derivative at first-order weights**: the skeleton
///   Fock's second derivative moves by `S_F (4 μ² R² + 2 μ) β`, carried to
///   the MO block by `‖C‖` and weighted by a U in each of the three splits,
///   four times as the Hessian's response part weighs its pair:
///   `12 u ‖C‖ S_F (4 μ² R² + 2 μ) β`.
/// - **E1, their first derivative at two first-order quantities**:
///   `12 u² ‖C‖ S_F 2 μ R β`.
/// - **U moved**: the screen moves each right-hand side `B^x` by `‖C‖ S_F
///   2 μ R β`, which reaches the 2n + 1 form at first order as a residual
///   does, and so does each run's CPHF residual τ: `K (‖C‖ S_F 2 μ R β +
///   τ_none + τ_screened)`.
/// - **The orbitals' turn**: the screen's Fock change, `‖C‖ S_F β` in the
///   MO block, leaves the screened orbitals an orbital gradient of at most
///   `4 ‖C‖ S_F β` against the unscreened functional, and each SCF's
///   commutator g one of `√2 g`, each reaching the form as a residual
///   does: `K (4 ‖C‖ S_F β + √2 (g_none + g_screened))`.
///
/// The bar is an estimate, not a proven bound: like the Hessian's, it
/// leaves out the kept columns' term, and its Gaussian factors leave out
/// the Gaussian's own shift; `K` is the page's estimate at the dimer's own
/// `λ_min`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_screen_keeps_the_cubic() {
    if fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let none = at_defaults(Some(0.0), true, true);
    let screened = at_defaults(None, true, true);
    assert_eq!(none.dropped, 0, "threshold 0 drops nothing");
    assert!(screened.dropped >= 1, "the default screen drops a pair");
    let (s_e, s_f) = column_sensitivities(none, screened);
    let (lambda_min, _) = orbital_hessian_bounds(none);
    let (mu, r, beta) = (REDUCED_EXPONENT, largest_distance(), screened.dropped_bound);
    let (u, c) = (none.u.max(screened.u), none.c_norms);
    let k = 12.0 * B_SECOND / lambda_min;

    let (e_none, tau_none, g_none) = dimer_cubic(Some(0.0));
    let (e_screened, tau_screened, g_screened) = dimer_cubic(None);

    let e3 = s_e * (8.0 * mu.powi(3) * r.powi(3) + 12.0 * mu * mu * r) * beta;
    let e2 = 12.0 * u * c * s_f * (4.0 * mu * mu * r * r + 2.0 * mu) * beta;
    let e1 = 12.0 * u * u * c * s_f * 2.0 * mu * r * beta;
    let moved = k * (c * s_f * 2.0 * mu * r * beta + tau_none + tau_screened);
    let turn = k * (4.0 * c * s_f * beta + SQRT_2 * (g_none + g_screened));
    let bar = e3 + e2 + e1 + moved + turn;
    let miss = max_abs_difference(&e_screened, &e_none);
    let report = format!(
        "water dimer cubic: the default screen drops {} shell pairs, bound {beta:.1e}; S_E \
         {s_e:.1e}, S_F {s_f:.1e} Eh; ‖C‖ {c:.1e}; max ‖U^x‖ {u:.2e}; λ_min {lambda_min:.3}, K \
         {k:.0}; commutators {g_none:.1e} and {g_screened:.1e}; CPHF residuals {tau_none:.1e} \
         and {tau_screened:.1e}; bar {e3:.1e} E3 + {e2:.1e} E2 + {e1:.1e} E1 + {moved:.1e} U \
         + {turn:.1e} turn = {bar:.1e}; max |ΔE| = {miss:.1e} hartree/bohr³ of max |E| {:.3}",
        screened.dropped,
        max_abs(&e_none),
    );
    println!("{report}");
    assert!(miss <= bar, "{report}");
}
