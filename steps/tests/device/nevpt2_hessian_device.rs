//! The SC- and PC-NEVPT2 Hessians' chain on a card (tier 4,
//! `docs/nevpt2_hessian.md`, "The bars"): `[hessian]` beside `[nevpt2]`
//! from the config on `tests/data/nevpt2_hessian/`'s fragments, and
//! `nevpt2_gradient/`'s for the `h2co_skew_ccpvdz_sa3` cases, each
//! `fb-mcscf`'s carried reference of its name, in STO-3G, 6-31G or
//! cc-pVDZ (each fragment's `[basis]`), every one fitted by cc-pVDZ-JKFIT.
//! The light fixtures of `tests/data/nevpt2_hessian_light/`
//! (`h4_skew_sto3g`, one root; `h3p_skew_631g_sa2`, QD) have references
//! `tools/emit/light_nevpt2_hessian_reference.py` writes: stencils of this
//! tree's own analytic gradient, its one-root SC and PC gradients anchored
//! at R0 to PySCF's and block2's differences; the carried, independent
//! references are the nightly's. The push gate's four chain cases take
//! those fixtures over one or two `[hessian] coordinates` rows
//! (`span`), the product along each row most of a run, and their whole
//! Cartesian cases are the nightly's.
//! Each case's doc comment names its fixture, its frame, its contraction
//! and whether it is the push gate's; each fixture's space is its config
//! there, and its reference's origin `fb-mcscf`'s `tests/data/README.md`.
//! The equal-weight
//! `h2co_skew_ccpvdz_sa3` cases and the `h2nb_sto3g_sa2` cases load their
//! SCF and CASSCF from those run directories (`common::loaded`); the rest
//! run their own, their fixtures too cheap for a directory's guard to pay
//! (their `FULL CHAIN` reasons). Each
//! is a run of the target, its number the chain's sum, which no
//! `fb-mcscf` function forms; `hessian.json` holds the key's rows, and
//! under PC `pc_floor`, each class's `kept`, its `lift_step`, the
//! `degenerate_pairs` and the `rotation_shift`.
//!
//! **The bars, by analysis, one run:**
//! - **Every element within the reference's recorded bar**, `sc.bar[i][j]`
//!   or `pc.bar[i][j]` (SC: 2.1e-7 hartree/bohr² at its largest for hcn,
//!   1.8e-7 for h2co; PC: 2.1e-7, 1.8e-7 and 5.5e-8 for nh3), in
//!   the frame the reference states its Hessians in, its
//!   `coordinates.vectors` (the identity for `h2co_skew_sto3g`, the
//!   symmetry-adapted coordinates for the other two): the
//!   semi-numerical Hessian's own error, the ladder's floor, which the
//!   analytic one's (its solves' residuals at 1e-10 through the
//!   first-order form, ~1e-9) is far under.
//! - **The asymmetry before symmetrizing under 1e-9 of max |H|, and the
//!   sum over the atoms per axis under 1e-7 hartree/bohr²** (the page's
//!   rows; both under the largest recorded bar): each is zero in
//!   exact arithmetic, the CP and Z-vector residuals reaching the first
//!   through the first-order form and the device's rounding the second.
//! - **The CASSCF's energy the reference's within 1e-8 hartree**: the
//!   guard that the run's root is the reference's, where the reference
//!   records it (the degenerate pairs' do not, nor a frame: theirs is the
//!   Cartesians).
//! - **At a degenerate pair, the Hessian without the pairs' part misses
//!   the reference by more than ten times its bar** (the page's row): the
//!   part is what those cases test. **Each turned basis's E_corr is the
//!   canonical one's within 1e-10 hartree**, PC being invariant to the
//!   turns: the solves' tolerance, past which a turned reading would be of
//!   another function.
//!
//! Its inputs are the run's own SCF and CASSCF, so the CASSCF's CI phase
//! and orbital signs are a backend's eigensolver's; the Hessian is
//! invariant to both, and the reference is no function of them.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use std::marker::PhantomData;

use fb_core::primitives::max_abs;
use fb_core::primitives::symmetrize;
use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfStep, Config, DfHessian, Hessian,
    Nevpt2HessianResponseStep, Nevpt2HessianSkeletonStep, Run, run,
};

/// The CASSCF's energy against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-8;
/// The asymmetry's bar, relative to max |H|.
const ASYMMETRY: f64 = 1e-9;
/// The sum over the atoms' bar, hartree/bohr².
const SUM_RULE: f64 = 1e-7;
/// The largest shift of E_corr in a turned basis, hartree.
const ROTATION_SHIFT: f64 = 1e-10;

/// The light fixtures, the push gate's chain cases: their references
/// `light_nevpt2_hessian_reference.py`'s, beside their configs in
/// `tests/data/nevpt2_hessian_light/`.
const LIGHT: [&str; 2] = ["h4_skew_sto3g", "h3p_skew_631g_sa2"];

/// The directory under `tests/data/` holding `name`'s config.
fn fixtures(name: &str) -> &'static str {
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
        common::data(fixtures(name)).join(format!("{name}.json"))
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../mcscf/gpu/tests/data/nevpt2_hessian/{name}.json"
        ))
    };
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A reference matrix, row-major.
fn square(value: &serde_json::Value) -> Vec<f64> {
    (value.as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter())
        .map(|v| v.as_f64().unwrap())
        .collect()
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

/// Q P Qᵀ of the row-major `p` at the reference's `coordinates.vectors`,
/// the frame its Hessians are stated in (the identity for
/// `h2co_skew_sto3g`, the symmetry-adapted coordinates for `hcn_sto3g`);
/// `p` as it stands where the reference states none.
fn in_reference_frame(want: &serde_json::Value, p: &[f64]) -> Vec<f64> {
    if want.get("coordinates").is_none() {
        return p.to_vec();
    }
    let q = rows(&want["coordinates"]["vectors"]);
    let n = q.len();
    let qp: Vec<f64> = (0..n * n)
        .map(|k| (0..n).map(|x| q[k / n][x] * p[x * n + k % n]).sum())
        .collect();
    (0..n * n)
        .map(|k| (0..n).map(|y| qp[(k / n) * n + y] * q[k % n][y]).sum())
        .collect()
}

/// The row-major reference `h` and its bar over the span of fewer rows
/// `q` than its order, P h P and |P| bar |P| at P = QᵀQ, the matrix a run
/// in `q` reports (`docs/nevpt2_hessian.md`, "The single-state
/// assembly"); `h` and `bar` as they stand at a full set of rows. The bar is the triangle
/// inequality's: with every |H − h|_kl within bar_kl, each
/// |(P (H − h) P)_ij| is within Σ_kl |P_ik| bar_kl |P_lj|.
fn over_span(q: Option<&[Vec<f64>]>, h: Vec<f64>, bar: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    let n = h.len().isqrt();
    let Some(q) = q.filter(|q| q.len() < n) else {
        return (h, bar);
    };
    let p: Vec<f64> = (0..n * n)
        .map(|k| q.iter().map(|row| row[k / n] * row[k % n]).sum())
        .collect();
    let sandwich = |m: &[f64], p: &[f64]| -> Vec<f64> {
        (0..n * n)
            .map(|k| {
                (0..n)
                    .map(|a| {
                        p[(k / n) * n + a]
                            * (0..n).map(|b| m[a * n + b] * p[b * n + k % n]).sum::<f64>()
                    })
                    .sum()
            })
            .collect()
    };
    let abs: Vec<f64> = p.iter().map(|v| v.abs()).collect();
    (sandwich(&h, &p), sandwich(&bar, &abs))
}

/// The representatives' first `rows` rows over `n_atom` atoms, of two:
/// differences of two atoms' axes, unit vectors orthogonal to each other
/// and to the rigid translations. The product, most of a run, costs about
/// 0.2 s a row on `h4_skew_sto3g` and 0.1 s on `h3p_skew_631g_sa2`
/// (GH200, the tests' profile), so `h4_skew_sto3g`'s cases take one and
/// `h3p_skew_631g_sa2`'s two, an off-diagonal element and an asymmetry
/// among them.
fn span(n_atom: usize, rows: usize) -> Vec<Vec<f64>> {
    // Atom a's axis `axis` against atom b's: (a, b, axis).
    (([(0, 1, 0), (1, 2, 1)].iter()).take(rows))
        .map(|&(a, b, axis)| {
            let mut row = vec![0.0; 3 * n_atom];
            (row[3 * a + axis], row[3 * b + axis]) = (0.5_f64.sqrt(), -(0.5_f64.sqrt()));
            row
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

/// `[hessian]` beside `[nevpt2]` at `contraction` (`"sc"` or `"pc"`) on
/// the fragment `name`, from its own SCF, in the coordinates `q` when
/// given, into `output`: every element of the reported Cartesian Hessian,
/// taken into the reference's frame, within its bar, the asymmetry and the
/// sum rule under theirs, the CASSCF's energy the reference's, and
/// `hessian.json`'s `coordinates` the key's; under SC its `rounding` the
/// one root's ρ_t under 1e-7; under PC no `rounding`, its `pc_floor` the
/// default, its `kept` and `lift_step` each class's, and its
/// `rotation_shift` under its bar. Hands back `hessian.json`.
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_hessian_matches(
    contraction: &str,
    name: &str,
    q: Option<&[Vec<f64>]>,
    output: &str,
) -> serde_json::Value {
    the_hessian_within(contraction, name, q, output, 1.0)
}

/// [`the_hessian_matches`] with every element within `allowed` times its
/// bar: twice it for `h2co_neardeg_sto3g` and the degenerate-pair cases
/// (`docs/nevpt2_hessian.md`, "The bars": the 1/gap²
/// cancellation spends digits).
#[expect(
    clippy::too_many_lines,
    reason = "every check of one run against its golden, under bars built from the same case"
)]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_hessian_within(
    contraction: &str,
    name: &str,
    q: Option<&[Vec<f64>]>,
    output: &str,
    allowed: f64,
) -> serde_json::Value {
    let want = reference(name);
    let dir = common::data(fixtures(name));
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    let text = text.replace(
        "contraction = \"sc\"",
        &format!("contraction = \"{contraction}\""),
    );
    let coordinates = q.map(key).unwrap_or_default();
    let text = format!("{text}[hessian]\nterms = true\n{coordinates}");
    let mut config = Config::parse(&text, &dir).unwrap();
    let output = common::fresh_output(output);
    config.output = Some(output.clone());
    let ran = run(config, Backing::Real).expect("the Hessian's run");
    let casscf = ran.plan.output(CasscfStep).energy();
    if let Some(e_casscf) = want["energies"]["casscf"].as_f64() {
        println!("E_CASSCF {casscf:.12} against {e_casscf:.12}");
        assert!((casscf - e_casscf).abs() <= ENERGY_BAR, "E_CASSCF {casscf}");
    }
    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    let want_h = &want[contraction];
    let (hessian, bar) = (square(&want_h["hessian"]), square(&want_h["bar"]));
    let largest = bar.iter().fold(0.0_f64, |l, b| l.max(*b));
    let (hessian, bar) = over_span(q, hessian, bar);
    for (name, part) in out.terms() {
        let top = max_abs(part);
        println!("{name}: max |part| {top:.6e}");
    }
    if want.get("casscf").is_some() {
        let casscf_ref = square(&want["casscf"]["hessian"]);
        let e_cas: Vec<f64> = (out.terms().filter(|(n, _)| ["exy", "cp"].contains(n)))
            .fold(vec![0.0; hessian.len()], |acc, (_, p)| {
                acc.iter().zip(p).map(|(a, b)| a + b).collect()
            });
        let e_cas = in_reference_frame(&want, &e_cas);
        let cas_miss =
            (e_cas.iter().zip(&casscf_ref)).fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        println!("E_cas's share against the reference's CASSCF Hessian: {cas_miss:.2e}");
    }
    let total = &in_reference_frame(&want, out.total())[..];
    let mut worst = (0.0_f64, 0);
    for (i, ((got, want), bar)) in total.iter().zip(&hessian).zip(&bar).enumerate() {
        let ratio = (got - want).abs() / bar;
        if ratio > worst.0 {
            worst = (ratio, i);
        }
    }
    let n = (hessian.len() as f64).sqrt() as usize;
    let (ratio, at) = worst;
    println!(
        "{name}: worst element ({}, {}): {:.10} against {:.10}, {ratio:.3} of its bar {:.2e}; \
         asymmetry {:.2e}, sum rule {:.2e}, largest bar {largest:.2e}; frequencies {:?}",
        at / n,
        at % n,
        total[at],
        hessian[at],
        bar[at],
        out.asymmetry(),
        out.sum_rule(),
        out.frequencies()
    );
    assert!(ratio <= allowed, "element {at} at {ratio} of its bar");
    let top = max_abs(out.total());
    let asymmetry = out.asymmetry();
    assert!(
        asymmetry <= ASYMMETRY * top && asymmetry <= largest,
        "asymmetry {asymmetry:e}"
    );
    let sum_rule = out.sum_rule();
    assert!(
        sum_rule <= SUM_RULE && sum_rule <= largest,
        "sum rule {sum_rule:e}"
    );
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(output.join("hessian.json")).unwrap())
            .unwrap();
    match q {
        Some(q) => assert_eq!(
            rows(&record["coordinates"]),
            q,
            "hessian.json's coordinates"
        ),
        None => assert!(record.get("coordinates").is_none(), "no coordinates"),
    }
    if contraction == "sc" {
        // The one root's ρ_t, under the conditioning bar.
        println!("rounding {}", record["rounding"]);
        let roots = record["rounding"].as_array().expect("SC's rounding");
        assert_eq!(roots.len(), 1, "one root's");
        assert_eq!(roots[0]["root"].as_u64(), Some(0), "root 0's");
        let rho = roots[0]["rho"].as_f64().unwrap();
        assert!(rho > 0.0 && rho <= ROUNDING, "ρ_t {rho:e}");
    }
    if contraction == "pc" {
        assert!(record.get("rounding").is_none(), "no ρ_t under PC");
        println!(
            "pc_floor {}, kept {}, lift_step {}",
            record["pc_floor"], record["kept"], record["lift_step"]
        );
        assert_eq!(
            record["pc_floor"].as_f64(),
            Some(1e-10),
            "the default floor"
        );
        for key in ["kept", "lift_step"] {
            let classes = record[key].as_array().map(Vec::len);
            assert_eq!(classes, Some(8), "{key}: one a class");
        }
        assert!(record.get("defect").is_none(), "no SC report under PC");
        let shift = record["rotation_shift"].as_f64().unwrap();
        println!(
            "degenerate_pairs {}, rotation_shift {shift:.2e}",
            record["degenerate_pairs"]
        );
        assert!(shift <= ROTATION_SHIFT, "rotation_shift {shift:e}");
    }
    record
}

/// The part `hessian.json`'s `terms` hold under `name`, row-major.
fn term(record: &serde_json::Value, name: &str) -> Vec<f64> {
    square(&record["terms"][name])
}

/// A degenerate pair's case (`cpp-final`'s `pc_nevpt2_degenerate`), PC in
/// Cartesians: every element within its bar (the common case's), the
/// recorded pairs `pairs`, and the Hessian without the pairs' part more
/// than ten times its bar off the reference somewhere.
fn the_degenerate_pairs_hessian_matches(name: &str, pairs: &[[usize; 2]], output: &str) {
    let _ = the_degenerate_pairs_within(name, pairs, output, (1.0, 10.0));
}

/// [`the_degenerate_pairs_hessian_matches`] with every element within
/// `allowed` times its bar and the Hessian without the pairs' part more
/// than `visible` bars off somewhere. Hands back `hessian.json`.
fn the_degenerate_pairs_within(
    name: &str,
    pairs: &[[usize; 2]],
    output: &str,
    (allowed, visible): (f64, f64),
) -> serde_json::Value {
    let record = the_hessian_within("pc", name, None, output, allowed);
    let got: Vec<[usize; 2]> = serde_json::from_value(record["degenerate_pairs"].clone()).unwrap();
    assert_eq!(got, pairs, "the recorded pairs");
    let want = &reference(name)["pc"];
    let (hessian, bar) = (square(&want["hessian"]), square(&want["bar"]));
    let part = term(&record, "degenerate");
    let symmetric = |h: &[f64], i: usize| {
        let n = (h.len() as f64).sqrt() as usize;
        0.5 * (h[i] + h[(i % n) * n + i / n])
    };
    let mut sum: Vec<f64> = vec![0.0; hessian.len()];
    for (name, _) in record["terms"].as_object().unwrap() {
        if name != "degenerate" {
            for (s, t) in sum.iter_mut().zip(term(&record, name)) {
                *s += t;
            }
        }
    }
    let without = (0..sum.len())
        .map(|i| (symmetric(&sum, i) - hessian[i]).abs() / bar[i])
        .fold(0.0_f64, f64::max);
    let part = max_abs(&part);
    println!(
        "{name}: the pairs' part {part:.3e}; without it the worst element {without:.1} bars; \
         clusters {}",
        record["degenerate_clusters"]
    );
    assert!(without > visible, "without the pairs' part {without} bars");
    record
}

/// `hcn_sto3g` in its golden's symmetry-adapted coordinates (C2v's A1, B1
/// and B2 over the linear molecule, a permutation of the Cartesians), the
/// frame its reference is stated in. A slow case: its run takes six times
/// the formaldehyde's on the gfx1200, 85 s against 14 s.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_sc_hessian_of_hcn_in_its_coordinates_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let q = rows(&reference("hcn_sto3g")["coordinates"]["vectors"]);
    let _ = the_hessian_matches("sc", "hcn_sto3g", Some(&q), "nevpt2_hessian_hcn");
}

/// `h2co_skew_sto3g` in Cartesians, the key absent. A
/// slow case: the push gate's chain case is the turned one's.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_sc_hessian_of_skew_formaldehyde_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = the_hessian_matches("sc", "h2co_skew_sto3g", None, "nevpt2_hessian_sc");
}

/// `h2co_skew_sto3g` in coordinates that turn each atom's x and y a
/// quarter about z (exact in binary, Q ≠ Qᵀ), reported in Cartesians: the
/// reference within its bars, so Q and Qᵀ are not swapped anywhere. Slow:
/// `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let q = quarter_turn(4);
    let _ = the_hessian_matches("sc", "h2co_skew_sto3g", Some(&q), "nevpt2_hessian_turned");
}

/// The PC Hessian of `nh3_cs_sto3g` in Cartesians, every block, its
/// reference's frame its symmetry-adapted coordinates. Slow:
/// `the_pc_hessian_of_skew_h4_over_a_span_matches_the_reference` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_cs_ammonia_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = the_hessian_matches("pc", "nh3_cs_sto3g", None, "nevpt2_hessian_pc_nh3");
}

/// `h4_skew_sto3g` in coordinates that turn each atom's x and y a quarter
/// about z, reported in Cartesians: the light reference, this tree's own
/// gradient's stencil, within its bars (`docs/nevpt2_hessian.md`, "The
/// bars"), so Q and Qᵀ are not swapped anywhere. Slow:
/// `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_sc_hessian_of_skew_h4_in_turned_coordinates_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let q = quarter_turn(4);
    let _ = the_hessian_matches("sc", "h4_skew_sto3g", Some(&q), "nevpt2_hessian_light_sc");
}

/// `h4_skew_sto3g` over [`span`]'s one row turned as [`quarter_turn`]
/// turns the Cartesians, reported in Cartesians: the light reference
/// taken over the row's span ([`over_span`]) within its bars, and the
/// asymmetry and the sum rule under the page's, which the span holds
/// exactly (the full case and the nightly test them). The push gate's SC
/// chain case.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference() {
    let turn = quarter_turn(4);
    let q: Vec<Vec<f64>> = (span(4, 1).iter())
        .map(|row| {
            (0..row.len())
                .map(|y| row.iter().zip(&turn).map(|(r, t)| r * t[y]).sum())
                .collect()
        })
        .collect();
    let _ = the_hessian_matches("sc", "h4_skew_sto3g", Some(&q), "nevpt2_hessian_span_sc");
}

/// The PC Hessian of `h4_skew_sto3g` in Cartesians against its light
/// reference. Slow:
/// `the_pc_hessian_of_skew_h4_over_a_span_matches_the_reference` is its
/// fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_pc_hessian_of_skew_h4_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = the_hessian_matches("pc", "h4_skew_sto3g", None, "nevpt2_hessian_light_pc");
}

/// The PC Hessian of `h4_skew_sto3g` over [`span`]'s one row, reported
/// in Cartesians, against its light reference over the row's span
/// ([`over_span`]), as the SC case's: the push gate's PC chain case.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_pc_hessian_of_skew_h4_over_a_span_matches_the_reference() {
    let q = span(4, 1);
    let _ = the_hessian_matches("pc", "h4_skew_sto3g", Some(&q), "nevpt2_hessian_span_pc");
}

/// The PC Hessian of `h2co_skew_sto3g` in Cartesians, no pair recorded:
/// the pairs' path is not entered, its part identically zero, so the
/// total is the other parts' sum. A slow case.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_skew_formaldehyde_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let record = the_hessian_matches("pc", "h2co_skew_sto3g", None, "nevpt2_hessian_pc_h2co");
    assert_eq!(record["degenerate_pairs"], serde_json::json!([]), "no pair");
    assert_eq!(record["rotation_shift"].as_f64(), Some(0.0), "no turn");
    let part = term(&record, "degenerate");
    assert!(
        part.iter().all(|v| v.to_bits() == 0),
        "the pairs' part is +0.0"
    );
}

/// The PC Hessian of `hcn_sto3g` in its golden's symmetry-adapted
/// coordinates, the product taken along them. A slow case.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_hcn_in_its_coordinates_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let q = rows(&reference("hcn_sto3g")["coordinates"]["vectors"]);
    let _ = the_hessian_matches("pc", "hcn_sto3g", Some(&q), "nevpt2_hessian_pc_hcn");
}

/// C3v ammonia's PC Hessian, its virtual e pairs exactly degenerate, in
/// Cartesians. A slow case: about a minute on the gfx1200, a third of it
/// the pairs' twelve products.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_c3v_ammonia_takes_its_degenerate_pairs() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_degenerate_pairs_hessian_matches(
        "nh3_c3v_631g",
        &[[10, 9], [12, 11]],
        "nevpt2_hessian_pc_nh3_c3v",
    );
}

/// Td methane's PC Hessian, its two virtual t2 triples each an exactly
/// degenerate cluster, so pairs share an orbital, in Cartesians: the
/// chain at n_act = 8 under the allocation record, d² = 2 MiB a class
/// matrix of Sr and Si. A slow case: about 170 s on the gfx1200.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_td_methane_takes_its_degenerate_clusters() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_degenerate_pairs_hessian_matches(
        "ch4_td_631g",
        &[[10, 9], [11, 9], [11, 10], [14, 13], [15, 13], [15, 14]],
        "nevpt2_hessian_pc_ch4_td",
    );
}

/// `h2co_neardeg_sto3g`, `cpp-final`'s `MatchesTheNearDegenerateFixture`:
/// a virtual pair 6.0e-3 Eh apart, outside PC's 1e-4 Eh reach, so it is
/// divided, κ_oo^x past 20, and no pair is taken: the pairs' path not entered,
/// every element within twice its bar (1.9e-7 at its largest).
/// Slow: `the_pc_hessian_of_cs_ammonia_matches_the_reference`
/// is its fast representative, the PC chain with the tangents' rule.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_near_degenerate_formaldehyde_divides_its_pair() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let record = the_hessian_within(
        "pc",
        "h2co_neardeg_sto3g",
        None,
        "nevpt2_hessian_pc_h2co_neardeg",
        2.0,
    );
    assert_eq!(record["degenerate_pairs"], serde_json::json!([]), "no pair");
    assert_eq!(record["degenerate_clusters"], serde_json::json!([]), "none");
    let gap = record["min_inactive_gap"].as_f64().unwrap();
    println!("h2co_neardeg_sto3g: smallest inactive gap {gap:.3e} Eh");
    assert!(
        gap > fb_mrpt::nevpt2::hessian_tangents::REACH,
        "gap {gap:e}"
    );
}

/// `nh3_near_631g`, `cpp-final`'s `NearDegeneratePairsMatchTheLadder`: the
/// C3v ammonia with H1 2e-6 bohr off along x, its two virtual e pairs
/// 7.4e-8 and 1.9e-7 Eh apart, no symmetry left; both taken, every
/// element within twice the ladder's bar, the pairs' part visible.
/// Slow: `the_pc_hessian_of_cs_ammonia_matches_the_reference`
/// is its fast representative, the PC chain with the tangents' rule.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_near_c3v_ammonia_takes_its_near_degenerate_pairs() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = the_degenerate_pairs_within(
        "nh3_near_631g",
        &[[10, 9], [12, 11]],
        "nevpt2_hessian_pc_nh3_near",
        (2.0, 10.0),
    );
}

/// `nh3_split_631g`, `cpp-final`'s `PairsPastTheRuleAreTaken`: H1
/// 3e-5 bohr off, the e pairs 1.1e-6 and 2.9e-6 Eh apart, past the 1e-6 Eh
/// floor and inside the reach, so both are taken, not divided: every
/// element within twice its bar and the asymmetry at round-off (1.2e-7
/// when they were divided).
/// Slow: `the_pc_hessian_of_cs_ammonia_matches_the_reference`
/// is its fast representative, the PC chain with the tangents' rule.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_split_ammonia_takes_its_pairs_past_the_floor() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let record = the_degenerate_pairs_within(
        "nh3_split_631g",
        &[[10, 9], [12, 11]],
        "nevpt2_hessian_pc_nh3_split",
        (2.0, 10.0),
    );
    let gap = record["min_inactive_gap"].as_f64().unwrap();
    println!("nh3_split_631g: smallest inactive gap {gap:.3e} Eh");
    assert!(gap > 1e-6, "the pairs are under the floor: not the case");
}

/// `ch4_split_631g`, `cpp-final`'s `NearDegenerateClusterMatchesTheLadder`:
/// the Td methane with H1 1e-3 bohr off along (1, 2, 3), one
/// virtual triple (13, 14, 15) a cluster inside the reach, its pairs 2.8e-6
/// to about 7.5e-5 Eh apart, taken whole, and the pair (10, 9), 9.2e-6:
/// every element within twice the ladder's bar, the pairs' part visible.
/// Slow: `the_pc_hessian_of_cs_ammonia_matches_the_reference`
/// is its fast representative, the PC chain with the tangents' rule.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_split_methane_takes_its_near_degenerate_cluster() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let record = the_degenerate_pairs_within(
        "ch4_split_631g",
        &[[10, 9], [14, 13], [15, 13], [15, 14]],
        "nevpt2_hessian_pc_ch4_split",
        (2.0, 10.0),
    );
    assert_eq!(
        record["degenerate_clusters"],
        serde_json::json!([[9, 10], [13, 14, 15]]),
        "the pair and the triple"
    );
}

/// `hexatriene_sto3g`, `cpp-final`'s `DistantEquivalentAtomsMatchTheLadder`:
/// all-trans hexatriene, CAS(6,6), its terminal carbons'
/// 1s pair (5, 4) 4.6e-7 Eh apart and the next, (1, 0), 3.7e-6, inside the
/// reach: the taken set the README's two, every element within twice the
/// ladder's bar; the pairs' part is a few bars here, visible past one.
/// Slow: `the_pc_hessian_of_cs_ammonia_matches_the_reference`
/// is its fast representative, the PC chain with the tangents' rule.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_hessian_of_hexatriene_takes_its_distant_equivalent_atoms_pairs() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = the_degenerate_pairs_within(
        "hexatriene_sto3g",
        &[[1, 0], [5, 4]],
        "nevpt2_hessian_pc_hexatriene",
        (2.0, 1.0),
    );
}

/// H1's offsets along x, bohr, of `nh3_near_631g`'s family (the C3v
/// ammonia, `nh3_c3v_631g`'s geometry, with H1 moved by s) that put its
/// closer virtual e pair 5e-5 of the reach under and over PC's 1e-4 Eh
/// reach, 0.99995e-4 and 1.00005e-4 Eh: the CASSCF's orbital energies on
/// the gfx1200 at s = 2.5e-3, 2.7e-3 and 2.9e-3 put that gap at 9.15e-5,
/// 9.88e-5 and 1.06e-4 Eh, and these are their quadratic's roots ∓ 5e-5,
/// 2.7e-7 bohr apart.
const REACH_OFFSETS: [f64; 2] = [2.733_55e-3, 2.733_82e-3];

/// The PC Hessian, Cartesian, of `nh3_near_631g`'s family at H1's offset
/// `s` along x, into `output`, and its `hessian.json`.
// FULL CHAIN: a scan: each geometry of `nh3_near_631g`'s family is the
// case's own, at offsets 2.7e-7 bohr apart.
fn pc_hessian_of_the_family(s: f64, output: &str) -> (Vec<f64>, serde_json::Value) {
    let atoms = reference("nh3_c3v_631g")["atoms"].clone();
    let bohr = 0.529_177_210_903;
    let mut xyz = String::from("4\nnh3_near_631g's family, bohr at CODATA 2018 in Angstrom\n");
    for (i, atom) in atoms.as_array().unwrap().iter().enumerate() {
        let mut r: Vec<f64> = serde_json::from_value(atom["coord"].clone()).unwrap();
        if i == 1 {
            r[0] += s;
        }
        let r: Vec<String> = r.iter().map(|v| format!("{:?}", v * bohr)).collect();
        xyz += &format!("{} {}\n", atom["symbol"].as_str().unwrap(), r.join(" "));
    }
    let geometry = common::fresh_output(&format!("{output}_geometry"));
    std::fs::create_dir_all(&geometry).unwrap();
    std::fs::write(geometry.join("molecule.xyz"), xyz).unwrap();
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("nh3_c3v_631g.toml")).unwrap();
    let text = text.replace("nh3_c3v_631g.xyz", "molecule.xyz");
    let mut config = Config::parse(&format!("{text}[hessian]\n"), &geometry).unwrap();
    let output = common::fresh_output(output);
    config.output = Some(output.clone());
    let ran = run(config, Backing::Real).expect("the Hessian's run");
    let total = ran
        .plan
        .output(Hessian::<Casscf>(PhantomData))
        .total()
        .to_vec();
    let record = std::fs::read_to_string(output.join("hessian.json")).unwrap();
    (total, serde_json::from_str(&record).unwrap())
}

/// The reach is where the two treatments meet (`cpp-final`'s README,
/// "Where a pair is taken", its gap curve): on `nh3_near_631g`'s
/// family the closer e pair just under the reach is taken and just over it
/// divided, the other pair, 2.6 times as far apart, divided in both, and
/// the two Hessians, 2e-7 bohr apart, agree within twice the golden's
/// largest bar: the pair's terms' O(gap) bias and the division's C / gap²
/// rounding both under it there.
/// Slow: `the_pc_hessian_of_cs_ammonia_matches_the_reference`
/// is its fast representative, the PC chain with the tangents' rule.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a scan: each geometry of `nh3_near_631g`'s family is the
// case's own, at offsets 2.7e-7 bohr apart.
fn the_pc_hessian_is_continuous_across_the_reach() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let [below, above] = REACH_OFFSETS.map(|s| {
        let (total, record) =
            pc_hessian_of_the_family(s, &format!("nevpt2_hessian_pc_reach_{s:e}"));
        let gap = record["min_inactive_gap"].as_f64().unwrap();
        println!(
            "s = {s:e}: smallest inactive gap {gap:.6e} Eh, pairs {}",
            record["degenerate_pairs"]
        );
        (total, record, gap)
    });
    let reach = fb_mrpt::nevpt2::hessian_tangents::REACH;
    assert!(
        below.2 < reach && above.2 > reach,
        "the gaps straddle the reach"
    );
    let taken = |r: &serde_json::Value| r["degenerate_pairs"].as_array().unwrap().len();
    assert_eq!(
        (taken(&below.1), taken(&above.1)),
        (1, 0),
        "taken under, divided over"
    );
    let bar = square(&reference("nh3_near_631g")["pc"]["bar"]);
    let largest = bar.iter().fold(0.0_f64, |l, b| l.max(*b));
    let apart = common::max_abs_difference(&below.0, &above.0);
    println!(
        "the Hessians across the reach differ by {apart:.3e}, against {:.3e}",
        2.0 * largest
    );
    assert!(apart <= 2.0 * largest, "across the reach {apart:e}");
}

/// The error of `[hessian]` beside PC-NEVPT2 at `pc_floor = 0` on the
/// fragment `text` (over `tests/data/nevpt2_hessian/`), into `output`:
/// refused `Numerical`, its message printed.
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn pc_refused(text: &str, output: &str) -> fb_core::error_handling::Error {
    let dir = common::data("nevpt2_hessian");
    let text = format!("{text}[hessian]\npc_floor = 0.0\n");
    let mut config = Config::parse(&text, &dir).unwrap();
    config.output = Some(common::fresh_output(output));
    let Err(error) = run(config, Backing::Real) else {
        panic!("{output}: the PC Hessian is refused");
    };
    println!("{output}: {error}");
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{error}"
    );
    error
}

/// The value after `named` in `message`, up to its next space.
fn after(message: &str, named: &str) -> Option<f64> {
    let at = message.find(named)? + named.len();
    message[at..].split([' ', ',', ';']).next()?.parse().ok()
}

/// The Schur-lift refusal on a real input (`cpp-final`'s
/// `NearbyBranchSwitchIsRefused`): `hcn_sto3g`'s geometry with CAS(6,6)
/// over orbitals 4 to 9, the π space and the σ pair beside it, at
/// `pc_floor = 0`. An x or y coordinate's CP response mixes σ and π, which
/// lifts Sir's null modes, t* 2.2e-4 to 4.6e-4 bohr, a symmetry's lift;
/// the z coordinates lift nothing. Refused `Numerical` in one error naming
/// every x and y coordinate with class Sir and a t* under the stated 1e-3
/// bohr bound, three orders under the fixtures' least (6.5 bohr), and no z
/// coordinate.
/// Slow: `the_pc_hessian_of_cs_ammonia_matches_the_reference`
/// is its fast representative, the PC chain through the product whose
/// lifts it reads.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case edits `hcn_sto3g`'s active space to CAS(6,6), a
// shape its one reader would need a run directory of its own for.
fn a_schur_lift_within_a_millibohr_is_refused_naming_each_coordinate() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("hcn_sto3g.toml")).unwrap();
    let text = (text.replace("ncas = 4", "ncas = 6"))
        .replace("nelecas = 4", "nelecas = 6")
        .replace("active = [5, 6, 7, 8]", "active = [4, 5, 6, 7, 8, 9]")
        .replace("contraction = \"sc\"", "contraction = \"pc\"");
    let error = pc_refused(&text, "nevpt2_hessian_pc_lift");
    let m = &error.message;
    assert!(m.contains("within 1e-3 bohr"), "{m}");
    for x in 0..9 {
        let named = format!(
            "atom {}'s {}, class Sir, t* ",
            x / 3,
            ["x", "y", "z"][x % 3]
        );
        match (x % 3, after(m, &named)) {
            (2, found) => assert!(found.is_none(), "{named}: a z coordinate lifts nothing"),
            (_, Some(t)) => assert!(t < 1e-3, "{named}{t}"),
            (_, None) => panic!("{named}: not named in {m}"),
        }
    }
    assert!(!m.contains("'s z,"), "no z coordinate: {m}");
}

/// The kept refusal on a real input (`cpp-final`'s
/// `ThinKeptClassIsRefused`): a C2v formaldehyde, CAS(6,6) over orbitals 5
/// to 10, at `pc_floor = 0`, where Sr and Si keep 2.9e-12 and 3.8e-12 of
/// their metrics' largest eigenvalues. Refused `Numerical` by
/// `nevpt2_response`'s walk, before its Lagrangian is solved, naming Sr
/// with its kept under 1e-10 and the `pc_floor` of 1e-10 that cuts it.
/// The push gate's refusal case, the cheaper of the two: the chain stops
/// at the walk, 1.5 s on the gfx1200.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn a_class_kept_under_1e_10_is_refused_before_the_lagrangian() {
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_c2v_sto3g.toml")).unwrap();
    let error = pc_refused(&text, "nevpt2_hessian_pc_kept");
    let m = &error.message;
    assert!(m.contains("nevpt2_response: "), "{m}");
    let origin = error.origin.file();
    assert!(
        origin.ends_with("walks.rs"),
        "the walk's, before the solve: {origin}"
    );
    assert!(m.contains("pc_floor of 1e-10 cuts it"), "{m}");
    let kept = after(m, "Sr keeps ").unwrap_or_else(|| panic!("Sr not named: {m}"));
    assert!(kept < 1e-10, "Sr keeps {kept}");
}

/// `h2co_c2v_sto3g` as an SC-QD state average over two roots: the
/// refusals' case of [`the_qd_divisions_are_refused_before_the_lagrangian_and_any_cp_solve`].
pub(crate) fn qd_c2v_text() -> String {
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_c2v_sto3g.toml")).unwrap();
    (text.replace(
        "conv_tol_grad = 1e-10\n",
        "conv_tol_grad = 1e-10\nnroots = 2\n",
    ))
    .replace(
        "contraction = \"pc\"",
        "contraction = \"sc\"\nquasi_degenerate = true",
    )
}

/// The CASSCF's run `from`'s files into a fresh `name`, its `casscf.json`'s
/// `energies` replaced by `edit`'s of them; `text`, a derivative of the
/// case, over it with `[casscf] load`: its error, `Numerical`, its message and
/// seconds printed.
// FULL CHAIN: the CASSCF is loaded from the case's own first run, its
// energies edited.
pub(crate) fn refused_with(
    text: &str,
    from: &Path,
    name: &str,
    edit: impl FnOnce(&mut [f64]),
) -> fb_core::error_handling::Error {
    let input = common::fresh_output(&format!("{name}_input"));
    std::fs::create_dir_all(&input).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(&path, input.join(path.file_name().unwrap())).unwrap();
    }
    let at = input.join("casscf.json");
    let mut record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&at).unwrap()).unwrap();
    let mut energies: Vec<f64> = (record["energies"].as_array().unwrap().iter())
        .map(|e| e.as_f64().unwrap())
        .collect();
    edit(&mut energies);
    record["energies"] = serde_json::json!(energies);
    std::fs::write(&at, record.to_string()).unwrap();
    let text = text.replace("[casscf]\n", "[casscf]\nload = true\n");
    let mut config = Config::parse(&text, &common::data("nevpt2_hessian")).unwrap();
    config.input = Some(input);
    config.output = Some(common::fresh_output(name));
    let started = std::time::Instant::now();
    let Err(error) = run(config, Backing::Real) else {
        panic!("{name}: the derivative is refused");
    };
    println!(
        "{name}: refused in {:.2} s at {}: {error}",
        started.elapsed().as_secs_f64(),
        error.origin
    );
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{error}"
    );
    error
}

/// `cpp-final`'s `RefusesBeforeAnythingRuns`, here before the
/// Lagrangian, any CP solve and any other step past the CASSCF:
/// SC-QD on `h2co_c2v_sto3g` over two roots, whose CASSCF (and its SC-QD
/// energy, for H_eff) one run writes, and a CASCI of three roots at its
/// orbitals (`[casci] start = "input"`) the edge E_2. The QD Hessian of
/// state 0 is then run over a `casscf.json` whose energies are edited, and
/// refused `Numerical` by `nevpt2_response` after H_eff, before its
/// Lagrangian and its CP solves, the run's one error: no
/// `casscf_response` is planned beside a QD `[nevpt2]`, and
/// `nevpt2_eigenvector_response` runs after `nevpt2_response`, so it is
/// skipped. Each names what is close:
/// root 1 at root 0 + 5e-9 ("CASSCF roots 0 and 1"); root 1 at E_2 − 5e-9
/// ("the ensemble's edge, roots 1 and 2"); and root 1 at E_1 + H_00 −
/// H_11, where the two roots are of different irreps, so H_eff's coupling
/// vanishes (checked under 1e-10) and its eigenvalues meet ("states 0 and
/// 1 of H_eff"). Each edited run's SCF and `eri` still run, before
/// `nevpt2_response`.
/// Slow: `the_qd_hessian_of_h4_matches_the_reference_at_state_zero`
/// is its fast representative, the QD chain whose table of divisions it
/// reads, every gap finite and above its floor.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's first run writes the SCF-QD energy and the
// CASSCF that its CASCI and its edited runs load.
fn the_qd_divisions_are_refused_before_the_lagrangian_and_any_cp_solve() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let dir = common::data("nevpt2_hessian");
    let written = common::fresh_output("nevpt2_qd_divisions_casscf");
    let mut config = Config::parse(&qd_c2v_text(), &dir).unwrap();
    config.output = Some(written.clone());
    run(config, Backing::Real).expect("the CASSCF and its SC-QD energy");
    let json = |at: &Path| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(at).unwrap()).unwrap()
    };
    let energy = json(&written.join("nevpt2.json"));
    let qd = &energy["quasi_degenerate"]["effective_hamiltonian"];
    let h = |i: usize, j: usize| qd[i][j].as_f64().unwrap();
    println!("H_eff {qd}");
    assert!(h(0, 1).abs() <= 1e-10, "the roots' coupling {}", h(0, 1));
    let casci = "[molecule]\nxyz = \"h2co_c2v_sto3g.xyz\"\ncharge = 0\nmultiplicity = 1\n\
         [basis]\nname = \"sto-3g\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\n[scf]\nenergy_tolerance = 1e-12\n\
         commutator_tolerance = 1e-10\n[casci]\nncas = 6\nnelecas = 6\n\
         active = [5, 6, 7, 8, 9, 10]\nnroots = 3\nstart = \"input\"\n";
    let mut config = Config::parse(casci, &dir).unwrap();
    config.input = Some(written.clone());
    let edge_run = common::fresh_output("nevpt2_qd_divisions_casci");
    config.output = Some(edge_run.clone());
    run(config, Backing::Real).expect("the CASCI at the CASSCF's orbitals");
    let edge = json(&edge_run.join("casci.json"))["energies"][2]
        .as_f64()
        .unwrap();
    println!("the edge E_2 {edge:.12}");

    let text = format!("{}[hessian]\nroot = 0\n", qd_c2v_text());
    let at = |e: &fb_core::error_handling::Error, file: &str, names: &str| {
        let text = e.to_string();
        assert!(e.origin.file().ends_with(file), "{file}'s: {text}");
        assert!(e.message.contains(names), "names {names}: {text}");
        assert!(
            !text.contains("[and also:"),
            "no other step ran to refuse: {text}"
        );
        let step = text.find("[step '").map(|i| &text[i..]);
        assert!(
            step.is_some_and(|s| s.starts_with("[step 'nevpt2_response']")),
            "{text}"
        );
    };
    let e = refused_with(&text, &written, "nevpt2_qd_divisions_roots", |e| {
        e[1] = e[0] + 5e-9
    });
    at(&e, "divisions.rs", "CASSCF roots 0 and 1");
    let e = refused_with(&text, &written, "nevpt2_qd_divisions_edge", |e| {
        e[1] = edge - 5e-9
    });
    at(&e, "divisions.rs", "the ensemble's edge, roots 1 and 2");
    let e = refused_with(&text, &written, "nevpt2_qd_divisions_qd", |e| {
        e[1] += h(0, 0) - h(1, 1)
    });
    at(&e, "lagrangian.rs", "states 0 and 1 of H_eff");
}

/// The fragment over `tests/data`'s geometries, as [`common::round_trip`]
/// parses it, with `[hessian]` and `tables` after it.
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn round_trip_text(tables: &str) -> String {
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_skew_sto3g.toml")).unwrap();
    let xyz = dir.join("h2co_skew_sto3g.xyz");
    let text = text.replace(
        "xyz = \"h2co_skew_sto3g.xyz\"",
        &format!("xyz = \"{}\"", xyz.display()),
    );
    format!("{text}[hessian]\n{tables}")
}

/// The Hessian of `run`.
fn total(run: &Run) -> Vec<f64> {
    run.plan
        .output(Hessian::<Casscf>(PhantomData))
        .total()
        .to_vec()
}

/// The Hessians of two runs within 1e-10 of the largest element.
fn same_hessian(what: &str, (a, b): (&Run, &Run)) {
    let (a, b) = (total(a), total(b));
    let top = max_abs(&a);
    let off = common::max_abs_difference(&a, &b);
    println!("{what}: the loading run's Hessian off by {off:.2e} of {top:.3e}");
    assert!(off <= 1e-10 * top, "{what}: {off:e}");
}

/// The round trips of `nevpt2_hessian_response`, `nevpt2_hessian_skeleton`
/// and `nevpt2_hessian` (`docs/step_files.md`, "The round-trip tests"), a
/// slow case: each through [`common::round_trip`], its `Output` the
/// writer's bitwise where read from a file, the frequencies rebuilt at
/// 1e-3 cm⁻¹, and for the two the sum reads the loading run's Hessian
/// within 1e-10 of its largest element, the summation's order and the
/// loading run's own CASSCF all that differ.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn the_nevpt2_hessians_steps_round_trip_through_their_files() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let files = ["nevpt2_hessian_response.json", "nevpt2_hessian_parts.npy"];
    let text = round_trip_text("[nevpt2_hessian_response]\n");
    let (ran, loaded) = common::round_trip::<Nevpt2HessianResponseStep>(
        &text,
        Backing::Real,
        "nevpt2_hessian_response",
        &files,
    );
    let (a, b) = (
        ran.plan.output(Nevpt2HessianResponseStep),
        loaded.plan.output(Nevpt2HessianResponseStep),
    );
    assert_eq!(a.report(), b.report());
    assert!(a.parts().zip(b.parts()).all(|(x, y)| x == y));
    drop((a, b));
    same_hessian("nevpt2_hessian_response", (&ran, &loaded));
    drop((ran, loaded));

    let text = round_trip_text("[nevpt2_hessian_skeleton]\n");
    let (ran, loaded) = common::round_trip::<Nevpt2HessianSkeletonStep>(
        &text,
        Backing::Real,
        "nevpt2_hessian_skeleton",
        &["nevpt2_hessian_skeleton.npy"],
    );
    assert_eq!(
        ran.plan.output(Nevpt2HessianSkeletonStep).skeleton(),
        loaded.plan.output(Nevpt2HessianSkeletonStep).skeleton()
    );
    same_hessian("nevpt2_hessian_skeleton", (&ran, &loaded));
    drop((ran, loaded));

    let text = round_trip_text("");
    let (ran, loaded) = common::round_trip_reporting::<Hessian<Casscf>>(
        &text,
        Backing::Real,
        "hessian",
        &["hessian.json", "hessian.npy"],
        &["hessian.json"],
    );
    let (a, b) = (
        ran.plan.output(Hessian::<Casscf>(PhantomData)),
        loaded.plan.output(Hessian::<Casscf>(PhantomData)),
    );
    assert_eq!(a.total(), b.total());
    let energies =
        |h: &fb_steps::HessianOutput| (h.casscf().and_then(|c| c.nevpt2())).map(|n| n.energies());
    assert_eq!(
        (a.asymmetry(), a.sum_rule(), energies(&a)),
        (b.asymmetry(), b.sum_rule(), energies(&b))
    );
    let modes = common::max_abs_difference(a.frequencies(), b.frequencies());
    assert!(modes <= 1e-3, "the frequencies off by {modes:e} cm⁻¹");
}

/// Each `x × x` row-major part's `max |P − Pᵀ|` and `max |P|`.
fn asymmetry_of(p: &[f64]) -> (f64, f64) {
    (symmetrize(&mut p.to_vec(), p.len().isqrt()), max_abs(p))
}

/// The turn of each atom's x and y a quarter about z over `n_atom` atoms
/// (exact in binary, Q ≠ Qᵀ).
fn quarter_turn(n_atom: usize) -> Vec<Vec<f64>> {
    let k = 3 * n_atom;
    let mut q: Vec<Vec<f64>> = (0..k).map(|_| vec![0.0; k]).collect();
    for a in 0..n_atom {
        let x = 3 * a;
        (q[x][x + 1], q[x + 1][x], q[x + 2][x + 2]) = (1.0, -1.0, 1.0);
    }
    q
}

/// A QD case: `name`'s golden ([`reference`]'s), its
/// config `<dir>/<toml>.toml` of `tests/data/`, and the `weights` line
/// `[casscf]` takes beside its own (empty at the config's equal weights),
/// and `run`, the run directory whose SCF and CASSCF it loads, where one
/// holds its shape.
struct QdCase<'a> {
    name: &'a str,
    dir: &'a str,
    toml: &'a str,
    weights: &'a str,
    run: Option<&'a str>,
}

/// `h2co_skew_ccpvdz_sa3`, three equal weights.
const SKEW: QdCase = QdCase {
    name: "h2co_skew_ccpvdz_sa3",
    dir: "nevpt2_gradient",
    toml: "h2co_skew_ccpvdz_sa3",
    weights: "",
    run: Some("h2co_skew_ccpvdz_sa3"),
};

/// `h2co_skew_ccpvdz_sa3_w424`, the same at 0.4/0.2/0.4: a zeta pair
/// (0, 2) and two rotating ones.
const SKEW_W424: QdCase = QdCase {
    name: "h2co_skew_ccpvdz_sa3_w424",
    dir: "nevpt2_gradient",
    toml: "h2co_skew_ccpvdz_sa3",
    weights: "weights = [0.4, 0.2, 0.4]\n",
    run: None,
};

/// `h2co_skew_ccpvdz_sa3_weighted`, the same at 0.4/0.4/0.2: (0, 1) an
/// equal pair, (0, 2) and (1, 2) rotating.
const SKEW_WEIGHTED: QdCase = QdCase {
    name: "h2co_skew_ccpvdz_sa3_weighted",
    dir: "nevpt2_gradient",
    toml: "h2co_skew_ccpvdz_sa3",
    weights: "weights = [0.4, 0.4, 0.2]\n",
    run: None,
};

/// `h4_631g_sa2`, two equal weights.
const H4: QdCase = QdCase {
    name: "h4_631g_sa2",
    dir: "nevpt2_hessian",
    toml: "h4_631g_sa2",
    weights: "",
    run: None,
};

/// `h3p_skew_631g_sa2`, the light QD fixture (skew H₃⁺ in 6-31G, CAS(2,2),
/// two equal weights), its reference this tree's own gradient's stencil.
const H3P: QdCase = QdCase {
    name: "h3p_skew_631g_sa2",
    dir: "nevpt2_hessian_light",
    toml: "h3p_skew_631g_sa2",
    weights: "",
    run: None,
};

/// QD state `state` of `case` under `contraction` (PC at `pc_floor = 0`)
/// from the config, its SCF and CASSCF loaded where `case.run` holds them,
/// in the coordinates `q` when given, into `output`:
/// the CASSCF's roots the
/// golden's within 1e-8 hartree each; every element of the Cartesian
/// Hessian within its golden's recorded bar (`sc.states[state].bar`),
/// the asymmetry under 1e-9 of max |H| and the sum over atoms under
/// 1e-7, each also under the state's largest bar; `hessian.json`'s
/// state, ρ summing to 1 within 1e-12, W of trace 1 and ρ its diagonal,
/// an eigenvalue a root, the maxima and term (ii)'s share finite, and
/// every one of `gaps` finite and above its floor; and
/// each of `nevpt2_hessian_response`'s parts symmetric under 1e-9 of the
/// largest share it sums (each is symmetric to its solves' residuals,
/// times what they multiply), ζ's the report's `zeta_shares`. Prints
/// the run's seconds and the worst element over `block`'s Cartesians.
#[expect(
    clippy::too_many_lines,
    reason = "every check of one run against its golden, under bars built from the same case"
)]
// FULL CHAIN: the cases without a `run`: `h4_631g_sa2`'s SCF and CASSCF
// take 0.14 s a run (gfx1200, release), under its directory's guard of
// about 0.6 s for its two push cases, and the skew formaldehyde at unequal
// weights is another shape than its run directory's.
fn the_qd_state_matches(
    (case, contraction): (&QdCase, &str),
    state: usize,
    (q, block): (Option<&[Vec<f64>]>, &[usize]),
    output: &str,
) {
    let golden = reference(case.name);
    let want = &golden[contraction]["states"][state];
    assert_eq!(
        want["state"].as_u64(),
        Some(state as u64),
        "the golden's state"
    );
    let dir = common::data(case.dir);
    let text = std::fs::read_to_string(dir.join(format!("{}.toml", case.toml))).unwrap();
    let text = text.replace("[nevpt2]\n", &format!("{}[nevpt2]\n", case.weights));
    let coordinates = q.map(key).unwrap_or_default();
    // PC at `cpp-final`'s floor for these fixtures, 0 (#4214).
    let floor = if contraction == "pc" {
        "pc_floor = 0\n"
    } else {
        ""
    };
    let text = format!(
        "{text}contraction = \"{contraction}\"\n[hessian]\nroot = {state}\nterms = true\n\
         {floor}{coordinates}"
    );
    let mut config = match case.run {
        Some(run) => common::loaded(run, common::from_casscf(&text)),
        None => Config::parse(&text, &dir).unwrap(),
    };
    let output = common::fresh_output(output);
    config.output = Some(output.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the QD state's run");
    if case.run.is_some() {
        assert!(
            ran.loaded("scf") && ran.loaded("casscf"),
            "the SCF and the CASSCF loaded"
        );
    }
    println!(
        "{} QD state {state}'s chain ran in {:.1} s",
        case.name,
        started.elapsed().as_secs_f64()
    );
    for line in ran.report() {
        println!("{line}");
    }
    let roots = golden["reference"]["casscf_energies"].as_array().unwrap();
    let energies = ran.plan.output(CasscfStep).energies().to_vec();
    assert_eq!(energies.len(), roots.len(), "the roots");
    for (got, want) in energies.iter().zip(roots) {
        let want = want.as_f64().unwrap();
        println!("E_CASSCF {got:.12} against {want:.12}");
        assert!((got - want).abs() <= ENERGY_BAR, "E_CASSCF {got}");
    }
    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    for (part, p) in out.terms() {
        println!("{part}: max |part| {:.6e}", max_abs(p));
    }
    let (hessian, bar) = (square(&want["hessian"]), square(&want["bar"]));
    let largest = bar.iter().fold(0.0_f64, |l, b| l.max(*b));
    let (hessian, bar) = over_span(q, hessian, bar);
    let total = out.total();
    let n = hessian.len().isqrt();
    let (mut worst, mut at) = (0.0_f64, 0);
    for (i, ((got, want), bar)) in total.iter().zip(&hessian).zip(&bar).enumerate() {
        let ratio = (got - want).abs() / bar;
        if ratio > worst {
            (worst, at) = (ratio, i);
        }
    }
    let miss = (total.iter().zip(&hessian)).fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
    println!(
        "QD state {state}: max |H − H_ref| {miss:.2e}; worst element ({}, {}): {:.10} against \
         {:.10}, {worst:.3} of its bar {:.2e}; asymmetry {:.2e}, sum rule {:.2e}, largest bar \
         {largest:.2e}; frequencies {:?}",
        at / n,
        at % n,
        total[at],
        hessian[at],
        bar[at],
        out.asymmetry(),
        out.sum_rule(),
        out.frequencies()
    );
    let on_block = (block
        .iter()
        .flat_map(|&i| block.iter().map(move |&j| i * n + j)))
    .map(|e| (total[e] - hessian[e]).abs() / bar[e])
    .fold(0.0_f64, f64::max);
    if !block.is_empty() {
        println!("QD state {state} over the Cartesians {block:?}: worst {on_block:.3} of its bar");
    }
    assert!(worst <= 1.0, "element {at} at {worst} of its bar");
    let (asymmetry, sum_rule) = (out.asymmetry(), out.sum_rule());
    let top = max_abs(total);
    assert!(
        asymmetry <= ASYMMETRY * top && asymmetry <= largest,
        "asymmetry {asymmetry:e}"
    );
    assert!(
        sum_rule <= SUM_RULE && sum_rule <= largest,
        "sum rule {sum_rule:e}"
    );
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(output.join("hessian.json")).unwrap())
            .unwrap();
    println!(
        "state {}, ρ {}, eigenvalues {}, max |θ| {}, max |κ_oo| {}, max |ζ| {}, max |z^c| {}, \
         term (ii)'s share {}",
        record["state"],
        record["rho"],
        record["eigenvalues"],
        record["max_theta"],
        record["max_kappa_oo"],
        record["max_zeta"],
        record["max_zc"],
        record["term_ii_share"]
    );
    assert_eq!(record["state"].as_u64(), Some(state as u64), "the state");
    let floats = |key: &str| -> Vec<f64> {
        (record[key].as_array().unwrap().iter())
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let (rho, w) = (floats("rho"), floats("w"));
    let r = roots.len();
    assert_eq!(
        (rho.len(), w.len(), floats("eigenvalues").len()),
        (r, r * r, r)
    );
    assert!((rho.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "ρ {rho:?}");
    for (i, value) in rho.iter().enumerate() {
        assert!(
            (w[(r + 1) * i] - value).abs() <= 1e-12,
            "ρ is diag W: {w:?}, {rho:?}"
        );
    }
    for key in [
        "max_theta",
        "max_kappa_oo",
        "max_zeta",
        "max_zc",
        "term_ii_share",
    ] {
        assert!(record[key].as_f64().is_some_and(f64::is_finite), "{key}");
    }
    // The table of divisions (#4181): every gap finite and above its
    // floor, 1e-8 Eh for the three refused, 1e-6 for the inactive pair's
    // rule, and a denominator, which is never refused, positive.
    let gaps = &record["gaps"];
    println!("gaps {gaps}");
    for (key, floor) in [
        ("qd_gap", 1e-8),
        ("root_gap", 1e-8),
        ("edge_gap", 1e-8),
        ("min_inactive_gap", 1e-6),
        ("min_denominator", 0.0),
    ] {
        let gap = gaps[key].as_f64();
        assert!(
            gap.is_some_and(|g| g.is_finite() && g > floor),
            "gaps.{key} {gap:?}"
        );
    }
    for part in ["root_hessian", "zeta", "term_ii"] {
        assert!(record["terms"].get(part).is_some(), "terms: {part}");
    }
    if contraction == "pc" {
        pc_qd_record(&record, r);
    }
    // Each part's asymmetry is bounded by 1e-9 of the largest share it
    // sums, not of its own largest element: a part that is the residue of
    // a cancellation (ζ's at a state mostly of a rotating pair's root,
    // its multiplier round-off small) carries its shares' round-off,
    // which its own size is far under. ζ's pieces are the report's
    // `zeta_shares`, its four shares and the products its xx share's
    // blocks subtract (κᵀ H κ at ζ's RDMs less at zero ones, at w424's
    // state 1 hundreds of times the part); every other part is one piece
    // as the step forms it, its share its own largest element.
    let response = ran.plan.output(Nevpt2HessianResponseStep);
    let zeta_shares = response
        .report()
        .zeta_shares
        .expect("a QD state's ζ shares");
    for (part, p) in response.parts() {
        let (skew, top) = asymmetry_of(p);
        let shares = match part {
            "zeta" => zeta_shares.max(top),
            _ => top,
        };
        println!("{part}: max |P| {top:.6e}, its shares {shares:.6e}, max |P − Pᵀ| {skew:.2e}");
        assert!(
            skew <= ASYMMETRY * shares,
            "{part}: asymmetry {skew:e} of its shares' {shares:e}"
        );
    }
}

/// QD state 0 of `h2co_skew_ccpvdz_sa3` in the quarter-turned coordinates
/// ([`the_qd_state_matches`]; the golden's frame is the Cartesians, which
/// the Hessian is reported in, so Q and Qᵀ are not swapped anywhere a QD
/// state's product or rotation terms take them). A slow case: a cc-pVDZ
/// state average's CP solve, the QD product over twelve coordinates and
/// term (ii)'s three couplings.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_qd_states_hessian_of_skew_formaldehyde_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let q = quarter_turn(4);
    the_qd_state_matches(
        (&SKEW, "sc"),
        0,
        (Some(&q), &[]),
        "nevpt2_hessian_qd_state0",
    );
}

/// QD state 1 of `h2co_skew_ccpvdz_sa3` in Cartesians
/// ([`the_qd_state_matches`]). A slow case, as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_second_qd_states_hessian_of_skew_formaldehyde_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_qd_state_matches((&SKEW, "sc"), 1, (None, &[]), "nevpt2_hessian_qd_state1");
}

/// QD state 2 of `h2co_skew_ccpvdz_sa3` in Cartesians
/// ([`the_qd_state_matches`]). A slow case, as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_third_qd_states_hessian_of_skew_formaldehyde_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_qd_state_matches((&SKEW, "sc"), 2, (None, &[]), "nevpt2_hessian_qd_state2");
}

/// Every QD state of `h2co_skew_ccpvdz_sa3_w424` in Cartesians
/// ([`the_qd_state_matches`]), `cpp-final`'s `MatchesTheUnequalWeightFixture`:
/// at 0.4/0.2/0.4 the pairs (0, 1) and (1, 2) rotate, their Θ the
/// CP solve's, and (0, 2) is a ζ pair, its θ Eq. `qd-theta`'s; each
/// golden's bar 1.2e-7, 1.6e-7 and 2.9e-7 hartree/bohr² at its largest.
/// Slow: `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the skew formaldehyde at 0.4/0.2/0.4 is another shape than
// its run directory's, and this slow case is its one reader.
fn every_qd_states_hessian_of_skew_formaldehyde_at_unequal_weights_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for state in 0..3 {
        let output = format!("nevpt2_hessian_qd_w424_state{state}");
        the_qd_state_matches((&SKEW_W424, "sc"), state, (None, &[]), &output);
    }
}

/// QD state 0 of `h4_631g_sa2` (H4 in 6-31G, CAS(2,2), two equal
/// weights) in Cartesians ([`the_qd_state_matches`]; its golden's bar
/// 5.7e-8 hartree/bohr² at its largest), `cpp-final`'s
/// `MatchesTheH4Fixture` at state 0 and `MatchesTheH4FixtureStateZeroOnABlock`:
/// the latter's block, the z of atoms 0, 1 and 2, is printed on
/// its own, its elements among the whole's (`[hessian] coordinates` are
/// `3 n_atom` square, so a block costs the whole run). Slow:
/// `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero` is
/// its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_qd_hessian_of_h4_matches_the_reference_at_state_zero() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_qd_state_matches(
        (&H4, "sc"),
        0,
        (None, &[2, 5, 8]),
        "nevpt2_hessian_qd_h4_state0",
    );
}

/// QD state 1 of `h4_631g_sa2` in Cartesians ([`the_qd_state_matches`];
/// its golden's bar 7.0e-8 hartree/bohr² at its largest), `cpp-final`'s
/// `MatchesTheH4Fixture` at state 1.
/// Slow: `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_qd_hessian_of_h4_matches_the_reference_at_state_one() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_qd_state_matches((&H4, "sc"), 1, (None, &[]), "nevpt2_hessian_qd_h4_state1");
}

/// The least kept metric eigenvalue over the largest a PC-QD state's
/// product takes, `cpp-final`'s `kKept`: under it a ket is refused.
const KEPT: f64 = 1e-10;
/// The least Schur-lift step, bohr, `cpp-final`'s `kLiftStep`.
const LIFT_STEP: f64 = 1e-3;

/// A PC-QD state's `hessian.json` over `roots` roots: `pc_floor`
/// 0, the run's; `ket_kept` and
/// `ket_lift_step` one entry a ket, eight classes each, `kept` and
/// `lift_step` each class's least over them; every class with a metric
/// kept at or above 1e-10 and every t* at or past 1e-3 bohr, `cpp-final`'s
/// conditioning checks.
fn pc_qd_record(record: &serde_json::Value, roots: usize) {
    println!(
        "pc_floor {}, ket_kept {}, ket_lift_step {}",
        record["pc_floor"], record["ket_kept"], record["ket_lift_step"]
    );
    assert_eq!(record["pc_floor"].as_f64(), Some(0.0), "pc_floor");
    let kets = |key: &str| -> Vec<Vec<Option<f64>>> {
        (record[key].as_array().unwrap().iter())
            .map(|k| {
                (k.as_array().unwrap().iter())
                    .map(serde_json::Value::as_f64)
                    .collect()
            })
            .collect()
    };
    let (kept, steps) = (kets("ket_kept"), kets("ket_lift_step"));
    assert_eq!((kept.len(), steps.len()), (roots, roots), "a ket each");
    for c in 0..8 {
        let least = (kept.iter())
            .filter_map(|k| k[c])
            .fold(f64::INFINITY, f64::min);
        assert_eq!(record["kept"][c].as_f64(), Some(least), "kept[{c}]");
        let step = (steps.iter()).filter_map(|k| k[c]).reduce(f64::min);
        assert_eq!(record["lift_step"][c].as_f64(), step, "lift_step[{c}]");
    }
    for (ket, (kept, steps)) in kept.iter().zip(&steps).enumerate() {
        assert_eq!((kept.len(), steps.len()), (8, 8), "ket {ket}'s classes");
        for (c, k) in kept.iter().enumerate() {
            let k = k.expect("a kept a class");
            assert!(k == 0.0 || k >= KEPT, "ket {ket} class {c}: kept {k:e}");
        }
        for (c, t) in steps.iter().enumerate() {
            assert!(
                t.is_none_or(|t| t >= LIFT_STEP),
                "ket {ket} class {c}: t* {t:?}"
            );
        }
    }
}

/// QD state 0 of `h4_631g_sa2` under PC in Cartesians
/// ([`the_qd_state_matches`], [`pc_qd_record`]; its golden's PC bar
/// 3.5e-9 hartree/bohr² at its largest), `cpp-final`'s
/// `MatchesTheH4Fixture` at state 0 and `MatchesTheH4FixtureStateZeroOnABlock`:
/// the block, the z of atoms 0, 1 and 2, printed on its own,
/// its elements among the whole's. Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_qd_state_matches(
        (&H4, "pc"),
        0,
        (None, &[2, 5, 8]),
        "nevpt2_hessian_pc_qd_h4_state0",
    );
}

/// QD state 0 of `h3p_skew_631g_sa2` in Cartesians
/// ([`the_qd_state_matches`]) against its light reference, this tree's own
/// gradient's stencil. Slow:
/// `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_qd_hessian_of_skew_h3_plus_matches_the_reference_at_state_zero() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_qd_state_matches((&H3P, "sc"), 0, (None, &[]), "nevpt2_hessian_qd_h3p");
}

/// QD state 0 of `h3p_skew_631g_sa2` over [`span`]'s two rows, reported
/// in Cartesians ([`the_qd_state_matches`]), against its light reference
/// over their span ([`over_span`]), the sum rule exact there (the full
/// case and the nightly test it): the push gate's QD case.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero() {
    let q = span(3, 2);
    the_qd_state_matches((&H3P, "sc"), 0, (Some(&q), &[]), "nevpt2_hessian_qd_span");
}

/// QD state 0 of `h3p_skew_631g_sa2` under PC in Cartesians
/// ([`the_qd_state_matches`], [`pc_qd_record`]) against its light
/// reference. Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_pc_qd_hessian_of_skew_h3_plus_matches_the_reference_at_state_zero() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_qd_state_matches((&H3P, "pc"), 0, (None, &[]), "nevpt2_hessian_pc_qd_h3p");
}

/// QD state 0 of `h3p_skew_631g_sa2` under PC over [`span`]'s two rows
/// ([`the_qd_state_matches`], [`pc_qd_record`]) against its light
/// reference over their span ([`over_span`]), as the SC case's: the push
/// gate's PC-QD case.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero() {
    let q = span(3, 2);
    the_qd_state_matches(
        (&H3P, "pc"),
        0,
        (Some(&q), &[]),
        "nevpt2_hessian_pc_qd_span",
    );
}

/// QD state 1 of `h4_631g_sa2` under PC in Cartesians
/// ([`the_qd_state_matches`]; its golden's PC bar 4.4e-9 hartree/bohr²
/// at its largest), `cpp-final`'s `MatchesTheH4Fixture` at state 1.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_qd_hessian_of_h4_matches_the_reference_at_state_one() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_qd_state_matches(
        (&H4, "pc"),
        1,
        (None, &[]),
        "nevpt2_hessian_pc_qd_h4_state1",
    );
}

/// QD states 1 and 2 of `h2co_skew_ccpvdz_sa3` under PC in Cartesians
/// ([`the_qd_state_matches`]; the golden's PC bars 5.9e-8 and 3.6e-8
/// hartree/bohr² at their largest), `cpp-final`'s
/// `MatchesTheSkewFixtureStateOne` and `StateTwo`.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pc_qd_hessians_of_skew_formaldehyde_match_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for state in 1..3 {
        let output = format!("nevpt2_hessian_pc_qd_state{state}");
        the_qd_state_matches((&SKEW, "pc"), state, (None, &[]), &output);
    }
}

/// QD state 1 of `h2co_skew_ccpvdz_sa3_weighted` (0.4/0.4/0.2) under PC
/// in Cartesians ([`the_qd_state_matches`]; the golden's PC bar 1.0e-7
/// hartree/bohr² at its largest), `cpp-final`'s
/// `MatchesTheUnequalWeightFixture`.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the skew formaldehyde at 0.4/0.4/0.2 is another shape than
// its run directory's, and this slow case is its one reader.
fn the_pc_qd_hessian_of_skew_formaldehyde_at_unequal_weights_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let output = "nevpt2_hessian_pc_qd_weighted_state1";
    the_qd_state_matches((&SKEW_WEIGHTED, "pc"), 1, (None, &[]), output);
}

/// `cpp-final`'s `RefusesAThinKeptClass`: `h2co_c2v_sto3g` as a
/// PC-QD state average over two roots, its state 0 at `pc_floor = 0`,
/// where a ket's class keeps a mode under 1e-10 of its
/// metric's largest eigenvalue: refused `Numerical` by the product, naming
/// the state, the class, its kept, under 1e-10, and the `pc_floor` of
/// 1e-10 that cuts it.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative, the PC-QD chain through the product whose
/// walks refuse it.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn a_pc_qd_ket_kept_under_1e_10_is_refused() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_c2v_sto3g.toml")).unwrap();
    let text = (text.replace(
        "conv_tol_grad = 1e-10\n",
        "conv_tol_grad = 1e-10\nnroots = 2\n",
    ))
    .replace(
        "contraction = \"pc\"",
        "contraction = \"pc\"\nquasi_degenerate = true",
    );
    let text = format!("{text}[hessian]\nroot = 0\npc_floor = 0\n");
    let mut config = Config::parse(&text, &dir).unwrap();
    config.output = Some(common::fresh_output("nevpt2_hessian_pc_qd_kept"));
    let started = std::time::Instant::now();
    let Err(error) = run(config, Backing::Real) else {
        panic!("a ket kept under 1e-10 was differentiated");
    };
    println!(
        "refused in {:.1} s at {}: {error}",
        started.elapsed().as_secs_f64(),
        error.origin
    );
    let m = &error.message;
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{error}"
    );
    assert!(m.contains(" of state "), "the state: {m}");
    assert!(m.contains("a pc_floor of 1e-10 or more cuts it"), "{m}");
    let kept = after(m, "it keeps ").unwrap_or_else(|| panic!("no kept: {m}"));
    assert!(kept < KEPT, "keeps {kept}");
}

/// `DfHessian<Casscf>` and `casscf_hessian_response` beside a QD
/// `[nevpt2]`: QD state 0 of `h2co_skew_ccpvdz_sa3` as the case
/// above, both steps writing. The body runs at `nevpt2_response`'s mix ρ
/// and multipliers, E_ρ's E_xy with the Z terms' L_AB folded in, ζ's
/// shares from the same pass, the root's Θ stack over every pair, and the
/// CP step solves the columns alone. Each written file, the seven E_xy
/// pieces, the root's Θ stack at ρ, ζ's two shares and the three λ
/// stacks, within 1e-12 of its largest element of the step's `Output`,
/// the library's numbers (an `.npy` holds them exactly, so the bar is
/// round-off's margin only); ρ sums to 1 within 1e-12 (a diagonal of
/// W = u uᵀ, u a unit eigenvector, to the eigensolver's rounding); ζ's
/// shares finite and not zero; the CP step's response and its four terms
/// zero, no root's terms being its beside `[nevpt2]`; every column's
/// residual under `[casscf] response_tolerance`'s 1e-10. A slow case: a
/// cc-pVDZ state average's CP solve and the QD product, as the case
/// above.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_states_casscf_hessian_steps_run_at_rho_and_write_zetas_shares() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let dir = common::data("nevpt2_gradient");
    let text = std::fs::read_to_string(dir.join("h2co_skew_ccpvdz_sa3.toml")).unwrap();
    let text = format!("{text}contraction = \"sc\"\n[hessian]\nroot = 0\n");
    let mut config = common::loaded("h2co_skew_ccpvdz_sa3", common::from_casscf(&text));
    let output = common::fresh_output("nevpt2_hessian_qd_casscf_steps");
    config.output = Some(output.clone());
    for table in ["df_hessian", "casscf_hessian_response"] {
        config.set_table(table, "write = true\n").unwrap();
    }
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the QD state's run");
    println!(
        "the QD state's chain ran in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    for line in ran.report() {
        println!("{line}");
    }
    let (df, cp) = (
        ran.plan.output(DfHessian::<Casscf>(PhantomData)),
        ran.plan.output(CasscfHessianResponseStep),
    );
    let rho = df.one_hot();
    let sum: f64 = rho.iter().sum();
    println!("ρ {rho:?}, Σ ρ − 1 = {:.1e}", sum - 1.0);
    assert!((sum - 1.0).abs() <= 1e-12, "ρ {rho:?} sums to {sum}");
    let [skeleton, mixed] = df.zeta();
    for (name, share) in [("∂²T/∂R∂R", skeleton), ("∂²T/∂R∂λ", mixed)] {
        let top = max_abs(share);
        println!("ζ's {name}: max {top:.6e}");
        assert!(top.is_finite() && top > 0.0, "ζ's {name}: max {top:e}");
    }
    let pieces: Vec<f64> = df.terms().flat_map(|(_, t)| t.iter().copied()).collect();
    let (orbital, ci, theta) = cp.lambda();
    for (file, held) in [
        ("casscf_explicit_hessian.npy", &pieces[..]),
        ("casscf_root_rhs_theta.npy", df.root_rhs()[2]),
        ("casscf_zeta_skeleton.npy", skeleton),
        ("casscf_zeta_mixed.npy", mixed),
        ("casscf_lambda_orbital.npy", orbital),
        ("casscf_lambda_ci.npy", ci),
        ("casscf_lambda_theta.npy", theta),
    ] {
        // The C-order files read back in their own order, as the step's
        // load reads them.
        let path = output.join(file);
        let shape = fb_io::npy::read_npy_shape(&path).unwrap();
        let mut read = vec![0.0; shape.iter().product()];
        assert_eq!(read.len(), held.len(), "{file}: its length");
        if file == "casscf_explicit_hessian.npy" || file == "casscf_zeta_skeleton.npy" {
            fb_io::npy::read_npy_c_into(&path, &shape, &mut read).unwrap();
        } else {
            fb_io::npy::read_npy_into(&path, &shape, &mut read).unwrap();
        }
        let (off, top) = (common::max_abs_difference(&read, held), max_abs(held));
        println!("{file}: {off:.1e} of max {top:.6e}");
        assert!(off <= 1e-12 * top, "{file}: off by {off:e} of {top:e}");
    }
    let terms = cp.terms().flat_map(|(_, t)| t.iter());
    let largest = (cp.response().iter().chain(terms)).fold(0.0_f64, |l, x| l.max(x.abs()));
    assert!(
        largest == 0.0,
        "the CP step's response or terms: {largest:e}"
    );
    for (x, r) in cp.residuals().iter().enumerate() {
        assert!(*r < 1e-10, "column {x}: residual {r:e}");
    }
}

/// The ladder's bar factor on `h2nb_sto3g_sa2_hessian`'s elements,
/// `cpp-final`'s `kBars`: its SC bars are the floor, 1.7e-8
/// hartree/bohr² at the largest, near the analytic Hessian's own solves.
const H2NB_BARS: f64 = 2.0;
/// The largest element allowed between two irreps, hartree/bohr²: C2v's
/// zeros, to the solves' residuals through the first-order form.
const ACROSS_IRREPS: f64 = 1e-9;

/// SC's conditioning bar on ρ_t = σ_t / |N_t| (`docs/nevpt2_hessian.md`,
/// "SC").
const ROUNDING: f64 = 1e-7;

/// QD state 0 of `h2nb_sto3g_sa2` (H₂N–B, STO-3G, CAS(4,3), SA2 over
/// 1A1 and 1B2, SC) from its config in its golden's symmetry-adapted
/// coordinates, `cpp-final`'s
/// `CoupledA1B2StateZeroMatchesAlongTheA1Vibrations` and the state-0
/// halves of `CoupledA1B2RefusesStateOne` and `ScCoupledA1B2FlagsNoPair`:
/// the CASSCF's roots the golden's within 1e-8 hartree each; no pair of
/// coordinates partnered nor refused (the golden's SC expected-refusal set is
/// empty: the rigid translations, round-off directions, break no
/// symmetry) and the defect 0; no element between two irreps past 1e-9;
/// and every element of `h2nb_sto3g_sa2_hessian`'s SC state-0 block
/// (every coordinate but B1 1, B2 1 and B2 2, along which SC's surface
/// crosses over and does not ladder), the A1 vibrations' among
/// them, within twice its bar, in the golden's frame Q H Qᵀ; ρ_t reported
/// for root 0 and every root W weighs, each under 1e-7, and written to
/// `hessian.json` as `rounding`.
/// Slow: `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one run, its frame and its rounding, then the ladder's bar that needs all three"
)]
fn the_coupled_qd_state_zero_of_h2nb_matches_its_ladder() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let name = "h2nb_sto3g_sa2";
    let golden = reference(name);
    let whole = reference(&format!("{name}_hessian"));
    assert_eq!(golden["coordinates"], whole["coordinates"], "one frame");
    assert!(
        golden["expected_refusals"]["sc"]
            .as_array()
            .unwrap()
            .is_empty(),
        "SC refuses nothing"
    );
    let q = rows(&golden["coordinates"]["vectors"]);
    let strings = |v: &serde_json::Value| -> Vec<String> {
        (v.as_array().unwrap().iter())
            .map(|s| s.as_str().unwrap().to_owned())
            .collect()
    };
    let (labels, irreps) = (
        strings(&golden["coordinates"]["labels"]),
        strings(&golden["coordinates"]["irreps"]),
    );
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    let text = format!(
        "{text}contraction = \"sc\"\n[hessian]\nroot = 0\nterms = true\n{}",
        key(&q)
    );
    let mut config = common::loaded(name, common::from_casscf(&text));
    let output = common::fresh_output("nevpt2_hessian_qd_h2nb_state0");
    config.output = Some(output.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("state 0's run");
    println!(
        "{name} QD state 0's chain ran in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    for line in ran.report() {
        println!("{line}");
    }
    let roots = whole["reference"]["casscf_energies"].as_array().unwrap();
    let energies = ran.plan.output(CasscfStep).energies().to_vec();
    assert_eq!(energies.len(), roots.len(), "the roots");
    for (got, want) in energies.iter().zip(roots) {
        let want = want.as_f64().unwrap();
        println!("E_CASSCF {got:.12} against {want:.12}");
        assert!((got - want).abs() <= ENERGY_BAR, "E_CASSCF {got}");
    }
    let report = ran.plan.output(Nevpt2HessianResponseStep).report();
    println!(
        "partnered pairs {}, defect {:.1e}, rounding {:?}",
        report.pairs, report.defect, report.rounding
    );
    assert_eq!(report.pairs, 0, "no coordinate partnered");
    assert!(report.defect == 0.0, "defect {:e}", report.defect);
    // ρ_t over the roots W weighs, root 0's among them, under the bar.
    let rounding = report.rounding.expect("SC's rounding bounds");
    assert!(rounding.iter().any(|r| r.root == 0), "{rounding:?}");
    for r in &rounding {
        assert!(r.rho <= ROUNDING, "{r:?}");
    }
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("hessian.json")).unwrap()).unwrap();
    assert_eq!(
        record["rounding"],
        serde_json::to_value(&rounding).unwrap(),
        "hessian.json's rounding"
    );

    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    let total = in_reference_frame(&golden, out.total());
    let k = q.len();
    let (mut across, mut across_at) = (0.0_f64, 0);
    for e in (0..k * k).filter(|e| irreps[e / k] != irreps[e % k]) {
        if total[e].abs() > across {
            (across, across_at) = (total[e].abs(), e);
        }
    }
    println!(
        "largest element across irreps {across:.2e} at ({}, {}), max |H| {:.6e}",
        labels[across_at / k],
        labels[across_at % k],
        max_abs(&total)
    );
    assert!(across <= ACROSS_IRREPS, "across irreps {across:e}");

    let laddered = strings(&whole["steps"]["sc"]["coordinates"]);
    let at: Vec<usize> = (laddered.iter())
        .map(|l| labels.iter().position(|m| m == l).unwrap())
        .collect();
    let want = &whole["sc"]["states"][0];
    assert_eq!(want["state"].as_u64(), Some(0), "the golden's state");
    let (hessian, bar) = (rows(&want["hessian"]), rows(&want["bar"]));
    assert_eq!(hessian.len(), at.len(), "the block");
    let (mut worst, mut worst_at, mut a1) = (0.0_f64, (0, 0), 0.0_f64);
    for (a, &i) in at.iter().enumerate() {
        for (b, &j) in at.iter().enumerate() {
            let miss = (total[i * k + j] - hessian[a][b]).abs() / bar[a][b];
            if miss > worst {
                (worst, worst_at) = (miss, (a, b));
            }
            if irreps[i] == "A1" && irreps[j] == "A1" && !labels[i].starts_with("T_") {
                a1 = a1.max(miss);
            }
        }
    }
    let (a, b) = worst_at;
    println!(
        "worst element ({}, {}): {:.10} against {:.10}, {worst:.3} of its bar {:.2e} \
         (allowed {H2NB_BARS}); the A1 vibrations' worst {a1:.3}; asymmetry {:.2e}, sum rule \
         {:.2e}",
        laddered[a],
        laddered[b],
        total[at[a] * k + at[b]],
        hessian[a][b],
        bar[a][b],
        out.asymmetry(),
        out.sum_rule()
    );
    assert!(
        worst <= H2NB_BARS,
        "({}, {}) at {worst} of its bar",
        laddered[a],
        laddered[b]
    );
}

/// SC-QD's degenerate inactive pair refused through the steps
/// (`cpp-final`'s `RefusesADegenerateInactivePair`): QD state 1 of
/// `nh3_c3v_631g_sa2_degenerate` (C3v ammonia, 6-31G / cc-pVDZ-JKFIT,
/// SA(2)-CAS(8,7) at equal weights), whose virtual e pair is exactly
/// degenerate in the state-averaged Fock (the golden's virtual gap
/// 6.5e-14 Eh). The C++ tree refused it in the tangents, naming the
/// coordinate; here `nevpt2_response`'s z^c refuses it first, before any
/// coordinate is formed (`docs/nevpt2_gradient.md`, "The inactive
/// multipliers z^c"): the state's |A_pq| is past 1e-8 on the pair, so
/// SC's z^c is not determined by the state. Refused `Numerical` from
/// `zc.rs`, naming two virtual orbitals, their gap under the 1e-6 Eh floor
/// and |A_pq| past 1e-8.
/// Slow: `the_qd_hessian_of_h4_matches_the_reference_at_state_zero`
/// is its fast representative, the QD chain through `nevpt2_response`
/// that refuses here.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn sc_qd_refuses_a_degenerate_inactive_pair_naming_it() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let golden = reference("nh3_c3v_631g_sa2_degenerate");
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("nh3_c3v_631g_sa2.toml")).unwrap();
    let text = format!("{text}contraction = \"sc\"\n[hessian]\nroot = 1\n");
    let mut config = Config::parse(&text, &dir).unwrap();
    config.output = Some(common::fresh_output("nevpt2_hessian_qd_nh3_c3v_degenerate"));
    let started = std::time::Instant::now();
    let Err(error) = run(config, Backing::Real) else {
        panic!("a degenerate inactive pair was taken");
    };
    println!(
        "nh3 refuses in {:.1} s: {error}",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{error}"
    );
    let m = &error.message;
    assert!(m.starts_with("nevpt2 z^c: orbitals "), "{m}");
    let origin = error.origin.file();
    assert!(origin.ends_with("zc.rs"), "z^c's: {origin}");
    let named: Vec<&str> = (m.split("orbitals ").nth(1).unwrap().split(' ')).collect();
    let (p, q): (usize, usize) = (named[0].parse().unwrap(), named[2].parse().unwrap());
    let active = golden["active"].as_array().unwrap();
    let virtuals = active.last().unwrap().as_u64().unwrap() as usize + 1;
    assert!(p >= virtuals && q >= virtuals, "a virtual pair: {p}, {q}");
    let gap = after(m, "are ").unwrap_or_else(|| panic!("no gap: {m}"));
    assert!(gap < 1e-6, "the gap {gap:e}");
    let a = after(m, "|A_pq| is ").unwrap_or_else(|| panic!("no |A_pq|: {m}"));
    assert!(a > 1e-8, "|A_pq| {a:e}");
}

/// QD state 1 of `h2nb_sto3g_sa2`, `cpp-final`'s
/// `CoupledA1B2RefusesStateOne` and `ScCoupledA1B2FlagsNoPair`'s state 1:
/// refused `Numerical` by SC's conditioning rule after the product, naming
/// root 1's class Si, its perturber's N and a ρ_t past 1e-7 (`cpp-final`:
/// N = 2.9e-11, ρ = 3.84e-6), saying to use PC, with ρ_t reported for
/// each root W weighs, and no pair of coordinates refused.
/// Slow: `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_coupled_qd_state_one_of_h2nb_is_refused_on_root_ones_si() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let name = "h2nb_sto3g_sa2";
    let q = rows(&reference(name)["coordinates"]["vectors"]);
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    let text = format!(
        "{text}contraction = \"sc\"\n[hessian]\nroot = 1\n{}",
        key(&q)
    );
    let mut config = common::loaded(name, common::from_casscf(&text));
    config.output = Some(common::fresh_output("nevpt2_hessian_qd_h2nb_state1"));
    let Err(error) = run(config, Backing::Real) else {
        panic!("state 1 is refused");
    };
    println!("state 1: {error}");
    let m = &error.message;
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{m}"
    );
    assert!(m.contains("SC-NEVPT2 has no attainable Hessian"), "{m}");
    assert!(m.contains("reference root 1's class Si perturber"), "{m}");
    assert!(m.contains("use PC-NEVPT2"), "{m}");
    assert!(!m.contains("coordinate pairs"), "no pair refused: {m}");
    let norm = after(m, "keeps N = ").unwrap_or_else(|| panic!("N not named: {m}"));
    let rho = after(m, "sigma / |N| = ").unwrap_or_else(|| panic!("ρ not named: {m}"));
    println!("root 1's Si: N {norm:.3e}, ρ {rho:.2e}");
    assert!(
        norm.abs() > 1e-14 && rho > ROUNDING,
        "N {norm:e}, ρ {rho:e}"
    );
    assert!(m.contains("root 1 Si perturber"), "root 1 reported: {m}");
}

/// `cpp-final`'s `CoupledA1B2RefusesTheExpectedBlocks`:
/// `h2nb_sto3g_sa2` (C2v, A1/B2 coupled) under PC in its golden's
/// symmetry-adapted coordinates, each state refused `Numerical` naming
/// exactly the golden's PC blocks (`expected_refusals.pc`: (B2 1, B2 1),
/// (B2 1, B2 2) and (B2 2, B2 2), on both states) as the pairs of
/// coordinates the chunk taken again a direction at a time and in pairs
/// refuses, each block the coupling (0, 1)'s through ket 1's Sijr, one a
/// pair (ket 1's Srs and Sir lift past the bar too, and `cpp-final`'s
/// product names the first class), with its t* along the direction
/// and along its partner under 1e-3 bohr, and no coordinate-wise branch
/// switch beside them.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_coupled_pc_qd_states_of_h2nb_refuse_the_expected_blocks() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let name = "h2nb_sto3g_sa2";
    let golden = reference(name);
    let labels: Vec<String> = (golden["coordinates"]["labels"].as_array().unwrap().iter())
        .map(|s| s.as_str().unwrap().to_owned())
        .collect();
    let sorted = |a: &str, b: &str| {
        let (a, b) = (a.to_owned(), b.to_owned());
        if a <= b { (a, b) } else { (b, a) }
    };
    let mut expected: Vec<(String, String)> = (golden["expected_refusals"]["pc"].as_array())
        .unwrap()
        .iter()
        .map(|block| {
            assert_eq!(block["states"], serde_json::json!([0, 1]), "both states");
            let c = block["coordinates"].as_array().unwrap();
            sorted(c[0].as_str().unwrap(), c[1].as_str().unwrap())
        })
        .collect();
    expected.sort();
    assert!(!expected.is_empty(), "a refused block");
    let q = rows(&golden["coordinates"]["vectors"]);
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    for state in 0..2 {
        let text = format!(
            "{text}contraction = \"pc\"\n[hessian]\nroot = {state}\npc_floor = 0\n{}",
            key(&q)
        );
        let mut config = common::loaded(name, common::from_casscf(&text));
        config.output = Some(common::fresh_output(&format!(
            "nevpt2_hessian_pc_qd_h2nb_state{state}"
        )));
        let started = std::time::Instant::now();
        let Err(error) = run(config, Backing::Real) else {
            panic!("state {state}: the lifted blocks were differentiated");
        };
        let m = &error.message;
        println!(
            "state {state} refused in {:.1} s: {error}",
            started.elapsed().as_secs_f64()
        );
        assert_eq!(
            error.kind,
            fb_core::error_handling::ErrorKind::Numerical,
            "{error}"
        );
        assert!(!m.contains("switches branch"), "only the blocks: {m}");
        let lead = "PC-QD-NEVPT2 has no Hessian on the coordinate pairs ";
        let at = m
            .find(lead)
            .unwrap_or_else(|| panic!("no pairs named: {m}"))
            + lead.len();
        let named = &m[at..at + m[at..].find(':').unwrap()];
        let mut refused: Vec<(String, String)> = named
            .split("), (")
            .map(|p| {
                let p = p.trim_matches(|c| c == '(' || c == ')');
                let (i, j) = p.split_once(", ").unwrap();
                let at = |x: &str| labels[x.parse::<usize>().unwrap()].as_str();
                sorted(at(i), at(j))
            })
            .collect();
        refused.sort();
        assert_eq!(refused, expected, "{m}");
        let steps: Vec<(f64, f64)> = m
            .split("with t* ")
            .skip(1)
            .map(|r| {
                let along = after(r, "").unwrap();
                let partner = after(r, "along the direction and ").unwrap();
                (along, partner)
            })
            .collect();
        for (along, partner) in &steps {
            assert!(
                *along < LIFT_STEP && *partner < LIFT_STEP,
                "t* {along}, {partner}: {m}"
            );
        }
        assert_eq!(steps.len(), expected.len(), "a block a pair: {m}");
        let sijr = m.matches("the coupling (0, 1)'s Sijr, ket 1's").count();
        assert_eq!(sijr, expected.len(), "ket 1's Sijr a pair: {m}");
    }
}

/// QD `states` of `h2nb_sto3g_sa2` under PC (`pc_floor = 0`) in the rows
/// `only` of its golden's symmetry-adapted coordinates, every one of
/// `h2nb_sto3g_sa2_hessian`'s PC rows where `only` is empty: the rows the
/// coupling record's refused blocks leave (all but B2 1 and B2 2, along
/// which the reference's sampler refuses PC), a subset of
/// `[hessian] coordinates`, so nothing is taken along a refused
/// block. Each state's run, its reported Cartesian Hessian taken into the
/// rows, Q H Qᵀ, every element within twice the ladder's bar
/// (`H2NB_BARS`), the asymmetry under 1e-9 of max |H|, and
/// `hessian.json`'s `coordinates` the key's rows; `cpp-final`'s
/// `expect_a1b2_off_the_refused`.
#[expect(
    clippy::too_many_lines,
    reason = "one run and its frame, then each state's bar over the same rows"
)]
fn the_coupled_pc_qd_states_of_h2nb_match_their_ladder(
    states: &[usize],
    only: &[&str],
    output: &str,
) {
    let name = "h2nb_sto3g_sa2";
    let (golden, whole) = (reference(name), reference(&format!("{name}_hessian")));
    assert_eq!(golden["coordinates"], whole["coordinates"], "one frame");
    let strings = |v: &serde_json::Value| -> Vec<String> {
        (v.as_array().unwrap().iter())
            .map(|s| s.as_str().unwrap().to_owned())
            .collect()
    };
    let vectors = rows(&whole["coordinates"]["vectors"]);
    let labels = strings(&whole["coordinates"]["labels"]);
    let laddered = strings(&whole["steps"]["pc"]["coordinates"]);
    // The reference's PC rows are every coordinate but the refused blocks'.
    let refused: Vec<String> = (golden["expected_refusals"]["pc"].as_array().unwrap().iter())
        .flat_map(|block| strings(&block["coordinates"]))
        .collect();
    let others: Vec<String> = (labels.iter())
        .filter(|l| !refused.contains(l))
        .cloned()
        .collect();
    assert_eq!(
        laddered, others,
        "the ladder's rows are off the refused blocks"
    );
    let taken: Vec<String> = match only {
        [] => laddered.clone(),
        only => only.iter().map(|&l| l.to_owned()).collect(),
    };
    // Each taken row's place among the ladder's, and its vector.
    let in_ladder: Vec<usize> = (taken.iter())
        .map(|l| laddered.iter().position(|m| m == l).unwrap())
        .collect();
    let q: Vec<Vec<f64>> = (taken.iter())
        .map(|l| vectors[labels.iter().position(|m| m == l).unwrap()].clone())
        .collect();
    let (k, x) = (q.len(), vectors.len());
    assert!(k < x, "a subset of the coordinates");
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    for &state in states {
        let text = format!(
            "{text}contraction = \"pc\"\n[hessian]\nroot = {state}\npc_floor = 0\n{}",
            key(&q)
        );
        let mut config = common::loaded(name, common::from_casscf(&text));
        let output = common::fresh_output(&format!("{output}_state{state}"));
        config.output = Some(output.clone());
        let started = std::time::Instant::now();
        let ran = run(config, Backing::Real)
            .unwrap_or_else(|e| panic!("state {state} over {taken:?}: {e}"));
        let seconds = started.elapsed().as_secs_f64();
        let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
        let total = out.total();
        // Q H Qᵀ over the taken rows, (i, j) at i k + j.
        let h: Vec<f64> = (0..k * k)
            .map(|e| {
                let (qi, qj) = (&q[e / k], &q[e % k]);
                (0..x * x)
                    .map(|at| qi[at / x] * total[at] * qj[at % x])
                    .sum()
            })
            .collect();
        let want = &whole["pc"]["states"][state];
        assert_eq!(
            want["state"].as_u64(),
            Some(state as u64),
            "the golden's state"
        );
        let (hessian, bar) = (rows(&want["hessian"]), rows(&want["bar"]));
        assert_eq!(hessian.len(), laddered.len(), "the ladder's block");
        let (mut worst, mut worst_at) = (0.0_f64, 0);
        for (e, got) in h.iter().enumerate() {
            let (a, b) = (in_ladder[e / k], in_ladder[e % k]);
            let miss = (got - hessian[a][b]).abs() / bar[a][b];
            if miss > worst {
                (worst, worst_at) = (miss, e);
            }
        }
        let (i, j) = (worst_at / k, worst_at % k);
        let top = max_abs(&h);
        println!(
            "state {state} over {taken:?} in {seconds:.1} s: worst element ({}, {}) {:.10} \
             against {:.10}, {worst:.3} of its bar {:.2e} (allowed {H2NB_BARS}); asymmetry \
             {:.2e} of max |H| {top:.6e}",
            taken[i],
            taken[j],
            h[worst_at],
            hessian[in_ladder[i]][in_ladder[j]],
            bar[in_ladder[i]][in_ladder[j]],
            out.asymmetry()
        );
        assert!(
            worst <= H2NB_BARS,
            "state {state}: ({}, {}) at {worst} of its bar",
            taken[i],
            taken[j]
        );
        assert!(
            out.asymmetry() <= ASYMMETRY * top,
            "state {state}: asymmetry {:e}",
            out.asymmetry()
        );
        let record: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output.join("hessian.json")).unwrap()).unwrap();
        assert_eq!(
            rows(&record["coordinates"]),
            q,
            "hessian.json's coordinates"
        );
    }
}

/// QD states 0 and 1 of `h2nb_sto3g_sa2` under PC in the ten coordinates
/// off the golden's refused blocks ([`the_coupled_pc_qd_states_of_h2nb_match_their_ladder`];
/// the golden's PC bars 8.9e-9 and 2.6e-8 hartree/bohr²), `cpp-final`'s
/// `CoupledA1B2MatchesOffTheRefusedCoordinates`.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_coupled_pc_qd_states_of_h2nb_match_off_the_refused_coordinates() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_coupled_pc_qd_states_of_h2nb_match_their_ladder(
        &[0, 1],
        &[],
        "nevpt2_hessian_pc_qd_h2nb_off",
    );
}

/// QD state 0 of `h2nb_sto3g_sa2` under PC along its three totally
/// symmetric vibrations alone, A1 1, A1 2 and A1 3
/// ([`the_coupled_pc_qd_states_of_h2nb_match_their_ladder`]),
/// `cpp-final`'s PC `CoupledA1B2StateZeroMatchesAlongTheA1Vibrations`.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_coupled_pc_qd_state_zero_of_h2nb_matches_along_the_a1_vibrations() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_coupled_pc_qd_states_of_h2nb_match_their_ladder(
        &[0],
        &["A1 1", "A1 2", "A1 3"],
        "nevpt2_hessian_pc_qd_h2nb_a1",
    );
}

/// A PC-QD state's run of `[hessian] root = state` from `text` (a QD
/// `[nevpt2]` config with no contraction) under PC at `[hessian] pc_floor
/// = floor`, into `output`: the run's `Output`s and `hessian.json`, its
/// `pc_floor` that floor, and its `rotation_shift` under its bar.
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn pc_qd_degenerate_run(
    text: &str,
    (state, floor): (usize, f64),
    output: &str,
) -> (Run, serde_json::Value) {
    let dir = common::data("nevpt2_hessian");
    let text = format!(
        "{text}contraction = \"pc\"\n[hessian]\nroot = {state}\npc_floor = {floor:e}\nterms = true\n"
    );
    let mut config = Config::parse(&text, &dir).unwrap();
    let output = common::fresh_output(output);
    config.output = Some(output.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the PC-QD state's run");
    println!(
        "QD state {state}'s chain ran in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    for line in ran.report() {
        println!("{line}");
    }
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("hessian.json")).unwrap()).unwrap();
    let shift = record["rotation_shift"].as_f64().unwrap();
    println!(
        "pc_floor {}, degenerate_pairs {}, degenerate_clusters {}, rotation_shift {shift:.2e}, \
         ket_kept {}",
        record["pc_floor"],
        record["degenerate_pairs"],
        record["degenerate_clusters"],
        record["ket_kept"]
    );
    assert_eq!(record["pc_floor"].as_f64(), Some(floor), "pc_floor");
    assert!(shift <= ROTATION_SHIFT, "rotation_shift {shift:e}");
    (ran, record)
}

/// A PC-QD state's degenerate-pair case (`cpp-final`'s
/// `expect_degenerate_matches_ladder`): the carried
/// `pc_nevpt2_degenerate` ladder `name`'s state from `text` at its
/// `pc_floor`, Cartesian, the recorded pairs `pairs`; every element within
/// twice its bar (the page's degenerate-pair cases), the asymmetry under
/// 1e-9 of max |H| and the sum over atoms under 1e-7, each also under the
/// largest bar; and the pairs' part more than ten bars somewhere (the
/// page's row: the part is what the case tests).
fn the_pc_qd_degenerate_pairs_match(name: &str, text: &str, pairs: &[[usize; 2]], output: &str) {
    let want = reference(name);
    let state = usize::try_from(want["state"].as_u64().unwrap()).unwrap();
    let floor = want["pc_floor"].as_f64().unwrap();
    let (ran, record) = pc_qd_degenerate_run(text, (state, floor), output);
    let got: Vec<[usize; 2]> = serde_json::from_value(record["degenerate_pairs"].clone()).unwrap();
    assert_eq!(got, pairs, "the recorded pairs");
    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    let (hessian, bar) = (square(&want["pc"]["hessian"]), square(&want["pc"]["bar"]));
    let largest = bar.iter().fold(0.0_f64, |l, b| l.max(*b));
    let total = out.total();
    let n = hessian.len().isqrt();
    let (mut worst, mut at) = (0.0_f64, 0);
    for (i, ((got, want), bar)) in total.iter().zip(&hessian).zip(&bar).enumerate() {
        let ratio = (got - want).abs() / bar;
        if ratio > worst {
            (worst, at) = (ratio, i);
        }
    }
    let mut part = 0.0_f64;
    for (name, p) in out.terms() {
        println!("{name}: max |part| {:.6e}", max_abs(p));
        if name == "degenerate" {
            part = (p.iter().zip(&bar)).fold(0.0, |m, (v, b)| m.max(v.abs() / b));
        }
    }
    let (asymmetry, sum_rule) = (out.asymmetry(), out.sum_rule());
    let top = max_abs(total);
    println!(
        "{name} state {state}: worst element ({}, {}): {:.10} against {:.10}, {worst:.3} of its \
         bar {:.2e} (allowed 2); the pairs' part {part:.1} bars; asymmetry {asymmetry:.2e} \
         ({:.2e} of max |H| {top:.3e}), sum rule {sum_rule:.2e}",
        at / n,
        at % n,
        total[at],
        hessian[at],
        bar[at],
        asymmetry / top
    );
    assert!(worst <= 2.0, "element {at} at {worst} of its bar");
    assert!(part > 10.0, "the pairs' part {part} bars");
    assert!(
        asymmetry <= ASYMMETRY * top && asymmetry <= largest,
        "asymmetry {asymmetry:e}"
    );
    assert!(
        sum_rule <= SUM_RULE && sum_rule <= largest,
        "sum rule {sum_rule:e}"
    );
}

/// `cpp-final`'s `ExactlyDegeneratePairsMatchTheLadder`: PC-QD
/// state 1 of `qd_nh3_c3v_631g_sa2` (C3v ammonia, 6-31G /
/// cc-pVDZ-JKFIT, SA(2)-CAS(8,7), both roots A1), its two virtual e pairs
/// (9, 8) and (11, 10) exactly degenerate at f^SA, taken through the QD
/// product at W ([`the_pc_qd_degenerate_pairs_match`]; the golden's bar
/// 4.1e-7 hartree/bohr²).
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_qd_hessian_of_c3v_ammonia_takes_its_degenerate_pairs() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("nh3_c3v_631g_sa2.toml")).unwrap();
    the_pc_qd_degenerate_pairs_match(
        "qd_nh3_c3v_631g_sa2",
        &text,
        &[[9, 8], [11, 10]],
        "nevpt2_hessian_pc_qd_nh3_c3v",
    );
}

/// `cpp-final`'s `NearDegeneratePairsMatchTheLadder`: PC-QD
/// state 1 of `qd_nh3_near_631g_sa2` (the C3v ammonia with H1 2e-6 bohr
/// off along x, 6-31G / cc-pVDZ-JKFIT, SA(2)-CAS(8,7)), its virtual e
/// pairs split at f^SA, near-degenerate, no symmetry left, taken through
/// the QD product at W ([`the_pc_qd_degenerate_pairs_match`]; the golden's
/// bar 4.1e-7 hartree/bohr²).
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_qd_hessian_of_near_c3v_ammonia_takes_its_near_degenerate_pairs() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("nh3_near_631g_sa2.toml")).unwrap();
    the_pc_qd_degenerate_pairs_match(
        "qd_nh3_near_631g_sa2",
        &text,
        &[[9, 8], [11, 10]],
        "nevpt2_hessian_pc_qd_nh3_near",
    );
}

/// `cpp-final`'s `DegenerateClusterIsTaken`: PC-QD state 1 of
/// `ne3_h2_d3h_sto3g_sa2` (three neon atoms 8 bohr from a central H₂,
/// D3h, STO-3G / cc-pVDZ-JKFIT, SA(2)-CAS(2,2) over the H₂'s σ_g and σ_u,
/// both roots Σ, the QD gap open), each neon shell's copies degenerate at
/// f^SA. The taken sets as recorded: the 1s copies (0, 1, 2) and the 2s
/// copies (3, 4, 5) each a cluster taken whole, three pairs; the nine 2p
/// copies (6 to 14) a run past six orbitals, so its pairs under the 1e-6
/// Eh floor, three triples, beside the fallback's disjoint pair (12, 9),
/// the clusters (6, 7, 8) and (9 to 14); the asymmetry under 1e-9 of max
/// |H| and the sum over atoms under 1e-7. No elements: the neons are so
/// far off that the pairs' part is about 1e-2 of a ladder's bar, and no
/// ladder settles at their elements.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_pc_qd_hessian_takes_a_degenerate_cluster_whole() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("ne3_h2_d3h_sto3g_sa2.toml")).unwrap();
    let (ran, record) = pc_qd_degenerate_run(&text, (1, 1e-10), "nevpt2_hessian_pc_qd_ne3_h2");
    let pairs: Vec<[usize; 2]> =
        serde_json::from_value(record["degenerate_pairs"].clone()).unwrap();
    let clusters: Vec<Vec<usize>> =
        serde_json::from_value(record["degenerate_clusters"].clone()).unwrap();
    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    let (asymmetry, sum_rule) = (out.asymmetry(), out.sum_rule());
    let top = max_abs(out.total());
    let part =
        (out.terms().find(|(name, _)| *name == "degenerate")).map_or(0.0, |(_, p)| max_abs(p));
    println!(
        "{} pairs, clusters {clusters:?}; the pairs' part {part:.3e}; asymmetry {asymmetry:.2e} \
         ({:.2e} of max |H| {top:.3e}), sum rule {sum_rule:.2e}",
        pairs.len(),
        asymmetry / top
    );
    let triple = |a: usize| [[a + 1, a], [a + 2, a], [a + 2, a + 1]];
    let want: Vec<[usize; 2]> = [triple(0), triple(3), triple(6), triple(9)]
        .concat()
        .into_iter()
        .chain([[12, 9]])
        .chain(triple(12))
        .collect();
    assert_eq!(pairs, want, "the recorded pairs");
    let want: Vec<Vec<usize>> = vec![
        vec![0, 1, 2],
        vec![3, 4, 5],
        vec![6, 7, 8],
        (9..15).collect(),
    ];
    assert_eq!(clusters, want, "the recorded clusters");
    assert!(asymmetry <= ASYMMETRY * top, "asymmetry {asymmetry:e}");
    assert!(sum_rule <= SUM_RULE, "sum rule {sum_rule:e}");
}
