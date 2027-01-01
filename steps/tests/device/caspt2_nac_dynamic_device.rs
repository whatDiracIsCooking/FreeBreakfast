//! `[nac]` beside `[caspt2] multistate = "xms"` at dynamic weights on a
//! card (tier 4, `docs/caspt2_gradient.md`, "The coupling"), from the
//! config on skewed H₂CO (cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3), three roots at
//! β = 3) at the real shift of 0.2. Every case is a slow one.
//!
//! **The bars** are [`super::caspt2_nac_device`]'s: h_PQ and d^XMS, which
//! read the weights themselves and take q and u, against the committed
//! differences of H_eff and U with the weights moving; the fold, whose one
//! transposed solve carries every u, against the pieces' sum, d^CAS's and
//! d^PT2's own u in it; and the swapped pair.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::Backing;
use fb_steps::{
    Caspt2, Caspt2NacRecord, Caspt2ResponseStep, Casscf, CasscfStep, Config, Gradient, Nac, Run,
    run,
};
use serde_json::Value;

use super::caspt2_gradient_device::{RESPONSE_FILES, document, hold, reference};
use super::caspt2_nac_device::{are_the_differences, doubles, norm, of};
use crate::common;

const XMS: &str = "multistate = \"xms\"\n";
const SOLVED: f64 = 1e-8;
/// d_PQ + d_QP and h_PQ − h_QP, of their norm.
const ANTISYMMETRIC: f64 = 1e-10;
/// A mix's sum: W′'s columns sum to zero.
const SUM: f64 = 1e-12;

/// The CASSCF at β = 3 over the run directory's SCF, `tables` after it.
fn config(tables: &str) -> Config {
    let casscf = "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nconv_tol = 1e-12\n\
                  conv_tol_grad = 1e-10\n";
    let mut config = common::loaded("h2co_skew_ccpvdz_sa3", &format!("{casscf}{tables}"));
    let casscf = config.options_mut::<CasscfStep>();
    (casscf.dynamic_weights_beta, casscf.load) = (Some(3.0), false);
    config
}

/// The files of [`config`]'s SCF and CASSCF, run once a process.
fn converged() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let (mut config, dir) = (config(""), common::fresh_output("caspt2_nac_dw_casscf"));
        config.output = Some(dir.clone());
        config.options_mut::<fb_steps::ScfStep>().write = Some(true);
        config.options_mut::<CasscfStep>().write = Some(true);
        run(config, Backing::Real).expect("the CASSCF's run");
        dir
    })
}

/// The coupling of `states` of the `[caspt2]` lines `form` over
/// [`converged`], `keys` after them, and its `nac.json`.
pub(super) fn coupling(form: &str, states: [usize; 2], keys: &str) -> (Run, Value) {
    let started = std::time::Instant::now();
    let mut config = config(&format!(
        "[caspt2]\n{form}shift = 0.2\n[nac]\nstates = {states:?}\n{keys}"
    ));
    let output = common::fresh_output("caspt2_nac_dw");
    (config.input, config.output) = (Some(converged().to_owned()), Some(output.clone()));
    config.options_mut::<CasscfStep>().load = true;
    let ran = run(config, Backing::Real).expect("the coupling's run");
    println!(
        "{form:?} {states:?} {keys:?}: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let json = std::fs::read_to_string(output.join("nac.json")).expect("the record");
    (ran, serde_json::from_str(&json).expect("the record parses"))
}

/// The run's total, its pieces end to end and R.
pub(super) fn read(ran: &Run) -> [Vec<f64>; 3] {
    of(ran, |nac, record: &Caspt2NacRecord| {
        let pieces = record.pieces().map(|pieces| pieces.concat());
        let vectors = record.eigenvectors().to_vec();
        [nac.total().to_vec(), pieces.unwrap_or_default(), vectors]
    })
}

/// s_P s_Q of the states `[p, q]` between two runs' R, `a` and `b`.
pub(super) fn signs(a: &[f64], b: &[f64], [p, q]: [usize; 2]) -> f64 {
    let dot = |k: usize| (0..3).map(|i| a[i * 3 + k] * b[i * 3 + k]).sum::<f64>();
    (dot(p) * dot(q)).signum()
}

/// The pair `states`' total of the run `folded` is the run `apart`'s.
pub(super) fn the_fold_is_the_sum(apart: &Run, folded: &Run, states: [usize; 2]) {
    let ([sum, _, r], [fold, none, other]) = (read(apart), read(folded));
    assert!(none.is_empty(), "one pass");
    let sign = signs(&r, &other, states);
    let fold: Vec<f64> = fold.iter().map(|x| sign * x).collect();
    let miss = max_abs_diff(&fold, &sum);
    println!("{states:?}: the fold is {miss:.1e} off the pieces' sum");
    assert!(miss <= SOLVED, "|d| = {miss:e}");
}

/// The run `back` of the pair `[q, p]` against `there`'s `[p, q]`: h_QP is
/// h_PQ, and the total and every other piece it has change sign.
pub(super) fn is_minus_the_swapped(there: &Run, back: &Run, states: [usize; 2]) {
    let [there, back] = [there, back].map(read);
    let sign = signs(&there[2], &back[2], states);
    let holds = |what: &str, a: &[f64], b: &[f64], sign: f64| {
        let off: Vec<f64> = a.iter().zip(b).map(|(a, b)| a + sign * b).collect();
        let miss = norm(&off) / norm(a);
        println!("{what}: {miss:.1e} of its norm {:.3e} off", norm(a));
        assert!(miss <= ANTISYMMETRIC, "{what}: {miss:e}");
    };
    holds("the total", &there[0], &back[0], sign);
    let pieces = there[1].chunks(12).zip(back[1].chunks(12));
    for (name, (a, b)) in ["h_PQ", "d^CAS", "d^XMS", "d^PT2"].into_iter().zip(pieces) {
        let turned = if name == "h_PQ" { -sign } else { sign };
        holds(name, a, b, turned);
    }
}

/// Each pair's h_PQ and d^XMS are the differences, its four mixes each sum
/// to zero and none is nothing, and the fold is the pieces' sum, its mixes
/// past the first zeros.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is in no run directory.
fn each_pair_at_dynamic_weights_is_the_differences_and_its_fold_the_sum() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = document("caspt2_nac_dw/h2co_skew_ccpvdz_sa3_dw_xms");
    for states in [[0, 1], [0, 2], [1, 2]] {
        let (apart, record) = coupling(XMS, states, "pieces = true\n");
        are_the_differences(&apart, &reference, states);
        assert_eq!(record["dynamic_weights_beta"], 3.0);
        let miss = max_abs_diff(
            &doubles(&record["weights"]),
            &doubles(&reference["weights"]),
        );
        println!("the weights: |d| {miss:.1e}");
        assert!(miss <= 1e-8, "|dw| = {miss:e}");
        let mixes = doubles(&record["mix"]);
        assert_eq!(mixes.len(), 12, "four functionals over three roots");
        for (k, mix) in mixes.chunks(3).enumerate() {
            let sum: f64 = mix.iter().sum();
            println!("mix {k}: {mix:.3?}, its sum {sum:.1e}");
            assert!(sum.abs() <= SUM && norm(mix) > SUM, "mix {k}: {mix:?}");
        }

        let (folded, record) = coupling(XMS, states, "");
        let mixes = doubles(&record["mix"]);
        assert!(norm(&mixes[..3]) > SUM, "{mixes:?}");
        assert!(mixes[3..].iter().all(|x| *x == 0.0), "{mixes:?}");
        the_fold_is_the_sum(&apart, &folded, states);
    }
}

/// Pair (0, 2), the states U and R mix most, swapped: h_QP is h_PQ and
/// every other piece and both totals change sign.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is in no run directory.
fn a_swapped_pair_at_dynamic_weights_is_minus_it() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for keys in ["", "pieces = true\n"] {
        let [there, back] = [[0, 2], [2, 0]].map(|states| coupling(XMS, states, keys).0);
        is_minus_the_swapped(&there, &back, [0, 2]);
    }
}

/// One plan's gradient of state 2 and coupling, folded and apart, over the
/// roots' one set of Z-vectors: the gradient the reference's, the coupling
/// its own run's.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is in no run directory.
fn beside_a_gradient_at_dynamic_weights_the_coupling_is_its_own_runs() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = reference("caspt2_gradient_dw/h2co_skew_ccpvdz_sa3_dw", "xms");
    for keys in ["", "pieces = true\n"] {
        let (alone, own) = coupling(XMS, [0, 2], keys);
        let (both, beside) = coupling(XMS, [0, 2], &format!("{keys}[gradient]\nroot = 2\n"));
        let gradient = both.plan.output(Gradient::<Casscf>(PhantomData));
        hold(gradient.total(), &reference, 2);
        let (a, b) = (read(&alone), read(&both));
        let sign = signs(&a[2], &b[2], [0, 2]);
        for k in 0..2 {
            let turned: Vec<f64> = b[k].iter().map(|x| sign * x).collect();
            let miss = max_abs_diff(&a[k], &turned);
            println!("{keys:?}: the coupling beside the gradient: |d| {miss:.1e}");
            assert!(miss <= SOLVED, "|d| = {miss:e}");
        }
        let turned: Vec<f64> = doubles(&beside["mix"]).iter().map(|x| sign * x).collect();
        let miss = max_abs_diff(&doubles(&own["mix"]), &turned);
        assert!(miss <= SOLVED, "the mixes: |d| = {miss:e}");
    }
}

/// The coupling's two sets of files at β = 3, each through
/// [`common::round_trip`], the weights and the mixes among them, and a load
/// of `nac.json` at another β refused, naming the file.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn a_coupling_at_dynamic_weights_round_trips_through_its_files() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = "[molecule]\nxyz = \"../../examples/h2co_skew.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 3\nnelecas = 4\nnroots = 3\ndynamic_weights_beta = 3.0\n\
                [caspt2]\nmultistate = \"xms\"\nshift = 0.2\n\
                [nac]\nstates = [0, 2]\npieces = true\n";
    let arrays = [
        "caspt2_nac_z_orbital.npy",
        "caspt2_nac_z_ci.npy",
        "caspt2_nac_motion.npy",
    ];
    let files: Vec<&str> = RESPONSE_FILES.into_iter().chain(arrays).collect();
    let (ran, loaded) = common::round_trip::<Caspt2ResponseStep>(
        &format!("{text}[caspt2_response]\n"),
        Backing::Real,
        "caspt2_nac_dw_response",
        &files,
    );
    let miss = max_abs_diff(&read(&ran)[1], &read(&loaded)[1]);
    println!("the pieces past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");
    let (ran, loaded) = common::round_trip::<Nac<Caspt2>>(
        text,
        Backing::Real,
        "caspt2_nac_dw_nac",
        &["nac.json", "nac.npy"],
    );
    assert_eq!(read(&ran), read(&loaded));

    let other = text.replace("beta = 3.0", "beta = 2.0");
    let mut config = Config::parse(&other, &common::geometry("")).expect("the config");
    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join("caspt2_nac_dw_nac_ran");
    (config.input, config.output) = (Some(input), None);
    config.options_mut::<Nac<Caspt2>>().load = true;
    let Err(error) = run(config, Backing::Real) else {
        panic!("a load at another β is refused");
    };
    println!("{error}");
    for name in ["[nac] load", "nac.json", "dynamic_weights_beta"] {
        assert!(error.message.contains(name), "{name}: {error}");
    }
}

/// `examples/xms_caspt2_dw_nac.toml`: `nac.json` holds β, the weights and
/// the four mixes, each of them [`Caspt2ResponseStep`]'s, and the pair's
/// numerator the committed differences' up to its sign.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xms_caspt2_dw_nac_example() {
    if fast_tests() {
        return;
    }
    let dir = common::examples::ran("example_xms_caspt2_dw_nac", "xms_caspt2_dw_nac.toml");
    let json = |file: &str| -> Value {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        println!("{file}: {text}");
        serde_json::from_str(&text).unwrap()
    };
    let (response, record) = (json("caspt2_response.json"), json("nac.json"));
    for file in response["arrays"].as_array().unwrap() {
        assert!(dir.join(file.as_str().unwrap()).is_file(), "{file}");
    }
    assert_eq!(record["states"], response["coupling"]["states"]);
    assert_eq!(record["dynamic_weights_beta"], 3.0);
    assert_eq!(
        response["response_residuals"].as_array().map(Vec::len),
        Some(3)
    );
    let u = &response["coupling"]["u"];
    for (k, of) in [
        (0, &response["mix"][0]),
        (1, &u[0]),
        (2, &response["mix"][1]),
        (3, &u[1]),
    ] {
        assert_eq!(&record["mix"][k], of, "mix {k}");
    }
    let reference = document("caspt2_nac_dw/h2co_skew_ccpvdz_sa3_dw_xms");
    let want = reference["heff_coupling"]
        .as_array()
        .unwrap()
        .iter()
        .find(|pair| pair["bra"] == record["states"][0] && pair["ket"] == record["states"][1])
        .expect("the pair's");
    let (got, want) = (doubles(&record["numerator"]), doubles(&want["value"]));
    let sign = got
        .iter()
        .zip(&want)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .signum();
    let turned: Vec<f64> = got.iter().map(|x| sign * x).collect();
    let miss = max_abs_diff(&turned, &want);
    println!("h_PQ: |d| {miss:.1e} of the differences");
    assert!(miss <= 1e-6, "|d| = {miss:e}");
}
