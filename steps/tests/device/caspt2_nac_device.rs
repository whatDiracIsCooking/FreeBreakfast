//! `[nac]` beside `[caspt2] multistate = "xms"` on a card (tier 4,
//! `docs/caspt2_gradient.md`, "The coupling", "Steps"), from the config on
//! skewed H₂CO (cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3), three roots at equal
//! weights) at the real shift of 0.2, and on the skew water cation's three
//! lowest doublets (cc-pVDZ, CAS(5,4), "Open shells"). The solves' own numbers are
//! `fb-mrpt`'s (`mrpt/gpu/tests/device/caspt2_nac_fold_device.rs`, the two
//! close roots' among them); these hold what the steps hand one another and
//! the files.
//!
//! **The bars** (`docs/caspt2_gradient.md`, "The bars"):
//! - **h_PQ and d^XMS within max(1e-6, twice the reference's error
//!   estimate)** of the committed differences of H_eff and U, up to the
//!   states' signs;
//! - **d^CAS within 1e-8 of its norm** of Σ T_MN ⟨M|∇N⟩ over the CASSCF's
//!   own couplings, **the fold's total within 1e-8** of the pieces' sum by
//!   the options, and **beside `[gradient]` each property within 1e-8** of
//!   its own run's: solves to 1e-10 of their right-hand sides;
//! - **d_QP = −d_PQ within 1e-10 of its norm**: one algorithm.

use std::marker::PhantomData;
use std::path::Path;

use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::Backing;
use fb_steps::{
    Caspt2, Caspt2NacRecord, Caspt2ResponseStep, Casscf, CasscfStep, Config, Gradient, Nac,
    NacOutput, Run, ScfStep, run,
};
use serde_json::Value;

use super::caspt2_doublet_gradient_device as doublet;
use super::caspt2_gradient_device::{RESPONSE_FILES, document, hold, reference};
use crate::common;

const CASE: &str = "h2co_skew_ccpvdz_sa3";
const XMS: &str = "[caspt2]\nmultistate = \"xms\"\nshift = 0.2\n";
/// A component against the committed differences.
const COMPONENT: f64 = 1e-6;
/// The fold against the pieces, and the step against the other steps.
const SOLVED: f64 = 1e-8;
/// d_PQ + d_QP, of d_PQ's norm.
const ANTISYMMETRIC: f64 = 1e-10;

/// The run over the run directory [`CASE`], `tables` after its CASSCF,
/// beside the gradients `roots` of them where there are any.
pub(super) fn over(tables: &str, roots: &[usize]) -> Run {
    let started = std::time::Instant::now();
    let casscf = "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nconv_tol = 1e-12\n\
                  conv_tol_grad = 1e-10\n";
    let gradient = match roots {
        [] => String::new(),
        roots => format!("[gradient]\nroots = {roots:?}\n"),
    };
    let config = common::loaded(CASE, &format!("{casscf}{tables}{gradient}"));
    let ran = run(config, Backing::Real).unwrap_or_else(|e| panic!("{tables}{e}"));
    println!("{tables}{gradient}{:.2} s", started.elapsed().as_secs_f64());
    ran
}

/// The coupling of `states`, `keys` after them in `[nac]`.
fn coupling(states: [usize; 2], keys: &str) -> Run {
    over(&format!("{XMS}[nac]\nstates = {states:?}\n{keys}"), &[])
}

/// `read` of the run's coupling and its record.
pub(super) fn of<T>(run: &Run, read: impl Fn(&NacOutput, &Caspt2NacRecord) -> T) -> T {
    let nac = run.plan.output(Nac::<Caspt2>(PhantomData));
    read(&nac, nac.caspt2().expect("CASPT2's record"))
}

pub(super) fn norm(d: &[f64]) -> f64 {
    d.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The doubles of a JSON array, flattened.
pub(super) fn doubles(value: &Value) -> Vec<f64> {
    match value {
        Value::Array(items) => items.iter().flat_map(doubles).collect(),
        number => Vec::from([number.as_f64().expect("a number")]),
    }
}

/// `got` against `want` at `bars`, the module's.
fn hold_piece(what: &str, got: &[f64], want: &[f64], bars: &[f64]) {
    assert_eq!((got.len(), bars.len()), (want.len(), want.len()), "{what}");
    println!("{what}: max |d| {:.1e}", max_abs_diff(got, want));
    for (at, ((got, want), bar)) in got.iter().zip(want).zip(bars).enumerate() {
        let miss = (got - want).abs();
        assert!(
            miss <= COMPONENT.max(2.0 * bar),
            "{what}: component {at} is {got}, {miss:e} off {want}"
        );
    }
}

/// The pair `states`' pieces apart on [`CASE`], [`are_the_differences`].
fn pieces_hold(states: [usize; 2]) {
    let ran = coupling(states, "pieces = true\n");
    are_the_differences(&ran, &document(&format!("caspt2_nac/{CASE}")), states);
}

/// `ran`'s pieces of the pair `[p, q]`: h_PQ and d^XMS against
/// `reference`'s differences at the sign of the two states' eigenvectors
/// against its own, each solve at or under its tolerance, and H_eff's
/// eigenvalues its energies.
pub(super) fn are_the_differences(ran: &Run, reference: &Value, [p, q]: [usize; 2]) {
    let (theirs, n) = (doubles(&reference["vectors"]), 3);
    let r = |i: usize, k: usize| theirs[i * n + k];
    of(ran, |_, record| {
        let ours = record.eigenvectors();
        // A rotated state's own sign enters each term twice.
        let phase: f64 = (0..n)
            .map(|i| ours[i * n + p] * ours[i * n + q] * r(i, p) * r(i, q))
            .sum();
        let pieces = record.pieces().expect("the pieces");
        let pair = |list: &str, i: usize, j: usize| {
            (reference[list].as_array().unwrap().iter())
                .find(|e| e["bra"] == i && e["ket"] == j)
                .expect("the pair's")
                .clone()
        };
        let scaled = |d: &Value, by: f64| doubles(d).iter().map(|x| by * x).collect::<Vec<_>>();
        let h = pair("heff_coupling", p, q);
        let (want, bars) = (
            scaled(&h["value"], phase.signum()),
            doubles(&h["error_estimate"]),
        );
        hold_piece(&format!("h_{p}{q}"), pieces[0], &want, &bars);

        let len = pieces[2].len();
        let zeros = || std::iter::repeat_n(0.0, len).collect::<Vec<f64>>();
        let (mut want, mut bars) = (zeros(), zeros());
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            // T̃ and Uᵀ∇U are both antisymmetric: twice the pair I < J.
            let twice = phase.signum() * (r(i, p) * r(j, q) - r(i, q) * r(j, p));
            let u = pair("rotation_coupling", i, j);
            let (value, error) = (
                scaled(&u["value"], twice),
                scaled(&u["error_estimate"], twice.abs()),
            );
            want.iter_mut().zip(value).for_each(|(w, x)| *w += x);
            bars.iter_mut().zip(error).for_each(|(b, x)| *b += x);
        }
        hold_piece(&format!("d^XMS_{p}{q}"), pieces[2], &want, &bars);
        println!("residuals {:?}", record.residuals());
        assert!(record.residuals().iter().all(|r| *r > 0.0 && *r <= 1e-10));
        let energies = doubles(&reference["energies"]);
        let miss = max_abs_diff(record.eigenvalues(), &energies);
        println!("H_eff's eigenvalues: |d| {miss:.1e}");
        assert!(miss <= 1e-8, "|dE| = {miss:e}");
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ground_pairs_pieces_are_the_differences() {
    pieces_hold([0, 1]);
}

/// The other two pairs; root 1 keeps a thin metric mode, which pair (1, 2)
/// reads.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_third_states_pieces_are_the_differences() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    pieces_hold([0, 2]);
    pieces_hold([1, 2]);
}

/// Pair (0, 2), the states U and R mix most: d^CAS is the CASSCF's own
/// couplings at T = U T̃ Uᵀ; each row of the options folded is the pieces'
/// sum; and the swapped pair's is minus it, at the eigenvectors' signs.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_folds_are_the_pieces_sum_and_the_cas_piece_the_casscfs() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (n, [p, q]) = (3, [0, 2]);
    // The states over the roots, U R, root i in state k at i + k n.
    let over_roots = |record: &Caspt2NacRecord| -> Vec<f64> {
        let (u, r) = (record.rotation(), record.eigenvectors());
        (0..n * n)
            .map(|at| (0..n).map(|k| u[at % n * n + k] * r[k * n + at / n]).sum())
            .collect()
    };
    let apart = coupling([p, q], "pieces = true\n");
    let (pieces, csf, v, ediff) = of(&apart, |nac, record| {
        let pieces = record.pieces().expect("the pieces").map(<[f64]>::to_vec);
        let e = record.eigenvalues();
        (pieces, nac.csf().to_vec(), over_roots(record), e[q] - e[p])
    });

    let mut cas = [0.0; 12];
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let ran = over(&format!("[nac]\nstates = [{i}, {j}]\n"), &[]);
        let nac = ran.plan.output(Nac::<Casscf>(PhantomData));
        let twice = v[i + p * n] * v[j + q * n] - v[i + q * n] * v[j + p * n];
        cas.iter_mut()
            .zip(nac.total())
            .for_each(|(d, x)| *d += twice * x);
    }
    let miss = max_abs_diff(&pieces[1], &cas);
    println!("d^CAS against the CASSCF's: |d| {miss:.1e}");
    assert!(miss <= SOLVED * norm(&cas), "d^CAS: |d| = {miss:e}");

    let signs = |record: &Caspt2NacRecord| -> f64 {
        let other = over_roots(record);
        let dot = |k: usize| (0..n).map(|i| v[i + k * n] * other[i + k * n]).sum::<f64>();
        (dot(p) * dot(q)).signum()
    };
    let folded = |states: [usize; 2], mult_ediff: bool, use_etfs: bool| -> Vec<f64> {
        let keys = format!("mult_ediff = {mult_ediff}\nuse_etfs = {use_etfs}\n");
        of(&coupling(states, &keys), |nac, record| {
            assert!(record.pieces().is_none(), "one pass");
            assert_eq!(record.root_gap(), None, "no term divides by a root gap");
            nac.total().iter().map(|x| signs(record) * x).collect()
        })
    };
    for (mult_ediff, use_etfs) in [(false, false), (false, true), (true, false), (true, true)] {
        let got = folded([p, q], mult_ediff, use_etfs);
        let (over, scale) = match mult_ediff {
            true => (1.0, ediff),
            false => (1.0 / ediff, 1.0),
        };
        let without = if use_etfs { scale } else { 0.0 };
        let want: Vec<f64> = (0..got.len())
            .map(|at| {
                let apart = pieces[1][at] + pieces[2][at] + pieces[3][at];
                over * pieces[0][at] + scale * apart - without * csf[at]
            })
            .collect();
        let miss = max_abs_diff(&got, &want);
        println!("mult_ediff {mult_ediff}, use_etfs {use_etfs}: |d| {miss:.1e}");
        assert!(miss <= SOLVED, "|d| = {miss:e}");
        if (mult_ediff, use_etfs) == (false, false) {
            let back = folded([q, p], false, false);
            let off: Vec<f64> = got.iter().zip(&back).map(|(a, b)| a + b).collect();
            let miss = norm(&off) / norm(&got);
            println!("d_QP is {miss:.1e} of d_PQ's norm off −d_PQ");
            assert!(miss <= ANTISYMMETRIC, "{miss:e}");
        }
    }
}

/// One plan's two gradients and coupling, folded and apart, are each
/// property's own run's, the gradients the reference's.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn beside_the_gradients_the_coupling_is_its_own_runs() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = reference("caspt2_gradient/h2co_skew_ccpvdz_sa3", "xms_shift");
    for keys in ["", "pieces = true\n"] {
        let tables = format!("{XMS}[nac]\nstates = [0, 2]\n{keys}");
        let alone = over(&tables, &[]);
        let both = over(&tables, &[2, 0]);
        let gradient = both.plan.output(Gradient::<Casscf>(PhantomData));
        let total = gradient.total();
        for (k, state) in [2, 0].into_iter().enumerate() {
            hold(&total[12 * k..12 * (k + 1)], &reference, state);
        }
        let [(own, a), (beside, b)] = [&alone, &both].map(|run| {
            of(run, |nac, record| {
                let apart = record.pieces().map(|pieces| pieces.concat());
                (nac.total().to_vec(), apart.unwrap_or_default())
            })
        });
        let miss = max_abs_diff(&own, &beside).max(max_abs_diff(&a, &b));
        println!("{keys}the coupling beside the gradients: |d| {miss:.1e}");
        assert!(miss <= SOLVED, "|d| = {miss:e}");
    }
}

/// The coupling's two sets of files beside a gradient's, each through
/// [`common::round_trip`], and a load of another pair or at another
/// `pieces` refused, naming the file.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn a_coupling_round_trips_through_its_files() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = format!(
        "[molecule]\nxyz = \"../../examples/h2co_skew.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
         [casscf]\nncas = 3\nnelecas = 4\nnroots = 3\n{XMS}"
    );
    let nac = "[nac]\nstates = [0, 2]\n";
    let files = RESPONSE_FILES.into_iter().chain([
        "caspt2_nac_z_orbital.npy",
        "caspt2_nac_z_ci.npy",
        "caspt2_nac_motion.npy",
    ]);
    let files: Vec<&str> = files.collect();
    let apart = format!("{text}[gradient]\nroot = 1\n{nac}pieces = true\n[caspt2_response]\n");
    // The fold alone, the one functional of its run.
    let fold = format!("{text}{nac}[caspt2_response]\n");
    for (text, name) in [
        (&apart, "caspt2_nac_response"),
        (&fold, "caspt2_nac_fold_response"),
    ] {
        let (ran, loaded) =
            common::round_trip::<Caspt2ResponseStep>(text, Backing::Real, name, &files);
        let [a, b] = [&ran, &loaded].map(|run| of(run, |nac, _| nac.total().to_vec()));
        let miss = max_abs_diff(&a, &b);
        println!("{name}: the coupling past the loaded response: |d| {miss:.1e}");
        assert!(miss <= 1e-10, "|d| = {miss:e}");
    }
    let own = format!("{text}{nac}pieces = true\n");
    let (ran, loaded) = common::round_trip::<Nac<Caspt2>>(
        &own,
        Backing::Real,
        "caspt2_nac",
        &["nac.json", "nac.npy"],
    );
    let all = |run: &Run| {
        of(run, |nac, record| {
            let pieces = record.pieces().expect("the pieces").concat();
            [nac.total(), nac.csf(), record.eigenvalues(), &pieces].concat()
        })
    };
    assert_eq!(all(&ran), all(&loaded));

    let refused = |text: &str, from: &str, load: fn(&mut Config), names: [&str; 2]| {
        let mut config = Config::parse(text, &common::geometry("")).expect("the config");
        let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join(from);
        (config.input, config.output) = (Some(input), None);
        load(&mut config);
        let Err(error) = run(config, Backing::Real) else {
            panic!("a load of another coupling is refused: {text}");
        };
        println!("{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    };
    let response: fn(&mut Config) = |config| {
        config.options_mut::<ScfStep>().load = true;
        config.options_mut::<CasscfStep>().load = true;
        config.options_mut::<Caspt2ResponseStep>().load = true;
    };
    let names = ["[caspt2_response] load", "caspt2_response.json"];
    let swapped = |text: &str| text.replace("[0, 2]", "[2, 0]");
    refused(
        &swapped(&fold),
        "caspt2_nac_fold_response_ran",
        response,
        names,
    );
    let coupling: fn(&mut Config) = |config| config.options_mut::<Nac<Caspt2>>().load = true;
    for other in [swapped(&own), own.replace("shift = 0.2", "shift = 0.3")] {
        refused(
            &other,
            "caspt2_nac_ran",
            coupling,
            ["[nac] load", "nac.json"],
        );
    }
}

/// `examples/xms_caspt2_nac.toml`: `caspt2_response.json` names its arrays
/// and holds the pair; `nac.json`'s eigenvalues are the response's, its
/// gap theirs, each residual under `response_tolerance`'s 1e-10; and
/// `nac.npy` is its pieces' sum within 1e-12 of the largest term, a
/// reassociation.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xms_caspt2_nac_example() {
    if fast_tests() {
        return;
    }
    let dir = common::examples::ran("example_xms_caspt2_nac", "xms_caspt2_nac.toml");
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
    assert_eq!(record["eigenvalues"], response["eigenvalues"]);
    assert_eq!(record["eigenvectors"], response["coupling"]["eigenvectors"]);
    assert_eq!(record["rotation"], response["coupling"]["rotation"]);
    assert_eq!(record["multistate"], "xms");
    let (e, number) = (doubles(&record["eigenvalues"]), |key: &str| {
        record[key].as_f64().expect(key)
    });
    assert!((number("ediff") - (e[1] - e[0])).abs() <= 1e-15 * e[0].abs());
    assert!(number("heff_gap") > 0.0 && number("root_gap") > 0.0);
    assert!(doubles(&record["residuals"]).iter().all(|r| *r <= 1e-10));
    let d = fb_io::npy::read_npy(&dir.join("nac.npy")).unwrap();
    let [h, cas, xms, pt2] = ["numerator", "cas", "xms", "pt2"].map(|key| doubles(&record[key]));
    assert_eq!(d.shape, [h.len() / 3, 3], "atoms and axes");
    let largest = [&h, &cas, &xms, &pt2]
        .map(|piece| norm(piece))
        .into_iter()
        .fold(0.0, f64::max)
        / number("ediff").min(1.0);
    for at in 0..h.len() {
        let sum = h[at] / number("ediff") + cas[at] + xms[at] + pt2[at];
        // `.npy` reads in Fortran order.
        let miss = (sum - d.data[at / 3 + h.len() / 3 * (at % 3)]).abs();
        assert!(miss <= 1e-12 * largest, "component {at}: {miss:e}");
    }
}

/// The skew water cation's three lowest doublets, N_α = 3 and N_β = 2
/// active, from the ROHF: the pair (1, 2), the one that its plane lets
/// couple. The CASSCF's roots are the reference's within 1e-8 hartree,
/// held first; the pieces are the differences; the swapped pair's total is
/// minus it, and the fold the pieces' total, over the one CASSCF, loaded.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the cation in cc-pVDZ is in no run directory, and its subject
// is the open shell from the ROHF to the coupling.
fn two_doublets_coupling_is_the_differences_and_antisymmetric() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let started = std::time::Instant::now();
    let file = "caspt2_nac_dw/h2o_skew_cation_ccpvdz_sa3_xms";
    let (reference, dir) = (
        document(file),
        common::fresh_output("caspt2_nac_doublet_casscf"),
    );
    let of_pair = |states: [usize; 2], pieces: bool| {
        let nac = format!("states = {states:?}\npieces = {pieces}\n");
        let caspt2 = ("caspt2", "multistate = \"xms\"\nshift = 0.2\n");
        doublet::config(file, 3, &[caspt2, ("nac", &nac)])
    };
    let mut first = of_pair([1, 2], true);
    first.output = Some(dir.clone());
    first.options_mut::<ScfStep>().write = Some(true);
    first.options_mut::<CasscfStep>().write = Some(true);
    let ran = run(first, Backing::Real).expect("the coupling's run");
    let roots = doubles(&reference["casscf_energies"]);
    let miss = max_abs_diff(ran.plan.output(CasscfStep).energies(), &roots);
    println!("the CASSCF's roots: |d| {miss:.1e} of the reference's");
    assert!(miss <= 1e-8, "another CASSCF solution: |d| = {miss:e}");
    are_the_differences(&ran, &reference, [1, 2]);

    let loaded = |states: [usize; 2], pieces: bool| {
        let mut config = of_pair(states, pieces);
        config.input = Some(dir.clone());
        config.options_mut::<ScfStep>().load = true;
        config.options_mut::<CasscfStep>().load = true;
        run(config, Backing::Real).expect("the coupling over the loaded CASSCF")
    };
    // H_eff is solved again each run: its eigenvectors' signs carry over.
    let total = |run: &Run| {
        of(run, |nac, record| {
            (nac.total().to_vec(), record.eigenvectors().to_vec())
        })
    };
    let (d, r) = total(&ran);
    for (states, pieces) in [([2, 1], true), ([1, 2], false)] {
        let (other, theirs) = total(&loaded(states, pieces));
        let dot = |k: usize| {
            (0..3)
                .map(|i| r[i * 3 + k] * theirs[i * 3 + k])
                .sum::<f64>()
        };
        let sign = (dot(1) * dot(2)).signum() * if states == [1, 2] { -1.0 } else { 1.0 };
        let off: Vec<f64> = d.iter().zip(&other).map(|(a, b)| a + sign * b).collect();
        let (miss, largest) = (norm(&off) / norm(&d), max_abs_diff(&off, &[0.0; 9]));
        println!("{states:?}, pieces {pieces}: {miss:.1e} of d_12's norm off, |d| {largest:.1e}");
        match pieces {
            true => assert!(miss <= ANTISYMMETRIC, "{miss:e}"),
            false => assert!(largest <= SOLVED, "{largest:e}"),
        }
    }
    println!("the doublets: {:.2} s", started.elapsed().as_secs_f64());
}
