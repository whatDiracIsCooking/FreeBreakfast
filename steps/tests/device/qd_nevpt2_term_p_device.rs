//! A QD state's term (ii), term_P, against a displaced-geometry difference
//! of H_eff (tier 4, `docs/nevpt2_hessian.md`, "The QD Hessian", "The
//! bars"), on **`h2co_skew_ccpvdz_sa3`** (`fb-mcscf`'s carried case;
//! `tests/data/nevpt2_gradient/`'s config), SC, QD state 0.
//!
//! **What is differenced.** Along a unit direction v over the 12
//! Cartesians ([`direction`]: state 0's two couplings of the carried
//! golden, each made unit, summed and normalized), f(t) =
//! λ_P(H_eff(R + t v)) − R_Pᵀ H_eff(R + t v) R_P, R_P the centre's
//! eigenvector held fixed: E_P minus 𝓔[W] at fixed W = R_P R_Pᵀ. Their
//! second derivatives share term (i), R_Pᵀ H'' R_P, so f''(0) =
//! vᵀ term_P v, term (ii) alone (`nevpt2.tex` Eq. `qd-hess`). Each H_eff
//! is the QD-NEVPT2 energy step's, the whole chain at the displaced
//! geometry with `[casscf] start = "input"` from the centre's run, so the
//! orbitals and the CI follow the reference's.
//!
//! **The gauge is fixed on the host, from the values**: H_eff is
//! over the CASSCF's roots, whose signs are the solver's. A displaced
//! H_eff is turned to D H_eff D, D = diag(±1), D_0 = +1, each further
//! root's sign read off the centre's largest off-diagonal element joining
//! it to a root already signed (a maximum spanning tree on |H_eff(0)_PQ|),
//! which the generator asserts moved by under half its size. λ_P needs no
//! gauge. So the reference rests on no backend's eigensolver or CI phase.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_hessian.md`, "The
//! bars": term_P at 1e-6 Eh/bohr²):
//! - **The step**, h = 2⁻⁸ bohr, five points, f(0) = 0 by construction
//!   (taken so, not computed) and f'(0) = 0. One H_eff evaluation takes about 0.3 s on the RTX 3080 in
//!   release, so the generator also takes ±4h and the five-point value at
//!   2h, and asserts the two within half the bar: their gap is the
//!   truncation's (h⁴ f⁽⁶⁾/90, sixteen times larger at 2h) plus the
//!   noise's. The noise: f is first order in each element of H_eff only
//!   through R_P(t) − R_P, about t |dR_P| with |dR_P| about 0.1/bohr
//!   along v, and in H_eff's own rounding at −114 Eh, about 6e-14 at
//!   the centre, which the stencil's 64/12h² takes to about 2e-8; each
//!   displaced run converges from the carried start to the CASSCF's
//!   1e-10 gradient. Taken on the 3080: 3.5e-7 apart, and the value at h
//!   2.0e-7 from the carried couplings' closed form (`direction`'s,
//!   whose components carry Richardson bars up to 7.6e-8), so the
//!   reference holds to about 2e-7, a fifth of the bar.
//! - **term_P along v within [`BAR`]**, 1e-6 Eh/bohr²: about
//!   7e-5 of vᵀ term_P v, 1.43e-2 Eh/bohr².
//! - **The guard**: H_eff's eigenvalues at the centre within [`GUARD`]
//!   of the reference's, the response step's own spectrum against the
//!   energy step's: each converged to about 1e-10, so 1e-8 catches a
//!   changed chain and not a stopping point.
//!
//! The check, `term_p_is_the_second_difference_of_the_eigenvalue_less_e_at_fixed_w`,
//! is slow (`docs/testing.md`, "Slow cases"): one eigenvector-response
//! chain, whose couplings `qd_nevpt2_eigenvector_device.rs` holds in the
//! gate. The generator, `writes_the_difference_references`, is seven
//! energy chains, the centre and ±h, ±2h, ±4h, about 2 s in release.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStart, CasscfStep, Config, Nevpt2EigenvectorResponseStep, Nevpt2Step, run};

use common::{ANGSTROM_PER_BOHR, fd};
use fb_core::primitives::max_abs;
use fb_core::testing::fast_tests;

const TEST: &str = "qd_nevpt2_term_p_device";
/// The step the reference was taken at; no random Γ and no seeded
/// direction (0s): the direction is [`direction`]'s, from committed data.
pub(super) const TAKEN: fd::Taken = fd::Taken {
    h: 0.003_906_25,
    seed: 0,
    directions: [0, 0],
};
/// term_P along the direction against the difference, hartree/bohr².
pub(super) const BAR: f64 = 1e-6;
/// H_eff's eigenvalues at the centre against the reference's, hartree.
pub(super) const GUARD: f64 = 1e-8;
/// The case.
const CASE: &str = "h2co_skew_ccpvdz_sa3";
/// The QD state, `[hessian] root`.
pub(super) const STATE: usize = 0;

/// The case's config at SC with `extra` appended, the geometry `xyz`'s
/// where one is given, `input` the run whose CASSCF starts this one's.
// FULL CHAIN: the generator's and the dynamically weighted case's: each
// displaced geometry's CASSCF is the difference's own, started from the
// centre's, and at β = 3 the CASSCF is another shape than the run
// directory's.
pub(super) fn config(
    extra: &str,
    xyz: Option<&Path>,
    input: Option<&Path>,
    output: &Path,
) -> Config {
    let dir = common::data("nevpt2_gradient");
    let text = std::fs::read_to_string(dir.join(format!("{CASE}.toml"))).unwrap();
    let mut config = Config::parse(&format!("{text}contraction = \"sc\"\n{extra}"), &dir).unwrap();
    if let Some(xyz) = xyz {
        config.molecule.xyz = xyz.to_path_buf();
    }
    config.options_mut::<CasscfStep>().write = Some(true);
    if input.is_some() {
        config.options_mut::<CasscfStep>().start = CasscfStart::Input;
    }
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.to_path_buf());
    config
}

/// The case's geometry moved by `by` bohr along `v`, written as an XYZ
/// under `dir`.
pub(super) fn displaced(by: f64, v: &[f64], dir: &Path, label: &str) -> PathBuf {
    let path = common::data("nevpt2_gradient").join(format!("{CASE}.xyz"));
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let mut out = format!("{}\n{label}\n", lines.next().unwrap());
    lines.next();
    for (a, line) in lines.filter(|l| !l.trim().is_empty()).enumerate() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let at: Vec<f64> = (0..3)
            .map(|x| words[1 + x].parse::<f64>().unwrap() + by * v[3 * a + x] * ANGSTROM_PER_BOHR)
            .collect();
        out += &format!("{} {} {} {}\n", words[0], at[0], at[1], at[2]);
    }
    std::fs::create_dir_all(dir).unwrap();
    let file = dir.join(format!("{label}.xyz"));
    std::fs::write(&file, out).unwrap();
    file
}

/// The direction v, over the 12 Cartesians: ĥ_P1 + ĥ_P2 normalized, ĥ
/// each coupling of state [`STATE`] to another as a unit vector, from the
/// carried Richardson values (`fb-mcscf`'s
/// `qd_nevpt2_nac/coupling/h2co_skew_ccpvdz_sa3.json`, `full.sc_h`), so
/// term_P along it is of its largest size (about 1.4e-2 Eh/bohr² of the
/// largest element's 1.05e-2) where a random one sees under 1e-4, and it
/// rests on no run of this tree. Beside it, term_P along v from the same
/// couplings' closed form, 2 Σ_Q (h_PQ · v)² / (E_P − E_Q) at the file's
/// SC energies, the generator's independent estimate.
pub(super) fn direction() -> (Vec<f64>, f64) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/qd_nevpt2_nac/coupling")
        .join(format!("{CASE}.json"));
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let energies: Vec<f64> = (doc["reference"]["sc_energies"].as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap())
        .collect();
    let mut v = vec![0.0; 12];
    let mut couplings = Vec::new();
    for (pair, h) in
        (doc["pairs"].as_array().unwrap().iter()).zip(doc["full"]["sc_h"].as_array().unwrap())
    {
        if !pair.as_array().unwrap().contains(&STATE.into()) {
            continue;
        }
        let h: Vec<f64> = (h["richardson"].as_array().unwrap().iter())
            .flat_map(|atom| atom.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect();
        let norm = h.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter_mut().zip(&h).for_each(|(v, h)| *v += h / norm);
        let other = (pair.as_array().unwrap().iter())
            .map(|q| q.as_u64().unwrap() as usize)
            .find(|&q| q != STATE)
            .unwrap();
        couplings.push((other, h));
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    let closed = (couplings.iter())
        .map(|(q, h)| {
            let along: f64 = h.iter().zip(&v).map(|(h, v)| h * v).sum();
            2.0 * along * along / (energies[STATE] - energies[*q])
        })
        .sum();
    (v, closed)
}

/// H_eff (`n × n` row-major) and its eigenvalues and eigenvectors (column
/// k at `k n`) of the QD-NEVPT2 energy at `config`.
pub(super) fn effective_hamiltonian(label: &str, config: Config) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the QD-NEVPT2 energy's run");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    let out = ran.plan.output(Nevpt2Step);
    (
        out.effective_hamiltonian().unwrap().to_vec(),
        out.qd_energies().unwrap().to_vec(),
        out.qd_vectors().unwrap().to_vec(),
    )
}

/// D, the roots' signs at a displaced `h` against the centre's `centre`
/// (both `n × n`): D_0 = +1, then repeatedly the root joined to a signed
/// one by the centre's largest |off-diagonal|, signed so that element
/// keeps its sign. Each tree edge, `(P, Q)`, is returned beside D.
pub(super) fn signs(h: &[f64], centre: &[f64], n: usize) -> (Vec<f64>, Vec<(usize, usize)>) {
    let mut d = vec![0.0; n];
    d[0] = 1.0;
    let mut edges = Vec::new();
    for _ in 1..n {
        let (p, q) = (0..n)
            .filter(|&p| d[p] != 0.0)
            .flat_map(|p| (0..n).filter(|&q| d[q] == 0.0).map(move |q| (p, q)))
            .max_by(|a, b| {
                centre[a.0 * n + a.1]
                    .abs()
                    .total_cmp(&centre[b.0 * n + b.1].abs())
            })
            .unwrap();
        d[q] = d[p] * (h[p * n + q] * centre[p * n + q]).signum();
        edges.push((p, q));
    }
    (d, edges)
}

/// term_P of QD state [`STATE`] along the reference's direction against
/// the committed five-point difference of E_P − 𝓔[W] at fixed W, after
/// the guard on H_eff's eigenvalues. Slow (`docs/testing.md`, "Slow
/// cases"): `qd_nevpt2_eigenvector_device.rs`'s
/// `h2co_skew_sa3_couplings_are_the_differences_and_the_files_round_trip`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn term_p_is_the_second_difference_of_the_eigenvalue_less_e_at_fixed_w() {
    if fast_tests() {
        return;
    }
    let reference = fd::read(TEST, &TAKEN, "sc");
    let base = common::fresh_output(TEST);
    let tables = format!(
        "{}contraction = \"sc\"\n[hessian]\nroot = {STATE}\n",
        common::from_casscf(
            &std::fs::read_to_string(common::data(&format!("nevpt2_gradient/{CASE}.toml")))
                .unwrap()
        )
    );
    let mut config = common::loaded(CASE, &tables);
    config.output = Some(base);
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the eigenvector response's run");
    println!("{CASE}: ran in {:.1} s", started.elapsed().as_secs_f64());
    let out = ran.plan.output(Nevpt2EigenvectorResponseStep);
    let moved_by = fd::guard(TEST, &reference, out.spectrum().0, GUARD);
    compare(CASE, out.term(), &reference, moved_by);
}

/// vᵀ `term` v along [`direction`]'s v against `reference`'s difference
/// within [`BAR`], printed with the guard's `moved_by`, of `case`.
pub(super) fn compare(case: &str, term: &[f64], reference: &fd::Case, moved_by: f64) {
    let k = term.len().isqrt();
    let (v, _) = direction();
    assert_eq!(v.len(), k, "the direction is over the case's Cartesians");
    let got: f64 = (0..k)
        .flat_map(|i| (0..k).map(move |j| (i, j)))
        .map(|(i, j)| v[i] * term[i + k * j] * v[j])
        .sum();
    let want = reference.difference[0][0];
    let miss = (got - want).abs();
    let report = format!(
        "{case} QD state {STATE}: vᵀ term_P v = {got:.10} against the difference {want:.10}, \
         |d| {miss:.1e} (bar {BAR:e}); the guard moved {moved_by:.1e} of {GUARD:e}; \
         max |term_P| {:.3e}",
        max_abs(term)
    );
    println!("{report}");
    assert!(miss <= BAR, "{report}");
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): the QD-NEVPT2 energy at the centre and at
/// ±h, ±2h and ±4h along the direction, each displaced run's CASSCF
/// started from the centre's, f(t) = λ_P − R_Pᵀ D H_eff D R_P at each, and
/// the five-point second difference of f at h, held within half the bar of
/// the one at 2h, with H_eff's eigenvalues at the centre as the guard's
/// value, written to
/// `tests/data/qd_nevpt2_term_p_device_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    differences((TEST, &TAKEN), config);
}

/// [`writes_the_difference_references`]' body for the reference of
/// `test` at `taken`'s step, each run's config `config`'s (as [`config`] takes its
/// arguments): f at the centre and ±h, ±2h, ±4h, their five-point second
/// differences at h and 2h held within half the bar, and the file.
pub(super) fn differences(
    (test, taken): (&str, &fd::Taken),
    config: impl Fn(&str, Option<&Path>, Option<&Path>, &Path) -> Config,
) {
    let h = taken.h;
    let base = common::fresh_output(&format!("{test}_generator"));
    let centre = base.join("centre");
    let (h0, eigenvalues, vectors) =
        effective_hamiltonian("centre", config("", None, None, &centre));
    let n = eigenvalues.len();
    let r: Vec<f64> = vectors[STATE * n..(STATE + 1) * n].to_vec();
    println!("centre: H_eff {h0:?}, eigenvalues {eigenvalues:?}, R_{STATE} {r:?}");
    let (v, closed) = direction();
    let at_centre: f64 = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| r[i] * h0[i * n + j] * r[j])
        .sum();
    // f(0) is 0 by construction, R_P being H_eff(0)'s eigenvector: the
    // computed value is rounding at the eigenvalue's size, which the
    // stencil's largest weight, 30, would carry, so 0 is taken.
    let mut f = BTreeMap::from([(0, 0.0)]);
    println!("centre: f {:e}, taken as 0", eigenvalues[STATE] - at_centre);
    for step in [-4_i32, -2, -1, 1, 2, 4] {
        let t = f64::from(step) * h;
        let label = format!("t{step:+}");
        let xyz = displaced(t, &v, &base, &label);
        let (ht, lambda, _) = effective_hamiltonian(
            &label,
            config("", Some(&xyz), Some(&centre), &base.join(&label)),
        );
        let (d, edges) = signs(&ht, &h0, n);
        for &(p, q) in &edges {
            let moved = (d[p] * d[q] * ht[p * n + q] - h0[p * n + q]).abs();
            assert!(
                moved < 0.5 * h0[p * n + q].abs(),
                "{label}: H_eff_{p}{q} moved by {moved:e}, past half its size at the centre, \
                 so its sign does not fix D"
            );
        }
        let at_w: f64 = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| r[i] * d[i] * ht[i * n + j] * d[j] * r[j])
            .sum();
        let value = lambda[STATE] - at_w;
        println!(
            "{label}: D {d:?}, λ_{STATE} {:.12}, f {value:e}",
            lambda[STATE]
        );
        f.insert(step, value);
    }
    // Not `fb_core::stencil::SECOND_5`: the reference was taken in this order of summation.
    let five = |s: i32| {
        let (hs, g) = (f64::from(s) * h, |k: i32| f[&(k * s)]);
        (-g(2) + 16.0 * g(1) - 30.0 * g(0) + 16.0 * g(-1) - g(-2)) / (12.0 * hs * hs)
    };
    let (at_h, at_2h) = (five(1), five(2));
    let apart = (at_2h - at_h).abs();
    println!(
        "five-point at h {at_h:.12} Eh/bohr², at 2h {at_2h:.12}, {apart:.1e} apart (bar \
         {BAR:e}); the carried fixed-weight couplings' closed form {closed:.12}, {:.1e} from it",
        (at_h - closed).abs()
    );
    assert!(
        apart <= 0.5 * BAR,
        "the stencils at h and 2h are {apart:e} apart, past half the bar"
    );
    let cases = BTreeMap::from([(
        "sc".to_owned(),
        fd::Case {
            value: eigenvalues,
            difference: vec![vec![at_h]],
        },
    )]);
    fd::write(test, taken, &cases);
}
