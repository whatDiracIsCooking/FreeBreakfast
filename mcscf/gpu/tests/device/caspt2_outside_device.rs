//! `fb_mcscf::caspt2` against OpenMolcas's CASPT2 (tier 4, nightly;
//! `docs/caspt2.md`, "The bars"): every case of
//! `tests/data/caspt2_outside/energies.json`, OpenMolcas v26.10 over
//! conventional integrals, run here over the DF-CASSCF references of
//! `caspt2_outside/` (`tools/emit/caspt2_outside_reference.py`: the same
//! geometries, cc-pVDZ and active spaces, fitted over cc-pVDZ-JKFIT,
//! ethylene over cc-pVTZ-JKFIT). The
//! state-specific water, N₂ and NH₂ doublet, and ethylene's SA-3 under XMS,
//! XDW at ζ = 50 and RMS, each unshifted, at the real and the imaginary
//! shift of 0.2, with the frozen core OpenMolcas's case names, and at IPEA
//! 0.25. Its H0 keywords are matched as `tests/data/README.md`'s
//! "caspt2_outside" lists them; an IPEA case runs in OpenMolcas's
//! quasi-canonical active basis, the reference's `_ipea` frame, f_tu
//! diagonal (the state's Fock, or ethylene's average, whose rotated
//! states' f_tu the generator records diagonal there too), at OpenMolcas's
//! cut (`docs/caspt2.md`, "IPEA"). And the RAS rows' IPEA case,
//! `ras_energies.json`'s `nh3_str2_ras121_ipea025`, over the RAS goldens'
//! `nh3_str2_631g_ras121` in OpenMolcas's frame, its active orbitals
//! quasi-canonical within each RAS subspace (`nh3_str2_ras121_ipea`), at
//! the same bar; its IPEA-0 cases are `fb-steps`'
//! `caspt2_outside_ras_device.rs`, through the step.
//!
//! **The bar, by analysis, one run: 2e-4 hartree** for each state-specific
//! E2 (the Hylleraas value, OpenMolcas's "E2 (Variational)") and each
//! multistate eigenvalue's correlation part, λ_k less the k-th CASSCF
//! energy, each program's own. What differs by design is the fit: E2 is a
//! correlation energy over the same orbital space, fitted where
//! OpenMolcas's is exact, and the fit's error in a correlation energy at
//! these molecules is DF-MP2's against conventional MP2 at the same SCF,
//! which the generator measures and records (`mp2_fit_error`, at most
//! 4.0e-5 hartree, N₂'s) and this file holds under 1e-4, past which the
//! reference moves to a larger aux set, not the bar: ethylene's excited
//! roots missed by 2.0e-4 over cc-pVDZ-JKFIT (its DF-MP2 error 9.7e-5) and
//! are fitted over cc-pVTZ-JKFIT (2.9e-5). The reference's
//! own fitting error moves E2 at second order. Each solve stops at a
//! residual of 1e-10, OpenMolcas's `Convergence`, far under the bar.
//!
//! Nightly ("Slow cases"): the four references' 42 cases, and the RAS
//! case beside them, take longer than the gate's 3 s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use std::path::Path;

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part};
use fb_mcscf::caspt2::state::Reference;
use fb_mcscf::caspt2::{CLASSES, Options, Shift, Space, multistate, state};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::sc::Class;

use crate::caspt2_fixture::{Case, Raw, ledger, state};
use crate::nevpt2_reference::{json, npy};
use fb_core::primitives::{lower_index, triangle_len};

/// Each E2 and correlation part against OpenMolcas's, hartree.
const BAR: f64 = 2e-4;
/// The fit's measured error in a correlation energy the bar rests on.
const FIT_ERROR: f64 = 1e-4;
/// The residual each solve stops at, OpenMolcas's `Convergence`.
const RESIDUAL: f64 = 1e-10;

/// OpenMolcas's numbers, `energies.json` or `ras_energies.json`.
fn outside(file: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data/caspt2_outside")
        .join(file);
    serde_json::from_str(&std::fs::read_to_string(&path).expect(file)).expect(file)
}

/// A reference's arrays in one frame: h, B over every orbital `[p][q][Q]`,
/// the roots side by side in the full layout, and their CASSCF energies.
struct Frame {
    space: Space,
    h: Vec<f64>,
    b: Vec<f64>,
    ci: Vec<f64>,
    energies: Vec<f64>,
    electrons: (usize, usize),
}

/// The strings of `n` electrons over `a` orbitals.
fn strings(a: usize, n: usize) -> usize {
    StringSet::new(a, n).unwrap().count()
}

/// B of the frame `dir` over `m` orbitals and `q` fitting functions,
/// `[p][q][Q]`, from its `b_packed`: (Q, p (p + 1) / 2 + q) in Fortran
/// order, p ≥ q.
fn unpacked(dir: &str, m: usize, q: usize) -> Vec<f64> {
    let packed = npy(dir, "b_packed");
    assert_eq!(packed.len(), q * triangle_len(m), "{dir}: B over the pairs");
    let mut b = vec![0.0; m * m * q];
    for p in 0..m {
        for r in 0..=p {
            let from = &packed[q * lower_index(p, r)..][..q];
            b[(p * m + r) * q..][..q].copy_from_slice(from);
            b[(r * m + p) * q..][..q].copy_from_slice(from);
        }
    }
    b
}

impl Frame {
    /// The manifest's reference `name` in its frame `dir` (`name` or
    /// `name_ipea`), its lowest `frozen` core orbitals frozen.
    fn read(record: &serde_json::Value, dir: &str, frozen: usize) -> Frame {
        let size = |key: &str| record[key].as_u64().expect(key) as usize;
        let space = Space {
            counts: Counts {
                aux: size("naux"),
                core: size("ncore") - frozen,
                act: size("nact"),
                virt: size("nvirt"),
            },
            frozen,
        };
        let electrons: Vec<usize> = (record["nelecas"].as_array().expect("nelecas").iter())
            .map(|x| x.as_u64().expect("a count") as usize)
            .collect();
        let energies: Vec<f64> = (record["casscf_energies"].as_array().expect("energies"))
            .iter()
            .map(|x| x.as_f64().expect("an energy"))
            .collect();
        let (m, q, a, roots) = (
            space.n_mo(),
            space.counts.aux,
            space.counts.act,
            energies.len(),
        );
        let dir = format!("caspt2_outside/{dir}");
        // (roots, n_α, n_β) in Fortran order: root r's vector at r dim.
        let (na, nb) = (strings(a, electrons[0]), strings(a, electrons[1]));
        let raw = npy(&dir, "ci");
        assert_eq!(raw.len(), roots * na * nb, "{dir}: one vector a root");
        let ci = (0..roots * na * nb)
            .map(|k| {
                let (r, ia, ib) = (k / (na * nb), (k % (na * nb)) / nb, k % nb);
                raw[r + roots * (ia + na * ib)]
            })
            .collect();
        Frame {
            space,
            h: npy(&dir, "h1"),
            b: unpacked(&dir, m, q),
            ci,
            energies,
            electrons: (electrons[0], electrons[1]),
        }
    }
}

/// What a case reports: each root's (or rotated state's) E2, and with a
/// multistate form H_eff's eigenvalues.
struct Got {
    e2: Vec<f64>,
    /// Each root's or rotated state's class shares of E_shift, in
    /// [`CLASSES`]' order.
    classes: Vec<[f64; 8]>,
    eigenvalues: Option<Vec<f64>>,
}

/// The state-specific body over `frame`, or with `form` (`Some(ζ)`, ζ
/// `None` for XMS) the multistate one at equal weights, at `shift` and
/// `ipea`.
fn run(
    gpu: &GpuResources,
    frame: &Frame,
    form: Option<Option<f64>>,
    (shift, ipea): (Shift, f64),
) -> Got {
    let (space, a) = (frame.space, frame.space.counts.act);
    let roots = frame.energies.len();
    let (alpha, beta) = (
        StringSet::new(a, frame.electrons.0).unwrap(),
        StringSet::new(a, frame.electrons.1).unwrap(),
    );
    let dim = alpha.count() * beta.count();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let strings = [&alpha, &beta].map(|set| device.span(DeviceStringSet::staging_len(set)));
    let lens = [frame.h.len(), frame.b.len(), frame.ci.len()];
    let inputs = lens.map(|len| device.span::<f64>(len));
    let staging = [&alpha, &beta].map(|set| pinned.span::<u64>(DeviceStringSet::staging_len(set)));
    let ups = lens.map(|len| pinned.span::<f64>(len));
    let lwork = |k| gpu.syevd_lwork(k);
    let at = (dim, roots, dim);
    let body = match form {
        None => Ok(state::Spans::new(&mut device, &mut pinned, space, at, lwork).unwrap()),
        Some(_) => Err(multistate::Spans::new(&mut device, &mut pinned, space, at, lwork).unwrap()),
    };
    let ledger = ledger();
    let budget = ledger.budget("caspt2");
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    ledger.finish(&["caspt2"], &[vec![]]).unwrap();
    let lease = ledger.lease("caspt2");
    let stream = gpu.stream();
    let sets: Vec<DeviceStringSet<'_>> = (strings.into_iter().zip(staging))
        .zip([&alpha, &beta])
        .map(|((span, staging), set)| {
            let mut copy = DeviceStringSet::new(lease.device(0, span), set);
            copy.upload(stream, set, lease.pinned(0, staging))
                .unwrap()
                .sync()
                .unwrap();
            copy
        })
        .collect();
    let [mut h, mut b, mut ci] = inputs.map(|span| lease.device(0, span));
    for ((to, from), up) in [(&mut h, &frame.h), (&mut b, &frame.b), (&mut ci, &frame.ci)]
        .into_iter()
        .zip(ups)
    {
        let mut host = lease.pinned(0, up);
        host[..from.len()].copy_from_slice(from);
        stream.upload(to, host).unwrap().sync().unwrap();
    }
    let reference = Reference {
        h: part(&h, 0, lens[0]),
        b: part(&b, 0, lens[1]),
        vectors: part(&ci, 0, lens[2]),
        parity: Parity::None,
        energies: &frame.energies,
    };
    let options = Options {
        tolerance: RESIDUAL,
        ..Options::default()
    };
    let sets = (&sets[0], &sets[1]);
    let got = match (body, form) {
        (Ok(spans), _) => {
            let mut results = vec![state::Results::default(); roots];
            (spans.carve(&lease))
                .roots(gpu, &reference, sets, (shift, ipea), &options, &mut results)
                .unwrap();
            Got {
                e2: results.iter().map(|r| r.e2).collect(),
                classes: results.iter().map(|r| r.classes).collect(),
                eigenvalues: None,
            }
        }
        (Err(spans), Some(zeta)) => {
            let weights = vec![1.0 / roots as f64; roots];
            let got = (spans.carve(&lease))
                .states(
                    gpu,
                    &reference,
                    (&weights, zeta),
                    sets,
                    (shift, ipea),
                    &options,
                )
                .unwrap();
            Got {
                e2: got.states.iter().map(|s| s.e2).collect(),
                classes: got.states.iter().map(|s| s.classes).collect(),
                eigenvalues: Some(got.heff.energies),
            }
        }
        (Err(_), None) => unreachable!("a multistate body for a multistate form"),
    };
    stream.sync().unwrap();
    got
}

/// OpenMolcas's name of `class` (`tests/data/README.md`, "caspt2_outside").
fn molcas(class: Class) -> &'static str {
    match class {
        Class::Si => "VJTU",
        Class::Sij => "VJTI",
        Class::Sr => "ATVX",
        Class::Sir => "AIVX",
        Class::Sijr => "VJAI",
        Class::Srs => "BVAT",
        Class::Srsi => "BJAT",
        Class::Sijrs => "BJAI",
    }
}

/// The numbers of a manifest array.
fn numbers(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// Every OpenMolcas case of `reference` against this tree's.
fn matches_openmolcas(reference: &str) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = json("caspt2_outside/caspt2_outside.json");
    let record = &manifest["references"][reference];
    let fit = record["mp2_fit_error"]["error"]
        .as_f64()
        .expect("the fit's error");
    println!("{reference}: DF-MP2 off conventional MP2 by {fit:+.2e}");
    assert!(
        fit.abs() <= FIT_ERROR,
        "{reference}: the fit's error {fit:e} passes {FIT_ERROR:e}: move to a larger aux set"
    );
    let outside = outside("energies.json");
    let ours_casscf = numbers(&record["casscf_energies"]);
    let theirs_casscf = numbers(&outside["references"][reference]["casscf_energies"]);
    let cases = outside["cases"].as_object().expect("the cases");
    let (mut worst, mut over): (f64, Vec<String>) = (0.0, Vec::new());
    for (name, case) in cases.iter().filter(|(_, c)| c["reference"] == reference) {
        let value = |key: &str| case[key].as_f64().expect(key);
        let (ipea, real, imaginary) =
            (value("ipea"), value("real_shift"), value("imaginary_shift"));
        let frozen = case["frozen"].as_u64().expect("frozen") as usize;
        let dir = match ipea {
            0.0 => reference,
            _ => record["frames"]["ipea"].as_str().expect("the IPEA frame"),
        };
        let frame = Frame::read(record, dir, frozen);
        let form = match case["type"].as_str().expect("a type") {
            "SS-CASPT2" => None,
            "XMS-CASPT2" => Some(None),
            "XDW-CASPT2" => Some(Some(value("dw_exponent"))),
            "RMS-CASPT2" => Some(Some(f64::INFINITY)),
            other => panic!("{name}: an unknown type {other}"),
        };
        let shift = match (real, imaginary) {
            (0.0, 0.0) => Shift::None,
            _ => Shift::new(real, imaginary).unwrap(),
        };
        let started = std::time::Instant::now();
        let got = run(&gpu, &frame, form, (shift, ipea));
        let states = case["states"].as_array().expect("the states");
        let theirs: Vec<f64> = (states.iter())
            .map(|s| s["e2_variational"].as_f64().expect("an E2"))
            .collect();
        let mut misses: Vec<(String, f64)> = (got.e2.iter().zip(&theirs).enumerate())
            .map(|(k, (ours, theirs))| (format!("state {k}'s E2"), ours - theirs))
            .collect();
        if let Some(eigenvalues) = &got.eigenvalues {
            // The correlation parts are held; the rotated states' E2 are
            // printed, each over its own frame.
            for (k, ((ours, theirs), (e_ours, e_theirs))) in (eigenvalues.iter())
                .zip(numbers(&case["energies"]))
                .zip(ours_casscf.iter().zip(&theirs_casscf))
                .enumerate()
            {
                let miss = (ours - e_ours) - (theirs - e_theirs);
                misses.push((format!("eigenvalue {k}'s correlation part"), miss));
            }
        }
        // Each class's share against OpenMolcas's, printed: where a miss
        // comes from.
        for (k, (ours, theirs)) in got.classes.iter().zip(states).enumerate() {
            let shares = &theirs["class_contributions_1e-6"];
            let line: Vec<String> = (CLASSES.iter().zip(ours))
                .map(|(class, ours)| {
                    let theirs = shares[molcas(*class)].as_f64().expect("a share");
                    format!("{class:?} {:+.1e}", ours - theirs)
                })
                .collect();
            println!(
                "{name}: state {k}'s classes off OpenMolcas's: {}",
                line.join(", ")
            );
        }
        for (what, miss) in &misses {
            println!("{name}: {what} off OpenMolcas's by {miss:+.2e}");
        }
        println!("{name}: {:.2} s", started.elapsed().as_secs_f64());
        let held = misses
            .iter()
            .filter(|(what, _)| got.eigenvalues.is_none() || what.starts_with("eigenvalue"));
        for (what, miss) in held {
            worst = worst.max(miss.abs());
            if miss.abs() > BAR {
                over.push(format!("{name}: {what} off by {miss:e}"));
            }
        }
    }
    println!("{reference}: the largest miss {worst:.2e} hartree");
    assert!(
        over.is_empty(),
        "past {BAR:e} hartree:\n{}",
        over.join("\n")
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_matches_openmolcas() {
    if fast_tests() {
        return;
    }
    matches_openmolcas("h2o");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn n2_matches_openmolcas() {
    if fast_tests() {
        return;
    }
    matches_openmolcas("n2");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn nh2_doublet_matches_openmolcas() {
    if fast_tests() {
        return;
    }
    matches_openmolcas("nh2");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn ethylene_multistate_matches_openmolcas() {
    if fast_tests() {
        return;
    }
    matches_openmolcas("ethylene");
}

/// OpenMolcas's RASPT2 at IPEA 0.25 over the stretched ammonia's [1, 2, 1]
/// singlet, in its subspace-wise quasi-canonical frame: the RAS goldens'
/// `nh3_str2_631g_ras121` turned within each subspace
/// (`nh3_str2_ras121_ipea`), at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_ipea_matches_openmolcas() {
    if fast_tests() {
        return;
    }
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let reference = "nh3_str2_ras121";
    let record = &json("caspt2_outside/caspt2_outside.json")["ras_references"][reference];
    let fit = record["mp2_fit_error"]["error"]
        .as_f64()
        .expect("the fit's error");
    println!("{reference}: DF-MP2 off conventional MP2 by {fit:+.2e}");
    assert!(
        fit.abs() <= FIT_ERROR,
        "{reference}: the fit's error {fit:e} passes {FIT_ERROR:e}"
    );
    let golden = Raw::of(&Case::ras("nh3_str2_631g_ras121"));
    let dir = format!(
        "caspt2_outside/{}",
        record["frames"]["ipea"].as_str().expect("the IPEA frame")
    );
    let (m, q) = (golden.space.n_mo(), golden.space.counts.aux);
    let frame = Raw {
        h: npy(&dir, "h1"),
        b: unpacked(&dir, m, q),
        ci: npy(&dir, "ci_ras"),
        ..golden
    };
    let outside = outside("ras_energies.json");
    let cases = outside["cases"].as_object().expect("the cases");
    let mut ran = 0;
    for (name, case) in cases.iter().filter(|(_, c)| c["reference"] == reference) {
        let ipea = case["ipea"].as_f64().expect("ipea");
        if ipea == 0.0 {
            continue;
        }
        let got = state(&gpu, &frame, (Shift::None, ipea), RESIDUAL).unwrap()[0];
        let theirs = case["states"][0]["e2_variational"].as_f64().expect("an E2");
        let miss = got.e2 - theirs;
        println!(
            "{name}: E2 {:.10} against {theirs:.10}, off by {miss:+.2e}",
            got.e2
        );
        assert!(miss.abs() <= BAR, "{name}: E2 off by {miss:e}");
        ran += 1;
    }
    assert_eq!(ran, 1, "{reference}: one IPEA case");
}
