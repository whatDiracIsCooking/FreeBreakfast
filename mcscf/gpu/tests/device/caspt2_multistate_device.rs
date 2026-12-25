//! XMS, XDW and RMS through `fb_mcscf::caspt2::multistate` on GPU 0
//! (tier 4; `docs/caspt2.md`, "The multistate forms", "The bars"), the
//! entry `[caspt2] multistate` calls, from the oracle's committed
//! `(h, B)` and CI vectors (`caspt2_multistate.json`): every case, the
//! skewed water SA-2 at equal and dynamic weights and with its O 1s
//! frozen, and the LiH SA-3 at equal and dynamic weights, at every form,
//! XMS, XDW at ζ = 50 and 5, and RMS, unshifted.
//!
//! **The bars, by analysis, one run**: H_eff, its eigenvalues and each
//! rotated state's total ⟨Ĩ|H|Ĩ⟩ + E2 within 1e-8 hartree of the
//! oracle's, the coupled solve's bar at a residual of 1e-10, as the
//! pieces' own (`caspt2_heff_device.rs`, `caspt2_xdw_device.rs`); ω within
//! 1e-8, RMS's the identity exactly; U within 1e-10, one eigensolve of
//! F_IJ, whose oracle is 1e-10 off the entry's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_mcscf::casci;
use fb_mcscf::caspt2::multistate::{Results, Spans};
use fb_mcscf::caspt2::state::Reference;
use fb_mcscf::caspt2::{Options, Shift};

use crate::caspt2_fixture::{Raw, ledger, manifest_of, numbers};

/// Every multistate case of the oracle's.
const CASES: [&str; 5] = [
    "h2o_skew_631g_cas44_sa2",
    "h2o_skew_631g_cas44_sa2_dw",
    "h2o_skew_631g_cas44_sa2_fc",
    "lih_631g_cas22_sa3",
    "lih_631g_cas22_sa3_dw",
];
/// H_eff, its eigenvalues, the states' totals and ω against the oracle's.
const HEFF: f64 = 1e-8;
/// U against the oracle's.
const ROTATION: f64 = 1e-10;
/// The residual each rotated state's solve stops at.
const RESIDUAL: f64 = 1e-10;

/// The entry over `raw` at `weights` and `zeta`, unshifted.
fn run(gpu: &GpuResources, raw: &Raw, form: (&[f64], Option<f64>)) -> Results {
    run_at(gpu, raw, form, (Shift::None, 0.0))
}

/// The entry over `raw` at `weights` and `zeta` and at `shift` and
/// `ipea`, each state's solve stopped at [`RESIDUAL`]: over a RAS
/// reference its spans `Spans::restricted`'s and its α copy carrying the
/// space's tables.
pub(crate) fn run_at(
    gpu: &GpuResources,
    raw: &Raw,
    form: (&[f64], Option<f64>),
    (shift, ipea): (Shift, f64),
) -> Results {
    let (space, a) = (raw.space, raw.space.counts.act);
    let roots = raw.energies.len();
    let ((alpha, beta), spaces) = casci::determinants(a, raw.electrons, raw.ras.as_ref()).unwrap();
    let dim = spaces
        .as_ref()
        .map_or(alpha.count() * beta.count(), |(over, _)| over.dimension());
    assert_eq!(raw.ci.len(), roots * dim, "one vector a root");
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let strings = [&alpha, &beta].map(|set| device.span(DeviceStringSet::staging_len(set)));
    let inputs = [raw.h.len(), raw.b.len(), raw.ci.len()].map(|len| device.span::<f64>(len));
    let staging = [&alpha, &beta].map(|set| pinned.span::<u64>(DeviceStringSet::staging_len(set)));
    let ups = [raw.h.len(), raw.b.len(), raw.ci.len()].map(|len| pinned.span::<f64>(len));
    let lwork = |k| gpu.syevd_lwork(k);
    let spans = match &raw.ras {
        Some(spec) => Spans::restricted(
            &mut device,
            &mut pinned,
            space,
            spec,
            (roots, usize::MAX),
            lwork,
        ),
        None => Spans::new(&mut device, &mut pinned, space, (dim, roots, dim), lwork),
    }
    .unwrap();
    let ledger = ledger();
    let budget = ledger.budget("caspt2");
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    ledger.finish(&["caspt2"], &[vec![]]).unwrap();
    let lease = ledger.lease("caspt2");
    let stream = gpu.stream();
    let ([sa, sb], [ta, tb]) = (strings, staging);
    let sets =
        [(sa, &alpha, ta, true), (sb, &beta, tb, false)].map(|(span, set, staging, first)| {
            let mut copy = DeviceStringSet::new(lease.device(0, span), set);
            let host = lease.pinned(0, staging);
            match (&spaces, first) {
                (Some((over, extended)), true) => {
                    copy.upload_space(stream, set, (over, extended), host)
                        .unwrap()
                        .sync()
                        .unwrap();
                }
                _ => {
                    copy.upload(stream, set, host).unwrap().sync().unwrap();
                }
            }
            copy
        });
    let [mut h, mut b, mut ci] = inputs.map(|span| lease.device(0, span));
    for ((to, from), up) in [(&mut h, &raw.h), (&mut b, &raw.b), (&mut ci, &raw.ci)]
        .into_iter()
        .zip(ups)
    {
        let mut host = lease.pinned(0, up);
        host[..from.len()].copy_from_slice(from);
        stream.upload(to, host).unwrap().sync().unwrap();
    }
    let reference = Reference {
        h: part(&h, 0, h.len()),
        b: part(&b, 0, b.len()),
        vectors: part(&ci, 0, ci.len()),
        parity: Parity::None,
        energies: &raw.energies,
    };
    let options = Options {
        tolerance: RESIDUAL,
        ..Options::default()
    };
    let got = spans
        .carve(&lease)
        .states(
            gpu,
            &reference,
            form,
            (&sets[0], &sets[1]),
            (shift, ipea),
            &options,
        )
        .unwrap();
    stream.sync().unwrap();
    got
}

/// The water's three cases at every form through the entry.
///
/// Slow ("Slow cases"): the gate runs every form at the LiH cases.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_every_form_matches_the_goldens() {
    if fast_tests() {
        return;
    }
    every_form_matches_the_goldens(&CASES[..3]);
}

/// The LiH's two cases at every form through the entry.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lih_every_form_matches_the_goldens() {
    every_form_matches_the_goldens(&CASES[3..]);
}

/// `cases` at every form through the entry, against the oracle.
fn every_form_matches_the_goldens(cases: &[&str]) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = manifest_of("caspt2_multistate.json");
    for &name in cases {
        let c = &manifest["cases"][name];
        let raw = Raw::multistate("caspt2_multistate.json", name);
        let weights = numbers(&c["weights"]);
        for form in ["xms", "xdw50", "xdw5", "rms"] {
            let want = &c["forms"][form];
            let zeta = match form {
                "xms" => None,
                "rms" => Some(f64::INFINITY),
                _ => Some(want["zeta"].as_f64().expect("ζ")),
            };
            let started = std::time::Instant::now();
            let got = run(&gpu, &raw, (&weights, zeta));
            let none = &want["shifts"]["none"];
            let totals: Vec<f64> = got.states.iter().map(|s| s.total).collect();
            let oracle: Vec<f64> = (none["states"].as_array().expect("the states").iter())
                .zip(numbers(&c["h_rotated_diagonal"]))
                .map(|(s, h)| h + s["corrected"].as_f64().expect("a corrected E2"))
                .collect();
            let mut checks = vec![
                (
                    "U",
                    max_abs_diff(&got.rotation, &numbers(&c["rotation"])),
                    ROTATION,
                ),
                ("the states' totals", max_abs_diff(&totals, &oracle), HEFF),
                (
                    "H_eff",
                    max_abs_diff(&got.heff.heff, &numbers(&none["heff"])),
                    HEFF,
                ),
                (
                    "H_eff's eigenvalues",
                    max_abs_diff(&got.heff.energies, &numbers(&none["energies"])),
                    HEFF,
                ),
            ];
            if let Some(omega) = &got.omega {
                let oracle = numbers(&want["omega"]);
                if form == "rms" {
                    assert_eq!(omega, &oracle, "{name}: RMS's ω is not the identity");
                }
                checks.push(("ω", max_abs_diff(omega, &oracle), HEFF));
            }
            assert_eq!(got.omega.is_none(), form == "xms", "{name} {form}: ω");
            println!(
                "{name} {form}: {:.2} s, energies {:?}",
                started.elapsed().as_secs_f64(),
                got.heff.energies
            );
            for (what, miss, bar) in checks {
                println!("{name} {form}: {what} off the oracle's by {miss:.2e}");
                assert!(miss <= bar, "{name} {form}: {what} off by {miss:e}");
            }
        }
    }
}
