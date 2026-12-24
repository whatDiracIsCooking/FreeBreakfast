//! The threshold sweeps (#5743): on one molecule with a DF-CCSD golden
//! (n-octane unless named), the share of the canonical correlation energy
//! [`correlate`] recovers as one threshold moves and every other sits at
//! its default, then the three presets.
//!
//! `t_cut_pairs` moves with the two cutoffs defined as fractions of it
//! ([`CcsdThresholds::with_pairs`]). `t_cut_mkn` moves in the fine pass
//! alone: ten times it in the crude one would empty the fitting domains. The orbitals, which no threshold
//! enters, are made once and not in the seconds.
//!
//! The output is the README's tables, markdown, on stdout; progress on
//! stderr. From `experimental/dlpno/ccsd`:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_ccsd_sweeps [-- <molecule>]
//! ```

use std::process::ExitCode;

use fb_core::error_handling::Result;
use fb_dlpno_ccsd::energy::{Energy, correlate};
use fb_dlpno_ccsd::goldens;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules;

/// One sweep: what moves, and its points, each a label and a whole set.
struct Sweep {
    name: &'static str,
    points: Vec<(String, CcsdThresholds)>,
}

fn sweep(name: &'static str, values: &[f64], set: fn(&mut CcsdThresholds, f64)) -> Sweep {
    let point = |&v: &f64| {
        let mut t = CcsdThresholds::default();
        set(&mut t, v);
        let label = if v < 0.01 {
            format!("{v:e}")
        } else {
            v.to_string()
        };
        (label, t)
    };
    let points = values.iter().map(point).collect();
    Sweep { name, points }
}

/// Loose, Normal and Tight: `t_cut_pno` × 10, 1, 0.1; `t_cut_do` × 2, 1,
/// 0.5; `t_cut_pairs` × 10, 1, 0.1. Normal is the defaults.
fn presets() -> Sweep {
    let preset = |label: &str, pno: f64, d: f64, pairs: f64| {
        let mut t = CcsdThresholds::with_pairs(CcsdThresholds::default().t_cut_pairs * pairs);
        t.mp2.t_cut_pno *= pno;
        t.mp2.t_cut_do *= d;
        (label.to_owned(), t)
    };
    Sweep {
        name: "preset",
        points: vec![
            preset("Loose", 10.0, 2.0, 10.0),
            preset("Normal", 1.0, 1.0, 1.0),
            preset("Tight", 0.1, 0.5, 0.1),
        ],
    }
}

fn sweeps() -> Vec<Sweep> {
    vec![
        sweep("t_cut_pno", &[1e-6, 3.33e-7, 1e-7, 1e-8, 1e-9], |t, v| {
            t.mp2.t_cut_pno = v;
        }),
        sweep("t_cut_pairs", &[1e-3, 1e-4, 1e-5, 1e-6], |t, v| {
            *t = CcsdThresholds::with_pairs(v);
        }),
        sweep(
            "t_cut_pairs_mp2 / t_cut_pairs",
            &[1.0, 0.1, 0.01],
            |t, v| {
                t.t_cut_pairs_mp2 = v * t.t_cut_pairs;
            },
        ),
        sweep("t_cut_do", &[2e-2, 1e-2, 5e-3], |t, v| t.mp2.t_cut_do = v),
        sweep("t_cut_mkn", &[1e-2, 1e-3, 1e-4], |t, v| {
            t.crude_mkn_scale *= t.mp2.t_cut_mkn / v;
            t.mp2.t_cut_mkn = v;
        }),
        sweep("singles_pno_scale", &[1.0, 0.03, 0.001], |t, v| {
            t.singles_pno_scale = v;
        }),
        presets(),
    ]
}

/// The runs made so far, so a set several sweeps share (the defaults) is
/// evaluated once.
struct Runs {
    orbitals: Orbitals,
    done: Vec<(CcsdThresholds, Energy)>,
}

impl Runs {
    fn get(&mut self, t: &CcsdThresholds) -> Result<&Energy> {
        let at = match self.done.iter().position(|(d, _)| d == t) {
            Some(at) => at,
            None => {
                eprintln!("{t:?}");
                let e = correlate(&self.orbitals, t)?;
                eprintln!("  E {:.10}, {:.1} s", e.correlation(), seconds(&e));
                self.done.push((*t, e));
                self.done.len() - 1
            }
        };
        Ok(&self.done[at].1)
    }
}

/// Every stage past the orbitals.
fn seconds(e: &Energy) -> f64 {
    (e.timings.total() - e.timings.orbitals).as_secs_f64()
}

fn main() -> ExitCode {
    let name = std::env::args().nth(1).unwrap_or_else(|| "octane".into());
    match run(&name) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_ccsd_sweeps: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(name: &str) -> Result<()> {
    let golden = goldens::load(name)?.e_corr;
    let mut runs = Runs {
        orbitals: energy::orbitals(&molecules::load(name)?)?,
        done: Vec::new(),
    };
    println!(
        "{name}: canonical frozen-core DF-CCSD {golden:.10} Eh; {} cores, {} rayon threads; \
         release, one run each",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    for s in sweeps() {
        println!();
        println!(
            "| {} | E_corr (Eh) | Recovery | E − canonical | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP \
             | Strong / weak / dropped / prescreened | PNOs strong / weak | Singles | Seconds |",
            s.name
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
        for (label, t) in &s.points {
            let e = runs.get(t)?;
            println!(
                "| {label} | {:.8} | {:.3}% | {:.2e} | {:.2e} | {:.2e} | {:.2e} | {:.2e} \
                 | {} / {} / {} / {} | {:.1} / {:.1} | {:.1} | {:.1} |",
                e.correlation(),
                100.0 * e.correlation() / golden,
                e.correlation() - golden,
                e.e_weak + 0.0,
                e.delta_e_pno + 0.0,
                e.delta_e_crude + 0.0,
                e.delta_e_dip + 0.0,
                e.count(true),
                e.count(false),
                e.pairs_dropped,
                e.pairs_prescreened,
                e.mean_pnos(true),
                e.mean_pnos(false),
                e.mean_singles,
                seconds(e),
            );
        }
    }
    Ok(())
}
