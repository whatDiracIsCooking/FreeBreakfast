//! The threshold sweeps of the close-out (#5535): on one molecule
//! (n-octane unless named), the share of the golden's canonical DF-MP2
//! correlation energy [`dlpno_mp2`] recovers as one threshold moves and
//! every other sits at paper I's default, then paper I's three presets.
//! `ΔE_PNO` and `ΔE_DIP` are shown apart.
//!
//! The output is the README's tables, markdown, on stdout; progress on
//! stderr. From `experimental/dlpno/mp2`:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_sweeps [-- <molecule>]
//! ```

use std::process::ExitCode;

use fb_dlpno_mp2::energy::{Energy, dlpno_mp2};
use fb_dlpno_mp2::molecules::{self, TestMolecule};
use fb_dlpno_mp2::thresholds::Thresholds;

/// One sweep: its title, the threshold's name, and its values, each a
/// defaults-but-one set.
struct Sweep {
    name: &'static str,
    points: Vec<(String, Thresholds)>,
}

fn sweep(name: &'static str, values: &[f64], set: fn(&mut Thresholds, f64)) -> Sweep {
    let points = values
        .iter()
        .map(|&v| {
            let mut t = Thresholds::default();
            set(&mut t, v);
            (format!("{v:.0e}"), t)
        })
        .collect();
    Sweep { name, points }
}

/// Paper I's presets: `t_cut_pno` × 10, 1, 0.1 with `t_cut_do` × 2, 1,
/// 0.5 of the defaults (NormalPNO is the defaults).
fn presets() -> Sweep {
    let preset = |label: &str, pno: f64, d: f64| {
        let base = Thresholds::default();
        let t = Thresholds {
            t_cut_pno: base.t_cut_pno * pno,
            t_cut_do: base.t_cut_do * d,
            ..base
        };
        (
            format!("{label} ({:.0e}, {:.0e})", t.t_cut_pno, t.t_cut_do),
            t,
        )
    };
    Sweep {
        name: "preset (t_cut_pno, t_cut_do)",
        points: vec![
            preset("LoosePNO", 10.0, 2.0),
            preset("NormalPNO", 1.0, 1.0),
            preset("TightPNO", 0.1, 0.5),
        ],
    }
}

fn sweeps() -> Vec<Sweep> {
    vec![
        sweep("t_cut_pno", &[1e-6, 1e-7, 1e-8, 1e-9, 1e-10], |t, v| {
            t.t_cut_pno = v;
        }),
        sweep("t_cut_do", &[3e-2, 1e-2, 3e-3, 1e-3], |t, v| t.t_cut_do = v),
        sweep("t_cut_mkn", &[1e-2, 1e-3, 1e-4], |t, v| t.t_cut_mkn = v),
        sweep("f_cut", &[1e-3, 1e-4, 1e-5, 1e-6], |t, v| t.f_cut = v),
        presets(),
    ]
}

/// The runs made so far, so a set two sweeps share (the defaults) is
/// evaluated once.
struct Runs<'a> {
    molecule: &'a TestMolecule,
    done: Vec<(Thresholds, Energy)>,
}

impl Runs<'_> {
    fn get(&mut self, t: &Thresholds) -> fb_core::error_handling::Result<&Energy> {
        if let Some(k) = self.done.iter().position(|(d, _)| d == t) {
            return Ok(&self.done[k].1);
        }
        eprintln!("{}: {t:?}", self.molecule.name);
        let e = dlpno_mp2(self.molecule, t)?;
        eprintln!(
            "  E {:.10} in {:.2} s",
            e.correlation(),
            e.timings.total().as_secs_f64()
        );
        self.done.push((*t, e));
        Ok(&self.done.last().expect("just pushed").1)
    }
}

fn main() -> ExitCode {
    let name = std::env::args().nth(1).unwrap_or_else(|| "octane".into());
    match run(&name) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_sweeps: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(name: &str) -> fb_core::error_handling::Result<()> {
    let molecule = molecules::load(name)?;
    let golden = molecule.golden()?.e_corr_df_mp2.expect("a golden has it");
    let mut runs = Runs {
        molecule: &molecule,
        done: Vec::new(),
    };
    println!(
        "{name}: canonical frozen-core DF-MP2 {golden:.10} Eh; {} cores, {} rayon threads; \
         release, one run each",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    for s in sweeps() {
        println!();
        println!(
            "| {} | E_corr (Eh) | Recovery | E − canonical (Eh) | ΔE_PNO (Eh) | ΔE_DIP (Eh) \
             | Pairs kept / dropped | PNOs / pair | Seconds |",
            s.name
        );
        println!("|---|---|---|---|---|---|---|---|---|");
        for (label, t) in &s.points {
            let e = runs.get(t)?;
            println!(
                "| {label} | {:.8} | {:.4}% | {:+.3e} | {:+.3e} | {:+.3e} | {} / {} | {:.2} | {:.2} |",
                e.correlation(),
                100.0 * e.correlation() / golden,
                e.correlation() - golden,
                e.delta_e_pno,
                e.delta_e_dip,
                e.pairs_kept(),
                e.pairs_dropped,
                e.mean_pnos,
                e.timings.total().as_secs_f64(),
            );
        }
    }
    Ok(())
}
