//! The study of the DLPNO-CCSD Hessian (#6600), in parts, each a run of its
//! own:
//!
//! - `frequencies`: every mode at Loose, the defaults and Tight against the
//!   canonical ones, on h2o, h2o_dimer and, but Tight, butane;
//! - `thresholds`: one threshold at a time from the defaults, on h2o_dimer;
//! - `responses`: what the PNO response, the singles spaces' alone, the weak
//!   pairs' multipliers and `ΔE_crude` are each worth, on h2o_dimer at the
//!   defaults and at Loose;
//! - `cost`: a direction by stage beside the gradient, and the memory, on
//!   h2o_dimer and butane. Octane's needs more than 16 GB: it runs if named.
//!
//! The output is `notes/study.md`'s tables, markdown, on stdout; progress on
//! stderr. From `experimental/dlpno/ccsd_hessian`:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_ccsd_hessian_study -- <part> [<molecule>...]
//! ```

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::frozen::{SOLVER, orbital_stage, pair_stage};
use fb_dlpno_ccsd_gradient::gradient::{Choices, frozen_gradient, geometry_gradient};
use fb_dlpno_ccsd_gradient::lambda;
use fb_dlpno_ccsd_gradient::orbitals::orbitals_adjoint;
use fb_dlpno_ccsd_gradient::pairs::{PairDiagnostics, Response, WeakResponse, pairs_adjoint};
use fb_dlpno_ccsd_gradient::{crude::crude_adjoint, pno};
use fb_dlpno_ccsd_hessian::goldens;
use fb_dlpno_ccsd_hessian::harness::{self, STEP, direction, stencil};
use fb_dlpno_ccsd_hessian::hessian::frequencies;
use fb_dlpno_ccsd_hessian::hessian_vector::{GradientPass, HessianReference, hessian_vector};
use fb_dlpno_mp2::molecules::{self, TestMolecule};
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs, ao_fock};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;

/// One part: its name, the molecules it runs on unless some are named, and
/// what it does to each.
type Part = (
    &'static str,
    &'static [&'static str],
    fn(&str) -> Result<()>,
);

const PARTS: [Part; 4] = [
    ("frequencies", &["h2o", "h2o_dimer", "butane"], modes),
    ("thresholds", &["h2o_dimer"], thresholds),
    ("responses", &["h2o_dimer"], responses),
    ("cost", &["h2o_dimer", "butane"], cost),
];

/// A markdown table's head.
fn head(columns: &[&str]) {
    println!();
    println!("| {} |", columns.join(" | "));
    println!("|{}", "---|".repeat(columns.len()));
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|x| x * x).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

fn less(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn mean(x: impl ExactSizeIterator<Item = usize>) -> f64 {
    let count = x.len().max(1);
    x.sum::<usize>() as f64 / count as f64
}

/// `(H + Hᵀ) / 2` of `n × n` columns, and `max |H − Hᵀ|`.
fn symmetrized(columns: &[f64], n: usize) -> (Vec<f64>, f64) {
    let across = |at: usize| columns[at / n + n * (at % n)];
    let both = || columns.iter().enumerate();
    (
        both().map(|(at, h)| 0.5 * (h + across(at))).collect(),
        largest(both().map(|(at, h)| h - across(at))),
    )
}

fn sweep(
    name: &str,
    values: &[f64],
    set: fn(&mut CcsdThresholds, f64),
) -> Vec<(String, CcsdThresholds)> {
    let point = |&v: &f64| {
        let mut t = CcsdThresholds::default();
        set(&mut t, v);
        (format!("`{name}` {v:e}"), t)
    };
    values.iter().map(point).collect()
}

/// Loose, Normal and Tight as `../ccsd`'s sweeps have them: `t_cut_pno` × 10,
/// 1, 0.1; `t_cut_do` × 2, 1, 0.5; `t_cut_pairs` × 10, 1, 0.1.
fn presets() -> [(&'static str, CcsdThresholds); 3] {
    let preset = |pno: f64, d: f64, pairs: f64| {
        let mut t = CcsdThresholds::with_pairs(CcsdThresholds::default().t_cut_pairs * pairs);
        t.mp2.t_cut_pno *= pno;
        t.mp2.t_cut_do *= d;
        t
    };
    [
        ("Loose", preset(10.0, 2.0, 10.0)),
        ("the defaults", preset(1.0, 1.0, 1.0)),
        ("Tight", preset(0.1, 0.5, 0.1)),
    ]
}

/// The whole Hessian at one set of thresholds.
struct Run {
    /// Symmetrized, `3N × 3N`.
    matrix: Vec<f64>,
    asymmetry: f64,
    /// The total's, cm⁻¹.
    frequencies: Vec<f64>,
    /// Strong, weak and dropped pairs.
    pairs: [usize; 3],
    /// Mean PNOs of a strong pair, mean orbitals of a singles space.
    spaces: [f64; 2],
    /// The smallest occupation gap at the pairs' cuts and at the singles'.
    gaps: [f64; 2],
    /// The gradient's pass, and every direction's together, seconds.
    seconds: [f64; 2],
}

/// Strong, weak and dropped pairs.
fn pair_counts(choices: &Choices) -> [usize; 3] {
    let strong = choices.kept.strong.iter().filter(|&&s| s).count();
    let weak = choices.kept.strong.len() - strong;
    [strong, weak, choices.dropped.pairs.len()]
}

/// The smallest gaps between a kept and a dropped occupation, which the
/// spaces' responses divide by.
fn smallest_gaps(diagnostics: &[PairDiagnostics]) -> [f64; 2] {
    let pairs = diagnostics.iter().map(|d| d.pair.occupation_gap);
    let singles = diagnostics.iter().filter_map(|d| d.single);
    [
        pairs.fold(f64::INFINITY, f64::min),
        singles
            .map(|s| s.occupation_gap)
            .fold(f64::INFINITY, f64::min),
    ]
}

impl Run {
    fn new(molecule: &TestMolecule, thresholds: &CcsdThresholds) -> Result<Run> {
        let choices = Choices::capture(molecule, thresholds)?;
        let scf = &choices.kept.mp2.reference;
        let start = Instant::now();
        let pass = GradientPass::new(molecule, &choices, scf)?;
        let point = pass.amplitude_point();
        let reference = HessianReference::new(&pass, &point)?;
        let once = start.elapsed().as_secs_f64();
        let n = pass.coordinates();
        let mut columns = Vec::with_capacity(n * n);
        let mut gaps = [f64::INFINITY; 2];
        let mut v = vec![0.0; n];
        for y in 0..n {
            v[y] = 1.0;
            let column = hessian_vector(&reference, &v)?;
            v[y] = 0.0;
            gaps = smallest_gaps(&column.diagnostics);
            columns.extend(column.total);
            eprintln!(
                "  {} of {n} by {:.0} s",
                y + 1,
                start.elapsed().as_secs_f64()
            );
        }
        let whole = start.elapsed().as_secs_f64();
        let (matrix, asymmetry) = symmetrized(&columns, n);
        let kept = &choices.kept;
        let strong: Vec<usize> = kept
            .mp2
            .pairs
            .iter()
            .zip(&kept.strong)
            .filter(|(_, strong)| **strong)
            .map(|(p, _)| p.count)
            .collect();
        Ok(Run {
            frequencies: frequencies(molecule, scf, &matrix)?,
            matrix,
            asymmetry,
            pairs: pair_counts(&choices),
            spaces: [mean(strong.into_iter()), mean(kept.singles.iter().copied())],
            gaps,
            seconds: [once, whole - once],
        })
    }
}

/// The canonical Hessian of a molecule and its frequencies, both ours by
/// `frequencies`, so that only the correlation Hessian differs from a run's.
struct Canonical {
    matrix: Vec<f64>,
    rhf: Vec<f64>,
    total: Vec<f64>,
}

impl Canonical {
    fn new(molecule: &TestMolecule) -> Result<Canonical> {
        let golden = goldens::canonical_hessian(&molecule.name)?;
        let n = golden.gradient.len();
        let (matrix, _) = symmetrized(&golden.hessian, n);
        let scf = harness::capture(molecule, &CcsdThresholds::default())?;
        let scf = &scf.kept.mp2.reference;
        Ok(Canonical {
            rhf: frequencies(molecule, scf, &vec![0.0; n * n])?,
            total: frequencies(molecule, scf, &matrix)?,
            matrix,
        })
    }
}

const COLUMNS: [&str; 9] = [
    "Setting",
    "Largest error of the Hessian (Eh/bohr²)",
    "Largest error of a frequency (cm⁻¹)",
    "RMS",
    "Strong / weak / dropped",
    "PNOs a strong pair / singles",
    "Smallest gap, pairs / singles",
    "Asymmetry",
    "Seconds, once / the directions",
];

fn row(label: &str, run: &Run, canonical: &Canonical) {
    let error = less(&run.frequencies, &canonical.total);
    println!(
        "| {label} | {:.2e} | {:.2} | {:.2} | {} / {} / {} | {:.1} / {:.1} | {:.1e} / {:.1e} \
         | {:.0e} | {:.0} / {:.0} |",
        largest(less(&run.matrix, &canonical.matrix)),
        largest(error.iter().copied()),
        rms(&error),
        run.pairs[0],
        run.pairs[1],
        run.pairs[2],
        run.spaces[0],
        run.spaces[1],
        run.gaps[0],
        run.gaps[1],
        run.asymmetry,
        run.seconds[0],
        run.seconds[1],
    );
}

fn modes(name: &str) -> Result<()> {
    let molecule = molecules::load(name)?;
    let canonical = Canonical::new(&molecule)?;
    println!(
        "{name}: canonical Hessian's largest element {:.4e} Eh/bohr²",
        largest(canonical.matrix.iter().copied())
    );
    // Tight's gradient of butane is 2.4 times the defaults' time
    // (`../ccsd_gradient/notes/study.md`), and a Hessian is 42 directions.
    let count = if name == "butane" { 2 } else { 3 };
    let mut runs = Vec::new();
    for (label, t) in presets().into_iter().take(count) {
        eprintln!("{name}, {label}");
        runs.push((label, Run::new(&molecule, &t)?));
    }
    head(&COLUMNS);
    for (label, run) in &runs {
        row(label, run, &canonical);
    }
    // The k-th smallest of each: no mode is followed from one to another.
    let mut columns = vec!["DF-RHF", "canonical DF-CCSD"];
    columns.extend(runs.iter().map(|r| r.0));
    head(&columns);
    for (k, (rhf, total)) in canonical.rhf.iter().zip(&canonical.total).enumerate() {
        let errors: Vec<String> = runs
            .iter()
            .map(|(_, run)| format!("{:+.2}", run.frequencies[k] - total))
            .collect();
        println!("| {rhf:.1} | {total:.1} | {} |", errors.join(" | "));
    }
    Ok(())
}

fn thresholds(name: &str) -> Result<()> {
    let molecule = molecules::load(name)?;
    let canonical = Canonical::new(&molecule)?;
    let mut points = vec![("the defaults".to_owned(), CcsdThresholds::default())];
    points.extend(sweep("t_cut_pno", &[1e-6, 1e-7, 1e-8], |t, v| {
        t.mp2.t_cut_pno = v
    }));
    points.extend(sweep("t_cut_do", &[2e-2, 5e-3], |t, v| t.mp2.t_cut_do = v));
    points.extend(sweep("t_cut_pairs", &[1e-3, 1e-5], |t, v| {
        *t = CcsdThresholds::with_pairs(v);
    }));
    points.extend(sweep("singles_pno_scale", &[1.0, 0.1, 1e-3], |t, v| {
        t.singles_pno_scale = v;
    }));
    println!("{name}, one threshold moved from the defaults");
    head(&COLUMNS);
    for (label, t) in points {
        eprintln!("{name}, {label}");
        row(&label, &Run::new(&molecule, &t)?, &canonical);
    }
    Ok(())
}

/// What `responses` leaves out, a gradient each.
const LEFT_OUT: [&str; 4] = [
    "the PNO response, both spaces'",
    "the singles spaces' alone",
    "the weak pairs' multipliers",
    "`ΔE_crude`",
];

/// The frozen gradient at `molecule`, then what each of [`LEFT_OUT`] is of
/// it, from one solve: five gradients one after another.
fn parts_of_gradient(molecule: &TestMolecule, choices: &Choices) -> Result<Vec<f64>> {
    let at = harness::Point::new(molecule, choices)?;
    let (kept, reference) = (&choices.kept, &at.scf);
    let origin = kept.mp2.origin;
    let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, origin);
    let f_ao = ao_fock(reference);
    let orbitals = OrbitalInputs {
        c_core: &reference.c[..reference.nao * reference.n_frozen],
        c_val: reference.valence(),
        f_ao: &f_ao,
    };
    let stage = orbital_stage(kept, &integrals, &orbitals)?;
    let inputs = &stage.mp2.inputs;
    let pairs = pair_stage(kept, inputs, &stage.like, &SOLVER)?;
    let multipliers = lambda::solve(
        &pairs.equations,
        &pairs.solution.amplitudes,
        lambda::RESIDUAL,
        lambda::MAX_ITERATIONS,
    )?;
    let without_dropped = |response: Response| -> Result<Vec<f64>> {
        let reverse = pairs_adjoint(kept, inputs, &stage.like, &pairs, &multipliers, response)?;
        let adjoint = orbitals_adjoint(
            kept,
            &integrals,
            &orbitals,
            &stage,
            reverse.source,
            reverse.paos,
            &reverse.fock,
        )?;
        Ok(geometry_gradient(molecule, reference, &integrals, origin, &adjoint)?.total())
    };
    let (on, off) = (Response::default(), PnoResponse::Unrelaxed);
    let pno = |pair, single| Response {
        pno: pno::Response { pair, single },
        ..on
    };
    let weak = Response {
        weak: WeakResponse::Unrelaxed,
        ..on
    };
    let strong = without_dropped(on)?;
    let of_dropped = crude_adjoint(&choices.dropped, &integrals, &orbitals)?.adjoint;
    let of_dropped =
        geometry_gradient(molecule, reference, &integrals, origin, &of_dropped)?.total();
    let mut out: Vec<f64> = strong.iter().zip(&of_dropped).map(|(a, b)| a + b).collect();
    for response in [pno(off, off), pno(on.pno.pair, off), weak] {
        out.extend(less(&strong, &without_dropped(response)?));
    }
    out.extend(of_dropped);
    Ok(out)
}

/// The Hessian that differentiates each gradient with a part left out, by
/// four-point differences along every coordinate: against the whole one by
/// the same differences.
fn responses(name: &str) -> Result<()> {
    let molecule = molecules::load(name)?;
    let n = 3 * molecule.molecule.natoms() as usize;
    let [loose, defaults, _] = presets();
    for (label, thresholds) in [defaults, loose] {
        let choices = harness::capture(&molecule, &thresholds)?;
        // `blocks[k]`, of the whole and of each part: 3N × 3N by columns.
        let mut blocks = vec![Vec::with_capacity(n * n); 1 + LEFT_OUT.len()];
        for y in 0..n {
            let mut v = vec![0.0; n];
            v[y] = 1.0;
            let column = stencil(&molecule, &v, STEP, |at| parts_of_gradient(at, &choices))?;
            for (block, part) in blocks.iter_mut().zip(column.chunks_exact(n)) {
                block.extend_from_slice(part);
            }
            eprintln!("{name}, {label}: {} of {n}", y + 1);
        }
        let scf = &choices.kept.mp2.reference;
        let whole = symmetrized(&blocks[0], n).0;
        let all = frequencies(&molecule, scf, &whole)?;
        println!();
        println!(
            "{name}, {label}, {:?} strong, weak and dropped pairs: the whole Hessian's largest \
             element {:.3e} Eh/bohr²",
            pair_counts(&choices),
            largest(whole.iter().copied()),
        );
        head(&[
            "Left out",
            "Largest element of what is lost (Eh/bohr²)",
            "its asymmetry",
            "Largest shift of a frequency (cm⁻¹)",
            "RMS",
        ]);
        for (what, part) in LEFT_OUT.iter().zip(&blocks[1..]) {
            let (part, asymmetry) = symmetrized(part, n);
            let shift = less(&frequencies(&molecule, scf, &less(&whole, &part))?, &all);
            println!(
                "| {what} | {:.2e} | {asymmetry:.1e} | {:.2} | {:.2} |",
                largest(part.iter().copied()),
                largest(shift.iter().copied()),
                rms(&shift),
            );
        }
    }
    Ok(())
}

/// The process' peak resident memory since the last [`reset_peak`], MiB, or
/// a dash where `/proc` has none.
fn peak() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
    let kib = line.and_then(|l| l.trim().strip_suffix("kB")?.trim().parse::<f64>().ok());
    kib.map_or("—".into(), |kib| format!("{:.0}", kib / 1024.0))
}

/// Whether the kernel took the reset: without it a peak is since the start.
fn reset_peak() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

fn cost(name: &str) -> Result<()> {
    let molecule = molecules::load(name)?;
    let choices = Choices::capture(&molecule, &CcsdThresholds::default())?;
    let scf = &choices.kept.mp2.reference;
    let mut reset = reset_peak();
    let start = Instant::now();
    let gradient = frozen_gradient(&molecule, &choices, scf, Response::default())?;
    let of_gradient = start.elapsed().as_secs_f64();
    let gradient_peak = peak();
    drop(gradient);
    eprintln!("{name}: the gradient, {of_gradient:.1} s");

    reset &= reset_peak();
    let start = Instant::now();
    let pass = GradientPass::new(&molecule, &choices, scf)?;
    let of_pass = start.elapsed().as_secs_f64();
    let point = pass.amplitude_point();
    let reference = HessianReference::new(&pass, &point)?;
    let once = start.elapsed().as_secs_f64();
    eprintln!("{name}: once a geometry, {once:.1} s");
    let start = Instant::now();
    let along = hessian_vector(&reference, &direction(&molecule, 1))?;
    let each = start.elapsed().as_secs_f64();
    let hessian_peak = peak();

    let [strong, weak, dropped] = pair_counts(&choices);
    let n = pass.coordinates();
    println!("{name}, at the defaults: {strong} / {weak} / {dropped} pairs, {n} coordinates");
    head(&["Once a geometry", "Seconds"]);
    for (stage, seconds) in &pass.seconds {
        println!("| {stage} | {seconds:.2} |");
    }
    println!("| the equations' reverse | {:.2} |", once - of_pass);
    println!("| **in all** | **{once:.2}** |");
    head(&["One direction", "Seconds"]);
    for (stage, seconds) in &along.seconds {
        println!("| {stage} | {seconds:.2} |");
    }
    println!("| **in all** | **{each:.2}** |");
    head(&["At the defaults", ""]);
    println!("| the gradient (s) | {of_gradient:.2} |");
    println!("| a direction / the gradient | {:.2} |", each / of_gradient);
    println!(
        "| the whole Hessian, `once + 3N` directions, not run here (s) | {:.0} |",
        once + each * n as f64
    );
    let i = &along.iterations;
    println!("| first-order orbitals' Fock builds | {} |", i.orbitals);
    println!(
        "| updates of `t^v` / `λ^v` | {} / {} |",
        i.amplitudes, i.lambda
    );
    println!("| first-order z-vector's Fock builds | {} |", i.z_vector);
    let [pair, single] = smallest_gaps(&along.diagnostics);
    println!("| smallest gap, pairs / singles | {pair:.1e} / {single:.1e} |");
    println!("| peak resident, the gradient (MiB) | {gradient_peak} |");
    println!("| peak resident, a direction (MiB) | {hessian_peak} |");
    if !reset {
        println!();
        println!("The kernel refused a reset: each peak is the process' since its start.");
    }
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    let part = args.first().map(String::as_str);
    let Some((_, default, part)) = PARTS.iter().find(|p| Some(p.0) == part) else {
        let names: Vec<&str> = PARTS.iter().map(|p| p.0).collect();
        return Err(Error::config(format!(
            "usage: dlpno_ccsd_hessian_study {} [<molecule>...]",
            names.join(" | ")
        )));
    };
    println!(
        "{} cores, {} rayon threads; release, one run each",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    let named: Vec<&str> = args[1..].iter().map(String::as_str).collect();
    let names = if named.is_empty() {
        default
    } else {
        &named[..]
    };
    for name in names {
        println!();
        part(name)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_ccsd_hessian_study: {e}");
            ExitCode::FAILURE
        }
    }
}
