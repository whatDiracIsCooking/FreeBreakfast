//! The CASSCF at point 2 from three starts:
//! `casscf_start [--lrsb <dir>] [--scratch <dir>]` (#4859).
//!
//! Skew water and decapentaene always, L-RSB when `--lrsb` names its
//! `md_step` directory, along the steps `path` takes (x₀ and x₁ as its
//! binary's). `path::points` converges k = 0, 1, 2, k = 2 carried from
//! k = 1: the **carried** start. Then at x₂, two more CASSCFs through
//! `fb_steps::run` with `[casscf] start = "input"` reading files this
//! binary writes: **extrapolated orbitals** (orth(2 C₁′ − C₀′), point 1's
//! CI) and **extrapolated orbitals and CI** (and each root's 2 c₁′ − c₀′,
//! orthonormalized). Prints `casscf_start.md`'s tables and the
//! `acceptance:` lines, and exits 1 if a gated one fails (L-RSB's are said,
//! not gated).

use std::path::{Path, PathBuf};

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_zvector_solves::casscf_start::{
    Counts, counts, extrapolate, from_input, install_logger, runs, take_lines, write_start,
};
use fb_zvector_solves::path::points;
use fb_zvector_solves::{Spec, converge};

/// The orbitals' bar, ‖Cᵀ S₂ C − 1‖_max.
const ORTHONORMAL: f64 = 1e-12;
/// The energies' bar, the run's `conv_tol`, hartree.
const CONV_TOL: f64 = 1e-10;

/// Skew water's x₁: its first hydrogen moved +0.02 bohr along x (`path`'s).
fn water_moved(root: &Path, scratch: &Path) -> PathBuf {
    let text = std::fs::read_to_string(root.join("examples/water_cs.xyz")).expect("water_cs.xyz");
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let fields: Vec<String> = lines[3].split_whitespace().map(str::to_owned).collect();
    let x: f64 = fields[1].parse().expect("a coordinate");
    lines[1] = "examples/water_cs.xyz with its first H moved +0.02 bohr along x (Angstrom)".into();
    lines[3] = format!(
        "{} {:.9} {} {}",
        fields[0],
        x + 0.02 / BOHR_PER_ANGSTROM,
        fields[2],
        fields[3]
    );
    let to = scratch.join("water_moved.xyz");
    std::fs::write(&to, lines.join("\n") + "\n").expect("the moved water");
    to
}

/// `[casscf]`'s `conv_tol_grad`, or the default 1e-6.
fn conv_tol_grad(casscf: &str) -> f64 {
    casscf
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once('=')?;
            (k.trim() == "conv_tol_grad").then(|| v.trim().parse().ok())?
        })
        .unwrap_or(1e-6)
}

fn row(name: &str, c: &Counts, reference: Option<f64>) {
    println!(
        "| {name} | {:.3e} | {} | {} | {} | {} | {} | {:.1} | {:.12} | {} |",
        c.first_gradient,
        c.first_davidson,
        c.macro_iterations,
        c.jk_passes,
        c.response_sigmas,
        c.davidson,
        c.seconds,
        c.energy,
        reference.map_or(String::new(), |e| format!("{:+.2e}", c.energy - e))
    );
}

fn verdict(ok: bool, gated: bool) -> &'static str {
    match (ok, gated) {
        (true, true) => "ok",
        (false, true) => "FAIL",
        (true, false) => "ok (not gated)",
        (false, false) => "over (not gated)",
    }
}

fn main() {
    install_logger();
    let mut args = std::env::args().skip(1);
    let (mut lrsb, mut scratch) = (None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lrsb" => lrsb = args.next().map(PathBuf::from),
            "--scratch" => scratch = args.next().map(PathBuf::from),
            other => {
                eprintln!("usage: casscf_start [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-casscf-start-{}", std::process::id()))
    });
    std::fs::create_dir_all(&scratch).expect("the scratch directory");
    let mut cases = vec![
        (
            Spec::water(&root),
            water_moved(&root, &scratch),
            "water",
            true,
        ),
        (
            Spec::decapentaene(&root),
            root.join("experimental/step_redundancy/moved.xyz"),
            "decapentaene",
            true,
        ),
    ];
    match &lrsb {
        Some(dir) => {
            let mut spec = Spec::lrsb(dir).expect("the L-RSB inputs");
            spec.xyz = dir.join("../261213/02_energy/out/LRSB_S1_trans.xyz");
            cases.push((spec, dir.join("lrsb_md.xyz"), "lrsb", false));
        }
        None => println!("L-RSB: skipped (no --lrsb <dir>)"),
    }
    let mut failed = false;
    let mut lines = Vec::new();
    for (spec, moved, short, gated) in &cases {
        let dir = scratch.join(short);
        std::fs::create_dir_all(&dir).expect("the case's scratch");
        let first = spec.name.split(' ').next().unwrap_or("point");
        take_lines();
        let along = points(spec, moved, &dir).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let parts = runs(&take_lines());
        assert_eq!(parts.len(), 3, "{}: three CASSCFs' lines", spec.name);
        let at_points: Vec<Counts> = along
            .iter()
            .zip(&parts)
            .map(|(a, l)| {
                counts(l, &dir.join(format!("k{}", a.k)).join(first), &a.point)
                    .unwrap_or_else(|e| panic!("{}: {e}", a.point.name))
            })
            .collect();
        let ex = extrapolate(&along[0].point, &along[1].point, &along[2].overlap)
            .unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let tol = conv_tol_grad(&spec.casscf);
        let mut starts = vec![("carried", Ok(at_points[2].clone()))];
        for (start, ci) in [
            ("extrapolated orbitals", &ex.ci_carried),
            ("extrapolated orbitals and CI", &ex.ci),
        ] {
            let tag = start.replace(' ', "_");
            let input = dir.join(format!("in_{tag}"));
            write_start(&input, &ex.c, ci, along[1].point.weights.len())
                .unwrap_or_else(|e| panic!("{}: {e}", spec.name));
            let at = Spec {
                name: format!("{}, k = 2, {start}", spec.name),
                xyz: dir.join("x2.xyz"),
                charge: spec.charge,
                casscf: from_input(&spec.casscf),
                input: Some(input),
            };
            let out = dir.join(format!("run_{tag}"));
            std::fs::create_dir_all(&out).expect("the start's scratch");
            take_lines();
            let result =
                converge(&at, &out).and_then(|p| counts(&take_lines(), &out.join(first), &p));
            starts.push((start, result));
        }

        println!("\n### {}\n", spec.name);
        println!(
            "Active matches, k = 0: {:?} signs {:?}; k = 1: {:?} signs {:?}. Root signs c₀′ᵀc₁′: {:?}. \
             ‖Cᵀ S₂ C − 1‖_max {:.2e}.\n",
            ex.frames[0].perm,
            ex.frames[0].sign,
            ex.frames[1].perm,
            ex.frames[1].sign,
            ex.root_signs,
            ex.orthonormality
        );
        println!(
            "| Point, start | First ‖g‖ | First Davidson | Macro iterations | J/K passes | Response \
             sigmas | Davidson (accepted) | Seconds | E_SA | E_SA − carried |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|");
        row("k = 0, as spec'd", &at_points[0], None);
        row("k = 1, carried", &at_points[1], None);
        let reference = at_points[2].energy;
        for (start, result) in &starts {
            match result {
                Ok(c) => row(&format!("k = 2, {start}"), c, Some(reference)),
                Err(e) => println!("| k = 2, {start} | failed: {e} |"),
            }
        }

        let ok = ex.orthonormality <= ORTHONORMAL;
        failed |= *gated && !ok;
        lines.push(format!(
            "acceptance: {} / k = 2: ‖Cᵀ S₂ C − 1‖_max {:.3e} {} {ORTHONORMAL:.0e}: {}",
            spec.name,
            ex.orthonormality,
            if ok { "<=" } else { ">" },
            verdict(ok, *gated)
        ));
        for (start, result) in &starts {
            match result {
                Ok(c) => {
                    let ok = c.gradient_norm <= tol;
                    failed |= *gated && !ok;
                    lines.push(format!(
                        "acceptance: {} / k = 2 / {start}: |g| {:.3e} {} conv_tol_grad {tol:.0e}: {}",
                        spec.name,
                        c.gradient_norm,
                        if ok { "<=" } else { ">" },
                        verdict(ok, *gated)
                    ));
                    let change = (c.energy - reference).abs();
                    let ok = change <= CONV_TOL;
                    failed |= *gated && !ok;
                    lines.push(format!(
                        "acceptance: {} / k = 2 / {start}: |E_SA − E_SA(carried)| {change:.3e} {} \
                         {CONV_TOL:.0e}: {}",
                        spec.name,
                        if ok { "<=" } else { ">" },
                        verdict(ok, *gated)
                    ));
                }
                Err(e) => {
                    failed |= *gated;
                    lines.push(format!(
                        "acceptance: {} / k = 2 / {start}: not converged ({e}): {}",
                        spec.name,
                        verdict(false, *gated)
                    ));
                }
            }
        }
    }
    println!();
    for line in &lines {
        println!("{line}");
    }
    if failed {
        std::process::exit(1);
    }
}
