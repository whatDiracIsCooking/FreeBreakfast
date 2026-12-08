//! `ccsd RUN_DIR [--max-iterations N] [--diis-space N] [--check REF.json]
//! [--gradient XYZ [--basis NAME] [--aux NAME]]`:
//! the closed-shell DF-CCSD energy from a `free-breakfast` run's files,
//! and with `--gradient` its analytic nuclear gradient.
//!
//! `RUN_DIR` is the output of a run with `[mo_store] write = true` (see
//! `water.toml`): its `scf.json` (the DF-RHF energy, `n_beta`),
//! `orbital_energies.npy` and the MO store's three blocks
//! `mo_store_oo.npy`, `mo_store_vo.npy`, `mo_store_vv.npy`; the gradient
//! also reads `orbitals.npy`, and the run's molecule and bases, which it
//! is told: the XYZ file and the two names (cc-pVDZ and cc-pVDZ-JKFIT by
//! default). Every orbital is correlated (no frozen core). With `--check`,
//! the MP2 and CCSD correlation energies are compared with the file's
//! `mp2`, `ccsd` and `tolerance`, and the gradient with its `gradient` and
//! `gradient_tolerance` when it has them; the exit status says whether
//! everything is within its bar.

// The workspace's clippy.toml reaches this crate from the root: its
// disallowed methods are rules for a step (no host sync inside one, memory
// only through the budget), and this is no step.
#![allow(clippy::disallowed_methods)]

mod ccsd;
mod derivatives;
mod gpu;
mod lambda;
mod npy;
mod rdm;
mod response;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ccsd::{Inputs, Options};

type Result<T> = std::result::Result<T, String>;

/// The number after `"key":` in a flat JSON text.
fn json_number(text: &str, key: &str) -> Result<f64> {
    let at = text
        .find(&format!("\"{key}\""))
        .ok_or_else(|| format!("no \"{key}\""))?;
    let rest = text[at + key.len() + 2..].trim_start_matches([':', ' ', '\n', '\t']);
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c)))
        .unwrap_or(rest.len());
    rest[..end]
        .parse()
        .map_err(|_| format!("\"{key}\" is not a number"))
}

/// The numbers of the array after `"key":` in a flat JSON text.
fn json_array(text: &str, key: &str) -> Result<Vec<f64>> {
    let at = text
        .find(&format!("\"{key}\""))
        .ok_or_else(|| format!("no \"{key}\""))?;
    let rest = &text[at..];
    let open = rest
        .find('[')
        .ok_or_else(|| format!("\"{key}\" is no array"))?;
    let close = rest
        .find(']')
        .ok_or_else(|| format!("\"{key}\" is no array"))?;
    rest[open + 1..close]
        .split(',')
        .map(|s| {
            s.trim()
                .parse()
                .map_err(|_| format!("\"{key}\" holds {s:?}"))
        })
        .collect()
}

/// The run's files laid out as [`Inputs`] wants them.
fn read_inputs(dir: &Path) -> Result<(Inputs, f64)> {
    let scf = std::fs::read_to_string(dir.join("scf.json"))
        .map_err(|e| format!("{}: {e}", dir.join("scf.json").display()))?;
    let e_scf = json_number(&scf, "energy")?;
    let (n_alpha, n_beta) = (json_number(&scf, "n_alpha")?, json_number(&scf, "n_beta")?);
    if n_alpha != n_beta {
        return Err("a closed shell only".into());
    }
    let o = n_beta as usize;
    let (_, eps) = npy::read(&dir.join("orbital_energies.npy"))?;
    let nmo = eps.len();
    let v = nmo - o;

    // Each block is n_pair × n_aux, read row-major: [pair][Q].
    let (shape, oo) = npy::read(&dir.join("mo_store_oo.npy"))?;
    let q = shape[1];
    if shape[0] != o * (o + 1) / 2 {
        return Err(format!("mo_store_oo is {shape:?} for {o} occupied"));
    }
    let (shape, vo) = npy::read(&dir.join("mo_store_vo.npy"))?;
    if shape != [v * o, q] {
        return Err(format!("mo_store_vo is {shape:?} for {v} × {o}, {q} aux"));
    }
    let (shape, vv) = npy::read(&dir.join("mo_store_vv.npy"))?;
    if shape != [v * (v + 1) / 2, q] {
        return Err(format!("mo_store_vv is {shape:?} for {v} virtual"));
    }
    // The triangles are packed by rows of the lower one, p ≥ r at
    // p (p + 1) / 2 + r; the vo block's pair is a + n_vir i.
    let unpack = |packed: &[f64], n: usize| {
        let mut full = vec![0.0; q * n * n];
        for p in 0..n {
            for r in 0..=p {
                let row = &packed[(p * (p + 1) / 2 + r) * q..][..q];
                for (qq, &x) in row.iter().enumerate() {
                    full[(qq * n + p) * n + r] = x;
                    full[(qq * n + r) * n + p] = x;
                }
            }
        }
        full
    };
    let mut b_ov = vec![0.0; q * o * v];
    for i in 0..o {
        for a in 0..v {
            let row = &vo[(a + v * i) * q..][..q];
            for (qq, &x) in row.iter().enumerate() {
                b_ov[(qq * o + i) * v + a] = x;
            }
        }
    }
    Ok((
        Inputs {
            naux: q,
            nocc: o,
            nvir: v,
            b_oo: unpack(&oo, o),
            b_ov,
            b_vv: unpack(&vv, v),
            eps,
        },
        e_scf,
    ))
}

fn run() -> Result<bool> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut opt = Options::default();
    let mut check: Option<PathBuf> = None;
    let mut dir = None;
    let mut xyz: Option<PathBuf> = None;
    let mut basis = "cc-pvdz".to_owned();
    let mut aux = "cc-pvdz-jkfit".to_owned();
    while !args.is_empty() {
        let a = args.remove(0);
        let mut value = |name: &str| -> Result<String> {
            if args.is_empty() {
                return Err(format!("{name} takes a value"));
            }
            Ok(args.remove(0))
        };
        match a.as_str() {
            "--max-iterations" => {
                opt.max_iterations = value(&a)?.parse().map_err(|_| "--max-iterations N")?;
            }
            "--diis-space" => opt.diis_space = value(&a)?.parse().map_err(|_| "--diis-space N")?,
            "--check" => check = Some(PathBuf::from(value(&a)?)),
            "--gradient" => xyz = Some(PathBuf::from(value(&a)?)),
            "--basis" => basis = value(&a)?,
            "--aux" => aux = value(&a)?,
            _ if a.starts_with("--") => return Err(format!("unknown flag {a}")),
            _ => dir = Some(PathBuf::from(a)),
        }
    }
    let dir = dir.ok_or(
        "usage: ccsd RUN_DIR [--max-iterations N] [--diis-space N] [--check REF.json] \
         [--gradient XYZ [--basis NAME] [--aux NAME]]",
    )?;
    let (x, e_scf) = read_inputs(&dir)?;
    println!(
        "nocc {} | nvir {} | naux {} | E(DF-RHF) = {e_scf:.12}",
        x.nocc, x.nvir, x.naux
    );
    let gpu = gpu::Gpu::new(0)?;
    let out = ccsd::ccsd(&gpu, &x, &opt, |it, s| {
        println!(
            "iter {it:3}  E_corr = {:.12}  dE = {:+.3e}  |dt| = {:.3e}",
            s.energy, s.delta, s.norm
        );
    })?;
    println!("E_corr(MP2)    = {:.12}", out.mp2);
    println!("E_corr(CCSD)   = {:.12}", out.ccsd);
    println!("E(DF-CCSD)     = {:.12}", e_scf + out.ccsd);
    println!(
        "{} after {} iterations | integrals {:.3} s | iterations {:.3} s",
        if out.converged {
            "converged"
        } else {
            "NOT converged"
        },
        out.steps.len(),
        out.time_integrals,
        out.time_iterations
    );
    let mut ok = out.converged;
    let reference = match &check {
        Some(path) => {
            Some(std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)
        }
        None => None,
    };
    if let Some(text) = &reference {
        let tol = json_number(text, "tolerance")?;
        for (name, got) in [("mp2", out.mp2), ("ccsd", out.ccsd)] {
            let want = json_number(text, name)?;
            let diff = (got - want).abs();
            let pass = diff <= tol;
            ok &= pass;
            println!(
                "check {name}: {got:.12} against {want:.12}, |diff| {diff:.2e} {} {tol:.0e}",
                if pass { "<=" } else { ">" }
            );
        }
    }
    if let Some(xyz) = xyz {
        ok &= gradient(
            &gpu,
            &dir,
            &x,
            out,
            (&xyz, &basis, &aux),
            reference.as_deref(),
        )?;
    }
    Ok(ok)
}

/// The bar the SCF's own gradient through this crate's path is held to
/// against the run's `gradient.npy`, hartree/bohr: the same DF-RHF
/// gradient by another assembly, its densities from the converged SCF's
/// orbitals in the MO basis (`h` from ε, W from F̃) rather than the
/// binary's, so the two differ by the SCF's convergence and rounding.
const SCF_GRADIENT_BAR: f64 = 1e-8;

/// Λ, the densities, the response and the derivatives: the gradient at
/// the converged amplitudes in `out`, printed, written to
/// `RUN_DIR/ccsd_gradient.json`, and checked against `reference` where it
/// has one. Whether the solves converged and every check passed.
fn gradient(
    gpu: &gpu::Gpu,
    dir: &Path,
    x: &Inputs,
    out: ccsd::Outcome<'_>,
    (xyz, basis, aux): (&Path, &str, &str),
    reference: Option<&str>,
) -> Result<bool> {
    let start = std::time::Instant::now();
    let eps_dev = &out.eps;
    let lambda = lambda::solve(
        gpu,
        &out.eris,
        (eps_dev, &x.eps),
        &out.t1,
        &out.t2,
        (100, 8, 1e-9),
        |it, norm| println!("lambda {it:3}  |dl| = {norm:.3e}"),
    )?;
    let mut ok = lambda.converged;
    println!(
        "lambda {} after {} iterations, |dl| {:.2e}",
        if lambda.converged {
            "converged"
        } else {
            "NOT converged"
        },
        lambda.iterations,
        lambda.norm
    );
    let d = rdm::one_particle(gpu, &out.t1, &out.t2, &lambda.l1, &lambda.l2)?;
    let gamma = rdm::two_particle(gpu, &out.t1, &out.t2, &lambda.l1, &lambda.l2, &d)?;
    drop(lambda);
    let (cc, hf, report) = response::relax(gpu, &out.eris, &x.eps, (&d, &gamma), out.ccsd, 1e-10)?;
    drop((d, gamma));
    let partner = response::store_layout(gpu, &response::whole_b(gpu, &out.eris)?)?;
    drop(out);
    gpu.sync()?;
    let time_densities = start.elapsed().as_secs_f64();
    println!(
        "densities: energy identity {:+.2e} | |F - Ft| oo {:.2e} vv {:.2e} | \
         Z-vector {} sweeps, residual {:.2e}",
        report.energy_identity,
        report.invariance[0],
        report.invariance[1],
        report.sweeps,
        report.residual
    );

    let start = std::time::Instant::now();
    let sys = derivatives::System::read(xyz, basis, aux)?;
    let (shape, c) = npy::read(&dir.join("orbitals.npy"))?;
    if shape.len() != 2 || shape[1] != x.nocc + x.nvir {
        return Err(format!(
            "orbitals.npy is {shape:?} for {} orbitals",
            x.nocc + x.nvir
        ));
    }
    let terms = derivatives::gradients(&sys, &c, partner, &[&cc, &hf])?;
    let time_derivatives = start.elapsed().as_secs_f64();
    let (g_cc, g_hf) = (terms[0].total(), terms[1].total());
    println!("DF-CCSD gradient, hartree/bohr:");
    for (a, row) in g_cc.chunks(3).enumerate() {
        println!(
            "  atom {a}: {:+.10} {:+.10} {:+.10}",
            row[0], row[1], row[2]
        );
    }
    let sums: Vec<f64> = (0..3)
        .map(|k| g_cc.iter().skip(k).step_by(3).sum())
        .collect();
    println!(
        "sum over atoms {:+.1e} {:+.1e} {:+.1e} | densities {time_densities:.3} s | \
         derivatives {time_derivatives:.3} s",
        sums[0], sums[1], sums[2]
    );
    let json = format!(
        "{{\n  \"gradient\": [{}]\n}}\n",
        g_cc.iter()
            .map(|v| format!("{v:.15e}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let path = dir.join("ccsd_gradient.json");
    std::fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))?;

    // The SCF's gradient by the same path, against the run's own.
    let run_gradient = dir.join("gradient.npy");
    if run_gradient.exists() {
        let (_, want) = npy::read(&run_gradient)?;
        let diff = worst(&g_hf, &want);
        let pass = diff <= SCF_GRADIENT_BAR;
        ok &= pass;
        println!(
            "check scf gradient: |diff| {diff:.2e} {} {SCF_GRADIENT_BAR:.0e} against the run's",
            if pass { "<=" } else { ">" }
        );
    }
    if let Some(text) = reference
        && text.contains("\"gradient\"")
    {
        let want = json_array(text, "gradient")?;
        let tol = json_number(text, "gradient_tolerance")?;
        let diff = worst(&g_cc, &want);
        let pass = diff <= tol;
        ok &= pass;
        println!(
            "check gradient: |diff| {diff:.2e} {} {tol:.0e}",
            if pass { "<=" } else { ">" }
        );
    }
    Ok(ok)
}

/// The largest `|a − b|`, or infinity when the lengths differ.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("ccsd: {e}");
            ExitCode::from(2)
        }
    }
}
