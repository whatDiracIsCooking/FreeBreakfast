//! `ccsd RUN_DIR [--max-iterations N] [--diis-space N] [--check REF.json]`:
//! the closed-shell DF-CCSD energy from a `free-breakfast` run's files.
//!
//! `RUN_DIR` is the output of a run with `[mo_store] write = true` (see
//! `water.toml`): its `scf.json` (the DF-RHF energy, `n_beta`),
//! `orbital_energies.npy` and the MO store's three blocks
//! `mo_store_oo.npy`, `mo_store_vo.npy`, `mo_store_vv.npy`. Every orbital
//! is correlated (no frozen core). With `--check`, the MP2 and CCSD
//! correlation energies are compared with the file's `mp2`, `ccsd` and
//! `tolerance`, and the exit status says whether both are within it.

// The workspace's clippy.toml reaches this crate from the root: its
// disallowed methods are rules for a step (no host sync inside one, memory
// only through the budget), and this is no step.
#![allow(clippy::disallowed_methods)]

mod ccsd;
mod gpu;
mod npy;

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
            _ if a.starts_with("--") => return Err(format!("unknown flag {a}")),
            _ => dir = Some(PathBuf::from(a)),
        }
    }
    let dir =
        dir.ok_or("usage: ccsd RUN_DIR [--max-iterations N] [--diis-space N] [--check REF.json]")?;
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
    if let Some(path) = check {
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let tol = json_number(&text, "tolerance")?;
        for (name, got) in [("mp2", out.mp2), ("ccsd", out.ccsd)] {
            let want = json_number(&text, name)?;
            let diff = (got - want).abs();
            let pass = diff <= tol;
            ok &= pass;
            println!(
                "check {name}: {got:.12} against {want:.12}, |diff| {diff:.2e} {} {tol:.0e}",
                if pass { "<=" } else { ">" }
            );
        }
    }
    Ok(ok)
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
