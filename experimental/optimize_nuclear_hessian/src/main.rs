//! `harness RUN_DIR XYZ [options]`: the closed-shell DF-RHF Hessian's
//! CPHF alone, on gpu0, from a `free-breakfast` run's files (the README's
//! "Harness").
//!
//! It reads the SCF's `orbitals.npy` and `orbital_energies.npy` (the files
//! `[scf] load` reads) and `hessian_response`'s `cphf_right_hand_side.npy`,
//! the step's own B, and forms the dipole's three columns as the step
//! does, `C_vᵀ μ_c C_o` about the origin; builds the manager and the MO
//! store; and solves every column at once with each product asked. It
//! prints one row a product, the card's two gemm rates, the step's own
//! sweeps from `hessian_response.json` beside the harness's, and with both
//! products their U's difference against `2 τ / λ_min`.
//!
//! Options: `--basis NAME` (cc-pvdz), `--aux NAME` (cc-pvdz-jkfit),
//! `--product store|triangle|both` (both), `--tolerance T` (1e-6),
//! `--max-iterations N` (100), `--fp32` (the recipe's fp32 early sweeps,
//! `[eri] fp32_copy`'s), `--coordinates-only` (no dipole columns).

mod operator;
mod pcg;
mod run;

use std::path::{Path, PathBuf};

use fb_integrals_host::r_moment::moment_into;
use run::{Input, Product};

type Result<T> = std::result::Result<T, String>;

struct Args {
    run: PathBuf,
    xyz: PathBuf,
    basis: String,
    aux: String,
    products: Vec<Product>,
    tolerance: f64,
    max_iterations: usize,
    fp32: bool,
    dipole: bool,
    check: bool,
}

fn args() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let usage = "usage: harness RUN_DIR XYZ [--basis B] [--aux A] \
                 [--product store|triangle|both] [--tolerance T] [--max-iterations N] \
                 [--fp32] [--coordinates-only]";
    let run = it.next().ok_or(usage)?.into();
    let xyz = it.next().ok_or(usage)?.into();
    let mut a = Args {
        run,
        xyz,
        basis: "cc-pvdz".into(),
        aux: "cc-pvdz-jkfit".into(),
        products: vec![Product::MoStore, Product::Triangle],
        tolerance: 1e-6,
        max_iterations: 100,
        fp32: false,
        dipole: true,
        check: false,
    };
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} takes a value"));
        match flag.as_str() {
            "--basis" => a.basis = value()?,
            "--aux" => a.aux = value()?,
            "--product" => {
                a.products = match value()?.as_str() {
                    "store" => vec![Product::MoStore],
                    "triangle" => vec![Product::Triangle],
                    "both" => vec![Product::MoStore, Product::Triangle],
                    other => return Err(format!("--product {other}: store, triangle or both")),
                }
            }
            "--tolerance" => a.tolerance = value()?.parse().map_err(|e| format!("{e}"))?,
            "--max-iterations" => {
                a.max_iterations = value()?.parse().map_err(|e| format!("{e}"))?;
            }
            "--fp32" => a.fp32 = true,
            "--coordinates-only" => a.dipole = false,
            "--check" => a.check = true,
            other => return Err(format!("unknown {other}; {usage}")),
        }
    }
    Ok(a)
}

/// A `.npy` of float64 in C order, its flat data as the step's `Output`
/// held it.
fn npy(path: &Path) -> Result<(Vec<usize>, Vec<f64>)> {
    let e = |x: fb_core::error_handling::Error| x.to_string();
    let shape = fb_io::npy::read_npy_shape(path).map_err(e)?;
    let mut data = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(path, &shape, &mut data).map_err(e)?;
    Ok((shape, data))
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("harness: {e}");
        std::process::exit(1);
    }
}

#[allow(clippy::too_many_lines, reason = "read, run, report")]
fn real_main() -> Result<()> {
    let a = args()?;
    let e = |x: fb_core::error_handling::Error| x.to_string();
    let molecule = fb_io::xyz::read_xyz(&a.xyz, 0, 1).map_err(e)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule);
    let basis = place(fb_io::basis::resolve_basis(&a.basis).map_err(e)?).map_err(e)?;
    let aux = place(fb_io::basis::resolve_aux_basis(&a.aux).map_err(e)?).map_err(e)?;
    let n = basis.nao_sphe() as usize;
    let electrons = molecule.electron_count();
    if electrons % 2 != 0 {
        return Err("a closed shell only".into());
    }
    let o = electrons as usize / 2;
    let v = n - o;
    let vo = v * o;

    // The SCF's files: C, `[μ][p]` in the file, turned column-major
    // (`μ + n_ao p`, as the manager takes it), and ε.
    let (shape, c_file) = npy(&a.run.join("orbitals.npy"))?;
    if shape != [n, n] {
        return Err(format!("orbitals.npy is {shape:?}, not [{n}, {n}]"));
    }
    let mut c = vec![0.0; n * n];
    for mu in 0..n {
        for p in 0..n {
            c[mu + n * p] = c_file[mu * n + p];
        }
    }
    let (_, eps) = npy(&a.run.join("orbital_energies.npy"))?;
    // hessian_response's B, [x][i][a]: column x at a + n_vir i.
    let (shape, b_coords) = npy(&a.run.join("cphf_right_hand_side.npy"))?;
    let x = 3 * molecule.natoms() as usize;
    if shape != [x, o, v] {
        return Err(format!(
            "cphf_right_hand_side.npy is {shape:?}, not [{x}, {o}, {v}]"
        ));
    }
    let mut b = b_coords;
    // The dipole's three columns, as the step forms them: C_vᵀ μ_c C_o.
    if a.dipole {
        let n2 = n * n;
        let mut mu = vec![0.0; 3 * n2];
        moment_into(&basis, [0.0; 3], 1, &mut mu);
        for comp in 0..3 {
            let m = &mu[comp * n2..(comp + 1) * n2];
            // T = μ C_o, n × o.
            let mut t = vec![0.0; n * o];
            for i in 0..o {
                for nu in 0..n {
                    let ci = c[nu + n * i];
                    if ci != 0.0 {
                        for mu_ in 0..n {
                            t[mu_ + n * i] += m[mu_ + n * nu] * ci;
                        }
                    }
                }
            }
            for i in 0..o {
                for aa in 0..v {
                    let col = &c[n * (o + aa)..n * (o + aa + 1)];
                    let s: f64 = (0..n).map(|mu_| col[mu_] * t[mu_ + n * i]).sum();
                    b.push(s);
                }
            }
        }
    }
    let k = b.len() / vo;
    let gap_min = (0..o)
        .flat_map(|i| (0..v).map(move |aa| (i, aa)))
        .map(|(i, aa)| eps[o + aa] - eps[i])
        .fold(f64::INFINITY, f64::min);

    let step = std::fs::read_to_string(a.run.join("hessian_response.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    let step_sweeps = step.as_ref().and_then(|j| j["sweeps"].as_u64());

    println!(
        "harness: {} — n_ao {n}, n_aux {}, n_occ {o}, n_vir {v}; {k} columns ({x} coordinates{}), \
         tolerance {:.1e}, max {} sweeps, fp32 sweeps {}",
        a.run.display(),
        aux.nao_sphe(),
        if a.dipole { " + the dipole's 3" } else { "" },
        a.tolerance,
        a.max_iterations,
        if a.fp32 { "allowed" } else { "off" },
    );
    let products = a.products.clone();
    let measured = run::run(Input {
        basis,
        aux,
        c,
        eps,
        o,
        b,
        k,
        products,
        u_step: if a.check {
            Some(npy(&a.run.join("orbital_response.npy"))?.1)
        } else {
            None
        },
        stop: (a.tolerance, a.max_iterations, a.fp32),
    })?;

    let card = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader", "-i", "0"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "gpu0".into());
    let (r64, r32) = measured.rates;
    println!(
        "card: {card}; gemm {n}³: fp64 {:.0} GFLOP/s, fp32 {:.0} GFLOP/s",
        r64, r32
    );
    print!("builds: MO store {:.2} s", measured.builds.0);
    if let Some(t) = measured.builds.1 {
        print!(", triangle {t:.2} s");
    }
    println!();
    match step_sweeps {
        Some(s) => println!("hessian_response.json: {s} sweeps"),
        None => println!("hessian_response.json: absent, no step sweeps to compare"),
    }
    println!();
    println!(
        "| product | columns | sweeps | fp64 product-columns a column | fp32 product-columns a column | largest true residual | cphf (s) |"
    );
    println!("|---|---|---|---|---|---|---|");
    for row in &measured.rows {
        let c = &row.counts;
        let largest = c.residuals.iter().fold(0.0_f64, |l, &r| l.max(r));
        println!(
            "| {} | {k} | {} | {:.2} | {:.2} | {:.2e} | {:.2} |",
            row.product.label(),
            c.sweeps,
            c.fp64_columns as f64 / k as f64,
            c.fp32_columns as f64 / k as f64,
            largest,
            row.seconds,
        );
    }
    println!();
    let mut ok = true;
    for row in &measured.rows {
        let largest = row.counts.residuals.iter().fold(0.0_f64, |l, &r| l.max(r));
        if largest > a.tolerance {
            println!(
                "CHECK FAILED: {} largest true residual {largest:.2e} above {:.1e}",
                row.product.label(),
                a.tolerance
            );
            ok = false;
        }
        if let Some(s) = step_sweeps
            && s as usize != row.counts.sweeps
        {
            println!(
                "note: {} took {} sweeps, hessian_response {s}",
                row.product.label(),
                row.counts.sweeps
            );
        }
    }
    if let [first, second] = &measured.rows[..] {
        // Each column's 2-norm of the difference, the largest.
        let diff = (0..k)
            .map(|j| {
                let (p, q) = (&first.u[j * vo..][..vo], &second.u[j * vo..][..vo]);
                p.iter()
                    .zip(q)
                    .map(|(x, y)| (x - y) * (x - y))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0_f64, f64::max);
        let bound = 2.0 * a.tolerance / gap_min;
        println!(
            "U: the two products' largest column difference {diff:.2e}, bound 2 τ / λ_min = \
             {bound:.2e} (λ_min = {gap_min:.4} hartree, the smallest ε_a − ε_i): {}",
            if diff <= bound { "within" } else { "PAST" }
        );
        ok &= diff <= bound;
    }
    if ok {
        Ok(())
    } else {
        Err("a check failed".into())
    }
}
