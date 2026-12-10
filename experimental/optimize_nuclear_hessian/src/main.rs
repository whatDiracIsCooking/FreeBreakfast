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
//! `--product` also takes a comma list of `store`, `triangle` and `inner`,
//! the inner-outer solve (#3190, `kept` and `outer`), with `--tau T`
//! (1e-4) its pair threshold. Every row's U is held to the first row's.

mod fp32_triangle;
mod kept;
mod operator;
mod outer;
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
    tau: f64,
    save_u: Option<PathBuf>,
    against_u: Option<PathBuf>,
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
        tau: 1e-4,
        save_u: None,
        against_u: None,
    };
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} takes a value"));
        match flag.as_str() {
            "--basis" => a.basis = value()?,
            "--aux" => a.aux = value()?,
            "--product" => {
                let list = value()?;
                a.products = if list == "both" {
                    vec![Product::MoStore, Product::Triangle]
                } else {
                    list.split(',')
                        .map(|p| match p {
                            "store" => Ok(Product::MoStore),
                            "triangle" => Ok(Product::Triangle),
                            "inner" => Ok(Product::InnerOuter),
                            "fp32" => Ok(Product::Fp32Triangle),
                            other => Err(format!(
                                "--product {other}: store, triangle, inner (a comma list) or both"
                            )),
                        })
                        .collect::<Result<Vec<_>>>()?
                };
            }
            "--tolerance" => a.tolerance = value()?.parse().map_err(|e| format!("{e}"))?,
            "--max-iterations" => {
                a.max_iterations = value()?.parse().map_err(|e| format!("{e}"))?;
            }
            "--fp32" => a.fp32 = true,
            "--coordinates-only" => a.dipole = false,
            "--check" => a.check = true,
            "--save-u" => a.save_u = Some(value()?.into()),
            "--against-u" => a.against_u = Some(value()?.into()),
            "--tau" => a.tau = value()?.parse().map_err(|e| format!("{e}"))?,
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
    // The Pipek-Mezey turn, on the host, for the inner-outer solve.
    let u_loc = if a.products.contains(&Product::InnerOuter) {
        let t = std::time::Instant::now();
        let s = fb_integrals_host::s_overlap::overlap(&basis);
        let (u, sweeps) = kept::localize(&basis, &c, &s, o);
        println!(
            "localization: Pipek-Mezey (Mulliken), {sweeps} Jacobi sweeps, {:.2} s on the host",
            t.elapsed().as_secs_f64()
        );
        u
    } else {
        Vec::new()
    };
    let aux_n = aux.nao_sphe() as usize;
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
        u_loc,
        tau: a.tau,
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
    if let Some(kept) = &measured.kept {
        println!(
            "kept blocks (τ {:.1e}): {} of {} pairs, {} ordered; {:.2} GB fp32 of the triangle's \
             {:.2} GB; build {:.2} s",
            a.tau,
            kept.pairs.len(),
            kept.all_pairs,
            kept.ordered,
            kept.bytes.0 as f64 / 1e9,
            kept.bytes.1 as f64 / 1e9,
            kept.seconds
        );
        for (j, e) in measured.inner_error.iter().enumerate() {
            println!("operator 3 against M on B's column {j}: ‖Ã b − M b‖ / ‖M b‖ = {e:.2e}");
        }
    }
    if let Some((seconds, bytes)) = measured.fp32_build {
        let n = vo * (vo + 1) / 2;
        println!(
            "fp32 triangle: {:.3} GB on the host (the fp64 triangle's {:.3} GB, the MO store's \
             {:.3} GB); build {seconds:.2} s, {:.1} Gflop fp64 (1.5 n_aux (n_vir n_occ)²)",
            bytes as f64 / 1e9,
            8.0 * n as f64 / 1e9,
            8.0 * (aux_n * (o * (o + 1) / 2 + v * o + v * (v + 1) / 2)) as f64 / 1e9,
            1.5 * (aux_n * vo * vo) as f64 / 1e9
        );
        if measured.kept.is_none() {
            for (j, e) in measured.inner_error.iter().enumerate() {
                println!(
                    "fp32 triangle against the MO store's fp64 product on B's column {j}: \
                     relative {e:.2e}"
                );
            }
        }
    }
    for (at, (hwm, rss)) in &measured.snapshots {
        println!(
            "resident at {at}: peak {:.3} GB (VmHWM), now {:.3} GB (VmRSS)",
            *hwm as f64 * 1024.0 / 1e9,
            *rss as f64 * 1024.0 / 1e9
        );
    }
    // Flops, the probe's multiply-adds: a store product
    // n_aux (n_vir² n_occ + 3 n_vir n_occ²) a column, the triangle's
    // (n_vir n_occ)², operator 3's `KeptExchange::flops` and its blocks'
    // build 2 n_aux n_vir² an unordered kept pair, fp64, once.
    let q = aux_n;
    let store = (q * (v * v * o + 3 * v * o * o)) as f64;
    let flops = |row: &run::Row| -> (f64, f64) {
        let c = &row.counts;
        match row.product {
            Product::MoStore => (c.fp64_columns as f64 * store, c.fp32_columns as f64 * store),
            Product::Triangle => {
                let t = (vo * vo) as f64;
                (c.fp64_columns as f64 * t, c.fp32_columns as f64 * t)
            }
            Product::Fp32Triangle => (
                c.fp64_columns as f64 * store,
                c.fp32_columns as f64 * (vo * vo) as f64,
            ),
            Product::InnerOuter => {
                let kept = measured.kept.as_ref().expect("built");
                let build = (2 * q * v * v * kept.pairs.len()) as f64;
                (
                    c.fp64_columns as f64 * store + build,
                    c.fp32_columns as f64 * kept::KeptExchange::flops(o, v, q, kept.ordered),
                )
            }
        }
    };
    println!();
    println!(
        "| product | columns | sweeps (outer) | exact fp64 product-columns a column | inner fp32 \
         product-columns a column | fp64 Gflop a column | fp32 Gflop a column | largest true \
         residual | cphf (s) | predicted at 2 (s) | predicted at 64 (s) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for row in &measured.rows {
        let c = &row.counts;
        let largest = c.residuals.iter().fold(0.0_f64, |l, &r| l.max(r));
        let (f64_, f32_) = flops(row);
        // Multiply-adds are two flops; the card's fp64 rate, and fp32 at
        // the ratio's multiple of it.
        let at = |ratio: f64| 2.0 * (f64_ + f32_ / ratio) / (r64 * 1e9);
        println!(
            "| {} | {k} | {} | {:.2} | {:.2} | {:.1} | {:.2} | {:.2e} | {:.2} | {:.1} | {:.1} |",
            row.product.label(),
            c.sweeps,
            c.fp64_columns as f64 / k as f64,
            c.fp32_columns as f64 / k as f64,
            f64_ / k as f64 / 1e9,
            f32_ / k as f64 / 1e9,
            largest,
            row.seconds,
            at(2.0),
            at(64.0),
        );
        println!(
            "  {}: {} sweeps, {} of them fp32; host resident peak after the solve {:.3} GB \
             (VmHWM), now {:.3} GB (VmRSS)",
            row.product.label(),
            c.sweeps,
            c.fp32_sweeps,
            row.resident.0 as f64 * 1024.0 / 1e9,
            row.resident.1 as f64 * 1024.0 / 1e9,
        );
        if let Some(io) = &row.inner {
            println!(
                "  inner-outer: {} outer sweeps, {} inner sweeps over the calls",
                io.outer_sweeps, io.inner_sweeps
            );
        }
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
        if row.inner.is_none()
            && let Some(s) = step_sweeps
            && s as usize != row.counts.sweeps
        {
            println!(
                "note: {} took {} sweeps, hessian_response {s}",
                row.product.label(),
                row.counts.sweeps
            );
        }
    }
    if let [first, rest @ ..] = &measured.rows[..] {
        let bound = 2.0 * a.tolerance / gap_min;
        for second in rest {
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
            println!(
                "U: {} against {}: largest column difference {diff:.2e}, bound 2 τ / λ_min = \
                 {bound:.2e} (λ_min = {gap_min:.4} hartree, the smallest ε_a − ε_i): {}",
                second.product.label(),
                first.product.label(),
                if diff <= bound { "within" } else { "PAST" }
            );
            ok &= diff <= bound;
        }
    }
    let bound = 2.0 * a.tolerance / gap_min;
    if let Some(path) = &a.save_u
        && let Some(row) = measured.rows.first()
    {
        let bytes: Vec<u8> = row.u.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("U of {} saved to {}", row.product.label(), path.display());
    }
    if let Some(path) = &a.against_u {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let other: Vec<f64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        if other.len() != k * vo {
            return Err(format!(
                "{}: {} values, not {}",
                path.display(),
                other.len(),
                k * vo
            ));
        }
        for row in &measured.rows {
            let diff = (0..k)
                .map(|j| {
                    let (p, q) = (&other[j * vo..][..vo], &row.u[j * vo..][..vo]);
                    p.iter()
                        .zip(q)
                        .map(|(x, y)| (x - y) * (x - y))
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(0.0_f64, f64::max);
            println!(
                "U: {} against {}: largest column difference {diff:.2e}, bound 2 τ / λ_min = \
                 {bound:.2e}: {}",
                row.product.label(),
                path.display(),
                if diff <= bound { "within" } else { "PAST" }
            );
            ok &= diff <= bound;
        }
    }
    if ok {
        Ok(())
    } else {
        Err("a check failed".into())
    }
}
