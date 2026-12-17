//! Today's baseline: `fb_ci::rdm`'s four builds at CAS(10,10) and
//! CAS(12,12) on random inputs, each a timed call checked against a second
//! call at a bar of 0 (nothing is atomic, every sum has a fixed order), the
//! even and odd vectors' dm1 traces against N at 1e-12, the forward builds'
//! counts; and, given `casscf_ci.npy` files, each root's `rdm3` and dm1
//! trace beside the random vector's.
//!
//! ```text
//! baseline [--size 10|12]... [--build NAME]... [--profile] [--real PATH]...
//! ```
//!
//! `NAME` is `rdm3`, `rdm3_grad` (at the adjoints' tile), `trans_rdm3`,
//! `rdm3_adjoint` or `trans_rdm3_adjoint`; none given runs all, both sizes
//! by default. `--profile` makes one call of each and nothing else, for
//! `nsys`. `--real` takes a run's `casscf_ci.npy`; its size is read off its
//! determinants. The exit status is 1 when any check fails.

use fb_ci::rdm::{Parity, rdm3_counts, trans_rdm3_counts};
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_rdm3_digests::reference::{self, Run};
use fb_rdm3_digests::{
    ADJOINT_TILE_BYTES, Card, RDM3_TILE_BYTES, compare, random_inputs, read_roots, with_card,
};
use std::path::{Path, PathBuf};

/// The builds, by their command-line names.
const BUILDS: [&str; 5] = [
    "rdm3",
    "rdm3_grad",
    "trans_rdm3",
    "rdm3_adjoint",
    "trans_rdm3_adjoint",
];

/// `Σ_p dm1[p, p]` against `n` at 1e-12, printed; true when within.
fn trace(what: &str, n: usize, dm1: &[f64]) -> bool {
    let t: f64 = (0..n).map(|p| dm1[p * n + p]).sum();
    let err = (t - n as f64).abs();
    let ok = err <= 1e-12;
    println!(
        "dm1 trace {what}: {t:.15} (N = {n}, off {err:.1e}, bar 1e-12) {}",
        if ok { "ok" } else { "FAIL" }
    );
    ok
}

/// `run`'s time and tiles as one line, and each output's largest element.
fn report(what: &str, run: &Run) {
    let tops: Vec<String> = run
        .outputs
        .iter()
        .map(|(name, t)| {
            let top = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            format!("max|{name}| {top:.3e}")
        })
        .collect();
    println!(
        "{what}: {:.1} ms, {} tiles, scratch {:.1} MiB; {}",
        run.seconds * 1e3,
        run.tiles,
        (run.scratch * 8) as f64 / (1 << 20) as f64,
        tops.join(", ")
    );
}

/// A second call's outputs against the first's at a bar of 0.
fn same(what: &str, first: &Run, second: &Run) -> bool {
    first
        .outputs
        .iter()
        .zip(&second.outputs)
        .map(|((name, a), (_, b))| compare(&format!("{what} {name}, two calls"), b, a, 0.0))
        .fold(true, |all, ok| all & ok)
}

/// The builds of `wanted` at CAS(n,n); false when a check failed.
fn random(n: usize, wanted: &[&str], profile: bool) -> Result<bool> {
    let inputs = random_inputs(n);
    let bars = (
        &inputs.dm3_bar[..],
        &inputs.f3ca_bar[..],
        &inputs.f3ac_bar[..],
    );
    with_card(n, |card: &Card<'_>| -> Result<bool> {
        let n_det = card.n_det();
        println!("== CAS({n},{n}), {n_det} determinants, random inputs");
        let mut ok = true;
        for &build in wanted {
            let call = || -> Result<Run> {
                match build {
                    "rdm3" => reference::rdm3(card, &inputs.even, &inputs.eri, RDM3_TILE_BYTES),
                    "rdm3_grad" => {
                        reference::rdm3(card, &inputs.even, &inputs.eri, ADJOINT_TILE_BYTES)
                    }
                    "trans_rdm3" => reference::trans_rdm3(card, &inputs.even, &inputs.ket),
                    "rdm3_adjoint" => {
                        reference::rdm3_adjoint(card, &inputs.even, &inputs.eri, bars)
                    }
                    _ => reference::trans_rdm3_adjoint(
                        card,
                        &inputs.even,
                        &inputs.ket,
                        &inputs.dm3_bar,
                    ),
                }
            };
            let first = call()?;
            report(build, &first);
            match build {
                "rdm3" | "rdm3_grad" => {
                    println!("  {:?}", rdm3_counts(n, n_det, first.scratch, Parity::None));
                }
                "trans_rdm3" => {
                    println!(
                        "  {:?}",
                        trans_rdm3_counts(n, n_det, first.scratch, (Parity::None, Parity::None))
                    );
                }
                _ => {}
            }
            if !profile {
                let second = call()?;
                println!("  second call: {:.1} ms", second.seconds * 1e3);
                ok &= same(build, &first, &second);
            }
        }
        if !profile {
            for (what, v) in [("even", &inputs.even), ("odd", &inputs.odd)] {
                let run = reference::trans_rdm3(card, v, v)?;
                ok &= trace(what, n, &run.outputs[0].1);
            }
        }
        Ok(ok)
    })
}

/// Each root of `path`'s `rdm3` at the energy's tile and its dm1 trace.
fn real(path: &Path) -> Result<bool> {
    let dim = fb_io::npy::read_npy_shape(path)?[0];
    let n = [10, 12, 14]
        .into_iter()
        .find(|&n| StringSet::new(n, n / 2).is_ok_and(|s| s.count().pow(2) == dim))
        .unwrap_or(0);
    let roots = read_roots(path, n)?;
    let eri = random_inputs(n).eri;
    with_card(n, |card: &Card<'_>| -> Result<bool> {
        println!(
            "== CAS({n},{n}), {} roots of {}",
            roots.len(),
            path.display()
        );
        let mut ok = true;
        for (r, c) in roots.iter().enumerate() {
            let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
            println!("root {r}: |c| = {norm:.15}");
            let run = reference::rdm3(card, c, &eri, RDM3_TILE_BYTES)?;
            report(&format!("rdm3 root {r}"), &run);
            let dm = reference::trans_rdm3(card, c, c)?;
            ok &= trace(&format!("root {r}"), n, &dm.outputs[0].1);
        }
        Ok(ok)
    })
}

fn main() {
    let mut sizes = Vec::new();
    let mut wanted = Vec::new();
    let mut reals = Vec::new();
    let mut profile = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--size" => sizes.push(args.next().and_then(|s| s.parse().ok()).expect("--size N")),
            "--build" => {
                let b = args.next().expect("--build NAME");
                let b = BUILDS
                    .into_iter()
                    .find(|&x| x == b)
                    .unwrap_or_else(|| panic!("--build: one of {BUILDS:?}"));
                wanted.push(b);
            }
            "--profile" => profile = true,
            "--real" => reals.push(PathBuf::from(args.next().expect("--real PATH"))),
            other => panic!("unknown argument {other}"),
        }
    }
    if sizes.is_empty() && reals.is_empty() {
        sizes = vec![10, 12];
    }
    if wanted.is_empty() {
        wanted = BUILDS.to_vec();
    }
    let mut ok = true;
    for n in sizes {
        ok &= random(n, &wanted, profile).unwrap_or_else(|e| panic!("CAS({n},{n}): {e}"));
    }
    for path in &reals {
        ok &= real(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    println!("baseline: {}", if ok { "all checks ok" } else { "FAIL" });
    std::process::exit(i32::from(!ok));
}
