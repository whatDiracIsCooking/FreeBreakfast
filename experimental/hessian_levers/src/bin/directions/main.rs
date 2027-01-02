//! The one-root PC-NEVPT2 Hessian's product a batch of directions at a
//! time, with no stored derivative of B (#7855, `directions.md`).
//!
//! `directions [--scratch <dir>]`: the dot-product test of O*_B, then skew
//! H₂CO in cc-pVDZ at every width, in Cartesians and in a turned frame.
//! Exits 1 past a bar. `directions --size [--scratch <dir>]`: the same
//! molecule in cc-pVTZ, for the costs at a larger size.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod rotation;
mod state;
mod step;
mod transform;
mod walk;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_hessian_levers::{Row, Spec, converge, provenance, repository, scratch_directory, table};
use fb_mrpt::nevpt2::hessian::Coordinates;

use state::{State, Today};
use step::{Made, Width, dot_product, make};

/// The Hessian against today's, of today's largest element.
const BAR: f64 = 1e-10;
/// The dot-product test, of |Λ||B||t|.
const DOT_BAR: f64 = 1e-12;

/// `len` doubles in [−1, 1) by splitmix64, `fb_core::testing::Seeded`'s
/// recurrence, which a build without its test feature does not have.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// max |x − y| / max |y|; a NaN is kept.
fn relative(x: &[f64], y: &[f64]) -> f64 {
    let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
    off.fold(0.0, |w: f64, d| if d <= w { w } else { d }) / max_abs(y)
}

/// `k` seeded orthonormal rows over `n` Cartesians, by Gram–Schmidt twice.
fn frame(k: usize, n: usize) -> Vec<f64> {
    let mut rows = seeded(7, k * n);
    for i in 0..k {
        let (before, rest) = rows.split_at_mut(i * n);
        let row = &mut rest[..n];
        for _ in 0..2 {
            for other in before.chunks(n) {
                let s: f64 = other.iter().zip(&*row).map(|(x, y)| x * y).sum();
                row.iter_mut().zip(other).for_each(|(r, o)| *r -= s * o);
            }
        }
        let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
        row.iter_mut().for_each(|x| *x /= norm);
    }
    rows
}

/// `spec` with today's Hessian and the files its parts are made from, in
/// the coordinates of `rows`.
fn with_hessian(mut spec: Spec, rows: Option<&[f64]>, n_x: usize) -> Spec {
    spec.tables += "\n[hessian]\n";
    if let Some(rows) = rows {
        let lines: Vec<String> = rows.chunks(n_x).map(|r| format!("{r:?}")).collect();
        spec.tables += &format!("coordinates = [{}]\n", lines.join(", "));
    }
    for step in [
        "nevpt2_response",
        "casscf_hessian_response",
        "nevpt2_hessian_response",
    ] {
        spec.tables += &format!("\n[{step}]\nwrite = true\n");
    }
    spec
}

/// The Hessian with `made`'s parts in today's place, and each part's own
/// largest difference, relative to the part's largest element.
fn replaced(today: &Today, made: &Made, q: &Coordinates) -> (Vec<f64>, [f64; 4]) {
    let r = &made.rotation;
    let mine = [&made.hvp, &r.tau, &r.kappa, &r.kappa_oo].map(|p| q.to_cartesian(p));
    let n = today.hessian.len().isqrt();
    let mut hessian = today.hessian.clone();
    for (mine, old) in mine.iter().zip(&today.parts) {
        for i in 0..n {
            for j in 0..n {
                // The sum is symmetrized, its parts are not.
                let off = |i: usize, j: usize| mine[i + n * j] - old[i + n * j];
                hessian[i + n * j] += 0.5 * (off(i, j) + off(j, i));
            }
        }
    }
    let errors = std::array::from_fn(|p| relative(&mine[p], &today.parts[p]));
    (hessian, errors)
}

/// One case at each of `widths`: its rows, today's first.
fn measure(case: &str, state: &Arc<State>, today: &Today, widths: &[Width]) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    for &width in widths {
        let made = make(state, width)?;
        let (hessian, parts) = replaced(today, &made, &state.q);
        let error = relative(&hessian, &today.hessian);
        let s = made.seconds;
        println!(
            "{case}, {width:?}: the product's part {:.1e}, τκ {:.1e}, κκ {:.1e}, κ_oo {:.1e}, the \
             Hessian {error:.1e}; Λ̇'s asymmetry in O*_B {:.1e}\n  seconds: tangents {:.3}, Ḃ_J and \
             X {:.3}, product {:.3}, pairing {:.3}, walks {:.3}, rotation {:.3}",
            parts[0],
            parts[1],
            parts[2],
            parts[3],
            made.asymmetry,
            s.tangents,
            s.form,
            s.product,
            s.pairing,
            s.walks,
            s.rotation
        );
        rows.push(Row {
            case: case.into(),
            variant: match width {
                Width::Today => "today".into(),
                Width::Batch(b) => format!("{b} a batch"),
            },
            device: (made.held, made.scratch),
            host: made.host,
            counts: vec![
                ("directions", state.q.k() as f64),
                ("walks", made.walks as f64),
                ("base adjoints", made.adjoints as f64),
            ],
            seconds: s.total(),
            error: Some(error),
        });
    }
    Ok(rows)
}

/// Today's, then 1, 2, 4 and all `k` directions a batch.
fn widths(k: usize) -> [Width; 5] {
    let batch = Width::Batch;
    [Width::Today, batch(1), batch(2), batch(4), batch(k)]
}

/// The acceptance's runs; whether every bar held.
fn accept(scratch: &Path) -> Result<bool> {
    let dot = dot_product(37, 111)?;
    println!("O*_B by the dot product at n_mo 37, n_aux 111: {dot:.1e} of |Λ||B||t|");

    let reference = converge(&with_hessian(Spec::nevpt2(1), None, 0), scratch)?;
    println!(
        "today's run: {:.1} s, {}",
        reference.seconds,
        reference.dir.display()
    );
    let today = Today::new(&reference)?;
    let state = Arc::new(State::new(&reference, None)?);
    let k = state.q.k();
    // Once untimed: the kernels' and the BLAS's first use.
    make(&state, Width::Batch(k))?;
    let mut rows = measure("H₂CO, PC, one root", &state, &today, &widths(k))?;
    // Every part is bilinear under PC, so a whole turned frame gives the
    // same Cartesian parts: Q's path through the walk, and an uneven cut.
    let turned = Arc::new(State::new(&reference, Some(&frame(k, k)))?);
    rows.extend(measure(
        "H₂CO, PC, a turned frame",
        &turned,
        &today,
        &[Width::Batch(5)],
    )?);
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    let good = |e: f64, bar: f64| e <= bar;
    Ok(good(dot, DOT_BAR) && rows.iter().all(|r| r.error.is_some_and(|e| good(e, BAR))))
}

/// The costs at a larger size: the same molecule in cc-pVTZ, #7906's
/// baseline case.
fn size(scratch: &Path) -> Result<bool> {
    let mut spec = Spec::nevpt2(1);
    spec.name = "nevpt2_tz".into();
    spec.basis = "cc-pvtz".into();
    spec.aux = "cc-pvtz-jkfit".into();
    let reference = converge(&with_hessian(spec, None, 0), scratch)?;
    println!(
        "today's run: {:.1} s, {}",
        reference.seconds,
        reference.dir.display()
    );
    let today = Today::new(&reference)?;
    let state = Arc::new(State::new(&reference, None)?);
    let k = state.q.k();
    let rows = measure("H₂CO cc-pVTZ, PC, one root", &state, &today, &widths(k))?;
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    Ok(rows.iter().all(|r| r.error.is_some_and(|e| e <= BAR)))
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let larger = args.first().is_some_and(|a| a == "--size");
    if larger {
        args.remove(0);
    }
    let scratch = match &args[..] {
        [] => None,
        [flag, dir] if flag == "--scratch" => Some(PathBuf::from(dir)),
        _ => {
            eprintln!("usage: directions [--size] [--scratch <dir>]");
            std::process::exit(2);
        }
    };
    let run = |scratch: &Path| match larger {
        true => size(scratch),
        false => accept(scratch),
    };
    match scratch_directory(scratch).and_then(|dir| run(&dir)) {
        Ok(true) => println!("every difference within its bar"),
        Ok(false) => {
            println!("a difference is past its bar");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
