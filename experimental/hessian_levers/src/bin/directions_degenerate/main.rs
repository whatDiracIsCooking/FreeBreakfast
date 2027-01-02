//! The degenerate inactive pairs' terms of the PC-NEVPT2 Hessian with no
//! stored derivative of B (#7909, `directions_degenerate.md`).
//!
//! `directions_degenerate [--scratch <dir>]`: skew H₂CO in cc-pVDZ at one
//! root and at a QD state with a weight slot, four forced pairs and seeded
//! stacks, today's function against the copy at 1, 2, 3 and 4 pairs a
//! walk. Exits 1 past the bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod step;
mod terms;
#[path = "../directions/transform.rs"]
mod transform;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_hessian_levers::{Row, Spec, converge, provenance, scratch_directory, table};

use step::{Made, State, Way, make};

/// The part against today's, of today's largest element.
const BAR: f64 = 1e-10;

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

fn row(case: &str, variant: String, made: &Made, error: Option<f64>) -> Row {
    let t = &made.terms;
    Row {
        case: case.into(),
        variant,
        device: (made.held, made.scratch),
        host: made.host,
        counts: match error {
            None => Vec::new(),
            Some(_) => vec![("products", t.products as f64), ("walks", t.walks as f64)],
        },
        seconds: made.seconds,
        error,
    }
}

/// One case: today's, then every batch width.
fn measure(case: &str, state: &Arc<State>) -> Result<Vec<Row>> {
    let today = make(state, Way::Today)?;
    println!(
        "{case}: pairs {:?}, the part's largest element {:.3e}, the energy read {:.6} Ha",
        state.pairs,
        max_abs(&today.terms.part),
        today.terms.rotation_shift
    );
    let mut rows = vec![row(case, "today".into(), &today, None)];
    for b in 1..=state.pairs.len() {
        let made = make(state, Way::Batch(b))?;
        let t = &made.terms;
        let error = relative(&t.part, &today.terms.part);
        println!(
            "{case}, {b} a walk: {error:.1e}; the largest ⟨T, O*_B(Λ̇)⟩ {:.2e}, ⟨W, Λ̇⟩ {:.2e}, \
             G {:.2e}; O*_B's symmetric form off by {:.1e}; the energy read off by {:.1e} Ha",
            t.shares[0],
            t.shares[1],
            t.shares[2],
            t.asymmetry,
            (t.rotation_shift - today.terms.rotation_shift).abs()
        );
        rows.push(row(case, format!("{b} a walk"), &made, Some(error)));
    }
    Ok(rows)
}

/// The acceptance's runs; whether every bar held.
fn accept(scratch: &Path) -> Result<bool> {
    let mut rows = Vec::new();
    for (roots, case) in [(1, "H₂CO, PC, one root"), (3, "H₂CO, PC-QD, three roots")] {
        let reference = converge(&Spec::nevpt2(roots), scratch)?;
        let m = reference.n_ao;
        // Two of virtuals that share an orbital, one apart from them, and
        // one of the core.
        let pairs = [[m - 1, m - 2], [m - 2, m - 5], [m - 7, m - 9], [4, 3]];
        let state = Arc::new(State::new(&reference, &pairs)?);
        if rows.is_empty() {
            // Once untimed: the kernels' and the BLAS's first use.
            make(&state, Way::Batch(1))?;
        }
        rows.extend(measure(case, &state)?);
    }
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    Ok(rows.iter().all(|r| r.error.is_none_or(|e| e <= BAR)))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let scratch = match &args[..] {
        [] => None,
        [flag, dir] if flag == "--scratch" => Some(PathBuf::from(dir)),
        _ => {
            eprintln!("usage: directions_degenerate [--scratch <dir>]");
            std::process::exit(2);
        }
    };
    match scratch_directory(scratch).and_then(|dir| accept(&dir)) {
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
