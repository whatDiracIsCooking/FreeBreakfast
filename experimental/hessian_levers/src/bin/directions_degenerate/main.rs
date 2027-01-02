//! The degenerate inactive pairs' terms of the PC-NEVPT2 Hessian with no
//! stored derivative of B (#7909, `directions_degenerate.md`).
//!
//! `directions_degenerate [--scratch <dir>]`: skew H₂CO in cc-pVDZ at one
//! root and at a QD state with a weight slot, four forced pairs and seeded
//! stacks, today's function against itself and against the copy at 1, 2, 3
//! and 4 pairs a walk. Exits 1 past the bar. A last case at the QD state
//! takes `pc_floor`'s default, where the product's own round-off is near
//! the bar; it is printed and holds no bar but the pairing's. `--probe`
//! looks at that case instead: one product called again at fixed inputs.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod probe;
mod step;
mod terms;
#[path = "../directions/transform.rs"]
mod transform;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_hessian_levers::{Row, Spec, converge, provenance, scratch_directory, table};

use step::{Made, State, Way, make, make_beside};

/// The part against today's, of today's largest element.
const BAR: f64 = 1e-10;
/// The pairing on one Λ̇ against ⟨Ḃ, Λ̇⟩, of the largest element: round-off.
const PAIRING_BAR: f64 = 1e-12;
/// `[hessian] pc_floor`'s default, and the floor
/// `nevpt2_pc_qd_degenerate_weight_slot_device.rs` takes at a QD state.
const DEFAULT_FLOOR: f64 = 1e-10;
const QD_FLOOR: f64 = 3e-7;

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

/// One case: today's twice, then the batch widths; whether the pairing held.
fn measure(
    case: &str,
    state: &Arc<State>,
    floor: f64,
    widths: &[usize],
) -> Result<(Vec<Row>, bool)> {
    let today = make(state, Way::Today, floor)?;
    let again = make(state, Way::Today, floor)?;
    let noise = relative(&again.terms.part, &today.terms.part);
    println!(
        "{case}: pairs {:?}, the part's largest element {:.3e}, the energy read {:.6} Ha",
        state.pairs,
        max_abs(&today.terms.part),
        today.terms.rotation_shift
    );
    println!("{case}: today's against itself {noise:.1e}");
    let mut rows = vec![
        row(case, "today".into(), &today, None),
        row(case, "today, again".into(), &again, None),
    ];
    rows[1].error = Some(noise);
    let mut held = true;
    for &b in widths {
        let made = make(state, Way::Batch(b), floor)?;
        let t = &made.terms;
        let error = relative(&t.part, &today.terms.part);
        let pairing = relative(&t.pairing, &made.direct);
        held &= pairing <= PAIRING_BAR;
        println!(
            "{case}, {b} a walk: {error:.1e}; on one Λ̇ {pairing:.1e}; the largest ⟨T, O*_B(Λ̇)⟩ {:.2e}, ⟨W, Λ̇⟩ {:.2e}, \
             G {:.2e}; O*_B's symmetric form off by {:.1e}; the energy read off by {:.1e} Ha",
            t.shares[0],
            t.shares[1],
            t.shares[2],
            t.asymmetry,
            (t.rotation_shift - today.terms.rotation_shift).abs()
        );
        rows.push(row(case, format!("{b} a walk"), &made, Some(error)));
    }
    Ok((rows, held))
}

/// The acceptance's runs; whether every bar held.
fn accept(scratch: &Path) -> Result<bool> {
    let (mut rows, mut good) = (Vec::new(), true);
    for (roots, case, floor) in [
        (1, "H₂CO, PC, one root", DEFAULT_FLOOR),
        (3, "H₂CO, PC-QD, three roots", QD_FLOOR),
    ] {
        let reference = converge(&Spec::nevpt2(roots), scratch)?;
        let m = reference.n_ao;
        // Two of virtuals that share an orbital, one apart from them, and
        // one of the core.
        let pairs = [[m - 1, m - 2], [m - 2, m - 5], [m - 7, m - 9], [4, 3]];
        let state = Arc::new(State::new(&reference, &pairs)?);
        if rows.is_empty() {
            // Once untimed: the kernels' and the BLAS's first use.
            make(&state, Way::Batch(1), floor)?;
        }
        let (got, held) = measure(case, &state, floor, &[1, 2, 3, 4])?;
        good &= held && got.iter().all(|r| r.error.is_none_or(|e| e <= BAR));
        rows.extend(got);
        if roots > 1 {
            let case = "H₂CO, PC-QD, three roots, `pc_floor` 1e-10";
            let (got, held) = measure(case, &state, DEFAULT_FLOOR, &[1])?;
            good &= held;
            rows.extend(got);
        }
    }
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    Ok(good)
}

/// Why the QD state at the default floor misses: [`probe`]'s products.
fn look(scratch: &Path) -> Result<bool> {
    println!("{}", provenance()?);
    for roots in [1, 3] {
        let reference = converge(&Spec::nevpt2(roots), scratch)?;
        let m = reference.n_ao;
        let pairs = [[m - 1, m - 2], [m - 2, m - 5], [m - 7, m - 9], [4, 3]];
        let state = Arc::new(State::new(&reference, &pairs)?);
        println!("\n{roots} root(s), floor {DEFAULT_FLOOR:e}");
        let other = make(&state, Way::Point, DEFAULT_FLOOR)?.b_mo;
        make_beside(&state, Way::Probe, DEFAULT_FLOOR, other)?;
    }
    Ok(true)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let probing = args.first().is_some_and(|a| a == "--probe");
    if probing {
        args.remove(0);
    }
    let scratch = match &args[..] {
        [] => None,
        [flag, dir] if flag == "--scratch" => Some(PathBuf::from(dir)),
        _ => {
            eprintln!("usage: directions_degenerate [--probe] [--scratch <dir>]");
            std::process::exit(2);
        }
    };
    match scratch_directory(scratch).and_then(|dir| match probing {
        true => look(&dir),
        false => accept(&dir),
    }) {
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
