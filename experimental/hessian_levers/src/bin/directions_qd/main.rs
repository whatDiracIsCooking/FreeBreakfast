//! The PC-QD-NEVPT2 Hessian's product a batch of directions at a time, at a
//! state average, with no stored derivative of B (#7908,
//! `directions_qd.md`).
//!
//! `directions_qd [--scratch <dir>]`: skew H₂CO, QD state 1 of three, in
//! cc-pVDZ at every width, and one direction's rerun with a partner. Exits
//! 1 past a bar. `directions_qd --size [--scratch <dir>]`: the same
//! molecule in cc-pVTZ, at one and three directions a batch.
//! `directions_qd --host`: the host loops' rate alone, with no card.
//!
//! The transform, the W pass and the rotation terms are `directions`' own.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod host_rate;
#[path = "../directions/rotation.rs"]
mod rotation;
mod state;
mod step;
#[path = "../directions/transform.rs"]
mod transform;
#[path = "../directions/walk.rs"]
mod walk;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_core::error_handling::{Error, Result};
use fb_core::primitives::max_abs;
use fb_hessian_levers::{Row, Spec, converge, provenance, scratch_directory, table};
use fb_mrpt::nevpt2::hessian::Coordinates;

use state::{State, Today};
use step::{Made, Width, make};

/// The Hessian against today's, of today's largest element.
const BAR: f64 = 1e-10;
/// max |x − y| / max |y|; a NaN is kept.
fn relative(x: &[f64], y: &[f64]) -> f64 {
    let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
    off.fold(0.0, |w: f64, d| if d <= w { w } else { d }) / max_abs(y)
}

/// The QD state every case takes.
const ROOT: usize = 1;

/// `spec` with today's Hessian of the QD state [`ROOT`] and the files its
/// parts are made from.
fn with_hessian(mut spec: Spec) -> Spec {
    spec.tables += &format!("\n[hessian]\nroot = {ROOT}\n");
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

/// The step's scopes of one name summed, those of a hundredth of a second
/// and over.
fn scopes(made: &Made) -> String {
    let mut sums: Vec<(&str, u64, f64, u64)> = Vec::new();
    for &(name, count, seconds, syncs) in &made.scopes {
        match sums.iter_mut().find(|s| s.0 == name) {
            Some(s) => *s = (name, s.1 + count, s.2 + seconds, s.3 + syncs),
            None => sums.push((name, count, seconds, syncs)),
        }
    }
    (sums.iter().filter(|s| s.2 >= 0.01))
        .map(|(name, n, s, syncs)| format!("\n    {name}: {n} closes, {s:.3} s, {syncs} syncs"))
        .collect()
}

fn stages(made: &Made) -> String {
    let s = made.seconds;
    format!(
        "tangents {:.3}, Ḃ_J and X {:.3}, product {:.3}, pairing {:.3}, walks {:.3}, rotation {:.3}",
        s.tangents, s.form, s.product, s.pairing, s.walks, s.rotation
    )
}

/// One case at each of `widths`: its rows, today's first, and the last
/// width's parts.
fn measure(
    case: &str,
    state: &Arc<State>,
    today: &Today,
    widths: &[Width],
) -> Result<(Vec<Row>, Made)> {
    let (mut rows, mut last) = (Vec::new(), None);
    for &width in widths {
        let made = make(state, width)?;
        let (hessian, parts) = replaced(today, &made, &state.q);
        let error = relative(&hessian, &today.hessian);
        println!(
            "{case}, {width:?}: the product's part {:.1e}, τκ {:.1e}, κκ {:.1e}, κ_oo {:.1e}, the \
             Hessian {error:.1e}; Λ̇'s asymmetry in O*_B {:.1e}, the least t* {:.3e} bohr\n  \
             seconds: {}{}",
            parts[0],
            parts[1],
            parts[2],
            parts[3],
            made.asymmetry,
            made.lift_step,
            stages(&made),
            scopes(&made)
        );
        let variant = match width {
            Width::Batch(b) => format!("{b} a batch"),
            _ => "today".into(),
        };
        rows.push(row(case, variant, &made, state.q.k(), error));
        last = Some(made);
    }
    let last = last.ok_or_else(|| Error::config("no width"))?;
    Ok((rows, last))
}

fn row(case: &str, variant: String, made: &Made, directions: usize, error: f64) -> Row {
    Row {
        case: case.into(),
        variant,
        device: (made.held, made.scratch),
        host: made.host,
        counts: vec![
            ("directions", directions as f64),
            ("walks", made.walks as f64),
            ("base adjoints", made.adjoints as f64),
        ],
        seconds: made.seconds.total(),
        error: Some(error),
    }
}

/// `spec` converged, and its rows at `widths`; with `partnered`, direction
/// 0's rerun too, its column against the last width's.
fn case(name: &str, spec: Spec, widths: &[Width], partnered: bool, scratch: &Path) -> Result<bool> {
    let reference = converge(&with_hessian(spec), scratch)?;
    println!(
        "today's run: {:.1} s, {}",
        reference.seconds,
        reference.dir.display()
    );
    let today = Today::new(&reference)?;
    let state = Arc::new(State::new(&reference)?);
    println!("W = {:?}", state.w);
    let (mut rows, whole) = measure(name, &state, &today, widths)?;
    if partnered {
        let made = make(&state, Width::Partnered)?;
        let error = relative(&made.hvp, &whole.hvp[..state.q.k()]);
        println!("direction 0 with its partner: {}", stages(&made));
        rows.push(row(name, "a partnered rerun".into(), &made, 1, error));
    }
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    Ok(rows.iter().all(|r| r.error.is_some_and(|e| e <= BAR)))
}

/// The acceptance's runs; whether every bar held.
fn accept(scratch: &Path) -> Result<bool> {
    let batch = Width::Batch;
    let widths = [Width::Today, batch(1), batch(3), batch(12)];
    let name = "H₂CO, PC-QD, state 1 of 3";
    case(name, Spec::nevpt2(3), &widths, true, scratch)
}

/// The costs at a larger size: the same molecule in cc-pVTZ, #7906's
/// baseline case.
fn size(scratch: &Path) -> Result<bool> {
    let mut spec = Spec::nevpt2(3);
    spec.name = "nevpt2_tz".into();
    spec.basis = "cc-pvtz".into();
    spec.aux = "cc-pvtz-jkfit".into();
    let widths = [Width::Today, Width::Batch(1), Width::Batch(3)];
    let name = "H₂CO cc-pVTZ, PC-QD, state 1 of 3";
    case(name, spec, &widths, false, scratch)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["--host"] {
        host_rate::run();
        return;
    }
    let larger = args.first().is_some_and(|a| a == "--size");
    if larger {
        args.remove(0);
    }
    let scratch = match &args[..] {
        [] => None,
        [flag, dir] if flag == "--scratch" => Some(PathBuf::from(dir)),
        _ => {
            eprintln!("usage: directions_qd [--host | [--size] [--scratch <dir>]]");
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
