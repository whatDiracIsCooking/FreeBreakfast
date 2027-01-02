//! Srsi's share of PC-QD-NEVPT2's Hessian-vector product over several
//! directions at once (#7856, `pc_walk.md`): `pc_walk [--scratch <dir>]`.
//!
//! Runs [`walk::walk`] at b = 1, 2, 4 and 8 directions beside b calls of
//! `fb_mrpt`'s `class_couplings_hvp_at`, on skew H₂CO in cc-pVTZ at its
//! converged three-root CAS(4,3), ket 1 with its two bras, along seeded
//! directions of h, B and the CI vectors. Prints the table. Exits 1 past
//! the bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    clippy::too_many_arguments,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod step;
mod walk;

use std::path::PathBuf;
use std::sync::Arc;

use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_hessian_levers::{
    Fit, Reference, Spec, converge, fitted, mo_block, provenance, scratch_directory, table,
};
use fb_mrpt::integrals::Counts;

use step::Case;

/// Every bar against today's, of today's largest element of that bar.
const BAR: f64 = 1e-12;
const DIRECTIONS: usize = 8;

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

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// A seeded `[p][r][Q]` tensor of `of`'s norm, symmetric in the pair.
fn symmetric(seed: u64, m: usize, of: &[f64]) -> Vec<f64> {
    let q = of.len() / (m * m);
    let mut b = seeded(seed, of.len());
    for p in 0..m {
        for r in 0..p {
            for l in 0..q {
                b[(p * m + r) * q + l] = b[(r * m + p) * q + l];
            }
        }
    }
    let scale = norm(of) / norm(&b);
    b.iter_mut().for_each(|x| *x *= scale);
    b
}

/// `Cᵀ h C`, `c` a row an orbital.
fn in_orbitals(h: &[f64], c: &[f64], n: usize) -> Vec<f64> {
    let rows: Vec<&[f64]> = c.chunks(n).collect();
    let mut out = Vec::with_capacity(rows.len().pow(2));
    for p in &rows {
        let half: Vec<f64> = (0..n)
            .map(|k| (0..n).map(|l| p[l] * h[l * n + k]).sum())
            .collect();
        out.extend(
            rows.iter()
                .map(|r| r.iter().zip(&half).map(|(x, y)| x * y).sum::<f64>()),
        );
    }
    out
}

fn case(reference: &Reference) -> Result<Case> {
    let active = reference.active.as_ref().expect("a CASSCF ran");
    let fit = Arc::new(Fit::new(reference));
    let rows = fitted(&fit)?;
    let (m, q) = (active.c.len() / reference.n_ao, fit.dims.n_aux);
    let by_row = mo_block(&fit, &rows, &active.c, &active.c);
    let mut b = vec![0.0; q * m * m];
    for (l, row) in by_row.chunks(m * m).enumerate() {
        for (pr, &v) in row.iter().enumerate() {
            b[pr * q + l] = v;
        }
    }
    let h = in_orbitals(&reference.core_hamiltonian(), &active.c, reference.n_ao);
    let roots = active.weights.len();
    let (mut h_dot, mut b_dot, mut c_dot) = (Vec::new(), Vec::new(), Vec::new());
    for x in 0..DIRECTIONS as u64 {
        h_dot.extend(symmetric(100 + x, m, &h));
        b_dot.extend(symmetric(200 + x, m, &b));
        let mut c = seeded(300 + x, active.ci.len());
        for c in c.chunks_mut(active.ci.len() / roots) {
            let scale = 1.0 / norm(c);
            c.iter_mut().for_each(|x| *x *= scale);
        }
        c_dot.extend(c);
    }
    // A projector u uᵀ, as a state's weights are.
    let u = [0.48, 0.8, 0.36];
    Ok(Case {
        counts: Counts {
            aux: q,
            core: active.n_core,
            act: active.n_act,
            virt: m - active.n_core - active.n_act,
        },
        sets: (
            StringSet::new(active.n_act, active.electrons.0)?,
            StringSet::new(active.n_act, active.electrons.1)?,
        ),
        weights: active.weights.clone(),
        vectors: active.ci.clone(),
        h,
        b,
        h_dot,
        b_dot,
        c_dot,
        elements: (0..9).map(|k| u[k / 3] * u[k % 3]).collect(),
        ket: 1,
    })
}

fn run(scratch: Option<PathBuf>) -> Result<bool> {
    let scratch = scratch_directory(scratch)?;
    let mut spec = Spec::nevpt2(3);
    spec.name = "pc_walk".into();
    (spec.basis, spec.aux) = ("cc-pvtz".into(), "cc-pvtz-jkfit".into());
    let case = case(&converge(&spec, &scratch)?)?;
    let rows = step::measure(case)?;
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    // A NaN is past the bar.
    Ok(rows.iter().all(|r| r.error.is_none_or(|e| e <= BAR)))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let scratch = match (args.next().as_deref(), args.next()) {
        (None, _) => None,
        (Some("--scratch"), Some(dir)) => Some(PathBuf::from(dir)),
        _ => {
            eprintln!("usage: pc_walk [--scratch <dir>]");
            std::process::exit(2);
        }
    };
    match run(scratch) {
        Ok(true) => println!("every difference within {BAR:.0e}"),
        Ok(false) => {
            println!("a difference is past {BAR:.0e}");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
