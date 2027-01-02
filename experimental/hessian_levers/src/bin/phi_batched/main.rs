//! NEVPT2's z^c term Φ differentiated a batch of aux rows at a time
//! (#7854, `phi_batched.md`): `phi_batched [--scratch <dir>]`, or
//! `phi_batched --round-off` for the two tangents' own round-off alone.
//!
//! Runs [`tangent::phi_tangent`] beside `fb_mrpt`'s `qd_phi_tangent` at the
//! same seeded directions, on skew H₂CO's converged CASSCF at one root and
//! three, and on a seeded B of L-RSB's orbital and CI shape with fewer
//! aux functions. Prints L-RSB's scratch by the formulas, then
//! the table. Exits 1 past the bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod step;
mod tangent;

use std::path::PathBuf;
use std::sync::Arc;

use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Layout;
use fb_hessian_levers::{
    Fit, Reference, Row, Spec, converge, fitted, mo_block, provenance, scratch_directory, table,
};
use fb_mrpt::class::Batch;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::hessian_product::{
    qd_adjoint_tangent_scratch, qd_phi_tangent_scratch, qd_sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_scratch;
use fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint_scratch;
use fb_mrpt::zc;

use step::Case;

/// Each of Λ̇, ẏ and 𝒲̇ against today's, of today's largest element.
const BAR: f64 = 1e-12;
/// L-RSB: `C₂₄H₃₆N⁺` in cc-pVDZ / cc-pVDZ-JKFIT, CAS(12,12).
const LRSB: Counts = Counts {
    aux: 2578,
    core: 87,
    act: 12,
    virt: 431,
};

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

/// A seeded `[p][r][Q]` tensor, each aux row symmetric in the pair.
fn symmetric(seed: u64, m: usize, q: usize) -> Vec<f64> {
    let mut b = seeded(seed, q * m * m);
    for p in 0..m {
        for r in 0..p {
            for l in 0..q {
                b[(p * m + r) * q + l] = b[(r * m + p) * q + l];
            }
        }
    }
    b
}

/// z: symmetric over the core–core and virtual–virtual pairs, no diagonal.
fn multipliers(seed: u64, c: &Counts) -> Vec<f64> {
    let m = c.core + c.act + c.virt;
    let v0 = c.core + c.act;
    let mut z = symmetric(seed, m, 1);
    for p in 0..m {
        for r in 0..m {
            let kept = (p < c.core && r < c.core) || (p >= v0 && r >= v0);
            z[p * m + r] *= if kept && p != r { 0.05 } else { 0.0 };
        }
    }
    z
}

/// The weights' tangent of `count` directions: seeded, summing to zero.
fn slot(seed: u64, roots: usize, count: usize) -> Vec<f64> {
    let mut w = seeded(seed, roots * count);
    for w in w.chunks_mut(roots) {
        let mean = w.iter().sum::<f64>() / roots as f64;
        w.iter_mut().for_each(|x| *x -= mean);
    }
    w
}

/// H₂CO's case over `reference`: its B, roots and weights, and three
/// directions, (Ḃ, 0), (0, u) and (Ḃ′, u′).
fn molecule(reference: &Reference, weight_slot: bool) -> Result<Case> {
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
    let counts = Counts {
        aux: q,
        core: active.n_core,
        act: active.n_act,
        virt: m - active.n_core - active.n_act,
    };
    let (roots, ny) = (active.weights.len(), active.ci.len());
    let (mut b_dot, mut c_dot) = (symmetric(11, m, q), vec![0.0; ny]);
    b_dot.extend(vec![0.0; q * m * m]);
    c_dot.extend(seeded(12, ny));
    b_dot.extend(symmetric(13, m, q));
    c_dot.extend(seeded(14, ny));
    // Four batches, the last narrower where n_aux is no multiple.
    let row = 2 * m * (counts.core + counts.act) * size_of::<f64>();
    Ok(Case {
        name: format!(
            "H₂CO, {roots} root(s), m {m}, q {q}{}",
            if weight_slot { ", ẇ" } else { "" }
        ),
        counts,
        sets: (
            StringSet::new(active.n_act, active.electrons.0)?,
            StringSet::new(active.n_act, active.electrons.1)?,
        ),
        weights: active.weights.clone(),
        vectors: active.ci.clone(),
        b,
        z: multipliers(10, &counts),
        b_dot,
        c_dot,
        w_dot: weight_slot.then(|| slot(15, roots, 3)),
        additive: false,
        tiles: vec![row * q.div_ceil(4), TILE_BYTES],
    })
}

/// [`slice`]'s case along (Ḃ, 0), (0, u) and (Ḃ, u) at fixed weights, u as
/// drawn, some 500 times the roots' norm: today's one step a direction is
/// then far under Ḃ's own, and its round-off shows.
fn long_slice(q: usize) -> Result<Case> {
    let mut case = slice(q, vec![TILE_BYTES / 16])?;
    let (bq, u) = (case.b.len(), seeded(24, case.vectors.len()));
    case.b_dot.extend(vec![0.0; bq]);
    case.b_dot.extend_from_within(..bq);
    case.c_dot = [vec![0.0; u.len()], u.clone(), u].concat();
    case.w_dot = None;
    case.additive = true;
    case.name = format!("L-RSB's shape, 2 roots, q {q}, a long u");
    Ok(case)
}

/// L-RSB's orbitals and two roots over `q` aux rows, everything seeded, one
/// direction.
fn slice(q: usize, tiles: Vec<usize>) -> Result<Case> {
    let counts = Counts { aux: q, ..LRSB };
    let m = counts.core + counts.act + counts.virt;
    let set = || StringSet::new(counts.act, counts.act / 2);
    let n_det = set()?.count().pow(2);
    // Unit roots and unit u: today's step is the least of its ratios.
    let unit = |seed: u64| {
        let mut v = seeded(seed, 2 * n_det);
        for c in v.chunks_mut(n_det) {
            let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
            c.iter_mut().for_each(|x| *x /= norm);
        }
        v
    };
    Ok(Case {
        name: format!("L-RSB's shape, 2 roots, m {m}, q {q}, ẇ"),
        counts,
        sets: (set()?, set()?),
        weights: vec![0.5; 2],
        vectors: unit(20),
        b: symmetric(21, m, q),
        z: multipliers(22, &counts),
        b_dot: symmetric(23, m, q),
        c_dot: unit(24),
        w_dot: Some(slot(25, 2, 1)),
        additive: false,
        tiles,
    })
}

/// The device scratch at L-RSB by the formulas, and what the SC-QD
/// product's becomes.
fn at_lrsb() -> Result<()> {
    let f = Functional {
        counts: LRSB,
        frozen: 0,
        electrons: 12,
        tile_bytes: TILE_BYTES,
    };
    let set = StringSet::new(12, 6)?;
    let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set)?;
    let n_det = sigma.dim(CiLayout::Full);
    let gib = |doubles: usize| doubles as f64 * 8.0 / f64::from(1 << 30);
    let today = qd_phi_tangent_scratch(&f, &sigma, 2).0;
    let batched = tangent::scratch(&f, &sigma, 2).0;
    let adjoint = zc::adjoint_scratch(&f, 2, &sigma).0;
    let adjoint_batched = zc::adjoint_batched_scratch(&f, 2, &sigma).0;
    let a = sc_effective_hamiltonian_adjoint_scratch(&LRSB, Batch::Budget)?;
    let h = sc_effective_hamiltonian_hvp_scratch(&LRSB, Batch::Budget)?;
    let body = qd_adjoint_tangent_scratch(&f, 2, n_det, (a.0.max(h.0), a.1.max(h.1)))?.0;
    let product = qd_sc_hessian_product_scratch(&f, &sigma, 2, 2, Batch::Budget)?.0;
    let head = product - body.max(today);
    println!("L-RSB, 2 roots of {n_det} determinants, device scratch in GiB by the formulas:");
    for (what, doubles) in [
        ("one n_aux n_mo² array", LRSB.aux * 530 * 530),
        ("Φ's tangent today", today),
        ("Φ's tangent batched", batched),
        ("Φ's adjoint at the point today", adjoint),
        ("Φ's adjoint at the point batched", adjoint_batched),
        ("the body's tangent (builders and walks)", body),
        ("the SC-QD product's head, 2 sets", head),
        ("the SC-QD product today", product),
        (
            "  with the tangent batched alone",
            head + body.max(batched).max(adjoint),
        ),
        (
            "  with the adjoint at the point too",
            head + body.max(batched).max(adjoint_batched),
        ),
        ("the sigma's scratch", sigma.scratch_len(CiLayout::Full)),
    ] {
        println!("  {what}: {:.3}", gib(doubles));
    }
    let (mine, once) = tangent::flops(&f);
    println!(
        "  flops over B a direction: {:.3e} today, {mine:.3e} batched, and {once:.3e} a call; {} batches",
        step::today_flops(&f),
        LRSB.aux.div_ceil(tangent::width(&f))
    );
    Ok(())
}

fn run(scratch: Option<PathBuf>) -> Result<bool> {
    at_lrsb()?;
    let scratch = scratch_directory(scratch)?;
    let mut rows: Vec<Row> = Vec::new();
    for roots in [1, 3] {
        let reference = converge(&Spec::nevpt2(roots), &scratch)?;
        for weight_slot in [false, true] {
            rows.extend(step::measure(molecule(&reference, weight_slot)?)?);
        }
    }
    // What fits the default cap of a 10 GiB card beside today's scratch.
    for q in [150, 300] {
        rows.extend(step::measure(slice(q, vec![TILE_BYTES / 4, TILE_BYTES])?)?);
    }
    println!("\n{}\n\n{}", provenance()?, table(&rows));
    // A NaN is past the bar.
    Ok(rows.iter().all(|r| r.error.is_none_or(|e| e <= BAR)))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let scratch = match (args.next().as_deref(), args.next()) {
        (None, _) => None,
        (Some("--round-off"), None) => {
            if let Err(e) = long_slice(50).and_then(step::measure) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            return;
        }
        (Some("--scratch"), Some(dir)) => Some(PathBuf::from(dir)),
        _ => {
            eprintln!("usage: phi_batched [--scratch <dir> | --round-off]");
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
