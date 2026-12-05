//! The one-electron second derivatives' store
//! (`fb_integrals_host::hessian_store`), on the skew water in cc-pVDZ and
//! cc-pVTZ (f on O) and a skew ammonia in STO-3G.
//!
//! **Its contractions against the contracted forms**, at a random
//! symmetric M: the same terms summed in another order. Each Hessian
//! entry is a sum over the `n²` entries of M meeting their pairs'
//! derivatives, so each side's rounding is at most `n u G` by the
//! random-walk estimate the central differences' bars take
//! (`one_electron_hessian.rs`), `G` the largest an entry's terms reach
//! together, and the bar is the two sides', `2 n u G`. For S and T, `G` is
//! the largest entry of the store's contraction of `|X|` with `|M|`, every
//! term positive. V's terms cancel, between a nucleus's basis-center and
//! own-motion terms and across the nuclei, by five orders here: each store
//! value meets one entry of M, weighted at most two, and reaches one
//! Hessian entry at most four times (the nucleus-nucleus block), so `G` is
//! `8 max |M| Σ |X|`.
//!
//! **Its blocks against a central difference** of the crate's own
//! derivative matrices (`one_electron_derivative`), each element apart:
//! the store contracted with the unit matrix of an element `(p, q)` is
//! that element's `3 n_atom × 3 n_atom` second derivative, and each of its
//! rows `3 A + k` along a direction v is the derivative of the matrix
//! `∂X/∂R_Ak` along v. The five-point difference at h = 1e-4 bohr, as the
//! contracted forms' own check takes; its rounding is `18 ε / 12h`, `ε`
//! each matrix element's, at most `N u G` with `N` the terms it sums and
//! `G` the largest a term reaches, so the bar is `1.5 N u G / h`. For S
//! and T, `N` is the most primitive pairs a shell pair holds and `G` the
//! largest derivative element; V's element sums each primitive pair's
//! Hermite integrals too, every `t + u + v <= 2 l + 1`, and its nuclei's
//! terms cancel, so `G` is the sum over the nuclei of each one's largest
//! element alone. The rounding, not the truncation, is what is left: the
//! error measured falls as `1 / h` from h = 1e-4 to 5e-4. The truncation, `h⁴ f⁽⁵⁾ / 30`, is left out, as the
//! contracted forms' check leaves it; the measured error prints beside the
//! bar. The difference is taken once and committed,
//! `tests/data/hessian_store_fd.json` (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"), each
//! element's packed lower triangle, the guard the derivative matrices
//! contracted with M at the undisplaced geometry, within its rounding
//! `n u G`, `G` its largest entry.
//!
//! **V's kept pairs**, on a skew water dimer stretched to 30 bohr, whose
//! map drops pairs: the Hessian from the screened store against the one
//! from every pair, within `4 max |M|` times the dropped pairs' summed
//! bound (the module's "V's kept pairs"), an estimate.

mod common;

use std::collections::BTreeMap;

use common::{
    displaced, fd, moved, random_symmetric, same_bits_on_one_and_eight_threads, skew_water,
};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

/// The seed of M.
const SEED: u64 = 0x2500;
/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The seeds of the two directions.
const DIRECTIONS: [u64; 2] = [0x2500_0001, 0x2500_0002];
/// This file's reference, `tests/data/hessian_store_fd.json`.
const TEST: &str = "hessian_store";
/// What the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: SEED,
    directions: DIRECTIONS,
};

/// The three operators.
#[derive(Clone, Copy, Debug)]
enum Op {
    S,
    T,
    V,
}

const OPS: [Op; 3] = [Op::S, Op::T, Op::V];

/// The set `name` on `m`, primitive-normalized as the pipeline does.
fn orbital(name: &str, m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_basis(name)
        .expect("a carried basis")
        .primitive_normalized()
        .place(m)
        .expect("the basis covers the molecule")
}

/// A skew ammonia, bohr.
fn skew_ammonia() -> Molecule {
    let m =
        fb_io::xyz::parse_xyz("4\n\nN 0 0 0\nH 0 0 1\nH 0 1 0\nH 1 0 0\n", 0, 1).expect("an XYZ");
    moved(
        &m,
        &[
            [0.0, 0.0, 0.1],
            [1.71, 0.33, -0.62],
            [-0.91, 1.52, -0.58],
            [-0.77, -1.49, -0.71],
        ],
    )
}

/// The cases of the difference: the molecule's key, it, and its set.
fn cases() -> [(&'static str, Molecule, &'static str); 2] {
    [
        ("water cc-pvdz", skew_water(), "cc-pvdz"),
        ("ammonia sto-3g", skew_ammonia(), "sto-3g"),
    ]
}

/// The largest magnitude of `v`.
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `op`'s store on `basis` against `charges` at `threshold`, with its
/// layout.
fn store(
    op: Op,
    basis: &BasisSet,
    charges: &[PointCharge],
    threshold: f64,
) -> (HessianLayout, Vec<f64>) {
    let layout = HessianLayout::new(basis, charges, threshold);
    let natom = charges.len();
    let x = match op {
        Op::S | Op::T => {
            let mut x = vec![0.0; layout.invariant_len()];
            if matches!(op, Op::S) {
                layout.overlap_into(basis, 0..natom, &mut x);
            } else {
                layout.kinetic_into(basis, 0..natom, &mut x);
            }
            x
        }
        Op::V => {
            let mut x = vec![0.0; layout.potential_len()];
            layout.potential_en_into(basis, charges, 0..natom, &mut x);
            x
        }
    };
    (layout, x)
}

/// `op`'s store contracted with `m`.
fn contract(op: Op, layout: &HessianLayout, x: &[f64], m: &[f64]) -> Vec<f64> {
    match op {
        Op::S | Op::T => layout.contract_invariant(x, m),
        Op::V => layout.contract_potential_en(x, m),
    }
}

/// `charges` with every nucleus's charge but `c`'s zero.
fn alone(charges: &[PointCharge], c: usize) -> Vec<PointCharge> {
    let mut one = charges.to_vec();
    for (i, q) in one.iter_mut().enumerate() {
        if i != c {
            q.charge = 0.0;
        }
    }
    one
}

/// `op`'s derivative matrices of every atom on `basis`, `3 n_atom n²`.
fn derivatives(op: Op, basis: &BasisSet, charges: &[PointCharge]) -> Vec<f64> {
    let (n, natom) = (basis.nao_sphe() as usize, charges.len());
    let mut out = vec![0.0; 3 * natom * n * n];
    match op {
        Op::S => overlap_derivative_into(basis, 0..natom, &mut out),
        Op::T => kinetic_derivative_into(basis, 0..natom, &mut out),
        Op::V => potential_en_derivative_into(basis, charges, 0..natom, &mut out),
    }
    out
}

/// `Σ_μν M_μν X_μν` of each `n × n` matrix of `x`.
fn contract_matrices(x: &[f64], m: &[f64]) -> Vec<f64> {
    x.chunks_exact(m.len())
        .map(|x| x.iter().zip(m).map(|(a, b)| a * b).sum())
        .collect()
}

/// The contractions against the contracted forms, each printed.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the store's contractions against the contracted forms"
)]
fn the_store_contracts_to_the_contracted_forms() {
    let m = skew_water();
    let charges = point_charges(&m);
    for name in ["cc-pvdz", "cc-pvtz"] {
        let basis = orbital(name, &m);
        let n = basis.nao_sphe() as usize;
        let w = random_symmetric(SEED, n);
        let w_abs: Vec<f64> = w.iter().map(|v| v.abs()).collect();
        for op in OPS {
            let (layout, x) = store(op, &basis, &charges, 0.0);
            let got = contract(op, &layout, &x, &w);
            let want = match op {
                Op::S => overlap_hessian(&basis, &w),
                Op::T => kinetic_hessian(&basis, &w),
                Op::V => potential_en_hessian(&basis, &charges, &w),
            };
            let scale = match op {
                Op::S | Op::T => {
                    let x_abs: Vec<f64> = x.iter().map(|v| v.abs()).collect();
                    max_abs(&contract(op, &layout, &x_abs, &w_abs))
                }
                Op::V => 8.0 * max_abs(&w) * x.iter().map(|v| v.abs()).sum::<f64>(),
            };
            let bar = 2.0 * n as f64 * f64::EPSILON / 2.0 * scale;
            let worst = got
                .iter()
                .zip(&want)
                .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
            println!(
                "{name} {op:?}: n {n}, max |H| {:.3e}, G {scale:.3e}, max |stored - direct| = \
                 {worst:.2e}, bar {bar:.2e}",
                max_abs(&want)
            );
            assert!(worst <= bar, "{name} {op:?}: {worst:e} > {bar:e}");
        }
    }
}

/// The blocks against the committed difference of the derivative
/// matrices, each element apart, each printed.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the store's blocks against a central difference"
)]
fn the_blocks_are_the_derivative_matrices_central_difference() {
    for (key, m, name) in cases() {
        let basis = orbital(name, &m);
        let charges = point_charges(&m);
        let n = basis.nao_sphe() as usize;
        let n3 = 3 * charges.len();
        let w = random_symmetric(SEED, n);
        let pairs = basis
            .shells()
            .iter()
            .map(|s| s.primitives().len())
            .max()
            .unwrap_or(0)
            .pow(2);
        for op in OPS {
            let what = format!("{key} {op:?}");
            let reference = fd::read(TEST, &TAKEN, &what);
            let dx = derivatives(op, &basis, &charges);
            let g = match op {
                Op::S | Op::T => max_abs(&dx),
                Op::V => (0..charges.len())
                    .map(|c| max_abs(&derivatives(op, &basis, &alone(&charges, c))))
                    .sum(),
            };
            let gradient = contract_matrices(&dx, &w);
            let guard_bar = n as f64 * f64::EPSILON / 2.0 * max_abs(&gradient);
            let moved_by = fd::guard(TEST, &reference, &gradient, guard_bar);
            let (layout, x) = store(op, &basis, &charges, 0.0);
            // V's element sums each primitive pair's Hermite integrals too,
            // every `t + u + v <= 2 l + 1` of the first derivative.
            let top = 2 * basis
                .shells()
                .iter()
                .map(|s| s.angular_momentum() as usize)
                .max()
                .unwrap_or(0)
                + 1;
            let terms = match op {
                Op::S | Op::T => pairs,
                Op::V => pairs * (top + 1) * (top + 2) * (top + 3) / 6,
            };
            let bar = 1.5 * terms as f64 * f64::EPSILON / 2.0 * g / H;
            let mut worst = 0.0_f64;
            let mut e = vec![0.0; n * n];
            let mut at = 0;
            for p in 0..n {
                for q in 0..=p {
                    let half = if p == q { 1.0 } else { 0.5 };
                    e[p + n * q] = half;
                    e[q + n * p] = half;
                    let h = contract(op, &layout, &x, &e);
                    e[p + n * q] = 0.0;
                    e[q + n * p] = 0.0;
                    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
                        let v = fd::direction(seed, n3);
                        for r in 0..n3 {
                            let hv: f64 = (0..n3).map(|c| h[r * n3 + c] * v[c]).sum();
                            worst = worst.max((hv - want[at * n3 + r]).abs());
                        }
                    }
                    at += 1;
                }
            }
            println!(
                "{what}: n {n}, guard moved {moved_by:.2e} of {guard_bar:.2e}, max |dX| {g:.3e}, \
                 max |H v - five-point| = {worst:.2e}, bar {bar:.2e}"
            );
            assert!(worst <= bar, "{what}: {worst:e} > {bar:e}");
        }
    }
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each case and operator, the derivative
/// matrices contracted with M, the guard, and the five-point difference of
/// the matrices along each direction, each element's `(p >= q)` rows
/// `3 A + k`, element after element, written to
/// `tests/data/hessian_store_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1`; otherwise it returns at once.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: writes its references only under FB_WRITE_FD_REFERENCES=1, never interpreted"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let mut out = BTreeMap::new();
    for (key, m, name) in cases() {
        let n = orbital(name, &m).nao_sphe() as usize;
        let n3 = 3 * m.atoms().len();
        let w = random_symmetric(SEED, n);
        for op in OPS {
            let dx = |by: f64, v: &[f64]| {
                let m = displaced(&m, by, v);
                derivatives(op, &orbital(name, &m), &point_charges(&m))
            };
            let difference = DIRECTIONS
                .iter()
                .map(|&seed| {
                    let v = fd::direction(seed, n3);
                    let (plus, minus) = (dx(H, &v), dx(-H, &v));
                    let (plus2, minus2) = (dx(2.0 * H, &v), dx(-2.0 * H, &v));
                    let mut d = Vec::with_capacity(n * (n + 1) / 2 * n3);
                    for p in 0..n {
                        for q in 0..=p {
                            for r in 0..n3 {
                                let i = r * n * n + p + n * q;
                                d.push(
                                    (8.0 * (plus[i] - minus[i]) - (plus2[i] - minus2[i]))
                                        / (12.0 * H),
                                );
                            }
                        }
                    }
                    d
                })
                .collect();
            out.insert(
                format!("{key} {op:?}"),
                fd::Case {
                    value: contract_matrices(&dx(0.0, &vec![0.0; n3]), &w),
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &out);
}

/// V's map on the stretched dimer, printed with its counts.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): V's map on a stretched water dimer"
)]
fn the_map_moves_the_hessian_by_at_most_its_dropped_bound() {
    let water = skew_water();
    let mut at: Vec<[f64; 3]> = water
        .atoms()
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    at.extend(
        at.clone()
            .iter()
            .map(|p| [p[0] + 1.3, p[1] - 0.7, p[2] + 30.0]),
    );
    let dimer = fb_io::xyz::parse_xyz(
        "6\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\nO 0 0 9\nH 0 0 10\nH 0 1 9\n",
        0,
        1,
    )
    .expect("an XYZ");
    let dimer = moved(&dimer, &at);
    let basis = orbital("cc-pvdz", &dimer);
    let charges = point_charges(&dimer);
    let w = random_symmetric(SEED, basis.nao_sphe() as usize);
    let (screened, xs) = store(Op::V, &basis, &charges, POTENTIAL_PAIR_BOUND);
    let (every, xe) = store(Op::V, &basis, &charges, 0.0);
    assert_eq!(every.kept_pairs(), every.pairs(), "zero keeps every pair");
    assert!(
        screened.kept_pairs() < screened.pairs(),
        "the map drops pairs"
    );
    let got = screened.contract_potential_en(&xs, &w);
    let want = every.contract_potential_en(&xe, &w);
    let bar = 4.0 * max_abs(&w) * screened.dropped_bound();
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
    println!(
        "stretched water dimer: V keeps {} of {} pairs, {} of {} values, dropped bound {:.3e}, \
         max |screened - every| = {worst:.2e}, bar {bar:.2e}",
        screened.kept_pairs(),
        screened.pairs(),
        screened.potential_len(),
        every.potential_len(),
        screened.dropped_bound()
    );
    assert!(worst <= bar, "{worst:e} > {bar:e}");
}

/// The store and its contractions carry the same bits on one thread as on
/// eight: each pair's block is its own primitives', and the contractions
/// fold each atom's pairs in the atoms' order.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the store on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let m = skew_water();
    let basis = orbital("cc-pvdz", &m);
    let charges = point_charges(&m);
    let w = random_symmetric(SEED, basis.nao_sphe() as usize);
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut all = Vec::new();
        for op in OPS {
            let (layout, x) = store(op, &basis, &charges, POTENTIAL_PAIR_BOUND);
            all.extend(contract(op, &layout, &x, &w));
            all.extend(x);
        }
        all
    }));
}
