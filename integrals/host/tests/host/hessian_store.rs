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
//! **The first derivatives** gathered against the matrices built
//! directly (`one_electron_derivative`, `df_metric_hessian`'s `M¹`), each
//! element: S's, T's and `M¹`'s bitwise, V's at the rounding of its three
//! parts' sum; and V's on the stretched dimer below, from the screened
//! store against every pair's, within the dropped pairs' summed bound.
//! Contracted with M, the gradient's contracted forms, `overlap_gradient`,
//! `kinetic_gradient`, `potential_en_gradient` and `metric_gradient`, at
//! `2 n u G` as the second derivatives' are, `G` the most an entry's
//! terms reach together, `2 max |M| Σ |X|`.
//!
//! **V's kept pairs**, on a skew water dimer stretched to 30 bohr, whose
//! map drops pairs: the Hessian from the screened store against the one
//! from every pair, within `4 max |M|` times the dropped pairs' summed
//! bound (the module's "V's kept pairs"), an estimate.

use crate::common;
use fb_core::testing::fast_tests;

use std::collections::BTreeMap;
use std::ops::Range;

use common::{
    displaced, fd, moved, random_symmetric, same_bits_on_one_and_eight_threads, skew_water,
};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::primitives::{max_abs, triangle_len};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::{
    metric_derivative_into, metric_first_contract, metric_first_gather, metric_first_into,
    metric_first_len,
};
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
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

/// The skew water and its copy 30 bohr off, whose V map drops pairs.
fn stretched_dimer() -> Molecule {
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
    moved(&dimer, &at)
}

/// The cases of the difference: the molecule's key, it, and its set.
fn cases() -> [(&'static str, Molecule, &'static str); 2] {
    [
        ("water cc-pvdz", skew_water(), "cc-pvdz"),
        ("ammonia sto-3g", skew_ammonia(), "sto-3g"),
    ]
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

/// `op`'s store, or the atoms `atoms`' run of it, contracted with `m`
/// into `h`.
fn contract_into(
    op: Op,
    layout: &HessianLayout,
    (x, atoms): (&[f64], Range<usize>),
    m: &[f64],
    h: &mut [f64],
) {
    match op {
        Op::S | Op::T => layout.contract_invariant(x, atoms, m, h),
        Op::V => layout.contract_potential_en(x, atoms, m, h),
    }
}

/// `op`'s whole store contracted with `m`.
fn contract(op: Op, layout: &HessianLayout, x: &[f64], m: &[f64]) -> Vec<f64> {
    // One run of every atom.
    let n3 = 3 * layout.batches(usize::MAX)[0].end;
    let mut h = vec![0.0; n3 * n3];
    contract_into(op, layout, (x, 0..n3 / 3), m, &mut h);
    h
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

/// The blocks of one case of [`cases`] against the committed difference
/// of the derivative matrices, each element apart, each printed.
fn blocks_are_the_difference((key, m, name): (&str, Molecule, &str)) {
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

/// [`blocks_are_the_difference`] on the ammonia in STO-3G.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the store's blocks against a central difference"
)]
fn the_blocks_are_the_derivative_matrices_central_difference() {
    let [_, ammonia] = cases();
    blocks_are_the_difference(ammonia);
}

/// [`blocks_are_the_difference`] on the skew water in cc-pVDZ. Slow
/// (`docs/testing.md`, "Slow cases"): the debug build's integrals over
/// that basis; `the_blocks_are_the_derivative_matrices_central_difference`
/// is its family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the store's blocks against a central difference"
)]
fn the_waters_blocks_are_the_derivative_matrices_central_difference() {
    if fast_tests() {
        return;
    }
    let [water, _] = cases();
    blocks_are_the_difference(water);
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
            // FIRST_5 summed as the committed reference was, not as fb_core::stencil sums.
            let difference = DIRECTIONS
                .iter()
                .map(|&seed| {
                    let v = fd::direction(seed, n3);
                    let (plus, minus) = (dx(H, &v), dx(-H, &v));
                    let (plus2, minus2) = (dx(2.0 * H, &v), dx(-2.0 * H, &v));
                    let mut d = Vec::with_capacity(triangle_len(n) * n3);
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
    let dimer = stretched_dimer();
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
    let got = contract(Op::V, &screened, &xs, &w);
    let want = contract(Op::V, &every, &xe, &w);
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
        let (layout, [s, _, v]) = first_stores(&basis, &charges, POTENTIAL_PAIR_BOUND);
        all.extend(layout.contract_invariant_first(&s, &w));
        all.extend(layout.contract_potential_en_first(&v, &w));
        all
    }));
}

/// The store built and contracted a run of atoms at a time, each run
/// into one run's space, against the whole store's contraction (the
/// module's "A run at a time"): the same bits, each atom folded in the
/// atoms' order whichever run holds it: an atom a run on a molecule of three
/// atoms, else runs no longer than its first two atoms' run.
fn run_at_a_time((label, m, set): (&str, Molecule, &str)) {
    let basis = orbital(set, &m);
    let charges = point_charges(&m);
    let w = random_symmetric(SEED, basis.nao_sphe() as usize);
    let natom = charges.len();
    for op in OPS {
        let (layout, x) = store(op, &basis, &charges, POTENTIAL_PAIR_BOUND);
        let whole = contract(op, &layout, &x, &w);
        let run = |atoms: Range<usize>| match op {
            Op::S | Op::T => layout.invariant_run(atoms),
            Op::V => layout.potential_run(atoms),
        };
        // The limit two atoms' runs reach, or one's past it.
        let limit = if natom > 3 { run(0..2).len() } else { 0 };
        let batches = layout.batches(limit);
        assert!(batches.len() > 1, "{label}: {batches:?}");
        let space = batches.iter().map(|b| run(b.clone()).len()).max().unwrap();
        let mut buffer = vec![f64::NAN; space];
        let mut h = vec![0.0; whole.len()];
        for atoms in &batches {
            let part = &mut buffer[..run(atoms.clone()).len()];
            match op {
                Op::S => layout.overlap_into(&basis, atoms.clone(), part),
                Op::T => layout.kinetic_into(&basis, atoms.clone(), part),
                Op::V => layout.potential_en_into(&basis, &charges, atoms.clone(), part),
            }
            assert_eq!(part, &x[run(atoms.clone())], "{label} {op:?} {atoms:?}");
            contract_into(op, &layout, (part, atoms.clone()), &w, &mut h);
        }
        assert!(
            h.iter()
                .zip(&whole)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{label} {op:?}: {batches:?}"
        );
    }
}

/// [`run_at_a_time`] on the ammonia in STO-3G.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the store a run at a time"
)]
fn a_run_at_a_time_is_the_whole_stores_contraction() {
    let [_, ammonia] = cases();
    run_at_a_time(ammonia);
}

/// [`run_at_a_time`] on the skew water. Slow (`docs/testing.md`, "Slow
/// cases"): the debug build's integrals over cc-pVDZ;
/// `a_run_at_a_time_is_the_whole_stores_contraction` is its family's
/// representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the store a run at a time"
)]
fn the_waters_run_at_a_time_is_the_whole_stores_contraction() {
    if fast_tests() {
        return;
    }
    let [water, _] = cases();
    run_at_a_time(water);
}

/// The first derivatives' store on `basis` against `charges` at
/// `threshold`, S's, T's and V's, with its layout.
fn first_stores(
    basis: &BasisSet,
    charges: &[PointCharge],
    threshold: f64,
) -> (HessianLayout, [Vec<f64>; 3]) {
    let layout = HessianLayout::new(basis, charges, threshold);
    let natom = charges.len();
    let (mut s, mut t) = (vec![0.0; layout.first_len()], vec![0.0; layout.first_len()]);
    let mut v = vec![0.0; layout.potential_first_len()];
    layout.overlap_first_into(basis, 0..natom, &mut s);
    layout.kinetic_first_into(basis, 0..natom, &mut t);
    layout.potential_en_first_into(basis, charges, 0..natom, &mut v);
    (layout, [s, t, v])
}

/// `op`'s first-derivative store gathered for the atoms `atoms`.
fn gather(op: Op, layout: &HessianLayout, x: &[f64], n: usize, atoms: Range<usize>) -> Vec<f64> {
    let mut out = vec![0.0; 3 * atoms.len() * n * n];
    match op {
        Op::S | Op::T => layout.gather_invariant(x, atoms, &mut out),
        Op::V => layout.gather_potential_en(x, atoms, &mut out),
    }
    out
}

/// The gathered first derivatives against the matrices built directly,
/// for the last atom alone and for every atom, each printed. S's and T's
/// are bitwise the same, each block the same arithmetic. V's sums its
/// three parts, the functions' and the nucleus's own, in the solid
/// harmonics where the direct build sums them in the Cartesian blocks:
/// each element is at most `3 ncart²` products of a Cartesian value and a
/// coefficient of the solid harmonics' (at most 2 in magnitude through
/// d) taken in another order on each side, so the bar is `2 · 3 ncart² ·
/// 2 u G`, `G` the largest store value, with `ncart` the basis's largest.
fn gathered_first_derivatives((key, m, set): (&str, Molecule, &str)) {
    let basis = orbital(set, &m);
    let charges = point_charges(&m);
    let (n, natom) = (basis.nao_sphe() as usize, charges.len());
    let (layout, stores) = first_stores(&basis, &charges, 0.0);
    let lmax = basis
        .shells()
        .iter()
        .map(|s| s.angular_momentum())
        .max()
        .unwrap_or(0) as usize;
    let ncart = ((lmax + 1) * (lmax + 2) / 2) as f64;
    for atoms in [natom - 1..natom, 0..natom] {
        for (op, x) in OPS.into_iter().zip(&stores) {
            let got = gather(op, &layout, x, n, atoms.clone());
            let mut want = vec![0.0; got.len()];
            match op {
                Op::S => overlap_derivative_into(&basis, atoms.clone(), &mut want),
                Op::T => kinetic_derivative_into(&basis, atoms.clone(), &mut want),
                Op::V => {
                    potential_en_derivative_into(&basis, &charges, atoms.clone(), &mut want);
                }
            }
            let worst = got
                .iter()
                .zip(&want)
                .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
            let bar = match op {
                Op::S | Op::T => 0.0,
                Op::V => 12.0 * ncart * ncart * f64::EPSILON * max_abs(x),
            };
            println!(
                "{key} {op:?} atoms {atoms:?}: max |gathered - direct| = {worst:.2e}, bar {bar:.2e}"
            );
            assert!(worst <= bar, "{key} {op:?}: {worst:e} > {bar:e}");
        }
    }
}

/// [`gathered_first_derivatives`] on the ammonia in STO-3G.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the gathered first derivatives"
)]
fn the_gathered_first_derivatives_are_the_matrices_built_directly() {
    let [_, ammonia] = cases();
    gathered_first_derivatives(ammonia);
}

/// [`gathered_first_derivatives`] on the skew water in cc-pVDZ. Slow
/// (`docs/testing.md`, "Slow cases"): the debug build's integrals over that
/// basis; `the_gathered_first_derivatives_are_the_matrices_built_directly` is its family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the gathered first derivatives"
)]
fn the_waters_gathered_first_derivatives_are_the_matrices_built_directly() {
    if fast_tests() {
        return;
    }
    let [water, _] = cases();
    gathered_first_derivatives(water);
}

/// `M¹` by shell pair, gathered, against the matrices built directly:
/// bitwise the same, each block the same arithmetic.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): M¹ by shell pair"
)]
fn the_gathered_metric_derivative_is_the_one_built_directly() {
    let m = skew_water();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .expect("a carried set")
        .primitive_normalized()
        .place(&m)
        .expect("the set covers water");
    let n = aux.nao_sphe() as usize;
    let mut store = vec![0.0; metric_first_len(&aux)];
    metric_first_into(&aux, &mut store);
    let (mut got, mut want) = (vec![0.0; 3 * n * n], vec![0.0; 3 * n * n]);
    metric_first_gather(&aux, &store, &mut got);
    metric_derivative_into(&aux, &mut want);
    println!(
        "water cc-pvdz-jkfit: M¹ store {} values of {}",
        store.len(),
        3 * n * n
    );
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// V's first derivatives on the stretched dimer, gathered from the
/// screened store against every pair's: each element a dropped pair
/// leaves out is at most its bound (the module's "The first
/// derivatives"), so the bar is the dropped bound summed, an estimate.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): V's first derivatives' map"
)]
fn the_map_moves_a_gathered_first_derivative_by_at_most_its_dropped_bound() {
    let dimer = stretched_dimer();
    let basis = orbital("cc-pvdz", &dimer);
    let charges = point_charges(&dimer);
    let n = basis.nao_sphe() as usize;
    let (screened, [_, _, xs]) = first_stores(&basis, &charges, POTENTIAL_PAIR_BOUND);
    let (every, [_, _, xe]) = first_stores(&basis, &charges, 0.0);
    assert!(
        screened.kept_pairs() < screened.pairs(),
        "the map drops pairs"
    );
    let got = gather(Op::V, &screened, &xs, n, 0..charges.len());
    let want = gather(Op::V, &every, &xe, n, 0..charges.len());
    let bar = screened.dropped_bound();
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
    println!(
        "stretched water dimer: V's first derivatives {} of {} values, max |screened - every| = \
         {worst:.2e}, bar {bar:.2e}",
        screened.potential_first_len(),
        every.potential_first_len()
    );
    assert!(worst <= bar, "{worst:e} > {bar:e}");
}

/// The first derivatives' stores contracted with a random symmetric M
/// against the contracted forms, `overlap_gradient`, `kinetic_gradient`,
/// `potential_en_gradient` and `metric_gradient` (with the aux set
/// cc-pVDZ-JKFIT), on each case of `keys` (the skew water in cc-pVDZ and
/// cc-pVTZ, the skew ammonia in STO-3G), every V pair kept, each printed. The same terms
/// summed in another order: each gradient entry is a sum over the `n²`
/// entries of M meeting their pairs' derivatives, `n` the set's functions,
/// so each side's rounding is at most `n u G` by the random-walk estimate
/// the second derivatives' contractions take, and the bar is the two
/// sides', `2 n u G`. Each store value meets one entry of M, weighted at
/// most two, and reaches an entry at most once (S's, T's and M¹'s the
/// bra's atom, negated the ket's; V's its part's atom), so `G` is
/// `2 max |M| Σ |X|` over the store.
fn first_derivatives_contract(keys: &[&str]) {
    let bar = |n: usize, m: &[f64], x: &[f64]| {
        2.0 * n as f64 * f64::EPSILON / 2.0
            * 2.0
            * max_abs(m)
            * x.iter().map(|v| v.abs()).sum::<f64>()
    };
    let check = |what: &str, got: &[f64], want: &[f64], bar: f64| {
        let worst = got
            .iter()
            .zip(want)
            .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
        println!(
            "{what}: max |g| {:.3e}, max |stored - direct| = {worst:.2e}, bar {bar:.2e}",
            max_abs(want)
        );
        assert_eq!(got.len(), want.len(), "{what}");
        assert!(worst <= bar, "{what}: {worst:e} > {bar:e}");
    };
    let cases = [
        ("water cc-pvdz", skew_water(), "cc-pvdz"),
        ("water cc-pvtz", skew_water(), "cc-pvtz"),
        ("ammonia sto-3g", skew_ammonia(), "sto-3g"),
    ];
    for (key, m, set) in cases.into_iter().filter(|c| keys.contains(&c.0)) {
        let basis = orbital(set, &m);
        let charges = point_charges(&m);
        let n = basis.nao_sphe() as usize;
        let w = random_symmetric(SEED, n);
        let (layout, [s, t, v]) = first_stores(&basis, &charges, 0.0);
        let s_got = layout.contract_invariant_first(&s, &w);
        check(
            &format!("{key} S"),
            &s_got,
            &overlap_gradient(&basis, &w),
            bar(n, &w, &s),
        );
        check(
            &format!("{key} T"),
            &layout.contract_invariant_first(&t, &w),
            &kinetic_gradient(&basis, &w),
            bar(n, &w, &t),
        );
        check(
            &format!("{key} V"),
            &layout.contract_potential_en_first(&v, &w),
            &potential_en_gradient(&basis, &charges, &w),
            bar(n, &w, &v),
        );
    }
    let m = skew_water();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .expect("a carried set")
        .primitive_normalized()
        .place(&m)
        .expect("the set covers water");
    let n = aux.nao_sphe() as usize;
    let w = random_symmetric(SEED, n);
    let mut store = vec![0.0; metric_first_len(&aux)];
    metric_first_into(&aux, &mut store);
    check(
        "water cc-pvdz-jkfit M¹",
        &metric_first_contract(&aux, &store, &w),
        &metric_gradient(&aux, &w),
        bar(n, &w, &store),
    );
}

/// [`first_derivatives_contract`] on the skew water in cc-pVDZ and the
/// ammonia in STO-3G.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-08): the first derivatives' contractions"
)]
fn the_first_derivatives_contract_to_the_gradients_contracted_forms() {
    first_derivatives_contract(&["water cc-pvdz", "ammonia sto-3g"]);
}

/// [`first_derivatives_contract`] on the skew water in cc-pVTZ. Slow
/// (`docs/testing.md`, "Slow cases"): the debug build's integrals over that
/// basis; `the_first_derivatives_contract_to_the_gradients_contracted_forms`
/// is its family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-08): the first derivatives' contractions"
)]
fn the_first_derivatives_in_cc_pvtz_contract_to_the_gradients_contracted_forms() {
    if fast_tests() {
        return;
    }
    first_derivatives_contract(&["water cc-pvtz"]);
}

/// V's first derivatives on the stretched dimer, contracted from the
/// screened store against every pair's: an element a dropped pair leaves
/// out is at most its bound, which counts the pair's weight in the
/// contraction and its elements over the nuclei, and meets one entry of
/// M, so the bar is `max |M|` times the dropped bound summed, an
/// estimate.
/// Slow (`docs/testing.md`, "Slow cases"): the debug build's first
/// derivatives of the dimer over cc-pVDZ;
/// `the_map_moves_a_gathered_first_derivative_by_at_most_its_dropped_bound`
/// is its family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-08): V's contraction's map"
)]
fn the_map_moves_a_contracted_first_derivative_by_at_most_its_dropped_bound() {
    if fast_tests() {
        return;
    }
    let dimer = stretched_dimer();
    let basis = orbital("cc-pvdz", &dimer);
    let charges = point_charges(&dimer);
    let w = random_symmetric(SEED, basis.nao_sphe() as usize);
    let (screened, [_, _, xs]) = first_stores(&basis, &charges, POTENTIAL_PAIR_BOUND);
    let (every, [_, _, xe]) = first_stores(&basis, &charges, 0.0);
    assert!(
        screened.kept_pairs() < screened.pairs(),
        "the map drops pairs"
    );
    let got = screened.contract_potential_en_first(&xs, &w);
    let want = every.contract_potential_en_first(&xe, &w);
    let bar = max_abs(&w) * screened.dropped_bound();
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
    println!(
        "stretched water dimer: V's gradient max |screened - every| = {worst:.2e}, bar {bar:.2e}"
    );
    assert!(worst <= bar, "{worst:e} > {bar:e}");
}
