//! `fb_mcscf::state_overlap` (tier 4), the port of
//! `cpp-final:test/gtest/mcscf_overlap_gpu.cpp`
//! (`docs/casscf_gradient.md`, "The overlaps of two solutions", "The
//! bars").
//!
//! - **By brute force**: at a seeded overlap of the two sides' orbitals,
//!   which is no basis's, and seeded vectors, against every determinant of
//!   the whole occupied blocks, core and all, at unequal spins and roots.
//! - **At two geometries of H₂CO**: the committed solutions at R₀ and a step
//!   along its first coordinate, orbitals and vectors, so no solve: each
//!   against itself the identity, the two orders each other's transpose, and
//!   the overlap the one the generator took.
//! - **By a difference of them**: S(R₀, R₀ ± δ) over the committed
//!   solutions along three coordinates, against PySCF's d_IJ
//!   (`casscf_nac.json`), both orders.
//! - **By every coordinate's difference**: d_IJ of this tree's coupling, both orders and every
//!   coordinate, against the committed central difference of S(R₀, R),
//!   whose displaced solutions the generator re-converged
//!   ([`writes_the_difference_references`]). The fresh solution at R₀
//!   against the committed one gives each root's phase, and is the guard.

#![expect(clippy::disallowed_macros, reason = "a test's own host arrays")]

use std::collections::BTreeMap;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_ci::strings::StringSet;
use fb_core::dense::{jacobi, matmul};
use fb_core::error_handling::{ErrorKind, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::{Seeded, fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_core_gpu::testing;
use fb_integrals_host::s_overlap::overlap_mixed;
use fb_mcscf::state_overlap::{DeterminantSpans, Solution, Space, Spans};

use crate::common::fd;
use crate::nac_device::{Kept, Reference, coupling, formaldehyde, run, skew};

/// This module, which names its reference file.
const TEST: &str = "state_overlap_device";
/// S against the brute force, the identity, the transpose and the
/// generator's own: the same sums in another order.
const EXACT: f64 = 1e-12;
/// d_IJ against the difference, of d_IJ's largest element.
const RELATIVE: f64 = 1e-5;
/// The most of that bar the difference's own error may be.
const HEADROOM: f64 = 0.1;
/// The fresh solution at R₀ against the committed one, off a signed
/// identity: two convergences at 1e-10 through the smallest gap.
const GUARD: f64 = 1e-7;
/// The coordinates whose solutions at ± the step are committed too, of
/// H₂CO SA-2: a hydrogen's x and y, and the oxygen's z.
const LIVE: [usize; 3] = [6, 7, 5];
/// What the references were taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 1e-3,
    seed: 0,
    directions: [0, 0],
};

/// A state average and the step its difference is taken at.
struct Case {
    key: &'static str,
    reference: fn() -> Reference,
    weights: &'static [f64],
    /// Bohr.
    step: f64,
}

/// H₂CO SA-2 at equal weights, whose CI and orbital solutions are
/// PySCF's own.
const EQUAL: Case = Case {
    key: "h2co_ccpvdz_sa2",
    reference: formaldehyde,
    weights: &[0.5, 0.5],
    step: TAKEN.h,
};
/// The same at unequal weights, where the roots' rotations respond.
const UNEQUAL: Case = Case {
    key: "h2co_ccpvdz_sa2_unequal",
    reference: formaldehyde,
    weights: &[0.6, 0.4],
    step: TAKEN.h,
};
/// The skew SA-3 at unequal weights, its upper gap small: a fifth of the
/// step, its third derivative being that much larger.
const SKEW: Case = Case {
    key: "h2co_skew_ccpvdz_sa3_unequal",
    reference: skew,
    weights: &[0.4, 0.4, 0.2],
    step: TAKEN.h / 5.0,
};

/// The case's average at `molecule`, from `start`'s orbitals where given,
/// with its couplings' Lagrangians or none.
fn solved(case: &Case, moved: Option<(Molecule, Vec<f64>)>) -> Kept {
    let mut reference = (case.reference)();
    reference.weights = case.weights.to_vec();
    if let Some((molecule, start)) = moved {
        (reference.molecule, reference.start) = (molecule, start);
        reference.couplings.clear();
    }
    Kept::of(run(reference, false))
}

/// A solution on the host.
struct Side<'a> {
    basis: &'a BasisSet,
    /// `n_ao × (n_core + n_act)`.
    c: &'a [f64],
    roots: &'a [f64],
}

/// The occupied orbitals and the roots of `kept`.
fn side(kept: &Kept) -> Side<'_> {
    let r = &kept.shared.reference;
    let n_ao = kept.shared.basis.nao_sphe() as usize;
    Side {
        basis: &kept.shared.basis,
        c: &kept.got.c[..n_ao * (r.n_core + r.n_act)],
        roots: &kept.got.roots,
    }
}

/// S(bra, ket) on gpu0, column-major.
fn state_overlaps(space: &Space<'_>, bra: &Side<'_>, ket: &Side<'_>) -> Vec<f64> {
    let dim = space.alpha.count() * space.beta.count();
    let roots = [bra.roots.len() / dim, ket.roots.len() / dim];
    let n_ao = [bra, ket].map(|s| s.basis.nao_sphe() as usize);
    let ledger = testing::ledger(&[0]).unwrap();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let spans = Spans::new(&mut device, &mut pinned, space, n_ao, roots);
    let budget = ledger.budget("overlaps");
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let up = |x: &[f64]| testing::upload(&budget, 0, gpu.stream(), x).unwrap();
    let held = [bra, ket].map(|s| (up(s.c), up(s.roots)));
    ledger.finish(&["overlaps"], &[vec![]]).unwrap();
    let lease = ledger.lease("overlaps");
    let on = |at: usize, basis| Solution {
        basis,
        c: part(&held[at].0, 0, held[at].0.len()),
        roots: part(&held[at].1, 0, held[at].1.len()),
    };
    let mut out = vec![f64::NAN; roots[0] * roots[1]];
    spans
        .carve(&lease)
        .state_overlaps(&gpu, space, &on(0, bra.basis), &on(1, ket.basis), &mut out)
        .unwrap();
    out
}

/// S at the orbitals' overlap `s_mo` on gpu0 into `out`, column-major.
fn determinant_overlaps(
    space: &Space<'_>,
    s_mo: &[f64],
    vectors: [&[f64]; 2],
    out: &mut [f64],
) -> Status {
    let dim = space.alpha.count() * space.beta.count();
    let ledger = testing::ledger(&[0]).unwrap();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let roots = vectors.map(|v| v.len() / dim);
    let spans = DeterminantSpans::new(&mut device, &mut pinned, space, roots);
    let budget = ledger.budget("overlaps");
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let held = vectors.map(|v| testing::upload(&budget, 0, gpu.stream(), v).unwrap());
    ledger.finish(&["overlaps"], &[vec![]]).unwrap();
    let lease = ledger.lease("overlaps");
    let [bra, ket] = &held;
    let roots = [part(bra, 0, bra.len()), part(ket, 0, ket.len())];
    spans
        .carve(&lease)
        .determinant_overlaps(&gpu, space, s_mo, roots, out)
}

/// The determinant of `rows` by `columns` of the `m`-square `s`, expanded
/// along the first row.
fn minor(s: &[f64], m: usize, rows: &[usize], columns: &[usize]) -> f64 {
    let Some((&row, rest)) = rows.split_first() else {
        return 1.0;
    };
    let mut sign = -1.0;
    (0..columns.len())
        .map(|k| {
            sign = -sign;
            let others: Vec<usize> = [&columns[..k], &columns[k + 1..]].concat();
            sign * s[row + m * columns[k]] * minor(s, m, rest, &others)
        })
        .sum()
}

/// The orbitals of each string of `set` over a core of `n_core`, the core's
/// first.
fn occupied(set: &StringSet, n_core: usize) -> Vec<Vec<usize>> {
    let active = |s: &u64| {
        let s = *s;
        (0..set.n_orbitals()).filter(move |o| s >> o & 1 == 1)
    };
    (set.strings().iter())
        .map(|s| (0..n_core).chain(active(s).map(|o| n_core + o)).collect())
        .collect()
}

/// S_IJ is the sum over every pair of determinants of the whole occupied
/// blocks' determinants, at three α and two β electrons, two bra roots and
/// three ket roots, and at one spin's strings for both; and with a core
/// orbital of the ket put where an active one is, det S_cc = 0, both the
/// overlap is refused.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_eliminated_core_is_every_determinants_overlap() {
    let (n_core, n_act) = (2, 4);
    let m = n_core + n_act;
    let mut x = Seeded::splitmix64(6760);
    // A quarter off the identity: far from orthonormal, the core invertible.
    let mut s_mo: Vec<f64> = x.uniform(m * m).iter().map(|v| 0.25 * v).collect();
    (0..m).for_each(|p| s_mo[p + m * p] += 1.0);
    for (n_alpha, n_beta) in [(3, 2), (2, 2)] {
        let alpha = StringSet::new(n_act, n_alpha).unwrap();
        let beta = StringSet::new(n_act, n_beta).unwrap();
        let space = Space {
            n_core,
            alpha: &alpha,
            beta: &beta,
        };
        let (m_alpha, m_beta) = (alpha.count(), beta.count());
        let dim = m_alpha * m_beta;
        let (bra, ket) = (x.uniform(2 * dim), x.uniform(3 * dim));
        let [a, b] = [&alpha, &beta].map(|set| {
            let strings = occupied(set, n_core);
            let of = |k: &Vec<usize>| -> Vec<f64> {
                strings.iter().map(|b| minor(&s_mo, m, b, k)).collect()
            };
            strings.iter().flat_map(of).collect::<Vec<f64>>()
        });
        let mut want = vec![0.0; 6];
        for (at, s) in want.iter_mut().enumerate() {
            let (i, j) = (at % 2, at / 2);
            for (d, e) in (0..dim).flat_map(|d| (0..dim).map(move |e| (d, e))) {
                *s += bra[i * dim + d]
                    * a[d / m_beta + m_alpha * (e / m_beta)]
                    * b[d % m_beta + m_beta * (e % m_beta)]
                    * ket[j * dim + e];
            }
        }
        let mut got = vec![f64::NAN; 6];
        determinant_overlaps(&space, &s_mo, [&bra, &ket], &mut got).unwrap();
        let off = max_abs_diff(&got, &want) / max_abs(&want);
        println!("{n_alpha}α {n_beta}β: off the determinants by {off:.1e}");
        assert!(off <= EXACT, "{got:?} against {want:?}");

        let mut swapped: Vec<f64> = vec![0.0; m * m];
        for (p, q) in [(0, 2), (1, 1), (2, 0), (3, 3), (4, 4), (5, 5)] {
            swapped[p + m * q] = 1.0;
        }
        let error = determinant_overlaps(&space, &swapped, [&bra, &ket], &mut got).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    }
}

/// The largest |S − 1|.
pub(crate) fn off_identity(s: &[f64], n: usize) -> f64 {
    let one: Vec<f64> = (0..n * n)
        .map(|at| f64::from(u8::from(at % n == at / n)))
        .collect();
    max_abs_diff(s, &one)
}

/// The key of a case's difference at twice its step.
fn doubled(case: &Case) -> String {
    format!("{}_doubled", case.key)
}

/// The key of a case's solution `by` along coordinate `x`.
fn stepped(case: &Case, x: usize, by: f64) -> String {
    let side = if by < 0.0 { "minus" } else { "plus" };
    format!("{}_{side}_{x}", case.key)
}

/// A committed solution: its orbitals, then its roots.
fn committed<'a>(value: &'a [f64], basis: &'a BasisSet, n_occ: usize) -> Side<'a> {
    let (c, roots) = value.split_at(basis.nao_sphe() as usize * n_occ);
    Side { basis, c, roots }
}

/// `molecule` with coordinate `x` moved by `by`, bohr.
fn displaced(molecule: &Molecule, x: usize, by: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    let at = &mut atoms[x / 3].position;
    *[&mut at.x, &mut at.y, &mut at.z][x % 3] += by;
    Molecule::new(atoms, 0, 1)
}

/// cc-pVDZ on `molecule`.
pub(crate) fn placed(molecule: &Molecule) -> BasisSet {
    fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(molecule)
        .unwrap()
}

/// The committed solutions of each case at R₀ and a step along its first
/// coordinate: each against itself, the two orders and the generator's S.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_geometries_overlaps_are_transposes_and_the_identity_at_one() {
    for case in [&EQUAL, &UNEQUAL, &SKEW] {
        let r = (case.reference)();
        let half = StringSet::new(r.n_act, r.electrons.0).unwrap();
        let space = Space {
            n_core: r.n_core,
            alpha: &half,
            beta: &half,
        };
        let n = case.weights.len();
        let here = fd::read(TEST, &TAKEN, case.key);
        let there = fd::read(TEST, &TAKEN, &stepped(case, 0, case.step));
        let bases = [0.0, case.step].map(|by| placed(&displaced(&r.molecule, 0, by)));
        let n_occ = r.n_core + r.n_act;
        let here = committed(&here.value, &bases[0], n_occ);
        let wanted = &there.difference[0];
        let there = committed(&there.value, &bases[1], n_occ);
        for (what, at) in [("R₀", &here), ("R₀ + δ", &there)] {
            let off = off_identity(&state_overlaps(&space, at, at), n);
            println!("{}: at {what} off the identity by {off:.1e}", case.key);
            assert!(off <= EXACT, "{}: {what} by {off:e}", case.key);
        }
        let forward = state_overlaps(&space, &here, &there);
        let back = state_overlaps(&space, &there, &here);
        let back: Vec<f64> = (0..n * n).map(|at| back[at / n + n * (at % n)]).collect();
        let (turned, off) = (
            max_abs_diff(&forward, &back),
            max_abs_diff(&forward, wanted),
        );
        println!(
            "{}: the transpose off by {turned:.1e}, the generator's by {off:.1e}",
            case.key
        );
        assert!(turned <= EXACT, "{}: {turned:e}", case.key);
        assert!(off <= EXACT, "{}: {off:e}", case.key);
    }
}

/// The central difference of S(R₀, R) over the committed solutions of H₂CO
/// SA-2 along [`LIVE`]'s coordinates, no solve, is PySCF's d_IJ in both
/// orders, bra I at R₀ and ket J displaced, up to the pair's one phase.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_overlaps_difference_is_pyscfs_coupling_along_three_coordinates() {
    let r = formaldehyde();
    let half = StringSet::new(r.n_act, r.electrons.0).unwrap();
    let space = Space {
        n_core: r.n_core,
        alpha: &half,
        beta: &half,
    };
    let (n_occ, n, h) = (r.n_core + r.n_act, EQUAL.weights.len(), EQUAL.step);
    let at_r0 = fd::read(TEST, &TAKEN, EQUAL.key);
    let basis = placed(&r.molecule);
    let here = committed(&at_r0.value, &basis, n_occ);
    let overlaps = |x: usize, by: f64| -> Vec<f64> {
        let there = fd::read(TEST, &TAKEN, &stepped(&EQUAL, x, by));
        let basis = placed(&displaced(&r.molecule, x, by));
        state_overlaps(&space, &here, &committed(&there.value, &basis, n_occ))
    };
    let slopes = LIVE.map(|x| -> Vec<f64> {
        let (plus, minus) = (overlaps(x, h), overlaps(x, -h));
        (plus.iter().zip(&minus))
            .map(|(p, m)| (p - m) / (2.0 * h))
            .collect()
    });
    // One phase for both orders: d_IJ = −d_JI is then checked too.
    let mut phase = None;
    for order in &r.couplings {
        let want = LIVE.map(|x| order.total[x]);
        let got = [0, 1, 2].map(|k| slopes[k][order.bra + n * order.ket]);
        let dot: f64 = got.iter().zip(&want).map(|(g, w)| g * w).sum();
        let sign = *phase.get_or_insert(dot.signum());
        let off = max_abs_diff(&got.map(|g| sign * g), &want);
        let bar = RELATIVE * max_abs(&order.total);
        println!(
            "({}, {}): the difference off PySCF's d_IJ by {off:.1e} (bar {bar:.1e}): {got:?}",
            order.bra, order.ket
        );
        assert!(off <= bar, "({}, {}): {off:e}", order.bra, order.ket);
    }
    assert!(phase.is_some(), "the file has the pair");
}

/// `case`'s d_IJ, both orders, at every coordinate against the committed
/// difference of S(R₀, R).
fn check_difference(case: &Case) {
    let kept = solved(case, None);
    let (s, n) = (&kept.shared, case.weights.len());
    let space = Space {
        n_core: s.reference.n_core,
        alpha: &s.alpha,
        beta: &s.beta,
    };
    let reference = fd::read(TEST, &TAKEN, case.key);
    let twice = fd::read(TEST, &TAKEN, &doubled(case)).difference;
    let n_occ = s.reference.n_core + s.reference.n_act;
    let then = committed(&reference.value, &s.basis, n_occ);
    let phases = state_overlaps(&space, &then, &side(&kept));
    // Up to each root's phase, the solution the differences were taken at.
    let phase: Vec<f64> = (0..n).map(|k| phases[k * (n + 1)].signum()).collect();
    let signed: Vec<f64> = (0..n * n).map(|at| phases[at] * phase[at / n]).collect();
    let moved = off_identity(&signed, n);
    println!("{}: off the committed solution by {moved:.1e}", case.key);
    assert!(
        moved <= GUARD,
        "{}: the solution moved by {moved:e} since the reference was taken: write it again with \
         `{}`",
        case.key,
        fd::command(TEST)
    );
    for (order, pair) in s.reference.couplings.iter().zip(&kept.got.pairs) {
        let (bra, ket) = (order.bra, order.ket);
        assert!(pair.residual <= pair.tolerance, "({bra}, {ket})'s residual");
        let (_, _, d) = coupling(s, pair);
        let sign = phase[bra] * phase[ket];
        let of = |all: &[Vec<f64>]| -> Vec<f64> {
            all.iter().map(|x| sign * x[bra + n * ket]).collect()
        };
        let (once, twice) = (of(&reference.difference), of(&twice));
        let bar = RELATIVE * max_abs(&d);
        let (off, own) = (max_abs_diff(&d, &once), max_abs_diff(&once, &twice) / 3.0);
        println!(
            "{} ({bra}, {ket}): d_IJ (max {:.3e}) off the difference by {off:.1e}, whose own \
             error is {own:.1e} (bar {bar:.1e})",
            case.key,
            max_abs(&d)
        );
        assert!(
            own <= HEADROOM * bar,
            "({bra}, {ket}): the difference's own"
        );
        assert!(off <= bar, "({bra}, {ket}): d_IJ off by {off:e}");
    }
}

/// H₂CO SA-2 at equal weights ([`check_difference`]). Slow
/// (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_coupling_is_the_overlaps_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check_difference(&EQUAL);
}

/// H₂CO SA-2 at (0.6, 0.4) ([`check_difference`]). Slow
/// (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn unequal_formaldehyde_sa2_coupling_is_the_overlaps_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check_difference(&UNEQUAL);
}

/// The skew H₂CO SA-3 at (0.4, 0.4, 0.2) ([`check_difference`]). Slow
/// (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn unequal_skew_formaldehyde_sa3_couplings_are_the_overlaps_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check_difference(&SKEW);
}

/// `c`, orthonormal at its own geometry, made so over `basis`:
/// `C (Cᵀ S C)^−½`.
pub(crate) fn carried(c: &[f64], basis: &BasisSet) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let m = c.len() / n;
    let transposed = |a: &[f64], rows: usize| -> Vec<f64> {
        let columns = a.len() / rows;
        (0..a.len())
            .map(|at| a[at / columns + rows * (at % columns)])
            .collect()
    };
    let half = matmul(&overlap_mixed(basis, basis), c, n, n, m);
    let mut gram = matmul(&transposed(c, n), &half, m, n, m);
    let mut v = vec![0.0; m * m];
    jacobi(&mut gram, &mut v, m);
    let scaled: Vec<f64> = (0..m * m)
        .map(|at| v[at] / gram[(at / m) * (m + 1)].sqrt())
        .collect();
    matmul(c, &matmul(&scaled, &transposed(&v, m), m, m, m), n, m, m)
}

/// Writes `state_overlap_device_fd.json`: of each case its solution at R₀
/// (the occupied orbitals, then the roots) and D(δ) = (S(R₀, R₀ + δ) −
/// S(R₀, R₀ − δ)) / 2δ along every coordinate, each displaced CASSCF
/// re-converged from the carried orbitals and each of its roots signed to
/// overlap its own at R₀; D(2δ), whose third off D(δ) is the difference's
/// error; the solution a step along the first coordinate, with S there; and
/// H₂CO SA-2's at ± the step along [`LIVE`]'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let mut cases = BTreeMap::new();
    for case in [&EQUAL, &UNEQUAL, &SKEW] {
        let start = std::time::Instant::now();
        let mut reference = (case.reference)();
        reference.couplings.clear();
        reference.weights = case.weights.to_vec();
        let here = Kept::of(run(reference, false));
        println!("{}: R₀ in {:.1?}", case.key, start.elapsed());
        let (s, n) = (&here.shared, case.weights.len());
        let space = Space {
            n_core: s.reference.n_core,
            alpha: &s.alpha,
            beta: &s.beta,
        };
        let at = |x: usize, by: f64| -> (Vec<f64>, Kept) {
            let molecule = displaced(&s.reference.molecule, x, by);
            let from = carried(&here.got.c, &placed(&molecule));
            let mut there = solved(case, Some((molecule, from)));
            let mut overlaps = state_overlaps(&space, &side(&here), &side(&there));
            let dim = there.got.roots.len() / n;
            for k in 0..n {
                let sign = overlaps[k * (n + 1)].signum();
                overlaps[n * k..][..n].iter_mut().for_each(|v| *v *= sign);
                let root = &mut there.got.roots[dim * k..][..dim];
                root.iter_mut().for_each(|v| *v *= sign);
            }
            (overlaps, there)
        };
        let difference = |h: f64| -> Vec<Vec<f64>> {
            (0..3 * s.reference.molecule.natoms() as usize)
                .map(|x| {
                    let (plus, minus) = (at(x, h).0, at(x, -h).0);
                    (plus.iter().zip(&minus))
                        .map(|(p, m)| (p - m) / (2.0 * h))
                        .collect()
                })
                .collect()
        };
        let value = |of: &Side<'_>| [of.c, of.roots].concat();
        let mut points = vec![(0, case.step)];
        if case.key == EQUAL.key {
            points.extend(LIVE.iter().flat_map(|&x| [(x, case.step), (x, -case.step)]));
        }
        for (x, by) in points {
            let (overlaps, there) = at(x, by);
            cases.insert(
                stepped(case, x, by),
                fd::Case {
                    value: value(&side(&there)),
                    difference: vec![overlaps],
                },
            );
        }
        cases.insert(
            doubled(case),
            fd::Case {
                value: Vec::new(),
                difference: difference(2.0 * case.step),
            },
        );
        cases.insert(
            case.key.to_owned(),
            fd::Case {
                value: value(&side(&here)),
                difference: difference(case.step),
            },
        );
        println!("{}: written in {:.1?}", case.key, start.elapsed());
    }
    fd::write(TEST, &TAKEN, &cases);
}
