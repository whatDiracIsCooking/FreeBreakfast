//! Solves a contracted class: its metric, its cut, its eigenbasis over a K, and a batch's finish.
//!
//! # The solve
//!
//! Each class takes two quadratic forms of a slab row `x_t` (and of its
//! one-body row `h1_t`) over the same matrices, `N_t = x_tᵀ S x_t` and
//! `H_t = x_tᵀ K x_t`, and its energy is
//! `E_t = −c b_tᵀ (K + Δ_t S)⁺ b_t` with `b_t = S x_t + S₁ h1_t`. S, K and
//! S₁ are the same for every tuple, so each class is solved once
//! (`Walk::solve_class`): S and K symmetrized, `S = V σ Vᵀ`, the cut,
//! `X = V_kept σ_kept^−½`, `K′ = Xᵀ K X = W λ Wᵀ`, `U = X W`, `T = S U`
//! and `t1 = S₁ᵀ U`. Each slab is then one einsum into that eigenbasis,
//! `y_t = Tᵀ x_t + t1ᵀ h1_t`, read back and finished on the host
//! (`finish_over`) as `E_t = −c Σ_k y_tk² / (λ_k + Δ_t)`. K is the
//! caller's: the intermediates the table names, or what it lays in their
//! place.
//!
//! **The cut** drops S's modes at or below `max(1e-13, 100 ε √d, floor)`
//! of its largest eigenvalue, `d` the class's basis size and `floor` the
//! caller's conditioning floor, 0 the round-off cut alone: there is no gap
//! test and no sign test (the C++ README's "The conditioning floor").
//! CASPT2 at an IPEA ε ≠ 0 cuts as OpenMolcas does instead, on S scaled by
//! its diagonal (`Cut::Scaled`; `docs/caspt2.md`, "IPEA").
//!
//! **Poles, not signs.** For an excited state a perturber may lie below
//! it, so `λ + Δ` may be negative, and the term is as well defined there.
//! A class is a `Numerical` error naming it when S has no positive
//! eigenvalue, or a ket meets a pole: an **intruder**, a mode whose
//! amplitude `|y_tk / (λ_k + Δ_t)|` exceeds 1, or a **denominator at
//! round-off**, `|λ + Δ|` at most `100 ε √d` of the class's largest (the
//! C++ README's "Poles, not signs"). Never a panic.
//!
//! | class | basis, `d` | S | K | S₁ | Δ | c |
//! |---|---|---|---|---|---|---|
//! | Sr | `(p, q, r)`, `n_act³` | `dm3[r,p,q,b,a,c]` | a16 | `dm2[r,p,q,a]` | `ε_r` | 1 |
//! | Si | `(p, q, r)`, `n_act³` | `dm3_h[r,p,q,b,a,c]` | a22 | `dm2_h[r,p,q,a]` | `−ε_i` | 1 |
//! | Sijr | `p`, `n_act` | hdm1 | a3 | | `ε_r − ε_j − ε_i` | 2 direct − exchange, `(r, i, j)` its partner |
//! | Srsi | `p`, `n_act` | dm1 | k27 | | `ε_r + ε_s − ε_i` | 2 direct − exchange |
//! | Srs | `(p, q)`, `n_act²` | `rm2[p,q,b,a]` | a7 | | `ε_r + ε_s` | ½ |
//! | Sij | `(p, q)`, `n_act²` | hdm2 | a9 | | `−ε_i − ε_j` | ½ |
//! | Sir | `(p, q) ⊕ (p, q)`, `2 n_act²` | the blocks below | the blocks below | `[2 dm1[q,p]; −dm1[q,p]]` | `ε_r − ε_i` | 1 |
//!
//! Sir's basis is its two spin couplings, `(x, p, q)` with `x` the block:
//! `S₁₁ = 2 dm2[q,p,a,b]`, `S₁₂ = S₂₁ = −dm2[q,p,a,b]`,
//! `S₂₂ = 2 δ_pa dm1[q,b] − dm2[q,b,a,p] + δ_ab dm1[q,p]`; `K₁₁ = 2 a12`,
//! `K₁₂ = K₂₁ = −a12`, `K₂₂ = a13`; each block placed by a permute. The
//! C++ wrote them as `"xy,qpab->xpqyab"` over a 2 × 2 coefficient matrix;
//! the elements are the same.

use fb_core::error_handling::{Error, Result};

use crate::class::Class;
#[cfg(test)]
use crate::class::{sizes, tuples};
#[cfg(test)]
use crate::integrals::Counts;
use crate::intermediates::Intermediate;

pub(crate) mod adjoint;
mod coupling;
mod entry;
mod finish;
mod heff;
mod pass;
mod plan;
mod poles;
mod sijrs;
mod solve;
mod walk;

pub(crate) use self::coupling::coupling;
pub(crate) use self::entry::{intermediate, make_all, transition_matrices, without_overlap};
pub(crate) use self::finish::{couple, finish, finish_over, finish_shifted};
pub use self::heff::heff;
pub(crate) use self::pass::{Amplitudes, Ket, Pass, Spans, Totals, answer, h1e_v_dims};
pub(crate) use self::plan::{Plan, plan, step, walks_scratch};
pub(crate) use self::poles::Poles;
pub(crate) use self::sijrs::{sijrs, sijrs_nearest, sijrs_scratch};
pub use self::solve::NULL_MODES;
pub(crate) use self::solve::{Modes, Sides, regroup_scratch};
pub(crate) use self::walk::{Solved, Walk, u_at};

/// The cut's floor, relative to S's largest eigenvalue: the C++'s
/// `kPcTau`.
const TAU: f64 = 1e-13;
/// The cut's multiple of the eigenvalues' round-off `ε √d`, and the
/// denominators' at a pole: the C++'s `kPcNoise`.
const NOISE: f64 = 100.0;

/// The cut (the module's "The cut") of a basis of `d` at `floor`,
/// relative to S's largest eigenvalue: `max(1e-13, 100 ε √d, floor)`.
pub(crate) fn relative_cut(d: usize, floor: f64) -> f64 {
    TAU.max(NOISE * f64::EPSILON * (d as f64).sqrt()).max(floor)
}

/// OpenMolcas's `ThrsHN`: a function whose S_PP is at or below it is
/// dropped before the scaled cut.
const THRSHN: f64 = 1e-10;
/// OpenMolcas's `ThrsHS`: the scaled metric's eigenvalues at or below it
/// are cut.
const THRSHS: f64 = 1e-8;

/// How a solve cuts S (the module's "The cut").
#[derive(Clone, Copy, Debug)]
pub(crate) enum Cut<'a> {
    /// PC's, at the caller's floor.
    Relative(f64),
    /// PC's at the floor over the functions the slice marks 1 alone:
    /// those it marks 0, which S couples to none of them, have rows of
    /// exactly 0 in U.
    Projected(f64, &'a [f64]),
    /// OpenMolcas's (`sbdiag_ser.F90`, CASPT2's at IPEA ≠ 0): S scaled
    /// to `D^−½ S D^−½`, `D_p = m_p S_pp` with `m` the slice (each
    /// function's multiplicity in an over-complete basis, so the scaled
    /// spectrum is that of the distinct functions), a function with
    /// `D_p ≤ 1e-10` scaled by 0, the scaled eigenvalues at or below
    /// 1e-8 cut; at a multiplicity of 0 a function is projected out.
    Scaled(&'a [f64]),
}

/// One class's PC answer for one state.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergy {
    /// The class's correlation energy, hartree.
    pub energy: f64,
    /// S's modes the cut drops: `d − m`.
    pub dropped: usize,
    /// The largest dropped eigenvalue of S over its largest, 0 with none
    /// dropped.
    pub cut: f64,
    /// The smallest kept eigenvalue of S over its largest.
    pub kept: f64,
    /// U, the eigenbasis of K over S's kept range, `d × m`
    /// column-major: `K U = S U diag(λ)`, `Uᵀ S U = 1`. Empty for Sijrs,
    /// from a walk backwards (`nevpt2::pc_adjoint`), whose U stays on the
    /// device (a reported walk's is its [`Held`](crate::nevpt2::pc_adjoint::Held)'s),
    /// and from a walk that read U into a caller's span (the `_into` forms
    /// of [`crate::nevpt2::qd`] and [`crate::nevpt2::nac`]).
    pub u: Vec<f64>,
    /// The amplitudes `g_tk = y_tk / (λ_k + Δ_t)`, `m` a tuple, the
    /// tuples in the module's order. Empty for Sijrs.
    pub g: Vec<f64>,
}

impl ClassEnergy {
    /// A class with no perturber.
    pub(crate) fn none() -> Self {
        Self {
            energy: 0.0,
            dropped: 0,
            cut: 0.0,
            kept: 0.0,
            u: Vec::new(),
            g: Vec::new(),
        }
    }
}

/// The eight classes of one state and their total.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergies {
    /// Each class's, in [`Class::ALL`]'s order.
    pub classes: [ClassEnergy; 8],
    /// `Σ` of the classes' energies: the PC-NEVPT2 correlation energy,
    /// hartree.
    pub total: f64,
}

/// The intermediates a class's S, K and S₁ are, or are built from, in
/// order.
pub(crate) fn matrices(class: Class) -> &'static [Intermediate] {
    use Intermediate as I;
    match class {
        Class::Sr => &[I::A16],
        Class::Si => &[I::A22, I::Dm3H, I::Dm2H],
        Class::Sijr => &[I::Hdm1, I::A3],
        Class::Srsi => &[I::K27],
        Class::Srs => &[I::Rm2, I::Rm3, I::A7],
        Class::Sij => &[I::Dm2b, I::Hdm2, I::Hdm3, I::A9],
        Class::Sir => &[I::A12, I::A13],
        Class::Sijrs => &[],
    }
}

/// `x` as the BLAS's 32-bit dispatch takes it.
///
/// # Errors
/// `InvalidConfig` naming the class past it.
pub(crate) fn dispatch(class: Class, x: usize) -> Result<i32> {
    // Not `blas_extent`, whose refusal is `Unsupported`.
    i32::try_from(x).map_err(|_| {
        Error::config(format!(
            "nevpt2 PC {class:?}: a basis of {x} is past the BLAS's 32-bit dispatch"
        ))
    })
}

/// Srs's metric, `S[pq, ab] = rm2[p, q, b, a]`.
const SRS_METRIC: &str = "pqba->pqab";
/// Sr's and Si's metric over their three-index RDM, and S₁ over their
/// two-index one.
pub(crate) const S3_METRIC: &str = "rpqbac->pqrabc";
pub(crate) const S3_ONE_BODY: &str = "rpqa->pqra";
/// Sir's `S₂₂`'s three rows, each its scale, over (δ, dm1), dm2 and
/// (δ, dm1).
pub(crate) const SIR_S22: [(&str, f64); 3] = [
    ("pa,qb->pqab", 2.0),
    ("qbap->pqab", -1.0),
    ("ab,qp->pqab", 1.0),
];

#[cfg(test)]
mod tests {
    use super::{Class, Counts, Poles, couple, finish_over, sizes, tuples};

    /// The coupling summed inside the ket's walk is the one a
    /// transition entry's walk sums against the ket's held amplitudes
    /// (`couple`), at 1e-12 relative, for every class with tuples: Sijr's
    /// and Srsi's partner amplitudes formed from the ket's own rows and
    /// Srsi's exchange rows, which the held ones were.
    #[test]
    fn a_coupling_in_the_kets_walk_is_the_one_against_its_held_amplitudes() {
        let counts = Counts {
            aux: 0,
            core: 3,
            act: 2,
            virt: 2,
        };
        let (nc, nv) = (counts.core, counts.virt);
        let (ec, ev) = ([-1.3, -0.6, -0.2], [0.3, 0.9]);
        let lambda = [0.45, 0.7, 1.8];
        let m = lambda.len();
        let value = |k: usize, salt: f64| ((k as f64 + 1.0) * salt).sin() * 1e-2;
        for class in Class::ALL.into_iter().filter(|&c| c != Class::Sijrs) {
            let extent = sizes(class, &counts).1;
            let rows = tuples(class, &counts, extent) * m;
            let mut y: Vec<f64> = (0..rows).map(|k| value(k, 0.37)).collect();
            if class == Class::Srsi {
                // The exchange rows: at (r, s, i), the direct row of (s, r, i).
                let exchange: Vec<f64> = (0..rows)
                    .map(|at| {
                        let (t, k) = (at / m, at % m);
                        let (r, s, i) = (t / (nv * nc), (t / nc) % nv, t % nc);
                        y[((s * nv + r) * nc + i) * m + k]
                    })
                    .collect();
                y.extend(exchange);
            }
            let bra: Vec<f64> = (0..rows).map(|k| value(k, 0.91)).collect();
            let at = (0, extent);
            let e = (&ec[..], &ev[..]);
            let (mut energy, mut g, mut poles) = (0.0, Vec::new(), Poles::new());
            let mut push = |_: usize, _: usize, v: f64| g.push(v);
            let mut coupled = 0.0;
            let with = Some((&bra[..], &mut coupled));
            finish_over(
                &counts,
                e,
                class,
                at,
                &y,
                &lambda,
                &mut energy,
                Some(&mut push),
                with,
                &mut poles,
            );
            let want = couple(&counts, class, at, &bra, m, &g);
            assert!(
                (coupled - want).abs() <= 1e-12 * want.abs(),
                "{class:?}: {coupled:e} in the walk against {want:e}"
            );
        }
    }

    /// PC's smallest denominator: the poles' nearest
    /// after the finish equals a host recomputation of `min |λ_k + Δ_t|`
    /// over every tuple and kept mode, at 1e-12 relative, of Sir (Δ =
    /// ε_r − ε_i) and Sijr (Δ = ε_r − ε_j − ε_i, every ordered pair), some
    /// denominators negative; a NaN one is kept.
    #[test]
    fn the_smallest_denominator_is_the_poles_nearest() {
        let counts = Counts {
            aux: 0,
            core: 3,
            act: 2,
            virt: 2,
        };
        let (ec, ev) = ([-1.3, -0.6, -0.2], [0.3, 0.9]);
        let lambda = [-0.45, 0.2, 0.8, 1.7];
        let m = lambda.len();
        for (class, tuples) in [(Class::Sir, 2 * 3), (Class::Sijr, 2 * 3 * 3)] {
            let y: Vec<f64> = (0..tuples * m).map(|t| 1e-3 * (t as f64 + 1.0)).collect();
            let (mut energy, mut g, mut poles) = (0.0, Vec::new(), Poles::new());
            let at = (0, counts.virt);
            let (e, l) = ((&ec[..], &ev[..]), &lambda[..]);
            let mut push = |_: usize, _: usize, v: f64| g.push(v);
            finish_over(
                &counts,
                e,
                class,
                at,
                &y,
                l,
                &mut energy,
                Some(&mut push),
                None,
                &mut poles,
            );
            let mut want = f64::INFINITY;
            for e_r in ev {
                for (j, e_j) in ec.iter().enumerate() {
                    for e_i in ec {
                        let delta = match class {
                            Class::Sir if j == 0 => e_r - e_i,
                            Class::Sir => continue,
                            _ => e_r - e_j - e_i,
                        };
                        for l in lambda {
                            want = want.min((l + delta).abs());
                        }
                    }
                }
            }
            let got = poles.nearest();
            assert!(
                (got - want).abs() < 1e-12 * want,
                "{class:?} {got} against {want}"
            );
        }
        let mut poles = Poles::new();
        assert_eq!(poles.nearest(), f64::INFINITY);
        poles.add(f64::NAN, 0.0);
        poles.add(0.5, 0.1);
        assert!(poles.nearest().is_nan());
    }

    /// `test_frame.py`'s pole case: a ket whose mode 0 has a numerator of
    /// zero (one tuple's at 1e-17, round-off), that mode's `λ_0 + Δ_t`
    /// exactly zero at some tuple, of Sir and of Sijr (both orders of its
    /// pair at the pole): a state's own poles refuse it, the uniform walk's
    /// pass it, and its coupling to a live bra is the one with mode 0
    /// removed, at 1e-13 relative.
    #[test]
    fn a_dead_mode_on_a_kets_pole_is_skipped_and_couples_nothing() {
        let counts = Counts {
            aux: 0,
            core: 3,
            act: 2,
            virt: 2,
        };
        let e = (&[-1.25, -0.5, -0.25][..], &[0.25, 1.0][..]);
        let dim = 12;
        // Sir's (r, i) = (0, 1), Δ = 0.75; Sijr's (0, 1, 2) and (0, 2, 1), Δ = 1.
        for (class, pole, at) in [(Class::Sir, -0.75, 1), (Class::Sijr, -1.0, 5)] {
            let lambda = [pole, 0.5, 2.0];
            let m = lambda.len();
            let rows = tuples(class, &counts, counts.virt);
            let value = |k: usize, salt: f64| ((k as f64 + 1.0) * salt).sin() * 1e-2;
            let mut ket: Vec<f64> = (0..rows * m).map(|k| value(k, 0.37)).collect();
            for t in 0..rows {
                ket[t * m] = 0.0;
            }
            ket[at * m] = 1e-17;
            let bra: Vec<f64> = (0..rows * m).map(|k| value(k, 0.91)).collect();
            let walk = |y: &[f64], b: &[f64], l: &[f64], poles: &mut Poles| {
                let (mut energy, mut coupled) = (0.0, 0.0);
                let with = Some((b, &mut coupled));
                let span = (0, counts.virt);
                finish_over(
                    &counts,
                    e,
                    class,
                    span,
                    y,
                    l,
                    &mut energy,
                    None,
                    with,
                    poles,
                );
                coupled
            };
            let mut own = Poles::new();
            walk(&ket, &bra, &lambda, &mut own);
            assert!(own.check(class, dim).is_err(), "{class:?}: not refused");
            let mut uniform = Poles::uniform(dim);
            let got = walk(&ket, &bra, &lambda, &mut uniform);
            uniform
                .check(class, dim)
                .unwrap_or_else(|e| panic!("{class:?}: refused, {e}"));
            let drop =
                |y: &[f64]| -> Vec<f64> { y.chunks(m).flat_map(|row| row[1..].to_vec()).collect() };
            let want = walk(&drop(&ket), &drop(&bra), &lambda[1..], &mut Poles::new());
            assert!(
                (got - want).abs() <= 1e-13 * want.abs(),
                "{class:?}: {got:e} with the skip against {want:e} without the mode"
            );
        }
    }
}
