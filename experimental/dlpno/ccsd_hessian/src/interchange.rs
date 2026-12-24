//! The whole Hessian without the first-order multiplier solves (#6599;
//! `../README.md`, "The CCSD Hessian", "The interchange"): [`hessian`]'s
//! matrix from three solves a coordinate and not six, the coupled-perturbed
//! equations, the Boys response and the first-order amplitudes.
//!
//! A first-order multiplier enters `H_xy` linearly, against the derivative
//! of its condition: `⟨m^y, c^{(x)}⟩ = ⟨r^y, u^x⟩`, `r^y` the right-hand side
//! it would be solved from. So with every coordinate's `t^x`, κ^x and
//! `U_vo^x` in hand
//!
//! ```text
//! H_xy = H_xy[λ^y = z_loc^y = z_vo^y = 0]
//!      + Σ_i ⟨s_i^y, t_i^x⟩ + Σ_{p strong} ⟨s_p^y, t_p^x⟩
//!      − ⟨r_loc^y, κ^x⟩ + ⟨r^y, U_vo^x⟩,
//! ```
//!
//! `s^y` [`lambda::source`]'s. Everything after it is formed at `λ^y = 0`:
//! the weak pairs' closed-form multipliers and both right-hand sides `r_loc^y`
//! and `r^y`, and `r^y` at `z_loc^y = 0` too. The weak pairs' multipliers and
//! the core-valence ones are closed forms and stay in the first term.
//! `notes/interchange.md` is the account.
//!
//! [`hessian`]: crate::hessian::hessian

use fb_core::error_handling::Result;
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_mp2_hessian::hessian::Hessian;
use fb_dlpno_mp2_hessian::relax::relax_right_hand_side;

use crate::hessian::from_columns;
use crate::hessian_vector::{Clock, Forward, HessianReference, accumulate};
use crate::lambda;
use crate::pairs_adjoint::MultipliersTangent;

/// The Hessian by interchange.
#[derive(Clone, Debug)]
pub struct InterchangedHessian {
    /// The matrix, its columns `H e_y` as `hessian`'s.
    pub hessian: Hessian,
    /// The orbital response equations solved, counted where they are
    /// (`ScfReference::solves`).
    pub orbital_solves: usize,
    /// The first-order amplitudes' updates, over all the coordinates.
    pub amplitude_updates: usize,
    /// The wall time of each stage over all the columns, seconds, in the
    /// order they ran.
    pub seconds: Vec<(&'static str, f64)>,
}

/// The Hessian of the frozen correlation energy at `reference`, a coordinate
/// at a time. Two vectors a coordinate are held for the last step, each the
/// singles, the strong pairs' doubles, `n (n − 1) / 2` rotations of the n
/// LMOs and `nvir × nocc` of the orbitals.
///
/// # Errors
///
/// As [`hessian_vector`](crate::hessian_vector::hessian_vector).
pub fn interchange(reference: &HessianReference<'_>) -> Result<InterchangedHessian> {
    let pass = reference.pass;
    let n = pass.coordinates();
    let (nmo, nocc) = (pass.scf.scf.nmo(), pass.scf.scf.occupied);
    let strong = &pass.choices.kept.strong;
    let before = pass.scf.solves();

    let mut total = Vec::with_capacity(n * n);
    let (mut amplitudes, mut rotations, mut orbitals) = <(Set, Set, Set)>::default();
    let mut amplitude_updates = 0;
    let mut seconds: Vec<(&'static str, f64)> = Vec::new();
    for y in 0..n {
        let mut clock = Clock::start();
        let mut v = vec![0.0; n];
        v[y] = 1.0;
        let forward = Forward::new(reference, &v, &mut clock)?;
        amplitude_updates += forward.amplitudes_v.iterations;

        let along = forward.along(reference);
        let source = lambda::source(&reference.reverse, &along)?;
        let weak = lambda::weak_tangent(
            &reference.reverse,
            &along,
            &pass.multipliers.weak,
            &source.t2,
        )?;
        let t_v = &forward.amplitudes_v.t;
        amplitudes.push(
            &unknowns(&t_v.t1, &t_v.t2, strong),
            &unknowns(&source.t1, &source.t2, strong),
        );
        clock.lap("multipliers");
        let still = MultipliersTangent {
            lambda: None,
            weak: &weak,
        };
        let reverse_v = forward.pairs_adjoint(reference, &along, still)?;
        clock.lap("pair stage backwards");

        let (integrals_v, orbitals_v) = (&forward.integrals_v, forward.orbitals_v());
        let (mut adjoint_v, mut right) = pass.stage_adjoint.right_hand_side(
            &pass.stage_point(),
            integrals_v,
            &orbitals_v,
            &forward.stage_v,
            reverse_v.source,
            reverse_v.paos,
            &reverse_v.fock,
        )?;
        clock.lap("orbital stage backwards");
        let (crude_v, crude_right) =
            pass.crude
                .right_hand_side(&pass.crude_point(), integrals_v, &orbitals_v)?;
        accumulate(&mut adjoint_v, &crude_v.adjoint);
        add(&mut right, 1.0, &crude_right);
        rotations.push(&forward.stage_v.mp2.localized.turn, &right);
        clock.lap("dropped pairs");

        let relaxed = relax_right_hand_side(
            &pass.scf,
            &pass.relax,
            &forward.response,
            &[&adjoint_v.c_core[..], &adjoint_v.c_val].concat(),
            &adjoint_v.f_ao,
            &v,
        );
        let occupied = forward.response.turn.chunks_exact(nmo).take(nocc);
        let turn: Vec<f64> = occupied.flat_map(|c| &c[nocc..]).copied().collect();
        orbitals.push(&turn, &relaxed.right);
        clock.lap("orbital multipliers");

        let (explicit, fock, energy_weighted) = forward.contracted(
            pass,
            &adjoint_v,
            &relaxed.fock_response,
            &relaxed.overlap,
            &v,
        )?;
        let mut column = fock;
        add(&mut column, 1.0, &energy_weighted);
        for (_, term) in explicit.terms() {
            add(&mut column, 1.0, term);
        }
        total.extend(column);
        clock.lap("integral derivatives");
        for (at, (stage, lap)) in clock.laps.into_iter().enumerate() {
            match seconds.get_mut(at) {
                Some((_, sum)) => *sum += lap,
                None => seconds.push((stage, lap)),
            }
        }
    }

    let mut clock = Clock::start();
    add(&mut total, 1.0, &amplitudes.products(n));
    add(&mut total, -1.0, &rotations.products(n));
    add(&mut total, 1.0, &orbitals.products(n));
    clock.lap("interchange");
    seconds.extend(clock.laps);
    Ok(InterchangedHessian {
        hessian: from_columns(total, n),
        orbital_solves: pass.scf.solves() - before,
        amplitude_updates,
        seconds,
    })
}

/// What the amplitude equations are solved for, end to end: the singles and
/// the strong pairs' doubles.
fn unknowns(t1: &[Vec<f64>], t2: &[Vec<f64>], strong: &[bool]) -> Vec<f64> {
    let pairs = t2.iter().zip(strong).filter(|(_, strong)| **strong);
    let blocks = t1.iter().chain(pairs.map(|(t, _)| t));
    blocks.flatten().copied().collect()
}

/// One set of conditions: every coordinate's first-order solution, and the
/// right-hand side of its multipliers.
#[derive(Default)]
struct Set {
    solutions: Vec<f64>,
    rights: Vec<f64>,
}

impl Set {
    fn push(&mut self, solution: &[f64], right: &[f64]) {
        self.solutions.extend(solution);
        self.rights.extend(right);
    }

    /// `⟨right^y, solution^x⟩` at `x + n y`, of n coordinates.
    fn products(&self, n: usize) -> Vec<f64> {
        let shape = (self.rights.len() / n.max(1), n);
        matmul(&self.solutions, shape, true, &self.rights, shape, false)
    }
}
