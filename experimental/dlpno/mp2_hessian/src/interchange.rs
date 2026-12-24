//! The whole Hessian with one orbital solve a coordinate, not two (#6119;
//! `../README.md`, "The solves of one direction"): the 2n+1 form of
//! [`Hessian::at`].
//!
//! A column's first-order multipliers enter it linearly, against the
//! right-hand side of the equations whose operator they were solved with:
//! `⟨z^y, B^x⟩`, `z^y = H⁻¹ r^y` and `U^x = H⁻¹ B^x`, H symmetric. So it is
//! `⟨r^y, U^x⟩`, and with every coordinate's first-order orbitals in hand no
//! multiplier is solved for:
//!
//! ```text
//! H_xy = H_xy[z^y = 0, z_loc^y = 0] + ⟨r^y, U_vo^x⟩ − ⟨r_loc^y, κ^x⟩,
//! ```
//!
//! `z_loc` the Boys multipliers and κ the LMOs' first-order turns, whose
//! equation, `H κ^x = −4 Q^x`, has the other sign. The core-valence
//! multipliers are closed form and stay in the first term.
//! `notes/interchange.md` is the account.

use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;

use crate::hessian::Hessian;
use crate::hessian_vector::{Clock, HessianReference, contracted, forward, orbitals_along};
use crate::pno::add;
use crate::relax::relax_right_hand_side;

/// The Hessian in the 2n+1 form.
#[derive(Clone, Debug)]
pub struct InterchangedHessian {
    /// The matrix, its columns `H e_y` as `Hessian::at`'s.
    pub hessian: Hessian,
    /// The orbital response equations solved, counted where they are
    /// (`ScfReference::solves`).
    pub orbital_solves: usize,
    /// The wall time of each stage over all the columns, seconds, in the
    /// order they ran.
    pub seconds: Vec<(&'static str, f64)>,
}

/// The whole Hessian at `reference`'s frozen choices, a coordinate at a
/// time. `2 (nvir × nocc + n (n − 1) / 2)` numbers a coordinate are held
/// for the last step, n the LMOs.
///
/// # Errors
///
/// As [`hessian_vector`](crate::hessian_vector::hessian_vector).
pub fn interchange(reference: &HessianReference<'_>) -> Result<InterchangedHessian> {
    let coordinates = reference.coordinates();
    let scf = &reference.scf.scf;
    let (nmo, nocc) = (scf.nmo(), scf.occupied);
    let before = reference.scf.solves();

    let mut total = Vec::with_capacity(coordinates * coordinates);
    let mut orbitals = Interchange::default();
    let mut rotations = Interchange::default();
    let mut seconds: Vec<(&'static str, f64)> = Vec::new();
    for y in 0..coordinates {
        let mut clock = Clock::start();
        let mut v = vec![0.0; coordinates];
        v[y] = 1.0;
        let along = forward(reference, &v, &mut clock)?;
        let (response, reverse_v) = (&along.response, along.reverse_v);
        let (adjoint_v, right) = reference.stage_adjoint.right_hand_side(
            &reference.stage_point(),
            &along.integrals_v,
            &orbitals_along(response),
            &along.stage_v,
            reverse_v.fit,
            reverse_v.paos,
            &reverse_v.fock,
        )?;
        rotations.push(&along.stage_v.localized.turn, &right);
        clock.lap("orbital stage backwards");
        let relaxed = relax_right_hand_side(
            &reference.scf,
            &reference.relax,
            response,
            &[&adjoint_v.c_core[..], &adjoint_v.c_val].concat(),
            &adjoint_v.f_ao,
            &v,
        );
        let turn: Vec<f64> = response
            .turn
            .chunks_exact(nmo)
            .take(nocc)
            .flat_map(|column| &column[nocc..])
            .copied()
            .collect();
        orbitals.push(&turn, &relaxed.right);
        clock.lap("orbital multipliers");
        let (explicit, fock, energy_weighted) = contracted(
            reference,
            response,
            &adjoint_v,
            &relaxed.fock_response,
            &relaxed.overlap,
            &v,
        );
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
    add(&mut total, 1.0, &orbitals.products(coordinates));
    add(&mut total, -1.0, &rotations.products(coordinates));
    clock.lap("interchange");
    seconds.extend(clock.laps);
    Ok(InterchangedHessian {
        hessian: Hessian::new(total, coordinates),
        orbital_solves: reference.scf.solves() - before,
        seconds,
    })
}

/// One set of equations with a symmetric operator: every coordinate's
/// first-order solution, and the right-hand side of its multipliers.
#[derive(Default)]
struct Interchange {
    solutions: Vec<f64>,
    rights: Vec<f64>,
}

impl Interchange {
    fn push(&mut self, solution: &[f64], right: &[f64]) {
        self.solutions.extend(solution);
        self.rights.extend(right);
    }

    /// `⟨solution^x, right^y⟩` at `x + coordinates × y`.
    fn products(&self, coordinates: usize) -> Vec<f64> {
        let shape = (self.rights.len() / coordinates.max(1), coordinates);
        matmul(&self.solutions, shape, true, &self.rights, shape, false)
    }
}
