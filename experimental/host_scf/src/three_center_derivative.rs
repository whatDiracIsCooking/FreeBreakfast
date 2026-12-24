//! The first nuclear derivative of `(μν|P)`, uncontracted: `∂(μν|P)/∂R_x`
//! for one nuclear coordinate `x = 3 A + k` into a caller's buffer
//! ([`derivative_into`]), in the tensor's own layout (`three_center`, "The
//! layout"), the orbital and the aux functions both moving with their
//! atoms. A caller that needs every coordinate loops over them with one
//! buffer, so nothing here grows with `3N`.
//!
//! **The triples** are `three_center_gradient`'s: its loop over a shell
//! pair's primitives, and its expansions of `∂/∂A` and `∂/∂B` on the one
//! axis `k`. With `a`, `b`, `c` 1 where the triple's shell moves with atom
//! `A` and 0 where it does not, and `∂/∂C = -(∂/∂A + ∂/∂B)` by
//! translational invariance, the triple's derivative is
//! `(a - c) ∂/∂A + (b - c) ∂/∂B`. So a primitive pair has two expansions,
//! one against the aux shells that move and one against those that do not,
//! and each triple costs one Hermite sum, as the integral's own does. A
//! triple none of whose shells moves, or all of whose do, is an exact zero
//! and is not summed.
//!
//! **The operator** enters as in `three_center_gradient`:
//! [`derivative_into_with`] is the derivative of the integrals under one.
//!
//! **The tasks** are the tensor's: one rayon task per shell pair, no pair
//! screened, and a result that does not depend on the thread count.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::{eq, le, lt};

use crate::three_center::{
    AUX_MAX_MOMENTUM, MAX_MOMENTUM, Operator, aux_hermite, highest_momentum, packed_into,
    pair_count,
};
use crate::three_center_gradient::{Scratch, Sets, atom_bound, orbital_atoms};

/// `∂(μν|P)/∂R_x` at `x = 3 A + k` (atom `A` of the orbital set's grouping,
/// `k` = x, y, z) into `out`, pair `lower_index(μ, ν)`, `ν <= μ`, and aux
/// function `P` at `lower_index(μ, ν) * naux + P`. `aux_atoms` names the
/// atom each aux shell moves with, or none for a shell that stays
/// (`three_center_gradient::atoms_of` reads a placed set's grouping).
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(eq!(aux_atoms.len(), aux.nshells() as usize), "one atom or none per aux shell")]
#[debug_requires(
    le!(atom_bound(aux_atoms), basis.natoms() as usize),
    "every aux atom is one of the molecule's"
)]
#[debug_requires(
    lt!(coordinate, 3 * basis.natoms() as usize),
    "coordinate is one of the orbital set's atoms'"
)]
#[debug_requires(
    eq!(out.len(), pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize),
    "out is npairs × naux"
)]
pub fn derivative_into(
    basis: &BasisSet,
    aux: &BasisSet,
    aux_atoms: &[Option<usize>],
    coordinate: usize,
    out: &mut [f64],
) {
    derivative_into_with(basis, aux, aux_atoms, Operator::Coulomb, coordinate, out);
}

/// [`derivative_into`] of the integrals under `operator`: at
/// [`Operator::Coulomb`] the same values to the bit.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(eq!(aux_atoms.len(), aux.nshells() as usize), "one atom or none per aux shell")]
#[debug_requires(
    le!(atom_bound(aux_atoms), basis.natoms() as usize),
    "every aux atom is one of the molecule's"
)]
#[debug_requires(
    lt!(coordinate, 3 * basis.natoms() as usize),
    "coordinate is one of the orbital set's atoms'"
)]
#[debug_requires(
    eq!(out.len(), pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize),
    "out is npairs × naux"
)]
#[debug_requires(operator.is_valid(), "ω is finite and above 0")]
pub fn derivative_into_with(
    basis: &BasisSet,
    aux: &BasisSet,
    aux_atoms: &[Option<usize>],
    operator: Operator,
    coordinate: usize,
    out: &mut [f64],
) {
    let sets = Sets::new(basis, aux, 1).under(operator);
    if sets.naux == 0 {
        return;
    }
    let (atom, axis) = (coordinate / 3, coordinate % 3);
    let moving = Moving {
        axis,
        orbital: orbital_atoms(basis).iter().map(|&a| a == atom).collect(),
        aux: aux_atoms.iter().map(|&c| c == Some(atom)).collect(),
    };
    packed_into(
        &sets.orbital,
        sets.naux,
        out,
        || (sets.scratch(), Vec::new()),
        |sa, sb, (s, moved)| moving.pair_block(&sets, sa, sb, s, moved),
    );
}

/// The shells one coordinate moves.
struct Moving {
    /// The coordinate's axis.
    axis: usize,
    /// Whether each orbital shell moves.
    orbital: Vec<bool>,
    /// Whether each aux shell moves.
    aux: Vec<bool>,
}

impl Moving {
    /// The derivative's block of orbital shells `sa` and `sb` against every
    /// aux function, `(ja * nsph_b + jb) * naux + P`. `moved` is a buffer.
    fn pair_block(
        &self,
        sets: &Sets,
        sa: usize,
        sb: usize,
        s: &mut Scratch,
        moved: &mut Vec<f64>,
    ) -> Vec<f64> {
        let hermite = sets.hermite(sa, sb);
        let nh = hermite.len();
        let naux = sets.naux;
        let functions = sets.orbital[sa].nsph * sets.orbital[sb].nsph;
        let size = functions * nh;
        let mut block = vec![0.0; functions * naux];
        // The two factors `(a - c, b - c)`, for `c` = 0 and 1.
        let on = |moves: bool| if moves { 1.0 } else { 0.0 };
        let (a, b) = (on(self.orbital[sa]), on(self.orbital[sb]));
        let factors = [(a, b), (a - 1.0, b - 1.0)];
        moved.resize(2 * size, 0.0);
        sets.primitive_pairs(sa, sb, s, |pair, exponents, s| {
            sets.derivative_hermite(sa, sb, exponents, self.axis..self.axis + 1, s);
            let on_a = &s.sph[self.axis * size..][..size];
            let on_b = &s.sph[(3 + self.axis) * size..][..size];
            for (e, (fa, fb)) in moved.chunks_exact_mut(size).zip(factors) {
                for (e, (x, y)) in e.iter_mut().zip(on_a.iter().zip(on_b)) {
                    *e = fa * x + fb * y;
                }
            }
            for (c, &moves) in sets.aux.iter().zip(&self.aux) {
                let side = usize::from(moves);
                if factors[side] == (0.0, 0.0) {
                    continue;
                }
                aux_hermite(&sets.views[c.l], c, pair, hermite, &mut s.table, &mut s.w);
                let expansions = moved[side * size..][..size].chunks_exact(nh);
                for (e, row) in expansions.zip(block.chunks_exact_mut(naux)) {
                    let out = &mut row[c.offset..c.offset + c.nsph];
                    for (value, w) in out.iter_mut().zip(s.w.chunks_exact(nh)) {
                        *value += e.iter().zip(w).fold(0.0, |acc, (x, y)| x.mul_add(*y, acc));
                    }
                }
            }
        });
        block
    }
}
