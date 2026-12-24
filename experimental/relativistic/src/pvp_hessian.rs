//! The second nuclear derivative of [`crate::pvp`]'s integrals,
//! contracted with a matrix: for a real `n × n` matrix `M`
//! (`n = nao_sphe`),
//!
//! ```text
//! H_AB = sum_μν M_μν ∂²/∂R_A ∂R_B (p·Vp)_μν          ([`pvp_hessian`])
//! H_AB = sum_c sum_μν M^c_μν ∂²/∂R_A ∂R_B (pV×p)_c,μν ([`pvxp_hessian`])
//! ```
//!
//! a symmetric `3 n_atom × 3 n_atom` matrix, `(3 A + k, 3 B + l)` at
//! `(3 A + k) 3 n_atom + 3 B + l`, on the host on rayon: the derivative
//! of [`crate::pvp_gradient`]'s gradients, the basis centres and the
//! nuclei moving with their atoms.
//!
//! **The integral.** `G_ab(μ, ν) = sum_C -Z_C <∂_a μ| 1/|r - C| |∂_b ν>`
//! (`pvp`'s), McMurchie-Davidson as there. Moving a centre is minus the
//! function's derivative, so two centre derivatives, the bra's twice, one
//! of each or the ket's twice, carry a plus sign: `∂²/∂A_k ∂B_l G_ab` is
//! `<∂_k ∂_a μ|V|∂_l ∂_b ν>`. On one axis the bra then carries up to three
//! derivatives (the operator's and two centres'), the ket up to three, four
//! together; each axis's Hermite expansion is run three powers past each
//! shell and read off as the tables `T^(na, nb)`, and the Hermite Coulomb
//! integrals run to `la + lb + 4`: two Hermite powers past `pvp`'s, so
//! [`MAX_MOMENTUM`] is `(MAX_ORDER - 4) / 2`.
//!
//! **The contraction** (`experimental/one_electron_hessians`'
//! `potential_hessian` on `pvp_gradient`'s integrand): per primitive pair,
//! `M`'s shell block, carried to the Cartesian functions, is contracted
//! with the tables into 21 Hermite cubes, one per distinct second
//! derivative by the bra's and the ket's centres (bra-bra and ket-ket on
//! `k <= l`, bra-ket on every `k, l`), once; each nucleus then costs a dot
//! product of each cube with its `R_tuv`.
//!
//! **The nucleus's blocks by translation.** A nucleus `C`'s term
//! depends on `A - C` and `B - C` alone, so `∂/∂C = -(∂/∂A + ∂/∂B)` on
//! it. Each term is written in the coordinates that actually move, so
//! the one-centre terms never enter: with three atoms, the bra-nucleus
//! block is minus (bra-bra + bra-ket), the ket-nucleus one minus
//! (ket-bra + ket-ket), the nucleus-nucleus one all four; with the
//! nucleus on the bra's atom the term is a function of `B - C` alone,
//! its ket-ket block `F` landing `+F` on the ket's atom, `-F` across
//! and `+F` on the nucleus's (on the ket's atom, the bra-bra block
//! likewise); with the bra and the ket on one atom, `F` is the four
//! blocks summed, which on a tight pair cancel from far above it
//! (`notes/gaussian_nucleus_hessian.md`, "The point limit"); one atom
//! for all three moves rigidly and is skipped. Every such block's rows
//! sum to zero over the atoms, which is the translation sum rule term
//! by term.
//!
//! **The shell pairs.** Every ordered pair, both orders, with no use of
//! `M`'s symmetry, as [`crate::pvp_gradient`]: one rayon task per bra
//! shell, the parts summed in shell order (a rerun is bit-identical), no
//! pair screened. Each block lands at `(x, y)` and at `(y, x)`, so `H` is
//! symmetric by construction.
//!
//! **The nuclear model.** `pass` is the sum behind both, with
//! `crate::pvp_gradient::pass`' arguments: point charges or, given an
//! exponent for each, normalized Gaussian ones
//! (`crate::gaussian_nucleus_hessian`), a nucleus's `R_tuv` then taken at
//! `crate::pvp_gradient::coulomb_exponent`'s `q` in place of `p`; and V
//! itself as a component. The width does not move with the geometry, so
//! the blocks above are the point charge's.
//!
//! **The Boys function** is `pvp`'s, `src/pvp/boys.rs`, compiled into
//! this module by `#[path]` as [`crate::pvp_gradient`] compiles it; the
//! Hermite recursions are copied from there, private as they are.

#[path = "pvp"]
mod sources {
    // `pvp`'s `mod boys` is private and `pvp.rs` is not this module's to
    // change: the same file compiled once more, as `pvp_gradient` does
    // (`notes/pvp_hessian.md`, "Decisions").
    #[allow(clippy::duplicate_mod)]
    pub(super) mod boys;
}

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics};
use fb_core::{eq, le};
use fb_integrals_host::v_potential_en::PointCharge;
use rayon::prelude::*;
use sources::boys::{MAX_ORDER, boys};

use crate::pvp_gradient::{COMPONENTS, Term, coulomb_exponent, pvp_terms};

/// The highest angular momentum the Hessians take: a pair of shells asks
/// the Boys function for order `la + lb + 4`.
pub const MAX_MOMENTUM: usize = (MAX_ORDER - 4) / 2;

/// `sum_μν M_μν ∂²/∂R_A ∂R_B (p·Vp)_μν` of `basis` in the field of
/// `charges`, `3 n_atom × 3 n_atom`, `(3 A + k, 3 B + l)` at
/// `(3 A + k) 3 n_atom + 3 B + l`, symmetric. `m` is column-major
/// `n × n`, `(μ, ν)` at `μ + n ν`, any real matrix (only its symmetric
/// part counts). `charges` are the nuclei, one per atom of `basis` in its
/// order, each moving with its atom; place `basis`
/// `primitive_normalized()`, as [`crate::pvp_gradient::pvp_gradient`].
#[debug_requires(
    le!(highest_momentum(basis), MAX_MOMENTUM),
    "no shell is past MAX_MOMENTUM"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of basis"
)]
#[debug_requires(eq!(m.len(), square(basis)), "m is n × n")]
#[must_use]
pub fn pvp_hessian(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    pass(basis, charges, None, &pvp_terms(m))
}

/// `sum_c sum_μν M^c_μν ∂²/∂R_A ∂R_B (pV×p)_c,μν` of `basis` in the field
/// of `charges`, `(pV×p)_x = G_yz - G_zy` and cyclic
/// ([`crate::pvp::pvxp`]), laid out as [`pvp_hessian`]'s. `m[c]` is
/// component `c`'s matrix, column-major `n × n`, or `None` for none (only
/// each matrix's antisymmetric part counts); the three cost one pass.
/// `charges` and `basis` as [`pvp_hessian`]'s.
#[debug_requires(
    le!(highest_momentum(basis), MAX_MOMENTUM),
    "no shell is past MAX_MOMENTUM"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of basis"
)]
#[debug_requires(
    m.iter().flatten().all(|m| m.len() == square(basis)),
    "each m is n × n"
)]
#[must_use]
pub fn pvxp_hessian(basis: &BasisSet, charges: &[PointCharge], m: [Option<&[f64]>; 3]) -> Vec<f64> {
    let mut terms: Vec<Term> = Vec::new();
    for ((a, b), m) in [(1, 2), (2, 0), (0, 1)].into_iter().zip(m) {
        if let Some(m) = m {
            terms.push(((a, b), 1.0, m));
            terms.push(((b, a), -1.0, m));
        }
    }
    pass(basis, charges, None, &terms)
}

/// How many distinct second derivatives by two centres there are.
const SECONDS: usize = 21;

/// The distinct second derivatives, `(sides, axes)`: by centre
/// `sides[0]` (0 the bra's, 1 the ket's) along `axes[0]`, then by
/// `sides[1]` along `axes[1]`; bra-bra and ket-ket on `k <= l`, bra-ket
/// on every `k, l`.
const fn seconds() -> [([usize; 2], [usize; 2]); SECONDS] {
    let mut out = [([0; 2], [0; 2]); SECONDS];
    let mut at = 0;
    let mut side = 0;
    while side < 3 {
        let sides = [[0, 0], [0, 1], [1, 1]][side];
        let mut k = 0;
        while k < 3 {
            let mut l = if side == 1 { 0 } else { k };
            while l < 3 {
                out[at] = (sides, [k, l]);
                at += 1;
                l += 1;
            }
            k += 1;
        }
        side += 1;
    }
    out
}

/// [`seconds`], once.
const SECOND: [([usize; 2], [usize; 2]); SECONDS] = seconds();

/// `n²` of `basis`.
fn square(basis: &BasisSet) -> usize {
    let n = basis.nao_sphe() as usize;
    n * n
}

/// The highest angular momentum of `basis`'s shells, 0 for none.
fn highest_momentum(basis: &BasisSet) -> usize {
    basis
        .shells()
        .iter()
        .map(|s| s.angular_momentum() as usize)
        .max()
        .unwrap_or(0)
}

/// `sum_terms factor sum_μν M_μν ∂²/∂R_A ∂R_B G_ab(μ, ν)`, `3 n_atom`
/// square, row-major (and symmetric), in the field of `charges`: points
/// with `zeta` `None`, and with `Some(zeta)` normalized Gaussian charges,
/// `zeta[C]` charge `C`'s exponent, fixed as the nucleus moves
/// ([`crate::pvp_gradient::pass`]'s arguments). Point charges take exactly
/// the arithmetic [`pvp_hessian`] always has.
#[debug_requires(
    le!(highest_momentum(basis), MAX_MOMENTUM),
    "no shell is past MAX_MOMENTUM"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of basis"
)]
#[debug_requires(
    zeta.is_none_or(|zeta| zeta.len() == charges.len()),
    "one exponent per charge"
)]
#[debug_requires(
    terms.iter().all(|&(ab, _, _)| COMPONENTS.contains(&ab)),
    "each term is one of G's nine or V"
)]
#[debug_requires(
    terms.iter().all(|&(_, _, m)| m.len() == square(basis)),
    "each m is n × n"
)]
pub(crate) fn pass(
    basis: &BasisSet,
    charges: &[PointCharge],
    zeta: Option<&[f64]>,
    terms: &[Term],
) -> Vec<f64> {
    let natoms = basis.natoms() as usize;
    let n3 = 3 * natoms;
    let mut atom_of = vec![0; basis.shells().len()];
    for atom in 0..natoms {
        let first = basis.atom_shell_offset(atom as u32) as usize;
        let count = basis.atom_shell_count(atom as u32) as usize;
        atom_of[first..first + count].fill(atom);
    }
    let views = SolidHarmonics::through(basis);
    // Each bra shell's part, summed in shell order, so a run reproduces
    // its result bit for bit.
    let parts: Vec<Vec<f64>> = (0..basis.shells().len())
        .into_par_iter()
        .map(|sa| {
            let mut h = vec![0.0; n3 * n3];
            let mut pair = PairScratch::new(highest_momentum(basis));
            for sb in 0..basis.shells().len() {
                pair.shell_pair(
                    basis,
                    [sa, sb],
                    &views,
                    (charges, zeta),
                    terms,
                    &atom_of,
                    &mut h,
                );
            }
            h
        })
        .collect();
    let mut h = vec![0.0; n3 * n3];
    for part in &parts {
        h.iter_mut().zip(part).for_each(|(h, p)| *h += p);
    }
    h
}

/// `scale F` added at atoms `(x, y)` of `h` and, transposed, at `(y, x)`
/// (once, for `x == y`, `F` being symmetric there).
fn add_block(h: &mut [f64], n3: usize, [x, y]: [usize; 2], f: &[[f64; 3]; 3], scale: f64) {
    for k in 0..3 {
        for l in 0..3 {
            let v = scale * f[k][l];
            h[(3 * x + k) * n3 + 3 * y + l] += v;
            if x != y {
                h[(3 * y + l) * n3 + 3 * x + k] += v;
            }
        }
    }
}

/// What one shell pair is built in, sized for the basis's largest
/// momentum.
struct PairScratch {
    /// Each axis's Hermite expansion, run three powers past each shell.
    e: [Vec<f64>; 3],
    /// Each axis's tables `T^(na, nb)`, `na`, `nb` in `0..4`, at
    /// `((4 na + nb)(la + 1) + i)(lb + 1) + j) d + t`, `d = la + lb + 5`.
    tables: [Vec<f64>; 3],
    /// Each of [`COMPONENTS`]' Cartesian weights, `ncart_a × ncart_b` at
    /// `ia ncart_b + ib`.
    weights: [Vec<f64>; 10],
    /// The 21 Hermite cubes, [`SECOND`]'s order, each `d³` at
    /// `(t d + u) d + v`, zero past `t + u + v = la + lb + 4` where `r`
    /// is not written.
    x: Vec<f64>,
    /// One nucleus's `R^n_tuv` at `((n d + t) d + u) d + v`.
    r: Vec<f64>,
    /// The Boys values of one separation.
    f: Vec<f64>,
}

impl PairScratch {
    /// Scratch for shells up to momentum `l_max`.
    fn new(l_max: usize) -> PairScratch {
        let side = l_max + 4;
        let d = 2 * l_max + 5;
        let ncart = (l_max + 1) * (l_max + 2) / 2;
        PairScratch {
            e: std::array::from_fn(|_| vec![0.0; side * side * (d + 2)]),
            tables: std::array::from_fn(|_| vec![0.0; 16 * (l_max + 1) * (l_max + 1) * d]),
            weights: std::array::from_fn(|_| vec![0.0; ncart * ncart]),
            x: vec![0.0; SECONDS * d * d * d],
            r: vec![0.0; d * d * d * d],
            f: vec![0.0; d],
        }
    }

    /// Shells `pair = [sa, sb]`'s part of the Hessian, added into `h`;
    /// the charges and their exponents as [`pass`] takes them.
    #[allow(clippy::too_many_arguments)]
    fn shell_pair(
        &mut self,
        basis: &BasisSet,
        [sa, sb]: [usize; 2],
        views: &[SolidHarmonics],
        (charges, zeta): (&[PointCharge], Option<&[f64]>),
        terms: &[Term],
        atom_of: &[usize],
        h: &mut [f64],
    ) {
        let shells = basis.shells();
        let (a, b) = (&shells[sa], &shells[sb]);
        let (atom_a, atom_b) = (atom_of[sa], atom_of[sb]);
        // A pair on one atom moves only with another atom's nucleus.
        if atom_a == atom_b && charges.len() == 1 {
            return;
        }
        let (va, vb) = (
            &views[a.angular_momentum() as usize],
            &views[b.angular_momentum() as usize],
        );
        let (la, lb) = (va.l(), vb.l());
        let ncb = vb.ncart();
        let active = self.cartesian_weights(basis, [sa, sb], [va, vb], terms);
        if active.iter().all(|&on| !on) {
            return;
        }
        let n3 = 3 * charges.len();
        let at_a = point(a);
        let at_b = point(b);
        let r2 = norm2(sub(at_a, at_b));
        let d = la + lb + 5;
        let cube = d * d * d;
        let order = la + lb + 4;
        let table_at = |na: usize, nb: usize, i: usize, j: usize| {
            (((4 * na + nb) * (la + 1) + i) * (lb + 1) + j) * d
        };
        for pa in a.primitives() {
            for pb in b.primitives() {
                let (alpha, beta) = (pa.exponent, pb.exponent);
                let p = alpha + beta;
                let at = [0, 1, 2].map(|k| (alpha * at_a[k] + beta * at_b[k]) / p);
                let weight =
                    pa.coefficient * pb.coefficient * 2.0 * PI * (-alpha * beta / p * r2).exp() / p;
                for k in 0..3 {
                    hermite_expansion(
                        la + 3,
                        lb + 3,
                        p,
                        at[k] - at_a[k],
                        at[k] - at_b[k],
                        &mut self.e[k],
                    );
                    derivative_tables(la, lb, alpha, beta, &self.e[k], &mut self.tables[k]);
                }
                let x = &mut self.x[..SECONDS * cube];
                x.fill(0.0);
                for (ia, pa) in va.powers().iter().enumerate() {
                    for (ib, pb) in vb.powers().iter().enumerate() {
                        for (c, weights) in self.weights.iter().enumerate() {
                            if !active[c] {
                                continue;
                            }
                            let w = weights[ia * ncb + ib];
                            if w == 0.0 {
                                continue;
                            }
                            let (da, db) = COMPONENTS[c];
                            for (s, &(sides, axes)) in SECOND.iter().enumerate() {
                                // Each axis's derivative counts: the
                                // operator's, and the two centres'.
                                let count = |q: usize| {
                                    let on = |side: usize| {
                                        (0..2).filter(|&n| sides[n] == side && axes[n] == q).count()
                                    };
                                    (usize::from(da == q) + on(0), usize::from(db == q) + on(1))
                                };
                                let axis = |q: usize| {
                                    let (na, nb) = count(q);
                                    let from = table_at(na, nb, pa[q], pb[q]);
                                    &self.tables[q][from..][..=pa[q] + pb[q] + na + nb]
                                };
                                let (ex, ey, ez) = (axis(0), axis(1), axis(2));
                                // Two centre moves: two minus signs.
                                let out = &mut x[s * cube..][..cube];
                                for (t, &fx) in ex.iter().enumerate() {
                                    let wx = w * fx;
                                    for (u, &fy) in ey.iter().enumerate() {
                                        let wxy = wx * fy;
                                        let row = &mut out[(t * d + u) * d..][..ez.len()];
                                        for (o, &fz) in row.iter_mut().zip(ez) {
                                            *o = wxy.mul_add(fz, *o);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (atom_c, charge) in charges.iter().enumerate() {
                    // A term whose three centres are one atom moves
                    // nothing.
                    if atom_c == atom_a && atom_c == atom_b {
                        continue;
                    }
                    let (q, factor) = coulomb_exponent(p, zeta.map(|zeta| zeta[atom_c]));
                    hermite_coulomb(order, q, sub(at, charge.position), &mut self.f, &mut self.r);
                    let r = &self.r[..cube];
                    let scale = -charge.charge * factor * weight;
                    // The second derivatives by the bra's (rows 0..3) and
                    // the ket's (3..6) centres, only the sides that move.
                    let want = |sides: [usize; 2]| {
                        if atom_c == atom_a {
                            sides == [1, 1]
                        } else if atom_c == atom_b {
                            sides == [0, 0]
                        } else {
                            true
                        }
                    };
                    let mut f = [[0.0; 6]; 6];
                    for (s, &(sides, [k, l])) in SECOND.iter().enumerate() {
                        if !want(sides) {
                            continue;
                        }
                        let v = scale
                            * self.x[s * cube..(s + 1) * cube]
                                .iter()
                                .zip(r)
                                .map(|(x, r)| x * r)
                                .sum::<f64>();
                        let (row, col) = (3 * sides[0] + k, 3 * sides[1] + l);
                        f[row][col] = v;
                        f[col][row] = v;
                    }
                    let block = |r0: usize, c0: usize| -> [[f64; 3]; 3] {
                        std::array::from_fn(|k| std::array::from_fn(|l| f[r0 + k][c0 + l]))
                    };
                    let (aa, ab, bb) = (block(0, 0), block(0, 3), block(3, 3));
                    let all: [[f64; 3]; 3] = std::array::from_fn(|k| {
                        std::array::from_fn(|l| aa[k][l] + ab[k][l] + ab[l][k] + bb[k][l])
                    });
                    if atom_c == atom_a || atom_c == atom_b {
                        // A function of the other centre minus the
                        // nucleus's alone.
                        let (moving, fixed, f) = if atom_c == atom_a {
                            (atom_b, atom_a, bb)
                        } else {
                            (atom_a, atom_b, aa)
                        };
                        add_block(h, n3, [moving, moving], &f, 1.0);
                        add_block(h, n3, [moving, fixed], &f, -1.0);
                        add_block(h, n3, [fixed, fixed], &f, 1.0);
                    } else if atom_a == atom_b {
                        // A function of `A - C` alone.
                        add_block(h, n3, [atom_a, atom_a], &all, 1.0);
                        add_block(h, n3, [atom_a, atom_c], &all, -1.0);
                        add_block(h, n3, [atom_c, atom_c], &all, 1.0);
                    } else {
                        let ba: [[f64; 3]; 3] =
                            std::array::from_fn(|k| std::array::from_fn(|l| ab[l][k]));
                        let ac: [[f64; 3]; 3] =
                            std::array::from_fn(|k| std::array::from_fn(|l| aa[k][l] + ab[k][l]));
                        let bc: [[f64; 3]; 3] =
                            std::array::from_fn(|k| std::array::from_fn(|l| ba[k][l] + bb[k][l]));
                        add_block(h, n3, [atom_a, atom_a], &aa, 1.0);
                        add_block(h, n3, [atom_b, atom_b], &bb, 1.0);
                        add_block(h, n3, [atom_a, atom_b], &ab, 1.0);
                        add_block(h, n3, [atom_a, atom_c], &ac, -1.0);
                        add_block(h, n3, [atom_b, atom_c], &bc, -1.0);
                        add_block(h, n3, [atom_c, atom_c], &all, 1.0);
                    }
                }
            }
        }
    }

    /// Each component's weights over the Cartesian pairs of shells
    /// `sa`, `sb`: `sum_terms factor U_a M_block U_bᵀ`, `U` the solid
    /// harmonics' blocks, into `self.weights`; whether each component has
    /// a term (`pvp_gradient`'s).
    fn cartesian_weights(
        &mut self,
        basis: &BasisSet,
        [sa, sb]: [usize; 2],
        [va, vb]: [&SolidHarmonics; 2],
        terms: &[Term],
    ) -> [bool; 10] {
        let n = basis.nao_sphe() as usize;
        let row0 = basis.ao_offset_sphe(sa as u32) as usize;
        let col0 = basis.ao_offset_sphe(sb as u32) as usize;
        let (nca, ncb) = (va.ncart(), vb.ncart());
        let active = COMPONENTS.map(|ab| terms.iter().any(|&(of, _, _)| of == ab));
        for ((weights, on), ab) in self.weights.iter_mut().zip(active).zip(COMPONENTS) {
            if !on {
                continue;
            }
            weights[..nca * ncb].fill(0.0);
            for &(_, factor, m) in terms.iter().filter(|&&(of, _, _)| of == ab) {
                for mu in 0..va.nsph() {
                    for nu in 0..vb.nsph() {
                        let value = factor * m[row0 + mu + n * (col0 + nu)];
                        if value == 0.0 {
                            continue;
                        }
                        for ta in va.column(mu) {
                            for tb in vb.column(nu) {
                                weights[ta.index * ncb + tb.index] += ta.c * tb.c * value;
                            }
                        }
                    }
                }
            }
        }
        active
    }
}

/// A shell's center as an array.
fn point(shell: &Shell) -> [f64; 3] {
    let c = shell.center();
    [c.x, c.y, c.z]
}

/// The squared length of `r`.
fn norm2(r: [f64; 3]) -> f64 {
    r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
}

/// `a - b`.
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The two-center Hermite expansion of one axis, `E^(ij)_t`, `i <= la`,
/// `j <= lb`, `t <= i + j`, into `e` at `(i (lb + 1) + j) d + t`,
/// `d = la + lb + 1`: `pvp_gradient`'s copy of `fb_integrals_host`'s
/// `hermite_expansion`.
fn hermite_expansion(la: usize, lb: usize, p: f64, pa: f64, pb: f64, e: &mut [f64]) {
    let d = la + lb + 1;
    let db = lb + 1;
    let half = 0.5 / p;
    let e = &mut e[..(la + 1) * db * d];
    e.fill(0.0);
    e[0] = 1.0;
    let step = |e: &mut [f64], from: usize, to: usize, top: usize, x: f64| {
        for t in 0..=top + 1 {
            let below = if t > 0 { e[from + t - 1] } else { 0.0 };
            let above = if t < top { e[from + t + 1] } else { 0.0 };
            e[to + t] = half.mul_add(below, x.mul_add(e[from + t], (t + 1) as f64 * above));
        }
    };
    for i in 0..la {
        step(e, i * db * d, (i + 1) * db * d, i, pa);
    }
    for i in 0..=la {
        for j in 0..lb {
            step(e, (i * db + j) * d, (i * db + j + 1) * d, i + j, pb);
        }
    }
}

/// The `n`-th derivative of `x^i exp(-α x²)` as powers of `x` times the
/// same Gaussian, `n` in `0..4`: `(offset, coefficient)` pairs, the power
/// `i + offset`, offsets `-n, -n + 2, …, n`; a power below zero carries
/// coefficient 0 (each step is `p x^(p-1) - 2α x^(p+1)` on power `p`).
fn derivative(n: usize, i: usize, alpha: f64) -> [(isize, f64); 4] {
    // Coefficients by offset + 3.
    let mut c = [0.0; 7];
    c[3] = 1.0;
    for _ in 0..n {
        let mut next = [0.0; 7];
        for o in 0..7 {
            if c[o] == 0.0 {
                continue;
            }
            let power = i as f64 + o as f64 - 3.0;
            if o > 0 {
                next[o - 1] += power * c[o];
            }
            if o < 6 {
                next[o + 1] -= 2.0 * alpha * c[o];
            }
        }
        c = next;
    }
    std::array::from_fn(|m| {
        if m > n {
            return (0, 0.0);
        }
        let offset = 2 * m as isize - n as isize;
        (offset, c[(offset + 3) as usize])
    })
}

/// One axis's tables `T^(na, nb)_(ij)t`, the bra differentiated `na`
/// times and the ket `nb` times (`na`, `nb` in `0..4`, `na + nb <= 4`),
/// for `i <= la`, `j <= lb`, from `e`, the expansion to `la + 3`, `lb + 3`
/// ([`hermite_expansion`]'s layout, `d_e = la + lb + 7`), into `tables` at
/// `((4 na + nb)(la + 1) + i)(lb + 1) + j) d + t`, `d = la + lb + 5`.
fn derivative_tables(la: usize, lb: usize, alpha: f64, beta: f64, e: &[f64], tables: &mut [f64]) {
    let d = la + lb + 5;
    let de = la + lb + 7;
    let eb = lb + 4;
    for na in 0..4 {
        for nb in 0..4 {
            // The operator's derivatives and two centres' put at most four
            // on one axis.
            if na + nb > 4 {
                continue;
            }
            for i in 0..=la {
                for j in 0..=lb {
                    let to = (((4 * na + nb) * (la + 1) + i) * (lb + 1) + j) * d;
                    let out = &mut tables[to..to + d];
                    out.fill(0.0);
                    for (oi, ci) in derivative(na, i, alpha) {
                        if ci == 0.0 {
                            continue;
                        }
                        let ii = i.wrapping_add_signed(oi);
                        for (oj, cj) in derivative(nb, j, beta) {
                            if cj == 0.0 {
                                continue;
                            }
                            let jj = j.wrapping_add_signed(oj);
                            let from = (ii * eb + jj) * de;
                            let c = ci * cj;
                            for (o, &v) in out.iter_mut().zip(&e[from..from + ii + jj + 1]) {
                                *o = c.mul_add(v, *o);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The Hermite Coulomb integrals `R^n_tuv`, `n + t + u + v <= l`, at
/// exponent `p` over `r = P - C`, into `out` at side `l + 1`, `R^0_tuv`
/// first (`pvp_gradient`'s copy of `fb_integrals_host`'s
/// `HermiteCoulomb::fill`).
fn hermite_coulomb(l: usize, p: f64, r: [f64; 3], f: &mut [f64], out: &mut [f64]) {
    let d = l + 1;
    boys(p * norm2(r), &mut f[..=l]);
    let mut power = 1.0;
    for (n, &fn_) in f[..=l].iter().enumerate() {
        out[n * d * d * d] = power * fn_;
        power *= -2.0 * p;
    }
    let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
    let stride = d * d * d;
    for order in 1..=l {
        for t in 0..=order {
            for u in 0..=order - t {
                let v = order - t - u;
                let (x, count, one, two) = if t > 0 {
                    (r[0], t - 1, at(1, t - 1, u, v), at(1, t.max(2) - 2, u, v))
                } else if u > 0 {
                    (r[1], u - 1, at(1, t, u - 1, v), at(1, t, u.max(2) - 2, v))
                } else {
                    (r[2], v - 1, at(1, t, u, v - 1), at(1, t, u, v.max(2) - 2))
                };
                let here = at(0, t, u, v);
                let factor = count as f64;
                for n in 0..=l - order {
                    let offset = n * stride;
                    out[here + offset] = factor.mul_add(out[two + offset], x * out[one + offset]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SECOND, derivative};

    /// The 21 second derivatives: six bra-bra, nine bra-ket, six ket-ket.
    #[test]
    fn seconds_are_the_distinct_pairs() {
        let count = |s: [usize; 2]| SECOND.iter().filter(|(sides, _)| *sides == s).count();
        assert_eq!([count([0, 0]), count([0, 1]), count([1, 1])], [6, 9, 6]);
    }

    /// The third derivative of `x² exp(-α x²)`,
    /// `-24α x + 36α² x³ - 8α³ x⁵`, term by term, the power below zero
    /// carrying nothing.
    #[test]
    fn third_derivative_of_x_squared() {
        let a = 0.7;
        let got = derivative(3, 2, a);
        // d/dx: 2x - 2a x³; d²: 2 - 10a x² + 4a² x⁴.
        let want = [
            (-3, 0.0),
            (-1, -24.0 * a),
            (1, 36.0 * a * a),
            (3, -8.0 * a * a * a),
        ];
        for ((go, gc), (wo, wc)) in got.into_iter().zip(want) {
            assert_eq!(go, wo);
            assert!((gc - wc).abs() < 1e-14, "{go}: {gc} vs {wc}");
        }
    }
}
