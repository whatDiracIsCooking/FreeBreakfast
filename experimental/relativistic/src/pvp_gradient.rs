//! The first nuclear derivative of [`crate::pvp`]'s integrals, contracted
//! with a matrix: for a real `n × n` matrix `M` (`n = nao_sphe`),
//!
//! ```text
//! g_A = sum_μν M_μν ∂/∂R_A (p·Vp)_μν          ([`pvp_gradient`])
//! g_A = sum_c sum_μν M^c_μν ∂/∂R_A (pV×p)_c,μν ([`pvxp_gradient`])
//! ```
//!
//! `3 n_atom` numbers at `3 A + k`, on the host on rayon. The basis is an
//! argument, so the uncontracted, primitive-indexed form the X2C and DLU
//! gradients contract is the same function over the uncontracted basis.
//!
//! **The integral.** `G_ab(μ, ν) = sum_C -Z_C <∂_a μ| 1/|r - C| |∂_b ν>`
//! (`pvp`'s), McMurchie-Davidson as there. Moving a basis function's
//! centre is minus its derivative, `∂/∂A_k μ = -∂_k μ`, so the bra's
//! centre derivative of `G_ab` is `-<∂_k ∂_a μ|V|∂_b ν>`: on each axis the
//! bra carries up to two derivatives, the ket up to two, and each
//! derivative of a primitive's power `i` is `i x^(i-1) - 2α x^(i+1)`.
//! Each axis's Hermite expansion is run two powers past each shell and read
//! off as nine tables, `T^(na, nb)` for `na`, `nb` derivatives in `0..3`;
//! the Hermite Coulomb integrals run to `la + lb + 3`.
//!
//! **The contraction** (`experimental/one_electron_gradients`' V): per
//! primitive pair, `M`'s shell block, carried to the Cartesian functions,
//! is contracted with the tables into six Hermite-space cubes `X_tuv`, the
//! bra's and the ket's centre derivative on each axis, once; each nucleus
//! then costs a dot product of each cube with its `R_tuv`. Every term of
//! nucleus `C` depends on `A - C` and `B - C` alone, so its derivative by
//! `C` is minus the bra's and the ket's together (translation
//! invariance): the nucleus's own term needs no integral of its own.
//!
//! **The shell pairs.** Every ordered pair, both orders, with no use of
//! `M`'s symmetry: any real `M` is taken (`p·Vp`'s is symmetric and a
//! `pV×p` component's antisymmetric in use, but neither is assumed). One
//! rayon task per bra shell, no pair screened.
//!
//! **The nuclear model.** `pass` is the sum behind both, over point
//! charges or, given an exponent for each, over normalized Gaussian ones
//! (`crate::gaussian_nucleus_gradient`): a nucleus's `R_tuv` is then taken
//! at `coulomb_exponent`'s `q` in place of `p`, and nothing else
//! changes. The width does not move with the geometry, so the derivatives
//! above, and the translation invariance, are the point charge's. V itself,
//! neither side differentiated by the operator, is the pass's tenth
//! component.
//!
//! **The Boys function** is `pvp`'s: the same linked source,
//! `src/pvp/boys.rs`, compiled into this module by `#[path]` (`pvp`'s own
//! `mod boys` is private to it).

#[path = "pvp"]
mod sources {
    // `pvp`'s `mod boys` is private and `pvp.rs` is not this module's to
    // change: the same file, compiled a second time, rather than a third
    // link to `fb-integrals-host`'s source (`notes/pvp_gradient.md`,
    // "Decisions").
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

use crate::pvp::{NINE, UNDIFFERENTIATED};

/// The highest angular momentum the gradients take: a pair of shells asks
/// the Boys function for order `la + lb + 3`.
pub const MAX_MOMENTUM: usize = (MAX_ORDER - 3) / 2;

/// `sum_μν M_μν ∂/∂R_A (p·Vp)_μν` of `basis` in the field of `charges`,
/// `3 n_atom` numbers, atom `A`'s `k` at `3 A + k`. `m` is column-major
/// `n × n`, `(μ, ν)` at `μ + n ν`, any real matrix (only its symmetric
/// part counts, `p·Vp` being symmetric). `charges` are the nuclei, one
/// per atom of `basis` in its order (`point_charges` of the molecule the
/// basis was placed on), each moving with its atom. Place `basis`
/// `primitive_normalized()`, as [`crate::pvp::components`].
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
pub fn pvp_gradient(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    pass(basis, charges, None, &pvp_terms(m))
}

/// `sum_c sum_μν M^c_μν ∂/∂R_A (pV×p)_c,μν` of `basis` in the field of
/// `charges`, `(pV×p)_x = G_yz - G_zy` and cyclic ([`crate::pvp::pvxp`]),
/// `3 n_atom` numbers at `3 A + k`. `m[c]` is component `c`'s matrix,
/// column-major `n × n`, or `None` for none: one component's gradient is
/// the others' `None`, and the three together cost one pass (only each
/// matrix's antisymmetric part counts). `charges` and `basis` as
/// [`pvp_gradient`]'s.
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
pub fn pvxp_gradient(
    basis: &BasisSet,
    charges: &[PointCharge],
    m: [Option<&[f64]>; 3],
) -> Vec<f64> {
    let mut terms: Vec<Term> = Vec::new();
    for ((a, b), m) in [(1, 2), (2, 0), (0, 1)].into_iter().zip(m) {
        if let Some(m) = m {
            terms.push(((a, b), 1.0, m));
            terms.push(((b, a), -1.0, m));
        }
    }
    pass(basis, charges, None, &terms)
}

/// One matrix of the contraction: the operator's derivative pair
/// `(a, b)` of `G_ab`, axes in `0..3`, or `(UNDIFFERENTIATED,
/// UNDIFFERENTIATED)` for V; a factor; and the `n × n` matrix it is
/// weighted by.
pub(crate) type Term<'m> = ((usize, usize), f64, &'m [f64]);

/// `p·Vp`'s terms, `G_xx + G_yy + G_zz` each weighted by `m`.
pub(crate) fn pvp_terms(m: &[f64]) -> [Term<'_>; 3] {
    std::array::from_fn(|a| ((a, a), 1.0, m))
}

/// The derivative pairs a [`Term`] may name: `G`'s nine at
/// [`crate::pvp::index`], then V.
pub(crate) const COMPONENTS: [(usize, usize); 10] = {
    let mut all = [(UNDIFFERENTIATED, UNDIFFERENTIATED); 10];
    let mut c = 0;
    while c < NINE.len() {
        all[c] = NINE[c];
        c += 1;
    }
    all
};

/// The exponent a nucleus's Hermite Coulomb integrals are taken at, for a
/// pair of exponent `p`, and the factor on its charge: `(p, 1)` for a
/// point (`None`), and for a normalized Gaussian charge of exponent `ζ`
/// `(q, sqrt(q / p))`, `q = p ζ / (p + ζ)` (`crate::gaussian_nucleus`).
pub(crate) fn coulomb_exponent(p: f64, zeta: Option<f64>) -> (f64, f64) {
    match zeta {
        None => (p, 1.0),
        Some(zeta) => {
            let q = p * zeta / (p + zeta);
            (q, (q / p).sqrt())
        }
    }
}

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

/// `sum_terms factor sum_μν M_μν ∂/∂R_A G_ab(μ, ν)`, `3 n_atom` at
/// `3 A + k`, in the field of `charges`: points with `zeta` `None`, and
/// with `Some(zeta)` normalized Gaussian charges, `zeta[C]` charge `C`'s
/// exponent, fixed as the nucleus moves ([`crate::pvp::pass`]'s argument).
/// Point charges take exactly the arithmetic [`pvp_gradient`] always has.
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
            let mut g = vec![0.0; 3 * natoms];
            let mut pair = PairScratch::new(highest_momentum(basis));
            for sb in 0..basis.shells().len() {
                pair.shell_pair(
                    basis,
                    [sa, sb],
                    &views,
                    (charges, zeta),
                    terms,
                    &atom_of,
                    &mut g,
                );
            }
            g
        })
        .collect();
    let mut g = vec![0.0; 3 * natoms];
    for part in &parts {
        g.iter_mut().zip(part).for_each(|(g, p)| *g += p);
    }
    g
}

/// What one shell pair is built in, sized for the basis's largest
/// momentum.
struct PairScratch {
    /// Each axis's Hermite expansion, run two powers past each shell.
    e: [Vec<f64>; 3],
    /// Each axis's nine tables `T^(na, nb)` at
    /// `((3 na + nb)(la + 1) + i)(lb + 1) + j) d + t`, `d = la + lb + 4`.
    tables: [Vec<f64>; 3],
    /// Each of [`COMPONENTS`]' Cartesian weights, `ncart_a × ncart_b` at
    /// `ia ncart_b + ib`.
    weights: [Vec<f64>; 10],
    /// The six Hermite cubes, bra's `k` at `k`, ket's at `3 + k`, each
    /// `d³` at `(t d + u) d + v`, zero past `t + u + v = la + lb + 3`
    /// where `r` is not written.
    x: Vec<f64>,
    /// One nucleus's `R^n_tuv` at `((n d + t) d + u) d + v`.
    r: Vec<f64>,
    /// The Boys values of one separation.
    f: Vec<f64>,
}

impl PairScratch {
    /// Scratch for shells up to momentum `l_max`.
    fn new(l_max: usize) -> PairScratch {
        let side = l_max + 3;
        let d = 2 * l_max + 4;
        let ncart = (l_max + 1) * (l_max + 2) / 2;
        PairScratch {
            e: std::array::from_fn(|_| vec![0.0; side * side * (d + 1)]),
            tables: std::array::from_fn(|_| vec![0.0; 9 * (l_max + 1) * (l_max + 1) * d]),
            weights: std::array::from_fn(|_| vec![0.0; ncart * ncart]),
            x: vec![0.0; 6 * d * d * d],
            r: vec![0.0; d * d * d * d],
            f: vec![0.0; d],
        }
    }

    /// Shells `pair = [sa, sb]`'s part of the gradient, added into `g`;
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
        g: &mut [f64],
    ) {
        let shells = basis.shells();
        let (a, b) = (&shells[sa], &shells[sb]);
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
        let at_a = point(a);
        let at_b = point(b);
        let r2 = norm2(sub(at_a, at_b));
        let d = la + lb + 4;
        let cube = d * d * d;
        let order = la + lb + 3;
        let (atom_a, atom_b) = (atom_of[sa], atom_of[sb]);
        let table_at = |na: usize, nb: usize, i: usize, j: usize| {
            (((3 * na + nb) * (la + 1) + i) * (lb + 1) + j) * d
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
                        la + 2,
                        lb + 2,
                        p,
                        at[k] - at_a[k],
                        at[k] - at_b[k],
                        &mut self.e[k],
                    );
                    derivative_tables(la, lb, alpha, beta, &self.e[k], &mut self.tables[k]);
                }
                let x = &mut self.x[..6 * cube];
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
                            for side in 0..2 {
                                for k in 0..3 {
                                    // Each axis's derivative counts: the
                                    // operator's, and the centre's on
                                    // `side`.
                                    let count = |q: usize| {
                                        let bra =
                                            usize::from(da == q) + usize::from(side == 0 && k == q);
                                        let ket =
                                            usize::from(db == q) + usize::from(side == 1 && k == q);
                                        (bra, ket)
                                    };
                                    let axis = |q: usize| {
                                        let (na, nb) = count(q);
                                        let from = table_at(na, nb, pa[q], pb[q]);
                                        &self.tables[q][from..][..=pa[q] + pb[q] + na + nb]
                                    };
                                    let (ex, ey, ez) = (axis(0), axis(1), axis(2));
                                    // Moving a centre is minus the
                                    // function's derivative.
                                    let out = &mut x[(3 * side + k) * cube..][..cube];
                                    for (t, &fx) in ex.iter().enumerate() {
                                        let wx = -w * fx;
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
                }
                for (atom_c, charge) in charges.iter().enumerate() {
                    // A term whose three centres are one atom moves
                    // nothing: skipped, so the sum rule holds exactly there.
                    if atom_c == atom_a && atom_c == atom_b {
                        continue;
                    }
                    let (q, factor) = coulomb_exponent(p, zeta.map(|zeta| zeta[atom_c]));
                    hermite_coulomb(order, q, sub(at, charge.position), &mut self.f, &mut self.r);
                    let r = &self.r[..cube];
                    let scale = -charge.charge * factor * weight;
                    let dot = |s: usize| -> f64 {
                        self.x[s * cube..(s + 1) * cube]
                            .iter()
                            .zip(r)
                            .map(|(x, r)| x * r)
                            .sum()
                    };
                    // The nucleus's term is minus the bra's and the ket's;
                    // folded into theirs where it shares their atom, so
                    // nothing large cancels in `g`.
                    for k in 0..3 {
                        if atom_c == atom_a {
                            let ket = scale * dot(3 + k);
                            g[3 * atom_b + k] += ket;
                            g[3 * atom_a + k] -= ket;
                        } else if atom_c == atom_b {
                            let bra = scale * dot(k);
                            g[3 * atom_a + k] += bra;
                            g[3 * atom_b + k] -= bra;
                        } else {
                            let (bra, ket) = (scale * dot(k), scale * dot(3 + k));
                            g[3 * atom_a + k] += bra;
                            g[3 * atom_b + k] += ket;
                            g[3 * atom_c + k] -= bra + ket;
                        }
                    }
                }
            }
        }
    }

    /// Each component's weights over the Cartesian pairs of shells
    /// `sa`, `sb`: `sum_terms factor U_a M_block U_bᵀ`, `U` the solid
    /// harmonics' blocks, into `self.weights`; whether each component has
    /// a term.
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
/// `d = la + lb + 1`: `fb_integrals_host`'s `hermite_expansion`, as
/// `pvp`'s copy.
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
/// same Gaussian, `n` in `0..3`: `(offset, coefficient)` pairs, the power
/// `i + offset`, a power below zero carrying coefficient 0.
fn derivative(n: usize, i: usize, alpha: f64) -> [(isize, f64); 3] {
    let fi = i as f64;
    match n {
        0 => [(0, 1.0), (0, 0.0), (0, 0.0)],
        1 => [(-1, fi), (1, -2.0 * alpha), (0, 0.0)],
        _ => [
            (-2, fi * (fi - 1.0)),
            (0, -2.0 * alpha * (2.0 * fi + 1.0)),
            (2, 4.0 * alpha * alpha),
        ],
    }
}

/// One axis's nine tables `T^(na, nb)_(ij)t`, the bra differentiated `na`
/// times and the ket `nb` times, for `i <= la`, `j <= lb`, from `e`, the
/// expansion to `la + 2`, `lb + 2` ([`hermite_expansion`]'s layout,
/// `d_e = la + lb + 5`), into `tables` at
/// `((3 na + nb)(la + 1) + i)(lb + 1) + j) d + t`, `d = la + lb + 4`.
fn derivative_tables(la: usize, lb: usize, alpha: f64, beta: f64, e: &[f64], tables: &mut [f64]) {
    let d = la + lb + 4;
    let de = la + lb + 5;
    let eb = lb + 3;
    for na in 0..3 {
        for nb in 0..3 {
            // A centre derivative and the operator's put at most three
            // derivatives on one axis.
            if na + nb > 3 {
                continue;
            }
            for i in 0..=la {
                for j in 0..=lb {
                    let to = (((3 * na + nb) * (la + 1) + i) * (lb + 1) + j) * d;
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
/// first (`pvp`'s copy of `fb_integrals_host`'s `HermiteCoulomb::fill`).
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
