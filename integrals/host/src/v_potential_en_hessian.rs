//! The nuclear attraction's second nuclear derivative contracted with a
//! matrix, `Σ_μν M_μν ∂²V_μν/∂R_Ak ∂R_Bl` with
//! `V_μν = -Σ_C Z_C <μ| 1/|r - C| |ν>`, computed on the host: plain Rust
//! on rayon's threads, no device and no kernel library.
//!
//! **The integral** is [`potential_en_gradient`]'s, one order up:
//! McMurchie-Davidson, a Cartesian primitive pair the Hermite expansion
//! `E^(ij)_t` of each axis against the Hermite Coulomb integrals `R_tuv`
//! at `p = a + b` over `P - C`. A derivative by the bra's center along an
//! axis is `∂E^(ij)_t/∂A_x = 2a E^(i+1,j)_t - i E^(i-1,j)_t`, and the
//! ket's the same with `j`. A second derivative applies the rule twice,
//! so each axis's expansion is read under six kinds, plain, by the bra,
//! by the ket, by the bra twice, by each once, by the ket twice, `E`
//! expanded two powers up on each side and `R` read to `la + lb + 2`.
//!
//! **One contraction per primitive pair.** The basis centers' second
//! derivatives are 21: bra-bra and ket-ket on `k <= l`, six each, and
//! bra-ket on every `k, l`, nine. Per primitive pair the pair's block of
//! the matrix is carried into Hermite space once for each, 21 cubes over
//! `tuv`. Each nucleus then costs its `R_tuv` and 21 dot products.
//!
//! **The nuclei's own motion, by translation.** The operator moves with
//! its nucleus and the integral depends only on the differences of `A`,
//! `B` and `C`, so `∂/∂C` is minus the bra's and the ket's together
//! (`docs/hessian.md`, "What the gradient's rules become"): the
//! bra-nucleus block is minus (bra-bra + bra-ket), the ket-nucleus block
//! minus (ket-bra + ket-ket), and the nucleus-nucleus block all four
//! together. Every shell pair counts, one-atom pairs included.
//!
//! **The matrix and the threads.** As [`potential_en_gradient`]'s: `n × n`
//! column-major over the solid harmonics, only `(M + Mᵀ) / 2` reaching the
//! result, each shell pair carrying its own block to its Cartesian
//! functions, one rayon task per atom. A pair adds to its nuclei's rows,
//! any atom's, so each task folds into a `(3 n_atom)²` accumulator of its
//! own, summed in the atoms' order: bitwise the same on any thread count.
//! No pair is screened.
//!
//! The Boys tables reach order 20 and the second derivative reads two
//! orders past the integral's, so shells through `l = 9`; the carried
//! orbital sets reach i.
//!
//! [`potential_en_gradient`]: crate::v_potential_en_gradient::potential_en_gradient

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, le, lt};

use crate::boys::MAX_ORDER;
use crate::gradients::{by_center, cartesian_block, gradient_shells, per_atom};
use crate::hermite::{HermiteCoulomb, hermite_expansion};
use crate::shells::{l_max, norm2, sub};
use crate::v_potential_en::PointCharge;

/// What an axis's expansion becomes under the derivatives that fall on
/// it: none, the bra's, the ket's, the bra's twice, one of each, the
/// ket's twice.
const KINDS: usize = 6;

/// How many powers past the plain top each kind reaches in `t`.
const ORDER: [usize; KINDS] = [0, 1, 1, 2, 2, 2];

/// The kind of an axis hit by `[bra][ket]` derivatives.
const KIND_OF: [[usize; 3]; 3] = [[0, 2, 5], [1, 4, 0], [3, 0, 0]];

/// How many distinct second derivatives by the basis centers there are.
const TERMS: usize = 21;

/// One second derivative by the basis centers: by center `sides[0]` (0
/// the bra's, 1 the ket's) along `axes[0]`, then by `sides[1]` along
/// `axes[1]`, and the kind of each axis's expansion under it.
struct Term {
    sides: [usize; 2],
    axes: [usize; 2],
    kinds: [usize; 3],
}

/// The [`TERMS`] second derivatives: bra-bra, bra-ket, then ket-ket.
fn terms() -> Vec<Term> {
    let mut out = Vec::with_capacity(TERMS);
    for sides in [[0, 0], [0, 1], [1, 1]] {
        for k in 0..3 {
            let first = if sides[0] == sides[1] { k } else { 0 };
            for l in first..3 {
                let mut hits = [[0_usize; 2]; 3];
                hits[k][sides[0]] += 1;
                hits[l][sides[1]] += 1;
                out.push(Term {
                    sides,
                    axes: [k, l],
                    kinds: hits.map(|[bra, ket]| KIND_OF[bra][ket]),
                });
            }
        }
    }
    out
}

/// What a pair is built in, one per rayon job, sized for the basis's
/// highest momentum `l` and its `natom` nuclei.
struct Scratch {
    /// The pair's Cartesian block of the matrix.
    block: Vec<f64>,
    /// The three axes' Hermite expansions, two powers up on each side.
    e: Vec<f64>,
    /// Each axis's expansion under each kind, for every power of the pair.
    kinds: Vec<f64>,
    /// The 21 cubes, the matrix in Hermite space under each term.
    x: Vec<f64>,
    /// `R_tuv` of one nucleus.
    table: HermiteCoulomb,
    /// Each nucleus's 27 values of the pair: its rows against the bra's
    /// and the ket's three axes, then its own nine.
    nuclei: Vec<f64>,
}

impl Scratch {
    fn new(l: usize, natom: usize) -> Scratch {
        let ncart = (l + 1) * (l + 2) / 2;
        let side = 2 * l + 3;
        Scratch {
            block: vec![0.0; ncart * ncart],
            e: vec![0.0; 3 * (l + 3) * (l + 3) * (2 * l + 5)],
            kinds: vec![0.0; 3 * (l + 1) * (l + 1) * KINDS * side],
            x: vec![0.0; TERMS * side * side * side],
            table: HermiteCoulomb::new(2 * l + 2),
            nuclei: vec![0.0; 27 * natom],
        }
    }
}

/// `Σ_μν M_μν ∂²V_μν/∂R_Ak ∂R_Bl` over `basis` and the nuclei `charges`,
/// one per atom of `basis` in its order, `3 n_atom × 3 n_atom` at
/// `(3 A + k) 3 n_atom + 3 B + l`, for the spherical `m`,
/// `nao_sphe × nao_sphe` column-major: the nuclear attraction's second
/// derivative by every pair of atoms' positions, the bra's, the ket's and
/// the nucleus's motion together, contracted with `(M + Mᵀ) / 2`. The
/// result is symmetric, and each row sums to zero, to rounding. The
/// coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as
/// [`potential_en`](crate::v_potential_en::potential_en)'s.
///
/// ```
/// use fb_integrals_host::v_potential_en::point_charges;
/// use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let h = potential_en_hessian(&basis, &point_charges(&water), &vec![1.0; n * n]);
/// // Moving the whole molecule moves the nuclei too: each row sums to zero.
/// for r in 0..9 {
///     let row = &h[9 * r..9 * r + 9];
///     assert!(row.iter().sum::<f64>().abs() <= 1e-12 * row.iter().map(|v| v.abs()).sum::<f64>());
/// }
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(basis) + 2, MAX_ORDER),
    "no shell is past the Boys tables' l, two orders up"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of the basis"
)]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn potential_en_hessian(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let l = views.len() - 1;
    let all = terms();
    let n3 = 3 * atoms.len();
    let slot = |row: [usize; 2], col: [usize; 2]| (3 * row[0] + row[1]) * n3 + 3 * col[0] + col[1];
    let mut h = vec![0.0; n3 * n3];
    per_atom(
        &shells,
        &atoms,
        true,
        n3 * n3,
        || Scratch::new(l, charges.len()),
        |scratch, g, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(m, n, (a, va), (b, vb), &mut scratch.block);
            let ncb = vb.ncart();
            // E two powers up on each side; R to la + lb + 2.
            let (la, lb) = (a.l + 2, b.l + 2);
            let (d, db) = (la + lb + 1, lb + 1);
            let stride = (la + 1) * db * d;
            let lr = a.l + b.l + 2;
            let dr = lr + 1;
            let cube = dr * dr * dr;
            // The kinds' layout: ((q plane + i w + j) KINDS + kind) dr + t.
            let w = b.l + 1;
            let plane = (a.l + 1) * w;
            // Both orders of a pair of two shells.
            let weight = if a.row0 == b.row0 { 1.0 } else { 2.0 };
            let ab2 = norm2(sub(a.center, b.center));
            let mut ab = [0.0; TERMS];
            let nuclei = &mut scratch.nuclei;
            nuclei.fill(0.0);
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    let p = ea + eb;
                    let pc = [0, 1, 2].map(|k| (ea * a.center[k] + eb * b.center[k]) / p);
                    let kab = (-ea * eb / p * ab2).exp();
                    for (k, &pk) in pc.iter().enumerate() {
                        hermite_expansion(
                            la,
                            lb,
                            p,
                            pk - a.center[k],
                            pk - b.center[k],
                            &mut scratch.e[k * stride..(k + 1) * stride],
                        );
                    }
                    let e = &scratch.e;
                    for q in 0..3 {
                        for i in 0..=a.l {
                            for j in 0..=b.l {
                                let base = (q * plane + i * w + j) * KINDS;
                                for t in 0..=i + j + 2 {
                                    let ex =
                                        |i: usize, j: usize| e[q * stride + (i * db + j) * d + t];
                                    let bra = |i: usize, j: usize| by_center(ea, i, |i| ex(i, j));
                                    let ket = |i: usize, j: usize| by_center(eb, j, |j| ex(i, j));
                                    let six = [
                                        ex(i, j),
                                        bra(i, j),
                                        ket(i, j),
                                        by_center(ea, i, |i| bra(i, j)),
                                        by_center(ea, i, |i| ket(i, j)),
                                        by_center(eb, j, |j| ket(i, j)),
                                    ];
                                    for (kind, v) in six.into_iter().enumerate() {
                                        scratch.kinds[(base + kind) * dr + t] = v;
                                    }
                                }
                            }
                        }
                    }
                    let kinds = &scratch.kinds;
                    let x = &mut scratch.x[..TERMS * cube];
                    x.fill(0.0);
                    for (ma, pa) in va.powers().iter().enumerate() {
                        for (mb, pb) in vb.powers().iter().enumerate() {
                            let mv = scratch.block[ma * ncb + mb];
                            if mv == 0.0 {
                                continue;
                            }
                            for (term, out) in all.iter().zip(x.chunks_exact_mut(cube)) {
                                // One axis's factor, to the last t it reaches.
                                let line = |q: usize| {
                                    let kind = term.kinds[q];
                                    let at = ((q * plane + pa[q] * w + pb[q]) * KINDS + kind) * dr;
                                    &kinds[at..=at + pa[q] + pb[q] + ORDER[kind]]
                                };
                                let (fx, fy, fz) = (line(0), line(1), line(2));
                                for (t, &ft) in fx.iter().enumerate() {
                                    if ft == 0.0 {
                                        continue;
                                    }
                                    for (u, &fu) in fy.iter().enumerate() {
                                        let wv = mv * ft * fu;
                                        if wv == 0.0 {
                                            continue;
                                        }
                                        let row = &mut out[(t * dr + u) * dr..][..fz.len()];
                                        for (o, &fv) in row.iter_mut().zip(fz) {
                                            *o = wv.mul_add(fv, *o);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (charge, mine) in charges.iter().zip(nuclei.as_chunks_mut::<27>().0) {
                        scratch.table.fill(lr, p, sub(pc, charge.position));
                        let r = scratch.table.cube();
                        let pref = -charge.charge * 2.0 * PI / p * kab * ca * cb * weight;
                        // f[(side, k)][(side, l)]: the basis centers' second
                        // derivatives at this nucleus.
                        let mut f = [[0.0; 6]; 6];
                        for (term, x) in all.iter().zip(scratch.x.chunks_exact(cube)).take(TERMS) {
                            // Order lr and below: past it x is zero and r
                            // is another fill's.
                            let mut dot = 0.0;
                            for t in 0..=lr {
                                for u in 0..=lr - t {
                                    let at = (t * dr + u) * dr;
                                    let len = lr - t - u + 1;
                                    for (xv, rv) in x[at..at + len].iter().zip(&r[at..at + len]) {
                                        dot = xv.mul_add(*rv, dot);
                                    }
                                }
                            }
                            let row = 3 * term.sides[0] + term.axes[0];
                            let col = 3 * term.sides[1] + term.axes[1];
                            f[row][col] = pref * dot;
                            f[col][row] = pref * dot;
                        }
                        for (it, term) in all.iter().enumerate() {
                            ab[it] += f[3 * term.sides[0] + term.axes[0]]
                                [3 * term.sides[1] + term.axes[1]];
                        }
                        for (row, fr) in f.iter().enumerate() {
                            for l in 0..3 {
                                let both = fr[l] + fr[3 + l];
                                mine[3 * row + l] -= both;
                                mine[18 + 3 * (row % 3) + l] += both;
                            }
                        }
                    }
                }
            }
            let centers = [a.atom, b.atom];
            for (term, v) in all.iter().zip(ab) {
                let row = [centers[term.sides[0]], term.axes[0]];
                let col = [centers[term.sides[1]], term.axes[1]];
                g[slot(row, col)] += v;
                if term.sides[0] != term.sides[1] || term.axes[0] != term.axes[1] {
                    g[slot(col, row)] += v;
                }
            }
            for (c, mine) in scratch.nuclei.as_chunks::<27>().0.iter().enumerate() {
                for row in 0..6 {
                    let center = [centers[row / 3], row % 3];
                    for l in 0..3 {
                        let v = mine[3 * row + l];
                        g[slot(center, [c, l])] += v;
                        g[slot([c, l], center)] += v;
                    }
                }
                for k in 0..3 {
                    for l in 0..3 {
                        g[slot([c, k], [c, l])] += mine[18 + 3 * k + l];
                    }
                }
            }
        },
        |_, g| {
            for (to, from) in h.iter_mut().zip(g) {
                *to += from;
            }
        },
    );
    h
}
