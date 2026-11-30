//! What the second derivatives share: an axis factor under the
//! derivatives that fall on it, the 21 distinct second derivatives of a
//! two-centre integral by its centres, and where each lands in the
//! Hessian.

use crate::shell::by_centre;

/// What an axis factor `f(i, j)` becomes under the derivatives that fall
/// on it: none, the bra's, the ket's, the bra's twice, one of each, the
/// ket's twice.
pub(crate) const KINDS: usize = 6;

/// How many derivatives each kind carries.
pub(crate) const ORDER: [usize; KINDS] = [0, 1, 1, 2, 2, 2];

/// The kind of an axis hit by `[bra][ket]` derivatives.
const KIND_OF: [[usize; 3]; 3] = [[0, 2, 5], [1, 4, 0], [3, 0, 0]];

/// `f(i, j)` under each kind, for exponents `a` on the bra and `b` on
/// the ket: `f` is read to `i + 2` and `j + 2`.
pub(crate) fn six(
    a: f64,
    b: f64,
    i: usize,
    j: usize,
    f: &impl Fn(usize, usize) -> f64,
) -> [f64; KINDS] {
    let da = |i: usize, j: usize| by_centre(a, i, |x| f(x, j));
    let db = |i: usize, j: usize| by_centre(b, j, |y| f(i, y));
    [
        f(i, j),
        da(i, j),
        db(i, j),
        by_centre(a, i, |x| da(x, j)),
        by_centre(a, i, |x| db(x, j)),
        by_centre(b, j, |y| db(i, y)),
    ]
}

/// One second derivative of a two-centre integral: by centre `sides[0]`
/// (0 the bra's, 1 the ket's) along `axes[0]`, then by `sides[1]` along
/// `axes[1]`.
pub(crate) struct Term {
    pub(crate) sides: [usize; 2],
    pub(crate) axes: [usize; 2],
    /// Each axis factor's kind.
    pub(crate) kinds: [usize; 3],
}

/// How many [`terms`] there are: bra-bra and ket-ket on `k <= l` (6
/// each), bra-ket on every `k, l` (9).
pub(crate) const TERMS: usize = 21;

/// The distinct second derivatives: bra-bra, bra-ket, then ket-ket.
pub(crate) fn terms() -> Vec<Term> {
    let mut out = Vec::with_capacity(TERMS);
    for sides in [[0, 0], [0, 1], [1, 1]] {
        for k in 0..3 {
            let first = if sides[0] == sides[1] { k } else { 0 };
            for l in first..3 {
                let mut hits = [[0usize; 2]; 3];
                hits[k][sides[0]] += 1;
                hits[l][sides[1]] += 1;
                out.push(Term {
                    sides,
                    axes: [k, l],
                    kinds: hits.map(|[na, nb]| KIND_OF[na][nb]),
                });
            }
        }
    }
    out
}

/// Where the pair (atom `x` axis `k`, atom `y` axis `l`) starts in a
/// Hessian of `n3 = 3 n_atom` rows and `nc` components.
pub(crate) fn slot(n3: usize, nc: usize, [x, k]: [usize; 2], [y, l]: [usize; 2]) -> usize {
    ((3 * x + k) * n3 + 3 * y + l) * nc
}

/// Adds each term's `nc` values, `acc[term * nc + c]`, into the Hessian
/// `g`, at its pair and at the pair's transpose; `atoms` are the bra's
/// and the ket's.
pub(crate) fn scatter(
    g: &mut [f64],
    n3: usize,
    nc: usize,
    all: &[Term],
    atoms: [usize; 2],
    acc: &[f64],
) {
    for (term, v) in all.iter().zip(acc.chunks_exact(nc)) {
        let row = [atoms[term.sides[0]], term.axes[0]];
        let col = [atoms[term.sides[1]], term.axes[1]];
        let at = slot(n3, nc, row, col);
        g[at..at + nc].iter_mut().zip(v).for_each(|(o, x)| *o += x);
        if term.sides[0] != term.sides[1] || term.axes[0] != term.axes[1] {
            let at = slot(n3, nc, col, row);
            g[at..at + nc].iter_mut().zip(v).for_each(|(o, x)| *o += x);
        }
    }
}

/// The six second derivatives by the bra's centre, xx, xy, xz, yy, yz,
/// zz, of a product of three axis factors, from each factor's value `v`,
/// first derivative `d` and second `dd`.
pub(crate) fn bra_bra(v: [f64; 3], d: [f64; 3], dd: [f64; 3]) -> [f64; 6] {
    [
        dd[0] * v[1] * v[2],
        d[0] * d[1] * v[2],
        d[0] * v[1] * d[2],
        v[0] * dd[1] * v[2],
        v[0] * d[1] * d[2],
        v[0] * v[1] * dd[2],
    ]
}

/// Adds the bra-bra block `x` (xx, xy, xz, yy, yz, zz) of a
/// translationally invariant integral between atoms `a` and `b`: `x` on
/// both diagonal blocks, `-x` on both off-diagonal ones.
pub(crate) fn scatter_invariant(g: &mut [f64], n3: usize, a: usize, b: usize, x: &[f64; 6]) {
    let full = [[x[0], x[1], x[2]], [x[1], x[3], x[4]], [x[2], x[4], x[5]]];
    for (k, row) in full.iter().enumerate() {
        for (l, &v) in row.iter().enumerate() {
            g[slot(n3, 1, [a, k], [a, l])] += v;
            g[slot(n3, 1, [b, k], [b, l])] += v;
            g[slot(n3, 1, [a, k], [b, l])] -= v;
            g[slot(n3, 1, [b, k], [a, l])] -= v;
        }
    }
}
