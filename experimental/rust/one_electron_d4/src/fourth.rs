//! What the fourth derivatives share: an axis factor under the
//! derivatives that fall on it, the 126 distinct fourth derivatives of a
//! two-centre integral by its centres, where each lands in the rank-4
//! tensor, and the rayon loop over shell pairs.

use rayon::prelude::*;

use crate::shell::by_centre;

/// What an axis factor `f(i, j)` becomes under the derivatives that fall
/// on it: every `[bra, ket]` count summing to at most four.
pub(crate) const KINDS: usize = 15;

/// Each kind's `[bra, ket]` derivative counts, and the kind of an axis
/// hit by `[bra][ket]` derivatives.
const TABLES: ([[usize; 2]; KINDS], [[usize; 5]; 5]) = {
    let mut hits = [[0; 2]; KINDS];
    let mut kind_of = [[0; 5]; 5];
    let mut next = 0;
    let mut na = 0;
    while na <= 4 {
        let mut nb = 0;
        while na + nb <= 4 {
            hits[next] = [na, nb];
            kind_of[na][nb] = next;
            next += 1;
            nb += 1;
        }
        na += 1;
    }
    (hits, kind_of)
};

/// Each kind's `[bra, ket]` derivative counts.
pub(crate) const HITS: [[usize; 2]; KINDS] = TABLES.0;

/// `f(i, j)` differentiated `na` times by the bra's centre (exponent `a`)
/// and `nb` times by the ket's (`b`): `f` is read to `i + na`, `j + nb`.
pub(crate) fn derived(
    a: f64,
    b: f64,
    [na, nb]: [usize; 2],
    i: usize,
    j: usize,
    f: &dyn Fn(usize, usize) -> f64,
) -> f64 {
    if na > 0 {
        by_centre(a, i, |x| derived(a, b, [na - 1, nb], x, j, f))
    } else if nb > 0 {
        by_centre(b, j, |y| derived(a, b, [0, nb - 1], i, y, f))
    } else {
        f(i, j)
    }
}

/// `f(i, j)` under each kind: `f` is read to `i + 4` and `j + 4`.
pub(crate) fn every_kind(
    a: f64,
    b: f64,
    i: usize,
    j: usize,
    f: &dyn Fn(usize, usize) -> f64,
) -> [f64; KINDS] {
    HITS.map(|hits| derived(a, b, hits, i, j, f))
}

/// One fourth derivative of a two-centre integral, by four of its six
/// coordinates: coordinate `3 side + axis`, side 0 the bra's centre and 1
/// the ket's.
pub(crate) struct Term {
    /// Each axis factor's kind.
    pub(crate) kinds: [usize; 3],
    /// The distinct orders of the four coordinates: 1 to 24.
    pub(crate) places: Vec<[usize; 4]>,
}

/// How many [`terms`] there are: the multisets of four out of six.
pub(crate) const TERMS: usize = 126;

/// The distinct fourth derivatives, their coordinates ascending in
/// dictionary order.
pub(crate) fn terms() -> Vec<Term> {
    let mut out = Vec::with_capacity(TERMS);
    for x in 0..6 {
        for y in x..6 {
            for z in y..6 {
                for t in z..6 {
                    let coords = [x, y, z, t];
                    let mut hits = [[0usize; 2]; 3];
                    for c in coords {
                        hits[c % 3][c / 3] += 1;
                    }
                    let mut places: Vec<[usize; 4]> = Vec::with_capacity(24);
                    for code in 0..256usize {
                        let order = [0, 1, 2, 3].map(|n| (code >> (2 * n)) & 3);
                        if (0..4).any(|n| !order.contains(&n)) {
                            continue;
                        }
                        let place = order.map(|at| coords[at]);
                        if !places.contains(&place) {
                            places.push(place);
                        }
                    }
                    out.push(Term {
                        kinds: hits.map(|[na, nb]| TABLES.1[na][nb]),
                        places,
                    });
                }
            }
        }
    }
    out
}

/// Where the four rows `r` (each `3 atom + axis`) start in a rank-4
/// tensor of `n3 = 3 n_atom` rows a side and `nc` components.
pub(crate) fn slot(n3: usize, nc: usize, r: [usize; 4]) -> usize {
    (((r[0] * n3 + r[1]) * n3 + r[2]) * n3 + r[3]) * nc
}

/// Adds each term's `nc` values, `acc[term * nc + c]`, into the tensor
/// `g` at every order of its four coordinates; `atoms` are the bra's and
/// the ket's.
pub(crate) fn scatter(
    g: &mut [f64],
    n3: usize,
    nc: usize,
    all: &[Term],
    atoms: [usize; 2],
    acc: &[f64],
) {
    for (term, v) in all.iter().zip(acc.chunks_exact(nc)) {
        for place in &term.places {
            let at = slot(n3, nc, place.map(|c| 3 * atoms[c / 3] + c % 3));
            g[at..at + nc].iter_mut().zip(v).for_each(|(o, x)| *o += x);
        }
    }
}

/// How many fourth derivatives one centre has: the multisets of four out
/// of its three axes.
pub(crate) const BRA: usize = 15;

/// The index among the [`BRA`] of the derivative taken `[nx][ny]` times
/// along x and y, and the rest of the four along z: xxxx, xxxy, xxxz,
/// xxyy, and on to zzzz.
const BY_COUNT: [[usize; 5]; 5] = {
    let mut table = [[0; 5]; 5];
    let mut next = 0;
    let mut nx = 5;
    while nx > 0 {
        nx -= 1;
        let mut ny = 5 - nx;
        while ny > 0 {
            ny -= 1;
            table[nx][ny] = next;
            next += 1;
        }
    }
    table
};

/// The fifteen fourth derivatives by the bra's centre of a product of
/// three axis factors, from `f[q][n]`, axis `q`'s factor differentiated
/// `n` times.
pub(crate) fn bra_fourth(f: [[f64; 5]; 3]) -> [f64; BRA] {
    let mut out = [0.0; BRA];
    for nx in 0..=4 {
        for ny in 0..=4 - nx {
            out[BY_COUNT[nx][ny]] = f[0][nx] * f[1][ny] * f[2][4 - nx - ny];
        }
    }
    out
}

/// Adds the bra's fifteen fourth derivatives `x` of a translationally
/// invariant integral between atoms `a` and `b`: each derivative moved to
/// the ket's centre changes the sign.
pub(crate) fn scatter_invariant(g: &mut [f64], n3: usize, a: usize, b: usize, x: &[f64; BRA]) {
    let atoms = [a, b];
    for sides in 0..16usize {
        let sign = if sides.count_ones() % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        let at = [0, 1, 2, 3].map(|n| 3 * atoms[(sides >> n) & 1]);
        for axes in 0..81usize {
            let k = [axes / 27, axes / 9 % 3, axes / 3 % 3, axes % 3];
            let count = |axis: usize| k.iter().filter(|&&q| q == axis).count();
            let rows = [0, 1, 2, 3].map(|n| at[n] + k[n]);
            g[slot(n3, 1, rows)] += sign * x[BY_COUNT[count(0)][count(1)]];
        }
    }
}

/// What `pair` writes into its own `len` numbers for each of `work`, on
/// rayon: `work.len() × len`, in `work`'s order.
pub(crate) fn per_pair(
    work: &[(usize, usize)],
    len: usize,
    pair: impl Fn(&mut [f64], usize, usize) + Sync,
) -> Vec<f64> {
    let mut out = vec![0.0; work.len() * len];
    out.par_chunks_mut(len)
        .zip(work)
        .for_each(|(x, &(a, b))| pair(x, a, b));
    out
}
