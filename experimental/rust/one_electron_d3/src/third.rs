//! What the third derivatives share: an axis factor under the derivatives
//! that fall on it, the 56 distinct third derivatives of a two-centre
//! integral by its centres, where each lands in the rank-3 tensor, and
//! the rayon loop over shell pairs.

use rayon::prelude::*;

use crate::shell::by_centre;

/// What an axis factor `f(i, j)` becomes under the derivatives that fall
/// on it: every `[bra, ket]` count summing to at most three.
pub(crate) const KINDS: usize = 10;

/// Each kind's `[bra, ket]` derivative counts.
pub(crate) const HITS: [[usize; 2]; KINDS] = [
    [0, 0],
    [1, 0],
    [0, 1],
    [2, 0],
    [1, 1],
    [0, 2],
    [3, 0],
    [2, 1],
    [1, 2],
    [0, 3],
];

/// The kind of an axis hit by `[bra][ket]` derivatives.
const KIND_OF: [[usize; 4]; 4] = [[0, 2, 5, 9], [1, 4, 8, 0], [3, 7, 0, 0], [6, 0, 0, 0]];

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

/// `f(i, j)` under each kind: `f` is read to `i + 3` and `j + 3`.
pub(crate) fn ten(
    a: f64,
    b: f64,
    i: usize,
    j: usize,
    f: &dyn Fn(usize, usize) -> f64,
) -> [f64; KINDS] {
    HITS.map(|hits| derived(a, b, hits, i, j, f))
}

/// One third derivative of a two-centre integral, by three of its six
/// coordinates: coordinate `3 side + axis`, side 0 the bra's centre and 1
/// the ket's.
pub(crate) struct Term {
    /// The three coordinates, ascending.
    pub(crate) coords: [usize; 3],
    /// Each axis factor's kind.
    pub(crate) kinds: [usize; 3],
    /// The distinct orders of `coords`: 1, 3 or 6.
    places: Vec<[usize; 3]>,
}

/// How many [`terms`] there are: the multisets of three out of six.
pub(crate) const TERMS: usize = 56;

/// The distinct third derivatives, `coords` ascending in dictionary
/// order.
pub(crate) fn terms() -> Vec<Term> {
    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut out = Vec::with_capacity(TERMS);
    for x in 0..6 {
        for y in x..6 {
            for z in y..6 {
                let coords = [x, y, z];
                let mut hits = [[0usize; 2]; 3];
                for c in coords {
                    hits[c % 3][c / 3] += 1;
                }
                let mut places: Vec<[usize; 3]> = Vec::with_capacity(6);
                for order in ORDERS {
                    let place = order.map(|at| coords[at]);
                    if !places.contains(&place) {
                        places.push(place);
                    }
                }
                out.push(Term {
                    coords,
                    kinds: hits.map(|[na, nb]| KIND_OF[na][nb]),
                    places,
                });
            }
        }
    }
    out
}

/// Where the triple of rows `r` (each `3 atom + axis`) starts in a rank-3
/// tensor of `n3 = 3 n_atom` rows a side and `nc` components.
pub(crate) fn slot(n3: usize, nc: usize, r: [usize; 3]) -> usize {
    ((r[0] * n3 + r[1]) * n3 + r[2]) * nc
}

/// Adds each term's `nc` values, `acc[term * nc + c]`, into the tensor
/// `g` at every order of its three coordinates; `atoms` are the bra's and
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

/// The index of the axes `k <= l <= m` among the ten third derivatives
/// by one centre: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz.
const CUBED: [[[usize; 3]; 3]; 3] = {
    let mut table = [[[0; 3]; 3]; 3];
    let mut next = 0;
    let mut k = 0;
    while k < 3 {
        let mut l = k;
        while l < 3 {
            let mut m = l;
            while m < 3 {
                table[k][l][m] = next;
                table[k][m][l] = next;
                table[l][k][m] = next;
                table[l][m][k] = next;
                table[m][k][l] = next;
                table[m][l][k] = next;
                next += 1;
                m += 1;
            }
            l += 1;
        }
        k += 1;
    }
    table
};

/// The ten third derivatives by the bra's centre of a product of three
/// axis factors, from `f[q][n]`, axis `q`'s factor differentiated `n`
/// times.
pub(crate) fn bra_cubed(f: [[f64; 4]; 3]) -> [f64; 10] {
    let mut out = [0.0; 10];
    for k in 0..3 {
        for l in k..3 {
            for m in l..3 {
                let mut n = [0usize; 3];
                n[k] += 1;
                n[l] += 1;
                n[m] += 1;
                out[CUBED[k][l][m]] = f[0][n[0]] * f[1][n[1]] * f[2][n[2]];
            }
        }
    }
    out
}

/// Adds the bra's ten third derivatives `x` of a translationally
/// invariant integral between atoms `a` and `b`: each derivative moved to
/// the ket's centre changes the sign.
pub(crate) fn scatter_invariant(g: &mut [f64], n3: usize, a: usize, b: usize, x: &[f64; 10]) {
    let atoms = [a, b];
    for sides in 0..8usize {
        let sign = if sides.count_ones() % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        let at = [0, 1, 2].map(|n| 3 * atoms[(sides >> n) & 1]);
        for k in 0..3 {
            for l in 0..3 {
                for m in 0..3 {
                    g[slot(n3, 1, [at[0] + k, at[1] + l, at[2] + m])] += sign * x[CUBED[k][l][m]];
                }
            }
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
