//! The triples residual's particle–particle ladder (#6249): the term `pp` of
//! `notes/equations.md`, entirely in the triple's own TNOs. For a triple ijk,
//! `S` applied and `Π` not,
//!
//! `Σ_de V^ab_de t_ijk^dec + Σ_de V^ac_de t_ijk^dbe + Σ_de V^bc_de t_ijk^ade`,
//! `V^ab_de = (ad|be)~ + Σ_lm (ld|me) t_lm^ab`.
//!
//! `(ad|be)~` is made a slab of e at a time, and the second part of V is
//! never made. `notes/ladder.md` has the costs.

use contracts::debug_requires;
use fb_core::{eq, le};
use fb_dlpno_ccsd::dress::swapped;
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};

use crate::blocks::TripleBlocks;
use crate::overlaps::Doubles;

/// The most of `(ad|be)~` one call holds, in bytes.
const SLAB_BYTES: usize = 32 << 20;

/// The term of the triple of the dressed `blocks`, at `a + n (b + n c)`, from
/// its amplitudes `t` in the same layout and the `doubles` of its list in its
/// space.
#[debug_requires(eq!(t.len(), blocks.n.pow(3)), "t is over the triple's orbitals")]
#[debug_requires(eq!([doubles.n, doubles.no], [blocks.n, blocks.occ.len()]), "the doubles are the triple's")]
#[must_use]
pub fn pp_term(blocks: &TripleBlocks, doubles: &Doubles, t: &[f64]) -> Vec<f64> {
    let one = 8 * blocks.n.pow(3).max(1);
    pp_term_in_slabs(blocks, doubles, t, (SLAB_BYTES / one).max(1))
}

/// [`pp_term`] with `(ad|be)~` made for `width` e at a time: the whole of it
/// at `width = blocks.n`.
#[debug_requires(le!(1, width), "a slab holds an e")]
#[debug_requires(eq!(t.len(), blocks.n.pow(3)), "t is over the triple's orbitals")]
#[debug_requires(eq!([doubles.n, doubles.no], [blocks.n, blocks.occ.len()]), "the doubles are the triple's")]
#[must_use]
pub fn pp_term_in_slabs(
    blocks: &TripleBlocks,
    doubles: &Doubles,
    t: &[f64],
    width: usize,
) -> Vec<f64> {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    if n == 0 {
        return Vec::new();
    }
    let nn = n * n;
    // The two contracted indices of each pair first, the third to the side:
    // x = c of t^dec, then b of t^dbe, then a of t^ade, at d + n (x + 3 n e).
    let mut sides = Vec::with_capacity(3 * n * nn);
    for e in 0..n {
        for c in 0..n {
            sides.extend_from_slice(&t[n * (e + n * c)..][..n]);
        }
        let last = &t[nn * e..][..nn];
        sides.extend_from_slice(last);
        sides.extend(transposed(last, (n, n)));
    }
    let slabs = Slabs {
        naux,
        n,
        columns: 3 * n,
        sides: &sides,
        width,
    };
    let mut y = slabs.contracted(&swapped(&blocks.vv, naux, n), &blocks.vv);
    // Σ_de (ld|me) t^dec against t_lm^ab, whose l is the slower orbital.
    let z = slabs.contracted(&blocks.ov, &swapped(&blocks.ov, naux, n));
    let z: Vec<f64> = z
        .chunks_exact((no * no).max(1))
        .flat_map(|z| transposed(z, (no, no)))
        .collect();
    let d = (nn, no * no);
    add(
        &mut y,
        1.0,
        &matmul(&doubles.values, d, false, &z, (no * no, 3 * n), false),
    );

    // y holds [(a, b), c], [(a, c), b] and [(b, c), a].
    let (ab, rest) = y.split_at(n * nn);
    let (ac, bc) = rest.split_at(n * nn);
    let mut out = ab.to_vec();
    add(&mut out, 1.0, &swapped(ac, n, n));
    add(&mut out, 1.0, &transposed(bc, (nn, n)));
    out
}

/// The amplitudes a ladder contracts, and how.
struct Slabs<'a> {
    naux: usize,
    n: usize,
    /// The extent of x.
    columns: usize,
    /// At `d + n (x + columns e)`.
    sides: &'a [f64],
    /// The e of one slab.
    width: usize,
}

impl Slabs<'_> {
    /// `Σ_de (Σ_K left^K_dp right^K_qe) sides_dxe` at `p + n_p (q + n_p x)`:
    /// `left` at `K + naux (d + n p)`, `right` at `K + naux (q + n_p e)`.
    fn contracted(&self, left: &[f64], right: &[f64]) -> Vec<f64> {
        let (naux, n, columns) = (self.naux, self.n, self.columns);
        let rows = left.len() / naux;
        let pq = (rows / n).pow(2);
        let mut out = vec![0.0; pq * columns];
        let slab = naux * (rows / n) * self.width;
        let sides = self.sides.chunks(n * columns * self.width);
        for (right, sides) in right.chunks(slab).zip(sides) {
            let d = (naux, right.len() / naux);
            let v = matmul(left, (naux, rows), true, right, d, false);
            for (v, sides) in v.chunks_exact(n * pq).zip(sides.chunks_exact(n * columns)) {
                let d = (n, columns);
                add(&mut out, 1.0, &matmul(v, (n, pq), true, sides, d, false));
            }
        }
        out
    }
}
