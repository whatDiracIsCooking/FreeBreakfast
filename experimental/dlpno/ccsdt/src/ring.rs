//! The triples residual's particle–hole terms (#6250).
//!
//! [`ring_term`] is `S` of `notes/equations.md`'s `ring` for one triple,
//! everything in its own TNOs. The three contractions there are, for an end
//! p, the other two q and r and each l in p's place,
//!
//! `Σ_ld [Z_ladp t̃_lqr^dbc − Y_lapd t_lqr^dbc − Y_lbpd t_lqr^adc − Y_lcpd t_lqr^abd]`
//!
//! with a on p, b on q and c on r, and `Z = ½ (X + Y)`. `notes/ring.md` is
//! the account.

use contracts::debug_requires;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::linalg::{add, matmul};

use crate::blocks::TripleBlocks;
use crate::dense::spin_summed;
use crate::overlaps::{Doubles, Overlaps, Target};

/// The three ends with each first once, the other two after it in turn.
const CYCLES: [[usize; 3]; 3] = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];

/// One end's integrals over the list, each `a + n (d + n l)`.
struct Integrals {
    /// `Y_lapd = (lp|ad)~ − Σ_me (md|le) t_pm^ea`.
    y: Vec<f64>,
    /// `Z_ladp = (ld|ap)~ + Σ_me [(ld|me) u_mp^ea − (md|le) t_mp^ea]`.
    z: Vec<f64>,
}

/// `out[x_0, x_1, x_2] += x[x_at[0], x_at[1], x_at[2]]`, both `n³`, the
/// first index the fastest: index m of `x` is index `at[m]` of `out`.
pub(crate) fn add_placed(out: &mut [f64], x: &[f64], n: usize, at: [usize; 3]) {
    let [s0, s1, s2] = at.map(|place| [1, n, n * n][place]);
    for (row, x) in x.chunks_exact(n.max(1)).enumerate() {
        let start = s1 * (row % n) + s2 * (row / n);
        for (a, x) in x.iter().enumerate() {
            out[start + s0 * a] += x;
        }
    }
}

/// The transpose of each `n × n` block of `x`.
fn blocks_transposed(x: &[f64], n: usize) -> Vec<f64> {
    let blocks = x.chunks_exact((n * n).max(1));
    blocks
        .flat_map(|x| (0..n * n).map(move |at| x[at / n + n * (at % n)]))
        .collect()
}

/// Every end's [`Integrals`], from the dressed blocks and the doubles.
fn integrals(blocks: &TripleBlocks, doubles: &Doubles, summed: &Doubles) -> [Integrals; 3] {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (size, nn) = (n * no, n * n);
    // (ld|me) at [(d, l), (e, m)] and (md|le) at the same place, each
    // symmetric.
    let ov = (&blocks.ov[..], (naux, size));
    let direct = matmul(ov.0, ov.1, true, ov.0, ov.1, false);
    let mut exchange = Vec::with_capacity(direct.len());
    for em in 0..size {
        let (e, m) = (em % n, em / n);
        for l in 0..no {
            let start = n * m + size * (e + n * l);
            exchange.extend_from_slice(&direct[start..][..n]);
        }
    }
    [0, 1, 2].map(|end| {
        let p = blocks.ends[end];
        let by_pair = |x: &[f64], k: &[f64]| matmul(x, (n, size), false, k, (size, size), false);
        let oo = &blocks.oo[naux * no * end..][..naux * no];
        let mut y = matmul(&blocks.vv, (naux, nn), true, oo, (naux, no), false);
        add(
            &mut y,
            -1.0,
            &by_pair(&blocks_transposed(doubles.of(p), n), &exchange),
        );
        let vo = &blocks.vo[naux * n * end..][..naux * n];
        let mut z = matmul(vo, (naux, n), true, ov.0, ov.1, false);
        add(&mut z, 1.0, &by_pair(summed.of(p), &direct));
        add(&mut z, -1.0, &by_pair(doubles.of(p), &exchange));
        Integrals { y, z }
    })
}

/// `S[ring]` of triple `t`, `a + n (b + n c)` in its space, the totally
/// symmetric part still in.
///
/// `to` is [`Overlaps::target`]`(t)`, `blocks` the triple's dressed blocks,
/// `doubles` [`Overlaps::doubles_in`]'s and `summed` their
/// [`Doubles::spin_summed`]; `t3` holds every triple's amplitudes in its own
/// space.
#[debug_requires(lt!(t, overlaps.occ.len()), "t is a triple")]
#[debug_requires(eq!(blocks.pair, overlaps.triples.triples[t].lmos), "the blocks are t's")]
#[debug_requires(eq!([to.len(), doubles.n, summed.n], [blocks.n; 3]), "all are in one space")]
#[debug_requires(eq!([doubles.no, summed.no], [blocks.occ.len(); 2]), "the doubles are over t's list")]
#[must_use]
pub fn ring_term(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    blocks: &TripleBlocks,
    doubles: &Doubles,
    summed: &Doubles,
    t3: &[Vec<f64>],
) -> Vec<f64> {
    let n = blocks.n;
    let nn = n * n;
    let ends = integrals(blocks, doubles, summed);
    let mut out = vec![0.0; nn * n];
    for (order, ends) in CYCLES.into_iter().zip(&ends) {
        let [_, q, r] = order.map(|e| blocks.pair[e]);
        // a on p, b on q, c on r.
        let mut term = vec![0.0; nn * n];
        for (at, &l) in blocks.occ.iter().enumerate() {
            let Some(x) = overlaps.carried3(t3, [l, q, r], to) else {
                continue;
            };
            let (y, z) = (&ends.y[nn * at..][..nn], &ends.z[nn * at..][..nn]);
            let d = (n, nn);
            let tilde = spin_summed(&x, n);
            add(&mut term, 1.0, &matmul(z, (n, n), false, &tilde, d, false));
            add(&mut term, -1.0, &matmul(y, (n, n), false, &x, d, false));
            for (term, x) in term
                .chunks_exact_mut(nn.max(1))
                .zip(x.chunks_exact(nn.max(1)))
            {
                add(term, -1.0, &matmul(x, (n, n), false, y, (n, n), true));
            }
            add(
                &mut term,
                -1.0,
                &matmul(&x, (nn, n), false, y, (n, n), true),
            );
        }
        add_placed(&mut out, &term, n, order);
    }
    out
}
