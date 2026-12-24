//! The triples' own part of the two source intermediates (#6251): the
//! T3 · T2 terms that make this CCSDT and not CCSDT-3.
//!
//! - [`intermediates`]: the two sums over a triple of their own, made once an
//!   iteration from every triple's amplitudes;
//! - [`quadratic_term`]: `S` of `notes/equations.md`'s `quadratic` for one
//!   triple, from them.
//!
//! `notes/quadratic.md` is the account.

use contracts::debug_requires;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::Space;
use rayon::prelude::*;

use crate::dense::spin_summed;
use crate::overlaps::{Doubles, Overlaps, Target, carried};
use crate::ring::add_placed;

/// The T3 part of `W^al_ij` and, its sign changed, of `W^ab_dj`.
#[derive(Clone, Debug, PartialEq)]
pub struct Intermediates {
    /// `V^a_l,ij = Σ_mde (ld|me) t̃_mij^ead` as coefficients over every
    /// redundant PAO, `μ̃ + nao l`, l an LMO: entry `[p][0]` with i ≤ j the
    /// orbitals of kept pair p, `[p][1]` with the two exchanged, which is
    /// empty for a diagonal pair.
    pub hole: Vec<[Vec<f64>; 2]>,
    /// `V^ab_d,j = Σ_lme (ld|me) t̃_mjl^eba` per LMO j, `a + n_j (b + n_j d)`
    /// in j's singles space.
    pub particle: Vec<Vec<f64>>,
}

impl Intermediates {
    /// `V^a_l,ij` of the LMOs i and j in either order.
    fn hole_of(&self, overlaps: &Overlaps<'_>, i: usize, j: usize) -> &[f64] {
        let (p, exchanged) = overlaps
            .bases
            .find(i, j)
            .expect("a triple's pairs are kept");
        &self.hole[p][usize::from(exchanged)]
    }
}

/// `lmos` without one `i` and one `j`, or `None` if they are not in it.
fn third(lmos: [usize; 3], i: usize, j: usize) -> Option<usize> {
    let mut rest = lmos.to_vec();
    for x in [i, j] {
        rest.remove(rest.iter().position(|&l| l == x)?);
    }
    rest.pop()
}

/// Triple u's exchange integrals `(ld|me)` in PNO(lm), e carried into u's
/// space and d into `to`'s: `e + n_u d`. `None` where lm is not kept.
fn exchange_in(
    overlaps: &Overlaps<'_>,
    exchange: &[Vec<f64>],
    [l, m]: [usize; 2],
    (e, d): (&Target, &Target),
) -> Option<Vec<f64>> {
    let (p, exchanged) = overlaps.bases.find(l, m)?;
    let space = &overlaps.bases.pair[p];
    let n = space.len();
    // Pair p's block has its first orbital's virtual fastest: e is m's.
    let k = if exchanged {
        exchange[p].clone()
    } else {
        transposed(&exchange[p], (n, n))
    };
    let (s_e, s_d) = (e.overlap(space), d.overlap(space));
    Some(carried(
        &k,
        [n; 2],
        [Some((&s_e, e.len())), Some((&s_d, d.len()))],
    ))
}

/// The two intermediates of the triples amplitudes `t3`, each triple's in
/// its own space.
///
/// `exchange` holds each kept pair's `(ia|jb)` in its PNOs, `a + n b`, weak
/// pairs too (`PairBlocks::exchange`). One rayon task a pair and one an LMO,
/// each adding its triples in their order, so the result is the same to the
/// bit at any thread count.
#[debug_requires(eq!(exchange.len(), overlaps.bases.pairs.len()), "each pair has its integrals")]
#[debug_requires(eq!(t3.len(), overlaps.triples.len()), "each triple has its amplitudes")]
#[must_use]
pub fn intermediates(
    overlaps: &Overlaps<'_>,
    exchange: &[Vec<f64>],
    t3: &[Vec<f64>],
) -> Intermediates {
    let pairs = &overlaps.bases.pairs;
    let hole = (0..pairs.len()).into_par_iter().map(|p| {
        let [i, j] = pairs[p];
        let one = |i, j| hole_of_pair(overlaps, exchange, t3, p, [i, j]);
        [one(i, j), if i == j { Vec::new() } else { one(j, i) }]
    });
    let particle = (0..overlaps.bases.n_lmo)
        .into_par_iter()
        .map(|j| particle_of(overlaps, exchange, t3, j));
    Intermediates {
        hole: hole.collect(),
        particle: particle.collect(),
    }
}

/// `V^a_l,ij` for i and j in this order, the orbitals of pair `p`.
fn hole_of_pair(
    overlaps: &Overlaps<'_>,
    exchange: &[Vec<f64>],
    t3: &[Vec<f64>],
    p: usize,
    [i, j]: [usize; 2],
) -> Vec<f64> {
    let (nao, n_lmo) = (overlaps.paos.nao, overlaps.bases.n_lmo);
    let mut out = vec![0.0; nao * n_lmo];
    for &u in &overlaps.of_pair[p] {
        let m = third(overlaps.triples.triples[u].lmos, i, j).expect("p is a pair of u");
        let (_, x) = overlaps.ordered(t3, [m, i, j]).expect("u is a triple");
        let (to, space) = (overlaps.target(u), &overlaps.spaces[u]);
        let n = space.len();
        // t̃_mij^ead at [(e, d), a].
        let mut tilde = vec![0.0; x.len()];
        add_placed(&mut tilde, &spin_summed(&x, n), n, [0, 2, 1]);
        let (mut lmos, mut k) = (Vec::new(), Vec::new());
        for l in 0..n_lmo {
            if let Some(block) = exchange_in(overlaps, exchange, [l, m], (&to, &to)) {
                lmos.push(l);
                k.extend(block);
            }
        }
        let v = matmul(&tilde, (n * n, n), true, &k, (n * n, lmos.len()), false);
        let c = matmul(
            &space.q,
            (space.paos.len(), n),
            false,
            &v,
            (n, lmos.len()),
            false,
        );
        for (&l, c) in lmos.iter().zip(c.chunks_exact(space.paos.len().max(1))) {
            let column = &mut out[nao * l..][..nao];
            for (&mu, c) in space.paos.iter().zip(c) {
                column[mu] += c;
            }
        }
    }
    out
}

/// `V^ab_d,j` of LMO `j`.
fn particle_of(
    overlaps: &Overlaps<'_>,
    exchange: &[Vec<f64>],
    t3: &[Vec<f64>],
    j: usize,
) -> Vec<f64> {
    let to = Target::new(overlaps.paos, &overlaps.bases.single[j]);
    let nj = to.len();
    // At [b, a, d] until the end.
    let mut sum = vec![0.0; nj * nj * nj];
    for (u, triple) in overlaps.triples.triples.iter().enumerate() {
        let Some(at) = triple.lmos.iter().position(|&l| l == j) else {
            continue;
        };
        let (first, second) = (triple.lmos[(at + 1) % 3], triple.lmos[(at + 2) % 3]);
        let mut orders = vec![[first, second]];
        if first != second {
            orders.push([second, first]);
        }
        let own = overlaps.target(u);
        let n = own.len();
        let mut part = vec![0.0; n * n * nj];
        for [m, l] in orders {
            let (_, x) = overlaps.ordered(t3, [m, j, l]).expect("u is a triple");
            let k = exchange_in(overlaps, exchange, [l, m], (&own, &to))
                .expect("a triple's pairs are kept");
            let tilde = spin_summed(&x, n);
            add(
                &mut part,
                1.0,
                &matmul(&tilde, (n, n * n), true, &k, (n, nj), false),
            );
        }
        let s = to.overlap(&overlaps.spaces[u]);
        let s = Some((s.as_slice(), nj));
        add(&mut sum, 1.0, &carried(&part, [n, n, nj], [s, s, None]));
    }
    let mut out = vec![0.0; sum.len()];
    add_placed(&mut out, &sum, nj, [1, 0, 2]);
    out
}

/// `S[quadratic]` of triple `t`, `a + n (b + n c)` in its space, the totally
/// symmetric part still in.
///
/// `to` is [`Overlaps::target`]`(t)` and `doubles` [`Overlaps::doubles_in`]'s;
/// `t2` holds each kept pair's doubles in its PNOs.
#[debug_requires(lt!(t, overlaps.occ.len()), "t is a triple")]
#[debug_requires(eq!(doubles.n, to.len()), "the doubles are in t's space")]
#[debug_requires(eq!(doubles.no, overlaps.occ[t].len()), "the doubles are over t's list")]
#[debug_requires(eq!(t2.len(), overlaps.bases.pairs.len()), "each pair has its doubles")]
#[must_use]
pub fn quadratic_term(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    doubles: &Doubles,
    t2: &[Vec<f64>],
    intermediates: &Intermediates,
) -> Vec<f64> {
    let (n, no) = (to.len(), doubles.no);
    let (nn, nao) = (n * n, overlaps.paos.nao);
    let (lmos, ends, list) = (
        overlaps.triples.triples[t].lmos,
        overlaps.ends[t],
        &overlaps.occ[t],
    );
    let mut out = vec![0.0; nn * n];
    for q in 0..3 {
        // −Σ_d V^ab_d,q t_pr^dc, a on p, b on q, c on r, d in q's singles
        // space.
        let single = &overlaps.bases.single[lmos[q]];
        let nq = single.len();
        let s = to.overlap(single);
        let s = Some((s.as_slice(), n));
        let v = &intermediates.particle[lmos[q]];
        let v = carried(v, [nq; 3], [s, s, None]);
        let of_q = Target::new(overlaps.paos, single);
        let (one, two) = ((q + 1) % 3, (q + 2) % 3);
        for [p, r] in [[one, two], [two, one]] {
            let (pair, exchanged) = overlaps
                .bases
                .find(lmos[p], lmos[r])
                .expect("a triple's pairs are kept");
            let space = &overlaps.bases.pair[pair];
            let np = space.len();
            let x = if exchanged {
                transposed(&t2[pair], (np, np))
            } else {
                t2[pair].clone()
            };
            let (s_d, s_c) = (of_q.overlap(space), to.overlap(space));
            let x = carried(&x, [np; 2], [Some((&s_d, nq)), Some((&s_c, n))]);
            let term = matmul(&v, (nn, nq), false, &x, (nq, n), false);
            add_placed(&mut out, &negated(term), n, [p, q, r]);

            // −Σ_l V^a_l,pr t_lq^cb, a on p, c on r (the amplitude's l is in
            // r's place) and b on q.
            let hole = intermediates.hole_of(overlaps, lmos[p], lmos[r]);
            let of_list = Space {
                paos: (0..nao).collect(),
                q: list
                    .iter()
                    .flat_map(|&l| &hole[nao * l..][..nao])
                    .copied()
                    .collect(),
                fock: Vec::new(),
            };
            let hole = to.overlap(&of_list);
            let term = matmul(doubles.of(ends[q]), (nn, no), false, &hole, (n, no), true);
            add_placed(&mut out, &negated(term), n, [q, r, p]);
        }
    }
    out
}

fn negated(mut x: Vec<f64>) -> Vec<f64> {
    x.iter_mut().for_each(|x| *x = -*x);
    x
}
