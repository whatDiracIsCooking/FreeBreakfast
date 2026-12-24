//! The oracle: dense T1-dressed DF-CCSDT in any orthonormal orbitals (#6237,
//! #6242), over `fb_dlpno_ccsd::dense`'s [`Integrals`] and [`Amplitudes`].
//! Nothing assumes a diagonal Fock block. `notes/equations.md` has the
//! equations; each named term of the triples residual is one function here,
//! and the TNO-basis modules are checked against it term by term.
//!
//! - [`Triples`]: `t_ijk^abc`, or anything of its shape;
//!   [`random_amplitudes`], seeded ones with the right symmetries;
//! - [`source_particle_term`], [`source_hole_term`], [`fock_term`],
//!   [`pp_term`], [`hh_term`], [`ring_term`], [`quadratic_term`]: the
//!   residual's seven parts. Each reads **dressed** integrals
//!   (`fb_dlpno_ccsd::dense::dress`) and returns its own contribution
//!   **[`assembled`]**: summed over the six simultaneous permutations of
//!   (a, i), (b, j), (c, k), and less its totally symmetric part. The seven
//!   add up to [`triples_residual`];
//! - [`feedback_singles`], [`feedback_fock`], [`feedback_particle`],
//!   [`feedback_hole`]: what the triples add to ccsd's two residuals, from
//!   dressed integrals too, and [`feedback`], their sum;
//! - [`t0_energy`]: the semicanonical (T0) energy, triple by triple;
//! - [`residuals`], [`solve`]: assembled over **undressed** integrals;
//! - [`assembled`], [`symmetrized`], [`remove_symmetric`] and
//!   [`spin_summed`]: those steps on their own. The last two take one
//!   triple's `v × v × v` block as well as all of them.
//!
//! Every contraction is one matrix product (`Labelled::contract`), written
//! with the note's own index letters.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::dense::{self as ccsd, Amplitudes, Block, Integrals};
use fb_dlpno_ccsd::linalg::{add, eigh, par_matmul, transposed};
use fb_dlpno_mp2::residual::extrapolate;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use rayon::prelude::*;

use crate::goldens::n_triples;

/// Closed-shell triples amplitudes, or a residual, for every ordered triple.
#[derive(Clone, Debug)]
pub struct Triples {
    /// Occupied orbitals.
    pub o: usize,
    /// Virtual orbitals.
    pub v: usize,
    /// `t_ijk^abc` at `a + v (b + v (c + v (i + o (j + o k))))`: one
    /// `v × v × v` block per ordered triple, a on i, b on j, c on k.
    pub t3: Vec<f64>,
}

impl Triples {
    /// All zero.
    #[must_use]
    pub fn zeros(o: usize, v: usize) -> Triples {
        Triples {
            o,
            v,
            t3: vec![0.0; (o * v).pow(3)],
        }
    }

    /// The golden's array `t3[ijk, a, b, c]`, first index fastest, over
    /// i ≤ j ≤ k in the order of [`crate::goldens::triple_index`].
    #[debug_requires(eq!(t3.len(), n_triples(o) * v.pow(3)), "t3 is a block per i ≤ j ≤ k")]
    #[must_use]
    pub fn from_golden(o: usize, v: usize, t3: &[f64]) -> Triples {
        let vvv = v.pow(3);
        Triples::from_sorted(o, v, &transposed(t3, (t3.len() / vvv.max(1), vvv)))
    }

    /// The blocks of i ≤ j ≤ k alone, in the order of
    /// [`crate::goldens::triple_index`].
    fn sorted(&self) -> Vec<f64> {
        sorted_triples(self.o)
            .flat_map(|[i, j, k]| self.block(i, j, k).iter().copied())
            .collect()
    }

    /// Every ordered triple from [`Triples::sorted`]'s blocks.
    fn from_sorted(o: usize, v: usize, blocks: &[f64]) -> Triples {
        let vvv = v.pow(3);
        let mut out = Triples::zeros(o, v);
        for ([i, j, k], block) in sorted_triples(o).zip(blocks.chunks_exact(vvv.max(1))) {
            for c in 0..v {
                for b in 0..v {
                    for a in 0..v {
                        let x = block[a + v * (b + v * c)];
                        // The six orders of the three (orbital, virtual) pairs.
                        for [(i, a), (j, b), (k, c)] in [
                            [(i, a), (j, b), (k, c)],
                            [(j, b), (i, a), (k, c)],
                            [(k, c), (j, b), (i, a)],
                            [(i, a), (k, c), (j, b)],
                            [(j, b), (k, c), (i, a)],
                            [(k, c), (i, a), (j, b)],
                        ] {
                            out.t3[a + v * (b + v * (c + v * (i + o * (j + o * k))))] = x;
                        }
                    }
                }
            }
        }
        out
    }

    /// The block `t_ijk`, `v × v × v`, a (i's) fastest.
    #[must_use]
    pub fn block(&self, i: usize, j: usize, k: usize) -> &[f64] {
        let vvv = self.v.pow(3);
        &self.t3[vvv * (i + self.o * (j + self.o * k))..][..vvv]
    }

    /// The same in the rotated orbitals of [`Integrals::rotated`].
    #[debug_requires(eq!(u_occ.len(), self.o * self.o), "u_occ is o × o")]
    #[debug_requires(eq!(u_vir.len(), self.v * self.v), "u_vir is v × v")]
    #[must_use]
    pub fn rotated(&self, u_occ: &[f64], u_vir: &[f64]) -> Triples {
        // Each product transforms the first index and puts it last, so six
        // of them restore the order.
        let mut x = self.t3.clone();
        for (u, n) in [(u_vir, self.v), (u_occ, self.o)] {
            for _ in 0..3 {
                x = par_matmul(&x, (n, x.len() / n), true, u, (n, n));
            }
        }
        Triples { t3: x, ..*self }
    }
}

/// The triples i ≤ j ≤ k of `o` orbitals, k fastest.
fn sorted_triples(o: usize) -> impl Iterator<Item = [usize; 3]> {
    (0..o).flat_map(move |i| (i..o).flat_map(move |j| (j..o).map(move |k| [i, j, k])))
}

/// Seeded random amplitudes with elements of the order of `scale`:
/// `t_ij^ab = t_ji^ba`, and the triples unchanged by the simultaneous
/// permutations and with no totally symmetric part, as [`assembled`] leaves
/// them.
#[must_use]
pub fn random_amplitudes(o: usize, v: usize, scale: f64, seed: u64) -> (Amplitudes, Triples) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut random =
        |n: usize| -> Vec<f64> { (0..n).map(|_| rng.random_range(-scale..scale)).collect() };
    let t1 = random(o * v);
    let x = random((o * v).pow(2));
    let l = Labelled { o, v };
    let mut t2 = l.permuted("baji", &x, "abij");
    add(&mut t2, 1.0, &x);
    t2.iter_mut().for_each(|x| *x *= 0.5);
    let t3 = random((o * v).pow(3));
    let mut triples = assembled(&Triples { o, v, t3 });
    triples.t3.iter_mut().for_each(|x| *x /= 6.0);
    (Amplitudes { o, v, t1, t2 }, triples)
}

/// The six places of the element (a, b, c) of a `v × v × v` block under the
/// permutations of its indices.
fn places(v: usize, a: usize, b: usize, c: usize) -> [usize; 6] {
    let at = |a: usize, b: usize, c: usize| a + v * (b + v * c);
    [
        at(a, b, c),
        at(b, a, c),
        at(c, b, a),
        at(a, c, b),
        at(b, c, a),
        at(c, a, b),
    ]
}

/// `out[a, b, c] = f(places(a, b, c))` for every element of each
/// `v × v × v` block of `x`, `f` over that block.
fn each_block(x: &[f64], v: usize, f: impl Fn(&[f64], [usize; 6]) -> f64 + Sync) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    let vvv = v.pow(3).max(1);
    out.par_chunks_exact_mut(vvv)
        .zip(x.par_chunks_exact(vvv))
        .for_each(|(out, x)| {
            for c in 0..v {
                for b in 0..v {
                    for a in 0..v {
                        out[a + v * (b + v * c)] = f(x, places(v, a, b, c));
                    }
                }
            }
        });
    out
}

/// `t̃^abc = 2 t^abc − t^bac − t^cba` of each `v × v × v` block of `t`, a
/// fastest: the closed-shell combination summed over the spin of the first
/// (virtual, occupied) pair.
#[debug_requires(v == 0 || t.len().is_multiple_of(v.pow(3)), "t is whole blocks")]
#[must_use]
pub fn spin_summed(t: &[f64], v: usize) -> Vec<f64> {
    each_block(t, v, |t, p| 2.0 * t[p[0]] - t[p[1]] - t[p[2]])
}

/// `r^abc − (1/6) Σ_P r^P(abc)` of each `v × v × v` block of `r`: the
/// projection off the totally symmetric part, which no closed-shell triple
/// has. It commutes with [`symmetrized`] and with a change of the virtual
/// basis.
#[debug_requires(v == 0 || r.len().is_multiple_of(v.pow(3)), "r is whole blocks")]
#[must_use]
pub fn remove_symmetric(r: &[f64], v: usize) -> Vec<f64> {
    each_block(r, v, |r, p| {
        r[p[0]] - p.iter().map(|&at| r[at]).sum::<f64>() / 6.0
    })
}

/// `S[x]`: the sum of `x` over the six simultaneous permutations of
/// (a, i), (b, j), (c, k), with no factor.
#[must_use]
pub fn symmetrized(x: &Triples) -> Triples {
    let (o, v) = (x.o, x.v);
    let mut out = Triples::zeros(o, v);
    out.t3
        .par_chunks_exact_mut(v.pow(3).max(1))
        .enumerate()
        .for_each(|(ijk, out)| {
            let (i, j, k) = (ijk % o, ijk / o % o, ijk / (o * o));
            // In the order of `places`.
            let blocks = [
                x.block(i, j, k),
                x.block(j, i, k),
                x.block(k, j, i),
                x.block(i, k, j),
                x.block(j, k, i),
                x.block(k, i, j),
            ];
            for c in 0..v {
                for b in 0..v {
                    for a in 0..v {
                        out[a + v * (b + v * c)] = blocks
                            .iter()
                            .zip(places(v, a, b, c))
                            .map(|(x, at)| x[at])
                            .sum();
                    }
                }
            }
        });
    out
}

/// A raw contribution as it enters the residual: [`symmetrized`], then
/// [`remove_symmetric`], the blocks i = j = k (rounding by then) set to zero.
#[must_use]
pub fn assembled(raw: &Triples) -> Triples {
    let (o, v) = (raw.o, raw.v);
    let mut t3 = remove_symmetric(&symmetrized(raw).t3, v);
    for i in 0..o {
        let at = v.pow(3) * (i + o * (i + o * i));
        t3[at..at + v.pow(3)].fill(0.0);
    }
    Triples { o, v, t3 }
}

/// Arrays whose indices are named by a label each, the first the fastest:
/// a to h virtual, i to o occupied, as in the note.
#[derive(Clone, Copy)]
struct Labelled {
    o: usize,
    v: usize,
}

impl Labelled {
    /// The extent of a label.
    fn extent(self, label: char) -> usize {
        match block_of(label) {
            Block::Occ => self.o,
            Block::Vir => self.v,
        }
    }

    /// The elements of an array of these labels.
    fn len(self, labels: &str) -> usize {
        labels.chars().map(|c| self.extent(c)).product()
    }

    /// `x`, its indices `from`, in the order `to`.
    #[debug_requires(eq!(x.len(), self.len(from)), "x has the labels' shape")]
    #[debug_requires(from.len() == to.len() && from.chars().all(|c| to.contains(c)), "to permutes from")]
    fn permuted(self, from: &str, x: &[f64], to: &str) -> Vec<f64> {
        if from == to {
            return x.to_vec();
        }
        // Each index of `to`: its extent, and its stride in x.
        let axes: Vec<(usize, usize)> = to
            .chars()
            .map(|c| {
                let before = from.split(c).next().unwrap_or_default();
                (self.extent(c), self.len(before))
            })
            .collect();
        let mut out = vec![0.0; x.len()];
        let (Some((&(n, step), rest)), Some(&(slowest, _))) = (axes.split_first(), axes.last())
        else {
            return out;
        };
        let part = x.len() / slowest.max(1);
        let parts = out.par_chunks_mut(part.max(1)).enumerate();
        parts.for_each(|(first, out)| {
            for (row, out) in out.chunks_exact_mut(n).enumerate() {
                let mut row = row + first * (part / n);
                let mut at = 0;
                for &(extent, stride) in rest {
                    at += stride * (row % extent);
                    row /= extent;
                }
                for (out, x) in out.iter_mut().zip(x[at..].iter().step_by(step)) {
                    *out = *x;
                }
            }
        });
        out
    }

    /// `Σ a b` over the labels `a` and `b` share, in the order `out`, by one
    /// matrix product.
    #[debug_requires(out.chars().all(|c| a.0.contains(c) != b.0.contains(c)), "every label out is in one factor")]
    fn contract(self, a: (&str, &[f64]), b: (&str, &[f64]), out: &str) -> Vec<f64> {
        let free = |x: &str| -> String { out.chars().filter(|&c| x.contains(c)).collect() };
        let (rows, columns) = (free(a.0), free(b.0));
        // In the larger factor's own order, so that it may need no copy.
        let larger = if a.1.len() > b.1.len() { a.0 } else { b.0 };
        let summed: String = larger.chars().filter(|&c| !out.contains(c)).collect();
        let (left, right) = (format!("{rows}{summed}"), format!("{summed}{columns}"));
        let (copy_a, copy_b);
        let x = if left == a.0 {
            a.1
        } else {
            copy_a = self.permuted(a.0, a.1, &left);
            &copy_a
        };
        let y = if right == b.0 {
            b.1
        } else {
            copy_b = self.permuted(b.0, b.1, &right);
            &copy_b
        };
        let inner = self.len(&summed);
        let product = par_matmul(
            x,
            (self.len(&rows), inner),
            false,
            y,
            (inner, self.len(&columns)),
        );
        let made = format!("{rows}{columns}");
        if made == out {
            product
        } else {
            self.permuted(&made, &product, out)
        }
    }
}

/// The orbitals a label runs over.
fn block_of(label: char) -> Block {
    if label < 'i' { Block::Vir } else { Block::Occ }
}

/// `(pq|rs)` of the four labels `pqrs`.
fn eri(d: &Integrals, labels: &str) -> Vec<f64> {
    let mut blocks = labels.chars().map(block_of);
    d.four_index(std::array::from_fn(|_| blocks.next().unwrap_or(Block::Occ)))
}

/// What every term reads: dressed integrals by label, the doubles as `t_ij^ab`
/// = `"abij"` and `u = 2 t_ij^ab − t_ij^ba`.
struct Terms<'a> {
    d: &'a Integrals,
    t: &'a [f64],
    u: Vec<f64>,
    l: Labelled,
}

impl<'a> Terms<'a> {
    #[debug_requires(eq!([t.o, t.v], [d.o, d.v]), "the amplitudes are over the integrals' orbitals")]
    fn new(d: &'a Integrals, t: &'a Amplitudes) -> Terms<'a> {
        let l = Labelled { o: d.o, v: d.v };
        let mut u = l.permuted("abij", &t.t2, "baij");
        u.iter_mut().zip(&t.t2).for_each(|(u, t)| *u = 2.0 * t - *u);
        let t = &t.t2;
        Terms { d, t, u, l }
    }

    /// [`eri`] of the integrals.
    fn eri(&self, labels: &str) -> Vec<f64> {
        eri(self.d, labels)
    }

    /// `x += scale Σ (integral) (amplitude)`, `x` of the labels `out`.
    fn add(&self, x: &mut [f64], out: &str, scale: f64, integral: &str, by: (&str, &[f64])) {
        let term = self.l.contract((integral, &self.eri(integral)), by, out);
        add(x, scale, &term);
    }

    /// The sum of raw contributions that `terms` adds to, [`assembled`].
    fn assembled(&self, terms: impl FnOnce(&Self, &mut Triples)) -> Triples {
        let mut raw = Triples::zeros(self.d.o, self.d.v);
        terms(self, &mut raw);
        assembled(&raw)
    }

    /// `raw += scale Σ a b`.
    fn raw(&self, raw: &mut Triples, scale: f64, a: (&str, &[f64]), b: (&str, &[f64])) {
        let term = self.l.contract(a, b, "abcijk");
        raw.t3
            .par_iter_mut()
            .zip(&term)
            .for_each(|(x, y)| *x += scale * y);
    }

    /// `Σ_d W^ab_dj t_ik^dc` of a particle intermediate, labels `abdj`.
    fn over_particle(&self, raw: &mut Triples, w: &[f64]) {
        self.raw(raw, 1.0, ("abdj", w), ("dcik", self.t));
    }

    /// `−Σ_l W^al_ij t_lk^bc` of a hole intermediate, labels `alij`.
    fn over_hole(&self, raw: &mut Triples, w: &[f64]) {
        self.raw(raw, -1.0, ("alij", w), ("bclk", self.t));
    }

    fn source_particle(&self, raw: &mut Triples) {
        let (t, u) = (self.t, &self.u);
        let mut w = self.l.permuted("adbj", &self.eri("adbj"), "abdj");
        self.add(&mut w, "abdj", 1.0, "lead", ("eblj", u));
        self.add(&mut w, "abdj", -1.0, "ldae", ("eblj", t));
        self.add(&mut w, "abdj", -1.0, "ldbe", ("eajl", t));
        self.add(&mut w, "abdj", 1.0, "ldmj", ("ablm", t));
        self.over_particle(raw, &w);
    }

    fn source_hole(&self, raw: &mut Triples) {
        let (t, u, l) = (self.t, &self.u, self.l);
        let mut w = l.permuted("ailj", &self.eri("ailj"), "alij");
        let f = self.d.fock_block(Block::Occ, Block::Vir);
        add(&mut w, 1.0, &l.contract(("ld", &f), ("adij", t), "alij"));
        self.add(&mut w, "alij", 1.0, "mdlj", ("dami", u));
        self.add(&mut w, "alij", -1.0, "mjld", ("dami", t));
        self.add(&mut w, "alij", -1.0, "mild", ("dajm", t));
        self.add(&mut w, "alij", 1.0, "adle", ("deij", t));
        self.over_hole(raw, &w);
    }

    fn fock(&self, t3: &Triples, raw: &mut Triples) {
        let mut a = self.d.fock_block(Block::Vir, Block::Vir);
        self.add(&mut a, "ad", -1.0, "lekd", ("aekl", &self.u));
        let mut g = self.d.fock_block(Block::Occ, Block::Occ);
        self.add(&mut g, "li", 1.0, "ldkc", ("cdki", &self.u));
        self.raw(raw, 0.5, ("ad", &a), ("dbcijk", &t3.t3));
        self.raw(raw, -0.5, ("li", &g), ("abcljk", &t3.t3));
    }

    fn pp(&self, t3: &Triples, raw: &mut Triples) {
        let mut w = self.l.permuted("adbe", &self.eri("adbe"), "abde");
        self.add(&mut w, "abde", 1.0, "ldme", ("ablm", self.t));
        self.raw(raw, 0.5, ("abde", &w), ("decijk", &t3.t3));
    }

    fn hh(&self, t3: &Triples, raw: &mut Triples) {
        let mut w = self.l.permuted("limj", &self.eri("limj"), "lmij");
        self.add(&mut w, "lmij", 1.0, "ldme", ("deij", self.t));
        self.raw(raw, 0.5, ("lmij", &w), ("abclmk", &t3.t3));
    }

    fn ring(&self, t3: &Triples, raw: &mut Triples) {
        let l = self.l;
        let coulomb = l.permuted("liad", &self.eri("liad"), "ladi");
        let mut x = l.permuted("ldai", &self.eri("ldai"), "ladi");
        x.iter_mut()
            .zip(&coulomb)
            .for_each(|(x, c)| *x = 2.0 * *x - c);
        self.add(&mut x, "ladi", 2.0, "ldme", ("eami", &self.u));
        self.add(&mut x, "ladi", -1.0, "mdle", ("eami", &self.u));
        let mut y = coulomb;
        self.add(&mut y, "ladi", -1.0, "mdle", ("eaim", self.t));
        let tilde = spin_summed(&t3.t3, t3.v);
        self.raw(raw, 0.25, ("ladi", &x), ("dbcljk", &tilde));
        drop(tilde);
        self.raw(raw, -0.5, ("ladi", &y), ("dbcjlk", &t3.t3));
        self.raw(raw, -1.0, ("lbdi", &y), ("dacjlk", &t3.t3));
    }

    fn quadratic(&self, t3: &Triples, raw: &mut Triples) {
        let (tilde, l) = (spin_summed(&t3.t3, t3.v), self.l);
        let k = self.eri("ldme");
        let mut particle = l.contract(("ldme", &k), ("ebamjl", &tilde), "abdj");
        particle.iter_mut().for_each(|x| *x = -*x);
        let hole = l.contract(("ldme", &k), ("eadmij", &tilde), "alij");
        drop(tilde);
        self.over_particle(raw, &particle);
        self.over_hole(raw, &hole);
    }
}

/// The term `source_particle` at dressed integrals `d`, [`assembled`]: the
/// doubles contracted over a particle, `Σ_d W^ab_dj t_ik^dc`, `W` without its
/// T3 part ([`quadratic_term`]).
#[must_use]
pub fn source_particle_term(d: &Integrals, t: &Amplitudes) -> Triples {
    Terms::new(d, t).assembled(Terms::source_particle)
}

/// The term `source_hole` at dressed integrals `d`, [`assembled`]: the
/// doubles contracted over a hole, `−Σ_l W^al_ij t_lk^bc`, `W` without its
/// T3 part ([`quadratic_term`]).
#[must_use]
pub fn source_hole_term(d: &Integrals, t: &Amplitudes) -> Triples {
    Terms::new(d, t).assembled(Terms::source_hole)
}

/// The term `fock` at dressed integrals `d`, [`assembled`]: the one-index
/// contractions of the triples, with ccsd's `A` and `G`.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn fock_term(d: &Integrals, t: &Amplitudes, t3: &Triples) -> Triples {
    Terms::new(d, t).assembled(|terms, raw| terms.fock(t3, raw))
}

/// The term `pp` at dressed integrals `d`, [`assembled`]: the
/// particle–particle ladder.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn pp_term(d: &Integrals, t: &Amplitudes, t3: &Triples) -> Triples {
    Terms::new(d, t).assembled(|terms, raw| terms.pp(t3, raw))
}

/// The term `hh` at dressed integrals `d`, [`assembled`]: the hole–hole
/// ladder.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn hh_term(d: &Integrals, t: &Amplitudes, t3: &Triples) -> Triples {
    Terms::new(d, t).assembled(|terms, raw| terms.hh(t3, raw))
}

/// The term `ring` at dressed integrals `d`, [`assembled`]: the
/// particle–hole contractions of the triples.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn ring_term(d: &Integrals, t: &Amplitudes, t3: &Triples) -> Triples {
    Terms::new(d, t).assembled(|terms, raw| terms.ring(t3, raw))
}

/// The term `quadratic` at dressed integrals `d`, [`assembled`]: the T3 parts
/// of `W^ab_dj` and `W^al_ij` against the doubles, the only terms with a
/// triples and a doubles amplitude that need a sum over a triple of their own.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn quadratic_term(d: &Integrals, t: &Amplitudes, t3: &Triples) -> Triples {
    Terms::new(d, t).assembled(|terms, raw| terms.quadratic(t3, raw))
}

/// The whole triples residual at dressed integrals `d`: the seven terms'
/// sum, assembled once.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn triples_residual(d: &Integrals, t: &Amplitudes, t3: &Triples) -> Triples {
    Terms::new(d, t).assembled(|terms, raw| {
        terms.source_particle(raw);
        terms.source_hole(raw);
        terms.fock(t3, raw);
        terms.pp(t3, raw);
        terms.hh(t3, raw);
        terms.ring(t3, raw);
        terms.quadratic(t3, raw);
    })
}

/// `4 x + x^bca + x^cab − 2 x^bac − 2 x^cba − 2 x^acb` of each `v × v × v`
/// block of `x`: the closed-shell combination summed over the spins of all
/// three pairs. Zero for a totally symmetric block.
#[debug_requires(v == 0 || x.len().is_multiple_of(v.pow(3)), "x is whole blocks")]
#[must_use]
pub fn fully_spin_summed(x: &[f64], v: usize) -> Vec<f64> {
    each_block(x, v, |x, p| {
        4.0 * x[p[0]] - 2.0 * (x[p[1]] + x[p[2]] + x[p[3]]) + x[p[4]] + x[p[5]]
    })
}

/// What the triples add to the singles residual `R_i^a`, at `a + v i`:
/// `½ Σ_jkbc (jb|kc)` against [`fully_spin_summed`] triples. No dressing
/// changes its integral.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn feedback_singles(d: &Integrals, t3: &Triples) -> Vec<f64> {
    let l = Labelled { o: d.o, v: d.v };
    let g = eri(d, "jbkc");
    let t = fully_spin_summed(&t3.t3, t3.v);
    let mut r = l.contract(("jbkc", &g), ("abcijk", &t), "ai");
    r.iter_mut().for_each(|x| *x *= 0.5);
    r
}

/// `scale (X_ij^ab + X_ji^ba)` of `X_ij^ab = Σ f t̃`, `X` in
/// [`Amplitudes::t2`]'s layout.
fn doubles_feedback(t3: &Triples, scale: f64, f: (&str, &[f64]), t: &str) -> Vec<f64> {
    let l = Labelled { o: t3.o, v: t3.v };
    let x = l.contract(f, (t, &spin_summed(&t3.t3, t3.v)), "abij");
    let mut r = l.permuted("baji", &x, "abij");
    r.iter_mut()
        .zip(&x)
        .for_each(|(r, x)| *r = scale * (*r + x));
    r
}

/// What the triples add to the doubles residual through the dressed Fock
/// matrix, `P[½ Σ_kc F̃_kc t̃_kij^cab]`, in [`Amplitudes::t2`]'s layout. `P`,
/// the sum with (a, i) and (b, j) exchanged, is applied.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn feedback_fock(d: &Integrals, t3: &Triples) -> Vec<f64> {
    let f = d.fock_block(Block::Occ, Block::Vir);
    doubles_feedback(t3, 0.5, ("kc", &f), "cabkij")
}

/// What the triples add to the doubles residual through a particle's
/// integrals, `P[Σ_kcd (bc|kd)~ t̃_kij^dac]`, `P` applied, in
/// [`Amplitudes::t2`]'s layout.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn feedback_particle(d: &Integrals, t3: &Triples) -> Vec<f64> {
    doubles_feedback(t3, 1.0, ("bckd", &eri(d, "bckd")), "dackij")
}

/// What the triples add to the doubles residual through a hole's integrals,
/// `P[−Σ_klc (kj|lc)~ t̃_lik^cab]`, `P` applied, in [`Amplitudes::t2`]'s
/// layout.
#[debug_requires(eq!([t3.o, t3.v], [d.o, d.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn feedback_hole(d: &Integrals, t3: &Triples) -> Vec<f64> {
    doubles_feedback(t3, -1.0, ("kjlc", &eri(d, "kjlc")), "cablik")
}

/// All that the triples add to `fb_dlpno_ccsd::dense`'s residuals at dressed
/// integrals `d`: [`feedback_singles`], and the sum of the other three.
#[must_use]
pub fn feedback(d: &Integrals, t3: &Triples) -> Amplitudes {
    let mut t2 = feedback_fock(d, t3);
    add(&mut t2, 1.0, &feedback_particle(d, t3));
    add(&mut t2, 1.0, &feedback_hole(d, t3));
    Amplitudes {
        o: d.o,
        v: d.v,
        t1: feedback_singles(d, t3),
        t2,
    }
}

/// The three residuals at **undressed** `integrals`: ccsd's with
/// [`feedback`], and [`triples_residual`].
#[debug_requires(eq!([t3.o, t3.v], [integrals.o, integrals.v]), "the triples are over the integrals' orbitals")]
#[must_use]
pub fn residuals(integrals: &Integrals, t: &Amplitudes, t3: &Triples) -> (Amplitudes, Triples) {
    let d = ccsd::dress(integrals, &t.t1);
    let mut r = ccsd::residuals(integrals, t);
    let more = feedback(&d, t3);
    add(&mut r.t1, 1.0, &more.t1);
    add(&mut r.t2, 1.0, &more.t2);
    (r, triples_residual(&d, t, t3))
}

/// [`t0_energy`]'s answer.
#[derive(Clone, Debug)]
pub struct T0 {
    /// `E_ijk` of i ≤ j ≤ k at [`crate::goldens::triple_index`], hartree, the
    /// other orders of ijk counted in it: the (T0) energy is their sum.
    pub energies: Vec<f64>,
    /// `t_ijk^abc = −W_ijk^abc / Δ_ijk^abc` in the integrals' own orbitals,
    /// without its totally symmetric part.
    pub amplitudes: Triples,
}

/// The semicanonical (T0) energy at **undressed** `integrals` and the singles
/// and doubles `t`. For i ≤ j ≤ k, with the virtual Fock block diagonal,
///
/// - `W = Π S[Σ_d (ad|bj) t_ik^dc − Σ_l (ai|lj) t_lk^bc]`, the source with
///   neither dressing nor any T2 · T2 part, `Π S` as in [`assembled`];
/// - `V = (ai|bj) t_k^c + (ai|ck) t_j^b + (bj|ck) t_i^a`;
/// - `Δ = F_aa + F_bb + F_cc − F_ii − F_jj − F_kk` and `t = −W / Δ`;
/// - `E_ijk = (2 − δ_ij − δ_jk) Σ_abc t^abc Z^abc`, `Z` the
///   [`fully_spin_summed`] `W + V`; zero for i = j = k.
///
/// The off-diagonal `F_ij` are left out, so the energy is the standard (T)
/// only in canonical occupied orbitals. The virtuals may be any: they are
/// made canonical here. `F_ia` is taken to be zero.
///
/// # Errors
///
/// The virtual Fock block's eigendecomposition does not converge.
#[debug_requires(eq!([t.o, t.v], [integrals.o, integrals.v]), "the amplitudes are over the integrals' orbitals")]
pub fn t0_energy(integrals: &Integrals, t: &Amplitudes) -> Result<T0> {
    let (o, v) = (integrals.o, integrals.v);
    let (e_vir, u) = eigh(&integrals.fock_block(Block::Vir, Block::Vir), v)?;
    let mut identity = vec![0.0; o * o];
    (0..o).for_each(|i| identity[i + o * i] = 1.0);
    let integrals = integrals.rotated(&identity, &u);
    let t = t.rotated(&identity, &u);
    let e_occ = |i: usize| integrals.fock[i + (o + v) * i];

    let terms = Terms::new(&integrals, &t);
    let w = terms.assembled(|terms, raw| {
        let particle = terms.l.permuted("adbj", &terms.eri("adbj"), "abdj");
        terms.over_particle(raw, &particle);
        let hole = terms.l.permuted("ailj", &terms.eri("ailj"), "alij");
        terms.over_hole(raw, &hole);
    });
    // (ai|bj) as the block of ij.
    let k = terms.l.permuted("aibj", &terms.eri("aibj"), "abij");

    let vvv = v.pow(3);
    let mut blocks = vec![0.0; n_triples(o) * vvv];
    let triples: Vec<[usize; 3]> = sorted_triples(o).collect();
    let energies = blocks
        .par_chunks_exact_mut(vvv.max(1))
        .zip(&triples)
        .map(|(t3, &[i, j, k_])| {
            let w = w.block(i, j, k_);
            let pair = |a: usize, i: usize, b: usize, j: usize| k[a + v * (b + v * (i + o * j))];
            let single = |a: usize, i: usize| t.t1[a + v * i];
            let mut z = w.to_vec();
            for c in 0..v {
                for b in 0..v {
                    for a in 0..v {
                        let at = a + v * (b + v * c);
                        z[at] += pair(a, i, b, j) * single(c, k_)
                            + pair(a, i, c, k_) * single(b, j)
                            + pair(b, j, c, k_) * single(a, i);
                        let gap = e_vir[a] + e_vir[b] + e_vir[c] - e_occ(i) - e_occ(j) - e_occ(k_);
                        t3[at] = -w[at] / gap;
                    }
                }
            }
            let weight = f64::from(2 - u8::from(i == j) - u8::from(j == k_));
            let z = fully_spin_summed(&z, v);
            weight * t3.iter().zip(&z).map(|(t, z)| t * z).sum::<f64>()
        })
        .collect();
    let back = transposed(&u, (v, v));
    Ok(T0 {
        energies,
        amplitudes: Triples::from_sorted(o, v, &blocks).rotated(&identity, &back),
    })
}

/// The amplitudes [`solve`] relaxes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Singles and doubles, the triples held at zero.
    Ccsd,
    /// All three.
    Ccsdt,
}

/// [`solve`]'s answer.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The converged singles and doubles.
    pub amplitudes: Amplitudes,
    /// The converged triples.
    pub triples: Triples,
    /// `fb_dlpno_ccsd::dense::energy` at them, hartree: the triples have no
    /// term of their own in it.
    pub energy: f64,
    /// The Jacobi updates made, a CCSDT run's CCSD start not counted.
    pub iterations: usize,
    /// The three residuals' norm there.
    pub residual: f64,
}

/// The CCSDT amplitudes at undressed `integrals`: Jacobi updates over the
/// Fock diagonal, extrapolated by DIIS over 8 on all three
/// amplitudes together, until the norm of the three residuals is at most
/// `tolerance`. CCSD starts from zero, CCSDT from the converged CCSD
/// amplitudes and no triples.
///
/// # Errors
///
/// [`Error::max_iterations_exceeded`] after 100 updates.
pub fn solve(integrals: &Integrals, method: Method, tolerance: f64) -> Result<Solution> {
    const MAX_ITERATIONS: usize = 100;
    const DIIS: usize = 8;
    let (o, v, n) = (integrals.o, integrals.v, integrals.n());
    // The gap of an (orbital, virtual) pair, at a + v i.
    let gap: Vec<f64> = (0..o * v)
        .map(|at| {
            let (a, i) = (o + at % v, at / v);
            integrals.fock[a + n * a] - integrals.fock[i + n * i]
        })
        .collect();
    let gap = |a: usize, i: usize| gap[a + v * i];
    let sorted: Vec<[usize; 3]> = sorted_triples(o).collect();
    // The doubles alone converge first: their iteration costs nothing beside
    // the triples'.
    let mut t = match method {
        Method::Ccsd => Amplitudes {
            o,
            v,
            t1: vec![0.0; o * v],
            t2: vec![0.0; o * o * v * v],
        },
        Method::Ccsdt => solve(integrals, Method::Ccsd, tolerance)?.amplitudes,
    };
    let mut t3 = Triples::zeros(o, v);
    let mut history = Vec::new();
    for iterations in 0..=MAX_ITERATIONS {
        let (r, r3) = match method {
            Method::Ccsd => (ccsd::residuals(integrals, &t), Triples::zeros(o, v)),
            Method::Ccsdt => residuals(integrals, &t, &t3),
        };
        let squares = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>();
        let norm = (squares(&r.t1) + squares(&r.t2) + squares(&r3.t3)).sqrt();
        if norm <= tolerance {
            return Ok(Solution {
                energy: ccsd::energy(integrals, &t),
                amplitudes: t,
                triples: t3,
                iterations,
                residual: norm,
            });
        }
        for i in 0..o {
            for a in 0..v {
                t.t1[a + v * i] -= r.t1[a + v * i] / gap(a, i);
            }
        }
        for j in 0..o {
            for i in 0..o {
                for b in 0..v {
                    for a in 0..v {
                        let at = a + v * (b + v * (i + o * j));
                        t.t2[at] -= r.t2[at] / (gap(a, i) + gap(b, j));
                    }
                }
            }
        }
        // The history keeps i ≤ j ≤ k alone: 850 MB and not 3.6 GB for the
        // water dimer.
        let (mut next, r3) = (t3.sorted(), r3.sorted());
        drop(t3);
        let blocks = next
            .par_chunks_exact_mut(v.pow(3).max(1))
            .zip(r3.par_chunks_exact(v.pow(3).max(1)));
        blocks.zip(&sorted).for_each(|((next, r), &[i, j, k])| {
            for c in 0..v {
                for b in 0..v {
                    for a in 0..v {
                        let at = a + v * (b + v * c);
                        next[at] -= r[at] / (gap(a, i) + gap(b, j) + gap(c, k));
                    }
                }
            }
        });
        history.push((vec![t.t1, t.t2, next], vec![r.t1, r.t2, r3]));
        if history.len() > DIIS {
            history.remove(0);
        }
        let mut blocks = extrapolate(&mut history).into_iter();
        t.t1 = blocks.next().unwrap_or_default();
        t.t2 = blocks.next().unwrap_or_default();
        t3 = Triples::from_sorted(o, v, &blocks.next().unwrap_or_default());
    }
    Err(Error::max_iterations_exceeded(format!(
        "the dense CCSDT residual is above {tolerance:e} after {MAX_ITERATIONS} updates"
    )))
}
