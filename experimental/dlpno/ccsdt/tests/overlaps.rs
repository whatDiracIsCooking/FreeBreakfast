//! The spaces against each other and the amplitudes carried between them
//! (#6239), on `h2o_dimer` in random complete bases and at the defaults.
//!
//! - **The overlaps**, every triple's space against every triple's, pair's
//!   and singles', equal the dense `aᵀ S b` over the AOs to [`BAR`].
//! - **The carrying**: [`carried`] equals a plain sum over every index at
//!   the defaults, and there and back is the identity in complete spaces.
//!   `carried3`, `doubles_in` and `singles_in` equal one amplitude tensor
//!   written in the target, for every order of the orbitals.
//! - **The lists** equal a brute-force search, butane's too, with every
//!   triple and with some screened out.

#[path = "../../ccsd/tests/common/mod.rs"]
mod common;

use common::{Basis, Case, amplitudes, in_bases, in_space, max_abs, orthogonal, random, rng};
use fb_dlpno_ccsd::linalg::{matmul, transposed};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::{Bases, Space, singles_space};
use fb_dlpno_ccsdt::overlaps::{Overlaps, Target, carried};
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use fb_dlpno_ccsdt::triples::Triples;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules;
use rayon::prelude::*;

/// Rounding of products of matrices with orthonormal columns.
const BAR: f64 = 1e-12;

fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    max_abs(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>())
}

fn worst(errors: impl ParallelIterator<Item = f64>) -> f64 {
    errors.reduce(|| 0.0, f64::max)
}

/// A molecule's triples at the default thresholds.
struct Defaults {
    orbitals: Orbitals,
    bases: Bases,
    triples: Triples,
    spaces: Vec<Space>,
}

impl Defaults {
    /// The PNOs, the singles spaces, and the TNOs of the iterated strong
    /// triples from the SC-LMP2 doubles.
    fn new(name: &str) -> Defaults {
        let thresholds = CcsdtThresholds::default();
        let orbitals = energy::orbitals(&molecules::load(name).unwrap()).unwrap();
        let pairs: Pairs = classify(&orbitals, &thresholds.ccsd).unwrap();
        let paos = &orbitals.paos;
        let states = pairs.states.iter();
        let pair: Vec<Space> = states
            .map(|s| Space::new(paos, s.domain.paos.clone(), s.q.clone()))
            .collect();
        let t2: Vec<Vec<f64>> = (0..pair.len())
            .map(|p| pairs.amplitudes(&orbitals, p))
            .collect();
        let singles_cut = thresholds.ccsd.singles_pno_scale * thresholds.ccsd.mp2.t_cut_pno;
        let single = pairs
            .states
            .iter()
            .filter(|s| s.pair[0] == s.pair[1])
            .map(|s| singles_space(&orbitals, s, singles_cut).unwrap())
            .collect();
        let triples = Triples::new(&orbitals, &pairs, &thresholds).unwrap();
        let cutoff = thresholds.tno_strong_scale * thresholds.t_cut_tno;
        let spaces = (0..triples.len())
            .into_par_iter()
            .map(|t| {
                let density = triples.density(t, paos, &pair, &t2).unwrap();
                density.tnos(paos, cutoff).unwrap()
            })
            .collect();
        let bases = Bases::new(paos, pairs.domains.pairs.clone(), pair, single);
        Defaults {
            orbitals,
            bases,
            triples,
            spaces,
        }
    }

    fn overlaps(&self) -> Overlaps<'_> {
        Overlaps::new(
            &self.orbitals.paos,
            &self.bases,
            &self.triples,
            &self.spaces,
        )
    }
}

/// `h2o_dimer` at zero thresholds, each pair, singles space and triple in
/// its own random basis of the whole virtual space.
struct Complete {
    case: Case,
    bases: Bases,
    triples: Triples,
    spaces: Vec<Space>,
}

impl Complete {
    fn new() -> Complete {
        let case = Case::new("h2o_dimer");
        let bases = case.bases(Basis::Random(6239));
        let triples = Triples::new(&case.orbitals, &case.pairs, &CcsdtThresholds::zero()).unwrap();
        let (mut seed, v) = (rng(6240), case.dense.v);
        let spaces = triples
            .triples
            .iter()
            .map(|t| {
                let domain = &case.pairs.states[t.pairs[0]].domain;
                assert_eq!((domain.len(), &domain.paos), (v, &t.paos));
                let d = (domain.paos.len(), v);
                let r = orthogonal(&mut seed, v);
                let q = matmul(&domain.transform, d, false, &r, (v, v), false);
                Space::new(&case.orbitals.paos, domain.paos.clone(), q)
            })
            .collect();
        Complete {
            case,
            bases,
            triples,
            spaces,
        }
    }

    fn overlaps(&self) -> Overlaps<'_> {
        Overlaps::new(
            &self.case.orbitals.paos,
            &self.bases,
            &self.triples,
            &self.spaces,
        )
    }
}

/// The space's orbitals over the AOs, `nao × len`.
fn in_aos(orbitals: &Orbitals, space: &Space) -> Vec<f64> {
    let (nao, np) = (orbitals.nao(), space.paos.len());
    let all = &orbitals.paos.coefficients;
    let columns = space.paos.iter().flat_map(|p| &all[nao * p..][..nao]);
    let c: Vec<f64> = columns.copied().collect();
    let d = (np, space.len());
    matmul(&c, (nao, np), false, &space.q, d, false)
}

/// The worst `|Qᵀ S̃ Q' − aᵀ S b|` of every triple's space against every
/// space there is.
fn overlap_error(orbitals: &Orbitals, x: &Overlaps<'_>) -> f64 {
    let nao = orbitals.nao();
    let others: Vec<&Space> = x
        .spaces
        .iter()
        .chain(&x.bases.pair)
        .chain(&x.bases.single)
        .collect();
    let in_ao: Vec<Vec<f64>> = others.par_iter().map(|s| in_aos(orbitals, s)).collect();
    worst((0..x.spaces.len()).into_par_iter().map(|t| {
        let (to, n) = (x.target(t), x.spaces[t].len());
        assert_eq!(to.len(), n);
        let s = &orbitals.reference.s;
        let half = matmul(s, (nao, nao), false, &in_ao[t], (nao, n), false);
        others.iter().zip(&in_ao).fold(0.0, |m, (other, b)| {
            let want = matmul(&half, (nao, n), true, b, (nao, other.len()), false);
            f64::max(m, difference(&to.overlap(other), &want))
        })
    }))
}

#[test]
fn every_overlap_is_the_dense_one() {
    let (complete, defaults) = (Complete::new(), Defaults::new("h2o_dimer"));
    let random = overlap_error(&complete.case.orbitals, &complete.overlaps());
    let cut = overlap_error(&defaults.orbitals, &defaults.overlaps());
    println!("overlaps |Δ|: random complete {random:.2e}, defaults {cut:.2e}, bar {BAR:e}");
    assert!(random <= BAR && cut <= BAR);
}

/// `Σ_def S_ad S_be S_cf x_σ(def)` by loops: `x` stored with its index
/// `at[n]` on the asked `n`; an index without a map is a delta.
fn explicit(x: &[f64], n: usize, at: [usize; 3], maps: [Option<(&[f64], usize)>; 3]) -> Vec<f64> {
    let rows = maps.map(|m| m.map_or(n, |m| m.1));
    let of = |d: usize, a: usize, p: usize| match maps[d] {
        Some((s, rows)) => s[a + rows * p],
        None => f64::from(u8::from(a == p)),
    };
    let mut out = Vec::new();
    for c in 0..rows[2] {
        for b in 0..rows[1] {
            for a in 0..rows[0] {
                let mut sum = 0.0;
                for f in 0..n {
                    for e in 0..n {
                        let s = of(1, b, e) * of(2, c, f);
                        for d in 0..n {
                            let mut stored = [0; 3];
                            stored[at[0]] = d;
                            stored[at[1]] = e;
                            stored[at[2]] = f;
                            let [d0, d1, d2] = stored;
                            sum += of(0, a, d) * s * x[d0 + n * (d1 + n * d2)];
                        }
                    }
                }
                out.push(sum);
            }
        }
    }
    out
}

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 0, 2],
    [0, 2, 1],
    [2, 1, 0],
    [1, 2, 0],
    [2, 0, 1],
];

/// A random triple tensor per LMO triple, `Σ_r Π f_r(orbital, virtual)`: a
/// sum of products, so that it can be written in any space and keeps every
/// symmetry of `t_ijk^abc`, at two equal orbitals too.
struct Products {
    /// Per term, an LMO's vector over the PAOs' span: `v` canonical virtuals
    /// by LMO.
    f: [Vec<f64>; 3],
    v: usize,
}

impl Products {
    fn new(v: usize, o: usize) -> Products {
        let mut seed = rng(6241);
        Products {
            f: std::array::from_fn(|_| random(&mut seed, v * o, 0.5)),
            v,
        }
    }

    /// The block of `lmos` in the space whose orbitals are the columns of
    /// `u`, `v × n`.
    fn block(&self, u: &[f64], lmos: [usize; 3]) -> Vec<f64> {
        let (v, n) = (self.v, u.len() / self.v);
        let mut out = vec![0.0; n * n * n];
        for f in &self.f {
            let [x, y, z] = lmos.map(|l| matmul(u, (v, n), true, &f[v * l..][..v], (v, 1), false));
            for (at, out) in out.iter_mut().enumerate() {
                *out += x[at % n] * y[at / n % n] * z[at / (n * n)];
            }
        }
        out
    }
}

#[test]
fn carrying_there_and_back_is_the_identity_in_complete_spaces() {
    let complete = Complete::new();
    let x = complete.overlaps();
    let v = complete.case.dense.v;
    let targets: Vec<Target> = (0..x.spaces.len()).map(|t| x.target(t)).collect();
    // Every triple against each it reads through `fock` and `ring`.
    let moves: Vec<(usize, usize)> = (0..x.spaces.len())
        .flat_map(|t| {
            x.one_replaced(t, t % 3)
                .into_iter()
                .map(move |(_, u)| (t, u))
        })
        .collect();
    let error = worst(moves.par_iter().map(|&(t, u)| {
        let start = random(&mut rng((t * 1000 + u) as u64), v * v * v, 1.0);
        let there = targets[t].overlap(&x.spaces[u]);
        let back = targets[u].overlap(&x.spaces[t]);
        let onto = |x: &[f64], s: &[f64]| carried(x, [v; 3], [Some((s, v)); 3]);
        let away = onto(&start, &there);
        // The transpose of a target's overlap carries out of it.
        let out = onto(&away, &transposed(&there, (v, v)));
        difference(&onto(&away, &back), &start).max(difference(&out, &start))
    }));
    println!(
        "{} there and back: |Δ| {error:.2e}, bar {BAR:e}",
        moves.len()
    );
    assert!(error <= BAR);
}

#[test]
fn an_amplitude_reads_the_same_in_every_order_and_space() {
    let complete = Complete::new();
    let x = complete.overlaps();
    let (o, v) = (complete.case.dense.o, complete.case.dense.v);
    let tensor = Products::new(v, o);
    let u: Vec<Vec<f64>> = x
        .spaces
        .iter()
        .map(|s| complete.case.in_canonical(s))
        .collect();
    let t3: Vec<Vec<f64>> = (0..x.spaces.len())
        .map(|t| tensor.block(&u[t], x.triples.triples[t].lmos))
        .collect();
    // Every ordered l, m, n, into a target that need not share an orbital.
    let every: Vec<[usize; 3]> = (0..o * o * o)
        .map(|at| [at % o, at / o % o, at / (o * o)])
        .collect();
    let error = worst(every.par_iter().enumerate().map(|(at, &lmos)| {
        let t = (31 * at) % x.spaces.len();
        let to = x.target(t);
        let Some(got) = x.carried3(&t3, lmos, &to) else {
            assert!(lmos[0] == lmos[1] && lmos[1] == lmos[2]);
            assert!(x.ordered(&t3, lmos).is_none());
            return 0.0;
        };
        let (own, plain) = x.ordered(&t3, lmos).unwrap();
        assert_eq!(x.carried3(&t3, lmos, &x.target(own)).unwrap(), plain);
        difference(&got, &tensor.block(&u[t], lmos))
            .max(difference(&plain, &tensor.block(&u[own], lmos)))
    }));
    println!(
        "{} ordered triples: |Δ| {error:.2e}, bar {BAR:e}",
        every.len()
    );
    assert!(error <= BAR);
}

#[test]
fn carrying_at_the_defaults_is_the_explicit_sum() {
    let defaults = Defaults::new("h2o_dimer");
    let x = defaults.overlaps();
    let mut seed = rng(6242);
    // Random but for the symmetry of two equal orbitals.
    let t3: Vec<Vec<f64>> = x
        .triples
        .triples
        .iter()
        .zip(x.spaces)
        .map(|(triple, space)| {
            let n = space.len();
            let r = random(&mut seed, n * n * n, 1.0);
            let [i, j, k] = triple.lmos;
            let other = |at: usize| {
                let [a, b, c] = [at % n, at / n % n, at / (n * n)];
                match (i == j, j == k) {
                    (true, _) => b + n * (a + n * c),
                    (_, true) => a + n * (c + n * b),
                    _ => at,
                }
            };
            (0..r.len()).map(|at| r[at] + r[other(at)]).collect()
        })
        .collect();
    // A triple of each kind, ijk, iik and ikk, into another's space, and one
    // index into a pair's and one into a singles space.
    let find = |kind: [bool; 2]| {
        let mut all = x.triples.triples.iter();
        all.position(|t| [t.lmos[0] == t.lmos[1], t.lmos[1] == t.lmos[2]] == kind)
            .unwrap()
    };
    let kinds = [[false, false], [true, false], [false, true]].map(find);
    let cases: Vec<(usize, [usize; 3])> = kinds
        .iter()
        .flat_map(|&u| ORDERS.map(|order| (u, order)))
        .collect();
    let errors: Vec<[f64; 2]> = cases
        .par_iter()
        .map(|&(u, order)| {
            let triple = &x.triples.triples[u];
            let lmos = order.map(|n| triple.lmos[n]);
            let n = x.spaces[u].len();
            let t = x.one_replaced(u, 1).last().unwrap().1;
            assert_ne!(t, u);
            let to = x.target(t);
            let s = to.overlap(&x.spaces[u]);
            let map = Some((s.as_slice(), to.len()));
            let want = explicit(&t3[u], n, order, [map; 3]);
            let got = x.carried3(&t3, lmos, &to).unwrap();
            let size = max_abs(&want);
            let three = difference(&got, &want) / size;

            let pair = Target::new(x.paos, &x.bases.pair[triple.pairs[2]]);
            let single = Target::new(x.paos, &x.bases.single[lmos[1]]);
            let on_pair = pair.overlap(&x.spaces[u]);
            let on_single = single.overlap(&x.spaces[u]);
            let one = Some((on_pair.as_slice(), pair.len()));
            let two = Some((on_single.as_slice(), single.len()));
            let (own, plain) = x.ordered(&t3, lmos).unwrap();
            assert_eq!(own, u);
            let some = [[one, None, None], [None, two, one], [None; 3]]
                .iter()
                .fold(0.0, |m, &maps| {
                    let want = explicit(&t3[u], n, order, maps);
                    let got = carried(&plain, [n; 3], maps);
                    f64::max(m, difference(&got, &want) / max_abs(&want))
                });
            [three, some]
        })
        .collect();
    let worst = |at: usize| errors.iter().fold(0.0, |m, e| f64::max(m, e[at]));
    println!(
        "the defaults, {} explicit sums: three indices {:.2e}, one, two or none {:.2e} \
         relative, bar {BAR:e}",
        cases.len(),
        worst(0),
        worst(1)
    );
    assert!(worst(0) <= BAR && worst(1) <= BAR);
}

#[test]
fn an_empty_space_carries_zeros() {
    let s = vec![0.0; 0];
    let map = Some((s.as_slice(), 3));
    assert_eq!(carried(&[], [0, 0], [map; 2]), vec![0.0; 9]);
    let none = Some((s.as_slice(), 0));
    assert!(carried(&[1.0; 4], [2, 2], [none, None]).is_empty());
}

#[test]
fn the_doubles_and_singles_are_the_oracles_in_the_target() {
    let complete = Complete::new();
    let (case, x) = (&complete.case, complete.overlaps());
    let (o, v) = (case.dense.o, case.dense.v);
    let t = amplitudes(&mut rng(6243), o, v);
    let (t1, t2) = in_bases(case, x.bases, &t);
    let error = worst((0..x.spaces.len()).into_par_iter().map(|at| {
        let to = x.target(at);
        let (doubles, u) = (x.doubles_in(at, &to, &t2), case.in_canonical(&x.spaces[at]));
        let summed = doubles.spin_summed();
        assert_eq!((doubles.n, doubles.no), (v, o));
        assert_eq!(x.occ[at], (0..o).collect::<Vec<_>>());
        let singles = matmul(&u, (v, v), true, &t.t1, (v, o), false);
        let mut error = difference(&x.singles_in(at, &to, &t1), &singles);
        for l in 0..o {
            let row: Vec<f64> = (0..o).flat_map(|m| in_space(&u, t.pair(l, m), v)).collect();
            error = error.max(difference(doubles.of(l), &row));
            for m in 0..o {
                let want = &row[v * v * m..][..v * v];
                error = error.max(difference(doubles.pair(l, m), want));
                let u_lm: Vec<f64> = (0..v * v)
                    .map(|at| 2.0 * want[at] - want[at / v + v * (at % v)])
                    .collect();
                error = error.max(difference(summed.pair(l, m), &u_lm));
            }
        }
        error
    }));
    println!("doubles and singles in the triples' spaces: |Δ| {error:.2e}, bar {BAR:e}");
    assert!(error <= BAR);
}

/// The lists of `x` against a search over every LMO; the numbers of triples
/// one and two orbitals away.
fn the_lists_are_a_search(x: &Overlaps<'_>) -> [usize; 2] {
    let n = x.bases.n_lmo;
    let kept = |i: usize, j: usize| x.bases.pairs.contains(&[i.min(j), i.max(j)]);
    let position = |mut lmos: [usize; 3]| {
        lmos.sort_unstable();
        x.triples.triples.iter().position(|t| t.lmos == lmos)
    };
    let mut counts = [0; 2];
    for (t, triple) in x.triples.triples.iter().enumerate() {
        let list = &x.occ[t];
        let search: Vec<usize> = (0..n)
            .filter(|&l| triple.lmos.iter().any(|&i| kept(l, i)))
            .collect();
        assert_eq!(list, &search);
        assert_eq!(x.ends[t].map(|at| list[at]), triple.lmos);
        for end in 0..3 {
            let mut one = Vec::new();
            for l in 0..n {
                let mut lmos = triple.lmos;
                lmos[end] = l;
                one.extend(position(lmos).map(|u| (l, u)));
            }
            let got = x.one_replaced(t, end).into_iter();
            let got: Vec<_> = got.map(|(l, u)| (list[l], u)).collect();
            assert_eq!(got, one);
            counts[0] += one.len();

            let mut two = Vec::new();
            for l in 0..n {
                for m in 0..n {
                    two.extend(position([l, m, triple.lmos[end]]).map(|u| ([l, m], u)));
                }
            }
            let got = x.two_replaced(t, end).into_iter();
            let got: Vec<_> = got.map(|(at, u)| (at.map(|l| list[l]), u)).collect();
            assert_eq!(got, two);
            counts[1] += two.len();
        }
    }
    assert_eq!(x.of_pair.len(), x.bases.pairs.len());
    for (pair, got) in x.bases.pairs.iter().zip(&x.of_pair) {
        let holds = |[i, j, k]: [usize; 3]| [[i, j], [j, k], [i, k]].contains(pair);
        let all = x.triples.triples.iter().enumerate();
        let search: Vec<usize> = all.filter(|(_, t)| holds(t.lmos)).map(|(t, _)| t).collect();
        assert_eq!(got, &search);
    }
    counts
}

#[test]
fn the_lists_equal_a_search() {
    let complete = Complete::new();
    let [one, two] = the_lists_are_a_search(&complete.overlaps());
    println!("h2o_dimer, complete: {one} one orbital away, {two} two");
    for name in ["h2o_dimer", "butane"] {
        let mut defaults = Defaults::new(name);
        for screened in [false, true] {
            if screened {
                // Every fifth triple dropped, as the (T0) energy may.
                let at = |keep: &mut usize| {
                    *keep += 1;
                    !keep.is_multiple_of(5)
                };
                let (mut a, mut b) = (0, 0);
                defaults.triples.triples.retain(|_| at(&mut a));
                defaults.spaces.retain(|_| at(&mut b));
            }
            let x = defaults.overlaps();
            let [one, two] = the_lists_are_a_search(&x);
            println!(
                "{name}, the defaults: {} triples, {one} one orbital away, {two} two; list \
                 of at most {}",
                x.spaces.len(),
                x.occ.iter().map(Vec::len).max().unwrap()
            );
        }
    }
}

/// What the overlaps cost beside the products they are for, one thread.
#[test]
#[ignore = "a timing, by hand"]
fn the_overlaps_cost_little() {
    use std::hint::black_box;
    use std::time::Instant;
    let defaults = Defaults::new("butane");
    let x = defaults.overlaps();
    let t3: Vec<Vec<f64>> = x.spaces.iter().map(|s| vec![0.5; s.len().pow(3)]).collect();
    let t2: Vec<Vec<f64>> = x
        .bases
        .pair
        .iter()
        .map(|s| vec![0.5; s.len().pow(2)])
        .collect();
    let mut seconds = [0.0; 5];
    let mut timed = |at: usize, f: &mut dyn FnMut()| {
        let start = Instant::now();
        f();
        seconds[at] += start.elapsed().as_secs_f64();
    };
    let (mut elements, mut moves) = (0, 0);
    for t in (0..x.spaces.len()).step_by(10) {
        let mut target = None;
        timed(0, &mut || target = Some(x.target(t)));
        let to = target.unwrap();
        timed(1, &mut || drop(black_box(x.doubles_in(t, &to, &t2))));
        for end in 0..3 {
            for (_, u) in x.one_replaced(t, end) {
                let n = x.spaces[u].len();
                moves += 1;
                elements += n * to.len();
                let mut s = Vec::new();
                timed(2, &mut || s = to.overlap(&x.spaces[u]));
                let mut plain = Vec::new();
                timed(3, &mut || {
                    plain = x.ordered(&t3, x.triples.triples[u].lmos).unwrap().1
                });
                let map = Some((s.as_slice(), to.len()));
                timed(4, &mut || {
                    drop(black_box(carried(&plain, [n; 3], [map; 3])))
                });
            }
        }
    }
    println!(
        "butane, a tenth of the triples, {moves} moves of one orbital: targets {:.3} s, doubles \
         {:.3} s, overlaps {:.3} s ({elements} elements), reading {:.3} s, carrying {:.3} s",
        seconds[0], seconds[1], seconds[2], seconds[3], seconds[4]
    );
}
