//! The triples, their domains and their natural orbitals (#6236).
//!
//! - **Zero thresholds**: C(n + 2, 3) − n triples; each space is the whole
//!   virtual space, `S Sᵀ = 1` against the canonical virtuals; each density
//!   is the dense average of the three pair densities, the amplitudes from
//!   dense integrals in the canonical virtuals: all to [`EXACT_BAR`], the
//!   rounding of products of orthogonal matrices.
//! - **Random doubles**, the converged ones' stand-in, each pair in its own
//!   seeded random basis: the dense average to the same bar.
//! - **The defaults**: the list and the domains against a brute-force
//!   search, exactly the occupations at least the cutoff kept, and a lower
//!   cutoff's space containing a higher one's to [`NESTING_BAR`]. Each
//!   space is orthonormal to [`EXACT_BAR`] or, where one rounding of the
//!   product that checks it is already larger, to that product's rounding
//!   ([`rounding`]).
//! - **The cutoffs** the pairs' integrals do not cover are an error.
//!
//! The set-up, a molecule at zero thresholds over the dense oracle, is
//! `../ccsd`'s own.

#[path = "../../ccsd/tests/common/mod.rs"]
mod common;

use common::{Basis, Case, amplitudes, diagonal, in_bases, in_space, max_abs, rng};
use fb_dlpno_ccsd::dense::Block::{Occ, Vir};
use fb_dlpno_ccsd::linalg::{eigh, matmul};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::Space;
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use fb_dlpno_ccsdt::triples::{Density, Triples, list};
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::{molecules, pno};
use rayon::prelude::*;

const EXACT_BAR: f64 = 1e-12;
const NESTING_BAR: f64 = 1e-10;

/// Each kept pair's PNOs and its SC-LMP2 amplitudes in them.
fn sc_lmp2(orbitals: &Orbitals, pairs: &Pairs) -> (Vec<Space>, Vec<Vec<f64>>) {
    let states = pairs.states.iter().enumerate();
    states
        .map(|(p, s)| {
            let space = Space::new(&orbitals.paos, s.domain.paos.clone(), s.q.clone());
            (space, pairs.amplitudes(orbitals, p))
        })
        .unzip()
}

/// `max |x − 1|` of the `n × n` `x`.
fn from_one(x: &[f64], n: usize) -> f64 {
    difference(x, &diagonal(&vec![1.0; n]))
}

fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    max_abs(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>())
}

/// The rounding unit of `Qᵀ S̃ Q`, `2⁻⁵³ max |Q|ᵀ |S̃| |Q|`. A span with a
/// direction of overlap eigenvalue λ has a column of norm at least λ^{-1/2}
/// in every orthonormal basis, so no basis of it does better (mp2's
/// `notes/pao.md`, "Orthonormality near the cutoff").
fn rounding(orbitals: &Orbitals, space: &Space) -> f64 {
    let abs = |x: &[f64]| -> Vec<f64> { x.iter().map(|x| x.abs()).collect() };
    let mut paos = orbitals.paos.clone();
    paos.overlap = abs(&paos.overlap);
    let mut space = space.clone();
    space.q = abs(&space.q);
    0.5 * f64::EPSILON * max_abs(&space.overlap(&space, &paos))
}

/// The domain's quasi-canonical PAOs as a space.
fn domain_space(orbitals: &Orbitals, density: &Density) -> Space {
    let domain = &density.domain;
    Space::new(
        &orbitals.paos,
        domain.paos.clone(),
        domain.transform.clone(),
    )
}

/// The worst `|D − dense|` over every triple, `dense` the average of the
/// pair densities of `t(i, j)`, each `v × v` in the canonical virtuals.
fn density_error(
    case: &Case,
    triples: &Triples,
    spaces: &[Space],
    t2: &[Vec<f64>],
    t: impl Fn(usize, usize) -> Vec<f64> + Sync,
) -> f64 {
    let v = case.dense.v;
    let errors = (0..triples.len()).into_par_iter().map(|at| {
        let density = triples
            .density(at, &case.orbitals.paos, spaces, t2)
            .unwrap();
        let [i, j, k] = triples.triples[at].lmos;
        let mut mean = vec![0.0; v * v];
        for (a, b) in [(i, j), (j, k), (i, k)] {
            let d = pno::pair_density(&t(a, b), v, a == b);
            mean.iter_mut().zip(&d).for_each(|(m, d)| *m += d / 3.0);
        }
        let u = case.in_canonical(&domain_space(&case.orbitals, &density));
        difference(&density.values, &in_space(&u, &mean, v))
    });
    errors.reduce(|| 0.0, f64::max)
}

fn complete(name: &str) {
    let case = Case::new(name);
    let (orbitals, v, n) = (&case.orbitals, case.dense.v, case.dense.o);
    let triples = Triples::new(orbitals, &case.pairs, &CcsdtThresholds::zero()).unwrap();
    assert_eq!(triples.len(), n * (n + 1) * (n + 2) / 6 - n);
    let (spaces, t2) = sc_lmp2(orbitals, &case.pairs);

    let unitarity = (0..triples.len())
        .into_par_iter()
        .map(|t| {
            let density = triples.density(t, &orbitals.paos, &spaces, &t2).unwrap();
            let tnos = density.tnos(&orbitals.paos, 0.0).unwrap();
            assert_eq!(tnos.len(), v);
            let s = case.in_canonical(&tnos);
            from_one(&matmul(&s, (v, v), false, &s, (v, v), true), v)
        })
        .reduce(|| 0.0, f64::max);

    // T = −(ia|jb) / (ε_a + ε_b − F_ii − F_jj) of the dense integrals.
    let k = case.dense.four_index([Occ, Vir, Occ, Vir]);
    let e = orbitals.reference.virtual_energies();
    let f = &orbitals.fock_diagonal;
    let semicanonical = |i: usize, j: usize| {
        let element = |at: usize| k[(i + n * (at % v)) + n * v * (j + n * (at / v))];
        let block: Vec<f64> = (0..v * v).map(element).collect();
        pno::amplitudes(&block, e, f[i], f[j])
    };
    let error = density_error(&case, &triples, &spaces, &t2, semicanonical);
    println!(
        "{name}: {} triples, S Sᵀ − 1 {unitarity:.2e}, SC-LMP2 density |Δ| {error:.2e}, bar \
         {EXACT_BAR:e}",
        triples.len()
    );
    assert!(unitarity <= EXACT_BAR && error <= EXACT_BAR);
}

#[test]
fn zero_thresholds_are_complete_on_water() {
    complete("h2o");
}

#[test]
fn zero_thresholds_are_complete_on_the_dimer() {
    complete("h2o_dimer");
}

#[test]
fn zero_thresholds_are_complete_on_butane() {
    complete("butane");
}

#[test]
fn any_doubles_in_any_bases_give_the_dense_density() {
    for name in ["h2o", "h2o_dimer"] {
        let case = Case::new(name);
        let bases = case.bases(Basis::Random(6236));
        let (o, v) = (case.dense.o, case.dense.v);
        let t = amplitudes(&mut rng(6237), o, v);
        let (_, t2) = in_bases(&case, &bases, &t);
        let zero = CcsdtThresholds::zero();
        let triples = Triples::new(&case.orbitals, &case.pairs, &zero).unwrap();
        let error = density_error(&case, &triples, &bases.pair, &t2, |i, j| {
            t.pair(i, j).to_vec()
        });
        println!("{name}: random doubles, density |Δ| {error:.2e}, bar {EXACT_BAR:e}");
        assert!(error <= EXACT_BAR);
    }
}

/// The list, the lookup and the domains against a search over every ijk.
fn the_list_is_a_search(orbitals: &Orbitals, pairs: &Pairs, triples: &Triples) {
    let (n, nao, n_atoms) = (orbitals.n_lmo(), orbitals.nao(), orbitals.n_atoms());
    let map = &pairs.domains;
    let c = &orbitals.lmos.coefficients;
    let sc = matmul(&orbitals.reference.s, (nao, nao), false, c, (nao, n), false);
    // LMO l's largest DOI with a PAO of the atom, and its population there.
    let on = |atom: usize| (0..nao).filter(move |&p| orbitals.ao_atoms[p] == atom);
    let doi = |l: usize, atom| {
        on(atom).fold(0.0, |m, p| f64::max(m, orbitals.doi_pao[p + nao * l].abs()))
    };
    let population = |l: usize, atom| {
        let sum: f64 = on(atom).map(|p| c[p + nao * l] * sc[p + nao * l]).sum();
        sum.abs()
    };
    // The functions of the atoms where `value` of i, j or k is above 1e-2.
    let near = |lmos: [usize; 3], value: &dyn Fn(usize, usize) -> f64, atom_of: &[usize]| {
        let near: Vec<bool> = (0..n_atoms)
            .map(|atom| lmos.iter().any(|&l| value(l, atom) > 1e-2))
            .collect();
        let functions = 0..atom_of.len();
        functions
            .filter(|&f| near[atom_of[f]])
            .collect::<Vec<usize>>()
    };
    let mut found = 0;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let three = [map.pair(i, j), map.pair(j, k), map.pair(i, k)];
                let kept = three.iter().all(Option::is_some)
                    && three.iter().flatten().any(|&p| pairs.strong[p])
                    && !(i == j && j == k);
                let got = triples.find([i, j, k]);
                assert_eq!(got.is_some(), kept, "{i} {j} {k}");
                let Some((t, at)) = got else { continue };
                let triple = &triples.triples[t];
                assert_eq!(at.map(|place| triple.lmos[place]), [i, j, k]);
                let mut places = at;
                places.sort_unstable();
                assert_eq!(places, [0, 1, 2]);
                found += usize::from(i <= j && j <= k);

                assert_eq!(triple.paos, near([i, j, k], &doi, &orbitals.ao_atoms));
                let aux = near([i, j, k], &population, &orbitals.aux_atoms);
                assert_eq!(triple.aux, aux);
                for l in [i, j, k] {
                    for &p in &triple.paos {
                        assert!(map.ext_pao.row(l).binary_search(&p).is_ok());
                    }
                    for &x in &triple.aux {
                        assert!(map.ext_aux.row(l).binary_search(&x).is_ok());
                    }
                }
            }
        }
    }
    assert_eq!(found, triples.len());
    assert_eq!(
        list(pairs),
        triples.triples.iter().map(|t| t.lmos).collect::<Vec<_>>()
    );
}

/// The eigenvalues of D in the space of columns `x` over D's basis,
/// ascending.
fn occupations(d: &[f64], x: &[f64], (m, n): (usize, usize)) -> Vec<f64> {
    let half = matmul(d, (m, m), false, x, (m, n), false);
    let inside = matmul(x, (m, n), true, &half, (m, n), false);
    eigh(&inside, n).unwrap().0
}

#[test]
fn the_defaults_cut_by_occupation() {
    // From loose to tight: the weak and the strong triples', the
    // screening's and the accurate cutoff among them.
    let cutoffs = [1e-6, 1e-7, 1e-8, 1e-9, 0.0];
    for name in ["h2o", "h2o_dimer", "butane"] {
        let orbitals = energy::orbitals(&molecules::load(name).unwrap()).unwrap();
        let thresholds = CcsdtThresholds::default();
        let pairs = classify(&orbitals, &thresholds.ccsd).unwrap();
        let triples = Triples::new(&orbitals, &pairs, &thresholds).unwrap();
        the_list_is_a_search(&orbitals, &pairs, &triples);
        let (spaces, t2) = sc_lmp2(&orbitals, &pairs);
        let paos = &orbitals.paos;
        // Per triple: its TNOs at each cutoff, its spaces' errors with the
        // rounding of each, and the nesting's error.
        let results: Vec<(Vec<usize>, Vec<[f64; 2]>, f64)> = (0..triples.len())
            .into_par_iter()
            .map(|t| {
                let density = triples.density(t, paos, &spaces, &t2).unwrap();
                assert_eq!(density.domain.paos, triples.triples[t].paos);
                let m = density.domain.len();
                let (every, _) = eigh(&density.values, m).unwrap();
                let whole = domain_space(&orbitals, &density);
                let (mut orthonormality, mut nesting) = (Vec::new(), 0.0_f64);
                let mut sizes = Vec::new();
                let mut last: Option<Space> = None;
                for cutoff in cutoffs {
                    let tnos = density.tnos(paos, cutoff).unwrap();
                    let n = tnos.len();
                    let error = from_one(&tnos.overlap(&tnos, paos), n);
                    orthonormality.push([error, rounding(&orbitals, &tnos)]);
                    let above = every.iter().filter(|&&x| cutoff == 0.0 || x >= cutoff);
                    assert_eq!(n, above.count());
                    // Rounding of the products, far below any cutoff here.
                    let kept = occupations(&density.values, &whole.overlap(&tnos, paos), (m, n));
                    assert!(cutoff == 0.0 || kept[0] >= cutoff - 1e-14);
                    if let Some(last) = &last {
                        let s = last.overlap(&tnos, paos);
                        let d = (last.len(), n);
                        let one = matmul(&s, d, false, &s, d, true);
                        nesting = nesting.max(from_one(&one, d.0));
                    }
                    sizes.push(n);
                    last = Some(tnos);
                }
                (sizes, orthonormality, nesting)
            })
            .collect();
        let nesting = results.iter().fold(0.0_f64, |m, r| m.max(r.2));
        let (plain, rounded): (Vec<[f64; 2]>, Vec<_>) = results
            .iter()
            .flat_map(|r| r.1.iter().copied())
            .partition(|&[_, rounding]| rounding <= EXACT_BAR);
        let worst = |x: &[[f64; 2]], at: usize| x.iter().fold(0.0_f64, |m, x| m.max(x[at]));
        println!(
            "{name}: {} triples, nesting {nesting:.2e}, bar {NESTING_BAR:e}; orthonormality \
             {:.2e} of {} spaces, bar {EXACT_BAR:e}, and {:.2e} of {} whose rounding unit is up to {:.2e}",
            triples.len(),
            worst(&plain, 0),
            plain.len(),
            worst(&rounded, 0),
            rounded.len(),
            worst(&rounded, 1),
        );
        for (c, cutoff) in cutoffs.iter().enumerate() {
            let sizes: Vec<usize> = results.iter().map(|r| r.0[c]).collect();
            println!(
                "  TNOs at {cutoff:e}: mean {:.1}, most {}",
                sizes.iter().sum::<usize>() as f64 / sizes.len() as f64,
                sizes.iter().max().unwrap()
            );
        }
        assert!(nesting <= NESTING_BAR && worst(&plain, 0) <= EXACT_BAR);
        // d roundings of either sign in a sum over d ≤ nao PAOs: √d units.
        let sum = (orbitals.nao() as f64).sqrt();
        assert!(rounded.iter().all(|&[error, unit]| error <= sum * unit));
    }
}

#[test]
fn a_domain_empty_or_past_the_pairs_is_an_error() {
    let orbitals = energy::orbitals(&molecules::load("butane").unwrap()).unwrap();
    let defaults = CcsdtThresholds::default();
    let pairs = classify(&orbitals, &defaults.ccsd).unwrap();
    let error = |thresholds: CcsdtThresholds| {
        let result = Triples::new(&orbitals, &pairs, &thresholds);
        result.unwrap_err().to_string()
    };
    let empty = error(CcsdtThresholds {
        t_cut_mkn_triples: 3.0,
        ..defaults
    });
    assert!(empty.contains("leaves LMO 0 an empty domain"), "{empty}");
    let past = error(CcsdtThresholds {
        t_cut_do_triples: 0.0,
        ..defaults
    });
    assert!(past.contains("integrals do not cover it"), "{past}");
}
