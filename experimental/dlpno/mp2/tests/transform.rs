//! The sparse three-index transformation (#5531) against the dense one, on
//! H2O and butane with seeded random coefficients (a linear map needs no
//! LMOs or PAOs to be checked).
//!
//! The reference is plain loops over `eri3`'s dense tensor, per aux function
//! `K`: `T(i, μ̃, K) = Σ_μν C^K_μi P̃^K_νμ̃ (μν|K)`, with `C^K` zeroed outside
//! `L(i→μ) ∩ L(K→μ)` and `P̃^K` outside `L(μ̃→ν) ∩ L(K→ν)`. At full maps
//! that is the plain dense transformation.
//!
//! The bar, **1e-12 relative** (`max |Δ| ≤ 1e-12 max |T|`): the module and
//! the reference sum the same terms in different orders (two products
//! against a double loop), so they differ by rounding alone, a few ulps of
//! the largest partial sums; the terms are bounded by `max |C| max |P̃|
//! max |(μν|K)|` with `|C|, |P̃| ≤ 1`, and the sums run over at most `nao²`
//! terms of mixed sign, so the gap is near `1e-15` of the largest element.
//! The truncated case is an identity, not an approximation: the maps say
//! which terms are summed.

use std::time::Instant;

use fb_basis::BasisSet;
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::pao::ao_atoms;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::transform::{TransformMaps, Transformed, transform};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-12;

/// One molecule's integrals, its two sets and seeded random C (`nao ×
/// n_lmo`, the golden's valence count) and P̃ (`nao × nao`) in [-1, 1].
struct Case {
    eri: Eri3,
    basis: BasisSet,
    aux: BasisSet,
    n_lmo: usize,
    c: Vec<f64>,
    paos: Vec<f64>,
}

fn case(name: &str, seed: u64) -> Case {
    let test = molecules::load(name).unwrap();
    let basis = test.basis().unwrap();
    let aux = test.aux_basis().unwrap();
    let eri = Eri3::new(&basis, &aux);
    let n_lmo = test.golden().unwrap().n_valence();
    let nao = eri.nao();
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut draw = |n: usize| -> Vec<f64> { (0..n).map(|_| rng.random_range(-1.0..1.0)).collect() };
    let c = draw(nao * n_lmo);
    let paos = draw(nao * nao);
    Case {
        eri,
        basis,
        aux,
        n_lmo,
        c,
        paos,
    }
}

/// The six maps, owned.
struct Maps {
    k_mu: SparseMap,
    k_nu: SparseMap,
    k_i: SparseMap,
    i_mu: SparseMap,
    pao_nu: SparseMap,
    i_pao: SparseMap,
}

impl Maps {
    fn view(&self) -> TransformMaps<'_> {
        TransformMaps {
            aux_to_ao_lmo: &self.k_mu,
            aux_to_ao_pao: &self.k_nu,
            aux_to_lmo: &self.k_i,
            lmo_to_ao: &self.i_mu,
            pao_to_ao: &self.pao_nu,
            lmo_to_pao_ext: &self.i_pao,
        }
    }
}

fn full(n_rows: usize, n_cols: usize) -> SparseMap {
    let row: Vec<usize> = (0..n_cols).collect();
    SparseMap::from_lists(n_cols, &vec![row; n_rows])
}

fn full_maps(case: &Case) -> Maps {
    let (nao, naux) = (case.eri.nao(), case.eri.naux());
    Maps {
        k_mu: full(naux, nao),
        k_nu: full(naux, nao),
        k_i: full(naux, case.n_lmo),
        i_mu: full(case.n_lmo, nao),
        pao_nu: full(nao, nao),
        i_pao: full(case.n_lmo, nao),
    }
}

/// A seeded random subset of `0..n`, each member kept with probability
/// `p`, never empty.
fn subset(rng: &mut XorShiftRng, n: usize, p: f64) -> Vec<usize> {
    let mut list: Vec<usize> = (0..n).filter(|_| rng.random_bool(p)).collect();
    if list.is_empty() {
        list.push(rng.random_range(0..n));
    }
    list
}

/// The functions of the atoms `atoms`, sorted: `of[f]` is function f's atom.
fn functions_of(atoms: &[usize], of: &[usize]) -> Vec<usize> {
    (0..of.len()).filter(|f| atoms.contains(&of[*f])).collect()
}

/// Seeded random maps closed under atoms: each column list is whole atoms,
/// and each aux-side row is drawn per aux atom, so every function of an aux
/// atom (hence of an aux shell) has the same row.
fn random_maps(case: &Case, rng: &mut XorShiftRng) -> Maps {
    let ao_atom = ao_atoms(&case.basis);
    let aux_atom = ao_atoms(&case.aux);
    let natoms = case.basis.natoms() as usize;
    let (nao, naux) = (ao_atom.len(), aux_atom.len());
    let mut by_aux_atom = |n: usize, p: f64, expand: Option<&[usize]>| -> SparseMap {
        let per_atom: Vec<Vec<usize>> = (0..natoms)
            .map(|_| {
                let picked = subset(rng, if expand.is_some() { natoms } else { n }, p);
                match expand {
                    Some(of) => functions_of(&picked, of),
                    None => picked,
                }
            })
            .collect();
        let rows: Vec<Vec<usize>> = (0..naux).map(|k| per_atom[aux_atom[k]].clone()).collect();
        SparseMap::from_lists(n, &rows)
    };
    let k_mu = by_aux_atom(nao, 0.6, Some(&ao_atom));
    let k_nu = by_aux_atom(nao, 0.6, Some(&ao_atom));
    let k_i = by_aux_atom(case.n_lmo, 0.5, None);
    let mut per_row = |rows: usize, p: f64| -> SparseMap {
        let lists: Vec<Vec<usize>> = (0..rows)
            .map(|_| functions_of(&subset(rng, natoms, p), &ao_atom))
            .collect();
        SparseMap::from_lists(nao, &lists)
    };
    let i_mu = per_row(case.n_lmo, 0.6);
    let pao_nu = per_row(nao, 0.6);
    let i_pao = per_row(case.n_lmo, 0.5);
    Maps {
        k_mu,
        k_nu,
        k_i,
        i_mu,
        pao_nu,
        i_pao,
    }
}

/// Every stored element against the masked dense transformation, and the
/// slabs' lists against the maps: the relative error.
fn check(case: &Case, dense: &[f64], maps: &Maps, got: &Transformed) -> f64 {
    let (nao, naux, n_lmo) = (case.eri.nao(), case.eri.naux(), case.n_lmo);
    let lmo_aux = maps.k_i.inverse();
    assert_eq!(got.slabs.len(), n_lmo);
    let mut reference: Vec<Vec<f64>> = Vec::with_capacity(n_lmo);
    for (i, slab) in got.slabs.iter().enumerate() {
        // Nothing outside the orbital's extended lists is stored.
        assert_eq!(slab.paos, maps.i_pao.row(i), "LMO {i}'s PAO list");
        assert_eq!(slab.aux, lmo_aux.row(i), "LMO {i}'s aux list");
        assert_eq!(slab.values.len(), slab.paos.len() * slab.aux.len());
        reference.push(vec![0.0; slab.values.len()]);
    }
    let mut c_k = vec![0.0; nao];
    let mut half = vec![0.0; nao];
    for k in 0..naux {
        let (k_mu, k_nu) = (maps.k_mu.row(k), maps.k_nu.row(k));
        let e = &dense[nao * nao * k..nao * nao * (k + 1)];
        for &i in maps.k_i.row(k) {
            let domain = maps.i_mu.row(i);
            for (mu, x) in c_k.iter_mut().enumerate() {
                let kept = k_mu.contains(&mu) && domain.contains(&mu);
                *x = if kept { case.c[mu + nao * i] } else { 0.0 };
            }
            // (i ν|K) over every ν.
            for (nu, h) in half.iter_mut().enumerate() {
                *h = (0..nao).map(|mu| c_k[mu] * e[mu + nao * nu]).sum();
            }
            let slab = &got.slabs[i];
            let q = slab.aux.binary_search(&k).unwrap();
            for (p, &pao) in slab.paos.iter().enumerate() {
                let domain = maps.pao_nu.row(pao);
                reference[i][p + slab.paos.len() * q] = (0..nao)
                    .filter(|nu| k_nu.contains(nu) && domain.contains(nu))
                    .map(|nu| case.paos[nu + nao * pao] * half[nu])
                    .sum();
            }
        }
    }
    let (mut error, mut largest) = (0.0_f64, 0.0_f64);
    for (slab, want) in got.slabs.iter().zip(&reference) {
        for (g, w) in slab.values.iter().zip(want) {
            largest = largest.max(w.abs());
            error = error.max((g - w).abs());
        }
    }
    assert!(largest > 0.0, "the reference is not all zero");
    error / largest
}

fn full_maps_case(name: &str, seed: u64) {
    let case = case(name, seed);
    let dense = case.eri.dense();
    let maps = full_maps(&case);
    let got = transform(
        &case.eri,
        &case.basis,
        &case.aux,
        &case.c,
        &case.paos,
        &maps.view(),
    );
    assert_eq!(got.integrals, got.dense_integrals);
    let relative = check(&case, &dense, &maps, &got);
    println!(
        "{name} full maps: max |Δ| / max |T| {relative:.2e}, bar {BAR:.0e}; integrals {} of {} ({:.3})",
        got.integrals,
        got.dense_integrals,
        got.fraction()
    );
    assert!(relative <= BAR, "relative error {relative:e}");
}

fn truncated_case(name: &str, seed: u64, draws: usize) {
    let case = case(name, seed);
    let dense = case.eri.dense();
    let mut rng = XorShiftRng::seed_from_u64(seed + 1);
    for draw in 0..draws {
        let maps = random_maps(&case, &mut rng);
        let got = transform(
            &case.eri,
            &case.basis,
            &case.aux,
            &case.c,
            &case.paos,
            &maps.view(),
        );
        assert!(got.integrals < got.dense_integrals);
        let relative = check(&case, &dense, &maps, &got);
        println!(
            "{name} truncated draw {draw}: max |Δ| / max |T| {relative:.2e}, bar {BAR:.0e}; integrals {:.3} of dense",
            got.fraction()
        );
        assert!(relative <= BAR, "draw {draw}: relative error {relative:e}");
    }
}

#[test]
fn water_full_maps_equal_the_dense_transformation() {
    full_maps_case("h2o", 5531);
}

#[test]
fn butane_full_maps_equal_the_dense_transformation() {
    full_maps_case("butane", 5532);
}

#[test]
fn water_truncated_maps_sum_exactly_their_terms() {
    truncated_case("h2o", 5533, 8);
}

#[test]
fn butane_truncated_maps_sum_exactly_their_terms() {
    truncated_case("butane", 5534, 2);
}

#[test]
#[ignore = "timing, reported not gated: run in release with --ignored --nocapture"]
fn butane_full_maps_timing() {
    let case = case("butane", 5535);
    let maps = full_maps(&case);
    let start = Instant::now();
    let got = transform(
        &case.eri,
        &case.basis,
        &case.aux,
        &case.c,
        &case.paos,
        &maps.view(),
    );
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "butane transform, full maps, {} LMOs × {} PAOs × {} aux: {seconds:.2} s on {} rayon threads; {} integrals",
        case.n_lmo,
        case.eri.nao(),
        case.eri.naux(),
        rayon::current_num_threads(),
        got.integrals
    );
}
