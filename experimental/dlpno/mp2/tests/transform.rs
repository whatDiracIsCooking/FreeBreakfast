//! The sparse three-index transformation (#5531) against the dense one, on
//! H2O and butane with seeded random coefficients (a linear map needs no
//! LMOs or PAOs to be checked).
//!
//! The reference is plain loops over `eri3`'s dense tensor, per aux function
//! `K`: `T(i, μ̃, K) = Σ_μν C^K_μi P̃^K_νμ̃ (μν|K)`, with `C^K` zeroed outside
//! `L(i→μ) ∩ L(K→μ)` and `P̃^K` outside `L(K→ν)`, the same AOs for every
//! PAO (#5606). At full maps that is the plain dense transformation.
//!
//! And the reason for that rule, on octane's PAOs: cut to one common AO
//! set, a domain's orthonormal PAO combinations keep an error of a few
//! `t_cut_c` whatever their overlap eigenvalue λ; cut each to its own
//! `L(μ̃→ν)`, the error grows as `λ^{-1/2}`
//! (`the_common_cut_is_not_amplified_by_redundancy`).
//!
//! The bar, **1e-12 relative** (`max |Δ| ≤ 1e-12 max |T|`): the module and
//! the reference sum the same terms in different orders (two products
//! against a double loop), so they differ by rounding alone, a few ulps of
//! the largest partial sums; the terms are bounded by `max |C| max |P̃|
//! max |(μν|K)|` with `|C|, |P̃| ≤ 1`, and the sums run over at most `nao²`
//! terms of mixed sign, so the gap is near `1e-15` of the largest element.
//! The truncated case is an identity, not an approximation: the maps say
//! which terms are summed.
//!
//! A stored tensor (`eri3::PackedTensor`, #6092) goes through the same
//! contraction: `host_scf`'s packed tensor of the same integrals gives
//! `Eri3`'s slabs at the default maps to the same bar, which is here the
//! two integral routes' own agreement (each within some 1e-13 of PySCF's,
//! `tests/eri3.rs`), the map being linear in the tensor.

use std::time::Instant;

use fb_basis::BasisSet;
use fb_dlpno_mp2::energy;
use fb_dlpno_mp2::eri3::{BlockSource, Eri3, PackedTensor};
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::pao::{Paos, ao_atoms};
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2::transform::{TransformMaps, Transformed, transform};
use fb_host_scf::three_center::{pair_count, tensor_into};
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
    // `transform` requires L(K→ν) ⊇ L(μ̃→ν) for every μ̃ ∈ L(K→μ̃), as the
    // method's chain gives; the random rows are widened to it.
    let k_nu = k_nu.union(&k_i.chain(&i_pao).chain(&pao_nu));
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
                reference[i][p + slab.paos.len() * q] = (0..nao)
                    .filter(|nu| k_nu.contains(nu))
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

/// The packed tensor of the same integrals in `Eri3`'s place, at the
/// energy's own LMOs, PAOs and default maps.
fn stored_tensor_case(name: &str) {
    let molecule = molecules::load(name).unwrap();
    let orbitals = energy::orbitals(&molecule).unwrap();
    let thresholds = Thresholds::default();
    let list = energy::pairs(&orbitals, &thresholds).unwrap();
    let domains = energy::domains(&orbitals, &list.map, &thresholds);
    let want = energy::half_transform(&orbitals, &domains);
    let (basis, aux) = (&orbitals.basis, &orbitals.aux);
    let (nao, naux) = (orbitals.nao(), aux.nao_sphe() as usize);
    let mut tensor = vec![0.0; pair_count(nao) * naux];
    tensor_into(basis, aux, &mut tensor);
    let got = transform(
        &PackedTensor::new(basis, aux, &tensor),
        basis,
        aux,
        &orbitals.lmos.coefficients,
        &orbitals.paos.coefficients,
        &TransformMaps {
            aux_to_ao_lmo: &domains.aux_lmo_ao,
            aux_to_ao_pao: &domains.aux_pao_ao,
            aux_to_lmo: &domains.aux_lmo,
            lmo_to_ao: &domains.lmo_ao,
            pao_to_ao: &domains.pao_ao,
            lmo_to_pao_ext: &domains.ext_pao,
        },
    );
    assert_eq!(got.integrals, want.integrals);
    let (mut error, mut largest) = (0.0_f64, 0.0_f64);
    for (g, w) in got.slabs.iter().zip(&want.slabs) {
        assert_eq!((&g.paos, &g.aux), (&w.paos, &w.aux));
        for (g, w) in g.values.iter().zip(&w.values) {
            largest = largest.max(w.abs());
            error = error.max((g - w).abs());
        }
    }
    let relative = error / largest;
    println!("{name} stored tensor: max |Δ| / max |T| {relative:.2e}, bar {BAR:.0e}");
    assert!(relative <= BAR, "relative error {relative:e}");
}

#[test]
fn water_dimer_slabs_from_the_stored_tensor() {
    stored_tensor_case("h2o_dimer");
}

#[test]
fn butane_slabs_from_the_stored_tensor() {
    stored_tensor_case("butane");
}

/// A stored tensor's block is its elements, whatever the order of the lists
/// and on both sides of the diagonal: every element told apart, exactly.
#[test]
fn a_stored_tensors_block_is_its_elements() {
    let case = case("h2o", 6092);
    let (nao, naux) = (case.eri.nao(), case.eri.naux());
    let value = |mu: usize, nu: usize, k: usize| (mu.max(nu) * nao + mu.min(nu)) * naux + k;
    let mut tensor = Vec::with_capacity(pair_count(nao) * naux);
    for mu in 0..nao {
        for nu in 0..=mu {
            tensor.extend((0..naux).map(|k| value(mu, nu, k) as f64));
        }
    }
    let stored = PackedTensor::new(&case.basis, &case.aux, &tensor);
    assert_eq!((stored.nao(), stored.naux()), (nao, naux));
    let functions = |set: &BasisSet, shells: &[usize]| -> Vec<usize> {
        let first = |s: usize| set.ao_offset_sphe(s as u32) as usize;
        let count = |s: usize| set.shells()[s].function_count_sphe() as usize;
        shells
            .iter()
            .flat_map(|&s| first(s)..first(s) + count(s))
            .collect()
    };
    let n = case.basis.nshells() as usize;
    let (mu_shells, nu_shells) = ([n - 1, 0, 3], [2, n - 1, 4, 0]);
    let mu_fns = functions(&case.basis, &mu_shells);
    let nu_fns = functions(&case.basis, &nu_shells);
    for k in 0..case.aux.nshells() as usize {
        let mut want = Vec::new();
        for q in functions(&case.aux, &[k]) {
            for &nu in &nu_fns {
                want.extend(mu_fns.iter().map(|&mu| value(mu, nu, q) as f64));
            }
        }
        assert_eq!(stored.block(k, &mu_shells, &nu_shells), want, "K shell {k}");
    }
}

/// A combination of a domain's PAOs cut to one AO set has a tail at most
/// this many times the largest single PAO's tail beyond the same AOs
/// (seen: 6.4 at worst, `notes/transform.md`).
const COMMON_CUT_RATIO: f64 = 20.0;

/// Cut each to its own `L(μ̃→ν)`, some draw's ratio is past this: the
/// `λ^{-1/2}` the common cut removes (seen: 506; 252 at the default
/// cutoff).
const OWN_CUT_RATIO: f64 = 100.0;

/// The S-norm of `nao`-long AO coefficients `e`.
fn s_norm(s: &[f64], e: &[f64]) -> f64 {
    let n = e.len();
    let se = matmul(s, (n, n), false, e, (n, 1), false);
    e.iter().zip(&se).map(|(x, y)| x * y).sum::<f64>().sqrt()
}

/// Octane's PAOs in seeded ball domains (2 to 7 bohr round an atom, as a
/// DOI domain is), at cutoffs `t`: each quasi-canonical PAO
/// `a = P̃_D transform_a` (S-normalized, from `Paos::domain` at the
/// default `s_cut`, so with directions down to λ ≈ 1e-8 relative) cut to
/// the domain's common AO set `∪_{μ̃∈D} L(μ̃→ν)` (what `transform` does:
/// `L(K→ν)` holds that union) loses a tail within [`COMMON_CUT_RATIO`]
/// times the largest single PAO's; cut PAO by PAO it reaches past
/// [`OWN_CUT_RATIO`]. At the default `t_cut_c` = 1e-3 octane's common
/// set is the whole molecule, so the looser cutoffs are the ones that
/// cut anything.
#[test]
fn the_common_cut_is_not_amplified_by_redundancy() {
    let test = molecules::load("octane").unwrap();
    let golden = test.golden().unwrap();
    let atoms = ao_atoms(&test.basis().unwrap());
    let paos = Paos::new(
        &golden.s,
        &golden.c,
        &golden.mo_energy,
        golden.n_occupied,
        atoms.clone(),
    )
    .unwrap();
    let n = paos.nao;
    let natoms = test.molecule.natoms() as usize;
    let positions = test.molecule.positions();
    let s_cut = Thresholds::default().s_cut;
    let mut rng = XorShiftRng::seed_from_u64(5606);
    let mut own_worst = 0.0_f64;
    for t in [1e-3, 3e-2, 1e-1] {
        // L(μ̃→ν) over atoms, as `domains` builds it: kept[atom + natoms μ̃].
        let mut kept = vec![false; natoms * n];
        for mu in 0..n {
            for nu in 0..n {
                if paos.coefficients[nu + n * mu].abs() > t {
                    kept[atoms[nu] + natoms * mu] = true;
                }
            }
        }
        for draw in 0..8 {
            let centre = positions[rng.random_range(0..natoms)];
            let radius: f64 = rng.random_range(2.0..7.0);
            let ball: Vec<usize> = (0..natoms)
                .filter(|&a| {
                    let p = positions[a];
                    let d2 = (p.x - centre.x).powi(2)
                        + (p.y - centre.y).powi(2)
                        + (p.z - centre.z).powi(2);
                    d2.sqrt() < radius
                })
                .collect();
            let domain = paos.domain(&ball, s_cut).unwrap();
            let common: Vec<bool> = (0..natoms)
                .map(|a| domain.paos.iter().any(|&mu| kept[a + natoms * mu]))
                .collect();
            // The tails beyond the common set and beyond each PAO's own:
            // single PAOs first, then the quasi-canonical combinations.
            let tails = |x: &[f64]| -> (f64, f64) {
                let mut own = vec![0.0; n];
                let mut shared = vec![0.0; n];
                for (&mu, &w) in domain.paos.iter().zip(x) {
                    for nu in 0..n {
                        let v = w * paos.coefficients[nu + n * mu];
                        if !kept[atoms[nu] + natoms * mu] {
                            own[nu] += v;
                        }
                        if !common[atoms[nu]] {
                            shared[nu] += v;
                        }
                    }
                }
                (s_norm(&golden.s, &own), s_norm(&golden.s, &shared))
            };
            let d = domain.paos.len();
            let (mut single_own, mut single_common) = (0.0_f64, 0.0_f64);
            for p in 0..d {
                let mut unit = vec![0.0; d];
                unit[p] = 1.0;
                let (own, shared) = tails(&unit);
                single_own = single_own.max(own);
                single_common = single_common.max(shared);
            }
            let (mut combined_own, mut combined_common) = (0.0_f64, 0.0_f64);
            for x in domain.transform.chunks_exact(d) {
                let (own, shared) = tails(x);
                combined_own = combined_own.max(own);
                combined_common = combined_common.max(shared);
            }
            let ratio = if single_common == 0.0 {
                0.0
            } else {
                combined_common / single_common
            };
            let own_ratio = combined_own / single_own;
            own_worst = own_worst.max(own_ratio);
            println!(
                "t {t:.0e} draw {draw}: {} atoms, {} kept of {d}, common set {} of {natoms} atoms; \
                 tails: common {combined_common:.2e} ({ratio:.2} × a PAO's {single_common:.2e}), \
                 own {combined_own:.2e} ({own_ratio:.1} × {single_own:.2e})",
                ball.len(),
                domain.len(),
                common.iter().filter(|&&c| c).count()
            );
            if single_common == 0.0 {
                // Nothing is cut: the combinations lose nothing either.
                assert_eq!(combined_common, 0.0, "t {t:e} draw {draw}");
            } else {
                assert!(
                    ratio <= COMMON_CUT_RATIO,
                    "t {t:e} draw {draw}: common-cut ratio {ratio:.2}, bar {COMMON_CUT_RATIO}"
                );
            }
        }
    }
    assert!(
        own_worst > OWN_CUT_RATIO,
        "the per-PAO cut's worst ratio {own_worst:.1} is not past {OWN_CUT_RATIO}: the check does not discriminate"
    );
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
