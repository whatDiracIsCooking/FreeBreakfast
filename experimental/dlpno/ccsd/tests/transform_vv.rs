//! `(μ̃ ν̃|K)` and `(i j|K)` (#5734) against the dense transformation of
//! `eri3`'s integrals, over the goldens' LMOs and PAOs.
//!
//! The reference is `C^Kᵀ I_K C^K` with the coefficients of aux function `K`
//! zeroed where the maps cut them: a PAO outside `L(K→ν)`, LMO i outside
//! `L(i→μ) ∩ L(K→μ)`. At zero thresholds nothing is cut and it is the plain
//! dense transformation, held elementwise to [`DENSE_BAR`]. In a truncated
//! run the maps say which terms are summed, so the comparison is again an
//! identity, held to [`TRANSFORM_BAR`], the bar of mp2's
//! `tests/transform.rs` for `(i μ̃|K)`. How far the truncated set is from
//! the plain dense one is printed: that is the method's error, not the
//! module's.

use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ccsd::transform_vv::{LikePairs, transform_vv};
use fb_dlpno_mp2::domains::Domains;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;

/// Absolute: rounding of sums of O(1) terms.
const DENSE_BAR: f64 = 1e-12;

/// mp2's `tests/transform.rs`, `BAR`: `max |Δ| ≤ 1e-12 max |T|`.
const TRANSFORM_BAR: f64 = 1e-12;

struct Case {
    orbitals: Orbitals,
    /// `(μν|K)`, `nao² × naux`.
    ao: Vec<f64>,
}

fn case(name: &str) -> Case {
    let orbitals = energy::orbitals(&molecules::load(name).unwrap()).unwrap();
    let ao = Eri3::new(&orbitals.basis, &orbitals.aux).dense();
    Case { orbitals, ao }
}

/// `set` against `Cᵀ I_K C`, `c` cut to `keep(K, function, AO)`: the largest
/// difference from the cut reference, from the plain dense one, and the
/// largest element. Outside `K`'s list the reader must return zero.
fn compare(
    case: &Case,
    set: &LikePairs,
    c: &[f64],
    keep: &dyn Fn(usize, usize, usize) -> bool,
) -> (f64, f64, f64) {
    let nao = case.orbitals.nao();
    let n = c.len() / nao;
    let all: Vec<usize> = (0..n).collect();
    let (mut error, mut truncation, mut largest) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (k, ao) in case.ao.chunks_exact(nao * nao).enumerate() {
        let product = |c: &[f64]| {
            let half = matmul(ao, (nao, nao), false, c, (nao, n), false);
            matmul(c, (nao, n), true, &half, (nao, n), false)
        };
        let cut: Vec<f64> = (0..n)
            .flat_map(|p| (0..nao).map(move |mu| (p, mu)))
            .map(|(p, mu)| if keep(k, p, mu) { c[mu + nao * p] } else { 0.0 })
            .collect();
        let (want, dense) = (product(&cut), product(c));
        let got = set.block(&all, &[k]);
        let members = set.members(k);
        for q in 0..n {
            for p in 0..n {
                let at = p + n * q;
                if members.contains(&p) && members.contains(&q) {
                    error = error.max((got[at] - want[at]).abs());
                    truncation = truncation.max((got[at] - dense[at]).abs());
                    largest = largest.max(want[at].abs());
                } else {
                    assert_eq!(got[at], 0.0, "K {k}: ({p}, {q}) is not in its list");
                }
            }
        }
    }
    (error, truncation, largest)
}

fn check(
    name: &str,
    case: &Case,
    pairs: &SparseMap,
    thresholds: &Thresholds,
    relative: bool,
) -> Domains {
    let o = &case.orbitals;
    let maps = energy::domains(o, pairs, thresholds);
    let got = transform_vv(o, &maps);
    let pao = compare(case, &got.pao, &o.paos.coefficients, &|k, _, mu| {
        maps.aux_pao_ao.row(k).contains(&mu)
    });
    let lmo = compare(case, &got.lmo, &o.lmos.coefficients, &|k, i, mu| {
        maps.aux_lmo_ao.row(k).contains(&mu) && maps.lmo_ao.row(i).contains(&mu)
    });
    for (what, (error, truncation, largest), stored) in [
        ("(μ̃ν̃|K)", pao, got.pao.len()),
        ("(ij|K)", lmo, got.lmo.len()),
    ] {
        let (error, bar) = if relative {
            (error / largest, TRANSFORM_BAR)
        } else {
            (error, DENSE_BAR)
        };
        println!(
            "{name} {what}: |Δ| {error:.2e}, bar {bar:.0e}; from the dense {truncation:.2e}; \
             {stored} stored"
        );
        assert!(
            largest > 0.0 && error <= bar,
            "{name} {what}: |Δ| {error:e}"
        );
    }
    maps
}

#[test]
fn zero_thresholds_are_the_dense_transformation() {
    for name in ["h2o_dimer", "butane"] {
        let case = case(name);
        let zero = Thresholds::zero();
        let pairs = energy::pairs(&case.orbitals, &zero).unwrap().map;
        let maps = check(name, &case, &pairs, &zero, false);
        // Nothing is cut or left out.
        let (nao, n) = (case.orbitals.nao(), case.orbitals.n_lmo());
        assert!(
            (0..maps.aux_pao.n_rows())
                .all(|k| { maps.aux_pao.row(k).len() == nao && maps.aux_lmo.row(k).len() == n })
        );
    }
}

#[test]
fn truncated_maps_sum_exactly_their_terms() {
    let case = case("butane");
    let defaults = Thresholds::default();
    let pairs = energy::pairs(&case.orbitals, &defaults).unwrap().map;
    check("butane, defaults", &case, &pairs, &defaults, true);
    // At the defaults butane's maps reach every PAO and AO. The diagonal
    // pairs alone at looser cutoffs do not.
    let loose = Thresholds {
        t_cut_do: 0.15,
        t_cut_mkn: 0.05,
        t_cut_c: 0.1,
        ..defaults
    };
    let n = case.orbitals.n_lmo();
    let diagonal = SparseMap::from_lists(n, &(0..n).map(|i| [i]).collect::<Vec<_>>());
    let maps = check("butane, diagonal, loose", &case, &diagonal, &loose, true);
    let nao = case.orbitals.nao();
    assert!(
        (0..maps.aux_pao.n_rows())
            .any(|k| maps.aux_pao.row(k).len() < nao && maps.aux_pao_ao.row(k).len() < nao),
        "the loose thresholds cut the PAOs and their AOs"
    );
}

#[test]
fn the_reader_takes_any_list_in_any_order() {
    let case = case("h2o");
    let o = &case.orbitals;
    let zero = Thresholds::zero();
    let maps = energy::domains(o, &energy::pairs(o, &zero).unwrap().map, &zero);
    let pao = transform_vv(o, &maps).pao;
    let (members, aux) = ([7, 0, 23, 4], [101, 3, 4, 0]);
    let all: Vec<usize> = (0..o.nao()).collect();
    let got = pao.block(&members, &aux);
    for (m, &k) in aux.iter().enumerate() {
        let full = pao.block(&all, &[k]);
        for (q, &nu) in members.iter().enumerate() {
            for (p, &mu) in members.iter().enumerate() {
                assert_eq!(got[p + 4 * (q + 4 * m)], full[mu + o.nao() * nu]);
            }
        }
    }
}
