//! The (T0) energy and what it decides (#6252).
//!
//! - **Zero thresholds**, `h2o` and `h2o_dimer`, seeded random singles and
//!   doubles, each pair and singles space in a random complete basis of its
//!   own: every triple's energy is the oracle's to [`ENERGY_BAR`], the
//!   starting amplitudes are too, and nothing is dropped. A triple's own
//!   space is canonical, as `Δ` needs, so the source is compared once more
//!   with the triples in random bases.
//! - **The defaults and seeded thresholds**, `h2o_dimer`: dropped, strong and weak partition the list, and
//!   the energies' parts are their sums.
//! - **The separated dimer** at the defaults: every triple over both
//!   monomers is unlisted or dropped, and with every pair kept each is listed
//!   and dropped, their energies' sum
//!   less than [`SEPARATED_BAR`]. Three orbitals over 60 bohr: the amplitude
//!   falls as R⁻³ and the energy as R⁻⁶, so the bar has room.

mod common;

use common::ccsd::{Basis, rng};
use common::{Defaults, Setting, TERM_BAR, difference};
use fb_dlpno_ccsd::energy::{Amplitudes, converge};
use fb_dlpno_ccsd::linalg::transposed;
use fb_dlpno_ccsd::pno_integrals::Source;
use fb_dlpno_ccsd::transform_vv::transform_vv;
use fb_dlpno_ccsdt::dense::{self, remove_symmetric};
use fb_dlpno_ccsdt::goldens::triple_index;
use fb_dlpno_ccsdt::overlaps::carried;
use fb_dlpno_ccsdt::t0::{T0, bare_source, t0};
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use fb_dlpno_ccsdt::triples::Triples;
use fb_dlpno_mp2::{energy, molecules};
use rand::RngExt;

const ENERGY_BAR: f64 = 1e-10;
const SEPARATED_BAR: f64 = 1e-7;

#[test]
fn every_triple_has_the_oracles_energy_at_zero_thresholds() {
    for name in ["h2o", "h2o_dimer"] {
        let s = Setting::new(name, Basis::Random(6252));
        let (case, o, v) = (&s.case, s.t.o, s.t.v);
        let want = dense::t0_energy(&case.dense, &s.t).unwrap();
        let amplitudes = Amplitudes {
            t1: s.t1.clone(),
            t2: s.t2.clone(),
        };
        let got = t0(
            &case.source(),
            &case.orbitals,
            &s.bases,
            s.triples.clone(),
            &amplitudes,
            &CcsdtThresholds::zero(),
        )
        .unwrap();
        assert!(got.dropped.is_empty() && got.triples.triples == s.triples.triples);
        let (mut energies, mut starts) = (0.0_f64, 0.0_f64);
        for (t, triple) in got.triples.triples.iter().enumerate() {
            let e = want.energies[triple_index(o, triple.lmos)];
            energies = energies
                .max((got.accurate[t] - e).abs())
                .max((got.iterated[t] - e).abs());
            let into = transposed(&case.in_canonical(&got.spaces[t]), (v, v));
            let [i, j, k] = triple.lmos;
            let t3 = carried(
                want.amplitudes.block(i, j, k),
                [v; 3],
                [Some((into.as_slice(), v)); 3],
            );
            starts = starts.max(difference(&got.t3[t], &t3));
        }
        let total: f64 = want.energies.iter().sum();
        println!(
            "{name}: E(T0) {total:.6}, a triple's |Δ| {energies:.2e} Eh, starting T3 {starts:.2e}, \
             bar {ENERGY_BAR:e}"
        );
        assert!(energies <= ENERGY_BAR && starts <= ENERGY_BAR);
        assert!(
            (got.energy() - total).abs() <= ENERGY_BAR && got.delta_e_tno().abs() <= ENERGY_BAR
        );

        // W = −Δ t of the oracle, in the canonical virtuals.
        let mut w = want.amplitudes;
        let e = |p: usize| case.dense.fock[p + (o + v) * p];
        for (at, x) in w.t3.iter_mut().enumerate() {
            let [a, b, c] = [at, at / v, at / (v * v)].map(|x| e(o + x % v));
            let ijk = at / v.pow(3);
            let [i, j, k] = [ijk, ijk / o, ijk / (o * o)].map(|x| e(x % o));
            *x *= i + j + k - a - b - c;
        }
        let x = s.overlaps();
        let got: Vec<Vec<f64>> = (0..s.triples.len())
            .map(|t| {
                let (blocks, _) = s.oracle_blocks(&case.dense, t);
                let t2 = x.doubles_in(t, &x.target(t), &s.t2);
                remove_symmetric(&bare_source(&blocks, &t2), v)
            })
            .collect();
        let error = s.triples_error(&got, &w);
        println!("{name}: the source in random bases {error:.2e} relative, bar {TERM_BAR:e}");
        assert!(error <= TERM_BAR);
    }
}

fn report(name: &str, t: &T0) {
    let count = t.strong.iter().filter(|&&s| s).count();
    println!(
        "{name}: strong {count}, weak {}, dropped {}; E(T0) {:.8}, ΔE_TNO {:.2e}, ΔE_screened {:.2e}",
        t.strong.len() - count,
        t.dropped.len(),
        t.energy(),
        t.delta_e_tno(),
        t.delta_e_screened()
    );
}

#[test]
fn the_classes_partition_the_list() {
    let d = Defaults::new("h2o_dimer");
    let like = transform_vv(&d.orbitals, &d.pairs.domains);
    let amplitudes = Amplitudes {
        t1: d.bases.single.iter().map(|s| vec![0.0; s.len()]).collect(),
        t2: d.t2.clone(),
    };
    let mut rng = rng(6252);
    let mut power = |low: f64, high: f64| 10.0_f64.powf(rng.random_range(low..high));
    let mut seen = [false; 3];
    for run in 0..4 {
        let thresholds = if run == 0 {
            CcsdtThresholds::default()
        } else {
            CcsdtThresholds {
                t_cut_tno_pre: power(-7.0, -5.0),
                t_cut_triples: power(-6.0, -4.5),
                t_cut_tno: power(-8.0, -6.0),
                strong_fraction: power(-0.5, 0.0),
                ..CcsdtThresholds::default()
            }
        };
        let source = d.source(&like);
        let got = t0(
            &source,
            &d.orbitals,
            &d.bases,
            d.triples.clone(),
            &amplitudes,
            &thresholds,
        )
        .unwrap();
        println!(
            "screening TNOs {:.1e}, triples {:.1e}, TNOs {:.1e}, strong share {:.2}",
            thresholds.t_cut_tno_pre,
            thresholds.t_cut_triples,
            thresholds.t_cut_tno,
            thresholds.strong_fraction
        );
        report("h2o_dimer", &got);
        let kept = got.triples.triples.iter().map(|t| t.lmos);
        let mut all: Vec<[usize; 3]> = kept.chain(got.dropped.iter().map(|d| d.lmos)).collect();
        all.sort_unstable();
        let listed: Vec<[usize; 3]> = d.triples.triples.iter().map(|t| t.lmos).collect();
        assert_eq!(all, listed);
        assert!(
            got.dropped
                .iter()
                .all(|d| d.energy.abs() < thresholds.t_cut_triples)
        );
        let n = got.triples.len();
        assert_eq!(
            [
                got.strong.len(),
                got.spaces.len(),
                got.t3.len(),
                got.accurate.len()
            ],
            [n; 4]
        );
        for (t3, space) in got.t3.iter().zip(&got.spaces) {
            assert_eq!(t3.len(), space.len().pow(3));
        }

        let sum: f64 = got.dropped.iter().map(|d| d.energy).sum();
        assert_eq!(got.delta_e_screened(), sum);
        // The strong ones cover the share, and not without the smallest.
        let size = |strong: bool| {
            let classes = got.accurate.iter().zip(&got.strong);
            classes
                .filter(move |(_, s)| **s == strong)
                .map(|(e, _)| e.abs())
        };
        let smallest = size(true).fold(f64::INFINITY, f64::min);
        assert!(size(false).all(|e| e <= smallest));
        let covered: f64 = size(true).sum();
        let share = thresholds.strong_fraction * (covered + size(false).sum::<f64>());
        assert!(covered >= share * (1.0 - 1e-12) && covered - smallest < share);
        seen[0] |= !got.dropped.is_empty();
        seen[1] |= size(true).count() > 0;
        seen[2] |= size(false).count() > 0;
    }
    assert_eq!(seen, [true; 3], "each class has a triple in some run");
}

/// Runs `h2o_dimer_60` and returns how many triples over both monomers were
/// dropped; none is kept.
fn separated(thresholds: &CcsdtThresholds) -> usize {
    let molecule = molecules::load("h2o_dimer_60").unwrap();
    let orbitals = energy::orbitals(&molecule).unwrap();
    let ccsd = converge(&orbitals, &thresholds.ccsd).unwrap();
    let triples = Triples::new(&orbitals, &ccsd.pairs, thresholds).unwrap();
    let source = Source {
        metric: &orbitals.metric,
        slabs: &ccsd.pairs.transformed.slabs,
        like: &ccsd.like,
    };
    let bases = &ccsd.equations.bases;
    let listed = triples.len();
    let got = t0(
        &source,
        &orbitals,
        bases,
        triples,
        &ccsd.amplitudes,
        thresholds,
    )
    .unwrap();
    report("h2o_dimer_60", &got);
    // Whether an LMO is on the first one's monomer, by its centroid.
    let centroids = &orbitals.lmos.centroids;
    let near = |i: usize| {
        let d = (0..3).map(|x| (centroids[i][x] - centroids[0][x]).powi(2));
        d.sum::<f64>() < 100.0
    };
    assert_eq!((0..8).filter(|&i| near(i)).count(), 4, "two monomers");
    let spans = |lmos: [usize; 3]| lmos.iter().any(|&i| near(i) != near(lmos[0]));
    assert!(got.triples.triples.iter().all(|t| !spans(t.lmos)));
    let between: Vec<f64> = got
        .dropped
        .iter()
        .filter(|d| spans(d.lmos))
        .map(|d| d.energy)
        .collect();
    let sum: f64 = between.iter().sum();
    println!(
        "{listed} listed, {} between the monomers dropped, {sum:.2e} Eh, bar {SEPARATED_BAR:e}",
        between.len()
    );
    assert!(sum.abs() < SEPARATED_BAR);
    between.len()
}

#[test]
fn no_triple_spans_a_separated_dimer() {
    let defaults = CcsdtThresholds::default();
    separated(&defaults);
    // The defaults list none: with every pair kept, the screening drops them.
    let mut listed = defaults;
    listed.ccsd.mp2.t_cut_pre = 0.0;
    listed.ccsd.mp2.t_cut_do_ij = 0.0;
    listed.ccsd.t_cut_pairs_mp2 = 0.0;
    assert_eq!(separated(&listed), 80);
}
