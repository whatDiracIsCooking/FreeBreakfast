//! The pair classes (#5735).
//!
//! - **Zero thresholds**: every pair strong, every correction zero, and each
//!   pair's energy the dense semicanonical one over the whole virtual space
//!   and the whole fitting set, to [`PAIR_BAR`]: the same sum in another
//!   basis of the same space, rounding through the PAOs' λ^{-1/2} (mp2's
//!   `notes/pao.md`).
//! - **The 60-bohr dimer at defaults**: no intermolecular pair is strong,
//!   and what they are kept at adds up to the golden semicanonical sum
//!   within [`FAR_BAR`].
//! - **An empty domain** is an error, not a pair of energy zero.
//! - **The partition**: at seeded random thresholds, every pair is in exactly one
//!   class, on the side of each cutoff its energy says.

mod common;

use std::collections::BTreeSet;
use std::sync::LazyLock;

use common::{canonical_of, diagonal, rng};
use fb_dlpno_ccsd::dense::Block::{Occ, Vir};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules::{self, read_json};
use rand::RngExt;

const PAIR_BAR: f64 = 1e-10;
const FAR_BAR: f64 = 1e-8;

fn orbitals(name: &str) -> Orbitals {
    energy::orbitals(&molecules::load(name).unwrap()).unwrap()
}

/// Every pair's semicanonical energy from dense integrals: LMOs, canonical
/// virtuals, `t = −K / (ε_a + ε_b − F_ii − F_jj)`.
fn dense_pair_energies(name: &str, orbitals: &Orbitals) -> Vec<f64> {
    let molecule = molecules::load(name).unwrap();
    let integrals = canonical_of(&molecule, &orbitals.reference);
    let (o, v) = (integrals.o, integrals.v);
    let local = integrals.rotated(&orbitals.lmos.unitary, &diagonal(&vec![1.0; v]));
    let k = local.four_index([Occ, Vir, Occ, Vir]);
    let e = orbitals.reference.virtual_energies();
    let f = &orbitals.fock_diagonal;
    let at = |i: usize, a: usize, j: usize, b: usize| k[(i + o * a) + o * v * (j + o * b)];
    (0..o)
        .flat_map(|i| (i..o).map(move |j| (i, j)))
        .map(|(i, j)| {
            let mut sum = 0.0;
            for b in 0..v {
                for a in 0..v {
                    let direct = at(i, a, j, b);
                    sum -= direct * (2.0 * direct - at(i, b, j, a)) / (e[a] + e[b] - f[i] - f[j]);
                }
            }
            if i == j { sum } else { 2.0 * sum }
        })
        .collect()
}

#[test]
fn zero_thresholds_keep_every_pair_at_its_dense_energy() {
    for name in ["h2o_dimer", "butane"] {
        let orbitals = orbitals(name);
        let pairs = classify(&orbitals, &CcsdThresholds::zero()).unwrap();
        let n = orbitals.n_lmo();
        assert_eq!(pairs.states.len(), n * (n + 1) / 2);
        assert_eq!(pairs.n_strong(), pairs.states.len(), "{name}: all strong");
        assert!(pairs.prescreened.is_empty() && pairs.dropped.is_empty());
        assert_eq!(pairs.delta_e_dip, 0.0);
        assert_eq!(pairs.delta_e_crude(), 0.0);
        assert_eq!(pairs.e_weak(), 0.0);
        let want = dense_pair_energies(name, &orbitals);
        let error = pairs
            .states
            .iter()
            .zip(&want)
            .fold(0.0_f64, |m, (p, w)| m.max((p.pno.energy_pao - w).abs()));
        println!("{name}: pair energies |Δ| {error:.2e}, bar {PAIR_BAR:.0e}");
        assert!(error < PAIR_BAR, "{name}: {error:e}");
    }
}

#[test]
fn the_separated_dimer_has_no_strong_intermolecular_pair() {
    let orbitals = orbitals("h2o_dimer_60");
    let pairs = classify(&orbitals, &CcsdThresholds::default()).unwrap();
    // One monomer sits at the origin, the other at x = 60 bohr.
    let far = |&[i, j]: &[usize; 2]| {
        let x = |i: usize| orbitals.lmos.centroids[i][0] > 30.0;
        x(i) != x(j)
    };
    let mut intermolecular = 0;
    let mut sum = pairs.delta_e_dip;
    assert!(pairs.prescreened.iter().all(far));
    intermolecular += pairs.prescreened.len();
    for d in pairs.dropped.iter().filter(|d| far(&d.pair)) {
        intermolecular += 1;
        sum += d.energy;
    }
    for (state, &strong) in pairs.states.iter().zip(&pairs.strong) {
        if far(&state.pair) {
            assert!(!strong, "{:?} is intermolecular", state.pair);
            intermolecular += 1;
            sum += state.pno.energy_pao;
        }
    }
    assert_eq!(intermolecular, 16);
    let want = read_json("prescreen/h2o_dimer_60/golden.json").unwrap()["e_intermolecular"]
        .as_f64()
        .unwrap();
    println!(
        "dimer_60: intermolecular {sum:.3e}, golden {want:.3e}; {} prescreened, {} dropped, {} \
         weak, {} strong",
        pairs.prescreened.len(),
        pairs.dropped.len(),
        pairs.states.len() - pairs.n_strong(),
        pairs.n_strong()
    );
    assert!((sum - want).abs() < FAR_BAR);
}

/// #5743's sweep: ten times the default `t_cut_mkn` is a crude cutoff of 1,
/// past the population a bond has on one atom, and octane lost every
/// off-diagonal pair at energy zero.
#[test]
fn an_empty_domain_is_an_error() {
    let mut thresholds = CcsdThresholds::default();
    thresholds.crude_mkn_scale = 3.0 / thresholds.mp2.t_cut_mkn;
    let error = classify(&DIMER, &thresholds).unwrap_err().to_string();
    assert!(error.contains("t_cut_mkn = 3e0 leaves LMO"), "{error}");
}

/// The crude maps are those of the dropped pairs' energies: mp2's stages over
/// them give each energy again, to the bit.
#[test]
fn the_dropped_energies_are_the_crude_maps() {
    let thresholds = CcsdThresholds::with_pairs(1e-3);
    let pairs = classify(&DIMER, &thresholds).unwrap();
    let half = energy::half_transform(&DIMER, &pairs.crude);
    let crude = energy::pair_states(&DIMER, &pairs.crude, &half, &thresholds.crude()).unwrap();
    assert_eq!(pairs.dropped.len(), 9);
    assert_eq!(crude.len(), pairs.states.len() + pairs.dropped.len());
    for dropped in &pairs.dropped {
        let [i, j] = dropped.pair;
        let state = &crude[pairs.crude.pair(i, j).unwrap()];
        assert_eq!(state.pno.energy_pao.to_bits(), dropped.energy.to_bits());
        assert!(pairs.domains.pair(i, j).is_none());
    }
}

static DIMER: LazyLock<Orbitals> = LazyLock::new(|| orbitals("h2o_dimer"));

/// Each class on its side of the cutoffs, and the four a partition.
fn is_a_partition(pairs: &Pairs, thresholds: &CcsdThresholds) {
    let n = DIMER.n_lmo();
    let mut seen = BTreeSet::new();
    for &pair in &pairs.prescreened {
        assert!(seen.insert(pair));
    }
    for d in &pairs.dropped {
        assert!(d.pair[0] < d.pair[1]);
        assert!(d.energy.abs() < thresholds.t_cut_pairs_mp2);
        assert!(seen.insert(d.pair));
    }
    assert_eq!(pairs.states.len(), pairs.strong.len());
    for (state, &strong) in pairs.states.iter().zip(&pairs.strong) {
        let [i, j] = state.pair;
        if strong && i != j {
            assert!(state.pno.energy_pao.abs() >= thresholds.t_cut_pairs);
        }
        assert!(strong || i != j, "a diagonal pair is weak");
        assert!(seen.insert(state.pair));
    }
    let every: BTreeSet<[usize; 2]> = (0..n).flat_map(|i| (i..n).map(move |j| [i, j])).collect();
    assert_eq!(seen, every);
}

#[test]
fn every_pair_is_in_one_class() {
    let mut rng = rng(5735);
    for _ in 0..24 {
        let mut power = |low: f64, high: f64| 10.0_f64.powf(rng.random_range(low..high));
        let mut thresholds = CcsdThresholds::with_pairs(power(-6.0, -2.0));
        thresholds.t_cut_pairs_mp2 = power(-3.0, 0.0) * thresholds.t_cut_pairs;
        thresholds.mp2.t_cut_pre = power(-8.0, -2.0);
        thresholds.mp2.t_cut_do_ij = power(-5.0, -1.0);
        is_a_partition(&classify(&DIMER, &thresholds).unwrap(), &thresholds);
    }
}
