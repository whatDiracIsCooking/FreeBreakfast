//! The memory caps (#6255) on `h2o_dimer` at the defaults:
//!
//! - **blocks**: caps that hold every triple, about half and none give the
//!   same three residuals to the bit, and converged energies within
//!   [`BLOCKS_BAR`]; the store's own count never passes the cap and one
//!   triple a thread;
//! - **history**: with two vectors, and with the triples out of the
//!   extrapolation, the energy is within [`HISTORY_BAR`] of the whole
//!   history's, and what is held is within the cap.

use std::sync::OnceLock;

use fb_dlpno_ccsd::energy::{Converged, DIIS, converge};
use fb_dlpno_ccsd::pno_integrals::Source;
use fb_dlpno_ccsdt::energy::{Equations, Iterate, IterationTimings, Solution, Solver};
use fb_dlpno_ccsdt::goldens;
use fb_dlpno_ccsdt::overlaps::Overlaps;
use fb_dlpno_ccsdt::store::{Limits, Store, available_memory, bytes_in, bytes_of};
use fb_dlpno_ccsdt::t0::{T0, t0};
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use fb_dlpno_ccsdt::triples::Triples;
use fb_dlpno_mp2::energy::{Orbitals, orbitals};
use rayon::prelude::*;

/// Any cap of the blocks against another, hartree.
const BLOCKS_BAR: f64 = 1e-10;

/// A shorter history against the whole, hartree.
const HISTORY_BAR: f64 = 1e-9;

/// Everything before the triples' equations.
struct Case {
    orbitals: Orbitals,
    c: Converged,
    t0: T0,
}

impl Case {
    fn source(&self) -> Source<'_> {
        Source {
            metric: &self.orbitals.metric,
            slabs: &self.c.pairs.transformed.slabs,
            like: &self.c.like,
        }
    }

    fn overlaps(&self) -> Overlaps<'_> {
        let bases = &self.c.equations.bases;
        Overlaps::new(
            &self.orbitals.paos,
            bases,
            &self.t0.triples,
            &self.t0.spaces,
        )
    }

    fn equations<'a>(&'a self, overlaps: &'a Overlaps<'a>, limits: &Limits) -> Equations<'a> {
        let fock = &self.orbitals.lmos.fock;
        Equations::new(self.source(), &self.c.equations, overlaps, fock, limits).unwrap()
    }

    fn start(&self) -> Iterate {
        Iterate {
            pairs: self.c.amplitudes.clone(),
            t3: self.t0.t3.clone(),
        }
    }

    /// The bytes of the singles and doubles' whole history with `vectors` of
    /// the triples'.
    fn history(&self, vectors: usize) -> usize {
        let t = &self.c.amplitudes;
        let strong = t.t2.iter().zip(&self.c.equations.strong);
        let strong: Vec<_> = strong
            .filter(|(_, s)| **s)
            .map(|(x, _)| x.clone())
            .collect();
        let pairs = bytes_in(&t.t1) + bytes_in(&strong);
        2 * (DIIS * pairs + vectors * bytes_in(&self.t0.t3))
    }

    /// The solution with room for `vectors`, and its energy.
    fn solved(&self, vectors: usize) -> (Solution, f64) {
        let overlaps = self.overlaps();
        let limits = Limits {
            blocks: Some(usize::MAX),
            history: Some(self.history(vectors)),
        };
        let equations = self.equations(&overlaps, &limits);
        let solution = equations.solve(self.start(), &Solver::default()).unwrap();
        let energy = equations.ccsd.energy(&solution.amplitudes.pairs);
        println!(
            "room for {vectors} vectors: {} kept, {} updates, E {energy:.13}",
            solution.vectors, solution.iterations
        );
        (solution, energy)
    }
}

fn case() -> &'static Case {
    static CASE: OnceLock<Case> = OnceLock::new();
    CASE.get_or_init(|| {
        let thresholds = CcsdtThresholds::default();
        let orbitals = orbitals(&goldens::molecule("h2o_dimer").unwrap()).unwrap();
        let c = converge(&orbitals, &thresholds.ccsd).unwrap();
        let source = Source {
            metric: &orbitals.metric,
            slabs: &c.pairs.transformed.slabs,
            like: &c.like,
        };
        let triples = Triples::new(&orbitals, &c.pairs, &thresholds).unwrap();
        let bases = &c.equations.bases;
        let t0 = t0(
            &source,
            &orbitals,
            bases,
            triples,
            &c.amplitudes,
            &thresholds,
        )
        .unwrap();
        assert!(t0.spaces.iter().all(|s| !s.is_empty()));
        Case { orbitals, c, t0 }
    })
}

/// The whole history's solution, shared by the tests.
fn whole() -> &'static (Solution, f64) {
    static WHOLE: OnceLock<(Solution, f64)> = OnceLock::new();
    WHOLE.get_or_init(|| case().solved(DIIS))
}

/// Every bit of an iterate.
fn bits(x: &Iterate) -> Vec<u64> {
    let all = [&x.pairs.t1, &x.pairs.t2, &x.t3];
    all.into_iter()
        .flatten()
        .flatten()
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn a_cap_on_the_blocks_changes_no_bit() {
    let case = case();
    let overlaps = case.overlaps();
    let sizes: Vec<usize> = (0..overlaps.spaces.len())
        .map(|t| bytes_of(&overlaps, t))
        .collect();
    let all: usize = sizes.iter().sum();
    let largest = *sizes.iter().max().unwrap();
    let (held_all, energy) = whole();
    let mut first: Option<Vec<u64>> = None;
    for cap in [all, all / 2, 0] {
        let limits = Limits {
            blocks: Some(cap),
            history: Some(case.history(DIIS)),
        };
        let equations = case.equations(&overlaps, &limits);
        let store = &equations.store;
        // At the converged amplitudes no term is zero.
        let mut timings = IterationTimings::default();
        let r = equations
            .residual(&held_all.amplitudes, &mut timings)
            .unwrap();
        assert!(
            first.get_or_insert_with(|| bits(&r)) == &bits(&r),
            "cap {cap}: the residual moved"
        );
        let solution = equations.solve(case.start(), &Solver::default()).unwrap();
        let error = (equations.ccsd.energy(&solution.amplitudes.pairs) - energy).abs();
        let most = cap + rayon::current_num_threads() * largest;
        println!(
            "cap {cap} of {all}: {} of {} held, {} bytes, peak {}, at most {most}; \
             |ΔE| {error:.1e}, bar {BLOCKS_BAR:.0e}",
            store.held(),
            sizes.len(),
            store.bytes(),
            store.peak()
        );
        assert_eq!(store.held() == sizes.len(), cap == all);
        assert_eq!(store.held() == 0, cap == 0);
        assert!(store.bytes() <= cap && store.peak() <= most);
        // A rebuilt triple is counted, and by the time all are back, gone.
        assert_eq!(store.peak() > store.bytes(), cap < all);
        assert!(error < BLOCKS_BAR, "cap {cap}: |ΔE| {error:e}");
    }
}

#[test]
fn the_count_is_what_the_blocks_hold() {
    let case = case();
    let overlaps = case.overlaps();
    let fock = &case.orbitals.lmos.fock;
    let none = Store::new(case.source(), &overlaps, fock, 0).unwrap();
    let all = Store::new(case.source(), &overlaps, fock, usize::MAX).unwrap();
    let sizes: Vec<usize> = (0..overlaps.spaces.len())
        .into_par_iter()
        .map(|t| {
            let (held, rebuilt) = (all.blocks(t).unwrap(), none.blocks(t).unwrap());
            assert_eq!(held.0, rebuilt.0, "triple {t}");
            let f = &rebuilt.1;
            let fock = [&f.oo, &f.ov, &f.vv, &f.vo].map(Vec::len);
            8 * (rebuilt.0.stored().iter().sum::<usize>() + fock.iter().sum::<usize>())
        })
        .collect();
    for (t, &size) in sizes.iter().enumerate() {
        assert_eq!(size, bytes_of(&overlaps, t), "triple {t}");
    }
    assert_eq!(all.bytes(), sizes.iter().sum::<usize>());
    assert_eq!([none.bytes(), none.held()], [0, 0]);
    // Two lent at once are both counted.
    let before = Store::new(case.source(), &overlaps, fock, 0).unwrap();
    let lent = (before.blocks(0).unwrap(), before.blocks(1).unwrap());
    drop(lent);
    drop(before.blocks(0).unwrap());
    assert_eq!(before.peak(), sizes[0] + sizes[1]);
}

#[test]
fn a_short_history_converges_to_the_same_energy() {
    let case = case();
    let (full, energy) = whole();
    assert_eq!(full.vectors, DIIS);
    for vectors in [2, 0] {
        let (solution, e) = case.solved(vectors);
        let error = (e - energy).abs();
        println!("{vectors} vectors: |ΔE| {error:.1e}, bar {HISTORY_BAR:.0e}");
        assert_eq!(solution.vectors, vectors);
        assert!(solution.history <= case.history(vectors));
        assert!(error < HISTORY_BAR, "{vectors} vectors: |ΔE| {error:e}");
    }
}

#[test]
#[ignore = "a measurement, by hand"]
fn what_a_shorter_history_costs() {
    for vectors in [0, 2, 3, 4, 5, 6, 8] {
        case().solved(vectors);
    }
}

#[test]
fn the_default_limits_are_shares_of_the_free_memory() {
    let (free, [blocks, history]) = (available_memory(), Limits::default().now());
    // The machine's own number moves between the two reads.
    let near = |x: usize, share: f64| (x as f64 / (share * free as f64) - 1.0).abs() < 0.2;
    assert!(near(blocks, 0.5) && near(history, 0.25));
    let given = Limits {
        blocks: Some(7),
        history: Some(0),
    };
    assert_eq!(given.now(), [7, 0]);
}
