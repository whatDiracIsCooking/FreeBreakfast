//! The adjoints' containers against the forward pass's, over a synthetic
//! system with a missing pair and an empty space: each `zeros` has an
//! element for every element the forward stores, and `add` sums block by
//! block. No bar: every number is a small integer.

use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks, Space};
use fb_dlpno_ccsd_gradient::adjoint::{
    AmplitudesAdjoint, BlocksAdjoint, FockAdjoint, SpacesAdjoint,
};
use fb_dlpno_mp2::pao::Paos;

const NAO: usize = 6;

/// Three LMOs without the pair 02, the spaces' sizes from 0 to 4.
fn bases() -> Bases {
    let mut one = vec![0.0; NAO * NAO];
    one.iter_mut().step_by(NAO + 1).for_each(|x| *x = 1.0);
    let paos = Paos {
        nao: NAO,
        coefficients: one.clone(),
        overlap: one.clone(),
        fock: one.clone(),
        atoms: vec![0; NAO],
    };
    let space = |n: usize| Space::new(&paos, (0..NAO).collect(), one[..NAO * n].to_vec());
    let pairs = vec![[0, 0], [0, 1], [1, 1], [1, 2], [2, 2]];
    let pair = [3, 0, 2, 1, 4].map(space).to_vec();
    let single = [4, 3, 4].map(space).to_vec();
    Bases::new(&paos, pairs, pair, single)
}

fn blocks(bases: &Bases, p: usize, naux: usize) -> PairBlocks {
    let (n, no) = (bases.pair[p].len(), bases.occ[p].len());
    PairBlocks {
        pair: bases.pairs[p],
        ends: bases.pairs[p].map(|i| bases.occ[p].partition_point(|&k| k < i)),
        occ: bases.occ[p].clone(),
        aux: (0..naux).collect(),
        n,
        metric: vec![0.0; naux * naux],
        ov: vec![0.0; naux * n * no],
        oo: vec![0.0; naux * no * 2],
        eo: vec![0.0; naux * no * 2],
        vv: vec![0.0; naux * n * n],
        vo: vec![0.0; naux * n * 2],
    }
}

#[test]
fn a_pairs_adjoints_have_its_blocks_sizes() {
    let bases = bases();
    for p in 0..bases.pairs.len() {
        let of = blocks(&bases, p, 5);
        let bar = BlocksAdjoint::of(&of);
        for (bar, of) in [
            (&bar.ov, &of.ov),
            (&bar.oo, &of.oo),
            (&bar.eo, &of.eo),
            (&bar.vv, &of.vv),
            (&bar.vo, &of.vo),
        ] {
            assert_eq!(bar, of, "pair {p}");
        }
        assert_eq!(bar.coulomb.len(), of.naux());
        let fock = fb_dlpno_ccsd::dress::FockBlocks::scf(&of, &bases.pair[p], &[0.0; 9]);
        let bar = FockAdjoint::of(&of);
        assert_eq!(bar.oo.len(), fock.oo.len());
        assert_eq!(bar.ov.len(), fock.ov.len());
        assert_eq!(bar.vv.len(), fock.vv.len());
        assert_eq!(bar.vo.len(), fock.vo.len());
    }
}

#[test]
fn every_stored_overlap_has_one_adjoint() {
    let bases = bases();
    let bar = SpacesAdjoint::zeros(&bases);
    let n_pairs = bases.pairs.len();
    for p in 0..n_pairs {
        for &q in bases.neighbours(p).iter().filter(|&&q| q != p) {
            let of = bases.overlap(p.min(q), p.max(q));
            assert_eq!(bar.pair_pair[&(p.min(q), p.max(q))].len(), of.len());
        }
        for &i in &bases.occ[p] {
            assert_eq!(
                bar.single_pair[&(i, p)].len(),
                bases.single_overlap(i, p).len()
            );
        }
    }
    let count: usize = [&bar.pair_pair, &bar.single_pair]
        .iter()
        .flat_map(|m| m.values().map(Vec::len))
        .sum();
    assert_eq!(count, bases.stored(), "no overlap beside the forward's");
    let between: Vec<_> = bar
        .single_single
        .iter()
        .map(|(k, x)| (*k, x.len()))
        .collect();
    assert_eq!(between, [((0, 1), 12), ((1, 2), 12)], "the kept pairs");
    assert_eq!(bar.pair_fock[4].len(), 16);
    assert_eq!(bar.pair_fock[1].len(), 0);
    assert_eq!(bar.single_fock[1].len(), 9);
}

#[test]
fn add_sums_every_block() {
    fn fill<'a>(blocks: impl Iterator<Item = &'a mut Vec<f64>>, start: f64) {
        let elements = blocks.flat_map(|b| b.iter_mut());
        elements
            .enumerate()
            .for_each(|(at, x)| *x = start + at as f64);
    }
    /// `x + y` element by element, against `add`'s.
    fn check<T: Clone>(
        x: &T,
        y: &T,
        sum: impl Fn(&mut T, &T),
        blocks: impl Fn(&T) -> Vec<Vec<f64>>,
    ) {
        let mut want = blocks(x);
        for (want, y) in want.iter_mut().zip(&blocks(y)) {
            add(want, 1.0, y);
        }
        let mut got = x.clone();
        sum(&mut got, y);
        assert_eq!(blocks(&got), want);
        assert!(
            want.iter().flatten().all(|&x| x > 0.0),
            "each block is summed"
        );
    }

    let bases = bases();
    let of = |start: f64| {
        let mut x = BlocksAdjoint::zeros(3, 2, 2);
        let list = [
            &mut x.ov,
            &mut x.oo,
            &mut x.eo,
            &mut x.vv,
            &mut x.vo,
            &mut x.coulomb,
        ];
        fill(list.into_iter(), start);
        x
    };
    check(&of(1.0), &of(50.0), BlocksAdjoint::add, |x| {
        [&x.ov, &x.oo, &x.eo, &x.vv, &x.vo, &x.coulomb]
            .map(Clone::clone)
            .to_vec()
    });

    let of = |start: f64| {
        let mut x = FockAdjoint::zeros(3, 2);
        fill(
            [&mut x.oo, &mut x.ov, &mut x.vv, &mut x.vo].into_iter(),
            start,
        );
        x
    };
    check(&of(1.0), &of(50.0), FockAdjoint::add, |x| {
        [&x.oo, &x.ov, &x.vv, &x.vo].map(Clone::clone).to_vec()
    });

    let of = |start: f64| {
        let mut x = AmplitudesAdjoint::zeros(&bases);
        fill(x.t1.iter_mut().chain(&mut x.t2), start);
        x
    };
    check(&of(1.0), &of(50.0), AmplitudesAdjoint::add, |x| {
        x.t1.iter().chain(&x.t2).cloned().collect()
    });

    let of = |start: f64| {
        let mut x = SpacesAdjoint::zeros(&bases);
        let overlaps = x.pair_pair.values_mut().chain(x.single_pair.values_mut());
        let overlaps = overlaps.chain(x.single_single.values_mut());
        fill(
            overlaps.chain(&mut x.pair_fock).chain(&mut x.single_fock),
            start,
        );
        x
    };
    check(&of(1.0), &of(50.0), SpacesAdjoint::add, |x| {
        let overlaps = x.pair_pair.values().chain(x.single_pair.values());
        let overlaps = overlaps.chain(x.single_single.values());
        overlaps
            .chain(&x.pair_fock)
            .chain(&x.single_fock)
            .cloned()
            .collect()
    });
}
