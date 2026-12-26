//! `fb_mcscf::orbital_pairs::Pairs`: its refusals on the host, and on
//! GPU 0 (tier 4) pack and unpack against the packed order's formula
//! (the packed order of `cpp-final:src/response/README.md`, over ordered
//! active subspaces `docs/rasscf.md`, "The pairs"), exactly, since both
//! are copies.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::testing;
use fb_mcscf::orbital_pairs::Pairs;

/// The README's formula for the non-redundant pair `(p, q)`, `p > q`, or
/// `None` for a redundant one.
fn formula(nmo: usize, ncore: usize, ncas: usize, p: usize, q: usize) -> Option<usize> {
    let nocc = ncore + ncas;
    if q < ncore && p >= ncore {
        Some(q * (nmo - ncore) + (p - ncore))
    } else if q >= ncore && q < nocc && p >= nocc {
        Some(ncore * (nmo - ncore) + (q - ncore) * (nmo - nocc) + (p - nocc))
    } else {
        None
    }
}

/// `docs/rasscf.md`'s formula for the pair `(p, q)`, `p > q`, over the
/// spaces core, the active subspaces of `active`'s sizes and virtual: for
/// q in a space `[s, t)`, `at(s) + (q − s)(nmo − t) + (p − t)` when p is
/// past it, `None` within it.
fn subspace_formula(
    nmo: usize,
    ncore: usize,
    active: &[usize],
    p: usize,
    q: usize,
) -> Option<usize> {
    let (mut s, mut at) = (0, 0);
    for size in std::iter::once(ncore).chain(active.iter().copied()) {
        let t = s + size;
        if (s..t).contains(&q) {
            return (p >= t && p < nmo).then(|| at + (q - s) * (nmo - t) + (p - t));
        }
        (s, at) = (t, at + size * (nmo - t));
    }
    None
}

/// More core and active orbitals than there are is `InvalidConfig`, an
/// orbital matrix past the BLAS's `i32` `Unsupported`, and the edges of
/// the spaces are kept.
#[test]
fn the_spaces_are_refused_past_the_orbitals() {
    let kind = |r: fb_core::error_handling::Result<Pairs>| r.unwrap_err().kind;
    assert_eq!(kind(Pairs::new(5, 3, 3)), ErrorKind::InvalidConfig);
    assert_eq!(kind(Pairs::new(5, usize::MAX, 1)), ErrorKind::InvalidConfig);
    assert_eq!(kind(Pairs::new(46_341, 1, 1)), ErrorKind::Unsupported);
    assert_eq!(Pairs::new(46_340, 1, 1).unwrap().count(), 46_339 + 46_338);
    assert_eq!(Pairs::new(5, 2, 3).unwrap().count(), 6);
    assert_eq!(Pairs::new(5, 0, 0).unwrap().count(), 0);
}

/// At (nmo, ncore, ncas) = (9, 2, 3), every pair's packed position is the
/// formula's, `Pairs::position`'s and where `pack` puts it, the positions
/// tiling `[0, count)`; and over that shape and the shapes with an empty
/// space, `unpack` writes `κ_pq = x_pq`, `κ_qp = −x_pq` and zeros
/// elsewhere, so κ is antisymmetric, and packing κ again gives the pairs
/// back: all exact.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pack_then_unpack_is_the_identity_on_the_pairs() {
    fb_core_gpu::check_library().unwrap();
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (nmo, ncore, ncas) in [(9, 2, 3), (6, 0, 3), (6, 2, 0), (5, 2, 3), (4, 4, 0)] {
        let pairs = Pairs::new(nmo, ncore, ncas).unwrap();
        let shape = format!("(nmo, ncore, ncas) = ({nmo}, {ncore}, {ncas})");
        round_trip(&budget, &gpu, &pairs, nmo, &shape, |p, q| {
            formula(nmo, ncore, ncas, p, q)
        });
    }
}

/// At (nmo, ncore) = (12, 2) over the active subspaces [2, 3, 2], and with
/// each subspace empty in turn: every pair's packed position is
/// `docs/rasscf.md`'s formula's, `Pairs::position`'s and where `pack`
/// puts it, the positions tiling `[0, count)`; `unpack`'s κ is
/// antisymmetric with zeros off the pairs and packs back to the same
/// vector: all exact.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pack_then_unpack_is_the_identity_over_subspaces() {
    fb_core_gpu::check_library().unwrap();
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (nmo, ncore) = (12, 2);
    for active in [[2, 3, 2], [0, 3, 2], [2, 0, 2], [2, 3, 0]] {
        let pairs = Pairs::with_subspaces(nmo, ncore, &active).unwrap();
        let shape = format!("(nmo, ncore, active) = ({nmo}, {ncore}, {active:?})");
        round_trip(&budget, &gpu, &pairs, nmo, &shape, |p, q| {
            subspace_formula(nmo, ncore, &active, p, q)
        });
    }
}

/// RAS1 held at (nmo, ncore) = (12, 2) over [2, 3, 2], [1, 4, 0] and with
/// RAS1 or the core empty: the packed order is the one of all the pairs
/// with every pair of a RAS1 orbital taken out, `count` is
/// `n_core (n2 + n3 + n_virt) + n2 (n3 + n_virt) + n3 n_virt`, and `unpack`
/// then `pack` is the identity, κ zero over RAS1: all exact. With RAS1
/// empty they are all the pairs.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pack_then_unpack_is_the_identity_with_ras1_held() {
    fb_core_gpu::check_library().unwrap();
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let nmo = 12;
    for (ncore, active) in [
        (2, [2, 3, 2]),
        (2, [1, 4, 0]),
        (2, [0, 3, 2]),
        (0, [2, 3, 2]),
    ] {
        let all = Pairs::with_subspaces(nmo, ncore, &active).unwrap();
        let held = all.holding_ras1();
        let [n1, n2, n3] = active;
        let virtuals = nmo - ncore - n1 - n2 - n3;
        assert_eq!(
            held.count(),
            ncore * (n2 + n3 + virtuals) + n2 * (n3 + virtuals) + n3 * virtuals
        );
        let ras1 = ncore..ncore + n1;
        // The pairs left, in the order of all of them.
        let mut left: Vec<(usize, usize)> = (0..nmo)
            .flat_map(|q| (0..nmo).map(move |p| (p, q)))
            .filter(|(p, q)| all.position(*p, *q).is_some())
            .filter(|(p, q)| !ras1.contains(p) && !ras1.contains(q))
            .collect();
        left.sort_by_key(|&(p, q)| all.position(p, q));
        let shape = format!("(nmo, ncore, active) = ({nmo}, {ncore}, {active:?}), RAS1 held");
        round_trip(&budget, &gpu, &held, nmo, &shape, |p, q| {
            left.iter().position(|&pair| pair == (p, q))
        });
    }
}

/// One subspace is `Pairs::new`: the same pairs, count and position for
/// every (p, q); the subspace formula agrees with the CASSCF's; empty
/// subspaces add no pair; and more than three subspaces is `Unsupported`,
/// more orbitals than `nmo` `InvalidConfig`.
#[test]
fn one_subspace_is_the_casscf_order() {
    for (nmo, ncore, ncas) in [(12, 2, 7), (9, 2, 3), (6, 0, 3), (6, 2, 0), (4, 4, 0)] {
        let cas = Pairs::new(nmo, ncore, ncas).unwrap();
        for active in [&[ncas][..], &[ncas, 0], &[ncas, 0, 0]] {
            let one = Pairs::with_subspaces(nmo, ncore, active).unwrap();
            assert_eq!(one, cas, "{active:?} at ({nmo}, {ncore}, {ncas})");
            assert_eq!(one.count(), cas.count());
        }
        for q in 0..=nmo {
            for p in 0..=nmo {
                let at = cas.position(p, q);
                assert_eq!(
                    at,
                    formula(nmo, ncore, ncas, p, q).filter(|_| p > q && p < nmo)
                );
                assert_eq!(
                    at,
                    subspace_formula(nmo, ncore, &[ncas], p, q).filter(|_| p > q)
                );
            }
        }
    }
    let kind = |r: fb_core::error_handling::Result<Pairs>| r.unwrap_err().kind;
    assert_eq!(
        kind(Pairs::with_subspaces(12, 2, &[1, 1, 1, 1])),
        ErrorKind::Unsupported
    );
    assert_eq!(
        kind(Pairs::with_subspaces(12, 2, &[2, 3, 6])),
        ErrorKind::InvalidConfig
    );
    assert_eq!(
        kind(Pairs::with_subspaces(12, 2, &[usize::MAX, 1])),
        ErrorKind::InvalidConfig
    );
    // 2 · 10 + 2 · 8 + 3 · 5 + 2 · 3.
    assert_eq!(
        Pairs::with_subspaces(12, 2, &[2, 3, 2]).unwrap().count(),
        57
    );
}

/// `pairs`' pack of a full matrix of distinct elements, its positions
/// against `expected(p, q)` and tiling the count, then its unpack, antisymmetric
/// with zeros off the pairs, packed back to the same vector: all exact.
fn round_trip(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    pairs: &Pairs,
    nmo: usize,
    shape: &str,
    expected: impl Fn(usize, usize) -> Option<usize>,
) {
    // Every element distinct and exact, the upper triangle included.
    let full: Vec<f64> = (0..nmo * nmo).map(|at| 1.0 + at as f64).collect();
    let full_d = testing::upload(budget, 0, gpu.stream(), &full).unwrap();
    let count = pairs.count();
    let mut packed =
        testing::upload(budget, 0, gpu.stream(), &vec![f64::NAN; count.max(1)]).unwrap();
    pairs.pack(gpu, &full_d, &mut packed).unwrap();
    let x = testing::download(budget, 0, gpu.stream(), &packed).unwrap();

    let mut seen = vec![false; count];
    for q in 0..nmo {
        for p in q + 1..nmo {
            let at = expected(p, q);
            assert_eq!(pairs.position(p, q), at, "({p}, {q}) at {shape}");
            assert_eq!(pairs.position(q, p), None, "({q}, {p}) at {shape}");
            if let Some(at) = at {
                assert_eq!(x[at], full[p + nmo * q], "({p}, {q}) at {shape}");
                assert!(!seen[at], "({p}, {q}) at {shape}");
                seen[at] = true;
            }
        }
    }
    assert!(
        seen.iter().all(|&s| s),
        "the positions tile the pairs at {shape}"
    );

    let mut kappa = testing::upload(budget, 0, gpu.stream(), &vec![f64::NAN; nmo * nmo]).unwrap();
    pairs.unpack(gpu, &packed, &mut kappa).unwrap();
    let mut again =
        testing::upload(budget, 0, gpu.stream(), &vec![f64::NAN; count.max(1)]).unwrap();
    pairs.pack(gpu, &kappa, &mut again).unwrap();
    let k = testing::download(budget, 0, gpu.stream(), &kappa).unwrap();
    for q in 0..nmo {
        for p in 0..nmo {
            let want = match (expected(p, q), expected(q, p)) {
                (Some(at), _) => x[at],
                (None, Some(at)) => -x[at],
                (None, None) => 0.0,
            };
            assert_eq!(
                k[p + nmo * q].to_bits(),
                want.to_bits(),
                "κ({p}, {q}) at {shape}"
            );
            assert_eq!(k[p + nmo * q], -k[q + nmo * p], "κ({p}, {q}) at {shape}");
        }
    }
    let back = testing::download(budget, 0, gpu.stream(), &again).unwrap();
    assert_eq!(back[..count], x[..count], "{shape}");
}
