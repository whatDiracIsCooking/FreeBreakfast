//! `fb_mcscf::nevpt2::intermediates`' off-root derivatives on GPU 0 (tier
//! 4): `make_transition_tangent` and `make_transition_adjoint` over each
//! class's chain, the intermediates its uniform solve builds of a pair,
//! the Dyall block K^(I,J) last but Si's (`pc`'s "The uniform solve"), at
//! ⟨I|J⟩ = 0, at seeded random inputs over four active orbitals (`h1e`,
//! `h2e`, dm1, dm2, dm3, f3ca and f3ac, none symmetric, as a transition's
//! need not be):
//!
//! - **(a) The tangent**, every class with an active index, against the
//!   central difference of `make_transition` over the chain along a
//!   seeded random direction of every input at once. Each row is
//!   multilinear in what it reads and a chain reads an RDM and at most
//!   one of `h1e` and `h2e`, so every intermediate is of degree two at
//!   most along a line: the difference has no truncation, and what is
//!   left is rounding, a few hundred products of order one at the
//!   shifted points over a step of 1/4, a few 1e-15 of the largest
//!   element. The bar is 1e-12 of the chain's largest |K| element, past
//!   that by two decades and far under any wrong term's share.
//! - **(b) The adjoint**, every class, by the dot-product test: seeded
//!   random bars on every intermediate of the chain, ⟨W̄, K̇⟩ over the
//!   chain against ⟨bars, v⟩ over the inputs. Both are the same sum of
//!   a few thousand products taken in two orders. Bar: 1e-12 relative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Part, Stream, part, part_mut, split_at_mut};
use fb_mcscf::nevpt2::intermediates::{
    Intermediate as I, make_transition, make_transition_adjoint, make_transition_tangent,
    transition_derivative_scratch,
};
use fb_mcscf::nevpt2::sc::EnergyInputs;
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

use crate::common::fd::direction;
use crate::common::qd_point::ledger;
use fb_core_gpu::testing::{download, upload};

/// The bar of (a), of the chain's largest element, and of (b), relative.
const BAR: f64 = 1e-12;
/// The active orbitals.
const N: usize = 4;
/// The central difference's step.
const STEP: f64 = 0.25;
/// The seeds of the point, the direction and the bars.
const SEEDS: [u64; 3] = [4869, 9437, 1873];

/// Each class with an active index and its chain, each intermediate after
/// those it reads: `pc`'s matrices of a pair, K among them.
const CHAINS: [(&str, &[I]); 7] = [
    ("Sr", &[I::A16]),
    ("Si", &[I::A22, I::Dm3H, I::Dm2H]),
    ("Sijr", &[I::Hdm1, I::A3]),
    ("Srsi", &[I::K27]),
    ("Srs", &[I::Rm2, I::Rm3, I::A7]),
    ("Sij", &[I::Dm2b, I::Hdm2, I::Hdm3, I::A9]),
    ("Sir", &[I::A12, I::A13]),
];

/// The inputs a chain reads, by their rank, in [`EnergyInputs`]' order:
/// `h1e`, `h2e`, dm1, dm2, dm3, f3ca and f3ac.
const RANKS: [u32; 7] = [2, 4, 2, 4, 6, 6, 6];

/// `len` seeded values of order one, `seed`'s stream.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let scale = (len as f64).sqrt();
    direction(seed, len)
        .into_iter()
        .map(|x| x * scale)
        .collect()
}

/// The point `x + t v` over [`RANKS`]' fields, `x` and `v` laid one field
/// after another.
fn at(x: &[f64], v: &[f64], t: f64) -> Vec<f64> {
    x.iter().zip(v).map(|(a, b)| a + t * b).collect()
}

/// Each field's offset in [`RANKS`]' layout.
fn offsets() -> Vec<usize> {
    RANKS
        .iter()
        .scan(0, |o, &r| {
            *o += N.pow(r);
            Some(*o - N.pow(r))
        })
        .collect()
}

/// The pair's inputs over `fields`, laid as [`RANKS`], δ `delta`.
fn inputs<'a>(fields: &'a DeviceBuf<f64>, delta: Part<'a, f64>) -> EnergyInputs<'a> {
    let offs = offsets();
    let f = |k: usize| part(fields, offs[k], N.pow(RANKS[k]));
    let none = part(fields, 0, 0);
    EnergyInputs {
        h1e: f(0),
        h2e: f(1),
        h1e_v_sr: none,
        h1e_v_si: none,
        h1e_v_sir: none,
        dm1: f(2),
        dm2: f(3),
        dm3: f(4),
        f3ca: f(5),
        f3ac: f(6),
        delta,
        e_core: &[],
        e_virt: &[],
    }
}

/// The chain's intermediates of the pair at `fields`, laid one after
/// another, by `make_transition` off a root.
#[allow(clippy::too_many_arguments, reason = "the harness and the chain")]
fn forward(
    gpu: &GpuResources,
    budget: &Budget<'_>,
    stream: &Stream,
    fields: &[f64],
    delta: Part<'_, f64>,
    chain: &[I],
    scratch: &mut DeviceBuf<f64>,
) -> Vec<f64> {
    let fields = upload(budget, 0, stream, fields).unwrap();
    let energy = inputs(&fields, delta);
    let total: usize = chain.iter().map(|b| b.len(N)).sum();
    let mut made = budget.device::<f64>(0, total);
    let mut at = 0;
    for (k, &which) in chain.iter().enumerate() {
        let (done, mut tail) = split_at_mut(&mut made, at);
        let earlier: Vec<(I, Part<'_, f64>)> = chain[..k]
            .iter()
            .scan(0, |o, &b| {
                *o += b.len(N);
                Some((b, part(&done, *o - b.len(N), b.len(N))))
            })
            .collect();
        let mut out = part_mut(&mut tail, 0, which.len(N));
        make_transition(gpu, which, N, (&energy, 0.0), &earlier, &mut out, scratch)
            .unwrap_or_else(|e| panic!("{which:?}: {e}"));
        at += which.len(N);
    }
    download(budget, 0, stream, &part(&made, 0, total)).unwrap()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_class_tangent_is_the_difference_and_its_adjoint_the_transpose() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let all: Vec<I> = CHAINS.iter().flat_map(|c| c.1.iter().copied()).collect();
    let need = transition_derivative_scratch(&all, N).unwrap();
    let mut scratch = budget.device::<f64>(0, need);
    let delta: Vec<f64> = (0..N * N)
        .map(|k| f64::from(u8::from(k / N == k % N)))
        .collect();
    let delta = upload(&budget, 0, stream, &delta).unwrap();
    let delta = part(&delta, 0, N * N);
    let len: usize = RANKS.iter().map(|&r| N.pow(r)).sum();
    let x = seeded(SEEDS[0], len);
    let v = seeded(SEEDS[1], len);
    let (x_dev, v_dev) = (
        upload(&budget, 0, stream, &x).unwrap(),
        upload(&budget, 0, stream, &v).unwrap(),
    );
    let (base, along) = (inputs(&x_dev, delta), inputs(&v_dev, delta));
    for (class, chain) in CHAINS {
        let total: usize = chain.iter().map(|b| b.len(N)).sum();
        let made_host = forward(&gpu, &budget, stream, &x, delta, chain, &mut scratch);
        let made = upload(&budget, 0, stream, &made_host).unwrap();
        let made = part(&made, 0, total);

        // (a) The tangent against the central difference.
        let mut tangent = budget.device::<f64>(0, total);
        make_transition_tangent(
            &gpu,
            N,
            &base,
            &along,
            chain,
            made,
            &mut part_mut(&mut tangent, 0, total),
            &mut scratch,
        )
        .unwrap_or_else(|e| panic!("{class} tangent: {e}"));
        let tangent = download(&budget, 0, stream, &part(&tangent, 0, total)).unwrap();
        let plus = forward(
            &gpu,
            &budget,
            stream,
            &at(&x, &v, STEP),
            delta,
            chain,
            &mut scratch,
        );
        let minus = forward(
            &gpu,
            &budget,
            stream,
            &at(&x, &v, -STEP),
            delta,
            chain,
            &mut scratch,
        );
        let largest = made_host.iter().fold(0.0f64, |m, a| m.max(a.abs()));
        let miss = (tangent.iter().zip(plus.iter().zip(&minus)))
            .map(|(t, (p, m))| (t - (p - m) / (2.0 * STEP)).abs())
            .fold(0.0, f64::max);
        let moved = tangent.iter().fold(0.0f64, |m, a| m.max(a.abs()));
        eprintln!("{class} (a): off {miss:.1e} of a largest |K| {largest:.2}, |K̇| {moved:.2}");
        assert!(moved > 1.0, "{class}: the tangent is not zero against zero");
        assert!(miss < BAR * largest, "{class} (a): off by {miss:.3e}");

        // (b) The adjoint by the dot-product test.
        let w = seeded(SEEDS[2], total);
        let mut made_bar = upload(&budget, 0, stream, &w).unwrap();
        let mut bars = upload(&budget, 0, stream, &vec![0.0; len]).unwrap();
        let offs = offsets();
        {
            let (mut h1e, mut rest) = split_at_mut(&mut bars, offs[1]);
            let (mut h2e, mut rest) = split_at_mut(&mut rest, offs[2] - offs[1]);
            let (mut dm1, mut rest) = split_at_mut(&mut rest, offs[3] - offs[2]);
            let (mut dm2, mut rest) = split_at_mut(&mut rest, offs[4] - offs[3]);
            let (mut dm3, mut rest) = split_at_mut(&mut rest, offs[5] - offs[4]);
            let (mut f3ca, mut f3ac) = split_at_mut(&mut rest, offs[6] - offs[5]);
            let mut empty = budget.device::<f64>(0, 1);
            let (mut e1, mut rest) = split_at_mut(&mut empty, 0);
            let (mut e2, mut e3) = split_at_mut(&mut rest, 0);
            let mut of_pair = EnergyBars {
                h1e: part_mut(&mut h1e, 0, N.pow(2)),
                h2e: part_mut(&mut h2e, 0, N.pow(4)),
                h1e_v_sr: part_mut(&mut e1, 0, 0),
                h1e_v_si: part_mut(&mut e2, 0, 0),
                h1e_v_sir: part_mut(&mut e3, 0, 0),
                dm1: part_mut(&mut dm1, 0, N.pow(2)),
                dm2: part_mut(&mut dm2, 0, N.pow(4)),
                dm3: part_mut(&mut dm3, 0, N.pow(6)),
                f3ca: part_mut(&mut f3ca, 0, N.pow(6)),
                f3ac: part_mut(&mut f3ac, 0, N.pow(6)),
                e_core: &mut [],
                e_virt: &mut [],
            };
            make_transition_adjoint(
                &gpu,
                N,
                &base,
                chain,
                made,
                &mut part_mut(&mut made_bar, 0, total),
                &mut of_pair,
                &mut scratch,
            )
            .unwrap_or_else(|e| panic!("{class} adjoint: {e}"));
        }
        let bars = download(&budget, 0, stream, &part(&bars, 0, len)).unwrap();
        let (lhs, rhs) = (dot(&w, &tangent), dot(&bars, &v));
        let off = (lhs - rhs).abs() / lhs.abs().max(rhs.abs());
        eprintln!("{class} (b): ⟨W̄, K̇⟩ {lhs:.6e}, ⟨bars, v⟩ {rhs:.6e}, off {off:.1e}");
        assert!(off < BAR, "{class} (b): off by {off:.3e} relative");
    }
}
