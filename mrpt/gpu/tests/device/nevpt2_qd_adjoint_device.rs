//! `fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint` and
//! `fb_mrpt::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint` on GPU
//! 0 (tier 4), from `qd_nevpt2/`'s golden inputs
//! (`mrpt/gpu/tests/data/README.md`, "`qd_nevpt2/`"): the shared B
//! blocks, active integrals and orbital energies, and every ordered pair's
//! transition dm1, dm2, dm3, f3ca and f3ac, on `h6_631g_sa2` and
//! `h8_ring_sto3g_sa3_polished`.
//!
//! - **The bars against the five-point difference of L = Σ_MN W̄_MN C_MN**,
//!   C the couplings `sc_effective_hamiltonian` gives and W̄ a fixed random
//!   non-symmetric n × n, along two random directions, each moving every
//!   shared field (h1e, h2e, the three `h1e_v`, the orbital energies),
//!   every state's own RDMs (dm1, dm2, dm3, f3ca, f3ac), every ordered
//!   pair's transition dm1, dm2 and dm3 (a transition's f3ca and f3ac are
//!   not read) and every element of B in the MO basis: ⟨bars, direction⟩,
//!   the pairs' bars those handed to the callback, plus ⟨Λ, direction of
//!   B⟩ against the committed difference
//!   (`tests/data/nevpt2_qd_adjoint_device_fd.json`, the generator below),
//!   within 1e-7 of the largest of its terms, the field-by-field products.
//!   L at the undisplaced point is the guard, within 1e-12 of the stored
//!   one, and the returned elements are `sc_effective_hamiltonian`'s within
//!   1e-13, the same walks.
//! - **The points are moved off their symmetric ones.** At a golden point
//!   a perturber whose slab row a state's own RDMs annihilate has a norm
//!   N^J of rounding size, which the guard keeps. Its amplitude
//!   c^J = −N / (Δ N + H) is then a ratio of two rounding-size numbers, and
//!   where the transition norm T̄ beside it does not vanish, the coupling
//!   T̄ c^J is not differentiable: on `h8_ring_sto3g_sa3_polished`, mixed
//!   as below, the difference along each field alone disagreed with h2e's
//!   bar and with every state's own dm2, dm3, f3ca and f3ac bar at the 1e-2
//!   level, the Dyall side of the own walks, while every transition RDM's,
//!   h1e's and B's agreed. So each case's correlated core and virtual
//!   orbitals are mixed by a fixed random rotation (B's indices, the
//!   `h1e_v`'s rows and columns; the orbital energies kept), as
//!   `nevpt2_sc_adjoint_device.rs`'s CAS(4,4) are, and B (symmetric in its
//!   orbital pair) and the three `h1e_v` are displaced by a fixed random
//!   amount within 1e-2 of each one's largest element: a rotation cannot
//!   mix the ring's one core orbital, and the displacement moves every slab
//!   row off the RDMs' null space. An adjoint check does not need a
//!   canonical or a physical point.
//! - **The step and the bar.** The step is the SC adjoint's, 3.90625e-6;
//!   the bar, 1e-7 of the largest term, is the difference's truncation `h⁴
//!   L⁽⁵⁾ / 30` and its rounding `~ ε |L| / h`, measured at most 1.1e-11
//!   against terms of 1.5e-2 and more.
//! - **At one root and W̄ = 1** the call is `class_energies_adjoint`: on
//!   each of `h6_631g_sa2`'s roots alone, every bar within 1e-12 of the
//!   largest of `class_energies_adjoint`'s, and the energies its (its
//!   amplitudes aside, which the QD walk does not hand back).
//! - **At two seeds** `sc_effective_hamiltonian_adjoint_seeds` is two
//!   one-seed calls: on both cases, at the whole batch and at a batch of
//!   one row (Srsi's whole multipliers over several batches), at W̄ above
//!   and a second fixed random W̄ of trace zero (its Sijrs bars skipped),
//!   each seed's bars, the pairs' handed bars and Λ within 1e-12 of the
//!   largest of its one-seed call's, and the elements within 1e-13. The
//!   two walks run the same operations on each seed but the Sijrs orbital
//!   energies' sums, formed once at weight one and scaled per seed on the
//!   host: one rounding of the bars' size.
//!
//! PC-QD, at the same points, W̄ and step:
//!
//! - **The bars against the five-point difference of L along the shared
//!   fields and along each root's CI vector.** PC drops its metrics'
//!   exact null modes, and a raw direction in the RDMs lifts them at first
//!   order, where L has no derivative; and the restricted inverse is
//!   differentiated at its kept span, which holds only where the dropped
//!   modes annihilate the state, the rank-projector terms the C++'s
//!   gradient README names, which a raw RDM direction cannot test. So every
//!   RDM is the CI's (`fb_ci::rdm::trans_rdm3`'s dm1, dm2 and dm3 of every
//!   ordered pair of the signed `ci.npy` roots, `rdm3`'s f3ca and f3ac on
//!   the diagonal over the point's h2e, held; all within 1e-10 of the
//!   goldens), and the curves are: the shared fields and B along
//!   [`direction`]'s, the RDMs held; and each root r alone along
//!   `(c_r + t d_r) / ‖c_r + t d_r‖`, `d_r` a random unit direction
//!   symmetric under the swap of the two strings and orthogonal to every
//!   root, so the moved vector is a normalized singlet-like state
//!   orthogonal to the others, which hdm1's and hdm2's δ terms and a
//!   transition entry's dropped overlap terms read. Along a root ⟨bars, d⟩
//!   is the bars against the RDMs' tangent, exactly half the RDMs of
//!   `c_r + d_r` less those of `c_r − d_r` (bilinear and quadratic forms),
//!   each pair's transition bars those handed to the callback, which hands
//!   every ordered pair once, in row-major order. Against the committed
//!   difference, 1e-7 of the largest term: measured at most 1.3e-10 against
//!   terms of 2.2e-4 and more (6.8e-9 relative). L and every state's
//!   dropped counts are the guard, and the counts are constant over every
//!   stencil (the generator asserts it); the elements are
//!   `pc_effective_hamiltonian`'s within 1e-13, the counts equal.
//! - **At the round-off cut and at a floor of 2e-3**, which drops real
//!   modes on every state (`h6_631g_sa2`'s Srsi 1, Sij 3 and Sir 10, from
//!   0, 0 and 9; the ring's Srs and Sir on every root, root 1's Sr and
//!   Sijr too), where the kept
//!   span's rotation is the derivative's and each bra's rows are part of
//!   it: with the bras' share of Ū left out (an experiment, not committed)
//!   `h6_631g_sa2` along c_0 missed by 5.7e-5, against 3.1e-12 with it.
//! - **At one root and W̄ = 1** the call is PC's `class_energies_adjoint`:
//!   on every root of both cases alone, every bar within 1e-12 of the
//!   largest of its, measured 6.9e-18, and the energies its.
//! - **At two seeds** `pc_effective_hamiltonian_adjoint_seeds` is two
//!   one-seed calls: on both cases' CI points, at the round-off
//!   cut and at the floor (the kept span's basis, formed once, read by
//!   both seeds), at the whole batch and at a batch of one row, at W̄
//!   above and a second fixed random W̄ of trace zero (its Sijrs bars
//!   skipped), each seed's bars, the pairs' handed bars and Λ within 1e-10
//!   of the largest of its one-seed call's, and the elements within 1e-13.
//!   Each seed's walk runs the one-seed call's operations on the same
//!   inputs but Sijrs's orbital-energy sums, formed once at weight one and
//!   scaled per seed (SC's, one rounding); 1e-10 is the split's bar,
//!   far past that.

#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;

use common::fd;
use common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, case_dir, direction, forward, functional,
    ledger, load, must, terms,
};
use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout as Scratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::class_solve;
use fb_mrpt::inputs::{EnergyBars, EnergyInputs};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::pc;
use fb_mrpt::nevpt2::pc_adjoint::{
    self, pc_effective_hamiltonian_adjoint, pc_effective_hamiltonian_adjoint_scratch,
    pc_effective_hamiltonian_adjoint_seeds, pc_effective_hamiltonian_adjoint_seeds_scratch,
};
use fb_mrpt::nevpt2::qd::pc_effective_hamiltonian;
use fb_mrpt::nevpt2::sc::ClassEnergies;
use fb_mrpt::nevpt2::sc_adjoint::{
    class_energies_adjoint, class_energies_adjoint_scratch, sc_effective_hamiltonian_adjoint,
    sc_effective_hamiltonian_adjoint_scratch, sc_effective_hamiltonian_adjoint_seeds,
    sc_effective_hamiltonian_adjoint_seeds_host, sc_effective_hamiltonian_adjoint_seeds_scratch,
};

use crate::common;

const TEST: &str = "nevpt2_qd_adjoint_device";
/// The step, the data's seed (W̄'s) and the directions' the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.90625e-6,
    seed: 33_240,
    directions: [33_241, 33_242],
};
/// ⟨bars, direction⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// L at the undisplaced point against the stored one.
const GUARD: f64 = 1e-12;
/// The returned elements against the forward's.
const FORWARD: f64 = 1e-13;
/// At one root and W̄ = 1 against `class_energies_adjoint`, relative to its
/// largest bar.
const ONE_ROOT: f64 = 1e-12;
/// At two seeds against two one-seed calls, relative to the one-seed
/// call's largest bar.
const SEEDS: f64 = 1e-12;
/// PC's at two seeds against two one-seed calls, relative to the one-seed
/// call's largest bar.
const PC_SEEDS: f64 = 1e-10;

/// The cases the bars are checked on.
const CASES: [&str; 2] = ["h6_631g_sa2", "h8_ring_sto3g_sa3_polished"];
/// PC's conditioning floors and their references' keys: the round-off
/// cut alone, and one that drops real modes on every state, where the
/// kept span's rotation, the bras' rows among it, is the derivative's.
const FLOORS: [(&str, f64); 2] = [("pc", 0.0), ("pc_floored", 2e-3)];

/// The fixed random non-symmetric W̄ over `n` states.
fn w_bar(n: usize) -> Vec<f64> {
    fd::direction(TAKEN.seed, n * n)
}

/// `sc_effective_hamiltonian_adjoint` at `p` and `w`, or, at one state
/// and `one_root`, `class_energies_adjoint`: the elements and the bars.
#[expect(
    clippy::too_many_lines,
    reason = "one call from its bars' buffers to their downloads, for one state or several"
)]
fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    w: &[f64],
    one_root: bool,
) -> (Vec<ClassEnergies>, Bars) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let n = p.n;
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut cores = vec![vec![0.0; c.core]; n];
    let mut virts = vec![vec![0.0; c.virt]; n];
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
    let (dev, pinned) = if one_root {
        class_energies_adjoint_scratch(c, Batch::Width(0))
    } else {
        sc_effective_hamiltonian_adjoint_scratch(c, Batch::Width(0))
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut handed: BTreeMap<(usize, usize), Vec<Vec<f64>>> = BTreeMap::new();
    let elements = {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|((bufs, lens), (e_core, e_virt))| {
                let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
                    unreachable!()
                };
                EnergyBars {
                    h1e: part_mut(h1e, 0, lens[0]),
                    h2e: part_mut(h2e, 0, lens[1]),
                    h1e_v_sr: part_mut(sr, 0, lens[2]),
                    h1e_v_si: part_mut(si, 0, lens[3]),
                    h1e_v_sir: part_mut(sir, 0, lens[4]),
                    dm1: part_mut(dm1, 0, lens[5]),
                    dm2: part_mut(dm2, 0, lens[6]),
                    dm3: part_mut(dm3, 0, lens[7]),
                    f3ca: part_mut(f3ca, 0, lens[8]),
                    f3ac: part_mut(f3ac, 0, lens[9]),
                    e_core,
                    e_virt,
                }
            })
            .collect();
        let len = p.b.len();
        let lambda = (&mut part_mut(&mut lambda, 0, len), 0);
        let pairs = card.pairs(p);
        if one_root {
            vec![
                class_energies_adjoint(
                    gpu,
                    c,
                    &card.blocks,
                    &pairs[0],
                    Batch::Width(0),
                    &mut bars[0],
                    lambda,
                    &mut host,
                    &mut work,
                )
                .unwrap(),
            ]
        } else {
            sc_effective_hamiltonian_adjoint(
                gpu,
                c,
                &card.blocks,
                &pairs,
                w,
                Batch::Width(0),
                &mut bars,
                lambda,
                |bra, ket, rdms| {
                    let got = rdms
                        .iter()
                        .map(|r| download(budget, 0, stream, r).unwrap())
                        .collect();
                    assert!(
                        handed.insert((bra, ket), got).is_none(),
                        "({bra}, {ket}) twice"
                    );
                    Ok(())
                },
                &mut host,
                &mut work,
            )
            .unwrap()
        }
    };
    let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
    let (shared, _) = &sets[0];
    for f in 0..5 {
        fields[f] = download(budget, 0, stream, &part(&shared[f], 0, p.fields[f].len())).unwrap();
    }
    fields[5] = cores[0].clone();
    fields[6] = virts[0].clone();
    for (j, (bufs, lens)) in sets.iter().enumerate() {
        for k in 0..RDMS.len() {
            fields[p.rdm(j, j, k)] =
                download(budget, 0, stream, &part(&bufs[5 + k], 0, lens[5 + k])).unwrap();
        }
    }
    assert_eq!(handed.len(), n * (n - 1), "every ordered pair handed once");
    for ((bra, ket), got) in handed {
        for (k, bar) in got.into_iter().enumerate() {
            fields[p.rdm(bra, ket, k)] = bar;
        }
    }
    let lambda = download(budget, 0, stream, &part(&lambda, 0, p.b.len())).unwrap();
    (elements, Bars { fields, lambda })
}

/// `sc_effective_hamiltonian_adjoint_seeds` at `p` over the seeds `ws` at
/// `batch`, or at one seed the one-seed call: the elements and each seed's
/// bars.
#[expect(
    clippy::too_many_lines,
    reason = "one call from its bars' buffers to their downloads, for one seed or several"
)]
fn seeded(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    ws: &[Vec<f64>],
    batch: Batch,
) -> (Vec<ClassEnergies>, Vec<Bars>) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let (n, k) = (p.n, ws.len());
    let mut sets: Vec<Vec<_>> = (0..k)
        .map(|_| (0..n).map(|_| bar_buffers(budget, stream, p)).collect())
        .collect();
    let mut cores = vec![vec![vec![0.0; c.core]; n]; k];
    let mut virts = vec![vec![vec![0.0; c.virt]; n]; k];
    let mut lambdas: Vec<DeviceBuf<f64>> = (0..k)
        .map(|_| upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap())
        .collect();
    let (dev, pinned) = sc_effective_hamiltonian_adjoint_seeds_scratch(c, batch, k).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut handed: BTreeMap<(usize, usize, usize), Vec<Vec<f64>>> = BTreeMap::new();
    let elements = {
        let mut bars: Vec<Vec<EnergyBars<'_>>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|(set, (cores, virts))| {
                set.iter_mut()
                    .zip(cores.iter_mut().zip(virts.iter_mut()))
                    .map(|((bufs, lens), (e_core, e_virt))| {
                        let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..]
                        else {
                            unreachable!()
                        };
                        EnergyBars {
                            h1e: part_mut(h1e, 0, lens[0]),
                            h2e: part_mut(h2e, 0, lens[1]),
                            h1e_v_sr: part_mut(sr, 0, lens[2]),
                            h1e_v_si: part_mut(si, 0, lens[3]),
                            h1e_v_sir: part_mut(sir, 0, lens[4]),
                            dm1: part_mut(dm1, 0, lens[5]),
                            dm2: part_mut(dm2, 0, lens[6]),
                            dm3: part_mut(dm3, 0, lens[7]),
                            f3ca: part_mut(f3ca, 0, lens[8]),
                            f3ac: part_mut(f3ac, 0, lens[9]),
                            e_core,
                            e_virt,
                        }
                    })
                    .collect()
            })
            .collect();
        let len = p.b.len();
        let pairs = card.pairs(p);
        let mut hand = |s: usize, bra: usize, ket: usize, rdms: [Part<'_, f64>; 3]| {
            let got = rdms
                .iter()
                .map(|r| download(budget, 0, stream, r).unwrap())
                .collect();
            assert!(
                handed.insert((s, bra, ket), got).is_none(),
                "seed {s} ({bra}, {ket}) twice"
            );
            Ok(())
        };
        if k == 1 {
            let lambda = (&mut part_mut(&mut lambdas[0], 0, len), 0);
            sc_effective_hamiltonian_adjoint(
                gpu,
                c,
                &card.blocks,
                &pairs,
                &ws[0],
                batch,
                &mut bars[0],
                lambda,
                |bra, ket, rdms| hand(0, bra, ket, rdms),
                &mut host,
                &mut work,
            )
            .unwrap()
        } else {
            let mut parts: Vec<_> = lambdas.iter_mut().map(|l| part_mut(l, 0, len)).collect();
            let mut targets: Vec<_> = parts.iter_mut().map(|l| (l, 0)).collect();
            let w_bars: Vec<&[f64]> = ws.iter().map(Vec::as_slice).collect();
            let mut sets: Vec<&mut [EnergyBars<'_>]> =
                bars.iter_mut().map(Vec::as_mut_slice).collect();
            sc_effective_hamiltonian_adjoint_seeds(
                gpu,
                c,
                &card.blocks,
                &pairs,
                &w_bars,
                batch,
                &mut sets,
                &mut targets,
                &mut hand,
                &mut vec![0.0; sc_effective_hamiltonian_adjoint_seeds_host(c, n, ws.len())],
                &mut host,
                &mut work,
            )
            .unwrap()
        }
    };
    assert_eq!(
        handed.len(),
        k * n * (n - 1),
        "every seed's ordered pairs handed once"
    );
    let bars = (0..k)
        .map(|s| {
            let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
            let (shared, _) = &sets[s][0];
            for f in 0..5 {
                fields[f] =
                    download(budget, 0, stream, &part(&shared[f], 0, p.fields[f].len())).unwrap();
            }
            fields[5] = cores[s][0].clone();
            fields[6] = virts[s][0].clone();
            for (j, (bufs, lens)) in sets[s].iter().enumerate() {
                for r in 0..RDMS.len() {
                    fields[p.rdm(j, j, r)] =
                        download(budget, 0, stream, &part(&bufs[5 + r], 0, lens[5 + r])).unwrap();
                }
            }
            for ((_, bra, ket), got) in handed.range((s, 0, 0)..(s + 1, 0, 0)) {
                for (r, bar) in got.iter().enumerate() {
                    fields[p.rdm(*bra, *ket, r)] = bar.clone();
                }
            }
            let lambda = download(budget, 0, stream, &part(&lambdas[s], 0, p.b.len())).unwrap();
            Bars { fields, lambda }
        })
        .collect();
    (elements, bars)
}

/// SC-QD's couplings backwards over two seeds in one walk against two
/// one-seed calls.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_two_seeds_it_is_two_one_seed_calls() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let (c, at) = load(name);
        let n = at.n;
        // W̄ and a second fixed random W̄ of trace zero.
        let mut traceless = fd::direction(TAKEN.seed + 1, n * n);
        let trace: f64 = (0..n).map(|j| traceless[j * n + j]).sum();
        for j in 0..n {
            traceless[j * n + j] -= trace / n as f64;
        }
        let ws = [w_bar(n), traceless];
        for batch in [Batch::Width(0), Batch::Width(1)] {
            let (got, bars) = seeded(&budget, &gpu, &c, &at, &ws, batch);
            for (s, w) in ws.iter().enumerate() {
                let (want, wanted) = seeded(&budget, &gpu, &c, &at, std::slice::from_ref(w), batch);
                for (k, (g, f)) in got.iter().zip(&want).enumerate() {
                    for (class, (x, y)) in g.classes.iter().zip(&f.classes).enumerate() {
                        let (dn, de) = (x.norm - y.norm, x.energy - y.energy);
                        assert!(
                            dn.abs() <= FORWARD && de.abs() <= FORWARD,
                            "{name} {batch:?} element {k} class {class}: {dn:e}, {de:e} off \
                             the one-seed call's"
                        );
                    }
                }
                let all = |b: &Bars| b.fields.concat().into_iter().chain(b.lambda.clone());
                let largest = all(&wanted[0]).fold(0.0_f64, |m, x| m.max(x.abs()));
                let worst = all(&bars[s])
                    .zip(all(&wanted[0]))
                    .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
                eprintln!(
                    "{name} {batch:?} seed {s}: bars {worst:.1e} off the one-seed call's, of \
                     {largest:.1e}"
                );
                assert!(largest > 0.0, "{name} seed {s} has no bar");
                assert!(
                    worst <= SEEDS * largest,
                    "{name} {batch:?} seed {s}: the bars are {worst:e} off the one-seed call's, \
                     past {SEEDS:e} of {largest:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_couplings_bars_match_the_difference_of_the_functional() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let (c, at) = load(name);
        let w = w_bar(at.n);
        let reference = fd::read(TEST, &TAKEN, name);
        let (got, bars) = adjoint(&budget, &gpu, &c, &at, &w, false);
        let ahead = forward(&budget, &gpu, &c, &at);
        for (k, (g, f)) in got.iter().zip(&ahead).enumerate() {
            for (class, (x, y)) in g.classes.iter().zip(&f.classes).enumerate() {
                let (dn, de) = (x.norm - y.norm, x.energy - y.energy);
                assert!(
                    dn.abs() <= FORWARD && de.abs() <= FORWARD,
                    "{name} element {k} class {class}: {dn:e}, {de:e} off the forward's"
                );
            }
        }
        fd::guard(TEST, &reference, &[functional(&got, &w)], GUARD);
        for (u, &seed) in TAKEN.directions.iter().enumerate() {
            let t = terms(&bars, &direction(seed, &at));
            let sum: f64 = t.iter().sum();
            let largest = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let diff = reference.difference[u][0];
            let off = (sum - diff).abs();
            eprintln!(
                "{name} direction {u}: ⟨bars, d⟩ {sum:.12e}, difference {diff:.12e}, off \
                 {off:.1e} of the largest term {largest:.1e}"
            );
            assert!(
                off <= DIFFERENCE * largest,
                "{name} along direction {u} is {off:e} off the difference, past {DIFFERENCE:e} \
                 of {largest:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_and_unit_weight_it_is_class_energies_adjoint() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASES[0]);
    for root in 0..at.n {
        // The root's own entry alone, as a one-state point.
        let mut fields = at.fields[..SHARED.len()].to_vec();
        fields.extend((0..RDMS.len()).map(|k| at.fields[at.rdm(root, root, k)].clone()));
        let one = Point {
            n: 1,
            fields,
            b: at.b.clone(),
        };
        let (got, bars) = adjoint(&budget, &gpu, &c, &one, &[1.0], false);
        let (mut want, wanted) = adjoint(&budget, &gpu, &c, &one, &[1.0], true);
        // The QD walk hands back no amplitudes: its kets are its span's.
        for class in want.iter_mut().flat_map(|e| e.classes.iter_mut()) {
            class.amplitudes.clear();
        }
        assert_eq!(got, want, "root {root}: the energies");
        let all = |b: &Bars| b.fields.concat().into_iter().chain(b.lambda.clone());
        let largest = all(&wanted).fold(0.0_f64, |m, x| m.max(x.abs()));
        let worst = all(&bars)
            .zip(all(&wanted))
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        eprintln!("root {root}: bars {worst:.1e} off class_energies_adjoint's, of {largest:.1e}");
        assert!(largest > 0.0, "root {root} has no bar");
        assert!(
            worst <= ONE_ROOT * largest,
            "root {root}: the bars are {worst:e} off class_energies_adjoint's"
        );
    }
}

// PC-QD: `pc_effective_hamiltonian_adjoint`.

/// A case's signed CI vectors (`qd_nevpt2/`'s `ci.npy`), their strings, and
/// the f3s' integrals: the point's h2e in chemists' order, `(tu|vw)`,
/// held there.
struct Ci {
    alpha: StringSet,
    beta: StringSet,
    roots: Vec<Vec<f64>>,
    eri: Vec<f64>,
}

/// The CI of `name`, over the point `at`'s h2e.
fn load_ci(name: &str, at: &Point) -> Ci {
    let dir = case_dir(name);
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("../qd_nevpt2.json")).unwrap())
            .unwrap();
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap();
    let n = case["ncas"].as_u64().unwrap() as usize;
    // A singlet's electrons, split evenly.
    let ne = case["nelecas"].as_u64().unwrap() as usize;
    let (alpha, beta) = (
        StringSet::new(n, ne - ne / 2).unwrap(),
        StringSet::new(n, ne / 2).unwrap(),
    );
    let (shape, ci) = must(&dir, "ci");
    let dim = shape[1] * shape[2];
    assert_eq!(dim, alpha.count() * beta.count(), "{name}'s determinants");
    let roots = (0..shape[0])
        .map(|r| ci[r * dim..(r + 1) * dim].to_vec())
        .collect();
    // Physicists' h2e[p, q, r, s] = (pr|qs).
    let h2e = &at.fields[1];
    let mut eri = vec![0.0; n.pow(4)];
    for t in 0..n {
        for u in 0..n {
            for v in 0..n {
                for w in 0..n {
                    eri[((t * n + u) * n + v) * n + w] = h2e[((t * n + v) * n + u) * n + w];
                }
            }
        }
    }
    Ci {
        alpha,
        beta,
        roots,
        eri,
    }
}

/// The device copy of `set` in `table`, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
    copy
}

/// Every ordered pair's five RDMs of `roots`, laid as a [`Point`]'s from
/// its field `SHARED.len()` on: `trans_rdm3`'s dm1, dm2 and dm3 of (bra,
/// ket), and on the diagonal `rdm3`'s f3ca and f3ac over `ci.eri` (a
/// transition's zero: nothing reads them).
fn rdms(budget: &Budget<'_>, gpu: &GpuResources, ci: &Ci, roots: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let stream = gpu.stream();
    let tables = ledger();
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(&ci.alpha));
    let span_b = at.span(DeviceStringSet::staging_len(&ci.beta));
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let alpha = strings(budget, stream, lease.device(0, span_a), &ci.alpha);
    let beta = strings(budget, stream, lease.device(0, span_b), &ci.beta);
    let n = ci.alpha.n_orbitals();
    let dim = ci.alpha.count() * ci.beta.count();
    let vectors: Vec<DeviceBuf<f64>> = roots
        .iter()
        .map(|v| upload(budget, 0, stream, v).unwrap())
        .collect();
    let eri = upload(budget, 0, stream, &ci.eri).unwrap();
    let mut out =
        [n.pow(2), n.pow(4), n.pow(6), n.pow(6), n.pow(6)].map(|len| budget.device::<f64>(0, len));
    let mut work = budget.device::<f64>(0, rdm3_scratch_len(n, dim, dim, Parity::None));
    let nr = roots.len();
    let mut fields = Vec::with_capacity(nr * nr * RDMS.len());
    for i in 0..nr {
        for j in 0..nr {
            let (vi, vj) = (part(&vectors[i], 0, dim), part(&vectors[j], 0, dim));
            let [dm1, dm2, dm3, _, _] = &mut out;
            trans_rdm3(
                gpu,
                (&alpha, &beta),
                (&vi, &vj),
                (Parity::None, Parity::None),
                (dm1, dm2, dm3),
                &mut work,
            )
            .unwrap();
            for o in &out[..3] {
                fields.push(download(budget, 0, stream, &part(o, 0, o.len())).unwrap());
            }
            if i == j {
                let [_, _, dm3, f3ca, f3ac] = &mut out;
                rdm3(
                    gpu,
                    (&alpha, &beta),
                    (&vi, Parity::None),
                    &eri,
                    dm3,
                    f3ca,
                    f3ac,
                    &mut work,
                )
                .unwrap();
                for o in &out[3..] {
                    fields.push(download(budget, 0, stream, &part(o, 0, o.len())).unwrap());
                }
            } else {
                fields.extend([vec![0.0; n.pow(6)], vec![0.0; n.pow(6)]]);
            }
        }
    }
    fields
}

/// A PC case's point: `load`'s, its RDMs those of its CI (within 1e-10 of
/// the goldens, which the forward's are), and the CI.
fn load_pc(budget: &Budget<'_>, gpu: &GpuResources, name: &str) -> (Counts, Point, Ci) {
    let (c, mut at) = load(name);
    let ci = load_ci(name, &at);
    let fields = rdms(budget, gpu, &ci, &ci.roots);
    for (k, f) in fields.into_iter().enumerate() {
        let to = SHARED.len() + k;
        let (pair, rdm) = (k / RDMS.len(), k % RDMS.len());
        if rdm < 3 || pair % (at.n + 1) == 0 {
            let off = f
                .iter()
                .zip(&at.fields[to])
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                off <= 1e-10,
                "{name} pair {pair} RDM {rdm}: {off:e} off the golden"
            );
        }
        at.fields[to] = f;
    }
    (c, at, ci)
}

/// `p` with its RDMs those of `roots`.
fn with_roots(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    p: &Point,
    ci: &Ci,
    roots: &[Vec<f64>],
) -> Point {
    let mut q = p.clone();
    for (k, f) in rdms(budget, gpu, ci, roots).into_iter().enumerate() {
        q.fields[SHARED.len() + k] = f;
    }
    q
}

/// Root `r`'s direction of `seed`: a random direction symmetric under the
/// swap of the two strings, as a singlet's vector is, with every root
/// projected out, of unit norm. The root moves along it normalized,
/// [`moved_roots`]: a state's own RDMs read its norm (hdm1's and hdm2's δ
/// terms are ⟨c|c⟩ = 1's), and its overlap with every other root stays 0,
/// which a transition entry's dropped terms read.
fn pc_root_direction(seed: u64, r: usize, ci: &Ci) -> Vec<f64> {
    let (na, nb) = (ci.alpha.count(), ci.beta.count());
    let d = fd::direction(seed * 1000 + 500 + r as u64, na * nb);
    let mut d: Vec<f64> = if na == nb {
        (0..na * nb)
            .map(|k| 0.5 * (d[k] + d[(k % nb) * nb + k / nb]))
            .collect()
    } else {
        d
    };
    for c in &ci.roots {
        let dot: f64 = c.iter().zip(&d).map(|(x, y)| x * y).sum();
        let norm: f64 = c.iter().map(|x| x * x).sum();
        for (x, y) in d.iter_mut().zip(c) {
            *x -= dot / norm * y;
        }
    }
    let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
    d.into_iter().map(|x| x / norm).collect()
}

/// `roots` with root `r` moved to `(c_r + t d) / ‖c_r + t d‖`.
fn moved_roots(roots: &[Vec<f64>], r: usize, d: &[f64], t: f64) -> Vec<Vec<f64>> {
    let mut out = roots.to_vec();
    for (x, y) in out[r].iter_mut().zip(d) {
        *x += t * y;
    }
    let norm = out[r].iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut out[r] {
        *x /= norm;
    }
    out
}

/// The shared-field direction of `seed`: [`direction`]'s with every RDM
/// held.
fn shared_direction(seed: u64, at: &Point) -> Point {
    let mut d = direction(seed, at);
    for f in SHARED.len()..d.fields.len() {
        d.fields[f] = vec![0.0; d.fields[f].len()];
    }
    d
}

/// The tangent of every RDM field along root `r`'s curve, `d` orthogonal
/// to the root: the RDMs are bilinear in a bra and a ket and the f3s
/// quadratic in the root, and the normalization moves nothing at first
/// order, so it is exactly half the RDMs of the unnormalized `c_r + d`
/// less those of `c_r − d`.
fn root_tangent(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    at: &Point,
    ci: &Ci,
    r: usize,
    d: &[f64],
) -> Point {
    let raw = |t: f64| {
        let mut out = ci.roots.clone();
        for (x, y) in out[r].iter_mut().zip(d) {
            *x += t * y;
        }
        out
    };
    let plus = rdms(budget, gpu, ci, &raw(1.0));
    let minus = rdms(budget, gpu, ci, &raw(-1.0));
    let mut out = Point {
        n: at.n,
        fields: at.fields.iter().map(|f| vec![0.0; f.len()]).collect(),
        b: vec![0.0; at.b.len()],
    };
    for (k, (p, m)) in plus.iter().zip(&minus).enumerate() {
        out.fields[SHARED.len() + k] = p.iter().zip(m).map(|(x, y)| 0.5 * (x - y)).collect();
    }
    out
}

/// syevd's work at every order up to the largest PC basis.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// `pc_effective_hamiltonian`'s n² elements at `p` and `floor`, the whole
/// extent.
fn pc_forward(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    floor: f64,
) -> Vec<class_solve::ClassEnergies> {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = pc::class_energies_scratch(c, Batch::Width(0), lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let pairs: Vec<Option<EnergyInputs<'_>>> = card.pairs(p).into_iter().map(Some).collect();
    pc_effective_hamiltonian(
        gpu,
        c,
        &card.blocks,
        &pairs,
        &[],
        Batch::Width(0),
        floor,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap()
    .into_iter()
    .map(Option::unwrap)
    .collect()
}

/// L = Σ_MN W̄_MN C_MN of PC's elements.
fn pc_functional(elements: &[class_solve::ClassEnergies], w: &[f64]) -> f64 {
    elements.iter().zip(w).map(|(e, w)| w * e.total).sum()
}

/// Every state's dropped counts, class by class: what the stencil keeps.
fn dropped(elements: &[class_solve::ClassEnergies], n: usize) -> Vec<f64> {
    (0..n)
        .flat_map(|j| elements[j * n + j].classes.iter().map(|k| k.dropped as f64))
        .collect()
}

/// The reference's guard values: L, then every state's dropped counts.
fn pc_guard(elements: &[class_solve::ClassEnergies], w: &[f64], n: usize) -> Vec<f64> {
    std::iter::once(pc_functional(elements, w))
        .chain(dropped(elements, n))
        .collect()
}

/// `pc_effective_hamiltonian_adjoint` at `p`, `w` and `floor`, or, at one
/// state and `one_root`, PC's `class_energies_adjoint`: the elements and
/// the bars.
#[expect(
    clippy::too_many_lines,
    reason = "one call from its bars' buffers to their downloads, for one state or several"
)]
fn pc_adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    (w, floor): (&[f64], f64),
    one_root: bool,
) -> (Vec<class_solve::ClassEnergies>, Bars) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let n = p.n;
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut cores = vec![vec![0.0; c.core]; n];
    let mut virts = vec![vec![0.0; c.virt]; n];
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
    let lw = lwork(gpu, c);
    let (dev, pinned) = if one_root {
        pc_adjoint::class_energies_adjoint_scratch(c, Batch::Width(0), lw)
    } else {
        pc_effective_hamiltonian_adjoint_scratch(c, n, Batch::Width(0), lw)
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let mut handed: Vec<(usize, usize, Vec<Vec<f64>>)> = Vec::new();
    let elements = {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|((bufs, lens), (e_core, e_virt))| {
                let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
                    unreachable!()
                };
                EnergyBars {
                    h1e: part_mut(h1e, 0, lens[0]),
                    h2e: part_mut(h2e, 0, lens[1]),
                    h1e_v_sr: part_mut(sr, 0, lens[2]),
                    h1e_v_si: part_mut(si, 0, lens[3]),
                    h1e_v_sir: part_mut(sir, 0, lens[4]),
                    dm1: part_mut(dm1, 0, lens[5]),
                    dm2: part_mut(dm2, 0, lens[6]),
                    dm3: part_mut(dm3, 0, lens[7]),
                    f3ca: part_mut(f3ca, 0, lens[8]),
                    f3ac: part_mut(f3ac, 0, lens[9]),
                    e_core,
                    e_virt,
                }
            })
            .collect();
        let len = p.b.len();
        let lambda = (&mut part_mut(&mut lambda, 0, len), 0);
        let pairs = card.pairs(p);
        if one_root {
            vec![
                pc_adjoint::class_energies_adjoint(
                    gpu,
                    c,
                    &card.blocks,
                    &pairs[0],
                    Batch::Width(0),
                    floor,
                    &mut bars[0],
                    lambda,
                    &mut host,
                    &mut host_info,
                    &mut work,
                    &mut info,
                )
                .unwrap(),
            ]
        } else {
            pc_effective_hamiltonian_adjoint(
                gpu,
                c,
                &card.blocks,
                &pairs,
                w,
                Batch::Width(0),
                floor,
                &mut bars,
                lambda,
                |bra, ket, rdms| {
                    let got = rdms
                        .iter()
                        .map(|r| download(budget, 0, stream, r).unwrap())
                        .collect();
                    handed.push((bra, ket, got));
                    Ok(())
                },
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap()
        }
    };
    let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
    let (shared, _) = &sets[0];
    for f in 0..5 {
        fields[f] = download(budget, 0, stream, &part(&shared[f], 0, p.fields[f].len())).unwrap();
    }
    fields[5] = cores[0].clone();
    fields[6] = virts[0].clone();
    for (j, (bufs, lens)) in sets.iter().enumerate() {
        for k in 0..RDMS.len() {
            fields[p.rdm(j, j, k)] =
                download(budget, 0, stream, &part(&bufs[5 + k], 0, lens[5 + k])).unwrap();
        }
    }
    // Every ordered pair once, in row-major order.
    let order: Vec<(usize, usize)> = handed.iter().map(|&(i, j, _)| (i, j)).collect();
    let want: Vec<(usize, usize)> = (0..n * n)
        .map(|k| (k / n, k % n))
        .filter(|(i, j)| i != j)
        .collect();
    assert_eq!(order, want, "every ordered pair handed once, row-major");
    for (bra, ket, got) in handed {
        for (k, bar) in got.into_iter().enumerate() {
            fields[p.rdm(bra, ket, k)] = bar;
        }
    }
    let lambda = download(budget, 0, stream, &part(&lambda, 0, p.b.len())).unwrap();
    (elements, Bars { fields, lambda })
}

/// The PC reference's key of a case at a floor's key.
fn pc_key(floor: &str, name: &str) -> String {
    format!("{floor}/{name}")
}

/// Slow: `pc_at_one_root_and_unit_weight_it_is_class_energies_adjoint` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_couplings_bars_match_the_difference_along_the_shared_fields_and_each_root() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (case, (key, floor)) in CASES.into_iter().flat_map(|n| FLOORS.map(|f| (n, f))) {
        let (c, at, ci) = load_pc(&budget, &gpu, case);
        let w = w_bar(at.n);
        let reference = fd::read(TEST, &TAKEN, &pc_key(key, case));
        let name = format!("{case} at floor {floor:e}");
        let (got, bars) = pc_adjoint(&budget, &gpu, &c, &at, (&w, floor), false);
        let ahead = pc_forward(&budget, &gpu, &c, &at, floor);
        for (k, (g, f)) in got.iter().zip(&ahead).enumerate() {
            for (class, (x, y)) in g.classes.iter().zip(&f.classes).enumerate() {
                let de = x.energy - y.energy;
                assert!(
                    de.abs() <= FORWARD && x.dropped == y.dropped,
                    "{name} element {k} class {class}: {de:e} off the forward's, dropped {} and \
                     {}",
                    x.dropped,
                    y.dropped
                );
            }
        }
        fd::guard(TEST, &reference, &pc_guard(&got, &w, at.n), GUARD);
        for (u, &seed) in TAKEN.directions.iter().enumerate() {
            let curves =
                std::iter::once(("the shared fields".to_owned(), shared_direction(seed, &at)))
                    .chain((0..at.n).map(|r| {
                        let d = pc_root_direction(seed, r, &ci);
                        (
                            format!("c_{r}"),
                            root_tangent(&budget, &gpu, &at, &ci, r, &d),
                        )
                    }));
            for (v, (what, tangent)) in curves.enumerate() {
                let t = terms(&bars, &tangent);
                let sum: f64 = t.iter().sum();
                let largest = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let diff = reference.difference[u][v];
                let off = (sum - diff).abs();
                eprintln!(
                    "{name} direction {u} along {what}: ⟨bars, d⟩ {sum:.12e}, difference \
                     {diff:.12e}, off {off:.1e} of the largest term {largest:.1e}"
                );
                assert!(
                    off <= DIFFERENCE * largest,
                    "{name} direction {u} along {what} is {off:e} off the difference, past \
                     {DIFFERENCE:e} of {largest:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_at_one_root_and_unit_weight_it_is_class_energies_adjoint() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let (c, at) = load(name);
        for root in 0..at.n {
            let mut fields = at.fields[..SHARED.len()].to_vec();
            fields.extend((0..RDMS.len()).map(|k| at.fields[at.rdm(root, root, k)].clone()));
            let one = Point {
                n: 1,
                fields,
                b: at.b.clone(),
            };
            let (got, bars) = pc_adjoint(&budget, &gpu, &c, &one, (&[1.0], 0.0), false);
            let (want, wanted) = pc_adjoint(&budget, &gpu, &c, &one, (&[1.0], 0.0), true);
            assert_eq!(got, want, "{name} root {root}: the energies");
            let all = |b: &Bars| b.fields.concat().into_iter().chain(b.lambda.clone());
            let largest = all(&wanted).fold(0.0_f64, |m, x| m.max(x.abs()));
            let worst = all(&bars)
                .zip(all(&wanted))
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            eprintln!(
                "{name} root {root}: bars {worst:.1e} off class_energies_adjoint's, of \
                 {largest:.1e}"
            );
            assert!(largest > 0.0, "{name} root {root} has no bar");
            assert!(
                worst <= ONE_ROOT * largest,
                "{name} root {root}: the bars are {worst:e} off class_energies_adjoint's"
            );
        }
    }
}

/// `pc_effective_hamiltonian_adjoint_seeds` at `p` over the seeds `ws` at
/// `batch` and `floor`, or at one seed the one-seed call: the elements and
/// each seed's bars.
#[expect(
    clippy::too_many_lines,
    reason = "one call from its bars' buffers to their downloads, for one seed or several"
)]
fn pc_seeded(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    ws: &[Vec<f64>],
    (batch, floor): (Batch, f64),
) -> (Vec<class_solve::ClassEnergies>, Vec<Bars>) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let (n, k) = (p.n, ws.len());
    let mut sets: Vec<Vec<_>> = (0..k)
        .map(|_| (0..n).map(|_| bar_buffers(budget, stream, p)).collect())
        .collect();
    let mut cores = vec![vec![vec![0.0; c.core]; n]; k];
    let mut virts = vec![vec![vec![0.0; c.virt]; n]; k];
    let mut lambdas: Vec<DeviceBuf<f64>> = (0..k)
        .map(|_| upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap())
        .collect();
    let lw = lwork(gpu, c);
    let (dev, pinned) = pc_effective_hamiltonian_adjoint_seeds_scratch(c, n, batch, lw, k).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let mut handed: BTreeMap<(usize, usize, usize), Vec<Vec<f64>>> = BTreeMap::new();
    let elements = {
        let mut bars: Vec<Vec<EnergyBars<'_>>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|(set, (cores, virts))| {
                set.iter_mut()
                    .zip(cores.iter_mut().zip(virts.iter_mut()))
                    .map(|((bufs, lens), (e_core, e_virt))| {
                        let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..]
                        else {
                            unreachable!()
                        };
                        EnergyBars {
                            h1e: part_mut(h1e, 0, lens[0]),
                            h2e: part_mut(h2e, 0, lens[1]),
                            h1e_v_sr: part_mut(sr, 0, lens[2]),
                            h1e_v_si: part_mut(si, 0, lens[3]),
                            h1e_v_sir: part_mut(sir, 0, lens[4]),
                            dm1: part_mut(dm1, 0, lens[5]),
                            dm2: part_mut(dm2, 0, lens[6]),
                            dm3: part_mut(dm3, 0, lens[7]),
                            f3ca: part_mut(f3ca, 0, lens[8]),
                            f3ac: part_mut(f3ac, 0, lens[9]),
                            e_core,
                            e_virt,
                        }
                    })
                    .collect()
            })
            .collect();
        let len = p.b.len();
        let pairs = card.pairs(p);
        let mut hand = |s: usize, bra: usize, ket: usize, rdms: [Part<'_, f64>; 3]| {
            let got = rdms
                .iter()
                .map(|r| download(budget, 0, stream, r).unwrap())
                .collect();
            assert!(
                handed.insert((s, bra, ket), got).is_none(),
                "seed {s} ({bra}, {ket}) twice"
            );
            Ok(())
        };
        if k == 1 {
            let lambda = (&mut part_mut(&mut lambdas[0], 0, len), 0);
            pc_effective_hamiltonian_adjoint(
                gpu,
                c,
                &card.blocks,
                &pairs,
                &ws[0],
                batch,
                floor,
                &mut bars[0],
                lambda,
                |bra, ket, rdms| hand(0, bra, ket, rdms),
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap()
        } else {
            let mut parts: Vec<_> = lambdas.iter_mut().map(|l| part_mut(l, 0, len)).collect();
            let mut targets: Vec<_> = parts.iter_mut().map(|l| (l, 0)).collect();
            let w_bars: Vec<&[f64]> = ws.iter().map(Vec::as_slice).collect();
            let mut sets: Vec<&mut [EnergyBars<'_>]> =
                bars.iter_mut().map(Vec::as_mut_slice).collect();
            pc_effective_hamiltonian_adjoint_seeds(
                gpu,
                c,
                &card.blocks,
                &pairs,
                &w_bars,
                batch,
                floor,
                &mut sets,
                &mut targets,
                &mut hand,
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap()
        }
    };
    assert_eq!(
        handed.len(),
        k * n * (n - 1),
        "every seed's ordered pairs handed once"
    );
    let bars = (0..k)
        .map(|s| {
            let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
            let (shared, _) = &sets[s][0];
            for f in 0..5 {
                fields[f] =
                    download(budget, 0, stream, &part(&shared[f], 0, p.fields[f].len())).unwrap();
            }
            fields[5] = cores[s][0].clone();
            fields[6] = virts[s][0].clone();
            for (j, (bufs, lens)) in sets[s].iter().enumerate() {
                for r in 0..RDMS.len() {
                    fields[p.rdm(j, j, r)] =
                        download(budget, 0, stream, &part(&bufs[5 + r], 0, lens[5 + r])).unwrap();
                }
            }
            for ((_, bra, ket), got) in handed.range((s, 0, 0)..(s + 1, 0, 0)) {
                for (r, bar) in got.iter().enumerate() {
                    fields[p.rdm(*bra, *ket, r)] = bar.clone();
                }
            }
            let lambda = download(budget, 0, stream, &part(&lambdas[s], 0, p.b.len())).unwrap();
            Bars { fields, lambda }
        })
        .collect();
    (elements, bars)
}

/// PC-QD's couplings backwards over two seeds in one walk against two
/// one-seed calls.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_at_two_seeds_it_is_two_one_seed_calls() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let (c, at, _) = load_pc(&budget, &gpu, name);
        let n = at.n;
        // W̄ and a second fixed random W̄ of trace zero.
        let mut traceless = fd::direction(TAKEN.seed + 1, n * n);
        let trace: f64 = (0..n).map(|j| traceless[j * n + j]).sum();
        for j in 0..n {
            traceless[j * n + j] -= trace / n as f64;
        }
        let ws = [w_bar(n), traceless];
        for (key, floor) in FLOORS {
            for batch in [Batch::Width(0), Batch::Width(1)] {
                let run = (batch, floor);
                let (got, bars) = pc_seeded(&budget, &gpu, &c, &at, &ws, run);
                for (s, w) in ws.iter().enumerate() {
                    let (want, wanted) =
                        pc_seeded(&budget, &gpu, &c, &at, std::slice::from_ref(w), run);
                    for (e, (g, f)) in got.iter().zip(&want).enumerate() {
                        for (class, (x, y)) in g.classes.iter().zip(&f.classes).enumerate() {
                            let de = x.energy - y.energy;
                            assert!(
                                de.abs() <= FORWARD && x.dropped == y.dropped,
                                "{key}/{name} {batch:?} element {e} class {class}: {de:e} off \
                                 the one-seed call's, dropping {} against {}",
                                x.dropped,
                                y.dropped
                            );
                        }
                    }
                    let all = |b: &Bars| b.fields.concat().into_iter().chain(b.lambda.clone());
                    let largest = all(&wanted[0]).fold(0.0_f64, |m, x| m.max(x.abs()));
                    let worst = all(&bars[s])
                        .zip(all(&wanted[0]))
                        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
                    eprintln!(
                        "{key}/{name} {batch:?} seed {s}: bars {worst:.1e} off the one-seed \
                         call's, of {largest:.1e}"
                    );
                    assert!(largest > 0.0, "{key}/{name} seed {s} has no bar");
                    assert!(
                        worst <= PC_SEEDS * largest,
                        "{key}/{name} {batch:?} seed {s}: the bars are {worst:e} off the \
                         one-seed call's, past {PC_SEEDS:e} of {largest:e}"
                    );
                }
            }
        }
    }
}

/// The five-point differences of each case's L along `TAKEN`'s
/// directions, and L, its guard (`docs/testing.md`, "Finite-difference
/// references are generated, not recomputed").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let h = TAKEN.h;
    let mut cases = BTreeMap::new();
    for name in CASES {
        let (c, at) = load(name);
        let w = w_bar(at.n);
        let l = |p: &Point| functional(&forward(&budget, &gpu, &c, p), &w);
        let difference = TAKEN
            .directions
            .iter()
            .map(|&seed| {
                let d = direction(seed, &at);
                FIRST_5.accumulate(h, |k| [l(&at.moved(&d, f64::from(k) * h))])
            })
            .collect();
        cases.insert(
            name.to_owned(),
            fd::Case {
                value: vec![l(&at)],
                difference,
            },
        );
    }
    // PC-QD: along the shared fields with the RDMs held, then along each
    // root's CI vector with every RDM following it; the cut is the same at
    // every point of the stencil.
    for (name, (key, floor)) in CASES.into_iter().flat_map(|n| FLOORS.map(|f| (n, f))) {
        let (c, at, ci) = load_pc(&budget, &gpu, name);
        let w = w_bar(at.n);
        let base = pc_forward(&budget, &gpu, &c, &at, floor);
        let counts = dropped(&base, at.n);
        let l_along = |curve: &dyn Fn(f64) -> Point| -> f64 {
            FIRST_5.accumulate(h, |k| {
                let t = f64::from(k);
                let e = pc_forward(&budget, &gpu, &c, &curve(t * h), floor);
                assert_eq!(dropped(&e, at.n), counts, "{name}: the cut moved at {t} h");
                [pc_functional(&e, &w)]
            })[0]
        };
        let difference = TAKEN
            .directions
            .iter()
            .map(|&seed| {
                let d = shared_direction(seed, &at);
                let mut row = vec![l_along(&|t| at.moved(&d, t))];
                for r in 0..at.n {
                    let dr = pc_root_direction(seed, r, &ci);
                    row.push(l_along(&|t| {
                        with_roots(&budget, &gpu, &at, &ci, &moved_roots(&ci.roots, r, &dr, t))
                    }));
                }
                row
            })
            .collect();
        cases.insert(
            pc_key(key, name),
            fd::Case {
                value: pc_guard(&base, &w, at.n),
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}

/// The streamed QD adjoint (`fb_mrpt::nevpt2::qd_adjoint::qd_adjoint_streamed`)
/// onto Λ by its rows (`fb_mrpt::integrals::LambdaRows`) at each
/// of `nevpt2_adjoint_device.rs`' four splits, as its streamed SC case:
/// two roots at weights 0.6 and 0.4 and a state's W̄, SC's walk, at the
/// same random inputs, all electron and with the lowest core orbital
/// frozen; Λ, its device rows downloaded, h̄ and every root's ȳ against
/// the all-host call within its bar, and the host's device rows never
/// written.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one card, tables and reference, then each split against them"
)]
fn the_streamed_qd_adjoint_onto_lambda_by_rows_is_the_all_host_ones_at_four_splits() {
    use fb_mrpt::integrals::{LambdaRows, streamed_scratch};
    use fb_mrpt::nevpt2::adjoint::Functional;
    use fb_mrpt::nevpt2::qd_adjoint::{self, qd_adjoint_streamed};

    use crate::nevpt2_adjoint_device::{lambda_splits, same_split, split_inputs};

    const AUX: usize = 10;
    const CORE: usize = 5;
    const ACT: usize = 4;
    const VIRT: usize = 5;
    const WIDTH: Batch = Batch::Width(2);
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let m = CORE + ACT + VIRT;
    let set = StringSet::new(ACT, ACT / 2).unwrap();
    let dim = set.count() * set.count();
    let tables = ledger();
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(&set));
    let span_b = at.span(DeviceStringSet::staging_len(&set));
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut alpha = DeviceStringSet::new(lease.device(0, span_a), &set);
    let mut beta = DeviceStringSet::new(lease.device(0, span_b), &set);
    for copy in [&mut alpha, &mut beta] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
        drop(copy.upload(stream, &set, staging).unwrap().sync().unwrap());
    }
    let (h, b, root) = split_inputs(m, AUX, CORE, ACT, dim);
    let other = {
        let v = fd::direction(40_723, dim);
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / norm).collect::<Vec<_>>()
    };
    let roots: Vec<f64> = root.iter().copied().chain(other).collect();
    let (h_dev, roots_dev) = (
        upload(&budget, 0, stream, &h).unwrap(),
        upload(&budget, 0, stream, &roots).unwrap(),
    );
    let (n, weights) = (2, [0.6, 0.4]);
    let u = [0.8, 0.6];
    let w: Vec<f64> = (0..4).map(|k| u[k / 2] * u[k % 2]).collect();
    let (whole, row) = (AUX * m * m, AUX * m);
    let gpu = &*gpu;
    for frozen in [0, 1] {
        let f = Functional {
            counts: Counts {
                aux: AUX,
                core: CORE - frozen,
                act: ACT,
                virt: VIRT,
            },
            frozen,
            electrons: ACT,
            tile_bytes: ((m + 2 * (VIRT + CORE)) * AUX + VIRT) * size_of::<f64>(),
        };
        let counts = f.counts;
        let walk = sc_effective_hamiltonian_adjoint_scratch(&counts, WIDTH).unwrap();
        let (sd, sp) = qd_adjoint::streamed_scratch(&f, n, 1, (dim, Parity::None), walk).unwrap();
        let mut scratch = budget.device::<f64>(0, sd.max(row));
        let mut host = Some(budget.pinned::<f64>(0, sp.max(whole)));
        let slot = streamed_scratch(&counts, f.tile_bytes);
        let mut stage = budget.device::<f64>(0, 4 * slot);
        let mut stage_host = Some(budget.pinned::<f64>(0, slot));
        let mut bars_host = Some(budget.pinned::<f64>(0, slot));
        let mut b_end = Some(budget.pinned::<f64>(0, whole));
        b_end.as_mut().expect("made").copy_from_slice(&b);
        let (len, bars_len) = qd_adjoint::streamed_lens(&f, n);
        let (mut arrays, mut bars) = (
            budget.device::<f64>(0, len),
            budget.device::<f64>(0, bars_len),
        );
        let (mut h_bar, mut y) = (
            budget.device::<f64>(0, m * m),
            budget.device::<f64>(0, n * dim),
        );
        let mut runs = Vec::new();
        for [k1, k2] in lambda_splits(frozen + counts.core, m) {
            let (mut d0, mut d1) = (
                budget.device::<f64>(0, (k1 * row).max(1)),
                budget.device::<f64>(0, (k2 * row).max(1)),
            );
            let mut lambda = vec![f64::NAN; whole];
            let pieces = [
                (k1 > 0).then(|| part_mut(&mut d0, 0, k1 * row)),
                (k2 > 0).then(|| part_mut(&mut d1, 0, k2 * row)),
            ];
            let ends = [&mut stage_host, &mut bars_host];
            qd_adjoint_streamed(
                gpu,
                &f,
                &weights,
                (part(&h_dev, 0, m * m), &mut b_end),
                (&alpha, &beta),
                (&part(&roots_dev, 0, n * dim), Parity::None),
                |qd, source, energy_bars, target, transition, host, scratch| {
                    sc_effective_hamiltonian_adjoint(
                        gpu,
                        &counts,
                        source,
                        &qd.pairs(),
                        &w,
                        WIDTH,
                        energy_bars,
                        target,
                        transition,
                        host,
                        scratch,
                    )
                },
                (&mut arrays, &mut bars),
                (
                    &mut h_bar,
                    LambdaRows::new(pieces, &mut lambda[..], row),
                    &mut y,
                ),
                &mut host,
                (&mut part_mut(&mut stage, 0, 4 * slot), ends).into(),
                &mut scratch,
            )
            .unwrap();
            let k = k1 + k2;
            assert!(
                lambda[..k * row].iter().all(|v| v.is_nan()),
                "{frozen} frozen, split {k1} + {k2}: the host's device rows are written"
            );
            lambda[..k1 * row]
                .copy_from_slice(&download(&budget, 0, stream, &part(&d0, 0, k1 * row)).unwrap());
            lambda[k1 * row..k * row]
                .copy_from_slice(&download(&budget, 0, stream, &part(&d1, 0, k2 * row)).unwrap());
            runs.push((
                [k1, k2],
                lambda,
                download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
                download(&budget, 0, stream, &part(&y, 0, n * dim)).unwrap(),
            ));
        }
        let (_, want, want_h, want_y) = &runs[0];
        for ([k1, k2], lambda, h_bar, y) in &runs[1..] {
            let case = format!("QD, {frozen} frozen, split {k1} + {k2}");
            same_split(&format!("{case}: Λ"), want, lambda);
            same_split(&format!("{case}: h̄"), want_h, h_bar);
            same_split(&format!("{case}: ȳ"), want_y, y);
        }
    }
}
