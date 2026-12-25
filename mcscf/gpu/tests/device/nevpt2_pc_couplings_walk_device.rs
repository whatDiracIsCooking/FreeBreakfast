//! `pc_adjoint::class_couplings_walk`, the fixed walk of a ket with its
//! bras, on `h6_631g_sa2` at a random non-symmetric W̄ (tier 4).
//!
//! - `at_the_own_walks_multipliers_it_is_the_couplings_adjoint`: per ket
//!   and class, the own walk with its bras reported (its multipliers, U, V,
//!   σ, each bra's `ȳ` on `y_{I←J}`) and its S, K and S₁ kept, then the
//!   fixed walk at that held set over those matrices onto fresh bars, and
//!   Sijrs at tr W̄: every bar (the shared fields, each state's own RDMs',
//!   each ordered pair's transition dm1–dm3 and Λ) within 1e-13 of the
//!   largest of `pc_effective_hamiltonian_adjoint`'s, at the round-off cut
//!   and at a floor of 2e-3, which drops real modes on every state so the
//!   bras' rows reach the kept span's rotation. Each own walk's energy and
//!   couplings are the adjoint's elements within 1e-13. Measured on the
//!   gfx1200: 4.4e-17 of the largest at both floors.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use common::fd;
use common::qd_point::{Bars, OnCard, Point, RDMS, bar_buffers, ledger, load};
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc;
use fb_mcscf::nevpt2::pc_adjoint::{
    self, class_couplings_walk, matrices_len, pc_effective_hamiltonian_adjoint,
    pc_effective_hamiltonian_adjoint_scratch,
};
use fb_mcscf::nevpt2::sc::{Batch, Class};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

/// The case.
const CASE: &str = "h6_631g_sa2";
/// W̄'s seed.
const SEED: u64 = 41_190;
/// The floors: the round-off cut, and one that drops real modes.
const FLOORS: [f64; 2] = [0.0, 2e-3];
/// Every bar against the adjoint's, relative to its largest; the
/// elements against its, absolute. One arithmetic, held or solved.
const SAME: f64 = 1e-13;

/// syevd's work at every order up to the largest PC basis.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// One state's bar buffers and its orbital energies' bars.
struct Set {
    bufs: Vec<DeviceBuf<f64>>,
    lens: Vec<usize>,
    core: Vec<f64>,
    virt: Vec<f64>,
}

fn sets(budget: &Budget<'_>, gpu: &GpuResources, c: &Counts, p: &Point) -> Vec<Set> {
    (0..p.n)
        .map(|_| {
            let (bufs, lens) = bar_buffers(budget, gpu.stream(), p);
            Set {
                bufs,
                lens,
                core: vec![0.0; c.core],
                virt: vec![0.0; c.virt],
            }
        })
        .collect()
}

/// The bars of state `j`: the shared fields `shared`'s, the RDMs' `own`'s.
fn bars_of<'s>(shared: &'s mut Set, own: Option<&'s mut Set>) -> EnergyBars<'s> {
    let Set {
        bufs,
        lens,
        core,
        virt,
    } = shared;
    let (head, tail) = bufs.split_at_mut(5);
    let [h1e, h2e, sr, si, sir] = head else {
        unreachable!()
    };
    let (rdms, rl): (&mut [DeviceBuf<f64>], &[usize]) = match own {
        Some(o) => (&mut o.bufs[5..], &o.lens[5..]),
        None => (tail, &lens[5..]),
    };
    let [dm1, dm2, dm3, f3ca, f3ac] = rdms else {
        unreachable!()
    };
    EnergyBars {
        h1e: part_mut(h1e, 0, lens[0]),
        h2e: part_mut(h2e, 0, lens[1]),
        h1e_v_sr: part_mut(sr, 0, lens[2]),
        h1e_v_si: part_mut(si, 0, lens[3]),
        h1e_v_sir: part_mut(sir, 0, lens[4]),
        dm1: part_mut(dm1, 0, rl[0]),
        dm2: part_mut(dm2, 0, rl[1]),
        dm3: part_mut(dm3, 0, rl[2]),
        f3ca: part_mut(f3ca, 0, rl[3]),
        f3ac: part_mut(f3ac, 0, rl[4]),
        e_core: core,
        e_virt: virt,
    }
}

/// State `j`'s bars over `all`: the shared fields the first's.
fn state_bars(all: &mut [Set], j: usize) -> EnergyBars<'_> {
    let (first, rest) = all.split_at_mut(1);
    bars_of(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]))
}

/// The bars of `all` and Λ laid as `p`'s fields, each pair's from `pairs`.
fn laid(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    p: &Point,
    all: &[Set],
    pairs: Vec<(usize, usize, Vec<Vec<f64>>)>,
    lambda: &DeviceBuf<f64>,
) -> Bars {
    let stream = gpu.stream();
    let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
    for (f, field) in fields.iter_mut().take(5).enumerate() {
        *field = download(budget, 0, stream, &part(&all[0].bufs[f], 0, all[0].lens[f])).unwrap();
    }
    fields[5].clone_from(&all[0].core);
    fields[6].clone_from(&all[0].virt);
    for (j, s) in all.iter().enumerate() {
        for k in 0..RDMS.len() {
            fields[p.rdm(j, j, k)] =
                download(budget, 0, stream, &part(&s.bufs[5 + k], 0, s.lens[5 + k])).unwrap();
        }
    }
    for (bra, ket, got) in pairs {
        for (k, bar) in got.into_iter().enumerate() {
            fields[p.rdm(bra, ket, k)] = bar;
        }
    }
    Bars {
        fields,
        lambda: download(budget, 0, stream, &part(lambda, 0, p.b.len())).unwrap(),
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the adjoint, then each ket's walks, then Sijrs"
)]
fn at_the_own_walks_multipliers_it_is_the_couplings_adjoint() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let (c, at) = load(CASE);
    let n = at.n;
    let w = fd::direction(SEED, n * n);
    let idx = |i: usize, j: usize| i * n + j;
    let act = c.act;
    let (n2, n4) = (act * act, act.pow(4));
    let plen = n2 + n4 + act.pow(6);
    let card = OnCard::new(&budget, stream, &c, &at);
    let pairs = card.pairs(&at);
    let (dev, pinned) =
        pc_effective_hamiltonian_adjoint_scratch(&c, n, Batch::Width(0), lwork(&gpu, &c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    for floor in FLOORS {
        let name = format!("{CASE} at floor {floor:e}");

        // The adjoint's bars.
        let mut theirs = sets(&budget, &gpu, &c, &at);
        let mut their_lambda = upload(&budget, 0, stream, &vec![0.0; at.b.len()]).unwrap();
        let mut handed = Vec::new();
        let elements: Vec<pc::ClassEnergies> = {
            let mut bars: Vec<EnergyBars<'_>> = Vec::new();
            let (first, rest) = theirs.split_at_mut(1);
            bars.push(bars_of(&mut first[0], None));
            for s in rest {
                bars.push(bars_of(s, None));
            }
            pc_effective_hamiltonian_adjoint(
                &gpu,
                &c,
                &card.blocks,
                &pairs,
                &w,
                Batch::Width(0),
                floor,
                &mut bars,
                (&mut part_mut(&mut their_lambda, 0, at.b.len()), 0),
                |bra, ket, rdms| {
                    let got = rdms
                        .iter()
                        .map(|r| download(&budget, 0, stream, r).unwrap())
                        .collect();
                    handed.push((bra, ket, got));
                    Ok(())
                },
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap()
        };
        let want = laid(&budget, &gpu, &at, &theirs, handed, &their_lambda);

        // Per ket and class the own walk, reported, then the fixed walk at
        // what it reported, onto ours.
        let mut ours = sets(&budget, &gpu, &c, &at);
        let mut our_lambda = upload(&budget, 0, stream, &vec![0.0; at.b.len()]).unwrap();
        let mut scrap = sets(&budget, &gpu, &c, &at);
        let mut scrap_lambda = upload(&budget, 0, stream, &vec![0.0; at.b.len()]).unwrap();
        let mut pair_bars = upload(&budget, 0, stream, &vec![0.0; (n - 1) * plen]).unwrap();
        let mut scrap_pairs = upload(&budget, 0, stream, &vec![0.0; (n - 1) * plen]).unwrap();
        let mut ours_handed = Vec::new();
        let mut dropped_any = false;
        let mut ys_bar_any = false;
        for j in 0..n {
            stream.zero(&mut pair_bars).unwrap();
            let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
            let bras: Vec<_> = others
                .iter()
                .map(|&i| (&pairs[idx(j, i)], w[idx(i, j)]))
                .collect();
            for &class in Class::ALL.iter().filter(|&&k| k != Class::Sijrs) {
                let mut mats = budget.device::<f64>(0, matrices_len(class, &c).max(1));
                let (own, couplings, held) = class_couplings_walk(
                    &gpu,
                    class,
                    &c,
                    &card.blocks,
                    (&pairs[idx(j, j)], w[idx(j, j)]),
                    &bras,
                    (Batch::Width(0), floor),
                    None,
                    &mut state_bars(&mut scrap, j),
                    &mut scrap_pairs,
                    (&mut part_mut(&mut scrap_lambda, 0, at.b.len()), 0),
                    (
                        Some(&mut part_mut(&mut mats, 0, matrices_len(class, &c))),
                        true,
                    ),
                    (&mut host, &mut host_info),
                    &mut work,
                    &mut info,
                )
                .unwrap();
                let k = Class::ALL.iter().position(|&x| x == class).unwrap();
                let check = |e: f64, element: usize| {
                    let off = (e - elements[element].classes[k].energy).abs();
                    assert!(
                        off <= SAME,
                        "{name} {class:?} element {element}: {off:e} off"
                    );
                };
                check(own.energy, idx(j, j));
                for (&i, &e) in others.iter().zip(&couplings) {
                    check(e, idx(i, j));
                }
                if held.lambda.is_empty() {
                    continue;
                }
                dropped_any |= held.sigma.len() > held.lambda.len();
                ys_bar_any |= held.ys_bar.iter().any(|&x| x != 0.0);
                let kept = part(&mats, 0, matrices_len(class, &c));
                class_couplings_walk(
                    &gpu,
                    class,
                    &c,
                    &card.blocks,
                    (&pairs[idx(j, j)], w[idx(j, j)]),
                    &bras,
                    (Batch::Width(0), floor),
                    Some((&held, Some(kept))),
                    &mut state_bars(&mut ours, j),
                    &mut pair_bars,
                    (&mut part_mut(&mut our_lambda, 0, at.b.len()), 0),
                    (None, false),
                    (&mut host, &mut host_info),
                    &mut work,
                    &mut info,
                )
                .unwrap();
            }
            for (b, &i) in others.iter().enumerate() {
                let got = [(0, n2), (n2, n4), (n2 + n4, plen - n2 - n4)].map(|(o, l)| {
                    download(&budget, 0, stream, &part(&pair_bars, b * plen + o, l)).unwrap()
                });
                ours_handed.push((j, i, got.to_vec()));
            }
        }
        // Sijrs once at weight 1, then tr W̄ of it onto ours.
        let trace: f64 = (0..n).map(|j| w[idx(j, j)]).sum();
        let mut sijrs = sets(&budget, &gpu, &c, &at);
        let mut sijrs_lambda = upload(&budget, 0, stream, &vec![0.0; at.b.len()]).unwrap();
        pc_adjoint::class_energy_adjoint(
            &gpu,
            Class::Sijrs,
            &c,
            &card.blocks,
            &pairs[0],
            Batch::Width(0),
            floor,
            &mut state_bars(&mut sijrs, 0),
            (&mut part_mut(&mut sijrs_lambda, 0, at.b.len()), 0),
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap();
        let mut got = laid(&budget, &gpu, &at, &ours, ours_handed, &our_lambda);
        let of_sijrs = laid(&budget, &gpu, &at, &sijrs, Vec::new(), &sijrs_lambda);
        for (to, from) in got.fields.iter_mut().zip(&of_sijrs.fields).take(7) {
            for (x, y) in to.iter_mut().zip(from) {
                *x += trace * y;
            }
        }
        for (x, y) in got.lambda.iter_mut().zip(&of_sijrs.lambda) {
            *x += trace * y;
        }

        assert!(ys_bar_any, "{name}: no bra's ȳ on y_(I<-J) is held");
        assert!(
            floor == 0.0 || dropped_any,
            "{name}: the floor drops no mode, so the bras' span rows go unread"
        );
        let all = |b: &Bars| b.fields.concat().into_iter().chain(b.lambda.clone());
        let largest = all(&want).fold(0.0_f64, |m, x| m.max(x.abs()));
        let worst = all(&got)
            .zip(all(&want))
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        eprintln!(
            "{name}: the fixed walks' bars are {worst:.1e} off the adjoint's, of {largest:.1e} \
             ({:.1e} relative)",
            worst / largest
        );
        assert!(largest > 0.0, "{name}: no bar");
        assert!(
            worst <= SAME * largest,
            "{name}: the fixed walks' bars are {worst:e} off the adjoint's, past {SAME:e} of \
             {largest:e}"
        );
    }
}
