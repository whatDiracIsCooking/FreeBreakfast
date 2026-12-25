//! `pc_hvp::class_couplings_hvp_at`, PC's class product of a ket with its
//! bras (PC-QD), on `h6_631g_sa2` at a random non-symmetric W̄ (tier 4).
//!
//! - `a_kets_product_with_its_bra_matches_the_difference_of_its_bars`: per
//!   ket, both orders of the pair, and per class with a solve, the product
//!   along two directions at `[hessian] pc_floor`'s default, 1e-10, with
//!   the kept span's rotation taken, every bar it adds (the shared
//!   fields', the orbital energies', the ket's own RDMs', the bra's
//!   transition dm1–dm3 and Λ) contracted with a fixed random unit weight,
//!   against the committed five-point difference of
//!   `pc_adjoint::class_couplings_walk`'s own walk with its bra at W̄ held,
//!   contracted with the same weight (`tests/data/
//!   nevpt2_pc_couplings_hvp_device_fd.json`, the generator below), within
//!   1e-7 of the contraction's largest term. The class energy and the
//!   contraction at the undisplaced inputs are the guard, within 1e-12.
//!   And `Rotation::Out` beside a bra is `InvalidConfig`.
//!
//! **The directions hold every state's own dm1, dm2 and dm3.** At 1e-10
//! the cut drops only null modes here (Sr 24 of 27, Si 19 of 27, Srs 8
//! and Sir 9 of their bases, `pc_dropped.npy`), and a random direction of
//! a state's own RDMs lifts them through the cut within a step, so the
//! difference would change branch. Each direction moves every other input
//! at random: the integrals, the `h1e_v`, the orbital energies, B, each
//! state's f3ca and f3ac, and both transitions' dm1, dm2 and dm3 (their
//! f3s, which nothing reads, held). So K, every bra's T and t1, ẏ and Δ̇
//! move and S does not, the rotation's terms vanish along them, and the
//! multipliers' tangent through the ket's factorization, the bras' rows
//! at shifted inputs and their pair bars are what is held. Each class's
//! dropped count is asserted constant over every stencil.
//!
//! **The step.** h = 2.5e-6, `nevpt2_pc_hvp_device.rs`'s: the
//! generator prints the difference at h, h / 2 and h / 4 (the ladder the
//! step is held by): on the gfx1200 every difference moved by at most
//! 2e-8 of itself from h to h / 2 and h / 4 (ket 1's Sijr), and the
//! product met it within 7.2e-9 of the largest term (the same case), most
//! within 1e-11.
//!
//! **Backend independence.** Every input is the golden arrays, the mixing
//! rotations, the directions, W̄ and the weight, built on the host from
//! fixed seeds; the differenced quantity, the contracted bars, is a
//! gradient no eigenvector's phase or gauge moves.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;

use common::fd;
use common::qd_point::{OnCard, Point, RDMS, ledger, load};
use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, PartMut, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc::ClassEnergy;
use fb_mcscf::nevpt2::pc_adjoint::{
    Held, class_couplings_walk, matrices_len, transition_matrices_len,
};
use fb_mcscf::nevpt2::pc_hvp::{Rotation, class_couplings_hvp_at, couplings_hvp_scratch};
use fb_mcscf::nevpt2::sc::{Batch, Class};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

const TEST: &str = "nevpt2_pc_couplings_hvp_device";
/// The case.
const CASE: &str = "h6_631g_sa2";
/// The step, the weight's seed and the directions' the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 2.5e-6,
    seed: 41_160,
    directions: [41_161, 41_162],
};
/// W̄'s seed.
const W_SEED: u64 = 41_163;
/// The conditioning floor, `[hessian] pc_floor`'s default.
const FLOOR: f64 = 1e-10;
/// ⟨weight, product⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// The guard: the class energy and the contraction at the undisplaced
/// inputs.
const GUARD: f64 = 1e-12;
/// The classes with a solve.
const SOLVED: [Class; 7] = [
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
    Class::Sr,
    Class::Si,
];

/// syevd's work at every order up to the largest PC basis.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// The direction of `seed` with every state's own dm1, dm2 and dm3 held
/// (the module's "The directions hold every state's own dm1, dm2 and
/// dm3").
fn direction(seed: u64, at: &Point) -> Point {
    let mut d = common::qd_point::direction(seed, at);
    for j in 0..at.n {
        for k in 0..3 {
            let f = at.rdm(j, j, k);
            d.fields[f] = vec![0.0; at.fields[f].len()];
        }
    }
    d
}

/// The lengths of a ket's bars, in [`with_bars`]' order: the five shared
/// device fields, the ket's own five RDMs, the orbital energies, its bras'
/// transition bars and Λ.
fn lens(c: &Counts, at: &Point) -> Vec<usize> {
    let n = c.act;
    let plen = n.pow(2) + n.pow(4) + n.pow(6);
    let mut out: Vec<usize> = (0..5).map(|f| at.fields[f].len()).collect();
    out.extend((0..RDMS.len()).map(|k| at.fields[at.rdm(0, 0, k)].len()));
    out.extend([at.fields[5].len(), at.fields[6].len()]);
    out.push((at.n - 1) * plen);
    out.push(at.b.len());
    out
}

/// Zeroed bars of a ket handed to `run` as its `EnergyBars`, its pair bars
/// and Λ, and brought back in [`lens`]' order.
fn with_bars<R>(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    lens: &[usize],
    run: impl FnOnce(&mut EnergyBars<'_>, &mut PartMut<'_, f64>, &mut PartMut<'_, f64>) -> R,
) -> (R, Vec<Vec<f64>>) {
    let stream = gpu.stream();
    let mut bufs: Vec<DeviceBuf<f64>> = (0..10)
        .chain([12, 13])
        .map(|k| upload(budget, 0, stream, &vec![0.0; lens[k].max(1)]).unwrap())
        .collect();
    let mut e_core = vec![0.0; lens[10]];
    let mut e_virt = vec![0.0; lens[11]];
    let got = {
        let [
            h1e,
            h2e,
            sr,
            si,
            sir,
            dm1,
            dm2,
            dm3,
            f3ca,
            f3ac,
            pair,
            lambda,
        ] = &mut bufs[..]
        else {
            unreachable!()
        };
        let mut bars = EnergyBars {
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
            e_core: &mut e_core,
            e_virt: &mut e_virt,
        };
        run(
            &mut bars,
            &mut part_mut(pair, 0, lens[12]),
            &mut part_mut(lambda, 0, lens[13]),
        )
    };
    let mut out: Vec<Vec<f64>> = (0..10)
        .map(|k| download(budget, 0, stream, &part(&bufs[k], 0, lens[k])).unwrap())
        .collect();
    out.push(e_core);
    out.push(e_virt);
    for k in [12, 13] {
        out.push(download(budget, 0, stream, &part(&bufs[k - 2], 0, lens[k])).unwrap());
    }
    (got, out)
}

/// The fixed random unit weight the bars are contracted with, laid as
/// [`lens`].
fn weight(lens: &[usize]) -> Vec<Vec<f64>> {
    let all = fd::direction(TAKEN.seed, lens.iter().sum());
    let mut rest = &all[..];
    lens.iter()
        .map(|&l| {
            let (head, tail) = rest.split_at(l);
            rest = tail;
            head.to_vec()
        })
        .collect()
}

/// ⟨weight, bars⟩ field by field.
fn terms(w: &[Vec<f64>], bars: &[Vec<f64>]) -> Vec<f64> {
    w.iter()
        .zip(bars)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y).sum())
        .collect()
}

fn largest(terms: &[f64]) -> f64 {
    terms.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// What one ket's call reads: the case, W̄ and the card's scratch.
struct Setup<'b> {
    budget: Budget<'b>,
    gpu: &'b GpuResources,
    c: Counts,
    at: Point,
    w: Vec<f64>,
    lens: Vec<usize>,
}

impl Setup<'_> {
    /// Ket `j`'s own walk of `class` at `p` with its bra at W̄, its report
    /// on and its matrices kept: the class energy, the held set, the
    /// matrices and the bars.
    fn walk(
        &self,
        (class, j): (Class, usize),
        p: &Point,
    ) -> (ClassEnergy, Held, DeviceBuf<f64>, Vec<Vec<f64>>) {
        let (budget, gpu, c) = (&self.budget, self.gpu, &self.c);
        let n = p.n;
        let card = OnCard::new(budget, gpu.stream(), c, p);
        let pairs = card.pairs(p);
        let bras: Vec<_> = (0..n)
            .filter(|&i| i != j)
            .map(|i| (&pairs[j * n + i], self.w[i * n + j]))
            .collect();
        let (dev, pinned) =
            couplings_hvp_scratch(class, c, Batch::Width(0), lwork(gpu, c), n - 1).unwrap();
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let mut info = budget.device::<i32>(0, 1);
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let len = matrices_len(class, c) + (n - 1) * transition_matrices_len(class, c);
        let mut mats = budget.device::<f64>(0, len.max(1));
        let ((own, held), bars) = with_bars(budget, gpu, &self.lens, |bars, pair, lambda| {
            let (own, _, held) = class_couplings_walk(
                gpu,
                class,
                c,
                &card.blocks,
                (&pairs[j * n + j], self.w[j * n + j]),
                &bras,
                (Batch::Width(0), FLOOR),
                None,
                bars,
                pair,
                (lambda, 0),
                (Some(&mut part_mut(&mut mats, 0, len)), true),
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap();
            (own, held)
        });
        (own, held, mats, bars)
    }

    /// Ket `j`'s product of `class` at the point along `d` with the
    /// rotation as `rotation` says, into zeroed bars.
    fn product(
        &self,
        (class, j): (Class, usize),
        d: &Point,
        rotation: Rotation,
    ) -> Result<Vec<Vec<f64>>> {
        let (budget, gpu, c, at) = (&self.budget, self.gpu, &self.c, &self.at);
        let n = at.n;
        let (_, held, mats, _) = self.walk((class, j), at);
        let card = OnCard::new(budget, gpu.stream(), c, at);
        let dot = OnCard::new(budget, gpu.stream(), c, d);
        let (pairs, dots) = (card.pairs(at), dot.pairs(d));
        let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
        let bras: Vec<_> = others
            .iter()
            .map(|&i| (&pairs[j * n + i], self.w[i * n + j]))
            .collect();
        let dot_bras: Vec<_> = others.iter().map(|&i| &dots[j * n + i]).collect();
        let (dev, pinned) =
            couplings_hvp_scratch(class, c, Batch::Width(0), lwork(gpu, c), n - 1).unwrap();
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let mut info = budget.device::<i32>(0, 1);
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let len = matrices_len(class, c) + (n - 1) * transition_matrices_len(class, c);
        let (status, bars) = with_bars(budget, gpu, &self.lens, |bars, pair, lambda| {
            class_couplings_hvp_at(
                gpu,
                class,
                c,
                &card.blocks,
                ((&pairs[j * n + j], self.w[j * n + j]), &bras),
                (&dot.blocks, &dots[j * n + j], &dot_bras),
                (Batch::Width(0), FLOOR, rotation),
                (&held, part(&mats, 0, len)),
                bars,
                pair,
                (lambda, 0),
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
        });
        status.map(|()| bars)
    }
}

fn key(class: Class, j: usize) -> String {
    format!("ket{j}/{class:?}")
}

/// Slow: `fb-steps`' `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_kets_product_with_its_bra_matches_the_difference_of_its_bars() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let lens = lens(&c, &at);
    let s = Setup {
        budget: ledger.budget("test"),
        gpu: &gpu,
        w: fd::direction(W_SEED, at.n * at.n),
        lens,
        c,
        at,
    };
    let w = weight(&s.lens);
    let dirs = TAKEN.directions.map(|seed| direction(seed, &s.at));
    let refused = s
        .product((Class::Sir, 0), &dirs[0], Rotation::Out)
        .unwrap_err();
    assert_eq!(refused.kind, ErrorKind::InvalidConfig, "{refused}");
    let mut worst = 0.0_f64;
    for j in 0..s.at.n {
        for class in SOLVED {
            let what = key(class, j);
            let reference = fd::read(TEST, &TAKEN, &what);
            let (e, _, _, bars) = s.walk((class, j), &s.at);
            let value: f64 = terms(&w, &bars).iter().sum();
            fd::guard(TEST, &reference, &[e.energy, value], GUARD);
            for (u, d) in dirs.iter().enumerate() {
                let got = terms(&w, &s.product((class, j), d, Rotation::In).unwrap());
                let sum: f64 = got.iter().sum();
                let diff = reference.difference[u][0];
                let (off, big) = ((sum - diff).abs(), largest(&got));
                worst = worst.max(off / big);
                eprintln!(
                    "{what} direction {u}: ⟨w, HVP d⟩ {sum:.12e}, difference {diff:.12e}, off \
                     {off:.1e} of the largest term {big:.1e}"
                );
                assert!(
                    off <= DIFFERENCE * big,
                    "{what} along direction {u} is {off:e} off the difference, past \
                     {DIFFERENCE:e} of {big:e}"
                );
            }
        }
    }
    eprintln!("the worst of every ket, class and direction: {worst:.1e} of its largest term");
}

/// The five-point differences of each ket's contracted bars along
/// `TAKEN`'s directions, per class, and the guard values (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed"); each
/// printed beside the difference at half the step and at a quarter, and
/// every class's dropped count asserted constant over the stencils.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let ledger = ledger();
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let lens = lens(&c, &at);
    let s = Setup {
        budget: ledger.budget("test"),
        gpu: &gpu,
        w: fd::direction(W_SEED, at.n * at.n),
        lens,
        c,
        at,
    };
    let w = weight(&s.lens);
    let h = TAKEN.h;
    let first = |f: &dyn Fn(f64) -> f64, h: f64| {
        (f(-2.0 * h) - 8.0 * f(-h) + 8.0 * f(h) - f(2.0 * h)) / (12.0 * h)
    };
    let mut cases = BTreeMap::new();
    for j in 0..s.at.n {
        for class in SOLVED {
            let (e, _, _, bars) = s.walk((class, j), &s.at);
            eprintln!(
                "{}: dropped {}, the largest dropped {:.2e} and the smallest kept {:.2e} of the \
                 largest",
                key(class, j),
                e.dropped,
                e.cut,
                e.kept
            );
            let mut difference = Vec::new();
            for seed in TAKEN.directions {
                let d = direction(seed, &s.at);
                let a = |t: f64| -> f64 {
                    let (got, _, _, bars) = s.walk((class, j), &s.at.moved(&d, t));
                    assert_eq!(got.dropped, e.dropped, "{class:?}'s kept rank moves");
                    terms(&w, &bars).iter().sum()
                };
                let (one, half, quarter) = (first(&a, h), first(&a, h / 2.0), first(&a, h / 4.0));
                eprintln!(
                    "{}: the difference {one:.12e}, at h / 2 {half:.12e}, at h / 4 {quarter:.12e}",
                    key(class, j)
                );
                difference.push(vec![one]);
            }
            cases.insert(
                key(class, j),
                fd::Case {
                    value: vec![e.energy, terms(&w, &bars).iter().sum()],
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}
