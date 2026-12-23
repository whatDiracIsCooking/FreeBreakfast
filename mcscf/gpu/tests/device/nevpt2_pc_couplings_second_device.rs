//! `pc_second::class_couplings_second`, PC's second line tangent of a ket
//! with its bras (PC-QD), on `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished`
//! (three roots, so two bras a ket) at a seeded symmetric W̄ (tier 4).
//!
//! - **Check (a)**: per ket and per class whose cut drops no mode at
//!   `[hessian] pc_floor`'s default, 1e-10 (`CLASSES`: Sijr, Srsi and Srs;
//!   Sij, Sir, Sr and Si drop their structural null modes at this one-core
//!   point), Ë along the curve x + s ẋ + s²/2 ẍ, every bar it adds (the
//!   shared fields', the orbital energies', the ket's own RDMs', each bra's
//!   transition dm1–dm3 and Λ) contracted with a fixed random unit weight,
//!   against the committed five-point central difference in s of
//!   `pc_hvp::class_couplings_hvp_at` at x(s) along x′(s) = ẋ + s ẍ,
//!   contracted the same way
//!   (`tests/data/nevpt2_pc_couplings_second_device_fd.json`, the generator
//!   below), within 1e-7 of the contraction's largest term
//!   (`docs/nevpt2_cubic.md`, "The bars"). ẋ and ẍ are seeded random
//!   directions moving every input, the integrals, the `h1e_v`, the
//!   orbital energies, B and every pair's dm1, dm2, dm3, f3ca and f3ac, the
//!   RDM fields scaled by `RDM_SCALE`: along the unscaled ones ket 1's Sijr
//!   (kept 4.6e-6 of its largest) drops a mode within 2⁻¹² and its Srs
//!   (2.0e-6) meets an intruder. The class energy and the contracted first
//!   tangent at the point are the guard, within 1e-12. And `Rotation::Out`
//!   beside a bra is `InvalidConfig`.
//! - **The step**: the difference's truncation goes as `h⁴ Ë⁽³⁾ / 30` and
//!   its rounding as `ε κ |Ė| / h`, κ the solve's 1 / kept. The generator
//!   prints the difference from 2⁻¹³ to 2⁻²⁰, the ladder the step `TAKEN.h`
//!   = 2⁻¹⁸ was chosen from, and takes a case only where no rung drops a
//!   mode or meets an intruder. Ket 1's Srs, kept 2.0e-6, still falls as
//!   h⁴ to 2⁻¹⁸ (6.6e-8 of itself off at 2⁻¹⁷, 6e-10 at 2⁻¹⁸); the others
//!   are flat there to their rounding, ket 1's Sijr's the widest at 5e-8 of
//!   itself.
//!
//! **Backend independence.** Every input, the golden arrays, the mixing
//! rotations, the directions, W̄ and the weight, is built on the host from
//! fixed seeds; the differenced quantity, the contracted bars, is a
//! gradient no eigenvector's phase or gauge moves.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::time::Instant;

use common::fd;
use common::qd_point::{OnCard, Point, RDMS, direction, download, ledger, load, upload};
use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, PartMut, part, part_mut, syevd_lwork};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc::ClassEnergy;
use fb_mcscf::nevpt2::pc_adjoint::{
    Held, class_couplings_walk, matrices_len, transition_matrices_len,
};
use fb_mcscf::nevpt2::pc_hvp::{Rotation, class_couplings_hvp_at, couplings_hvp_scratch};
use fb_mcscf::nevpt2::pc_second::class_couplings_second;
use fb_mcscf::nevpt2::sc::{Batch, Class};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

const TEST: &str = "nevpt2_pc_couplings_second_device";
/// The case.
const CASE: &str = "h8_ring_sto3g_sa3_polished";
/// The step, the weight's seed and the seeds of ẋ and ẍ the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.814_697_265_625e-6,
    seed: 54_930,
    directions: [54_931, 54_932],
};
/// The scale of every pair's RDM fields along ẋ and ẍ: the class metrics
/// move slowly enough along it that a thin kept mode stays kept and no
/// intruder is met over the ladder.
const RDM_SCALE: f64 = 1.5625e-2;
/// W̄'s seed.
const W_SEED: u64 = 54_933;
/// The conditioning floor, `[hessian] pc_floor`'s default.
const FLOOR: f64 = 1e-10;
/// ⟨weight, Ë⟩ against the difference, relative to the largest term.
const BAR: f64 = 1e-7;
/// The guard: the class energy and the contracted first tangent at the
/// point.
const GUARD: f64 = 1e-12;
/// The classes with a solve, which the generator walks.
const SOLVED: [Class; 7] = [
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
    Class::Sr,
    Class::Si,
];

/// The classes whose cut drops no mode at `FLOOR` at every ket, the
/// generator's.
const CLASSES: [Class; 3] = [Class::Sijr, Class::Srsi, Class::Srs];

/// syevd's work at every order up to the largest PC basis.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// The seeded direction `seed` at `at`, every pair's RDM fields scaled by
/// [`RDM_SCALE`].
fn line(seed: u64, at: &Point) -> Point {
    let mut d = direction(seed, at);
    for i in 0..at.n {
        for j in 0..at.n {
            for k in 0..RDMS.len() {
                for x in &mut d.fields[at.rdm(i, j, k)] {
                    *x *= RDM_SCALE;
                }
            }
        }
    }
    d
}

/// W̄, seeded and symmetric.
fn w_bar(n: usize) -> Vec<f64> {
    let w = fd::direction(W_SEED, n * n);
    (0..n * n)
        .map(|k| 0.5 * (w[k] + w[(k % n) * n + k / n]))
        .collect()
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
        .map(|k| upload(budget, stream, &vec![0.0; lens[k].max(1)]))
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
        .map(|k| download(budget, stream, &part(&bufs[k], 0, lens[k])))
        .collect();
    out.push(e_core);
    out.push(e_virt);
    for k in [12, 13] {
        out.push(download(budget, stream, &part(&bufs[k - 2], 0, lens[k])));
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

/// What one ket's call reads: the case, W̄ and the card.
struct Setup<'b> {
    budget: Budget<'b>,
    gpu: &'b GpuResources,
    c: Counts,
    at: Point,
    w: Vec<f64>,
    lens: Vec<usize>,
}

/// A ket's base walk: its class energy, its held set, its matrices and
/// the scratch the tangents run in.
struct Base {
    energy: ClassEnergy,
    held: Held,
    mats: DeviceBuf<f64>,
    len: usize,
}

impl Setup<'_> {
    /// The other roots, ket `j`'s bras.
    fn others(&self, j: usize) -> Vec<usize> {
        (0..self.at.n).filter(|&i| i != j).collect()
    }

    /// [`couplings_hvp_scratch`]'s device and host ends at two bras.
    #[allow(
        clippy::type_complexity,
        reason = "the scratch's device and host ends and the flag's, as the walks take them"
    )]
    fn scratch(
        &self,
        class: Class,
    ) -> (
        DeviceBuf<f64>,
        Option<fb_core_gpu::budget::PinnedBuf<f64>>,
        DeviceBuf<i32>,
        Option<fb_core_gpu::budget::PinnedBuf<i32>>,
    ) {
        let (budget, gpu, c) = (&self.budget, self.gpu, &self.c);
        let (dev, pinned) =
            couplings_hvp_scratch(class, c, Batch::Width(0), lwork(gpu, c), self.at.n - 1).unwrap();
        (
            budget.device::<f64>(0, dev.max(1)),
            Some(budget.pinned::<f64>(0, pinned.max(1))),
            budget.device::<i32>(0, 1),
            Some(budget.pinned::<i32>(0, 1)),
        )
    }

    /// Ket `j`'s own walk of `class` at `p` with its bras at W̄, its report
    /// on and its matrices kept.
    fn walk(&self, (class, j): (Class, usize), p: &Point) -> Result<Base> {
        let (budget, gpu, c) = (&self.budget, self.gpu, &self.c);
        let n = p.n;
        let card = OnCard::new(budget, gpu.stream(), c, p);
        let pairs = card.pairs(p);
        let bras: Vec<_> = self
            .others(j)
            .into_iter()
            .map(|i| (&pairs[j * n + i], self.w[i * n + j]))
            .collect();
        let (mut work, mut host, mut info, mut host_info) = self.scratch(class);
        let len = matrices_len(class, c) + (n - 1) * transition_matrices_len(class, c);
        let mut mats = budget.device::<f64>(0, len.max(1));
        let (walked, _) = with_bars(budget, gpu, &self.lens, |bars, pair, lambda| {
            class_couplings_walk(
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
        });
        let (energy, _, held) = walked?;
        Ok(Base {
            energy,
            held,
            mats,
            len,
        })
    }

    /// Ket `j`'s first tangent of `class` at `p` along `d`, the kept span's
    /// rotation taken, into zeroed bars.
    fn product(
        &self,
        (class, j): (Class, usize),
        (p, d): (&Point, &Point),
    ) -> Result<Vec<Vec<f64>>> {
        let (budget, gpu, c) = (&self.budget, self.gpu, &self.c);
        let n = p.n;
        let b = self.walk((class, j), p)?;
        let card = OnCard::new(budget, gpu.stream(), c, p);
        let dot = OnCard::new(budget, gpu.stream(), c, d);
        let (pairs, dots) = (card.pairs(p), dot.pairs(d));
        let others = self.others(j);
        let bras: Vec<_> = others
            .iter()
            .map(|&i| (&pairs[j * n + i], self.w[i * n + j]))
            .collect();
        let dot_bras: Vec<_> = others.iter().map(|&i| &dots[j * n + i]).collect();
        let (mut work, mut host, mut info, mut host_info) = self.scratch(class);
        let (status, bars) = with_bars(budget, gpu, &self.lens, |bars, pair, lambda| {
            class_couplings_hvp_at(
                gpu,
                class,
                c,
                &card.blocks,
                ((&pairs[j * n + j], self.w[j * n + j]), &bras),
                (&dot.blocks, &dots[j * n + j], &dot_bras),
                (Batch::Width(0), FLOOR, Rotation::In),
                (&b.held, part(&b.mats, 0, b.len)),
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

    /// Ket `j`'s second line tangent of `class` at the point along (ẋ, ẍ)
    /// with the rotation as `rotation` says, into zeroed bars.
    fn second(
        &self,
        (class, j): (Class, usize),
        (u, a): (&Point, &Point),
        rotation: Rotation,
    ) -> Result<Vec<Vec<f64>>> {
        let (budget, gpu, c, at) = (&self.budget, self.gpu, &self.c, &self.at);
        let n = at.n;
        let b = self.walk((class, j), at)?;
        let card = OnCard::new(budget, gpu.stream(), c, at);
        let (first, second) = (
            OnCard::new(budget, gpu.stream(), c, u),
            OnCard::new(budget, gpu.stream(), c, a),
        );
        let (pairs, us, as_) = (card.pairs(at), first.pairs(u), second.pairs(a));
        let others = self.others(j);
        let bras: Vec<_> = others
            .iter()
            .map(|&i| (&pairs[j * n + i], self.w[i * n + j]))
            .collect();
        let u_bras: Vec<_> = others.iter().map(|&i| &us[j * n + i]).collect();
        let a_bras: Vec<_> = others.iter().map(|&i| &as_[j * n + i]).collect();
        let (mut work, mut host, mut info, mut host_info) = self.scratch(class);
        let (status, bars) = with_bars(budget, gpu, &self.lens, |bars, pair, lambda| {
            class_couplings_second(
                gpu,
                class,
                c,
                &card.blocks,
                ((&pairs[j * n + j], self.w[j * n + j]), &bras),
                (
                    (&first.blocks, &us[j * n + j], &u_bras),
                    (&second.blocks, &as_[j * n + j], &a_bras),
                ),
                (Batch::Width(0), FLOOR, rotation),
                (&b.held, part(&b.mats, 0, b.len)),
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

/// The case's setup on `gpu`.
fn setup<'b>(ledger: &'b fb_core_gpu::budget::Ledger, gpu: &'b GpuResources) -> Setup<'b> {
    let (c, at) = load(CASE);
    Setup {
        budget: ledger.budget("test"),
        gpu,
        w: w_bar(at.n),
        lens: lens(&c, &at),
        c,
        at,
    }
}

/// Slow: every ket and class is nineteen fixed walks;
/// `fb-steps`' `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_kets_second_tangent_with_its_bras_matches_the_difference_of_its_first() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let s = setup(&ledger, &gpu);
    let w = weight(&s.lens);
    let [u, a] = TAKEN.directions.map(|seed| line(seed, &s.at));
    let refused = s
        .second((Class::Sir, 0), (&u, &a), Rotation::Out)
        .unwrap_err();
    assert_eq!(refused.kind, ErrorKind::InvalidConfig, "{refused}");
    let mut worst = 0.0_f64;
    for j in 0..s.at.n {
        for class in CLASSES {
            let what = key(class, j);
            let reference = fd::read(TEST, &TAKEN, &what);
            let b = s.walk((class, j), &s.at).unwrap();
            assert_eq!(b.energy.dropped, 0, "{what}: the cut drops no mode");
            let value: f64 = terms(&w, &s.product((class, j), (&s.at, &u)).unwrap())
                .iter()
                .sum();
            fd::guard(TEST, &reference, &[b.energy.energy, value], GUARD);
            let started = Instant::now();
            let got = terms(&w, &s.second((class, j), (&u, &a), Rotation::In).unwrap());
            let sum: f64 = got.iter().sum();
            let diff = reference.difference[0][0];
            let (off, big) = ((sum - diff).abs(), largest(&got));
            worst = worst.max(off / big);
            eprintln!(
                "{what}: ⟨w, Ë⟩ {sum:.12e} in {:.2} s, difference {diff:.12e}, off {off:.1e} of the \
                 largest term {big:.1e}",
                started.elapsed().as_secs_f64()
            );
            assert!(
                off <= BAR * big,
                "{what}: Ë is {off:e} off the difference of Ė, past {BAR:e} of {big:e}"
            );
        }
    }
    eprintln!("the worst of every ket and class: {worst:.1e} of its largest term");
}

/// Check (a)'s five-point differences of each ket's contracted first
/// tangent along the curve, per class, with the class energy and the
/// contracted tangent at the point their guard (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed"); each
/// printed beside its ladder, which the step was chosen by, and every
/// class's dropped count asserted zero over the stencils.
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
    let s = setup(&ledger, &gpu);
    let w = weight(&s.lens);
    let [u, a] = TAKEN.directions.map(|seed| line(seed, &s.at));
    let mut cases = BTreeMap::new();
    for j in 0..s.at.n {
        for class in SOLVED {
            let what = key(class, j);
            let b = s.walk((class, j), &s.at).unwrap();
            eprintln!(
                "{what}: dropped {}, the largest dropped {:.2e} and the smallest kept {:.2e} of \
                 the largest",
                b.energy.dropped, b.energy.cut, b.energy.kept
            );
            if b.energy.dropped > 0 {
                eprintln!("{what}: its cut drops a mode, so it is not taken");
                continue;
            }
            // None where the cut drops a mode at x(t).
            let tangent_at = |t: f64| -> Option<f64> {
                let p = s.at.moved(&u, t).moved(&a, 0.5 * t * t);
                let d = u.moved(&a, t);
                if s.walk((class, j), &p).ok()?.energy.dropped > 0 {
                    return None;
                }
                let got = s.product((class, j), (&p, &d)).ok()?;
                Some(terms(&w, &got).iter().sum())
            };
            let started = Instant::now();
            let value = tangent_at(0.0).expect("the point drops no mode");
            eprintln!(
                "{what}: one first tangent in {:.2} s",
                started.elapsed().as_secs_f64()
            );
            let five = |h: f64| -> Option<f64> {
                let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
                    .iter()
                    .map(|t| tangent_at(t * h))
                    .collect::<Option<_>>()?;
                Some((f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * h))
            };
            let ladder: Vec<Option<f64>> = (13..=20).map(|e| five(0.5_f64.powi(e))).collect();
            for (e, d) in (13..=20).zip(&ladder) {
                match d {
                    Some(d) => eprintln!("{what}: the difference at 2^-{e} {d:.12e}"),
                    None => {
                        eprintln!("{what}: at 2^-{e} the stencil drops a mode or meets an intruder")
                    }
                }
            }
            if ladder.iter().any(Option::is_none) {
                eprintln!(
                    "{what}: its ladder drops a mode or meets an intruder, so it is not taken"
                );
                continue;
            }
            let difference = vec![vec![five(TAKEN.h).expect("the ladder drops no mode")]];
            cases.insert(
                what,
                fd::Case {
                    value: vec![b.energy.energy, value],
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}
