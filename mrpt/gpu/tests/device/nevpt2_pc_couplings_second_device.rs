//! `pc_second::class_couplings_second`, PC's second line tangent of a ket
//! with its bras (PC-QD), on `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished`
//! (three roots, so two bras a ket) at a seeded symmetric W̄ (tier 4).
//!
//! - **Check (a)**: per ket and per floor and class of `CASES`, Ë along
//!   the curve x + s ẋ + s²/2 ẍ with `Rotation::In`, every bar it adds
//!   (the shared fields', the orbital energies', the ket's own RDMs', each
//!   bra's transition dm1–dm3 and Λ) contracted with a fixed random unit
//!   weight, against the committed five-point central difference in s of
//!   `pc_hvp::class_couplings_hvp_at` at x(s) along x′(s) = ẋ + s ẍ, the
//!   kept span's rotation taken, contracted the same way
//!   (`tests/data/nevpt2_pc_couplings_second_device_fd.json`, the generator
//!   below), within 1e-7 of the contraction's largest term plus ε / kept of
//!   it, kept the class's least kept eigenvalue over its largest
//!   (`docs/nevpt2_cubic.md`, "The bars"). Two floors: `[hessian]
//!   pc_floor`'s default, 1e-10, where Sijr, Srsi and Srs drop no mode, and
//!   `RAISED`, 2e-3, where every class with a solve is taken and real
//!   modes drop beside the bras (ket 0's Srs and Sir, ket 1's Sijr, Srs,
//!   Sir and Sr, ket 2's Srs), so the kept span's rotation over every
//!   bra's rows is in the derivative. At 1e-10 Sij, Sir, Sr and Si drop
//!   null modes that the line lifts past the cut within 2⁻²⁰ (Sij's 15 to
//!   10 or 11), so no ladder keeps their rank. ẋ and ẍ are seeded random
//!   directions moving every input, the integrals, the `h1e_v`, the
//!   orbital energies, B and every pair's dm1, dm2, dm3, f3ca and f3ac, the
//!   RDM fields scaled by `RDM_SCALE`: along the unscaled ones ket 1's Sijr
//!   (kept 4.6e-6 of its largest at 1e-10) drops a mode within 2⁻¹² and its
//!   Srs (2.0e-6) meets an intruder. The class energy and the contracted
//!   first tangent at the point are the guard, the energy within 1e-12 and
//!   the tangent within that plus what the point's conditioning moves it by
//!   from one card to another (`fd::conditioned`, from two more calls of
//!   the function tested, along ẋ ± the weight), a control holding that a
//!   changed input is still caught. And
//!   `Rotation::Out` beside a bra is `InvalidConfig`.
//! - **The step**: the difference's truncation goes as `h⁴ Ë⁽³⁾ / 30` and
//!   its rounding as `ε κ |Ė| / h`, κ the solve's 1 / kept. The generator
//!   prints the difference from 2⁻¹³ to 2⁻²⁰, the ladder the step `TAKEN.h`
//!   = 2⁻¹⁸ was chosen from, and takes a case only where no rung moves the
//!   cut's dropped count or is refused. At 1e-10 ket 1's Srs, kept 2.0e-6,
//!   still falls as h⁴ to 2⁻¹⁸ (6.6e-8 of itself off at 2⁻¹⁷, 6e-10 at
//!   2⁻¹⁸); every other case is flat there to its rounding, within 5e-8 of
//!   itself.
//!
//! **Backend independence.** Every input, the golden arrays, the mixing
//! rotations, the directions, W̄ and the weight, is built on the host from
//! fixed seeds; the differenced quantity, the contracted bars, is a
//! gradient no eigenvector's phase or gauge moves.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;
use std::time::Instant;

use common::fd;
use common::qd_point::{OnCard, Point, RDMS, direction, ledger, load};
use fb_core::error_handling::{ErrorKind, Result};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, PartMut, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::pc::ClassEnergy;
use fb_mrpt::nevpt2::pc_adjoint::{
    Held, class_couplings_walk, matrices_len, transition_matrices_len,
};
use fb_mrpt::nevpt2::pc_hvp::{Rotation, class_couplings_hvp_at, couplings_hvp_scratch};
use fb_mrpt::nevpt2::pc_second::class_couplings_second;
use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;

use crate::common;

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
/// The raised floor, which drops real modes.
const RAISED: f64 = 2e-3;
/// The floors the generator walks.
const FLOORS: [f64; 2] = [FLOOR, RAISED];
/// ⟨weight, Ë⟩ against the difference, relative to the largest term,
/// before the kept span's ε / kept.
const BAR: f64 = 1e-7;
/// The guard: the class energy and the contracted first tangent at the
/// point, but for the point's conditioning.
const GUARD: f64 = 1e-12;
/// The seed of the guard's control.
const STALE_SEED: u64 = 7189;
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

/// The floors and classes check (a) takes at every ket, the generator's.
const CASES: [(f64, Class); 10] = [
    (FLOOR, Class::Sijr),
    (FLOOR, Class::Srsi),
    (FLOOR, Class::Srs),
    (RAISED, Class::Sijr),
    (RAISED, Class::Srsi),
    (RAISED, Class::Srs),
    (RAISED, Class::Sij),
    (RAISED, Class::Sir),
    (RAISED, Class::Sr),
    (RAISED, Class::Si),
];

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
    #[expect(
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
    fn walk(&self, (class, j, floor): (Class, usize, f64), p: &Point) -> Result<Base> {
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
                (Batch::Width(0), floor),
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

    /// Ket `j`'s first tangent of `class` at `p` along `d` over `b`, its
    /// walk at `p`, the kept span's rotation taken, into zeroed bars.
    fn product(
        &self,
        (class, j, floor): (Class, usize, f64),
        b: &Base,
        (p, d): (&Point, &Point),
    ) -> Result<Vec<Vec<f64>>> {
        let (budget, gpu, c) = (&self.budget, self.gpu, &self.c);
        let n = p.n;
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
                (Batch::Width(0), floor, Rotation::In),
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
    /// over `b`, its walk there, with the rotation as `rotation` says, into
    /// zeroed bars.
    fn second(
        &self,
        (class, j, floor): (Class, usize, f64),
        b: &Base,
        (u, a): (&Point, &Point),
        rotation: Rotation,
    ) -> Result<Vec<Vec<f64>>> {
        let (budget, gpu, c, at) = (&self.budget, self.gpu, &self.c, &self.at);
        let n = at.n;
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
                (Batch::Width(0), floor, rotation),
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

impl Setup<'_> {
    /// Ket `j`'s inputs of `p`, laid as [`lens`] end to end.
    fn laid(&self, j: usize, p: &Point) -> Vec<f64> {
        self.places(j)
            .iter()
            .flat_map(|&f| &p.fields[f])
            .chain(&p.b)
            .copied()
            .collect()
    }

    /// The point whose ket `j`'s inputs are `x`, [`Setup::laid`]'s, its
    /// others `rest`'s.
    fn placed(&self, j: usize, x: &[f64], rest: &Point) -> Point {
        let mut p = rest.clone();
        let mut at = 0;
        for f in self.places(j) {
            let len = p.fields[f].len();
            p.fields[f].copy_from_slice(&x[at..at + len]);
            at += len;
        }
        p.b.copy_from_slice(&x[at..]);
        p
    }

    /// The field of a [`Point`] each run of [`lens`] but Λ is, a bra's
    /// transition dm1, dm2 and dm3 one each.
    fn places(&self, j: usize) -> Vec<usize> {
        let bras = self.others(j);
        (0..5)
            .chain((0..RDMS.len()).map(|k| self.at.rdm(j, j, k)))
            .chain([5, 6])
            .chain(
                bras.iter()
                    .flat_map(|&i| (0..3).map(move |k| self.at.rdm(j, i, k))),
            )
            .collect()
    }
}

fn key(class: Class, j: usize, floor: f64) -> String {
    format!("{floor:e}/ket{j}/{class:?}")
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

/// Slow: every ket and class is two walks, two first tangents and three
/// second tangents;
/// `fb-steps`' `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_kets_second_tangent_with_its_bras_matches_the_difference_of_its_first() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let s = setup(&ledger, &gpu);
    let w = weight(&s.lens);
    let [u, a] = TAKEN.directions.map(|seed| line(seed, &s.at));
    let sir = (Class::Sir, 0, FLOOR);
    let refused = s
        .second(sir, &s.walk(sir, &s.at).unwrap(), (&u, &a), Rotation::Out)
        .unwrap_err();
    assert_eq!(refused.kind, ErrorKind::InvalidConfig, "{refused}");
    let straight = u.moved(&u, -1.0);
    let mut worst = 0.0_f64;
    for j in 0..s.at.n {
        let x = s.laid(j, &s.at);
        let toward = s.placed(j, &w.concat(), &straight);
        for (floor, class) in CASES {
            let what = key(class, j, floor);
            let reference = fd::read(TEST, &TAKEN, &what);
            let b = s.walk((class, j, floor), &s.at).unwrap();
            let contracted = |b: &Base, p: &Point| -> f64 {
                terms(&w, &s.product((class, j, floor), b, (p, &u)).unwrap())
                    .iter()
                    .sum()
            };
            let value = contracted(&b, &s.at);
            let [plus, minus] = [1.0, -1.0].map(|sign| {
                let line = u.moved(&toward, sign);
                s.second((class, j, floor), &b, (&line, &straight), Rotation::In)
                    .unwrap()
                    .concat()
            });
            let shares = fd::shares(&x, &plus, &minus);
            let bar = fd::conditioned(GUARD, &shares);
            let got = [b.energy.energy, value];
            let moved = fd::guard_each(TEST, &reference, &got, &[GUARD, bar]);
            eprintln!("{what}: the guard moved by {moved:.1e}, its bar {bar:.1e}");
            let stale = fd::Stale::new(STALE_SEED, &x, &shares, bar);
            let changed = s.placed(j, &stale.x, &s.at);
            stale.caught(
                &what,
                contracted(&s.walk((class, j, floor), &changed).unwrap(), &changed),
                value,
                reference.value[1],
            );
            let started = Instant::now();
            let got = terms(
                &w,
                &s.second((class, j, floor), &b, (&u, &a), Rotation::In)
                    .unwrap(),
            );
            let sum: f64 = got.iter().sum();
            let diff = reference.difference[0][0];
            let (off, big) = ((sum - diff).abs(), max_abs(&got));
            let bar = (BAR + f64::EPSILON / b.energy.kept) * big;
            worst = worst.max(off / bar);
            eprintln!(
                "{what}: dropped {}, kept {:.1e}, ⟨w, Ë⟩ {sum:.12e} in {:.2} s, difference \
                 {diff:.12e}, off {off:.1e} of the largest term {big:.1e}, {:.2} of its bar",
                b.energy.dropped,
                b.energy.kept,
                started.elapsed().as_secs_f64(),
                off / bar
            );
            assert!(
                off <= bar,
                "{what}: Ë is {off:e} off the difference of Ė, past its bar {bar:e}"
            );
        }
    }
    eprintln!("the worst of every case: {worst:.2} of its bar");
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
    for (floor, j, class) in FLOORS
        .iter()
        .flat_map(|&f| (0..s.at.n).flat_map(move |j| SOLVED.map(|c| (f, j, c))))
    {
        let what = key(class, j, floor);
        let b = s.walk((class, j, floor), &s.at).unwrap();
        let dropped = b.energy.dropped;
        eprintln!(
            "{what}: dropped {dropped}, the largest dropped {:.2e} and the smallest kept {:.2e} \
             of the largest",
            b.energy.cut, b.energy.kept
        );
        // Why not, where the cut's dropped count moves at x(t) or the
        // first tangent is refused (an intruder, a kept mode too thin).
        let tangent_at = |t: f64| -> std::result::Result<f64, String> {
            let p = s.at.moved(&u, t).moved(&a, 0.5 * t * t);
            let d = u.moved(&a, t);
            let walked = s.walk((class, j, floor), &p).map_err(|e| e.to_string())?;
            let moved = walked.energy.dropped;
            if moved != dropped {
                return Err(format!("the cut drops {moved} at s = {t:e}"));
            }
            let got = s
                .product((class, j, floor), &walked, (&p, &d))
                .map_err(|e| e.to_string())?;
            Ok(terms(&w, &got).iter().sum())
        };
        let started = Instant::now();
        let value = match tangent_at(0.0) {
            Ok(v) => v,
            Err(why) => {
                eprintln!("{what}: its first tangent is refused ({why}), so it is not taken");
                continue;
            }
        };
        eprintln!(
            "{what}: one first tangent in {:.2} s",
            started.elapsed().as_secs_f64()
        );
        let five = |h: f64| -> std::result::Result<f64, String> {
            let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
                .iter()
                .map(|t| tangent_at(t * h))
                .collect::<std::result::Result<_, _>>()?;
            Ok(FIRST_5.accumulate(h, |k| {
                [match k {
                    -2 => f[0],
                    -1 => f[1],
                    1 => f[2],
                    _ => f[3],
                }]
            })[0])
        };
        let ladder: Vec<_> = (13..=20).map(|e| five(0.5_f64.powi(e))).collect();
        for (e, d) in (13..=20).zip(&ladder) {
            match d {
                Ok(d) => eprintln!("{what}: the difference at 2^-{e} {d:.12e}"),
                Err(why) => eprintln!("{what}: at 2^-{e} the stencil is not taken: {why}"),
            }
        }
        if ladder.iter().any(std::result::Result::is_err) {
            eprintln!("{what}: its ladder moves the cut or is refused, so it is not taken");
            continue;
        }
        let difference = vec![vec![five(TAKEN.h).expect("the ladder keeps the cut")]];
        cases.insert(
            what,
            fd::Case {
                value: vec![b.energy.energy, value],
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
