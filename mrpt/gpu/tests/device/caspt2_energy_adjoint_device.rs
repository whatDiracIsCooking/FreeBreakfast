//! `fb_mrpt::caspt2::adjoint::energy_adjoint` on GPU 0 (tier 4;
//! `docs/caspt2_gradient.md`, "The adjoint's operands", "f̄, z^c and Φ"),
//! over the oracle's `(h, B)` and CI vectors in random orbitals, the core
//! and the virtuals turned off the canonical point.
//!
//! Along a seeded direction of unit norm in h, in B and in c,
//! ⟨bars, direction⟩ with Φ's own added, by `nevpt2::zc::adjoint` at z = f̄,
//! against the five-point difference of `energy`, within 1e-7 of the
//! largest term (`docs/caspt2_gradient.md`, "The bars"): of E2, and of
//! `w E2(y) + s̄·y` at a seeded s̄. All-electron at no shift and at each,
//! and with the first core orbital frozen, after the turn a mixture of the
//! core, whose rows of f̄ are zero.
//!
//! - **s̄ stands for a functional of the first-order function**, so at a
//!   displaced point y is taken in the point's own bases,
//!   `x = (U_tᵀ S_t U)⁻¹ y_t` a tuple.
//! - **c moves among the unit vectors of its spin** (`directions`): off
//!   them the energy is not smooth.
//! - **The step** is h = 2⁻¹². A normalized function turns with c over
//!   √σ, σ its metric eigenvalue, 7.6e-6 at the least here, so the
//!   stencil's error goes as (h / √σ)⁴: of s̄·y along c it is 1.1e-6 at
//!   2⁻¹⁰ and 16 times less at each halving. The solves stop at 1e-13,
//!   whose rounding over h is 1e-9.
//!
//! A function these cases drop is zero as a wavefunction. **Where the cut
//! drops one that is not**, the kept span turns: the CAS(4,4) again, its
//! metrics' cut raised to [`FLOOR`] of their largest eigenvalue. Every
//! spectrum has a gap there, from 8.1e-3 at the most to 0.0999 at the
//! least, so no step crosses the cut. These take a third functional,
//! `w E2 + b·(U y)` at a seeded b held over the raw functions, whose
//! s̄ = Uᵀ b turns with the bases as a multistate coupling's does. b has no
//! row on a function that is zero, as no matrix element with one has.

#![expect(clippy::disallowed_macros, reason = "a test's host arrays")]

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::stencil::FIRST_5;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, Kind, Layout as Scratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_mrpt::caspt2::adjoint::{
    Built, Ends, EnergyBars, Forward, Functional, Point, Seed, energy, energy_adjoint,
};
use fb_mrpt::caspt2::classes::{block_scratch, class_block};
use fb_mrpt::caspt2::{Options, Shift, Solution, Solved};
use fb_mrpt::class::Class;
use fb_mrpt::integrals::TILE_BYTES;
use fb_mrpt::nevpt2::adjoint::Functional as Orbitals;
use fb_mrpt::nevpt2::zc;

use crate::caspt2_adjoint_device::at_raw;
use crate::caspt2_fixture::{Case, Raw, core_and_virtual_turn, device, ledger, read, runs};
use crate::nevpt2_pc_lift_device::excited;

/// The bars against the difference, of the largest term.
const DIFFERENCE: f64 = 1e-7;
/// Every solve's stop.
const RESIDUAL: f64 = 1e-13;
/// The step along a direction of unit norm.
const STEP: f64 = 1.0 / 4096.0;
/// w beside an outside seed.
const WEIGHT: f64 = 0.6;

/// The metrics' cut where it drops functions that are not zero, relative to
/// each one's largest eigenvalue.
const FLOOR: f64 = 0.03;

/// `a · b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `x` at unit norm.
fn unit(mut x: Vec<f64>) -> Vec<f64> {
    let norm = dot(&x, &x).sqrt();
    x.iter_mut().for_each(|x| *x /= norm);
    x
}

/// `raw` moved by `t` along `d`'s h (0), B (1) or c (2), c back at unit
/// norm.
fn moved(raw: &Raw, d: &[Vec<f64>; 3], which: usize, t: f64) -> Raw {
    let mut out = raw.root(0);
    let onto = [&mut out.h, &mut out.b, &mut out.ci];
    for (x, d) in onto
        .into_iter()
        .nth(which)
        .unwrap()
        .iter_mut()
        .zip(&d[which])
    {
        *x += t * d;
    }
    out.ci = unit(out.ci);
    out
}

/// A solved state with its arrays on the card, handed to `then`.
fn forward<T>(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    f: &Functional,
    point: &Point<'_>,
    floor: f64,
    then: impl FnOnce(&Built<'_>, &Solution) -> T,
) -> T {
    let n_det = point.vectors.len();
    let (len, pinned) = (f.energy_scratch(n_det, n_det, |k| gpu.syevd_lwork(k))).unwrap();
    let mut arrays = budget.device::<f64>(0, f.arrays_len());
    let ends = Ends {
        host: &mut Some(budget.pinned::<f64>(0, pinned)),
        host_info: &mut Some(budget.pinned::<i32>(0, 1)),
        scratch: &mut budget.device::<f64>(0, len),
        info: &mut budget.device::<i32>(0, 1),
    };
    let (solution, built) = energy(gpu, f, point, &options(floor), &mut arrays, ends).unwrap();
    then(&built, &solution)
}

/// What a case solves at: its shift, and the metrics' floor.
#[derive(Clone, Copy)]
struct Level {
    shift: Shift,
    floor: f64,
}

/// Every solve's options, at the metrics' `floor`.
fn options(floor: f64) -> Options {
    Options {
        tolerance: RESIDUAL,
        floor,
        ..Options::default()
    }
}

/// `solved`'s share of `x` over PC's tuples, `m` a tuple.
fn per_tuple(solved: &Solved, x: &[f64]) -> Vec<f64> {
    let own = &x[solved.at..solved.at + solved.len];
    match &solved.paired {
        Some(pm) => {
            let plus = pm.pairs(0) * pm.lambda[0].len();
            pm.to_tuples([&own[..plus], &own[plus..]])
        }
        None => own.to_vec(),
    }
}

/// A linear functional of the first-order function: each class's U at the
/// base point and a seed over its tuples.
struct Outside {
    classes: Vec<(Vec<f64>, Vec<f64>)>,
}

/// A linear functional b·(U y) of the raw functions' coefficients, each
/// class's b, `d` a tuple; Sijrs's over its amplitudes.
struct Turning(Vec<Vec<f64>>);

/// `aᵀ b`, `a` `d × m` and `b` `d × t` column-major, so `m × t`.
fn against(d: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    (b.chunks(d))
        .flat_map(|b| a.chunks(d).map(move |a| dot(a, b)))
        .collect()
}

/// A class's U, one element for Sijrs, which has none.
fn modes(solved: &Solved) -> &[f64] {
    match solved.class {
        Class::Sijrs => &[1.0],
        _ => &solved.u,
    }
}

impl Turning {
    /// Seeded over `solution`'s raw functions, s̄ over its coordinates and
    /// `V_nᵀ b yᵀ` over each span's dropped modes.
    fn seeded(solution: &Solution, n: usize) -> (Self, Vec<f64>, Vec<f64>) {
        let mut seeded = Seeded::splitmix64(7257);
        let (mut bar, mut dropped) = (Vec::new(), Vec::new());
        let of = (solution.classes.iter())
            .map(|s| {
                let d = functions(s.class, n);
                let (u, y) = (modes(s), per_tuple(s, &solution.amplitudes));
                let m = u.len() / d;
                let mut of: Vec<f64> = (seeded.uniform(y.len() / m * d).iter())
                    .map(|x| 0.1 * x)
                    .collect();
                if let Some(span) = &s.span {
                    // Off the null modes: V Vᵀ b.
                    let rows = against(d, &span.v, &of);
                    of = (rows.chunks(span.sigma.len()))
                        .flat_map(|row| {
                            (0..d).map(move |x| {
                                let v = span.v.iter().skip(x).step_by(d);
                                v.zip(row).map(|(v, r)| v * r).sum()
                            })
                        })
                        .collect();
                }
                let over = against(d, u, &of);
                match &s.paired {
                    Some(pm) => bar.extend(pm.to_pm(&over).concat()),
                    None => bar.extend(&over),
                }
                if let Some(span) = &s.span {
                    let k = span.dropped;
                    let rows = against(d, &span.v[..k * d], &of);
                    dropped.extend((0..k * m).map(|at| {
                        let pairs = rows.chunks(k).zip(y.chunks(m));
                        pairs.map(|(r, y)| r[at % k] * y[at / k]).sum::<f64>()
                    }));
                }
                of
            })
            .collect();
        (Self(of), bar, dropped)
    }

    /// Its value at `solution`.
    fn value(&self, solution: &Solution, n: usize) -> f64 {
        let term = |(s, of): (&Solved, &Vec<f64>)| {
            let over = against(functions(s.class, n), modes(s), of);
            dot(&over, &per_tuple(s, &solution.amplitudes))
        };
        solution.classes.iter().zip(&self.0).map(term).sum()
    }
}

/// The functions of `class` a tuple, over `n` active orbitals.
fn functions(class: Class, n: usize) -> usize {
    match class {
        Class::Sijrs => 1,
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sir => 2 * n * n,
        _ => n.pow(3),
    }
}

impl Outside {
    /// Seeded over `solution`'s tuples, and s̄ over its coordinates.
    fn seeded(solution: &Solution) -> (Self, Vec<f64>) {
        let mut seeded = Seeded::splitmix64(7255);
        let mut bar = Vec::new();
        let classes = (solution.classes.iter())
            .map(|s| {
                let len = per_tuple(s, &solution.amplitudes).len();
                let of: Vec<f64> = seeded.uniform(len).iter().map(|x| 0.1 * x).collect();
                match &s.paired {
                    Some(pm) => bar.extend(pm.to_pm(&of).concat()),
                    None => bar.extend(&of),
                }
                (s.u.clone(), of)
            })
            .collect();
        (Self { classes }, bar)
    }

    /// Its value at `solution`, whose metrics `built` holds.
    fn value(
        &self,
        budget: &Budget<'_>,
        gpu: &GpuResources,
        built: &Built<'_>,
        solution: &Solution,
    ) -> f64 {
        let inputs = built.inputs();
        let c = inputs.space.counts;
        let mut host = Some(budget.pinned::<f64>(0, inputs.space.n_mo().pow(2)));
        let mut sum = 0.0;
        for (s, (u, seed)) in solution.classes.iter().zip(&self.classes) {
            let mut y = per_tuple(s, &solution.amplitudes);
            if s.class != Class::Sijrs && s.len > 0 {
                let d = functions(s.class, c.act);
                let m = u.len() / d;
                assert_eq!(s.u.len(), u.len(), "{:?} keeps its modes", s.class);
                let mut block = budget.device::<f64>(0, d * d);
                let mut a = budget.device::<f64>(0, d * d);
                let mut work = budget.device::<f64>(0, block_scratch(s.class, &c).unwrap());
                class_block(
                    gpu, s.class, &inputs, &mut host, &mut block, &mut a, &mut work,
                )
                .unwrap();
                let metric = read(budget, gpu.stream(), &block);
                let half: Vec<f64> = (0..d * m)
                    .map(|xl| {
                        let column = &u[(xl % m) * d..(xl % m + 1) * d];
                        dot(&metric[(xl / m) * d..(xl / m + 1) * d], column)
                    })
                    .collect();
                let mut k: Vec<f64> = (0..m * m)
                    .map(|kl| {
                        (0..d)
                            .map(|x| s.u[(kl / m) * d + x] * half[x * m + kl % m])
                            .sum()
                    })
                    .collect();
                eliminate(&mut k, m, &mut y);
            }
            sum += dot(&y, seed);
        }
        sum
    }
}

/// Each `m` of `y` to `k⁻¹ y`, `k` `m × m` row-major and near orthogonal,
/// by elimination with row exchanges.
fn eliminate(k: &mut [f64], m: usize, y: &mut [f64]) {
    for c in 0..m {
        let p = (c..m)
            .max_by(|&a, &b| k[a * m + c].abs().total_cmp(&k[b * m + c].abs()))
            .unwrap();
        (0..m).for_each(|j| k.swap(c * m + j, p * m + j));
        y.chunks_mut(m).for_each(|y| y.swap(c, p));
        for i in (0..m).filter(|&i| i != c) {
            let f = k[i * m + c] / k[c * m + c];
            for j in 0..m {
                k[i * m + j] -= f * k[c * m + j];
            }
            y.chunks_mut(m).for_each(|y| y[i] -= f * y[c]);
        }
    }
    for y in y.chunks_mut(m) {
        (0..m).for_each(|c| y[c] /= k[c * m + c]);
    }
}

/// A functional's bars on h, B and c, Φ's among them, and its f̄.
struct Got {
    bars: [Vec<f64>; 3],
    fock: Vec<f64>,
}

/// Where the bars are taken, and what Φ's adjoint runs over.
struct Held<'a> {
    budget: &'a Budget<'a>,
    gpu: &'a GpuResources,
    f: &'a Functional,
    electrons: usize,
    floor: f64,
    state: Forward<'a>,
}

impl Held<'_> {
    /// `seed`'s bars, Φ's at z = f̄ added over `sigma`, `spans`' own lengths
    /// in `phi`.
    fn bars(&self, seed: &Seed<'_>, sigma: &mut Sigma<'_>, phi: [usize; 3]) -> Got {
        let (budget, gpu, at) = (self.budget, self.gpu, self.state.at);
        let (stream, n_det) = (gpu.stream(), at.vectors.len());
        let zeros = |len: usize| device(budget, stream, &vec![0.0; len]);
        let (mm, all) = (at.h.len(), at.b.len());
        let (mut h, mut lambda, mut fock) = (zeros(mm), zeros(all), zeros(mm));
        let mut vector = zeros(n_det);
        let (len, pinned) = self.f.energy_adjoint_scratch(n_det, n_det).unwrap();
        let mut onto = EnergyBars {
            h: part_mut(&mut h, 0, mm),
            lambda: part_mut(&mut lambda, 0, all),
            fock: part_mut(&mut fock, 0, mm),
            vector: part_mut(&mut vector, 0, n_det),
        };
        let got = energy_adjoint(
            gpu,
            &self.state,
            seed,
            &options(self.floor),
            &mut onto,
            &mut Some(budget.pinned::<f64>(0, pinned)),
            &mut budget.device::<f64>(0, len),
        )
        .unwrap();
        println!(
            "{:?}: residuals {:.1e} and {:.1e}, {} sweeps, dropped {:?}",
            self.f.shift,
            self.state.solution.residual,
            got.multipliers.residual,
            got.multipliers.iterations,
            got.dropped
        );
        assert_eq!(
            got.multipliers.iterations == 0,
            self.f.shift == Shift::None && seed.outside.is_none(),
            "a solve where one is owed, and only there"
        );

        let counts = self.f.space.counts;
        let orbitals = Orbitals {
            counts,
            frozen: self.f.space.frozen,
            electrons: self.electrons,
            tile_bytes: TILE_BYTES,
        };
        let [len, pinned, host_work] = phi;
        zc::adjoint(
            gpu,
            &orbitals,
            (at.h, at.b),
            (sigma, (at.alpha, at.beta)),
            (&[1.0], at.vectors),
            part(&fock, 0, mm),
            (
                &mut h,
                &mut lambda,
                &mut vector,
                &mut zeros(counts.act.pow(2)),
            ),
            (
                &mut Some(budget.pinned::<f64>(0, pinned)),
                &mut vec![0.0; host_work],
            ),
            &mut budget.device::<f64>(0, len),
        )
        .unwrap();
        let [h, lambda, vector, fock] =
            [&h, &lambda, &vector, &fock].map(|d| read(budget, stream, d));
        Got {
            bars: [h, lambda, vector],
            fock,
        }
    }
}

/// The bars at `raw` of E2 and of a seeded functional beside it, with a
/// span of a turning one's too, and those functionals.
fn reversed(gpu: &GpuResources, raw: &Raw, at: Level) -> (Vec<Got>, Outside, Turning) {
    let ledger = ledger();
    let budget = &ledger.budget("t");
    let sets = strings_of(raw);
    let mut tables = Scratch::new();
    let spans = SigmaSpans::new(&mut tables, &sets[0], &sets[1]).unwrap();
    let held = crate::caspt2_fixture::ledger();
    held.budget("tables")
        .scratch(0, Kind::Device, tables.bytes());
    held.finish(&["tables"], &[vec![]]).unwrap();
    let lease = held.lease("tables");
    let electrons = raw.electrons.0 + raw.electrons.1;
    let orbitals = Orbitals {
        counts: raw.space.counts,
        frozen: raw.space.frozen,
        electrons,
        tile_bytes: TILE_BYTES,
    };
    let phi = zc::adjoint_scratch(&orbitals, 1, &spans).into();
    let mut sigma = spans.carve(&lease, 0);
    at_raw(budget, gpu, raw, at.shift, |f, point| {
        forward(budget, gpu, f, point, at.floor, |built, solution| {
            let turning = solution.classes.iter().filter(|s| s.span.is_some());
            assert_eq!(
                turning.count(),
                if at.floor > 0.0 { 7 } else { 0 },
                "the floor drops a mode that is not null of every class but Sijrs, PC's cut none"
            );
            let (outside, bar) = Outside::seeded(solution);
            let held = Held {
                budget,
                gpu,
                f,
                electrons,
                floor: at.floor,
                state: Forward {
                    at: point,
                    built,
                    solution,
                },
            };
            let seeded = Seed {
                weight: WEIGHT,
                outside: Some(&bar),
                dropped: None,
            };
            let (turning, bar, dropped) = Turning::seeded(solution, raw.space.counts.act);
            let turned = Seed {
                weight: WEIGHT,
                outside: Some(&bar),
                dropped: Some(&dropped),
            };
            let seeds = [Seed::default(), seeded, turned];
            let owed = if at.floor > 0.0 { 3 } else { 2 };
            let got = (seeds[..owed].iter())
                .map(|seed| held.bars(seed, &mut sigma, phi))
                .collect();
            (got, outside, turning)
        })
    })
}

/// E2 at `raw`, and each functional of `beside` beside w E2.
fn values(
    gpu: &GpuResources,
    raw: &Raw,
    at: Level,
    outside: &Outside,
    turning: &Turning,
) -> [f64; 3] {
    let ledger = ledger();
    let budget = &ledger.budget("t");
    at_raw(budget, gpu, raw, at.shift, |f, point| {
        forward(budget, gpu, f, point, at.floor, |built, solution| {
            let held = outside.value(budget, gpu, built, solution);
            let turned = turning.value(solution, raw.space.counts.act);
            let e2 = solution.e2;
            [e2, WEIGHT * e2 + held, WEIGHT * e2 + turned]
        })
    })
}

/// `raw`'s active string sets.
fn strings_of(raw: &Raw) -> [StringSet; 2] {
    [raw.electrons.0, raw.electrons.1].map(|k| StringSet::new(raw.space.counts.act, k).unwrap())
}

/// A direction of unit norm in h, B and c each, the first two symmetric.
///
/// A state is a unit vector of one spin. Off either a function that is zero
/// gains a norm and the basis a mode, so c's direction is `(K₁ K₂ + K₃) c`,
/// each K spin-free, less its share of c.
fn directions(raw: &Raw) -> [Vec<f64>; 3] {
    let (m, q, n) = (raw.space.n_mo(), raw.space.counts.aux, raw.space.counts.act);
    let mut seeded = Seeded::splitmix64(7255);
    let h = seeded.symmetric(m);
    let mut b = vec![0.0; raw.b.len()];
    for at in 0..q {
        for (k, x) in seeded.symmetric(m).into_iter().enumerate() {
            b[k * q + at] = x;
        }
    }
    let sets = strings_of(raw);
    let mut apply = |c: &[f64]| excited((&sets[0], &sets[1]), n, &seeded.uniform(n * n), c);
    let once = apply(&raw.ci);
    let twice = apply(&once);
    let mut c = apply(&raw.ci);
    c.iter_mut().zip(&twice).for_each(|(c, t)| *c += t);
    let along_c = dot(&c, &raw.ci) / dot(&raw.ci, &raw.ci);
    (c.iter_mut().zip(&raw.ci)).for_each(|(d, c)| *d -= along_c * c);
    [h, b, c].map(unit)
}

/// The bars of `name`, `frozen` of its core orbitals frozen, at the shift
/// `key` against the difference, E2's and each seeded functional's.
fn are_the_derivative(name: &'static str, frozen: usize, key: &str, floor: f64) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    fb_ci::check_library().unwrap();
    let case = Case::read(name);
    let mut raw = Raw::of(&case);
    raw.space.counts.core -= frozen;
    raw.space.frozen += frozen;
    let raw = raw.turned(&core_and_virtual_turn(&raw.space, 7241));
    let along = directions(&raw);
    let (_, shift, _) = (runs(&case.record).into_iter())
        .find(|(k, ..)| *k == key)
        .unwrap();
    let (got, outside, turning) = reversed(&gpu, &raw, Level { shift, floor });
    let m = raw.space.n_mo();
    for got in &got {
        for (pq, x) in got.fock.iter().enumerate() {
            let (p, q) = (pq / m, pq % m);
            assert!(
                p.min(q) >= frozen || *x == 0.0,
                "{name} {key}: f̄'s frozen rows"
            );
            assert_eq!(*x, got.fock[q * m + p], "{name} {key}: f̄ is symmetric");
        }
    }
    let terms: Vec<_> = (got.iter())
        .map(|got| [0, 1, 2].map(|k| dot(&got.bars[k], &along[k])))
        .collect();
    for (which, what) in ["h", "B", "c"].into_iter().enumerate() {
        let want = FIRST_5.accumulate(STEP, |k| {
            let there = moved(&raw, &along, which, f64::from(k) * STEP);
            values(&gpu, &there, Level { shift, floor }, &outside, &turning)
        });
        for (of, (terms, want)) in ["E2", "w E2 + s̄·y", "w E2 + b·(U y)"]
            .iter()
            .zip(terms.iter().zip(&want))
        {
            let largest = terms.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
            let miss = (terms[which] - want).abs() / largest;
            println!(
                "{name} {key} {of}: along {what} {:.6e}, {miss:.1e}",
                terms[which]
            );
            assert!(
                miss <= DIFFERENCE,
                "{name} {key} {of}: along {what} {} is off the difference {want} by {miss:e}",
                terms[which]
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_and_phi_are_the_derivative_unshifted() {
    are_the_derivative("h2o_631g_cas22_random", 0, "none", 0.0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_and_phi_are_the_derivative_at_a_real_shift() {
    are_the_derivative("h2o_631g_cas22_random", 0, "real", 0.0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_and_phi_are_the_derivative_at_an_imaginary_shift() {
    are_the_derivative("h2o_631g_cas22_random", 0, "imaginary", 0.0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_and_phi_are_the_derivative_frozen() {
    are_the_derivative("h2o_631g_cas44_random", 1, "none", 0.0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_and_phi_are_the_derivative_frozen_at_an_imaginary_shift() {
    are_the_derivative("h2o_631g_cas44_random", 1, "imaginary", 0.0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_turn_is_in_the_bars_unshifted() {
    are_the_derivative("h2o_631g_cas44_random", 0, "none", FLOOR);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_turn_is_in_the_bars_at_a_real_shift() {
    are_the_derivative("h2o_631g_cas44_random", 0, "real", FLOOR);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_turn_is_in_the_bars_at_an_imaginary_shift() {
    are_the_derivative("h2o_631g_cas44_random", 0, "imaginary", FLOOR);
}
