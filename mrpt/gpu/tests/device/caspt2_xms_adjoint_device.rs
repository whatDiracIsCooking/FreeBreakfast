//! XMS's rotation backwards on GPU 0 (tier 4; `fb_mrpt::caspt2::xms_adjoint`;
//! `docs/caspt2_gradient.md`, "XMS", steps 2 and 3), at seeded orthonormal
//! roots and a seeded f_tu: three roots over five orbitals at
//! N_α = 3, N_β = 2, and two over CAS(4,4).
//!
//! - **The chain** (`the_rotations_bars_are_the_differences`): the scalar
//!   ⟨Ū, U⟩ + Σ_I ỹ̄_I · c̃_I at seeded Ū and ỹ̄, rebuilt by `model_dm1`,
//!   `model_fock`, `rotation` and `rotate`, against its bars on f_tu and on
//!   c along a seeded direction in each, off the orthonormal: within 1e-7
//!   of the five-point difference, the page's bar for U ("The bars"),
//!   which is not polynomial.
//! - **A seed that is an F̄ alone** (`a_model_focks_seed_is_exact`): a
//!   seeded symmetric F̄ of trace 0, Σ_IJ F̄_IJ F_IJ along f_tu, c and the
//!   core's energies together: cubic, so the stencil is exact and the bar
//!   1e-10, rounding with orders to spare. The core's energies have no
//!   bar.
//!
//! Each bar starts from seeded values, which the call adds onto, and f̄
//! outside the active block keeps them to the bit.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::scratch_len;
use fb_ci::sigma::{Layout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::stencil::FIRST_5;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, Kind, Layout as Scratch};
use fb_core_gpu::device::{GpuResources, part};
use fb_mrpt::caspt2::xms_adjoint::{
    ModelFock, ModelFockBars, model_fock_adjoint, model_fock_adjoint_scratch, rotate_adjoint,
    rotation_adjoint,
};
use fb_mrpt::caspt2::{Canonical, Space, model_dm1, model_dm1_len, model_fock, rotate, rotation};
use fb_mrpt::integrals::Counts;

use crate::caspt2_fixture::{device, ledger, read, strings};

/// The chain through U against the difference.
const DIFFERENCE: f64 = 1e-7;
/// The model Fock's bars, polynomial, against the difference.
const EXACT: f64 = 1e-10;
/// `(n_act, N_α, N_β, roots)`.
const SHAPES: [(usize, usize, usize, usize); 2] = [(5, 3, 2, 3), (4, 2, 2, 2)];

/// `a · b`, every element.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `a + t b`.
fn along(a: &[f64], t: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + t * y).collect()
}

/// Where the model Fock is evaluated, or a direction in it.
struct Point {
    /// The core's and the virtuals' energies and f_tu.
    canonical: Canonical,
    /// The roots' vectors side by side, the full layout.
    vectors: Vec<f64>,
}

impl Point {
    /// `self + t d`.
    fn moved(&self, t: f64, d: &Self) -> Self {
        Self {
            canonical: Canonical {
                e_core: along(&self.canonical.e_core, t, &d.canonical.e_core),
                f_act: along(&self.canonical.f_act, t, &d.canonical.f_act),
                e_virt: self.canonical.e_virt.clone(),
            },
            vectors: along(&self.vectors, t, &d.vectors),
        }
    }
}

/// One shape's string sets and sigma on the card, its seeded point and the
/// directions in f_tu, in c and in the core's energies.
struct Card<'a> {
    budget: &'a Budget<'a>,
    gpu: &'a GpuResources,
    space: Space,
    roots: usize,
    rows: usize,
    alpha: &'a DeviceStringSet<'a>,
    beta: &'a DeviceStringSet<'a>,
    need: (usize, usize),
    point: Point,
    direction: Point,
}

impl Card<'_> {
    /// γ^IJ, F, its eigenvalues and U, and the rotated roots at `at`.
    fn forward(&self, at: &Point) -> [Vec<f64>; 5] {
        let (gpu, stream, n) = (self.gpu, self.gpu.stream(), self.roots);
        let a = self.space.counts.act;
        let c = device(self.budget, stream, &at.vectors);
        let len = model_dm1_len(n, a);
        let (dm1, _) = model_dm1(
            gpu,
            (self.alpha, self.beta),
            Layout::Full,
            (n, self.rows),
            &c,
            &mut self.budget.device::<f64>(0, len),
            &mut self.budget.device::<f64>(0, scratch_len(a, self.rows)),
            self.budget.pinned::<f64>(0, len),
        )
        .unwrap();
        let f = model_fock(&at.canonical, &dm1, n);
        let (values, u) = rotation(&f, n).unwrap();
        let mut turned = self.budget.device::<f64>(0, n * self.rows);
        let mut u_dev = self.budget.device::<f64>(0, n * n);
        let host = self.budget.pinned::<f64>(0, n * n);
        let up = rotate(gpu, (n, self.rows), &u, host, &mut u_dev, &c, &mut turned).unwrap();
        drop(up.sync().unwrap());
        let turned = read(self.budget, stream, &turned);
        [dm1, f, values, u, turned]
    }

    /// `model_fock_adjoint`'s bars on f_tu and c at `seed`, less what they
    /// started from.
    fn model_fock_bars(
        &self,
        sigma: &mut Sigma<'_>,
        dm1: &[f64],
        seed: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let (stream, m, a) = (self.gpu.stream(), self.space.n_mo(), self.space.counts.act);
        let c = device(self.budget, stream, &self.point.vectors);
        let mut seeded = Seeded::splitmix64(1527);
        let start = [m * m, c_len(self)].map(|len| seeded.uniform(len));
        let [mut fock, mut vectors] = [0, 1].map(|k| device(self.budget, stream, &start[k]));
        let mut host = Some(self.budget.pinned::<f64>(0, self.need.1));
        model_fock_adjoint(
            self.gpu,
            sigma,
            &ModelFock {
                space: &self.space,
                alpha: self.alpha,
                beta: self.beta,
                vectors: part(&c, 0, c_len(self)),
                dm1,
                f_act: &self.point.canonical.f_act,
            },
            seed,
            ModelFockBars {
                fock: &mut fock,
                vectors: &mut vectors,
            },
            &mut host,
            &mut self.budget.device::<f64>(0, self.need.0),
        )
        .unwrap();
        assert!(host.is_some(), "the host end is home");
        let core = self.space.n_core();
        let whole = read(self.budget, stream, &fock);
        let active = |p: usize| (core..core + a).contains(&p);
        let outside = |pq: &usize| !(active(pq / m) && active(pq % m));
        for pq in (0..m * m).filter(outside) {
            assert_eq!(whole[pq], start[0][pq], "f̄ outside the active block");
        }
        let fock = (0..a * a)
            .map(|tu| (core + tu / a) * m + core + tu % a)
            .map(|pq| whole[pq] - start[0][pq])
            .collect();
        let vectors = along(&read(self.budget, stream, &vectors), -1.0, &start[1]);
        (fock, vectors)
    }
}

/// The roots' vectors' whole length.
fn c_len(card: &Card<'_>) -> usize {
    card.roots * card.rows
}

/// Runs `check` over each shape's [`Card`] and sigma.
fn over_every_shape(check: impl Fn(&Card<'_>, &mut Sigma<'_>, &mut Seeded)) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    fb_ci::check_library().unwrap();
    for (act, n_alpha, n_beta, roots) in SHAPES {
        let mut seeded = Seeded::splitmix64(7251 + act as u64);
        let sets = [n_alpha, n_beta].map(|n| StringSet::new(act, n).unwrap());
        let rows = sets[0].count() * sets[1].count();
        let mut tables = Scratch::new();
        let at = [0, 1].map(|k| tables.span(DeviceStringSet::staging_len(&sets[k])));
        let spans = SigmaSpans::new(&mut tables, &sets[0], &sets[1]).unwrap();
        let need = model_fock_adjoint_scratch(roots, act, &spans);
        let held = ledger();
        held.budget("tables")
            .scratch(0, Kind::Device, tables.bytes());
        held.finish(&["tables"], &[vec![]]).unwrap();
        let lease = held.lease("tables");
        let ledger = ledger();
        let budget = ledger.budget("t");
        let [alpha, beta] = at.map(|span| lease.device(0, span));
        let alpha = strings(&budget, gpu.stream(), alpha, &sets[0]);
        let beta = strings(&budget, gpu.stream(), beta, &sets[1]);
        let mut sigma = spans.carve(&lease, 0);
        let counts = Counts {
            aux: 1,
            core: 2,
            act,
            virt: 3,
        };
        let point = |seeded: &mut Seeded, vectors: Vec<f64>| Point {
            canonical: Canonical {
                e_core: seeded.uniform(3),
                f_act: seeded.symmetric(act),
                e_virt: vec![1.0; 3],
            },
            vectors,
        };
        let c = seeded.orthogonal(rows)[..roots * rows].to_vec();
        let dc = seeded.uniform(roots * rows);
        let card = Card {
            budget: &budget,
            gpu: &gpu,
            space: Space { counts, frozen: 1 },
            roots,
            rows,
            alpha: &alpha,
            beta: &beta,
            need,
            point: point(&mut seeded, c),
            direction: point(&mut seeded, dc),
        };
        check(&card, &mut sigma, &mut seeded);
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotations_bars_are_the_differences() {
    over_every_shape(|card, sigma, seeded| {
        let (n, budget, stream) = (card.roots, card.budget, card.gpu.stream());
        let [dm1, _, values, u, _] = card.forward(&card.point);
        let (u_bar, turned_bar) = (seeded.uniform(n * n), seeded.uniform(c_len(card)));

        // Backwards: ỹ̄ onto ȳ and Ū, Ū onto F̄, F̄ onto f̄ and ȳ.
        let start = seeded.uniform(c_len(card));
        let mut own = device(budget, stream, &start);
        let share = rotate_adjoint(
            card.gpu,
            &u,
            &device(budget, stream, &card.point.vectors),
            &device(budget, stream, &turned_bar),
            &mut own,
            &mut Some(budget.pinned::<f64>(0, n * n)),
            &mut budget.device::<f64>(0, n * n),
        )
        .unwrap();
        let own = along(&read(budget, stream, &own), -1.0, &start);
        let seed = rotation_adjoint(&values, &u, &along(&u_bar, 1.0, &share)).unwrap();
        let (f_bar, through) = card.model_fock_bars(sigma, &dm1, &seed);
        let c_bar = along(&own, 1.0, &through);

        let still = |x: &[f64]| vec![0.0; x.len()];
        let d = &card.direction;
        for (what, f_act, vectors, bar) in [
            (
                "f_tu",
                d.canonical.f_act.clone(),
                still(&d.vectors),
                dot(&f_bar, &d.canonical.f_act),
            ),
            (
                "c",
                still(&d.canonical.f_act),
                d.vectors.clone(),
                dot(&c_bar, &d.vectors),
            ),
        ] {
            let d = Point {
                canonical: Canonical {
                    e_core: still(&d.canonical.e_core),
                    f_act,
                    e_virt: Vec::new(),
                },
                vectors,
            };
            let h = 5e-4;
            let moved = FIRST_5.accumulate(h, |k| {
                let [.., u, turned] = card.forward(&card.point.moved(f64::from(k) * h, &d));
                [dot(&u_bar, &u) + dot(&turned_bar, &turned)]
            })[0];
            let miss = (bar - moved).abs();
            println!("{n} roots along {what}: {bar:.6e} against {moved:.6e}, off by {miss:.1e}");
            assert!(
                miss <= DIFFERENCE * moved.abs(),
                "{n} roots along {what}: {bar:e} against {moved:e}"
            );
        }
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_model_focks_seed_is_exact() {
    over_every_shape(|card, sigma, seeded| {
        let n = card.roots;
        let mut seed = seeded.symmetric(n);
        let mean = (0..n).map(|k| seed[k * (n + 1)]).sum::<f64>() / n as f64;
        (0..n).for_each(|k| seed[k * (n + 1)] -= mean);
        let [dm1, ..] = card.forward(&card.point);
        let (f_bar, c_bar) = card.model_fock_bars(sigma, &dm1, &seed);
        let d = &card.direction;
        let bar = dot(&f_bar, &d.canonical.f_act) + dot(&c_bar, &d.vectors);
        let h = 0.25;
        let moved = FIRST_5.accumulate(h, |k| {
            let [_, f, ..] = card.forward(&card.point.moved(f64::from(k) * h, d));
            [dot(&seed, &f)]
        })[0];
        let miss = (bar - moved).abs();
        println!("{n} roots, F̄ alone: {bar:.6e} against {moved:.6e}, off by {miss:.1e}");
        assert!(
            miss <= EXACT * moved.abs(),
            "{n} roots: {bar:e} against {moved:e}"
        );
    });
}
