//! What L-RSB's prediction reads that no card is needed for
//! (`directions_qd.md`, "L-RSB"): the host loops' rate, the multipliers'
//! tangent's round trips and the crates' scratch lengths at its extents.
//!
//! The loops are `Mults`, `solve_tangent`'s, `moments`' and `r_tangent`'s
//! (`mrpt/gpu/src/nevpt2/pc_hvp/multipliers.rs`), and `Scaled`'s and
//! `Tangent`'s (`pc_hvp/rows.rs`), each private there, on one thread as
//! there, with the device's part left out. Srsi alone is timed: its rows are
//! 7 in 10 of L-RSB's.

use std::hint::black_box;
use std::time::Instant;

use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Layout;
use fb_mrpt::class::Batch;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::hessian_product::qd_pc_hessian_product_scratch;

/// L-RSB: `C₂₄H₃₆N⁺` in cc-pVDZ / cc-pVDZ-JKFIT, CAS(12,12), two roots.
const LRSB: Counts = Counts {
    aux: 2578,
    core: 87,
    act: 12,
    virt: 431,
};

/// The kept modes, Srsi's at twelve active orbitals.
const M: usize = 12;
/// The tuples timed.
const COUNT: usize = 1 << 20;
/// The ket's shares and the bras, two roots'.
const SHARES: usize = 2;
const SETS: usize = 3;
/// The tuples of a run: half a pinned end of 2²¹ doubles.
const RUN: usize = (1 << 20) / M;

/// The base walk's reads and ġ.
struct Mults {
    y: Vec<f64>,
    lambda: Vec<f64>,
    delta: Vec<f64>,
    delta_dot: Vec<f64>,
    dots: Vec<f64>,
}

const ROWS: usize = COUNT * M;

impl Mults {
    fn g(&self, at: usize) -> f64 {
        self.y[at] / (self.lambda[at % M] + self.delta[(at % ROWS) / M])
    }

    fn w_of(&self, t: usize, k: usize) -> (f64, f64, f64) {
        let at = t * M + k;
        let (g, gd) = (self.g(at), self.dots[at]);
        let (gx, gxd) = (self.g(ROWS + at), self.dots[ROWS + at]);
        (2.0 * g - gx, 2.0 * gd - gxd, -(4.0 * gd - gxd))
    }

    fn a_of(&self, at: usize) -> (f64, f64) {
        let (mut a, mut ad) = (0.6 * self.g(at), 0.6 * self.dots[at]);
        for r in SHARES..SETS {
            a += 0.4 * self.g(r * ROWS + at);
            ad += 0.4 * self.dots[r * ROWS + at];
        }
        (a, ad)
    }

    /// `solve_tangent`'s two loops over every set.
    fn solve(&mut self, x: &mut [f64]) {
        for set in 0..SETS {
            for t0 in (0..COUNT).step_by(RUN) {
                let t1 = (t0 + RUN).min(COUNT);
                let at0 = set * ROWS;
                for (i, v) in x[..(t1 - t0) * M].iter_mut().enumerate() {
                    *v = self.g(at0 + t0 * M + i);
                }
                black_box(&mut *x);
                for t in t0..t1 {
                    let (delta, dd) = (self.delta[t], self.delta_dot[t]);
                    for k in 0..M {
                        let (at, here) = (at0 + t * M + k, (t - t0) * M + k);
                        let a_g = x[here] + delta * x[here] + dd * self.g(at);
                        self.dots[at] = (self.dots[at] - a_g) / (self.lambda[k] + delta);
                    }
                }
            }
        }
    }

    /// `moments`' six fills and `r_tangent`'s loop.
    fn moments(&self, x: &mut [f64]) -> f64 {
        let mut sum = 0.0;
        for t0 in (0..COUNT).step_by(RUN) {
            let t1 = (t0 + RUN).min(COUNT);
            for f in 0..6 {
                for t in t0..t1 {
                    let (delta, dd) = (self.delta[t], self.delta_dot[t]);
                    for k in 0..M {
                        x[(t - t0) * M + k] = if f < 2 {
                            let (w, wd, _) = self.w_of(t, k);
                            if f == 0 { w } else { wd }
                        } else {
                            let (a, ad) = self.a_of(t * M + k);
                            match f {
                                2 => a,
                                3 => ad,
                                4 => dd * a + delta * ad,
                                _ => delta * a,
                            }
                        };
                    }
                }
                black_box(&mut *x);
            }
            for t in t0..t1 {
                for k in 0..M {
                    let (w, wd, _) = self.w_of(t, k);
                    let (a, ad) = self.a_of(t * M + k);
                    sum += ad * w + a * wd;
                }
                sum += (0..M)
                    .map(|k| self.a_of(t * M + k).0 * x[(t - t0) * M + k])
                    .sum::<f64>();
            }
        }
        sum
    }

    /// One rung's rows: ȳ scaled out, and what it read added back.
    fn rung(&mut self, x: &mut [f64]) {
        for set in 0..SETS {
            for t0 in (0..COUNT).step_by(RUN) {
                let whole = set * ROWS + t0 * M..set * ROWS + (t0 + RUN).min(COUNT) * M;
                for (v, y) in x.iter_mut().zip(&self.y[whole.clone()]) {
                    *v = 0.25 * y;
                }
                black_box(&mut *x);
                for (d, v) in self.dots[whole].iter_mut().zip(&*x) {
                    *d += 0.25 * v;
                }
            }
        }
    }

    /// The tangent walk's rows.
    fn tangent(&self, x: &mut [f64]) {
        for t0 in (0..COUNT).step_by(RUN) {
            for t in t0..(t0 + RUN).min(COUNT) {
                for k in 0..M {
                    let (_, wd, bar) = self.w_of(t, k);
                    let own = self.dots[2 * ROWS + t * M + k];
                    x[(t - t0) * M + k] = 0.6 * bar - 0.4 * (wd + own);
                }
            }
            black_box(&mut *x);
        }
    }
}

/// Prints each loop's seconds and nanoseconds a row element (a tuple's mode).
fn run() {
    let draw = |n: usize, lo: f64| -> Vec<f64> {
        (0..n).map(|i| lo + (0.7 * i as f64).sin().abs()).collect()
    };
    let mut of = Mults {
        y: draw(SETS * ROWS, 0.0),
        lambda: draw(M, 1.0),
        delta: draw(COUNT, 1.0),
        delta_dot: draw(COUNT, 0.0),
        dots: draw(SETS * ROWS, 0.0),
    };
    let mut x = vec![0.0; RUN * M];
    let mut total = 0.0;
    let mut row = |name: &str, times: f64, seconds: f64| {
        let ns = seconds * times * 1e9 / ROWS as f64;
        total += ns;
        println!("{name:<28} {times:>3} times {seconds:>8.4} s, {ns:>7.2} ns an element in all");
    };
    let timed = |f: &mut dyn FnMut()| {
        let at = Instant::now();
        f();
        at.elapsed().as_secs_f64()
    };
    let s = timed(&mut || of.rung(&mut x));
    row("a rung's rows", 6.0, s);
    let s = timed(&mut || of.solve(&mut x));
    row("solve_tangent", 1.0, s);
    let s = timed(&mut || {
        black_box(of.moments(&mut x));
    });
    row("moments and r_tangent", 1.0, s);
    let s = timed(&mut || of.tangent(&mut x));
    row("the tangent walk's rows", 1.0, s);
    println!(
        "{total:.2} ns an element a ket and direction, {COUNT} tuples of {M} modes, one thread"
    );
}

/// The multipliers' tangent's round trips a ket and direction over `c` with
/// `bras` bras at tiles of d² and every mode kept, and the row elements (a
/// tuple's mode) its host loops pass over.
fn round_trips(c: &Counts, bras: usize) -> (usize, usize) {
    let (o, a, v) = (c.core, c.act, c.virt);
    // Each class's tuples, its dimension and its shares; Sijr's runs stop at
    // each virtual's n_core² tuples.
    let classes = [
        (v, a.pow(3), 1, 1),
        (o, a.pow(3), 1, 1),
        (o * o, a, 1, v),
        (v * v * o, a, 2, 1),
        (v * v, a * a, 1, 1),
        (o * o, a * a, 1, 1),
        (v * o, 2 * a * a, 1, 1),
    ];
    classes
        .iter()
        .fold((0, 0), |(trips, elements), &(t, d, shares, times)| {
            // A put and a read a set, then six puts and a read.
            let run = 2 * (shares + bras) + 7;
            (
                trips + times * t.div_ceil(d) * run,
                elements + times * t * d,
            )
        })
}

/// Prints the host loops' rate, then L-RSB's round trips and scratch.
///
/// # Errors
/// The crates' sizing functions'.
pub fn print() -> Result<()> {
    run();
    let h2co = Counts {
        aux: 218,
        core: 6,
        act: 3,
        virt: 79,
    };
    for (name, c, roots) in [("H₂CO cc-pVTZ", h2co, 3), ("L-RSB", LRSB, 2)] {
        let (trips, elements) = round_trips(&c, roots - 1);
        println!(
            "{name}, {roots} kets: {} round trips and {:.3e} row elements a direction",
            roots * trips,
            (roots * elements) as f64
        );
    }
    let f = Functional {
        counts: LRSB,
        frozen: 0,
        electrons: 12,
        tile_bytes: TILE_BYTES,
    };
    let set = StringSet::new(12, 6)?;
    let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set)?;
    // syevd's work at the largest order, 1 + 6n + 2n², LAPACK's.
    let d = LRSB.act.pow(3);
    let lwork = 1 + 6 * d + 2 * d * d;
    let gib = |len: usize| (8 * len) as f64 / f64::from(1 << 30);
    for count in 1..=4 {
        let of = (Batch::Budget, lwork);
        let (device, pinned, _) = qd_pc_hessian_product_scratch(&f, &sigma, 2, count, of)?;
        println!(
            "L-RSB, {count} directions a batch: the product's scratch {:.2} GiB, pinned {:.2}",
            gib(device),
            gib(pinned)
        );
    }
    let (m2, k, n_det) = (530 * 530, 183, sigma.dim(CiLayout::Full));
    println!(
        "L-RSB: an n_aux n_mo² slab {:.2} GiB, the stacks (five of n_mo², ċ, Λ_c) {:.2}",
        gib(LRSB.aux * m2),
        gib(k * (5 * m2 + 2 * 2 * n_det))
    );
    Ok(())
}
