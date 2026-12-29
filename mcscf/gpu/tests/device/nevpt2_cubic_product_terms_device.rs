//! `fb_mcscf::nevpt2::cubic::product::product_terms` (tier 4;
//! `docs/nevpt2_cubic.md`, "The second line tangent", "The bars"): N‴ over
//! every triple of a set of lines by polarization of the cubic product, at
//! the harness's point (`common::nevpt2_cubic::point`), SC's
//! `sc_cubic_product` and PC's `pc_cubic_product` (at `point::PC_FLOOR`)
//! the closure, over the lines `straight::Lines` makes along the
//! straight set's directions a, b and c (`nevpt2_cubic_straight_device`'s
//! `directions`: SC's in the molecule's plane, so no line populates a
//! perturber empty by symmetry and no report is handed in).
//!
//! - **Check (a)**: N‴(t_a, t_a, t_a), N‴(t_a, t_a, t_b) and, over the
//!   three, N‴(t_a, t_b, t_c) against `straight_<sc|pc>.npy`'s rows (the
//!   mixed third difference of E_corr + ⟨z^c, f⟩ along straight input
//!   lines), each within twice its recorded error bar.
//! - **Check (c)**: the raw tensor's largest |T_ABC − T_ACB|, the (A, B)
//!   lines paired with C against the (A, C) lines paired with B, within
//!   1e-7 of its largest element.
//! - **The guard** (`straight.json`): the points' E_corr, within its bars.
//!
//! Every case is slow, the nightly's (`docs/testing.md`, "Slow cases"): PC
//! along a, one line, N‴(t_a, t_a, t_a), PC over (a, b), four lines, and SC
//! and PC over (a, b, c), nine lines each. Each line's seconds are printed:
//! n² lines at n = 3 n_atom is the whole cubic's cost.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::upload_at;
use fb_mcscf::nevpt2::cubic::product::{line_len, product_terms};
use fb_mcscf::nevpt2::cubic_product::{
    pc_cubic_product, pc_cubic_product_pool, pc_cubic_product_scratch, sc_cubic_product,
    sc_cubic_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::straight::{Lines, TRIPLES, directions};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{self as water, BATCH, Cas, Contraction, EriS, Run, Shared};

/// Check (c)'s bar, of the raw tensor's largest element.
const ASYMMETRY: f64 = 1e-7;
/// The guard's bars by name, the straight set's.
const BARS: [(&str, f64); 2] = [("e_corr_pc", 1e-9), ("e_corr_sc", 1e-9)];

/// The plan's extra: the point's inputs, z^c and the lines' stacks.
struct Job {
    contraction: Contraction,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    root: Vec<f64>,
    zc: Vec<f64>,
    /// ḣ, Ḃ and ċ of every line, one after another.
    stacks: [Vec<f64>; 3],
    n: usize,
}

struct Bufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    stacks: [DeviceBuf<f64>; 3],
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    terms_host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pool: HeldPool,
}

struct Got {
    cas: Cas,
    spans: Option<(Span<f64>, Span<f64>)>,
    bufs: Bufs,
    raw: Vec<f64>,
    into: Vec<f64>,
    asymmetry: f64,
    seconds: f64,
}

#[derive(Clone, Copy)]
struct Probe;

fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let e = end.take().expect("the host end is home");
    *end = Some(upload_at(held.gpu(0).stream(), host, device, 0, e)?);
    Ok(())
}

impl Step<Run<Got, Job>> for Probe {
    const NAME: &'static str = "product_terms";
    type Output = Got;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<Got, Job>) -> &Slot<Got> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, _: usize, on: &mut Demands<'_, Run<Got, Job>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<Got> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2, n) = (m * m, q * m * m, s.extra.n);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (need, host, work) = match s.extra.contraction {
            Contraction::Sc => sc_cubic_product_scratch(&f, &spans, BATCH)?,
            Contraction::Pc => pc_cubic_product_scratch(&f, &spans, (BATCH, s.lwork))?,
        };
        // Every line of the set in one chunk.
        let lines = n * n;
        let terms = device.span(lines * line_len(&f, dim, n));
        let product = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let pool = match s.extra.contraction {
            Contraction::Sc => Vec::new(),
            Contraction::Pc => (pc_cubic_product_pool(&f.counts))
                .map(|len| budget.heap(len))
                .collect(),
        };
        Ok(Got {
            cas,
            spans: Some((terms, product)),
            bufs: Bufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                z: dev(m2),
                stacks: [n * m2, n * qm2, n * dim].map(dev),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(n * qm2))),
                terms_host: Some(budget.pinned(0, lines * n)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pool: HeldPool::new(pool),
            },
            raw: vec![0.0; n.pow(3)],
            into: vec![0.0; n.pow(3)],
            asymmetry: f64::NAN,
            seconds: 0.0,
        })
    }

    fn compute(
        out: &mut Got,
        view: &View<'_, Run<Got, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let job = &s.extra;
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (terms, product) = out.spans.take().expect("laid out once");
        let (mut terms, mut scratch) = (lease.device(0, terms), lease.device(0, product));
        let (bufs, raw, into) = (&mut out.bufs, &mut out.raw, &mut out.into);
        let (asymmetry, seconds) = out.cas.run(s, manager, held, lease, |held, p| {
            upload(held, &job.zc, &mut bufs.z, &mut bufs.host)?;
            upload(held, &job.h_mo, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, &job.b_mo, &mut bufs.b_mo, &mut bufs.host)?;
            upload(held, &job.root, &mut bufs.vector, &mut bufs.host)?;
            for (host, device) in job.stacks.iter().zip(&mut bufs.stacks) {
                upload(held, host, device, &mut bufs.host)?;
            }
            let gpu = held.gpu(0);
            let n = job.n;
            let stacks = (
                part(&bufs.stacks[0], 0, n * m2),
                part(&bufs.stacks[1], 0, n * qm2),
                part(&bufs.stacks[2], 0, n * dim),
                None,
            );
            let integrals = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
            let (vector, z) = (part(&bufs.vector, 0, dim), part(&bufs.z, 0, m2));
            let (spare, sets) = (p.spare, p.sets);
            let Bufs {
                info,
                work,
                host,
                terms_host,
                host_info,
                pool,
                ..
            } = bufs;
            let start = Instant::now();
            let asymmetry = product_terms(
                gpu,
                &f,
                stacks,
                &[],
                |(h, b, c, _), product, _| {
                    let line = (h, b, c);
                    match job.contraction {
                        Contraction::Sc => {
                            sc_cubic_product(
                                gpu,
                                &f,
                                integrals,
                                (&mut *spare, sets),
                                vector,
                                z,
                                BATCH,
                                line,
                                product,
                                (&mut *host, &mut *work),
                                &mut scratch,
                            )?;
                        }
                        Contraction::Pc => {
                            pc_cubic_product(
                                gpu,
                                &f,
                                integrals,
                                (&mut *spare, sets),
                                vector,
                                z,
                                (BATCH, point::PC_FLOOR),
                                line,
                                product,
                                (&mut *host, &mut *host_info, &mut *work, pool),
                                &mut scratch,
                                &mut *info,
                            )?;
                        }
                    }
                    Ok(())
                },
                (&mut terms, terms_host),
                (raw, into),
            )?;
            Ok((asymmetry, start.elapsed().as_secs_f64()))
        })?;
        (out.asymmetry, out.seconds) = (asymmetry, seconds);
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<Got, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<Got, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `product_terms` at `p` over the first `n` of the straight set's lines:
/// the raw tensor, its asymmetry and the seconds.
fn terms_at(p: &Point, n: usize) -> (Vec<f64>, f64, f64) {
    let dirs = directions(p);
    let lines = Lines::new(p, (&dirs[0], &dirs[1], &dirs[2])).lines;
    let stacks = [0, 1, 2].map(|field| {
        (lines[..n].iter())
            .flat_map(|l| [&l.h, &l.b, &l.c][field].iter().copied())
            .collect()
    });
    let mut w = point::water();
    w.c.clone_from(&p.water.c);
    let job = Job {
        contraction: p.contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        zc: p.multipliers.zc.clone(),
        stacks,
        n,
    };
    let plan = water::run_on(w, point::BASES, Probe, job);
    let got = plan.output(Probe);
    (got.raw.clone(), got.asymmetry, got.seconds)
}

/// The committed rows' value and error bar under `c`, the straight set's.
fn rows(c: Contraction) -> Vec<(f64, f64)> {
    let name = match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    let at = nevpt2_cubic::path(&format!("straight_{name}.npy"));
    let shape = fb_io::npy::read_npy_shape(&at).expect("the straight array");
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).expect("the straight array");
    v.chunks(shape[1]).map(|r| (r[0], r[1])).collect()
}

/// Checks (a) and (c) under `c` over the first `n` of the lines a, b, c
/// (the module's doc).
fn product_terms_are_the_straight_thirds(c: Contraction, n: usize) {
    let manifest = Manifest::read("straight");
    let start = Instant::now();
    let p = Point::build(c);
    println!("the point: {:.1} s", start.elapsed().as_secs_f64());
    // The guard: the set's inputs unchanged, and this point's E_corr.
    manifest.stale().unwrap_or_else(|e| panic!("{e}"));
    let (name, bar) = BARS[usize::from(c == Contraction::Sc)];
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(nevpt2_cubic::path("straight.json")).expect("straight.json"),
    )
    .expect("straight.json");
    let recorded = doc["guard"][name][0].as_f64().expect("the guard's energy");
    let moved = (p.multipliers.report.energies.total - recorded).abs();
    println!("the guard moved {moved:.2e}");
    assert!(moved <= bar, "{name} moved {moved:e}, past {bar:e}");
    let (raw, asymmetry, seconds) = terms_at(p, n);
    let lines = n * n;
    println!(
        "{c:?}: {lines} lines in {seconds:.1} s, {:.2} s a line",
        seconds / lines as f64
    );
    let largest = raw.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    println!("check (c): asymmetry {asymmetry:.3e} of {largest:.3e}");
    assert!(
        largest > 0.0 && asymmetry <= ASYMMETRY * largest,
        "{c:?}: the asymmetry is {:.2e} of the largest element",
        asymmetry / largest
    );
    let at = |[a, b, c]: [usize; 3]| raw[(a * n + b) * n + c];
    for (triple, (want, error)) in TRIPLES.iter().zip(rows(c)) {
        if triple.iter().any(|&k| k >= n) {
            continue;
        }
        // The symmetrized element, as product_terms adds it.
        let [a, b, z] = *triple;
        let got = (at([a, b, z]) + at([a, z, b]) + at([b, z, a])) / 3.0;
        let bar = 2.0 * error;
        println!(
            "{c:?} {triple:?}: {got:.10e} against {want:.10e}, off {:.2e}, bar {bar:.2e}",
            (got - want).abs()
        );
        assert!(
            (got - want).abs() <= bar,
            "{c:?} {triple:?}: {:.2} of its bar",
            (got - want).abs() / bar
        );
    }
}

/// PC along a, one line.
///
/// Slow (`docs/testing.md`, "Slow cases"): a line's whole cubic product;
/// `the_ci_lines_second_tangent_matches_the_differences` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_product_terms_along_one_line_are_the_straight_third() {
    if fb_core::testing::fast_tests() {
        return;
    }
    product_terms_are_the_straight_thirds(Contraction::Pc, 1);
}

/// Slow ("Slow cases"): PC over (a, b), four lines;
/// `the_ci_lines_second_tangent_matches_the_differences` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_product_terms_over_two_lines_are_the_straight_thirds() {
    if fb_core::testing::fast_tests() {
        return;
    }
    product_terms_are_the_straight_thirds(Contraction::Pc, 2);
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_product_terms_are_the_straight_thirds() {
    if fb_core::testing::fast_tests() {
        return;
    }
    product_terms_are_the_straight_thirds(Contraction::Pc, 3);
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_product_terms_are_the_straight_thirds() {
    if fb_core::testing::fast_tests() {
        return;
    }
    product_terms_are_the_straight_thirds(Contraction::Sc, 3);
}
