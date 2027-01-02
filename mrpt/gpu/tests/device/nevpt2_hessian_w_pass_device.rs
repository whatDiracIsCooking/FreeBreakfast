//! `fb_mrpt::nevpt2::hessian::w_pass` (tier 4; `docs/memory.md`, "Batched
//! only") against the whole Cartesian W stack it replaces, on
//! the skew H₂CO (`nevpt2_cubic::point::H2CO`), cc-pVDZ / cc-pVDZ-JKFIT,
//! at its committed start's orbitals: W^x is a function of C alone, so no
//! CASSCF is solved. The stack is
//! `derivative::Tenants::integrals`' over the same runs, laid side by side,
//! and its products with the columns and with Q are the host's.
//!
//! - **The rows** at three random columns, added to what the block held,
//!   and **a batch's W** at coordinates 4 to 9, which begin and end inside
//!   an atom, over a slab of NaN: at the Cartesian Q, and at ten rows of a
//!   random orthogonal one, fewer than the twelve Cartesians. Each half
//!   alone and both in one walk ([`CALLS`]), at runs of one atom and of
//!   three, whose last run is short.
//! - **The runs walked**: every one with columns or under the dense Q, the
//!   batch's atoms' alone with the Cartesian Q and no columns, none where
//!   nothing is asked.
//!
//! The bar is 1e-12 of ‖W‖ ‖Λ̇_j‖ for a row and of ‖W‖ for a W: the same
//! products summed in another order over `n_aux n_mo²` terms, about
//! 3e5, whose rounding errors grow as their root, about 6e-14.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;

use common::fd;
use common::nevpt2_cubic::point::{BASES, H2CO};
use common::nevpt2_reference_point::one_electron;
use common::water::{self, EriS, Run, Shared, rotation};
use fb_ci::sigma::SigmaSpans;
use fb_core::dense::matmul;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_mcscf::derivative;
use fb_mrpt::nevpt2::hessian::{Coordinates, WRows, WRun, WSource, w_pass, w_pass_scratch};

use crate::common;

/// The columns.
const B: usize = 3;
/// The coordinates whose W is taken: the second atom's last two and the
/// third's three.
const BATCH: Range<usize> = 4..9;
/// The widest run, in atoms.
const MOST: usize = 3;
/// The dense Q's rows.
const ROWS: usize = 10;
/// The columns' seed and the dense Q's.
const SEEDS: [u64; 2] = [50_520, 50_521];
/// What the rows' block holds before the pass.
const HELD: f64 = 0.25;
/// The bar (the module's doc).
const BAR: f64 = 1e-12;

/// The calls: the runs' width, whether Q is the dense one, whether there
/// are columns, and the batch.
const CALLS: [(usize, bool, bool, Range<usize>); 8] = [
    (1, false, true, BATCH),
    (1, false, true, 0..0),
    (1, false, false, BATCH),
    (1, false, false, 0..0),
    (1, true, true, BATCH),
    (1, true, false, BATCH),
    (MOST, false, false, BATCH),
    (MOST, true, true, BATCH),
];

/// One of [`CALLS`]: its runs' width, whether Q is the dense one, whether it has
/// columns, its batch, and what it gave.
struct Call {
    width: usize,
    dense: bool,
    columns: bool,
    batch: Range<usize>,
    walked: usize,
    rows: Vec<f64>,
    w: Vec<f64>,
}

#[derive(Default)]
struct Got {
    /// The Cartesian stack by runs of each width.
    stacks: Vec<(usize, Vec<f64>)>,
    calls: Vec<Call>,
}

struct ProbeOutput {
    walk: Option<derivative::Spans>,
    c: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    q_t: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    pairing: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    next: DeviceBuf<f64>,
    run: [DeviceBuf<f64>; 3],
    host: Option<PinnedBuf<f64>>,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// The two Q, the Cartesian one and the dense one.
fn coordinates(n_x: usize) -> [Coordinates; 2] {
    let mut rows = rotation(SEEDS[1], n_x);
    rows.truncate(ROWS * n_x);
    [
        Coordinates::cartesian(n_x),
        Coordinates::new(rows, n_x).unwrap(),
    ]
}

/// The columns, [`B`] of `bq` doubles.
fn columns(bq: usize) -> Vec<f64> {
    fd::direction(SEEDS[0], B * bq)
}

/// n_mo² and `n_aux n_mo²`, and the Cartesians.
fn lens(s: &Shared<()>) -> (usize, usize, usize) {
    let m2 = s.water.n_mo.pow(2);
    (
        m2,
        s.dims.n_aux * m2,
        3 * s.water.molecule.natoms() as usize,
    )
}

fn up(
    held: &mut Held<'_>,
    host: &mut Option<PinnedBuf<f64>>,
    from: &[f64],
    to: &mut DeviceBuf<f64>,
) -> Status {
    let end = host.take().expect("the host end is home");
    *host = Some(upload_at(held.gpu(0).stream(), from, to, 0, end)?);
    Ok(())
}

fn down(
    held: &mut Held<'_>,
    host: &mut Option<PinnedBuf<f64>>,
    from: &DeviceBuf<f64>,
    len: usize,
) -> Result<Vec<f64>> {
    let end = host.take().expect("the host end is home");
    let (got, end) = download_at(held.gpu(0).stream(), from, (0, len), end)?;
    *host = Some(end);
    Ok(got)
}

impl Step<Run<ProbeOutput, ()>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, ()>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<()>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<()>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, ()>, Self>) {
        let m = s.water.n_mo;
        let (device, pinned) = EriManager::transform_derivative_least(&s.dims, &s.aux, (m, m));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<()>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (m2, bq, n_x) = lens(s);
        let q = s.dims.n_aux;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (w.n_mo, w.n_core, w.n_act),
            (1, MOST),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let run = 3 * MOST;
        Ok(ProbeOutput {
            walk: Some(walk),
            c: dev(w.c.len()),
            m1: dev(3 * q * q),
            q_t: dev(n_x * n_x),
            lambda: dev(B * bq),
            pairing: dev(n_x * B),
            scratch: dev(w_pass_scratch(MOST, B)),
            next: dev(BATCH.len() * bq),
            run: [run * m2, run * m2, run * bq].map(dev),
            host: Some(budget.pinned(0, (run * bq).max(3 * q * q))),
            got: Got::default(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, ()>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (m2, bq, n_x) = lens(s);
        let (n2, q) = (s.dims.n_ao.pow(2), s.dims.n_aux);
        let (sx, hx) = one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        up(held, &mut out.host, &s.water.c, &mut out.c)?;
        up(held, &mut out.host, &m1, &mut out.m1)?;
        up(held, &mut out.host, &columns(bq), &mut out.lambda)?;
        let mut walk = out.walk.take().expect("laid out once").carve(lease);
        let manager = &view.read(EriS).manager;
        let bases = (&s.basis, &s.aux);
        let m1 = part(&out.m1, 0, 3 * q * q);
        let c = part(&out.c, 0, s.water.c.len());
        let [h, tau, w] = &mut out.run;
        for width in [1, MOST] {
            let mut stack = Vec::with_capacity(n_x * bq);
            for atoms in chunk_ranges(0..n_x / 3, width) {
                let (first, k) = (3 * atoms.start, 3 * atoms.len());
                let block = first * n2..(first + k) * n2;
                walk.integrals(
                    manager,
                    (&s.dims, bases),
                    held,
                    atoms,
                    (&sx[block.clone()], &hx[block]),
                    m1,
                    c,
                    (
                        &mut part_mut(h, 0, k * m2),
                        &mut part_mut(tau, 0, k * m2),
                        &mut part_mut(w, 0, k * bq),
                    ),
                )?;
                stack.extend(down(held, &mut out.host, w, k * bq)?);
            }
            out.got.stacks.push((width, stack));
            for (dense, coordinates) in [false, true].into_iter().zip(coordinates(n_x)) {
                let k = coordinates.k();
                up(held, &mut out.host, coordinates.rows(), &mut out.q_t)?;
                for (.., columns, batch) in
                    (CALLS.into_iter()).filter(|c| (c.0, c.1) == (width, dense))
                {
                    let b = if columns { B } else { 0 };
                    up(held, &mut out.host, &vec![HELD; n_x * B], &mut out.pairing)?;
                    held.gpu(0).stream().fill(&mut out.next, 0xFF)?;
                    let walked = w_pass(
                        held,
                        &mut walk,
                        &WSource {
                            manager,
                            dims: &s.dims,
                            bases,
                            ao: (&sx, &hx),
                            m1,
                            c,
                            coordinates: &coordinates,
                            q_t: part(&out.q_t, 0, k * n_x),
                        },
                        WRows {
                            lambda: part(&out.lambda, 0, b * bq),
                            pairing: &mut part_mut(&mut out.pairing, 0, k * b),
                            scratch: &mut part_mut(&mut out.scratch, 0, w_pass_scratch(width, b)),
                        },
                        batch.clone(),
                        &mut part_mut(&mut out.next, 0, batch.len() * bq),
                        WRun {
                            h: &mut part_mut(h, 0, 3 * width * m2),
                            tau: &mut part_mut(tau, 0, 3 * width * m2),
                            w: &mut part_mut(w, 0, 3 * width * bq),
                        },
                    )?;
                    out.got.calls.push(Call {
                        width,
                        dense,
                        columns,
                        rows: down(held, &mut out.host, &out.pairing, k * B)?,
                        w: down(held, &mut out.host, &out.next, batch.len() * bq)?,
                        batch,
                        walked,
                    });
                }
            }
        }
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Every check, over one run (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_walk_gives_the_stacks_rows_and_a_batchs_w() {
    let plan = water::run_on(H2CO.water(), BASES, Probe, ());
    let (_, bq, n_x) = lens(&plan.bus().shared);
    let got = &plan.output(Probe).got;
    let both = coordinates(n_x);
    let lambda = columns(bq);
    assert_eq!(got.calls.len(), CALLS.len(), "every call ran");

    for (width, stack) in &got.stacks {
        let (width, scale) = (*width, norm(stack));
        // ⟨W^x, Λ̇_j⟩, a column after another's.
        let cartesian: Vec<f64> = (lambda.chunks_exact(bq))
            .flat_map(|column| {
                (stack.chunks_exact(bq))
                    .map(move |w| w.iter().zip(column).map(|(a, b)| a * b).sum())
            })
            .collect();
        for (dense, q) in [false, true].into_iter().zip(&both) {
            let k = q.k();
            // A batch's W, Σ_x Q_ix W^x, over Qᵀ's columns.
            let q_batch = &q.rows()[BATCH.start * n_x..BATCH.end * n_x];
            let w_batch = matmul(stack, q_batch, bq, n_x, BATCH.len());
            for call in (got.calls.iter()).filter(|c| (c.width, c.dense) == (width, dense)) {
                let batch = &call.batch;
                let name = format!(
                    "runs of {width}, {} Q, {} columns, coordinates {batch:?}",
                    if dense { "dense" } else { "Cartesian" },
                    if call.columns { B } else { 0 }
                );

                // The runs walked: every one, the batch's atoms', or none.
                let every = (n_x / 3).div_ceil(width);
                let runs = match (call.columns, batch.is_empty(), dense) {
                    (true, ..) | (false, false, true) => every,
                    (false, true, _) => 0,
                    (false, false, false) => {
                        (batch.end - 1) / (3 * width) - batch.start / (3 * width) + 1
                    }
                };
                assert_eq!(call.walked, runs, "{name}: the runs walked");

                // The rows, Q ⟨W^x, Λ̇_j⟩ past what the block held.
                let asked = f64::from(u8::from(call.columns));
                let mut worst = 0.0_f64;
                for (j, column) in lambda.chunks_exact(bq).enumerate() {
                    let along = &cartesian[j * n_x..(j + 1) * n_x];
                    let want: Vec<f64> = (q.rows().chunks_exact(n_x))
                        .map(|row| {
                            HELD + asked * row.iter().zip(along).map(|(a, b)| a * b).sum::<f64>()
                        })
                        .collect();
                    let off = max_abs_diff(&call.rows[k * j..k * (j + 1)], &want);
                    worst = worst.max(off / (scale * norm(column)));
                }
                let off = max_abs_diff(&call.w, &w_batch[..batch.len() * bq]) / scale;
                println!(
                    "{name}: {runs} runs, the rows off {worst:.1e}, the W {off:.1e} (bar \
                     {BAR:e}), ‖W‖ {scale:.2e}"
                );
                assert!(worst <= BAR, "{name}: the rows are {worst:e} off");
                assert!(off <= BAR, "{name}: the W is {off:e} off");
            }
        }
    }
}
