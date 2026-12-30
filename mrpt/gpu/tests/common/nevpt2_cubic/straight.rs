//! N‴ along straight input lines (`docs/nevpt2_cubic.md`, "The
//! correlation energy's third derivative", eq. nabc's last term) at the
//! harness's [`Point`]: the symmetric trilinear form of F = E_corr + Φ,
//! Φ = ⟨z^c, f⟩ at the point's fixed z^c, over the inputs I = (h_MO, B_MO,
//! c), the root straight then normalized (the Rayleigh-normalized
//! functional F(h, B, c / |c|) at one root).
//!
//! - **The lines** ([`Lines::new`]): t_a = Σ_A a_A t_A over the point's
//!   tangents (`Point::along`), its CI part the root's tangent less its
//!   share along the root, so the line leaves the sphere at right angles.
//! - **The third** ([`straight_third`]): the mixed third central
//!   difference of F over I + α t_a + β t_b + γ t_c, the eight corners
//!   (±s, ±s, ±s) at s = h, 2h and 4h, F at each from the class walk's
//!   energies (`sc_adjoint` over SC's or PC's walk, PC at
//!   `point::PC_FLOOR`) and `zc::adjoint`'s Φ; the corners that coincide
//!   where two directions are one taken once. Its error is O(s²), so the
//!   ladder's ratio settles at 4 and R = D(h) + (D(h) − D(2h)) / 3.
//! - **The product's difference** ([`pairing_difference`]): the first
//!   central difference along t_c of ⟨t_a, H t_b⟩, the existing Hessian
//!   product's (`sc_hessian_product`, `pc_hessian_product`) at I + γ t_c,
//!   polarized, ¼ [⟨t₊, H t₊⟩ − ⟨t₋, H t₋⟩] over t± = t_a ± t_b where
//!   a ≠ b, the five-point stencil at γ = ±h, ±2h. The product takes a
//!   unit root: F is of degree 0 in c, so at λ = |c + γ u_c| its Hessian
//!   at c is the one at c / λ with the directions' CI parts divided by λ.
//!
//! - **N's share of b^A** ([`n_share`]): `cubic_response::n_share` over
//!   the product along every coordinate's tangent at the point, as a step
//!   takes it.
//!
//! One plan per call: the manager's B over the point's orbitals and
//! `water::Cas`'s strings and spare sigma; the inputs are the point's, on
//! the host.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use std::collections::HashMap;

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Plan, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mrpt::nevpt2::adjoint::{Functional, sc_adjoint};
use fb_mrpt::nevpt2::cubic_response::n_share::{NShare, n_share};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
    sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use fb_mrpt::nevpt2::zc;

use super::super::fd;
use super::super::nevpt2_water::{self as water, BATCH, Cas, Contraction, EriS, Run, Shared};
use super::point::{self, Point};

/// The ladder's steps, in units of the call's h.
pub(crate) const RUNGS: [f64; 3] = [1.0, 2.0, 4.0];
/// F's rounding, hartree: its value at one input moves by up to 5e-15
/// between runs over the eight corners' signed sum (the walks' reductions
/// in another order), so 2e-15 a value; the corners' weights sum to
/// 1 / s³, so D's rounding is `SIGMA_E / s³`.
pub(crate) const SIGMA_E: f64 = 2e-15;

/// The directions' seeds, a, b and c.
pub(crate) const SEEDS: [u64; 3] = [52_270, 52_271, 52_272];
/// The triples, as indices into [`SEEDS`].
pub(crate) const TRIPLES: [[usize; 3]; 3] = [[0, 0, 0], [0, 0, 1], [0, 1, 2]];
/// The pairs, as indices into [`directions`].
pub(crate) const PAIRS: [(usize, usize); 2] = [(0, 1), (1, 2)];

/// The directions a, b and c at `p`: each seed's unit direction, under SC
/// in the molecule's plane (each atom's move less its share along the
/// normal, then normalized), so it keeps the point's Cs symmetry and no
/// line has an a′–a″ part.
pub(crate) fn directions(p: &Point) -> [Vec<f64>; 3] {
    let at: Vec<[f64; 3]> = (p.water.molecule.atoms().iter())
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let (u, v) = (
        [0, 1, 2].map(|k| at[1][k] - at[0][k]),
        [0, 1, 2].map(|k| at[2][k] - at[0][k]),
    );
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let norm = n.iter().map(|x| x * x).sum::<f64>().sqrt();
    let n = n.map(|x| x / norm);
    SEEDS.map(|seed| {
        let mut d = fd::direction(seed, p.coordinates());
        if p.contraction == Contraction::Sc {
            for atom in d.chunks_mut(3) {
                let along: f64 = atom.iter().zip(&n).map(|(x, y)| x * y).sum();
                atom.iter_mut().zip(&n).for_each(|(x, y)| *x -= along * y);
            }
            let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            d.iter_mut().for_each(|x| *x /= norm);
        }
        d
    })
}

/// A line's ḣ, Ḃ and ċ.
#[derive(Clone)]
pub(crate) struct Line {
    pub h: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
}

/// The three lines of a triple, t_a, t_b and t_c, and which coincide.
pub(crate) struct Lines {
    pub lines: [Line; 3],
    /// Each line's first equal line, its own index where none before it is.
    pub same: [usize; 3],
}

impl Lines {
    /// The lines along the unit coordinate directions `(a, b, c)` at `p`
    /// (the module's "The lines").
    pub(crate) fn new(p: &Point, (a, b, c): (&[f64], &[f64], &[f64])) -> Self {
        let dirs = [a, b, c];
        let same = [0, 1, 2].map(|k| (0..=k).find(|&j| dirs[j] == dirs[k]).unwrap_or(k));
        Self {
            lines: dirs.map(|d| line(p, d)),
            same,
        }
    }
}

/// The line along the coordinate direction `d` at `p`: t_d, its CI part
/// less its share along the root.
fn line(p: &Point, d: &[f64]) -> Line {
    let t = p.along(d);
    let along: f64 = p.root.iter().zip(&t.c_dot).map(|(x, y)| x * y).sum();
    let c = (t.c_dot.iter().zip(&p.root))
        .map(|(d, r)| d - along * r)
        .collect();
    Line {
        h: t.h_dot,
        b: t.b_dot,
        c,
    }
}

/// A triple's third (the module's "The third").
#[derive(Clone, Copy, Debug)]
pub(crate) struct Third {
    /// D at each of [`RUNGS`].
    pub ladder: [f64; 3],
    /// R = D(h) + (D(h) − D(2h)) / 3.
    pub value: f64,
    /// (D(4h) − D(2h)) / (D(2h) − D(h)).
    pub ratio: f64,
    /// R's error bar: the ladder's spread |D(h) − D(2h)| and D(h)'s
    /// rounding, [`SIGMA_E`] / h³.
    pub error: f64,
}

/// What a plan computes.
enum Ask {
    /// The mixed third at the step.
    Third(f64),
    /// The product's pairing's first difference at the step.
    Pairing(f64),
    /// N's share of b^A along each of the lines, at the point.
    Share(Vec<Line>),
}

impl Ask {
    /// The directions the product holds at once.
    fn width(&self) -> usize {
        match self {
            Self::Share(lines) => lines.len().max(K),
            _ => K,
        }
    }
}

/// The plan's extra: the point's inputs, z^c, the lines and the ask.
struct Job {
    contraction: Contraction,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    root: Vec<f64>,
    zc: Vec<f64>,
    lines: Lines,
    ask: Ask,
}

/// The directions the product takes at once.
const K: usize = 2;

struct Bufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pool: HeldPool,
}

struct ProbeOutput {
    cas: Cas,
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Vec<f64>,
    share: Option<NShare>,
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

fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let (got, e) = download_at(held.gpu(0).stream(), device, (0, len), e)?;
    *end = Some(e);
    Ok(got)
}

/// `x + Σ_k w_k v_k`.
fn moved(x: &[f64], terms: &[(f64, &[f64])]) -> Vec<f64> {
    let mut out = x.to_vec();
    for (w, v) in terms {
        out.iter_mut().zip(*v).for_each(|(o, v)| *o += w * v);
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The contraction's product at `bufs`' inputs and z along the first
/// `count` of its directions into `bufs.product`, over `dim` determinants.
fn product(
    held: &mut Held<'_>,
    f: &Functional,
    (contraction, floor, lwork): (Contraction, f64, usize),
    (spare, sets): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    bufs: &mut Bufs,
    scratch: &mut impl DeviceSliceMut<f64>,
    (count, dim): (usize, usize),
) -> Status {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, qm2, len) = (m * m, q * m * m, count * product_len(f, dim));
    let gpu = held.gpu(0);
    let integrals = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
    let directions = (
        part(&bufs.h_dot, 0, count * m2),
        part(&bufs.b_dot, 0, count * qm2),
        part(&bufs.c_dot, 0, count * dim),
    );
    match contraction {
        Contraction::Sc => {
            let none = part(&bufs.h_mo, 0, 0);
            sc_hessian_product(
                gpu,
                f,
                integrals,
                (&mut *spare, sets),
                part(&bufs.vector, 0, dim),
                part(&bufs.z, 0, m2),
                BATCH,
                directions,
                (none, none, part(&bufs.h_mo, 0, 0)),
                (&mut part_mut(&mut bufs.product, 0, len), false),
                (&mut bufs.host, &mut bufs.work),
                scratch,
            )?;
        }
        Contraction::Pc => {
            pc_hessian_product(
                gpu,
                f,
                integrals,
                (&mut *spare, sets),
                part(&bufs.vector, 0, dim),
                part(&bufs.z, 0, m2),
                (BATCH, floor, lwork),
                directions,
                &mut part_mut(&mut bufs.product, 0, len),
                (
                    &mut bufs.host,
                    &mut bufs.host_info,
                    &mut bufs.work,
                    &bufs.pool,
                ),
                scratch,
                &mut bufs.info,
            )?;
        }
    }
    Ok(())
}

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "straight";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Job>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Job>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let width = s.extra.ask.width();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (need, host, work) = match s.extra.contraction {
            Contraction::Sc => sc_hessian_product_scratch(&f, &spans, K, BATCH)?,
            Contraction::Pc => pc_hessian_product_scratch(&f, &spans, K, (BATCH, s.lwork))?,
        };
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let pool = match s.extra.contraction {
            Contraction::Sc => Vec::new(),
            Contraction::Pc => (pc_hessian_product_pool(&f.counts, 1))
                .map(|len| budget.heap(len))
                .collect(),
        };
        Ok(ProbeOutput {
            cas,
            scratch: Some(scratch),
            bufs: Bufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                h_dot: dev(width * m2),
                b_dot: dev(width * qm2),
                c_dot: dev(width * dim),
                z: dev(m2),
                product: dev(width * product_len(&f, dim)),
                arrays: dev(f.arrays_len()),
                bars: dev(f.arrays_len()),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(dim),
                w_act: dev(f.counts.act.pow(2)),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(width * product_len(&f, dim)))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pool: HeldPool::new(pool),
            },
            got: Vec::new(),
            share: None,
        })
    }

    #[expect(clippy::too_many_lines, reason = "the two asks, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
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
        let floor = match job.contraction {
            Contraction::Sc => 0.0,
            Contraction::Pc => point::PC_FLOOR,
        };
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got, got_share) = (&mut out.bufs, &mut out.got, &mut out.share);
        out.cas.run(s, manager, held, lease, |held, p| {
            upload(held, &job.zc, &mut bufs.z, &mut bufs.host)?;
            let [ta, tb, tc] = &job.lines.lines;
            let unit = |c: &[f64]| {
                let norm = dot(c, c).sqrt();
                (c.iter().map(|x| x / norm).collect::<Vec<f64>>(), norm)
            };
            match job.ask {
                Ask::Third(h) => {
                    // F at I + h Σ_k w_k t_k over the distinct lines.
                    let mut at = |held: &mut Held<'_>, w: [f64; 3]| -> Result<f64> {
                        let along = |pick: fn(&Line) -> &[f64]| -> Vec<(f64, &[f64])> {
                            (0..3)
                                .map(|k| (h * w[k], pick(&job.lines.lines[k])))
                                .collect()
                        };
                        let hs = moved(&job.h_mo, &along(|l| &l.h));
                        let bs = moved(&job.b_mo, &along(|l| &l.b));
                        let (cs, _) = unit(&moved(&job.root, &along(|l| &l.c)));
                        upload(held, &hs, &mut bufs.h_mo, &mut bufs.host)?;
                        upload(held, &bs, &mut bufs.b_mo, &mut bufs.host)?;
                        upload(held, &cs, &mut bufs.vector, &mut bufs.host)?;
                        let gpu = held.gpu(0);
                        let (energies, _) = sc_adjoint(
                            gpu,
                            &f,
                            (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                            p.sets,
                            (&part(&bufs.vector, 0, dim), Parity::None),
                            |x, bars, lambda, host, scratch| {
                                water::walk_at(
                                    (job.contraction, floor),
                                    gpu,
                                    &f,
                                    (x, bars, lambda, host, scratch),
                                    (&mut bufs.host_info, &mut bufs.info),
                                )
                            },
                            (&mut bufs.arrays, &mut bufs.bars),
                            (
                                &mut part_mut(&mut bufs.h_bar, 0, m2),
                                &mut part_mut(&mut bufs.lambda, 0, qm2),
                                &mut part_mut(&mut bufs.y, 0, dim),
                            ),
                            &mut bufs.host,
                            &mut scratch,
                        )?;
                        let phi = zc::adjoint(
                            gpu,
                            &f,
                            (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                            (&mut *p.spare, p.sets),
                            (&[1.0], part(&bufs.vector, 0, dim)),
                            part(&bufs.z, 0, m2),
                            (
                                &mut part_mut(&mut bufs.h_bar, 0, m2),
                                &mut part_mut(&mut bufs.lambda, 0, qm2),
                                &mut part_mut(&mut bufs.y, 0, dim),
                                &mut bufs.w_act,
                            ),
                            (&mut bufs.host, &mut bufs.work),
                            &mut scratch,
                        )?;
                        Ok(energies.total + phi)
                    };
                    let same = job.lines.same;
                    let mut seen: HashMap<[i64; 3], f64> = HashMap::new();
                    for rung in RUNGS {
                        let mut d = 0.0;
                        for corner in 0..8_u32 {
                            let sign = |k: u32| if corner >> k & 1 == 0 { 1.0 } else { -1.0 };
                            let signs = [sign(0), sign(1), sign(2)];
                            // The move's weight on each distinct line, in units of h.
                            let mut w = [0.0; 3];
                            for k in 0..3 {
                                w[same[k]] += rung * signs[k];
                            }
                            let key = w.map(|x| x as i64);
                            let value = if let Some(&v) = seen.get(&key) {
                                v
                            } else {
                                let v = at(held, w)?;
                                seen.insert(key, v);
                                v
                            };
                            d += signs.iter().product::<f64>() * value;
                        }
                        got.push(d / (8.0 * (rung * h).powi(3)));
                    }
                }
                Ask::Pairing(h) => {
                    // ⟨t, H t⟩ at I + γ t_c, each t of `pairs` with its sign.
                    let pairs: Vec<(f64, Line)> = match job.lines.same[1] == 0 {
                        true => vec![(1.0, ta.clone())],
                        false => [(0.25, 1.0), (-0.25, -1.0)]
                            .into_iter()
                            .map(|(weight, sign)| {
                                let l = |x: &[f64], y: &[f64]| moved(x, &[(sign, y)]);
                                (
                                    weight,
                                    Line {
                                        h: l(&ta.h, &tb.h),
                                        b: l(&ta.b, &tb.b),
                                        c: l(&ta.c, &tb.c),
                                    },
                                )
                            })
                            .collect(),
                    };
                    let count = pairs.len();
                    let len = count * product_len(&f, dim);
                    let mut difference = 0.0;
                    // Each term over W h as it lands, not `accumulate`'s one division.
                    for &(o, weight) in FIRST_5.points() {
                        let (o, weight) = (f64::from(o), f64::from(weight));
                        let g = o * h;
                        let hs = moved(&job.h_mo, &[(g, &tc.h)]);
                        let bs = moved(&job.b_mo, &[(g, &tc.b)]);
                        let (cs, lambda) = unit(&moved(&job.root, &[(g, &tc.c)]));
                        upload(held, &hs, &mut bufs.h_mo, &mut bufs.host)?;
                        upload(held, &bs, &mut bufs.b_mo, &mut bufs.host)?;
                        upload(held, &cs, &mut bufs.vector, &mut bufs.host)?;
                        let stack = |pick: fn(&Line) -> &[f64], scale: f64| -> Vec<f64> {
                            (pairs.iter())
                                .flat_map(|(_, l)| pick(l).iter().map(move |x| scale * x))
                                .collect()
                        };
                        let (hd, bd, cd) = (
                            stack(|l| &l.h, 1.0),
                            stack(|l| &l.b, 1.0),
                            stack(|l| &l.c, 1.0 / lambda),
                        );
                        upload(held, &hd, &mut bufs.h_dot, &mut bufs.host)?;
                        upload(held, &bd, &mut bufs.b_dot, &mut bufs.host)?;
                        upload(held, &cd, &mut bufs.c_dot, &mut bufs.host)?;
                        product(
                            held,
                            &f,
                            (job.contraction, floor, s.lwork),
                            (&mut *p.spare, p.sets),
                            bufs,
                            &mut scratch,
                            (count, dim),
                        )?;
                        let product = download(held, &bufs.product, len, &mut bufs.host)?;
                        // ⟨t, product(t)⟩ over ḣ̄, Λ̇ and ẏ, each field over
                        // the directions in turn.
                        let mut pairing = 0.0;
                        for (k, (w, _)) in pairs.iter().enumerate() {
                            let (mut at, mut value) = (0, 0.0);
                            for (t, n) in [(&hd, m2), (&bd, qm2), (&cd, dim)] {
                                let p = &product[at + k * n..at + (k + 1) * n];
                                value += dot(&t[k * n..(k + 1) * n], p);
                                at += count * n;
                            }
                            pairing += w * value;
                        }
                        difference += weight * pairing / (f64::from(FIRST_5.denominator()) * h);
                    }
                    got.push(difference);
                }
                Ask::Share(ref lines) => {
                    upload(held, &job.h_mo, &mut bufs.h_mo, &mut bufs.host)?;
                    upload(held, &job.b_mo, &mut bufs.b_mo, &mut bufs.host)?;
                    upload(held, &job.root, &mut bufs.vector, &mut bufs.host)?;
                    let stack = |pick: fn(&Line) -> &[f64]| -> Vec<f64> {
                        lines.iter().flat_map(|l| pick(l).iter().copied()).collect()
                    };
                    upload(held, &stack(|l| &l.h), &mut bufs.h_dot, &mut bufs.host)?;
                    upload(held, &stack(|l| &l.b), &mut bufs.b_dot, &mut bufs.host)?;
                    upload(held, &stack(|l| &l.c), &mut bufs.c_dot, &mut bufs.host)?;
                    let count = lines.len();
                    product(
                        held,
                        &f,
                        (job.contraction, floor, s.lwork),
                        (&mut *p.spare, p.sets),
                        bufs,
                        &mut scratch,
                        (count, dim),
                    )?;
                    *got_share = Some(n_share(
                        held.gpu(0),
                        &f,
                        part(&bufs.product, 0, count * product_len(&f, dim)),
                        dim,
                        &mut bufs.host,
                    )?);
                }
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// One plan at `p` over `lines` for `ask`: what its probe pushed.
fn run(p: &Point, lines: Lines, ask: Ask) -> Vec<f64> {
    plan(p, lines, ask).output(Probe).got.clone()
}

/// One plan at `p` over `lines` for `ask`, run.
fn plan(p: &Point, lines: Lines, ask: Ask) -> Plan<Run<ProbeOutput, Job>> {
    let mut w = p.case.water();
    w.c.clone_from(&p.water.c);
    let job = Job {
        contraction: p.contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        zc: p.multipliers.zc.clone(),
        lines,
        ask,
    };
    water::run_on(w, p.case.bases, Probe, job)
}

/// N‴(t_a, t_b, t_c) at `p` along the unit coordinate directions `dirs`,
/// at the ladder's first step `h` (the module's "The third").
///
/// # Panics
/// If the plan fails.
pub(crate) fn straight_third(p: &Point, dirs: (&[f64], &[f64], &[f64]), h: f64) -> Third {
    let d = run(p, Lines::new(p, dirs), Ask::Third(h));
    let ladder = [d[0], d[1], d[2]];
    Third {
        ladder,
        value: d[0] + (d[0] - d[1]) / 3.0,
        ratio: (d[2] - d[1]) / (d[1] - d[0]),
        error: (d[0] - d[1]).abs() + SIGMA_E / h.powi(3),
    }
}

/// The five-point first difference along t_c of ⟨t_a, H t_b⟩ at `p`, at
/// the step `h` (the module's "The product's difference").
///
/// # Panics
/// If the plan fails.
pub(crate) fn pairing_difference(p: &Point, dirs: (&[f64], &[f64], &[f64]), h: f64) -> f64 {
    run(p, Lines::new(p, dirs), Ask::Pairing(h))[0]
}

/// N's share of b^A at `p` along every coordinate's tangent
/// (`cubic_response::n_share`).
///
/// # Panics
/// If the plan fails.
pub(crate) fn n_share_at(p: &Point) -> NShare {
    let n3 = p.coordinates();
    let lines = (0..n3)
        .map(|x| {
            let mut d = vec![0.0; n3];
            d[x] = 1.0;
            line(p, &d)
        })
        .collect();
    let dirs = vec![0.0; n3];
    let plan = plan(p, Lines::new(p, (&dirs, &dirs, &dirs)), Ask::Share(lines));
    plan.output(Probe).share.clone().expect("the share ran")
}
