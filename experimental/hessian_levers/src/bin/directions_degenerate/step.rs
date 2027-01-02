//! The step that makes the degenerate pairs' part one way, over a plan of
//! its own: today's with every Ḃ held, or a batch of pairs a walk.

use std::sync::Arc;
use std::time::Instant;

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, LockId, ManagerId,
    PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, part, part_mut,
    split_at_mut, syevd_lwork,
};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::turn_read;
use fb_hessian_levers::{Eri, EriBus, EriStep, Fit, Reference};
use fb_integrals::df_eri::EriManager;
use fb_mrpt::class::Batch;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::nevpt2::hessian::{degenerate_scratch, degenerate_terms};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product_pool, pc_hessian_product_scratch, qd_pc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use fb_recipes::congruence;

use crate::probe::Room;
use crate::terms::{self, Terms};
use crate::transform::{Extents, one_index};
use crate::{relative, seeded};

const GPU0: usize = 0;

/// How Ḃ is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// Every coordinate's on the card, by the crate's own function.
    Today,
    /// As W, an atom of it at a time, and T; so many pairs a walk.
    Batch(usize),
    /// No part: the point's B alone.
    Point,
    /// [`probe`](crate::probe)'s products, then both callers on one B.
    Probe,
}

/// A QD state's W (`n × n`) and weight slot, ẇ^j_r at `r + n j`.
pub struct Qd {
    pub w: Vec<f64>,
    pub w_dot: Vec<f64>,
}

/// A converged point, and the coordinates' seeded stacks.
pub struct State {
    pub fit: Fit,
    pub f: Functional,
    pub sets: (StringSet, StringSet),
    pub n_atom: usize,
    /// C, `n_ao × n_mo`, h over the AOs, and every root's CI vector.
    pub c: Vec<f64>,
    pub h: Vec<f64>,
    pub vectors: Vec<f64>,
    pub weights: Vec<f64>,
    pub qd: Option<Qd>,
    pub pairs: Vec<[usize; 2]>,
    /// φ^P_i and d^P_i, `i + k P`.
    pub phi: Vec<f64>,
    pub split: Vec<f64>,
    /// ḣ, W, T and ċ, a coordinate after another, none of them symmetric.
    pub h_dot: Vec<f64>,
    pub w: Vec<f64>,
    pub t: Vec<f64>,
    pub c_dot: Vec<f64>,
}

/// `n` runs of `len` seeded doubles, each of unit norm.
fn units(seed: u64, n: usize, len: usize) -> Vec<f64> {
    let mut all = seeded(seed, n * len);
    for run in all.chunks_mut(len) {
        let norm = run.iter().map(|x| x * x).sum::<f64>().sqrt();
        run.iter_mut().for_each(|x| *x /= norm);
    }
    all
}

impl State {
    /// `reference`'s point, `pairs` forced on it, and at more than one root
    /// the QD state W = R Rᵀ of a seeded unit R.
    ///
    /// # Errors
    /// `InvalidConfig` with no CASSCF in the reference.
    pub fn new(reference: &Reference, pairs: &[[usize; 2]]) -> Result<State> {
        let active = (reference.active.as_ref())
            .ok_or_else(|| Error::config("the reference holds no CASSCF"))?;
        let fit = Fit::new(reference);
        let (m, q) = (reference.n_ao, fit.dims.n_aux);
        let n_atom = reference.molecule.natoms() as usize;
        let (k, n) = (3 * n_atom, active.weights.len());
        let tenth = |x: Vec<f64>| -> Vec<f64> { x.iter().map(|x| 0.1 * x).collect() };
        let qd = (n > 1).then(|| {
            let r = units(20, 1, n);
            let mut w_dot = tenth(seeded(21, k * n));
            for d in w_dot.chunks_mut(n) {
                let mean = d.iter().sum::<f64>() / n as f64;
                d.iter_mut().for_each(|x| *x -= mean);
            }
            Qd {
                w: (0..n * n).map(|e| r[e % n] * r[e / n]).collect(),
                w_dot,
            }
        });
        Ok(State {
            f: Functional {
                counts: Counts {
                    aux: q,
                    core: active.n_core,
                    act: active.n_act,
                    virt: m - active.n_core - active.n_act,
                },
                frozen: 0,
                electrons: active.electrons.0 + active.electrons.1,
                tile_bytes: TILE_BYTES,
            },
            sets: (
                StringSet::new(active.n_act, active.electrons.0)?,
                StringSet::new(active.n_act, active.electrons.1)?,
            ),
            n_atom,
            c: active.c.clone(),
            h: reference.core_hamiltonian(),
            vectors: active.ci.clone(),
            weights: active.weights.clone(),
            qd,
            pairs: pairs.to_vec(),
            phi: tenth(seeded(22, k * pairs.len())),
            split: tenth(seeded(23, k * pairs.len())),
            h_dot: units(24, k, m * m),
            w: units(25, k, q * m * m),
            t: units(26, k, m * m),
            c_dot: units(27, k, active.ci.len()),
            fit,
        })
    }

    pub fn k(&self) -> usize {
        3 * self.n_atom
    }
}

/// What a run leaves on the host.
#[derive(Clone)]
pub struct Made {
    pub terms: Terms,
    /// B, for [`Way::Point`].
    pub b_mo: Vec<f64>,
    /// ⟨Ḃ_i, Λ̇_P⟩ on the same Λ̇ as `terms.pairing`, Ḃ formed an atom at
    /// a time; empty for today's.
    pub direct: Vec<f64>,
    /// To the device's end of `degenerate_terms`, `direct`'s left out.
    pub seconds: f64,
    pub held: u64,
    pub scratch: u64,
    pub host: u64,
}

struct Spans {
    strings: StringSpans,
    sigma: SigmaSpans,
    c: Span<f64>,
    h_mo: Span<f64>,
    b_mo: Span<f64>,
    vectors: Span<f64>,
    h_dot: Span<f64>,
    /// Today's every Ḃ, or T.
    b_or_t: Span<f64>,
    c_dot: Span<f64>,
    info: Span<i32>,
    tenants: Span<f64>,
    work: Span<f64>,
    io: Span<f64>,
    end: Span<f64>,
    h_info: Span<i32>,
    h_work: Span<f64>,
    lwork: usize,
    /// Device bytes before `tenants`, and after; pinned without the seeded
    /// stacks' way up.
    bytes: [usize; 3],
}

fn layout(s: &State, way: Way, lwork: usize) -> Result<(Spans, Layout, Layout)> {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let f = &s.f;
    let (m, n_ao, k, n) = (f.n_mo(), s.fit.dims.n_ao, s.k(), s.weights.len());
    let (m2, bq, ny) = (m * m, f.counts.aux * m * m, s.vectors.len());
    let strings = StringSpans::new(&mut device, &mut pinned, &s.sets, true);
    let sigma = SigmaSpans::new(&mut device, &s.sets.0, &s.sets.1)?;
    let settings = (Batch::Budget, lwork);
    let product = match s.qd {
        None => pc_hessian_product_scratch(f, &sigma, 1, settings)?,
        Some(_) => qd_pc_hessian_product_scratch(f, &sigma, n, 1, settings)?,
    };
    let mut dev = |len: usize| device.span::<f64>(len);
    let [c, h_mo, b_mo, vectors] = [n_ao * m, m2, bq, ny].map(&mut dev);
    let stack = match way {
        Way::Today => k * bq,
        Way::Batch(_) | Way::Point => k * m2,
        Way::Probe => k * (bq + m2),
    };
    let [h_dot, b_or_t, c_dot] = [k * m2, stack, k * ny].map(&mut dev);
    let info = device.span(1);
    let held = device.bytes();
    let (tenants, end) = match way {
        Way::Today => degenerate_scratch(f, ny, k),
        Way::Batch(b) => terms::scratch_len(f, ny, k, b),
        Way::Point => (0, 0),
        Way::Probe => {
            let (one, two) = (
                degenerate_scratch(f, ny, k),
                terms::scratch_len(f, ny, k, 1),
            );
            (one.0.max(two.0), one.1.max(two.1))
        }
    };
    let tenants = device.span(tenants);
    // An atom's W^x in the product's place; and the point's own making.
    let most = product
        .0
        .max(3 * bq + 3 * s.pairs.len())
        .max(n_ao * n_ao + n_ao * m);
    let work = device.span(most);
    let end = pinned.span(end.max(product.1));
    let (h_info, h_work) = (pinned.span(1), pinned.span(product.2));
    let host = pinned.bytes();
    let io = pinned.span((3 * bq).max(k * ny).max(k * m2));
    let bytes = [held, device.bytes() - held, host];
    let spans = Spans {
        strings,
        sigma,
        c,
        h_mo,
        b_mo,
        vectors,
        h_dot,
        b_or_t,
        c_dot,
        info,
        tenants,
        work,
        io,
        end,
        h_info,
        h_work,
        lwork,
        bytes,
    };
    Ok((spans, device, pinned))
}

/// The step's output: its plan's spans until it runs, then what it made.
pub struct Output {
    spans: Option<Spans>,
    pool: HeldPool,
    /// [`Way::Probe`]'s, of 1.0 and of NaN.
    filled: Vec<HeldPool>,
    pool_bytes: u64,
    made: Option<Made>,
}

struct Parts {
    ledger: Ledger,
    locks: Arc<Locks>,
    shared: Shared,
    eri: Slot<Eri>,
    pairs: Slot<Output>,
}

struct Shared {
    state: Arc<State>,
    way: Way,
    floor: f64,
    /// Another plan's B, for [`Way::Probe`].
    other: Vec<f64>,
    /// The bus's own, for the solver's size query.
    locks: Arc<Locks>,
}

impl Bus for Parts {
    type Shared = Shared;
    fn shared(&self) -> &Self::Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

impl EriBus for Parts {
    fn fit(shared: &Self::Shared) -> &Fit {
        &shared.state.fit
    }
    fn eri(&self) -> &Slot<Eri> {
        &self.eri
    }
}

#[derive(Clone, Copy)]
struct PairsStep;

pub fn whole<D: DeviceSlice<f64>>(d: &D) -> Part<'_, f64> {
    part(d, 0, d.len())
}

pub fn up(
    gpu: &GpuResources,
    from: &[f64],
    to: &mut impl DeviceSliceMut<f64>,
    io: &mut Option<PinnedScratch<'_, f64>>,
) -> Status {
    let mut end = io.take().expect("the host end is home");
    end[..from.len()].copy_from_slice(from);
    *io = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(to, 0, from.len()), end)?
    )?);
    Ok(())
}

impl Step<Parts> for PairsStep {
    const NAME: &'static str = "directions_degenerate";
    type Output = Output;
    type Reads = (EriStep,);
    type Request = ();

    fn slot(bus: &Parts) -> &Slot<Output> {
        &bus.pairs
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, Parts, Self>) {
        let m = shared.state.f.n_mo();
        let (device, pinned) = EriManager::transform_least(&shared.state.fit.dims, (m, m));
        on.bytes(EriStep, device, pinned);
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Output> {
        let _lowerings = Lowerings::scope();
        let s = &shared.state;
        let a = s.f.counts.act;
        let lwork = syevd_lwork(1..=a.pow(3).max(2 * a * a), |n| {
            shared.locks.query(budget, GPU0, |gpu| gpu.syevd_lwork(n))
        })?;
        let (spans, device, pinned) = layout(s, shared.way, lwork)?;
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        let lens: Vec<usize> = pc_hessian_product_pool(&s.f.counts, s.weights.len()).collect();
        let slabs = lens.iter().map(|&len| budget.heap(len)).collect();
        let filled = match shared.way {
            Way::Probe => &[1.0, f64::NAN][..],
            _ => &[],
        };
        let filled = (filled.iter())
            .map(|&v| {
                let slab = |&len: &usize| {
                    let mut slab = budget.heap(len);
                    slab.fill(v);
                    slab
                };
                HeldPool::new(lens.iter().map(slab).collect())
            })
            .collect();
        Ok(Output {
            filled,
            spans: Some(spans),
            pool: HeldPool::new(slabs),
            pool_bytes: 8 * lens.iter().sum::<usize>() as u64,
            made: None,
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the point, the stacks, then the part"
    )]
    fn compute(
        out: &mut Output,
        view: &View<'_, Parts, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let _lowerings = Lowerings::scope();
        let shared = view.shared();
        let s = &*shared.state;
        let eri = view.read(EriStep);
        let spans = out.spans.take().expect("laid out once");
        let dev = |span: Span<f64>| lease.device(GPU0, span);
        let (alpha, beta) = (spans.strings).carve(held.gpu(GPU0).stream(), &s.sets, lease)?;
        let strings = (&alpha, beta.as_ref().unwrap_or(&alpha));
        let mut sigma = spans.sigma.carve(lease, GPU0);
        let (mut c, mut h_mo, mut b_mo) = (dev(spans.c), dev(spans.h_mo), dev(spans.b_mo));
        let (mut vectors, mut h_dot) = (dev(spans.vectors), dev(spans.h_dot));
        let (mut b_or_t, mut c_dot) = (dev(spans.b_or_t), dev(spans.c_dot));
        let mut info = lease.device(GPU0, spans.info);
        let (mut tenants, mut work) = (dev(spans.tenants), dev(spans.work));
        let mut io = Some(lease.pinned(GPU0, spans.io));
        let (m, n_ao, k) = (s.f.n_mo(), s.fit.dims.n_ao, s.k());
        let (m2, bq) = (m * m, s.f.counts.aux * m * m);
        let e = Extents::new(m, s.f.counts.aux);

        // The point.
        let gpu = held.gpu(GPU0);
        up(gpu, &s.c, &mut c, &mut io)?;
        up(gpu, &s.vectors, &mut vectors, &mut io)?;
        up(gpu, &s.h_dot, &mut h_dot, &mut io)?;
        up(gpu, &s.c_dot, &mut c_dot, &mut io)?;
        {
            let (mut h, mut half) = split_at_mut(&mut work, n_ao * n_ao);
            up(gpu, &s.h, &mut h, &mut io)?;
            congruence(
                gpu,
                (m, n_ao, n_ao, m),
                (OP_T, &c),
                &h,
                (OP_N, &c),
                (1.0, 0.0),
                &mut half,
                &mut h_mo,
            )?;
        }
        let mut slab = io.take().expect("the host end is home");
        let c_m = (whole(&c), m);
        eri.manager.transform(
            &s.fit.dims,
            &s.fit.basis,
            held,
            c_m,
            c_m,
            (None, &mut slab[..bq]),
        )?;
        let gpu = held.gpu(GPU0);
        let b_all = &mut part_mut(&mut b_mo, 0, bq);
        io = Some(turn_read!(gpu.stream().upload(b_all, slab)?)?);

        // Today's Ḃ_i = W_i + O(B, T_i), or T.
        match shared.way {
            Way::Batch(_) => up(gpu, &s.t, &mut b_or_t, &mut io)?,
            Way::Point => {
                let end = io.take().expect("the host end is home");
                let end = turn_read!(gpu.stream().download(end, &b_mo)?)?;
                out.made = Some(Made {
                    terms: Terms::default(),
                    b_mo: end[..bq].to_vec(),
                    direct: Vec::new(),
                    seconds: 0.0,
                    held: 0,
                    scratch: 0,
                    host: 0,
                });
                return Ok(());
            }
            Way::Today | Way::Probe => {
                for i in 0..k {
                    up(gpu, &s.t[i * m2..(i + 1) * m2], &mut work, &mut io)?;
                    let mut b_i = part_mut(&mut b_or_t, i * bq, bq);
                    up(gpu, &s.w[i * bq..(i + 1) * bq], &mut b_i, &mut io)?;
                    one_index(gpu, e, &whole(&b_mo), &part(&work, 0, m2), &mut b_i)?;
                }
                if shared.way == Way::Probe {
                    up(
                        gpu,
                        &s.t,
                        &mut part_mut(&mut b_or_t, k * bq, k * m2),
                        &mut io,
                    )?;
                }
            }
        }

        let mut end = Some(lease.pinned(GPU0, spans.end));
        let mut h_info = Some(lease.pinned(GPU0, spans.h_info));
        let mut h_work = lease.pinned(GPU0, spans.h_work);
        let qd = (s.qd.as_ref()).map(|qd| (&s.weights[..], &qd.w[..], Some(&qd.w_dot[..])));
        let settings = (Batch::Budget, shared.floor, spans.lwork);
        let along = (&s.pairs[..], &s.phi[..], &s.split[..], 0.0);
        if shared.way == Way::Probe {
            let down = |x: &DeviceScratch<'_, f64>, io: &mut Option<PinnedScratch<'_, f64>>| {
                let end = io.take().expect("the host end is home");
                let end = turn_read!(gpu.stream().download(end, x)?)?;
                let got = end[..x.len()].to_vec();
                *io = Some(end);
                Ok::<_, Error>(got)
            };
            let (h, b) = (down(&h_mo, &mut io)?, down(&b_mo, &mut io)?);
            let [ones, nans] = &out.filled[..] else {
                unreachable!("made in mem_budget")
            };
            Room {
                sigma: &mut sigma,
                strings,
                vectors: &vectors,
                tenants: &mut tenants,
                work: &mut work,
                info: &mut info,
                io: &mut io,
                end: &mut end,
                h_info: &mut h_info,
                h_work: &mut h_work,
                pools: [&out.pool, ones, nans],
                lwork: spans.lwork,
            }
            .run(gpu, s, (&h, &b, &shared.other), shared.floor)?;
        }
        gpu.stream().sync()?;
        let start = Instant::now();
        let (mut direct, mut checking) = (Vec::new(), 0.0);
        let b_and_t = whole(&b_or_t);
        let (b_dot, t) = match shared.way {
            Way::Probe => (part(&b_and_t, 0, k * bq), part(&b_and_t, k * bq, k * m2)),
            _ => (b_and_t, b_and_t),
        };
        // The probe's calls in turn on its one B: today's, the copy's and
        // today's again.
        let calls = match shared.way {
            Way::Probe => vec![Way::Today, Way::Batch(1), Way::Today],
            way => vec![way],
        };
        let mut each: Vec<Terms> = Vec::new();
        for way in calls {
            each.push(match way {
                Way::Point | Way::Probe => unreachable!("its own branch"),
                Way::Today => {
                    let got = degenerate_terms(
                        gpu,
                        &s.f,
                        (whole(&h_mo), whole(&b_mo)),
                        (&mut sigma, strings),
                        (whole(&vectors), qd),
                        settings,
                        along,
                        (whole(&h_dot), b_dot, whole(&c_dot)),
                        &mut tenants,
                        (&mut end, &mut h_info, &mut h_work[..], &out.pool),
                        &mut work,
                        &mut info,
                    )?;
                    Terms {
                        part: got.part,
                        rotation_shift: got.rotation_shift,
                        ..Terms::default()
                    }
                }
                Way::Batch(b) => {
                    // A walk over the atoms: W^x stands on the host here, where a
                    // derivative pass makes it on the card.
                    let mut walk = |gpu: &GpuResources,
                                    lambda: Part<'_, f64>,
                                    column: &mut PartMut<'_, f64>,
                                    run: &mut _| {
                        let narrow = |n: usize| i32::try_from(n).expect("a 32-bit extent");
                        let (count, bqi, ki) = (lambda.len() / bq, narrow(bq), narrow(k));
                        let base = direct.len();
                        direct.resize(base + count * k, 0.0);
                        for atom in 0..s.n_atom {
                            let w = &s.w[3 * atom * bq..3 * (atom + 1) * bq];
                            up(gpu, w, run, &mut io)?;
                            let mut rows = part_mut(column, 3 * atom, count * k - 3 * atom);
                            let w = part(run, 0, 3 * bq);
                            gpu.gemm(
                                OP_T,
                                OP_N,
                                3,
                                narrow(count),
                                bqi,
                                1.0,
                                &w,
                                bqi,
                                &lambda,
                                bqi,
                                0.0,
                                &mut rows,
                                ki,
                            )?;
                            // The check: Ḃ of the atom in W's place, paired whole.
                            gpu.stream().sync()?;
                            let check = Instant::now();
                            let (mut b_x, mut tail) = split_at_mut(run, 3 * bq);
                            for x in 0..3 {
                                let t = part(&t, (3 * atom + x) * m2, m2);
                                let mut b_i = part_mut(&mut b_x, x * bq, bq);
                                one_index(gpu, e, &whole(&b_mo), &t, &mut b_i)?;
                            }
                            let mut got = part_mut(&mut tail, 0, 3 * count);
                            gpu.gemm(
                                OP_T,
                                OP_N,
                                3,
                                narrow(count),
                                bqi,
                                1.0,
                                &b_x,
                                bqi,
                                &lambda,
                                bqi,
                                0.0,
                                &mut got,
                                3,
                            )?;
                            let end = io.take().expect("the host end is home");
                            let end = turn_read!(gpu.stream().download(end, &got)?)?;
                            for (at, v) in end[..3 * count].iter().enumerate() {
                                direct[base + at / 3 * k + 3 * atom + at % 3] = *v;
                            }
                            io = Some(end);
                            checking += check.elapsed().as_secs_f64();
                        }
                        Ok(())
                    };
                    terms::degenerate_terms(
                        gpu,
                        &s.f,
                        (whole(&h_mo), whole(&b_mo)),
                        (&mut sigma, strings),
                        (whole(&vectors), qd),
                        settings,
                        along,
                        (whole(&h_dot), t, whole(&c_dot)),
                        (b, &mut walk),
                        &mut tenants,
                        (&mut end, &mut h_info, &mut h_work[..], &out.pool),
                        &mut work,
                        &mut info,
                    )?
                }
            });
        }
        gpu.stream().sync()?;
        if let [first, copy, again] = &each[..] {
            println!(
                "on one B, in one plan: the copy against today's {:.1e}, today's again {:.1e}",
                relative(&copy.part, &first.part),
                relative(&again.part, &first.part)
            );
        }
        let terms = each.swap_remove(0);
        let [held, scratch, pinned] = spans.bytes.map(|b| b as u64);
        out.made = Some(Made {
            terms,
            b_mo: Vec::new(),
            seconds: start.elapsed().as_secs_f64() - checking,
            direct,
            held,
            scratch,
            host: pinned + out.pool_bytes,
        });
        Ok(())
    }

    fn load(
        _: &mut Output,
        _: &View<'_, Parts, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("a prototype's bus loads no step")
    }

    fn write(
        _: &Output,
        _: &View<'_, Parts, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The pairs' part of `state` by `way` at `[hessian] pc_floor` `floor`, in a plan and a ledger of their own.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn make(state: &Arc<State>, way: Way, floor: f64) -> Result<Made> {
    make_beside(state, way, floor, Vec::new())
}

/// [`make`] with another plan's B beside it, which [`Way::Probe`] reads.
///
/// # Errors
/// [`make`]'s.
pub fn make_beside(state: &Arc<State>, way: Way, floor: f64, other: Vec<f64>) -> Result<Made> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let locks = Arc::new(Locks::new(&[0]));
    let bus = Arc::new(Parts {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Arc::clone(&locks),
        shared: Shared {
            state: Arc::clone(state),
            way,
            floor,
            other,
            locks,
        },
        eri: Slot::new(),
        pairs: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriStep);
    dag.add(PairsStep);
    let plan: Plan<Parts> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let made = plan.output(PairsStep).made.clone();
    made.ok_or_else(|| Error::numerical("the step made nothing"))
}
