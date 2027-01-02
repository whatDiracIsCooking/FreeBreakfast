//! A bus of two steps on the tree's flow, as `experimental/ccsd`'s
//! derivatives build theirs: `eri`, the manager and B built from the
//! host metric as the binary's `eri` step builds them (the same screen,
//! ring and limit), then `cphf`, which builds the MO store
//! (`EriManager::mo_store`, as the binary's `mo_store` step does), the
//! explicit triangle where asked (`EriManager::orbital_hessian`), times
//! the card's gemms, and solves the right-hand sides with each product
//! asked, by the harness's own PCG ([`crate::pcg`]).

use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result as FbResult, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, HeapBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Bases, EriDims, EriManager};

use crate::fp32_triangle::{self, BuildBuffers, Fp32Triangle, PassBuffers, Split};
use crate::kept::{self, Buffers, Kept, KeptExchange};
use crate::operator::{MoStore, Operator, Triangle};
use crate::outer;
use crate::pcg::{self, Counts, Vectors};

const GPU0: usize = 0;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// The binary's `[eri]` defaults: `schwarz_threshold` and `ring`.
const SCHWARZ: f64 = 1e-12;
const RING: usize = 2;
/// The gemm rate's timed calls, after one untimed.
const GEMM_REPS: usize = 50;

/// Which of today's products a solve takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Product {
    /// `EriManager::mo_rotation_product`, the default.
    MoStore,
    /// `EriManager::orbital_hessian_product` over the explicit triangle.
    Triangle,
    /// The inner-outer solve (#3190): the outer flexible PCG on the MO
    /// store's fp64 product, preconditioned by operator 3's fp32 PCG.
    InnerOuter,
    /// The triangle in fp32 for the early sweeps (#3191), the MO store's
    /// fp64 product for the restart, the last sweeps and the residuals.
    Fp32Triangle,
}

impl Product {
    pub fn label(self) -> &'static str {
        match self {
            Product::MoStore => "MO store (mo_rotation_product)",
            Product::Triangle => "triangle (orbital_hessian_product)",
            Product::InnerOuter => "inner-outer (operator 3, fp32 inner)",
            Product::Fp32Triangle => "fp32 triangle, MO store finish",
        }
    }
}

/// What the run is given.
pub struct Input {
    pub basis: BasisSet,
    pub aux: BasisSet,
    /// C, `n_ao × n_mo` column-major, occupied first.
    pub c: Vec<f64>,
    pub eps: Vec<f64>,
    pub o: usize,
    /// The right-hand sides, `k` columns of `n_vir n_occ`, `a + n_vir i`.
    pub b: Vec<f64>,
    pub k: usize,
    pub products: Vec<Product>,
    /// The step's own U (`orbital_response.npy`), for `--check`.
    pub u_step: Option<Vec<f64>>,
    /// `(tolerance, max_iterations, fp32)`.
    pub stop: (f64, usize, bool),
    /// The Pipek-Mezey turn `U` (`o × o`, `C_o U` localized) and the
    /// pair threshold τ, for the inner-outer solve.
    pub u_loc: Vec<f64>,
    pub tau: f64,
}

/// One solve's row.
#[derive(Clone)]
pub struct Row {
    pub product: Product,
    pub counts: Counts,
    /// The solve's wall time, seconds, from the first enqueue to the
    /// true residuals' read.
    pub seconds: f64,
    /// U, as the right-hand sides are laid out.
    pub u: Vec<f64>,
    /// The inner-outer solve's own counts.
    pub inner: Option<outer::Counts>,
    /// The process's resident peak and resident set after the solve, kB.
    pub resident: (u64, u64),
}

/// What the run measured.
#[derive(Clone)]
pub struct Measured {
    pub rows: Vec<Row>,
    /// fp64 and fp32 `n_ao × n_ao × n_ao` gemm rates, GFLOP/s.
    pub rates: (f64, f64),
    /// The MO store's and the triangle's builds, seconds.
    pub builds: (f64, Option<f64>),
    /// The kept blocks' build, for the inner-outer solve.
    pub kept: Option<Kept>,
    /// Operator 3's product against the exact one on B's first columns:
    /// each `‖Ã b − M b‖ / ‖M b‖`.
    pub inner_error: Vec<f64>,
    /// The fp32 triangle's build, seconds, and its host bytes.
    pub fp32_build: Option<(f64, usize)>,
    /// The process's resident peak and set (kB) at points of the step.
    pub snapshots: Vec<(&'static str, (u64, u64))>,
}

struct Shared {
    input: Input,
    dims: EriDims,
    /// (P|Q), square.
    metric: Vec<f64>,
}

impl Shared {
    fn v(&self) -> usize {
        self.dims.n_ao - self.input.o
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    cphf: Slot<Cphf>,
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

fn larger(a: (usize, usize), b: (usize, usize)) -> (usize, usize) {
    (a.0.max(b.0), a.1.max(b.1))
}

struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

#[derive(Clone, Copy)]
struct EriStep;

impl Step<Run> for EriStep {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> FbResult<Eri> {
        let q = s.dims.n_aux;
        let ov = (s.input.o, s.v());
        // The least of the calls the cphf step makes: the MO store's
        // build and product, and the triangle's build and product.
        let mut least = larger(
            EriManager::mo_store_least(&s.dims, ov),
            EriManager::mo_product_least(ov),
        );
        if s.input.products.contains(&Product::Triangle) {
            least = larger(least, EriManager::orbital_hessian_least(ov, RING));
        }
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            std::env::var("HARNESS_MEM_PER_GPU")
                .ok()
                .and_then(|m| m.parse().ok()),
            (SCHWARZ, false, false),
            least,
            budget,
        );
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager,
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = turn_read!(held.gpu(g).stream().upload(metric, staging)?)?;
        }
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            Bases::new(&s.input.basis, &s.input.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }

    fn load(
        _: &mut Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the harness never loads")
    }

    fn write(
        _: &Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

struct Cphf {
    c: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    /// `ε_a − ε_i` then its floored inverse, `n_vir n_occ` each.
    diagonal: DeviceBuf<f64>,
    h_diagonal: Option<PinnedBuf<f64>>,
    b: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    h_b: Option<PinnedBuf<f64>>,
    vectors: Vectors,
    oo: HeapBuf<f64>,
    vo: HeapBuf<f64>,
    vv: HeapBuf<f64>,
    chunk: HeapBuf<f64>,
    triangle: HeapBuf<f64>,
    /// The gemm rates' operands, A and C of `n_ao²` in each precision,
    /// A's fp32 staging and a one-element read.
    a64: DeviceBuf<f64>,
    c64: DeviceBuf<f64>,
    a32: DeviceBuf<f32>,
    c32: DeviceBuf<f32>,
    h_g32: Option<PinnedBuf<f32>>,
    h_wait: Option<PinnedBuf<f64>>,
    /// The inner-outer solve's buffers.
    kept: Option<Buffers>,
    io: Option<outer::Vectors>,
    /// The fp32 triangle, packed, and its build's and pass's buffers.
    tri32: HeapBuf<f32>,
    bb: Option<BuildBuffers>,
    pb: Option<PassBuffers>,
    measured: Option<Measured>,
}

#[derive(Clone, Copy)]
struct CphfStep;

impl Step<Run> for CphfStep {
    const NAME: &'static str = "cphf";
    type Output = Cphf;
    type Reads = (EriStep,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Cphf> {
        &bus.cphf
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> FbResult<Cphf> {
        let (n, o, v, k) = (s.dims.n_ao, s.input.o, s.v(), s.input.k);
        let (vo, vok) = (v * o, v * o * s.input.k);
        let [oo_len, vo_len, vv_len, chunk_len] =
            EriManager::mo_store_lens(s.dims.n_aux, (o, v))
                .ok_or_else(|| Error::unsupported("the MO store's lengths pass a usize"))?;
        let triangle = if s.input.products.contains(&Product::Triangle) {
            vo * (vo + 1) / 2
        } else {
            0
        };
        lock_eri_and_every_gpu(budget);
        let (kept, io) = if s.input.products.contains(&Product::InnerOuter) {
            let l = Buffers::lens(o, v, s.dims.n_aux, k);
            let d = |len: usize| budget.device::<f64>(GPU0, len);
            let f = |len: usize| budget.device::<f32>(GPU0, len);
            (
                Some(Buffers {
                    u64: d(l[0]),
                    u32: f(l[1]),
                    oo: d(l[2]),
                    vo_loc: d(l[3]),
                    vo32: f(l[4]),
                    vv: d(l[5]),
                    pair_rows: d(l[6]),
                    batch: d(l[7]),
                    blocks: f(l[8]),
                    x32: f(l[9]),
                    xl32: f(l[10]),
                    yl32: f(l[11]),
                    y32: f(l[12]),
                    t32: f(l[13]),
                    staging: Some(budget.pinned(GPU0, Buffers::staging_len(o, v))),
                }),
                Some(outer::Vectors {
                    r: d(vok),
                    p: d(vok),
                    r_old: d(vok),
                    gathered: d(vok),
                    product: d(vok),
                    second: d(vok),
                    z: d(vok),
                    ri: d(vok),
                    pi: d(vok),
                    qi: d(vok),
                    gi: d(vok),
                    scalars: d(2 * k),
                    one: d(1),
                    h: Some(budget.pinned(GPU0, 2 * k)),
                    h_one: Some(budget.pinned(GPU0, 1)),
                }),
            )
        } else {
            (None, None)
        };
        let fp32_tri = s.input.products.contains(&Product::Fp32Triangle);
        let (bb, pb) = if fp32_tri {
            let l = BuildBuffers::lens((o, v));
            let d = |len: usize| budget.device::<f64>(GPU0, len);
            let most = fp32_triangle::PASS_MOST.max(o * vo).min(vo * vo);
            (
                Some(BuildBuffers {
                    rect: d(l[0]),
                    vo: d(l[1]),
                    vot: d(l[2]),
                    vv: d(l[3]),
                    oo: d(l[4]),
                    h_rect: Some(budget.pinned(GPU0, fp32_triangle::RECT_DOWN.max(vo).min(l[0]))),
                    h_vo: Some(budget.pinned(GPU0, l[1])),
                    h_vv: Some(budget.pinned(GPU0, l[3])),
                    h_oo: Some(budget.pinned(GPU0, l[4])),
                }),
                Some(PassBuffers {
                    rect: [budget.device(GPU0, most), budget.device(GPU0, most)],
                    h: [
                        Some(budget.pinned(GPU0, most)),
                        Some(budget.pinned(GPU0, most)),
                    ],
                    x64: d(vok),
                    x32: budget.device(GPU0, vok),
                    y32: budget.device(GPU0, vok),
                    y64: d(vok),
                }),
            )
        } else {
            (None, None)
        };
        let out = Cphf {
            c: budget.device(GPU0, n * n),
            h_c: Some(budget.pinned(GPU0, n * n)),
            diagonal: budget.device(GPU0, 2 * vo),
            h_diagonal: Some(budget.pinned(GPU0, 2 * vo)),
            b: budget.device(GPU0, vok),
            x: budget.device(GPU0, vok),
            h_b: Some(budget.pinned(GPU0, vok)),
            vectors: Vectors {
                r: budget.device(GPU0, vok),
                p: budget.device(GPU0, vok),
                gathered: budget.device(GPU0, vok),
                product: budget.device(GPU0, vok),
                scalars: budget.device(GPU0, 2 * k),
                one: budget.device(GPU0, 1),
                h: Some(budget.pinned(GPU0, 2 * k)),
                h_one: Some(budget.pinned(GPU0, 1)),
            },
            oo: budget.heap(oo_len),
            vo: budget.heap(vo_len),
            vv: budget.heap(vv_len),
            chunk: budget.heap(chunk_len),
            triangle: budget.heap(triangle),
            a64: budget.device(GPU0, n * n),
            c64: budget.device(GPU0, n * n),
            a32: budget.device(GPU0, n * n),
            c32: budget.device(GPU0, n * n),
            h_g32: Some(budget.pinned(GPU0, n * n)),
            h_wait: Some(budget.pinned(GPU0, 1)),
            kept,
            io,
            tri32: budget.heap(if fp32_tri { vo * (vo + 1) / 2 } else { 0 }),
            bb,
            pb,
            measured: None,
        };
        Ok(out)
    }

    #[allow(clippy::too_many_lines, reason = "the run, phase by phase")]
    fn compute(
        out: &mut Cphf,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, o, v, k) = (s.dims.n_ao, s.input.o, s.v(), s.input.k);
        let (vo, vok) = (v * o, v * o * k);
        // The ledger is a plan: past a cap it hands back empty buffers.
        let short = [
            out.c.len() < n * n,
            out.diagonal.len() < 2 * vo,
            out.b.len() < vok,
            out.x.len() < vok,
            out.c64.len() < n * n,
            out.c32.len() < n * n,
            out.vv.is_empty(),
            s.input.products.contains(&Product::Triangle) && out.triangle.is_empty(),
            out.kept.as_ref().is_some_and(|b| {
                let l = Buffers::lens(o, v, s.dims.n_aux, k);
                b.vv.len() < l[5] || b.blocks.len() < l[8] || b.t32.len() < l[13]
            }),
            out.io.as_ref().is_some_and(|v| v.gi.len() < vok),
            out.pb
                .as_ref()
                .is_some_and(|p| p.y64.len() < vok || p.rect[1].is_empty())
                || (out.bb.is_some() && out.tri32.len() < vo * (vo + 1) / 2),
        ];
        if short.iter().any(|&b| b) {
            return Err(Error::allocation(
                "the budget handed back a short buffer: the run is past a cap".to_owned(),
            ));
        }
        let manager = &view.read(EriStep).manager;

        // C, the diagonal and B up.
        let mut h = out.h_c.take().expect("home");
        h.copy_from_slice(&s.input.c);
        out.h_c = Some(turn_read!(held.gpu(GPU0).stream().upload(&mut out.c, h)?)?);
        let mut h = out.h_diagonal.take().expect("home");
        {
            let (gaps, inverse) = h.split_at_mut(vo);
            fb_scf::gaps(&s.input.eps[..n], o, (gaps, inverse));
        }
        out.h_diagonal = Some(turn_read!(
            held.gpu(GPU0).stream().upload(&mut out.diagonal, h)?
        )?);
        let mut h = out.h_b.take().expect("home");
        h.copy_from_slice(&s.input.b);
        out.h_b = Some(turn_read!(held.gpu(GPU0).stream().upload(&mut out.b, h)?)?);

        // The card's gemm rates at n_ao.
        let rates = gemm_rates(held, n, out)?;

        let mut snapshots = vec![("cphf's start", fp32_triangle::resident())];
        // The MO store, as the binary's mo_store step builds it.
        let t = Instant::now();
        manager.mo_store(
            (&s.dims, &s.input.basis),
            held,
            (part(&out.c, 0, n * n), o, v),
            &mut out.chunk,
            (&mut out.oo, &mut out.vo, &mut out.vv),
        )?;
        let store_seconds = t.elapsed().as_secs_f64();
        snapshots.push(("the MO store built", fp32_triangle::resident()));
        let mut triangle_seconds = None;

        let mut rows = Vec::new();
        let (mut kept_info, mut inner_error) = (None, Vec::new());
        let mut fp32_build = None;
        for &product in &s.input.products {
            if product == Product::InnerOuter {
                let q = s.dims.n_aux;
                let Cphf {
                    diagonal,
                    b,
                    x,
                    vectors,
                    oo,
                    vo: vo_block,
                    vv,
                    h_b,
                    kept: buffers,
                    io,
                    ..
                } = &mut *out;
                let buffers = buffers.as_mut().expect("asked, so made");
                let io = io.as_mut().expect("asked, so made");
                let info = kept::build(
                    held,
                    (o, v, q),
                    (&oo[..], &vo_block[..], &vv[..]),
                    &s.input.u_loc,
                    s.input.tau,
                    buffers,
                )?;
                let mut exact = MoStore {
                    manager,
                    orbitals: (o, v, q),
                    blocks: (oo, vo_block, vv),
                    gap: part(&*diagonal, 0, vo),
                };
                let mut inner = KeptExchange {
                    orbitals: (o, v, q),
                    pairs: &info.pairs,
                    gap: part(&*diagonal, 0, vo),
                    b: buffers,
                };
                // Operator 3 against M on B's first columns: the
                // screening's and fp32's error, and each product's first
                // call, untimed.
                let c = k.min(4);
                let cvo = c * vo;
                exact.apply(
                    held,
                    &part(&*b, 0, cvo),
                    c,
                    false,
                    &mut part_mut(&mut vectors.product, 0, cvo),
                )?;
                inner.apply(
                    held,
                    &part(&*b, 0, cvo),
                    c,
                    true,
                    &mut part_mut(&mut io.product, 0, cvo),
                )?;
                let host = h_b.take().expect("home");
                let host = turn_read!(
                    held.gpu(GPU0)
                        .stream()
                        .download(host, &part(&vectors.product, 0, cvo))?
                )?;
                let m_b = host[..cvo].to_vec();
                let host = turn_read!(
                    held.gpu(GPU0)
                        .stream()
                        .download(host, &part(&io.product, 0, cvo))?
                )?;
                for j in 0..c {
                    let (e, a) = (&m_b[j * vo..][..vo], &host[j * vo..][..vo]);
                    let d: f64 = e.iter().zip(a).map(|(x, y)| (x - y) * (x - y)).sum();
                    let nrm: f64 = e.iter().map(|x| x * x).sum();
                    inner_error.push((d / nrm).sqrt());
                }
                *h_b = Some(host);
                let t = Instant::now();
                let c = outer::solve(
                    held,
                    io,
                    (vo, k),
                    (&part(&*b, 0, vok), &part(&*diagonal, vo, vo)),
                    x,
                    (s.input.stop.0, s.input.stop.1),
                    &mut exact,
                    &mut inner,
                )?;
                let seconds = t.elapsed().as_secs_f64();
                let host = h_b.take().expect("home");
                let host = turn_read!(held.gpu(GPU0).stream().download(host, &part(&*x, 0, vok))?)?;
                let u = host[..vok].to_vec();
                *h_b = Some(host);
                rows.push(Row {
                    product,
                    counts: Counts {
                        sweeps: c.outer_sweeps,
                        fp32_sweeps: 0,
                        fp64_columns: c.exact_columns,
                        fp32_columns: c.inner_columns,
                        residuals: c.residuals.clone(),
                    },
                    seconds,
                    u,
                    inner: Some(c),
                    resident: fp32_triangle::resident(),
                });
                kept_info = Some(info);
                continue;
            }
            if product == Product::Fp32Triangle && fp32_build.is_none() {
                let t = Instant::now();
                fp32_triangle::build(
                    held,
                    (o, v, s.dims.n_aux),
                    (&out.oo, &out.vo, &out.vv),
                    out.bb.as_mut().expect("asked, so made"),
                    &mut out.tri32,
                )?;
                fp32_build = Some((t.elapsed().as_secs_f64(), 4 * out.tri32.len()));
                snapshots.push(("the fp32 triangle built", fp32_triangle::resident()));
            }
            if product == Product::Triangle && triangle_seconds.is_none() {
                let t = Instant::now();
                manager.orbital_hessian(
                    &s.dims,
                    held,
                    (o, v),
                    (&out.oo, &out.vo, &out.vv),
                    &mut out.triangle,
                )?;
                triangle_seconds = Some(t.elapsed().as_secs_f64());
                snapshots.push(("the fp64 triangle built", fp32_triangle::resident()));
            }
            let Cphf {
                diagonal,
                b,
                x,
                vectors,
                oo,
                vo: vo_block,
                vv,
                triangle,
                h_b,
                tri32,
                pb,
                ..
            } = &mut *out;
            let gap = part(&*diagonal, 0, vo);
            let mut store_op;
            let mut triangle_op;
            let mut split_op;
            let op: &mut dyn Operator = match product {
                Product::InnerOuter => unreachable!("solved above"),
                Product::Fp32Triangle => {
                    split_op = Split {
                        fp32: Fp32Triangle {
                            orbitals: (o, v),
                            tri: tri32,
                            gap: part(&*diagonal, 0, vo),
                            b: pb.as_mut().expect("asked, so made"),
                        },
                        fp64: MoStore {
                            manager,
                            orbitals: (o, v, s.dims.n_aux),
                            blocks: (oo, vo_block, vv),
                            gap,
                        },
                    };
                    &mut split_op
                }
                Product::MoStore => {
                    store_op = MoStore {
                        manager,
                        orbitals: (o, v, s.dims.n_aux),
                        blocks: (oo, vo_block, vv),
                        gap,
                    };
                    &mut store_op
                }
                Product::Triangle => {
                    triangle_op = Triangle {
                        manager,
                        orbitals: (o, v),
                        store: triangle,
                        gap,
                    };
                    &mut triangle_op
                }
            };
            if let Some(u_step) = &s.input.u_step {
                // Diagnostic: M applied to the step's own U, against B.
                let cols = u_step.len() / vo;
                let mut host = h_b.take().expect("home");
                host[..cols * vo].copy_from_slice(u_step);
                host = turn_read!(
                    held.gpu(GPU0)
                        .stream()
                        .upload(&mut part_mut(x, 0, cols * vo), host)?
                )?;
                op.apply(
                    held,
                    &part(&*x, 0, cols * vo),
                    cols,
                    false,
                    &mut part_mut(&mut vectors.product, 0, cols * vo),
                )?;
                host = turn_read!(
                    held.gpu(GPU0)
                        .stream()
                        .download(host, &part(&vectors.product, 0, cols * vo))?
                )?;
                for j in 0..cols.min(4) {
                    let (mu, bj) = (&host[j * vo..][..vo], &s.input.b[j * vo..][..vo]);
                    let r: f64 = mu.iter().zip(bj).map(|(a, b)| (a - b) * (a - b)).sum();
                    let nb: f64 = bj.iter().map(|b| b * b).sum();
                    let um: f64 = u_step[j * vo..][..vo]
                        .iter()
                        .zip(mu)
                        .map(|(a, b)| a * b)
                        .sum();
                    eprintln!(
                        "check {}: column {j} |MU - B| {:.3e}, |B| {:.3e}, U.MU {:.3e}",
                        product.label(),
                        r.sqrt(),
                        nb.sqrt(),
                        um
                    );
                }
                *h_b = Some(host);
            }
            // One untimed, uncounted product of one column first, so a
            // first call's setup is not the solve's.
            op.apply(
                held,
                &part(&*b, 0, vo),
                1,
                false,
                &mut part_mut(&mut vectors.product, 0, vo),
            )?;
            let back = h_b.take().expect("home");
            let back = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .download(back, &part(&vectors.product, 0, 1))?
            )?;
            *h_b = Some(back);
            if product == Product::Fp32Triangle {
                // The fp32 triangle's product against the store's fp64
                // one on B's first columns.
                let c = k.min(4);
                let cvo = c * vo;
                op.apply(
                    held,
                    &part(&*b, 0, cvo),
                    c,
                    true,
                    &mut part_mut(&mut vectors.product, 0, cvo),
                )?;
                op.apply(
                    held,
                    &part(&*b, 0, cvo),
                    c,
                    false,
                    &mut part_mut(&mut vectors.gathered, 0, cvo),
                )?;
                let host = h_b.take().expect("home");
                let host = turn_read!(
                    held.gpu(GPU0)
                        .stream()
                        .download(host, &part(&vectors.gathered, 0, cvo))?
                )?;
                let exact = host[..cvo].to_vec();
                let host = turn_read!(
                    held.gpu(GPU0)
                        .stream()
                        .download(host, &part(&vectors.product, 0, cvo))?
                )?;
                for j in 0..c {
                    let (e, a) = (&exact[j * vo..][..vo], &host[j * vo..][..vo]);
                    let d: f64 = e.iter().zip(a).map(|(x, y)| (x - y) * (x - y)).sum();
                    let nrm: f64 = e.iter().map(|x| x * x).sum();
                    inner_error.push((d / nrm).sqrt());
                }
                *h_b = Some(host);
            }
            let t = Instant::now();
            let counts = pcg::solve(
                held,
                vectors,
                (vo, k),
                (&part(&*b, 0, vok), &part(&*diagonal, vo, vo)),
                &mut part_mut(x, 0, vok),
                {
                    let (t, m, f) = s.input.stop;
                    (t, m, f || product == Product::Fp32Triangle)
                },
                op,
            )?;
            let seconds = t.elapsed().as_secs_f64();
            let host = h_b.take().expect("home");
            let host = turn_read!(held.gpu(GPU0).stream().download(host, &part(&*x, 0, vok))?)?;
            let u = host[..vok].to_vec();
            *h_b = Some(host);
            rows.push(Row {
                product,
                counts,
                seconds,
                u,
                inner: None,
                resident: fp32_triangle::resident(),
            });
        }
        out.measured = Some(Measured {
            rows,
            rates,
            builds: (store_seconds, triangle_seconds),
            kept: kept_info,
            inner_error,
            fp32_build,
            snapshots,
        });
        Ok(())
    }

    fn load(
        _: &mut Cphf,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the harness never loads")
    }

    fn write(
        _: &Cphf,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// One `n × n × n` gemm of each precision, timed over [`GEMM_REPS`] calls
/// after an untimed one, in GFLOP/s (`2 n³` a call): `C = A A`, A filled
/// with values that are not zero.
fn gemm_rates(held: &mut Held<'_>, n: usize, out: &mut Cphf) -> FbResult<(f64, f64)> {
    let n2 = n * n;
    let mut h = out.h_c.take().expect("home");
    for (i, x) in h.iter_mut().enumerate() {
        *x = 1.0 / (1.0 + (i % 97) as f64);
    }
    let mut h32 = out.h_g32.take().expect("home");
    for (y, x) in h32.iter_mut().zip(h.iter()) {
        *y = *x as f32;
    }
    let gpu = held.gpu(GPU0);
    h = turn_read!(gpu.stream().upload(&mut part_mut(&mut out.a64, 0, n2), h)?)?;
    h32 = turn_read!(
        gpu.stream()
            .upload(&mut part_mut(&mut out.a32, 0, n2), h32)?
    )?;
    out.h_g32 = Some(h32);
    out.h_c = Some(h);
    let r64 = time_gemm(held, n, out, false)?;
    let r32 = time_gemm(held, n, out, true)?;
    Ok((r64, r32))
}

/// [`gemm_rates`]' timing of one precision: one call waited on, then
/// [`GEMM_REPS`] calls enqueued back to back and waited on once.
fn time_gemm(held: &mut Held<'_>, n: usize, out: &mut Cphf, fp32: bool) -> FbResult<f64> {
    let ni = n as i32;
    let n2 = n * n;
    let gpu = held.gpu(GPU0);
    let mut seconds = 0.0;
    for (calls, timed) in [(1, false), (GEMM_REPS, true)] {
        let t = Instant::now();
        for _ in 0..calls {
            if fp32 {
                let a = part(&out.a32, 0, n2);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ni,
                    ni,
                    1.0f32,
                    &a,
                    ni,
                    &a,
                    ni,
                    0.0f32,
                    &mut out.c32,
                    ni,
                )?;
            } else {
                let a = part(&out.a64, 0, n2);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ni,
                    ni,
                    1.0f64,
                    &a,
                    ni,
                    &a,
                    ni,
                    0.0f64,
                    &mut out.c64,
                    ni,
                )?;
            }
        }
        // Wait on the calls: a one-element read after them.
        let back = out.h_wait.take().expect("home");
        let back = turn_read!(gpu.stream().download(back, &part(&out.c64, 0, 1))?)?;
        out.h_wait = Some(back);
        if timed {
            seconds = t.elapsed().as_secs_f64();
        }
    }
    Ok(2.0 * (n as f64).powi(3) * GEMM_REPS as f64 / seconds / 1e9)
}

/// Run the two steps on gpu0 and hand back what the cphf step measured.
pub fn run(input: Input) -> Result<Measured, String> {
    let e = |x: Error| x.to_string();
    fb_core_gpu::check_library()?;
    let dims = EriDims::count(&input.basis, Some(&input.aux));
    let q = dims.n_aux;
    let packed = fb_integrals_host::df_metric::metric(&input.aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let x = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = x;
            metric[r + q * p] = x;
        }
    }
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).map_err(e)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            input,
            dims,
            metric,
        },
        eri: Slot::new(),
        cphf: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriStep).add(CphfStep);
    let plan = dag.build(bus).map_err(e)?;
    let executor = Executor::new(2);
    plan.budget(&executor).map_err(e)?;
    plan.execute(&executor).map_err(e)?;
    let out = plan.output(CphfStep);
    out.measured
        .clone()
        .ok_or_else(|| "the cphf step measured nothing".to_owned())
}
