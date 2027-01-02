//! ξ^x of every coordinate and field component, and what a solve reads
//! beside it, built once and written as `.npy`.
//!
//! [`XiStep`] runs in `fb-steps`' own plan over its [`MainBus`], after the
//! CCSD energy and the CPHF, in place of `ccsd_hessian_amplitudes`, whose
//! first two stages it copies: `steps/src/steps/ccsd/hessian/amplitudes/`
//! `body/stages.rs`' `constants`, `blocks`, `rotation` and the head of
//! `amplitudes`, and `host.rs`' `transform`, `rotate`, `first_order`,
//! `unpack`, `pack` and `carry`, at 38adbe8d9. The host loops over the aux
//! rows are threaded here; the arithmetic is the step's.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use fb_cc::ccsd::hessian::amplitudes;
use fb_cc::ccsd::iteration::Cut;
use fb_cc::eom::solve::{Context, Phases, Sigma, Work, tenants};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{lower_index, triangle_len, unpack_lower};
use fb_core_gpu::budget::{
    Backing, Budget, Kind, Layout, Lease, LockId, ManagerId, PinnedScratch, Span,
};
use fb_core_gpu::device::{ForkStream, GpuResources, Part, part};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_integrals::df_eri::{Bases, EriManager, Past, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_io::npy::write_npy_c;
use fb_mp2::hessian::orbital_response;
use fb_mp2::relaxation::Counts;
use fb_steps::{
    CcsdStep, Config, CoreHamiltonianStep, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep,
    ResponseRequest, ScfStep, Shared,
};
use rayon::prelude::*;

/// The DIIS pairs the sigma's layout is made with: the solve's default.
const SPACE: usize = 8;
/// The sigma's grant here, and the most bytes of a batch's `B^[x]`.
const GRANT: u64 = 1 << 30;

/// Where [`XiStep`] writes, since a step's `compute` is handed no more
/// than the bus.
static OUT: Mutex<Option<PathBuf>> = Mutex::new(None);
static SLOT: LazyLock<Slot<XiOutput>> = LazyLock::new(Slot::new);

#[derive(Clone, Copy)]
struct XiStep;

struct XiOutput {
    cut: Cut,
    phases: Phases,
    atoms: usize,
    work: Work,
}

/// The step's spans past the sigma's and the solver's.
struct Spans {
    slab: Span<f64>,
    m1: Span<f64>,
    xi: Span<f64>,
    c: Span<f64>,
    h_slab: Span<f64>,
    h_m1: Span<f64>,
    h_xi: Span<f64>,
    h_c: Span<f64>,
}

fn layout(cut: &Cut, p: &Phases, (q, n, s): (usize, usize, usize)) -> (Layout, Layout, Spans) {
    let l = amplitudes::layout(cut, p, SPACE);
    let (mut d, mut h) = (l.tenants.device, l.tenants.pinned);
    let spans = Spans {
        slab: d.span(3 * s * q * n * n),
        m1: d.span(3 * q * q),
        xi: d.span(cut.column()),
        c: d.span(n * n),
        h_slab: h.span(3 * s * q * n * n),
        h_m1: h.span(3 * q * q),
        h_xi: h.span(cut.column()),
        h_c: h.span(n * n),
    };
    (d, h, spans)
}

impl Step<MainBus> for XiStep {
    const NAME: &'static str = "ccsd_xi";
    const STREAMS: usize = 1;
    type Output = XiOutput;
    type Reads = (
        EriStep,
        ScfStep,
        MoStoreStep,
        CcsdStep,
        HessianShellStep,
        HessianResponseStep,
    );
    type Request = ();

    fn slot(_: &MainBus) -> &Slot<XiOutput> {
        &SLOT
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        if let Some(aux) = &shared.aux {
            let (device, pinned) =
                EriManager::transform_derivative_least(&d.eri, aux, (d.n_ao, d.n_ao));
            on.bytes(EriStep, device, pinned);
        }
        // The step's own request.
        on.request(
            HessianResponseStep,
            ResponseRequest {
                stacks: true,
                first_order: false,
                tolerance: Some(1e-10),
            },
        );
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<XiOutput> {
        let d = &shared.dims;
        let (n, q) = (d.n_ao, d.eri.n_aux);
        let orbitals = (d.n_core, d.n_beta - d.n_core, n - d.n_beta);
        let cut = Cut::extents(q, orbitals).ok_or_else(|| Error::config("past the extents"))?;
        let grant = GRANT.max(amplitudes::least(&cut, SPACE));
        let phases = amplitudes::phases(&cut, grant, SPACE)?;
        let batch = 8 * 3 * (q * n * n) as u64;
        let atoms = ((GRANT / batch) as usize).clamp(1, d.n_atom);
        let (device, pinned, _) = layout(&cut, &phases, (q, n, atoms));
        let past: Past = (device.bytes(), pinned.bytes()).into();
        let end = EriManager::transform_derivative_scratch(&d.eri, past);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, end.device);
            budget.scratch(gpu, Kind::Pinned, end.pinned);
        }
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        Ok(XiOutput {
            cut,
            phases,
            atoms,
            work: Work::budget(Work::lens(&cut, &phases), budget),
        })
    }

    fn compute(
        out: &mut XiOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let d = &shared.dims;
        let (n, q, n_occ, n_atom) = (d.n_ao, d.eri.n_aux, d.n_beta, d.n_atom);
        let (n2, blk, coords) = (n * n, q * n * n, 3 * n_atom);
        let (cut, s) = (out.cut, out.atoms);
        let column = cut.column();
        let aux = (shared.aux.as_ref()).ok_or_else(|| Error::config("no aux basis"))?;
        let eri = view.read(EriStep);
        let eri = eri.fitted()?;
        let (scf, store) = (view.read(ScfStep), view.read(MoStoreStep));
        let (ccsd, shell) = (view.read(CcsdStep), view.read(HessianShellStep));
        let response = view.read(HessianResponseStep);
        if ccsd.frozen() != cut.f {
            return Err(Error::config("the frozen core is not the chemical one"));
        }
        let rings: Vec<&ForkStream> = (streams.gpus().iter()).map(|g| &g.streams()[0]).collect();

        let on = (0..rings.len())
            .map(|g| tenants(&cut, &out.phases).carve(scratch, g))
            .collect();
        let zero = tenants(&cut, &out.phases).carve_gpu0(scratch);
        let (device, pinned, at) = layout(&cut, &out.phases, (q, n, s));
        let past: Past = (device.bytes(), pinned.bytes()).into();
        let (mut slab, mut m1) = (scratch.device(0, at.slab), scratch.device(0, at.m1));
        let mut xi_x = scratch.device(0, at.xi);
        let mut h_slab = Some(scratch.pinned(0, at.h_slab));
        let mut h_m1 = scratch.pinned(0, at.h_m1);
        let mut h_xi = scratch.pinned(0, at.h_xi);
        let mut records = ResidentScratch::new(scratch, past);

        let blocks = [store.oo(), store.vo(), store.vv()];
        let ctx = Context {
            cut,
            phases: out.phases,
            eps: scf.epsilon(),
            store: blocks,
            t1: ccsd.t1(),
            t2: ccsd.t2(),
        };
        let mut sigma = Sigma::new(&ctx, on, zero, &mut out.work);
        sigma.start(held, &rings)?;

        // M¹ up; h in the orbitals.
        metric_first_gather(aux, shell.metric_first(), &mut h_m1);
        drop(held.gpu(0).stream().upload(&mut m1, h_m1)?);
        let charges = point_charges(&shared.molecule);
        let mut h_ao = kinetic(&shared.basis);
        for (t, v) in (h_ao.iter_mut()).zip(potential_en(&shared.basis, &charges)) {
            *t += v;
        }
        h_ao.resize(n2, 0.0);
        unpack_lower(n, &mut h_ao);
        let c = scf.c();
        let h = transform(n, c, &h_ao);

        let (mut c_device, mut h_c) = (scratch.device(0, at.c), scratch.pinned(0, at.h_c));
        h_c.copy_from_slice(c);
        drop(held.gpu(0).stream().upload(&mut c_device, h_c)?);
        let c_device = part(&c_device, 0, n2);
        let mut fixed = vec![0.0; 3 * s * blk];
        let (mut kin, mut pot) = (vec![0.0; 3 * s * n2], vec![0.0; 3 * s * n2]);
        let mut first = blocks.map(|b| vec![0.0; b.len()]);
        let mut u = vec![0.0; n2];
        let mut all = vec![0.0; (coords + 3) * column];
        for start in (0..n_atom).step_by(s).chain([n_atom]) {
            let atoms = start..(start + s).min(n_atom);
            let field = atoms.is_empty();
            let width = if field { 3 } else { 3 * atoms.len() };
            if field {
                fixed[..3 * blk].fill(0.0);
            } else {
                eri.transform_derivative(
                    &d.eri,
                    Bases::new(&shared.basis, aux),
                    held,
                    &mut records,
                    atoms.clone(),
                    (c_device, n),
                    (c_device, n),
                    part(&m1, 0, 3 * q * q),
                    (&mut slab, s),
                    carry(&mut fixed, &mut h_slab, (atoms.start, blk)),
                )?;
                let len = width * n2;
                kinetic_derivative_into(&shared.basis, atoms.clone(), &mut kin[..len]);
                potential_en_derivative_into(
                    &shared.basis,
                    &charges,
                    atoms.clone(),
                    &mut pot[..len],
                );
                for (t, v) in kin[..len].iter_mut().zip(&pot[..len]) {
                    *t += v;
                }
            }
            for at in 0..width {
                let x = 3 * start + at;
                let mut h_x = if field {
                    let [u_field, mu, _] = response.field();
                    u.copy_from_slice(&u_field[at * n2..][..n2]);
                    mu[at * n2..][..n2].to_vec()
                } else {
                    let counts = Counts {
                        n,
                        o: n_occ,
                        frozen: cut.f,
                    };
                    let [s_stack, _, _] = response.stacks();
                    let frozen = response.frozen_active();
                    orbital_response(counts, x, response.u(), s_stack, frozen, &mut u);
                    transform(n, c, &kin[at * n2..][..n2])
                };
                rotate(n, &u, &h, &mut h_x);
                let fixed_x = &fixed[at * blk..][..blk];
                first_order((n_occ, n, q), fixed_x, &u, blocks, &mut first);
                let [oo, vo, vv] = &first;
                sigma.xi(held, &rings, [oo, vo, vv], &h_x, &mut xi_x)?;
                h_xi = held.gpu(0).stream().download(h_xi, &xi_x)?.sync()?;
                all[x * column..][..column].copy_from_slice(&h_xi[..column]);
            }
        }

        let dir = OUT.lock().expect("no writer failed").clone();
        let dir = dir.ok_or_else(|| Error::config("no output directory"))?;
        let (o, v) = (cut.o, cut.v);
        let file =
            |name: &str, shape: &[usize], data: &[f64]| write_npy_c(&dir.join(name), shape, data);
        file("xi.npy", &[coords + 3, column], &all)?;
        file("epsilon.npy", &[n], scf.epsilon())?;
        file("c.npy", &[n, n], c)?;
        file("b_oo.npy", &[q, triangle_len(n_occ)], blocks[0])?;
        file("b_vo.npy", &[q, n_occ, v], blocks[1])?;
        file("b_vv.npy", &[q, triangle_len(v)], blocks[2])?;
        file("t1.npy", &[o, v], ccsd.t1())?;
        file("t2.npy", &[o, o, v, v], ccsd.t2())
    }

    fn load(
        _: &mut XiOutput,
        _: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("no table loads this step")
    }

    fn write(
        _: &XiOutput,
        _: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `Cᵀ M C`, `n × n` row-major, M and C column-major.
fn transform(n: usize, c: &[f64], m: &[f64]) -> Vec<f64> {
    let mut half = vec![0.0; n * n];
    half.par_chunks_mut(n).enumerate().for_each(|(q, col)| {
        for (mu, x) in col.iter_mut().enumerate() {
            *x = (0..n).map(|nu| m[mu + n * nu] * c[nu + n * q]).sum();
        }
    });
    let mut out = vec![0.0; n * n];
    out.par_chunks_mut(n).enumerate().for_each(|(p, row)| {
        for (q, x) in row.iter_mut().enumerate() {
            *x = (0..n).map(|mu| c[mu + n * p] * half[mu + n * q]).sum();
        }
    });
    out
}

/// `x += Uᵀ m + m U` for m symmetric, U column-major.
fn rotate(n: usize, u: &[f64], m: &[f64], x: &mut [f64]) {
    let mut mu = vec![0.0; n * n];
    for (row, out) in m.chunks(n).zip(mu.chunks_mut(n)) {
        for (col, y) in u.chunks(n).zip(out) {
            *y = row.iter().zip(col).map(|(a, b)| a * b).sum();
        }
    }
    for p in 0..n {
        for q in 0..n {
            x[p * n + q] += mu[p * n + q] + mu[q * n + p];
        }
    }
}

/// `B^x = B^[x] + Uᵀ B + B U` into the store's three layouts.
fn first_order(
    (n_occ, n, q): (usize, usize, usize),
    fixed: &[f64],
    u: &[f64],
    store: [&[f64]; 3],
    [oo, vo, vv]: &mut [Vec<f64>; 3],
) {
    let v = n - n_occ;
    let (n_oo, n_vo, n_vv) = (triangle_len(n_occ), v * n_occ, triangle_len(v));
    (oo.par_chunks_mut(n_oo))
        .zip(vo.par_chunks_mut(n_vo))
        .zip(vv.par_chunks_mut(n_vv))
        .enumerate()
        .for_each(|(r, ((oo, vo), vv))| {
            let mut x: Vec<f64> = (0..n * n)
                .map(|pq| fixed[r + q * (pq % n + n * (pq / n))])
                .collect();
            let mut row = vec![0.0; n * n];
            let [b_oo, b_vo, b_vv] = store;
            let (b_oo, b_vo) = (&b_oo[r * n_oo..][..n_oo], &b_vo[r * n_vo..][..n_vo]);
            let b_vv = &b_vv[r * n_vv..][..n_vv];
            for p in 0..n {
                for q in 0..=p {
                    let y = match (p < n_occ, q < n_occ) {
                        (true, true) => b_oo[lower_index(p, q)],
                        (false, true) => b_vo[(p - n_occ) + v * q],
                        _ => b_vv[lower_index(p - n_occ, q - n_occ)],
                    };
                    (row[p * n + q], row[q * n + p]) = (y, y);
                }
            }
            rotate(n, u, &row, &mut x);
            for p in 0..n {
                for q in 0..=p {
                    let y = x[p * n + q];
                    match (p < n_occ, q < n_occ) {
                        (true, true) => oo[lower_index(p, q)] = y,
                        (false, true) => vo[(p - n_occ) + v * q] = y,
                        _ => vv[lower_index(p - n_occ, q - n_occ)] = y,
                    }
                }
            }
        });
}

/// The transform's carry to the host.
fn carry<'a, 'l: 'a>(
    carried: &'a mut [f64],
    staged: &'a mut Option<PinnedScratch<'l, f64>>,
    (start, blk): (usize, usize),
) -> impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status + 'a {
    move |gpu, run, of| {
        let len = 3 * run.len() * blk;
        let at = 3 * (run.start - start) * blk;
        let h = staged.take().expect("the slab's host end is home");
        let h = gpu.stream().download(h, &of)?.sync()?;
        carried[at..at + len].copy_from_slice(&h[..len]);
        *staged = Some(h);
        Ok(())
    }
}

/// The run of `xyz` in cc-pVDZ / cc-pVDZ-JKFIT to its CCSD amplitudes and
/// CPHF at the baseline's settings, then [`XiStep`], into `dir`.
pub fn build(xyz: &Path, dir: &Path) -> Status {
    std::fs::create_dir_all(dir).map_err(|e| Error::io(format!("{}: {e}", dir.display())))?;
    *OUT.lock().expect("no writer failed") = Some(dir.to_owned());
    // The steps' own files, unread.
    let files = fb_hessian_levers::scratch_directory(None)?;
    let text = format!(
        "output = \"{}\"\n[molecule]\nxyz = \"{}\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
         [scf]\nenergy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n\
         [ccsd]\nenergy_tolerance = 1e-11\namplitude_tolerance = 1e-9\n[hessian]\n\
         [resources]\nhost_task_threads = 2\nhost_compute_threads = 4\n",
        files.join("run").display(),
        xyz.display()
    );
    let bus = MainBus::setup(Config::parse(&text, dir)?, Backing::Real)?;
    // `fb_steps::run` makes its output after setup.
    std::fs::create_dir(files.join("run")).map_err(|e| Error::io(e.to_string()))?;
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(MetricStep)
        .add(EriStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(CcsdStep)
        .add(HessianShellStep)
        .add(HessianResponseStep)
        .add(XiStep);
    let plan = dag.build(bus)?;
    let executor = Executor::new(3);
    plan.budget(&executor)?;
    for step in plan.execute(&executor)? {
        println!("{:<20} {:8.3} s", step.name, step.run.as_secs_f64());
    }
    std::fs::remove_dir_all(&files).map_err(|e| Error::io(format!("{}: {e}", files.display())))
}
