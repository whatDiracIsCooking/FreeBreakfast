//! The NEVPT2 cubic harness's per-root path scalars at the dynamic-weight
//! QD point (`docs/nevpt2_cubic.md`, "Dynamic weights"): each root's
//! energy E_s, V_nn in it, and a_r = z·g_r = Z·G_r + 2 z_r·(H − E_r) c_r at
//! each contraction's converged (Z, z), G_r root r's own packed orbital
//! gradient (`QdMoved::cas_gradient` at the root alone, the core in it) and
//! H the active space's Hamiltonian, at a point of the one parametrization
//! ([`along`], `Point::inputs_at`). The set's generator differences them
//! along (A, x^A) and the straight set's direction pairs into D_A E_s,
//! D_AB E_s, D_A a_r and D_AB a_r at the converged z, and ẇ^A = D_A w(E).

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::ActiveSpaceInto;

use super::super::super::nevpt2_water::{self as water, Cas, EriS, QdMoved, Run, Sa, Shared};
use super::super::super::pass::{download, upload};
use super::super::point::PC_FLOOR;
use super::point::Point;

/// The scalars at one point: each root's E_s, and each of `point::CONTRACTIONS`'
/// a_r, a root each.
pub(crate) struct At {
    pub energies: Vec<f64>,
    pub a: [Vec<f64>; 2],
}

/// [`At`] at R₀ + `s d` and the inputs moved by `s x^d` (`Point::along`,
/// `Point::inputs_at`), `d` any Cartesian direction, unit or not.
pub(crate) fn along(p: &Point, d: &[f64], s: f64) -> At {
    let r: Vec<f64> = d.iter().map(|x| s * x).collect();
    let x = p.along(d);
    let scale = |v: &[f64]| v.iter().map(|y| s * y).collect::<Vec<f64>>();
    let at = p.inputs_at(&r, (&scale(&x.kappa), &scale(&x.c_dot)));
    evaluate(p, &r, (&at.c, &at.root))
}

/// [`At`] at R₀ + `r` and `(c, roots)` (`n_ao × n_mo`, every root side by
/// side): one plan at R, its SA solve there (from `c`) for the bus's
/// strings, h_AO and V_nn, none of its own point read.
///
/// # Panics
/// If the plan fails.
pub(crate) fn evaluate(p: &Point, r: &[f64], (c, roots): (&[f64], &[f64])) -> At {
    let water = p.water_at(r, c.to_vec());
    let job = Job {
        weights: p.weights.clone(),
        c: c.to_vec(),
        roots: roots.to_vec(),
        z: p.qd.each_ref().map(|qd| (qd.z_o.clone(), qd.z_c.clone())),
    };
    let plan = water::run_on(water, p.case.bases, Probe, job);
    (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran")
}

/// The probe's extra: the weights, the inputs and each contraction's
/// (Z, z).
struct Job {
    weights: Vec<f64>,
    c: Vec<f64>,
    roots: Vec<f64>,
    z: [(Vec<f64>, Vec<f64>); 2],
}

/// The probe's own buffers on gpu0.
struct Bufs {
    c: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    moved: QdMoved,
    bufs: Bufs,
    got: std::sync::Mutex<Option<At>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "qd_scalars";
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
        let w = &s.water;
        let (n, m, a) = (s.dims.n_ao, w.n_mo, w.n_act);
        let (dim, nr) = (s.dim(), s.extra.weights.len());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.water.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let host = [n * m, a.pow(4), dim, sizing.staging_len()]
            .into_iter()
            .max()
            .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        let bufs = Bufs {
            c: dev(n * m),
            vector: dev(dim),
            sigma: dev(dim),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            scratch: dev(sizing.scratch_len(CiLayout::Full)),
            host: Some(budget.pinned(0, host)),
        };
        Ok(ProbeOutput {
            sa,
            moved: QdMoved::new(s, budget, nr, PC_FLOOR)?,
            bufs,
            got: std::sync::Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let job = &s.extra;
        let w = &s.water;
        let (n, m, a, nc) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core);
        let (dim, nr) = (s.dim(), job.weights.len());
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        let ProbeOutput {
            sa,
            moved,
            bufs,
            got,
        } = out;
        let got = got.get_mut().expect("unpoisoned");
        sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;

            // Each root's G_r, the root alone in the mix.
            let zeta = vec![0.0; nr * (nr - 1) / 2];
            let mut gradients = Vec::new();
            for r in 0..nr {
                let mut mix = vec![0.0; nr];
                mix[r] = 1.0;
                gradients.push(moved.cas_gradient(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    (&job.c, &job.roots),
                    (&mix, &zeta),
                )?);
            }

            // The active space at C, then H c_r a root.
            upload(held, &mut bufs.host, &job.c, &mut bufs.c)?;
            let [h_eff, eri, ppaa, papa] = &mut bufs.integrals;
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(h_eff, 0, a * a),
                eri: part_mut(eri, 0, a.pow(4)),
                ppaa: part_mut(ppaa, 0, m * m * a * a),
                papa: part_mut(papa, 0, m * m * a * a),
            };
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (p.h_ao, part(&bufs.c, 0, n * m), m),
                (nc, a),
                w.e_nuc,
                (&mut *p.work, &mut *p.slab),
                &mut into,
            )?;
            let h_eff = download(held, &mut bufs.host, &bufs.integrals[0], a * a)?;
            let eri = download(held, &mut bufs.host, &bufs.integrals[1], a.pow(4))?;
            let end = bufs.host.take().expect("the host end is home");
            let end = (p.spare)
                .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, end)?
                .sync()?;
            bufs.host = Some(end);
            let (mut energies, mut residuals) = (Vec::new(), Vec::new());
            for root in job.roots.chunks(dim) {
                upload(held, &mut bufs.host, root, &mut bufs.vector)?;
                p.spare.apply(
                    held.gpu(0),
                    p.sets.0,
                    p.sets.1,
                    CiLayout::Full,
                    &part(&bufs.vector, 0, dim),
                    &mut part_mut(&mut bufs.sigma, 0, dim),
                    &mut bufs.scratch,
                )?;
                let hc = download(held, &mut bufs.host, &bufs.sigma, dim)?;
                let e = dot(root, &hc);
                energies.push(e);
                residuals.push(
                    (hc.iter().zip(root))
                        .map(|(h, c)| h - e * c)
                        .collect::<Vec<f64>>(),
                );
            }
            let a = job.z.each_ref().map(|(z_o, z_c)| {
                (0..nr)
                    .map(|r| {
                        dot(z_o, &gradients[r])
                            + 2.0 * dot(&z_c[r * dim..(r + 1) * dim], &residuals[r])
                    })
                    .collect()
            });
            *got = Some(At { energies, a });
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}
