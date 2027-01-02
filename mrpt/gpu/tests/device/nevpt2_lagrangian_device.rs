//! `fb_mrpt::nevpt2::lagrangian` (tier 4): the single-state Lagrangian's
//! assembly and its Z-vector, SC and PC, on `common::water`'s point:
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), at its
//! converged one-root CASSCF's orbitals with the correlated core and the
//! virtuals mixed by fixed rotations and then canonicalized over f at the
//! root's γ, as the step's are, all-electron, H̃ built by the caller at the
//! root's RDMs. Not `n2_ccpvdz_cas44_casscf_df`: that case commits
//! no C, h_AO or AO B, so E(h, B, c) cannot be built on it.
//!
//! - **The Z-vector**
//!   (`the_zvectors_residual_is_under_the_response_tolerance_sc_and_pc`):
//!   [`Tenants::lagrangian`] over SC's walk and over PC's (at the energy's
//!   floor, 0) returns, its unreduced residual at or under
//!   `[casscf] response_tolerance`'s default, 1e-10, in a positive number
//!   of products.
//! - **The sums** (`the_summed_fields_are_e_corrs_and_phis_sc_and_pc`):
//!   h̄, Λ, X, A and y + y^c the module leaves against E_corr's and Φ's
//!   computed apart by the public entries (`sc_adjoint` over the same
//!   walk, `orbital_source`, `zc::multipliers` and `zc::adjoint` at the
//!   module's z^c, `orbital_source`) and summed on the host, each within
//!   1e-12 of its largest element: the same linear maps of the same terms,
//!   in another order of summation. z^c and Φ against the apart ones alike,
//!   and the class energies bitwise.
//! - **The gate** (`the_gates_six_blocks_are_under_1e_8_sc_and_pc`): the
//!   six residues [`Tenants::lagrangian`] returns, each under 1e-8 at the
//!   converged CASSCF; and
//!   (`z_c_halved_is_refused_naming_the_core_core_block_sc_and_pc`)
//!   `fb_mrpt::lagrangian::Tenants::gate` at A built with z^c halved, A^corr + ½ A^Φ
//!   (Φ is linear in z^c), at the same Z and z, refused `Numerical` naming the
//!   core–core block.
//! - **The gate off**
//!   (`with_the_gate_off_z_c_halved_is_not_refused_and_the_log_says_so_sc_and_pc`):
//!   the tenants of [`Spans::streamed`] without the gate return six zeros
//!   for that A, unrefused, and the run's log holds the line saying the
//!   gate is off.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::DerefMut;

use common::water::{self, Cas, EriS, Point, Run, Shared, TOLERANCE};
use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, PartMut, part, part_mut};
use fb_core_gpu::flow::{
    Demands, Held, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_core_gpu::testing::download_at;
use fb_mrpt::class::Batch;
use fb_mrpt::functional::orbital_source;
use fb_mrpt::inputs::EnergyBars;
use fb_mrpt::nevpt2::adjoint::{Built, sc_adjoint};
use fb_mrpt::nevpt2::lagrangian::{Lagrangian, Spans};
use fb_mrpt::nevpt2::sc::{ClassEnergies, ClassEnergy};
use fb_mrpt::nevpt2::{pc_adjoint, sc_adjoint};
use fb_mrpt::{class_solve, zc};

use crate::common;
use crate::common::nevpt2_water::Shape as _;

/// Every walk at its whole extent.
const BATCH: Batch = Batch::Width(0);
/// PC's floor: the energy's, 0, the cut then max(1e-13, 100 ε √d).
const FLOOR: f64 = 0.0;
/// The sums against the parts, of the largest element.
const SUMS: f64 = 1e-12;

/// The two walks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Walk {
    Sc,
    Pc,
}

const WALKS: [Walk; 2] = [Walk::Sc, Walk::Pc];

/// PC's class energies as SC's, the norms and amplitudes empty.
fn as_sc(e: &class_solve::ClassEnergies) -> ClassEnergies {
    let classes = e.classes.clone().map(|c| ClassEnergy {
        norm: 0.0,
        energy: c.energy,
        amplitudes: Vec::new(),
    });
    ClassEnergies {
        classes,
        total: e.total,
    }
}

/// `walk` over the builders' `built`, `sc_adjoint`'s walk.
#[expect(clippy::too_many_arguments, reason = "sc_adjoint's walk and PC's ends")]
fn walk_with<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    walk: Walk,
    gpu: &GpuResources,
    s: &Shared<()>,
    built: &Built<'_>,
    bars: &mut EnergyBars<'_>,
    lambda: (&mut PartMut<'_, f64>, usize),
    host: &mut Option<H>,
    scratch: &mut PartMut<'_, f64>,
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<ClassEnergies> {
    let counts = s.functional().counts;
    match walk {
        Walk::Sc => sc_adjoint::class_energies_adjoint(
            gpu,
            &counts,
            &built.blocks(),
            &built.inputs(),
            BATCH,
            bars,
            lambda,
            host,
            scratch,
        ),
        Walk::Pc => pc_adjoint::class_energies_adjoint(
            gpu,
            &counts,
            &built.blocks(),
            &built.inputs(),
            BATCH,
            FLOOR,
            bars,
            lambda,
            host,
            host_info,
            scratch,
            info,
        )
        .map(|e| as_sc(&e)),
    }
}

/// One walk's results: the module's, and the parts computed apart.
struct Got {
    walk: Walk,
    lagrangian: Lagrangian,
    /// The module's z^c, Z and z.
    multipliers: [Vec<f64>; 3],
    /// The module's h̄, Λ, X, A and y + y^c.
    sums: [Vec<f64>; 5],
    /// E_corr's and Φ's, apart, in the same order.
    corr: [Vec<f64>; 5],
    phi: [Vec<f64>; 5],
    /// The gate at z^c halved, and the gate off's at the same.
    halved: Result<[f64; 6]>,
    halved_off: Result<[f64; 6]>,
    /// z^c from the apart A^corr, the apart Φ and class energies.
    zc: Vec<f64>,
    phi_value: f64,
    energies: ClassEnergies,
}

/// The probe's own buffers on gpu0.
struct Bufs {
    /// h̄, Λ and X, each walk's into them.
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    a: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    work: Vec<f64>,
}

struct ProbeOutput {
    cas: Cas,
    spans: Option<Spans>,
    /// The streamed layout without the gate.
    ungated: Option<Spans>,
    bufs: Bufs,
    got: Vec<Got>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The head `len` of `device` down through `staging`.
fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let (got, end) = download_at(held.gpu(0).stream(), device, (0, len), end)?;
    *staging = Some(end);
    Ok(got)
}

/// The scratch either walk takes, `(device, pinned)`.
fn walks_scratch(s: &Shared<()>) -> Result<(usize, usize)> {
    let c = s.functional().counts;
    let sc = sc_adjoint::class_energies_adjoint_scratch(&c, BATCH)?;
    let pc = pc_adjoint::class_energies_adjoint_scratch(&c, BATCH, s.lwork)?;
    Ok((sc.0.max(pc.0), sc.1.max(pc.1)))
}

/// E_corr's and Φ's adjoints apart, at the point and `walk`, z^c from
/// the apart A^corr: into `got`'s `corr`, `phi`, `zc`, `phi_value` and
/// `energies`.
#[expect(clippy::type_complexity, reason = "Got's apart fields, in their order")]
fn apart(
    s: &Shared<()>,
    manager: &fb_integrals::df_eri::EriManager,
    held: &mut Held<'_>,
    p: &mut Point<'_, '_, '_>,
    b: &mut Bufs,
    walk: Walk,
) -> Result<([Vec<f64>; 5], [Vec<f64>; 5], Vec<f64>, f64, ClassEnergies)> {
    let f = s.functional();
    let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
    let (mm, len) = (m * m, f.arrays_len());
    let (host_info, info) = (&mut b.host_info, &mut b.info);
    let (energies, epsilon) = {
        let gpu: &GpuResources = held.gpu(0);
        sc_adjoint(
            gpu,
            &f,
            (p.h_mo, p.b_mo),
            p.sets,
            (&p.vector, Parity::None),
            |built, bars, lambda, host, scratch| {
                walk_with(
                    walk,
                    gpu,
                    s,
                    built,
                    bars,
                    lambda,
                    host,
                    scratch,
                    (host_info, info),
                )
            },
            (
                &mut part_mut(&mut b.arrays, 0, len),
                &mut part_mut(&mut b.bars, 0, len),
            ),
            (
                &mut part_mut(&mut b.h_bar, 0, mm),
                &mut part_mut(&mut b.lambda, 0, q * mm),
                &mut part_mut(&mut b.y, 0, dim),
            ),
            &mut b.host,
            &mut b.scratch,
        )?
    };
    let source = |held: &mut Held<'_>, b: &mut Bufs| -> Status {
        orbital_source(
            manager,
            (&s.dims, &s.basis),
            held,
            &f,
            p.c,
            (p.h_mo, part(&b.h_bar, 0, mm), part(&b.lambda, 0, q * mm)),
            (
                &mut part_mut(&mut b.x, 0, mm),
                &mut part_mut(&mut b.a, 0, mm),
            ),
            &mut b.host,
            &mut b.scratch,
        )
    };
    source(held, b)?;
    let read = |held: &mut Held<'_>, b: &mut Bufs| -> Result<[Vec<f64>; 5]> {
        Ok([
            download(held, &b.h_bar, mm, &mut b.host)?,
            download(held, &b.lambda, q * mm, &mut b.host)?,
            download(held, &b.x, mm, &mut b.host)?,
            download(held, &b.a, mm, &mut b.host)?,
            download(held, &b.y, dim, &mut b.host)?,
        ])
    };
    let corr = read(held, b)?;
    let mut z = vec![0.0; mm];
    zc::multipliers(&f, &corr[3], &epsilon, &mut z)?;

    // Φ alone, from zero, at that z.
    let mut end = b.host.take().expect("the host end is home");
    end[..mm].copy_from_slice(&z);
    let gpu = held.gpu(0);
    end = gpu
        .stream()
        .upload(&mut part_mut(&mut b.z, 0, mm), end)?
        .sync()?;
    b.host = Some(end);
    let mut h_bar = part_mut(&mut b.h_bar, 0, mm);
    let mut lambda = part_mut(&mut b.lambda, 0, q * mm);
    let mut y = part_mut(&mut b.y, 0, dim);
    gpu.stream().zero(&mut h_bar)?;
    gpu.stream().zero(&mut lambda)?;
    gpu.stream().zero(&mut y)?;
    let phi_value = zc::adjoint(
        gpu,
        &f,
        (p.h_mo, p.b_mo),
        (&mut *p.spare, p.sets),
        (&[1.0], p.vector),
        part(&b.z, 0, mm),
        (
            &mut h_bar,
            &mut lambda,
            &mut y,
            &mut part_mut(&mut b.w_act, 0, f.counts.act.pow(2)),
        ),
        (&mut b.host, &mut b.work),
        &mut b.scratch,
    )?;
    source(held, b)?;
    let phi = read(held, b)?;
    Ok((corr, phi, z, phi_value, energies))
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
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<()>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (n, m, q, a, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, f.counts.act, s.dim());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let walks = walks_scratch(s)?;
        let spans = Spans::new(
            &mut device,
            &mut pinned,
            &f,
            (&s.alpha, &s.beta),
            (&s.dims, 1),
            walks,
        )?;
        let ungated = Spans::streamed(
            &mut device,
            &mut pinned,
            &f,
            ((&s.alpha, &s.beta), Parity::None),
            (&s.dims, 1),
            walks,
            (1, false),
            false,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (ad, ap) = f.adjoint_scratch(dim)?;
        let (sd, sp) = f.source_scratch(n);
        let (zd, zp, zw) = zc::adjoint_scratch(&f, 1, &sizing);
        let scratch = ad.max(walks.0).max(sd).max(zd);
        let host = [ap, walks.1, sp, zp, q * m * m, dim]
            .into_iter()
            .max()
            .unwrap_or(1);
        common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len.max(1));
        let len = f.arrays_len();
        Ok(ProbeOutput {
            cas,
            spans: Some(spans),
            ungated: Some(ungated),
            bufs: Bufs {
                h_bar: dev(m * m),
                lambda: dev(q * m * m),
                x: dev(m * m),
                arrays: dev(len),
                bars: dev(len),
                y: dev(dim),
                a: dev(m * m),
                z: dev(m * m),
                w_act: dev(a * a),
                scratch: dev(scratch),
                info: budget.device::<i32>(0, 1),
                host: Some(budget.pinned(0, host)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                work: vec![0.0; zw],
            },
            got: Vec::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's gated and ungated calls in the order its buffers are written"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, ()>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let mm = m * m;
        let mut tenants = out.spans.take().expect("laid out once").carve(lease);
        let mut ungated = out.ungated.take().expect("laid out once").carve(lease);
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, mut p| {
            for walk in WALKS {
                let mut multipliers = [vec![0.0; mm], vec![0.0; s.count()], vec![0.0; dim]];
                let lagrangian = {
                    let b = &mut *bufs;
                    let [inactive, z_o, z_c] = &mut multipliers;
                    let (host_info, info) = (&mut b.host_info, &mut b.info);
                    tenants.lagrangian(
                        manager,
                        (&s.dims, &s.basis),
                        held,
                        (p.c, p.h_ao, p.h_mo, p.b_mo),
                        (p.sets, (p.vector, Parity::None)),
                        |gpu, built, bars, lambda, host, scratch| {
                            walk_with(
                                walk,
                                gpu,
                                s,
                                built,
                                bars,
                                lambda,
                                host,
                                scratch,
                                (host_info, info),
                            )
                        },
                        (&mut *p.relaxed, &p.gradient, &p.diagonal, TOLERANCE),
                        (
                            &mut part_mut(&mut b.h_bar, 0, mm),
                            &mut part_mut(&mut b.lambda, 0, q * mm),
                            &mut part_mut(&mut b.x, 0, mm),
                        ),
                        (inactive, z_o, z_c),
                    )?
                };
                println!(
                    "{walk:?}: E_corr {:.12}, Φ {:.3e}, max |z^c| {:.3e}, min gap {:.3e}, \
                     Z-vector {} products at {:.3e}",
                    lagrangian.energies.total,
                    lagrangian.phi,
                    lagrangian.multipliers.max_z,
                    lagrangian.multipliers.min_gap,
                    lagrangian.products,
                    lagrangian.residual
                );
                let b = &mut *bufs;
                let sums = [
                    download(held, &b.h_bar, mm, &mut b.host)?,
                    download(held, &b.lambda, q * mm, &mut b.host)?,
                    download(held, &b.x, mm, &mut b.host)?,
                    download(held, &tenants.downstream.a(), mm, &mut b.host)?,
                    download(held, &tenants.downstream.y(), dim, &mut b.host)?,
                ];
                let (corr, phi, zc, phi_value, energies) =
                    apart(s, manager, held, &mut p, b, walk)?;
                // A at z^c halved: A^corr + ½ A^Φ, Φ linear in z^c.
                let a_halved: Vec<f64> = corr[3]
                    .iter()
                    .zip(&phi[3])
                    .map(|(c, p)| c + 0.5 * p)
                    .collect();
                let halved = tenants.downstream.gate(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (p.c, p.h_ao),
                    (p.sets, p.vector),
                    &a_halved,
                    (&multipliers[1], &multipliers[2]),
                );
                let halved_off = ungated.downstream.gate(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (p.c, p.h_ao),
                    (p.sets, p.vector),
                    &a_halved,
                    (&multipliers[1], &multipliers[2]),
                );
                got.push(Got {
                    walk,
                    lagrangian,
                    multipliers,
                    sums,
                    corr,
                    phi,
                    zc,
                    phi_value,
                    energies,
                    halved,
                    halved_off,
                });
            }
            Ok(())
        })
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

fn run() -> Plan<Run<ProbeOutput, ()>> {
    water::run(Probe, ())
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_zvectors_residual_is_under_the_response_tolerance_sc_and_pc() {
    let plan = run();
    let got = &plan.output(Probe).got;
    assert_eq!(got.len(), WALKS.len());
    for g in got {
        let l = &g.lagrangian;
        assert!(
            l.residual <= TOLERANCE,
            "{:?}: the Z-vector's residual {:.3e} is past {TOLERANCE:e}",
            g.walk,
            l.residual
        );
        assert!(l.products > 0, "{:?}: no product of H̃ taken", g.walk);
        assert!(
            g.multipliers[1]
                .iter()
                .chain(&g.multipliers[2])
                .all(|v| v.is_finite()),
            "{:?}: a multiplier is not finite",
            g.walk
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_summed_fields_are_e_corrs_and_phis_sc_and_pc() {
    let plan = run();
    let got = &plan.output(Probe).got;
    assert_eq!(got.len(), WALKS.len());
    for g in got {
        let names = ["h̄", "Λ", "X", "A", "y + y^c"];
        for (k, name) in names.iter().enumerate() {
            let parts: Vec<f64> = g.corr[k]
                .iter()
                .zip(&g.phi[k])
                .map(|(c, p)| c + p)
                .collect();
            let scale = max_abs(&g.sums[k]).max(max_abs(&parts));
            let worst = g.sums[k]
                .iter()
                .zip(&parts)
                .fold(0.0_f64, |w, (s, p)| w.max((s - p).abs()));
            println!(
                "{:?} {name}: |sum − parts| {worst:.1e} of {scale:.3e}",
                g.walk
            );
            assert!(
                worst <= SUMS * scale,
                "{:?}: {name} misses its parts by {worst:.3e}, of {scale:.3e}",
                g.walk
            );
        }
        let l = &g.lagrangian;
        let scale = max_abs(&g.multipliers[0]).max(max_abs(&g.zc));
        let worst = g.multipliers[0]
            .iter()
            .zip(&g.zc)
            .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
        assert!(
            worst <= SUMS * scale,
            "{:?}: z^c misses the apart one by {worst:.3e}",
            g.walk
        );
        assert!(
            (l.phi - g.phi_value).abs() <= SUMS * (l.phi.abs() + max_abs(&g.zc)),
            "{:?}: Φ {:.15e} against {:.15e} apart",
            g.walk,
            l.phi,
            g.phi_value
        );
        assert!(l.multipliers.max_z > 0.0, "{:?}: z^c is zero", g.walk);
        assert_eq!(l.energies.total, g.energies.total, "{:?}", g.walk);
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gates_six_blocks_are_under_1e_8_sc_and_pc() {
    let plan = run();
    let got = &plan.output(Probe).got;
    assert_eq!(got.len(), WALKS.len());
    for g in got {
        let worst = g.lagrangian.asymmetry;
        println!("{:?}: the gate's blocks {worst:?}", g.walk);
        assert!(
            worst.iter().all(|w| *w < 1e-8),
            "{:?}: a block past 1e-8: {worst:?}",
            g.walk
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn z_c_halved_is_refused_naming_the_core_core_block_sc_and_pc() {
    let plan = run();
    let got = &plan.output(Probe).got;
    assert_eq!(got.len(), WALKS.len());
    for g in got {
        let e = g.halved.as_ref().expect_err("z^c halved passed the gate");
        println!("{:?}: {e}", g.walk);
        assert_eq!(e.kind, ErrorKind::Numerical, "{:?}: {e}", g.walk);
        assert!(
            e.to_string().contains("core–core block"),
            "{:?}: not the core–core block: {e}",
            g.walk
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_the_gate_off_z_c_halved_is_not_refused_and_the_log_says_so_sc_and_pc() {
    let log = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("nevpt2_lagrangian_gate.log");
    let _ = std::fs::remove_file(&log);
    fb_core::log::add_file_sink(&log).expect("the test's log opens");
    let plan = run();
    let got = &plan.output(Probe).got;
    assert_eq!(got.len(), WALKS.len());
    for g in got {
        let worst = g
            .halved_off
            .as_ref()
            .expect("z^c halved is refused with the gate off");
        assert_eq!(*worst, [0.0; 6], "{:?}: the gate off reports zeros", g.walk);
    }
    fb_core::log::flush();
    let text = std::fs::read_to_string(&log).expect("the test's log reads");
    let off = text
        .lines()
        .filter(|l| l.contains("the symmetry gate is off"))
        .count();
    println!("the gate off: {off} warning line(s)");
    assert!(off >= 1, "no line says the gate is off");
}
