//! The `eom_transition` step's body: the dipole matrices built on the host
//! (`fb_integrals_host::r_moment::moment_into` at order 1, about the
//! coordinate origin, as `multipoles` builds them) and taken into the
//! SCF's orbitals on gpu0, `Cᵀ r C`; r0's integrals from the MO store
//! (`fb_cc::eom::transition::TransitionPhase::ground`); then a root at a
//! time its two densities and their moments on gpu0, and one read of
//! every root's moments and r0 at the end.

use fb_cc::ccsd::Vector;
use fb_cc::eom::transition::{Integrals, Results, Root, TransitionPhase};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{GpuResources, OP_N, OP_T, Pending, blas_extent, part, part_mut};
use fb_core_gpu::flow::{Held, StepStreams, View};
use fb_core_gpu::turn_read;
use fb_integrals_host::r_moment::moment_into;
use fb_recipes::congruence;

use super::{EomTransitionOutput, EomTransitionStep, ORIGIN, Spans, spans};
use crate::bus::MainBus;
use crate::steps::GPU0;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::Cut;
use crate::steps::ccsd::gradient::CcsdLambdaStep;
use crate::steps::ccsd::turn::ring_of;
use crate::steps::eom::EomStep;
use crate::steps::eom::left::EomLeftStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;

/// The loop's spans: a root's densities, its vectors and the results on
/// the device, and pinned, the root's host end and the densities' staging.
struct Rooted {
    d0k: Span<f64>,
    dk0: Span<f64>,
    root: Span<f64>,
    results: Span<f64>,
    h_root: Span<f64>,
    h_stage: Span<f64>,
    h_results: Span<f64>,
}

/// What every root reads on gpu0.
///
/// `[t2, t1, λ2, λ1]`, the MO dipoles, `(ia|jb)` and `F̃_ov` at t1, the
/// phase's scratch, the three uploads still pending, and the loop's spans.
struct Ground<'s, 'l> {
    ground: DeviceScratch<'l, f64>,
    r: DeviceScratch<'l, f64>,
    g: DeviceScratch<'l, f64>,
    f_ov: DeviceScratch<'l, f64>,
    work: DeviceScratch<'l, f64>,
    ups: Pending<'s, Hosts<'l>, false>,
    rest: Rooted,
}

/// The host ends of the three uploads every root shares.
type Hosts<'l> = (
    (PinnedScratch<'l, f64>, PinnedScratch<'l, f64>),
    PinnedScratch<'l, f64>,
);

/// What every root shares, enqueued on gpu0: the dipoles, the store's
/// `(ai|Q)` and the ground state's amplitudes up, `Cᵀ r C`, and r0's
/// integrals.
///
/// # Errors
/// A copy's, a gemm's or a contraction's failure.
fn shared_up<'s, 'l>(
    gpu: &'s GpuResources,
    view: &View<'_, MainBus, EomTransitionStep>,
    phase: &TransitionPhase,
    cut: &Cut,
    scratch: &'l Lease<'_>,
    s: Spans,
) -> Result<Ground<'s, 'l>> {
    let shared = view.shared();
    let (scf, store, ccsd, lambda) = (
        view.read(ScfStep),
        view.read(MoStoreStep),
        view.read(CcsdStep),
        view.read(CcsdLambdaStep),
    );
    let (n, ov, l2) = (cut.f + cut.o + cut.v, cut.o * cut.v, cut.l2());
    let stream = gpu.stream();

    // The dipole matrices, the store's (ai|Q) and [t2, t1, λ2, λ1] up.
    let mut h_r = scratch.pinned(GPU0, s.h_r);
    (shared.host_pool()).install(|| moment_into(&shared.basis, ORIGIN, 1, &mut h_r));
    let mut h_b = scratch.pinned(GPU0, s.h_b);
    h_b.copy_from_slice(store.vo());
    let mut h_ground = scratch.pinned(GPU0, s.h_ground);
    let mut at = 0;
    for x in [ccsd.t2(), ccsd.t1(), lambda.l2(), lambda.l1()] {
        h_ground[at..at + x.len()].copy_from_slice(x);
        at += x.len();
    }
    let (mut r_ao, mut b, mut ground) = (
        scratch.device(GPU0, s.r_ao),
        scratch.device(GPU0, s.b),
        scratch.device(GPU0, s.ground),
    );
    let ups = (stream.upload(&mut r_ao, h_r)?)
        .join(stream.upload(&mut b, h_b)?)?
        .join(stream.upload(&mut ground, h_ground)?)?;

    // r = Cᵀ r_ao C a component, column-major and symmetric.
    let (mut w, mut r) = (scratch.device(GPU0, s.w), scratch.device(GPU0, s.r));
    let c = scf.c_device();
    for x in 0..3 {
        let ao = part(&r_ao, x * n * n, n * n);
        let mut mo = part_mut(&mut r, x * n * n, n * n);
        congruence(
            gpu,
            (n, n, n, n),
            (OP_T, c),
            &ao,
            (OP_N, c),
            (1.0, 0.0),
            &mut w,
            &mut mo,
        )?;
    }

    // (ia|jb) and F̃_ov at t1.
    let (mut g, mut f_ov, mut work) = (
        scratch.device(GPU0, s.g),
        scratch.device(GPU0, s.f_ov),
        scratch.device(GPU0, s.work),
    );
    let t1 = part(&ground, l2, ov);
    let to = Integrals {
        g: &mut g,
        f_ov: &mut f_ov,
    };
    phase.ground(gpu, cut.q, &b, &t1, to, &mut work)?;
    let rest = Rooted {
        d0k: s.d0k,
        dk0: s.dk0,
        root: s.root,
        results: s.results,
        h_root: s.h_root,
        h_stage: s.h_stage,
        h_results: s.h_results,
    };
    Ok(Ground {
        ground,
        r,
        g,
        f_ov,
        work,
        ups,
        rest,
    })
}

/// Every root's moments, r0 and ω out of the results' host copy `h`.
fn roots_out(out: &mut EomTransitionOutput, h: &[f64], omega: &[f64]) {
    let roots = omega.len();
    for k in 0..roots {
        out.m0k[3 * k..3 * k + 3].copy_from_slice(&h[6 * k..6 * k + 3]);
        out.mk0[3 * k..3 * k + 3].copy_from_slice(&h[6 * k + 3..6 * k + 6]);
        out.r0[k] = h[6 * roots + k];
        out.omega[k] = omega[k];
    }
}

/// Every root's `M_0k`, `M_k0` and r0 into `out`, f's operands, and ω.
///
/// # Errors
/// A copy's, a gemm's or a contraction's failure; `Unsupported` past the
/// gemms' 32-bit extents; `InvalidConfig` with no device.
pub(super) fn run(
    out: &mut EomTransitionOutput,
    view: &View<'_, MainBus, EomTransitionStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let Some(its) = streams.gpus().first() else {
        return Err(Error::config("the eom_transition step runs on a device"));
    };
    let ring = ring_of(its)?;
    let (eom, left) = (view.read(EomStep), view.read(EomLeftStep));
    let cut = out.cut;
    let roots = out.omega.len();
    let (n, ov, l2) = (cut.f + cut.o + cut.v, cut.o * cut.v, cut.l2());
    // The congruences below take n as their i32 extent.
    blas_extent("n_mo", n)?;
    let phase = TransitionPhase::new(cut.f, cut.o, cut.v);
    let (_, _, s) = spans(&cut, roots);
    let gpu = held.gpu(GPU0);
    let stream = gpu.stream();
    let Ground {
        ground,
        r,
        g,
        f_ov,
        mut work,
        ups,
        rest: s,
    } = shared_up(gpu, view, &phase, &cut, scratch, s)?;
    let (t2, t1) = (part(&ground, 0, l2), part(&ground, l2, ov));
    let (lambda2, lambda1) = (part(&ground, l2 + ov, l2), part(&ground, 2 * l2 + ov, ov));
    let (t, lambda) = (
        Vector {
            singles: t1,
            doubles: t2,
        },
        Vector {
            singles: lambda1,
            doubles: lambda2,
        },
    );
    let integrals = Integrals {
        g: part(&g, 0, l2),
        f_ov: part(&f_ov, 0, ov),
    };

    // A root at a time: its vectors up, its densities and their moments.
    let (mut d0k, mut dk0) = (scratch.device(GPU0, s.d0k), scratch.device(GPU0, s.dk0));
    let (mut root, mut results) = (
        scratch.device(GPU0, s.root),
        scratch.device(GPU0, s.results),
    );
    let mut h_root = scratch.pinned(GPU0, s.h_root);
    let mut staging = scratch.pinned(GPU0, s.h_stage);
    let mut ups = Some(ups);
    for k in 0..roots {
        let mut at = 0;
        for x in [
            &eom.r2()[k * l2..][..l2],
            &eom.r1()[k * ov..][..ov],
            &left.l2()[k * l2..][..l2],
            &left.l1()[k * ov..][..ov],
        ] {
            h_root[at..at + x.len()].copy_from_slice(x);
            at += x.len();
        }
        // The copy waits behind the last root's work, which read `root`.
        h_root = turn_read!(stream.upload(&mut root, h_root)?)?;
        if let Some(ups) = ups.take() {
            let _hosts = turn_read!(ups)?;
        }
        let right = Vector {
            singles: part(&root, l2, ov),
            doubles: part(&root, 0, l2),
        };
        let left = Vector {
            singles: part(&root, 2 * l2 + ov, ov),
            doubles: part(&root, l2 + ov, l2),
        };
        let mut r0 = part_mut(&mut results, 6 * roots + k, 1);
        staging = phase.d0k(
            gpu,
            ring,
            staging,
            &Root {
                omega: eom.omega()[k],
                t,
                l: lambda,
                r: right,
                integrals,
            },
            Results {
                d: &mut d0k,
                r0: &mut r0,
            },
            &mut work,
        )?;
        phase.dk0(gpu, t, left, &mut dk0, &mut work)?;
        let mut m = part_mut(&mut results, 6 * k, 3);
        phase.moments(gpu, &r, &d0k, &mut m, &mut work)?;
        let mut m = part_mut(&mut results, 6 * k + 3, 3);
        phase.moments(gpu, &r, &dk0, &mut m, &mut work)?;
    }
    if let Some(ups) = ups {
        let _hosts = turn_read!(ups)?;
    }
    let h = turn_read!(stream.download(scratch.pinned(GPU0, s.h_results), &results)?)?;
    roots_out(out, &h, &eom.omega()[..roots]);
    Ok(())
}
