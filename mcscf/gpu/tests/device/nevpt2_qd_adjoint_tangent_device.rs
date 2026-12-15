//! `fb_mcscf::nevpt2::hessian_product::qd_adjoint_tangent` (tier 4,
//! `docs/nevpt2_hessian.md`, "The Hessian-vector product"): the tangent of
//! QD-NEVPT2's E\[W\] adjoint at fixed weights along (ḣ, Ḃ, {ċ_r}), SC's
//! pair walk passed in, on `common::water`'s state-averaged point (`Sa`):
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4),
//! all-electron, its SA2 at (0.5, 0.5) converged in the test from the
//! committed start and canonicalized over f^SA, then its correlated core
//! (orbitals 1 and 2) and its virtuals each mixed on the host by
//! `MIXED_SEEDS`' rotations (`common::water::Water`'s mixing, carried to h
//! and B in the MO basis; the roots, over the active space, unmoved), as
//! `nevpt2_adjoint_device.rs`'s mixed point. It is the water, not
//! `h6_631g_sa2` or `h2co_ccpvdz_sa2_weighted`, whose fixtures carry no
//! orbitals, CI, h_AO or AO B, so E\[W\](h, B, {c_r}) cannot be built on
//! them (the note of #3355's split, decided for the water as #3328 did).
//! Three directions seeded on the host, each ḣ symmetric and each Ḃ_L
//! symmetric in its orbital pair, of unit norm: (ḣ, Ḃ, 0), (0, 0, {u_r})
//! and (ḣ, Ḃ, {u_r}), each u_r a random singlet orthogonal to every root,
//! of unit norm, raw (the functional is the raw one).
//!
//! - **Linear in W** (`the_qd_adjoint_tangent_is_linear_in_w_and_one_root_is_the_single_states`):
//!   W₁ a seeded symmetric 2 × 2 of trace 1 and W₂ one of trace 0; every
//!   ḣ̄, Λ̇ and ẏ at a W₁ + b W₂ (`AB`) is a times W₁'s plus b times W₂'s
//!   within 1e-10 of its largest element. E\[W\] = Σ W_MN H_MN is linear in W at fixed (h, B,
//!   c), every bar is, and so is their tangent, the walk's empty tuples'
//!   limit among them; what is left is the three runs' rounding.
//! - **One root of weight 1, W = \[1\]**: over the point's first root,
//!   ḣ̄, Λ̇ and ẏ against `adjoint_tangent`'s over SC's one-root walks,
//!   along the same directions (ċ that root's u_0), within 1e-10 of each
//!   one's largest element: `qd_adjoint` at one root is `sc_adjoint`'s
//!   arithmetic, and the QD sweep's root step is the one-root sweep's RDM
//!   step, its traces the table's.
//! - **A weight slot is refused** `Unsupported`, naming #4088, before
//!   anything runs.
//!
//! Every run is in one process on the same point, so the checks hold on
//! any card and need no committed reference.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian_product::{
    adjoint_tangent, qd_adjoint_tangent, qd_adjoint_tangent_scratch,
};
use fb_mcscf::nevpt2::qd_adjoint::arrays_len;
use fb_mcscf::nevpt2::qd_hvp::{
    sc_effective_hamiltonian_hvp_partnered, sc_effective_hamiltonian_hvp_scratch,
};
use fb_mcscf::nevpt2::sc_adjoint::{
    class_energies_adjoint, class_energies_adjoint_scratch, sc_effective_hamiltonian_adjoint,
    sc_effective_hamiltonian_adjoint_scratch,
};
use fb_mcscf::nevpt2::sc_hvp::{class_energies_hvp_partnered, class_energies_hvp_scratch};
use fb_mcscf::nevpt2::tangent::qd_outputs_len;

use crate::common;

use common::water::{self, BATCH, Cas, EriS, MIXED_SEEDS, Run, Sa, Shared};
use common::{fd, singlet};

/// The state average's weights.
const SA2: [f64; 2] = [0.5, 0.5];
/// The directions' seed, and W₁'s and W₂'s.
const SEED: u64 = 33_590;
const W_SEEDS: [u64; 2] = [33_591, 33_592];
/// The directions of the run: (ḣ, Ḃ, 0), (0, 0, {u_r}) and (ḣ, Ḃ, {u_r}).
const K: usize = 3;
/// The linear combination's a and b.
const AB: (f64, f64) = (0.7, -1.3);
/// Linearity in W and the one-root comparison, of each output's largest
/// element.
const SAME: f64 = 1e-10;

/// One call's tangents, read back: ḣ̄, Λ̇ and ẏ over every direction.
#[derive(Default, Clone)]
struct Tangents {
    h: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
}

#[derive(Default)]
struct Got {
    at_w: Vec<Tangents>,
    qd_one: Tangents,
    single: Tangents,
    refusal: Option<(ErrorKind, String)>,
}

struct Bufs {
    vectors: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    value: DeviceBuf<f64>,
    tangents: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    bar_dot: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    h_t: DeviceBuf<f64>,
    lambda_t: DeviceBuf<f64>,
    y_t: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    /// h and B at the mixed orbitals.
    mo: [DeviceBuf<f64>; 2],
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// A seeded symmetric `n × n` W, its trace `trace`.
fn seeded_w(seed: u64, n: usize, trace: f64) -> Vec<f64> {
    let v = fd::direction(seed, n * n);
    let mut w: Vec<f64> = (0..n * n)
        .map(|k| 0.5 * (v[k] + v[(k % n) * n + k / n]))
        .collect();
    let shift = (trace - (0..n).map(|i| w[i * n + i]).sum::<f64>()) / n as f64;
    (0..n).for_each(|i| w[i * n + i] += shift);
    w
}

/// Direction `seed`'s ḣ (symmetric `m²`) and Ḃ (each Ḃ_L symmetric in its
/// orbital pair, `[p][r][Q]`), each of unit norm.
fn direction(seed: u64, m: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
    let h = fd::direction(seed * 100, m * m);
    let b = fd::direction(seed * 100 + 1, m * m * q);
    let h: Vec<f64> = (0..m * m)
        .map(|k| 0.5 * (h[k] + h[(k % m) * m + k / m]))
        .collect();
    let b: Vec<f64> = (0..m * m * q)
        .map(|k| {
            let (p, r, l) = (k / (m * q), (k / q) % m, k % q);
            0.5 * (b[k] + b[(r * m + p) * q + l])
        })
        .collect();
    (unit(h), unit(b))
}

/// A CI direction from `seed`: a singlet orthogonal to every root of
/// `roots` (stacked), of unit norm.
fn ci_direction(s: &Shared<()>, roots: &[f64], seed: u64) -> Vec<f64> {
    let dim = s.dim();
    let mut u = singlet(&s.alpha, &s.beta, &fd::direction(seed, dim));
    for c in roots.chunks(dim) {
        let along: f64 = u.iter().zip(c).map(|(u, c)| u * c).sum();
        u.iter_mut().zip(c).for_each(|(u, c)| *u -= along * c);
    }
    unit(u)
}

/// The point's h and B (`[p][q]` and `[p][q][Q]` over every orbital) at
/// the orbitals with the correlated core and the virtuals each mixed by
/// `MIXED_SEEDS`' rotations, as `Water::load` mixes C: orbital `p0 + i`
/// becomes `Σ_k u_ik` orbital `p0 + k`.
fn mixed(s: &Shared<()>, h: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let w = &s.water;
    let (m, q) = (w.n_mo, s.dims.n_aux);
    let mut u = vec![0.0; m * m];
    (0..m).for_each(|p| u[p * m + p] = 1.0);
    let (core, v0) = (w.n_core - 1, w.n_core + w.n_act);
    let virt = m - v0;
    for (p0, len, seed) in [(1, core, MIXED_SEEDS[0]), (v0, virt, MIXED_SEEDS[1])] {
        let r = water::rotation(seed, len);
        for i in 0..len {
            for k in 0..len {
                u[(p0 + i) * m + p0 + k] = r[i * len + k];
            }
        }
    }
    // x'[p][r][..] = Σ u[p][p'] u[r][r'] x[p'][r'][..], one index at a time.
    let turn = |x: &[f64], rest: usize| -> Vec<f64> {
        let mut once = vec![0.0; x.len()];
        for p in 0..m {
            for pp in 0..m {
                let c = u[p * m + pp];
                if c != 0.0 {
                    for k in 0..m * rest {
                        once[p * m * rest + k] += c * x[pp * m * rest + k];
                    }
                }
            }
        }
        let mut out = vec![0.0; x.len()];
        for p in 0..m {
            for r in 0..m {
                for rr in 0..m {
                    let c = u[r * m + rr];
                    if c != 0.0 {
                        for l in 0..rest {
                            out[(p * m + r) * rest + l] += c * once[(p * m + rr) * rest + l];
                        }
                    }
                }
            }
        }
        out
    };
    (turn(h, 1), turn(b, q))
}

fn unit(v: Vec<f64>) -> Vec<f64> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / n).collect()
}

/// The largest |a − b| over the largest |b|.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "the same stack");
    let scale = b.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
        / scale
}

fn download(
    gpu: &GpuResources,
    device: &impl DeviceSlice<f64>,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let e = gpu.stream().download(e, &part(device, 0, len))?.sync()?;
    let got = e[..len].to_vec();
    *end = Some(e);
    Ok(got)
}

fn upload(
    gpu: &GpuResources,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let mut e = end.take().expect("the host end is home");
    e[..host.len()].copy_from_slice(host);
    let e = gpu
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), e)?
        .sync()?;
    *end = Some(e);
    Ok(())
}

/// The more of SC's walks' scratch, one root's and the pair walk's, each
/// backwards and its second order.
fn walks(s: &Shared<()>) -> Result<(usize, usize)> {
    let c = s.functional().counts;
    let all = [
        class_energies_adjoint_scratch(&c, BATCH)?,
        class_energies_hvp_scratch(&c, BATCH)?,
        sc_effective_hamiltonian_adjoint_scratch(&c, BATCH)?,
        sc_effective_hamiltonian_hvp_scratch(&c, BATCH)?,
    ];
    Ok(all
        .iter()
        .fold((0, 0), |(d, p), &(a, b)| (d.max(a), p.max(b))))
}

/// `qd_adjoint_tangent` at `weights` and `w` over `vectors`' head along
/// the first `count` directions, SC's walks, its tangents read back.
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the call and the buffers"
)]
fn qd_call(
    gpu: &GpuResources,
    f: &Functional,
    (weights, w): (&[f64], &[f64]),
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    (dim, count, w_dot): (usize, usize, Option<&[f64]>),
    bufs: &mut Bufs,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Tangents> {
    let (m, q, n) = (f.n_mo(), f.counts.aux, weights.len());
    let (m2, qm2, ny) = (m * m, q * m * m, n * dim);
    qd_adjoint_tangent(
        gpu,
        f,
        weights,
        (h_mo, b_mo),
        sets,
        &part(&bufs.vectors, 0, ny),
        (
            part(&bufs.h_dot, 0, count * m2),
            part(&bufs.b_dot, 0, count * qm2),
            part(&bufs.c_dot, 0, count * ny),
            w_dot,
        ),
        (
            |qd, bars, lambda, transition, host, scratch| {
                sc_effective_hamiltonian_adjoint(
                    gpu,
                    &f.counts,
                    &qd.blocks(),
                    &qd.pairs(),
                    w,
                    BATCH,
                    bars,
                    lambda,
                    transition,
                    host,
                    scratch,
                )
            },
            |x, dot, bars, (lambda, frozen), transition, host, scratch| {
                let (blocks, pairs) = (dot.blocks(), dot.pairs());
                sc_effective_hamiltonian_hvp_partnered(
                    gpu,
                    &f.counts,
                    &x.blocks(),
                    &x.pairs(),
                    w,
                    BATCH,
                    &[(&blocks, &pairs[..])],
                    &[],
                    bars,
                    (std::slice::from_mut(lambda), frozen),
                    |_, bra, ket, got| transition(bra, ket, got),
                    host,
                    scratch,
                )
                .map(|(_, mut reports)| reports.remove(0))
            },
        ),
        (
            &mut bufs.value,
            &mut bufs.tangents,
            &mut bufs.bars,
            &mut bufs.bar_dot,
        ),
        (
            &mut part_mut(&mut bufs.h_bar, 0, m2),
            &mut part_mut(&mut bufs.lambda, 0, qm2),
            &mut part_mut(&mut bufs.y, 0, ny),
        ),
        (
            &mut part_mut(&mut bufs.h_t, 0, count * m2),
            &mut part_mut(&mut bufs.lambda_t, 0, count * qm2),
            &mut part_mut(&mut bufs.y_t, 0, count * ny),
        ),
        &mut bufs.host,
        scratch,
    )?;
    Ok(Tangents {
        h: download(gpu, &bufs.h_t, count * m2, &mut bufs.host)?,
        lambda: download(gpu, &bufs.lambda_t, count * qm2, &mut bufs.host)?,
        y: download(gpu, &bufs.y_t, count * ny, &mut bufs.host)?,
    })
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
        let (m, q, dim, n) = (f.n_mo(), f.counts.aux, s.dim(), SA2.len());
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA2)?;
        let walks = walks(s)?;
        let qd = qd_adjoint_tangent_scratch(&f, n, dim, walks)?;
        let one = f.adjoint_tangent_scratch(dim, walks)?;
        let scratch = device.span(qd.0.max(one.0));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let outputs = qd_outputs_len(&f, n);
        let (_, bars) = arrays_len(&f, n);
        Ok(ProbeOutput {
            sa,
            scratch: Some(scratch),
            mo: [dev(m2), dev(qm2)],
            bufs: Bufs {
                vectors: dev(n * dim),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * n * dim),
                value: dev(outputs),
                tangents: dev(K * outputs),
                bars: dev(bars),
                bar_dot: dev(bars),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(n * dim),
                h_t: dev(K * m2),
                lambda_t: dev(K * qm2),
                y_t: dev(K * n * dim),
                host: Some(budget.pinned(0, qd.1.max(one.1).max(K * qm2))),
            },
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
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
        let (m, q, dim, n) = (f.n_mo(), f.counts.aux, s.dim(), SA2.len());
        let (m2, qm2) = (m * m, q * m * m);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got, [h_mo, b_mo]) = (&mut out.bufs, &mut out.got, &mut out.mo);
        out.sa.run(s, manager, held, lease, |held, p| {
            let gpu = held.gpu(0);
            let roots = download(gpu, &p.roots, n * dim, &mut bufs.host)?;
            upload(gpu, &roots, &mut bufs.vectors, &mut bufs.host)?;
            let (h, b) = mixed(s, p.host_h, p.host_b);
            upload(gpu, &h, h_mo, &mut bufs.host)?;
            upload(gpu, &b, b_mo, &mut bufs.host)?;
            let u: Vec<f64> = (0..n)
                .flat_map(|r| ci_direction(s, &roots, SEED + 10 + r as u64))
                .collect();
            let (mut hd, mut bd, mut cd) = (Vec::new(), Vec::new(), Vec::new());
            for k in 0..K {
                let (h, b) = match k {
                    1 => (vec![0.0; m2], vec![0.0; qm2]),
                    _ => direction(SEED + k as u64, m, q),
                };
                hd.extend(h);
                bd.extend(b);
                match k {
                    0 => cd.extend(vec![0.0; n * dim]),
                    _ => cd.extend(&u),
                }
            }
            upload(gpu, &hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(gpu, &bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(gpu, &cd, &mut bufs.c_dot, &mut bufs.host)?;
            let integrals = (part(&*h_mo, 0, m2), part(&*b_mo, 0, qm2));

            // The weight slot, refused before anything runs.
            got.refusal = qd_call(
                gpu,
                &f,
                (&SA2, &seeded_w(W_SEEDS[0], n, 1.0)),
                integrals,
                p.sets,
                (dim, K, Some(&[0.0; K * 2])),
                bufs,
                &mut scratch,
            )
            .err()
            .map(|e| (e.kind, e.to_string()));

            // W₁, W₂ and a W₁ + b W₂.
            let w1 = seeded_w(W_SEEDS[0], n, 1.0);
            let w2 = seeded_w(W_SEEDS[1], n, 0.0);
            let w12: Vec<f64> = w1
                .iter()
                .zip(&w2)
                .map(|(x, y)| AB.0 * x + AB.1 * y)
                .collect();
            for w in [&w1, &w2, &w12] {
                let t = qd_call(
                    gpu,
                    &f,
                    (&SA2, w),
                    integrals,
                    p.sets,
                    (dim, K, None),
                    bufs,
                    &mut scratch,
                )?;
                got.at_w.push(t);
            }

            // One root of weight 1 at W = [1], root 0, its ċ u_0.
            let mut cd_one = vec![0.0; dim];
            cd_one.extend(&u[..dim]);
            cd_one.extend(&u[..dim]);
            upload(gpu, &cd_one, &mut bufs.c_dot, &mut bufs.host)?;
            got.qd_one = qd_call(
                gpu,
                &f,
                (&[1.0], &[1.0]),
                integrals,
                p.sets,
                (dim, K, None),
                bufs,
                &mut scratch,
            )?;
            let counts = f.counts;
            adjoint_tangent(
                gpu,
                &f,
                integrals,
                p.sets,
                &part(&bufs.vectors, 0, dim),
                (
                    part(&bufs.h_dot, 0, K * m2),
                    part(&bufs.b_dot, 0, K * qm2),
                    part(&bufs.c_dot, 0, K * dim),
                ),
                (
                    |x, bars, lambda, host, scratch| {
                        class_energies_adjoint(
                            gpu,
                            &counts,
                            &x.blocks(),
                            &x.inputs(),
                            BATCH,
                            bars,
                            lambda,
                            host,
                            scratch,
                        )
                    },
                    |x, dot, bars, lambda, host, scratch| {
                        class_energies_hvp_partnered(
                            gpu,
                            &counts,
                            &x.blocks(),
                            &x.inputs(),
                            (&dot.blocks(), &dot.inputs()),
                            &[],
                            BATCH,
                            bars,
                            lambda,
                            host,
                            scratch,
                        )
                        .map(|(_, report)| report)
                    },
                ),
                (
                    &mut bufs.value,
                    &mut bufs.tangents,
                    &mut bufs.bars,
                    &mut bufs.bar_dot,
                ),
                (
                    &mut part_mut(&mut bufs.h_bar, 0, m2),
                    &mut part_mut(&mut bufs.lambda, 0, qm2),
                    &mut part_mut(&mut bufs.y, 0, dim),
                ),
                (
                    &mut part_mut(&mut bufs.h_t, 0, K * m2),
                    &mut part_mut(&mut bufs.lambda_t, 0, K * qm2),
                    &mut part_mut(&mut bufs.y_t, 0, K * dim),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            got.single = Tangents {
                h: download(gpu, &bufs.h_t, K * m2, &mut bufs.host)?,
                lambda: download(gpu, &bufs.lambda_t, K * qm2, &mut bufs.host)?,
                y: download(gpu, &bufs.y_t, K * dim, &mut bufs.host)?,
            };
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The module's doc.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_adjoint_tangent_is_linear_in_w_and_one_root_is_the_single_states() {
    let plan = water::run(Probe, ());
    let got = &plan.output(Probe).got;

    let (kind, message) = got.refusal.clone().expect("a weight slot is refused");
    assert_eq!(kind, ErrorKind::Unsupported, "{message}");
    assert!(message.contains("#4088"), "{message}");

    let [a, b, sum] = &got.at_w[..] else {
        panic!("three runs at W")
    };
    for (name, x, y, s) in [
        ("ḣ̄", &a.h, &b.h, &sum.h),
        ("Λ̇", &a.lambda, &b.lambda, &sum.lambda),
        ("ẏ", &a.y, &b.y, &sum.y),
    ] {
        let added: Vec<f64> = x.iter().zip(y).map(|(x, y)| AB.0 * x + AB.1 * y).collect();
        let off = relative(&added, s);
        println!(
            "linear in W: {name} at a W₁ + b W₂ off a and b of theirs by {off:.1e} of its largest"
        );
        assert!(off <= SAME, "{name} is {off:.1e} off linear in W");
    }

    let (qd, one) = (&got.qd_one, &got.single);
    for (name, x, y) in [
        ("ḣ̄", &qd.h, &one.h),
        ("Λ̇", &qd.lambda, &one.lambda),
        ("ẏ", &qd.y, &one.y),
    ] {
        let off = relative(x, y);
        println!("one root: {name} off adjoint_tangent's by {off:.1e} of its largest");
        assert!(off <= SAME, "{name} is {off:.1e} off the single state's");
    }
}
