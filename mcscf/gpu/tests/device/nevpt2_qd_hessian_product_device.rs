//! `fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product` (tier 4,
//! `docs/nevpt2_hessian.md`, "The Hessian-vector product"): SC-QD's product
//! of E\[W\] + Φ^SA in (h, B, {c_r}) at fixed weights, on
//! `common::water`'s state-averaged point (`Sa`): `casscf_fock.json`'s
//! water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), all-electron, its SA2 at
//! (0.5, 0.5), the correlated core and the virtuals each mixed on the host
//! by `MIXED_SEEDS`' rotations (h and B carried there; the roots, over the
//! active space, unmoved), as `nevpt2_qd_adjoint_tangent_device.rs`'s
//! point. W = R Rᵀ at R = (0.8, 0.6), a state's form; the multipliers z
//! seeded on the host, symmetric over the core–core and virtual–virtual
//! pairs, as z^c is laid out. Three directions seeded on the host, ḣ
//! symmetric and each Ḃ_L symmetric in its orbital pair, of unit norm:
//! (ḣ, Ḃ, 0), (0, 0, {ċ_r}) and (ḣ, Ḃ, {ċ_r}), each ċ_r a unit singlet
//! orthogonal to both roots plus 0.3 c_r + 0.2 c_s (s the other root), so
//! the generators' projection has an in-span share to take off.
//!
//! - **One root** (`the_qd_product_is_symmetric_and_one_root_is_the_single_states`):
//!   at root 0 of weight 1, W = \[1\], along the same (ḣ, Ḃ) with ċ that
//!   root's unit singlet ⊥ both roots, h̄, Λ, X and A whole and y's part ⊥
//!   c against `sc_hessian_product`'s, each within 1e-10 of the field's
//!   largest element: the same terms in another order. y's share along c
//!   is the sphere's normalization −c (u·y), which the root set's
//!   exponential parametrization does not have.
//! - **Symmetric over pairs** of directions, no ẇ slot: ⟨d_a, P d_b⟩ =
//!   ⟨d_b, P d_a⟩ over (h, B, every raw ċ_r) within 1e-9 of the pairings'
//!   term scale, the round-off of the contractions, as
//!   `sc_hessian_product`'s symmetry line.
//! - **Refusals**: root 1 moved by 1e-8 c_0 (an overlap 1e-8 off)
//!   `InvalidConfig`, naming the overlap; a weight slot `Unsupported`,
//!   naming #4088, before anything runs.
//! - **No empty tuple populated** along any direction, every ket of every
//!   report: the point is off the symmetric one, where a pair that both
//!   populate one is not bilinear (`docs/nevpt2_hessian.md`, "SC").
//!
//! Every run is in one process on the same point, so the checks hold on
//! any card and need no committed reference; the five-point difference is
//! #4090's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::hessian_product::{
    product_len, qd_sc_hessian_product, qd_sc_hessian_product_scratch, sc_hessian_product,
    sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::qd_hvp::QdEmptyReport;

use crate::common;

use common::water::{self, BATCH, Cas, EriS, MIXED_SEEDS, Run, Sa, Shared};
use common::{fd, singlet};

/// The state average's weights, and W = R Rᵀ at R = (0.8, 0.6).
const SA2: [f64; 2] = [0.5, 0.5];
const W: [f64; 4] = [0.64, 0.48, 0.48, 0.36];
/// The directions' seed.
const SEED: u64 = 40_890;
/// The directions of the run: (ḣ, Ḃ, 0), (0, 0, {ċ_r}) and (ḣ, Ḃ, {ċ_r}).
const K: usize = 3;
/// The one-root comparison, of each field's largest element.
const SAME: f64 = 1e-10;
/// The symmetry, of the pairings' term scale.
const SYMMETRIC: f64 = 1e-9;
/// How far root 1 is moved along root 0 for the refusal.
const SKEW: f64 = 1e-8;

/// One product, read back field by field over every direction.
#[derive(Default, Clone)]
struct Fields {
    h: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
    x: Vec<f64>,
    a: Vec<f64>,
}

#[derive(Default)]
struct Got {
    /// The SA2 run's directions, raw, and its product.
    hd: Vec<f64>,
    bd: Vec<f64>,
    cd: Vec<f64>,
    sa: Fields,
    /// Root 0 at weight 1, its ċ, and `sc_hessian_product`'s there.
    root: Vec<f64>,
    qd_one: Fields,
    single: Fields,
    reports: Vec<QdEmptyReport>,
    skewed: Option<(ErrorKind, String)>,
    slot: Option<(ErrorKind, String)>,
}

struct Bufs {
    vectors: DeviceBuf<f64>,
    skewed: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    work: Vec<f64>,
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

/// Seeded multipliers z, symmetric over the core–core and virtual–virtual
/// pairs and zero elsewhere, as z^c is laid out.
fn multipliers(m: usize, nc: usize, v0: usize) -> Vec<f64> {
    let r = fd::direction(SEED + 30, m * m);
    let mut z = vec![0.0; m * m];
    for p in 0..m {
        for qq in 0..p {
            if (p < nc && qq < nc) || (p >= v0 && qq >= v0) {
                let v = 0.05 * m as f64 * r[p * m + qq];
                z[p * m + qq] = v;
                z[qq * m + p] = v;
            }
        }
    }
    z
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
    (at, len): (usize, usize),
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let e = gpu.stream().download(e, &part(device, at, len))?.sync()?;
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

/// The product's five fields over `K` directions of `ny` doubles of y.
fn fields(
    gpu: &GpuResources,
    product: &DeviceBuf<f64>,
    (m2, qm2, ny): (usize, usize, usize),
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Fields> {
    let mut at = 0;
    let mut next = |len: usize, end: &mut Option<PinnedBuf<f64>>| {
        let got = download(gpu, product, (at, K * len), end);
        at += K * len;
        got
    };
    Ok(Fields {
        h: next(m2, end)?,
        lambda: next(qm2, end)?,
        y: next(ny, end)?,
        x: next(m2, end)?,
        a: next(m2, end)?,
    })
}

/// ⟨d_a, P d_b⟩ over (h, B, c), and its term scale: Σ of each pairing's
/// |terms|.
fn pairing(got: &Got, (a, b): (usize, usize), (m2, qm2, ny): (usize, usize, usize)) -> (f64, f64) {
    let mut value = 0.0;
    let mut scale = 0.0;
    for (t, p, n) in [
        (&got.hd, &got.sa.h, m2),
        (&got.bd, &got.sa.lambda, qm2),
        (&got.cd, &got.sa.y, ny),
    ] {
        for (x, y) in t[a * n..(a + 1) * n].iter().zip(&p[b * n..(b + 1) * n]) {
            value += x * y;
            scale += (x * y).abs();
        }
    }
    (value, scale)
}

/// y's part ⊥ the unit `c`, direction by direction.
fn perpendicular(y: &[f64], c: &[f64]) -> Vec<f64> {
    y.chunks(c.len())
        .flat_map(|yk| {
            let along: f64 = yk.iter().zip(c).map(|(y, c)| y * c).sum();
            yk.iter().zip(c).map(move |(y, c)| y - along * c)
        })
        .collect()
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
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let all = [
            qd_sc_hessian_product_scratch(&f, &spans, n, K, BATCH)?,
            qd_sc_hessian_product_scratch(&f, &spans, 1, K, BATCH)?,
            sc_hessian_product_scratch(&f, &spans, K, BATCH)?,
        ];
        let (need, host, work) = all.iter().fold((0, 0, 0), |(d, p, w), &(a, b, c)| {
            (d.max(a), p.max(b), w.max(c))
        });
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let len = K * product_len(&f, n * dim);
        Ok(ProbeOutput {
            sa,
            scratch: Some(scratch),
            mo: [dev(m2), dev(qm2)],
            bufs: Bufs {
                vectors: dev(n * dim),
                skewed: dev(n * dim),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * n * dim),
                z: dev(m2),
                product: dev(len),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(len))),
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
        let (m2, qm2, ny) = (m * m, q * m * m, n * dim);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got, [h_mo, b_mo]) = (&mut out.bufs, &mut out.got, &mut out.mo);
        out.sa.run(s, manager, held, lease, |held, p| {
            let gpu = held.gpu(0);
            let roots = download(gpu, &p.roots, (0, ny), &mut bufs.host)?;
            upload(gpu, &roots, &mut bufs.vectors, &mut bufs.host)?;
            let (h, b) = mixed(s, p.host_h, p.host_b);
            upload(gpu, &h, h_mo, &mut bufs.host)?;
            upload(gpu, &b, b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let zs = multipliers(m, nc, nc + f.counts.act);
            upload(gpu, &zs, &mut bufs.z, &mut bufs.host)?;
            let ci = |r: usize| ci_direction(s, &roots, SEED + 10 + r as u64);
            let raw: Vec<f64> = (0..n)
                .flat_map(|r| {
                    let (own, other) = (&roots[r * dim..][..dim], &roots[(1 - r) * dim..][..dim]);
                    ci(r)
                        .iter()
                        .zip(own.iter().zip(other))
                        .map(|(u, (c, o))| u + 0.3 * c + 0.2 * o)
                        .collect::<Vec<_>>()
                })
                .collect();
            for k in 0..K {
                let (h, b) = match k {
                    1 => (vec![0.0; m2], vec![0.0; qm2]),
                    _ => direction(SEED + k as u64, m, q),
                };
                got.hd.extend(h);
                got.bd.extend(b);
                match k {
                    0 => got.cd.extend(vec![0.0; ny]),
                    _ => got.cd.extend(&raw),
                }
            }
            upload(gpu, &got.hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(gpu, &got.bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(gpu, &got.cd, &mut bufs.c_dot, &mut bufs.host)?;
            let mut skewed = roots.clone();
            for e in 0..dim {
                skewed[dim + e] += SKEW * roots[e];
            }
            upload(gpu, &skewed, &mut bufs.skewed, &mut bufs.host)?;
            let integrals = (part(&*h_mo, 0, m2), part(&*b_mo, 0, qm2));
            let none = part(&bufs.h_dot, 0, 0);
            let len = K * product_len(&f, ny);

            // The weight slot and the skewed roots, refused.
            for (into, vectors, slot) in [
                (&mut got.slot, &bufs.vectors, Some(&[0.0; K * 2][..])),
                (&mut got.skewed, &bufs.skewed, None),
            ] {
                *into = qd_sc_hessian_product(
                    gpu,
                    &f,
                    integrals,
                    (&mut *p.spare, p.sets),
                    (&SA2, part(vectors, 0, ny)),
                    (&W, part(&bufs.z, 0, m2)),
                    BATCH,
                    (
                        part(&bufs.h_dot, 0, K * m2),
                        part(&bufs.b_dot, 0, K * qm2),
                        part(&bufs.c_dot, 0, K * ny),
                        slot,
                    ),
                    (none, none, none),
                    &mut part_mut(&mut bufs.product, 0, len),
                    (&mut bufs.host, &mut bufs.work),
                    &mut scratch,
                )
                .err()
                .map(|e| (e.kind, e.to_string()));
            }

            // The SA2 product.
            let result = qd_sc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                (&SA2, part(&bufs.vectors, 0, ny)),
                (&W, part(&bufs.z, 0, m2)),
                BATCH,
                (
                    part(&bufs.h_dot, 0, K * m2),
                    part(&bufs.b_dot, 0, K * qm2),
                    part(&bufs.c_dot, 0, K * ny),
                    None,
                ),
                (none, none, none),
                &mut part_mut(&mut bufs.product, 0, len),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            got.reports = result.reports;
            got.sa = fields(gpu, &bufs.product, (m2, qm2, ny), &mut bufs.host)?;

            // One root of weight 1 at W = [1], root 0, its ċ ⊥ both roots.
            let u0 = ci(0);
            let cd_one: Vec<f64> = (0..K)
                .flat_map(|k| match k {
                    0 => vec![0.0; dim],
                    _ => u0.clone(),
                })
                .collect();
            upload(gpu, &cd_one, &mut bufs.c_dot, &mut bufs.host)?;
            got.root = roots[..dim].to_vec();
            let len = K * product_len(&f, dim);
            let directions = (
                part(&bufs.h_dot, 0, K * m2),
                part(&bufs.b_dot, 0, K * qm2),
                part(&bufs.c_dot, 0, K * dim),
            );
            let result = qd_sc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                (&[1.0], part(&bufs.vectors, 0, dim)),
                (&[1.0], part(&bufs.z, 0, m2)),
                BATCH,
                (directions.0, directions.1, directions.2, None),
                (none, none, none),
                &mut part_mut(&mut bufs.product, 0, len),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            got.reports.extend(result.reports);
            got.qd_one = fields(gpu, &bufs.product, (m2, qm2, dim), &mut bufs.host)?;
            sc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                part(&bufs.vectors, 0, dim),
                part(&bufs.z, 0, m2),
                BATCH,
                directions,
                (none, none, none),
                (&mut part_mut(&mut bufs.product, 0, len), false),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            got.single = fields(gpu, &bufs.product, (m2, qm2, dim), &mut bufs.host)?;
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
fn the_qd_product_is_symmetric_and_one_root_is_the_single_states() {
    let plan = water::run(Probe, ());
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let f = s.functional();
    let (m2, qm2, dim) = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    let ny = SA2.len() * dim;

    let (kind, message) = got.slot.clone().expect("a weight slot is refused");
    println!("a weight slot: {message}");
    assert_eq!(kind, ErrorKind::Unsupported, "{message}");
    assert!(message.contains("#4088"), "{message}");
    let (kind, message) = got.skewed.clone().expect("skewed roots are refused");
    println!("roots {SKEW:e} off orthonormal: {message}");
    assert_eq!(kind, ErrorKind::InvalidConfig, "{message}");
    assert!(message.contains("orthonormal"), "{message}");

    for (k, report) in got.reports.iter().enumerate() {
        assert!(
            report
                .kets
                .iter()
                .all(|ket| ket.populated.iter().all(Vec::is_empty)),
            "report {k} populates an empty tuple: {report:?}"
        );
    }

    let (qd, one) = (&got.qd_one, &got.single);
    let (y_qd, y_one) = (
        perpendicular(&qd.y, &got.root),
        perpendicular(&one.y, &got.root),
    );
    for (name, x, y) in [
        ("ḣ̄", &qd.h, &one.h),
        ("Λ̇", &qd.lambda, &one.lambda),
        ("Ẋ", &qd.x, &one.x),
        ("Ȧ", &qd.a, &one.a),
        ("ẏ ⊥ c", &y_qd, &y_one),
    ] {
        let off = relative(x, y);
        println!("one root: {name} off sc_hessian_product's by {off:.1e} of its largest");
        assert!(off <= SAME, "{name} is {off:.1e} off the single state's");
    }

    for a in 0..K {
        for b in a + 1..K {
            let (ab, s_ab) = pairing(got, (a, b), (m2, qm2, ny));
            let (ba, s_ba) = pairing(got, (b, a), (m2, qm2, ny));
            let scale = s_ab.max(s_ba);
            let off = (ab - ba).abs();
            println!(
                "pair ({a}, {b}): ⟨d_a, P d_b⟩ {ab:.10e} against {ba:.10e}, off by {off:.1e} of \
                 {scale:.3e} ({:.1e})",
                off / scale
            );
            assert!(
                off <= SYMMETRIC * scale,
                "pair ({a}, {b}): asymmetric by {off:e}, past {:e}",
                SYMMETRIC * scale
            );
        }
    }
}
