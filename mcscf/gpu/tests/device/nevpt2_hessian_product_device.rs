//! `fb_mcscf::nevpt2::hessian_product`'s `adjoint_tangent`, `phi_tangent`
//! and `source_tangent` (tier 4, `docs/nevpt2_hessian.md`, "The
//! Hessian-vector product"), SC's walks passed in, the tangent of E_corr +
//! Φ's adjoint at fixed multipliers z (seeded on the host, symmetric over
//! the core–core and virtual–virtual pairs, as z^c is laid out), on `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT,
//! CAS(4,4), all-electron, at `nevpt2_adjoint_device.rs`'s mixed point
//! (`common::water::Water`: the converged orbitals with the correlated
//! core and the virtuals each mixed by `MIXED_SEEDS`' rotations, on the
//! host), where no perturber's norm is rounding (#3430). h and B over
//! every orbital are carried to the mixed C on the host from the committed
//! h and the manager's B (`EriManager::b_whole`); the root is `fb_ci`'s
//! solver's at the CASCI's own active space, which the mixing leaves
//! alone, its sign fixed on the host (its largest element positive). So
//! nothing the checks read rests on a card's eigensolver or random stream:
//! the directions are seeded on the host, and the root differs between
//! cards by its solver's 1e-12 residual alone.
//!
//! - **Each of E_corr + Φ's ḣ̄, Λ̇, ẏ, Ẋ and Ȧ against the five-point
//!   difference of `sc_adjoint` plus `zc::adjoint`**, X = 2 h h̄ + 2 B Λ
//!   and A = X − Xᵀ formed on the host at each shifted point, along four random directions: two (ḣ, Ḃ, 0)
//!   (`TAKEN`'s seeds; ḣ symmetric, each Ḃ_L symmetric in its orbital
//!   pair, both of unit norm), one (0, 0, u) and one (ḣ, Ḃ, u), u a
//!   singlet orthogonal to the root and of unit norm, the raw functional
//!   (c + s u unnormalized: the CI slot, #3992), the committed difference
//!   (`tests/data/nevpt2_hessian_product_device_fd.json`, the generator
//!   below): ḣ̄, ẏ, Ẋ and Ȧ whole, Λ̇ at `SAMPLES` elements seeded on the host and
//!   in one contraction with a fixed random weight over all of it. Each
//!   element within `DIFFERENCE` = 1e-7 of its output's largest element,
//!   the contraction within 1e-7 of its term scale, Σ |w Λ̇|. The guard is
//!   the eight class energies and the base adjoint's contractions with
//!   fixed weights, within 1e-9: the root is its solver's at a 1e-12
//!   residual, which moves y and Λ by about that, the energies by its
//!   square. The step and the bar: the bar is the difference's truncation
//!   `h⁴ A⁽⁵⁾ / 30` and its rounding `~ ε |A| / h`; the generator prints
//!   its half-step ladder, whose change at `TAKEN.h` against `h / 2` is
//!   the truncation's measure. At h = 2⁻⁸ the second direction's ladder
//!   moved by 1.6e-4 of h̄'s largest element (the adjoint's radius of
//!   convergence along it is small, as `nevpt2_sc_hvp_device.rs` finds
//!   for Sr's slab rows of small norm), and at 2⁻¹² the (0, 0, u)
//!   direction's still by 2.8e-7 of h̄'s, the truncation, which the
//!   analytic tangent missed by the same 3.0e-7. At h = 2⁻¹⁴ the ladder
//!   moves by at most 4.9e-8 of an output's largest (y along the second
//!   direction, Φ's y^c in it), where the rounding of y's sums over h has
//!   overtaken the truncation; the ladder's change is the half step's
//!   rounding, about twice the step's, so the difference at h is within
//!   about 2.5e-8 and the bar holds it with a margin of four.
//! - **`sc_hessian_product` on the sphere** (#3994,
//!   `the_product_on_the_sphere_is_the_rayleigh_functionals_hessian`):
//!   three directions (ḣ, Ḃ, 0), (0, 0, ċ) and (ḣ, Ḃ, ċ), each ċ a unit
//!   singlet orthogonal to the root plus 0.3 c, so the projection takes a
//!   share along c off, at the same z. Its ẏ against the committed
//!   five-point difference of F's c-gradient P(ĉ) y(ĉ) / |c| along the
//!   straight line (`sphere`'s case, h = `TAKEN.h`, y that of
//!   `sc_adjoint` plus `zc::adjoint` at ĉ = c / |c|), within 1e-7 of ẏ's
//!   largest element; ½ ⟨t, product(t)⟩ against half the committed
//!   seven-point second difference of F = E_corr + Φ at ĉ along t, within
//!   1e-7 of |E_corr|, at h = `ENERGY_H` = 2⁻¹⁰ (the five-point stencil's
//!   h⁴ truncation there was 2.6e-7 along the CI direction; the seven-point
//!   ladder moves by at most 3.3e-9, its rounding about 1e-9); and
//!   ⟨t_a, product(t_b)⟩ against ⟨t_b, product(t_a)⟩ over every pair,
//!   within 1e-9 of the pairings' term scale. The guard is the class
//!   energies and Φ, within 1e-9. In the same run (#4013), with no
//!   committed reference: the product again in chunks of one direction (a
//!   scratch of `sc_hessian_product_scratch`'s at one, and one double under
//!   that refused, so the chunks were of one) within 1e-13 of each field's
//!   largest element of the whole run's; with each direction's partner the
//!   next direction, no perturber empty, the whole run's bit for bit and
//!   every partner's defect 0; and one partner for three directions
//!   refused, naming the partners.
//! - **The walk populates no empty perturber** along either direction:
//!   every per-direction report's `populated` is empty, so the product is
//!   the derivative the difference takes.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::sc_adjoint;
use fb_mcscf::nevpt2::hessian::{
    Coordinates, MIX_STEP, accumulate, mixing_step, rotation_scratch, rotation_terms,
    sc_product_terms, sc_product_terms_scratch,
};
use fb_mcscf::nevpt2::hessian_product::{
    adjoint_tangent, phi_tangent, phi_tangent_scratch, product_len, sc_hessian_product,
    sc_hessian_product_scratch, source_tangent,
};
use fb_mcscf::nevpt2::sc_adjoint::{class_energies_adjoint, class_energies_adjoint_scratch};
use fb_mcscf::nevpt2::sc_hvp::{
    EmptyReport, class_energies_hvp_partnered, class_energies_hvp_scratch,
};
use fb_mcscf::nevpt2::zc;

use crate::common;

use common::fd;
use common::water::{self, BATCH, Cas, EriS, Run, Shared};

const TEST: &str = "nevpt2_hessian_product_device";
/// The step, the samples' seed and the directions' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_061_035_156_25,
    seed: 35_500,
    directions: [35_501, 35_502],
};
/// The directions of the run: two (ḣ, Ḃ, 0), one (0, 0, u) and one
/// (ḣ, Ḃ, u).
const K: usize = 4;
/// Λ̇'s elements the reference holds, of each direction.
const SAMPLES: usize = 256;
/// Each tangent against the difference, of its output's largest element.
const DIFFERENCE: f64 = 1e-7;
/// The guard, absolute.
const GUARD: f64 = 1e-9;

/// One evaluation of the adjoint or its tangent, as the reference holds
/// it: h̄ whole, y whole, Λ at the samples, Λ against the weight, and X
/// and A whole.
#[derive(Clone, Default)]
struct Held3 {
    h: Vec<f64>,
    y: Vec<f64>,
    lambda: Vec<f64>,
    x: Vec<f64>,
    a: Vec<f64>,
    contraction: f64,
    /// Σ |w Λ|, the contraction's term scale.
    scale: f64,
    /// Λ's largest element.
    largest: f64,
}

impl Held3 {
    fn of(h: &[f64], y: &[f64], lambda: &[f64], (x, a): (&[f64], &[f64])) -> Held3 {
        let (at, w) = (samples(lambda.len()), weight(lambda.len()));
        Held3 {
            h: h.to_vec(),
            y: y.to_vec(),
            lambda: at.iter().map(|&i| lambda[i]).collect(),
            x: x.to_vec(),
            a: a.to_vec(),
            contraction: lambda.iter().zip(&w).map(|(a, b)| a * b).sum(),
            scale: lambda.iter().zip(&w).map(|(a, b)| (a * b).abs()).sum(),
            largest: largest(lambda),
        }
    }

    fn flat(&self) -> Vec<f64> {
        let mut v = self.h.clone();
        v.extend(&self.y);
        v.extend(&self.lambda);
        v.push(self.contraction);
        v.extend(&self.x);
        v.extend(&self.a);
        v
    }
}

/// X = 2 h h̄ + 2 Σ_L B^L Λ_L on the host, column-major `m²` (X_xy at
/// `x + m y`), h and h̄ `[p][q]`, B and Λ `[p][q][Q]`; and A = X − Xᵀ.
fn host_source(
    (h, h_bar): (&[f64], &[f64]),
    (b, lambda): (&[f64], &[f64]),
    (m, q): (usize, usize),
) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; m * m];
    for xx in 0..m {
        for y in 0..m {
            let mut v = 0.0;
            for r in 0..m {
                v += h[xx * m + r] * h_bar[r * m + y];
                let (br, lr) = (q * (r + m * xx), q * (y + m * r));
                v += (0..q).map(|l| b[br + l] * lambda[lr + l]).sum::<f64>();
            }
            x[xx + m * y] = 2.0 * v;
        }
    }
    let a = (0..m * m).map(|k| x[k] - x[(k % m) * m + k / m]).collect();
    (x, a)
}

/// The fixed multipliers z on the host: symmetric, over the core–core and
/// the virtual–virtual pairs off the diagonal, 0.05 in scale.
fn multipliers(m: usize, nc: usize, v0: usize) -> Vec<f64> {
    let r = fd::direction(TAKEN.seed + 30, m * m);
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

/// What the probe saw: the class energies, the base adjoint, each
/// direction's tangent and report, and under the generator the
/// difference at `TAKEN.h` and at half of it.
#[derive(Default)]
struct Got {
    energies: Vec<f64>,
    base: Held3,
    tangents: Vec<Held3>,
    reports: Vec<EmptyReport>,
    difference: Vec<Vec<f64>>,
    half: Vec<Vec<f64>>,
}

struct Bufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    /// A displaced CI vector, the generator's.
    c_s: DeviceBuf<f64>,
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
    z: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    x_t: DeviceBuf<f64>,
    a_t: DeviceBuf<f64>,
    /// `zc::adjoint`'s host work.
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    cas: Cas,
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// The bus's extra: whether to take the difference.
type Write = bool;

/// splitmix64's stream from `seed`.
fn stream(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Λ's sampled elements, seeded on the host.
fn samples(len: usize) -> Vec<usize> {
    let mut next = stream(TAKEN.seed);
    (0..SAMPLES)
        .map(|_| (next() % len as u64) as usize)
        .collect()
}

/// Λ's fixed weight.
fn weight(len: usize) -> Vec<f64> {
    fd::direction(TAKEN.seed + 1, len)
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
    let unit = |v: Vec<f64>| {
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.into_iter().map(|x| x / n).collect::<Vec<f64>>()
    };
    (unit(h), unit(b))
}

/// A CI direction from `seed`: a singlet, orthogonal to the root `c`,
/// of unit norm, built on the host.
fn ci_direction(s: &Shared<Write>, c: &[f64], seed: u64) -> Vec<f64> {
    let mut u = common::singlet(&s.alpha, &s.beta, &fd::direction(seed, s.dim()));
    let along: f64 = u.iter().zip(c).map(|(u, c)| u * c).sum();
    u.iter_mut().zip(c).for_each(|(u, c)| *u -= along * c);
    let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    u.into_iter().map(|x| x / norm).collect()
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    at: usize,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let e = held
        .gpu(0)
        .stream()
        .download(e, &part(device, at, len))?
        .sync()?;
    let got = e[..len].to_vec();
    *end = Some(e);
    Ok(got)
}

fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let mut e = end.take().expect("the host end is home");
    e[..host.len()].copy_from_slice(host);
    let e = held
        .gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), e)?
        .sync()?;
    *end = Some(e);
    Ok(())
}

/// The root down, its sign fixed on the host: its largest element
/// positive.
fn root(
    held: &mut Held<'_>,
    vector: &impl DeviceSlice<f64>,
    dim: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let mut c = download(held, vector, 0, dim, end)?;
    let top = (0..dim)
        .max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs()))
        .unwrap_or(0);
    if c[top] < 0.0 {
        c.iter_mut().for_each(|x| *x = -*x);
    }
    Ok(c)
}

/// The more of SC's walk backwards' and its second order's scratch.
fn walks(s: &Shared<Write>) -> Result<(usize, usize)> {
    let c = s.functional().counts;
    let a = class_energies_adjoint_scratch(&c, BATCH)?;
    let h = class_energies_hvp_scratch(&c, BATCH)?;
    Ok((a.0.max(h.0), a.1.max(h.1)))
}

impl Step<Run<ProbeOutput, Write>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Write>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Write>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Write>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Write>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Write>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (core, core_host) = f.adjoint_tangent_scratch(dim, walks(s)?)?;
        let (phi, phi_host, work) = phi_tangent_scratch(&f, &spans);
        let (need, host) = (core.max(phi), core_host.max(phi_host));
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let (arrays, outputs) = (f.arrays_len(), f.outputs_len());
        Ok(ProbeOutput {
            cas,
            scratch: Some(scratch),
            bufs: Bufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * dim),
                c_s: dev(dim),
                value: dev(outputs),
                tangents: dev(K * outputs),
                bars: dev(arrays),
                bar_dot: dev(arrays),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(dim),
                h_t: dev(K * m2),
                lambda_t: dev(K * qm2),
                y_t: dev(K * dim),
                z: dev(m2),
                w_act: dev(f.counts.act.pow(2)),
                x_t: dev(K * m2),
                a_t: dev(K * m2),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(K * qm2))),
            },
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Write>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let w = &s.water;
        // h and B at the mixed C, on the host.
        let (b_rows, _) = manager.b_whole()?;
        let host_b = water::host_b_mo(&s.dims, &s.basis, &b_rows, &w.c, m);
        let host_h = water::host_h_mo(n, &w.h, &w.c, m);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let c = root(held, &p.vector, dim, &mut bufs.host)?;
            upload(held, &c, &mut bufs.vector, &mut bufs.host)?;
            upload(held, &host_h, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, &host_b, &mut bufs.b_mo, &mut bufs.host)?;
            let (mut hd, mut bd, mut cd) = (Vec::new(), Vec::new(), Vec::new());
            for &seed in &TAKEN.directions {
                let (h, b) = direction(seed, m, q);
                hd.extend(h);
                bd.extend(b);
                cd.extend(vec![0.0; dim]);
            }
            hd.extend(vec![0.0; m2]);
            bd.extend(vec![0.0; qm2]);
            cd.extend(ci_direction(s, &c, TAKEN.seed + 10));
            let (h, b) = direction(TAKEN.seed + 20, m, q);
            hd.extend(h);
            bd.extend(b);
            cd.extend(ci_direction(s, &c, TAKEN.seed + 21));
            upload(held, &hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(held, &bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(held, &cd, &mut bufs.c_dot, &mut bufs.host)?;

            let gpu = held.gpu(0);
            let counts = f.counts;
            let (energies, reports) = adjoint_tangent(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                p.sets,
                &part(&bufs.vector, 0, dim),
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
            got.energies = energies.classes.iter().map(|c| c.energy).collect();
            got.reports = reports;

            // Φ's adjoint at the point onto E_corr's, and its tangent onto
            // the product's; then X's and A's tangents at the sums.
            let nc = f.counts.core;
            let zs = multipliers(m, nc, nc + f.counts.act);
            upload(held, &zs, &mut bufs.z, &mut bufs.host)?;
            let gpu = held.gpu(0);
            zc::adjoint(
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
            phi_tangent(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                (&mut *p.spare, p.sets),
                part(&bufs.vector, 0, dim),
                part(&bufs.z, 0, m2),
                (part(&bufs.b_dot, 0, K * qm2), part(&bufs.c_dot, 0, K * dim)),
                (
                    &mut part_mut(&mut bufs.lambda_t, 0, K * qm2),
                    &mut part_mut(&mut bufs.y_t, 0, K * dim),
                ),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            source_tangent(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                (part(&bufs.h_bar, 0, m2), part(&bufs.lambda, 0, qm2)),
                (part(&bufs.h_dot, 0, K * m2), part(&bufs.b_dot, 0, K * qm2)),
                (part(&bufs.h_t, 0, K * m2), part(&bufs.lambda_t, 0, K * qm2)),
                (
                    &mut part_mut(&mut bufs.x_t, 0, K * m2),
                    &mut part_mut(&mut bufs.a_t, 0, K * m2),
                ),
            )?;
            let h = download(held, &bufs.h_bar, 0, m2, &mut bufs.host)?;
            let y = download(held, &bufs.y, 0, dim, &mut bufs.host)?;
            let l = download(held, &bufs.lambda, 0, qm2, &mut bufs.host)?;
            let (x, a) = host_source((&host_h, &h), (&host_b, &l), (m, q));
            got.base = Held3::of(&h, &y, &l, (&x, &a));
            for k in 0..K {
                let h = download(held, &bufs.h_t, k * m2, m2, &mut bufs.host)?;
                let y = download(held, &bufs.y_t, k * dim, dim, &mut bufs.host)?;
                let l = download(held, &bufs.lambda_t, k * qm2, qm2, &mut bufs.host)?;
                let x = download(held, &bufs.x_t, k * m2, m2, &mut bufs.host)?;
                let a = download(held, &bufs.a_t, k * m2, m2, &mut bufs.host)?;
                got.tangents.push(Held3::of(&h, &y, &l, (&x, &a)));
            }
            if !s.extra {
                return Ok(());
            }

            // The generator: sc_adjoint plus zc::adjoint at (h + o ḣ,
            // B + o Ḃ, c + o u), c unnormalized: the raw functional; X and
            // A on the host there.
            let mut at = |held: &mut Held<'_>, k: usize, o: f64| -> Result<Vec<f64>> {
                let hs: Vec<f64> = (0..m2).map(|i| host_h[i] + o * hd[k * m2 + i]).collect();
                let bs: Vec<f64> = (0..qm2).map(|i| host_b[i] + o * bd[k * qm2 + i]).collect();
                let cs: Vec<f64> = (0..dim).map(|i| c[i] + o * cd[k * dim + i]).collect();
                upload(held, &hs, &mut bufs.h_mo, &mut bufs.host)?;
                upload(held, &bs, &mut bufs.b_mo, &mut bufs.host)?;
                upload(held, &cs, &mut bufs.c_s, &mut bufs.host)?;
                let gpu = held.gpu(0);
                sc_adjoint(
                    gpu,
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    p.sets,
                    (&part(&bufs.c_s, 0, dim), Parity::None),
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
                    (&mut bufs.value, &mut bufs.bars),
                    (
                        &mut part_mut(&mut bufs.h_bar, 0, m2),
                        &mut part_mut(&mut bufs.lambda, 0, qm2),
                        &mut part_mut(&mut bufs.y, 0, dim),
                    ),
                    &mut bufs.host,
                    &mut scratch,
                )?;
                zc::adjoint(
                    gpu,
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    (&mut *p.spare, p.sets),
                    (&[1.0], part(&bufs.c_s, 0, dim)),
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
                let h = download(held, &bufs.h_bar, 0, m2, &mut bufs.host)?;
                let y = download(held, &bufs.y, 0, dim, &mut bufs.host)?;
                let l = download(held, &bufs.lambda, 0, qm2, &mut bufs.host)?;
                let (x, a) = host_source((&hs, &h), (&bs, &l), (m, q));
                Ok(Held3::of(&h, &y, &l, (&x, &a)).flat())
            };
            for (step, into) in [(TAKEN.h, 0), (TAKEN.h / 2.0, 1)] {
                for k in 0..K {
                    let mut d = vec![0.0; got.base.flat().len()];
                    for (o, wt) in [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)] {
                        for (d, x) in d.iter_mut().zip(at(held, k, o * step)?) {
                            *d += wt * x / (12.0 * step);
                        }
                    }
                    match into {
                        0 => got.difference.push(d),
                        _ => got.half.push(d),
                    }
                }
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The guard's quantity: the class energies, then the base adjoint's h̄
/// and y against fixed weights and Λ's contraction.
fn guard_value(got: &Got) -> Vec<f64> {
    let b = &got.base;
    let mut v = got.energies.clone();
    for (seed, of) in [(TAKEN.seed + 2, &b.h), (TAKEN.seed + 3, &b.y)] {
        let w = fd::direction(seed, of.len());
        v.push(of.iter().zip(&w).map(|(a, b)| a * b).sum());
    }
    v.push(b.contraction);
    v
}

/// Every check, over one run (the module's doc).
///
/// Slow (#4148): `the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_adjoints_tangent_is_the_difference_of_the_adjoint() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(Probe, false);
    let got = &plan.output(Probe).got;
    let reference = fd::read(TEST, &TAKEN, "sc");
    let moved = fd::guard(TEST, &reference, &guard_value(got), GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    assert_eq!(reference.difference.len(), K, "a difference a direction");
    for (k, report) in got.reports.iter().enumerate() {
        assert!(
            report.populated.iter().all(Vec::is_empty),
            "direction {k} populates an empty perturber: {report:?}"
        );
    }
    for k in 0..K {
        let t = &got.tangents[k];
        let d = &reference.difference[k];
        let (nh, ny, nl, nx) = (t.h.len(), t.y.len(), t.lambda.len(), t.x.len());
        let x0 = nh + ny + nl + 1;
        let parts = [
            ("h̄", &t.h[..], &d[..nh], largest(&t.h)),
            ("y", &t.y[..], &d[nh..nh + ny], largest(&t.y)),
            ("Λ", &t.lambda[..], &d[nh + ny..nh + ny + nl], t.largest),
            ("X", &t.x[..], &d[x0..x0 + nx], largest(&t.x)),
            ("A", &t.a[..], &d[x0 + nx..x0 + 2 * nx], largest(&t.a)),
        ];
        for (what, analytic, difference, scale) in parts {
            let off = worst(analytic, difference);
            println!(
                "direction {k}: {what}'s tangent off the difference by {off:.2e} of its largest \
                 {scale:.3e} ({:.1e})",
                off / scale
            );
            assert!(
                off <= DIFFERENCE * scale,
                "direction {k}: {what}'s tangent is {off:e} off the difference, past {:e}",
                DIFFERENCE * scale
            );
        }
        let off = (t.contraction - d[nh + ny + nl]).abs();
        println!(
            "direction {k}: Λ's contraction {:.6e} off by {off:.2e} of its scale {:.3e}",
            t.contraction, t.scale
        );
        assert!(
            off <= DIFFERENCE * t.scale,
            "direction {k}: Λ's contraction is {off:e} off, past {:e}",
            DIFFERENCE * t.scale
        );
    }
}

/// The generator: the five-point difference of `sc_adjoint` plus
/// `zc::adjoint`, and of X and A, along each
/// direction at `TAKEN.h`, its ladder against `h / 2` printed, and the
/// guard's quantity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let plan = water::run(Probe, true);
    let got = &plan.output(Probe).got;
    for k in 0..K {
        let (d, half) = (&got.difference[k], &got.half[k]);
        let t = &got.tangents[k];
        let (nh, ny, nl, nx) = (t.h.len(), t.y.len(), t.lambda.len(), t.x.len());
        let x0 = nh + ny + nl + 1;
        for (what, range, scale) in [
            ("h̄", 0..nh, largest(&t.h)),
            ("y", nh..nh + ny, largest(&t.y)),
            ("Λ", nh + ny..nh + ny + nl, t.largest),
            ("X", x0..x0 + nx, largest(&t.x)),
            ("A", x0 + nx..x0 + 2 * nx, largest(&t.a)),
        ] {
            println!(
                "direction {k}: {what}'s ladder moves by {:.2e} of {scale:.3e} from h to h / 2",
                worst(&d[range.clone()], &half[range])
            );
        }
    }
    let mut cases = BTreeMap::new();
    cases.insert(
        "sc".to_owned(),
        fd::Case {
            value: guard_value(got),
            difference: got.difference.clone(),
        },
    );
    let sphere = water::run(Sphere, true);
    let sg = &sphere.output(Sphere).got;
    for k in 0..SPHERE_K {
        let (d, half) = (&sg.difference[k], &sg.half[k]);
        let n = d.len() - 1;
        println!(
            "sphere direction {k}: y's ladder moves by {:.2e} of {:.3e}; F's second difference \
             {:.10e}, its ladder by {:.2e}",
            worst(&d[..n], &half[..n]),
            largest(&sg.y[k * n..(k + 1) * n]),
            d[n],
            (d[n] - half[n]).abs()
        );
    }
    cases.insert(
        "sphere".to_owned(),
        fd::Case {
            value: sphere_guard(sg),
            difference: sg.difference.clone(),
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}

/// The step of the energies' seven-point second difference (`sphere`'s
/// case), `(2 E(±3h) − 27 E(±2h) + 270 E(±h) − 490 E(0)) / 180 h²`, its
/// truncation `h⁶ E⁽⁸⁾ / 560`: the generator's ladder against
/// `ENERGY_H / 2` measures its error.
const ENERGY_H: f64 = 0.000_976_562_5;
/// The product in chunks of one direction, and with partners and no empty
/// perturber, against the whole run, of each field's largest element: the
/// same operations in the same order but for the base point's adjoint and
/// Φ, rebuilt each chunk by the same calls, and the RDM adjoints' atomic
/// sums, so equal to rounding of a regrouped sum at worst.
const CHUNKED: f64 = 1e-13;
/// The product's symmetry, relative to the pairings' term scale.
const SYMMETRIC: f64 = 1e-9;

/// What the sphere's probe saw: the class energies' total and Φ, the
/// directions on the host, the product's fields per direction, and under
/// the generator each direction's difference of F's c-gradient with the
/// energies' second difference last, at its step and at half of it.
#[derive(Default)]
struct SphereGot {
    energies: Vec<f64>,
    e_corr: f64,
    phi: f64,
    hd: Vec<f64>,
    bd: Vec<f64>,
    cd: Vec<f64>,
    h: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
    reports: Vec<EmptyReport>,
    difference: Vec<Vec<f64>>,
    half: Vec<Vec<f64>>,
    /// The whole product, and again in chunks of one direction, and with
    /// each direction's partner the next direction (#4013).
    whole: Vec<f64>,
    chunked: Vec<f64>,
    partnered: Vec<f64>,
    partner_reports: Vec<EmptyReport>,
    /// The error of a call with one partner for three directions, and of
    /// one with a double under one direction's scratch.
    refused: Option<String>,
    too_small: Option<String>,
}

struct SphereBufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    /// The partners: each direction's the next one's.
    p_h: DeviceBuf<f64>,
    p_b: DeviceBuf<f64>,
    p_c: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    /// The generator's: a shifted c, sc_adjoint's arrays and bars, its
    /// adjoint and 𝒲.
    c_s: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct SphereOutput {
    cas: Cas,
    scratch: Option<Span<f64>>,
    /// The scratch's doubles at one direction, and at every direction with
    /// its partner.
    one: usize,
    all: usize,
    bufs: SphereBufs,
    got: SphereGot,
}

/// The public product's probe: three directions with ċ any vector (a
/// share along c included), through `sc_hessian_product`.
#[derive(Clone, Copy)]
struct Sphere;

/// The sphere's directions: (ḣ, Ḃ, 0), (0, 0, ċ) and (ḣ, Ḃ, ċ), each ċ a
/// unit singlet orthogonal to c plus 0.3 c, so the projection has
/// something to take off.
const SPHERE_K: usize = 3;

impl Step<Run<SphereOutput, Write>> for Sphere {
    const NAME: &'static str = "sphere";
    type Output = SphereOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<SphereOutput, Write>) -> &Slot<SphereOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Write>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Write>, _: usize, on: &mut Demands<'_, Run<SphereOutput, Write>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Write>, budget: &Budget<'_>) -> Result<SphereOutput> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (need, host, work) = sc_hessian_product_scratch(&f, &spans, 2 * SPHERE_K, BATCH)?;
        let one = sc_hessian_product_scratch(&f, &spans, 1, BATCH)?.0;
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let k = SPHERE_K;
        Ok(SphereOutput {
            cas,
            scratch: Some(scratch),
            one,
            all: need,
            bufs: SphereBufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                h_dot: dev(k * m2),
                b_dot: dev(k * qm2),
                c_dot: dev(k * dim),
                p_h: dev(k * m2),
                p_b: dev(k * qm2),
                p_c: dev(k * dim),
                z: dev(m2),
                product: dev(k * product_len(&f, dim)),
                c_s: dev(dim),
                arrays: dev(f.arrays_len()),
                bars: dev(f.arrays_len()),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(dim),
                w_act: dev(f.counts.act.pow(2)),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(k * product_len(&f, dim)))),
            },
            got: SphereGot::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut SphereOutput,
        view: &View<'_, Run<SphereOutput, Write>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2, k_n) = (m * m, q * m * m, SPHERE_K);
        let w = &s.water;
        let (b_rows, _) = manager.b_whole()?;
        let host_b = water::host_b_mo(&s.dims, &s.basis, &b_rows, &w.c, m);
        let host_h = water::host_h_mo(n, &w.h, &w.c, m);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (out_one, out_all) = (out.one, out.all);
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let c = root(held, &p.vector, dim, &mut bufs.host)?;
            upload(held, &c, &mut bufs.vector, &mut bufs.host)?;
            upload(held, &host_h, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, &host_b, &mut bufs.b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let zs = multipliers(m, nc, nc + f.counts.act);
            upload(held, &zs, &mut bufs.z, &mut bufs.host)?;
            let with_c = |seed: u64| -> Vec<f64> {
                ci_direction(s, &c, seed)
                    .iter()
                    .zip(&c)
                    .map(|(u, c)| u + 0.3 * c)
                    .collect()
            };
            let (h0, b0) = direction(TAKEN.seed + 40, m, q);
            let (h2, b2) = direction(TAKEN.seed + 42, m, q);
            got.hd = [h0, vec![0.0; m2], h2].concat();
            got.bd = [b0, vec![0.0; qm2], b2].concat();
            got.cd = [
                vec![0.0; dim],
                with_c(TAKEN.seed + 41),
                with_c(TAKEN.seed + 43),
            ]
            .concat();
            upload(held, &got.hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(held, &got.bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(held, &got.cd, &mut bufs.c_dot, &mut bufs.host)?;

            let gpu = held.gpu(0);
            let len = product_len(&f, dim);
            let none = part(&bufs.h_dot, 0, 0);
            let result = sc_hessian_product(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                (&mut *p.spare, p.sets),
                part(&bufs.vector, 0, dim),
                part(&bufs.z, 0, m2),
                BATCH,
                (
                    part(&bufs.h_dot, 0, k_n * m2),
                    part(&bufs.b_dot, 0, k_n * qm2),
                    part(&bufs.c_dot, 0, k_n * dim),
                ),
                (none, none, none),
                (&mut part_mut(&mut bufs.product, 0, k_n * len), false),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            got.energies = result.energies.classes.iter().map(|c| c.energy).collect();
            got.e_corr = result.energies.total;
            got.phi = result.phi;
            got.reports = result.reports;
            got.h = download(held, &bufs.product, 0, k_n * m2, &mut bufs.host)?;
            got.lambda = download(held, &bufs.product, k_n * m2, k_n * qm2, &mut bufs.host)?;
            let at_y = k_n * (m2 + qm2);
            got.y = download(held, &bufs.product, at_y, k_n * dim, &mut bufs.host)?;
            if !s.extra {
                // Again in chunks of one, and with partners: each
                // direction's the next one's.
                got.whole = download(held, &bufs.product, 0, k_n * len, &mut bufs.host)?;
                let next = |v: &[f64], l: usize| -> Vec<f64> {
                    (0..k_n)
                        .flat_map(|k| v[((k + 1) % k_n) * l..][..l].to_vec())
                        .collect()
                };
                upload(held, &next(&got.hd, m2), &mut bufs.p_h, &mut bufs.host)?;
                upload(held, &next(&got.bd, qm2), &mut bufs.p_b, &mut bufs.host)?;
                upload(held, &next(&got.cd, dim), &mut bufs.p_c, &mut bufs.host)?;
                let (one, all) = (out_one, out_all);
                let mut again = |held: &mut Held<'_>,
                                 partners: usize,
                                 room: usize|
                 -> Result<(Vec<f64>, Vec<EmptyReport>)> {
                    let gpu = held.gpu(0);
                    let result = sc_hessian_product(
                        gpu,
                        &f,
                        (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                        (&mut *p.spare, p.sets),
                        part(&bufs.vector, 0, dim),
                        part(&bufs.z, 0, m2),
                        BATCH,
                        (
                            part(&bufs.h_dot, 0, k_n * m2),
                            part(&bufs.b_dot, 0, k_n * qm2),
                            part(&bufs.c_dot, 0, k_n * dim),
                        ),
                        (
                            part(&bufs.p_h, 0, partners * m2),
                            part(&bufs.p_b, 0, partners * qm2),
                            part(&bufs.p_c, 0, partners * dim),
                        ),
                        (&mut part_mut(&mut bufs.product, 0, k_n * len), false),
                        (&mut bufs.host, &mut bufs.work),
                        &mut part_mut(&mut scratch, 0, room),
                    )?;
                    let product = download(held, &bufs.product, 0, k_n * len, &mut bufs.host)?;
                    Ok((product, result.reports))
                };
                got.chunked = again(held, 0, one)?.0;
                (got.partnered, got.partner_reports) = again(held, k_n, all)?;
                got.refused = again(held, 1, all).err().map(|e| e.to_string());
                got.too_small = again(held, 0, one - 1).err().map(|e| e.to_string());
                return Ok(());
            }

            // The generator: F = (E_corr + Φ)(h, B, c / |c|) and its
            // c-gradient P(ĉ) y(ĉ) / |c| at (h + o ḣ, B + o Ḃ, c + o ċ).
            let (hd, bd, cd) = (&got.hd, &got.bd, &got.cd);
            let mut at = |held: &mut Held<'_>, k: usize, o: f64| -> Result<(f64, Vec<f64>)> {
                let hs: Vec<f64> = (0..m2).map(|i| host_h[i] + o * hd[k * m2 + i]).collect();
                let bs: Vec<f64> = (0..qm2).map(|i| host_b[i] + o * bd[k * qm2 + i]).collect();
                let cs: Vec<f64> = (0..dim).map(|i| c[i] + o * cd[k * dim + i]).collect();
                let norm = cs.iter().map(|x| x * x).sum::<f64>().sqrt();
                let unit: Vec<f64> = cs.iter().map(|x| x / norm).collect();
                upload(held, &hs, &mut bufs.h_mo, &mut bufs.host)?;
                upload(held, &bs, &mut bufs.b_mo, &mut bufs.host)?;
                upload(held, &unit, &mut bufs.c_s, &mut bufs.host)?;
                let gpu = held.gpu(0);
                let counts = f.counts;
                let (energies, _) = sc_adjoint(
                    gpu,
                    &f,
                    (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                    p.sets,
                    (&part(&bufs.c_s, 0, dim), Parity::None),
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
                    (&[1.0], part(&bufs.c_s, 0, dim)),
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
                let y = download(held, &bufs.y, 0, dim, &mut bufs.host)?;
                let cy: f64 = unit.iter().zip(&y).map(|(a, b)| a * b).sum();
                let g = y
                    .iter()
                    .zip(&unit)
                    .map(|(y, u)| (y - cy * u) / norm)
                    .collect();
                Ok((energies.total + phi, g))
            };
            let (e0, _) = at(held, 0, 0.0)?;
            for (step, e_step, into) in [(TAKEN.h, ENERGY_H, 0), (TAKEN.h / 2.0, ENERGY_H / 2.0, 1)]
            {
                for k in 0..k_n {
                    let mut d = vec![0.0; dim];
                    for (o, wt) in [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)] {
                        let (_, g) = at(held, k, o * step)?;
                        for (d, x) in d.iter_mut().zip(g) {
                            *d += wt * x / (12.0 * step);
                        }
                    }
                    let mut second = -490.0 * e0;
                    for (o, wt) in [
                        (-3.0, 2.0),
                        (-2.0, -27.0),
                        (-1.0, 270.0),
                        (1.0, 270.0),
                        (2.0, -27.0),
                        (3.0, 2.0),
                    ] {
                        second += wt * at(held, k, o * e_step)?.0;
                    }
                    d.push(second / (180.0 * e_step * e_step));
                    match into {
                        0 => got.difference.push(d),
                        _ => got.half.push(d),
                    }
                }
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<SphereOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<SphereOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The sphere's guard: the class energies and Φ.
fn sphere_guard(got: &SphereGot) -> Vec<f64> {
    let mut v = got.energies.clone();
    v.push(got.phi);
    v
}

/// ⟨t_a, product(t_b)⟩ over (h, B, c), and its term scale: Σ of each
/// pairing's |terms|.
fn pairing(
    got: &SphereGot,
    (a, b): (usize, usize),
    (m2, qm2, dim): (usize, usize, usize),
) -> (f64, f64) {
    let mut value = 0.0;
    let mut scale = 0.0;
    for (t, p, n) in [
        (&got.hd, &got.h, m2),
        (&got.bd, &got.lambda, qm2),
        (&got.cd, &got.y, dim),
    ] {
        for (x, y) in t[a * n..(a + 1) * n].iter().zip(&p[b * n..(b + 1) * n]) {
            value += x * y;
            scale += (x * y).abs();
        }
    }
    (value, scale)
}

/// `sc_hessian_product` on the sphere (#3994): acceptance lines 1's y, 2
/// and 3 of `docs/nevpt2_hessian.md`'s product, over one run.
///
/// Slow (#4148): `the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_product_on_the_sphere_is_the_rayleigh_functionals_hessian() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(Sphere, false);
    let s = &plan.bus().shared;
    let got = &plan.output(Sphere).got;
    let f = s.functional();
    let (m2, qm2, dim) = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    let reference = fd::read(TEST, &TAKEN, "sphere");
    let moved = fd::guard(TEST, &reference, &sphere_guard(got), GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    assert_eq!(
        reference.difference.len(),
        SPHERE_K,
        "a difference a direction"
    );
    for (k, report) in got.reports.iter().enumerate() {
        assert!(
            report.populated.iter().all(Vec::is_empty),
            "direction {k} populates an empty perturber: {report:?}"
        );
    }
    for k in 0..SPHERE_K {
        let d = &reference.difference[k];
        // Line 1's y: F's c-gradient's tangent.
        let y = &got.y[k * dim..(k + 1) * dim];
        let scale = largest(y);
        let off = worst(y, &d[..dim]);
        println!(
            "direction {k}: y on the sphere off the difference by {off:.2e} of its largest \
             {scale:.3e} ({:.1e})",
            off / scale
        );
        assert!(
            off <= DIFFERENCE * scale,
            "direction {k}: y on the sphere is {off:e} off, past {:e}",
            DIFFERENCE * scale
        );
        // Line 3: ½ ⟨t, product(t)⟩ against ½ F's second difference.
        let (quad, _) = pairing(got, (k, k), (m2, qm2, dim));
        let off = 0.5 * (quad - d[dim]).abs();
        let bar = DIFFERENCE * got.e_corr.abs();
        println!(
            "direction {k}: ½ ⟨t, Ht⟩ {:.10e} off ½ the second difference by {off:.2e} (bar \
             {bar:.2e})",
            0.5 * quad
        );
        assert!(
            off <= bar,
            "direction {k}: ½ ⟨t, Ht⟩ is {off:e} off, past {bar:e}"
        );
    }
    // Line 2: symmetric over every pair.
    for a in 0..SPHERE_K {
        for b in a + 1..SPHERE_K {
            let (ab, s_ab) = pairing(got, (a, b), (m2, qm2, dim));
            let (ba, s_ba) = pairing(got, (b, a), (m2, qm2, dim));
            let scale = s_ab.max(s_ba);
            let off = (ab - ba).abs();
            println!(
                "pair ({a}, {b}): ⟨t_a, Ht_b⟩ {ab:.10e} against {ba:.10e}, off by {off:.1e} of \
                 {scale:.3e}"
            );
            assert!(
                off <= SYMMETRIC * scale,
                "pair ({a}, {b}): asymmetric by {off:e}, past {:e}",
                SYMMETRIC * scale
            );
        }
    }
    // #4013: in chunks of one direction, the whole run's within 1e-13 of
    // each field's largest element; with partners and no empty perturber,
    // the same within that bar (the RDM adjoints add by atomics, so two
    // calls agree to roundoff, not bit for bit: #4233), each partner's
    // defect 0; one partner for three directions refused.
    let fields = [
        ("h̄", SPHERE_K * m2),
        ("Λ", SPHERE_K * qm2),
        ("y", SPHERE_K * dim),
        ("X", SPHERE_K * m2),
        ("A", SPHERE_K * m2),
    ];
    let mut at = 0;
    for (what, len) in fields {
        let (whole, chunked) = (&got.whole[at..at + len], &got.chunked[at..at + len]);
        let (off, scale) = (worst(whole, chunked), largest(whole));
        println!("{what}: chunks of one off the whole run by {off:.1e} of {scale:.3e}");
        assert!(
            off <= CHUNKED * scale,
            "{what}: chunks of one are {off:e} off the whole run, past {:e}",
            CHUNKED * scale
        );
        let partnered = &got.partnered[at..at + len];
        let moved = worst(whole, partnered);
        println!("{what}: partnered off the whole run by {moved:.1e} of {scale:.3e}");
        assert!(
            moved <= CHUNKED * scale,
            "{what}: a partner moved the product by {moved:e} with no empty perturber \
             populated, past {:e}",
            CHUNKED * scale
        );
        at += len;
    }
    assert_eq!(at, got.whole.len(), "the fields cover the product");
    assert_eq!(
        got.partnered.len(),
        got.whole.len(),
        "the partnered product's fields"
    );
    for (k, report) in got.partner_reports.iter().enumerate() {
        assert_eq!(
            report.defects,
            vec![0.0],
            "direction {k}: its partner's defect"
        );
    }
    let refused = got
        .refused
        .as_deref()
        .expect("one partner for three directions refused");
    println!("one partner for three directions: {refused}");
    assert!(
        refused.contains("partners are none or one a direction"),
        "the refusal names the partners: {refused}"
    );
    // One double under one direction's scratch is refused, so the chunked
    // run's scratch held exactly one direction: three chunks of one.
    let small = got
        .too_small
        .as_deref()
        .expect("a scratch under one direction's refused");
    assert!(
        small.contains("one direction takes"),
        "the refusal names one direction's scratch: {small}"
    );
}

/// The assembly's Cartesian coordinates and its coordinates (#3360): six
/// host-seeded Cartesian tangents taken into three orthonormal rows.
const N_X: usize = 6;
const ASSEMBLY_K: usize = 3;
/// The assembly's asymmetry before symmetrizing, of its largest element.
const ASYMMETRY: f64 = 1e-9;
/// The rotation terms and the coordinates' stacks against the host's, of
/// each one's largest element: the same sums in another order.
const HOST: f64 = 1e-12;

/// The assembly's inputs and outputs on the host (#3360).
#[derive(Default)]
struct AssemblyGot {
    /// The Cartesian chunks and Q, the coordinates' stacks the device
    /// accumulated, and the host's of them.
    chunks: [Vec<f64>; 5],
    q: Vec<f64>,
    stacks: [Vec<f64>; 5],
    /// h and B at the point, and the adjoint of E_corr + Φ there.
    h: Vec<f64>,
    b: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    /// Σ ⟨t_i, product(t_j)⟩ and the rotation terms, k × k.
    hvp: Vec<f64>,
    pairs: Vec<(usize, usize)>,
    tau: Vec<f64>,
    kappa: Vec<f64>,
    kappa_oo: Vec<f64>,
    /// The smallest t_mix.
    mix_step: f64,
}

struct AssemblyBufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    q_t: DeviceBuf<f64>,
    /// ḣ, Ḃ, ċ, κ and κ_nr: the Cartesian chunks, then the coordinates'.
    chunks: [DeviceBuf<f64>; 5],
    stacks: [DeviceBuf<f64>; 5],
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct AssemblyOutput {
    cas: Cas,
    scratch: Option<Span<f64>>,
    bufs: AssemblyBufs,
    got: AssemblyGot,
}

#[derive(Clone, Copy)]
struct Assembly;

/// The rows a stack of each field holds a coordinate: ḣ, Ḃ, ċ, κ, κ_nr.
fn field_rows(m2: usize, qm2: usize, dim: usize) -> [usize; 5] {
    [m2, qm2, dim, m2, m2]
}

/// A Cartesian coordinate's κ_nr and κ_oo, column-major, from `seed`:
/// κ_nr on the non-redundant pairs at 0.1, κ_oo on the core–core and the
/// virtual–virtual ones at 0.05, each antisymmetric.
fn kappa_parts(seed: u64, m: usize, nc: usize, v0: usize) -> (Vec<f64>, Vec<f64>) {
    let r = fd::direction(seed, m * m);
    let (mut nr, mut oo) = (vec![0.0; m * m], vec![0.0; m * m]);
    let space = |p: usize| (p >= nc) as u8 + (p >= v0) as u8;
    for q in 0..m {
        for p in 0..q {
            let x = m as f64 * r[p + m * q];
            let (to, scale) = match space(p) == space(q) {
                true if space(p) == 1 => continue,
                true => (&mut oo, 0.05),
                false => (&mut nr, 0.1),
            };
            to[p + m * q] = scale * x;
            to[q + m * p] = -scale * x;
        }
    }
    (nr, oo)
}

impl Step<Run<AssemblyOutput, Write>> for Assembly {
    const NAME: &'static str = "assembly";
    type Output = AssemblyOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<AssemblyOutput, Write>) -> &Slot<AssemblyOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Write>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Write>,
        _: usize,
        on: &mut Demands<'_, Run<AssemblyOutput, Write>, Self>,
    ) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Write>, budget: &Budget<'_>) -> Result<AssemblyOutput> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (terms, terms_host, work) = sc_product_terms_scratch(&f, &spans, ASSEMBLY_K, BATCH)?;
        let (rotation, rotation_host) = rotation_scratch(&f, ASSEMBLY_K);
        let scratch = device.span(terms.max(rotation));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let rows = field_rows(m2, qm2, dim);
        Ok(AssemblyOutput {
            cas,
            scratch: Some(scratch),
            bufs: AssemblyBufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                z: dev(m2),
                q_t: dev(ASSEMBLY_K * N_X),
                chunks: rows.map(|r| dev(N_X * r)),
                stacks: rows.map(|r| dev(ASSEMBLY_K * r)),
                arrays: dev(f.arrays_len()),
                bars: dev(f.arrays_len()),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(dim),
                w_act: dev(f.counts.act.pow(2)),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, terms_host.max(rotation_host).max(N_X * qm2))),
            },
            got: AssemblyGot::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut AssemblyOutput,
        view: &View<'_, Run<AssemblyOutput, Write>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2, k) = (m * m, q * m * m, ASSEMBLY_K);
        let (nc, v0) = (f.counts.core, f.counts.core + f.counts.act);
        let w = &s.water;
        let (b_rows, _) = manager.b_whole()?;
        let host_b = water::host_b_mo(&s.dims, &s.basis, &b_rows, &w.c, m);
        let host_h = water::host_h_mo(n, &w.h, &w.c, m);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let c = root(held, &p.vector, dim, &mut bufs.host)?;
            upload(held, &c, &mut bufs.vector, &mut bufs.host)?;
            upload(held, &host_h, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, &host_b, &mut bufs.b_mo, &mut bufs.host)?;
            upload(held, &multipliers(m, nc, v0), &mut bufs.z, &mut bufs.host)?;
            (got.h, got.b) = (host_h.clone(), host_b.clone());

            // The Cartesian chunks, seeded on the host, and Q: the first
            // three rows of a random orthogonal 6 × 6.
            for x in 0..N_X {
                let seed = TAKEN.seed + 60 + 10 * x as u64;
                let (h, b) = direction(seed, m, q);
                let cd: Vec<f64> = ci_direction(s, &c, seed + 1)
                    .iter()
                    .zip(&c)
                    .map(|(u, c)| u + 0.3 * c)
                    .collect();
                let (nr, oo) = kappa_parts(seed + 2, m, nc, v0);
                let kappa: Vec<f64> = nr.iter().zip(&oo).map(|(a, b)| a + b).collect();
                for (field, v) in [h, b, cd, kappa, nr].into_iter().enumerate() {
                    got.chunks[field].extend(v);
                }
            }
            got.q = water::rotation(TAKEN.seed + 59, N_X)[..k * N_X].to_vec();
            let coordinates = Coordinates::new(got.q.clone(), N_X)?;
            upload(held, coordinates.rows(), &mut bufs.q_t, &mut bufs.host)?;
            let rows = field_rows(m2, qm2, dim);
            for (field, &r) in rows.iter().enumerate() {
                upload(
                    held,
                    &got.chunks[field],
                    &mut bufs.chunks[field],
                    &mut bufs.host,
                )?;
                held.gpu(0).stream().zero(&mut bufs.stacks[field])?;
                // Two chunks of three Cartesian coordinates.
                for x0 in [0, 3] {
                    accumulate(
                        held.gpu(0),
                        (part(&bufs.q_t, 0, k * N_X), N_X),
                        (x0, 3),
                        (part(&bufs.chunks[field], x0 * r, 3 * r), r),
                        &mut part_mut(&mut bufs.stacks[field], 0, k * r),
                    )?;
                }
                got.stacks[field] = download(held, &bufs.stacks[field], 0, k * r, &mut bufs.host)?;
            }

            // E_corr + Φ's adjoint at the point, and ε.
            let gpu = held.gpu(0);
            let counts = f.counts;
            let (_, epsilon) = sc_adjoint(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                p.sets,
                (&part(&bufs.vector, 0, dim), Parity::None),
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
                (&mut bufs.arrays, &mut bufs.bars),
                (
                    &mut part_mut(&mut bufs.h_bar, 0, m2),
                    &mut part_mut(&mut bufs.lambda, 0, qm2),
                    &mut part_mut(&mut bufs.y, 0, dim),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            zc::adjoint(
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
            got.h_bar = download(held, &bufs.h_bar, 0, m2, &mut bufs.host)?;
            got.lambda = download(held, &bufs.lambda, 0, qm2, &mut bufs.host)?;
            got.mix_step =
                mixing_step(&got.stacks[3], &got.stacks[4], &epsilon, (nc, f.counts.act))?;

            // Σ ⟨t_i, product(t_j)⟩, and the rotation terms.
            let gpu = held.gpu(0);
            let stack = |field: usize| part(&bufs.stacks[field], 0, k * rows[field]);
            let terms = sc_product_terms(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                (&mut *p.spare, p.sets),
                (part(&bufs.vector, 0, dim), part(&bufs.z, 0, m2), BATCH),
                (stack(0), stack(1), stack(2)),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            got.hvp = terms.hvp;
            got.pairs = terms.pairs;
            let rotation = rotation_terms(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                (part(&bufs.h_bar, 0, m2), part(&bufs.lambda, 0, qm2)),
                (stack(0), stack(1), stack(3), stack(4)),
                &mut bufs.host,
                &mut scratch,
            )?;
            (got.tau, got.kappa, got.kappa_oo) = (rotation.tau, rotation.kappa, rotation.kappa_oo);
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<AssemblyOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<AssemblyOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `a b`, both `m × m` column-major.
fn mat(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for y in 0..m {
        for r in 0..m {
            let bry = b[r + m * y];
            for x in 0..m {
                out[x + m * y] += a[x + m * r] * bry;
            }
        }
    }
    out
}

/// The rotation terms on the host (the module's "The rotation cross terms
/// and the κ_oo rows" of `fb_mcscf::nevpt2::hessian`): X(M), Y_i, V_i and
/// the three Gram matrices, symmetrized as the device's.
fn host_rotation(
    got: &AssemblyGot,
    (h, b): (&[f64], &[f64]),
    (m, q): (usize, usize),
) -> [Vec<f64>; 3] {
    let (m2, k) = (m * m, ASSEMBLY_K);
    let x_of = |mh: &[f64], mb: &[f64]| host_source((mh, &got.h_bar), (mb, &got.lambda), (m, q)).0;
    let x_n = x_of(h, b);
    let (mut x_i, mut y, mut v, mut oo) = (vec![], vec![], vec![], vec![]);
    for i in 0..k {
        let kappa = &got.stacks[3][i * m2..(i + 1) * m2];
        let nr = &got.stacks[4][i * m2..(i + 1) * m2];
        let xt = x_of(
            &got.stacks[0][i * m2..(i + 1) * m2],
            &got.stacks[1][i * q * m2..(i + 1) * q * m2],
        );
        // κᵀ X_N, then 2 (h κ) h̄ + 2 Σ_Q (B_Q κ) Λ_Q through host_source,
        // its operands [x][r] row-major.
        let kt: Vec<f64> = (0..m2).map(|e| kappa[(e % m) * m + e / m]).collect();
        let mut yi = mat(&kt, &x_n, m);
        let mut hk = vec![0.0; m2];
        for xx in 0..m {
            for r in 0..m {
                hk[xx * m + r] = (0..m).map(|s| h[xx * m + s] * kappa[s + m * r]).sum();
            }
        }
        let mut bk = vec![0.0; q * m2];
        for xx in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let ksr = kappa[s + m * r];
                    if ksr == 0.0 {
                        continue;
                    }
                    for l in 0..q {
                        bk[l + q * (r + m * xx)] += b[l + q * (s + m * xx)] * ksr;
                    }
                }
            }
        }
        for (y, e) in yi.iter_mut().zip(x_of(&hk, &bk)) {
            *y += e;
        }
        let a = mat(&x_n, nr, m);
        let bb = mat(nr, &x_n, m);
        v.push(a.iter().zip(&bb).map(|(a, b)| a - b).collect::<Vec<f64>>());
        x_i.push(xt.iter().zip(&yi).map(|(a, b)| a - b).collect::<Vec<f64>>());
        oo.push(
            kappa
                .iter()
                .zip(nr)
                .map(|(a, b)| a - b)
                .collect::<Vec<f64>>(),
        );
        y.push(yi);
    }
    let kap = |i: usize| &got.stacks[3][i * m2..(i + 1) * m2];
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let gram = |a: &dyn Fn(usize) -> Vec<f64>, b: &[Vec<f64>], scale: f64| -> Vec<f64> {
        let g: Vec<f64> = (0..k * k).map(|at| dot(&a(at % k), &b[at / k])).collect();
        (0..k * k)
            .map(|at| scale * (g[at] + g[(at % k) * k + at / k]))
            .collect()
    };
    [
        gram(&|i| kap(i).to_vec(), &x_i, 1.0),
        gram(&|i| kap(i).to_vec(), &y, 0.5),
        gram(&|i| oo[i].clone(), &v, 0.5),
    ]
}

/// The assembly's parts on the water mixed point (#3360): the coordinates'
/// stacks against Q's sum on the host, the rotation terms against the
/// host's Gram sums, Σ ⟨t, product t⟩ + τκ + κκ + the κ_oo rows symmetric
/// before symmetrizing, and the mixing check passing at the inputs' κ_oo.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts() {
    let plan = water::run(Assembly, false);
    let s = &plan.bus().shared;
    let got = &plan.output(Assembly).got;
    let f = s.functional();
    let (m, q, dim, k) = (f.n_mo(), f.counts.aux, s.dim(), ASSEMBLY_K);
    let rows = field_rows(m * m, q * m * m, dim);
    // The stacks: t_i = Σ_x Q_ix t_x.
    for (field, &r) in rows.iter().enumerate() {
        let mut want = vec![0.0; k * r];
        for i in 0..k {
            for x in 0..N_X {
                let qx = got.q[i * N_X + x];
                for e in 0..r {
                    want[i * r + e] += qx * got.chunks[field][x * r + e];
                }
            }
        }
        let (off, scale) = (worst(&got.stacks[field], &want), largest(&want));
        assert!(
            off <= HOST * scale,
            "field {field}: the stack is {off:e} off Q's sum, of {scale:e}"
        );
    }
    // The rotation terms against the host's.
    let host = host_rotation(got, (&got.h, &got.b), (m, q));
    for (what, device, want) in [
        ("τκ", &got.tau, &host[0]),
        ("κκ", &got.kappa, &host[1]),
        ("κ_oo rows", &got.kappa_oo, &host[2]),
    ] {
        let (off, scale) = (worst(device, want), largest(want));
        println!("{what}: off the host's by {off:.1e} of {scale:.3e}");
        assert!(
            off <= HOST * scale,
            "{what}: {off:e} off the host's, past {:e}",
            HOST * scale
        );
    }
    // The sum, before symmetrizing.
    let sum: Vec<f64> = (0..k * k)
        .map(|at| got.hvp[at] + got.tau[at] + got.kappa[at] + got.kappa_oo[at])
        .collect();
    let scale = largest(&sum);
    let asymmetry = (0..k * k).fold(0.0_f64, |a, at| {
        a.max((sum[at] - sum[(at % k) * k + at / k]).abs())
    });
    println!(
        "the sum: asymmetry {asymmetry:.1e} of its largest {scale:.3e}; pairs {:?}",
        got.pairs
    );
    assert!(
        asymmetry <= ASYMMETRY * scale,
        "the sum is asymmetric by {asymmetry:e}, past {:e}",
        ASYMMETRY * scale
    );
    assert!(
        got.pairs.is_empty(),
        "no perturber is empty at the mixed point"
    );
    println!("the smallest t_mix: {:.3e} bohr", got.mix_step);
    assert!(got.mix_step >= MIX_STEP, "the inputs' κ_oo mixes no pair");
}
