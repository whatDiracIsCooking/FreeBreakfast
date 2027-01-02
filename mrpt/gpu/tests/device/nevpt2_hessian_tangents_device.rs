//! `fb_mrpt::nevpt2::hessian_tangents::tangents` (tier 4,
//! `docs/nevpt2_hessian.md`, "The parameter response and the tangent"),
//! on `common::water`'s point: `casscf_fock.json`'s water, cc-pVDZ /
//! cc-pVDZ-JKFIT, CAS(4,4), at its converged one-root CASSCF's orbitals
//! with the core and the virtuals canonicalized over f at the root's γ, as
//! the step's are, all-electron. A run of two coordinates whose inputs are
//! random (`TAKEN`'s seeds): h^x and τ^x symmetric `n_mo²`, W^x symmetric
//! in its orbital pair, the packed z_o and a singlet z_c orthogonal to c,
//! as `derivative::Tenants::integrals` and the CP solve lay them out. The
//! rule t_x keeps holds for any such inputs, so no CP solve and no
//! derivative pass is run here; their physical values on
//! `h2co_skew_sto3g` are the Hessian step's case.
//!
//! The inputs are drawn in the test's gauge, not the run's: the canonical
//! orbitals' signs are the eigensolver's, and the root's its solver's, and
//! each backend's library picks its own, so inputs fixed over the run's
//! orbitals would be other inputs on another card and t_x another tangent.
//! Each orbital's sign σ_p is read off its projection on a fixed
//! random AO vector, and the root's off its projection on a fixed random
//! one over the determinants ([`GAUGE`]); an input's (p, q) element is
//! drawn times σ_p σ_q, z_c times the root's sign, and what the guard and
//! the difference keep is taken back by the same signs. f, ḣ, Ḃ and κ are
//! covariant under those signs (one-index transforms, f^(x) and κ_oo of a
//! sign-conjugated f), so what is committed is the gauge's, the same on
//! every card.
//!
//! - **f's off-diagonal inactive blocks stay zero to first order along
//!   t_x** (`fs_off_diagonal_blocks_are_stationary_along_the_tangent`): the
//!   committed five-point difference of f's core–core and virtual–virtual
//!   pairs (p > q, symmetrized) over (h + s ḣ, B + s Ḃ, c + s ċ)
//!   (`tests/data/nevpt2_hessian_tangents_device_fd.json`, the generator
//!   below) at or under 1e-7 of ‖f^(x)‖, the Frobenius norm over those
//!   pairs of the change along everything but κ_oo, which this run reads
//!   off κ_oo and ε as −κ_oo,pq (ε_p − ε_q). f is a polynomial of degree
//!   four in s (γ quadratic in c, f at most quadratic in B and linear in γ
//!   and h), so the stencil is exact in arithmetic at any step, and its
//!   rounding at h = 2⁻⁶ is about 1e-13 (‖f^(x)‖ is about 3 here, so the
//!   bar about 3e-7). The guard is f's two blocks at the point and t_x's
//!   projections on fixed random weights, within 1e-9 ([`GUARD`]).
//! - **The transforms are the host's** (the same check): ḣ against
//!   h^x + O(h, τ + κ) and Ḃ against W^x + O(B_Q, τ + κ) per Q from the
//!   run's own κ, at 1e-12 of each one's largest element; κ antisymmetric
//!   exactly, its non-redundant pairs z_o exactly, and zero off those and
//!   the inactive pairs; no pair recorded under SC.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::water::{self, Cas, EriS, Run, Shared};
use common::{fd, singlet};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, OP_N, part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::hessian_tangents::{tangents, tangents_scratch};
use fb_mrpt::nevpt2::tangent::builders_tangent;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

const TEST: &str = "nevpt2_hessian_tangents_device";
/// The step, the inputs' seed and the guard weights' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.015_625,
    seed: 35_100,
    directions: [35_101, 35_102],
};
/// The seeds of the gauge's reference vectors: the orbitals', over the
/// AOs, and the root's, over its determinants.
const GAUGE: [u64; 2] = [35_103, 35_104];
/// The least projection a sign is read from: rounding moves one by about
/// 1e-13, so a projection past this cannot change sign between cards.
const GAUGE_MARGIN: f64 = 1e-6;
/// The coordinates of the run.
const K: usize = 2;
/// The difference against ‖f^(x)‖.
const STATIONARY: f64 = 1e-7;
/// The transforms against the host's, of each one's largest element.
const TRANSFORM: f64 = 1e-12;
/// The guard, absolute. κ_oo,pq divides f^(x)_pq, linear in the root's
/// error with coefficients of order one, by ε_p − ε_q, at least 1.4e-3 Eh
/// here; the root's error is at most its residual, 6.9e-13 Eh
/// ([`Cas::tight`]), over the 0.81 Eh to the next state, 8.5e-13, and the
/// quotient 6.0e-10.
const GUARD: f64 = 1e-9;

/// What the probe saw: the point's f blocks and ε, each coordinate's
/// ḣ, Ḃ and κ, the inputs, and under the generator the difference, f's
/// blocks and the difference in the gauge, the rest the run's.
#[derive(Default)]
struct Got {
    f_core: Vec<f64>,
    f_virt: Vec<f64>,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    inputs: Inputs,
    h_dot: Vec<f64>,
    b_dot: Vec<f64>,
    kappa: Vec<f64>,
    recorded: usize,
    difference: Vec<Vec<f64>>,
    /// The run's orbitals' signs against the gauge's, σ_p.
    sigma: Vec<f64>,
}

/// The run's random inputs, `K` coordinates each.
#[derive(Default)]
struct Inputs {
    h_x: Vec<f64>,
    tau: Vec<f64>,
    w: Vec<f64>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
}

struct Bufs {
    h_x: DeviceBuf<f64>,
    tau: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
    /// A displaced point: h, B and c.
    h_s: DeviceBuf<f64>,
    b_s: DeviceBuf<f64>,
    c_s: DeviceBuf<f64>,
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

/// A symmetric `m × m` from `seed`, scaled by `scale`.
fn symmetric(seed: u64, m: usize, scale: f64) -> Vec<f64> {
    let v = fd::direction(seed, m * m);
    let mut out = vec![0.0; m * m];
    for q in 0..m {
        for p in 0..m {
            out[p + m * q] = scale * (v[p + m * q] + v[q + m * p]);
        }
    }
    out
}

/// The sign of `v`'s projection on the fixed random vector of `seed`.
///
/// # Panics
/// If the projection is under [`GAUGE_MARGIN`], where it reads no sign.
fn sign(seed: u64, v: &[f64]) -> f64 {
    let along: f64 = fd::direction(seed, v.len())
        .iter()
        .zip(v)
        .map(|(r, x)| r * x)
        .sum();
    assert!(
        along.abs() >= GAUGE_MARGIN,
        "a projection of {along:e} reads no sign"
    );
    along.signum()
}

/// `v` with the value at each orbital pair (p, q) of a column-major
/// `m × m`, `slab` values a pair and as many matrices as `v` holds, times
/// σ_p σ_q (`m` is `sigma`'s length): the map between the gauge and the
/// run's orbitals, its own inverse.
fn gauged(v: &[f64], sigma: &[f64], slab: usize) -> Vec<f64> {
    let m = sigma.len();
    v.iter()
        .enumerate()
        .map(|(e, x)| {
            let pair = (e / slab) % (m * m);
            x * sigma[pair % m] * sigma[pair / m]
        })
        .collect()
}

/// The run's inputs: drawn in the gauge, then taken to the run's orbitals
/// by `sigma` and to its root `c` by `root`, its sign against the gauge's.
fn inputs(s: &Shared<Write>, c: &[f64], sigma: &[f64], root: f64) -> Inputs {
    let f = s.functional();
    let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
    let pairs = Pairs::new(m, f.counts.core, f.counts.act).unwrap();
    let mut out = Inputs::default();
    for j in 0..K {
        let seed = TAKEN.seed + 10 * j as u64;
        out.h_x.extend(gauged(&symmetric(seed, m, 1.0), sigma, 1));
        out.tau
            .extend(gauged(&symmetric(seed + 1, m, 0.1), sigma, 1));
        let v = fd::direction(seed + 2, q * m * m);
        let mut w = Vec::with_capacity(q * m * m);
        for pp in 0..m {
            for qq in 0..m {
                for l in 0..q {
                    let (a, b) = (l + q * (pp + m * qq), l + q * (qq + m * pp));
                    w.push(5.0 * (v[a] + v[b]));
                }
            }
        }
        out.w.extend(gauged(&w, sigma, q));
        let mut z_o: Vec<f64> = fd::direction(seed + 3, count)
            .iter()
            .map(|x| 0.3 * x)
            .collect();
        for pp in 0..m {
            for qq in 0..pp {
                if let Some(at) = pairs.position(pp, qq) {
                    z_o[at] *= sigma[pp] * sigma[qq];
                }
            }
        }
        out.z_o.extend(z_o);
        let mut d = singlet(&s.alpha, &s.beta, &fd::direction(seed + 4, dim));
        let along: f64 = d.iter().zip(c).map(|(d, c)| d * c).sum();
        let norm = d
            .iter()
            .zip(c)
            .map(|(d, c)| (d - along * c).powi(2))
            .sum::<f64>()
            .sqrt();
        for (d, c) in d.iter_mut().zip(c) {
            *d = 0.1 * root * (*d - along * c) / norm;
        }
        out.z_c.extend(d);
    }
    out
}

/// The head `len` of `device` down through `end`.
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

/// f's inactive off-diagonal pairs, p > q, symmetrized: the core's, then
/// the virtuals'.
fn off_diagonal(core: &[f64], virt: &[f64], (nc, nv): (usize, usize)) -> Vec<f64> {
    let mut out = Vec::new();
    for (block, w) in [(core, nc), (virt, nv)] {
        for p in 1..w {
            for q in 0..p {
                out.push(0.5 * (block[q + w * p] + block[p + w * q]));
            }
        }
    }
    out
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
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?.tight();
        let (need, host) = tangents_scratch(&f, dim, K)?;
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(ProbeOutput {
            cas,
            scratch: Some(scratch),
            bufs: Bufs {
                h_x: dev(K * m * m),
                tau: dev(K * m * m),
                w: dev(K * q * m * m),
                z_o: dev(K * count),
                z_c: dev(K * dim),
                h_dot: dev(K * m * m),
                b_dot: dev(K * q * m * m),
                kappa: dev(K * m * m),
                h_s: dev(m * m),
                b_s: dev(q * m * m),
                c_s: dev(dim),
                host: Some(budget.pinned(0, host.max(K * q * m * m))),
            },
            got: Got::default(),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the probe, step by step")]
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
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (nc, nv) = (f.counts.core, f.counts.virt);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let c = download(held, &p.vector, dim, &mut bufs.host)?;
            got.h_mo = download(held, &p.h_mo, m2, &mut bufs.host)?;
            got.b_mo = download(held, &p.b_mo, qm2, &mut bufs.host)?;
            // The run's signs against the gauge's.
            let n = s.dims.n_ao;
            got.sigma = (0..m)
                .map(|o| sign(GAUGE[0], &p.host_c[n * o..n * (o + 1)]))
                .collect();
            let root = sign(GAUGE[1], &c);
            println!(
                "the run's gauge: root {root:+}, orbitals {}",
                got.sigma
                    .iter()
                    .map(|x| if *x > 0.0 { '+' } else { '-' })
                    .collect::<String>()
            );
            got.inputs = inputs(s, &c, &got.sigma, root);
            let sigma = got.sigma.clone();
            let i = &got.inputs;
            for (host, device) in [
                (&i.h_x, &mut bufs.h_x),
                (&i.tau, &mut bufs.tau),
                (&i.w, &mut bufs.w),
                (&i.z_o, &mut bufs.z_o),
                (&i.z_c, &mut bufs.z_c),
            ] {
                upload(held, host, device, &mut bufs.host)?;
            }
            let response = tangents(
                held.gpu(0),
                &f,
                (p.h_mo, p.b_mo),
                p.sets,
                &p.vector,
                (
                    part(&bufs.h_x, 0, K * m2),
                    part(&bufs.tau, 0, K * m2),
                    part(&bufs.w, 0, K * qm2),
                ),
                (part(&bufs.z_o, 0, i.z_o.len()), part(&bufs.z_c, 0, K * dim)),
                (0, false),
                (
                    &mut part_mut(&mut bufs.h_dot, 0, K * m2),
                    &mut part_mut(&mut bufs.b_dot, 0, K * qm2),
                    &mut part_mut(&mut bufs.kappa, 0, K * m2),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            got.recorded = response.degenerate.len();
            got.h_dot = download(held, &bufs.h_dot, K * m2, &mut bufs.host)?;
            got.b_dot = download(held, &bufs.b_dot, K * qm2, &mut bufs.host)?;
            got.kappa = download(held, &bufs.kappa, K * m2, &mut bufs.host)?;

            // f's blocks at (h + s ḣ_j, B + s Ḃ_j, c + s ċ_j): the
            // builders' tangent along no direction.
            let mut f_at =
                |held: &mut Held<'_>, j: usize, step: f64| -> Result<(Vec<f64>, Vec<f64>)> {
                    let gpu = held.gpu(0);
                    let (mi, qmi, di) = (m as i32, (q * m) as i32, dim as i32);
                    gpu.geam(
                        OP_N,
                        OP_N,
                        mi,
                        mi,
                        1.0,
                        &p.h_mo,
                        mi,
                        step,
                        &part(&bufs.h_dot, j * m2, m2),
                        mi,
                        &mut bufs.h_s,
                        mi,
                    )?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        qmi,
                        mi,
                        1.0,
                        &p.b_mo,
                        qmi,
                        step,
                        &part(&bufs.b_dot, j * qm2, qm2),
                        qmi,
                        &mut bufs.b_s,
                        qmi,
                    )?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        di,
                        1,
                        1.0,
                        &p.vector,
                        di,
                        step,
                        &part(&bufs.z_c, j * dim, dim),
                        di,
                        &mut bufs.c_s,
                        di,
                    )?;
                    let len = f.outputs_len();
                    let (mut value, mut rest) = split_at_mut(&mut scratch, len);
                    let (mut none, mut work) = split_at_mut(&mut rest, 0);
                    let (at, _) = builders_tangent(
                        gpu,
                        &f,
                        (part(&bufs.h_s, 0, m2), part(&bufs.b_s, 0, qm2)),
                        p.sets,
                        &part(&bufs.c_s, 0, dim),
                        (
                            part(&bufs.h_s, 0, 0),
                            part(&bufs.b_s, 0, 0),
                            part(&bufs.c_s, 0, 0),
                        ),
                        (&mut value, &mut none),
                        &mut bufs.host,
                        &mut work,
                    )?;
                    // In the gauge.
                    let core = download(held, &at.f_core, nc * nc, &mut bufs.host)?;
                    let virt = download(held, &at.f_virt, nv * nv, &mut bufs.host)?;
                    Ok((
                        gauged(&core, &sigma[..nc], 1),
                        gauged(&virt, &sigma[m - nv..], 1),
                    ))
                };
            (got.f_core, got.f_virt) = f_at(held, 0, 0.0)?;
            if s.extra {
                let h = TAKEN.h;
                for j in 0..K {
                    let mut d = vec![0.0; off_diagonal(&got.f_core, &got.f_virt, (nc, nv)).len()];
                    // Each term over W h as it lands, not accumulate's one division.
                    for &(o, weight) in FIRST_5.points() {
                        let (o, weight) = (f64::from(o), f64::from(weight));
                        let (core, virt) = f_at(held, j, o * h)?;
                        for (d, x) in d.iter_mut().zip(off_diagonal(&core, &virt, (nc, nv))) {
                            *d += weight * x / (f64::from(FIRST_5.denominator()) * h);
                        }
                    }
                    got.difference.push(d);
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The guard's quantity, in the gauge: f's blocks at the point, then each
/// coordinate's ḣ, Ḃ and κ against fixed random weights.
fn guard_value(got: &Got) -> Vec<f64> {
    let mut v = got.f_core.clone();
    v.extend(&got.f_virt);
    let m2 = got.sigma.len().pow(2);
    for (seed, of) in [
        (TAKEN.directions[0], &got.h_dot),
        (TAKEN.directions[1], &got.b_dot),
        (TAKEN.directions[0] + 1, &got.kappa),
    ] {
        let len = of.len() / K;
        let of = &gauged(of, &got.sigma, len / m2);
        let weight = fd::direction(seed, len);
        for j in 0..K {
            v.push(
                of[j * len..(j + 1) * len]
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum(),
            );
        }
    }
    v
}

/// `tᵀ M + M t` of a symmetric `m × m` M, column-major.
fn one_index(mat: &[f64], t: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for b in 0..m {
        for a in 0..m {
            out[a + m * b] = (0..m)
                .map(|r| t[r + m * a] * mat[r + m * b] + mat[a + m * r] * t[r + m * b])
                .sum();
        }
    }
    out
}

/// Every check, over one run (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn fs_off_diagonal_blocks_are_stationary_along_the_tangent() {
    let plan = water::run(Probe, false);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let f = s.functional();
    let (m, q, count) = (f.n_mo(), f.counts.aux, s.count());
    let (m2, qm2) = (m * m, q * m * m);
    let (nc, v0, nv) = (f.counts.core, f.counts.core + f.counts.act, f.counts.virt);
    let pairs = Pairs::new(m, nc, f.counts.act).unwrap();
    let i = &got.inputs;
    assert_eq!(got.recorded, 0, "SC records no pair");

    let reference = fd::read(TEST, &TAKEN, "sc");
    let moved = fd::guard(TEST, &reference, &guard_value(got), GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    assert_eq!(reference.difference.len(), K, "a difference a coordinate");

    // ε, f's diagonals at the point; the active orbitals' unread.
    let mut eps = vec![0.0; m];
    for (block, first, w) in [(&got.f_core, 0, nc), (&got.f_virt, v0, nv)] {
        for (a, e) in eps[first..first + w].iter_mut().enumerate() {
            *e = block[a * (w + 1)];
        }
    }
    for j in 0..K {
        let kappa = &got.kappa[j * m2..(j + 1) * m2];
        // κ: antisymmetric, z_o on the pairs, κ_oo on the inactive ones,
        // zero elsewhere; f^(x) from κ_oo.
        let mut f_x = 0.0;
        for qq in 0..m {
            for pp in 0..m {
                let k = kappa[pp + m * qq];
                assert_eq!(k, -kappa[qq + m * pp], "κ^{j}_{pp},{qq} antisymmetric");
                if pp <= qq {
                    continue;
                }
                let inactive = (pp < nc) || (qq >= v0);
                match pairs.position(pp, qq) {
                    Some(at) => assert_eq!(k, i.z_o[j * count + at], "κ^{j}_{pp},{qq} is z_o"),
                    None if inactive => f_x += (k * (eps[pp] - eps[qq])).powi(2),
                    None => assert_eq!(k, 0.0, "κ^{j}_{pp},{qq} is redundant"),
                }
            }
        }
        let bar = STATIONARY * f_x.sqrt();
        let off = max_abs(&reference.difference[j]);
        println!(
            "coordinate {j}: f's off-diagonal pairs move by {off:.2e} along t_x, ‖f^(x)‖ {:.3e} \
             (bar {bar:.2e})",
            f_x.sqrt()
        );
        assert!(
            off <= bar,
            "coordinate {j}: f moves by {off:e} past {bar:e}"
        );

        // The transforms against the host's at the run's own κ.
        let mut t: Vec<f64> = i.tau[j * m2..(j + 1) * m2].to_vec();
        for (t, k) in t.iter_mut().zip(kappa) {
            *t += k;
        }
        let h_want: Vec<f64> = one_index(&got.h_mo, &t, m)
            .iter()
            .zip(&i.h_x[j * m2..])
            .map(|(o, h)| o + h)
            .collect();
        let h_got = &got.h_dot[j * m2..(j + 1) * m2];
        let h_off = max_abs_diff(h_got, &h_want);
        let mut b_want = i.w[j * qm2..(j + 1) * qm2].to_vec();
        let mut slab = vec![0.0; m2];
        for l in 0..q {
            for (at, x) in slab.iter_mut().enumerate() {
                *x = got.b_mo[l + q * at];
            }
            for (at, o) in one_index(&slab, &t, m).into_iter().enumerate() {
                b_want[l + q * at] += o;
            }
        }
        let b_got = &got.b_dot[j * qm2..(j + 1) * qm2];
        let b_off = max_abs_diff(b_got, &b_want);
        println!(
            "coordinate {j}: ḣ off the host's by {h_off:.1e} of {:.2e}, Ḃ by {b_off:.1e} of \
             {:.2e}",
            max_abs(&h_want),
            max_abs(&b_want)
        );
        assert!(
            h_off <= TRANSFORM * max_abs(&h_want),
            "coordinate {j}: ḣ off by {h_off:e}"
        );
        assert!(
            b_off <= TRANSFORM * max_abs(&b_want),
            "coordinate {j}: Ḃ off by {b_off:e}"
        );
    }
}

/// The generator: the five-point difference of f's off-diagonal pairs
/// along each coordinate's t_x, and the guard's quantity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let plan = water::run(Probe, true);
    let got = &plan.output(Probe).got;
    let mut cases = BTreeMap::new();
    cases.insert(
        "sc".to_owned(),
        fd::Case {
            value: guard_value(got),
            difference: got.difference.clone(),
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
