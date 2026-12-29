//! `fb_mcscf::nevpt2::lagrangian::Tenants::qd_lagrangian_dynamic` (tier
//! 4): the dynamic weights in the QD-NEVPT2 Lagrangian
//! (`docs/nevpt2_gradient.md`, "Dynamic weights"), q, the solve in the
//! gradient's orientation and u, SC and PC (PC at `water::SA_PC_FLOOR`),
//! on `common::water`'s state-averaged point (`Sa`) at (0.5, 0.3, 0.2):
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4),
//! all-electron, converged in the test, the core and the virtuals
//! canonicalized over f^SA, every pair rotating. G is the roots' own
//! orbital gradients there ([`water::QdMoved::cas_gradient`] at each
//! root's mix e_r), and the roots' Z-vectors are
//! `fb_mcscf::dynamic_response`'s, to 1e-10. W is the seeded symmetric
//! W of trace 1 of the stationarity test.
//!
//! The weights are the point's, not w(E) at β: every check here is an
//! identity of the Lagrangian's algebra at one point, which holds at any
//! orbitals, as `dynamic_response_device.rs`'s are. The point converged at
//! its own dynamic weights, and the stationarity with the weights moving,
//! are
//! `nevpt2_qd_lagrangian_dynamic_stationarity_device.rs`'s.
//!
//! - **q and u sum to 0**
//!   (`q_and_u_each_sum_to_zero_at_beta_3_sc_and_pc`): at β = 3, each at
//!   1e-12 (W′'s rows sum to 0 at 1e-14, p and a of order 1), so the mix
//!   ρ + q + u sums to tr W; both nonzero, past 1e-6; the gate inside the
//!   call at the mix, under 1e-8.
//! - **The orientation** (`the_transposed_solves_u_is_the_casscf_gradients`):
//!   at β = 3, for the orbital right-hand side g_0 alone,
//!   `BlockTenants::solve_transposed`'s u = W′ᵀ Gᵀ λ_o within 1e-8 of its
//!   largest element of `dynamic_response::Tenants::correction`'s, the
//!   CASSCF gradient's (held to its difference by `casscf_gradient.md`'s
//!   bars), while `BlockTenants::solve`'s, the CP orientation's, is off by
//!   more than 1e-3: W′ is not symmetric at sech² weights.
//! - **β → 0** (`at_beta_to_zero_it_is_the_fixed_weight_lagrangian_sc_and_pc`):
//!   at β = 1e-12 (`DynamicWeights` refuses β = 0; W′ is β times order
//!   one), q and u under 1e-10, and the mix, ζ, z^c, h̄, Λ and X, the
//!   outputs left before the Z-vector but for the mix (ρ + q + u, u of
//!   order β), within 1e-10 of their largest element of
//!   `Tenants::qd_lagrangian`'s at fixed weights. The two calls' Z-vectors
//!   (Z, z, Θ) are not compared with each other: each solve stops anywhere
//!   under its tolerance, both near 2e-11, so two agree only to that stop
//!   through H̃'s conditioning (z 1.5e-10 apart once on the gfx1200).
//!   Each is checked against its own equations instead, which at
//!   β = 1e-12 are the fixed weights' to β: its unreduced residual, from a
//!   coupled product of the solve's own, at or under `water::TOLERANCE`,
//!   `[casscf] response_tolerance`'s 1e-10 (as
//!   `nevpt2_qd_coupling_device.rs` holds h_PP's).
//! - **The folded solve** (`the_folded_solve_is_the_sum_of_its_two_at_beta_3_pc`):
//!   at β = 3, a seeded extra orbital right-hand side e over the packed
//!   pairs at a seeded scale s. (Z, z, Θ) of the folded call against the
//!   unfolded one's plus `BlockTenants::solve_transposed`'s λ of s e on
//!   the same H̃, within 3 t / ρ in the 2-norm (t `water::TOLERANCE`, ρ
//!   the solve's probe): three solves of one linear operator, each to t
//!   on its unreduced residual. u against the unfolded u plus
//!   W′ᵀ Gᵀ λ_o of s e, within ‖W′‖_F ‖G‖_F times that bar: u is linear
//!   in Z.
//! - **A start** (`from_its_own_lambda_the_dynamic_call_takes_no_product_pc`):
//!   at β = 3, the call again from its own (Z, z, Θ): no product of H̃
//!   (`ResponseCounts::columns`), the unreduced residual at or under t and
//!   λ the start.
//!
//! One plan a contraction, each built once for the binary. Every case is
//! slow, the nightly's (`docs/testing.md`, "Slow cases"): each check's
//! `_pc` case and its `_sc_and_pc` case, which adds SC's plan; the
//! orientation reads no contraction, and PC's plan holds it.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::OnceLock;

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Plan, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::download_at;
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::nevpt2::lagrangian::Spans;
use fb_mcscf::zvector::{BlockSpans, Dynamic, Lambda, rotating_pairs};

use crate::common;
use crate::common::nevpt2_water::Shape as _;

use common::fd;
use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, QdMoved, Run, SA_PC_FLOOR, Sa, Shared, TOLERANCE,
};

const SA3: [f64; 3] = [0.5, 0.3, 0.2];
/// W's seed, the stationarity test's.
const W_SEED: u64 = 35_330;
/// The β the sums are taken at, and the one standing for β = 0, Eh⁻¹.
const BETA: f64 = 3.0;
const BETA_TO_ZERO: f64 = 1e-12;
/// q's and u's sums.
const SUM: f64 = 1e-12;
/// q and u at β → 0, and every output left before the Z-vector (and the
/// mix) against the fixed weights', of its largest element: the same
/// operations on the same inputs, β = 1e-12 adding terms of order β.
const FIXED: f64 = 1e-10;
/// The transposed solve's u against `dynamic_response`'s, of its largest
/// element: two routes, each through solves at 1e-10, and M's conditioning.
const ORIENTATION: f64 = 1e-8;
/// The CP orientation's u is at least this far from it, of its largest
/// element: W′ is not symmetric, so the check tells the two apart.
const DISTINCT: f64 = 1e-3;
/// q and u at β = 3 are this far from 0, so the sums test something.
const MOVED: f64 = 1e-6;
/// The extra right-hand side's seed and its scale's.
const EXTRA_SEEDS: [u64; 2] = [35_331, 35_332];

/// A seeded symmetric `n × n` W of trace 1, column-major.
fn seeded_w(seed: u64, n: usize) -> Vec<f64> {
    let v = fd::direction(seed, n * n);
    let mut w = vec![0.0; n * n];
    for r in 0..n {
        for s in 0..n {
            w[r + n * s] = 0.5 * (v[r + n * s] + v[s + n * r]);
        }
    }
    let shift = (1.0 - (0..n).map(|r| w[r + n * r]).sum::<f64>()) / n as f64;
    for r in 0..n {
        w[r + n * r] += shift;
    }
    w
}

/// One call's outputs, on the host.
#[derive(Clone, Debug, Default)]
struct Outputs {
    mix: Vec<f64>,
    q: Vec<f64>,
    u: Vec<f64>,
    zeta: Vec<f64>,
    zc: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    x: Vec<f64>,
    asymmetry: [f64; 6],
    /// The Z-vector's unreduced residual, against its own equations.
    residual: f64,
    /// Z, z and Θ in turn.
    multipliers: Vec<f64>,
    /// The solve's products of H̃, and every product of H̃ the call ran
    /// (`ResponseCounts::columns`), a probe's among them.
    products: usize,
    columns: usize,
}

/// The folded solve at β = 3: s e's λ (Z, z and Θ in turn), its u and
/// unreduced residual, the probe's ρ, and ‖W′‖_F ‖G‖_F.
#[derive(Default)]
struct Fold {
    lambda: Vec<f64>,
    u: Vec<f64>,
    residual: f64,
    rho: f64,
    reach: f64,
}

/// Per contraction: fixed weights, β → 0, β = 3, β = 3 folded with s e,
/// β = 3 from its own λ, and s e's own solve; and the orientation's three u at β = 3:
/// `dynamic_response`'s, `solve_transposed`'s and `solve`'s.
#[derive(Default)]
struct Got {
    runs: Vec<(Contraction, [Outputs; 5], Fold)>,
    orientation: [Vec<f64>; 3],
}

/// The probe's own buffers on gpu0.
struct Bufs {
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    gradients: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

struct ProbeOutput {
    sa: Sa,
    moved: QdMoved,
    spans: Option<(Spans, dynamic_response::Spans, BlockSpans)>,
    bufs: Bufs,
    got: Got,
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

impl Step<Run<ProbeOutput, Contraction>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Contraction>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Contraction>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Contraction>,
        _: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Contraction>, Self>,
    ) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Contraction>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let nr = SA3.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA3)?;
        let one = water::walks_scratch(s)?;
        let qd = water::qd_walks_scratch(s, nr)?;
        let spans = Spans::qd(
            &mut device,
            &mut pinned,
            &f,
            (&s.alpha, &s.beta),
            (&s.dims, nr),
            (one.0.max(qd.0), one.1.max(qd.1)),
            false,
        )?;
        let roots = dynamic_response::Spans::new(&mut device, &mut pinned, count, nr);
        let block = BlockSpans::new(&mut device, &mut pinned, (count, nr, dim), 1);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            moved: QdMoved::new(s, budget, nr, SA_PC_FLOOR)?,
            spans: Some((spans, roots, block)),
            bufs: Bufs {
                h_bar: budget.device(0, m * m),
                lambda: budget.device(0, q * m * m),
                x: budget.device(0, m * m),
                gradients: budget.device(0, count * nr),
                z_o: budget.device(0, count * nr),
                z_c: budget.device(0, nr * nr * dim),
                info: budget.device::<i32>(0, 1),
                host: Some(budget.pinned(0, (q * m * m).max(nr * nr * dim).max(count * nr))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
            },
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Contraction>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let mm = m * m;
        let (spans, roots_spans, block) = out.spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let mut solves = roots_spans.carve(lease);
        let mut block = block.carve(lease);
        let (bufs, got, moved) = (&mut out.bufs, &mut out.got, &mut out.moved);
        out.sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            let nr = p.weights.len();
            let weights = p.weights.to_vec();
            let energies = p.energies.clone();
            let c0 = p.host_c.to_vec();
            let roots = download(held, &p.roots, nr * dim, &mut bufs.host)?;
            let w = seeded_w(W_SEED, nr);
            let rotating = rotating_pairs(&weights).filter(|&r| r).count();

            // G, each root's orbital gradient at the point, and the roots'
            // Z-vectors.
            let mut gradients = Vec::with_capacity(count * nr);
            for r in 0..nr {
                let mut e_r = vec![0.0; nr];
                e_r[r] = 1.0;
                gradients.extend(moved.cas_gradient(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    (&c0, &roots),
                    (&e_r, &[]),
                )?);
            }
            {
                let mut end = bufs.host.take().expect("the staging is home");
                end[..count * nr].copy_from_slice(&gradients);
                end = held
                    .gpu(0)
                    .stream()
                    .upload(&mut part_mut(&mut bufs.gradients, 0, count * nr), end)?
                    .sync()?;
                bufs.host = Some(end);
            }
            let mut root_theta = vec![0.0; nr * nr * (nr - 1) / 2];
            solves.solve(
                held,
                &mut *p.relaxed,
                (&part(&bufs.gradients, 0, count * nr), &p.diagonal),
                TOLERANCE,
                (
                    &mut part_mut(&mut bufs.z_o, 0, count * nr),
                    &mut part_mut(&mut bufs.z_c, 0, nr * nr * dim),
                ),
                &mut root_theta,
            )?;

            // The orientation: u for the orbital right-hand side g_0 by the
            // block solve, each way, and by `dynamic_response`.
            let dynamic = Dynamic {
                weights: (DynamicWeights::new(BETA)?, &energies),
                gradients: part(&bufs.gradients, 0, count * nr),
                z: (
                    part(&bufs.z_o, 0, count * nr),
                    part(&bufs.z_c, 0, nr * nr * dim),
                    &root_theta,
                ),
            };
            let w_prime = dynamic.weights.0.jacobian(&energies);
            let b_o = &gradients[..count];
            let (zeros_c, zeros_theta) = (vec![0.0; nr * dim], vec![0.0; rotating]);
            for (slot, transposed) in [(1, true), (2, false)] {
                let (mut l_o, mut l_c, mut l_theta) =
                    (vec![0.0; count], vec![0.0; nr * dim], vec![0.0; rotating]);
                let (mut products, mut residuals) = ([0], [0.0]);
                let mut into = Lambda {
                    orbital: &mut l_o,
                    ci: &mut l_c,
                    theta: &mut l_theta,
                    products: &mut products,
                    residuals: &mut residuals,
                };
                let rhs = (b_o, &zeros_c[..], &zeros_theta[..]);
                if transposed {
                    block.solve_transposed(
                        held,
                        &mut *p.relaxed,
                        rhs,
                        &p.diagonal,
                        TOLERANCE,
                        &dynamic,
                        None,
                        &mut into,
                    )?;
                } else {
                    block.solve(
                        held,
                        &mut *p.relaxed,
                        rhs,
                        &p.diagonal,
                        TOLERANCE,
                        Some(&dynamic),
                        None,
                        &mut into,
                    )?;
                }
                let a: Vec<f64> = (0..nr)
                    .map(|r| {
                        let g = &gradients[r * count..(r + 1) * count];
                        g.iter().zip(&l_o).map(|(g, l)| g * l).sum()
                    })
                    .collect();
                got.orientation[slot] = (0..nr)
                    .map(|s_| (0..nr).map(|r| w_prime[r + nr * s_] * a[r]).sum())
                    .collect();
            }
            got.orientation[0] = solves.correction(
                held,
                (DynamicWeights::new(BETA)?, &energies),
                (
                    &part(&bufs.gradients, 0, count * nr),
                    &part(&bufs.z_o, 0, count * nr),
                ),
                &part(&bufs.gradients, 0, count),
            )?;
            println!("the orientation's u: {:?}", got.orientation);

            let contraction = s.extra;
            let e = fd::direction(EXTRA_SEEDS[0], count);
            let scale = 4.0 * fd::direction(EXTRA_SEEDS[1], 2)[0];
            let mut five: [Outputs; 5] = Default::default();
            for (slot, (beta, extra, from)) in [
                (None, None, None),
                (Some(BETA_TO_ZERO), None, None),
                (Some(BETA), None, None),
                (Some(BETA), Some((&e[..], scale)), None),
                (Some(BETA), None, Some(2)),
            ]
            .into_iter()
            .enumerate()
            {
                // From an earlier call's own λ, (Z, z, Θ).
                let start = from.map(|k: usize| five[k].multipliers.clone());
                let start = start.as_ref().map(|l| {
                    let (o, rest) = l.split_at(count);
                    let (c, t) = rest.split_at(nr * dim);
                    (o, c, t)
                });
                let before = p.relaxed.counts().columns;
                let (mut zc, mut z_o, mut z_c, mut theta, mut zeta) = (
                    vec![0.0; mm],
                    vec![0.0; count],
                    vec![0.0; nr * dim],
                    vec![0.0; rotating],
                    vec![0.0; nr * (nr - 1) / 2],
                );
                let b = &mut *bufs;
                let (host_info, info) = (&mut b.host_info, &mut b.info);
                // The walk, spelled at each call so that its closure
                // takes `qd_lagrangian`'s signature.
                macro_rules! walk {
                    () => {
                        |gpu, qd, bars, lambda, handoff, host, scratch| {
                            water::qd_walk_at(
                                SA_PC_FLOOR,
                                contraction,
                                gpu,
                                &f,
                                &w,
                                qd,
                                bars,
                                lambda,
                                handoff,
                                host,
                                scratch,
                                (host_info, info),
                            )
                        }
                    };
                }
                let point = (p.c, p.h_ao, p.h_mo, p.b_mo);
                let sums = (
                    &mut part_mut(&mut b.h_bar, 0, mm),
                    &mut part_mut(&mut b.lambda, 0, q * mm),
                    &mut part_mut(&mut b.x, 0, mm),
                );
                let outputs = (
                    &mut zc[..],
                    &mut z_o[..],
                    &mut z_c[..],
                    &mut theta[..],
                    &mut zeta[..],
                );
                let got = match beta {
                    None => tenants.qd_lagrangian(
                        manager,
                        (&s.dims, &s.basis),
                        held,
                        point,
                        (p.sets, (p.roots, Parity::None)),
                        (&weights, &energies, &w),
                        walk!(),
                        (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                        sums,
                        outputs,
                        extra,
                        start,
                    )?,
                    Some(beta) => tenants.qd_lagrangian_dynamic(
                        manager,
                        (&s.dims, &s.basis),
                        held,
                        point,
                        (p.sets, (p.roots, Parity::None)),
                        (&weights, &energies, &w),
                        walk!(),
                        (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                        sums,
                        outputs,
                        &Dynamic {
                            weights: (DynamicWeights::new(beta)?, &energies),
                            gradients: part(&b.gradients, 0, count * nr),
                            z: (
                                part(&b.z_o, 0, count * nr),
                                part(&b.z_c, 0, nr * nr * dim),
                                &root_theta,
                            ),
                        },
                        extra,
                        start,
                    )?,
                };
                let columns = p.relaxed.counts().columns - before;
                println!(
                    "{contraction:?} at β {beta:?}: mix {:?}, q {:?}, u {:?}, residual {:.1e}, \
                     gate {:?}",
                    got.mix, got.q, got.u, got.residual, got.asymmetry
                );
                five[slot] = Outputs {
                    mix: got.mix,
                    q: got.q,
                    u: got.u,
                    zeta,
                    zc,
                    h_bar: download(held, &bufs.h_bar, mm, &mut bufs.host)?,
                    lambda: download(held, &bufs.lambda, q * mm, &mut bufs.host)?,
                    x: download(held, &bufs.x, mm, &mut bufs.host)?,
                    asymmetry: got.asymmetry,
                    residual: got.residual,
                    multipliers: [z_o, z_c, theta].concat(),
                    products: got.products,
                    columns,
                };
            }

            // s e's λ in the gradient's orientation at β = 3, and its u.
            let se: Vec<f64> = e.iter().map(|e| scale * e).collect();
            let (mut l_o, mut l_c, mut l_theta) =
                (vec![0.0; count], vec![0.0; nr * dim], vec![0.0; rotating]);
            let (mut products, mut residuals) = ([0], [0.0]);
            let rho = block.solve_transposed(
                held,
                &mut *p.relaxed,
                (&se, &zeros_c, &zeros_theta),
                &p.diagonal,
                TOLERANCE,
                &Dynamic {
                    weights: (DynamicWeights::new(BETA)?, &energies),
                    gradients: part(&bufs.gradients, 0, count * nr),
                    z: (
                        part(&bufs.z_o, 0, count * nr),
                        part(&bufs.z_c, 0, nr * nr * dim),
                        &root_theta,
                    ),
                },
                None,
                &mut Lambda {
                    orbital: &mut l_o,
                    ci: &mut l_c,
                    theta: &mut l_theta,
                    products: &mut products,
                    residuals: &mut residuals,
                },
            )?;
            let a: Vec<f64> = (0..nr)
                .map(|r| {
                    let g = &gradients[r * count..(r + 1) * count];
                    g.iter().zip(&l_o).map(|(g, l)| g * l).sum()
                })
                .collect();
            let frobenius = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>().sqrt();
            let fold = Fold {
                u: (0..nr)
                    .map(|s_| (0..nr).map(|r| w_prime[r + nr * s_] * a[r]).sum())
                    .collect(),
                lambda: [l_o, l_c, l_theta].concat(),
                residual: residuals[0],
                rho,
                reach: frobenius(&w_prime) * frobenius(&gradients),
            };
            got.runs.push((contraction, five, fold));
            Ok(())
        })
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Contraction>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Contraction>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The probe's plan at `contraction`, run once for the file's tests.
fn plan(contraction: Contraction) -> &'static Plan<Run<ProbeOutput, Contraction>> {
    static PLANS: [OnceLock<Plan<Run<ProbeOutput, Contraction>>>; 2] =
        [OnceLock::new(), OnceLock::new()];
    let at = usize::from(contraction == Contraction::Pc);
    PLANS[at].get_or_init(|| water::run(Probe, contraction))
}

/// max |a − b| over max |b|.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let worst = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    if largest > 0.0 {
        worst / largest
    } else {
        worst
    }
}

/// q's and u's sums at β = 3 (the module's doc) at `contraction`.
fn sums(contraction: Contraction) {
    let got = &plan(contraction).output(Probe).got;
    assert_eq!(got.runs.len(), 1);
    for (contraction, [fixed, _, moved, ..], _) in &got.runs {
        let (q, u) = (moved.q.iter().sum::<f64>(), moved.u.iter().sum::<f64>());
        let largest = |x: &[f64]| x.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!(
            "{contraction:?}: Σq {q:.1e}, Σu {u:.1e}, max |q| {:.1e}, max |u| {:.1e}, gate {:?}",
            largest(&moved.q),
            largest(&moved.u),
            moved.asymmetry
        );
        assert!(
            q.abs() <= SUM && u.abs() <= SUM,
            "{contraction:?}: Σq {q:e}, Σu {u:e}"
        );
        assert!(
            largest(&moved.q) > MOVED && largest(&moved.u) > MOVED,
            "{contraction:?}: q {:?} and u {:?} at β = {BETA}",
            moved.q,
            moved.u
        );
        let (mix, fixed_mix) = (moved.mix.iter().sum::<f64>(), fixed.mix.iter().sum::<f64>());
        assert!(
            (mix - fixed_mix).abs() <= SUM,
            "{contraction:?}: the mix sums to {mix}, ρ to {fixed_mix}"
        );
    }
}

/// β → 0 against the fixed weights (the module's doc) at `contraction`.
fn beta_to_zero(contraction: Contraction) {
    let got = &plan(contraction).output(Probe).got;
    assert_eq!(got.runs.len(), 1);
    for (contraction, [fixed, small, ..], _) in &got.runs {
        let qu = small
            .q
            .iter()
            .chain(&small.u)
            .fold(0.0_f64, |l, v| l.max(v.abs()));
        assert!(
            qu <= FIXED,
            "{contraction:?}: q and u reach {qu:e} at β = {BETA_TO_ZERO}"
        );
        // The Z-vectors (Z, z, Θ) of two solves are not compared (the
        // module's doc): each is held to its own equations at the stop.
        for (name, z) in [("fixed weights'", fixed), ("β → 0's", small)] {
            println!(
                "{contraction:?}: {name} Z-vector's unreduced residual {:.3e} at the stop {TOLERANCE:e}",
                z.residual
            );
            assert!(
                z.residual <= TOLERANCE,
                "{contraction:?}: {name} Z-vector's unreduced residual {:e} is past its stop \
                 {TOLERANCE:e}",
                z.residual
            );
        }
        for (name, a, b) in [
            ("the mix", &small.mix, &fixed.mix),
            ("ζ", &small.zeta, &fixed.zeta),
            ("z^c", &small.zc, &fixed.zc),
            ("h̄", &small.h_bar, &fixed.h_bar),
            ("Λ", &small.lambda, &fixed.lambda),
            ("X", &small.x, &fixed.x),
        ] {
            let off = off(a, b);
            println!("{contraction:?}: {name} off {off:.1e}");
            assert!(
                off <= FIXED,
                "{contraction:?}: {name} off {off:e} of its largest"
            );
        }
    }
}

/// The folded solve at β = 3 against the sum of its two (the module's
/// doc) at `contraction`.
fn folded(contraction: Contraction) {
    let got = &plan(contraction).output(Probe).got;
    assert_eq!(got.runs.len(), 1);
    for (contraction, [.., moved, folded, _], fold) in &got.runs {
        let two = |a: &[f64], b: &[f64], c: &[f64]| {
            assert_eq!(a.len(), b.len());
            assert_eq!(b.len(), c.len());
            a.iter()
                .zip(b)
                .zip(c)
                .map(|((a, b), c)| (a - b - c) * (a - b - c))
                .sum::<f64>()
                .sqrt()
        };
        let off = two(&folded.multipliers, &moved.multipliers, &fold.lambda);
        let off_u = two(&folded.u, &moved.u, &fold.u);
        let bar = 3.0 * TOLERANCE / fold.rho;
        println!(
            "{contraction:?}: the folded (Z, z, Θ) off the sum by {off:.3e}, u by {off_u:.3e}; \
             3 t / ρ {bar:.3e} at ρ {:.4e}, ‖W′‖ ‖G‖ {:.3e}; residuals {:.3e} folded, {:.3e} s \
             e's; gate {:?}",
            fold.rho, fold.reach, folded.residual, fold.residual, folded.asymmetry
        );
        assert!(
            folded.residual <= TOLERANCE && fold.residual <= TOLERANCE,
            "{contraction:?}: the folded solve's residual {:e} or s e's {:e} past the tolerance",
            folded.residual,
            fold.residual
        );
        assert!(
            off <= bar,
            "{contraction:?}: the folded (Z, z, Θ) off the sum by {off:e}, past {bar:e}"
        );
        assert!(
            off_u <= fold.reach * bar,
            "{contraction:?}: the folded u off the sum by {off_u:e}, past {:e}",
            fold.reach * bar
        );
        assert_eq!(folded.asymmetry, [0.0; 6], "the folded solve's gate");
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): PC's plan, the SA solve and every
/// root's Z-vectors; `qd_nevpt2_dw_nac_example` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_folded_solve_is_the_sum_of_its_two_at_beta_3_pc() {
    if fb_core::testing::fast_tests() {
        return;
    }
    folded(Contraction::Pc);
}

/// The folded solve at β = 3, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_folded_solve_is_the_sum_of_its_two_at_beta_3_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        folded(contraction);
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): PC's plan, the SA solve and every
/// root's Z-vectors; `qd_nevpt2_dw_nac_example` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_transposed_solves_u_is_the_casscf_gradients() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let [reference, transposed, cp] = &plan(Contraction::Pc).output(Probe).got.orientation;
    let (got, other) = (off(transposed, reference), off(cp, reference));
    println!("u off dynamic_response's by {got:.1e} transposed, {other:.1e} in the CP orientation");
    assert!(
        got <= ORIENTATION,
        "the transposed solve's u is off by {got:e}"
    );
    assert!(
        other > DISTINCT,
        "the CP orientation's u is off by only {other:e}"
    );
}

/// Slow (`docs/testing.md`, "Slow cases"): PC's plan, the SA solve and every
/// root's Z-vectors; `qd_nevpt2_dw_nac_example` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn q_and_u_each_sum_to_zero_at_beta_3_pc() {
    if fb_core::testing::fast_tests() {
        return;
    }
    sums(Contraction::Pc);
}

/// The dynamic weights' q and u at β = 3 on the water's (0.5, 0.3, 0.2),
/// SC beside PC, SC's plan the SA solve and the roots' Z-vectors again.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn q_and_u_each_sum_to_zero_at_beta_3_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        sums(contraction);
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): PC's plan, the SA solve and every
/// root's Z-vectors; `qd_nevpt2_dw_nac_example` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_beta_to_zero_it_is_the_fixed_weight_lagrangian_pc() {
    if fb_core::testing::fast_tests() {
        return;
    }
    beta_to_zero(Contraction::Pc);
}

/// The plans at β → 0 against the fixed weights, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_beta_to_zero_it_is_the_fixed_weight_lagrangian_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        beta_to_zero(contraction);
    }
}

/// β = 3's call from its own λ (the module's doc) at `contraction`.
fn started(contraction: Contraction) {
    let got = &plan(contraction).output(Probe).got;
    assert_eq!(got.runs.len(), 1);
    for (contraction, [.., moved, _, started], _) in &got.runs {
        println!(
            "{contraction:?} at β {BETA}: from its own λ, {} products of H̃, {} in the solve, \
             residual {:.3e}",
            started.columns, started.products, started.residual
        );
        assert_eq!(
            (started.columns, started.products),
            (0, 0),
            "{contraction:?}: no product of H̃"
        );
        assert!(
            started.residual <= TOLERANCE,
            "{contraction:?}: the residual {:e} past {TOLERANCE:e}",
            started.residual
        );
        assert!(
            started.multipliers == moved.multipliers,
            "{contraction:?}: λ is not its start"
        );
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): PC's plan, the SA solve and every
/// root's Z-vectors; `qd_nevpt2_dw_nac_example` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn from_its_own_lambda_the_dynamic_call_takes_no_product_pc() {
    if fb_core::testing::fast_tests() {
        return;
    }
    started(Contraction::Pc);
}

/// The dynamic call from its own λ, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn from_its_own_lambda_the_dynamic_call_takes_no_product_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        started(contraction);
    }
}
