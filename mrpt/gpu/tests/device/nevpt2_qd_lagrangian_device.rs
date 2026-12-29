//! `fb_mrpt::nevpt2::lagrangian::Tenants::qd_lagrangian` (tier 4): the
//! QD-NEVPT2 Lagrangian in the W form and its Z-vector at fixed weights,
//! SC and PC (PC at `water::PC_FLOOR`), on `common::water`'s
//! state-averaged point (`Sa`): `casscf_fock.json`'s water, cc-pVDZ /
//! cc-pVDZ-JKFIT, CAS(4,4), all-electron, an SA-CASSCF converged in the
//! test from the mixed orbitals, then the core and the virtuals
//! canonicalized over f^SA. It runs at SA2 (0.5, 0.5), whose pair is a ζ
//! pair, and SA3 (0.5, 0.3, 0.2), whose pairs all rotate. It is not
//! `h6_631g_sa2` or `h2co_ccpvdz_sa2_weighted`: their fixtures carry no
//! orbitals, CI, h_AO or B, so E[W] cannot be built on them.
//!
//! - **The Z-vector**
//!   (`the_qd_zvectors_residual_is_under_the_tolerance_sc_and_pc`): at a
//!   seeded symmetric W₁ of trace 1, the block solve's unreduced residual
//!   at or under `[casscf] response_tolerance`'s 1e-10, at both weight sets.
//! - **Linearity** (`the_outputs_are_linear_in_w_sc_and_pc`): W₁ of trace
//!   1 and a seeded symmetric W₂ of trace 0. Every output at W₁ + W₂ (the
//!   mix and ω, ζ, Z, z and Θ, and h̄, Λ and X) is the sum of the two
//!   within 1e-8 of its largest element: L is linear in W, the core
//!   through ω, and each side is a solve at 1e-10, whose multipliers carry
//!   its residual over the solve's smallest eigenvalue.
//! - **One root** (`at_one_root_it_is_the_single_state_lagrangian_sc_and_pc`):
//!   on `common::water`'s one-root point (`Cas`) at W = [1], every output
//!   (z^c, Z, z, h̄, Λ and X) within 1e-10 of its largest element of
//!   `Tenants::lagrangian`'s: the same arithmetic, `qd_adjoint` at one root
//!   being `sc_adjoint`'s and g^ρ the CASSCF's own gradient.
//! - **The folded solve** (`the_folded_solve_is_the_sum_of_its_two_pc`):
//!   at SA3 and W₂, a seeded extra orbital right-hand side e over the
//!   packed pairs at a seeded scale s. (Z, z, Θ) of the folded call
//!   against W₂'s plus the block solve's λ of s e on the same H̃, within
//!   3 t / ρ in the 2-norm (t `water::TOLERANCE`, ρ the solve's probe):
//!   three solves of one linear H̃, each to t on its unreduced residual.
//! - **A zero extra** (`a_zero_extra_is_no_extra_but_the_gate_pc`): e = 0
//!   against W₂'s call, (Z, z, Θ) within 2 t / ρ (two solves of one
//!   system) and every other output within 1e-14 of its largest element
//!   (the device sums' order is not fixed, so two calls at one W are not
//!   bitwise one), the gate's six blocks zeros, and the two folded calls
//!   one warning.
//! - **A start** (`a_start_takes_no_product_from_its_own_lambda_and_fewer_moved_pc`):
//!   at SA3, W₁'s call again from its own (Z, z, Θ), and the folded call
//!   at W₂ from its own: no product of H̃ (`ResponseCounts::columns`), the
//!   unreduced residual at or under t and λ the start. W₁'s from its λ
//!   moved by 3e-2 of its norm (L-RSB's transport error) along W₂'s λ,
//!   the λ of another right-hand side, as a step moves it (a seeded
//!   direction in λ's space puts the error where H̃ is stiff, and its
//!   residual is past b's): the residual at or under t in fewer products
//!   of H̃ than the cold call's solve; ‖λ − λ_cold‖ / ‖λ_cold‖ and 2 t / ρ
//!   printed, not gated, since ρ bounds no ‖H̃⁻¹‖. And
//!   `RelaxedHessian::rho`: `None` before H̃'s first call, then the
//!   probe's ρ, the one `BlockTenants::solve` reports.
//!
//! - **The coupled solve** (`the_coupled_solve_is_the_block_solves_pc`):
//!   at SA2, whose pair rotates not, tenants laid out with the coupled
//!   solve (`Spans::qd`'s `coupled`), W₁'s call and the folded call at
//!   W₂ (e and s seeded, as above) against the block solve's same calls on
//!   the same H̃. Each coupled column's unreduced residual at or under t,
//!   the one its solve takes from `pcg`'s closing `apply_coupled` (b
//!   lives in the entry), and every output past λ (the mix and ω, ζ, h̄,
//!   Λ, X and z^c) within 1e-8 of its largest element of the block
//!   call's, the linearity bar. ‖Δλ‖ / ‖λ‖ against the block call's is
//!   printed, not gated: ρ bounds no ‖A⁻¹‖ of the coupled operator.
//! - **The coupled solve's refusals**
//!   (`the_coupled_solve_refuses_a_start_dynamic_weights_and_rotations_pc`):
//!   on coupled tenants a `start`, `qd_lagrangian_dynamic`, and SA3,
//!   whose pairs rotate, are each `InvalidConfig` naming the coupled
//!   solve.
//!
//! The W form's refusals are `lagrangian.rs`'s unit test
//! `a_wrong_w_or_weight_is_refused`.
//!
//! One plan a contraction, each built once for the binary. The gate runs
//! a plan of its own, PC's one-root point and SA2's calls at W₁, W₂ and
//! W₁ + W₂: the Z-vector, linearity and one root there
//! (`at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`).
//! Each check's `_pc` case and its `_sc_and_pc` case, which adds SC's
//! plan, are the nightly's (`docs/testing.md`, "Slow cases"), and SC's
//! half of `at_one_root_the_gate_is_the_single_states` is
//! `at_one_root_it_is_the_single_state_lagrangian_sc_and_pc`'s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::OnceLock;

use fb_ci::rdm::Parity;
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::download_at;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::zvector::{BlockSpans, Dynamic, Lambda, rotating_pairs};
use fb_mrpt::nevpt2::lagrangian::{Spans, Tenants, state};
use fb_mrpt::nevpt2::qd::heff;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

use common::fd;
use common::nevpt2_water::{self as water, Cas, Contraction, EriS, Run, Sa, Shared, TOLERANCE};

/// The two state averages.
const SA2: [f64; 2] = [0.5, 0.5];
const SA3: [f64; 3] = [0.5, 0.3, 0.2];
/// The seeds of W₁ and W₂.
const W_SEEDS: [u64; 2] = [33_290, 33_291];
/// Linearity, of the largest element: two solves' tolerances.
const LINEAR: f64 = 1e-8;
/// One root against the single-state Lagrangian, of the largest element.
const ONE_ROOT: f64 = 1e-10;
/// A zero extra's outputs but the multipliers against no extra's, of the
/// largest element: the same arithmetic, the device sums' order not fixed.
const SUMS: f64 = 1e-14;
/// The extra right-hand side's seed and its scale's.
const EXTRA_SEEDS: [u64; 2] = [33_292, 33_293];
/// A moved start's distance from the cold λ, of its norm: L-RSB's
/// transport error (`experimental/zvector_solves/path.md`).
const MOVED: f64 = 3e-2;

/// Z, z and Θ of a call's outputs, in turn.
fn multipliers(outputs: &Outputs) -> Vec<f64> {
    outputs[2..5].concat()
}

/// The 2-norm.
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// A seeded symmetric `n × n` W of trace `trace`, column-major.
fn seeded_w(seed: u64, n: usize, trace: f64) -> Vec<f64> {
    let v = fd::direction(seed, n * n);
    let mut w = vec![0.0; n * n];
    for r in 0..n {
        for s in 0..n {
            w[r + n * s] = 0.5 * (v[r + n * s] + v[s + n * r]);
        }
    }
    let shift = (trace - (0..n).map(|r| w[r + n * r]).sum::<f64>()) / n as f64;
    for r in 0..n {
        w[r + n * r] += shift;
    }
    w
}

/// One call's outputs, flattened in a fixed order: the mix and ω, ζ, Z, z,
/// Θ, h̄, Λ and X (`NAMES`).
type Outputs = [Vec<f64>; 9];
const NAMES: [&str; 9] = ["mix and ω", "ζ", "Z", "z", "Θ", "h̄", "Λ", "X", "z^c"];

/// One weight set's and contraction's results.
#[derive(Clone)]
struct Got {
    name: String,
    /// The outputs at W₁, W₂ and W₁ + W₂.
    at: [Outputs; 3],
    residuals: [f64; 3],
    /// The gate at each QD state's W.
    states: Vec<[f64; 6]>,
    /// SA3's folded solves.
    fold: Option<Fold>,
    /// SA3's calls from a start.
    started: Option<Started>,
    /// The coupled solve's calls and refusals.
    coupled: Coupled,
}

/// The coupled solve at a weight set: at SA2 W₁'s and the folded call at
/// W₂'s, each by the block solve then the coupled one; and the refusals
/// the coupled tenants gave, each named, its kind and message.
#[derive(Clone, Default)]
struct Coupled {
    calls: Vec<(&'static str, Call, Call)>,
    refusals: Vec<(&'static str, ErrorKind, String)>,
}

/// SA3's calls from a start (the module's doc), in turn W₁ from its own
/// λ, the folded call at W₂ from its own, and W₁ from its λ moved; H̃'s
/// ρ before its first call and after the folded ones; W₁'s cold λ and its
/// products; the folded call's λ; and the moved start.
#[derive(Clone)]
struct Started {
    rho: [Option<f64>; 2],
    cold: (Vec<f64>, usize),
    folded: Vec<f64>,
    moved: Vec<f64>,
    calls: [Call; 3],
}

/// The folded solve at W₂: its call and its zero extra's, the block
/// solve's λ of s e (Z, z and Θ in turn), its unreduced residual and its
/// probe's ρ, and the warnings the two folded calls wrote.
#[derive(Clone)]
struct Fold {
    folded: Call,
    zero: Call,
    lambda: Vec<f64>,
    residual: f64,
    rho: f64,
    warnings: u64,
}

/// The one-root identity's results: the single-state's and the QD's.
#[derive(Clone)]
struct OneRoot {
    contraction: Contraction,
    /// The gate's residues, the single state's and the QD's.
    gates: [[f64; 6]; 2],
    single: [Vec<f64>; 6],
    qd: [Vec<f64>; 6],
}

/// The probe's own buffers on gpu0.
struct Bufs {
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    /// `Dynamic`'s G and the roots' z_o and z_c at SA2, never read: the
    /// coupled tenants refuse it first.
    dynamic: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

struct ProbeOutput {
    cas: Cas,
    sa: [Sa; 2],
    spans: [Option<Spans>; 3],
    /// The QD layouts at SA2 and SA3 with the coupled solve.
    coupled: [Option<Spans>; 2],
    block: Option<BlockSpans>,
    bufs: Bufs,
    got: Vec<Got>,
    one_root: Vec<OneRoot>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The bus's extra: the contraction, and whether the plan is the gate's,
/// the one-root point and SA2's calls at W₁, W₂ and W₁ + W₂ alone.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Pass {
    contraction: Contraction,
    gate: bool,
}

impl Pass {
    /// The weight sets the plan runs.
    fn sets(self) -> usize {
        if self.gate { 1 } else { 2 }
    }
}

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

/// h̄, Λ and X down.
fn sums(held: &mut Held<'_>, s: &Shared<Pass>, b: &mut Bufs) -> Result<[Vec<f64>; 3]> {
    let f = s.functional();
    let (mm, q) = (f.n_mo() * f.n_mo(), f.counts.aux);
    Ok([
        download(held, &b.h_bar, mm, &mut b.host)?,
        download(held, &b.lambda, q * mm, &mut b.host)?,
        download(held, &b.x, mm, &mut b.host)?,
    ])
}

/// `qd_lagrangian` at `w` over a point's fields, its outputs and residual;
/// with the extra right-hand side and the start the call takes.
#[allow(
    clippy::too_many_arguments,
    reason = "the point's fields, W and the walk"
)]
#[allow(
    clippy::type_complexity,
    reason = "the extra and the start, as `qd_lagrangian` takes them"
)]
fn qd_at(
    tenants: &mut Tenants<'_>,
    s: &Shared<Pass>,
    manager: &EriManager,
    held: &mut Held<'_>,
    point: (
        [fb_core_gpu::device::Part<'_, f64>; 5],
        (
            &fb_ci::strings::DeviceStringSet<'_>,
            &fb_ci::strings::DeviceStringSet<'_>,
        ),
    ),
    (weights, energies, w): (&[f64], &[f64], &[f64]),
    contraction: Contraction,
    (relaxed, diagonal): (
        &mut fb_mcscf::relaxed_hessian::RelaxedHessian<'_, '_>,
        &[f64],
    ),
    b: &mut Bufs,
    (extra, start): (Option<(&[f64], f64)>, Option<(&[f64], &[f64], &[f64])>),
) -> Result<Call> {
    let f = s.functional();
    let (n, m, q, dim, count) = (weights.len(), f.n_mo(), f.counts.aux, s.dim(), s.count());
    let mm = m * m;
    let ([c, h_ao, h_mo, b_mo, roots], sets) = point;
    let rotating = rotating_pairs(weights).filter(|&r| r).count();
    let (mut inactive, mut z_o, mut z_c, mut theta, mut zeta) = (
        vec![0.0; mm],
        vec![0.0; count],
        vec![0.0; n * dim],
        vec![0.0; rotating],
        vec![0.0; n * (n - 1) / 2],
    );
    let before = relaxed.counts().columns;
    let out = {
        let (host_info, info) = (&mut b.host_info, &mut b.info);
        tenants.qd_lagrangian(
            manager,
            (&s.dims, &s.basis),
            held,
            (c, h_ao, h_mo, b_mo),
            (sets, (roots, Parity::None)),
            (weights, energies, w),
            |gpu, qd, bars, lambda, handoff, host, scratch| {
                water::qd_walk_totals(
                    contraction,
                    gpu,
                    &f,
                    w,
                    qd,
                    bars,
                    lambda,
                    handoff,
                    host,
                    scratch,
                    (host_info, info),
                )
            },
            (relaxed, diagonal, TOLERANCE),
            (
                &mut part_mut(&mut b.h_bar, 0, mm),
                &mut part_mut(&mut b.lambda, 0, q * mm),
                &mut part_mut(&mut b.x, 0, mm),
            ),
            (&mut inactive, &mut z_o, &mut z_c, &mut theta, &mut zeta),
            extra,
            start,
        )?
    };
    let columns = relaxed.counts().columns - before;
    println!(
        "{contraction:?} at {weights:?}: ω {}, mix {:?}, ζ {zeta:?}, max |z^c| {:.3e}, Z-vector \
         {} products at {:.3e}, the gate {:?}",
        out.omega, out.mix, out.multipliers.max_z, out.products, out.residual, out.asymmetry
    );
    let [h_bar, lambda, x] = sums(held, s, b)?;
    let mut mix = out.mix.clone();
    mix.push(out.omega);
    Ok(Call {
        outputs: [mix, zeta, z_o, z_c, theta, h_bar, lambda, x, inactive],
        residual: out.residual,
        asymmetry: out.asymmetry,
        couplings: out.walked,
        products: out.products,
        columns,
    })
}

/// `qd_lagrangian_dynamic`'s refusal on coupled tenants: the call at W₁
/// with `Dynamic` over `b`'s Λ as scratch, refused before it reads it.
#[allow(
    clippy::too_many_arguments,
    reason = "the point's fields, W and the walk"
)]
fn dynamic_refused(
    tenants: &mut Tenants<'_>,
    s: &Shared<Pass>,
    manager: &EriManager,
    held: &mut Held<'_>,
    point: (
        [fb_core_gpu::device::Part<'_, f64>; 5],
        (
            &fb_ci::strings::DeviceStringSet<'_>,
            &fb_ci::strings::DeviceStringSet<'_>,
        ),
    ),
    (weights, energies, w): (&[f64], &[f64], &[f64]),
    contraction: Contraction,
    (relaxed, diagonal): (
        &mut fb_mcscf::relaxed_hessian::RelaxedHessian<'_, '_>,
        &[f64],
    ),
    b: &mut Bufs,
) -> Result<fb_core::error_handling::Error> {
    let f = s.functional();
    let (n, m, q, dim, count) = (weights.len(), f.n_mo(), f.counts.aux, s.dim(), s.count());
    let mm = m * m;
    let ([c, h_ao, h_mo, b_mo, roots], sets) = point;
    let (mut inactive, mut z_o, mut z_c, mut zeta) = (
        vec![0.0; mm],
        vec![0.0; count],
        vec![0.0; n * dim],
        vec![0.0; n * (n - 1) / 2],
    );
    let Bufs {
        h_bar,
        lambda,
        x,
        info,
        host_info,
        dynamic,
        ..
    } = b;
    let dynamic = Dynamic {
        weights: (DynamicWeights::new(3.0)?, energies),
        gradients: part(&*dynamic, 0, count * n),
        z: (
            part(&*dynamic, count * n, count * n),
            part(&*dynamic, 2 * count * n, n * n * dim),
            &[],
        ),
    };
    let got = tenants.qd_lagrangian_dynamic(
        manager,
        (&s.dims, &s.basis),
        held,
        (c, h_ao, h_mo, b_mo),
        (sets, (roots, Parity::None)),
        (weights, energies, w),
        |gpu, qd, bars, lambda, handoff, host, scratch| {
            water::qd_walk_totals(
                contraction,
                gpu,
                &f,
                w,
                qd,
                bars,
                lambda,
                handoff,
                host,
                scratch,
                (host_info, info),
            )
        },
        (relaxed, diagonal, TOLERANCE),
        (
            &mut part_mut(h_bar, 0, mm),
            &mut part_mut(lambda, 0, q * mm),
            &mut part_mut(x, 0, mm),
        ),
        (&mut inactive, &mut z_o, &mut z_c, &mut [], &mut zeta),
        &dynamic,
        None,
        None,
    );
    match got {
        Ok(_) => panic!("{contraction:?}: qd_lagrangian_dynamic on coupled tenants ran"),
        Err(e) => Ok(e),
    }
}

/// One `qd_lagrangian` call's outputs, residual, gate and the walk's
/// couplings C_MN (`M n + N`), its solve's products of H̃ and every
/// product of H̃ it ran (`ResponseCounts::columns`), a probe's among them.
#[derive(Clone)]
struct Call {
    outputs: Outputs,
    residual: f64,
    asymmetry: [f64; 6],
    couplings: Vec<f64>,
    products: usize,
    columns: usize,
}

impl Step<Run<ProbeOutput, Pass>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Pass>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Pass>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Pass>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Pass>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Pass>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q) = (f.n_mo(), f.counts.aux);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let layouts = (&mut device, &mut pinned);
        let cas = Cas::new(s, budget, (&mut *layouts.0, &mut *layouts.1))?;
        let sa = [
            Sa::new(s, budget, (&mut *layouts.0, &mut *layouts.1), &SA2)?,
            Sa::new(s, budget, (&mut *layouts.0, &mut *layouts.1), &SA3)?,
        ];
        let mut spans = Vec::new();
        for roots in [1, 2, 3] {
            let one = water::walks_scratch(s)?;
            let qd = water::qd_walks_scratch(s, roots)?;
            spans.push(Some(Spans::qd(
                &mut *layouts.0,
                &mut *layouts.1,
                &f,
                (&s.alpha, &s.beta),
                (&s.dims, roots),
                (one.0.max(qd.0), one.1.max(qd.1)),
                false,
            )?));
        }
        let mut coupled = Vec::new();
        for roots in [SA2.len(), SA3.len()] {
            let one = water::walks_scratch(s)?;
            let qd = water::qd_walks_scratch(s, roots)?;
            coupled.push(Some(Spans::qd(
                &mut *layouts.0,
                &mut *layouts.1,
                &f,
                (&s.alpha, &s.beta),
                (&s.dims, roots),
                (one.0.max(qd.0), one.1.max(qd.1)),
                true,
            )?));
        }
        let block = BlockSpans::new(&mut device, &mut pinned, (s.count(), SA3.len(), s.dim()), 1);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let spans: [Option<Spans>; 3] = spans.try_into().unwrap_or_else(|_| unreachable!());
        let coupled: [Option<Spans>; 2] = coupled.try_into().unwrap_or_else(|_| unreachable!());
        Ok(ProbeOutput {
            cas,
            sa,
            spans,
            coupled,
            block: Some(block),
            bufs: Bufs {
                h_bar: budget.device(0, m * m),
                lambda: budget.device(0, q * m * m),
                x: budget.device(0, m * m),
                info: budget.device::<i32>(0, 1),
                dynamic: budget.device(0, 2 * (2 * s.count() + 2 * s.dim())),
                host: Some(budget.pinned(0, (q * m * m).max(3 * s.dim()))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
            },
            got: Vec::new(),
            one_root: Vec::new(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Pass>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let mm = m * m;
        let mut tenants: Vec<Tenants<'_>> = out
            .spans
            .iter_mut()
            .map(|sp| sp.take().expect("laid out once").carve(lease))
            .collect();
        let mut coupled: Vec<Tenants<'_>> = out
            .coupled
            .iter_mut()
            .map(|sp| sp.take().expect("laid out once").carve(lease))
            .collect();
        let bufs = &mut out.bufs;
        let mut block = out.block.take().expect("laid out once").carve(lease);

        // One root: Tenants::lagrangian against qd_lagrangian at W = [1].
        let one_root = &mut out.one_root;
        let [one, two, three] = &mut tenants[..] else {
            unreachable!("three layouts")
        };
        out.cas.run(s, manager, held, lease, |held, p| {
            let contraction = s.extra.contraction;
            let (mut inactive, mut z_o, mut z_c) =
                (vec![0.0; mm], vec![0.0; count], vec![0.0; dim]);
            let single_gate = {
                let b = &mut *bufs;
                let (host_info, info) = (&mut b.host_info, &mut b.info);
                one.lagrangian(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (p.c, p.h_ao, p.h_mo, p.b_mo),
                    (p.sets, (p.vector, Parity::None)),
                    |gpu, built, bars, lambda, host, scratch| {
                        water::walk(
                            contraction,
                            gpu,
                            &f,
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
                    (&mut inactive, &mut z_o, &mut z_c),
                )?
                .asymmetry
            };
            let [h_bar, lambda, x] = sums(held, s, bufs)?;
            let single = [inactive, z_o, z_c, h_bar, lambda, x];
            let call = qd_at(
                one,
                s,
                manager,
                held,
                ([p.c, p.h_ao, p.h_mo, p.b_mo, p.vector], p.sets),
                (&[1.0], &[p.energy], &[1.0]),
                contraction,
                (&mut *p.relaxed, &p.diagonal),
                bufs,
                (None, None),
            )?;
            let [_, _, z_o, z_c, _, h_bar, lambda, x, inactive] = call.outputs;
            one_root.push(OneRoot {
                contraction,
                gates: [single_gate, call.asymmetry],
                single,
                qd: [inactive, z_o, z_c, h_bar, lambda, x],
            });
            Ok(())
        })?;

        // The state averages: W₁, W₂ and W₁ + W₂.
        let got = &mut out.got;
        for ((sa, tenants), by_coupled) in (out.sa.iter_mut().zip([two, three]))
            .zip(coupled.iter_mut())
            .take(s.extra.sets())
        {
            sa.run(s, manager, held, lease, |held, p| {
                let n = p.weights.len();
                let w1 = seeded_w(W_SEEDS[0], n, 1.0);
                let w2 = seeded_w(W_SEEDS[1], n, 0.0);
                let w12: Vec<f64> = w1.iter().zip(&w2).map(|(a, b)| a + b).collect();
                let contraction = s.extra.contraction;
                let mut at = Vec::new();
                let mut residuals = [0.0; 3];
                let mut couplings = Vec::new();
                // H̃'s ρ before any probe on it, and W₁'s cold products.
                let (fresh, mut cold_products) = (p.relaxed.rho(), 0);
                for (k, w) in [&w1, &w2, &w12].into_iter().enumerate() {
                    let call = qd_at(
                        tenants,
                        s,
                        manager,
                        held,
                        ([p.c, p.h_ao, p.h_mo, p.b_mo, p.roots], p.sets),
                        (p.weights, &p.energies, w),
                        contraction,
                        (&mut *p.relaxed, &p.diagonal),
                        bufs,
                        (None, None),
                    )?;
                    if k == 0 {
                        cold_products = call.products;
                    }
                    at.push(call.outputs);
                    residuals[k] = call.residual;
                    couplings = call.couplings;
                }
                if s.extra.gate {
                    got.push(Got {
                        name: format!("{contraction:?} at {:?}", p.weights),
                        at: at.try_into().unwrap_or_else(|_| unreachable!()),
                        residuals,
                        states: Vec::new(),
                        fold: None,
                        started: None,
                        coupled: Coupled::default(),
                    });
                    return Ok(());
                }

                // SA3's folded solves at W₂, and s e's λ on the same H̃.
                let (fold, started) = if n == SA3.len() {
                    let e = fd::direction(EXTRA_SEEDS[0], count);
                    let scale = 4.0 * fd::direction(EXTRA_SEEDS[1], 2)[0];
                    let rotating = rotating_pairs(p.weights).filter(|&r| r).count();
                    let before = fb_core::log::warning_count();
                    let mut folds = Vec::new();
                    let zero = vec![0.0; count];
                    for extra in [&e, &zero] {
                        folds.push(qd_at(
                            tenants,
                            s,
                            manager,
                            held,
                            ([p.c, p.h_ao, p.h_mo, p.b_mo, p.roots], p.sets),
                            (p.weights, &p.energies, &w2),
                            contraction,
                            (&mut *p.relaxed, &p.diagonal),
                            bufs,
                            (Some((extra, scale)), None),
                        )?);
                    }
                    let warnings = fb_core::log::warning_count() - before;
                    let se: Vec<f64> = e.iter().map(|e| scale * e).collect();
                    let (mut l_o, mut l_c, mut l_theta) =
                        (vec![0.0; count], vec![0.0; n * dim], vec![0.0; rotating]);
                    let (mut products, mut residuals) = ([0], [0.0]);
                    let (zeros_c, zeros_theta) = (vec![0.0; n * dim], vec![0.0; rotating]);
                    let rho = block.solve(
                        held,
                        &mut *p.relaxed,
                        (&se, &zeros_c, &zeros_theta),
                        &p.diagonal,
                        TOLERANCE,
                        None,
                        None,
                        &mut Lambda {
                            orbital: &mut l_o,
                            ci: &mut l_c,
                            theta: &mut l_theta,
                            products: &mut products,
                            residuals: &mut residuals,
                        },
                    )?;
                    let [zero, folded] = [folds.pop(), folds.pop()].map(|c| c.expect("two"));
                    let held_rho = p.relaxed.rho();

                    // From a start: W₁'s own λ, the folded call's own, and
                    // W₁'s moved by `MOVED` of its norm along W₂'s, the λ of
                    // another right-hand side, as a step's moves it.
                    let cold = multipliers(&at[0]);
                    let mut moved = multipliers(&at[1]);
                    let step = MOVED * norm(&cold) / norm(&moved);
                    for (d, c) in moved.iter_mut().zip(&cold) {
                        *d = c + step * *d;
                    }
                    let own_fold = multipliers(&folded.outputs);
                    let mut calls = Vec::new();
                    for (w, extra, from) in [
                        (&w1, None, &cold),
                        (&w2, Some((&e[..], scale)), &own_fold),
                        (&w1, None, &moved),
                    ] {
                        let (o, rest) = from.split_at(count);
                        let (c, t) = rest.split_at(n * dim);
                        calls.push(qd_at(
                            tenants,
                            s,
                            manager,
                            held,
                            ([p.c, p.h_ao, p.h_mo, p.b_mo, p.roots], p.sets),
                            (p.weights, &p.energies, w),
                            contraction,
                            (&mut *p.relaxed, &p.diagonal),
                            bufs,
                            (extra, Some((o, c, t))),
                        )?);
                    }
                    let [own, own_folded, from_moved] =
                        <[Call; 3]>::try_from(calls).unwrap_or_else(|_| unreachable!());
                    let started = Started {
                        rho: [fresh, held_rho],
                        cold: (cold, cold_products),
                        folded: own_fold,
                        moved,
                        calls: [own, own_folded, from_moved],
                    };
                    (
                        Some(Fold {
                            folded,
                            zero,
                            lambda: [l_o, l_c, l_theta].concat(),
                            residual: residuals[0],
                            rho,
                            warnings,
                        }),
                        Some(started),
                    )
                } else {
                    (None, None)
                };

                // The state form: H_eff = E δ + ½ (C + Cᵀ), its
                // eigenvectors, each state's W and the gate there.
                let (eigenvalues, eigenvectors) = heff(&p.energies, &couplings);
                let mut states = Vec::new();
                let mut gap = 0.0;
                for k in 0..n {
                    let w;
                    (w, gap) = state(&eigenvalues, &eigenvectors, k)?;
                    let call = qd_at(
                        tenants,
                        s,
                        manager,
                        held,
                        ([p.c, p.h_ao, p.h_mo, p.b_mo, p.roots], p.sets),
                        (p.weights, &p.energies, &w),
                        contraction,
                        (&mut *p.relaxed, &p.diagonal),
                        bufs,
                        (None, None),
                    )?;
                    states.push(call.asymmetry);
                }
                println!(
                    "{contraction:?} at {:?}: H_eff's eigenvalues {eigenvalues:?}, gap \
                     {gap:.3e}",
                    p.weights
                );

                // The coupled solve: at SA2 W₁'s call and the folded call at
                // W₂, each by the block solve and by the coupled one on the
                // same H̃, then a start and dynamic weights refused; at SA3
                // the rotating pairs refused.
                let mut by = Coupled::default();
                let point = ([p.c, p.h_ao, p.h_mo, p.b_mo, p.roots], p.sets);
                if n == SA2.len() {
                    let e = fd::direction(EXTRA_SEEDS[0], count);
                    let scale = 4.0 * fd::direction(EXTRA_SEEDS[1], 2)[0];
                    for (name, w, extra) in [
                        ("W₁", &w1, None),
                        ("the folded call at W₂", &w2, Some((&e[..], scale))),
                    ] {
                        let mut calls = Vec::new();
                        for t in [&mut *tenants, &mut *by_coupled] {
                            calls.push(qd_at(
                                t,
                                s,
                                manager,
                                held,
                                point,
                                (p.weights, &p.energies, w),
                                contraction,
                                (&mut *p.relaxed, &p.diagonal),
                                bufs,
                                (extra, None),
                            )?);
                        }
                        let [block_call, coupled_call] =
                            <[Call; 2]>::try_from(calls).unwrap_or_else(|_| unreachable!());
                        by.calls.push((name, block_call, coupled_call));
                    }
                    let cold = multipliers(&at[0]);
                    let (o, rest) = cold.split_at(count);
                    let (c, t) = rest.split_at(n * dim);
                    let refused = qd_at(
                        by_coupled,
                        s,
                        manager,
                        held,
                        point,
                        (p.weights, &p.energies, &w1),
                        contraction,
                        (&mut *p.relaxed, &p.diagonal),
                        bufs,
                        (None, Some((o, c, t))),
                    );
                    let e = refused
                        .err()
                        .expect("a start on coupled tenants is refused");
                    by.refusals.push(("a start", e.kind, e.to_string()));
                    let e = dynamic_refused(
                        by_coupled,
                        s,
                        manager,
                        held,
                        point,
                        (p.weights, &p.energies, &w1),
                        contraction,
                        (&mut *p.relaxed, &p.diagonal),
                        bufs,
                    )?;
                    by.refusals.push(("dynamic weights", e.kind, e.to_string()));
                } else {
                    let refused = qd_at(
                        by_coupled,
                        s,
                        manager,
                        held,
                        point,
                        (p.weights, &p.energies, &w1),
                        contraction,
                        (&mut *p.relaxed, &p.diagonal),
                        bufs,
                        (None, None),
                    );
                    let e = refused.err().expect("SA3 on coupled tenants is refused");
                    by.refusals
                        .push(("SA3's rotating pairs", e.kind, e.to_string()));
                }
                got.push(Got {
                    name: format!("{contraction:?} at {:?}", p.weights),
                    at: at.try_into().unwrap_or_else(|_| unreachable!()),
                    residuals,
                    states,
                    fold,
                    started,
                    coupled: by,
                });
                Ok(())
            })?;
        }
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Pass>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Pass>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What a plan's cases read, on the host: the weight sets it ran, each
/// one's results and the one-root identity's.
struct Found {
    sets: usize,
    got: Vec<Got>,
    one_root: Vec<OneRoot>,
}

impl Found {
    /// `pass`'s plan run and read, the plan and its device memory dropped.
    fn run(pass: Pass) -> Found {
        let plan = water::run(Probe, pass);
        let out = plan.output(Probe);
        Found {
            sets: pass.sets(),
            got: out.got.clone(),
            one_root: out.one_root.clone(),
        }
    }
}

/// The plan at `contraction`, run once for the binary: two SA solves, a
/// one-root point and the contraction's calls are the binary's cost, and
/// every case at `contraction` reads the same outputs.
fn found(contraction: Contraction) -> &'static Found {
    static FOUND: [OnceLock<Found>; 2] = [OnceLock::new(), OnceLock::new()];
    let at = usize::from(contraction == Contraction::Pc);
    FOUND[at].get_or_init(|| {
        let gate = false;
        Found::run(Pass { contraction, gate })
    })
}

/// The largest |a − b| and the scale, the larger of the two's largest.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "the lengths");
    (max_abs_diff(a, b), max_abs(a).max(max_abs(b)))
}

/// The Z-vector's residual (the module's doc) over `plan`'s weight sets.
fn zvectors(plan: &Found) {
    let got = &plan.got;
    assert_eq!(got.len(), plan.sets);
    for g in got {
        for (k, r) in g.residuals.iter().enumerate() {
            assert!(
                *r <= TOLERANCE,
                "{} at W{}: the residual {r:.3e} is past {TOLERANCE:e}",
                g.name,
                k + 1
            );
        }
    }
}

/// Linearity in W (the module's doc) over `plan`'s weight sets.
fn linear(plan: &Found) {
    let got = &plan.got;
    assert_eq!(got.len(), plan.sets);
    for g in got {
        for (k, name) in NAMES.iter().enumerate() {
            let sum: Vec<f64> = g.at[0][k]
                .iter()
                .zip(&g.at[1][k])
                .map(|(a, b)| a + b)
                .collect();
            let (w, scale) = worst(&g.at[2][k], &sum);
            println!(
                "{}: {name} at W₁ + W₂ off the sum by {w:.1e} of {scale:.3e}",
                g.name
            );
            assert!(
                w <= LINEAR * scale.max(f64::MIN_POSITIVE),
                "{}: {name} is not linear in W: off by {w:.3e} of {scale:.3e}",
                g.name
            );
        }
    }
}

/// One root against the single state (the module's doc) on `plan`:
/// every output.
fn one_root(plan: &Found) {
    let one_root = &plan.one_root;
    assert_eq!(one_root.len(), 1);
    let names = ["z^c", "Z", "z", "h̄", "Λ", "X"];
    for o in one_root {
        for (k, name) in names.iter().enumerate() {
            let (w, scale) = worst(&o.single[k], &o.qd[k]);
            println!(
                "{:?}: {name} off the single state's by {w:.1e} of {scale:.3e}",
                o.contraction
            );
            assert!(
                w <= ONE_ROOT * scale,
                "{:?}: {name} misses the single state's by {w:.3e} of {scale:.3e}",
                o.contraction
            );
        }
    }
}

/// The gate at every QD state at `contraction`.
fn gate(contraction: Contraction) {
    let got = &found(contraction).got;
    assert_eq!(got.len(), 2);
    for g in got {
        assert_eq!(g.states.len(), if g.name.contains("0.3") { 3 } else { 2 });
        for (k, worst) in g.states.iter().enumerate() {
            println!("{} state {k}: the gate's blocks {worst:?}", g.name);
            assert!(
                worst.iter().all(|w| *w < 1e-8),
                "{} state {k}: a block past 1e-8: {worst:?}",
                g.name
            );
        }
    }
}

/// At one root, the gate against the single state's on `plan`.
fn one_root_gate(plan: &Found) {
    let one_root = &plan.one_root;
    assert_eq!(one_root.len(), 1);
    for o in one_root {
        let [single, qd] = o.gates;
        let off = single
            .iter()
            .zip(&qd)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "{:?}: the gates {single:?} and {qd:?}, off by {off:.1e}",
            o.contraction
        );
        assert!(
            off <= ONE_ROOT,
            "{:?}: the gates differ by {off:.3e}",
            o.contraction
        );
    }
}

/// SA3's folded solve against the sum of its two (the module's doc) at
/// `contraction`.
fn folded(contraction: Contraction) {
    let got = &found(contraction).got;
    let fold = got.iter().find_map(|g| g.fold.as_ref()).expect("SA3's");
    let none = &got.iter().find(|g| g.fold.is_some()).expect("SA3's").at[1];
    // Z, z and Θ in the outputs' order.
    let (got, sum): (Vec<f64>, Vec<f64>) = (2..5)
        .flat_map(|k| fold.folded.outputs[k].iter().zip(&none[k]))
        .zip(&fold.lambda)
        .map(|((f, n), l)| (*f, n + l))
        .unzip();
    let off = got
        .iter()
        .zip(&sum)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let norm = sum.iter().map(|v| v * v).sum::<f64>().sqrt();
    let bar = 3.0 * TOLERANCE / fold.rho;
    println!(
        "{contraction:?}: the folded (Z, z, Θ) off W₂'s + λ(s e) by {off:.3e} (of ‖·‖ {norm:.3e}), \
         3 t / ρ {bar:.3e} at ρ {:.4e}; residual {:.3e}, gate {:?}",
        fold.rho, fold.folded.residual, fold.folded.asymmetry
    );
    assert!(
        fold.folded.residual <= TOLERANCE && fold.residual <= TOLERANCE,
        "{contraction:?}: the folded solve's residual {:e} or s e's {:e} past the tolerance",
        fold.folded.residual,
        fold.residual
    );
    assert!(
        off <= bar,
        "{contraction:?}: the folded solve is off the sum by {off:e}, past 3 t / ρ {bar:e}"
    );
}

/// SA3's zero extra against no extra (the module's doc) at `contraction`.
fn zero_extra(contraction: Contraction) {
    let got = &found(contraction).got;
    let g = got.iter().find(|g| g.fold.is_some()).expect("SA3's");
    let fold = g.fold.as_ref().expect("SA3's");
    let (none, zero) = (&g.at[1], &fold.zero.outputs);
    // Z, z and Θ: two solves of one system, each to t.
    let off = (2..5)
        .flat_map(|k| zero[k].iter().zip(&none[k]))
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let bar = 2.0 * TOLERANCE / fold.rho;
    println!(
        "{contraction:?}: a zero extra's (Z, z, Θ) off W₂'s by {off:.3e}, 2 t / ρ {bar:.3e}; \
         gates {:?} and {:?}, {} warning(s)",
        fold.zero.asymmetry, fold.folded.asymmetry, fold.warnings
    );
    assert!(
        off <= bar,
        "{contraction:?}: a zero extra's (Z, z, Θ) off W₂'s by {off:e}, past {bar:e}"
    );
    for k in [0, 1, 5, 6, 7, 8] {
        let (w, scale) = worst(&zero[k], &none[k]);
        println!(
            "{contraction:?}: a zero extra's {} off W₂'s by {w:.1e} of {scale:.3e}",
            NAMES[k]
        );
        assert!(
            w <= SUMS * scale,
            "{contraction:?}: a zero extra's {} off W₂'s by {w:e} of {scale:e}",
            NAMES[k]
        );
    }
    assert_eq!(fold.zero.asymmetry, [0.0; 6], "the gate's blocks");
    assert_eq!(fold.folded.asymmetry, [0.0; 6], "the gate's blocks");
    assert_eq!(fold.warnings, 1, "the folded solves' warnings");
}

// The gate runs the gate's plan, PC's one-root point and SA2's calls at
// W₁, W₂ and W₁ + W₂. Each `_pc` case below reads the whole PC plan, and
// its `_sc_and_pc` twin adds SC's, two SA solves and a one-root point
// again with SC's calls; both are the nightly's (`docs/testing.md`, "Slow
// cases").

/// The gate's: at SA2 the Z-vector's residual and linearity in W, and one
/// root against the single state, its outputs and its gate, PC's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc() {
    let (contraction, gate) = (Contraction::Pc, true);
    let plan = Found::run(Pass { contraction, gate });
    zvectors(&plan);
    linear(&plan);
    one_root(&plan);
    one_root_gate(&plan);
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_zvectors_residual_is_under_the_tolerance_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    zvectors(found(Contraction::Pc));
}

/// The QD Z-vector's residual at the water's SA2 and SA3, SC beside PC,
/// SC's plan both SA solves and a one-root point again.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_zvectors_residual_is_under_the_tolerance_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        zvectors(found(contraction));
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_outputs_are_linear_in_w_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    linear(found(Contraction::Pc));
}

/// The plans' outputs linear in W, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_outputs_are_linear_in_w_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        linear(found(contraction));
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_it_is_the_single_state_lagrangian_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    one_root(found(Contraction::Pc));
}

/// The plans at one root against the single-state Lagrangian, its outputs
/// and its gate, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_it_is_the_single_state_lagrangian_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        one_root(found(contraction));
        one_root_gate(found(contraction));
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gate_holds_at_every_qd_state_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    gate(Contraction::Pc);
}

/// The plans' gate at every QD state, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gate_holds_at_every_qd_state_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        gate(contraction);
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_folded_solve_is_the_sum_of_its_two_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    folded(Contraction::Pc);
}

/// The folded solve and the zero extra, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_folded_solve_is_the_sum_of_its_two_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        folded(contraction);
        zero_extra(contraction);
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_zero_extra_is_no_extra_but_the_gate_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    zero_extra(Contraction::Pc);
}

/// PC's; SC's is `at_one_root_it_is_the_single_state_lagrangian_sc_and_pc`'s,
/// over the same plan.
///
/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_the_gate_is_the_single_states() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    one_root_gate(found(Contraction::Pc));
}

/// The coupled solve against the block solve's (the module's doc) at
/// `contraction`.
fn coupled_solve(contraction: Contraction) {
    let got = &found(contraction).got;
    let g = got
        .iter()
        .find(|g| !g.coupled.calls.is_empty())
        .expect("SA2's");
    assert_eq!(g.coupled.calls.len(), 2, "W₁'s and the folded call");
    for (name, block, coupled) in &g.coupled.calls {
        let (lambda_b, lambda_c) = (multipliers(&block.outputs), multipliers(&coupled.outputs));
        let off: Vec<f64> = lambda_c.iter().zip(&lambda_b).map(|(a, b)| a - b).collect();
        println!(
            "{} {name}: the coupled solve {} products at {:.3e}, the block solve {} at {:.3e}; \
             ‖Δλ‖ / ‖λ‖ {:.3e} (not gated); the gate {:?}",
            g.name,
            coupled.products,
            coupled.residual,
            block.products,
            block.residual,
            norm(&off) / norm(&lambda_b),
            coupled.asymmetry
        );
        assert!(
            coupled.residual <= TOLERANCE && block.residual <= TOLERANCE,
            "{} {name}: the coupled solve's residual {:e} or the block's {:e} past {TOLERANCE:e}",
            g.name,
            coupled.residual,
            block.residual
        );
        for k in [0, 1, 5, 6, 7, 8] {
            let (w, scale) = worst(&coupled.outputs[k], &block.outputs[k]);
            println!(
                "{} {name}: {} off the block call's by {w:.1e} of {scale:.3e}",
                g.name, NAMES[k]
            );
            assert!(
                w <= LINEAR * scale.max(f64::MIN_POSITIVE),
                "{} {name}: {} off the block call's by {w:e} of {scale:e}",
                g.name,
                NAMES[k]
            );
        }
    }
}

/// The coupled tenants' refusals (the module's doc) at `contraction`.
fn coupled_refusals(contraction: Contraction) {
    let got = &found(contraction).got;
    let refusals: Vec<_> = got.iter().flat_map(|g| &g.coupled.refusals).collect();
    assert_eq!(refusals.len(), 3, "a start, dynamic weights and SA3");
    for (name, kind, message) in refusals {
        println!("{contraction:?}: {name} on coupled tenants: {message}");
        assert_eq!(*kind, ErrorKind::InvalidConfig, "{name}: {message}");
        assert!(
            message.contains("the coupled solve"),
            "{name}: the refusal names no coupled solve: {message}"
        );
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_coupled_solve_is_the_block_solves_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    coupled_solve(Contraction::Pc);
}

/// The coupled solve against the block solve's, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_coupled_solve_is_the_block_solves_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        coupled_solve(contraction);
        coupled_refusals(contraction);
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_coupled_solve_refuses_a_start_dynamic_weights_and_rotations_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    coupled_refusals(Contraction::Pc);
}

/// SA3's calls from a start (the module's doc) at `contraction`.
fn started(contraction: Contraction) {
    let got = &found(contraction).got;
    let g = got.iter().find(|g| g.started.is_some()).expect("SA3's");
    let (st, fold) = (
        g.started.as_ref().expect("SA3's"),
        g.fold.as_ref().expect("SA3's"),
    );
    println!(
        "{contraction:?}: ρ before the first call {:?}, after {:?}",
        st.rho[0], st.rho[1]
    );
    assert_eq!(st.rho[0], None, "a fresh H̃ holds no ρ");
    assert_eq!(st.rho[1], Some(fold.rho), "the held ρ is the probe's");
    let [own, own_folded, moved] = &st.calls;
    for (name, call, start) in [
        ("W₁", own, &st.cold.0),
        ("the folded call", own_folded, &st.folded),
    ] {
        println!(
            "{contraction:?}: {name} from its own λ: {} products of H̃, {} in the solve, \
             residual {:.3e}",
            call.columns, call.products, call.residual
        );
        assert_eq!(
            (call.columns, call.products),
            (0, 0),
            "{name}: no product of H̃"
        );
        assert!(
            call.residual <= TOLERANCE,
            "{contraction:?}: {name}'s residual {:e} past {TOLERANCE:e}",
            call.residual
        );
        assert!(
            multipliers(&call.outputs) == *start,
            "{contraction:?}: {name}'s λ is not its start"
        );
    }
    let lambda = multipliers(&moved.outputs);
    let off: Vec<f64> = lambda.iter().zip(&st.cold.0).map(|(a, b)| a - b).collect();
    let start: Vec<f64> = st
        .moved
        .iter()
        .zip(&st.cold.0)
        .map(|(a, b)| a - b)
        .collect();
    println!(
        "{contraction:?}: W₁ from λ moved by {:.3e}: {} products of H̃ against the cold call's \
         {}, residual {:.3e}; ‖λ − λ_cold‖ / ‖λ_cold‖ {:.3e}, 2 t / ρ {:.3e} (not gated)",
        norm(&start) / norm(&st.cold.0),
        moved.columns,
        st.cold.1,
        moved.residual,
        norm(&off) / norm(&st.cold.0),
        2.0 * TOLERANCE / fold.rho
    );
    assert!(
        moved.residual <= TOLERANCE,
        "{contraction:?}: the moved start's residual {:e} past {TOLERANCE:e}",
        moved.residual
    );
    assert!(
        moved.columns < st.cold.1,
        "{contraction:?}: the moved start took {} products of H̃, the cold call {}",
        moved.columns,
        st.cold.1
    );
}

/// Slow (`docs/testing.md`, "Slow cases"): the whole plan's;
/// `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_start_takes_no_product_from_its_own_lambda_and_fewer_moved_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    started(Contraction::Pc);
}

/// The calls from a start, SC beside PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_start_takes_no_product_from_its_own_lambda_and_fewer_moved_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        started(contraction);
    }
}
