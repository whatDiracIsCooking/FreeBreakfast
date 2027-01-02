//! The dynamically weighted QD-NEVPT2 Lagrangian's stationarity with the
//! weights moving with the roots (tier 4, `docs/nevpt2_gradient.md`,
//! "Dynamic weights" and "The bars"), SC and PC, on `common::water`'s
//! state-averaged point converged at its own dynamic weights
//! ([`Sa::dynamic`]): `casscf_fock.json`'s water, cc-pVDZ /
//! cc-pVDZ-JKFIT, CAS(4,4), all-electron, three roots at β = 3 Eh⁻¹, the
//! weights w(E) of the roots' energies there, every pair rotating; then the
//! core and the virtuals canonicalized over f^SA. Not a skew H₂CO: no H₂CO
//! fixture carries the orbitals, h_AO and B the functional needs.
//!
//! ```text
//! L(x) = E[W] + Z · g_SA(w) + Σ_r 2 w_r z_r · (H − E_r) c_r
//!        + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA(w)⟩,
//!        w = w(E(x))
//! ```
//!
//! W is the fixed-weight test's seeded symmetric W of trace 1 (seed
//! `TAKEN.seed`), signed over the roots so that each root's largest
//! component is positive. The multipliers (Z, z, Θ, ζ) and z^c are
//! `lagrangian::Tenants::qd_lagrangian_dynamic`'s at the point, its
//! `Dynamic` term the roots' orbital gradients G
//! ([`water::QdMoved::cas_gradient`] at each root's mix e_r) and their
//! Z-vectors by `fb_mcscf::dynamic_response` to 1e-10, then held;
//! [`water::QdMoved::lagrangian_dynamic`] rebuilds every term at a moved
//! point, the roots' energies E_r at C′ first and every weight read at
//! w(E_r). L is then stationary, the weights' derivative through E taken
//! by the mix's q and u, so its derivative vanishes along the orbitals,
//! C → C exp(t κ), κ a random antisymmetric matrix of unit Frobenius norm
//! over every pair (seed `TAKEN.directions[0]`). The CI and the root
//! pairs move E_r at second order only, so along them the weights stand
//! still at first order and the fixed-weight test's checks cover them.
//!
//! **The check** (`the_dynamic_qd_lagrangian_is_stationary_with_the_weights_moving_sc_and_pc`):
//! the committed five-point difference of L along κ
//! (`tests/data/nevpt2_qd_lagrangian_dynamic_stationarity_device_fd.json`,
//! the generator below) at or under 1e-7 of the source's norm ‖(b_o, b_c,
//! b_Θ)‖ from the run's own right-hand sides: b_o = g^v + Σ ζ_sr g^(sr) +
//! pack(A), the CAS part by [`water::QdMoved::cas_gradient`] at the mix v
//! = ρ + q + u, the solve's orbital rows with q and u in them; b_c,r =
//! Q ȳ_r and b_Θ,sr = τ_sr = c_s · ȳ_r − c_r · ȳ_s, from the tenants' ȳ.
//! **The control**: the same difference with
//! `Tenants::qd_lagrangian`'s fixed-weight multipliers, q and u dropped,
//! more than 100 times the bar, so the check sees the weights' term. The
//! guard is L and E[W] at the point, within [`GUARD`] of the stored ones,
//! as the fixed-weight test's: the SA solve stops anywhere under its
//! ‖g_SA‖ of 1e-8, and E[W] moves at first order with the orbitals.
//!
//! **The step** (`writes_the_difference_references`): h = 2⁻¹², the
//! fixed-weight test's, and its rounding and truncation with it, about
//! 6e-9 and 2e-10 along the orbitals; w(E) is smooth in E at β = 3, its
//! derivatives of order β^k. PC is walked at `water::SA_PC_FLOOR`; the
//! generator asserts each root's eight dropped counts the same at every
//! point of the stencil as at the point. Each term's difference is stored
//! beside L's for a reader to see which one moved.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, QdMoved, QdMultipliers, QdTerms, Run, SA_PC_FLOOR, Sa,
    Shared, TOLERANCE,
};
use common::{fd, rotated};
use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::download_at;
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};
use fb_mrpt::nevpt2::lagrangian::Spans;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

const TEST: &str = "nevpt2_qd_lagrangian_dynamic_stationarity_device";
/// The step and the seeds the reference was taken at: W's, then κ's (the
/// second, the fixed-weight test's CI seed, unused here).
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 35_330,
    directions: [35_331, 35_332],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// The control's derivative is at least this many bars.
const CONTROL: f64 = 100.0;
/// L and E[W] at the point against the stored ones, hartree.
const GUARD: f64 = 1e-7;
/// The dynamic weights' β, Eh⁻¹, and the roots.
const BETA: f64 = 3.0;
const ROOTS: usize = 3;
const CONTRACTIONS: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

/// L's terms, L first ([`QdTerms::all`]).
type All = [f64; 7];

/// One contraction's results.
struct Got {
    key: String,
    /// L's terms at the point, the dynamic multipliers'.
    base: QdTerms,
    /// ‖(b_o, b_c, b_Θ)‖.
    norm: f64,
    /// Under the generator, L's terms at −2h, −h, h and 2h along κ, the
    /// dynamic multipliers' then the fixed ones'.
    stencil: Vec<[All; 4]>,
    /// PC's dropped counts at the point, then at every point of every
    /// stencil; empty for SC.
    dropped: Vec<Vec<usize>>,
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
    spans: Option<(Spans, dynamic_response::Spans)>,
    bufs: Bufs,
    got: Vec<Got>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The bus's extra: the stencil's step, under the generator.
type Step_ = Option<f64>;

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

/// `w` over the roots as they come, `w` being over each root signed so
/// that its largest component is positive: W_rs σ_r σ_s.
fn signed_w(w: &[f64], roots: &[f64], dim: usize) -> Vec<f64> {
    let n = roots.len() / dim;
    let sign: Vec<f64> = roots
        .chunks(dim)
        .map(|c| {
            c.iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b })
                .signum()
        })
        .collect();
    (0..n * n)
        .map(|k| w[k] * sign[k % n] * sign[k / n])
        .collect()
}

/// κ: `seed`'s antisymmetric `m × m`, column-major, of unit Frobenius norm.
fn kappa(seed: u64, m: usize) -> Vec<f64> {
    let v = fd::direction(seed, m * m);
    let mut k = vec![0.0; m * m];
    for q in 0..m {
        for p in q + 1..m {
            k[p + m * q] = v[p + m * q];
            k[q + m * p] = -v[p + m * q];
        }
    }
    let norm = k.iter().map(|x| x * x).sum::<f64>().sqrt();
    k.into_iter().map(|x| x / norm).collect()
}

impl Step<Run<ProbeOutput, Step_>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Step_>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Step_>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Step_>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Step_>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Step_>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let nr = ROOTS;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0 / 3.0; ROOTS])?
            .dynamic(DynamicWeights::new(BETA)?);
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
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            moved: QdMoved::new(s, budget, nr, SA_PC_FLOOR)?,
            spans: Some((spans, roots)),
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
            got: Vec::new(),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Step_>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let mm = m * m;
        let pairs = Pairs::new(m, s.water.n_core, s.water.n_act)?;
        let dynamic = DynamicWeights::new(BETA)?;
        let (spans, roots_spans) = out.spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let mut solves = roots_spans.carve(lease);
        let (bufs, got, moved) = (&mut out.bufs, &mut out.got, &mut out.moved);
        out.sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            let nr = p.weights.len();
            let weights = p.weights.to_vec();
            let energies = p.energies.clone();
            let c0 = p.host_c.to_vec();
            let roots = download(held, &p.roots, nr * dim, &mut bufs.host)?;
            let w = signed_w(&seeded_w(TAKEN.seed, nr), &roots, dim);
            let rho: Vec<f64> = (0..nr).map(|r| w[r + nr * r]).collect();
            let rotating = rotating_pairs(&weights).filter(|&r| r).count();
            println!("the point's weights {weights:?}, energies {energies:?}");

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

            for (contraction, key) in CONTRACTIONS {
                let key = format!("sa{nr}_{key}");
                // The fixed-weight multipliers, the control's, then the
                // dynamic ones, whose A and ȳ the source's norm reads.
                let mut held_multipliers = Vec::with_capacity(2);
                let mut mix = Vec::new();
                for is_dynamic in [false, true] {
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
                    if is_dynamic {
                        let got = tenants.qd_lagrangian_dynamic(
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
                                weights: (dynamic, &energies),
                                gradients: part(&b.gradients, 0, count * nr),
                                z: (
                                    part(&b.z_o, 0, count * nr),
                                    part(&b.z_c, 0, nr * nr * dim),
                                    &root_theta,
                                ),
                            },
                            None,
                            None,
                        )?;
                        println!(
                            "{key}: mix {:?}, q {:?}, u {:?}, residual {:.1e}",
                            got.mix, got.q, got.u, got.residual
                        );
                        mix = got.mix;
                    } else {
                        tenants.qd_lagrangian(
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
                            None,
                            None,
                        )?;
                    }
                    held_multipliers.push((zc, z_o, z_c, theta, zeta));
                }

                // ‖(b_o, b_c, b_Θ)‖ from the dynamic run's mix, A and ȳ.
                let zeta = &held_multipliers[1].4;
                let a = download(held, &tenants.downstream.a(), mm, &mut bufs.host)?;
                let y = download(held, &tenants.downstream.y(), nr * dim, &mut bufs.host)?;
                let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
                let root = |r: usize| &roots[r * dim..(r + 1) * dim];
                let bar = |r: usize| &y[r * dim..(r + 1) * dim];
                let mut squares = 0.0;
                for r in 0..nr {
                    let mut b_c = bar(r).to_vec();
                    for s_ in 0..nr {
                        let along = dot(root(s_), bar(r));
                        for (b, c) in b_c.iter_mut().zip(root(s_)) {
                            *b -= along * c;
                        }
                    }
                    squares += dot(&b_c, &b_c);
                }
                let mut rotates = rotating_pairs(&weights);
                for r in 0..nr {
                    for s_ in r + 1..nr {
                        if rotates.next() == Some(true) {
                            let tau = dot(root(s_), bar(r)) - dot(root(r), bar(s_));
                            squares += tau * tau;
                        }
                    }
                }
                let mut b_o = moved.cas_gradient(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    (&c0, &roots),
                    (&mix, zeta),
                )?;
                for qq in 0..m {
                    for pp in qq + 1..m {
                        if let Some(at) = pairs.position(pp, qq) {
                            b_o[at] += a[pp + m * qq];
                        }
                    }
                }
                let norm = (squares + dot(&b_o, &b_o)).sqrt();

                let mults: Vec<QdMultipliers<'_>> = held_multipliers
                    .iter()
                    .map(|(zc, z_o, z_c, theta, zeta)| QdMultipliers {
                        z_o,
                        z_c,
                        zc,
                        theta,
                        zeta,
                    })
                    .collect();
                let (base, dropped) = moved.lagrangian_dynamic(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    contraction,
                    (&c0, &roots),
                    &w,
                    &mults[1],
                    dynamic,
                )?;
                println!(
                    "{key}: L {:.12}, terms {:?}, ‖b‖ {norm:.3e}, ρ {rho:?}, dropped {dropped:?}",
                    base.all()[0],
                    base.all()
                );
                let mut stencil = Vec::new();
                let mut counts = vec![dropped];
                if let Some(h) = s.extra {
                    let k = kappa(TAKEN.directions[0], m);
                    for mult in [&mults[1], &mults[0]] {
                        let mut at = [[0.0; 7]; 4];
                        for (slot, o) in [-2.0, -1.0, 1.0, 2.0].into_iter().enumerate() {
                            let c = rotated(&c0, s.dims.n_ao, m, &k, o * h);
                            let (terms, dropped) = moved.lagrangian_dynamic(
                                s,
                                manager,
                                held,
                                &mut p,
                                &b_rows,
                                contraction,
                                (&c, &roots),
                                &w,
                                mult,
                                dynamic,
                            )?;
                            at[slot] = terms.all();
                            counts.push(dropped);
                        }
                        stencil.push(at);
                    }
                }
                got.push(Got {
                    key,
                    base,
                    norm,
                    stencil,
                    dropped: counts,
                });
            }
            Ok(())
        })
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Step_>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Step_>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Slow: `nevpt2_qd_lagrangian_stationarity_device.rs`'s
/// `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc` is its
/// fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_qd_lagrangian_is_stationary_with_the_weights_moving_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(Probe, None);
    let got = &plan.output(Probe).got;
    assert_eq!(got.len(), CONTRACTIONS.len());
    for g in got {
        let reference = fd::read(TEST, &TAKEN, &g.key);
        let moved = fd::guard(TEST, &reference, &[g.base.all()[0], g.base.energy()], GUARD);
        println!(
            "{}: L and E[W] moved by {moved:.1e} since the reference",
            g.key
        );
        let [stationary, control] = &reference.difference[..] else {
            panic!("{}: the reference's two differences", g.key);
        };
        let bar = STATIONARY * g.norm;
        println!(
            "{}: dL along κ {:.3e}, with the fixed-weight multipliers {:.3e} (bar {bar:.3e}); \
             terms {:?}",
            g.key,
            stationary[0],
            control[0],
            &stationary[1..]
        );
        assert!(
            stationary[0].abs() <= bar,
            "{}: L moves along κ by {:.3e}, past {bar:.3e}",
            g.key,
            stationary[0]
        );
        assert!(
            control[0].abs() > CONTROL * bar,
            "{}: with q and u dropped L moves by only {:.3e}, under {CONTROL} bars",
            g.key,
            control[0]
        );
    }
}

/// The generator: L's terms at ±h and ±2h along κ, the dynamic
/// multipliers' and the fixed ones', their five-point differences, and L
/// and E[W] at the point, the guard; PC's dropped counts asserted the
/// point's at every point of the stencil.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let h = TAKEN.h;
    let plan = water::run(Probe, Some(h));
    let mut cases = BTreeMap::new();
    for g in &plan.output(Probe).got {
        for (k, counts) in g.dropped.iter().enumerate() {
            assert_eq!(
                counts, &g.dropped[0],
                "{}: PC's dropped counts at stencil point {k} differ from the point's",
                g.key
            );
        }
        let difference = g
            .stencil
            .iter()
            .map(|e| {
                FIRST_5.accumulate(h, |k| match k {
                    -2 => e[0],
                    -1 => e[1],
                    1 => e[2],
                    _ => e[3],
                })
            })
            .collect();
        cases.insert(
            g.key.clone(),
            fd::Case {
                value: vec![g.base.all()[0], g.base.energy()],
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
