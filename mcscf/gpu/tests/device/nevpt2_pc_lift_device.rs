//! `fb_mcscf::nevpt2::pc_lift`'s Schur lift on GPU 0 (tier 4;
//! `docs/nevpt2_hessian.md`, "PC") at `hcn_sto3g`'s reference point: the
//! one-root DF-CASSCF CAS(4,4) at the golden's `active` [5, 6, 7, 8] (the
//! π pair and its π*), all-electron, converged in the test by
//! `common::reference_point` from its committed start, in its gauge. HCN
//! is linear, and PC's Sir metric has two null modes by symmetry
//! (`classes[].pc_dropped_modes`; `cpp-final:test/gtest/df_pc_nevpt2_hessian_gpu.cpp`'s
//! `NearbyBranchSwitchIsRefused` names Sir), which a CI direction that
//! breaks the axial symmetry lifts at second order.
//!
//! Each class with a solve is walked at the point at the Hessian's floor,
//! 1e-10 (`class_energy_walk`, its report on), and lifted along two unit
//! singlet directions u ⊥ c, the path `c(t) = cos t c + sin t u`:
//!
//! - **a totally symmetric one** (`the_symmetric_direction_lifts_nothing`),
//!   `u ∝ P Σ h_pq E_pq c`, h the point's active `h1eff`, which commutes with
//!   the molecule's symmetry: every class's lift is 0 within
//!   [`SYMMETRIC`], 1e-10 of S's largest eigenvalue (Sir's measured
//!   1.0e-12, Sr's and Si's under 1e-14);
//! - **a symmetry-breaking one** (`a_breaking_direction_lifts_sirs_null_modes`),
//!   `u ∝ P Σ y_rs E_rs Σ x_pq E_pq c`, x and y fixed random symmetric
//!   matrices, which mix the π pair's x and y: Sir's two null modes lift,
//!   at least [`LIFTED`] of S's largest (measured 2.9e-2, t* 8.3e-5 along
//!   the unit u), and nothing else does. A one-body singlet direction,
//!   `P Σ x_pq E_pq c` alone, lifted nothing here (4e-17): the null modes'
//!   functions on it stay in the span of the kept ones'. The lift is held
//!   to the null block's own rise: S's eigenvalues at `c(±t)` from the
//!   class walk at the moved RDMs, the `null`-th smallest's mean over the
//!   two signs against `½ t² ℓ` within [`RISE`] of it, at `t` = [`STEP`]
//!   (measured 1.8e-6). The mean cancels the odd orders, so the
//!   truncation is O(t²) of ℓ, and the rounding is `ε √d σ_max / (½ t²
//!   ℓ)`, both under 1e-6 here; the bar is a hundred times that.
//!
//! **Backend independence.** The point is in the helper's gauge; the
//! directions are built on the host from the point's own `h1eff` and a
//! fixed seed, and their RDMs by `trans_rdm3`, so no eigensolver's phase
//! reaches them. A lift is an eigenvalue of L, invariant to the gauge of
//! V_n and U, and every check is made within the run: nothing committed.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::builders;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::pc_adjoint::{Held as Base, adjoint_scratch, class_energy_walk};
use fb_mcscf::nevpt2::pc_lift::{Lift, class_lift, lift_scratch};
use fb_mcscf::nevpt2::sc::{Class, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

use crate::common;

use common::fd;
use common::reference_point::{GAUGE, Golden};
use common::water::{self, BATCH, Cas, EriS, Run, Sa, Shared};

/// The golden.
const CASE: &str = "hcn_sto3g";
/// The Hessian's conditioning floor (`[hessian] pc_floor`'s default).
const FLOOR: f64 = 1e-10;
/// The classes with a solve.
const CLASSES: [Class; 7] = [
    Class::Sr,
    Class::Si,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
];
/// A lift along the symmetric direction, of S's largest eigenvalue.
const SYMMETRIC: f64 = 1e-10;
/// Sir's least lift along the breaking direction, of S's largest
/// eigenvalue: far above [`SYMMETRIC`].
const LIFTED: f64 = 1e-6;
/// The null block's rise against `½ t² ℓ`, relative.
const RISE: f64 = 1e-4;
/// The path's step for the rise.
const STEP: f64 = 1e-3;
/// The breaking direction's seed.
const SEED: u64 = 40_410;

/// The two directions, and what each saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    Symmetric,
    Breaking,
}

/// What the probe saw: each path's lift per class, Sir's σ_max, and
/// along the breaking path Sir's null block's mean rise at ±[`STEP`].
#[derive(Default)]
struct Got {
    lifts: Vec<(Path, Class, Lift)>,
    dropped: Vec<(Class, usize)>,
    sir_max: f64,
    rise: f64,
}

struct Bufs {
    arrays: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    /// The bars' ten device fields and Λ.
    bars: Vec<DeviceBuf<f64>>,
    lambda: DeviceBuf<f64>,
    /// trans_rdm3's dm1, dm2 and dm3.
    rdms: [DeviceBuf<f64>; 3],
    /// The path's first and second derivatives' dm1, dm2 and dm3.
    path: [DeviceBuf<f64>; 6],
    /// A bra and a ket.
    vectors: [DeviceBuf<f64>; 2],
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

struct ProbeOutput {
    sa: Sa,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

fn download(
    held: &mut Held<'_>,
    from: &impl DeviceSlice<f64>,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let e = held
        .gpu(0)
        .stream()
        .download(e, &part(from, 0, len))?
        .sync()?;
    let got = e[..len].to_vec();
    *end = Some(e);
    Ok(got)
}

fn upload(
    held: &mut Held<'_>,
    from: &[f64],
    to: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let mut e = end.take().expect("the host end is home");
    e[..from.len()].copy_from_slice(from);
    let e = held
        .gpu(0)
        .stream()
        .upload(&mut part_mut(to, 0, from.len()), e)?
        .sync()?;
    *end = Some(e);
    Ok(())
}

/// `Σ_pq x_pq E_pq c` over the strings' replacement lists, `x` row-major
/// `n × n`, `E_pq` the sum of its two spins'.
fn excited(sets: (&StringSet, &StringSet), n: usize, x: &[f64], c: &[f64]) -> Vec<f64> {
    let (alpha, beta) = sets;
    let nb = beta.count();
    let mut out = vec![0.0; c.len()];
    for ia in 0..alpha.count() {
        for ib in 0..nb {
            let value = c[ia * nb + ib];
            for r in alpha.replacements(ia) {
                let to = r.target as usize * nb + ib;
                out[to] += x[usize::from(r.p) * n + usize::from(r.q)] * f64::from(r.sign) * value;
            }
            for r in beta.replacements(ib) {
                let to = ia * nb + r.target as usize;
                out[to] += x[usize::from(r.p) * n + usize::from(r.q)] * f64::from(r.sign) * value;
            }
        }
    }
    out
}

/// `v` projected off the unit `c` and normalized.
fn unit_off(v: &[f64], c: &[f64]) -> Vec<f64> {
    let along: f64 = v.iter().zip(c).map(|(a, b)| a * b).sum();
    let off: Vec<f64> = v.iter().zip(c).map(|(a, b)| a - along * b).collect();
    let norm = off.iter().map(|x| x * x).sum::<f64>().sqrt();
    off.into_iter().map(|x| x / norm).collect()
}

/// The `n × n` random symmetric matrix of `seed`, row-major.
fn breaking(n: usize, seed: u64) -> Vec<f64> {
    let r = fd::direction(seed, n * n);
    let mut x = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            x[p * n + q] = r[p * n + q] + r[q * n + p];
        }
    }
    x
}

/// Γ(bra, ket)'s dm1, dm2 and dm3 by `trans_rdm3`, on the host.
fn transition(
    held: &mut Held<'_>,
    sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    (bra, ket): (&[f64], &[f64]),
    (vectors, rdms): (&mut [DeviceBuf<f64>; 2], &mut [DeviceBuf<f64>; 3]),
    scratch: &mut DeviceBuf<f64>,
    host: &mut Option<PinnedBuf<f64>>,
) -> Result<[Vec<f64>; 3]> {
    let dim = bra.len();
    let [b, k] = vectors;
    upload(held, bra, b, host)?;
    upload(held, ket, k, host)?;
    let [dm1, dm2, dm3] = rdms;
    trans_rdm3(
        held.gpu(0),
        sets,
        (&part(b, 0, dim), &part(k, 0, dim)),
        (Parity::None, Parity::None),
        (dm1, dm2, dm3),
        scratch,
    )?;
    Ok([
        download(held, dm1, dm1.len(), host)?,
        download(held, dm2, dm2.len(), host)?,
        download(held, dm3, dm3.len(), host)?,
    ])
}

/// `class`'s walk at `at` at [`FLOOR`], its report on: its V, σ and U.
#[allow(clippy::type_complexity, reason = "the walk's tenants")]
fn walk(
    held: &mut Held<'_>,
    (class, counts): (Class, &Counts),
    (blocks, at): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (bars, lambda): (&mut [DeviceBuf<f64>], &mut DeviceBuf<f64>),
    (host, host_info): (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
    scratch: &mut DeviceBuf<f64>,
    info: &mut DeviceBuf<i32>,
) -> Result<Base> {
    let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = bars else {
        unreachable!("ten bars")
    };
    let (mut e_core, mut e_virt) = (vec![0.0; counts.core], vec![0.0; counts.virt]);
    let mut bars = EnergyBars {
        h1e: part_mut(h1e, 0, h1e.len()),
        h2e: part_mut(h2e, 0, h2e.len()),
        h1e_v_sr: part_mut(sr, 0, sr.len()),
        h1e_v_si: part_mut(si, 0, si.len()),
        h1e_v_sir: part_mut(sir, 0, sir.len()),
        dm1: part_mut(dm1, 0, dm1.len()),
        dm2: part_mut(dm2, 0, dm2.len()),
        dm3: part_mut(dm3, 0, dm3.len()),
        f3ca: part_mut(f3ca, 0, f3ca.len()),
        f3ac: part_mut(f3ac, 0, f3ac.len()),
        e_core: &mut e_core,
        e_virt: &mut e_virt,
    };
    let len = lambda.len();
    let (_, base) = class_energy_walk(
        held.gpu(0),
        class,
        counts,
        blocks,
        at,
        (BATCH, FLOOR),
        None,
        &mut bars,
        (&mut part_mut(lambda, 0, len), 0),
        (None, true),
        (host, host_info),
        scratch,
        info,
    )?;
    Ok(base)
}

impl Step<Run<ProbeOutput, Golden>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Golden>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Golden>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Golden>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Golden>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Golden>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let c = &f.counts;
        let (n, m, q, dim) = (c.act, f.n_mo(), c.aux, s.dim());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.water.c.clone())
            .gauged(GAUGE);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let (bd, bp) = f.builders_scratch(dim)?;
        let (mut scratch, mut host) = (
            bd.max(rdm3_scratch_len(n, dim, dim, Parity::None)),
            bp.max(n.pow(6)),
        );
        for class in CLASSES {
            let (ad, ap) = adjoint_scratch(class, c, BATCH, s.lwork)?;
            let (ld, lp) = lift_scratch(class, c, s.lwork)?;
            scratch = scratch.max(ad).max(ld);
            host = host.max(ap).max(lp);
        }
        let dev = |len: usize| budget.device::<f64>(0, len.max(1));
        let (n2, n4, n6) = (n * n, n.pow(4), n.pow(6));
        let bar_lens = [
            n2,
            n4,
            c.virt * n,
            n * c.core,
            c.virt * c.core,
            n2,
            n4,
            n6,
            n6,
            n6,
        ];
        Ok(ProbeOutput {
            sa,
            bufs: Bufs {
                arrays: dev(f.arrays_len()),
                scratch: dev(scratch),
                info: budget.device::<i32>(0, 1),
                bars: bar_lens.into_iter().map(dev).collect(),
                lambda: dev(q * m * m),
                rdms: [n2, n4, n6].map(dev),
                path: [n2, n4, n6, n2, n4, n6].map(dev),
                vectors: [dim, dim].map(dev),
                host: Some(budget.pinned(0, host.max(dim))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
            },
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Golden>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let counts = f.counts;
        let (n, dim) = (counts.act, s.dim());
        let ProbeOutput { sa, bufs, got } = out;
        let Bufs {
            arrays,
            scratch,
            info,
            bars,
            lambda,
            rdms,
            path,
            vectors,
            host,
            host_info,
        } = bufs;
        sa.run(s, manager, held, lease, |held, p| {
            let c = download(held, &p.roots, dim, host)?;
            let built = builders(
                held.gpu(0),
                &f,
                (p.h_mo, p.b_mo),
                p.sets,
                (&part(&p.roots, 0, dim), Parity::None),
                arrays,
                host,
                scratch,
            )?;
            let inputs = built.inputs();
            let blocks = built.blocks();
            let h1e = download(held, &inputs.h1e, n * n, host)?;

            let bases: Vec<_> = CLASSES
                .iter()
                .map(|&class| {
                    walk(
                        held,
                        (class, &counts),
                        (&blocks, &inputs),
                        (bars, lambda),
                        (host, host_info),
                        scratch,
                        info,
                    )
                })
                .collect::<Result<_>>()?;
            for (&class, base) in CLASSES.iter().zip(&bases) {
                got.dropped
                    .push((class, base.sigma.len() - base.lambda.len()));
            }
            let sir = CLASSES.iter().position(|&k| k == Class::Sir).unwrap_or(0);
            got.sir_max = *bases[sir].sigma.last().expect("Sir's σ");

            let base_rdms = transition(held, p.sets, (&c, &c), (vectors, rdms), scratch, host)?;
            let sets = (&s.alpha, &s.beta);
            let symmetric = excited(sets, n, &h1e, &c);
            let breaking = excited(
                sets,
                n,
                &breaking(n, SEED + 1),
                &excited(sets, n, &breaking(n, SEED), &c),
            );
            let paths = [
                (Path::Symmetric, unit_off(&symmetric, &c)),
                (Path::Breaking, unit_off(&breaking, &c)),
            ];
            for (which, u) in paths {
                // Γ′ = Γ(c, u) + Γ(u, c), Γ″ = 2 Γ(u, u) − 2 |u|² Γ(c, c).
                let norm2: f64 = u.iter().map(|x| x * x).sum();
                let cu = transition(held, p.sets, (&c, &u), (vectors, rdms), scratch, host)?;
                let uc = transition(held, p.sets, (&u, &c), (vectors, rdms), scratch, host)?;
                let uu = transition(held, p.sets, (&u, &u), (vectors, rdms), scratch, host)?;
                for k in 0..3 {
                    let first: Vec<f64> = cu[k].iter().zip(&uc[k]).map(|(a, b)| a + b).collect();
                    let second: Vec<f64> = (uu[k].iter().zip(&base_rdms[k]))
                        .map(|(a, b)| 2.0 * a - 2.0 * norm2 * b)
                        .collect();
                    upload(held, &first, &mut path[k], host)?;
                    upload(held, &second, &mut path[3 + k], host)?;
                }
                for (&class, base) in CLASSES.iter().zip(&bases) {
                    let along = |j: usize| {
                        let lens = [n * n, n.pow(4), n.pow(6)];
                        (
                            part(&path[3 * j], 0, lens[0]),
                            part(&path[3 * j + 1], 0, lens[1]),
                            part(&path[3 * j + 2], 0, lens[2]),
                        )
                    };
                    let lift = class_lift(
                        held.gpu(0),
                        class,
                        &counts,
                        &inputs,
                        (along(0), along(1)),
                        (base, FLOOR),
                        (host, host_info),
                        scratch,
                        info,
                    )?;
                    println!(
                        "{which:?} {class:?}: {} null of {} dropped, lift {:.3e}, t* {:.3e}",
                        lift.null,
                        base.sigma.len() - base.lambda.len(),
                        lift.lift,
                        lift.step
                    );
                    got.lifts.push((which, class, lift));
                }
                if which != Path::Breaking {
                    continue;
                }
                // Sir's null block at c(±t), from the class walk there.
                let null = got
                    .lifts
                    .iter()
                    .find(|(w, k, _)| *w == which && *k == Class::Sir)
                    .map_or(0, |(_, _, l)| l.null);
                let mut rise = 0.0;
                for t in [STEP, -STEP] {
                    let moved: Vec<f64> = c
                        .iter()
                        .zip(&u)
                        .map(|(a, b)| t.cos() * a + t.sin() * b)
                        .collect();
                    let at = transition(
                        held,
                        p.sets,
                        (&moved, &moved),
                        (vectors, rdms),
                        scratch,
                        host,
                    )?;
                    for (k, values) in at.iter().enumerate() {
                        upload(held, values, &mut path[k], host)?;
                    }
                    let lens = [n * n, n.pow(4), n.pow(6)];
                    let moved_inputs = EnergyInputs {
                        dm1: part(&path[0], 0, lens[0]),
                        dm2: part(&path[1], 0, lens[1]),
                        dm3: part(&path[2], 0, lens[2]),
                        ..inputs
                    };
                    let there = walk(
                        held,
                        (Class::Sir, &counts),
                        (&blocks, &moved_inputs),
                        (bars, lambda),
                        (host, host_info),
                        scratch,
                        info,
                    )?;
                    rise += 0.5 * there.sigma[null - 1];
                }
                got.rise = rise;
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Golden>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Golden>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The point, its walks and the lifts.
fn run() -> fb_core_gpu::flow::Plan<Run<ProbeOutput, Golden>> {
    let (golden, point) = Golden::load(CASE);
    let basis = golden.basis.clone();
    water::run_on(point, (&basis, "cc-pvdz-jkfit"), Probe, golden)
}

fn lifts(got: &Got, which: Path) -> impl Iterator<Item = (Class, Lift)> + '_ {
    (got.lifts.iter())
        .filter(move |(w, _, _)| *w == which)
        .map(|&(_, k, l)| (k, l))
}

/// The symmetric direction (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_symmetric_direction_lifts_nothing() {
    let plan = run();
    let got = &plan.output(Probe).got;
    assert_eq!(lifts(got, Path::Symmetric).count(), CLASSES.len());
    for (class, lift) in lifts(got, Path::Symmetric) {
        assert!(
            lift.lift.abs() <= SYMMETRIC,
            "{class:?} lifts {:e} along the symmetric direction",
            lift.lift
        );
    }
}

/// The breaking direction (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_breaking_direction_lifts_sirs_null_modes() {
    let plan = run();
    let got = &plan.output(Probe).got;
    println!("dropped at the floor: {:?}", got.dropped);
    let (_, sir) = lifts(got, Path::Breaking)
        .find(|(k, _)| *k == Class::Sir)
        .expect("Sir's lift");
    assert_eq!(sir.null, 2, "Sir's two null modes by symmetry");
    assert!(
        sir.lift >= LIFTED && sir.step.is_finite(),
        "Sir lifts {:e}, t* {:e}",
        sir.lift,
        sir.step
    );
    let predicted = 0.5 * STEP * STEP * sir.lift * got.sir_max;
    let off = (got.rise - predicted).abs() / predicted;
    println!(
        "Sir's null block at ±{STEP:e}: {:.6e} against ½ t² ℓ {predicted:.6e}, off {off:.1e}",
        got.rise
    );
    assert!(off <= RISE, "the null block rises {off:e} off ½ t² ℓ");
}
