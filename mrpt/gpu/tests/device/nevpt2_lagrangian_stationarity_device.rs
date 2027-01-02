//! The single-state NEVPT2 Lagrangian's stationarity (tier 4,
//! `docs/nevpt2_gradient.md`, "The single-state Lagrangian" and "The
//! bars"), SC and PC, on `common::water`'s point: `casscf_fock.json`'s
//! water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), at its converged one-root
//! CASSCF's orbitals with the correlated core and the virtuals mixed by
//! fixed rotations and then canonicalized over f at the root's γ, as the
//! step's are, all-electron. Not `n2_ccpvdz_cas44_casscf_df`: that case
//! commits no C, h_AO or AO B, so E(h, B, c) cannot be built on it.
//!
//! ```text
//! L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩        g_ci = 2 (H₀ − E) c
//! ```
//!
//! The multipliers (Z, z) and z^c are `lagrangian::Tenants::lagrangian`'s
//! at the point, then held; [`water::Moved`] rebuilds every term at a moved
//! point. L is stationary, so its derivative vanishes along
//!
//! - **the orbitals**, C → C exp(t κ), κ a random antisymmetric matrix of
//!   unit Frobenius norm over every pair, the redundant ones included
//!   (seed `TAKEN.directions[0]`);
//! - **the CI**, c → (c + t d) / ‖c + t d‖, d a random singlet direction
//!   orthogonal to c, unit (seed `TAKEN.directions[1]`).
//!
//! **The check** (`the_lagrangian_is_stationary_along_the_orbitals_and_the_ci_sc_and_pc`):
//! the committed five-point difference of L along each direction
//! (`tests/data/nevpt2_lagrangian_stationarity_device_fd.json`, the
//! generator below) at or under 1e-7 of the source's norm ‖(b_o, b_c)‖,
//! b_o = g + pack(A) and b_c = Q (y + y^c) from the run's own A and y: the
//! Z-vector's 1e-10 through the difference. The guard is L and E_corr at
//! the point, within 1e-9 hartree of the stored ones: the CI's 1e-12
//! residual enters the energies quadratically, and the rest is the GPU
//! sums' order, about 1e-13 of E_cas.
//!
//! **The step** (`writes_the_difference_references`): h = 2⁻¹². Each L is
//! rounded to about 1e-14 of its 76 hartree, so the difference to about
//! 1.5 · 1e-12 / h ≈ 6e-9 at worst; E_cas's difference, exactly 0 in
//! arithmetic, came out under 1e-10, the rounding seen. The truncation, h⁴ / 30
//! times L's fifth derivative, is small along the orbitals, but along the
//! CI SC's and PC's ratios of norms and metric eigenvalues sit near a pole
//! a few 1e-3 away: SC's difference along the CI was 1.6e-5 at 2⁻⁸ and
//! 5.8e-8 at 2⁻¹⁰, the h⁴ law, so 2⁻¹² puts it near 2e-10. PC is walked at
//! `water::PC_FLOOR`, 1e-5, which drops its metrics' near-null modes at
//! every point. Every difference is then an order or more under the bar,
//! 1e-7 ‖b‖ ≈ 1.5e-8. Each term's difference is stored beside L's for a
//! reader to see which one moved.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Moved, Multipliers, Run, Shared, TOLERANCE, Terms,
};
use common::{fd, rotated, singlet};
use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::download_at;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::lagrangian::Spans;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

const TEST: &str = "nevpt2_lagrangian_stationarity_device";
/// The step and the directions' seeds the reference was taken at: the
/// orbitals' κ, then the CI's d.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 0,
    directions: [35_080, 35_081],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// L and E_corr at the point against the stored ones, hartree.
const GUARD: f64 = 1e-9;

const CONTRACTIONS: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

/// One contraction's results.
struct Got {
    key: &'static str,
    /// L's terms at the point.
    base: Terms,
    /// ‖(b_o, b_c)‖.
    norm: f64,
    /// Under the generator, L's terms at −2h, −h, h and 2h along each
    /// direction.
    stencil: Vec<[[f64; 6]; 4]>,
}

/// The probe's own buffers on gpu0.
struct Bufs {
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

struct ProbeOutput {
    cas: Cas,
    moved: Moved,
    spans: Option<Spans>,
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

/// d: `seed`'s singlet direction orthogonal to `c`, unit.
fn ci_direction(s: &Shared<Step_>, seed: u64, c: &[f64]) -> Vec<f64> {
    let mut d = singlet(&s.alpha, &s.beta, &fd::direction(seed, c.len()));
    let along: f64 = d.iter().zip(c).map(|(d, c)| d * c).sum();
    for (d, c) in d.iter_mut().zip(c) {
        *d -= along * c;
    }
    let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
    d.into_iter().map(|x| x / norm).collect()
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
        let (m, q) = (f.n_mo(), f.counts.aux);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = Spans::new(
            &mut device,
            &mut pinned,
            &f,
            (&s.alpha, &s.beta),
            (&s.dims, 1),
            water::walks_scratch(s)?,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            cas,
            moved: Moved::new(s, budget)?,
            spans: Some(spans),
            bufs: Bufs {
                h_bar: budget.device(0, m * m),
                lambda: budget.device(0, q * m * m),
                x: budget.device(0, m * m),
                info: budget.device::<i32>(0, 1),
                host: Some(budget.pinned(0, (q * m * m).max(s.dim()))),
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
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let mm = m * m;
        let count = s.count();
        let pairs = Pairs::new(m, s.water.n_core, s.water.n_act)?;
        let mut tenants = out.spans.take().expect("laid out once").carve(lease);
        let (bufs, got, moved) = (&mut out.bufs, &mut out.got, &mut out.moved);
        out.cas.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            let c0 = p.host_c.to_vec();
            let vector = download(held, &p.vector, dim, &mut bufs.host)?;
            for (contraction, key) in CONTRACTIONS {
                let mut held_ = [vec![0.0; mm], vec![0.0; count], vec![0.0; dim]];
                {
                    let b = &mut *bufs;
                    let [inactive, z_o, z_c] = &mut held_;
                    let (host_info, info) = (&mut b.host_info, &mut b.info);
                    tenants.lagrangian(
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
                        (inactive, z_o, z_c),
                    )?;
                }

                // ‖(b_o, b_c)‖ from the run's A and y.
                let a = download(held, &tenants.downstream.a(), mm, &mut bufs.host)?;
                let y = download(held, &tenants.downstream.y(), dim, &mut bufs.host)?;
                let mut b_o = p.gradient.clone();
                for qq in 0..m {
                    for pp in qq + 1..m {
                        if let Some(at) = pairs.position(pp, qq) {
                            b_o[at] += a[pp + m * qq];
                        }
                    }
                }
                let along: f64 = y.iter().zip(&vector).map(|(y, c)| y * c).sum();
                let norm = (b_o.iter().map(|v| v * v).sum::<f64>()
                    + y.iter()
                        .zip(&vector)
                        .map(|(y, c)| (y - along * c).powi(2))
                        .sum::<f64>())
                .sqrt();

                let [zc, z_o, z_c] = &held_;
                let mult = Multipliers { z_o, z_c, zc };
                let base = moved.lagrangian(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    contraction,
                    (&c0, &vector),
                    &mult,
                )?;
                println!(
                    "{key}: L {:.12}, terms {:?}, ‖b‖ {norm:.3e}",
                    base.all()[0],
                    base.all()
                );
                let mut stencil = Vec::new();
                if let Some(h) = s.extra {
                    let k = kappa(TAKEN.directions[0], m);
                    let d = ci_direction(s, TAKEN.directions[1], &vector);
                    let mut along_k = [[0.0; 6]; 4];
                    let mut along_d = [[0.0; 6]; 4];
                    for (slot, o) in [-2.0, -1.0, 1.0, 2.0].into_iter().enumerate() {
                        let t = o * h;
                        let c = rotated(&c0, n, m, &k, t);
                        along_k[slot] = moved
                            .lagrangian(
                                s,
                                manager,
                                held,
                                &mut p,
                                &b_rows,
                                contraction,
                                (&c, &vector),
                                &mult,
                            )?
                            .all();
                        let v: Vec<f64> = vector.iter().zip(&d).map(|(c, d)| c + t * d).collect();
                        let size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                        let v: Vec<f64> = v.into_iter().map(|x| x / size).collect();
                        along_d[slot] = moved
                            .lagrangian(
                                s,
                                manager,
                                held,
                                &mut p,
                                &b_rows,
                                contraction,
                                (&c0, &v),
                                &mult,
                            )?
                            .all();
                    }
                    stencil = vec![along_k, along_d];
                }
                got.push(Got {
                    key,
                    base,
                    norm,
                    stencil,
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

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_lagrangian_is_stationary_along_the_orbitals_and_the_ci_sc_and_pc() {
    let plan = water::run(Probe, None);
    let got = &plan.output(Probe).got;
    assert_eq!(got.len(), CONTRACTIONS.len());
    for g in got {
        let reference = fd::read(TEST, &TAKEN, g.key);
        let all = g.base.all();
        let moved = fd::guard(TEST, &reference, &[all[0], all[2]], GUARD);
        println!(
            "{}: L and E_corr moved by {moved:.1e} since the reference",
            g.key
        );
        let bar = STATIONARY * g.norm;
        for (name, diff) in ["the orbitals", "the CI"].iter().zip(&reference.difference) {
            println!(
                "{}: dL along {name} {:.3e} (bar {bar:.3e}); terms {:?}",
                g.key,
                diff[0],
                &diff[1..]
            );
            assert!(
                diff[0].abs() <= bar,
                "{}: L moves along {name} by {:.3e}, past {bar:.3e}",
                g.key,
                diff[0]
            );
        }
    }
}

/// The generator: L's terms at ±h and ±2h along each direction, their
/// five-point differences, and L and E_corr at the point, the guard.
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
        let all = g.base.all();
        cases.insert(
            g.key.to_owned(),
            fd::Case {
                value: vec![all[0], all[2]],
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
