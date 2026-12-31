//! The QD-NEVPT2 Lagrangian's stationarity (tier 4,
//! `docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian" and
//! "The bars"), SC and PC, on `common::water`'s state-averaged point
//! (`Sa`): `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4),
//! all-electron, an SA-CASSCF converged in the test from the mixed
//! orbitals, then the core and the virtuals canonicalized over f^SA. It
//! runs at SA2 (0.5, 0.5), whose pair is a ζ pair, and SA3 (0.5, 0.3,
//! 0.2), whose pairs all rotate. Not `h6_631g_sa2` or
//! `h2co_ccpvdz_sa2_weighted`: their fixtures carry no orbitals, CI, h_AO
//! or B, so E[W] cannot be built on them.
//!
//! ```text
//! L = E[W] + Z · g_SA + Σ_r 2 w_r z_r · (H − E_r) c_r
//!     + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩
//! ```
//!
//! W is a seeded symmetric W of trace 1 (seed `TAKEN.seed`) over the
//! roots each signed so that its largest component is positive, so L does
//! not hang on the signs a solve hands back. The
//! multipliers (Z, z, Θ, ζ) and z^c are
//! `lagrangian::Tenants::qd_lagrangian`'s at the point, then held;
//! [`water::QdMoved`] rebuilds every term at a moved point. L is
//! stationary, so its derivative vanishes along
//!
//! - **the orbitals**, C → C exp(t κ), κ a random antisymmetric matrix of
//!   unit Frobenius norm over every pair, the redundant ones included
//!   (seed `TAKEN.directions[0]`);
//! - **each root's CI**, c_r → (c_r + t d_r) / ‖c_r + t d_r‖, d_r a random
//!   singlet direction orthogonal to every root, unit (seed
//!   `TAKEN.directions[1] + r`), the other roots held;
//! - **each root pair's rotation**, c_r → cos t c_r + sin t c_s, c_s →
//!   cos t c_s − sin t c_r, r < s: at first order the issue's c_r + θ c_s,
//!   c_s − θ c_r, and the roots kept orthonormal at every point.
//!
//! **The check** (`the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc`):
//! the committed five-point difference of L along each direction
//! (`tests/data/nevpt2_qd_lagrangian_stationarity_device_fd.json`, the
//! generator below) at or under 1e-7 of the source's norm ‖(b_o, b_c,
//! b_Θ)‖ from the run's own right-hand sides: b_o = g^ρ + Σ ζ_sr g^(sr) +
//! pack(A), the CAS part by [`water::QdMoved::cas_gradient`] and A the
//! tenants'; b_c,r = Q ȳ_r and b_Θ,sr = τ_sr = c_s · ȳ_r − c_r · ȳ_s on the
//! rotating pairs, from the tenants' ȳ + y^c. The guard is L and E[W] at
//! the point, within [`GUARD`] of the stored ones: SA3's solve stops at a
//! point anywhere under its ‖g_SA‖ of 1e-8, between 1e-9 and 3e-9, and
//! E[W] at a W off the weights moves at first order with the orbitals
//! (‖b_o‖ about 0.2), 2.6e-9 between two runs.
//!
//! **The step** (`writes_the_difference_references`): h = 2⁻¹²,
//! `nevpt2_lagrangian_stationarity_device.rs`'s.
//! Each L is rounded to about 1e-14 of its 76 hartree, so the difference to
//! about 1.5 · 1e-12 / h ≈ 6e-9 at worst. The truncation, h⁴ / 30 times
//! L's fifth derivative, is `nevpt2_lagrangian_stationarity_device.rs`'s along the orbitals and the CI: SC's CI
//! difference fell as h⁴ from 1.6e-5 at 2⁻⁸ to 5.8e-8 at 2⁻¹⁰ there, so
//! about 2e-10 at 2⁻¹². Along a pair's rotation every term is a
//! trigonometric polynomial in t of low order over the roots, the same
//! functional of the vectors as along the CI. PC is walked at
//! `water::SA_PC_FLOOR`, 2e-2, not `water::PC_FLOOR`: at 1e-5 a step of
//! 2⁻¹¹ along SA3's root 2's CI lifts a Sir mode over the floor, and no
//! floor at these points is an order clear of the next mode (its doc). The
//! generator asserts each root's eight dropped counts the same at every
//! point of every stencil as at the point. Each term's difference is stored beside L's for a reader to see
//! which one moved.
//!
//! PC's case (`_pc`) is the gate's; the `_sc_and_pc` case runs SC beside
//! it, both SA solves again, and is the nightly's
//! (`docs/testing.md`, "Slow cases").

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, QdMoved, QdMultipliers, QdTerms, Run, SA_PC_FLOOR, Sa,
    Shared, TOLERANCE,
};
use common::{fd, rotated, singlet};
use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::download_at;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::lagrangian::Spans;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

const TEST: &str = "nevpt2_qd_lagrangian_stationarity_device";
/// The step and the seeds the reference was taken at: W's, then the
/// orbitals' κ and the first root's CI direction d_0 (root r's at
/// `directions[1] + r`).
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 35_330,
    directions: [35_331, 35_332],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// L and E[W] at the point against the stored ones, hartree: the SA
/// solve's stopping point through E[W]'s first order (the module's doc).
const GUARD: f64 = 1e-7;

/// The two state averages.
const SA2: [f64; 2] = [0.5, 0.5];
const SA3: [f64; 3] = [0.5, 0.3, 0.2];
static CONTRACTIONS: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

/// L's terms, L first ([`QdTerms::all`]).
type All = [f64; 7];

/// One weight set's and contraction's results.
struct Got {
    key: String,
    /// The directions' names, the stencil's order.
    names: Vec<String>,
    /// L's terms at the point.
    base: QdTerms,
    /// ‖(b_o, b_c, b_Θ)‖.
    norm: f64,
    /// Under the generator, L's terms at −2h, −h, h and 2h along each
    /// direction.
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
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

struct ProbeOutput {
    sa: [Sa; 2],
    moved: [QdMoved; 2],
    spans: [Option<Spans>; 2],
    bufs: Bufs,
    got: Vec<Got>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The bus's extra: the stencil's step, under the generator, and the
/// contractions the probe runs, of [`CONTRACTIONS`].
type Step_ = (Option<f64>, &'static [(Contraction, &'static str)]);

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
/// that its largest component is positive: W_rs σ_r σ_s, so E[W] and L do
/// not hang on the signs the solve's run hands back.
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
pub(crate) fn kappa(seed: u64, m: usize) -> Vec<f64> {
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

/// d: `seed`'s singlet direction orthogonal to every root of `roots`
/// (side by side, `dim` each), unit.
pub(crate) fn ci_direction<E>(s: &Shared<E>, seed: u64, roots: &[f64], dim: usize) -> Vec<f64> {
    let mut d = singlet(&s.alpha, &s.beta, &fd::direction(seed, dim));
    for c in roots.chunks(dim) {
        let along: f64 = d.iter().zip(c).map(|(d, c)| d * c).sum();
        for (d, c) in d.iter_mut().zip(c) {
            *d -= along * c;
        }
    }
    let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
    d.into_iter().map(|x| x / norm).collect()
}

/// One moved point: the orbitals and the roots.
pub(crate) enum Along {
    Orbitals(Vec<f64>),
    Ci(usize, Vec<f64>),
    Pair(usize, usize),
}

impl Along {
    /// The orbitals and the roots at `t` along the direction from `(c0,
    /// roots)`.
    pub(crate) fn at<E>(
        &self,
        s: &Shared<E>,
        (c0, roots): (&[f64], &[f64]),
        t: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let (n, m, dim) = (s.dims.n_ao, s.water.n_mo, s.dim());
        match self {
            Self::Orbitals(k) => (rotated(c0, n, m, k, t), roots.to_vec()),
            Self::Ci(r, d) => {
                let mut moved = roots.to_vec();
                let v = &mut moved[r * dim..(r + 1) * dim];
                for (v, d) in v.iter_mut().zip(d) {
                    *v += t * d;
                }
                let size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                for v in v.iter_mut() {
                    *v /= size;
                }
                (c0.to_vec(), moved)
            }
            Self::Pair(r, s_) => {
                let mut moved = roots.to_vec();
                let (cos, sin) = (t.cos(), t.sin());
                for k in 0..dim {
                    let (cr, cs) = (roots[r * dim + k], roots[s_ * dim + k]);
                    moved[r * dim + k] = cos * cr + sin * cs;
                    moved[s_ * dim + k] = cos * cs - sin * cr;
                }
                (c0.to_vec(), moved)
            }
        }
    }

    pub(crate) fn name(&self) -> String {
        match self {
            Self::Orbitals(_) => "the orbitals".to_owned(),
            Self::Ci(r, _) => format!("root {r}'s CI"),
            Self::Pair(r, s) => format!("the pair ({r}, {s})"),
        }
    }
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
        let sa = [
            Sa::new(s, budget, (&mut device, &mut pinned), &SA2)?,
            Sa::new(s, budget, (&mut device, &mut pinned), &SA3)?,
        ];
        let mut spans = Vec::new();
        for roots in [SA2.len(), SA3.len()] {
            let one = water::walks_scratch(s)?;
            let qd = water::qd_walks_scratch(s, roots)?;
            spans.push(Some(Spans::qd(
                &mut device,
                &mut pinned,
                &f,
                (&s.alpha, &s.beta),
                (&s.dims, roots),
                (one.0.max(qd.0), one.1.max(qd.1)),
                false,
            )?));
        }
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            moved: [
                QdMoved::new(s, budget, SA2.len(), SA_PC_FLOOR)?,
                QdMoved::new(s, budget, SA3.len(), SA_PC_FLOOR)?,
            ],
            spans: spans.try_into().unwrap_or_else(|_| unreachable!()),
            bufs: Bufs {
                h_bar: budget.device(0, m * m),
                lambda: budget.device(0, q * m * m),
                x: budget.device(0, m * m),
                info: budget.device::<i32>(0, 1),
                host: Some(budget.pinned(0, (q * m * m).max(3 * s.dim()))),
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
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        for ((sa, spans), moved) in out.sa.iter_mut().zip(&mut out.spans).zip(&mut out.moved) {
            let mut tenants = spans.take().expect("laid out once").carve(lease);
            sa.run(s, manager, held, lease, |held, mut p| {
                let (b_rows, _) = manager.b_whole()?;
                let nr = p.weights.len();
                let weights = p.weights.to_vec();
                let c0 = p.host_c.to_vec();
                let roots = download(held, &p.roots, nr * dim, &mut bufs.host)?;
                let w = signed_w(&seeded_w(TAKEN.seed, nr), &roots, dim);
                let mix: Vec<f64> = (0..nr).map(|r| w[r + nr * r]).collect();
                let rotating = rotating_pairs(&weights).filter(|&r| r).count();
                for &(contraction, key) in s.extra.1 {
                    let key = format!("sa{nr}_{key}");
                    let (mut zc, mut z_o, mut z_c, mut theta, mut zeta) = (
                        vec![0.0; mm],
                        vec![0.0; count],
                        vec![0.0; nr * dim],
                        vec![0.0; rotating],
                        vec![0.0; nr * (nr - 1) / 2],
                    );
                    {
                        let b = &mut *bufs;
                        let (host_info, info) = (&mut b.host_info, &mut b.info);
                        tenants.qd_lagrangian(
                            manager,
                            (&s.dims, &s.basis),
                            held,
                            (p.c, p.h_ao, p.h_mo, p.b_mo),
                            (p.sets, (p.roots, Parity::None)),
                            (&weights, &p.energies, &w),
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
                            },
                            (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                            (
                                &mut part_mut(&mut b.h_bar, 0, mm),
                                &mut part_mut(&mut b.lambda, 0, q * mm),
                                &mut part_mut(&mut b.x, 0, mm),
                            ),
                            (&mut zc, &mut z_o, &mut z_c, &mut theta, &mut zeta),
                            None,
                            None,
                        )?;
                    }

                    // ‖(b_o, b_c, b_Θ)‖ from the run's A and ȳ.
                    let a = download(held, &tenants.a(), mm, &mut bufs.host)?;
                    let y = download(held, &tenants.y(), nr * dim, &mut bufs.host)?;
                    let dot =
                        |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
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
                        (&mix, &zeta),
                    )?;
                    for qq in 0..m {
                        for pp in qq + 1..m {
                            if let Some(at) = pairs.position(pp, qq) {
                                b_o[at] += a[pp + m * qq];
                            }
                        }
                    }
                    let norm = (squares + dot(&b_o, &b_o)).sqrt();

                    let mult = QdMultipliers {
                        z_o: &z_o,
                        z_c: &z_c,
                        zc: &zc,
                        theta: &theta,
                        zeta: &zeta,
                    };
                    let (base, dropped) = moved.lagrangian(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        contraction,
                        (&c0, &roots),
                        &w,
                        &mult,
                    )?;
                    println!(
                        "{key}: L {:.12}, terms {:?}, ‖b‖ {norm:.3e}, ζ {zeta:?}, Θ {theta:?}, \
                         dropped {dropped:?}",
                        base.all()[0],
                        base.all()
                    );
                    let mut directions = vec![Along::Orbitals(kappa(TAKEN.directions[0], m))];
                    for r in 0..nr {
                        let seed = TAKEN.directions[1] + r as u64;
                        directions.push(Along::Ci(r, ci_direction(s, seed, &roots, dim)));
                    }
                    for r in 0..nr {
                        for s_ in r + 1..nr {
                            directions.push(Along::Pair(r, s_));
                        }
                    }
                    let mut stencil = Vec::new();
                    let mut counts = vec![dropped];
                    if let Some(h) = s.extra.0 {
                        for along in &directions {
                            let mut at = [[0.0; 7]; 4];
                            for (slot, o) in [-2.0, -1.0, 1.0, 2.0].into_iter().enumerate() {
                                let (c, v) = along.at(s, (&c0, &roots), o * h);
                                let (terms, dropped) = moved.lagrangian(
                                    s,
                                    manager,
                                    held,
                                    &mut p,
                                    &b_rows,
                                    contraction,
                                    (&c, &v),
                                    &w,
                                    &mult,
                                )?;
                                at[slot] = terms.all();
                                counts.push(dropped);
                            }
                            stencil.push(at);
                        }
                    }
                    got.push(Got {
                        key,
                        names: directions.iter().map(Along::name).collect(),
                        base,
                        norm,
                        stencil,
                        dropped: counts,
                    });
                }
                Ok(())
            })?;
        }
        Ok(())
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The checks over `contractions`' run (the module's doc).
fn stationary(contractions: &'static [(Contraction, &'static str)]) {
    let plan = water::run(Probe, (None, contractions));
    let got = &plan.output(Probe).got;
    assert_eq!(got.len(), contractions.len() * 2);
    for g in got {
        let reference = fd::read(TEST, &TAKEN, &g.key);
        let moved = fd::guard(TEST, &reference, &[g.base.all()[0], g.base.energy()], GUARD);
        println!(
            "{}: L and E[W] moved by {moved:.1e} since the reference",
            g.key
        );
        assert_eq!(
            reference.difference.len(),
            g.names.len(),
            "{}: the directions",
            g.key
        );
        let bar = STATIONARY * g.norm;
        for (name, diff) in g.names.iter().zip(&reference.difference) {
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

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc() {
    stationary(&CONTRACTIONS[1..]);
}

/// SC beside PC, the nightly's: both SA solves again and every
/// check at both; the PC case above is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    stationary(&CONTRACTIONS);
}

/// The generator: L's terms at ±h and ±2h along each direction, their
/// five-point differences, and L and E[W] at the point, the guard; PC's
/// dropped counts asserted the point's at every point of every stencil.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let h = TAKEN.h;
    let plan = water::run(Probe, (Some(h), &CONTRACTIONS));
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
