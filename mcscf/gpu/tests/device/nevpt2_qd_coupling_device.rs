//! The QD-NEVPT2 interstate coupling's numerator h_PQ (tier 4,
//! `docs/nevpt2_gradient.md`, "The coupling" and "The bars"), SC and PC,
//! on `common::water`'s state-averaged point (`Sa`) at SA3 of equal
//! weights (1/3 each), so every pair of roots is a ζ pair and none
//! rotates: `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4),
//! all-electron, the SA-CASSCF converged in the test from the mixed
//! orbitals, the core and the virtuals canonicalized over f^SA. Not
//! `h2co_skew_ccpvdz_sa3`: its fixtures carry no orbitals, CI, h_AO or B,
//! so E[W] cannot be built on them.
//!
//! R is H_eff's eigenvectors from the QD energy at the point
//! (`nevpt2::state::Tenants::quasi_degenerate`, the contraction's own, PC
//! at its floor 0), each root first signed so that its largest component
//! is positive and each column of R then likewise, so W^PQ does not hang
//! on the signs the SA solve's run hands back; [`nac::pair`] at each pair
//! (P, Q) of the three states, P < Q, gives W^PQ, of trace 0, and
//! [`nac::numerator`] the multipliers
//! (Z, z, ζ) and z^c at the point, then held. [`water::QdMoved`] rebuilds
//! every term of
//!
//! ```text
//! L = E[W^PQ] + Z · g_SA + Σ_r 2 w_r z_r · (H − E_r) c_r
//!     + Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩
//! ```
//!
//! at a moved point, Σ_M ρ_M E_M's core cancelling at tr W = 0.
//!
//! **The stationarity**
//! (`h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc`):
//! the committed five-point difference of L
//! (`tests/data/nevpt2_qd_coupling_device_fd.json`, the generator below)
//! along the orbitals (C → C exp(t κ), κ a random unit antisymmetric matrix
//! over every pair, seed `TAKEN.directions[0]`), each root's CI ((c_r + t
//! d_r) / ‖c_r + t d_r‖, d_r a random unit singlet direction orthogonal to
//! every root, seed `TAKEN.directions[1] + r`) and each root pair's
//! rotation (cos t, sin t), at or under 1e-7 of the source's norm ‖(b_o,
//! b_c)‖: b_o = g^ρ + Σ ζ_sr g^(sr) + pack(A), the CAS part by
//! [`water::QdMoved::cas_gradient`] less its value at zero RDMs (the core
//! off at ω = 0), A the tenants'; b_c,r = Q ȳ_r from the tenants' ȳ + y^c.
//! The point is taken at ‖g_SA‖ under `water`'s 1e-8
//! (`water::SA_CONV_TOL_GRAD`), which SA3 at equal weights reaches since
//! the solve leaves its trust radius at a trial within the energy's noise.
//! L carries Z · g_SA, so it is stationary at whatever
//! g_SA the solve stops at. The guard is L and E[W^PQ] at the point within
//! [`GUARD`] of the stored ones: the SA solve stops anywhere under its
//! tolerance, moving E[W] at first order through ‖b_o‖. Here L and E[W^PQ]
//! are themselves about 1e-8 (R_Pᵀ H_eff R_Q vanishes at the point), and
//! moved by up to 5.4e-8 between a release and a debug run at 1e-8, the
//! SA solve's stopping point through the orbital term, so 2e-7; the guard
//! is against a gross change, the differences are the check.
//!
//! **The step** (`writes_the_difference_references`): h = 2⁻¹²,
//! `nevpt2_qd_lagrangian_stationarity_device.rs`'s, whose analysis holds here: L is the same functional of the orbitals and
//! the roots at another fixed W, the difference's rounding about 6e-9 at
//! worst and its truncation about 2e-10. PC is walked at
//! `water::SA_PC_FLOOR`, 2e-2, with each root's eight dropped counts
//! asserted the point's at every point of every stencil.
//!
//! **One code path**, in the same test at the same point: at P = Q = 0
//! [`nac::pair`]'s W is `lagrangian::state`'s at 1e-10, and
//! [`nac::numerator`] there leaves the outputs `Tenants::qd_lagrangian`
//! leaves at the state's W before its Z-vector, z^c, ζ and the sums h̄, Λ
//! and X, each at 1e-10 of its norm. The Z-vector's (Z, z) of the two
//! calls are not compared with each other: each solve stops anywhere
//! under its tolerance, so two agree only to that stop through H̃'s
//! conditioning (1.2–1.8e-8 relative once `rdm3_adjoint`'s sums took
//! their order from a schedule). Each is checked against its own
//! equations instead: its unreduced residual, from a coupled product of
//! the solve's own, at or under the solve's stopping tolerance,
//! [`Pair::tolerance`]'s, `[casscf] response_tolerance`'s 1e-10 at P = Q.
//!
//! PC's case (`_pc`) is the gate's; the `_sc_and_pc` case runs SC beside
//! it, the point's SA solve again, and is the nightly's
//! (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, fast_tests, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::integrals::mo_blocks_least;
use fb_mcscf::nevpt2::lagrangian::{Spans, Tenants, state};
use fb_mcscf::nevpt2::nac::{self, Pair};
use fb_mcscf::nevpt2::state::{self as qd_state, QdResults, Reference, Results};
use fb_mcscf::orbital_pairs::Pairs;

use crate::common;

use common::water::{
    self, Cas, Contraction, EriS, QdMoved, QdMultipliers, QdTerms, Run, SA_PC_FLOOR, Sa, SaPoint,
    Shared, TOLERANCE,
};
use common::{fd, rotated, singlet};

const TEST: &str = "nevpt2_qd_coupling_device";
/// The step and the seeds the reference was taken at: no random W (0),
/// then the orbitals' κ and the first root's CI direction d_0 (root r's at
/// `directions[1] + r`).
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 0,
    directions: [33_321, 33_322],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// L and E[W^PQ] at the point against the stored ones, hartree: the SA
/// solve's stopping point through E[W]'s first order
/// (`nevpt2_qd_lagrangian_stationarity_device.rs`'s).
const GUARD: f64 = 2e-7;
/// h_PP's W and its outputs left before the Z-vector against the state
/// form's, of each one's norm.
const SAME: f64 = 1e-10;

/// SA3 at equal weights.
const SA3: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
/// The coupled QD states, bra and ket: every pair.
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
/// The QD state h_PP is taken at.
const STATE: usize = 0;
static CONTRACTIONS: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

/// L's terms, L first ([`QdTerms::all`]).
type All = [f64; 7];

/// One contraction's results.
struct Got {
    key: String,
    /// The directions' names, the stencil's order.
    names: Vec<String>,
    /// L's terms at the point.
    base: QdTerms,
    /// ‖(b_o, b_c)‖.
    norm: f64,
    /// Under the generator, L's terms at −2h, −h, h and 2h along each
    /// direction.
    stencil: Vec<[All; 4]>,
    /// PC's dropped counts at the point, then at every point of every
    /// stencil; empty for SC.
    dropped: Vec<Vec<usize>>,
    /// h_PP's largest relative difference from the state form's, over the
    /// outputs left before the Z-vector, and W^PP's from the state's W.
    same: (f64, f64),
    /// h_PP's Z-vector's unreduced residual and the state form's, each
    /// against its own equations, and the solves' stopping tolerance,
    /// [`Pair::tolerance`]'s at P = Q.
    residuals: ([f64; 2], f64),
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
    sa: Sa,
    moved: QdMoved,
    spans: Option<Spans>,
    /// The QD energy's tenants, SC's then PC's.
    energy: [Option<qd_state::Spans>; 2],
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
    let end = held
        .gpu(0)
        .stream()
        .download(end, &part(device, 0, len))?
        .sync()?;
    let got = end[..len].to_vec();
    *staging = Some(end);
    Ok(got)
}

/// Each root's sign, its largest component's.
fn signs(roots: &[f64], dim: usize) -> Vec<f64> {
    roots
        .chunks(dim)
        .map(|c| {
            c.iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b })
                .signum()
        })
        .collect()
}

/// R over the roots as they come from `r` (column k at `k n`), R taken
/// over the roots each signed so that its largest component is positive
/// and each of its columns then signed likewise: σ_r R̃_rk, so W^PQ =
/// σ_r σ_s W̃^PQ_rs does not hang on the signs the solve's run hands back.
fn signed_r(r: &[f64], sign: &[f64]) -> Vec<f64> {
    let n = sign.len();
    let mut out = r.to_vec();
    for k in 0..n {
        let column: Vec<f64> = (0..n).map(|m| sign[m] * r[m + n * k]).collect();
        let largest = column
            .iter()
            .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b })
            .signum();
        for m in 0..n {
            out[m + n * k] = sign[m] * largest * column[m];
        }
    }
    out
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

/// d: `seed`'s singlet direction orthogonal to every root of `roots`
/// (side by side, `dim` each), unit.
fn ci_direction(s: &Shared<Step_>, seed: u64, roots: &[f64], dim: usize) -> Vec<f64> {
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
enum Along {
    Orbitals(Vec<f64>),
    Ci(usize, Vec<f64>),
    Pair(usize, usize),
}

impl Along {
    /// The orbitals and the roots at `t` along the direction from `(c0,
    /// roots)`.
    fn at(&self, s: &Shared<Step_>, (c0, roots): (&[f64], &[f64]), t: f64) -> (Vec<f64>, Vec<f64>) {
        let (n, m, dim) = (s.dims.n_ao, s.water.n_mo, s.dim());
        match self {
            Along::Orbitals(k) => (rotated(c0, n, m, k, t), roots.to_vec()),
            Along::Ci(r, d) => {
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
            Along::Pair(r, s_) => {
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

    fn name(&self) -> String {
        match self {
            Along::Orbitals(_) => "the orbitals".to_owned(),
            Along::Ci(r, _) => format!("root {r}'s CI"),
            Along::Pair(r, s) => format!("the pair ({r}, {s})"),
        }
    }
}

/// One Lagrangian's outputs: z^c, Z, z, ζ, then h̄, Λ and X read back.
type Outputs = [Vec<f64>; 7];
/// [`Outputs`]' places of the Z-vector's (Z, z): every other one is left
/// before the solve.
const SOLVED: [usize; 2] = [1, 2];

/// The QD Lagrangian at `w` over the point, through [`nac::numerator`]
/// when `pair` is given (its W in `w`'s place), else
/// `Tenants::qd_lagrangian` itself; its outputs and its Z-vector's
/// unreduced residual.
#[allow(
    clippy::too_many_arguments,
    reason = "the point, W or the pair, the walk and the buffers"
)]
fn call(
    tenants: &mut Tenants<'_>,
    s: &Shared<Step_>,
    manager: &fb_integrals::df_eri::EriManager,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    (w, pair): (&[f64], Option<&Pair>),
    contraction: Contraction,
    b: &mut Bufs,
) -> Result<(Outputs, f64)> {
    let f = s.functional();
    let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
    let (mm, nr) = (m * m, p.weights.len());
    let (mut zc, mut z_o, mut z_c, mut theta, mut zeta) = (
        vec![0.0; mm],
        vec![0.0; count],
        vec![0.0; nr * dim],
        Vec::new(),
        vec![0.0; nr * (nr - 1) / 2],
    );
    let residual;
    {
        let (host_info, info) = (&mut b.host_info, &mut b.info);
        // The QD walk at W, inline at each call so the closure takes the
        // callee's signature.
        macro_rules! walk {
            () => {
                |gpu, qd, bars, lambda, handoff, host, scratch| {
                    water::qd_walk_at(
                        SA_PC_FLOOR,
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
                }
            };
        }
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
        let point = (p.c, p.h_ao, p.h_mo, p.b_mo);
        residual = if let Some(pair) = pair {
            let got = nac::numerator(
                tenants,
                manager,
                (&s.dims, &s.basis),
                held,
                point,
                (p.sets, (p.roots, Parity::None)),
                (p.weights, &p.energies, pair),
                walk!(),
                (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                sums,
                outputs,
            )?;
            let l = &got.lagrangian;
            println!(
                "{contraction:?} at {:?}: ω {}, mix {:?}, ζ {zeta:?}, max |ζ| {:.3e}, Z-vector {} \
                 products at {:.3e}, the gate {:?}",
                pair.states, l.omega, l.mix, got.max_zeta, l.products, l.residual, l.asymmetry
            );
            l.residual
        } else {
            tenants
                .qd_lagrangian(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    point,
                    (p.sets, (p.roots, Parity::None)),
                    (p.weights, &p.energies, w),
                    walk!(),
                    (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                    sums,
                    outputs,
                )?
                .residual
        };
    }
    let outputs = [
        zc,
        z_o,
        z_c,
        zeta,
        download(held, &b.h_bar, mm, &mut b.host)?,
        download(held, &b.lambda, q * mm, &mut b.host)?,
        download(held, &b.x, mm, &mut b.host)?,
    ];
    Ok((outputs, residual))
}

/// The largest of `a`'s and `b`'s differences over the outputs left
/// before the Z-vector, each of its norm: two solves are not compared
/// ([`SOLVED`]).
fn relative(a: &Outputs, b: &Outputs) -> f64 {
    a.iter()
        .zip(b)
        .enumerate()
        .filter(|(k, _)| !SOLVED.contains(k))
        .map(|(_, (x, y))| {
            let norm = x
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(f64::MIN_POSITIVE);
            let diff = x
                .iter()
                .zip(y)
                .map(|(u, v)| (u - v).powi(2))
                .sum::<f64>()
                .sqrt();
            diff / norm
        })
        .fold(0.0, f64::max)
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
        let blocks = mo_blocks_least(&s.dims, &s.functional().counts);
        on.bytes(EriS, device.max(blocks.0), pinned.max(blocks.1));
    }

    fn mem_budget(s: &Shared<Step_>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let w = &s.water;
        let (m, q) = (f.n_mo(), f.counts.aux);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA3)?;
        let one = water::walks_scratch(s)?;
        let qd = water::qd_walks_scratch(s, SA3.len())?;
        let spans = Spans::qd(
            &mut device,
            &mut pinned,
            &f,
            (&s.alpha, &s.beta),
            (&s.dims, SA3.len()),
            (one.0.max(qd.0), one.1.max(qd.1)),
        )?;
        let mut energy = Vec::new();
        for pc in [false, true] {
            let spans = qd_state::Spans::new(
                &mut device,
                &mut pinned,
                &s.dims,
                (0, w.n_core, w.n_act),
                (s.dim(), SA3.len()),
                pc,
                |o| s.lwork(o),
            )?
            .quasi_degenerate(&mut device, &mut pinned, |o| s.lwork(o))?;
            energy.push(Some(spans));
        }
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            moved: QdMoved::new(s, budget, SA3.len(), SA_PC_FLOOR)?,
            spans: Some(spans),
            energy: energy.try_into().unwrap_or_else(|_| unreachable!()),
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

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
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
        let (m, dim) = (f.n_mo(), s.dim());
        let pairs = Pairs::new(m, s.water.n_core, s.water.n_act)?;
        let (bufs, got, moved) = (&mut out.bufs, &mut out.got, &mut out.moved);
        let mut tenants = out.spans.take().expect("laid out once").carve(lease);
        let energy = &mut out.energy;
        out.sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            let nr = p.weights.len();
            let c0 = p.host_c.to_vec();
            let roots = download(held, &p.roots, nr * dim, &mut bufs.host)?;
            let sign = signs(&roots, dim);
            for &(contraction, key) in s.extra.1 {
                let k = usize::from(contraction == Contraction::Pc);
                // R from the QD energy at the point, signed.
                let (mut heff, mut eigenvalues, mut r) =
                    (vec![0.0; nr * nr], vec![0.0; nr], vec![0.0; nr * nr]);
                {
                    let (mut correlation, mut classes, mut norms, mut dropped) = (
                        vec![0.0; nr],
                        vec![0.0; 8 * nr],
                        vec![0.0; 8 * nr],
                        vec![0; 8 * nr],
                    );
                    let reference = Reference {
                        manager,
                        dims: &s.dims,
                        basis: &s.basis,
                        h: p.h_ao,
                        c: p.c,
                        vectors: p.roots,
                        // A finite difference's probe: declares none, its
                        // numbers the full walk's as the reference's were.
                        parity: Parity::None,
                        e_nuc: s.water.e_nuc,
                    };
                    let spans = energy[k].take().expect("laid out once");
                    spans.carve(lease).quasi_degenerate(
                        &reference,
                        held,
                        p.sets,
                        (p.weights, &p.energies),
                        &mut Results {
                            correlation: &mut correlation,
                            classes: &mut classes,
                            norms: &mut norms,
                            dropped: &mut dropped,
                        },
                        &mut QdResults {
                            heff: &mut heff,
                            eigenvalues: &mut eigenvalues,
                            eigenvectors: &mut r,
                        },
                    )?;
                }
                let r = signed_r(&r, &sign);

                // h_PP through the coupling's call against the state form.
                let own = nac::pair(&eigenvalues, &r, (STATE, STATE), false)?;
                let (w_state, _) = state(&eigenvalues, &r, STATE)?;
                let w_same = own
                    .w
                    .iter()
                    .zip(&w_state)
                    .fold(0.0_f64, |d, (a, b)| d.max((a - b).abs()));
                let (at_pair, pair_residual) = call(
                    &mut tenants,
                    s,
                    manager,
                    held,
                    &mut p,
                    (&own.w, Some(&own)),
                    contraction,
                    bufs,
                )?;
                let (at_state, state_residual) = call(
                    &mut tenants,
                    s,
                    manager,
                    held,
                    &mut p,
                    (&w_state, None),
                    contraction,
                    bufs,
                )?;
                let same = (relative(&at_pair, &at_state), w_same);
                let residuals = (
                    [pair_residual, state_residual],
                    own.tolerance(TOLERANCE),
                );

                for (bra, ket) in PAIRS {
                    let pair = nac::pair(&eigenvalues, &r, (bra, ket), false)?;
                    println!(
                        "{key} ({bra}, {ket}): H_eff's eigenvalues {eigenvalues:?}, R {r:?}, W^PQ {:?}, \
                         E_Q − E_P {:.6e}, tolerance {:.3e}",
                        pair.w,
                        pair.ediff,
                        pair.tolerance(TOLERANCE)
                    );

                    // h_PQ's multipliers at the point.
                    let ([zc, z_o, z_c, zeta, ..], _) = call(
                        &mut tenants,
                        s,
                        manager,
                        held,
                        &mut p,
                        (&pair.w, Some(&pair)),
                        contraction,
                        bufs,
                    )?;
                    let w = &pair.w;
                    let mix: Vec<f64> = (0..nr).map(|r| w[r + nr * r]).collect();

                    // ‖(b_o, b_c)‖ from the run's A and ȳ; no pair rotates.
                    let a = download(held, &tenants.a(), m * m, &mut bufs.host)?;
                    let y = download(held, &tenants.y(), nr * dim, &mut bufs.host)?;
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
                    let mut b_o = moved.cas_gradient(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        (&c0, &roots),
                        (&mix, &zeta),
                    )?;
                    // At ω = 0 the core is off: less the gradient at zero RDMs.
                    let core = moved.cas_gradient(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        (&c0, &roots),
                        (&vec![0.0; nr], &vec![0.0; zeta.len()]),
                    )?;
                    for (b, c) in b_o.iter_mut().zip(&core) {
                        *b -= c;
                    }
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
                        theta: &[],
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
                        w,
                        &mult,
                    )?;
                    println!(
                        "{key}: L {:.12}, terms {:?}, ‖b‖ {norm:.3e}, ζ {zeta:?}, dropped {dropped:?}",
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
                                    w,
                                    &mult,
                                )?;
                                at[slot] = terms.all();
                                counts.push(dropped);
                            }
                            stencil.push(at);
                        }
                    }
                    got.push(Got {
                        key: format!("sa3_equal_{key}_{bra}{ket}"),
                        names: directions.iter().map(Along::name).collect(),
                        base,
                        norm,
                        stencil,
                        dropped: counts,
                        same,
                        residuals,
                    });
                }
            }
            Ok(())
        })?;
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
    assert_eq!(got.len(), contractions.len() * PAIRS.len());
    for g in got {
        let (outputs, w) = g.same;
        println!(
            "{}: h_PP against the state form: W {w:.1e}, the outputs {outputs:.1e}",
            g.key
        );
        assert!(
            w <= SAME && outputs <= SAME,
            "{}: h_PP is off the state form's by {outputs:.3e} (W by {w:.3e}), past {SAME:e}",
            g.key
        );
        let ([pair, state], tolerance) = g.residuals;
        println!(
            "{}: the Z-vector's unreduced residual, h_PP's {pair:.3e} and the state form's \
             {state:.3e}, at the stop {tolerance:e}",
            g.key
        );
        assert!(
            pair <= tolerance && state <= tolerance,
            "{}: a Z-vector's unreduced residual, h_PP's {pair:.3e} or the state form's \
             {state:.3e}, is past its stop {tolerance:e}",
            g.key
        );
        let reference = fd::read(TEST, &TAKEN, &g.key);
        let moved = fd::guard(TEST, &reference, &[g.base.all()[0], g.base.energy()], GUARD);
        println!(
            "{}: L and E[W^PQ] moved by {moved:.1e} since the reference",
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
fn h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc() {
    stationary(&CONTRACTIONS[1..]);
}

/// SC beside PC, the nightly's: the point's SA solve again and every
/// check at both; the PC case above is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    stationary(&CONTRACTIONS);
}

/// The generator: L's terms at ±h and ±2h along each direction, their
/// five-point differences, and L and E[W^PQ] at the point, the guard; PC's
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
                (0..7)
                    .map(|k| (e[0][k] - 8.0 * e[1][k] + 8.0 * e[2][k] - e[3][k]) / (12.0 * h))
                    .collect()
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
