//! `fb_mcscf::nevpt2::hessian_tangents::qd_tangents` (tier 4,
//! `docs/nevpt2_hessian.md`, "The parameter response and the tangent"):
//! at one root on `common::water`'s point, and over a state average on
//! `common::water::Sa`'s committed points, the port of
//! `cpp-final:test/gtest/df_qd_nevpt2_tangents_gpu.cpp` (#4015).
//!
//! **At one root**, `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT,
//! CAS(4,4), its converged one-root CASSCF's orbitals with the core and the
//! virtuals canonicalized over f at the root's γ, all-electron. A run of two
//! coordinates of random inputs laid out as
//! `derivative::Tenants::integrals` and the CP solve lay them out: h^x and
//! τ^x symmetric, W^x symmetric in its orbital pair, the packed z_o and a
//! singlet z_c orthogonal to c.
//!
//! - **At one root of weight 1 it is the single-state tangent**
//!   (`at_one_root_the_qd_tangent_is_the_single_state_one`): ḣ, Ḃ and κ
//!   against [`tangents`]' over the same inputs in the same run, each at
//!   1e-12 of its largest element (the same gemms in the same order; f^SA
//!   is f at γ_SA = γ, built by the QD builders' path), ċ z_c exactly (no
//!   pair to rotate), no θ, the same max |κ_oo| at 1e-12 and no pair
//!   recorded by either. Both run in one process on the same point, so the
//!   comparison holds on any card and needs no committed reference.
//!
//! **Over a state average**, the same water converged at three roots from
//! the committed `sa_water_sa3` (1/3 each, no pair rotating in the solve)
//! and `sa_water_sa3_unequal` (0.5, 0.3, 0.2, every pair rotating) in
//! #3988's gauge ([`water::Sa::gauged`] at [`GAUGE`],
//! `nevpt2_hessian_tangents_device.rs`'s seeds), so the seeded inputs mean
//! the same on every card. A run of two coordinates of random h^x, τ^x and
//! W^x as above. The conditions that define the response are each checked
//! on the tangent handed over (`nevpt2.tex`, eqs. `qd-theta` and `koo`):
//!
//! - **The rotations**: the first-order change of ⟨c_s|H|c_r⟩ along t_x,
//!   ⟨ċ_s|H|c_r⟩ + ⟨c_s|H|ċ_r⟩ + ⟨c_s|Ḣ|c_r⟩, each by the point's spare
//!   sigma, H the active Hamiltonian rebuilt here on the host from h_MO
//!   and B_MO (h_eff with the core's mean field, and (tu|vw), no constant:
//!   a shift moves ⟨c_s|H|c_r⟩ by its multiple of c_s · c_r, whose change
//!   is checked to vanish beside it) and Ḣ from the call's ḣ and Ḃ the
//!   same way. At an equal pair it is zero to 1e-10 of its largest summand
//!   (Eq. `qd-theta`'s θ); at an unequal pair it is the CP solve's rotation
//!   row, held to the solve's residual bar, 1e-9 absolute. The roots stay
//!   orthonormal, c_s · ċ_r + ċ_s · c_r and c_r · ċ_r under 1e-12.
//! - **κ_oo**: f^SA's core–core and virtual–virtual off-diagonal change
//!   along t_x (`qd_builders_tangent` at the stacks handed over) zero to
//!   1e-10 of its larger summand, f^(x) and κ_oo's part κᵀ f + f κ.
//! - **The CP solve** (unequal weights): the CP columns are
//!   `zvector::BlockTenants::solve`'s on the point's H̃ at seeded random
//!   orbital and CI right-hand sides, the rotation rows 2 (w_r − w_s) H^x_rs
//!   with H^x_rs the change of ⟨c_s|H|c_r⟩ along (h^x + O(h, τ^x),
//!   W^x + O(B, τ^x)) rebuilt on the host, so that the rows meet the
//!   tangent's integrals; each column's unreduced residual under 1e-9, and
//!   the unequal pairs' θ the solve's as they come.
//!
//! - **The weight slot** (`kappa_oo_takes_the_weight_slot`, the unequal
//!   point with a seeded ẇ summing to 0 handed to the call,
//!   `docs/nevpt2_hessian.md`, "Dynamic weights"): κ_oo's condition as
//!   above, f^SA's change along t_x now the builders' tangent along the
//!   stacks at fixed weights plus Σ_r ẇ_r f^SA(e_r), f^SA's value at each
//!   root's one-hot weights: f^SA is affine in the weights and ẇ sums to
//!   0, so that is ẇ's part exactly, with no step; held at 1e-7 of its
//!   larger summand, so a slot that κ_oo did not take misses by the whole
//!   of ẇ's part.
//!
//! At equal weights (`defining_conditions_at_equal_weights`) z_o is random
//! and each ξ_r a random singlet off every root; at unequal weights
//! (`defining_conditions_at_unequal_weights`) they are the solve's. The
//! points are physical because θ's condition rests on H c_r = E_r c_r, and
//! both are committed, converged to 1e-11 (`SA_POINT_TOL_GRAD`).
//!
//! **The refusals** (`refusals`), on the equal-weight point's plan with
//! constructed inputs: two roots 1e-9 Eh apart, `Numerical` naming both,
//! before anything runs; a scratch a double short and no host end,
//! `InvalidConfig`; and roots 0 and 1 1e-6 Eh apart, their Eq. `qd-theta`
//! rotation past 10 per bohr, `Numerical` naming the pair and the
//! coordinate. The C++ file's `DegeneratePairRule` is the chain's (#4125
//! for SC's refusal, #3370 for PC's records).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::OnceLock;
use std::time::Instant;

use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, fast_tests, part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Plan, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian_tangents::{
    QdResponse, qd_tangents, qd_tangents_scratch, tangents, tangents_scratch,
};
use fb_mcscf::nevpt2::tangent::{qd_builders_tangent, qd_outputs_len};
use fb_mcscf::zvector::{BlockSpans, Lambda, rotating_pairs};

use crate::common;

use common::water::{self, Cas, EriS, Run, Sa, Shared, TOLERANCE};
use common::{fd, singlet};

/// The inputs' seed.
const SEED: u64 = 33_560;
/// The coordinates of the run.
const K: usize = 2;
/// Each stack against the single-state one's, of its largest element.
const SAME: f64 = 1e-12;

/// One call's stacks, read back.
#[derive(Default)]
struct Stacks {
    h_dot: Vec<f64>,
    b_dot: Vec<f64>,
    kappa: Vec<f64>,
    c_dot: Vec<f64>,
    max_kappa_oo: f64,
    recorded: usize,
}

#[derive(Default)]
struct Got {
    z_c: Vec<f64>,
    single: Stacks,
    qd: Stacks,
    theta: Vec<f64>,
    max_theta: f64,
}

struct Bufs {
    h_x: DeviceBuf<f64>,
    tau: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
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

/// The run's random inputs: h^x, τ^x, W^x, z_o and z_c, `K` coordinates
/// each.
fn inputs(s: &Shared<()>, c: &[f64]) -> [Vec<f64>; 5] {
    let f = s.functional();
    let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
    let mut out: [Vec<f64>; 5] = Default::default();
    for j in 0..K {
        let seed = SEED + 10 * j as u64;
        out[0].extend(symmetric(seed, m, 1.0));
        out[1].extend(symmetric(seed + 1, m, 0.1));
        let v = fd::direction(seed + 2, q * m * m);
        for pp in 0..m {
            for qq in 0..m {
                for l in 0..q {
                    let (a, b) = (l + q * (pp + m * qq), l + q * (qq + m * pp));
                    out[2].push(5.0 * (v[a] + v[b]));
                }
            }
        }
        out[3].extend(fd::direction(seed + 3, count).iter().map(|x| 0.3 * x));
        let mut d = singlet(&s.alpha, &s.beta, &fd::direction(seed + 4, dim));
        let along: f64 = d.iter().zip(c).map(|(d, c)| d * c).sum();
        for (d, c) in d.iter_mut().zip(c) {
            *d = 0.1 * (*d - along * c);
        }
        out[4].extend(d);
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
    let e = held
        .gpu(0)
        .stream()
        .download(e, &part(device, 0, len))?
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
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let single = tangents_scratch(&f, dim, K)?;
        let qd = qd_tangents_scratch(&f, dim, 1, K)?;
        let scratch = device.span(single.0.max(qd.0));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let host = single.1.max(qd.1).max(K * q * m * m);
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
                c_dot: dev(K * dim),
                kappa: dev(K * m * m),
                host: Some(budget.pinned(0, host)),
            },
            got: Got::default(),
        })
    }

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
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let c = download(held, &p.vector, dim, &mut bufs.host)?;
            let i = inputs(s, &c);
            for (host, device) in i.iter().zip([
                &mut bufs.h_x,
                &mut bufs.tau,
                &mut bufs.w,
                &mut bufs.z_o,
                &mut bufs.z_c,
            ]) {
                upload(held, host, device, &mut bufs.host)?;
            }
            got.z_c.clone_from(&i[4]);
            let integrals = (
                part(&bufs.h_x, 0, K * m2),
                part(&bufs.tau, 0, K * m2),
                part(&bufs.w, 0, K * qm2),
            );
            let z_o = part(&bufs.z_o, 0, i[3].len());
            let z_c = part(&bufs.z_c, 0, K * dim);

            let single = tangents(
                held.gpu(0),
                &f,
                (p.h_mo, p.b_mo),
                p.sets,
                &p.vector,
                integrals,
                (z_o, z_c),
                (0, false),
                (
                    &mut part_mut(&mut bufs.h_dot, 0, K * m2),
                    &mut part_mut(&mut bufs.b_dot, 0, K * qm2),
                    &mut part_mut(&mut bufs.kappa, 0, K * m2),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            got.single = Stacks {
                h_dot: download(held, &bufs.h_dot, K * m2, &mut bufs.host)?,
                b_dot: download(held, &bufs.b_dot, K * qm2, &mut bufs.host)?,
                kappa: download(held, &bufs.kappa, K * m2, &mut bufs.host)?,
                c_dot: Vec::new(),
                max_kappa_oo: single.max_kappa_oo,
                recorded: single.degenerate.len(),
            };

            let qd = qd_tangents(
                held.gpu(0),
                &f,
                (&[1.0], &[p.energy]),
                (p.h_mo, p.b_mo),
                p.sets,
                &p.vector,
                integrals,
                (z_o, z_c, &[], None),
                (0, false),
                (
                    &mut part_mut(&mut bufs.h_dot, 0, K * m2),
                    &mut part_mut(&mut bufs.b_dot, 0, K * qm2),
                    &mut part_mut(&mut bufs.c_dot, 0, K * dim),
                    &mut part_mut(&mut bufs.kappa, 0, K * m2),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            got.qd = Stacks {
                h_dot: download(held, &bufs.h_dot, K * m2, &mut bufs.host)?,
                b_dot: download(held, &bufs.b_dot, K * qm2, &mut bufs.host)?,
                kappa: download(held, &bufs.kappa, K * m2, &mut bufs.host)?,
                c_dot: download(held, &bufs.c_dot, K * dim, &mut bufs.host)?,
                max_kappa_oo: qd.inactive.max_kappa_oo,
                recorded: qd.inactive.degenerate.len(),
            };
            got.theta = qd.theta;
            got.max_theta = qd.max_theta;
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

/// The largest |a − b| over the largest |b|.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "the same stack");
    let scale = b.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
        / scale
}

/// The module's doc.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_the_qd_tangent_is_the_single_state_one() {
    let plan = water::run(Probe, ());
    let got = &plan.output(Probe).got;
    let (one, qd) = (&got.single, &got.qd);
    for (name, a, b) in [
        ("ḣ", &qd.h_dot, &one.h_dot),
        ("Ḃ", &qd.b_dot, &one.b_dot),
        ("κ", &qd.kappa, &one.kappa),
    ] {
        let off = relative(a, b);
        println!("{name}: {off:.1e} of its largest element");
        assert!(
            off <= SAME,
            "{name} is {off:.1e} off the single-state one's"
        );
    }
    assert_eq!(qd.c_dot, got.z_c, "ċ is z_c at one root");
    assert!(
        got.theta.is_empty() && got.max_theta == 0.0,
        "no pair to rotate"
    );
    assert!(
        (qd.max_kappa_oo - one.max_kappa_oo).abs() <= SAME * one.max_kappa_oo,
        "max |κ_oo| {:e} against {:e}",
        qd.max_kappa_oo,
        one.max_kappa_oo
    );
    assert_eq!((qd.recorded, one.recorded), (0, 0), "SC records no pair");
}

/// The state averages' gauge, `nevpt2_hessian_tangents_device.rs`'s
/// seeds (#3988): the orbitals' and the roots' reference vectors.
const GAUGE: [u64; 2] = [35_103, 35_104];
/// The state averages' inputs' seed.
const SA_SEED: u64 = 40_150;
/// The CP solve's unreduced residual and an unequal pair's rotation row,
/// absolute: the C++ file's `kResidualTol`.
const RESIDUAL_BAR: f64 = 1e-9;
/// An equal pair's rotation condition and κ_oo's, of the largest summand:
/// `kConditionTol`.
const CONDITION_BAR: f64 = 1e-10;
/// c_s · ċ_r + ċ_s · c_r, zero by construction to rounding:
/// `kOrthonormalTol`.
const ORTHONORMAL_BAR: f64 = 1e-12;
/// The roots of both averages.
const ROOTS: usize = 3;
/// The committed points' weights.
const EQUAL: [f64; ROOTS] = [1.0 / 3.0; ROOTS];
const UNEQUAL: [f64; ROOTS] = [0.5, 0.3, 0.2];
/// The weight slot's seed, and its bar: ẇ's part of f^SA is exact but
/// for rounding, about 1e-13 of f, so 1e-7 relative has room.
const W_DOT_SEED: u64 = 41_580;
const W_DOT_BAR: f64 = 1e-7;

/// Which committed state average the plan is over.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Case {
    /// `sa_water_sa3`: every pair's θ by Eq. `qd-theta`.
    Equal,
    /// `sa_water_sa3_unequal`: every pair's θ the CP solve's.
    Unequal,
    /// `Unequal`'s with a weight slot ẇ handed to the call.
    Moving,
}

impl Case {
    fn weights(self) -> &'static [f64] {
        match self {
            Case::Equal => &EQUAL,
            Case::Unequal | Case::Moving => &UNEQUAL,
        }
    }
}

/// A refusal's kind and message, or `None` where the call went through.
type Refused = Option<(ErrorKind, String)>;

/// What a state average's run found.
#[derive(Default)]
struct SaGot {
    energies: Vec<f64>,
    /// Each column's unreduced residual and products (unequal weights).
    residuals: Vec<f64>,
    products: Vec<usize>,
    /// The worst equal pair's rotation condition, of its largest summand,
    /// and the largest ⟨c_s|Ḣ|c_r⟩ among them.
    worst_equal: f64,
    largest_coupling: f64,
    /// The worst unequal pair's rotation row, absolute.
    worst_unequal: f64,
    worst_orthonormal: f64,
    /// The worst κ_oo condition, of its larger summand, and the most a
    /// block's larger summand reached.
    worst_kappa_oo: f64,
    largest_kappa_summand: f64,
    /// Every element past its bar, with its numbers.
    misses: Vec<String>,
    response: QdResponse,
    /// The solve's Θ, the rotating pairs' a coordinate.
    solved: Vec<f64>,
    refusals: Vec<(&'static str, Refused)>,
}

struct SaBufs {
    h_x: DeviceBuf<f64>,
    tau: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
    /// The sigmas' products, `K R` vectors.
    y: DeviceBuf<f64>,
    sigma_scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct SaOutput {
    sa: Sa,
    scratch: Option<Span<f64>>,
    block: Option<BlockSpans>,
    bufs: SaBufs,
    got: SaGot,
}

#[derive(Clone, Copy)]
struct SaProbe;

/// The active Hamiltonian over `f`'s active orbitals, h_eff (`n_act²`
/// row-major, the core's mean field in it) and (tu|vw) (`n_act⁴`
/// row-major), from `h` (`n_mo²`) and `b` (`Q + n_aux (p + n_mo q)`), both
/// symmetric; with `along` (ḣ, Ḃ) in the same layouts, its first order.
fn active(
    f: &Functional,
    (h, b): (&[f64], &[f64]),
    along: Option<(&[f64], &[f64])>,
) -> (Vec<f64>, Vec<f64>) {
    let (m, q, nc, na) = (f.n_mo(), f.counts.aux, f.counts.core, f.counts.act);
    fn slab(of: &[f64], (q, m): (usize, usize), p: usize, r: usize) -> &[f64] {
        &of[q * (p + m * r)..][..q]
    }
    let slab = |of, p, r| slab(of, (q, m), p, r);
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let eri = |p: usize, r: usize, t: usize, u: usize| match along {
        None => dot(slab(b, p, r), slab(b, t, u)),
        Some((_, d)) => dot(slab(d, p, r), slab(b, t, u)) + dot(slab(b, p, r), slab(d, t, u)),
    };
    let one = along.map_or(h, |(d, _)| d);
    let mut h_eff = vec![0.0; na * na];
    let mut g = vec![0.0; na.pow(4)];
    for t in 0..na {
        for u in 0..na {
            let (pt, pu) = (nc + t, nc + u);
            let core: f64 = (0..nc)
                .map(|i| 2.0 * eri(i, i, pt, pu) - eri(i, pt, i, pu))
                .sum();
            h_eff[t * na + u] = one[pt + m * pu] + core;
            for v in 0..na {
                for x in 0..na {
                    g[((t * na + u) * na + v) * na + x] = eri(pt, pu, nc + v, nc + x);
                }
            }
        }
    }
    (h_eff, g)
}

/// (h^x + O(h, τ^x), W^x + O(B, τ^x)) of one coordinate on the host, the
/// change of (h_MO, B_MO) along everything but λ^x, O(M, t) = tᵀ M + M t.
fn without_lambda(
    f: &Functional,
    (h, b): (&[f64], &[f64]),
    (h_x, tau, w): (&[f64], &[f64], &[f64]),
) -> (Vec<f64>, Vec<f64>) {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let mut h_dot = h_x.to_vec();
    for s in 0..m {
        for p in 0..m {
            h_dot[p + m * s] += (0..m)
                .map(|k| tau[k + m * p] * h[k + m * s] + h[p + m * k] * tau[k + m * s])
                .sum::<f64>();
        }
    }
    let mut b_dot = w.to_vec();
    for s in 0..m {
        for p in 0..m {
            let out = q * (p + m * s);
            for k in 0..m {
                let (left, right) = (tau[k + m * p], tau[k + m * s]);
                for l in 0..q {
                    b_dot[out + l] +=
                        left * b[l + q * (k + m * s)] + b[l + q * (p + m * k)] * right;
                }
            }
        }
    }
    (h_dot, b_dot)
}

/// `sigma`'s H set to (h_eff, eri), no constant, through `end`.
fn set_sigma(
    held: &mut Held<'_>,
    sigma: &mut Sigma<'_>,
    (h_eff, eri): (&[f64], &[f64]),
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let e = end.take().expect("the host end is home");
    let e = sigma
        .set_integrals(held.gpu(0).stream(), 0.0, h_eff, eri, e)?
        .sync()?;
    *end = Some(e);
    Ok(())
}

/// `sigma`'s H on the `len` doubles of `x`, read back through `y`.
#[allow(
    clippy::too_many_arguments,
    reason = "the sigma, its sets, the vectors and the ends"
)]
fn sigma_of(
    held: &mut Held<'_>,
    sigma: &Sigma<'_>,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    x: &impl DeviceSlice<f64>,
    len: usize,
    (y, scratch): (&mut DeviceBuf<f64>, &mut DeviceBuf<f64>),
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    sigma.apply(
        held.gpu(0),
        alpha,
        beta,
        CiLayout::Full,
        &part(x, 0, len),
        &mut part_mut(y, 0, len),
        scratch,
    )?;
    download(held, &*y, len, end)
}

/// Every `dim` block of `d` off each of the `roots` (`c`, `dim` a root).
fn off_roots(d: &mut [f64], c: &[f64], dim: usize) {
    for block in d.chunks_exact_mut(dim) {
        for root in c.chunks_exact(dim) {
            let along: f64 = block.iter().zip(root).map(|(x, y)| x * y).sum();
            block
                .iter_mut()
                .zip(root)
                .for_each(|(x, y)| *x -= along * y);
        }
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// The run's random h^x, τ^x and W^x, `K` coordinates each, as [`inputs`]
/// draws them from [`SA_SEED`].
fn sa_integrals(s: &Shared<Case>) -> [Vec<f64>; 3] {
    let f = s.functional();
    let (m, q) = (f.n_mo(), f.counts.aux);
    let mut out: [Vec<f64>; 3] = Default::default();
    for j in 0..K {
        let seed = SA_SEED + 10 * j as u64;
        out[0].extend(symmetric(seed, m, 1.0));
        out[1].extend(symmetric(seed + 1, m, 0.1));
        let v = fd::direction(seed + 2, q * m * m);
        for pp in 0..m {
            for qq in 0..m {
                for l in 0..q {
                    let (a, b) = (l + q * (pp + m * qq), l + q * (qq + m * pp));
                    out[2].push(5.0 * (v[a] + v[b]));
                }
            }
        }
    }
    out
}

/// `K` columns of `scale` times a random singlet off every root, each
/// root's block a column (`K R dim`), from `seed`.
fn off_roots_singlets(s: &Shared<Case>, c: &[f64], seed: u64, scale: f64) -> Vec<f64> {
    let dim = s.dim();
    let mut d = singlet(&s.alpha, &s.beta, &fd::direction(seed, K * ROOTS * dim));
    off_roots(&mut d, c, dim);
    d.iter_mut().for_each(|x| *x *= scale);
    d
}

impl Step<Run<SaOutput, Case>> for SaProbe {
    const NAME: &'static str = "probe";
    type Output = SaOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<SaOutput, Case>) -> &Slot<SaOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Case>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Case>, _: usize, on: &mut Demands<'_, Run<SaOutput, Case>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Case>, budget: &Budget<'_>) -> Result<SaOutput> {
        let f = s.functional();
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), s.extra.weights())?.gauged(GAUGE);
        let qd = qd_tangents_scratch(&f, dim, ROOTS, K)?;
        let scratch = device.span(qd.0);
        let block = (s.extra != Case::Equal)
            .then(|| BlockSpans::new(&mut device, &mut pinned, (count, ROOTS, dim), 1));
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let vectors = K * ROOTS * dim;
        let host = [
            qd.1,
            f.tangent_scratch(dim)?.1,
            K * q * m * m,
            vectors,
            K * count,
            sizing.staging_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        Ok(SaOutput {
            sa,
            scratch: Some(scratch),
            block,
            bufs: SaBufs {
                h_x: dev(K * m * m),
                tau: dev(K * m * m),
                w: dev(K * q * m * m),
                z_o: dev(K * count),
                z_c: dev(vectors),
                h_dot: dev(K * m * m),
                b_dot: dev(K * q * m * m),
                c_dot: dev(vectors),
                kappa: dev(K * m * m),
                y: dev(vectors),
                sigma_scratch: dev(sizing.scratch_len(CiLayout::Full)),
                host: Some(budget.pinned(0, host)),
            },
            got: SaGot::default(),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the inputs, the call, then each condition in order"
    )]
    fn compute(
        out: &mut SaOutput,
        view: &View<'_, Run<SaOutput, Case>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let case = s.extra;
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let (nc, v0, nv) = (f.counts.core, f.counts.core + f.counts.act, f.counts.virt);
        let (m2, qm2, nr) = (m * m, q * m * m, ROOTS);
        let vectors = K * nr * dim;
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let mut block = out.block.take().map(|b| b.carve(lease));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.sa.run(s, manager, held, lease, |held, p| {
            let weights = p.weights.to_vec();
            let energies = p.energies.clone();
            let point = (p.host_h, p.host_b);
            let c = download(held, &p.roots, nr * dim, &mut bufs.host)?;
            let rotates: Vec<bool> = rotating_pairs(&weights).collect();
            let n_rot = rotates.iter().filter(|r| **r).count();
            let pairs = || (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
            let [h_x, tau, w] = sa_integrals(s);

            // λ^x: at equal weights random, at unequal ones the CP solve's
            // at random orbital and CI rows and the integrals' rotation rows.
            let (z_o, z_c, cp) = match block.as_mut() {
                None => (
                    fd::direction(SA_SEED + 3, K * count)
                        .iter()
                        .map(|x| 0.3 * x)
                        .collect::<Vec<f64>>(),
                    off_roots_singlets(s, &c, SA_SEED + 4, 0.1),
                    Vec::new(),
                ),
                Some(block) => {
                    let mut b_theta = Vec::with_capacity(K * n_rot);
                    for j in 0..K {
                        let (h0, b0) = without_lambda(
                            &f,
                            point,
                            (
                                &h_x[j * m2..][..m2],
                                &tau[j * m2..][..m2],
                                &w[j * qm2..][..qm2],
                            ),
                        );
                        let (h_eff, g) = active(&f, point, Some((&h0, &b0)));
                        set_sigma(held, p.spare, (&h_eff, &g), &mut bufs.host)?;
                        let hc = sigma_of(
                            held,
                            p.spare,
                            p.sets,
                            &p.roots,
                            nr * dim,
                            (&mut bufs.y, &mut bufs.sigma_scratch),
                            &mut bufs.host,
                        )?;
                        for ((r, s), rotating) in pairs().zip(&rotates) {
                            if *rotating {
                                let t = dot(&c[s * dim..][..dim], &hc[r * dim..][..dim]);
                                b_theta.push(2.0 * (weights[r] - weights[s]) * t);
                            }
                        }
                    }
                    let b_o: Vec<f64> = fd::direction(SA_SEED + 5, K * count)
                        .iter()
                        .map(|x| 0.3 * x)
                        .collect();
                    let b_c = off_roots_singlets(s, &c, SA_SEED + 6, 0.1);
                    let (mut l_o, mut l_c, mut l_theta) = (
                        vec![0.0; K * count],
                        vec![0.0; vectors],
                        vec![0.0; K * n_rot],
                    );
                    let (mut products, mut residuals) = (vec![0; K], vec![0.0; K]);
                    let started = Instant::now();
                    block.solve(
                        held,
                        &mut *p.relaxed,
                        (&b_o, &b_c, &b_theta),
                        &p.diagonal,
                        TOLERANCE,
                        None,
                        &mut Lambda {
                            orbital: &mut l_o,
                            ci: &mut l_c,
                            theta: &mut l_theta,
                            products: &mut products,
                            residuals: &mut residuals,
                        },
                    )?;
                    println!(
                        "the CP solve: {:.2} s, residuals {residuals:?} after {products:?} \
                         products",
                        started.elapsed().as_secs_f64()
                    );
                    got.residuals = residuals;
                    got.products = products;
                    (l_o, l_c, l_theta)
                }
            };
            // ẇ a coordinate, summing to 0 over the roots, at Moving alone.
            let w_dot: Option<Vec<f64>> = (case == Case::Moving).then(|| {
                let raw = fd::direction(W_DOT_SEED, K * nr);
                raw.chunks(nr)
                    .flat_map(|d| {
                        let mean = d.iter().sum::<f64>() / nr as f64;
                        d.iter().map(move |x| 0.2 * (x - mean))
                    })
                    .collect()
            });
            for (host, device) in [
                (&h_x, &mut bufs.h_x),
                (&tau, &mut bufs.tau),
                (&w, &mut bufs.w),
                (&z_o, &mut bufs.z_o),
                (&z_c, &mut bufs.z_c),
            ] {
                upload(held, host, device, &mut bufs.host)?;
            }
            let integrals = (
                part(&bufs.h_x, 0, K * m2),
                part(&bufs.tau, 0, K * m2),
                part(&bufs.w, 0, K * qm2),
            );
            let lambda = (part(&bufs.z_o, 0, K * count), part(&bufs.z_c, 0, vectors));

            // The tangent.
            let started = Instant::now();
            let response = qd_tangents(
                held.gpu(0),
                &f,
                (&weights, &energies),
                (p.h_mo, p.b_mo),
                p.sets,
                &p.roots,
                integrals,
                (lambda.0, lambda.1, &cp, w_dot.as_deref()),
                (0, false),
                (
                    &mut part_mut(&mut bufs.h_dot, 0, K * m2),
                    &mut part_mut(&mut bufs.b_dot, 0, K * qm2),
                    &mut part_mut(&mut bufs.c_dot, 0, vectors),
                    &mut part_mut(&mut bufs.kappa, 0, K * m2),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            println!(
                "{case:?}: the tangents {:.2} s, max |θ| {:.3e}, max |κ_oo| {:.3e}",
                started.elapsed().as_secs_f64(),
                response.max_theta,
                response.inactive.max_kappa_oo
            );
            let h_dots = download(held, &bufs.h_dot, K * m2, &mut bufs.host)?;
            let b_dots = download(held, &bufs.b_dot, K * qm2, &mut bufs.host)?;
            let c_dots = download(held, &bufs.c_dot, vectors, &mut bufs.host)?;
            let kappas = download(held, &bufs.kappa, K * m2, &mut bufs.host)?;

            // H c at the point's H.
            let (h_eff, g) = active(&f, point, None);
            set_sigma(held, p.spare, (&h_eff, &g), &mut bufs.host)?;
            let sigmas = (&mut bufs.y, &mut bufs.sigma_scratch);
            let hc = sigma_of(
                held,
                p.spare,
                p.sets,
                &p.roots,
                nr * dim,
                sigmas,
                &mut bufs.host,
            )?;

            // The rotations' condition, every pair, and orthonormality.
            let root = |v: &[f64], r: usize| -> Vec<f64> { v[r * dim..][..dim].to_vec() };
            for j in 0..K {
                let (h_eff_dot, g_dot) = active(
                    &f,
                    point,
                    Some((&h_dots[j * m2..][..m2], &b_dots[j * qm2..][..qm2])),
                );
                set_sigma(held, p.spare, (&h_eff_dot, &g_dot), &mut bufs.host)?;
                let sigmas = (&mut bufs.y, &mut bufs.sigma_scratch);
                let h_dot_c = sigma_of(
                    held,
                    p.spare,
                    p.sets,
                    &p.roots,
                    nr * dim,
                    sigmas,
                    &mut bufs.host,
                )?;
                let cj = &c_dots[j * nr * dim..][..nr * dim];
                for r in 0..nr {
                    let own = dot(&root(cj, r), &root(&c, r)).abs();
                    got.worst_orthonormal = got.worst_orthonormal.max(own);
                }
                for ((r, s), rotating) in pairs().zip(&rotates) {
                    let terms = [
                        dot(&root(cj, s), &root(&hc, r)),
                        dot(&root(&hc, s), &root(cj, r)),
                        dot(&root(&c, s), &root(&h_dot_c, r)),
                    ];
                    let total: f64 = terms.iter().sum();
                    if *rotating {
                        got.worst_unequal = got.worst_unequal.max(total.abs());
                        if total.abs() > RESIDUAL_BAR {
                            got.misses.push(format!(
                                "coordinate {j} roots {r}, {s}: the rotation row {total:+.3e} \
                                 ({terms:?})"
                            ));
                        }
                    } else {
                        let miss = total.abs() / max_abs(&terms);
                        got.worst_equal = got.worst_equal.max(miss);
                        got.largest_coupling = got.largest_coupling.max(terms[2].abs());
                        if miss > CONDITION_BAR {
                            got.misses.push(format!(
                                "coordinate {j} roots {r}, {s}: the rotation condition {miss:.3e} \
                                 of its largest summand ({terms:?})"
                            ));
                        }
                    }
                    let both = dot(&root(cj, s), &root(&c, r)) + dot(&root(&c, s), &root(cj, r));
                    got.worst_orthonormal = got.worst_orthonormal.max(both.abs());
                }
            }

            // κ_oo's condition: f^SA's off-diagonal change along t_x.
            {
                let len = qd_outputs_len(&f, nr);
                let (mut value, mut rest) = split_at_mut(&mut scratch, len);
                let (mut along, mut work) = split_at_mut(&mut rest, K * len);
                let (at, dirs) = qd_builders_tangent(
                    held.gpu(0),
                    &f,
                    &weights,
                    (p.h_mo, p.b_mo),
                    p.sets,
                    &p.roots,
                    (
                        part(&bufs.h_dot, 0, K * m2),
                        part(&bufs.b_dot, 0, K * qm2),
                        part(&bufs.c_dot, 0, vectors),
                    ),
                    None,
                    (&mut value, &mut along),
                    &mut bufs.host,
                    &mut work,
                )?;
                let blocks = [(0, nc), (v0, nv)];
                let value_f = [
                    download(held, &at.shared.f_core, nc * nc, &mut bufs.host)?,
                    download(held, &at.shared.f_virt, nv * nv, &mut bufs.host)?,
                ];
                let mut tangents_f = Vec::with_capacity(K);
                for d in &dirs {
                    tangents_f.push([
                        download(held, &d.shared.f_core, nc * nc, &mut bufs.host)?,
                        download(held, &d.shared.f_virt, nv * nv, &mut bufs.host)?,
                    ]);
                }
                // The weight slot's part: Σ_r ẇ_r f^SA(e_r), f^SA affine in
                // the weights and ẇ summing to 0, onto each coordinate's
                // tangent.
                if let Some(w_dot) = &w_dot {
                    let mut one_hot = Vec::with_capacity(nr);
                    for r in 0..nr {
                        let at_w: Vec<f64> =
                            (0..nr).map(|s| if s == r { 1.0 } else { 0.0 }).collect();
                        let (at, _) = qd_builders_tangent(
                            held.gpu(0),
                            &f,
                            &at_w,
                            (p.h_mo, p.b_mo),
                            p.sets,
                            &p.roots,
                            (
                                part(&bufs.h_dot, 0, m2),
                                part(&bufs.b_dot, 0, qm2),
                                part(&bufs.c_dot, 0, nr * dim),
                            ),
                            None,
                            (&mut value, &mut along),
                            &mut bufs.host,
                            &mut work,
                        )?;
                        one_hot.push([
                            download(held, &at.shared.f_core, nc * nc, &mut bufs.host)?,
                            download(held, &at.shared.f_virt, nv * nv, &mut bufs.host)?,
                        ]);
                    }
                    for (j, tangent_f) in tangents_f.iter_mut().enumerate() {
                        for (b, block) in tangent_f.iter_mut().enumerate() {
                            for (e, t) in block.iter_mut().enumerate() {
                                *t += (0..nr)
                                    .map(|r| w_dot[j * nr + r] * one_hot[r][b][e])
                                    .sum::<f64>();
                            }
                        }
                    }
                }
                let bar = if w_dot.is_some() {
                    W_DOT_BAR
                } else {
                    CONDITION_BAR
                };
                for (j, tangent_f) in tangents_f.iter().enumerate() {
                    let kj = &kappas[j * m2..][..m2];
                    for (((first, width), fv), t) in blocks.iter().zip(&value_f).zip(tangent_f) {
                        let (first, width) = (*first, *width);
                        let (mut residual, mut largest) = (0.0_f64, 0.0_f64);
                        for a in 0..width {
                            for b in (0..width).filter(|&b| b != a) {
                                // (κᵀ f + f κ)_ab over the block.
                                let part: f64 = (0..width)
                                    .map(|k| {
                                        kj[(first + k) + m * (first + a)] * fv[k * width + b]
                                            + fv[a * width + k] * kj[(first + k) + m * (first + b)]
                                    })
                                    .sum();
                                let total = t[a * width + b];
                                residual = residual.max(total.abs());
                                largest = largest.max((total - part).abs()).max(part.abs());
                            }
                        }
                        if largest > 0.0 {
                            let miss = residual / largest;
                            got.worst_kappa_oo = got.worst_kappa_oo.max(miss);
                            got.largest_kappa_summand = got.largest_kappa_summand.max(largest);
                            if miss > bar {
                                got.misses.push(format!(
                                    "coordinate {j} block at {first}: f^SA's off-diagonal change \
                                     {residual:.3e}, {miss:.3e} of its larger summand {largest:.3e}"
                                ));
                            }
                        }
                    }
                }
            }
            got.energies.clone_from(&energies);
            got.solved = cp;
            got.response = response;

            // The refusals, on constructed inputs.
            if case == Case::Equal {
                let (device, _) = qd_tangents_scratch(&f, dim, nr, K)?;
                let refused =
                    |r: Result<QdResponse>| -> Refused { r.err().map(|e| (e.kind, e.to_string())) };
                macro_rules! call {
                    ($energies:expr, $host:expr, $scratch:expr) => {
                        refused(qd_tangents(
                            held.gpu(0),
                            &f,
                            (&weights, $energies),
                            (p.h_mo, p.b_mo),
                            p.sets,
                            &p.roots,
                            integrals,
                            (lambda.0, lambda.1, &[], None),
                            (0, false),
                            (
                                &mut part_mut(&mut bufs.h_dot, 0, K * m2),
                                &mut part_mut(&mut bufs.b_dot, 0, K * qm2),
                                &mut part_mut(&mut bufs.c_dot, 0, vectors),
                                &mut part_mut(&mut bufs.kappa, 0, K * m2),
                            ),
                            $host,
                            $scratch,
                        ))
                    };
                }
                let mut close = energies.clone();
                close[1] = close[0] + 1e-9;
                got.refusals.push((
                    "roots 1e-9 Eh apart",
                    call!(&close, &mut bufs.host, &mut scratch),
                ));
                got.refusals.push((
                    "a scratch a double short",
                    call!(
                        &energies,
                        &mut bufs.host,
                        &mut part_mut(&mut scratch, 0, device - 1)
                    ),
                ));
                got.refusals.push((
                    "no host end",
                    call!(&energies, &mut None::<PinnedBuf<f64>>, &mut scratch),
                ));
                let mut near = energies.clone();
                near[1] = near[0] + 1e-6;
                got.refusals.push((
                    "roots 1e-6 Eh apart",
                    call!(&near, &mut bufs.host, &mut scratch),
                ));
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<SaOutput, Case>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<SaOutput, Case>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The state average's plan, run once for the file's tests.
fn sa_plan(case: Case) -> &'static Plan<Run<SaOutput, Case>> {
    static PLANS: [OnceLock<Plan<Run<SaOutput, Case>>>; 3] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    PLANS[case as usize].get_or_init(|| water::run(SaProbe, case))
}

/// The defining conditions of `case`'s run, at the C++ file's bars.
fn expect_conditions(case: Case) {
    let got = &sa_plan(case).output(SaProbe).got;
    let response = &got.response;
    let pairs = ROOTS * (ROOTS - 1) / 2;
    let rotates: Vec<bool> = rotating_pairs(case.weights()).collect();
    println!(
        "{case:?} at E {:?}: the equal pairs' rotation condition {:.2e} of the largest summand \
         (the largest ⟨c_s|Ḣ|c_r⟩ {:.3e}), the unequal pairs' rows {:.2e} absolute, κ_oo's \
         {:.2e} (its larger summand to {:.3e}), orthonormality {:.2e}; max |θ| {:.3e}, \
         max |κ_oo| {:.3e}",
        got.energies,
        got.worst_equal,
        got.largest_coupling,
        got.worst_unequal,
        got.worst_kappa_oo,
        got.largest_kappa_summand,
        got.worst_orthonormal,
        response.max_theta,
        response.inactive.max_kappa_oo
    );
    assert!(
        got.misses.is_empty(),
        "past the bars:\n{}",
        got.misses.join("\n")
    );
    assert!(
        got.worst_orthonormal <= ORTHONORMAL_BAR,
        "the roots' orthonormality moves by {:.3e}",
        got.worst_orthonormal
    );
    assert_eq!(
        response.theta.len(),
        K * pairs,
        "every pair's θ a coordinate"
    );
    let mut solved = got.solved.iter();
    for (i, theta) in response.theta.iter().enumerate() {
        if rotates[i % pairs] {
            let s = solved.next().expect("a solved Θ a rotating pair");
            assert_eq!(theta, s, "θ {i} is the solve's as it comes");
        }
    }
    assert_eq!(response.max_theta, max_abs(&response.theta), "max |θ|");
    assert!(response.inactive.max_kappa_oo > 0.0, "κ_oo is taken");
    assert!(
        response.inactive.degenerate.is_empty(),
        "SC records no pair"
    );
    assert!(
        got.largest_kappa_summand > 0.0,
        "κ_oo's condition has a scale"
    );
    match case {
        Case::Equal => assert!(got.largest_coupling > 0.0, "an equal pair couples"),
        Case::Unequal | Case::Moving => {
            assert_eq!(got.residuals.len(), K, "a residual a column");
            for (x, r) in got.residuals.iter().enumerate() {
                assert!(
                    *r <= RESIDUAL_BAR,
                    "column {x}: the CP solve's unreduced residual {r:.3e}"
                );
            }
        }
    }
}

/// The module's doc: `DefiningConditionsEqualWeights`, the file's one
/// state-averaged case in the push gate (its SA solve two macro
/// iterations from the committed point).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn defining_conditions_at_equal_weights() {
    expect_conditions(Case::Equal);
}

/// The module's doc: `DefiningConditionsUnequalWeights`.
///
/// Slow (#4015): `defining_conditions_at_equal_weights` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn defining_conditions_at_unequal_weights() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    expect_conditions(Case::Unequal);
}

/// The module's doc: the weight slot, κ_oo's condition with ẇ's part a
/// ẇ-weighted sum of f^SA at the roots' one-hot weights (#4158).
///
/// Slow (#4158): `defining_conditions_at_equal_weights` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn kappa_oo_takes_the_weight_slot() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    expect_conditions(Case::Moving);
}

/// The module's doc: `Refusals`.
///
/// Slow (#4015): `defining_conditions_at_equal_weights` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn refusals() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let got = &sa_plan(Case::Equal).output(SaProbe).got;
    let expected: [(&str, ErrorKind, &[&str]); 4] = [
        (
            "roots 1e-9 Eh apart",
            ErrorKind::Numerical,
            &["roots 0 and 1", "Eh apart"],
        ),
        (
            "a scratch a double short",
            ErrorKind::InvalidConfig,
            &["the scratch is"],
        ),
        ("no host end", ErrorKind::InvalidConfig, &["the host end 0"]),
        (
            "roots 1e-6 Eh apart",
            ErrorKind::Numerical,
            &["roots 0 and 1 rotate", "along coordinate 0", "(past 10)"],
        ),
    ];
    assert_eq!(got.refusals.len(), expected.len(), "every refusal ran");
    for ((what, refused), (name, kind, says)) in got.refusals.iter().zip(expected) {
        assert_eq!(*what, name);
        let (k, message) = refused.as_ref().unwrap_or_else(|| panic!("{what}: taken"));
        println!("{what}: {k:?}: {message}");
        assert_eq!(*k, kind, "{what}: {message}");
        assert!(
            message.contains("nevpt2 QD tangents"),
            "{what} names the call: {message}"
        );
        for s in says {
            assert!(message.contains(s), "{what} says {s:?}: {message}");
        }
    }
}
