//! The QD-NEVPT2 coupling's pieces antisymmetric through the derivative
//! pass (tier 4, #3570; `docs/nevpt2_gradient.md`, "The coupling": bra P,
//! ket Q, d_PQ = −d_QP and h_PQ = h_QP; "The bars": every piece at 1e-10
//! of its norm), SC and PC, held on the nuclear gradients, not on the
//! multipliers; and d^CAS's and d^PT2's solves at each pair P < Q, the
//! same calls' results (#3895 folded them in from `nevpt2_nac_device.rs`,
//! which solved the same point for them).
//!
//! The point is `common::water`'s state-averaged water at SA3 of equal
//! weights (1/3 each), #3332's and #3569's: R from the QD energy there
//! (`nevpt2::state::Tenants::quasi_degenerate`, the contraction's own).
//! For every ordered pair (P, Q), P ≠ Q, of the three QD states, SC and
//! PC, [`nac::pair`] gives W^PQ, T^PQ and E_Q − E_P, then:
//!
//! - **h_PQ**: [`nac::numerator`] at W^PQ (the QD walk at
//!   `water::SA_PC_FLOOR`, #3332's), its multipliers, ζ and extra MO
//!   adjoint (h̄, Λ, X) through one pass, `gradient::Tenants::with_adjoint`
//!   at its mix ([`common::pass`]); **d^NEV** = h_PQ / (E_Q − E_P);
//! - **d^CAS and d^PT2**: D^PT2 at T^PQ over the diagonal QD call's kets,
//!   then [`nac::pieces`], each piece's multipliers through one pass,
//!   `gradient::Tenants::combination` at its pair coefficients, plus its
//!   basis-motion matrix's ½ G[M].
//!
//! Then for every pair P < Q: d^NEV, d^CAS and d^PT2 at (P, Q) against
//! minus those at (Q, P), and h_PQ against h_QP, each within [`BAR`] of
//! the piece's norm, taken as its largest over the contraction's three
//! pairs. The water is C₂ᵥ, so a pair whose states' irreps no nuclear
//! displacement connects has a piece that vanishes by symmetry (h_01 and
//! h_12 are 5e-8 and 2e-7 against h_02's 3e-2, the SA solve's stopping
//! point): its own norm is not the size of the sums the pass rounds, its
//! siblings' is. W^QP is W^PQ element for element and T^QP is −T^PQ,
//! so each piece at (Q, P) is the same arithmetic as at (P, Q) on the
//! negated, or the same, inputs: its solves' right-hand sides negated
//! (Krylov iterates are odd in b), D^PT2 linear in T, the pass linear in
//! its multipliers and P. What is left is the device's reduction order
//! between two runs of the same call, round-off at each solve's own
//! tolerance and the pass's sums, far under 1e-10 of a piece's norm.
//!
//! **The solves**, [`solves`], `nevpt2_nac_device.rs`'s
//! `sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_*`
//! cases, at each pair P < Q of the same run:
//!
//! - each solve's unreduced residual under its tolerance,
//!   `fb_mcscf::nac::tolerance` of the root gap ([`ROOT_GAP`]'s floor);
//! - d^PT2's pair coefficients all zero and its orbital right-hand side
//!   `D^PT2_pq − D^PT2_qp` at each packed pair, D^PT2 read back, within
//!   [`RHS`] of its largest: no T term, and no CI or rotation rows (the
//!   call hands the solve zeros there);
//! - at PC, at R the identity's columns, d^CAS's Z, z, Θ and basis-motion
//!   matrix against `fb_mcscf::nac::Tenants::combination` at the pair's
//!   one-pair T, `T_PQ = ½ = −T_QP`, at the same tolerance, within
//!   [`SAME`] of each one's largest: the same call, which holds T^PQ's bra
//!   P and ket Q to the CASSCF coupling's. d^CAS reads no contraction, so
//!   one contraction's run holds it.
//!
//! One plan a contraction, each built once for the binary and read by
//! both checks. Every case is the nightly's (`docs/testing.md`, "Slow
//! cases"): PC's (#4148), and the `_sc_and_pc` ones, which add SC's plan, a
//! second SA solve and every pair again.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::OnceLock;
use std::time::Instant;

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, fast_tests, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Plan, Slot, Step, StepStreams, View};
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::nevpt2::integrals::mo_blocks_least;
use fb_mcscf::nevpt2::lagrangian::Spans;
use fb_mcscf::nevpt2::nac::{
    self, Pieces, pc_pt2_transition_density, pc_scratch, sc_pt2_transition_density, sc_scratch,
};
use fb_mcscf::nevpt2::pc;
use fb_mcscf::nevpt2::qd::{pc_effective_hamiltonian, sc_effective_hamiltonian};
use fb_mcscf::nevpt2::sc::{Batch, class_energies_scratch};
use fb_mcscf::nevpt2::state::{self as qd_state, QdResults, Reference, Results};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

use crate::common;

use common::pass::{Functional, Pass};
use common::water::{
    self, Cas, Contraction, EriS, Run, SA_PC_FLOOR, Sa, SaPoint, Shared, TOLERANCE,
};

/// SA3 at equal weights, #3332's point.
const SA3: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
/// The coupled QD states, P < Q; each is run as (P, Q) and as (Q, P).
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
/// d_PQ + d_QP and h_PQ − h_QP, of the piece's largest norm over the
/// pairs (`docs/nevpt2_gradient.md`, "The bars"). Measured (CUDA, RTX
/// A6000): at most 8.2e-14, SC and PC.
const BAR: f64 = 1e-10;
/// The pieces' names, in [`Got::pieces`]' order.
const NAMES: [&str; 4] = ["h", "d^NEV", "d^CAS", "d^PT2"];
/// d^PT2's right-hand side against D^PT2's antisymmetric part, of its
/// largest: one `geam` of the same numbers.
const RHS: f64 = 1e-14;
/// d^CAS at the identity's R against the one-pair combination, of each
/// output's largest: the same call on the same T.
const SAME: f64 = 1e-12;
/// The floor the root gap's tolerance scales from.
const ROOT_GAP: f64 = 1e-2;

/// One piece's outputs read back: Z, z, Θ and the basis-motion matrix.
type Outputs = [Vec<f64>; 4];

/// One ordered pair's nuclear gradients: h_PQ, d^NEV, d^CAS and d^PT2,
/// each `n_atom × 3`; and at P < Q its solves.
struct Got {
    states: (usize, usize),
    pieces: [Vec<f64>; 4],
    solves: Option<Solves>,
}

/// d^CAS's and d^PT2's solves at a pair P < Q: [`nac::pieces`]' results;
/// d^PT2's right-hand side, and D^PT2's antisymmetric part packed; and at
/// PC, d^CAS's outputs at the identity's R beside the one-pair
/// combination's (d^CAS reads no contraction).
struct Solves {
    pieces: Pieces,
    rhs: (Vec<f64>, Vec<f64>),
    identity: Option<(Outputs, Outputs)>,
}

/// One piece's multipliers and basis motion on gpu0.
struct Into {
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    motion: DeviceBuf<f64>,
}

struct ProbeOutput {
    pass: Pass,
    sa: Sa,
    spans: Option<Spans>,
    energy: Option<qd_state::Spans>,
    nac: Option<fb_mcscf::nac::Spans>,
    d_pt2: DeviceBuf<f64>,
    /// d^CAS's, d^PT2's and the one-pair combination's.
    into: [Into; 3],
    /// h_PQ's h̄, Λ and X.
    sums: [DeviceBuf<f64>; 3],
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    got: Vec<Got>,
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
    let end = held
        .gpu(0)
        .stream()
        .download(end, &part(device, 0, len))?
        .sync()?;
    let got = end[..len].to_vec();
    *staging = Some(end);
    Ok(got)
}

/// The walks' scratch beside each other: the diagonal kets', the
/// density's and the numerator's QD walk backwards, `(device, pinned)`.
fn walks(s: &Shared<Contraction>) -> Result<(usize, usize)> {
    let c = s.functional().counts;
    let all = [
        class_energies_scratch(&c, Batch::Width(0))?,
        pc::class_energies_scratch(&c, Batch::Width(0), s.lwork)?,
        sc_scratch(&c, SA3.len(), Batch::Width(0))?,
        pc_scratch(&c)?,
        water::walks_scratch(s)?,
        water::qd_walks_scratch(s, SA3.len())?,
    ];
    Ok(all
        .into_iter()
        .fold((1, 1), |l, x| (l.0.max(x.0), l.1.max(x.1))))
}

/// ζ every pair r < s (`numerator`'s order) as the pass's pair matrix,
/// `ζ_sr` at `r + n s`; Θ every pair from the rotating ones'.
fn matrices(weights: &[f64], zeta: &[f64], theta: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = weights.len();
    let mut pairs = vec![0.0; n * n];
    let mut at = 0;
    for r in 0..n {
        for s in r + 1..n {
            pairs[r + n * s] = zeta[at];
            at += 1;
        }
    }
    let mut full = vec![0.0; n * (n - 1) / 2];
    let mut rotated = 0;
    for (at, rotates) in rotating_pairs(weights).enumerate() {
        if rotates {
            full[at] = theta[rotated];
            rotated += 1;
        }
    }
    (pairs, full)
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
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Contraction>, Self>,
    ) {
        let calls = [
            Cas::demands(s),
            mo_blocks_least(&s.dims, &s.functional().counts),
            Pass::demands(s, gpus),
        ];
        let (device, pinned) = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Contraction>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, f.n_mo(), w.n_act, w.n_core, s.dims.n_aux);
        let (dim, count, nr) = (s.dim(), s.count(), SA3.len());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The pass's tenants first, where its manager calls take them.
        let pass = Pass::new(s, budget, (&mut device, &mut pinned), nr)?;
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA3)?;
        let spans = Spans::qd(
            &mut device,
            &mut pinned,
            &f,
            (&s.alpha, &s.beta),
            (&s.dims, nr),
            walks(s)?,
        )?;
        let energy = qd_state::Spans::new(
            &mut device,
            &mut pinned,
            &s.dims,
            (0, nc, a),
            (dim, nr),
            s.extra == Contraction::Pc,
            |o| s.lwork(o),
        )?
        .quasi_degenerate(&mut device, &mut pinned, |o| s.lwork(o))?;
        let nac = fb_mcscf::nac::Spans::new(&mut device, &mut pinned, (n, m, nc, a), (nr, dim))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let into = || Into {
            z_o: budget.device(0, count),
            z_c: budget.device(0, nr * dim),
            motion: budget.device(0, n * n),
        };
        Ok(ProbeOutput {
            pass,
            sa,
            spans: Some(spans),
            energy: Some(energy),
            nac: Some(nac),
            d_pt2: budget.device(0, m * m),
            into: [into(), into(), into()],
            sums: [m * m, q * m * m, m * m].map(|len| budget.device(0, len)),
            info: budget.device::<i32>(0, 1),
            host: Some(budget.pinned(0, (q * m * m).max(n * n).max(nr * dim).max(count))),
            host_info: Some(budget.pinned::<i32>(0, 1)),
            got: Vec::new(),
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
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, f.n_mo(), w.n_act, w.n_core, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let packing = Pairs::new(m, nc, a)?;
        let mut lagrange = out.pass.carve(lease)?;
        let mut tenants = out.spans.take().expect("laid out once").carve(lease);
        let mut combining = out.nac.take().expect("laid out once").carve(lease);
        let ProbeOutput {
            pass,
            sa,
            energy,
            d_pt2,
            into,
            sums,
            info,
            host,
            host_info,
            got,
            ..
        } = out;
        sa.run(
            s,
            manager,
            held,
            lease,
            |held, mut p: SaPoint<'_, '_, '_>| {
                let nr = p.weights.len();
                pass.point(s, manager, held, &mut p)?;
                let contraction = s.extra;
                // R from the QD energy at the point.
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
                        e_nuc: w.e_nuc,
                    };
                    let spans = energy.take().expect("laid out once");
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
                let ordered = PAIRS
                    .iter()
                    .flat_map(|&(bra, ket)| [(bra, ket), (ket, bra)]);
                for (bra, ket) in ordered {
                    let label = format!("{contraction:?} ({bra}, {ket})");
                    let pair = nac::pair(&eigenvalues, &r, (bra, ket), false)?;
                    let started = Instant::now();

                    // h_PQ: the numerator's multipliers and sums, then the pass.
                    let (mut zc, mut z_o, mut z_c, mut zeta) = (
                        vec![0.0; m * m],
                        vec![0.0; count],
                        vec![0.0; nr * dim],
                        vec![0.0; nr * (nr - 1) / 2],
                    );
                    let mut theta = vec![0.0; rotating_pairs(p.weights).filter(|&r| r).count()];
                    let numerator = {
                        let (host_info, info) = (&mut *host_info, &mut *info);
                        let [h_bar, lambda, x] = &mut *sums;
                        nac::numerator(
                            &mut tenants,
                            manager,
                            (&s.dims, &s.basis),
                            held,
                            (p.c, p.h_ao, p.h_mo, p.b_mo),
                            (p.sets, (p.roots, Parity::None)),
                            (p.weights, &p.energies, &pair),
                            |gpu, qd, bars, lambda, handoff, host, scratch| {
                                water::qd_walk_at(
                                    SA_PC_FLOOR,
                                    contraction,
                                    gpu,
                                    &f,
                                    &pair.w,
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
                                &mut part_mut(h_bar, 0, m * m),
                                &mut part_mut(lambda, 0, q * m * m),
                                &mut part_mut(x, 0, m * m),
                            ),
                            (&mut zc, &mut z_o, &mut z_c, &mut theta, &mut zeta),
                        )?
                    };
                    let [h_bar, lambda, x] = &*sums;
                    let h_bar = download(held, h_bar, m * m, host)?;
                    let lambda = download(held, lambda, q * m * m, host)?;
                    let x = download(held, x, m * m, host)?;
                    let (zeta_pairs, theta) = matrices(p.weights, &zeta, &theta);
                    let numerated = started.elapsed();
                    let extra = MoAdjoint {
                        h_bar: &h_bar,
                        lambda: &lambda,
                        x: &x,
                    };
                    let h = pass.gradient(
                        &mut lagrange,
                        s,
                        manager,
                        held,
                        &p,
                        Functional::Adjoint(&numerator.lagrangian.mix, &zeta_pairs, &extra),
                        (&z_o, &z_c, &theta),
                        None,
                    )?;
                    let one_pass = started.elapsed() - numerated;

                    // D^PT2 at T^PQ over the diagonal QD call's kets.
                    tenants.qd_forward(
                        held.gpu(0),
                        (p.h_mo, p.b_mo),
                        (p.sets, (p.roots, Parity::None)),
                        p.weights,
                        |gpu, qd, end, scratch| {
                            let (blocks, all) = (qd.blocks(), qd.pairs());
                            let every: Vec<_> = all.iter().copied().map(Some).collect();
                            let diagonal: Vec<_> = (0..nr * nr)
                                .map(|at| (at / nr == at % nr).then_some(all[at]))
                                .collect();
                            let counts = &f.counts;
                            let batch = Batch::Width(0);
                            match contraction {
                                Contraction::Sc => {
                                    let kets: Vec<_> = sc_effective_hamiltonian(
                                        gpu,
                                        counts,
                                        &blocks,
                                        &diagonal,
                                        &[],
                                        batch,
                                        end,
                                        scratch,
                                    )?
                                    .into_iter()
                                    .flatten()
                                    .collect();
                                    sc_pt2_transition_density(
                                        gpu, counts, &blocks, &every, &kets, &pair.t, batch, end,
                                        scratch, d_pt2,
                                    )
                                }
                                Contraction::Pc => {
                                    let kets: Vec<_> = pc_effective_hamiltonian(
                                        gpu,
                                        counts,
                                        &blocks,
                                        &diagonal,
                                        &[],
                                        batch,
                                        SA_PC_FLOOR,
                                        end,
                                        host_info,
                                        scratch,
                                        info,
                                    )?
                                    .into_iter()
                                    .flatten()
                                    .collect();
                                    pc_pt2_transition_density(
                                        gpu, counts, &every, &kets, &pair.t, end, scratch, d_pt2,
                                    )
                                }
                            }
                        },
                    )?;
                    let at_solves = bra < ket;
                    let d = match at_solves {
                        true => download(held, d_pt2, m * m, host)?,
                        false => Vec::new(),
                    };

                    // d^CAS and d^PT2: their multipliers, then a pass each.
                    let [cas, pt2, one] = &mut *into;
                    let mut thetas = [vec![0.0; nr * (nr - 1) / 2], vec![0.0; nr * (nr - 1) / 2]];
                    let got_pieces = {
                        let [cas_theta, pt2_theta] = &mut thetas;
                        let (e_core, space) = pass.space(s);
                        nac::pieces(
                            &mut combining,
                            manager,
                            (&s.dims, &s.basis),
                            held,
                            (p.h_ao, p.c, m),
                            (nc, a),
                            (e_core, &space),
                            ((p.sets, p.roots), &p.energies),
                            (&pair, part(d_pt2, 0, m * m)),
                            (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                            [
                                (
                                    &mut part_mut(&mut cas.z_o, 0, count),
                                    &mut part_mut(&mut cas.z_c, 0, nr * dim),
                                    cas_theta,
                                    &mut part_mut(&mut cas.motion, 0, n * n),
                                ),
                                (
                                    &mut part_mut(&mut pt2.z_o, 0, count),
                                    &mut part_mut(&mut pt2.z_c, 0, nr * dim),
                                    pt2_theta,
                                    &mut part_mut(&mut pt2.motion, 0, n * n),
                                ),
                            ],
                        )?
                    };
                    let rhs = match at_solves {
                        true => download(held, &combining.rhs(), count, host)?,
                        false => Vec::new(),
                    };
                    let mut through = Vec::new();
                    for ((piece, theta), combined) in [&*cas, &*pt2]
                        .into_iter()
                        .zip(&thetas)
                        .zip([&got_pieces.cas, &got_pieces.pt2])
                    {
                        let z_o = download(held, &piece.z_o, count, host)?;
                        let z_c = download(held, &piece.z_c, nr * dim, host)?;
                        let motion = download(held, &piece.motion, n * n, host)?;
                        through.push(pass.gradient(
                            &mut lagrange,
                            s,
                            manager,
                            held,
                            &p,
                            Functional::Combination(&combined.pairs),
                            (&z_o, &z_c, theta),
                            Some(&motion),
                        )?);
                    }
                    let [d_cas, d_pt2_nuclear]: [Vec<f64>; 2] =
                        through.try_into().unwrap_or_else(|_| unreachable!());
                    let d_nev = h.iter().map(|x| x / pair.ediff).collect();
                    println!(
                        "{label}: E_Q − E_P {:.6e}, ω {}, h_PQ's Z-vector {:.2e} in {} products; \
                     d^CAS {:.2e} in {}, d^PT2 {:.2e} in {}; the numerator {:.1} s, one pass \
                     {:.1} s, the pair {:.1} s",
                        pair.ediff,
                        numerator.lagrangian.omega,
                        numerator.lagrangian.residual,
                        numerator.lagrangian.products,
                        got_pieces.cas.residual,
                        got_pieces.cas.products,
                        got_pieces.pt2.residual,
                        got_pieces.pt2.products,
                        numerated.as_secs_f64(),
                        one_pass.as_secs_f64(),
                        started.elapsed().as_secs_f64()
                    );

                    // At P < Q: d^PT2's right-hand side against D^PT2's
                    // antisymmetric part, and at PC, at the identity's R,
                    // d^CAS against the one-pair combination: the same call.
                    let solves = match at_solves {
                        false => None,
                        true => {
                            let mut want = vec![0.0; count];
                            for qq in 0..m {
                                for pp in qq + 1..m {
                                    if let Some(at) = packing.position(pp, qq) {
                                        want[at] = d[pp + m * qq] - d[qq + m * pp];
                                    }
                                }
                            }
                            let mut identity = None;
                            if contraction == Contraction::Pc {
                                let unit: Vec<f64> = (0..nr * nr)
                                    .map(|at| f64::from(u8::from(at % nr == at / nr)))
                                    .collect();
                                let at_unit = nac::pair(&eigenvalues, &unit, (bra, ket), false)?;
                                let mut thetas =
                                    [vec![0.0; nr * (nr - 1) / 2], vec![0.0; nr * (nr - 1) / 2]];
                                let [cas_theta, pt2_theta] = &mut thetas;
                                let (e_core, space) = pass.space(s);
                                let unit_pieces = nac::pieces(
                                    &mut combining,
                                    manager,
                                    (&s.dims, &s.basis),
                                    held,
                                    (p.h_ao, p.c, m),
                                    (nc, a),
                                    (e_core, &space),
                                    ((p.sets, p.roots), &p.energies),
                                    (&at_unit, part(d_pt2, 0, m * m)),
                                    (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                                    [
                                        (
                                            &mut part_mut(&mut cas.z_o, 0, count),
                                            &mut part_mut(&mut cas.z_c, 0, nr * dim),
                                            cas_theta,
                                            &mut part_mut(&mut cas.motion, 0, n * n),
                                        ),
                                        (
                                            &mut part_mut(&mut pt2.z_o, 0, count),
                                            &mut part_mut(&mut pt2.z_c, 0, nr * dim),
                                            pt2_theta,
                                            &mut part_mut(&mut pt2.motion, 0, n * n),
                                        ),
                                    ],
                                )?;
                                let from_pieces = [
                                    download(held, &cas.z_o, count, host)?,
                                    download(held, &cas.z_c, nr * dim, host)?,
                                    thetas[0].clone(),
                                    download(held, &cas.motion, n * n, host)?,
                                ];
                                let mut t = vec![0.0; nr * nr];
                                t[bra + nr * ket] = 0.5;
                                t[ket + nr * bra] = -0.5;
                                let mut theta = vec![0.0; nr * (nr - 1) / 2];
                                combining.combination(
                                    manager,
                                    (&s.dims, &s.basis),
                                    held,
                                    (p.h_ao, p.c, m),
                                    (nc, a),
                                    (e_core, &space),
                                    ((p.sets, p.roots), &p.energies),
                                    (&t, None),
                                    (&mut *p.relaxed, &p.diagonal, unit_pieces.tolerance),
                                    (
                                        &mut part_mut(&mut one.z_o, 0, count),
                                        &mut part_mut(&mut one.z_c, 0, nr * dim),
                                        &mut theta,
                                    ),
                                    &mut part_mut(&mut one.motion, 0, n * n),
                                )?;
                                let direct = [
                                    download(held, &one.z_o, count, host)?,
                                    download(held, &one.z_c, nr * dim, host)?,
                                    theta,
                                    download(held, &one.motion, n * n, host)?,
                                ];
                                identity = Some((from_pieces, direct));
                            }
                            Some(Solves {
                                pieces: got_pieces,
                                rhs: (rhs, want),
                                identity,
                            })
                        }
                    };
                    got.push(Got {
                        states: (bra, ket),
                        pieces: [h, d_nev, d_cas, d_pt2_nuclear],
                        solves,
                    });
                }
                Ok(())
            },
        )?;
        Ok(())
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

/// The Euclidean norm.
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The plan at `contraction`, built once for the binary: the SA3 point's
/// solve and every ordered pair's pieces are the cost, and both checks
/// read them.
fn plan(contraction: Contraction) -> &'static Plan<Run<ProbeOutput, Contraction>> {
    static PLANS: [OnceLock<Plan<Run<ProbeOutput, Contraction>>>; 2] =
        [OnceLock::new(), OnceLock::new()];
    let at = match contraction {
        Contraction::Sc => 0,
        Contraction::Pc => 1,
    };
    PLANS[at].get_or_init(|| water::run(Probe, contraction))
}

/// Each piece at (P, Q) against minus (or, h, plus) its (Q, P), within
/// [`BAR`] of its scale (the module's doc).
fn antisymmetric(contraction: Contraction) {
    let got = &plan(contraction).output(Probe).got;
    assert_eq!(got.len(), PAIRS.len() * 2);
    let find = |states: (usize, usize)| {
        got.iter()
            .find(|g| g.states == states)
            .expect("every ordered pair ran")
    };
    let mut failed = Vec::new();
    // Each piece's scale: its largest norm over the three pairs.
    let scale: Vec<f64> = (0..NAMES.len())
        .map(|k| {
            PAIRS
                .iter()
                .map(|&states| norm(&find(states).pieces[k]))
                .fold(0.0, f64::max)
        })
        .collect();
    for (bra, ket) in PAIRS {
        let (pq, qp) = (find((bra, ket)), find((ket, bra)));
        for (k, name) in NAMES.into_iter().enumerate() {
            // h is symmetric in P and Q; every other piece antisymmetric.
            let sign = if k == 0 { -1.0 } else { 1.0 };
            let (x, y) = (&pq.pieces[k], &qp.pieces[k]);
            let off: Vec<f64> = x.iter().zip(y).map(|(x, y)| x + sign * y).collect();
            let off = norm(&off);
            println!(
                "{contraction:?} ({bra}, {ket}): ‖{name}_PQ {} {name}_QP‖ {off:.2e}, ‖{name}_PQ‖ \
                 {:.3e}, the scale {:.3e}: {:.2e}",
                if k == 0 { "−" } else { "+" },
                norm(x),
                scale[k],
                off / scale[k]
            );
            if off.is_nan() || off > BAR * scale[k] {
                failed.push(format!(
                    "{contraction:?} ({bra}, {ket}) {name}: {:.3e}",
                    off / scale[k]
                ));
            }
        }
    }
    for (k, name) in NAMES.into_iter().enumerate() {
        assert!(
            scale[k] > 0.0,
            "{contraction:?}: every pair's {name} is zero"
        );
    }
    assert!(
        failed.is_empty(),
        "pieces at (P, Q) and (Q, P) apart past {BAR:e} of their scale: {failed:?}"
    );
}

/// The largest |x|.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// d^CAS's and d^PT2's solves at each pair P < Q (the module's doc,
/// "The solves"), `nevpt2_nac_device.rs`'s cases.
pub(crate) fn solves(contraction: Contraction) {
    let got = &plan(contraction).output(Probe).got;
    let solved: Vec<_> = got
        .iter()
        .filter_map(|g| g.solves.as_ref().map(|x| (g.states, x)))
        .collect();
    assert_eq!(solved.len(), PAIRS.len());
    for ((bra, ket), g) in solved {
        let label = format!("{contraction:?} ({bra}, {ket})");
        let p = &g.pieces;
        assert!(
            p.root_gap.is_finite() && p.root_gap > 0.0,
            "{label}: the root gap"
        );
        assert_eq!(
            p.tolerance,
            fb_mcscf::nac::tolerance(TOLERANCE, p.root_gap),
            "{label}: the tolerance"
        );
        assert!(p.tolerance >= TOLERANCE * ROOT_GAP, "{label}");
        assert!(p.cas.residual <= p.tolerance, "{label}: d^CAS's residual");
        assert!(p.pt2.residual <= p.tolerance, "{label}: d^PT2's residual");
        assert!(
            p.cas.pairs.iter().any(|x| *x != 0.0),
            "{label}: d^CAS's T^PQ couples a pair"
        );
        assert!(
            p.pt2.pairs.iter().all(|x| *x == 0.0),
            "{label}: d^PT2 has no T term"
        );
        let (rhs, want) = &g.rhs;
        let off = rhs
            .iter()
            .zip(want)
            .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        println!(
            "{label}: d^PT2's right-hand side off D^PT2's antisymmetric part {off:.2e} (max {:.2e})",
            largest(want)
        );
        assert!(largest(want) > 0.0, "{label}: D^PT2 is not zero");
        assert!(
            off <= RHS * largest(want),
            "{label}: d^PT2's right-hand side"
        );
        assert_eq!(
            g.identity.is_some(),
            contraction == Contraction::Pc,
            "{label}: the identity's R is PC's"
        );
        if let Some((pieces, direct)) = &g.identity {
            for (k, (x, y)) in pieces.iter().zip(direct).enumerate() {
                let off = x
                    .iter()
                    .zip(y)
                    .fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
                println!(
                    "{label}: at the identity's R, output {k} off the one-pair combination's {off:.2e} \
                     (max {:.2e})",
                    largest(y)
                );
                assert!(
                    off <= SAME * largest(y),
                    "{label}: output {k} at the identity's R"
                );
            }
        }
    }
}

/// Slow (#4148): `nevpt2_coupling_device.rs`'s
/// `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_s_coupling_pieces_are_antisymmetric_through_the_pass_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    antisymmetric(Contraction::Pc);
}

/// SC beside PC: SC's plan is a second SA3 solve and every pair again, so
/// the nightly's; the PC case above is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_s_coupling_pieces_are_antisymmetric_through_the_pass_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        antisymmetric(contraction);
    }
}
