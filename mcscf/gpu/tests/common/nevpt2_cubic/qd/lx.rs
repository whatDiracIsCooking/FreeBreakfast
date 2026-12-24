//! The NEVPT2 cubic harness's L[W^P]_x at the unequal-weight QD point
//! (`docs/nevpt2_cubic.md`, "A QD state", term (i)'s Lagrangian), SC and
//! PC, PC at [`PC_FLOOR`]: the gradient over the parameters x = (κ_nr,
//! {ξ_r}, Θ, κ_oo) of
//!
//! ```text
//! L = E_ρ + Z·g_SA + Σ_r 2 w_r z_r·(H − E_r) c_r + Σ_{r<s} p_sr ⟨c_s|H|c_r⟩
//!     + E_corr[W^P] + Φ^SA,    p_sr = 2 (w_r − w_s) Θ_sr + ζ_sr
//! ```
//!
//! at a [`Qd`]'s multipliers held, at a moved point ([`evaluate`]), the QD
//! sibling of `b.rs`'s `lagrangian_gradient`.
//!
//! **The rows** ([`n_param`]): κ_nr over `Pairs`' packed order, each root's
//! full layout side by side, a row a rotating pair r < s, then κ_oo over
//! `b::inactive_pairs`. Each orbital row is the packed ∂L/∂κ_pq (p > q)
//! along C′ e^K, each root's along ξ_r (c_r → c_r + ξ_r, ξ_r off every
//! root: Q g_r, Q = 1 − Σ_s c_s c_sᵀ, g_r = ∂L/∂c_r over the roots taken
//! apart), and the pair's along θ_sr, c_r → c_r + θ c_s, c_s → c_s − θ
//! c_r: τ_sr = c_s·g_r − c_r·g_s. Each is the derivative in the moved
//! point's own frame (C′ e^K, e^𝒦 c′, [`moved_along`]).
//!
//! **L_x at a moved point** (C′, c′, the manager, h and B at R; B in the
//! manager's gauge, the one `orbital_source` contracts Λ against):
//!
//! - **E_corr + Φ**: `qd_adjoint` at W^P over the contraction's walk
//!   backwards, `zc::adjoint` at the weights and the held z^c added onto
//!   it, and `orbital_source` over the sums: A's entries on the orbital
//!   rows, ȳ_r onto g_r.
//! - **The CAS terms**, G(Γ) = 2 (F − Fᵀ) at C′ and the RDMs Γ, the core
//!   once (`fock::build`), affine in Γ: the orbital rows G(Γ) + G′_Z +
//!   [K(Z), G(γ_SA)] + A, Γ = Σ_r ρ_r γ_r + Σ_r w_r ½ (γ(c_r + u_r) −
//!   γ(c_r − u_r)) + Σ_{r<s} p_sr ¼ (γ(c_r + c_s) − γ(c_r − c_s)), u_r =
//!   z_r − (z_r·c_r) c_r, each a quadratic form of its vector, so the CI
//!   terms' orbital gradients exactly, the core cancelled where the trace
//!   is 0; G′_Z the derivative of G(γ_SA) along C′ (1 + ε K(Z)), [K, G]
//!   its frame term (`b.rs`'s, the run's Q2). And g_r is 2 ρ_r H c_r +
//!   ȳ_r plus 2 w_r H′_Z c_r, w_r (2 (H − E_r) z_r − 4 (z_r·c_r) (H − E_r)
//!   c_r) and Σ_s p_rs H c_s, H the active space's Hamiltonian at C′ (one
//!   sigma a vector), H′_Z along the same line. G′_Z and H′_Z are `b.rs`'s
//!   five-point stencil at max |ε K(Z)| = 0.1, exact for F and H, of
//!   degree four in C, to rounding.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::rdm::{self, Parity};
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::nevpt2::adjoint::orbital_source;
use fb_mcscf::nevpt2::{qd_adjoint, zc};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

use super::super::super::pass::{download, upload};
use super::super::super::water::{
    self, Cas, Contraction, EriS, QdMoved, QdMultipliers, Run, Sa, SaPoint, Shared,
};
use super::super::super::{kappa_of, rotated};
use super::super::b::{inactive_pairs, product};
use super::super::point::PC_FLOOR;
use super::point::{Point, Qd, turned};

/// The stencil's offsets and weights, d/dε F = Σ_k w_k F(o_k s) / (12 s).
const STENCIL: [(f64, f64); 4] = [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)];
/// The stencil's reach: max |s K(Z)|.
const REACH: f64 = 0.1;

/// The rows' blocks: κ_nr's packed pairs, the roots' full layouts, the
/// rotating pairs and κ_oo's pairs.
pub fn blocks(p: &Point) -> [usize; 4] {
    let w = &p.water;
    let pairs = Pairs::new(w.n_mo, w.n_core, w.n_act).expect("the point's pairs");
    let rotating = rotating_pairs(&p.weights).filter(|&r| r).count();
    [
        pairs.count(),
        p.roots.len(),
        rotating,
        inactive_pairs(w.n_mo, (w.n_core, w.n_act)).len(),
    ]
}

/// The point's parameters, [`blocks`]' sum.
pub fn n_param(p: &Point) -> usize {
    blocks(p).iter().sum()
}

/// `(c, roots)` moved by `t` along the parameter vector `v` ([`n_param`]'s
/// rows): C e^{t K}, K over κ_nr's and κ_oo's rows, and e^{t 𝒦} over the
/// roots ([`turned`]), 𝒦's ξ_r the root rows' part off every root and
/// θ_sr the pair rows.
pub fn moved_along(
    p: &Point,
    (c, roots): (&[f64], &[f64]),
    v: &[f64],
    t: f64,
) -> (Vec<f64>, Vec<f64>) {
    let w = &p.water;
    let (m, n) = (w.n_mo, w.c.len() / w.n_mo);
    let nr = p.weights.len();
    let dim = roots.len() / nr;
    let [count, len, _, _] = blocks(p);
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the point's pairs");
    let mut k = kappa_of(&pairs, m, &v[..count]);
    let mut rest = v[count..].iter();
    let ci: Vec<f64> = rest.by_ref().take(len).copied().collect();
    let mut rotates = rotating_pairs(&p.weights);
    let mut theta = vec![0.0; nr * nr];
    for r in 0..nr {
        for s in r + 1..nr {
            if rotates.next() == Some(true) {
                let x = *rest.next().expect("a row a rotating pair");
                theta[s + nr * r] = x;
                theta[r + nr * s] = -x;
            }
        }
    }
    for (&(pp, q), x) in inactive_pairs(m, (w.n_core, w.n_act)).iter().zip(rest) {
        k[pp + m * q] = *x;
        k[q + m * pp] = -x;
    }
    // ċ_r = ξ_r + Σ_s θ_sr c_s, ξ_r the root row off every root, so that
    // `turned`'s 𝒦 is this one.
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let root = |r: usize| &roots[r * dim..(r + 1) * dim];
    let mut c_dot = vec![0.0; nr * dim];
    for r in 0..nr {
        let mut xi = ci[r * dim..(r + 1) * dim].to_vec();
        for s in 0..nr {
            let along = dot(root(s), &xi);
            xi.iter_mut()
                .zip(root(s))
                .for_each(|(x, c)| *x -= along * c);
        }
        for s in 0..nr {
            let th = theta[s + nr * r];
            xi.iter_mut().zip(root(s)).for_each(|(x, c)| *x += th * c);
        }
        for (o, x) in c_dot[r * dim..(r + 1) * dim].iter_mut().zip(xi) {
            *o = t * x;
        }
    }
    (rotated(c, n, m, &k, t), turned(roots, nr, &c_dot))
}

/// What one evaluation leaves: L_x ([`n_param`]'s rows), each of L's
/// six terms' share of it (`QdTerms::all`'s order less L; they sum to
/// L_x), and L's terms (`QdTerms::all`'s order) at each of the job's moves
/// by `QdMoved`.
pub struct Evaluated {
    pub gradient: Vec<f64>,
    pub shares: Vec<Vec<f64>>,
    pub values: Vec<[f64; 7]>,
}

/// One evaluation's inputs at the plan's geometry.
struct Job {
    weights: Vec<f64>,
    contraction: Contraction,
    w: Vec<f64>,
    /// Z, z, z^c, Θ and ζ.
    multipliers: [Vec<f64>; 5],
    c: Vec<f64>,
    roots: Vec<f64>,
    /// The moves L is valued at: C′ e^{t K_v}, e^{t 𝒦_v} c′ each.
    moves: Vec<(Vec<f64>, Vec<f64>)>,
}

/// L_x at R₀ + `r` (bohr, `3 A + k`) and `(c, roots)` (`n_ao × n_mo` and
/// every root's side by side) under `qd`'s contraction and multipliers,
/// and L's terms at each of `moves` (`(v, t)`, [`moved_along`] from
/// there): one plan at R, its SA solve there (from `c`) for the bus's
/// strings, h_AO and V_nn, none of its own point read.
///
/// # Panics
/// If the plan fails, or under PC a move's dropped counts are not the
/// point's.
pub fn evaluate(
    p: &Point,
    qd: &Qd,
    r: &[f64],
    (c, roots): (&[f64], &[f64]),
    moves: &[(Vec<f64>, f64)],
) -> Evaluated {
    let water = p.water_at(r, c.to_vec());
    let job = Job {
        weights: p.weights.clone(),
        contraction: qd.contraction,
        w: qd.w.clone(),
        multipliers: [&qd.z_o, &qd.z_c, &qd.zc, &qd.theta, &qd.zeta].map(|v| v.to_vec()),
        c: c.to_vec(),
        roots: roots.to_vec(),
        moves: (moves.iter())
            .map(|(v, t)| moved_along(p, (c, roots), v, *t))
            .collect(),
    };
    let plan = water::run_on(water, p.case.bases, Probe, job);
    let got = (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
    for (k, dropped) in got.2.iter().enumerate() {
        assert_eq!(
            dropped, &qd.dropped,
            "the move {k}'s dropped counts are not the point's: the floor {PC_FLOOR:e} is not \
             clear of a mode there"
        );
    }
    Evaluated {
        gradient: got.0,
        shares: got.1,
        values: got.3,
    }
}

/// The active space and the Fock at the orbitals held.
struct Fock {
    e_core: f64,
    /// The generalized F, `n_mo²`.
    f: Vec<f64>,
    h_eff: Vec<f64>,
    eri: Vec<f64>,
}

/// 2 (F − Fᵀ).
fn antisymmetric(f: &[f64], m: usize) -> Vec<f64> {
    (0..m * m)
        .map(|at| {
            let (p, q) = (at % m, at / m);
            2.0 * (f[p + m * q] - f[q + m * p])
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The probe's own buffers on gpu0.
struct Bufs {
    c: DeviceBuf<f64>,
    c_moved: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    sigma: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    a: DeviceBuf<f64>,
    zc: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    integrals: [DeviceBuf<f64>; 4],
    matrices: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    work: Vec<f64>,
}

impl Bufs {
    /// [`Fock`] at the orbitals in `c_moved` when `moved`, else `c`, and
    /// the RDMs in γ.
    fn fock_at<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        moved: bool,
    ) -> Result<Fock> {
        let w = &s.water;
        let (n, m, a, nc) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core);
        let count = s.count();
        let c = part(if moved { &self.c_moved } else { &self.c }, 0, n * m);
        let [h_eff, eri, ppaa, papa] = &mut self.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (p.h_ao, c, m),
            (nc, a),
            w.e_nuc,
            (&mut *p.work, &mut *p.slab),
            &mut into,
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let end = self.host.take().expect("the host end is home");
        let (_, end) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (p.h_ao, c, m),
            (nc, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, end),
            &mut matrices,
        )?;
        self.host = Some(end);
        Ok(Fock {
            e_core,
            f: download(held, &mut self.host, &self.matrices[2], m * m)?,
            h_eff: download(held, &mut self.host, &self.integrals[0], a * a)?,
            eri: download(held, &mut self.host, &self.integrals[1], a.pow(4))?,
        })
    }

    /// γ and Γ of `x` on the host.
    fn rdms<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        p: &SaPoint<'_, '_, '_>,
        x: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let a = s.water.n_act;
        upload(held, &mut self.host, x, &mut self.vector)?;
        rdm::rdm12(
            held.gpu(0),
            p.sets,
            CiLayout::Full,
            &[1.0],
            &part(&self.vector, 0, x.len()),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut self.scratch,
        )?;
        Ok((
            download(held, &mut self.host, &self.gamma, a * a)?,
            download(held, &mut self.host, &self.gamma2, a.pow(4))?,
        ))
    }

    /// The RDMs `(g1, g2)` up into γ.
    fn hold_rdms(&mut self, held: &mut Held<'_>, (g1, g2): (&[f64], &[f64])) -> Status {
        upload(held, &mut self.host, g1, &mut self.gamma)?;
        upload(held, &mut self.host, g2, &mut self.gamma2)
    }

    /// H x over the active space `fock` holds.
    fn sigma<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        fock: &Fock,
        x: &[f64],
    ) -> Result<Vec<f64>> {
        let dim = s.dim();
        let end = self.host.take().expect("the host end is home");
        let end = (p.spare)
            .set_integrals(
                held.gpu(0).stream(),
                fock.e_core,
                &fock.h_eff,
                &fock.eri,
                end,
            )?
            .sync()?;
        self.host = Some(end);
        upload(held, &mut self.host, x, &mut self.vector)?;
        p.spare.apply(
            held.gpu(0),
            p.sets.0,
            p.sets.1,
            CiLayout::Full,
            &part(&self.vector, 0, dim),
            &mut part_mut(&mut self.sigma, 0, dim),
            &mut self.scratch,
        )?;
        download(held, &mut self.host, &self.sigma, dim)
    }

    /// L_x at the job's point (the module's doc), or with `only` one of
    /// L's terms' share (`QdTerms::all`'s order less L).
    #[allow(clippy::too_many_lines, reason = "L_x, term by term")]
    fn gradient(
        &mut self,
        s: &Shared<Job>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        b_rows: &[f64],
        only: Option<usize>,
    ) -> Result<Vec<f64>> {
        let f = s.functional();
        let job = &s.extra;
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let (mm, dim, nr) = (m * m, s.dim(), job.weights.len());
        let on = |term: usize| only.is_none_or(|o| o == term);
        let held_or_zero = |k: usize, term: usize| {
            let v = &job.multipliers[k];
            if on(term) {
                v.clone()
            } else {
                vec![0.0; v.len()]
            }
        };
        let (z_o, z_c) = (&held_or_zero(0, 2), &held_or_zero(1, 3));
        let [_, _, zc_held, theta, zeta] = &job.multipliers;
        let weights = &job.weights;
        let pairs = Pairs::new(m, nc, a)?;
        let host_h = water::host_h_mo(n, &w.h, &job.c, m);
        let host_b = water::host_b_mo(&s.dims, &s.basis, b_rows, &job.c, m);
        upload(held, &mut self.host, &job.c, &mut self.c)?;
        upload(held, &mut self.host, &job.roots, &mut self.vectors)?;
        upload(held, &mut self.host, &host_h, &mut self.h_mo)?;
        upload(held, &mut self.host, &host_b, &mut self.b_mo)?;
        upload(held, &mut self.host, zc_held, &mut self.zc)?;

        // E_corr[W] backwards over the contraction's QD walk, then Φ^SA's
        // at the held z^c added, then A over the sums.
        if !on(1) {
            upload(held, &mut self.host, &vec![0.0; mm], &mut self.h_bar)?;
            upload(held, &mut self.host, &vec![0.0; q * mm], &mut self.lambda)?;
            upload(held, &mut self.host, &vec![0.0; nr * dim], &mut self.y)?;
        } else {
            let gpu = held.gpu(0);
            let Bufs {
                h_mo,
                b_mo,
                vectors,
                arrays,
                bars,
                h_bar,
                lambda,
                y,
                host,
                host_info,
                info,
                scratch,
                ..
            } = &mut *self;
            qd_adjoint::qd_adjoint(
                gpu,
                &f,
                weights,
                (part(h_mo, 0, mm), part(b_mo, 0, q * mm)),
                p.sets,
                (&part(vectors, 0, nr * dim), Parity::None),
                |built, energy_bars, onto, handoff, host, scratch| {
                    water::qd_walk_at(
                        PC_FLOOR,
                        job.contraction,
                        gpu,
                        &f,
                        &job.w,
                        built,
                        energy_bars,
                        onto,
                        handoff,
                        host,
                        scratch,
                        (host_info, info),
                    )
                },
                (arrays, bars),
                (
                    &mut part_mut(h_bar, 0, mm),
                    &mut part_mut(lambda, 0, q * mm),
                    &mut part_mut(y, 0, nr * dim),
                ),
                host,
                scratch,
            )?;
        }
        if on(5) {
            zc::adjoint(
                held.gpu(0),
                &f,
                (part(&self.h_mo, 0, mm), part(&self.b_mo, 0, q * mm)),
                (&mut *p.spare, p.sets),
                (weights, part(&self.vectors, 0, nr * dim)),
                part(&self.zc, 0, mm),
                (
                    &mut part_mut(&mut self.h_bar, 0, mm),
                    &mut part_mut(&mut self.lambda, 0, q * mm),
                    &mut part_mut(&mut self.y, 0, nr * dim),
                    &mut part_mut(&mut self.w_act, 0, a * a),
                ),
                (&mut self.host, &mut self.work),
                &mut self.scratch,
            )?;
        }
        orbital_source(
            manager,
            (&s.dims, &s.basis),
            held,
            &f,
            part(&self.c, 0, n * m),
            (
                part(&self.h_mo, 0, mm),
                part(&self.h_bar, 0, mm),
                part(&self.lambda, 0, q * mm),
            ),
            (
                &mut part_mut(&mut self.x, 0, mm),
                &mut part_mut(&mut self.a, 0, mm),
            ),
            &mut self.host,
            &mut self.scratch,
        )?;
        let a_n = download(held, &mut self.host, &self.a, mm)?;
        let y_n = download(held, &mut self.host, &self.y, nr * dim)?;

        // The pairs' coefficients p_sr, the full matrix (p_rs = p_sr).
        let mut coefficient = vec![0.0; nr * nr];
        let (mut rotates, mut thetas) = (rotating_pairs(weights), theta.iter());
        let mut k = 0;
        for r in 0..nr {
            for s_ in r + 1..nr {
                let mut c = zeta[k];
                if rotates.next() == Some(true) {
                    let t = thetas.next().expect("a Θ a rotating pair");
                    c += 2.0 * (weights[r] - weights[s_]) * t;
                }
                if !on(4) {
                    c = 0.0;
                }
                coefficient[s_ + nr * r] = c;
                coefficient[r + nr * s_] = c;
                k += 1;
            }
        }
        let mix: Vec<f64> = (0..nr)
            .map(|r| if on(0) { job.w[r + nr * r] } else { 0.0 })
            .collect();

        // The RDMs: γ_SA, and Γ, every CI term's quadratic form.
        let roots = &job.roots;
        let root = |r: usize| &roots[r * dim..(r + 1) * dim];
        let z = |r: usize| &z_c[r * dim..(r + 1) * dim];
        let (a2, a4) = (a * a, a.pow(4));
        let (mut sa, mut total) = (
            (vec![0.0; a2], vec![0.0; a4]),
            (vec![0.0; a2], vec![0.0; a4]),
        );
        let add = |into: &mut (Vec<f64>, Vec<f64>), (g1, g2): &(Vec<f64>, Vec<f64>), x: f64| {
            into.0.iter_mut().zip(g1).for_each(|(o, g)| *o += x * g);
            into.1.iter_mut().zip(g2).for_each(|(o, g)| *o += x * g);
        };
        for r in 0..nr {
            let g = self.rdms(s, held, p, root(r))?;
            add(&mut sa, &g, weights[r]);
            add(&mut total, &g, mix[r]);
            let along = dot(z(r), root(r));
            let u: Vec<f64> = (z(r).iter().zip(root(r)))
                .map(|(z, c)| z - along * c)
                .collect();
            for (sign, x) in [(1.0, 0.5), (-1.0, -0.5)] {
                let v: Vec<f64> = (root(r).iter().zip(&u))
                    .map(|(c, u)| c + sign * u)
                    .collect();
                let g = self.rdms(s, held, p, &v)?;
                add(&mut total, &g, weights[r] * x);
            }
            for s_ in r + 1..nr {
                let pc = coefficient[s_ + nr * r];
                for (sign, x) in [(1.0, 0.25), (-1.0, -0.25)] {
                    let v: Vec<f64> = (root(r).iter().zip(root(s_)))
                        .map(|(c, d)| c + sign * d)
                        .collect();
                    let g = self.rdms(s, held, p, &v)?;
                    add(&mut total, &g, pc * x);
                }
            }
        }

        // G(Γ), then G(γ_SA) with its active space: H c_r and H z_r.
        self.hold_rdms(held, (&total.0, &total.1))?;
        let g_total = antisymmetric(&self.fock_at(s, manager, held, p, false)?.f, m);
        self.hold_rdms(held, (&sa.0, &sa.1))?;
        let centre = self.fock_at(s, manager, held, p, false)?;
        let g_sa = antisymmetric(&centre.f, m);
        let (mut h_c, mut h_z) = (Vec::new(), Vec::new());
        for r in 0..nr {
            h_c.push(self.sigma(s, held, p, &centre, root(r))?);
            h_z.push(self.sigma(s, held, p, &centre, z(r))?);
        }
        let energies: Vec<f64> = (0..nr).map(|r| dot(root(r), &h_c[r])).collect();

        // G′_Z and H′_Z c_r along C′ (1 + ε K(Z)), at γ_SA.
        let kz = kappa_of(&pairs, m, z_o);
        let reach = kz.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        let (mut g_z, mut h_zc) = (vec![0.0; mm], vec![vec![0.0; dim]; nr]);
        if reach > 0.0 {
            let step = REACH / reach;
            for (o, weight) in STENCIL {
                let eps = o * step;
                let mut moved = job.c.clone();
                for j in 0..m {
                    for l in 0..m {
                        let kl = eps * kz[l + m * j];
                        if kl != 0.0 {
                            for i in 0..n {
                                moved[i + n * j] += job.c[i + n * l] * kl;
                            }
                        }
                    }
                }
                upload(held, &mut self.host, &moved, &mut self.c_moved)?;
                let at = self.fock_at(s, manager, held, p, true)?;
                let scale = weight / (12.0 * step);
                for (o, g) in g_z.iter_mut().zip(antisymmetric(&at.f, m)) {
                    *o += scale * g;
                }
                for (r, h) in h_zc.iter_mut().enumerate() {
                    for (o, x) in h.iter_mut().zip(self.sigma(s, held, p, &at, root(r))?) {
                        *o += scale * x;
                    }
                }
            }
        }

        // The orbital matrix: G(Γ) + G′_Z + [K(Z), G(γ_SA)] + A.
        let (kg, gk) = (product(&kz, &g_sa, m), product(&g_sa, &kz, m));
        let orbital: Vec<f64> = (0..mm)
            .map(|at| g_total[at] + g_z[at] + kg[at] - gk[at] + a_n[at])
            .collect();
        // g_r over the roots taken apart.
        let g: Vec<Vec<f64>> = (0..nr)
            .map(|r| {
                let (e, along) = (energies[r], dot(z(r), root(r)));
                (0..dim)
                    .map(|i| {
                        let residual = h_c[r][i] - e * root(r)[i];
                        let pairs: f64 = (0..nr)
                            .map(|s_| coefficient[s_ + nr * r] * h_c[s_][i])
                            .sum();
                        2.0 * mix[r] * h_c[r][i]
                            + y_n[r * dim + i]
                            + 2.0 * weights[r] * h_zc[r][i]
                            + weights[r]
                                * (2.0 * (h_z[r][i] - e * z(r)[i]) - 4.0 * along * residual)
                            + pairs
                    })
                    .collect()
            })
            .collect();

        // The rows: κ_nr, each root's Q g_r, τ_sr a rotating pair, κ_oo.
        let mut out = vec![0.0; pairs.count()];
        for qq in 0..m {
            for pp in qq + 1..m {
                if let Some(at) = pairs.position(pp, qq) {
                    out[at] = orbital[pp + m * qq];
                }
            }
        }
        for g_r in &g {
            let mut projected = g_r.clone();
            for s_ in 0..nr {
                let along = dot(root(s_), g_r);
                projected
                    .iter_mut()
                    .zip(root(s_))
                    .for_each(|(x, c)| *x -= along * c);
            }
            out.extend(projected);
        }
        let mut rotates = rotating_pairs(weights);
        for r in 0..nr {
            for s_ in r + 1..nr {
                if rotates.next() == Some(true) {
                    out.push(dot(root(s_), &g[r]) - dot(root(r), &g[s_]));
                }
            }
        }
        out.extend((inactive_pairs(m, (nc, a)).iter()).map(|&(pp, qq)| orbital[pp + m * qq]));
        Ok(out)
    }
}

/// L_x and each term's share, each move's dropped counts and L's terms.
type Got = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<usize>>, Vec<[f64; 7]>);

struct ProbeOutput {
    sa: Sa,
    moved: QdMoved,
    bufs: Bufs,
    got: std::sync::Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "qd_lx";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Job>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Job>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (n, m, a, q) = (s.dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (dim, count, nr) = (s.dim(), s.count(), s.extra.weights.len());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.water.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (arrays, bars) = qd_adjoint::arrays_len(&f, nr);
        let (ad, ap) = qd_adjoint::adjoint_scratch(&f, dim, water::qd_walks_scratch(s, nr)?)?;
        let (zd, zp, zw) = zc::adjoint_scratch(&f, nr, &sizing);
        let (sd, sp) = f.source_scratch(n);
        let scratch = [
            ad,
            zd,
            sd,
            rdm::scratch_len(a, dim),
            sizing.scratch_len(CiLayout::Full),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let host = [
            ap,
            zp,
            sp,
            n * m,
            q * m * m,
            nr * dim,
            count,
            a.pow(4),
            sizing.staging_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let dev = |len: usize| budget.device(0, len.max(1));
        let bufs = Bufs {
            c: dev(n * m),
            c_moved: dev(n * m),
            vectors: dev(nr * dim),
            vector: dev(dim),
            sigma: dev(dim),
            h_mo: dev(m * m),
            b_mo: dev(q * m * m),
            arrays: dev(arrays),
            bars: dev(bars),
            h_bar: dev(m * m),
            lambda: dev(q * m * m),
            y: dev(nr * dim),
            w_act: dev(a * a),
            x: dev(m * m),
            a: dev(m * m),
            zc: dev(m * m),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            scratch: dev(scratch),
            info: budget.device::<i32>(0, 1),
            host: Some(budget.pinned(0, host)),
            host_info: Some(budget.pinned::<i32>(0, 1)),
            work: vec![0.0; zw],
        };
        Ok(ProbeOutput {
            sa,
            moved: QdMoved::new(s, budget, nr, PC_FLOOR)?,
            bufs,
            got: std::sync::Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let job = &s.extra;
        let [z_o, z_c, zc, theta, zeta] = &job.multipliers;
        let mult = QdMultipliers {
            z_o,
            z_c,
            zc,
            theta,
            zeta,
        };
        let ProbeOutput {
            sa,
            moved,
            bufs,
            got,
        } = out;
        let got = got.get_mut().expect("unpoisoned");
        sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            let gradient = bufs.gradient(s, manager, held, &mut p, &b_rows, None)?;
            // G(Γ) is affine: the core's G(0), E_cas's (tr ρ = 1), comes
            // once with each term alone, so the rest take it off.
            let core = bufs.gradient(s, manager, held, &mut p, &b_rows, Some(6))?;
            let mut shares = (0..6)
                .map(|k| bufs.gradient(s, manager, held, &mut p, &b_rows, Some(k)))
                .collect::<Result<Vec<_>>>()?;
            for share in &mut shares[1..] {
                share.iter_mut().zip(&core).for_each(|(x, c)| *x -= c);
            }
            let (mut counts, mut values) = (Vec::new(), Vec::new());
            for (c, roots) in &job.moves {
                let (terms, dropped) = moved.lagrangian(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    job.contraction,
                    (c, roots),
                    &job.w,
                    &mult,
                )?;
                values.push(terms.all());
                counts.push(dropped);
            }
            *got = Some((gradient, shares, counts, values));
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}
