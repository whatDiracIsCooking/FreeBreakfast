//! `caspt2_response`'s second stage ([`solve`]): the Lagrangian of the
//! CASSCF's root, or a multistate form's forward and each state's
//! (`docs/caspt2_gradient.md`, "The Lagrangians"), each one's multipliers,
//! extra adjoint and diagnostics into the `Output` ([`Answer`]).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::caspt2::adjoint::XmsEnergy;
use fb_mrpt::caspt2::lagrangian::{self, FramedMultistate, Given, Multistate, Root};
use fb_mrpt::caspt2::nac::Pair;
use fb_mrpt::nevpt2::lagrangian::{Adjoints, Point as At, Responded, Response, Solved};

use super::average::root_gap;
use super::nac::{self, Pairing};
use super::output::{Caspt2ResponseOutput, Caspt2ResponseReport};
use super::tenants::Spans;
use crate::steps::GPU0;
use crate::steps::caspt2::options::Multistate as Form;
use crate::steps::nevpt2::response::dynamic::Active;
use crate::steps::nevpt2::response::prelude::Point;

/// The CASSCF's solution, and what the solve reads beside it.
pub(super) struct On<'a> {
    pub(super) at: At<'a>,
    /// B, the roots' parity and the amplitudes' options.
    pub(super) given: Given<'a>,
    /// The Z-vector's, `[casscf] response_tolerance`.
    pub(super) tolerance: f64,
    /// The nuclear repulsion, which H_eff leaves out.
    pub(super) e_nuc: f64,
    /// Of XDW ζ, of RMS `f64::INFINITY`; else none.
    pub(super) zeta: Option<f64>,
}

/// One Lagrangian's sums and multipliers until they are in the `Output`.
pub(super) struct Answer<'l> {
    /// h̄, Λ and X on gpu0.
    sums: [DeviceScratch<'l, f64>; 3],
    /// Z's and z's host ends.
    multipliers: [PinnedScratch<'l, f64>; 2],
    /// The adjoint's way down, B's free host end.
    end: PinnedScratch<'l, f64>,
    /// Θ the rotating pairs' and ζ every pair's.
    rotations: [Vec<f64>; 2],
}

/// [`Answer`]'s sums as a Lagrangian writes them.
type Sums<'s, 'l> =
    Adjoints<'s, DeviceScratch<'l, f64>, &'s mut DeviceScratch<'l, f64>, DeviceScratch<'l, f64>>;

impl<'l> Answer<'l> {
    /// The parts a Lagrangian writes, z^c into `inactive`.
    pub(super) fn parts<'s>(&'s mut self, inactive: &'s mut [f64]) -> (Sums<'s, 'l>, Solved<'s>) {
        let [h_bar, lambda, x] = &mut self.sums;
        let [z_o, z_c] = &mut self.multipliers;
        let [theta, zeta] = &mut self.rotations;
        let solved = Solved {
            inactive,
            z_o,
            z_c,
            theta,
            zeta,
        };
        (Adjoints { h_bar, lambda, x }, solved)
    }

    /// Functional `k`'s Z and z up into `out`'s, its h̄, Λ and X down, and with
    /// the diagnostics `report` its `mix`, ζ and Θ over an average at the
    /// CASSCF `on`; the host ends home again.
    ///
    /// # Errors
    /// A copy's or a read's failure.
    pub(super) fn leave(
        self,
        out: &mut Caspt2ResponseOutput,
        held: &mut Held<'_>,
        on: &On<'_>,
        k: usize,
        mix: &[f64],
        report: Caspt2ResponseReport,
    ) -> Result<Self> {
        let Self {
            sums,
            multipliers: [z_o, z_c],
            mut end,
            rotations,
        } = self;
        let stream = held.gpu(GPU0).stream();
        let (o, c) = (z_o.len(), z_c.len());
        let up = stream
            .upload(&mut part_mut(&mut out.z_o, k * o, o), z_o)?
            .join(stream.upload(&mut part_mut(&mut out.z_c, k * c, c), z_c)?)?;
        let (z_o, z_c) = turn_read!(up)?;
        for (from, to) in (sums.iter()).zip([&mut out.h_bar, &mut out.lambda, &mut out.x]) {
            let len = from.len();
            end = turn_read!(stream.download(end, &part(from, 0, len))?)?;
            to[k * len..(k + 1) * len].copy_from_slice(&end[..len]);
        }
        out.report[k] = report;
        if let Some(to) = &mut out.average {
            let [theta, zeta] = &rotations;
            let largest = to.set(k, mix, on.at.weights, zeta, theta);
            out.report[k].max_zeta = Some(largest);
            out.report[k].root_gap = Some(root_gap(on.at.energies));
        }
        Ok(Self {
            sums,
            multipliers: [z_o, z_c],
            end,
            rotations,
        })
    }
}

/// A multistate form's forward at [`On`].
pub(super) struct Forward {
    /// Of XDW and RMS ω; XMS's empty.
    omega: Vec<f64>,
    pub(super) energy: XmsEnergy,
}

/// E\[W\] of the form at `on`, over its `forward`, which the tenants hold.
#[derive(Clone, Copy)]
pub(super) struct Functional<'a> {
    pub(super) on: &'a On<'a>,
    pub(super) forward: &'a Forward,
    /// W over the rotated states.
    pub(super) w: &'a [f64],
    /// A fold's pair, whose d^XMS joins at E_Q − E_P.
    pub(super) rotation: Option<&'a Pair>,
}

impl Functional<'_> {
    /// Its Lagrangian, XMS's or at [`On::zeta`] XDW's and RMS's: the report
    /// and the response.
    ///
    /// # Errors
    /// The Lagrangian's.
    pub(super) fn lagrangian(
        &self,
        lagrange: &mut lagrangian::Tenants<'_>,
        held: &mut Held<'_>,
        response: Response<'_, '_, '_, '_>,
        sums: &mut Sums<'_, '_>,
        solved: &mut Solved<'_>,
    ) -> Result<(Caspt2ResponseReport, Responded)> {
        let Self {
            on,
            forward: Forward { omega, energy },
            w,
            rotation,
        } = *self;
        let (at, given) = (&on.at, on.given);
        Ok(match on.zeta {
            None => {
                let of = Multistate {
                    given,
                    energy,
                    w,
                    rotation,
                };
                let got = lagrange.xms_lagrangian(held, at, &of, response, sums, solved)?;
                let report = Caspt2ResponseReport::state(&got, energy, w, got.omega * on.e_nuc);
                (report, got.responded)
            }
            Some(zeta) => {
                let of = FramedMultistate {
                    given,
                    zeta,
                    omega,
                    energy,
                    w,
                    rotation,
                };
                let got = lagrange.xdw_lagrangian(held, at, &of, response, sums, solved)?;
                let report = Caspt2ResponseReport::framed(&got, energy, w, got.omega * on.e_nuc);
                (report, got.responded)
            }
        })
    }
}

/// The Lagrangians at `on`, `point`'s, under the scope `lagrangian`: of
/// the CASSCF's root, or of a multistate form ([`states`]) each state's,
/// then a coupling's by [`nac::solve`] (`docs/caspt2_gradient.md`, "Steps").
///
/// # Errors
/// The Lagrangian's, and at dynamic weights the roots' solves'; the
/// coupling's, naming the pair; a copy's or a read's failure.
pub(super) fn solve<'l>(
    out: &mut Caspt2ResponseOutput,
    held: &mut Held<'_>,
    t: Spans,
    scratch: &'l Lease<'_>,
    on: &On<'_>,
    mut point: Point<'_, 'l>,
) -> Status {
    let _stage = scope!(info, "lagrangian");
    let (at, given) = (&on.at, on.given);
    let mut lagrange = t.lagrangian.carve(scratch);
    let mut average = t.average.map(|spans| spans.carve(scratch, &point));
    let mut root = 0;
    if let (Some(turned), Some(to)) = (&mut average, &mut out.average) {
        // A coupling alone has no state, and no multistate form reads a root.
        root = to.states.first().copied().unwrap_or(0);
        if let Some(frame) = &mut turned.frame {
            lagrange.root_frame(held, at, &given, root, frame)?;
        }
        turned.solve(held, at, &mut point, on.tolerance, &mut to.residuals)?;
    }
    let n = at.weights.len();
    let rotating = rotating_pairs(at.weights).filter(|&p| p).count();
    let mut answer = Answer {
        sums: t.adjoint.map(|span| scratch.device(GPU0, span)),
        multipliers: t.multipliers.map(|span| scratch.pinned(GPU0, span)),
        end: point.h_b,
        rotations: [rotating, n * (n - 1) / 2].map(|len| std::iter::repeat_n(0.0, len).collect()),
    };
    let weighted = average.as_ref().and_then(|on| on.weighted.as_ref());
    let dynamic = weighted.map(|(roots, _)| roots.dynamic(at.energies));
    let response = Response {
        relaxed: &mut point.relaxed,
        diagonal: point.diagonal,
        tolerance: on.tolerance,
        dynamic: dynamic.as_ref(),
        start: None,
        extra: None,
    };
    if out.form() != Form::None {
        let (forward, answer) = states(out, held, &mut lagrange, on, response, answer)?;
        let (Some(mut spans), Some(mut k)) = (t.coupling, out.coupling.take()) else {
            return Ok(());
        };
        let end = scratch.pinned(GPU0, spans.end.take().expect("laid out once"));
        let active = Active {
            n_core: t.space.n_core(),
            n_act: t.space.counts.act,
            integrals: (point.e_core, point.into),
        };
        let (count, rows) = (answer.multipliers[0].len(), answer.multipliers[1].len());
        let own = nac::Own {
            response: Response {
                relaxed: &mut point.relaxed,
                diagonal: point.diagonal,
                tolerance: on.tolerance,
                dynamic: None,
                start: None,
                extra: None,
            },
            roots: (average.as_mut())
                .and_then(|on| on.weighted.as_mut())
                .map(|(roots, _)| roots),
            answer,
            pairing: Pairing {
                combinations: spans.carve(scratch, active, count, rows, t.space.n_mo()),
                end,
                space: t.space,
            },
        };
        let solved = nac::solve(&mut k, out, held, &mut lagrange, on, &forward, own);
        let (p, q) = k.states;
        out.coupling = Some(k);
        return solved
            .map_err(|e| e.with_context(format!("caspt2_response: [nac] states = [{p}, {q}]")));
    }
    let (mut sums, mut solved) = answer.parts(&mut out.zc);
    let got = match average.as_ref().and_then(|turned| turned.frame.as_ref()) {
        None => lagrange.lagrangian(held, at, &given, response, &mut sums, &mut solved)?,
        Some(frame) => {
            let frame = part(frame, 0, frame.len());
            let of = Root { given, root, frame };
            lagrange.root_lagrangian(held, at, &of, response, &mut sums, &mut solved)?
        }
    };
    let report = Caspt2ResponseReport::new(&got, at.energies[root]);
    answer.leave(out, held, on, 0, &got.responded.mix, report)?;
    Ok(())
}

/// The form's forward once, XMS's or at [`On::zeta`] XDW's and RMS's,
/// H_eff's eigenvalues and ω into `out`, then each of its states'
/// Lagrangian in their order over the forward's arrays; the forward and the
/// host ends back.
///
/// # Errors
/// The forward's; `Numerical` for a state within 1e-8 hartree of another;
/// each Lagrangian's, naming the state; a copy's or a read's failure.
fn states<'l>(
    out: &mut Caspt2ResponseOutput,
    held: &mut Held<'_>,
    lagrange: &mut lagrangian::Tenants<'_>,
    on: &On<'_>,
    response: Response<'_, '_, '_, '_>,
    mut answer: Answer<'l>,
) -> Result<(Forward, Answer<'l>)> {
    let (at, given) = (&on.at, on.given);
    let (omega, energy) = match on.zeta {
        None => (Vec::new(), lagrange.xms_forward(held, at, &given)?),
        Some(zeta) => lagrange.xdw_forward(held, at, &given, zeta)?,
    };
    let states = (out.average.as_mut()).map_or(Vec::new(), |average| {
        average.set_forward(&energy, &omega, on.e_nuc);
        average.states.clone()
    });
    let forward = Forward { omega, energy };
    for (k, state) in states.into_iter().enumerate() {
        let (w, gap) = lagrangian::state(&forward.energy.heff, state)?;
        let response = Response {
            relaxed: &mut *response.relaxed,
            ..response
        };
        let of = Functional {
            on,
            forward: &forward,
            w: &w,
            rotation: None,
        };
        let (mut sums, mut solved) = answer.parts(out.inactive(k));
        let (mut report, responded) = of
            .lagrangian(lagrange, held, response, &mut sums, &mut solved)
            .map_err(|e| e.with_context(format!("caspt2_response: state {state}")))?;
        report.heff_gap = Some(gap);
        answer = answer.leave(out, held, on, k, &responded.mix, report)?;
    }
    Ok((forward, answer))
}
