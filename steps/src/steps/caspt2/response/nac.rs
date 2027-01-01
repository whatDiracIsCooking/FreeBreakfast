//! `caspt2_response`'s coupling (`docs/caspt2_gradient.md`, "The
//! coupling", "Steps"): [`solve`], the Z-vectors of the pair `[nac]
//! states` after the states' on the same tenants, over the same forward.
//! Without `[nac] pieces` one, h_PQ's folded with (E_Q − E_P)
//! (d^CAS + d^XMS + d^PT2)'s ([`Solves::folded`]); with them h_PQ's,
//! d^CAS's, d^XMS's and d^PT2's, each its own ([`Solves::apart`]). At
//! dynamic weights h_PQ's, d^XMS's and the folded sum's take q and u, and
//! d^CAS's and d^PT2's are each moved by its own u ([`Roots::correct`]).

use fb_core::error_handling::Status;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mcscf::nac::tolerance;
use fb_mrpt::caspt2::Space;
use fb_mrpt::caspt2::adjoint::XmsEnergy;
use fb_mrpt::caspt2::lagrangian::{Multistate, Tenants};
use fb_mrpt::caspt2::nac::{Folded, Pair, Rotation, over_roots, pair, root_gap};
use fb_mrpt::nevpt2::lagrangian::Response;

use super::average::reference;
use super::coupling::{Coupling, CouplingReport};
use super::output::{Caspt2ResponseOutput, Caspt2ResponseReport};
use super::solve::{Answer, On};
use crate::steps::nevpt2::response::dynamic::{Roots, Solve};
use crate::steps::nevpt2::response::nac::Combinations;

/// A coupling's tenants and what its solves read beside the states'.
pub(super) struct Pairing<'l, 'i> {
    /// The combinations', on gpu0.
    pub(super) combinations: Combinations<'l, 'i>,
    /// The host end their right-hand side and basis motions come down
    /// through.
    pub(super) end: PinnedScratch<'l, f64>,
    /// The orbital spaces.
    pub(super) space: Space,
}

/// What the states' solves hand the coupling's.
pub(super) struct Own<'r, 'h, 'p, 'd, 'l, 'i> {
    /// Its `dynamic` unset: each solve takes the term off `roots`.
    pub(super) response: Response<'r, 'h, 'p, 'd>,
    /// At dynamic weights, the roots, solved.
    pub(super) roots: Option<&'r mut Roots<'l>>,
    pub(super) answer: Answer<'l>,
    pub(super) pairing: Pairing<'l, 'i>,
}

/// The coupling `k`'s solves at the pair `pq` of `energy`'s states, over
/// the forward the tenants hold.
struct Solves<'a, 'l, 'i> {
    on: &'a On<'a>,
    energy: &'a XmsEnergy,
    pq: &'a Pair,
    k: &'a mut Coupling,
    roots: Option<&'a mut Roots<'l>>,
    answer: Answer<'l>,
    own: Pairing<'l, 'i>,
}

/// The coupling `k`'s Z-vectors after the states', over `energy`'s forward,
/// which the tenants hold: each functional with an extra MO adjoint by
/// `answer` into `out`'s place after the states', the combinations' into
/// `k`.
///
/// # Errors
/// `Numerical` for P or Q within 1e-8 hartree of another state, and for
/// two CASSCF roots as near that a term divides by; the Lagrangians' and
/// the combinations'; a copy's or a read's failure.
pub(super) fn solve(
    k: &mut Coupling,
    out: &mut Caspt2ResponseOutput,
    held: &mut Held<'_>,
    lagrange: &mut Tenants<'_>,
    on: &On<'_>,
    energy: &XmsEnergy,
    own: Own<'_, '_, '_, '_, '_, '_>,
) -> Status {
    let _stage = scope!(info, "coupling");
    let pq = pair(&energy.heff, k.states.0, k.states.1)?;
    k.eigenvectors.copy_from_slice(&energy.heff.vectors);
    k.rotation.copy_from_slice(&energy.rotation);
    let apart = k.pieces;
    let solves = Solves {
        on,
        energy,
        pq: &pq,
        k,
        roots: own.roots,
        answer: own.answer,
        own: own.pairing,
    };
    match apart {
        true => solves.apart(out, held, lagrange, own.response),
        false => solves.folded(out, held, lagrange, own.response),
    }
}

impl Solves<'_, '_, '_> {
    /// One solve at h_PQ's place, its gate skipped: d^CAS's and d^PT2's
    /// right-hand side and P and d^XMS's bars join h_PQ's at E_Q − E_P
    /// ([`Folded`]), to the tighter of the tolerances.
    fn folded(
        self,
        out: &mut Caspt2ResponseOutput,
        held: &mut Held<'_>,
        lagrange: &mut Tenants<'_>,
        response: Response<'_, '_, '_, '_>,
    ) -> Status {
        let Self {
            on,
            energy,
            pq,
            k,
            roots,
            mut answer,
            own,
        } = self;
        let (at, given, mut combinations) = (&on.at, &on.given, own.combinations);
        let split = Folded::new(pq, &energy.rotation, at.weights, at.energies)?;
        let d_x = &mut combinations.d_pt2;
        lagrange.xms_transition_density(held, at, energy, pq, Some(&split.level), d_x)?;
        let point = reference(at, given.b, given.parity);
        let (pairs, end) = combinations.rhs(held, &point, &split.t, own.end)?;
        let to = (pq.tolerance(on.tolerance)).min(tolerance(on.tolerance, split.gap));
        let of = Multistate {
            given: *given,
            energy,
            w: &pq.w,
            rotation: Some(pq),
        };
        let dynamic = roots.as_ref().map(|roots| roots.dynamic(at.energies));
        let response = Response {
            tolerance: to,
            dynamic: dynamic.as_ref(),
            extra: Some((&end[..combinations.count], pq.ediff)),
            ..response
        };
        let place = out.report.len() - 1;
        let (mut sums, mut solved) = answer.parts(out.inactive(place));
        let got = lagrange.xms_lagrangian(held, at, &of, response, &mut sums, &mut solved)?;
        let mut report = Caspt2ResponseReport::state(&got, energy, &pq.w, 0.0);
        report.heff_gap = Some(pq.heff_gap);
        answer.leave(out, held, on, place, &got.responded.mix, report)?;
        if let Some(average) = &mut out.average {
            let zeta = average.at(&average.pairs, place);
            let zeta = &mut average.pairs[zeta];
            combinations.zeroed(held, &mut k.combined, zeta, &pairs, pq.ediff)?;
        }
        combinations.motions(held, &mut k.combined.motion, end)?;
        k.report = CouplingReport {
            ediff: pq.ediff,
            heff_gap: pq.heff_gap,
            root_gap: Some(split.gap).filter(|gap| gap.is_finite()),
            max_zeta: out.report[place].max_zeta.unwrap_or(0.0),
            residuals: [got.responded.residual, 0.0, 0.0, 0.0],
            products: [got.responded.products, 0, 0, 0],
            tolerances: [to, 0.0, 0.0, 0.0],
        };
        Ok(())
    }

    /// Four solves: h_PQ's at its gap's tolerance and d^XMS's, each at its
    /// place with its gate, then d^CAS's and d^PT2's combinations, these
    /// three at the root gap's.
    fn apart(
        self,
        out: &mut Caspt2ResponseOutput,
        held: &mut Held<'_>,
        lagrange: &mut Tenants<'_>,
        response: Response<'_, '_, '_, '_>,
    ) -> Status {
        let Self {
            on,
            energy,
            pq,
            k,
            roots,
            mut answer,
            own,
        } = self;
        let (at, given, mut combinations) = (&on.at, &on.given, own.combinations);
        let t = over_roots(pq, &energy.rotation);
        // Refused before the first solve.
        let gap = root_gap(pq, &t, at.energies)?;
        let (of_h, to) = (pq.tolerance(on.tolerance), tolerance(on.tolerance, gap));
        let place = out.report.len() - 2;

        let of = Multistate {
            given: *given,
            energy,
            w: &pq.w,
            rotation: None,
        };
        let dynamic = roots.as_ref().map(|roots| roots.dynamic(at.energies));
        let (mut sums, mut solved) = answer.parts(out.inactive(place));
        let to_h = Response {
            relaxed: &mut *response.relaxed,
            tolerance: of_h,
            dynamic: dynamic.as_ref(),
            ..response
        };
        let h = lagrange.xms_lagrangian(held, at, &of, to_h, &mut sums, &mut solved)?;
        let mut report = Caspt2ResponseReport::state(&h, energy, &pq.w, 0.0);
        report.heff_gap = Some(pq.heff_gap);
        answer = answer.leave(out, held, on, place, &h.responded.mix, report)?;

        let of = Rotation {
            space: &own.space,
            energy,
            pair: pq,
            b: given.b,
        };
        let (mut sums, mut solved) = answer.parts(out.inactive(place + 1));
        let to_xms = Response {
            relaxed: &mut *response.relaxed,
            tolerance: to,
            dynamic: dynamic.as_ref(),
            ..response
        };
        let xms = lagrange.xms_rotation(held, at, &of, to_xms, &mut sums, &mut solved)?;
        let report = Caspt2ResponseReport::rotation(&xms);
        answer.leave(out, held, on, place + 1, &xms.responded.mix, report)?;

        let d_pt2 = &mut combinations.d_pt2;
        lagrange.xms_transition_density(held, at, energy, pq, None, d_pt2)?;
        let point = reference(at, given.b, given.parity);
        let solve = Solve {
            relaxed: response.relaxed,
            diagonal: response.diagonal,
            tolerance: to,
            start: None,
            dynamic: None,
        };
        let [cas, pt2] = combinations.apart(held, &point, &t, solve, &mut k.combined, roots)?;
        combinations.motions(held, &mut k.combined.motion, own.end)?;
        k.report = CouplingReport {
            ediff: pq.ediff,
            heff_gap: pq.heff_gap,
            root_gap: Some(gap),
            max_zeta: out.report[place].max_zeta.unwrap_or(0.0),
            residuals: [h.responded.residual, cas.0, xms.responded.residual, pt2.0],
            products: [h.responded.products, cas.1, xms.responded.products, pt2.1],
            tolerances: [of_h, to, to, to],
        };
        Ok(())
    }
}
