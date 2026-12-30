//! Finds the empty perturbers a direction populates on a ket, scores a coupling's
//! defect along a direction and its partner, and names the refused pairs.
//!
//! # Empty perturbers
//!
//! **Empty** is the energy's guard, |N| ≤ 1e-14 on ket N's own tables
//! (`docs/nevpt2_hessian.md`, "SC": a null-norm perturber the guard keeps
//! is not empty). A direction u **populates** one
//! by [`crate::nevpt2::sc_hvp`]'s rule over ket N's tables: its N^uu, the seven-point
//! second difference of the ket's six shifted own passes, above
//! [`POPULATED`] of the ket's population scale ([`EmptyReport::scale`]
//! over the ket's finished classes). Such a perturber takes the ray's limit
//! (`cpp-final`'s K6) in every coupling with ket N, whatever W weighs it,
//! at T̄ = −1 / (Δ + η), η = H^uu / N^uu:
//!
//! - **on the diagonal**, [`crate::nevpt2::sc_hvp`]'s P̄ = 2T̄ + ΔT̄² and Q̄ = T̄² at
//!   W_NN;
//! - **in coupling (M, N)**, T̄ on T, in the ordered pairs' shifted passes;
//!   and where the bra's tuple is empty too, T, N and H are all of second
//!   order along u and the coupling is the quadratic form T̄ T^uu, its N's
//!   and H's multipliers −ρ η T̄² and ρ T̄² at W_MN, ρ = T^uu / N^uu. T^uu is
//!   the mean of the two ordered pairs' T second tables, the seven-point
//!   second difference of their six shifted norm passes: exact by degree,
//!   as N^uu is, so no generated reference holds it;
//! - **where the bra's tuple is populated**, T is of first order along u
//!   (Eq. `qd-scfail`), T / N grows as 1/s and N's and H's multipliers have
//!   no limit: only T̄ on T is formed.
//!
//! The ket's own multipliers at the limit go through six more shifted own
//! passes along u at those multipliers alone, as [`crate::nevpt2::sc_hvp`]'s; no
//! multipliers' tangent is taken on them. The couplings' share of ⟨u, HVP
//! u⟩ is [`QdEmptyReport::coupling_k6`]. An empty perturber the direction
//! leaves empty keeps zero multipliers.
//!
//! **Partners** ([`sc_effective_hamiltonian_hvp_partnered`]): along a pair
//! (u, v), u a direction and v its partner, a tuple both populate on ket
//! N's tables takes the mean of η_u and η_v in every ray's limit above,
//! and every ket is scored twice, whatever W weighs it (a state W does not
//! weigh still enters through h_PQ):
//!
//! - **the diagonal**, [`crate::nevpt2::sc_hvp`]'s weighted defect over ket N's own
//!   tables, ρ_τ = max(|η_u − η_v|, 2 |κ − c η|) / |Δ + η| at unit
//!   populations by the tuple's share of the pair's Hessian over S, by the
//!   same scoring ([`EmptyReport::defects`]);
//! - **the coupling** (M, N), per bra M: the same ρ_τ by the tuple's share of
//!   the coupling's first order, max(|Ṫ_u|, |Ṫ_v|) / |Δ + η|, Ṫ the mean of
//!   the two ordered pairs' T tangents, over the largest such share over
//!   ket N's tuples (a kept one's η its own), so a tuple with a zero
//!   transition tangent scores zero ([`QdEmptyReport::coupling_defects`]).
//!   Where the bra's tuple is populated, the coupling is of first order along
//!   the pair (Eq. `qd-scfail`) and has a Hessian there only where H is
//!   proportional to N.
//!
//! Past 1e-6 (`cpp-final`'s `kEmptyDefectTolerance`) the call fails
//! `Numerical`, every refused pair of the call named in one error, the
//! couplings' first. Deciding which coordinates break the symmetry and
//! taking them as each other's partners is the assembly's.

use std::ops::{Deref, DerefMut};

use fb_core::error_handling::Error;

use super::multipliers::guarded;
use super::sc::WHO;
#[cfg(doc)]
use super::sc::{QdEmptyReport, sc_effective_hamiltonian_hvp_partnered};
use crate::class::Class;
use crate::nevpt2::sc_adjoint::Report;
use crate::nevpt2::sc_hvp::{DEFECT, EmptyReport, POPULATED};

/// One tuple of ket N in a coupling (M, N), as its defect is scored: the
/// coupling's transition tangent along the direction and along its
/// partner, Δ + η at the ket's η (a kept tuple's own, an empty one's mean
/// over the pair), and ρ_τ where the pair both populate it.
#[derive(Clone, Copy)]
pub(super) struct Tuple {
    pub(super) t_u: f64,
    pub(super) t_v: f64,
    pub(super) gap: f64,
    pub(super) rho: Option<f64>,
}

/// The coupling defect of each of a coupling's `tuples` on its ket (the
/// module's "Empty perturbers"): ρ_τ weighted by the tuple's share of the
/// coupling's first order, max(|Ṫ_u|, |Ṫ_v|) / |Δ + η|, over the largest
/// such share; zero where no pair populates the tuple, where its
/// transition tangent is zero, and when every share is.
pub(super) fn coupling_scores(
    tuples: impl Iterator<Item = Tuple> + Clone,
) -> impl Iterator<Item = f64> {
    let share = |t: &Tuple| t.t_u.abs().max(t.t_v.abs()) / t.gap.abs();
    let largest = tuples.clone().map(|t| share(&t)).fold(0.0_f64, f64::max);
    tuples.map(move |t| match t.rho {
        Some(rho) if largest > 0.0 => rho * share(&t) / largest,
        _ => 0.0,
    })
}

/// Every refused pair of the call in one `Numerical` error, the couplings'
/// first, or none.
pub(super) fn refusal(couplings: &[String], kets: &[String]) -> Option<Error> {
    if couplings.is_empty() && kets.is_empty() {
        return None;
    }
    let all: Vec<&str> = couplings.iter().chain(kets).map(String::as_str).collect();
    Some(Error::numerical(format!(
        "{WHO}: {} empty tuple(s) (|N| <= 1e-14) a direction and its partner both populate have \
         H not proportional to N on the pair, their weighted defect past {DEFECT:e} ({} in a \
         coupling, {} on a ket's own tables); the couplings have no Hessian on those pairs: {}",
        all.len(),
        couplings.len(),
        kets.len(),
        all.join("; ")
    )))
}

/// The empty perturbers a direction populates on one ket (the module's
/// "Empty perturbers"): N^uu above [`POPULATED`] of the ket's population
/// scale, the larger of its largest |N^uu| and its largest |N| over
/// s², over the ket's finished classes `finished`, their reads `reads`
/// and second tables `seconds` (N's, H's) at the step `s`. It returns the
/// ket's report, its scale 0 when nothing is empty, and writes per class
/// each populated perturber's ray's limit into `rays`, T̄ = −1 / (Δ + η)
/// at η = H^uu / N^uu, η, N^uu and H^uu, leaving the rest as given (zero
/// from the lender: a populated perturber's N^uu is above zero).
pub(super) fn populated_into<B: Deref<Target = [f64]>, C: DerefMut<Target = [f64]>>(
    reads: &[Report<B>],
    seconds: &[[B; 2]],
    s: f64,
    finished: &[Class],
    rays: &mut [[C; 4]],
) -> EmptyReport {
    let mut report = EmptyReport::default();
    if !reads
        .iter()
        .any(|r| (0..r.norm.len()).any(|t| guarded(r, t)))
    {
        return report;
    }
    let largest = reads
        .iter()
        .flat_map(|r| r.norm.iter())
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    report.scale = seconds
        .iter()
        .flat_map(|[n, _]| n.iter())
        .fold(largest / (s * s), |m, x| m.max(x.abs()));
    for (((read, [nuu, huu]), class), [tbar, eta_at, nuu_at, huu_at]) in
        reads.iter().zip(seconds).zip(finished).zip(rays)
    {
        let at = Class::ALL.iter().position(|c| c == class).unwrap_or(0);
        for t in 0..read.norm.len() {
            if guarded(read, t) && nuu[t] > POPULATED * report.scale {
                report.populated[at].push(t);
                report.population = report.population.max(nuu[t]);
                let eta = huu[t] / nuu[t];
                tbar[t] = -1.0 / (read.delta[t] + eta);
                eta_at[t] = eta;
                nuu_at[t] = nuu[t];
                huu_at[t] = huu[t];
            }
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{Tuple, coupling_scores, refusal};
    use crate::nevpt2::sc_hvp::Pair;

    const DELTA: f64 = 0.75;

    /// A kept tuple of the coupling, its η its own: it sets the scale and
    /// scores nothing.
    const KEPT: Tuple = Tuple {
        t_u: 0.4,
        t_v: -0.2,
        gap: 1.1,
        rho: None,
    };

    /// The empty tuple a pair populates, its tables `pair`, at transition
    /// tangents (t_u, t_v).
    fn empty(pair: &Pair, (t_u, t_v): (f64, f64)) -> Tuple {
        let eta = 0.5 * (pair.huu / pair.nuu + pair.hvv / pair.nvv);
        Tuple {
            t_u,
            t_v,
            gap: DELTA + eta,
            rho: Some(pair.defect(DELTA)),
        }
    }

    /// The coupling score is zero on a proportional pair (u, 2u) and on a
    /// tuple with a zero transition tangent, and positive on a generic pair
    /// (the module's "Empty perturbers", Partners).
    #[test]
    fn the_coupling_score_is_zero_on_a_proportional_pair_and_a_zero_tangent() {
        let (nuu, huu) = (0.5, -0.125);
        let proportional = Pair {
            nuu,
            huu,
            nvv: 4.0 * nuu,
            hvv: 4.0 * huu,
            nuv: 2.0 * nuu,
            huv: 2.0 * huu,
        };
        let generic = Pair {
            nuu,
            huu,
            nvv: 0.3,
            hvv: 0.2,
            nuv: 0.1,
            huv: 0.05,
        };
        let scores: Vec<f64> = coupling_scores(
            [
                KEPT,
                empty(&proportional, (0.3, 0.6)),
                empty(&generic, (0.0, 0.0)),
                empty(&generic, (0.25, -0.1)),
            ]
            .into_iter(),
        )
        .collect();
        assert_eq!(scores[..3], [0.0; 3], "{scores:?}");
        assert!(scores[3] > 0.1, "{scores:?}");
        assert_eq!(
            coupling_scores([empty(&generic, (0.0, 0.0))].into_iter()).collect::<Vec<_>>(),
            [0.0],
            "a coupling with no first order scores nothing"
        );
    }

    /// A refused set of two pairs is named in one `Numerical` error, the
    /// coupling's first.
    #[test]
    fn a_refused_set_is_named_in_one_error_couplings_first() {
        assert!(refusal(&[], &[]).is_none());
        let coupling = "coupling (1, 0), Si tuple 3, direction 0 and its partner: rho_tau 2e-1";
        let ket = "state 0, Si perturber 3, direction 0 and its partner: rho_tau 2e-1";
        let e = refusal(&[coupling.to_owned()], &[ket.to_owned()]).expect("two refused pairs");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        let message = e.to_string();
        let (at_coupling, at_ket) = (message.find(coupling), message.find(ket));
        assert!(
            at_coupling.is_some() && at_ket.is_some() && at_coupling < at_ket,
            "{message}"
        );
    }
}
