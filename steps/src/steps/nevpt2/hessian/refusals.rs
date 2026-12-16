//! SC's conditioning refusal (`docs/nevpt2_hessian.md`, "SC"), in a
//! module of its own beside the products, which would pass their length's
//! cap with it: each root's largest rounding bound ρ_t = σ_t / |N_t| from
//! the reports of the tables a product walked, refused past 1e-7; and a
//! dynamically weighted PC-QD state's refusal of a degenerate inactive
//! pair ([`dynamic_pairs`]).

use fb_core::error_handling::{Error, Result, Status};
use fb_mcscf::nevpt2::hessian_tangents::Degenerate;
use fb_mcscf::nevpt2::sc_hvp::{self, EmptyReport};
use serde::{Deserialize, Serialize};

/// One reference root's largest rounding bound (`Report::rounding`).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Rounding {
    /// The root, the CASSCF's order.
    pub root: usize,
    /// The class, PySCF's name.
    pub class: String,
    /// The perturber, in the class's amplitudes' order.
    pub perturber: usize,
    /// Its N_t.
    pub norm: f64,
    /// ρ_t.
    pub rho: f64,
}

/// SC's conditioning bar on ρ_t = σ_t / |N_t| (`docs/nevpt2_hessian.md`,
/// "SC"): `cpp-final`'s measurement's log-midpoint between the largest
/// accepted ρ and the smallest refused one.
const ROUNDING: f64 = 1e-7;

/// Each root's largest rounding bound over the directions' `reports`, a
/// root's report its index among each direction's (one at one root), in
/// the roots' order, a root reporting none (W does not weigh it, or it
/// keeps nothing) left out; then SC's conditioning refusal past
/// [`ROUNDING`], after the product, from the tables it walked.
///
/// # Errors
/// `Numerical` where a root's ρ is past 1e-7, naming the worst root, its
/// class, perturber, N and ρ, every reported root's ρ beside it, and
/// saying to use PC.
#[allow(
    clippy::disallowed_methods,
    reason = "a bound a root, a few doubles on the host"
)]
pub(super) fn rounding<'r>(
    reports: impl IntoIterator<Item = &'r [EmptyReport]>,
) -> Result<Vec<Rounding>> {
    let mut roots: Vec<Option<sc_hvp::Rounding>> = Vec::new();
    for kets in reports {
        roots.resize(roots.len().max(kets.len()), None);
        for (at, ket) in roots.iter_mut().zip(kets) {
            if let Some(r) = ket.rounding.filter(|r| at.is_none_or(|a| r.rho > a.rho)) {
                *at = Some(r);
            }
        }
    }
    let out: Vec<Rounding> = (roots.iter().enumerate())
        .filter_map(|(root, r)| {
            r.map(|r| Rounding {
                root,
                class: format!("{:?}", r.class),
                perturber: r.perturber,
                norm: r.norm,
                rho: r.rho,
            })
        })
        .collect();
    let Some(worst) = (out.iter()).reduce(|a, b| if b.rho > a.rho { b } else { a }) else {
        return Ok(out);
    };
    if worst.rho > ROUNDING {
        let each: Vec<String> = (out.iter())
            .map(|r| {
                format!(
                    "root {} {} perturber {} N = {:.3e} rho {:.2e}",
                    r.root, r.class, r.perturber, r.norm, r.rho
                )
            })
            .collect();
        return Err(Error::numerical(format!(
            "nevpt2_hessian_response: SC-NEVPT2 has no attainable Hessian here: reference root \
             {}'s class {} perturber {} keeps N = {:.3e}, whose rounding bound sigma / |N| = \
             {:.2e} is past {ROUNDING:e}; each walk of the tables moves its H / N by about that, \
             and the Hessian, assembled from separate walks whose parts cancel, would spread \
             past its bars (docs/nevpt2_hessian.md, \"SC\"); each root W weighs: {}; use \
             PC-NEVPT2",
            worst.root,
            worst.class,
            worst.perturber,
            worst.norm,
            worst.rho,
            each.join("; ")
        )));
    }
    Ok(out)
}

/// A PC-QD state's refusal at dynamic weights (`dynamic`) of the
/// degenerate inactive pairs PC's rule recorded, `records` along the
/// Cartesians (`docs/nevpt2_hessian.md`, "Dynamic weights"): their terms
/// are read along each pair's turned diagonal with no weight slot, so
/// K^P_j misses ⟨ẇ^j, ṗ⟩ along δ_P, which nothing yet derives.
///
/// # Errors
/// `Unsupported` where `dynamic` and a pair is recorded, naming each pair
/// once.
pub(super) fn dynamic_pairs(dynamic: bool, records: &[Degenerate]) -> Status {
    if !dynamic || records.is_empty() {
        return Ok(());
    }
    let mut pairs: Vec<(usize, usize)> = records.iter().map(|d| (d.p, d.q)).collect();
    pairs.sort_unstable();
    pairs.dedup();
    let named: Vec<String> = pairs.iter().map(|(p, q)| format!("({p}, {q})")).collect();
    Err(Error::unsupported(format!(
        "nevpt2_hessian_response: a PC-QD state's Hessian at dynamic weights \
         ([casscf] dynamic_weights_beta) at a degenerate inactive pair (under PC's 1e-4 Eh \
         reach: {}) is not built (#4215's follow-up: the pairs' terms along the weight slot)",
        named.join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fb_core::error_handling::ErrorKind;

    fn record(coordinate: usize, (p, q): (usize, usize)) -> Degenerate {
        Degenerate {
            coordinate,
            p,
            q,
            gap: 0.0,
            f: 0.1,
            split: 0.0,
        }
    }

    #[test]
    fn a_dynamically_weighted_pc_qd_state_at_a_degenerate_pair_is_refused_naming_it() {
        let records = [record(0, (9, 8)), record(1, (9, 8)), record(0, (11, 10))];
        let e = dynamic_pairs(true, &records).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Unsupported, "{}", e.message);
        assert!(e.message.contains("(9, 8), (11, 10))"), "{}", e.message);
        assert!(e.message.contains("dynamic_weights_beta"), "{}", e.message);
        assert!(e.message.contains("not built"), "{}", e.message);
        // Fixed weights take the pairs; no pair recorded, nothing refused.
        assert!(dynamic_pairs(false, &records).is_ok());
        assert!(dynamic_pairs(true, &[]).is_ok());
    }
}
