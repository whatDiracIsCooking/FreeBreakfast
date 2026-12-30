//! Computes the response z^c,A at one root (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. zcx).
//!
//! It is the first-order response of the inactive multipliers along each
//! coordinate's path, b^A's κ_oo rows over the gaps, and the cubic's
//! degenerate-pair refusal ("Where there is no cubic", "A degenerate
//! inactive pair").
//!
//! b^A's κ_oo rows are N's share alone, [`super::n_share`]'s: in the
//! gradient's own frame Z's share has no κ_oo row past round-off and
//! E_cas's is zero at one root. They carry Φ's own share
//! 2 z^c_pq (ε̇^A_p − ε̇^A_q), so eq. zcx's first line is the whole of it.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};

use super::super::adjoint::Functional;
use super::super::hessian_tangents::{Degenerate, REACH};
use super::super::zc::{GAP_FLOOR, ZERO_SOURCE};

/// Writes the response z^c,A into `z` from `koo`, b^A's κ_oo rows in
/// [`super::n_share::NShare`]'s `koo` layout, and `epsilon`, the orbital
/// energies at the point.
///
/// `z` is a coordinate's `n_mo²` after another, column-major, symmetric,
/// zero off the core–core and virtual–virtual pairs. It returns the
/// largest |z^c,A| written.
///
/// A pair under PC's reach ([`REACH`]) when `pc` is given, or under SC's
/// floor (1e-6 Eh) when it is `None`, is not divided: its z^c,A is 0 when
/// every coordinate's |b^A_pq| and |f^(A)_pq| is at or under 1e-8, and the
/// pair is refused otherwise. `pc` is the Hessian's records of the pairs it
/// took ([`super::super::hessian_tangents::Response`]'s `degenerate`),
/// which carry f^(A)_pq; under SC the Hessian's κ_oo has already refused a
/// floor pair whose f^(A)_pq passes 1e-8.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_response::zc_response::zc_response;
/// use fb_mrpt::integrals::Counts;
///
/// // Two core orbitals, one active, no virtual; one coordinate.
/// let f = Functional { counts: Counts { aux: 1, core: 2, act: 1, virt: 0 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let mut koo = [0.0; 9];
/// (koo[1], koo[3]) = (0.3, -0.3); // b^A_10 = −b^A_01
/// let mut z = [0.0; 9];
/// let most = zc_response(&f, &koo, &[-1.0, -0.5, 0.0], None, &mut z).unwrap();
/// assert_eq!((z[1], z[3]), (-0.3 / (2.0 * 0.5), -0.3));
/// assert_eq!(most, 0.3);
/// ```
///
/// # Errors
/// For a pair under the reach or the floor whose |b^A_pq|, or under PC
/// |f^(A)_pq| or a missing record of it, passes 1e-8: `Unsupported` under
/// PC and `Numerical` under SC, naming the pair, the gap and the
/// coordinate.
#[debug_requires(eq!(f.frozen, 0), "the cubic is all-electron")]
#[debug_requires(eq!(epsilon.len(), f.n_mo()), "an energy an orbital")]
#[debug_requires(
    eq!(koo.len() % (f.n_mo() * f.n_mo()), 0) && eq!(z.len(), koo.len()),
    "koo and z are whole coordinates"
)]
pub fn zc_response(
    f: &Functional,
    koo: &[f64],
    epsilon: &[f64],
    pc: Option<&[Degenerate]>,
    z: &mut [f64],
) -> Result<f64> {
    let (m, c) = (f.n_mo(), &f.counts);
    let m2 = m * m;
    let k = koo.len() / m2;
    let (scheme, reach) = match pc {
        Some(_) => ("PC's reach", REACH),
        None => ("SC's floor", GAP_FLOOR),
    };
    z.fill(0.0);
    let mut most = 0.0_f64;
    for (first, last, space) in [(0, c.core, "core"), (c.core + c.act, m, "virtual")] {
        for q in first..last {
            for p in q + 1..last {
                let gap = epsilon[p] - epsilon[q];
                let b = |x: usize| koo[x * m2 + p + m * q];
                if gap.abs() >= reach {
                    for x in 0..k {
                        let v = -0.5 * b(x) / gap;
                        (z[x * m2 + p + m * q], z[x * m2 + q + m * p]) = (v, v);
                        most = most.max(v.abs());
                    }
                    continue;
                }
                for x in 0..k {
                    let split = pc.map(|records| {
                        (records.iter())
                            .find(|d| (d.coordinate, d.p, d.q) == (x, p, q))
                            .map(|d| d.f.abs())
                    });
                    let f_past = match split {
                        Some(Some(s)) if s > ZERO_SOURCE => Some(format!(" and f^(A)_pq {s:.2e}")),
                        Some(None) => Some(" and f^(A)_pq not recorded".to_owned()),
                        _ => None,
                    };
                    if b(x).abs() > ZERO_SOURCE || f_past.is_some() {
                        let what = format!(
                            "nevpt2 cubic z^c,A: the {space} pair ({p}, {q}) is {gap:.2e} Eh \
                             apart, under {scheme} {reach:e}, and along coordinate {x} b^A_pq is \
                             {:.2e}{}, past {ZERO_SOURCE:e} or unknown: the pair's third-order \
                             terms are not built",
                            b(x).abs(),
                            f_past.unwrap_or_default()
                        );
                        return Err(match pc {
                            Some(_) => Error::unsupported(what),
                            None => Error::numerical(what),
                        });
                    }
                }
            }
        }
    }
    Ok(most)
}
