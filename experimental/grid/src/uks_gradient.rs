//! The nuclear gradient of [`uks::vxc`](crate::uks::vxc)'s E_xc at fixed AO
//! spin-density matrices `D_a`, `D_b`, every grid-response term included:
//! PySCF's `grad.uks` with `grid_response=True` for the xc part alone.
//! [`crate::ks_gradient`] for two spins, and its value at `D_a + D_b` when
//! they are equal.
//!
//! The energy is `E_xc(R) = Σ_g w_g(R) e(ρ_a, ρ_b, σ_aa, σ_ab, σ_bb)`, with
//! the elements of both D held fixed and the AOs, the points and the weights
//! moving as in [`crate::ks_gradient`]. With `vrho_s = ∂e/∂ρ_s` and
//! `u_s = ∂e/∂∇ρ_s = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s'`, `s'` the other spin
//! ([`crate::uks`]),
//!
//! ```text
//! de = Σ_s (vrho_s dρ_s + u_s · d∇ρ_s),
//! ```
//!
//! and `D_s` alone carries `dρ_s` and `d∇ρ_s`, so each spin adds
//! [`crate::ks_gradient`]'s sums at its own D, `vrho_s` and `u_s`: per AO μ
//! and axis k,
//!
//! ```text
//! t_s,μk = ∂_kφ_μ [ vrho_s (φD_s)_μ + (y_s D_s)_μ ] + (φD_s)_μ Σ_j u_s,j ∂_k∂_jφ_μ,
//! y_s,ν  = Σ_j u_s,j ∂_jφ_ν,
//!
//! explicit_Ck = −2 Σ_g w_g Σ_s Σ_{μ on C} t_s,μk(r_g),
//! riding_Ck   = +Σ_{g on C} w_g 2 Σ_s Σ_μ t_s,μk(r_g),
//! weight_C    = Σ_g v_g e_g dW_P(r_g)/dR_C,
//! ```
//!
//! the last [`response::weight_term`](crate::response::weight_term) at the
//! total `e_g`. An LDA's `u_s` are 0. Summed over C the first two cancel
//! point by point and the third vanishes, as there.
//!
//! **Chunk by chunk**, as [`crate::ks_gradient`]: a chunk's AO block, one
//! derivative past the density's, then [`uks::chunk`](crate::uks::chunk),
//! and one pass over the AOs and points per spin, alpha's then beta's. The
//! order, the independence of the thread count and the absence of a
//! threshold are [`crate::ks_gradient`]'s too.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::ks::order;
use crate::ks_density::CHUNK;
use crate::ks_gradient::add_chunk;
use crate::molecule::MolecularGrid;
use crate::response::{Gradient, weight_term};
use crate::uks;
use crate::xc::Functional;

/// The chunks [`gradient`] runs in parallel before adding their sums, so
/// that it holds at most this many partial gradients.
const GROUP: usize = 64;

/// `dE_xc/dR` of `functional` at `dms = [D_a, D_b]` (each `nao × nao`,
/// symmetric, either index order, its elements fixed) on `grid`, along each
/// nuclear coordinate `3 C + k`, split by term (module doc): `basis` is the
/// placed basis the AOs are, on `grid`'s nuclei in their order, its atom map
/// telling each AO's atom.
///
/// # Errors
///
/// [`weight_term`]'s.
///
/// # Panics
///
/// If `basis` does not group its shells by `grid`'s atoms, or either of
/// `dms` is not `nao × nao`.
pub fn gradient(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dms: [&[f64]; 2],
    functional: Functional,
) -> Result<Gradient> {
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    let ao = Ao::new(basis);
    let nao = ao.nao();
    for dm in dms {
        assert_eq!(dm.len(), nao * nao, "each dm is nao × nao");
    }
    // Each AO's atom, and each point's parent.
    let atom_of = ao.atoms();
    let mut parent = vec![0; grid.points.len()];
    for (atom, range) in grid.ranges.iter().enumerate() {
        parent[range.clone()].fill(atom);
    }

    // The AOs through one derivative past the density's (module doc).
    let ao_order = order(functional) + 1;
    let ranges: Vec<Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    let zeros = || [0, 1].map(|_| vec![0.0; 3 * natm]);
    let mut e = vec![0.0; grid.points.len()];
    let [mut explicit, mut riding] = zeros();
    for (group, e) in ranges.chunks(GROUP).zip(e.chunks_mut(GROUP * CHUNK)) {
        let parts: Vec<[Vec<f64>; 2]> = group
            .par_iter()
            .zip(e.par_chunks_mut(CHUNK))
            .map_init(
                || (Vec::new(), [Vec::new(), Vec::new()]),
                |(values, phi_d): &mut (Vec<f64>, [Vec<f64>; 2]), (range, e)| {
                    let weights = &grid.weights[range.clone()];
                    let n = weights.len();
                    values.resize(n * nao * components(ao_order), 0.0);
                    ao.eval_chunk(&grid.points[range.clone()], ao_order, values);
                    let (density, xc) = uks::chunk(values, n, nao, dms, functional, phi_d);
                    for (e, x) in e.iter_mut().zip(&xc) {
                        *e = x.e;
                    }
                    let mut part = zeros();
                    let potential = uks::potential(weights, &density, &xc);
                    for (s, (wv, wu)) in potential.iter().enumerate() {
                        let parents = &parent[range.clone()];
                        add_chunk(
                            values, &phi_d[s], dms[s], wv, wu, &atom_of, parents, &mut part,
                        );
                    }
                    part
                },
            )
            .collect();
        for part in &parts {
            for (sum, part) in [&mut explicit, &mut riding].into_iter().zip(part) {
                sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
            }
        }
    }
    Ok(Gradient {
        explicit,
        riding,
        weight: weight_term(grid, &e)?,
    })
}
