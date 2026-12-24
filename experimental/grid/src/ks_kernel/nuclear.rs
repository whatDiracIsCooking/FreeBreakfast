//! The kernel's nuclear derivatives at fixed AO matrices, every grid-response
//! term included.
//!
//! **The form's gradient** ([`gradient`]). At fixed D, X and Y,
//!
//! ```text
//! B = ⟨X, f[Y]⟩ = Σ_μν X_μν f[Y]_μν = Σ_g w_g q_g,      q = v2rho2 ρ_X ρ_Y
//! ```
//!
//! for an LDA. It is a quadrature like E_xc's of three densities, D's, X's and
//! Y's, all moving with the same AOs, so `dB = Σ_g v_g q_g dW + w_g dq_g` and
//!
//! ```text
//! dq = v_D dρ + v_X dρ_X + v_Y dρ_Y,
//! v_D = v3rho3 ρ_X ρ_Y,    v_X = v2rho2 ρ_Y,    v_Y = v2rho2 ρ_X.
//! ```
//!
//! Each density's part is [`crate::ks_gradient`]'s explicit and riding terms at
//! its own matrix, with `v` for `vrho`; the weights' is
//! [`weight_term`](crate::response::weight_term)'s at `q_g`.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use super::GROUP;
use crate::ao::{Ao, components};
use crate::ks::order;
use crate::ks_density::{self, CHUNK};
use crate::ks_gradient::add_chunk;
use crate::molecule::MolecularGrid;
use crate::response::weight_term;
use crate::xc::Functional;

/// The nuclear gradient of `⟨x, f[y]⟩`, `f` the kernel of `functional` at
/// `dm`, the three matrices' elements fixed (each `nao × nao`, symmetric,
/// either index order), along each nuclear coordinate `3 C + k`, the explicit,
/// riding and weight terms summed. `basis` is the placed basis the AOs are, on
/// `grid`'s nuclei in their order. Symmetric in `x` and `y`.
///
/// # Errors
///
/// `Unsupported` for a functional that is not an LDA; [`weight_term`]'s.
///
/// # Panics
///
/// If `basis` is not placed on as many atoms as `grid`, or a matrix is not
/// `nao × nao`.
pub fn gradient(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    x: &[f64],
    y: &[f64],
) -> Result<Vec<f64>> {
    if order(functional) > 0 {
        return Err(Error::unsupported(format!(
            "fb_grid::ks_kernel::gradient takes an LDA, not {functional:?}"
        )));
    }
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    let ao = Ao::new(basis);
    let nao = ao.nao();
    let matrices = [dm, x, y];
    for d in matrices {
        assert_eq!(d.len(), nao * nao, "a matrix is nao × nao");
    }
    let atom_of = ao.atoms();
    let mut parent = vec![0; grid.points.len()];
    for (atom, range) in grid.ranges.iter().enumerate() {
        parent[range.clone()].fill(atom);
    }

    let order = order(functional);
    let ranges: Vec<Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    // q at each point, for the weight term.
    let mut values = vec![0.0; grid.points.len()];
    let mut sum = vec![0.0; 3 * natm];
    for group in ranges.chunks(GROUP) {
        let ends = (group[0].start, group[group.len() - 1].end);
        let parts: Vec<[Vec<f64>; 2]> = group
            .par_iter()
            .zip(values[ends.0..ends.1].par_chunks_mut(CHUNK))
            .map_init(
                || (Vec::new(), [(); 3].map(|()| Vec::new())),
                |(block, phi_d): &mut (Vec<f64>, [Vec<f64>; 3]), (range, q)| {
                    let n = range.len();
                    block.resize(n * nao * components(order + 1), 0.0);
                    ao.eval_chunk(&grid.points[range.clone()], order + 1, block);
                    let densities = [0, 1, 2].map(|z| {
                        phi_d[z].resize(n * nao, 0.0);
                        ks_density::chunk(block, n, nao, order, matrices[z], &mut phi_d[z])
                    });
                    // w v of each density.
                    let mut wv = [(); 3].map(|()| Vec::with_capacity(n));
                    for (p, q) in q.iter_mut().enumerate() {
                        let w = grid.weights[range.start + p];
                        let [rho, x, y] = [0, 1, 2].map(|z| densities[z].rho[p]);
                        let (_, second, third) = functional.eval3(rho, 0.0);
                        *q = second.v2rho2 * x * y;
                        for (wv, v) in wv.iter_mut().zip([
                            third.v3rho3 * x * y,
                            second.v2rho2 * y,
                            second.v2rho2 * x,
                        ]) {
                            wv.push(w * v);
                        }
                    }
                    let mut part = [vec![0.0; 3 * natm], vec![0.0; 3 * natm]];
                    for z in 0..3 {
                        add_chunk(
                            block,
                            &phi_d[z],
                            matrices[z],
                            &wv[z],
                            &[],
                            &atom_of,
                            &parent[range.clone()],
                            &mut part,
                        );
                    }
                    part
                },
            )
            .collect();
        for part in parts.iter().flatten() {
            sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
        }
    }
    let weight = weight_term(grid, &values)?;
    sum.iter_mut().zip(&weight).for_each(|(s, w)| *s += w);
    Ok(sum)
}
