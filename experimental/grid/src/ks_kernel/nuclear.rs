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
//! For a GGA q is a function of the three gradients too: with `vrho[Y]` and
//! `u[Y]` the kernel's changes along Y ([`crate::ks_kernel`]) and `vrho[X, Y]`
//! and `u[X, Y]` the second changes along both (`ks_kernel/second.rs`),
//!
//! ```text
//! q  = vrho[Y] ρ_X + u[Y] · ∇ρ_X,
//! dq = Σ_Z v_Z dρ_Z + u_Z · d∇ρ_Z,
//! (v, u)_D = (vrho, u)[X, Y],    (v, u)_X = (vrho, u)[Y],    (v, u)_Y = (vrho, u)[X].
//! ```
//!
//! Each density's part is [`crate::ks_gradient`]'s explicit and riding terms at
//! its own matrix, with `v` for `vrho` and its `u`; the weights' is
//! [`weight_term`](crate::response::weight_term)'s at `q_g`.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use rayon::prelude::*;

use super::{GROUP, Gga};
use crate::ao::{Ao, components};
use crate::ks::order;
use crate::ks_density::{self, CHUNK, Density};
use crate::ks_gradient::add_chunk;
use crate::molecule::MolecularGrid;
use crate::response::{Gradient, weight_term};
use crate::xc::Functional;

/// The nuclear gradient of `⟨x, f[y]⟩`, `f` the kernel of `functional` at
/// `dm`, the three matrices' elements fixed (each `nao × nao`, symmetric,
/// either index order), along each nuclear coordinate `3 C + k`, the explicit,
/// riding and weight terms summed. `basis` is the placed basis the AOs are, on
/// `grid`'s nuclei in their order. Symmetric in `x` and `y`.
///
/// # Errors
///
/// [`weight_term`]'s.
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
    Ok(gradient_terms(grid, basis, dm, functional, x, y)?.total())
}

/// [`gradient`] split by term: the explicit one alone is a held grid's.
///
/// # Errors
///
/// [`gradient`]'s.
///
/// # Panics
///
/// As [`gradient`].
pub fn gradient_terms(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    x: &[f64],
    y: &[f64],
) -> Result<Gradient> {
    form_gradient(grid, basis, [dm, x, y], functional, order(functional))
}

/// [`gradient_terms`] at `[dm, x, y]`, through the terms a density of derivative
/// order `order` has: `functional`'s own, or 1 for an LDA through a GGA's.
pub(super) fn form_gradient(
    grid: &MolecularGrid,
    basis: &BasisSet,
    matrices: [&[f64]; 3],
    functional: Functional,
    order: usize,
) -> Result<Gradient> {
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    let ao = Ao::new(basis);
    let nao = ao.nao();
    for d in matrices {
        assert_eq!(d.len(), nao * nao, "a matrix is nao × nao");
    }
    let atom_of = ao.atoms();
    let mut parent = vec![0; grid.points.len()];
    for (atom, range) in grid.ranges.iter().enumerate() {
        parent[range.clone()].fill(atom);
    }

    let ranges: Vec<Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    // q at each point, for the weight term.
    let mut values = vec![0.0; grid.points.len()];
    let mut sums = [vec![0.0; 3 * natm], vec![0.0; 3 * natm]];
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
                    // w v and w u of each density.
                    let mut wv = [(); 3].map(|()| Vec::with_capacity(n));
                    let mut wu = [(); 3].map(|()| Vec::new());
                    for (p, q) in q.iter_mut().enumerate() {
                        let w = grid.weights[range.start + p];
                        let (value, parts) = form(functional, &densities, p);
                        *q = value;
                        for (z, (v, u)) in parts.into_iter().enumerate() {
                            wv[z].push(w * v);
                            wu[z].extend(u.map(|u| u.map(|u| w * u)));
                        }
                    }
                    let mut part = [vec![0.0; 3 * natm], vec![0.0; 3 * natm]];
                    for z in 0..3 {
                        add_chunk(
                            block,
                            &phi_d[z],
                            matrices[z],
                            &wv[z],
                            &wu[z],
                            &atom_of,
                            &parent[range.clone()],
                            &mut part,
                        );
                    }
                    part
                },
            )
            .collect();
        for part in &parts {
            for (sum, part) in sums.iter_mut().zip(part) {
                sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
            }
        }
    }
    let [explicit, riding] = sums;
    let weight = weight_term(grid, &values)?;
    Ok(Gradient {
        explicit,
        riding,
        weight,
    })
}

/// A point's `v`, and a GGA's `u`.
type Partial = (f64, Option<[f64; 3]>);

/// The form's `q` at point p of `[ρ, ρ_X, ρ_Y]`, and its partials by each
/// density, `v` and a GGA's `u` (module doc).
fn form(functional: Functional, densities: &[Density; 3], p: usize) -> (f64, [Partial; 3]) {
    let [rho, x, y] = [0, 1, 2].map(|z| densities[z].rho[p]);
    if densities[0].grad.is_empty() {
        let (_, second, third) = functional.eval3(rho, 0.0);
        let f = second.v2rho2;
        let parts = [(third.v3rho3 * x * y, None), (f * y, None), (f * x, None)];
        return (f * x * y, parts);
    }
    let [grad, grad_x, grad_y] = [0, 1, 2].map(|z| densities[z].grad[p]);
    let (xc, second, third) = functional.eval3(rho, densities[0].sigma[p]);
    let point = Gga {
        vsigma: xc.vsigma,
        v2rhosigma: second.v2rhosigma,
        v2sigma2: second.v2sigma2,
        grad,
    };
    let (v_x, u_x) = point.change(second.v2rho2, y, grad_y);
    let (v_y, u_y) = point.change(second.v2rho2, x, grad_x);
    let (v, u) = point.change2(&third, (x, grad_x), (y, grad_y));
    let q = v_x * x + (u_x[0] * grad_x[0] + u_x[1] * grad_x[1] + u_x[2] * grad_x[2]);
    (q, [(v, Some(u)), (v_x, Some(u_x)), (v_y, Some(u_y))])
}
