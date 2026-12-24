//! The kernel's product `f[X]` differentiated along one direction `a` of the
//! nuclei at fixed D and X, every grid-response term included. With
//! `v = v2rho2 ρ_X`, an LDA's is `f[X]_μν = Σ_g w_g v φ_μ φ_ν`, so
//!
//! ```text
//! f[X][a]_μν = Σ_g ( v_g W[a] v + w v[a] ) φ_μ φ_ν + w v ( φ_μ[a] φ_ν + φ_μ φ_ν[a] ),
//! v[a]   = v3rho3 ρ_X ρ[a] + v2rho2 ρ_X[a],
//! φ_μ[a] = ∇φ_μ · (a_P − a_{A(μ)}),      ρ_Z[a] = 2 Σ_μ φ_μ[a] (φZ)_μ,
//! ```
//!
//! `v_g` the point's stamp volume, P the atom it rides on, `A(μ)` the AO's, and
//! `W[a]` the partition weight's derivative ([`crate::becke_d1`]): the AOs on
//! their atoms, the points on theirs and the weights, all along `a` at once,
//! where [`crate::vxc_derivative`] takes `3N` coordinates apart.
//!
//! A GGA's `f[X]_μν = Σ_g w_g [ v φ_μ φ_ν + u · ∇(φ_μ φ_ν) ]` has `v` and `u` the
//! kernel's changes along X, `(v, u) = (vrho, u)[X]` ([`crate::ks_kernel`]), and
//!
//! ```text
//! (v, u)[a] = (vrho, u)[X, R] + (vrho, u)[X[a]],
//! ∇ρ_Z[a]   = 2 Σ_μ ( ∇φ_μ[a] (φZ)_μ + ∇φ_μ (φ[a] Z)_μ ),
//! ```
//!
//! the second changes along X and `R = (ρ[a], ∇ρ[a])`, D's own
//! (`ks_kernel/second.rs`), and the first along ρ_X's and ∇ρ_X's.
//! `∇φ_μ[a] = ∇∇φ_μ (a_P − a_{A(μ)})`, the AOs' second derivatives the highest.
//!
//! It is contracted as `φᵀB + Bᵀφ`, and for a GGA `φ[a]ᵀC + Cᵀφ[a]` beside it,
//! with `(wv)[a] = v_g W[a] v + w v[a]`, `(wu)[a]` alike, and
//!
//! ```text
//! B = ½ (wv)[a] φ + w v φ[a] + (wu)[a] · ∇φ + w u · ∇φ[a],      C = w u · ∇φ.
//! ```

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use rayon::prelude::*;

use super::Gga;
use crate::ao::{Ao, PAIRS, components};
use crate::ks::{self, add_lower, order};
use crate::ks_density::{self, CHUNK, Density};
use crate::ks_hessian::Weights;
use crate::molecule::MolecularGrid;
use crate::xc::Functional;

/// The chunks [`derivative`] runs in parallel before adding their sums, so
/// that it holds at most this many partial matrices.
const GROUP: usize = 64;

/// The derivative along `a` (one value per nuclear coordinate `3 C + k`) of
/// [`KsKernel::apply`](super::KsKernel::apply)`(x)`, the kernel of `functional`
/// at `dm`, the elements of both matrices fixed (each `nao × nao`, symmetric,
/// either index order): `nao × nao`, symmetric exactly. `basis` is the placed
/// basis the AOs are, on `grid`'s nuclei in their order.
///
/// # Errors
///
/// The partition weights' ([`crate::neighbours`]).
///
/// # Panics
///
/// If `basis` is not placed on as many atoms as `grid`, a matrix is not
/// `nao × nao`, or `a` is not `3N` long.
pub fn derivative(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
    x: &[f64],
    a: &[f64],
) -> Result<Vec<f64>> {
    matrix_derivative(grid, basis, [dm, x], functional, a, order(functional))
}

/// [`derivative`] at `[dm, x]`, through the terms a density of derivative order
/// `order` has: `functional`'s own, or 1 for an LDA through a GGA's.
pub(super) fn matrix_derivative(
    grid: &MolecularGrid,
    basis: &BasisSet,
    matrices: [&[f64]; 2],
    functional: Functional,
    a: &[f64],
    order: usize,
) -> Result<Vec<f64>> {
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    assert_eq!(a.len(), 3 * natm, "a is one value per nuclear coordinate");
    let ao = Ao::new(basis);
    let nao = ao.nao();
    for d in matrices {
        assert_eq!(d.len(), nao * nao, "a matrix is nao × nao");
    }
    let atom_of = ao.atoms();
    let (riding, volumes) = grid.riding();
    let ranges: Vec<Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    let mut out = vec![0.0; nao * nao];
    for group in ranges.chunks(GROUP) {
        let parts: Vec<Vec<f64>> = group
            .par_iter()
            .map_init(Buffers::default, |buffers, range| -> Result<Vec<f64>> {
                let n = range.len();
                let points = &riding[range.clone()];
                let block = &mut buffers.block;
                block.resize(n * nao * components(order + 1), 0.0);
                ao.eval_chunk(&grid.points[range.clone()], order + 1, block);
                // At each point, each atom's motion against it.
                let against = |atom: usize| -> Vec<[f64; 3]> {
                    (points.iter())
                        .map(|p| [0, 1, 2].map(|k| a[3 * p.parent + k] - a[3 * atom + k]))
                        .collect()
                };
                let against: Vec<_> = (0..natm).map(against).collect();
                move_aos(block, order, &atom_of, &against, &mut buffers.moved);
                let states =
                    matrices.map(|z| State::new(block, &buffers.moved, order, z, &mut buffers.phi));
                let vw = Weights::new(grid, points, &volumes[range.clone()])?.along(a);
                let potential =
                    Potential::new(functional, &states, &grid.weights[range.clone()], &vw);
                let mut out = vec![0.0; nao * nao];
                potential.add(block, &buffers.moved, nao, &mut buffers.phi, &mut out);
                Ok(out)
            })
            .collect::<Result<_>>()?;
        for part in &parts {
            out.iter_mut().zip(part).for_each(|(s, p)| *s += p);
        }
    }
    ks::mirror(&mut out, nao);
    Ok(out)
}

/// What a worker reuses from chunk to chunk.
#[derive(Default)]
struct Buffers {
    /// The chunk's AO block, through one derivative past the density's.
    block: Vec<f64>,
    /// Its change along `a`, through the density's order.
    moved: Vec<f64>,
    /// `φZ`, `φ[a] Z`, B and C in turn.
    phi: Vec<f64>,
}

/// `moved = φ[a]`, and `∇φ[a]` at order 1, in the block's layout: `against` each
/// atom's `a_P − a_A` at every point.
fn move_aos(
    block: &[f64],
    order: usize,
    atom_of: &[usize],
    against: &[Vec<[f64; 3]>],
    moved: &mut Vec<f64>,
) {
    let (n, nao) = (against[0].len(), atom_of.len());
    moved.resize(n * nao * components(order), 0.0);
    // The components ∂_k of component c is.
    let slope = |c: usize| match c {
        0 => [1, 2, 3],
        _ => [0, 1, 2].map(|k| {
            let pair = (k.min(c - 1), k.max(c - 1));
            4 + PAIRS
                .iter()
                .position(|&p| p == pair)
                .expect("every pair is stored")
        }),
    };
    for (i, out) in moved.chunks_exact_mut(n).enumerate() {
        let (mu, c) = (i % nao, i / nao);
        let d = slope(c).map(|k| &block[n * (mu + nao * k)..][..n]);
        for (p, (out, u)) in out.iter_mut().zip(&against[atom_of[mu]]).enumerate() {
            *out = u[0] * d[0][p] + u[1] * d[1][p] + u[2] * d[2][p];
        }
    }
}

/// One matrix's density at a chunk's points, and its change along `a`; the
/// gradients empty for an LDA.
struct State {
    rho: Vec<f64>,
    grad: Vec<[f64; 3]>,
    rho_a: Vec<f64>,
    grad_a: Vec<[f64; 3]>,
}

impl State {
    fn new(block: &[f64], moved: &[f64], order: usize, z: &[f64], phi: &mut Vec<f64>) -> Self {
        let nao = z.len().isqrt();
        let size = moved.len() / components(order);
        let n = size / nao;
        phi.resize(size, 0.0);
        let Density { rho, grad, .. } = ks_density::chunk(block, n, nao, order, z, phi);
        // 2 Σ_μ (component c of `of`)_μ (the product in φ)_μ at each point.
        let contract = |of: &[f64], c: usize, phi: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; n];
            for (of, phi) in of[size * c..][..size]
                .chunks_exact(n)
                .zip(phi.chunks_exact(n))
            {
                for ((out, x), y) in out.iter_mut().zip(of).zip(phi) {
                    *out += 2.0 * x * y;
                }
            }
            out
        };
        let rho_a = contract(moved, 0, phi);
        let mut grad_a = Vec::new();
        if order > 0 {
            let own = [1, 2, 3].map(|c| contract(moved, c, phi));
            // φ[a] Z.
            let _ = ks_density::chunk(&moved[..size], n, nao, 0, z, phi);
            let other = [1, 2, 3].map(|c| contract(block, c, phi));
            grad_a = (0..n)
                .map(|p| [0, 1, 2].map(|k| own[k][p] + other[k][p]))
                .collect();
        }
        Self {
            rho,
            grad,
            rho_a,
            grad_a,
        }
    }
}

/// `w v` and `w u` at a chunk's points, and their changes; `u` empty for an LDA.
#[derive(Default)]
struct Potential {
    wv: Vec<f64>,
    wu: Vec<[f64; 3]>,
    wv_a: Vec<f64>,
    wu_a: Vec<[f64; 3]>,
}

impl Potential {
    /// Of `functional` at `[D's, X's]` states, `weights` the points' w and `vw`
    /// their `v_g W[a]`.
    fn new(functional: Functional, [d, x]: &[State; 2], weights: &[f64], vw: &[f64]) -> Self {
        let mut out = Self::default();
        for (p, (w, vw)) in weights.iter().zip(vw).enumerate() {
            if d.grad.is_empty() {
                let (_, second, third) = functional.eval3(d.rho[p], 0.0);
                let v = second.v2rho2 * x.rho[p];
                let v_a = third.v3rho3 * x.rho[p] * d.rho_a[p] + second.v2rho2 * x.rho_a[p];
                out.wv.push(w * v);
                out.wv_a.push(vw * v + w * v_a);
                continue;
            }
            let grad = d.grad[p];
            let sigma = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2];
            let (xc, second, third) = functional.eval3(d.rho[p], sigma);
            let point = Gga {
                vsigma: xc.vsigma,
                v2rhosigma: second.v2rhosigma,
                v2sigma2: second.v2sigma2,
                grad,
            };
            let at_x = (x.rho[p], x.grad[p]);
            let (v, u) = point.change(second.v2rho2, at_x.0, at_x.1);
            let (v_r, u_r) = point.change2(&third, at_x, (d.rho_a[p], d.grad_a[p]));
            let (v_x, u_x) = point.change(second.v2rho2, x.rho_a[p], x.grad_a[p]);
            out.wv.push(w * v);
            out.wv_a.push(vw * v + w * (v_r + v_x));
            out.wu.push(u.map(|u| w * u));
            out.wu_a
                .push([0, 1, 2].map(|k| vw * u[k] + w * (u_r[k] + u_x[k])));
        }
        out
    }

    /// Adds the points' contribution to the lower triangle `out` (module doc),
    /// B and C in `b`.
    fn add(&self, block: &[f64], moved: &[f64], nao: usize, b: &mut [f64], out: &mut [f64]) {
        let (n, gga) = (self.wv.len(), !self.wu.is_empty());
        let size = n * nao;
        let (phi, phi_a) = (&block[..size], &moved[..size]);
        // b += Σ_k f_k (component 1 + k of `of`).
        let slopes = |b: &mut [f64], f: &[[f64; 3]], of: &[f64]| {
            for k in 0..3 {
                for (b, d) in (b.chunks_exact_mut(n)).zip(of[size * (1 + k)..].chunks_exact(n)) {
                    for ((b, d), f) in b.iter_mut().zip(d).zip(f) {
                        *b += f[k] * d;
                    }
                }
            }
        };
        for (i, b) in b.iter_mut().enumerate() {
            let p = i % n;
            *b = 0.5 * self.wv_a[p] * phi[i] + self.wv[p] * phi_a[i];
        }
        if gga {
            slopes(b, &self.wu_a, block);
            slopes(b, &self.wu, moved);
        }
        add_lower(phi, b, n, nao, out);
        add_lower(b, phi, n, nao, out);
        if gga {
            b.fill(0.0);
            slopes(b, &self.wu, block);
            add_lower(phi_a, b, n, nao, out);
            add_lower(b, phi_a, n, nao, out);
        }
    }
}
