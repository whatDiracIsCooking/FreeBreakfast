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
//! It is contracted as `φᵀB + Bᵀφ` with
//! `B = ½ ( v_g W[a] v + w v[a] ) φ + w v φ[a]`: two products of the AOs, and
//! one of φ with each of D and X.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::ks::{self, add_lower, order};
use crate::ks_density::{self, CHUNK};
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
/// `Unsupported` for a functional that is not an LDA; the partition weights'
/// ([`crate::neighbours`]).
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
    if order(functional) > 0 {
        return Err(Error::unsupported(format!(
            "fb_grid::ks_kernel::derivative takes an LDA, not {functional:?}"
        )));
    }
    let natm = grid.nuclei.len();
    assert_eq!(
        basis.natoms() as usize,
        natm,
        "basis is placed on the grid's atoms"
    );
    assert_eq!(a.len(), 3 * natm, "a is one value per nuclear coordinate");
    let ao = Ao::new(basis);
    let nao = ao.nao();
    for d in [dm, x] {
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
                let Buffers { block, moved, phi } = buffers;
                let points = &riding[range.clone()];
                block.resize(n * nao * components(1), 0.0);
                ao.eval_chunk(&grid.points[range.clone()], 1, block);

                // φ[a].
                moved.resize(n * nao, 0.0);
                let column = |mu: usize, c: usize| &block[n * (mu + nao * c)..][..n];
                for (mu, &atom) in atom_of.iter().enumerate() {
                    let out = &mut moved[n * mu..][..n];
                    let d = [1, 2, 3].map(|k| column(mu, k));
                    for (p, out) in out.iter_mut().enumerate() {
                        let parent = points[p].parent;
                        *out = (0..3)
                            .map(|k| (a[3 * parent + k] - a[3 * atom + k]) * d[k][p])
                            .sum();
                    }
                }

                // ρ and ρ_X, and their changes.
                let mut changes = [(); 2].map(|()| vec![0.0; n]);
                let densities = [0, 1].map(|z| {
                    phi.resize(n * nao, 0.0);
                    let density = ks_density::chunk(block, n, nao, 0, [dm, x][z], phi);
                    for (moved, phi_z) in moved.chunks_exact(n).zip(phi.chunks_exact(n)) {
                        for ((s, m), z) in changes[z].iter_mut().zip(moved).zip(phi_z) {
                            *s += 2.0 * m * z;
                        }
                    }
                    density.rho
                });

                // Half of (w v)[a], and w v.
                let vw = Weights::new(grid, points, &volumes[range.clone()])?.along(a);
                let (mut half, mut wv) = (Vec::with_capacity(n), Vec::with_capacity(n));
                for p in 0..n {
                    let w = grid.weights[range.start + p];
                    let x = densities[1][p];
                    let (_, second, third) = functional.eval3(densities[0][p], 0.0);
                    let v = second.v2rho2 * x;
                    let v_a = third.v3rho3 * x * changes[0][p] + second.v2rho2 * changes[1][p];
                    half.push(0.5 * (vw[p] * v + w * v_a));
                    wv.push(w * v);
                }

                // B, in φZ's buffer, which the densities no longer need.
                let b = phi;
                for (mu, b) in b.chunks_exact_mut(n).enumerate() {
                    let (phi, moved) = (column(mu, 0), &moved[n * mu..][..n]);
                    for p in 0..n {
                        b[p] = half[p] * phi[p] + wv[p] * moved[p];
                    }
                }
                let mut out = vec![0.0; nao * nao];
                let phi = &block[..n * nao];
                add_lower(phi, b, n, nao, &mut out);
                add_lower(b, phi, n, nao, &mut out);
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
    /// The chunk's AO block.
    block: Vec<f64>,
    /// Its change along `a`.
    moved: Vec<f64>,
    /// `φZ`, and then B.
    phi: Vec<f64>,
}
