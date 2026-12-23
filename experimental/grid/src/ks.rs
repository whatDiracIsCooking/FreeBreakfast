//! The exchange-correlation energy and its Kohn-Sham matrix at a fixed,
//! closed-shell AO density matrix D on a [`MolecularGrid`](crate::molecule::MolecularGrid), PySCF's
//! `numint.nr_rks`: with ρ_g from D at point g ([`crate::ks_density`]) and
//! a functional's `e = ρ ε_xc` and `vrho = ∂e/∂ρ` there ([`crate::xc`]),
//!
//! ```text
//! N    = Σ_g w_g ρ_g,
//! E_xc = Σ_g w_g e(ρ_g),
//! V_μν = ∂E_xc/∂D_μν = Σ_g w_g vrho_g φ_μ(r_g) φ_ν(r_g),
//! ```
//!
//! the last because `∂ρ_g/∂D_μν = φ_μ φ_ν`. An LDA only: a GGA's V adds
//! the σ term, and [`vxc`](crate::ks::vxc) refuses one by name until it does.
//!
//! **Chunk by chunk.** The points are walked in chunks of
//! [`CHUNK`](crate::ks_density::CHUNK). Each chunk evaluates its AO block
//! ([`Ao::eval_chunk`](crate::ao::Ao::eval_chunk)) to the functional's [`order`](crate::ks::order),
//! then [`chunk`](crate::ks::chunk): ρ (and from a GGA's order ∇ρ and σ)
//! by [`ks_density::chunk`](crate::ks_density::chunk), and the functional
//! at each point. Its contribution to V is then one product,
//! `φᵀ B` with `B_pν = w_p vrho_p φ_ν(r_p)`, over the lower triangle
//! `μ >= ν` alone, each entry a dot product over the chunk's points in
//! their order; the upper triangle is mirrored from it at the end, so V is
//! symmetric exactly.
//!
//! **Order and threads.** Chunks run in parallel on the caller's rayon
//! pool a fixed group at a time, each holding its own sums of N, E_xc and
//! V's triangle, and the sums are added in point order, so no buffer grows
//! with the points times `nao²` and the result does not depend on the
//! thread count.
//!
//! **No threshold.** The functionals give zeros at ρ <= 0 and nothing else
//! is cut: every AO at every point, as [`crate::ao`] and
//! [`crate::ks_density`] evaluate them.

use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::ks_density::{self, CHUNK, Density};
use crate::molecule::MolecularGrid;
use crate::xc::{Functional, Xc};

/// The chunks [`vxc`] runs in parallel before adding their sums, so that
/// it holds at most this many partial matrices.
const GROUP: usize = 64;

/// The electron count, the exchange-correlation energy and its matrix at
/// one density matrix, `nr_rks`'s `(nelec, excsum, vmat)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Vxc {
    /// `N = Σ_g w_g ρ_g`.
    pub electrons: f64,
    /// `E_xc = Σ_g w_g e(ρ_g)`, hartree.
    pub exc: f64,
    /// `V_μν = ∂E_xc/∂D_μν`, `nao × nao`, symmetric exactly.
    pub matrix: Vec<f64>,
}

/// The derivative order of the density `functional` takes: 0 (ρ) for an
/// LDA, 1 (ρ, ∇ρ and σ) for a GGA. [`chunk`]'s AO block reaches at least
/// [`components`] of it.
#[must_use]
pub const fn order(functional: Functional) -> usize {
    match functional {
        Functional::Slater | Functional::Vwn5 | Functional::Pw92 | Functional::SlaterVwn5 => 0,
        Functional::PbeX | Functional::PbeC | Functional::Pbe => 1,
    }
}

/// N, E_xc and V of `functional` at `dm` (`nao × nao`, symmetric, either
/// index order) on `grid`, chunk by chunk (module doc).
///
/// # Errors
///
/// `Unsupported` for a GGA, by name: its V needs the σ term, not yet
/// written.
///
/// # Panics
///
/// If `dm` is not `nao × nao`.
pub fn vxc(grid: &MolecularGrid, ao: &Ao<'_>, dm: &[f64], functional: Functional) -> Result<Vxc> {
    let nao = ao.nao();
    assert_eq!(dm.len(), nao * nao, "dm is nao × nao");
    if order(functional) > 0 {
        return Err(Error::unsupported(format!(
            "fb_grid::ks::vxc: {functional:?} is a GGA, and only an LDA's V_xc is written"
        )));
    }
    let ncomp = components(order(functional));
    let ranges: Vec<std::ops::Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    let mut out = Vxc {
        electrons: 0.0,
        exc: 0.0,
        matrix: vec![0.0; nao * nao],
    };
    for group in ranges.chunks(GROUP) {
        let parts: Vec<(f64, f64, Vec<f64>)> = group
            .par_iter()
            .map_init(
                || (Vec::new(), Vec::new()),
                |(values, phi_d): &mut (Vec<f64>, Vec<f64>), range| {
                    let (points, weights) =
                        (&grid.points[range.clone()], &grid.weights[range.clone()]);
                    let n = points.len();
                    values.resize(n * nao * ncomp, 0.0);
                    phi_d.resize(n * nao, 0.0);
                    ao.eval_chunk(points, order(functional), values);
                    let (density, xc) = chunk(values, n, nao, dm, functional, phi_d);
                    let electrons = weights.iter().zip(&density.rho).map(|(w, r)| w * r).sum();
                    let exc = weights.iter().zip(&xc).map(|(w, x)| w * x.e).sum();
                    // B = w vrho φ, column by column into φD's buffer, which
                    // ρ no longer needs.
                    let b = phi_d;
                    for (nu, column) in b.chunks_exact_mut(n.max(1)).take(nao).enumerate() {
                        for (p, out) in column.iter_mut().enumerate() {
                            *out = weights[p] * xc[p].vrho * values[p + n * nu];
                        }
                    }
                    let mut v = vec![0.0; nao * nao];
                    add_lower(&values[..n * nao], b, n, nao, &mut v);
                    (electrons, exc, v)
                },
            )
            .collect();
        for (electrons, exc, v) in &parts {
            out.electrons += electrons;
            out.exc += exc;
            out.matrix.iter_mut().zip(v).for_each(|(s, p)| *s += p);
        }
    }
    for nu in 0..nao {
        for mu in nu + 1..nao {
            out.matrix[nu + nao * mu] = out.matrix[mu + nao * nu];
        }
    }
    Ok(out)
}

/// One chunk of `n` points' density through [`order`]`(functional)` and
/// `functional` at each point, from their AOs already evaluated:
/// `ao_chunk` in [`crate::ao`]'s layout for these `n` points, of any AO
/// order whose [`components`] reach `components(order(functional))`;
/// `phi_d` (`n × nao`) is left holding φD as [`ks_density::chunk`] leaves
/// it. Serial. The per-point values a chunked consumer of the functional
/// takes (V's product, an xc gradient's `w vrho` and the weight term's
/// `e`).
///
/// # Panics
///
/// As [`ks_density::chunk`] at that order.
#[must_use]
pub fn chunk(
    ao_chunk: &[f64],
    n: usize,
    nao: usize,
    dm: &[f64],
    functional: Functional,
    phi_d: &mut [f64],
) -> (Density, Vec<Xc>) {
    let order = order(functional);
    let density = ks_density::chunk(ao_chunk, n, nao, order, dm, phi_d);
    let xc = (0..n)
        .map(|p| functional.eval(density.rho[p], density.sigma.get(p).copied().unwrap_or(0.0)))
        .collect();
    (density, xc)
}

/// `v_μν += Σ_p a_μ(r_p) b_ν(r_p)` over the lower triangle `μ >= ν`, `a`
/// and `b` each `n × nao` (column ν at `n ν`), each entry one dot product
/// over the points in their order. A symmetrised product `aᵀb + bᵀa` is
/// two calls with the operands swapped.
fn add_lower(a: &[f64], b: &[f64], n: usize, nao: usize, v: &mut [f64]) {
    for nu in 0..nao {
        let b_nu = &b[n * nu..][..n];
        for mu in nu..nao {
            let a_mu = &a[n * mu..][..n];
            v[mu + nao * nu] += a_mu.iter().zip(b_nu).map(|(x, y)| x * y).sum::<f64>();
        }
    }
}
