//! The exchange-correlation energy and its Kohn-Sham matrix at a fixed,
//! closed-shell AO density matrix D on a [`MolecularGrid`](crate::molecule::MolecularGrid), PySCF's
//! `numint.nr_rks`: with ρ_g, and for a GGA σ_g = |∇ρ_g|², from D at point
//! g ([`crate::ks_density`]) and a functional's `e = ρ ε_xc`,
//! `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` there ([`crate::xc`]),
//!
//! ```text
//! N    = Σ_g w_g ρ_g,
//! E_xc = Σ_g w_g e(ρ_g, σ_g),
//! V_μν = ∂E_xc/∂D_μν
//!      = Σ_g w_g [ vrho_g φ_μ φ_ν + 2 vsigma_g ∇ρ_g · (∇φ_μ φ_ν + φ_μ ∇φ_ν) ],
//! ```
//!
//! the AOs at r_g. The derivation: `ρ = Σ_μν D_μν φ_μ φ_ν` gives
//! `∂ρ/∂D_μν = φ_μ φ_ν`; `∇ρ = Σ_μν D_μν (∇φ_μ φ_ν + φ_μ ∇φ_ν)` gives
//! `∂∇ρ/∂D_μν = ∇φ_μ φ_ν + φ_μ ∇φ_ν`, so `σ = ∇ρ · ∇ρ` gives
//! `∂σ/∂D_μν = 2 ∇ρ · (∇φ_μ φ_ν + φ_μ ∇φ_ν)`; and the chain rule,
//! `∂e/∂D_μν = vrho ∂ρ/∂D_μν + vsigma ∂σ/∂D_μν`, at each point. An LDA's
//! `vsigma` is 0 and its V the first term alone. A meta-GGA's `e(ρ, σ, τ)`
//! adds `vtau ∂τ/∂D_μν` with `vtau = ∂e/∂τ`, and `τ = ½ Σ_μν D_μν ∇φ_μ ·
//! ∇φ_ν` gives
//!
//! ```text
//! V_μν += Σ_g w_g ½ vtau_g ∇φ_μ · ∇φ_ν.
//! ```
//!
//! **Chunk by chunk.** The points are walked in chunks of
//! [`CHUNK`](crate::ks_density::CHUNK). Each chunk evaluates its AO block
//! ([`Ao::eval_chunk`](crate::ao::Ao::eval_chunk)) to the functional's [`order`](crate::ks::order),
//! then [`chunk`](crate::ks::chunk): ρ (and from a GGA's order ∇ρ and σ)
//! by [`ks_density::chunk`](crate::ks_density::chunk), and the functional
//! at each point. Its contribution to V is then one product over the lower
//! triangle `μ >= ν` alone, each entry a dot product over the chunk's
//! points in their order: an LDA's `φᵀ B` with `B_pν = w_p vrho_p φ_ν(r_p)`,
//! symmetric as it stands; a GGA's the symmetrised `φᵀ B + Bᵀ φ` with
//!
//! ```text
//! B_pν = ½ w_p vrho_p φ_ν(r_p) + 2 w_p vsigma_p ∇ρ_p · ∇φ_ν(r_p),
//! ```
//!
//! whose `μν` entry is the GGA's sum above at the chunk's points (the ½
//! because both halves carry the vrho term); a meta-GGA's the GGA's and,
//! axis by axis, `(∂_kφ)ᵀ (½ w vtau ∂_kφ)`. The upper triangle is
//! mirrored from the lower at the end, so V is symmetric exactly.
//!
//! **Order and threads.** Chunks run in parallel on the caller's rayon
//! pool a fixed group at a time, each holding its own sums of N, E_xc and
//! V's triangle, and the sums are added in point order, so no buffer grows
//! with the points times `nao²` and the result does not depend on the
//! thread count.
//!
//! **No threshold, unless asked.** The functionals give zeros at ρ <= 0 and
//! [`vxc`](crate::ks::vxc) cuts nothing else: every AO at every point.
//! [`vxc_masked`](crate::ks::vxc_masked) takes a cutoff on the AOs: each
//! chunk's products run over the AOs that can exceed it there
//! ([`crate::ks_density`], "The surviving AOs"), and the chunk's product is
//! a triangle over them, scattered into V's.

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::ks_density::{self, Blocks, CHUNK, Density, Kept};
use crate::molecule::MolecularGrid;
use crate::xc::{Functional, XcTau};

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
/// LDA, 1 (ρ, ∇ρ and σ) for a GGA and for a meta-GGA, whose τ
/// ([`Functional::needs_tau`]) takes no more of the AOs. [`chunk`]'s AO
/// block reaches at least [`components`] of it.
#[must_use]
pub const fn order(functional: Functional) -> usize {
    match functional {
        Functional::Slater
        | Functional::Vwn5
        | Functional::Pw92
        | Functional::SlaterVwn5
        | Functional::VwnRpa => 0,
        Functional::PbeX
        | Functional::PbeC
        | Functional::Pbe
        | Functional::B88
        | Functional::Lyp
        | Functional::B3lyp
        | Functional::TpssX
        | Functional::TpssC
        | Functional::Tpss
        | Functional::R2scanX
        | Functional::R2scanC
        | Functional::R2scan
        | Functional::CamB3lyp
        | Functional::Wb97x => 1,
    }
}

/// The `n × nao` products with D that [`chunk`] leaves in its buffer: φD,
/// and for a meta-GGA the three of ∇φD after it.
#[must_use]
pub const fn products(functional: Functional) -> usize {
    if functional.needs_tau() {
        components(1)
    } else {
        1
    }
}

/// N, E_xc and V of `functional` at `dm` (`nao × nao`, symmetric, either
/// index order) on `grid`, chunk by chunk (module doc).
///
/// # Errors
///
/// None yet: every [`Functional`] is written.
///
/// # Panics
///
/// If `dm` is not `nao × nao`.
pub fn vxc(grid: &MolecularGrid, ao: &Ao<'_>, dm: &[f64], functional: Functional) -> Result<Vxc> {
    vxc_masked(grid, ao, dm, functional, None)
}

/// [`vxc`] with each chunk's work over the AOs whose values, and past an LDA
/// first derivatives, can exceed `cutoff` in it ([`Ao::screen`]); at `None`
/// over every AO, [`vxc`] itself.
///
/// # Errors
///
/// As [`vxc`].
///
/// # Panics
///
/// As [`vxc`], or if `cutoff` is not positive.
pub fn vxc_masked(
    grid: &MolecularGrid,
    ao: &Ao<'_>,
    dm: &[f64],
    functional: Functional,
    cutoff: Option<f64>,
) -> Result<Vxc> {
    let nao = ao.nao();
    assert_eq!(dm.len(), nao * nao, "dm is nao × nao");
    let blocks = Blocks::new(ao, order(functional), cutoff);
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
        let parts: Vec<(f64, f64, Kept, Vec<f64>)> = group
            .par_iter()
            .map_init(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(values, phi_d, sub): &mut (Vec<f64>, Vec<f64>, Vec<f64>), range| {
                    let (points, weights) =
                        (&grid.points[range.clone()], &grid.weights[range.clone()]);
                    let n = points.len();
                    let kept = blocks.eval(points, values);
                    let (nao, dm) = (kept.len(), kept.restrict(dm, sub));
                    phi_d.resize(n * nao * products(functional), 0.0);
                    let (density, xc) = chunk(values, n, nao, dm, functional, phi_d);
                    let electrons = weights.iter().zip(&density.rho).map(|(w, r)| w * r).sum();
                    let exc = weights.iter().zip(&xc).map(|(w, x)| w * x.e).sum();
                    // B column by column into φD's buffer, which ρ no
                    // longer needs: an LDA's w vrho φ, a GGA's
                    // ½ w vrho φ + 2 w vsigma ∇ρ·∇φ (module doc).
                    let (b, grad) = phi_d.split_at_mut(n * nao);
                    let gga = order(functional) > 0;
                    let phi = &values[..n * nao];
                    for (nu, column) in b.chunks_exact_mut(n.max(1)).take(nao).enumerate() {
                        for (p, out) in column.iter_mut().enumerate() {
                            let w = weights[p];
                            *out = if gga {
                                let g = density.grad[p];
                                let dot = (0..3)
                                    .map(|k| g[k] * values[p + n * (nu + nao * (k + 1))])
                                    .sum::<f64>();
                                0.5 * w * xc[p].vrho * phi[p + n * nu]
                                    + 2.0 * w * xc[p].vsigma * dot
                            } else {
                                w * xc[p].vrho * phi[p + n * nu]
                            };
                        }
                    }
                    let mut v = vec![0.0; nao * nao];
                    add_lower(phi, b, n, nao, &mut v);
                    if gga {
                        add_lower(b, phi, n, nao, &mut v);
                    }
                    // A meta-GGA's ½ w vtau ∂_kφ, into ∇φD's buffer.
                    for (k, scaled) in grad.chunks_exact_mut((n * nao).max(1)).enumerate() {
                        let grad_phi = &values[n * nao * (k + 1)..][..n * nao];
                        for (i, out) in scaled.iter_mut().enumerate() {
                            let p = i % n;
                            *out = 0.5 * weights[p] * xc[p].vtau * grad_phi[i];
                        }
                        add_lower(grad_phi, scaled, n, nao, &mut v);
                    }
                    (electrons, exc, kept, v)
                },
            )
            .collect();
        for (electrons, exc, kept, v) in &parts {
            out.electrons += electrons;
            out.exc += exc;
            kept.scatter_lower(v, &mut out.matrix);
        }
    }
    mirror(&mut out.matrix, nao);
    Ok(out)
}

/// The upper triangle of `v` (`nao × nao`) copied from its lower.
pub(crate) fn mirror(v: &mut [f64], nao: usize) {
    for nu in 0..nao {
        for mu in nu + 1..nao {
            v[nu + nao * mu] = v[mu + nao * nu];
        }
    }
}

/// One chunk of `n` points' density through [`order`]`(functional)` and
/// `functional` at each point (`vtau` 0 but for a meta-GGA), from their AOs
/// already evaluated:
/// `ao_chunk` in [`crate::ao`]'s layout for these `n` points, of any AO
/// order whose [`components`] reach `components(order(functional))`;
/// `phi_d` (`n × nao ×` [`products`]`(functional)`) is left holding φD as
/// [`ks_density::chunk`] leaves it, and a meta-GGA's ∇φD as
/// [`ks_density::chunk_with_tau`] does. Serial. The per-point values a chunked consumer of the functional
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
) -> (Density, Vec<XcTau>) {
    let density = if functional.needs_tau() {
        ks_density::chunk_with_tau(ao_chunk, n, nao, dm, phi_d)
    } else {
        ks_density::chunk(ao_chunk, n, nao, order(functional), dm, phi_d)
    };
    let at = |of: &[f64], p: usize| of.get(p).copied().unwrap_or(0.0);
    let xc = (0..n)
        .map(|p| functional.eval_tau(density.rho[p], at(&density.sigma, p), at(&density.tau, p)))
        .collect();
    (density, xc)
}

/// `v_μν += Σ_p a_μ(r_p) b_ν(r_p)` over the lower triangle `μ >= ν`, `a`
/// and `b` each `n × nao` (column ν at `n ν`), each entry one dot product
/// over the points in their order. A symmetrised product `aᵀb + bᵀa` is
/// two calls with the operands swapped.
pub(crate) fn add_lower(a: &[f64], b: &[f64], n: usize, nao: usize, v: &mut [f64]) {
    for nu in 0..nao {
        let b_nu = &b[n * nu..][..n];
        for mu in nu..nao {
            let a_mu = &a[n * mu..][..n];
            v[mu + nao * nu] += a_mu.iter().zip(b_nu).map(|(x, y)| x * y).sum::<f64>();
        }
    }
}
