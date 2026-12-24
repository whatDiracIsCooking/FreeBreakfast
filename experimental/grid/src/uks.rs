//! The exchange-correlation energy and both spins' Kohn-Sham matrices at
//! fixed AO spin-density matrices `D_a`, `D_b` on a
//! [`MolecularGrid`](crate::molecule::MolecularGrid), PySCF's
//! `numint.nr_uks`: [`crate::ks`] for two spins, and its value at
//! `D_a + D_b` when they are equal. With `ρ_s` and `∇ρ_s` from `D_s`
//! ([`crate::ks_density`]), `σ_ss' = ∇ρ_s · ∇ρ_s'` and a functional's `e`,
//! `vrho_s = ∂e/∂ρ_s` and `vsigma_ss' = ∂e/∂σ_ss'`
//! ([`XcSpin`](crate::xc::XcSpin)),
//!
//! ```text
//! N_s    = Σ_g w_g ρ_s,
//! E_xc   = Σ_g w_g e(ρ_a, ρ_b, σ_aa, σ_ab, σ_bb),
//! V_s,μν = ∂E_xc/∂D_s,μν = Σ_g w_g [ vrho_s φ_μ φ_ν + u_s · ∇(φ_μ φ_ν) ],
//! u_s    = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s',    s' the other spin.
//! ```
//!
//! The derivation: `∂ρ_s/∂D_s,μν = φ_μ φ_ν` and
//! `∂∇ρ_s/∂D_s,μν = ∇(φ_μ φ_ν)`, as in [`crate::ks`], and `D_s` moves its own
//! spin's density alone: `σ_ss` by `2 ∇ρ_s · ∇(φ_μ φ_ν)`, `σ_ab`, one
//! variable, by `∇ρ_s' · ∇(φ_μ φ_ν)`, the third σ not at all. So `u_s` is
//! `∂e/∂∇ρ_s`. An LDA's vsigmas are 0 and each V the first term alone.
//!
//! **Chunk by chunk**, as [`crate::ks`]: a chunk's AO block, then
//! [`chunk`](crate::uks::chunk), each spin's density and the functional at
//! each point, and per spin one product over the lower triangle, an LDA's
//! `φᵀ B_s` with `B_s = w vrho_s φ`, a GGA's `φᵀ B_s + B_sᵀ φ` with
//!
//! ```text
//! B_s,pν = ½ w_p vrho_s φ_ν(r_p) + w_p u_s · ∇φ_ν(r_p),
//! ```
//!
//! mirrored at the end, so each `V_s` is symmetric exactly. The order, the
//! independence of the thread count and the absence of a threshold are
//! [`crate::ks`]'s too.

use std::ops::Range;

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::ks::{mirror, order};
use crate::ks_density::{self, CHUNK, Density};
use crate::ks_kernel::add_potential;
use crate::molecule::MolecularGrid;
use crate::xc::{Functional, XcSpin};

/// The chunks [`vxc`] runs in parallel before adding their sums, so that
/// it holds at most this many partial pairs of matrices.
const GROUP: usize = 64;

/// The electron counts, the exchange-correlation energy and its matrices at
/// one pair of spin-density matrices, `nr_uks`'s `(nelec, excsum, vmat)`.
/// Each pair is alpha, then beta.
#[derive(Clone, Debug, PartialEq)]
pub struct Vxc {
    /// `N_s = Σ_g w_g ρ_s`.
    pub electrons: [f64; 2],
    /// `E_xc = Σ_g w_g e`, hartree.
    pub exc: f64,
    /// `V_s,μν = ∂E_xc/∂D_s,μν`, each `nao × nao`, symmetric exactly.
    pub matrices: [Vec<f64>; 2],
}

/// Each spin's N, E_xc and each spin's V of `functional` at
/// `dms = [D_a, D_b]` (each `nao × nao`, symmetric, either index order) on
/// `grid`, chunk by chunk (module doc).
///
/// # Errors
///
/// None yet, as [`crate::ks::vxc`].
///
/// # Panics
///
/// If either of `dms` is not `nao × nao`.
pub fn vxc(
    grid: &MolecularGrid,
    ao: &Ao<'_>,
    dms: [&[f64]; 2],
    functional: Functional,
) -> Result<Vxc> {
    let nao = ao.nao();
    for dm in dms {
        assert_eq!(dm.len(), nao * nao, "each dm is nao × nao");
    }
    let order = order(functional);
    let ranges: Vec<Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    let zeros = || [0, 1].map(|_| vec![0.0; nao * nao]);
    let mut out = Vxc {
        electrons: [0.0; 2],
        exc: 0.0,
        matrices: zeros(),
    };
    for group in ranges.chunks(GROUP) {
        let parts: Vec<Vxc> = group
            .par_iter()
            .map_init(
                || (Vec::new(), [Vec::new(), Vec::new()]),
                |(values, phi_d): &mut (Vec<f64>, [Vec<f64>; 2]), range| {
                    let weights = &grid.weights[range.clone()];
                    let n = weights.len();
                    values.resize(n * nao * components(order), 0.0);
                    ao.eval_chunk(&grid.points[range.clone()], order, values);
                    let (density, xc) = chunk(values, n, nao, dms, functional, phi_d);
                    let mut part = Vxc {
                        electrons: [0, 1].map(|s| {
                            let rho = &density[s].rho;
                            weights.iter().zip(rho).map(|(w, r)| w * r).sum()
                        }),
                        exc: weights.iter().zip(&xc).map(|(w, x)| w * x.e).sum(),
                        matrices: zeros(),
                    };
                    let potential = potential(weights, &density, &xc);
                    for (s, (wv, wu)) in potential.iter().enumerate() {
                        // φD_s's buffer, which ρ_s no longer needs, takes B_s.
                        let (b, v) = (&mut phi_d[s], &mut part.matrices[s]);
                        add_potential(values, n, nao, wv, wu, b, v);
                    }
                    part
                },
            )
            .collect();
        for part in &parts {
            out.exc += part.exc;
            for s in 0..2 {
                out.electrons[s] += part.electrons[s];
                (out.matrices[s].iter_mut().zip(&part.matrices[s])).for_each(|(s, p)| *s += p);
            }
        }
    }
    for v in &mut out.matrices {
        mirror(v, nao);
    }
    Ok(out)
}

/// One chunk of `n` points' spin densities through
/// [`order`]`(functional)` and [`Functional::eval_spin`] at each point, from
/// their AOs already evaluated, as [`crate::ks::chunk`]; `phi_d[s]` is
/// resized and left holding `φD_s`. Serial.
///
/// # Panics
///
/// As [`ks_density::chunk`] at that order.
#[must_use]
pub fn chunk(
    ao_chunk: &[f64],
    n: usize,
    nao: usize,
    dms: [&[f64]; 2],
    functional: Functional,
    phi_d: &mut [Vec<f64>; 2],
) -> ([Density; 2], Vec<XcSpin>) {
    let density = densities(ao_chunk, n, nao, order(functional), dms, phi_d);
    let xc = (0..n)
        .map(|p| {
            let (rho, sigma) = point(&density, p);
            functional.eval_spin(rho, sigma)
        })
        .collect();
    (density, xc)
}

/// Each spin's density through `order` at one chunk of `n` points,
/// [`ks_density::chunk`] at each of `dms`; `phi_d[s]` is resized and left
/// holding `φD_s`. Serial.
pub(crate) fn densities(
    ao_chunk: &[f64],
    n: usize,
    nao: usize,
    order: usize,
    dms: [&[f64]; 2],
    phi_d: &mut [Vec<f64>; 2],
) -> [Density; 2] {
    [0, 1].map(|s| {
        phi_d[s].resize(n * nao, 0.0);
        ks_density::chunk(ao_chunk, n, nao, order, dms[s], &mut phi_d[s])
    })
}

/// Point `p`'s `[ρ_a, ρ_b]` and `[σ_aa, σ_ab, σ_bb]`, what
/// [`Functional::eval_spin`] and [`Functional::eval_spin2`] take; the σ are 0
/// at order 0.
pub(crate) fn point(density: &[Density; 2], p: usize) -> ([f64; 2], [f64; 3]) {
    let [a, b] = density;
    let sigma = if a.grad.is_empty() {
        [0.0; 3]
    } else {
        let ab = (0..3).map(|k| a.grad[p][k] * b.grad[p][k]).sum();
        [a.sigma[p], ab, b.sigma[p]]
    };
    ([a.rho[p], b.rho[p]], sigma)
}

/// `[u_a, u_b]`, `u_s = ∂e/∂∇ρ_s = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s'` at one
/// point, `grad` its `[∇ρ_a, ∇ρ_b]`.
pub(crate) fn gradient_partials([aa, ab, bb]: [f64; 3], grad: [[f64; 3]; 2]) -> [[f64; 3]; 2] {
    let [a, b] = grad;
    [
        [0, 1, 2].map(|k| 2.0 * aa * a[k] + ab * b[k]),
        [0, 1, 2].map(|k| 2.0 * bb * b[k] + ab * a[k]),
    ]
}

/// Per spin, each point's `w vrho_s` and `w u_s`, the latter empty at order 0
/// (an LDA): what [`add_potential`] contracts into `V_s`'s lower triangle, and
/// an xc gradient's weighted potentials.
pub(crate) fn potential(
    weights: &[f64],
    density: &[Density; 2],
    xc: &[XcSpin],
) -> [(Vec<f64>, Vec<[f64; 3]>); 2] {
    let [a, b] = density;
    let points = weights.iter().zip(xc);
    let u: Vec<[[f64; 3]; 2]> = (points.clone().zip(a.grad.iter().zip(&b.grad)))
        .map(|((w, xc), (a, b))| gradient_partials(xc.vsigma, [*a, *b]).map(|u| u.map(|u| w * u)))
        .collect();
    [0, 1].map(|s| {
        let wv = points.clone().map(|(w, xc)| w * xc.vrho[s]).collect();
        (wv, u.iter().map(|u| u[s]).collect())
    })
}
