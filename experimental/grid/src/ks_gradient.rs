//! The nuclear gradient of an LDA's exchange-correlation energy at a
//! fixed, closed-shell AO density matrix D, every grid-response term
//! included: PySCF's `grad.rks` with `grid_response=True`
//! (`get_vxc_full_response`) for the xc part alone.
//!
//! **The energy** is [`ks`](crate::ks)'s,
//!
//! ```text
//! E_xc(R) = Σ_g w_g(R) e(ρ_g),   ρ_g = Σ_μν D_μν φ_μ(r_g) φ_ν(r_g),
//! ```
//!
//! with D's elements held fixed (they do not move with the geometry), each
//! AO `φ_μ(r) = χ_μ(r − R_A)` riding on its atom A = `a(μ)`, each point
//! riding on its parent P, `r_g = R_P + s_g` with the offset `s_g` fixed,
//! and its weight `w_g = v_g W_P(r_g; R)`, its stamp volume times its
//! parent's partition weight, as in [`crate::response`].
//!
//! **The gradient.** Along nucleus C,
//!
//! ```text
//! dE_xc/dR_C = Σ_g (dw_g/dR_C) e_g + Σ_g w_g vrho_g dρ_g/dR_C,
//! ```
//!
//! `vrho = ∂e/∂ρ`. `ρ_g` moves two ways: its AOs on C move, `∂φ_μ/∂R_C =
//! −δ_{a(μ)C} ∇φ_μ`, so (D symmetric) `∂ρ_g/∂R_C = −2 Σ_{μ on C} ∇φ_μ(r_g)
//! (φD)_μ(r_g)` with `(φD)_μ = Σ_ν φ_ν D_νμ`; and a point riding on C moves
//! with it, `dr_g/dR_C = δ_{PC}`, adding `δ_{PC} ∇ρ(r_g)`, `∇ρ = 2 Σ_μ ∇φ_μ
//! (φD)_μ` ([`crate::ks_density`]). So the gradient is three terms,
//! reported apart in [`Gradient`](crate::response::Gradient) as the
//! model's are:
//!
//! ```text
//! explicit_C = −2 Σ_g w_g vrho_g Σ_{μ on C} ∇φ_μ(r_g) (φD)_μ(r_g),
//! riding_C   = +Σ_{g on C} w_g vrho_g ∇ρ(r_g),
//! weight_C   = Σ_g v_g e_g dW_P(r_g)/dR_C,
//! ```
//!
//! the explicit term the gradient of a fixed grid, the weight term
//! [`response::weight_term`](crate::response::weight_term)'s at `e_g`, its
//! own riding (`W_P` at the moving point) included. Summed over C, the
//! explicit term is `−Σ_g w_g vrho_g ∇ρ(r_g)` and the riding term its
//! negative, point by point; the weight term sums to zero by the
//! partition's translation invariance, so the whole gradient does
//! (`tests/ks_gradient.rs`).
//!
//! **Chunk by chunk**, as [`ks::vxc`](crate::ks::vxc): the points in chunks
//! of [`CHUNK`](crate::ks_density::CHUNK), each its AO block through first
//! derivatives ([`Ao::eval_chunk`](crate::ao::Ao::eval_chunk) at order 1)
//! and [`ks::chunk`](crate::ks::chunk), which gives ρ, `e` and `vrho` at
//! each point and leaves φD beside the AOs. Then one pass over the AOs and
//! points: `t_μk(r_g) = ∂_kφ_μ(r_g) (φD)_μ(r_g)` adds `−2 w_g vrho_g t_μk`
//! to the explicit term at `a(μ)` and `2 t_μk` to `∇ρ(r_g)`, whose
//! `w_g vrho_g ∇ρ` goes to the riding term at the point's parent. Each
//! chunk keeps its own sums of `6N` values and writes its points' `e_g`;
//! chunks run on the caller's rayon pool a fixed group at a time and are
//! added in point order, and the weight term takes the `e_g` of every
//! point, one value each, so the result does not depend on the thread
//! count and no buffer grows with the points times `nao` beyond a chunk's.
//!
//! **An LDA only.** A GGA's `e` depends on σ too: its explicit and riding
//! terms add `2 w vsigma ∇ρ · d∇ρ/dR_C`, from the AOs' second derivatives
//! and ∇∇ρ, and [`gradient`](crate::ks_gradient::gradient) refuses one by
//! name until they are written. No threshold: every AO at every point, as
//! [`crate::ks`].

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::ks::{self, order};
use crate::ks_density::CHUNK;
use crate::molecule::MolecularGrid;
use crate::response::{Gradient, weight_term};
use crate::xc::Functional;

/// The chunks [`gradient`] runs in parallel before adding their sums, so
/// that it holds at most this many partial gradients.
const GROUP: usize = 64;

/// The AO derivative order the gradient takes: the AOs' first derivatives.
const AO_ORDER: usize = 1;

/// `dE_xc/dR` of `functional` at `dm` (`nao × nao`, symmetric, either index
/// order, its elements fixed) on `grid`, along each nuclear coordinate
/// `3 C + k`, split by term (module doc): `basis` is the placed basis the
/// AOs are, on `grid`'s nuclei in their order, its atom map telling each
/// AO's atom.
///
/// # Errors
///
/// `Unsupported` for a GGA, by name: its σ terms are not yet written;
/// [`weight_term`]'s.
///
/// # Panics
///
/// If `basis` does not group its shells by `grid`'s atoms, or `dm` is not
/// `nao × nao`.
pub fn gradient(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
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
    assert_eq!(dm.len(), nao * nao, "dm is nao × nao");
    if order(functional) > 0 {
        return Err(Error::unsupported(format!(
            "fb_grid::ks_gradient::gradient: {functional:?} is a GGA, and only an LDA's \
             gradient is written"
        )));
    }
    // Each AO's atom, and each point's parent.
    let mut atom_of = vec![0; nao];
    for atom in 0..basis.natoms() {
        let first = basis.atom_shell_offset(atom);
        for s in first..first + basis.atom_shell_count(atom) {
            let start = basis.ao_offset_sphe(s) as usize;
            let width = basis.shells()[s as usize].function_count_sphe() as usize;
            atom_of[start..start + width].fill(atom as usize);
        }
    }
    let mut parent = vec![0; grid.points.len()];
    for (atom, range) in grid.ranges.iter().enumerate() {
        parent[range.clone()].fill(atom);
    }

    let n3 = 3 * natm;
    let ncomp = components(AO_ORDER);
    let ranges: Vec<std::ops::Range<usize>> = (0..grid.points.len())
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(grid.points.len()))
        .collect();
    let mut values = vec![0.0; grid.points.len()];
    let mut sum = Gradient {
        explicit: vec![0.0; n3],
        riding: vec![0.0; n3],
        weight: Vec::new(),
    };
    for group in ranges.chunks(GROUP) {
        let ends = (group[0].start, group[group.len() - 1].end);
        let parts: Vec<[Vec<f64>; 2]> = group
            .par_iter()
            .zip(values[ends.0..ends.1].par_chunks_mut(CHUNK))
            .map_init(
                || (Vec::new(), Vec::new()),
                |(ao_chunk, phi_d): &mut (Vec<f64>, Vec<f64>), (range, e)| {
                    let points = &grid.points[range.clone()];
                    let n = points.len();
                    ao_chunk.resize(n * nao * ncomp, 0.0);
                    phi_d.resize(n * nao, 0.0);
                    ao.eval_chunk(points, AO_ORDER, ao_chunk);
                    let (_, xc) = ks::chunk(ao_chunk, n, nao, dm, functional, phi_d);
                    let wv: Vec<f64> = (0..n)
                        .map(|p| grid.weights[range.start + p] * xc[p].vrho)
                        .collect();
                    for (e, x) in e.iter_mut().zip(&xc) {
                        *e = x.e;
                    }
                    let mut part = [vec![0.0; n3], vec![0.0; n3]];
                    add_chunk(
                        ao_chunk,
                        phi_d,
                        &wv,
                        &atom_of,
                        &parent[range.clone()],
                        &mut part,
                    );
                    part
                },
            )
            .collect();
        for [explicit, riding] in &parts {
            for (s, p) in [(&mut sum.explicit, explicit), (&mut sum.riding, riding)] {
                s.iter_mut().zip(p).for_each(|(s, p)| *s += p);
            }
        }
    }
    sum.weight = weight_term(grid, &values)?;
    Ok(sum)
}

/// One chunk's explicit and riding terms (module doc) into `part`
/// (`[explicit, riding]`, each `3N`): `ao_chunk` the chunk's AOs through
/// first derivatives in [`crate::ao`]'s layout, `phi_d` its φD as
/// [`ks::chunk`] leaves it, `wv` each point's `w vrho`, `atom_of` each AO's
/// atom and `parents` each point's. A GGA adds its σ terms here: per point
/// a `2 w vsigma ∇ρ` beside `w vrho`, contracted with the AOs' second
/// derivatives and φD and with their first derivatives and `∇φ D`.
fn add_chunk(
    ao_chunk: &[f64],
    phi_d: &[f64],
    wv: &[f64],
    atom_of: &[usize],
    parents: &[usize],
    part: &mut [Vec<f64>; 2],
) {
    let n = wv.len();
    let nao = atom_of.len();
    let mut grad = vec![[0.0; 3]; n];
    for (mu, &a) in atom_of.iter().enumerate() {
        let pd = &phi_d[n * mu..][..n];
        for k in 0..3 {
            let d = &ao_chunk[n * (mu + nao * (1 + k))..][..n];
            let mut explicit = 0.0;
            for p in 0..n {
                let t = d[p] * pd[p];
                explicit += wv[p] * t;
                grad[p][k] += 2.0 * t;
            }
            part[0][3 * a + k] -= 2.0 * explicit;
        }
    }
    for ((g, &w), &c) in grad.iter().zip(wv).zip(parents) {
        for k in 0..3 {
            part[1][3 * c + k] += w * g[k];
        }
    }
}
