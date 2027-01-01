//! Computes N's share of b^A at one root (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx).
//!
//! It is D_A of N's part of L_x, N = E_corr + Φ at the gradient's
//! multipliers, over a run of coordinates, from the Hessian's product
//! along their tangents t_A.
//!
//! N's part of L_x at the orbitals C(R) e^K and the root e^𝒦 c, in their
//! own frame, is the orbital source A's p > q entries and the root's
//! P y / |c|, both functions of the MO inputs (h, B, c) alone. Along
//! (R, x^A) their derivatives are the product's Ȧ and ẏ along t_A
//! (`hessian_product`'s "X and A", "The product on the sphere"), with no
//! frame term, so the share is the same in the gradient's own frame and
//! the joint one. The κ_oo rows are Ȧ's core and virtual blocks, which
//! z^c,A divides (eq. zcx).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSlice, HostSliceMut, Part, part};
use fb_mcscf::orbital_pairs::Pairs;

use super::super::adjoint::read;
use super::super::hessian_product::product_len;
use crate::functional::Functional;

/// What [`n_share`] returns, each a coordinate's column after another.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct NShare {
    /// The (κ_nr, c) rows: Ȧ's entries over [`Pairs`]' packed order, then
    /// the root's ẏ over the product's determinants.
    pub rows: Vec<f64>,
    /// The κ_oo rows as Ȧ's core–core and virtual–virtual blocks, `n_mo²`
    /// column-major, antisymmetric, every other entry zero.
    pub koo: Vec<f64>,
}

/// Returns b^A's N share over the coordinates of `product`.
///
/// `product` is a [`super::super::hessian_product::sc_hessian_product`]'s
/// or `pc_hessian_product`'s along their tangents t_A (the root's part
/// orthogonal to the root) at the point, laid out as there over `n_det`
/// determinants; read through the host end, a coordinate's Ȧ and ẏ at a
/// time.
///
/// # Errors
/// `InvalidConfig` for a host end under one coordinate's Ȧ or ẏ;
/// [`Pairs::new`]'s; a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(product.len() % product_len(f, n_det), 0),
    "the product is whole coordinates"
)]
#[track_caller]
pub fn n_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    product: Part<'_, f64>,
    n_det: usize,
    host: &mut Option<H>,
) -> Result<NShare> {
    let (m, c) = (f.n_mo(), &f.counts);
    let (m2, bq) = (m * m, c.aux * m * m);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if room < m2.max(n_det) {
        return Err(Error::config(format!(
            "nevpt2 cubic N share: the host end holds {room} doubles, under the {} of one \
             coordinate's Ȧ or ẏ",
            m2.max(n_det)
        )));
    }
    let pairs = Pairs::new(m, c.core, c.act)?;
    let k = product.len() / product_len(f, n_det);
    let (y_at, a_at) = (k * (m2 + bq), k * (2 * m2 + bq + n_det));
    let inactive = |p: usize| p < c.core || p >= c.core + c.act;
    let same = |p: usize, q: usize| (p < c.core) == (q < c.core);
    let per = pairs.count() + n_det;
    #[expect(clippy::disallowed_macros, reason = "b^A is held on the host")]
    let (mut rows, mut koo) = (vec![0.0; k * per], vec![0.0; k * m2]);
    for x in 0..k {
        let a_dot = read(gpu, host, &part(&product, a_at + x * m2, m2))?;
        let y_dot = read(gpu, host, &part(&product, y_at + x * n_det, n_det))?;
        let (column, oo) = (
            &mut rows[x * per..(x + 1) * per],
            &mut koo[x * m2..(x + 1) * m2],
        );
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    column[at] = a_dot[p + m * q];
                } else if inactive(p) && inactive(q) && same(p, q) {
                    oo[p + m * q] = a_dot[p + m * q];
                    oo[q + m * p] = a_dot[q + m * p];
                }
            }
        }
        column[pairs.count()..].copy_from_slice(&y_dot);
    }
    Ok(NShare { rows, koo })
}
