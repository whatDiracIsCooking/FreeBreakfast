//! What [`super::Sa::taken_at`]'s point leaves of the conditions a solve
//! meets.

use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;

use super::super::Carved;
use super::read;

/// The energies ⟨c_r|H|c_r⟩ of the `nr` unit roots and the largest
/// ‖H c_r − E_r c_r‖, H the one `t.sigma` holds.
pub(super) fn on_roots(
    held: &mut Held<'_>,
    t: &Carved<'_>,
    roots: &DeviceBuf<f64>,
    nr: usize,
    h_roots: &mut DeviceBuf<f64>,
    scratch: &mut DeviceBuf<f64>,
    staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, f64, PinnedBuf<f64>)> {
    let dim = t.sigma.dim(CiLayout::Full);
    let len = nr * dim;
    t.sigma.apply(
        held.gpu(0),
        &t.sets.0,
        &t.sets.1,
        CiLayout::Full,
        &part(roots, 0, len),
        &mut part_mut(h_roots, 0, len),
        scratch,
    )?;
    let (c, back) = read(held, roots, len, staging)?;
    let (hc, back) = read(held, h_roots, len, back)?;
    let (mut energies, mut left) = (Vec::with_capacity(nr), 0.0_f64);
    for (c, hc) in c.chunks_exact(dim).zip(hc.chunks_exact(dim)) {
        let e: f64 = c.iter().zip(hc).map(|(x, y)| x * y).sum();
        let r: f64 = c.iter().zip(hc).map(|(x, y)| (y - e * x).powi(2)).sum();
        energies.push(e);
        left = left.max(r.sqrt());
    }
    Ok((energies, left, back))
}

/// The largest |f_pq|, p ≠ q, of f's core and virtual blocks.
pub(super) fn off_diagonal(f: &[f64], m: usize, nc: usize, na: usize) -> f64 {
    let block = |r: std::ops::Range<usize>| {
        r.clone()
            .flat_map(move |p| r.clone().map(move |q| (p, q)))
            .filter(|(p, q)| p != q)
    };
    (block(0..nc).chain(block(nc + na..m))).fold(0.0, |l, (p, q)| l.max(f[p + m * q].abs()))
}
