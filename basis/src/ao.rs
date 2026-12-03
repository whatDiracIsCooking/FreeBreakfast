//! `:ao`: the canonical Cartesian order.

use crate::function_count_cart;

/// The Cartesian powers `(a, b, c)` of a shell of momentum `l`, in the
/// tree's canonical order, `a` highest, then `b`: `cartesian_powers`.
///
/// s → `(0,0,0)`; p → `(x, y, z)`; d → `(xx, xy, xz, yy, yz, zz)`. The result
/// has [`function_count_cart`]`(l)` entries, and the order is load-bearing:
/// the kernels' Cartesian tiles and the per-AO normalization are laid out
/// against it. Defined for any `l >= 0`.
#[must_use]
pub fn cartesian_powers(l: i32) -> Vec<[i32; 3]> {
    let mut out = Vec::with_capacity(function_count_cart(l) as usize);
    for a in (0..=l).rev() {
        for b in (0..=l - a).rev() {
            out.push([a, b, l - a - b]);
        }
    }
    out
}
