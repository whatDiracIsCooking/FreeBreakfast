//! Phase 4 of the response part: the closing products over the heap's
//! stacks, a column batch then each row batch against it, and
//! `H_resp = R + Rᵀ`.

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{ForkStream, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};

use super::layout::small;
use super::{ResponseTenants, batches};
use crate::{GPU0, LEFT, OP_N, OP_T};

impl ResponseTenants<'_> {
    /// Phase 4 over the `n_atom` atoms' coordinates, from the heap's
    /// stacks ([`ResponseHeap`](super::ResponseHeap)'s layouts): `P = B̃ᵀ U
    /// + S_ooᵀ F_oo` and `Q = S_ooᵀ (G_oo + S_oo ∘ E)`, `E_ij = ε_i + ε_j`,
    /// a column batch of the layout's atoms then each row batch against
    /// it, then `H_resp = R + Rᵀ` with `R = −2 P + Q`, symmetric by
    /// construction, into `response`, `3 n_atom × 3 n_atom`, element
    /// `(x, y)` at `x 3 n_atom + y`.
    ///
    /// # Errors
    /// An enqueue's or a read's failure.
    ///
    /// # Panics
    /// If a staging slot is empty: a phase kept its block.
    #[allow(clippy::too_many_lines, reason = "the two batch loops and the sum")]
    pub fn products(
        &mut self,
        held: &mut Held<'_>,
        side: &ForkStream,
        n_atom: usize,
        (s_po, f_po, g_po): (&[f64], &[f64], &[f64]),
        (u, stationary): (&[f64], &[f64]),
        response: &mut [f64],
    ) -> Status {
        let _products = scope!(info, "products");
        let (n, o, x) = (self.n, self.o, 3 * n_atom);
        let vo = (n - o) * o;
        let o2 = o * o;
        // In range: the layout's batch held its extents to i32.
        let (oo_i, vo_i, xi) = (o2 as i32, vo as i32, x as i32);
        let [l_eps, l_e] = small(o, 3 * self.atoms);
        let e = part(&self.small, l_eps, l_e);
        let [oo_sa, oo_sc, oo_fc, oo_gc, oo_t, oo_wc] = &mut self.oo;
        let [p_acc, q_acc, r_acc] = &mut self.products;
        for cols in batches(n_atom, self.atoms) {
            let (c0, wc) = (3 * cols.start, 3 * cols.len());
            let wci = wc as i32;
            let [h_u, h_s, h_f] = self.stage.each_mut().map(|s| s.take().expect("staged"));
            let (mut h_u, mut h_s, mut h_f) = (h_u, h_s, h_f);
            let mut h_g = self.stage_mo.take().expect("staged");
            h_u[..wc * vo].copy_from_slice(&u[c0 * vo..(c0 + wc) * vo]);
            pack_oo(s_po, (n, o), c0..c0 + wc, &mut h_s);
            pack_oo(f_po, (n, o), c0..c0 + wc, &mut h_f);
            pack_oo(g_po, (n, o), c0..c0 + wc, &mut h_g);
            let gpu = held.gpu(GPU0);
            side.fork_from(gpu.stream())?;
            let up = side.stream();
            let ups = up
                .upload(&mut part_mut(&mut self.u, 0, wc * vo), h_u)?
                .join(up.upload(&mut part_mut(oo_sc, 0, wc * o2), h_s)?)?
                .join(up.upload(&mut part_mut(oo_fc, 0, wc * o2), h_f)?)?
                .join(up.upload(&mut part_mut(oo_gc, 0, wc * o2), h_g)?)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            gpu.dgmm(LEFT, oo_i, wci, &*oo_sc, oo_i, &e, &mut *oo_t, oo_i)?;
            gpu.geam(
                OP_N,
                OP_N,
                oo_i,
                wci,
                1.0,
                &*oo_gc,
                oo_i,
                1.0,
                &*oo_t,
                oo_i,
                &mut *oo_wc,
                oo_i,
            )?;
            let (((h_u, h_s), h_f), h_g) = turn_read!(ups)?;
            self.stage_mo = Some(h_g);
            let (mut h_b, mut h_sa) = (h_u, h_s);
            for rows in batches(n_atom, self.atoms) {
                let (a0, wa) = (3 * rows.start, 3 * rows.len());
                let wai = wa as i32;
                h_b[..wa * vo].copy_from_slice(&stationary[a0 * vo..(a0 + wa) * vo]);
                pack_oo(s_po, (n, o), a0..a0 + wa, &mut h_sa);
                let gpu = held.gpu(GPU0);
                side.fork_from(gpu.stream())?;
                let up = side.stream();
                let ups = up
                    .upload(&mut part_mut(&mut self.b, 0, wa * vo), h_b)?
                    .join(up.upload(&mut part_mut(oo_sa, 0, wa * o2), h_sa)?)?;
                side.record_join()?;
                side.join_into(gpu.stream())?;
                let at = a0 + x * c0;
                let block = (wc - 1) * x + wa;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    vo_i,
                    1.0,
                    &self.b,
                    vo_i,
                    &self.u,
                    vo_i,
                    0.0,
                    &mut part_mut(p_acc, at, block),
                    xi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    oo_i,
                    1.0,
                    &*oo_sa,
                    oo_i,
                    &*oo_fc,
                    oo_i,
                    1.0,
                    &mut part_mut(p_acc, at, block),
                    xi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    oo_i,
                    1.0,
                    &*oo_sa,
                    oo_i,
                    &*oo_wc,
                    oo_i,
                    0.0,
                    &mut part_mut(q_acc, at, block),
                    xi,
                )?;
                (h_b, h_sa) = turn_read!(ups)?;
            }
            self.stage = [Some(h_b), Some(h_sa), Some(h_f)];
        }
        // H_resp = R + Rᵀ, R = −2 P + Q: exactly symmetric.
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N,
            OP_N,
            xi,
            xi,
            -2.0,
            &*p_acc,
            xi,
            1.0,
            &*q_acc,
            xi,
            &mut *r_acc,
            xi,
        )?;
        gpu.geam(
            OP_N,
            OP_T,
            xi,
            xi,
            1.0,
            &*r_acc,
            xi,
            1.0,
            &*r_acc,
            xi,
            &mut *p_acc,
            xi,
        )?;
        let h = self.h_products.take().expect("staged");
        let h = turn_read!(gpu.stream().download(h, &*p_acc)?)?;
        response.copy_from_slice(&h[..x * x]);
        Ok(())
    }
}

/// The occupied blocks of coordinates `range` of `stack` (each `n_ao ×
/// n_occ`, its first `n_occ` rows the block), packed `n_occ × n_occ` side
/// by side into the head of `into`.
fn pack_oo(stack: &[f64], (n, o): (usize, usize), range: Range<usize>, into: &mut [f64]) {
    for (c, x) in range.enumerate() {
        for j in 0..o {
            let from = x * n * o + n * j;
            into[c * o * o + o * j..c * o * o + o * j + o].copy_from_slice(&stack[from..from + o]);
        }
    }
}
