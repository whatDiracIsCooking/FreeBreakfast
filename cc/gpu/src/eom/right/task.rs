//! Holds the stages of a right-phase task, in the order
//! [`RightPhase::run`](super::RightPhase) runs them over one block of active
//! occupied orbitals, and the operands and slots they share.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{GpuResources, Part, PartMut};
use fb_recipes::einsum::{Block, contract, permute};

use super::{Along, RightPhase, Spec};
use crate::ccsd::residual::Orbitals;

/// The operands a task reads, each the caller's on this GPU, whole.
pub(super) struct Operands<'a> {
    /// `t2`.
    pub(super) t2: Part<'a, f64>,
    /// `u = 2 t2 − t2ᵀ`.
    pub(super) u: Part<'a, f64>,
    /// The undressed `(ia|jb)`.
    pub(super) g: Part<'a, f64>,
    /// `B̃_oo`.
    pub(super) oo: Part<'a, f64>,
    /// `B_ov`.
    pub(super) ov: Part<'a, f64>,
    /// `B̃_vo`.
    pub(super) vo: Part<'a, f64>,
    /// `B̃ˣ_oo`.
    pub(super) oo_x: Part<'a, f64>,
    /// `B̃ˣ_vo`.
    pub(super) vo_x: Part<'a, f64>,
    /// `F̃ˣ_ov`.
    pub(super) fx_ov: Part<'a, f64>,
    /// `F̃ˣ_vo`.
    pub(super) fx_vo: Part<'a, f64>,
    /// `F′ˣ_oo`.
    pub(super) fpx_oo: Part<'a, f64>,
    /// `F′ˣ_vv`.
    pub(super) fpx_vv: Part<'a, f64>,
    /// The first order beyond the dressed blocks'.
    pub(super) along: Along<'a>,
    /// R2 and its partners at t, the right sigma's.
    pub(super) sigma: Option<(Part<'a, f64>, [Part<'a, f64>; 3])>,
    /// `Bˣ_ov` and `(ia|jb)ˣ`, the amplitudes' tangent's.
    pub(super) tangent: Option<(Part<'a, f64>, Part<'a, f64>)>,
}

/// What a task writes: its intermediates' slots of the scratch, the
/// contractions' own scratch and the result's two parts.
pub(super) struct Slots<'a> {
    /// `Z`.
    pub(super) z: PartMut<'a, f64>,
    /// `Zᴿ`, or `Zˣ`.
    pub(super) zr: PartMut<'a, f64>,
    /// `(ki|lc)`'s.
    pub(super) tk: PartMut<'a, f64>,
    /// `W`.
    pub(super) wk: PartMut<'a, f64>,
    /// `Wˣ`.
    pub(super) wkx: PartMut<'a, f64>,
    /// `X`, `(ki|ac)~` before it.
    pub(super) x: PartMut<'a, f64>,
    /// `Xˣ`.
    pub(super) xx: PartMut<'a, f64>,
    /// `Y`.
    pub(super) y: PartMut<'a, f64>,
    /// `Yˣ`.
    pub(super) yx: PartMut<'a, f64>,
    /// The contractions' scratch.
    pub(super) cs: PartMut<'a, f64>,
    /// Ŝˣ.
    pub(super) s: PartMut<'a, f64>,
    /// σ1.
    pub(super) r1: PartMut<'a, f64>,
}

/// One contraction of the page's on `$gpu` over the slots `$m`: α, its spec,
/// its operands, β, its target.
macro_rules! c {
    ($gpu:expr, $m:ident, $alpha:expr, $spec:expr, $a:expr, $b:expr, $beta:expr, $out:expr) => {
        contract(
            $gpu,
            $alpha,
            $spec.0,
            ($a, &$spec.1),
            ($b, &$spec.2),
            $beta,
            ($out, &$spec.3),
            &mut $m.cs,
        )?
    };
}

impl RightPhase {
    /// σ1's rows of block I before the virtual slabs' terms: D1ˣ, C1ˣ and
    /// B1ˣ, then Z and Zᴿ (or Zˣ).
    pub(super) fn singles(
        &self,
        gpu: &GpuResources,
        block: Orbitals,
        specs: &[Spec; 23],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        let (o, v) = (self.n_act, self.n_vir);
        let (i0, ni) = (block.first, block.count);
        let [c1, c1t, tki, b1, b1t, zi, zit, ..] = specs;
        // The singles: D1ˣ, C1ˣ, B1ˣ, Z and Zᴿ (or Zˣ), then A1ˣ beside
        // (ki|ac)~ and (ki|ac)ˣ by virtual block.
        let d1 = Block::of(&[v, o], &[0, i0], &[v, ni]).permuted(&[1, 0]);
        permute(gpu, 1.0, (&at.fx_vo, &d1), 0.0, (&mut m.r1, &c1.3))?;
        if let Some((r2, [f_ov, ..])) = at.sigma {
            c!(gpu, m, 2.0, c1, &r2, &f_ov, 1.0, &mut m.r1);
            c!(gpu, m, -1.0, c1t, &r2, &f_ov, 1.0, &mut m.r1);
        }
        c!(gpu, m, 1.0, c1, &at.u, &at.fx_ov, 1.0, &mut m.r1);
        if let Some((r2, _)) = at.sigma {
            c!(gpu, m, 1.0, tki, &at.ov, &at.oo, 0.0, &mut m.tk);
            c!(gpu, m, -2.0, b1, &m.tk, &r2, 1.0, &mut m.r1);
            c!(gpu, m, 1.0, b1t, &m.tk, &r2, 1.0, &mut m.r1);
        }
        c!(gpu, m, 1.0, tki, &at.ov, &at.oo_x, 0.0, &mut m.tk);
        if let Some((ov_x, _)) = at.tangent {
            c!(gpu, m, 1.0, tki, &ov_x, &at.oo, 1.0, &mut m.tk);
        }
        c!(gpu, m, -1.0, b1, &m.tk, &at.u, 1.0, &mut m.r1);
        c!(gpu, m, 1.0, zi, &at.u, &at.ov, 0.0, &mut m.z);
        match at.along {
            Along::R2 { r2, .. } => {
                c!(gpu, m, 2.0, zi, &r2, &at.ov, 0.0, &mut m.zr);
                c!(gpu, m, -1.0, zit, &r2, &at.ov, 1.0, &mut m.zr);
            }
            Along::Ov { ov_x, .. } => c!(gpu, m, 1.0, zi, &at.u, &ov_x, 0.0, &mut m.zr),
        }
        Ok(())
    }

    /// A1ˣ into σ1, and `(ki|ac)~` and `(ki|ac)ˣ` into X and Xˣ, over one
    /// virtual block of the two slabs, `rows` and `rows_x`, at the block's
    /// two contractions.
    pub(super) fn virtual_block(
        &self,
        gpu: &GpuResources,
        [rows, rows_x]: [Part<'_, f64>; 2],
        [a1, kiac]: &[Spec; 2],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        c!(gpu, m, 1.0, a1, &rows_x, &m.z, 1.0, &mut m.r1);
        c!(gpu, m, 1.0, a1, &rows, &m.zr, 1.0, &mut m.r1);
        if at.sigma.is_some() {
            c!(gpu, m, 1.0, kiac, &rows, &at.oo, 0.0, &mut m.x);
        }
        c!(gpu, m, 1.0, kiac, &rows_x, &at.oo, 0.0, &mut m.xx);
        c!(gpu, m, 1.0, kiac, &rows, &at.oo_x, 1.0, &mut m.xx);
        Ok(())
    }

    /// X and Y, which only R2's terms read, and their first-order pairs Xˣ
    /// and Yˣ, of a block of `ni` occupied orbitals.
    pub(super) fn x_and_y(
        &self,
        gpu: &GpuResources,
        ni: usize,
        specs: &[Spec; 23],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        let (o, v) = (self.n_act, self.n_vir);
        let [_, _, _, _, _, _, _, xi, yai, y1, y1t, y2, y2t, ..] = specs;
        // Y = 2 (ai|kc)~ − (ki|ac)~ + ½ Σ_ld u_il^ad L_ldkc and
        // X = (ki|ac)~ − ½ Σ_ld t_li^ad (kd|lc), which only R2's terms
        // read, then their first-order pairs, for i in I.
        let whole_xy = Block::whole(&[ni, o, v, v]);
        if at.sigma.is_some() {
            permute(gpu, -1.0, (&m.x, &whole_xy), 0.0, (&mut m.y, &whole_xy))?;
        }
        permute(gpu, -1.0, (&m.xx, &whole_xy), 0.0, (&mut m.yx, &whole_xy))?;
        if let Some((r2, _)) = at.sigma {
            c!(gpu, m, -0.5, xi, &at.t2, &at.g, 1.0, &mut m.x);
            c!(gpu, m, -0.5, xi, &r2, &at.g, 1.0, &mut m.xx);
            c!(gpu, m, 2.0, yai, &at.vo, &at.ov, 1.0, &mut m.y);
        }
        c!(gpu, m, 2.0, yai, &at.vo_x, &at.ov, 1.0, &mut m.yx);
        if let Some((r2, _)) = at.sigma {
            c!(gpu, m, 1.0, y1, &at.u, &at.g, 1.0, &mut m.y);
            c!(gpu, m, -0.5, y2, &at.u, &at.g, 1.0, &mut m.y);
            c!(gpu, m, 2.0, y1, &r2, &at.g, 1.0, &mut m.yx);
            c!(gpu, m, -1.0, y1t, &r2, &at.g, 1.0, &mut m.yx);
            c!(gpu, m, -1.0, y2, &r2, &at.g, 1.0, &mut m.yx);
            c!(gpu, m, 0.5, y2t, &r2, &at.g, 1.0, &mut m.yx);
        }
        if let Some((ov_x, g_x)) = at.tangent {
            c!(gpu, m, -0.5, xi, &at.t2, &g_x, 1.0, &mut m.xx);
            c!(gpu, m, 2.0, yai, &at.vo, &ov_x, 1.0, &mut m.yx);
            c!(gpu, m, 1.0, y1, &at.u, &g_x, 1.0, &mut m.yx);
            c!(gpu, m, -0.5, y2, &at.u, &g_x, 1.0, &mut m.yx);
        }
        Ok(())
    }

    /// W, which only R2's terms read, and Wˣ.
    pub(super) fn w(
        &self,
        gpu: &GpuResources,
        specs: &[Spec; 23],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        let [.., w1, w2, _, _, _, _, _, _, _] = specs;
        // W = (ki|lj)~ + Σ_cd t_ij^cd (kc|ld), which only R2's terms
        // read, and Wˣ.
        if at.sigma.is_some() {
            c!(gpu, m, 1.0, w1, &at.oo, &at.oo, 0.0, &mut m.wk);
            c!(gpu, m, 1.0, w2, &at.g, &at.t2, 1.0, &mut m.wk);
        }
        c!(gpu, m, 1.0, w1, &at.oo_x, &at.oo, 0.0, &mut m.wkx);
        c!(gpu, m, 1.0, w1, &at.oo, &at.oo_x, 1.0, &mut m.wkx);
        match at.along {
            Along::R2 { r2, .. } => c!(gpu, m, 1.0, w2, &at.g, &r2, 1.0, &mut m.wkx),
            Along::Ov { g_x, .. } => c!(gpu, m, 1.0, w2, &g_x, &at.t2, 1.0, &mut m.wkx),
        }
        Ok(())
    }

    /// Ŝˣ's rows of block I from the intermediates: `½ (ai|bj)ˣ`, `½ B2ˣ`,
    /// C2ˣ, D2ˣ and E2ˣ.
    pub(super) fn doubles(
        &self,
        gpu: &GpuResources,
        specs: &[Spec; 23],
        at: &Operands<'_>,
        m: &mut Slots<'_>,
    ) -> Status {
        let [.., sai, _, _, b2, c2a, c2b, d2, d2t, e2a, e2b] = specs;
        // Ŝˣ rows I: ½ (ai|bj)ˣ, ½ B2ˣ, C2ˣ, D2ˣ, E2ˣ, R2's terms beside
        // their partners'.
        c!(gpu, m, 0.5, sai, &at.vo_x, &at.vo, 0.0, &mut m.s);
        c!(gpu, m, 0.5, sai, &at.vo, &at.vo_x, 1.0, &mut m.s);
        if let Some((r2, _)) = at.sigma {
            c!(gpu, m, 0.5, b2, &m.wk, &r2, 1.0, &mut m.s);
        }
        c!(gpu, m, 0.5, b2, &m.wkx, &at.t2, 1.0, &mut m.s);
        if let Some((r2, _)) = at.sigma {
            c!(gpu, m, -0.5, c2a, &m.x, &r2, 1.0, &mut m.s);
        }
        c!(gpu, m, -0.5, c2a, &m.xx, &at.t2, 1.0, &mut m.s);
        if let Some((r2, _)) = at.sigma {
            c!(gpu, m, -1.0, c2b, &m.x, &r2, 1.0, &mut m.s);
        }
        c!(gpu, m, -1.0, c2b, &m.xx, &at.t2, 1.0, &mut m.s);
        if let Some((r2, _)) = at.sigma {
            c!(gpu, m, 1.0, d2, &m.y, &r2, 1.0, &mut m.s);
            c!(gpu, m, -0.5, d2t, &m.y, &r2, 1.0, &mut m.s);
        }
        c!(gpu, m, 0.5, d2, &m.yx, &at.u, 1.0, &mut m.s);
        if let Some((r2, [_, _, fp_vv])) = at.sigma {
            c!(gpu, m, 1.0, e2a, &r2, &fp_vv, 1.0, &mut m.s);
        }
        c!(gpu, m, 1.0, e2a, &at.t2, &at.fpx_vv, 1.0, &mut m.s);
        if let Some((r2, [_, fp_oo, _])) = at.sigma {
            c!(gpu, m, -1.0, e2b, &r2, &fp_oo, 1.0, &mut m.s);
        }
        c!(gpu, m, -1.0, e2b, &at.t2, &at.fpx_oo, 1.0, &mut m.s);
        Ok(())
    }
}
