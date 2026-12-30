//! Runs one GPU's share of the Λ phase (`docs/ccsd_gradient.md`, "Λ").
//!
//! [`LambdaPhase::run_share`] over the body the Hessian's first-order Λ
//! shares: the adjoints, whole, then each task's rows of the residual.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, Ring, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, contract, permute};

use super::{Along, LambdaPhase};
use crate::ccsd::residual::Spec;

impl LambdaPhase {
    /// Enqueue one GPU's share of the phase on `gpu`'s stream: `share` is
    /// `(k, n)`, GPU `k` of the `n` the phase is dealt over, and its tasks
    /// are those whose index, K ascending, is `k mod n`. A share with a
    /// task first forms the adjoints, whole; each task then writes its rows
    /// K of `out`'s `Ŝ^Λ`, `out[(k, j, a, b)]` at `b + v (a + v (j + o k))`.
    /// Nothing else of `out` is written, and nothing comes down: the caller
    /// downloads each GPU's `out` and [`gather`](LambdaPhase::gather)s them.
    ///
    /// The operands, each on this GPU, in the layouts of
    /// [`ResidualPhase::run_share`]:
    ///
    /// - `amplitudes`: `t2` and `u = 2 t2 − t2ᵀ`, `o × o × v × v`.
    /// - `lambda`: `λ1`, `o × v`, and `λ2`, `o × o × v × v` with
    ///   `λ_ij^ab = λ_ji^ba`, which is not checked.
    /// - `integrals`: the undressed `(ia|jb)` at `[i, j, a, b]`; the slabs
    ///   `B̃_oo`, `B̃_Q,ki` at `Q + n_aux (k + o i)`; `B_ov`, `B_Q,ia` at
    ///   `Q + n_aux (a + v i)`; and `B̃_vo`, `B̃_Q,ai` at `Q + n_aux (a + v i)`.
    /// - `fock`: `F̃_ov` (`o × v`), `F′_oo = F̃_oo + Φ_oo` (`[k, j]`) and
    ///   `F′_vv = F̃_vv − Φ_vv` (`[b, c]`), row-major.
    ///
    /// `vv` is the host slab of `B̃_vv`, `B̃_Q,ac` at `Q + n_aux (c + v a)`,
    /// uploaded into `scratch` through `staging` on `ring` as
    /// [`ResidualPhase::run_share`] uploads it. `scratch` is
    /// [`device_len`](LambdaPhase::device_len) doubles and `staging`
    /// [`staging_len`](LambdaPhase::staging_len); neither's contents on
    /// entry are read.
    ///
    /// [`ResidualPhase::run_share`]: crate::ccsd::residual::ResidualPhase::run_share
    ///
    /// # Errors
    /// A contraction's, a permute's or an upload's failure, or a fault a
    /// wait on the staging's copy surfaces; the staging is then leaked,
    /// since a copy of it may still run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(vv.len(), self.n_vir * self.n_vir * self.n_aux),
        "B̃_vv is n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.out_len(), out.len()),
        "the scratch, the staging and the result hold what the phase declared"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the phase's operands and buffers"
    )]
    pub fn run_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        vv: &[f64],
        amplitudes: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        lambda: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        integrals: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        fock: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        self.run(
            (share, gpu, ring),
            staging,
            vv,
            amplitudes,
            lambda,
            integrals,
            fock,
            Along::Rows,
            scratch,
            out,
        )
    }

    /// [`run_share`](LambdaPhase::run_share)'s body, and along
    /// [`Along::Integrals`] its tangent in its integrals: then
    /// `integrals`' `(ia|jb)` and `fock` are their first-order partners,
    /// every term linear in one integral reads them in its place, and each
    /// term bilinear in two blocks (`V̄`, `Z̄`, `(ki|ac)~`, `(ai|kc)~`,
    /// `(ki|lj)~` and ū's two in `B_ov`) is the sum of the two with one
    /// block first order, the partners' beside the zeroth-order one. Along
    /// [`Along::Amplitudes`] its tangent in t2: `amplitudes` are `t2ˣ` and
    /// `uˣ`, `fock`'s last two `F′ˣ_oo = Φˣ_oo` and `F′ˣ_vv = −Φˣ_vv`, every
    /// term holding no t2 is off and no slab is read, the rows being affine
    /// in t2. Along [`Along::Rows`] every sum is the residual's, in its
    /// order.
    #[expect(
        clippy::too_many_arguments,
        reason = "the phase's operands and buffers"
    )]
    #[expect(clippy::too_many_lines, reason = "every term of the page, in order")]
    pub(crate) fn run<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        (share, gpu, ring): ((usize, usize), &GpuResources, &ForkStream),
        staging: H,
        vv: &[f64],
        amplitudes: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        lambda: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        integrals: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        fock: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        along: Along<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        let (q, v) = (self.n_aux, self.n_vir);
        let partners = match along {
            Along::Integrals(p) => Some(p),
            Along::Rows | Along::Amplitudes => None,
        };
        // The terms holding no t2, off along t2.
        let fixed = !matches!(along, Along::Amplitudes);
        let (k, n_gpus) = share;
        let (t2, u) = amplitudes;
        let (l1, l2) = lambda;
        let (g, oo, ov, vo) = integrals;
        let (f_ov, fp_oo, fp_vv) = fock;
        let mine: Vec<_> = (self.tasks())
            .filter(|&(p, _)| p % n_gpus == k)
            .map(|(_, block)| block)
            .collect();
        if mine.is_empty() {
            return Ok(staging);
        }
        // A bilinear term's first factor: its partner for the tangent,
        // the block itself otherwise.
        let (oo1, ov1, vo1) = match partners {
            Some(p) => (p.oo_x, p.ov_x, p.vo_x),
            None => (
                part(oo, 0, oo.len()),
                part(ov, 0, ov.len()),
                part(vo, 0, vo.len()),
            ),
        };
        let [
            l_fv,
            l_fo,
            l_xb,
            l_yb,
            l_wb,
            l_zb,
            l_vb,
            l_w,
            l_x,
            l_y,
            l_u,
            l_vv,
            l_zbx,
            l_vbx,
            l_vvx,
            _,
        ] = self.parts();
        let (mut fv, mut rest) = split_at_mut(scratch, l_fv);
        let (mut fo, mut rest) = split_at_mut(&mut rest, l_fo);
        let (mut xb, mut rest) = split_at_mut(&mut rest, l_xb);
        let (mut yb, mut rest) = split_at_mut(&mut rest, l_yb);
        let (mut wb, mut rest) = split_at_mut(&mut rest, l_wb);
        let (mut zb, mut rest) = split_at_mut(&mut rest, l_zb);
        let (mut vb, mut rest) = split_at_mut(&mut rest, l_vb);
        let (mut wk, mut rest) = split_at_mut(&mut rest, l_w);
        let (mut x, mut rest) = split_at_mut(&mut rest, l_x);
        let (mut y, mut rest) = split_at_mut(&mut rest, l_y);
        let (mut ub, mut rest) = split_at_mut(&mut rest, l_u);
        let (mut vv_d, mut rest) = split_at_mut(&mut rest, l_vv);
        let (mut zbx, mut rest) = split_at_mut(&mut rest, l_zbx);
        let (mut vbx, mut rest) = split_at_mut(&mut rest, l_vbx);
        let (mut vvx_d, mut cs) = split_at_mut(&mut rest, l_vvx);
        let (mut s, _) = split_at_mut(out, self.amplitudes());
        let run = v * q;
        let nv = self.vir_width;
        let mut staging = Ring::Home(staging);
        // Rows A `(a0, na)` of `B̃_vv`, and for the tangent of `B̃ˣ_vv`, up
        // into the scratch's heads.
        macro_rules! rows {
            ($a0:expr, $na:expr) => {
                for (slab, dst) in
                    std::iter::once((vv, &mut vv_d)).chain(partners.map(|p| (p.vv_x, &mut vvx_d)))
                {
                    let dst = &mut part_mut(dst, 0, run * $na);
                    let src = &slab[run * $a0..][..run * $na];
                    staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
                }
            };
        }

        // The adjoints, whole, once a share.
        let [fb_vv, fb_oo, xb1, xb2, ybs, wbs, vbs, _] = self.setup_specs((0, nv));
        on(gpu, 2.0, &fb_vv, (l2, t2), 0.0, &mut fv, &mut cs)?;
        on(gpu, -2.0, &fb_oo, (l2, t2), 0.0, &mut fo, &mut cs)?;
        on(gpu, -1.0, &xb1, (l2, t2), 0.0, &mut xb, &mut cs)?;
        on(gpu, -2.0, &xb2, (l2, t2), 1.0, &mut xb, &mut cs)?;
        on(gpu, 1.0, &ybs, (l2, u), 0.0, &mut yb, &mut cs)?;
        on(gpu, 1.0, &wbs, (l2, t2), 0.0, &mut wb, &mut cs)?;
        if fixed {
            on(gpu, 1.0, &vbs, (oo, l1), 0.0, &mut vb, &mut cs)?;
        }
        if partners.is_some() {
            on(gpu, 1.0, &vbs, (&oo1, l1), 0.0, &mut vbx, &mut cs)?;
        }
        if fixed && self.resident() {
            rows!(0, v);
        }
        for a0 in (0..v).step_by(nv).filter(|_| fixed) {
            let na = nv.min(v - a0);
            if !self.resident() {
                rows!(a0, na);
            }
            let zbs = &self.setup_specs((a0, na))[7];
            let beta = if a0 == 0 { 0.0 } else { 1.0 };
            on(gpu, 1.0, zbs, (l1, &vv_d), beta, &mut zb, &mut cs)?;
            if partners.is_some() {
                on(gpu, 1.0, zbs, (l1, &vvx_d), beta, &mut zbx, &mut cs)?;
            }
        }

        for (k0, nk) in mine {
            // X's (ki|ac)~ by virtual block, then Y = 2 (ai|kc)~ − (ki|ac)~
            // + ½ Σ_ld u_il^ad L_ldkc and X = (ki|ac)~ − ½ Σ_ld t_li^ad
            // (kd|lc), for k in K.
            for a0 in (0..v).step_by(nv).filter(|_| fixed) {
                let na = nv.min(v - a0);
                if !self.resident() {
                    rows!(a0, na);
                }
                let kiac = &self.task_specs((k0, nk), (a0, na))[0];
                on(gpu, 1.0, kiac, (&oo1, &vv_d), 0.0, &mut x, &mut cs)?;
                if partners.is_some() {
                    on(gpu, 1.0, kiac, (oo, &vvx_d), 1.0, &mut x, &mut cs)?;
                }
            }
            let [
                _,
                x2,
                y1,
                y2,
                y3,
                w1,
                w2,
                tw,
                twb,
                tx1,
                tx2,
                txb,
                tfv,
                tfo,
                uz,
                uv,
                uf,
                uy,
                uyb1,
                uyb2,
                ufv,
                ufo,
            ] = self.task_specs((k0, nk), (0, nv));
            let xy = Block::whole(&[nk, self.n_act, v, v]);
            // Along t2 each of X, Y and W starts at its first term in t2.
            let on_fixed = if fixed { 1.0 } else { 0.0 };
            if fixed {
                permute(gpu, -1.0, (&x, &xy), 0.0, (&mut y, &xy))?;
            }
            on(gpu, -0.5, &x2, (t2, g), on_fixed, &mut x, &mut cs)?;
            if fixed {
                on(gpu, 2.0, &y1, (&vo1, ov), 1.0, &mut y, &mut cs)?;
            }
            if let Some(p) = partners {
                on(gpu, 2.0, &y1, (vo, &p.ov_x), 1.0, &mut y, &mut cs)?;
            }
            on(gpu, 1.0, &y2, (u, g), on_fixed, &mut y, &mut cs)?;
            on(gpu, -0.5, &y3, (u, g), 1.0, &mut y, &mut cs)?;
            if fixed {
                on(gpu, 1.0, &w1, (&oo1, oo), 0.0, &mut wk, &mut cs)?;
            }
            if let Some(p) = partners {
                on(gpu, 1.0, &w1, (oo, &p.oo_x), 1.0, &mut wk, &mut cs)?;
            }
            on(gpu, 1.0, &w2, (g, t2), on_fixed, &mut wk, &mut cs)?;

            // ½ t̄ into Ŝ^Λ's rows K.
            on(gpu, 0.5, &tw, (&wk, l2), 0.0, &mut s, &mut cs)?;
            on(gpu, 0.5, &twb, (&wb, g), 1.0, &mut s, &mut cs)?;
            on(gpu, -0.5, &tx1, (&x, l2), 1.0, &mut s, &mut cs)?;
            on(gpu, -1.0, &tx2, (&x, l2), 1.0, &mut s, &mut cs)?;
            on(gpu, -0.25, &txb, (&xb, g), 1.0, &mut s, &mut cs)?;
            on(gpu, 1.0, &tfv, (l2, fp_vv), 1.0, &mut s, &mut cs)?;
            on(gpu, -1.0, &tfo, (l2, fp_oo), 1.0, &mut s, &mut cs)?;

            // ū's rows K, then Ŝ^Λ += ū − ½ ūᵀ; (ia|jb), E's term, off
            // in the homogeneous phase.
            // Rows K of an amplitude-shaped tensor, Ŝ^Λ's and (ia|jb)'s.
            let rows = tw.3;
            if fixed {
                let energy = if self.homogeneous { 0.0 } else { 1.0 };
                permute(gpu, energy, (g, &rows), 0.0, (&mut ub, &xy))?;
                on(gpu, 1.0, &uz, (&ov1, &zb), 1.0, &mut ub, &mut cs)?;
                if partners.is_some() {
                    on(gpu, 1.0, &uz, (ov, &zbx), 1.0, &mut ub, &mut cs)?;
                }
                match partners {
                    Some(p) => {
                        on(gpu, -1.0, &uv, (&vbx, ov), 1.0, &mut ub, &mut cs)?;
                        on(gpu, -1.0, &uv, (&vb, &p.ov_x), 1.0, &mut ub, &mut cs)?;
                    }
                    None => on(gpu, -1.0, &uv, (&vb, ov), 1.0, &mut ub, &mut cs)?,
                }
                on(gpu, 1.0, &uf, (l1, f_ov), 1.0, &mut ub, &mut cs)?;
            }
            on(gpu, 1.0, &uy, (&y, l2), on_fixed, &mut ub, &mut cs)?;
            on(gpu, 1.0, &uyb1, (&yb, g), 1.0, &mut ub, &mut cs)?;
            on(gpu, -0.5, &uyb2, (&yb, g), 1.0, &mut ub, &mut cs)?;
            on(gpu, -1.0, &ufv, (&fv, g), 1.0, &mut ub, &mut cs)?;
            on(gpu, 1.0, &ufo, (&fo, g), 1.0, &mut ub, &mut cs)?;
            permute(gpu, 1.0, (&ub, &xy), 1.0, (&mut s, &rows))?;
            permute(
                gpu,
                -0.5,
                (&ub, &xy.permuted(&[0, 1, 3, 2])),
                1.0,
                (&mut s, &rows),
            )?;
        }
        staging.home()
    }
}

/// `out = alpha · Σ a·b + beta · out` by the contraction `spec` over the
/// operand slices `a` and `b`, into `out`, with the contractions' scratch.
fn on(
    gpu: &GpuResources,
    alpha: f64,
    (spec, block_a, block_b, block_out): &Spec,
    (a, b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    beta: f64,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    contract(
        gpu,
        alpha,
        spec,
        (a, block_a),
        (b, block_b),
        beta,
        (out, block_out),
        scratch,
    )
}
