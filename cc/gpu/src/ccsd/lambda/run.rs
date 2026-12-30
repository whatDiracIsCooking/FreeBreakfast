//! Runs one GPU's share of the Λ phase (`docs/ccsd_gradient.md`, "Λ").
//!
//! [`LambdaPhase::run_share`] over the body the Hessian's first-order Λ
//! shares: the adjoints, whole, then each task's rows of the residual.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, Part, PartMut, Ring, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, permute};

use super::{Along, LambdaPhase, Operands, Partners, Share, Span};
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
        reason = "its callers are outside this file group"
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
        let share = Share {
            k: share.0,
            n_gpus: share.1,
            gpu,
            ring,
        };
        let operands = Operands {
            t2: part(amplitudes.0, 0, amplitudes.0.len()),
            u: part(amplitudes.1, 0, amplitudes.1.len()),
            l1: part(lambda.0, 0, lambda.0.len()),
            l2: part(lambda.1, 0, lambda.1.len()),
            g: part(integrals.0, 0, integrals.0.len()),
            oo: part(integrals.1, 0, integrals.1.len()),
            ov: part(integrals.2, 0, integrals.2.len()),
            vo: part(integrals.3, 0, integrals.3.len()),
            f_ov: part(fock.0, 0, fock.0.len()),
            fp_oo: part(fock.1, 0, fock.1.len()),
            fp_vv: part(fock.2, 0, fock.2.len()),
            vv,
        };
        self.run(&share, staging, &operands, Along::Rows, scratch, out)
    }

    /// [`run_share`](LambdaPhase::run_share)'s body, and along
    /// [`Along::Integrals`] or [`Along::Amplitudes`] its tangent.
    ///
    /// Along [`Along::Integrals`] it is the tangent in its integrals: then
    /// `operands`' `(ia|jb)` and Fock blocks are their first-order
    /// partners, every term linear in one integral reads them in its
    /// place, and each term bilinear in two blocks (`V̄`, `Z̄`, `(ki|ac)~`,
    /// `(ai|kc)~`, `(ki|lj)~` and ū's two in `B_ov`) is the sum of the two
    /// with one block first order, the partners' beside the zeroth-order
    /// one. Along [`Along::Amplitudes`] its tangent in t2: `operands`'
    /// amplitudes are `t2ˣ` and `uˣ`, its last two Fock blocks
    /// `F′ˣ_oo = Φˣ_oo` and `F′ˣ_vv = −Φˣ_vv`, every term holding no t2
    /// is off and no slab is read, the rows being affine in t2. Along
    /// [`Along::Rows`] every sum is the residual's, in its order.
    pub(crate) fn run<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: &Share<'_>,
        staging: H,
        operands: &Operands<'_>,
        along: Along<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        let partners = match along {
            Along::Integrals(p) => Some(p),
            Along::Rows | Along::Amplitudes => None,
        };
        let mine: Vec<_> = (self.tasks())
            .filter(|&(p, _)| p % share.n_gpus == share.k)
            .map(|(_, block)| block)
            .collect();
        if mine.is_empty() {
            return Ok(staging);
        }
        // A bilinear term's first factor: its partner for the tangent,
        // the block itself otherwise.
        let (oo1, ov1, vo1) = match partners {
            Some(p) => (p.oo_x, p.ov_x, p.vo_x),
            None => (operands.oo, operands.ov, operands.vo),
        };
        let t = Terms {
            gpu: share.gpu,
            ring: share.ring,
            operands,
            partners,
            fixed: !matches!(along, Along::Amplitudes),
            oo1,
            ov1,
            vo1,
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
        let (fv, mut rest) = split_at_mut(scratch, l_fv);
        let (fo, mut rest) = split_at_mut(&mut rest, l_fo);
        let (xb, mut rest) = split_at_mut(&mut rest, l_xb);
        let (yb, mut rest) = split_at_mut(&mut rest, l_yb);
        let (wb, mut rest) = split_at_mut(&mut rest, l_wb);
        let (zb, mut rest) = split_at_mut(&mut rest, l_zb);
        let (vb, mut rest) = split_at_mut(&mut rest, l_vb);
        let (wk, mut rest) = split_at_mut(&mut rest, l_w);
        let (x, mut rest) = split_at_mut(&mut rest, l_x);
        let (y, mut rest) = split_at_mut(&mut rest, l_y);
        let (ub, mut rest) = split_at_mut(&mut rest, l_u);
        let (vv_d, mut rest) = split_at_mut(&mut rest, l_vv);
        let (zbx, mut rest) = split_at_mut(&mut rest, l_zbx);
        let (vbx, mut rest) = split_at_mut(&mut rest, l_vbx);
        let (vvx_d, cs) = split_at_mut(&mut rest, l_vvx);
        let (s, _) = split_at_mut(out, self.amplitudes());
        let mut w = Scratch {
            fv,
            fo,
            xb,
            yb,
            wb,
            zb,
            vb,
            wk,
            x,
            y,
            ub,
            vv_d,
            zbx,
            vbx,
            vvx_d,
            cs,
            s,
        };
        let mut staging = self.adjoints(&t, &mut w, Ring::Home(staging))?;
        for block_k in mine {
            staging = self.kiac(&t, block_k, &mut w, staging)?;
            self.task(&t, block_k, &mut w)?;
        }
        staging.home()
    }

    /// Rows `block_a` of `B̃_vv`, and for the tangent of `B̃ˣ_vv`, up into
    /// the scratch's heads through the staging, as
    /// [`run_share`](LambdaPhase::run_share) states its ring.
    fn rows_up<'s, H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        t: &Terms<'s>,
        block_a: Span,
        w: &mut Scratch<'_>,
        staging: Ring<'s, H>,
    ) -> Result<Ring<'s, H>> {
        let run = self.n_vir * self.n_aux;
        let (a0, na) = (block_a.first, block_a.count);
        let mut staging = staging;
        for (slab, dst) in std::iter::once((t.operands.vv, &mut w.vv_d))
            .chain(t.partners.map(|p| (p.vv_x, &mut w.vvx_d)))
        {
            let dst = &mut part_mut(dst, 0, run * na);
            let src = &slab[run * a0..][..run * na];
            staging = Ring::upload(t.gpu.stream(), t.ring, staging.fill(src)?, dst, true)?;
        }
        Ok(staging)
    }

    /// The adjoints `F̄_vv`, `F̄_oo`, `X̄`, `Ȳ`, `W̄`, `V̄` and `Z̄`, whole,
    /// once a share, and for the tangent `V̄ˣ` and `Z̄ˣ`.
    fn adjoints<'s, H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        t: &Terms<'s>,
        w: &mut Scratch<'_>,
        staging: Ring<'s, H>,
    ) -> Result<Ring<'s, H>> {
        let (v, nv) = (self.n_vir, self.vir_width);
        let Operands {
            t2, u, l1, l2, oo, ..
        } = t.operands;
        let mut staging = staging;
        let every = Span {
            first: 0,
            count: nv,
        };
        let [fb_vv, fb_oo, xb1, xb2, ybs, wbs, vbs, _] = self.setup_specs(every);
        t.on(2.0, &fb_vv, Pair::of(l2, t2), 0.0, &mut w.fv, &mut w.cs)?;
        t.on(-2.0, &fb_oo, Pair::of(l2, t2), 0.0, &mut w.fo, &mut w.cs)?;
        t.on(-1.0, &xb1, Pair::of(l2, t2), 0.0, &mut w.xb, &mut w.cs)?;
        t.on(-2.0, &xb2, Pair::of(l2, t2), 1.0, &mut w.xb, &mut w.cs)?;
        t.on(1.0, &ybs, Pair::of(l2, u), 0.0, &mut w.yb, &mut w.cs)?;
        t.on(1.0, &wbs, Pair::of(l2, t2), 0.0, &mut w.wb, &mut w.cs)?;
        if t.fixed {
            t.on(1.0, &vbs, Pair::of(oo, l1), 0.0, &mut w.vb, &mut w.cs)?;
        }
        if t.partners.is_some() {
            let first = Pair::of(&t.oo1, l1);
            t.on(1.0, &vbs, first, 0.0, &mut w.vbx, &mut w.cs)?;
        }
        if t.fixed && self.resident() {
            let whole = Span { first: 0, count: v };
            staging = self.rows_up(t, whole, w, staging)?;
        }
        for a0 in (0..v).step_by(nv).filter(|_| t.fixed) {
            let block_a = Span {
                first: a0,
                count: nv.min(v - a0),
            };
            if !self.resident() {
                staging = self.rows_up(t, block_a, w, staging)?;
            }
            let zbs = &self.setup_specs(block_a)[7];
            let beta = if a0 == 0 { 0.0 } else { 1.0 };
            t.on(1.0, zbs, Pair::of(l1, &w.vv_d), beta, &mut w.zb, &mut w.cs)?;
            if t.partners.is_some() {
                let first = Pair::of(l1, &w.vvx_d);
                t.on(1.0, zbs, first, beta, &mut w.zbx, &mut w.cs)?;
            }
        }
        Ok(staging)
    }

    /// X's `(ki|ac)~` by virtual block, for k in `block_k`.
    fn kiac<'s, H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        t: &Terms<'s>,
        block_k: Span,
        w: &mut Scratch<'_>,
        staging: Ring<'s, H>,
    ) -> Result<Ring<'s, H>> {
        let (v, nv) = (self.n_vir, self.vir_width);
        let mut staging = staging;
        for a0 in (0..v).step_by(nv).filter(|_| t.fixed) {
            let block_a = Span {
                first: a0,
                count: nv.min(v - a0),
            };
            if !self.resident() {
                staging = self.rows_up(t, block_a, w, staging)?;
            }
            let kiac = &self.task_specs(block_k, block_a)[0];
            let first = Pair::of(&t.oo1, &w.vv_d);
            t.on(1.0, kiac, first, 0.0, &mut w.x, &mut w.cs)?;
            if t.partners.is_some() {
                let second = Pair::of(&t.operands.oo, &w.vvx_d);
                t.on(1.0, kiac, second, 1.0, &mut w.x, &mut w.cs)?;
            }
        }
        Ok(staging)
    }

    /// The task over `block_k` past its `(ki|ac)~`: its intermediates,
    /// then its rows of `Ŝ^Λ`.
    fn task(&self, t: &Terms<'_>, block_k: Span, w: &mut Scratch<'_>) -> Status {
        let every = Span {
            first: 0,
            count: self.vir_width,
        };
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
        ] = self.task_specs(block_k, every);
        let nk = block_k.count;
        self.xyw(t, nk, [&x2, &y1, &y2, &y3, &w1, &w2], w)?;
        self.half_t_bar(t, [&tw, &twb, &tx1, &tx2, &txb, &tfv, &tfo], w)?;
        // Rows K of an amplitude-shaped tensor, Ŝ^Λ's and (ia|jb)'s.
        let rows = &tw.3;
        let specs = [&uz, &uv, &uf, &uy, &uyb1, &uyb2, &ufv, &ufo];
        self.u_bar(t, nk, rows, specs, w)
    }

    /// `Y = 2 (ai|kc)~ − (ki|ac)~ + ½ Σ_ld u_il^ad L_ldkc`,
    /// `X = (ki|ac)~ − ½ Σ_ld t_li^ad (kd|lc)` and `W`, for the task's
    /// `nk` orbitals k, from the `(ki|ac)~` in `w.x`.
    fn xyw(&self, t: &Terms<'_>, nk: usize, specs: [&Spec; 6], w: &mut Scratch<'_>) -> Status {
        let [x2, y1, y2, y3, w1, w2] = specs;
        let gpu = t.gpu;
        let Operands {
            t2,
            u,
            g,
            oo,
            ov,
            vo,
            ..
        } = t.operands;
        let xy = Block::whole(&[nk, self.n_act, self.n_vir, self.n_vir]);
        // Along t2 each of X, Y and W starts at its first term in t2.
        let on_fixed = if t.fixed { 1.0 } else { 0.0 };
        if t.fixed {
            permute(gpu, -1.0, (&w.x, &xy), 0.0, (&mut w.y, &xy))?;
        }
        t.on(-0.5, x2, Pair::of(t2, g), on_fixed, &mut w.x, &mut w.cs)?;
        if t.fixed {
            t.on(2.0, y1, Pair::of(&t.vo1, ov), 1.0, &mut w.y, &mut w.cs)?;
        }
        if let Some(p) = &t.partners {
            t.on(2.0, y1, Pair::of(vo, &p.ov_x), 1.0, &mut w.y, &mut w.cs)?;
        }
        t.on(1.0, y2, Pair::of(u, g), on_fixed, &mut w.y, &mut w.cs)?;
        t.on(-0.5, y3, Pair::of(u, g), 1.0, &mut w.y, &mut w.cs)?;
        if t.fixed {
            t.on(1.0, w1, Pair::of(&t.oo1, oo), 0.0, &mut w.wk, &mut w.cs)?;
        }
        if let Some(p) = &t.partners {
            t.on(1.0, w1, Pair::of(oo, &p.oo_x), 1.0, &mut w.wk, &mut w.cs)?;
        }
        t.on(1.0, w2, Pair::of(g, t2), on_fixed, &mut w.wk, &mut w.cs)
    }

    /// ½ t̄ into `Ŝ^Λ`'s rows K.
    fn half_t_bar(&self, t: &Terms<'_>, specs: [&Spec; 7], w: &mut Scratch<'_>) -> Status {
        let [tw, twb, tx1, tx2, txb, tfv, tfo] = specs;
        let Operands {
            l2,
            g,
            fp_oo,
            fp_vv,
            ..
        } = t.operands;
        t.on(0.5, tw, Pair::of(&w.wk, l2), 0.0, &mut w.s, &mut w.cs)?;
        t.on(0.5, twb, Pair::of(&w.wb, g), 1.0, &mut w.s, &mut w.cs)?;
        t.on(-0.5, tx1, Pair::of(&w.x, l2), 1.0, &mut w.s, &mut w.cs)?;
        t.on(-1.0, tx2, Pair::of(&w.x, l2), 1.0, &mut w.s, &mut w.cs)?;
        t.on(-0.25, txb, Pair::of(&w.xb, g), 1.0, &mut w.s, &mut w.cs)?;
        t.on(1.0, tfv, Pair::of(l2, fp_vv), 1.0, &mut w.s, &mut w.cs)?;
        t.on(-1.0, tfo, Pair::of(l2, fp_oo), 1.0, &mut w.s, &mut w.cs)
    }

    /// ū's rows K over the task's `nk` orbitals, then
    /// `Ŝ^Λ += ū − ½ ūᵀ` into `rows`; `(ia|jb)`, E's term, off in the
    /// homogeneous phase.
    fn u_bar(
        &self,
        t: &Terms<'_>,
        nk: usize,
        rows: &Block,
        specs: [&Spec; 8],
        w: &mut Scratch<'_>,
    ) -> Status {
        let [uz, uv, uf, uy, uyb1, uyb2, ufv, ufo] = specs;
        let gpu = t.gpu;
        let Operands {
            l1,
            l2,
            g,
            ov,
            f_ov,
            ..
        } = t.operands;
        let xy = Block::whole(&[nk, self.n_act, self.n_vir, self.n_vir]);
        let on_fixed = if t.fixed { 1.0 } else { 0.0 };
        if t.fixed {
            let energy = if self.homogeneous { 0.0 } else { 1.0 };
            permute(gpu, energy, (g, rows), 0.0, (&mut w.ub, &xy))?;
            t.on(1.0, uz, Pair::of(&t.ov1, &w.zb), 1.0, &mut w.ub, &mut w.cs)?;
            if t.partners.is_some() {
                t.on(1.0, uz, Pair::of(ov, &w.zbx), 1.0, &mut w.ub, &mut w.cs)?;
            }
            match &t.partners {
                Some(p) => {
                    t.on(-1.0, uv, Pair::of(&w.vbx, ov), 1.0, &mut w.ub, &mut w.cs)?;
                    let second = Pair::of(&w.vb, &p.ov_x);
                    t.on(-1.0, uv, second, 1.0, &mut w.ub, &mut w.cs)?;
                }
                None => t.on(-1.0, uv, Pair::of(&w.vb, ov), 1.0, &mut w.ub, &mut w.cs)?,
            }
            t.on(1.0, uf, Pair::of(l1, f_ov), 1.0, &mut w.ub, &mut w.cs)?;
        }
        t.on(1.0, uy, Pair::of(&w.y, l2), on_fixed, &mut w.ub, &mut w.cs)?;
        t.on(1.0, uyb1, Pair::of(&w.yb, g), 1.0, &mut w.ub, &mut w.cs)?;
        t.on(-0.5, uyb2, Pair::of(&w.yb, g), 1.0, &mut w.ub, &mut w.cs)?;
        t.on(-1.0, ufv, Pair::of(&w.fv, g), 1.0, &mut w.ub, &mut w.cs)?;
        t.on(1.0, ufo, Pair::of(&w.fo, g), 1.0, &mut w.ub, &mut w.cs)?;
        permute(gpu, 1.0, (&w.ub, &xy), 1.0, (&mut w.s, rows))?;
        permute(
            gpu,
            -0.5,
            (&w.ub, &xy.permuted(&[0, 1, 3, 2])),
            1.0,
            (&mut w.s, rows),
        )
    }
}

/// What every term of a share reads.
struct Terms<'a> {
    /// The GPU the share is enqueued on.
    gpu: &'a GpuResources,
    /// The stream the staging's copies run on.
    ring: &'a ForkStream,
    /// The phase's operands.
    operands: &'a Operands<'a>,
    /// The integrals' first-order partners, for their tangent.
    partners: Option<Partners<'a>>,
    /// Whether the terms holding no t2 are on: off along t2.
    fixed: bool,
    /// A bilinear term's first `B̃_oo`: its partner for the tangent.
    oo1: Part<'a, f64>,
    /// A bilinear term's first `B_ov`, as `oo1`.
    ov1: Part<'a, f64>,
    /// A bilinear term's first `B̃_vo`, as `oo1`.
    vo1: Part<'a, f64>,
}

/// The device scratch of a share, cut in the order
/// [`LambdaPhase::parts`] counts it, and the rows it writes.
struct Scratch<'a> {
    /// `F̄_vv`.
    fv: PartMut<'a, f64>,
    /// `F̄_oo`.
    fo: PartMut<'a, f64>,
    /// `X̄`.
    xb: PartMut<'a, f64>,
    /// `Ȳ`.
    yb: PartMut<'a, f64>,
    /// `W̄`.
    wb: PartMut<'a, f64>,
    /// `Z̄`.
    zb: PartMut<'a, f64>,
    /// `V̄`.
    vb: PartMut<'a, f64>,
    /// A task's `W`.
    wk: PartMut<'a, f64>,
    /// A task's `X`.
    x: PartMut<'a, f64>,
    /// A task's `Y`.
    y: PartMut<'a, f64>,
    /// A task's `ū`.
    ub: PartMut<'a, f64>,
    /// The rows of `B̃_vv`.
    vv_d: PartMut<'a, f64>,
    /// `Z̄ˣ`, for the tangent.
    zbx: PartMut<'a, f64>,
    /// `V̄ˣ`, for the tangent.
    vbx: PartMut<'a, f64>,
    /// The rows of `B̃ˣ_vv`, for the tangent.
    vvx_d: PartMut<'a, f64>,
    /// The contractions' scratch.
    cs: PartMut<'a, f64>,
    /// `Ŝ^Λ`, in the caller's result.
    s: PartMut<'a, f64>,
}

/// The two operands of a contraction.
struct Pair<'a, A, B> {
    /// The first.
    a: &'a A,
    /// The second.
    b: &'a B,
}

impl<'a, A, B> Pair<'a, A, B> {
    /// The pair of `a` and `b`, in the order the contraction's spec names
    /// them.
    fn of(a: &'a A, b: &'a B) -> Self {
        Self { a, b }
    }
}

impl Terms<'_> {
    /// `out = alpha · Σ a·b + beta · out` by the contraction `spec` over
    /// the operand slices `operands.a` and `operands.b`, into `out`, with
    /// the contractions' scratch.
    fn on(
        &self,
        alpha: f64,
        spec: &Spec,
        operands: Pair<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
        beta: f64,
        out: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (spec, block_a, block_b, block_out) = spec;
        contract(
            self.gpu,
            alpha,
            spec,
            (operands.a, block_a),
            (operands.b, block_b),
            beta,
            (out, block_out),
            scratch,
        )
    }
}
