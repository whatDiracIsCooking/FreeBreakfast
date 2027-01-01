//! Takes the uniform walk's sums after its loop onto the bars: the stacked A, S, B and S₁'s, h̄′'s share through A, and each pair's back onto its bars.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::super::held::{Held, HeldField, Report};
use super::super::matrices::dyall_back;
use super::super::span::{Rotation, span_rotation};
use super::{Sizes, Stack};
use crate::class_solve::adjoint::{MetricBack, metric_back};
use crate::class_solve::{Walk, dispatch, matrices};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::intermediates::make_transition_adjoint;
use crate::nevpt2::pc::make_pair;

/// What the bars after the walk read: the stack's tenants with their
/// sums, U of the kept modes (`dropped` cut), the held set of a fixed
/// walk and every pair's inputs; `bigi` and `di` the BLAS extents of the
/// stack and of a state's block.
pub(super) struct After<'a, B> {
    pub(super) gpu: &'a GpuResources,
    pub(super) sizes: Sizes,
    pub(super) bigi: i32,
    pub(super) di: i32,
    pub(super) dropped: usize,
    pub(super) held: Option<&'a Held<B>>,
    pub(super) pairs: &'a [&'a EnergyInputs<'a>],
    pub(super) st: &'a Stack<'a>,
    pub(super) u: Part<'a, f64>,
}

/// The bars on the stacked A, S, B and S₁, the region's tenants in the
/// carve's order.
pub(super) struct StackBars<'s> {
    pub(super) a_bar: PartMut<'s, f64>,
    pub(super) s_bar: PartMut<'s, f64>,
    pub(super) b_bar: PartMut<'s, f64>,
    pub(super) s1_bar: PartMut<'s, f64>,
}

/// The report's V and σ of the stacked metric, empty where none was cut
/// or no report is on.
pub(super) struct SpanReport<Y> {
    pub(super) v: Y,
    pub(super) sigma: Vec<f64>,
}

/// [`StackBars`] once formed, read only.
pub(super) struct BarViews<'a> {
    a_bar: Part<'a, f64>,
    s_bar: Part<'a, f64>,
    b_bar: Part<'a, f64>,
    s1_bar: Part<'a, f64>,
}

impl<B: HeldField> After<'_, B> {
    /// The stack's block of the states `(x, y)`.
    fn at(&self, x: usize, y: usize) -> Block {
        let Sizes { d, big, .. } = self.sizes;
        Block::of(&[big, big], &[x * d, y * d], &[d, d])
    }

    /// U M Uᵀ, symmetrized, into Ā, and U M_Δ Uᵀ into B̄.
    #[track_caller]
    pub(super) fn m_onto_bars(
        &self,
        bars: &mut StackBars<'_>,
        region: &mut PartMut<'_, f64>,
    ) -> Status {
        let Sizes { big, m, mi, .. } = self.sizes;
        let (gpu, bigi, st, u) = (self.gpu, self.bigi, self.st, self.u);
        // U M Uᵀ, symmetrized, into Ā; U M_Δ Uᵀ and the span's Y into B̄,
        // symmetrized into S̄.
        let (mut z, mut rest) = split_at_mut(region, big * m);
        let mut g = part_mut(&mut rest, 0, big * big);
        let mgg = part(&st.mgg, 0, m * m);
        let mgg_delta = part(&st.mgg_delta, 0, m * m);
        gpu.gemm(
            OP_N, OP_N, bigi, mi, mi, 1.0, &u, bigi, &mgg, mi, 0.0, &mut z, bigi,
        )?;
        gpu.gemm(
            OP_N, OP_T, bigi, bigi, mi, 1.0, &z, bigi, &u, bigi, 0.0, &mut g, bigi,
        )?;
        fb_recipes::symmetrize(
            gpu,
            big,
            (0.5, fb_recipes::Parity::Symmetric),
            &g,
            &mut bars.a_bar,
        )?;
        gpu.gemm(
            OP_N, OP_N, bigi, mi, mi, 1.0, &u, bigi, &mgg_delta, mi, 0.0, &mut z, bigi,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            bigi,
            bigi,
            mi,
            1.0,
            &z,
            bigi,
            &u,
            bigi,
            0.0,
            &mut bars.b_bar,
            bigi,
        )?;
        Ok(())
    }

    /// The kept span's rotation onto B̄ where modes were cut: S = V σ Vᵀ
    /// again, the pencil's metric (the held set's of a fixed walk), and
    /// Ū = Σ_r B_r T̄_r + S₁_r t̄1_r + A U (M + Mᵀ), the last by
    /// `span_rotation`. Returns the report's V and σ.
    #[track_caller]
    pub(super) fn span_bars<R, H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        rep: &R,
        bars: &mut StackBars<'_>,
        region: &mut PartMut<'_, f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<SpanReport<R::Buf>>
    where
        R: Report,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let Sizes {
            class,
            roots,
            d,
            n1,
            big,
            m,
            mi,
            ..
        } = self.sizes;
        let (gpu, bigi, di, st, u, held) =
            (self.gpu, self.bigi, self.di, self.st, self.u, self.held);
        let (on, report) = (gpu.stream(), rep.on());
        let (mut rep_v, mut rep_sigma) = (R::Buf::default(), Vec::new());
        if self.dropped > 0 {
            // S = V σ Vᵀ again, the pencil's metric; Ū = Σ_r B_r T̄_r + S₁_r
            // t̄1_r + A U (M + Mᵀ), the last by `span_rotation`.
            let mgg = part(&st.mgg, 0, m * m);
            let (mut vs, mut rest) = split_at_mut(region, big * big);
            let (mut sigma, mut rest) = split_at_mut(&mut rest, big);
            let (mut x, mut rest) = split_at_mut(&mut rest, big * big);
            let (mut ub, mut rest) = split_at_mut(&mut rest, big * big);
            let (mut ku, mut work) = split_at_mut(&mut rest, big * big);
            let sigma = if let Some(held) = held {
                held.v.onto(gpu, &mut *walk.host, &mut vs)?;
                held.sigma.clone()
            } else {
                fb_recipes::symmetrize(
                    gpu,
                    big,
                    (0.5, fb_recipes::Parity::Symmetric),
                    &st.s_all,
                    &mut vs,
                )?;
                walk.eigensolve(class, big, &mut vs, &mut sigma, &mut work, info)?;
                walk.eigen(class, "stacked metric", &sigma, info)?
            };
            if report {
                rep_v = walk.read(&vs, |x| rep.hold("V", x))??;
                rep_sigma.clone_from(&sigma);
            }
            let mut ub_m = part_mut(&mut ub, 0, big * m);
            on.zero(&mut ub_m)?;
            for r in 0..roots {
                let b = part(&st.b_all, r * d, big * big - r * d);
                let t_bar = part(&st.t_bars, r * d * m, d * m);
                gpu.gemm(
                    OP_T, OP_T, bigi, mi, di, 1.0, &b, bigi, &t_bar, mi, 1.0, &mut ub_m, bigi,
                )?;
                if n1 > 0 {
                    let n1i = dispatch(class, n1)?;
                    let s1 = part(&st.s1_all, r * big * n1, big * n1);
                    let t1_bar = part(&st.t1_bars, r * n1 * m, n1 * m);
                    gpu.gemm(
                        OP_T, OP_T, bigi, mi, n1i, 1.0, &s1, n1i, &t1_bar, mi, 1.0, &mut ub_m, bigi,
                    )?;
                }
            }
            // A U, A symmetrized as the pencil read it.
            gpu.gemm(
                OP_N, OP_N, bigi, mi, bigi, 0.5, &st.a_all, bigi, &u, bigi, 0.0, &mut ku, bigi,
            )?;
            gpu.gemm(
                OP_T, OP_N, bigi, mi, bigi, 0.5, &st.a_all, bigi, &u, bigi, 1.0, &mut ku, bigi,
            )?;
            let rotation = Rotation {
                u,
                mgg,
                v: part(&vs, 0, big * big),
                sigma: &sigma,
            };
            span_rotation(
                walk,
                class,
                rotation,
                &mut x,
                &mut ub,
                &mut ku,
                &mut bars.b_bar,
            )?;
        }
        Ok(SpanReport {
            v: rep_v,
            sigma: rep_sigma,
        })
    }

    /// B̄ symmetrized into S̄, then B̄ = U T̄_rᵀ and S̄₁ = U t̄1_rᵀ, a root
    /// each.
    #[track_caller]
    pub(super) fn t_bars_onto(&self, bars: &mut StackBars<'_>) -> Status {
        let Sizes {
            class,
            roots,
            d,
            n1,
            big,
            m,
            mi,
            ..
        } = self.sizes;
        let (gpu, bigi, di, st, u) = (self.gpu, self.bigi, self.di, self.st, self.u);
        fb_recipes::symmetrize(
            gpu,
            big,
            (0.5, fb_recipes::Parity::Symmetric),
            &bars.b_bar,
            &mut bars.s_bar,
        )?;
        // B̄ = U T̄_rᵀ over B's column block r (row-major B's column-major
        // view, rows r d on, is the block's transpose), and S₁'s slab r's
        // U t̄1_rᵀ.
        for r in 0..roots {
            let t_bar = part(&st.t_bars, r * d * m, d * m);
            let mut to = part_mut(&mut bars.b_bar, r * d, big * big - r * d);
            gpu.gemm(
                OP_T, OP_T, di, bigi, mi, 1.0, &t_bar, mi, &u, bigi, 0.0, &mut to, bigi,
            )?;
            if n1 > 0 {
                let n1i = dispatch(class, n1)?;
                let t1_bar = part(&st.t1_bars, r * n1 * m, n1 * m);
                let mut to = part_mut(&mut bars.s1_bar, r * big * n1, big * n1);
                gpu.gemm(
                    OP_T, OP_T, n1i, bigi, mi, 1.0, &t1_bar, mi, &u, bigi, 0.0, &mut to, n1i,
                )?;
            }
        }
        Ok(())
    }

    /// The formed bars, read only.
    pub(super) fn views<'x>(&self, bars: &'x StackBars<'_>) -> BarViews<'x> {
        let Sizes { roots, n1, big, .. } = self.sizes;
        let (a_bar, s_bar, b_bar, s1_bar) = (
            part(&bars.a_bar, 0, big * big),
            part(&bars.s_bar, 0, big * big),
            part(&bars.b_bar, 0, big * big),
            part(&bars.s1_bar, 0, roots * big * n1),
        );
        BarViews {
            a_bar,
            s_bar,
            b_bar,
            s1_bar,
        }
    }

    /// h̄′ through A = K + S (h′ ⊗ 1): Σ_a ⟨Ā_(a,c), S_(a,b)⟩ onto
    /// `h_dots`' (b, c).
    #[track_caller]
    pub(super) fn h_dots<H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        of: &BarViews<'_>,
        region: &mut PartMut<'_, f64>,
        h_dots: &mut [f64],
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let Sizes {
            class, roots, d, ..
        } = self.sizes;
        let (gpu, st) = (self.gpu, self.st);
        let on = gpu.stream();
        let whole = Block::whole(&[d, d]);
        let d2i = dispatch(class, d * d)?;
        let (mut x, mut rest) = split_at_mut(region, d * d);
        let (mut y, mut rest) = split_at_mut(&mut rest, d * d);
        let mut dots = part_mut(&mut rest, 0, roots * roots);
        on.zero(&mut dots)?;
        for a in 0..roots {
            for c in 0..roots {
                permute(gpu, 1.0, (&of.a_bar, &self.at(a, c)), 0.0, (&mut x, &whole))?;
                for b in 0..roots {
                    permute(gpu, 1.0, (&st.s_all, &self.at(a, b)), 0.0, (&mut y, &whole))?;
                    let mut to = part_mut(&mut dots, b * roots + c, 1);
                    gpu.gemm(
                        OP_T, OP_N, 1, 1, d2i, 1.0, &x, d2i, &y, d2i, 1.0, &mut to, 1,
                    )?;
                }
            }
        }
        walk.read(&dots, |x| h_dots.copy_from_slice(x))?;
        Ok(())
    }

    /// Every pair's bars, [`Self::pair_back`] a pair; `hc` is h′ and `v`
    /// V_MN, column-major.
    #[track_caller]
    pub(super) fn pairs_back(
        &self,
        hc: &[f64],
        v: &[f64],
        of: &BarViews<'_>,
        region: &mut PartMut<'_, f64>,
        bars: &mut [EnergyBars<'_>],
    ) -> Status {
        let roots = self.sizes.roots;
        for a in 0..roots {
            for b in 0..roots {
                self.pair_back(a * roots + b, hc, v, of, region, &mut bars[a * roots + b])?;
            }
        }
        Ok(())
    }

    /// The pair `at`'s K̄ = Ā_(a,b), S̄ = S̄_(a,b) + Σ_c h′_bc Ā_(a,c) + V_bc
    /// B̄_(a,c) and S̄₁ = Σ_c V_bc S̄₁_(c; a), back through its regrouping
    /// and its intermediates onto its bars, `at` the pair `a roots + b`.
    #[track_caller]
    fn pair_back(
        &self,
        at: usize,
        hc: &[f64],
        v: &[f64],
        of: &BarViews<'_>,
        region: &mut PartMut<'_, f64>,
        of_pair: &mut EnergyBars<'_>,
    ) -> Status {
        let Sizes {
            class,
            roots,
            d,
            n,
            n1,
            big,
            ..
        } = self.sizes;
        let gpu = self.gpu;
        let on = gpu.stream();
        let whole = Block::whole(&[d, d]);
        let (a, b) = (at / roots, at % roots);
        let built = matrices(class);
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let made_len: usize = lens.iter().sum();
        let pair = self.pairs[a * roots + b];
        let overlap = if a == b { 1.0 } else { 0.0 };
        let (mut made, mut rest) = split_at_mut(region, made_len);
        let (mut made_bar, mut rest) = split_at_mut(&mut rest, made_len);
        let (mut sb, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut kb, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut s1b, mut rest) = split_at_mut(&mut rest, d * n1);
        let (mut z, mut work) = split_at_mut(&mut rest, d * d);
        make_pair(gpu, n, class, (pair, overlap), &mut made, &mut work)?;
        let made = part(&made, 0, made_len);
        on.zero(&mut made_bar)?;
        permute(
            gpu,
            1.0,
            (&of.a_bar, &self.at(a, b)),
            0.0,
            (&mut kb, &whole),
        )?;
        permute(
            gpu,
            1.0,
            (&of.s_bar, &self.at(a, b)),
            0.0,
            (&mut sb, &whole),
        )?;
        if n1 > 0 {
            on.zero(&mut s1b)?;
        }
        for c in 0..roots {
            let (hbc, vbc) = (hc[b * roots + c], v[c * roots + b]);
            if hbc != 0.0 {
                permute(
                    gpu,
                    hbc,
                    (&of.a_bar, &self.at(a, c)),
                    1.0,
                    (&mut sb, &whole),
                )?;
            }
            if vbc != 0.0 {
                permute(
                    gpu,
                    vbc,
                    (&of.b_bar, &self.at(a, c)),
                    1.0,
                    (&mut sb, &whole),
                )?;
                if n1 > 0 {
                    let from = Block::of(&[roots, big, n1], &[c, a * d, 0], &[1, d, n1]);
                    let to = Block::whole(&[1, d, n1]);
                    permute(gpu, vbc, (&of.s1_bar, &from), 1.0, (&mut s1b, &to))?;
                }
            }
        }
        let mut made_bar = part_mut(&mut made_bar, 0, made_len);
        let k_bar = part(&kb, 0, d * d);
        dyall_back(gpu, class, n, k_bar, built, &lens, &mut made_bar)?;
        let back = MetricBack {
            gpu,
            class,
            n,
            inputs: pair,
            sym: part(&sb, 0, d * d),
            s1_bar: part(&s1b, 0, d * n1),
            built,
            made,
            lens: &lens,
        };
        metric_back(&back, &mut made_bar, of_pair, &mut z, &mut work)?;
        make_transition_adjoint(gpu, n, pair, built, made, &mut made_bar, of_pair, &mut work)?;
        Ok(())
    }
}
