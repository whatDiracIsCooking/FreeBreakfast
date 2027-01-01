//! Takes a seed's T̄, t̄1, M and M_Δ after the walk onto its bars: the ket's blocks' and each bra's transition RDMs'.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};

use super::super::held::{Held, HeldField};
use super::super::matrices::dyall_back;
use super::super::one_class::Ket;
use super::super::span::{BasisSpan, HeldSpan, span_at, span_bar};
use crate::class::{Class, n1, sizes};
use crate::class_solve::adjoint::{Basis, MetricBack, matrix_bars, metric_back};
use crate::class_solve::{Walk, dispatch};
use crate::inputs::EnergyBars;
use crate::integrals::Counts;
use crate::intermediates::Intermediate;
use crate::intermediates::adjoint::{builds_adjoint, whole_mut};

/// What every seed's bars after the walk read: the class and its ket,
/// the held set and its matrices of a fixed walk, the ket's
/// intermediates (`get`; `built`, `made`, `lens`) and each bra's
/// (`tbuilt`, `b_made`, `tlens`, `toffs`), U of `m` kept modes with
/// `dropped` cut, the bras' held matrices, the kept span's basis and σ,
/// and `plen`, a pair's transition bars' length.
pub(super) struct After<'a, 'k, 'i, B, G> {
    pub(super) gpu: &'a GpuResources,
    pub(super) class: Class,
    pub(super) counts: &'a Counts,
    pub(super) ket: &'a Ket<'k, 'i>,
    pub(super) held: Option<&'a Held<B>>,
    pub(super) mats: Option<&'a Part<'a, f64>>,
    pub(super) get: &'a G,
    pub(super) u: Part<'a, f64>,
    pub(super) m: usize,
    pub(super) di: i32,
    pub(super) mi: i32,
    pub(super) dropped: usize,
    pub(super) built: &'a [Intermediate],
    pub(super) made: Part<'a, f64>,
    pub(super) lens: &'a [usize],
    pub(super) tbuilt: &'a [Intermediate],
    pub(super) b_made: Part<'a, f64>,
    pub(super) tlens: &'a [usize],
    pub(super) toffs: &'a [usize],
    pub(super) own_len: usize,
    pub(super) bra_len: usize,
    pub(super) held_bras: Option<&'a Part<'a, f64>>,
    pub(super) spans: bool,
    pub(super) basis: Part<'a, f64>,
    pub(super) sigma: &'a [f64],
    pub(super) plen: usize,
}

/// One seed's T̄, t̄1, M and M_Δ, and its bras' T̄ and t̄1, bra r's at r.
pub(super) struct SeedBars<'a> {
    pub(super) t_bar: Part<'a, f64>,
    pub(super) t1_bar: Part<'a, f64>,
    pub(super) mgg: Part<'a, f64>,
    pub(super) mgg_delta: Part<'a, f64>,
    pub(super) b_t_bar: Part<'a, f64>,
    pub(super) b_t1_bar: Part<'a, f64>,
}

/// Where a seed's bars are formed and land on the device: the walk's
/// region, every seed's intermediates' bars and its bras', and the row's
/// transition bars.
pub(super) struct Scratch<'a, R, M, T, P> {
    pub(super) region: &'a mut R,
    pub(super) made_bar: &'a mut M,
    pub(super) b_made_bar: &'a mut T,
    pub(super) pair_bars: &'a mut P,
}

/// A seed's tenants of the region: `z`, K̄, S̄, the symmetrized bar, S̄₁
/// and the rest.
struct Carve<'s> {
    z: PartMut<'s, f64>,
    k_bar: PartMut<'s, f64>,
    s_bar: PartMut<'s, f64>,
    sym: PartMut<'s, f64>,
    s1_bar: PartMut<'s, f64>,
    work: PartMut<'s, f64>,
}

impl<'m, B, G> After<'_, '_, '_, B, G>
where
    B: HeldField,
    G: Fn(Intermediate) -> Part<'m, f64>,
{
    /// Seed `s`'s bars: the bras' share of Ū, K̄, S̄ and S̄₁, the ket's
    /// back onto `bars`, and each bra's onto its transition bars.
    #[track_caller]
    pub(super) fn seed<H, I, R, M, T, P>(
        &self,
        s: usize,
        of: &SeedBars<'_>,
        walk: &mut Walk<'_, '_, H, I>,
        room: &mut Scratch<'_, R, M, T, P>,
        bars: &mut EnergyBars<'_>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        R: DeviceSliceMut<f64>,
        M: DeviceSliceMut<f64>,
        T: DeviceSliceMut<f64>,
        P: DeviceSliceMut<f64>,
    {
        let (class, counts, m) = (self.class, self.counts, self.m);
        let nbra = self.ket.bras.len();
        let d = sizes(class, counts).0;
        let n1 = n1(class, counts.act);
        let made_len: usize = self.lens.iter().sum();
        let mut made_bar = part_mut(room.made_bar, s * made_len, made_len);

        // The bras' share of Ū for the kept span's rotation:
        // Σ_I S^(J,I) T̄_I + S₁^(J,I) t̄1_I, d × m column-major (S row-major
        // the column-major Sᵀ, T̄ row-major d × m the column-major T̄ᵀ).
        let held = if nbra > 0 && self.dropped > 0 {
            d * m
        } else {
            0
        };
        let (mut u_bar, mut region) = split_at_mut(room.region, held);
        if held > 0 {
            self.bras_share(of, walk, &mut u_bar, &mut region)?;
        }
        let u_bar = (held > 0).then(|| part(&u_bar, 0, held));

        // ∂E/∂K = U M Uᵀ and ∂E/∂S = T̄ Uᵀ + U M_Δ Uᵀ (T̄ row-major d × m,
        // the column-major m × d T̄ᵀ), and ∂E/∂S₁ = U t̄1ᵀ, row-major
        // d × n1 (t̄1 row-major n1 × m, the column-major m × n1 t̄1ᵀ).
        let (z, mut rest) = split_at_mut(&mut region, d * d);
        let (k_bar, mut rest) = split_at_mut(&mut rest, d * d);
        let (s_bar, mut rest) = split_at_mut(&mut rest, d * d);
        let (sym, mut rest) = split_at_mut(&mut rest, d * d);
        let (s1_bar, work) = split_at_mut(&mut rest, d * n1);
        let mut carve = Carve {
            z,
            k_bar,
            s_bar,
            sym,
            s1_bar,
            work,
        };
        self.own_bars(of, u_bar, walk, &mut carve)?;
        self.own_back(&mut carve, &mut made_bar, bars)?;
        self.bras_back(s, of, &mut carve, room.b_made_bar, room.pair_bars, bars)
    }

    /// The bras' share of Ū into `u_bar`, each bra's S and S₁ the held
    /// matrices' or regrouped again in `region`.
    #[track_caller]
    fn bras_share<H, I>(
        &self,
        of: &SeedBars<'_>,
        walk: &mut Walk<'_, '_, H, I>,
        u_bar: &mut PartMut<'_, f64>,
        region: &mut PartMut<'_, f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class, counts, m) = (self.gpu, self.class, self.counts, self.m);
        let (di, mi) = (self.di, self.mi);
        let (tbuilt, toffs, tlens) = (self.tbuilt, self.toffs, self.tlens);
        let d = sizes(class, counts).0;
        let n1 = n1(class, counts.act);
        let tmade_len: usize = tlens.iter().sum();
        for (b, bra) in self.ket.bras.iter().enumerate() {
            let tmade = part(&self.b_made, b * tmade_len, tmade_len);
            let tget = |which: Intermediate| -> Part<'_, f64> {
                let j = tbuilt.iter().position(|&x| x == which).unwrap_or(0);
                part(&tmade, toffs[j], tlens[j])
            };
            let (mut s, mut rest) = split_at_mut(region, d * d);
            let (mut no_k, mut rest) = split_at_mut(&mut rest, 0);
            let (mut tmp, mut rest) = split_at_mut(&mut rest, d * d);
            let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);
            let of_bra = Walk {
                gpu,
                counts,
                inputs: bra.inputs,
                host: &mut *walk.host,
                host_info: &mut *walk.host_info,
            };
            let at = self.own_len + b * self.bra_len;
            let (s, s1) = if let Some(x) = self.held_bras {
                (part(x, at, d * d), part(x, at + d * d, d * n1))
            } else {
                of_bra.regroup(
                    class,
                    &tget,
                    false,
                    (&mut s, &mut no_k, &mut s1),
                    &mut tmp,
                    &mut work,
                )?;
                (part(&s, 0, d * d), part(&s1, 0, d * n1))
            };
            let beta = if b == 0 { 0.0 } else { 1.0 };
            let tb_bar = part(&of.b_t_bar, b * d * d, d * m);
            gpu.gemm(
                OP_T, OP_T, di, mi, di, 1.0, &s, di, &tb_bar, mi, beta, u_bar, di,
            )?;
            if n1 > 0 {
                let n1i = dispatch(class, n1)?;
                let t1b_bar = part(&of.b_t1_bar, b * d * n1, n1 * m);
                gpu.gemm(
                    OP_T, OP_T, di, mi, n1i, 1.0, &s1, n1i, &t1b_bar, mi, 1.0, u_bar, di,
                )?;
            }
        }
        Ok(())
    }

    /// K̄ = U M Uᵀ, S̄ = T̄ Uᵀ + U M_Δ Uᵀ and S̄₁ = U t̄1ᵀ into the carve,
    /// S̄ with the kept span's bar: a fixed walk's at the held V and σ, an
    /// own walk's at the basis where the cut drops a mode.
    #[track_caller]
    fn own_bars<H, I>(
        &self,
        of: &SeedBars<'_>,
        u_bar: Option<Part<'_, f64>>,
        walk: &mut Walk<'_, '_, H, I>,
        carve: &mut Carve<'_>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class, u, m) = (self.gpu, self.class, self.u, self.m);
        let (di, mi) = (self.di, self.mi);
        let d = sizes(class, self.counts).0;
        let n1 = n1(class, self.counts.act);
        let (t_bar, t1_bar, mgg, mgg_delta) = (of.t_bar, of.t1_bar, of.mgg, of.mgg_delta);
        let Carve {
            z,
            k_bar,
            s_bar,
            sym,
            s1_bar,
            work,
        } = carve;
        // A fixed walk's span bar, at the held V and σ, into `sym` while z
        // and K̄ are free.
        let held_span = match self.held {
            Some(h) if self.dropped > 0 => {
                let at = HeldSpan {
                    class,
                    get: self.get,
                    u,
                    m,
                    t_bar,
                    t1_bar,
                    mgg,
                    extra: u_bar,
                    held: h,
                    mats: self.mats,
                };
                span_at(walk, at, sym, &mut *z, &mut *k_bar, work)?;
                true
            }
            _ => false,
        };
        gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &u, di, &mgg, mi, 0.0, z, di)?;
        gpu.gemm(OP_N, OP_T, di, di, mi, 1.0, &*z, di, &u, di, 0.0, k_bar, di)?;
        matrix_bars(
            gpu,
            class,
            Basis { u, d, m, n1 },
            t_bar,
            t1_bar,
            s_bar,
            s1_bar,
        )?;
        gpu.gemm(
            OP_N, OP_N, di, mi, mi, 1.0, &u, di, &mgg_delta, mi, 0.0, z, di,
        )?;
        gpu.gemm(OP_N, OP_T, di, di, mi, 1.0, &*z, di, &u, di, 1.0, s_bar, di)?;
        if held_span {
            gpu.geam(OP_N, OP_N, di, di, 1.0, &*s_bar, di, 1.0, &*sym, di, z, di)?;
            gpu.stream().copy_device(s_bar, &*z)?;
        } else if self.spans {
            let of = BasisSpan {
                u,
                m,
                t_bar,
                t1_bar,
                mgg,
                extra: u_bar,
                basis: self.basis,
                sigma: self.sigma,
            };
            span_bar(walk, class, of, s_bar, work)?;
        }
        Ok(())
    }

    /// K̄ and S̄ symmetrized, and S̄₁, back through the regrouping onto
    /// the ket's intermediates' bars (`made_bar`) and `bars`.
    #[track_caller]
    fn own_back(
        &self,
        carve: &mut Carve<'_>,
        made_bar: &mut PartMut<'_, f64>,
        bars: &mut EnergyBars<'_>,
    ) -> Status {
        let (gpu, class, n) = (self.gpu, self.class, self.counts.act);
        let (built, made, lens) = (self.built, self.made, self.lens);
        let inputs = self.ket.inputs;
        let d = sizes(class, self.counts).0;
        let n1 = n1(class, n);
        let Carve {
            z,
            k_bar,
            s_bar,
            sym,
            s1_bar,
            work,
        } = carve;
        fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &*k_bar, sym)?;
        let k_sym = part(&*sym, 0, d * d);
        dyall_back(gpu, class, n, k_sym, built, lens, made_bar)?;
        fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &*s_bar, sym)?;
        let back = MetricBack {
            gpu,
            class,
            n,
            inputs,
            sym: part(&*sym, 0, d * d),
            s1_bar: part(&*s1_bar, 0, d * n1),
            built,
            made,
            lens,
        };
        metric_back(&back, made_bar, bars, z, work)?;
        builds_adjoint(gpu, n, inputs, built, made, lens, made_bar, bars, work)
    }

    /// Each bra's S̄ = T̄_I Uᵀ, unsymmetrized (column-major, the row-major
    /// buffer's own bar), and S̄₁ = U t̄1_Iᵀ, back through its regrouping
    /// and its intermediates onto seed `s`'s transition RDMs' bars for
    /// it.
    #[track_caller]
    fn bras_back(
        &self,
        s: usize,
        of: &SeedBars<'_>,
        carve: &mut Carve<'_>,
        b_made_bar: &mut impl DeviceSliceMut<f64>,
        pair_bars: &mut impl DeviceSliceMut<f64>,
        bars: &mut EnergyBars<'_>,
    ) -> Status {
        let (gpu, class, n, u, m) = (self.gpu, self.class, self.counts.act, self.u, self.m);
        let (tbuilt, tlens, plen) = (self.tbuilt, self.tlens, self.plen);
        let nbra = self.ket.bras.len();
        let d = sizes(class, self.counts).0;
        let n1 = n1(class, n);
        let tmade_len: usize = tlens.iter().sum();
        let (n4, n6) = (n.pow(4), n.pow(6));
        let n2 = n * n;
        let Carve {
            z,
            s_bar,
            s1_bar,
            work,
            ..
        } = carve;
        for (b, bra) in self.ket.bras.iter().enumerate() {
            let tb_bar = part(&of.b_t_bar, b * d * d, d * m);
            let t1b_bar = part(&of.b_t1_bar, b * d * n1, n1 * m);
            matrix_bars(
                gpu,
                class,
                Basis { u, d, m, n1 },
                tb_bar,
                t1b_bar,
                s_bar,
                s1_bar,
            )?;
            let tmade = part(&self.b_made, b * tmade_len, tmade_len);
            let sb = s * nbra + b;
            let mut tmade_bar = part_mut(b_made_bar, sb * tmade_len, tmade_len);
            let (mut dm1, mut rest) = split_at_mut(pair_bars, sb * plen + n2);
            let mut dm1 = part_mut(&mut dm1, sb * plen, n2);
            let (mut dm2, mut rest) = split_at_mut(&mut rest, n4);
            let mut dm3 = part_mut(&mut rest, 0, n6);
            let mut of_pair = EnergyBars {
                h1e: whole_mut(&mut bars.h1e),
                h2e: whole_mut(&mut bars.h2e),
                h1e_v_sr: whole_mut(&mut bars.h1e_v_sr),
                h1e_v_si: whole_mut(&mut bars.h1e_v_si),
                h1e_v_sir: whole_mut(&mut bars.h1e_v_sir),
                dm1: whole_mut(&mut dm1),
                dm2: whole_mut(&mut dm2),
                dm3: whole_mut(&mut dm3),
                f3ca: whole_mut(&mut bars.f3ca),
                f3ac: whole_mut(&mut bars.f3ac),
                e_core: &mut *bars.e_core,
                e_virt: &mut *bars.e_virt,
            };
            let back = MetricBack {
                gpu,
                class,
                n,
                inputs: bra.inputs,
                sym: part(&*s_bar, 0, d * d),
                s1_bar: part(&*s1_bar, 0, d * n1),
                built: tbuilt,
                made: tmade,
                lens: tlens,
            };
            metric_back(&back, &mut tmade_bar, &mut of_pair, &mut *z, &mut *work)?;
            builds_adjoint(
                gpu,
                n,
                bra.inputs,
                tbuilt,
                tmade,
                tlens,
                &mut tmade_bar,
                &mut of_pair,
                work,
            )?;
        }
        Ok(())
    }
}
