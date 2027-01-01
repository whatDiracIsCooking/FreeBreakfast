//! Forms each bra's T and t1 before the walk, over its transition metrics.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut, split_at_mut,
};

use super::super::one_class::{Ket, Order, build};
use crate::class::{Class, n1, sizes};
use crate::class_solve::{Walk, dispatch};
use crate::integrals::Counts;
use crate::intermediates::Intermediate;

/// What each bra's T and t1 read: the class and its ket's bras, their
/// intermediates' list, lengths and offsets, where a bra's matrices lie
/// past the ket's (`own_len`, `bra_len` a bra) in the held matrices or
/// the kept ones, and U of `m` kept modes.
pub(super) struct BrasT<'a, 'k, 'i> {
    pub(super) gpu: &'a GpuResources,
    pub(super) class: Class,
    pub(super) counts: &'a Counts,
    pub(super) ket: &'a Ket<'k, 'i>,
    pub(super) tbuilt: &'a [Intermediate],
    pub(super) tlens: &'a [usize],
    pub(super) toffs: &'a [usize],
    pub(super) own_len: usize,
    pub(super) bra_len: usize,
    pub(super) held_bras: Option<&'a Part<'a, f64>>,
    pub(super) u: Part<'a, f64>,
    pub(super) m: usize,
    pub(super) di: i32,
    pub(super) mi: i32,
}

impl BrasT<'_, '_, '_> {
    /// Each bra's intermediates into `b_made`, and its T = Sᵀ U and
    /// t1 = S₁ᵀ U into `b_t` and `b_t1`: S^(J,I) and S₁^(J,I) read from the
    /// held matrices when they hold them, else regrouped in `region` and,
    /// with `keep_bras`, kept.
    #[track_caller]
    pub(super) fn form<H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        mut keep_bras: Option<&mut PartMut<'_, f64>>,
        b_made: &mut impl DeviceSliceMut<f64>,
        b_t: &mut impl DeviceSliceMut<f64>,
        b_t1: &mut impl DeviceSliceMut<f64>,
        region: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class, counts, u, m) = (self.gpu, self.class, self.counts, self.u, self.m);
        let (di, mi) = (self.di, self.mi);
        let (tbuilt, tlens, toffs) = (self.tbuilt, self.tlens, self.toffs);
        let n = counts.act;
        let d = sizes(class, counts).0;
        let n1 = n1(class, n);
        let tmade_len: usize = tlens.iter().sum();
        for (b, bra) in self.ket.bras.iter().enumerate() {
            let mut tmade = part_mut(b_made, b * tmade_len, tmade_len);
            build(
                gpu,
                n,
                bra.inputs,
                Order {
                    built: tbuilt,
                    lens: tlens,
                    transition: true,
                },
                &mut tmade,
                region,
            )?;
            let tmade = part(&tmade, 0, tmade_len);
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
                if let Some(k) = keep_bras.as_deref_mut() {
                    let on = gpu.stream();
                    on.copy_device(&mut part_mut(k, at, d * d), &part(&s, 0, d * d))?;
                    on.copy_device(&mut part_mut(k, at + d * d, d * n1), &part(&s1, 0, d * n1))?;
                }
                (part(&s, 0, d * d), part(&s1, 0, d * n1))
            };
            let mut tb = part_mut(b_t, b * d * d, d * m);
            gpu.gemm(
                OP_T, OP_T, mi, di, di, 1.0, &u, di, &s, di, 0.0, &mut tb, mi,
            )?;
            if n1 > 0 {
                let n1i = dispatch(class, n1)?;
                let mut t1b = part_mut(b_t1, b * d * n1, n1 * m);
                gpu.gemm(
                    OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, &mut t1b, mi,
                )?;
            }
        }
        Ok(())
    }
}
