//! Runs the stages of [`ParameterDerivative::value`]: the columns, their
//! jets, a set's density and the partitions of the rest.

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::{
    FourthDerivative, GPU0, MOST_PARTITIONS, ParameterDerivative, ParameterTenants, Roots, SUBSETS,
    partitions,
};
use crate::exy::occupied_rdms;
use crate::{OP_N, OP_T, as_i32, home};

/// The extents the BLAS takes of `n_mo`, `n_occ`, a CI vector's length
/// and the roots, each within [`ParameterDerivative::new`]'s contracts'
/// i32.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    pub(super) mi: i32,
    pub(super) oi: i32,
    pub(super) li: i32,
    pub(super) ri: i32,
}

impl<'t> ParameterDerivative<'_, 't> {
    /// Stage 1: each column's K, its d off every root and its Θ, the
    /// last through the host end `io`, which it returns.
    pub(super) fn columns_in(
        &mut self,
        gpu: &GpuResources,
        e: &Extents,
        columns: [&Part<'_, f64>; 4],
        mut io: PinnedScratch<'t, f64>,
    ) -> Result<PinnedScratch<'t, f64>> {
        let Roots { l, r } = self.t.roots;
        let lr = l * r;
        let count = self.pairs.count();
        let slots = self.rotations.slots(self.weights);
        let Extents { li, ri, .. } = *e;
        let ParameterTenants {
            x,
            jets,
            d,
            theta,
            ctv,
            ..
        } = &mut *self.t;
        let roots = &jets[0];
        // 1. Each column's K, its d off every root and its Θ.
        for (i, v) in columns.iter().enumerate() {
            self.pairs
                .unpack(gpu, &part(*v, 0, count), &mut x[1 << i])?;
            gpu.stream().copy_device(&mut d[i], &part(*v, count, lr))?;
            gpu.gemm(
                OP_T, OP_N, ri, ri, li, 1.0, roots, li, &d[i], li, 0.0, ctv, ri,
            )?;
            gpu.gemm(
                OP_N, OP_N, li, ri, ri, -1.0, roots, li, &*ctv, ri, 1.0, &mut d[i], li,
            )?;
            if slots == 0 {
                gpu.stream().zero(&mut theta[i])?;
            } else {
                io = turn_read!(gpu.stream().download(io, &part(*v, count + lr, slots))?)?;
                let square = slots;
                io[square..square + r * r].fill(0.0);
                let mut at = 0;
                for ((low, high), rotates) in (0..r)
                    .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
                    .zip(self.rotations.pairs(self.weights))
                {
                    if rotates {
                        io[square + high + r * low] = io[at];
                        io[square + low + r * high] = -io[at];
                        at += 1;
                    }
                }
                io.copy_within(square..square + r * r, 0);
                io = turn_read!(gpu.stream().upload(&mut theta[i], io)?)?;
            }
        }
        Ok(io)
    }

    /// Stage 2: the orbital and the CI jets past one column, by the
    /// subsets' size.
    pub(super) fn jets(&mut self, gpu: &GpuResources, e: &Extents) -> Status {
        let Extents { mi, li, ri, .. } = *e;
        let ParameterTenants {
            x,
            jets,
            d,
            theta,
            ctv,
            dtv,
            ..
        } = &mut *self.t;
        let (roots, ci_jets) = jets.split_at_mut(1);
        let roots = &roots[0];
        // 2. The jets past one column, by the subsets' size:
        //    X^S = (1/|S|) Σ_i K_i X^(S∖i), c^S likewise by A_i.
        for size in 2..=4_u32 {
            for set in (1..SUBSETS).filter(|set| set.count_ones() == size) {
                let alpha = 1.0 / f64::from(size);
                let (lower, upper) = x.split_at_mut(set);
                let mut beta = 0.0;
                for i in (0..4).filter(|i| set >> i & 1 == 1) {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        mi,
                        mi,
                        mi,
                        alpha,
                        &lower[1 << i],
                        mi,
                        &lower[set ^ (1 << i)],
                        mi,
                        beta,
                        &mut upper[0],
                        mi,
                    )?;
                    beta = 1.0;
                }
            }
        }
        for size in 1..=4_u32 {
            for set in (1..SUBSETS).filter(|set| set.count_ones() == size) {
                let alpha = 1.0 / f64::from(size);
                let (lower, upper) = ci_jets.split_at_mut(set - 1);
                let out = &mut upper[0];
                gpu.stream().zero(out)?;
                for i in (0..4).filter(|i| set >> i & 1 == 1) {
                    let from = set ^ (1 << i);
                    let v = if from == 0 { roots } else { &lower[from - 1] };
                    // A_i V = d_i (Cᵀ V) + C (Θ_i Cᵀ V − d_iᵀ V).
                    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, v, li, 0.0, ctv, ri)?;
                    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, &d[i], li, v, li, 0.0, dtv, ri)?;
                    gpu.gemm(
                        OP_N, OP_N, ri, ri, ri, 1.0, &theta[i], ri, &*ctv, ri, -1.0, dtv, ri,
                    )?;
                    gpu.gemm(
                        OP_N, OP_N, li, ri, ri, alpha, &d[i], li, &*ctv, ri, 1.0, out, li,
                    )?;
                    gpu.gemm(
                        OP_N, OP_N, li, ri, ri, alpha, roots, li, &*dtv, ri, 1.0, out, li,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Stage 3, a set's density: γ and Γ of the set `q` of columns on the
    /// CI vectors summed over its jets into the host, and its ω, returned
    /// with the host end `io`.
    pub(super) fn density(
        &mut self,
        gpu: &GpuResources,
        e: &Extents,
        q: usize,
        mut io: PinnedScratch<'t, f64>,
    ) -> Result<(f64, PinnedScratch<'t, f64>)> {
        let Roots { l, r } = self.t.roots;
        let a = self.t.fourth.shape.a;
        let (a2, a4) = (a * a, a.pow(4));
        let Extents { li, ri, .. } = *e;
        let ParameterTenants {
            jets,
            ctv,
            g1,
            g2,
            work,
            h_acc,
            ..
        } = &mut *self.t;
        h_acc[..a2 + a4].fill(0.0);
        let mut omega = 0.0;
        let mut bra = q;
        loop {
            let ket = q ^ bra;
            if bra <= ket {
                let pair = if bra == ket { 1.0 } else { 2.0 };
                let (x_b, x_k) = (&jets[bra], &jets[ket]);
                gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, x_b, li, x_k, li, 0.0, ctv, ri)?;
                io = turn_read!(gpu.stream().download(io, &*ctv)?)?;
                for (root, w) in self.weights.iter().enumerate() {
                    omega += pair * w * io[root * (r + 1)];
                }
                for (root, &w) in self.weights.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let (b, k) = (part(x_b, root * l, l), part(x_k, root * l, l));
                    rdm::trans_rdm12(gpu, self.sets, CiLayout::Full, &b, &k, g1, g2, work)?;
                    let factor = pair * w;
                    io = turn_read!(gpu.stream().download(io, &*g1)?)?;
                    (h_acc[..a2].iter_mut())
                        .zip(&io[..a2])
                        .for_each(|(s, v)| *s += factor * v);
                    io = turn_read!(gpu.stream().download(io, &*g2)?)?;
                    (h_acc[a2..a2 + a4].iter_mut())
                        .zip(&io[..a4])
                        .for_each(|(s, v)| *s += factor * v);
                }
            }
            if bra == 0 {
                break;
            }
            bra = (bra - 1) & q;
        }
        Ok((omega, io))
    }

    /// Stage 3, the set's D over the occupied orbitals at `omega`, for
    /// the one-electron part.
    pub(super) fn occupied_density(&mut self, gpu: &GpuResources, omega: f64) -> Status {
        let s = self.t.fourth.shape;
        let (o, a) = (s.o(), s.a);
        let (a2, a4) = (a * a, a.pow(4));
        let ParameterTenants {
            fourth,
            d_occ,
            h_acc,
            ..
        } = &mut *self.t;
        let (gamma, gamma2) = h_acc[..a2 + a4].split_at(a2);
        // D over the occupied orbitals, for the one-electron part.
        {
            let mut fio = home(&mut fourth.h_io, "fourth derivative's");
            {
                let (d_host, rest) = fio.split_at_mut(o * o);
                occupied_rdms(
                    (s.nc, a),
                    (gamma, gamma2, omega),
                    (d_host, &mut rest[..o.pow(4)], &mut fourth.h_raw),
                );
            }
            fio = turn_read!(gpu.stream().upload(d_occ, fio)?)?;
            fourth.h_io = Some(fio);
        }
        Ok(())
    }

    /// Stage 3, the partitions of the columns past the set `q` on the
    /// orbitals, at the set's density and `omega`, each added to `total`.
    pub(super) fn partitions_of(
        &mut self,
        held: &mut Held<'_>,
        e: &Extents,
        q: usize,
        omega: f64,
        total: &mut f64,
    ) -> Status {
        let s = self.t.fourth.shape;
        let (m, o, a) = (s.m, s.o(), s.a);
        let (a2, a4, m2) = (a * a, a.pow(4), m * m);
        let Extents { mi, oi, .. } = *e;
        let ParameterTenants {
            fourth,
            h_mo,
            x,
            z1,
            w1,
            d_occ,
            e1,
            h_acc,
            ..
        } = &mut *self.t;
        let factorial = [24.0, 6.0, 2.0, 1.0, 1.0];
        let mut blocks = [([0; 4], 0); MOST_PARTITIONS];
        let (gamma, gamma2) = h_acc[..a2 + a4].split_at(a2);
        let rest = (SUBSETS - 1) ^ q;
        let n = partitions(rest, &mut blocks);
        for &(sets, k) in &blocks[..n] {
            // The blocks' jets, the identity past them.
            let at = |i: usize| part(&x[if i < k { sets[i] } else { 0 }], 0, m2);
            let (p0, p1, p2, p3) = (at(0), at(1), at(2), at(3));
            *total += FourthDerivative { t: &mut *fourth }.value(
                held,
                (gamma, gamma2, omega),
                [&p0, &p1, &p2, &p3],
            )? / factorial[k];
            if k <= 2 {
                // 2 ⟨M₀ᵀ h M₁, D⟩ over the occupied columns, over (2 − k)!.
                let gpu: &GpuResources = held.gpu(GPU0);
                let scale = 2.0 / factorial[k + 2];
                let (left, right) = (part(&p0, 0, m * o), part(&p1, 0, m * o));
                gpu.gemm(
                    OP_N, OP_N, mi, oi, mi, 1.0, &*h_mo, mi, &right, mi, 0.0, z1, mi,
                )?;
                gpu.gemm(
                    OP_T, OP_N, oi, oi, mi, 1.0, &left, mi, &*z1, mi, 0.0, w1, oi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    1,
                    1,
                    as_i32(o * o)?,
                    scale,
                    &*w1,
                    as_i32(o * o)?,
                    &*d_occ,
                    as_i32(o * o)?,
                    1.0,
                    e1,
                    1,
                )?;
            }
        }
        Ok(())
    }
}
