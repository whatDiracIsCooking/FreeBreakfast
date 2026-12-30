//! The right sigma's turn itself (the parent's module doc): the start at the amplitudes
//! and one application, `σ = A R`; and at a first-order store ξ, the
//! amplitudes' residual's tangent in its integrals ([`Sigma::xi`]).

use std::sync::Mutex;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, OP_N, OP_T, PartMut, blas_extent, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::cut::{Gpu0, OnGpu, Phases, Work};
use super::{Context, GPU0};
use crate::ccsd::dress::{Dressed, Ends, Undressed};
use crate::ccsd::hessian::dress::Direction;
use crate::ccsd::hessian::lambda::{Blocks, Doubles};
use crate::ccsd::hessian::omega;
use crate::ccsd::iteration::{
    Cut, UP_F_OO, UP_F_OV, UP_F_VO, UP_F_VV, UP_OO, UP_OV, UP_VO, b_vv, fill_fock, home, up_at,
};
use crate::ccsd::ladder::RightDoubles;
use crate::ccsd::residual::ResidualPhase;
use crate::ccsd::{Pinned, Share};
use crate::eom::right;

/// The first-order blocks a turn sends up into the head of a GPU's `up_x`.
pub(super) struct FirstOrder<'a> {
    /// F̃ˣ, `n_mo × n_mo` row-major.
    pub(super) fock_x: &'a [f64],
    /// The Φ beside it, `Φ_vv` then `Φ_oo`.
    pub(super) phi: &'a [f64],
    /// `B̃ˣ_oo`'s slab.
    pub(super) oo_x: &'a [f64],
    /// `B̃ˣ_vo`'s slab.
    pub(super) vo_x: &'a [f64],
}

impl FirstOrder<'_> {
    /// `F′ˣ`'s blocks, `B̃ˣ_oo` and `B̃ˣ_vo` into `up`, a pinned `up_x`.
    pub(super) fn fill(&self, c: &Cut, up: &mut [f64]) {
        let at = up_at(c);
        fill_fock(c, self.fock_x, self.phi, up);
        up[at[UP_OO].0..][..at[UP_OO].1].copy_from_slice(self.oo_x);
        up[at[UP_VO].0..][..at[UP_VO].1].copy_from_slice(self.vo_x);
    }
}

/// What a GPU's share of σ reads beside its tenants: the cut, its phases
/// and the host slabs of `B̃_vv` and `B̃ˣ_vv`.
struct Turn<'a> {
    cut: Cut,
    p: Phases,
    /// `B̃_vv`'s host slab.
    vv: &'a [f64],
    /// `B̃ˣ_vv`'s host slab.
    vv_x: &'a [f64],
}

/// Holds a sigma over every GPU at the amplitudes (the parent's module doc,
/// "The right sigma").
///
/// Its fields are the cut and its phases, what the dress reads, the host
/// buffers and each GPU's tenants, carved from a caller's lease
/// ([`Tenants::carve`](super::Tenants::carve),
/// [`Tenants::carve_gpu0`](super::Tenants::carve_gpu0)). R and σ are on gpu0,
/// one `o² v² + o v` vector each, `[R2, R1]` in the amplitudes' `[t2, t1]`
/// order.
pub struct Sigma<'a, 'l> {
    pub(super) cut: Cut,
    pub(super) p: Phases,
    pub(super) n: usize,
    /// Every orbital's energy, the MO store's three blocks, t1 and t2.
    eps: &'a [f64],
    pub(super) store: [&'a [f64]; 3],
    pub(super) t1: &'a [f64],
    pub(super) t2: &'a [f64],
    pub(super) work: &'a mut Work,
    pub(super) gpus: Vec<OnGpu<'l>>,
    pub(super) zero: Gpu0<'l>,
}

impl<'a, 'l> Sigma<'a, 'l> {
    /// The sigma at `ctx` over the GPUs whose tenants `gpus` holds, gpu0
    /// first, each carved by [`Tenants::carve`](super::Tenants::carve) from one
    /// [`tenants`](super::tenants) layout at `ctx`'s cut and phases, and
    /// gpu0's own `zero` by
    /// [`Tenants::carve_gpu0`](super::Tenants::carve_gpu0); `work` the
    /// host buffers ([`Work`]).
    #[must_use]
    pub fn new(
        ctx: &Context<'a>,
        gpus: Vec<OnGpu<'l>>,
        zero: Gpu0<'l>,
        work: &'a mut Work,
    ) -> Self {
        Sigma {
            cut: ctx.cut,
            p: ctx.phases,
            n: gpus.len(),
            eps: ctx.eps,
            store: ctx.store,
            t1: ctx.t1,
            t2: ctx.t2,
            work,
            gpus,
            zero,
        }
    }

    /// What every sigma reads at the amplitudes, once, on `held`'s GPUs
    /// with `rings` their ring streams, gpu0 first: the dress at t1 on
    /// every GPU into the host slabs and F̃ on the host, `B̃_vv` into each
    /// GPU's held copy where [held](Phases::held) (written there by one
    /// GPU's dress, up from the host slab over several); on every GPU `t2`
    /// (`o × o × v × v`, the amplitudes' layout), the slabs at t and
    /// `B_ov` up, `(ia|jb)` and u; on gpu0 Φ, down; and on every GPU F̃'s
    /// blocks with Φ, `F′ = F̃ ∓ Φ`, up.
    ///
    /// # Errors
    /// A phase's, a copy's or a contraction's failure.
    #[debug_requires(eq!(self.t2.len(), self.cut.l2()), "t2 is o × o × v × v")]
    #[debug_requires(eq!(rings.len(), self.n), "a ring stream a GPU")]
    pub fn start(&mut self, held: &mut Held<'_>, rings: &[&ForkStream]) -> Status {
        let stage = scope!("start");
        self.dress_at(held, rings)?;
        self.integrals_up(held)?;
        self.fock_up(held)?;
        stage.end(held.all_gpus().iter().map(|gpu| gpu.stream()))
    }

    /// The dress at t1 on every GPU into the host slabs, `B̃_vv` onto every
    /// GPU where [held](Phases::held), then F̃ on the host:
    /// [`start`](Sigma::start)'s first stage.
    fn dress_at(&mut self, held: &mut Held<'_>, rings: &[&ForkStream]) -> Status {
        let (p, n) = (self.p, self.n);
        let Work {
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            ..
        } = &mut *self.work;
        let dressed = Mutex::new(Dressed {
            oo,
            vo,
            ov,
            vv,
            shares,
        });
        let (store, t1) = (self.store, self.t1);
        let in_place = p.held && n == 1;
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(rings)
            .zip(self.gpus.iter_mut())
            .collect();
        fan_out(items, |((gpu, its), on)| {
            let mut s = part_mut(&mut on.phases, 0, p.dress.device_len());
            let staging = home(&mut on.h_dress)?;
            let len = on.vv.len();
            let vv = in_place.then(|| part_mut(&mut on.vv, 0, len));
            let back = (p.dress).run_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring: its,
                },
                staging,
                Undressed { store, t1 },
                &mut s,
                Ends { host: &dressed, vv },
            )?;
            on.h_dress = Some(back);
            Ok(())
        })?;
        let Dressed { shares, vv, .. } = dressed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if p.held && !in_place {
            let vv: &[f64] = vv;
            let items: Vec<_> = (held.all_gpus().into_iter())
                .zip(rings)
                .zip(self.gpus.iter_mut())
                .collect();
            fan_out(items, |((gpu, its), on)| {
                let staging = home(&mut on.h_dress)?;
                on.h_dress = Some((p.dress).upload_vv(gpu, its, staging, vv, &mut on.vv)?);
                Ok(())
            })?;
        }
        p.dress.fock(self.eps, t1, shares, fock);
        Ok(())
    }

    /// On every GPU the slabs at t and `B_ov` up, `t2` up, `(ia|jb)` and u:
    /// [`start`](Sigma::start)'s second stage.
    fn integrals_up(&mut self, held: &mut Held<'_>) -> Status {
        let (c, t2) = (self.cut, self.t2);
        let (l2, at) = (c.l2(), up_at(&c));
        let (oo, vo, ov): (&[f64], &[f64], &[f64]) = (&self.work.oo, &self.work.vo, &self.work.ov);
        // u's permutes read the orbital counts alone; any grant's cut serves.
        let residual = ResidualPhase::new(c.q, c.o, c.v, usize::MAX)?;
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(self.gpus.iter_mut())
            .collect();
        fan_out(items, |(gpu, on)| {
            let mut h = home(&mut on.h_up)?;
            h.fill(0.0);
            h[at[UP_OO].0..][..at[UP_OO].1].copy_from_slice(oo);
            h[at[UP_VO].0..][..at[UP_VO].1].copy_from_slice(vo);
            h[at[UP_OV].0..][..at[UP_OV].1].copy_from_slice(ov);
            let up = gpu.stream().upload(&mut on.up, h)?;
            let mut h = home(&mut on.h_amps)?;
            h[..l2].copy_from_slice(t2);
            let amps = gpu.stream().upload(&mut on.t2, h)?;
            // (ia|jb) = B_ovᵀ B_ov, symmetric, laid out [i, a, j, b] in the
            // result's head, then permuted to [i, j, a, b].
            let (o, v) = (c.o, c.v);
            let (ovi, qi) = (blas_extent("o v", o * v)?, blas_extent("n_aux", c.q)?);
            let b_ov = part(&on.up, at[UP_OV].0, at[UP_OV].1);
            let mut s = part_mut(&mut on.out, 0, l2);
            gpu.gemm(
                OP_T, OP_N, ovi, ovi, qi, 1.0, &b_ov, qi, &b_ov, qi, 0.0, &mut s, ovi,
            )?;
            let iajb = Block::whole(&[o, v, o, v]).permuted(&[0, 2, 1, 3]);
            let g = (&mut on.g, &Block::whole(&[o, o, v, v]));
            permute(gpu, 1.0, (&s, &iajb), 0.0, g)?;
            residual.form_u(gpu, &on.t2, &mut on.u)?;
            let (h_up, h_amps) = turn_read!(up.join(amps)?)?;
            (on.h_up, on.h_amps) = (Some(h_up), Some(h_amps));
            Ok(())
        })?;
        Ok(())
    }

    /// On gpu0 Φ, down, and on every GPU F̃'s blocks with it, `F′ = F̃ ∓ Φ`,
    /// up: [`start`](Sigma::start)'s last stage.
    fn fock_up(&mut self, held: &mut Held<'_>) -> Status {
        let (c, p) = (self.cut, self.p);
        let gpu = held.gpu(GPU0);
        let (on, zero) = (&mut self.gpus[GPU0], &mut self.zero);
        {
            let (mut vv, mut oo) = split_at_mut(&mut zero.phi, c.v * c.v);
            let mut s = part_mut(&mut on.phases, 0, p.right.device_len());
            p.right.phi(gpu, &on.g, &on.t2, &mut vv, &mut oo, &mut s)?;
        }
        let down = gpu.stream().download(home(&mut zero.h_phi)?, &zero.phi)?;
        let phi = turn_read!(down)?;
        let (fock, phi_t): (&[f64], &[f64]) = (&self.work.fock, &phi);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(self.gpus.iter_mut())
            .collect();
        fan_out(items, |(gpu, on)| {
            let mut h = home(&mut on.h_up)?;
            fill_fock(&c, fock, phi_t, &mut h);
            let up = (gpu.stream()).upload(&mut part_mut(&mut on.up, 0, c.fock_len()), h)?;
            on.h_up = Some(turn_read!(up)?);
            Ok(())
        })?;
        self.zero.h_phi = Some(phi);
        Ok(())
    }

    /// σ = A R into `sigma` on gpu0 from `r` on gpu0, both `[R2, R1]` in
    /// the amplitudes' `[t2, t1]` layout, `o² v² + o v` doubles, R2 with
    /// the pair symmetry `R_ij^ab = R_ji^ba`: the module doc's turn, after
    /// [`start`](Sigma::start). Every element of `sigma` is written; `r`
    /// is read, and its host copy is the last host wait's.
    ///
    /// # Errors
    /// A phase's, a copy's or a sum's failure.
    #[debug_requires(
        eq!(r.len(), self.cut.column()) && eq!(sigma.len(), self.cut.column()),
        "R and σ are o² v² + o v"
    )]
    pub fn apply(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        r: &impl DeviceSlice<f64>,
        sigma: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (l2, column) = (self.cut.l2(), self.cut.column());
        let h_r = self.phi_along(held, r)?;
        let (r2, r1) = (&h_r[..l2], &h_r[l2..column]);
        self.dress_along(held, rings, r1, self.p.held)?;
        self.shares_along(held, rings, r2, sigma)?;
        self.sum(held, h_r, sigma)
    }

    /// On gpu0 R2 to its place, Φᴿ, and R and Φᴿ down; R's host copy back:
    /// [`apply`](Sigma::apply)'s first stage.
    fn phi_along(
        &mut self,
        held: &mut Held<'_>,
        r: &impl DeviceSlice<f64>,
    ) -> Result<PinnedScratch<'l, f64>> {
        let (c, p) = (self.cut, self.p);
        let stage = scope!("phi");
        let gpu = held.gpu(GPU0);
        let (on, zero) = (&mut self.gpus[GPU0], &mut self.zero);
        gpu.stream().copy_device(&mut on.r2, &part(r, 0, c.l2()))?;
        {
            let (mut vv, mut oo) = split_at_mut(&mut zero.phi, c.v * c.v);
            let mut s = part_mut(&mut on.phases, 0, p.right.device_len());
            p.right.phi(gpu, &on.g, &on.r2, &mut vv, &mut oo, &mut s)?;
        }
        let down = gpu.stream().download(home(&mut on.h_amps)?, r)?;
        let phi = gpu.stream().download(home(&mut zero.h_phi)?, &zero.phi)?;
        let (h_r, h_phi) = turn_read!(down.join(phi)?)?;
        zero.h_phi = Some(h_phi);
        stage.end([gpu.stream()])?;
        Ok(h_r)
    }

    /// The ladder's and the right phase's shares on every GPU, at `r2` on the
    /// host, gpu0's ladder share into `sigma`'s head: [`apply`](Sigma::apply)'s
    /// third stage.
    fn shares_along(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        r2: &[f64],
        sigma: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (c, p, n) = (self.cut, self.p, self.n);
        let Work {
            vv,
            oo_x,
            vo_x,
            vv_x,
            fock_x,
            slices,
            ..
        } = &mut *self.work;
        let (vv, vv_x, fock_x): (&[f64], &[f64], &[f64]) = (vv, vv_x, fock_x);
        let (oo_x, vo_x): (&[f64], &[f64]) = (oo_x, vo_x);
        let phi_r = (self.zero.h_phi.as_deref())
            .ok_or_else(|| Error::config("the eom sigma's Φᴿ is held by a copy"))?;
        let turn = Turn {
            cut: c,
            p,
            vv,
            vv_x,
        };
        let first = FirstOrder {
            fock_x,
            phi: phi_r,
            oo_x,
            vo_x,
        };
        let dealt = p.ladder.deal(n, slices);
        // gpu0's ladder share lands in σ's head.
        let mut lands = Some(part_mut(sigma, 0, c.l2()));
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(rings)
            .zip(self.gpus.iter_mut())
            .zip(dealt)
            .map(|(item, tasks)| {
                let to = if item.0.0.gpu() == GPU0 {
                    lands.take()
                } else {
                    None
                };
                (item, tasks, to)
            })
            .collect();
        fan_out(items, |(((gpu, its), on), tasks, to)| {
            let share = Share {
                k: gpu.gpu(),
                n_gpus: n,
                gpu,
                ring: its,
            };
            turn.sigma_on(&share, on, &first, r2, tasks, to)
        })?;
        Ok(())
    }

    /// On gpu0 the other GPUs' slices and rows placed by task, then σ, `h_r`
    /// R's host copy, whose pinned end the rows take: [`apply`](Sigma::apply)'s
    /// last stage.
    fn sum(
        &mut self,
        held: &mut Held<'_>,
        h_r: PinnedScratch<'l, f64>,
        sigma: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (c, p, n) = (self.cut, self.p, self.n);
        let (l2, column) = (c.l2(), c.column());
        let stage = scope!("sum");
        let gpu = held.gpu(GPU0);
        if n > 1 {
            // The other GPUs' rows into gpu0's pinned amplitudes' end, now
            // R's, read; its own from its stale result's end and never
            // placed.
            let mut rows = h_r;
            let shares: Option<Vec<&[f64]>> = (self.gpus.iter())
                .map(|on| on.h_out.as_deref().map(|h| &h[..column]))
                .collect();
            let shares = shares
                .ok_or_else(|| Error::config("the eom sigma's results are held by a copy"))?;
            p.right.gather(&shares, &mut rows[..column]);
            let on = &mut self.gpus[GPU0];
            let mut lands = home(&mut on.h_out)?;
            lands[..l2].copy_from_slice(&self.work.slices);
            let star = &mut self.zero.star;
            let lands = (gpu.stream()).upload(&mut part_mut(star, 0, l2), lands)?;
            let mut lad = part_mut(sigma, 0, l2);
            (p.ladder).gather_rest(gpu, n, &part(star, 0, l2), &mut lad)?;
            let rows = gpu.stream().upload(star, rows)?;
            p.right.gather_rest(gpu, n, star, &mut on.out)?;
            let (h_out, h_amps) = turn_read!(lands.join(rows)?)?;
            (on.h_out, on.h_amps) = (Some(h_out), Some(h_amps));
        } else {
            self.gpus[GPU0].h_amps = Some(h_r);
        }
        // σ2 exactly symmetric, its transpose through gpu0's landing, now
        // read.
        let star = &mut self.zero.star;
        p.right.sum(gpu, &self.gpus[GPU0].out, star, sigma)?;
        stage.end([gpu.stream()])
    }

    /// The first-order dress at t1 and `r1` on every GPU into the host
    /// slabs `oo_x`, `vo_x` and `vv_x`, its batches dealt, then F̃ˣ on the
    /// host: [`apply`](Sigma::apply)'s second stage. `on_device` puts
    /// `B̃ˣ_vv` onto every GPU instead where [held](Phases::held), as
    /// `apply` reads it; otherwise it stays in its host slab.
    ///
    /// # Errors
    /// A phase's or a copy's failure.
    pub(super) fn dress_along(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        r1: &[f64],
        on_device: bool,
    ) -> Status {
        let (p, n) = (self.p, self.n);
        let stage = scope!("first order");
        let Work {
            oo_x,
            vo_x,
            vv_x,
            shares_x,
            fock,
            fock_x,
            ..
        } = &mut *self.work;
        let dressed = Mutex::new(Dressed {
            oo: oo_x,
            vo: vo_x,
            ov: &mut [],
            vv: vv_x,
            shares: &mut shares_x[..p.dress.host_lens()[4]],
        });
        let (store, t1) = (self.store, self.t1);
        let in_place = on_device && n == 1;
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(rings)
            .zip(self.gpus.iter_mut())
            .collect();
        fan_out(items, |((gpu, its), on)| {
            let mut s = part_mut(&mut on.phases, 0, p.dress.device_len());
            let staging = home(&mut on.h_dress)?;
            let len = on.vv_x.len();
            let vv_x = in_place.then(|| part_mut(&mut on.vv_x, 0, len));
            let back = (p.dress).run_first_order_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring: its,
                },
                staging,
                Undressed { store, t1 },
                r1,
                &mut s,
                Ends {
                    host: &dressed,
                    vv: vv_x,
                },
            )?;
            on.h_dress = Some(back);
            Ok(())
        })?;
        let Dressed { shares, vv, .. } = dressed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if on_device && !in_place {
            let vv_x: &[f64] = vv;
            let items: Vec<_> = (held.all_gpus().into_iter())
                .zip(rings)
                .zip(self.gpus.iter_mut())
                .collect();
            fan_out(items, |((gpu, its), on)| {
                let staging = home(&mut on.h_dress)?;
                on.h_dress = Some((p.dress).upload_vv(gpu, its, staging, vv_x, &mut on.vv_x)?);
                Ok(())
            })?;
        }
        p.dress.first_order_fock(fock, r1, shares, fock_x);
        stage.end(held.all_gpus().iter().map(|gpu| gpu.stream()))
    }

    /// ξ into `xi` on gpu0, the amplitudes' residual Ω's tangent in its
    /// integrals at t (`docs/ccsd_hessian.md`, "The first-order
    /// quantities"), `[ξ2, ξ1]` in the amplitudes' `[t2, t1]` layout and
    /// ξ2 exactly symmetric, after [`start`](Sigma::start): `first_order`
    /// is `Bˣ`, the first-order store in the MO store's `[oo, vo, vv]`
    /// layouts, and `h_x` the first-order one-electron matrix in the MO
    /// basis, `n_mo × n_mo` row-major. Every element of `xi` is written.
    ///
    /// The turn is [`apply`](Sigma::apply)'s with R2 absent and every
    /// integral first order in turn: ξ's dress ([`Phases::xi`]) at t1
    /// along `Bˣ` on every GPU and `F̃ˣ` from `h_x` on the host; on every
    /// GPU `B̃ˣ_oo`, `B̃ˣ_vo` and the undressed `Bˣ_ov` up and `(ia|jb)ˣ`
    /// in R2's place; on gpu0 Φˣ from `(ia|jb)ˣ` and t2, and `F′ˣ = F̃ˣ ∓
    /// Φˣ` up on every GPU; the mixed ladder with t2 and
    /// [`omega::run_share`] on every GPU, every ladder slice and the other
    /// GPUs' rows down; and gpu0's sum, as σ's.
    ///
    /// # Errors
    /// A phase's, a copy's or a sum's failure.
    #[debug_requires(eq!(rings.len(), self.n), "a ring stream a GPU")]
    #[debug_requires(
        first_order.iter().zip(self.store).all(|(x, b)| x.len() == b.len()),
        "Bˣ is in the MO store's three layouts"
    )]
    #[debug_requires(
        eq!(h_x.len(), self.p.xi.phase().n_mo() * self.p.xi.phase().n_mo())
            && eq!(xi.len(), self.cut.column()),
        "h_x is n_mo × n_mo and ξ o² v² + o v"
    )]
    pub fn xi(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        first_order: [&[f64]; 3],
        h_x: &[f64],
        xi: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        self.dress_at_first_order(held, rings, first_order, h_x)?;
        let stage = scope!("integrals");
        self.integrals_x_up(held)?;
        self.fock_x_up(held)?;
        stage.end(held.all_gpus().iter().map(|gpu| gpu.stream()))?;
        self.shares_at_first_order(held, rings)?;
        self.sum_at_first_order(held, xi)
    }

    /// ξ's dress at t1 along `first_order`, `Bˣ`, on every GPU, `B̃ˣ_vv` onto
    /// every GPU where [held](Phases::held), then F̃ˣ from `h_x` on the host:
    /// [`xi`](Sigma::xi)'s first stage.
    fn dress_at_first_order(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        first_order: [&[f64]; 3],
        h_x: &[f64],
    ) -> Status {
        let (p, n) = (self.p, self.n);
        let dress = p.xi;
        let stage = scope!("first order");
        // Bˣ_ov into B_ov's slab, which the start has sent up.
        let Work {
            oo_x,
            vo_x,
            ov,
            vv_x,
            shares_x,
            fock,
            fock_x,
            ..
        } = &mut *self.work;
        let dressed = Mutex::new(Dressed {
            oo: oo_x,
            vo: vo_x,
            ov,
            vv: vv_x,
            shares: &mut shares_x[..dress.phase().host_lens()[4]],
        });
        let (store, t1) = (self.store, self.t1);
        let in_place = p.held && n == 1;
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(rings)
            .zip(self.gpus.iter_mut())
            .collect();
        fan_out(items, |((gpu, its), on)| {
            let mut s = part_mut(&mut on.phases, 0, dress.phase().device_len());
            let staging = home(&mut on.h_xi)?;
            let len = on.vv_x.len();
            let vv_x = in_place.then(|| part_mut(&mut on.vv_x, 0, len));
            let back = dress.run_share(
                Share {
                    k: gpu.gpu(),
                    n_gpus: n,
                    gpu,
                    ring: its,
                },
                staging,
                Undressed { store, t1 },
                Direction {
                    store: Some(first_order),
                    t1: None,
                },
                &mut s,
                Ends {
                    host: &dressed,
                    vv: vv_x,
                },
            )?;
            on.h_xi = Some(back);
            Ok(())
        })?;
        let Dressed { shares, vv, .. } = dressed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if p.held && !in_place {
            let vv_x: &[f64] = vv;
            let items: Vec<_> = (held.all_gpus().into_iter())
                .zip(rings)
                .zip(self.gpus.iter_mut())
                .collect();
            fan_out(items, |((gpu, its), on)| {
                let staging = home(&mut on.h_xi)?;
                let up = (dress.phase()).upload_vv(gpu, its, staging, vv_x, &mut on.vv_x)?;
                on.h_xi = Some(up);
                Ok(())
            })?;
        }
        dress.fock(fock, h_x, t1, None, shares, fock_x);
        stage.end(held.all_gpus().iter().map(|gpu| gpu.stream()))
    }

    /// On every GPU the first-order blocks up and `(ia|jb)ˣ` in R2's place:
    /// the first half of [`xi`](Sigma::xi)'s second stage.
    fn integrals_x_up(&mut self, held: &mut Held<'_>) -> Status {
        let c = self.cut;
        let (l2, at) = (c.l2(), up_at(&c));
        let (oo_x, vo_x, ov_x): (&[f64], &[f64], &[f64]) =
            (&self.work.oo_x, &self.work.vo_x, &self.work.ov);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(self.gpus.iter_mut())
            .collect();
        fan_out(items, |(gpu, on)| {
            let mut h = home(&mut on.h_up_x)?;
            h.fill(0.0);
            h[at[UP_OO].0..][..at[UP_OO].1].copy_from_slice(oo_x);
            h[at[UP_VO].0..][..at[UP_VO].1].copy_from_slice(vo_x);
            h[at[UP_OV].0..][..at[UP_OV].1].copy_from_slice(ov_x);
            let up = gpu.stream().upload(&mut on.up_x, h)?;
            // (ia|jb)ˣ = Bˣ_ovᵀ B_ov + B_ovᵀ Bˣ_ov, symmetric, laid out as
            // the start's (ia|jb), then permuted to [i, j, a, b].
            let (o, v) = (c.o, c.v);
            let (ovi, qi) = (blas_extent("o v", o * v)?, blas_extent("n_aux", c.q)?);
            let b_ov = part(&on.up, at[UP_OV].0, at[UP_OV].1);
            let x_ov = part(&on.up_x, at[UP_OV].0, at[UP_OV].1);
            let mut s = part_mut(&mut on.out, 0, l2);
            gpu.gemm(
                OP_T, OP_N, ovi, ovi, qi, 1.0, &x_ov, qi, &b_ov, qi, 0.0, &mut s, ovi,
            )?;
            gpu.gemm(
                OP_T, OP_N, ovi, ovi, qi, 1.0, &b_ov, qi, &x_ov, qi, 1.0, &mut s, ovi,
            )?;
            let iajb = Block::whole(&[o, v, o, v]).permuted(&[0, 2, 1, 3]);
            let g_x = (&mut on.r2, &Block::whole(&[o, o, v, v]));
            permute(gpu, 1.0, (&s, &iajb), 0.0, g_x)?;
            on.h_up_x = Some(turn_read!(up)?);
            Ok(())
        })?;
        Ok(())
    }

    /// On gpu0 Φˣ, down; then `F′ˣ = F̃ˣ ∓ Φˣ` up on every GPU: the second
    /// half of [`xi`](Sigma::xi)'s second stage.
    fn fock_x_up(&mut self, held: &mut Held<'_>) -> Status {
        let (c, p) = (self.cut, self.p);
        let gpu = held.gpu(GPU0);
        let (on, zero) = (&mut self.gpus[GPU0], &mut self.zero);
        {
            let (mut vv, mut oo) = split_at_mut(&mut zero.phi, c.v * c.v);
            let mut s = part_mut(&mut on.phases, 0, p.right.device_len());
            p.right.phi(gpu, &on.r2, &on.t2, &mut vv, &mut oo, &mut s)?;
        }
        let down = gpu.stream().download(home(&mut zero.h_phi)?, &zero.phi)?;
        let phi = turn_read!(down)?;
        let (fock_x, phi_x): (&[f64], &[f64]) = (&self.work.fock_x, &phi);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(self.gpus.iter_mut())
            .collect();
        fan_out(items, |(gpu, on)| {
            let mut h = home(&mut on.h_up_x)?;
            fill_fock(&c, fock_x, phi_x, &mut h);
            let up = (gpu.stream()).upload(&mut part_mut(&mut on.up_x, 0, c.fock_len()), h)?;
            on.h_up_x = Some(turn_read!(up)?);
            Ok(())
        })?;
        self.zero.h_phi = Some(phi);
        Ok(())
    }

    /// The mixed ladder with t2 and ξ's shares on every GPU, every ladder
    /// slice and the other GPUs' rows down: [`xi`](Sigma::xi)'s third stage.
    fn shares_at_first_order(&mut self, held: &mut Held<'_>, rings: &[&ForkStream]) -> Status {
        let (c, p, n) = (self.cut, self.p, self.n);
        let at = up_at(&c);
        let Work {
            vv, vv_x, slices, ..
        } = &mut *self.work;
        let (vv, vv_x): (&[f64], &[f64]) = (vv, vv_x);
        let dealt = p.ladder.deal(n, slices);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(rings)
            .zip(self.gpus.iter_mut())
            .zip(dealt)
            .collect();
        fan_out(items, |(((gpu, its), on), mut tasks)| {
            let (k, ring) = (gpu.gpu(), *its);
            let stage = scope!("ladder");
            let (d_vv, d_vv_x) = (b_vv(p.held, &on.vv, vv), b_vv(p.held, &on.vv_x, vv_x));
            let mut s = part_mut(&mut on.phases, 0, p.ladder.device_len());
            let Pinned { staging, landing } = (p.ladder).run_mixed_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring,
                },
                Pinned {
                    staging: home(&mut on.h_ladder)?,
                    landing: home(&mut on.h_landing)?,
                },
                [d_vv_x, d_vv],
                &on.t2,
                &mut s,
                &mut tasks,
            )?;
            (on.h_ladder, on.h_landing) = (Some(staging), Some(landing));
            stage.end([gpu.stream(), ring.stream()])?;
            let stage = scope!("right");
            let block = |i: usize| part(&on.up, at[i].0, at[i].1);
            let block_x = |i: usize| part(&on.up_x, at[i].0, at[i].1);
            let mut s = part_mut(&mut on.phases, 0, p.right.device_len());
            let staging = omega::run_share(
                &p.right,
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring,
                },
                home(&mut on.h_right)?,
                &omega::AlongIntegrals {
                    vv: [d_vv, d_vv_x],
                    t: Doubles {
                        t2: part(&on.t2, 0, on.t2.len()),
                        u: part(&on.u, 0, on.u.len()),
                    },
                    g: part(&on.g, 0, on.g.len()),
                    blocks: Blocks {
                        oo: block(UP_OO),
                        ov: block(UP_OV),
                        vo: block(UP_VO),
                    },
                    g_x: part(&on.r2, 0, on.r2.len()),
                    blocks_x: Blocks {
                        oo: block_x(UP_OO),
                        ov: block_x(UP_OV),
                        vo: block_x(UP_VO),
                    },
                    f_ov: block_x(UP_F_OV),
                    f_vo: block_x(UP_F_VO),
                    fp_oo: block_x(UP_F_OO),
                    fp_vv: block_x(UP_F_VV),
                },
                &mut s,
                &mut on.out,
            )?;
            on.h_right = Some(staging);
            stage.end([gpu.stream(), ring.stream()])?;
            // gpu0's rows stay where ξ is summed; the rest come down.
            if k > GPU0 {
                let stage = scope!("download");
                let down = gpu.stream().download(home(&mut on.h_out)?, &on.out)?;
                on.h_out = Some(turn_read!(down)?);
                stage.end([gpu.stream()])?;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// On gpu0 the other GPUs' rows placed by task, every ladder slice
    /// placed on the host and up into `xi`'s head, then ξ: [`xi`](Sigma::xi)'s
    /// last stage.
    fn sum_at_first_order(
        &mut self,
        held: &mut Held<'_>,
        xi: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (c, p, n) = (self.cut, self.p, self.n);
        let (l2, column) = (c.l2(), c.column());
        let stage = scope!("sum");
        let gpu = held.gpu(GPU0);
        if n > 1 {
            // The other GPUs' rows into gpu0's pinned amplitudes' end; its
            // own from its stale result's end, never placed.
            let mut rows = home(&mut self.gpus[GPU0].h_amps)?;
            let shares: Option<Vec<&[f64]>> = (self.gpus.iter())
                .map(|on| on.h_out.as_deref().map(|h| &h[..column]))
                .collect();
            let shares = shares
                .ok_or_else(|| Error::config("the eom sigma's results are held by a copy"))?;
            p.right.gather(&shares, &mut rows[..column]);
            let star = &mut self.zero.star;
            let rows = gpu.stream().upload(star, rows)?;
            let on = &mut self.gpus[GPU0];
            p.right.gather_rest(gpu, n, star, &mut on.out)?;
            on.h_amps = Some(turn_read!(rows)?);
        }
        let on = &mut self.gpus[GPU0];
        let mut lad = home(&mut on.h_out)?;
        p.ladder.gather(&self.work.slices, &mut lad[..l2]);
        let up = gpu.stream().upload(&mut part_mut(xi, 0, l2), lad)?;
        // ξ2 exactly symmetric, its transpose through gpu0's landing, now
        // read.
        p.right.sum(gpu, &on.out, &mut self.zero.star, xi)?;
        on.h_out = Some(turn_read!(up)?);
        stage.end([gpu.stream()])
    }
}

impl Turn<'_> {
    /// One GPU's share of σ: the first-order blocks `first` up, and `r2` on
    /// another GPU than gpu0; the ladder's share, into `to` on gpu0 and into
    /// `tasks` elsewhere; the right phase's rows; and on another GPU than
    /// gpu0 the rows down.
    fn sigma_on(
        &self,
        share: &Share<'_>,
        on: &mut OnGpu<'_>,
        first: &FirstOrder<'_>,
        r2: &[f64],
        mut tasks: Vec<&mut [f64]>,
        to: Option<PartMut<'_, f64>>,
    ) -> Status {
        let (gpu, k, c) = (share.gpu, share.k, &self.cut);
        let (l2, along) = (c.l2(), c.up_lens().0);
        let stage = scope!("upload");
        let mut h = home(&mut on.h_up_x)?;
        first.fill(c, &mut h);
        let up = (gpu.stream()).upload(&mut part_mut(&mut on.up_x, 0, along), h)?;
        let amps = if k > GPU0 {
            let mut h = home(&mut on.h_amps)?;
            h[..l2].copy_from_slice(r2);
            Some(gpu.stream().upload(&mut on.r2, h)?)
        } else {
            None
        };
        stage.end([gpu.stream()])?;
        self.ladder_on(share, on, &mut tasks, to)?;
        self.right_on(share, on)?;
        // gpu0's rows stay where σ is summed; the rest come down.
        let stage = scope!("download");
        let h_up = if k == GPU0 {
            turn_read!(up)?
        } else {
            let down = gpu
                .stream()
                .download(home(&mut on.h_out)?, &on.out)?
                .join(up)?;
            let (h_out, h_up) = match amps {
                Some(copy) => {
                    let (read, h_amps) = turn_read!(down.join(copy)?)?;
                    on.h_amps = Some(h_amps);
                    read
                }
                None => turn_read!(down)?,
            };
            on.h_out = Some(h_out);
            h_up
        };
        on.h_up_x = Some(h_up);
        stage.end([gpu.stream()])
    }

    /// The ladder's share of σ on one GPU, at R2 and t2: into `to` on gpu0,
    /// into `tasks` through the landing elsewhere.
    fn ladder_on(
        &self,
        share: &Share<'_>,
        on: &mut OnGpu<'_>,
        tasks: &mut Vec<&mut [f64]>,
        to: Option<PartMut<'_, f64>>,
    ) -> Status {
        let (gpu, ring, p) = (share.gpu, share.ring, &self.p);
        let (k, n) = (share.k, share.n_gpus);
        let stage = scope!("ladder");
        let d_vv = b_vv(p.held, &on.vv, self.vv);
        let d_vv_x = b_vv(p.held, &on.vv_x, self.vv_x);
        let slabs = [d_vv_x, d_vv];
        let mut s = part_mut(&mut on.phases, 0, p.ladder.device_len());
        let staging = home(&mut on.h_ladder)?;
        let x = RightDoubles {
            r2: &on.r2,
            t2: &on.t2,
        };
        let of = Share {
            k,
            n_gpus: n,
            gpu,
            ring,
        };
        on.h_ladder = Some(if let Some(mut sigma) = to {
            (p.ladder).run_sigma_share_into(of, staging, slabs, x, &mut s, &mut sigma)?
        } else {
            let pinned = Pinned {
                staging,
                landing: home(&mut on.h_landing)?,
            };
            let Pinned { staging, landing } =
                (p.ladder).run_sigma_share(of, pinned, slabs, x, &mut s, tasks)?;
            on.h_landing = Some(landing);
            staging
        });
        stage.end([gpu.stream(), ring.stream()])
    }

    /// The right phase's rows of σ on one GPU into its result.
    fn right_on(&self, share: &Share<'_>, on: &mut OnGpu<'_>) -> Status {
        let (gpu, ring, p) = (share.gpu, share.ring, &self.p);
        let at = up_at(&self.cut);
        let stage = scope!("right");
        let d_vv = b_vv(p.held, &on.vv, self.vv);
        let d_vv_x = b_vv(p.held, &on.vv_x, self.vv_x);
        let block = |i: usize| part(&on.up, at[i].0, at[i].1);
        let block_x = |i: usize| part(&on.up_x, at[i].0, at[i].1);
        let mut s = part_mut(&mut on.phases, 0, p.right.device_len());
        let staging = (p.right).run_share(
            *share,
            home(&mut on.h_right)?,
            &right::Sources {
                vv: [d_vv, d_vv_x],
                t: Doubles {
                    t2: part(&on.t2, 0, on.t2.len()),
                    u: part(&on.u, 0, on.u.len()),
                },
                g: part(&on.g, 0, on.g.len()),
                blocks: Blocks {
                    oo: block(UP_OO),
                    ov: block(UP_OV),
                    vo: block(UP_VO),
                },
                oo_x: block_x(UP_OO),
                vo_x: block_x(UP_VO),
                fx_ov: block_x(UP_F_OV),
                fx_vo: block_x(UP_F_VO),
                fpx_oo: block_x(UP_F_OO),
                fpx_vv: block_x(UP_F_VV),
            },
            right::AlongR2 {
                r2: part(&on.r2, 0, on.r2.len()),
                f_ov: block(UP_F_OV),
                fp_oo: block(UP_F_OO),
                fp_vv: block(UP_F_VV),
            },
            &mut s,
            &mut on.out,
        )?;
        on.h_right = Some(staging);
        stage.end([gpu.stream(), ring.stream()])
    }
}
