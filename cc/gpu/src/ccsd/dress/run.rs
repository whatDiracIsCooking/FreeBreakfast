//! Runs one GPU's share of the dress phase (`docs/ccsd.md`, "The dressing").
//!
//! [`DressPhase::run_share`] and, along a singles vector,
//! [`DressPhase::run_first_order_share`] (`docs/eom_ccsd.md`, "The
//! first-order dress"), over the one body the Hessian's first-order dress
//! shares; and a batch's part of the dressed Fock matrix.

use std::ops::DerefMut;
use std::sync::{Mutex, PoisonError};

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSliceMut, PartMut, Ring, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, permute};

use super::{DressPhase, Dressed};
use crate::ccsd::Share;
use crate::dress;

impl DressPhase {
    /// Enqueue one GPU's share of the phase on its GPU's stream and bring
    /// its results down into `to.host`: its batches are those `p ≡ k (mod
    /// n_gpus)` of the [`Share`]. The shares are independent, each
    /// enqueued from its GPU's thread.
    ///
    /// `from` is the MO store and `t1` ([`Undressed`]). `scratch` is
    /// [`device_len`](DressPhase::device_len) doubles and `staging`
    /// [`staging_len`](DressPhase::staging_len); neither's contents on
    /// entry are read, and the staging is handed back. `to.host`'s slices
    /// are [`host_lens`](DressPhase::host_lens) long, and only the share's
    /// batches' elements of them are written; with `to.vv`, the share's
    /// rows of `B̃_vv` stay on the device ([`Ends`]).
    ///
    /// The staging is a ring of one on the share's ring, a stream of its
    /// own, forked from the GPU's stream behind what last read the device end and
    /// joined back into it; the host waits on that one copy, never on the
    /// GPU's stream (`docs/gpu_layer.md`, "The runtime"), before it
    /// rewrites the buffer or reads what came down.
    ///
    /// # Errors
    /// An enqueue's or a contraction's failure, or a fault a wait on the
    /// staging's copy surfaces; the staging is then leaked, since a copy of
    /// it may still run.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(from.store[0].len(), self.n_aux * self.n_occ() * (self.n_occ() + 1) / 2)
            && eq!(from.store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(from.store[2].len(), self.n_aux * self.n_vir * (self.n_vir + 1) / 2),
        "the store's blocks are n_aux rows of the occupied triangle, the vir-occ block and the virtual triangle"
    )]
    #[debug_requires(eq!(from.t1.len(), self.n_act * self.n_vir), "t1 is n_act × n_vir")]
    #[debug_requires(
        eq!(self.device_len(), scratch.len()) && eq!(self.staging_len(), staging.len()),
        "the scratch and the staging are what the phase declared"
    )]
    #[debug_requires(
        to.vv.as_ref().is_none_or(|vv| vv.len() == self.host_lens()[3]),
        "a device B_vv is n_aux × n_vir × n_vir"
    )]
    pub fn run_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: Share<'_>,
        staging: H,
        from: Undressed<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        to: Ends<'_, '_, '_>,
    ) -> Result<H> {
        let walk = Self::walk(
            share.k,
            share.n_gpus,
            share.gpu,
            share.ring,
            from.store,
            from.t1,
        );
        self.run(&walk, staging, scratch, to.host, to.vv)
    }

    /// Enqueue one GPU's share of the first-order dress along the singles
    /// vector `r1` (`docs/eom_ccsd.md`, "The first-order dress") and bring
    /// its results down into `to.host`: [`run_share`](DressPhase::run_share)'s
    /// batches, deal, scratch, staging and ring, each batch dressed at
    /// `from.t1` as there and then carried to `B̃ˣ_Q = [B̃_Q, x]`, `x` the
    /// `n_mo × n_mo` matrix whose one block is `x_ai = R_i^a`. `r1` is
    /// `R_i^a` at `a + n_vir i` over the active occupied orbitals, as `t1`.
    ///
    /// `to.host`'s `oo`, `vo` and `vv` take `B̃ˣ`'s blocks in
    /// [`Dressed`]'s layouts; `B_ov` has none, and its `ov` is not read or
    /// written, and may be empty. Its `shares` takes each batch's share of
    /// `Σ_Q (2 J̃ˣ_Q B̃_Q − B̃_Q x B̃_Q)`, `J̃ˣ_Q = Σ_kc B_Q,kc R_k^c`, which
    /// [`first_order_fock`](DressPhase::first_order_fock) adds to
    /// `[F̃, x]`. With `to.vv`, the share's rows of `B̃ˣ_vv` are written
    /// there instead, as `run_share`'s of `B̃_vv` are.
    ///
    /// A batch's arithmetic: `Y_Q = B̃_Q x` over every row and the active
    /// columns, one gemm; `B̃ˣ_oo` is `Y`'s active rows and `B̃ˣ_vo` its
    /// virtual ones less `Σ_k R_k^a B̃_Q,ki`; `B̃ˣ_vv = −Σ_k R_k^a
    /// B_Q,kb`; the share's exchange is `Σ_Q Y_Q B̃_Q` over the active
    /// occupied orbitals. Every batch is one task's, so the slabs and the
    /// shares do not depend on the GPU count; the gemms' shapes follow the
    /// batch's width, so a different grant may round them otherwise.
    ///
    /// ```
    /// use fb_cc::ccsd::OrbitalCounts;
    /// use fb_cc::ccsd::dress::DressPhase;
    ///
    /// // B_ov has no first-order block: oo, vo and vv come down.
    /// let orbitals = OrbitalCounts {
    ///     n_frz: 1,
    ///     n_act: 4,
    ///     n_vir: 19,
    /// };
    /// let phase = DressPhase::new(116, orbitals, usize::MAX).unwrap();
    /// let [oo, vo, _, vv, shares] = phase.host_lens();
    /// assert_eq!((oo, vo, vv, shares), (116 * 16, 116 * 76, 116 * 361, 576));
    /// ```
    ///
    /// # Errors
    /// [`run_share`](DressPhase::run_share)'s.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(from.store[0].len(), self.n_aux * self.n_occ() * (self.n_occ() + 1) / 2)
            && eq!(from.store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(from.store[2].len(), self.n_aux * self.n_vir * (self.n_vir + 1) / 2),
        "the store's blocks are n_aux rows of the occupied triangle, the vir-occ block and the virtual triangle"
    )]
    #[debug_requires(
        eq!(from.t1.len(), self.n_act * self.n_vir) && eq!(r1.len(), self.n_act * self.n_vir),
        "t1 and r1 are n_act × n_vir"
    )]
    #[debug_requires(
        eq!(self.device_len(), scratch.len()) && eq!(self.staging_len(), staging.len()),
        "the scratch and the staging are what the phase declared"
    )]
    #[debug_requires(
        to.vv.as_ref().is_none_or(|vv| vv.len() == self.host_lens()[3]),
        "a device B_vv is n_aux × n_vir × n_vir"
    )]
    pub fn run_first_order_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: Share<'_>,
        staging: H,
        from: Undressed<'_>,
        r1: &[f64],
        scratch: &mut impl DeviceSliceMut<f64>,
        to: Ends<'_, '_, '_>,
    ) -> Result<H> {
        let mut walk = Self::walk(
            share.k,
            share.n_gpus,
            share.gpu,
            share.ring,
            from.store,
            from.t1,
        );
        walk.r1 = Some(r1);
        self.run(&walk, staging, scratch, to.host, to.vv)
    }

    /// One GPU's share `k` of `n_gpus` of the walk at `t1` over `store`, on
    /// `gpu`'s stream with the staging's copies on `ring`.
    ///
    /// The caller sets `first` and `r1` on what this returns to walk along
    /// a first-order store or a singles vector.
    pub(crate) fn walk<'a>(
        k: usize,
        n_gpus: usize,
        gpu: &'a GpuResources,
        ring: &'a ForkStream,
        store: [&'a [f64]; 3],
        t1: &'a [f64],
    ) -> Walk<'a> {
        Walk {
            k,
            n_gpus,
            gpu,
            ring,
            store,
            first: None,
            t1,
            r1: None,
        }
    }

    /// The body of [`run_share`](DressPhase::run_share).
    ///
    /// Along `walk.r1` it is the body of
    /// [`run_first_order_share`](DressPhase::run_first_order_share), and
    /// along a first-order store `walk.first`, with or without `r1`, of
    /// [`FirstOrderDress::run_share`](crate::ccsd::hessian::dress::FirstOrderDress::run_share),
    /// whose phase holds three stacks.
    pub(crate) fn run<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        walk: &Walk<'_>,
        staging: H,
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &Mutex<Dressed<'_>>,
        mut vv: Option<PartMut<'_, f64>>,
    ) -> Result<H> {
        // INVARIANT: only FirstOrderDress passes a first-order store, and
        // its phase is cut at three stacks.
        debug_assert!(walk.first.is_none() || self.stacks == 3);
        let (q, w) = (self.n_aux, self.width);
        let sq = self.n_mo() * self.n_mo();
        if (walk.k..self.batches())
            .step_by(walk.n_gpus)
            .next()
            .is_none()
        {
            return Ok(staging);
        }
        let (consts, rest) = split_at_mut(scratch, 3 * sq);
        let mut rest = rest;
        let (b, rest) = split_at_mut(&mut rest, w * sq);
        let mut rest = rest;
        let (bt, rest) = split_at_mut(&mut rest, w * sq);
        let mut rest = rest;
        let (btx, rest) = split_at_mut(&mut rest, (self.stacks - 2) * w * sq);
        let mut rest = rest;
        let (x, rest) = split_at_mut(&mut rest, sq);
        let mut rest = rest;
        let (g, rest) = split_at_mut(&mut rest, sq);
        let mut rest = rest;
        let (j, rest) = split_at_mut(&mut rest, w);
        let mut rest = rest;
        let active = self.n_act + self.n_vir;
        let (down, laid) = split_at_mut(&mut rest, w * active * active + sq);
        let mut s = Scratch {
            consts,
            b,
            bt,
            btx,
            x,
            g,
            j,
            down,
            laid,
        };

        let mut host = staging;
        self.constants(walk, &mut host);
        let mut staging = Ring::upload(walk.gpu.stream(), walk.ring, host, &mut s.consts, true)?;
        for p in (walk.k..self.batches()).step_by(walk.n_gpus) {
            let batch = Batch {
                p,
                q0: p * w,
                m: w.min(q - p * w),
            };
            let host = staging.home()?;
            let staging_up = self.dressed_rows(walk, walk.store, batch, host, &mut s, false)?;
            let staging_up = match walk.first {
                None => staging_up,
                Some(first) => {
                    let host = staging_up.home()?;
                    self.dressed_rows(walk, first, batch, host, &mut s, true)?
                }
            };
            let slabs = if let (None, None) = (walk.r1, walk.first) {
                let slabs = self.ground_slabs(walk.gpu, batch, &mut s, vv.as_mut())?;
                self.ground_share(walk.gpu, batch.m, &mut s, slabs.share_at)?;
                slabs
            } else {
                self.first_order(walk, batch, &mut s, vv.as_mut())?
            };
            let host = self.bring_down(walk, batch, staging_up, &slabs, &s.down, out)?;
            staging = Ring::Home(host);
        }
        staging.home()
    }

    /// The walk's constant matrices into `host`'s head, each `n_mo²`
    /// doubles: `1 + t`, a second by the walk's end, and the occupied
    /// projector.
    fn constants(&self, walk: &Walk<'_>, host: &mut [f64]) {
        let (f, o, v) = (self.n_frz, self.n_act, self.n_vir);
        let (n_occ, n) = (self.n_occ(), self.n_mo());
        let (sq, t1) = (n * n, walk.t1);
        // 1 + t, row-major n × n; then 1 − t and the occupied projector;
        // or, at first order, along r1 R at r1's layout, o × v, and x's
        // active columns, n × o, whose virtual rows are Rᵀ, and the
        // occupied projector.
        host[..3 * sq].fill(0.0);
        for p in 0..n {
            host[p * n + p] = 1.0;
        }
        for i in 0..o {
            for a in 0..v {
                host[(n_occ + a) * n + f + i] = t1[a + v * i];
            }
        }
        match (walk.r1, walk.first) {
            (None, None) => {
                for p in 0..n {
                    host[sq + p * n + p] = 1.0;
                }
                for i in 0..o {
                    for a in 0..v {
                        host[sq + (n_occ + a) * n + f + i] = -t1[a + v * i];
                    }
                }
                for p in 0..n_occ {
                    host[2 * sq + p * n + p] = 1.0;
                }
            }
            (r1, _) => {
                if let Some(r1) = r1 {
                    host[sq..][..o * v].copy_from_slice(r1);
                    for i in 0..o {
                        for a in 0..v {
                            host[sq + o * v + (n_occ + a) * o + i] = r1[a + v * i];
                        }
                    }
                }
                for p in 0..n_occ {
                    host[2 * sq + p * n + p] = 1.0;
                }
            }
        }
    }

    /// The batch's rows of `store` up from `host` and dressed: into
    /// `s.bt`, or with `first`, a first-order store's, into `s.btx`.
    ///
    /// The rows go up packed as the store holds them, into the head of
    /// the dressed rows' room, are unpacked into `B_Q,pq` at
    /// `r n² + p n + q` in `s.b`, and are dressed beside it by "The
    /// dressing"'s blocks, `t_j^b` read from `1 + t`'s virtual-by-active
    /// block. The upload is the staging's ring of one, as
    /// [`run_share`](DressPhase::run_share) states it.
    fn dressed_rows<'s, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        walk: &Walk<'s>,
        store: [&[f64]; 3],
        batch: Batch,
        mut host: H,
        s: &mut Scratch<'_>,
        first: bool,
    ) -> Result<Ring<'s, H>> {
        let (f, o, v) = (self.n_frz, self.n_act, self.n_vir);
        let (n_occ, n, m) = (self.n_occ(), self.n_mo(), batch.m);
        let gpu = walk.gpu;
        let dressed = if first { &mut s.btx } else { &mut s.bt };
        let packed = self.pack(store, batch.q0, m, &mut host);
        let staging_up = Ring::upload(
            gpu.stream(),
            walk.ring,
            host,
            &mut part_mut(dressed, 0, packed),
            true,
        )?;
        self.unpack_batch(gpu, m, &part(&*dressed, 0, packed), &mut s.b)?;
        let t = part(&s.consts, n_occ * n + f, (v.max(1) - 1) * n + o);
        dress(gpu, m, (f, o, v), (&t, n), &s.b, dressed)?;
        Ok(staging_up)
    }

    /// `B̃`'s four slabs of the batch laid in `s.down` in turn, `B̃_vv`'s
    /// rows into `vv` instead where it is given.
    fn ground_slabs(
        &self,
        gpu: &GpuResources,
        batch: Batch,
        s: &mut Scratch<'_>,
        mut vv: Option<&mut PartMut<'_, f64>>,
    ) -> Result<Slabs> {
        let (f, o, v) = (self.n_frz, self.n_act, self.n_vir);
        let (n_occ, n, q) = (self.n_occ(), self.n_mo(), self.n_aux);
        let (q0, m) = (batch.q0, batch.m);
        let dims = [m, n, n];
        // The four slabs' rows of the batch, aux-fastest: oo
        // (i, k, Q), vo (i, a, Q), ov (i, a, Q) undressed, vv
        // (a, c, Q).
        let lay = [
            (
                &s.bt,
                Block::of(&dims, &[0, f, f], &[m, o, o]).permuted(&[2, 1, 0]),
                o * o,
            ),
            (
                &s.bt,
                Block::of(&dims, &[0, n_occ, f], &[m, v, o]).permuted(&[2, 1, 0]),
                v * o,
            ),
            (
                &s.b,
                Block::of(&dims, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
                o * v,
            ),
            (
                &s.bt,
                Block::of(&dims, &[0, n_occ, n_occ], &[m, v, v]).permuted(&[1, 2, 0]),
                v * v,
            ),
        ];
        // B̃_vv's rows into the caller's device copy, where
        // given: the three host slabs alone come down.
        let mut pairs = [o * o, v * o, o * v, v * v];
        if let Some(vv) = vv.as_deref_mut() {
            let (from, block, _) = &lay[3];
            let to = Block::of(&[v, v, q], &[0, 0, q0], &[v, v, m]);
            permute(gpu, 1.0, (*from, block), 0.0, (vv, &to))?;
            pairs[3] = 0;
        }
        let mut at = 0;
        for (from, block, pairs) in &lay[..if vv.is_some() { 3 } else { 4 }] {
            let to = Block::whole(block.dims());
            permute(
                gpu,
                1.0,
                (*from, block),
                0.0,
                (&mut part_mut(&mut s.down, at, pairs * m), &to),
            )?;
            at += pairs * m;
        }
        Ok(Slabs {
            pairs,
            share_at: at,
        })
    }

    /// The batch's share `G̃ − 𝒯(G)` over its `m` rows into `s.down` at
    /// `at`.
    fn ground_share(
        &self,
        gpu: &GpuResources,
        m: usize,
        s: &mut Scratch<'_>,
        at: usize,
    ) -> Result<()> {
        let n = self.n_mo();
        let sq = n * n;
        let square = Block::whole(&[n, n]);
        let mut share_out = part_mut(&mut s.down, at, sq);
        // The share: −𝒯(G) over B, then G̃ over B̃ added.
        let one_plus = part(&s.consts, 0, sq);
        let one_minus = part(&s.consts, sq, sq);
        let projector = part(&s.consts, 2 * sq, sq);
        let room = Room {
            j: &mut s.j,
            out: &mut s.g,
            laid: &mut s.laid,
        };
        fock_part(gpu, self, m, &s.b, &projector, room)?;
        contract(
            gpu,
            1.0,
            "pr,rs->ps",
            (&s.g, &square),
            (&one_plus, &square),
            0.0,
            (&mut s.x, &square),
            &mut part_mut(&mut s.laid, 0, 0),
        )?;
        contract(
            gpu,
            -1.0,
            "pr,rs->ps",
            (&one_minus, &square),
            (&s.x, &square),
            0.0,
            (&mut share_out, &square),
            &mut part_mut(&mut s.laid, 0, 0),
        )?;
        // G̃ apart, then added: at t1 = 0 it is 𝒯(G) bitwise,
        // and the share is zero.
        let room = Room {
            j: &mut s.j,
            out: &mut s.x,
            laid: &mut s.laid,
        };
        fock_part(gpu, self, m, &s.bt, &projector, room)?;
        permute(gpu, 1.0, (&s.x, &square), 1.0, (&mut share_out, &square))
    }

    /// A first-order batch's slabs and share laid in `s.down`, along the
    /// walk's first-order store, its singles vector or both, `B̃ˣ_vv`'s
    /// rows into `vv` instead where it is given.
    fn first_order(
        &self,
        walk: &Walk<'_>,
        batch: Batch,
        s: &mut Scratch<'_>,
        vv: Option<&mut PartMut<'_, f64>>,
    ) -> Result<Slabs> {
        let (o, v, q) = (self.n_act, self.n_vir, self.n_aux);
        let sq = self.n_mo() * self.n_mo();
        let (gpu, q0, m) = (walk.gpu, batch.q0, batch.m);
        let along_store = walk.first.is_some();
        let (oo, vo) = (m * o * o, m * v * o);
        let ov = if along_store { m * o * v } else { 0 };
        // The slabs in `down`: oo, vo, ov along B^x alone, vv
        // where it comes down, then the share; a device vv
        // past the share, up into the caller's copy at the end.
        let on_device = vv.is_some();
        let at = oo + vo + ov + if on_device { 0 } else { m * v * v };
        let vv_at = if on_device { at + sq } else { oo + vo + ov };
        let slabs = Slabs {
            pairs: [
                o * o,
                v * o,
                if along_store { o * v } else { 0 },
                if on_device { 0 } else { v * v },
            ],
            share_at: at,
        };
        // Along t1^x, onto what B^x wrote, or in its place.
        let beta = if along_store { 1.0 } else { 0.0 };
        if along_store {
            self.store_slabs(gpu, batch, s, vv_at)?;
            self.store_share(gpu, m, s, at)?;
        }
        if walk.r1.is_some() {
            self.singles_slabs(gpu, batch, s, vv_at, beta)?;
            self.singles_share(gpu, m, s, at, beta)?;
        }
        if let Some(vv) = vv {
            let into = Block::whole(&[v, v, m]);
            let to = Block::of(&[v, v, q], &[0, 0, q0], &[v, v, m]);
            permute(
                gpu,
                1.0,
                (&part(&s.down, vv_at, m * v * v), &into),
                0.0,
                (vv, &to),
            )?;
        }
        Ok(slabs)
    }

    /// `𝒯(B^x)`'s four slabs of the batch into `s.down`, oo, vo and ov in
    /// turn and vv at `vv_at`.
    fn store_slabs(
        &self,
        gpu: &GpuResources,
        batch: Batch,
        s: &mut Scratch<'_>,
        vv_at: usize,
    ) -> Result<()> {
        let (f, o, v) = (self.n_frz, self.n_act, self.n_vir);
        let (n_occ, n, m) = (self.n_occ(), self.n_mo(), batch.m);
        let (oo, vo, ov) = (m * o * o, m * v * o, m * o * v);
        let dims = [m, n, n];
        // 𝒯(B^x)'s four blocks, its ov block undressed, as
        // run_share lays B̃'s.
        for (from, at, len) in [
            (
                Block::of(&dims, &[0, f, f], &[m, o, o]).permuted(&[2, 1, 0]),
                0,
                oo,
            ),
            (
                Block::of(&dims, &[0, n_occ, f], &[m, v, o]).permuted(&[2, 1, 0]),
                oo,
                vo,
            ),
            (
                Block::of(&dims, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
                oo + vo,
                ov,
            ),
            (
                Block::of(&dims, &[0, n_occ, n_occ], &[m, v, v]).permuted(&[1, 2, 0]),
                vv_at,
                m * v * v,
            ),
        ] {
            let to = Block::whole(from.dims());
            permute(
                gpu,
                1.0,
                (&s.btx, &from),
                0.0,
                (&mut part_mut(&mut s.down, at, len), &to),
            )?;
        }
        Ok(())
    }

    /// The batch's share along `B^x` over its `m` rows into `s.down` at
    /// `at`.
    fn store_share(
        &self,
        gpu: &GpuResources,
        m: usize,
        s: &mut Scratch<'_>,
        at: usize,
    ) -> Result<()> {
        let (n_occ, n) = (self.n_occ(), self.n_mo());
        let (sq, dims) = (n * n, [m, n, n]);
        let (square, whole, sums) = (
            Block::whole(&[n, n]),
            Block::whole(&dims),
            Block::whole(&[m]),
        );
        let projector = part(&s.consts, 2 * sq, sq);
        // The share along B^x: 2 Σ_Q (J̃_Q 𝒯(B^x)_Q +
        // J̃^x_Q B̃_Q) − Σ_Q (𝒯(B^x)_Q O B̃_Q + B̃_Q O
        // 𝒯(B^x)_Q).
        let mut share_out = part_mut(&mut s.down, at, sq);
        for (traced, scaled, beta) in [(&s.bt, &s.btx, 0.0), (&s.btx, &s.bt, 1.0)] {
            contract(
                gpu,
                1.0,
                "Qrs,rs->Q",
                (traced, &whole),
                (&projector, &square),
                0.0,
                (&mut s.j, &sums),
                &mut part_mut(&mut s.laid, 0, 0),
            )?;
            contract(
                gpu,
                2.0,
                "Q,Qpq->pq",
                (&s.j, &sums),
                (scaled, &whole),
                beta,
                (&mut share_out, &square),
                &mut part_mut(&mut s.laid, 0, 0),
            )?;
        }
        let left = Block::of(&dims, &[0, 0, 0], &[m, n, n_occ]);
        let right = Block::of(&dims, &[0, 0, 0], &[m, n_occ, n]);
        for (a, c) in [(&s.btx, &s.bt), (&s.bt, &s.btx)] {
            contract(
                gpu,
                -1.0,
                "Qpo,Qoq->pq",
                (a, &left),
                (c, &right),
                1.0,
                (&mut share_out, &square),
                &mut s.laid,
            )?;
        }
        Ok(())
    }

    /// `B̃ˣ`'s oo, vo and vv slabs of the batch along the singles vector
    /// into `s.down`, scaled onto what is there by `beta`, vv at `vv_at`;
    /// `Y` is left in `s.b`.
    fn singles_slabs(
        &self,
        gpu: &GpuResources,
        batch: Batch,
        s: &mut Scratch<'_>,
        vv_at: usize,
        beta: f64,
    ) -> Result<()> {
        let (f, o, v) = (self.n_frz, self.n_act, self.n_vir);
        let (n_occ, n, m) = (self.n_occ(), self.n_mo(), batch.m);
        let (sq, dims) = (n * n, [m, n, n]);
        let (oo, vo) = (m * o * o, m * v * o);
        let r = part(&s.consts, sq, o * v);
        let columns = part(&s.consts, sq + o * v, n * o);
        let rows = Block::whole(&[m, n, o]);
        // Y_Q,pj = Σ_b B̃_Q,pb R_j^b over every row p, into
        // the undressed rows' room, which no more is read.
        contract(
            gpu,
            1.0,
            "Qpr,rj->Qpj",
            (&s.bt, &Block::whole(&dims)),
            (&columns, &Block::whole(&[n, o])),
            0.0,
            (&mut s.b, &rows),
            &mut part_mut(&mut s.laid, 0, 0),
        )?;
        // B̃ˣ_oo = Y's active rows; B̃ˣ_vo = Y's virtual
        // rows less Σ_k R_k^a B̃_Q,ki.
        for (at, len, from) in [
            (0, oo, Block::of(&[m, n, o], &[0, f, 0], &[m, o, o])),
            (oo, vo, Block::of(&[m, n, o], &[0, n_occ, 0], &[m, v, o])),
        ] {
            let from = from.permuted(&[2, 1, 0]);
            let to = Block::whole(from.dims());
            permute(
                gpu,
                1.0,
                (&s.b, &from),
                beta,
                (&mut part_mut(&mut s.down, at, len), &to),
            )?;
        }
        contract(
            gpu,
            -1.0,
            "ka,Qki->iaQ",
            (&r, &Block::whole(&[o, v])),
            (&s.bt, &Block::of(&dims, &[0, f, f], &[m, o, o])),
            1.0,
            (
                &mut part_mut(&mut s.down, oo, vo),
                &Block::whole(&[o, v, m]),
            ),
            &mut s.laid,
        )?;
        // B̃ˣ_vv = −Σ_k R_k^a B_Q,kb, B_ov undressed in B̃.
        contract(
            gpu,
            -1.0,
            "ak,kbQ->abQ",
            (&columns, &Block::of(&[n, o], &[n_occ, 0], &[v, o])),
            (
                &s.bt,
                &Block::of(&dims, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
            ),
            beta,
            (
                &mut part_mut(&mut s.down, vv_at, m * v * v),
                &Block::whole(&[v, v, m]),
            ),
            &mut s.laid,
        )
    }

    /// The batch's share along the singles vector over its `m` rows into
    /// `s.down` at `at`, scaled onto what is there by `beta`, from the `Y`
    /// that [`singles_slabs`](DressPhase::singles_slabs) left in `s.b`.
    fn singles_share(
        &self,
        gpu: &GpuResources,
        m: usize,
        s: &mut Scratch<'_>,
        at: usize,
        beta: f64,
    ) -> Result<()> {
        let (f, o, v) = (self.n_frz, self.n_act, self.n_vir);
        let (n_occ, n) = (self.n_occ(), self.n_mo());
        let (sq, dims) = (n * n, [m, n, n]);
        let (square, whole, sums) = (
            Block::whole(&[n, n]),
            Block::whole(&dims),
            Block::whole(&[m]),
        );
        let r = part(&s.consts, sq, o * v);
        let rows = Block::whole(&[m, n, o]);
        // The share: 2 Σ_Q J̃ˣ_Q B̃_Q, J̃ˣ_Q = Σ_kc B_Q,kc
        // R_k^c, less Σ_Q Σ_j Y_Q,pj B̃_Q,jq.
        let mut share_out = part_mut(&mut s.down, at, sq);
        contract(
            gpu,
            1.0,
            "Qkc,kc->Q",
            (&s.bt, &Block::of(&dims, &[0, f, n_occ], &[m, o, v])),
            (&r, &Block::whole(&[o, v])),
            0.0,
            (&mut s.j, &sums),
            &mut s.laid,
        )?;
        contract(
            gpu,
            2.0,
            "Q,Qpq->pq",
            (&s.j, &sums),
            (&s.bt, &whole),
            beta,
            (&mut share_out, &square),
            &mut part_mut(&mut s.laid, 0, 0),
        )?;
        contract(
            gpu,
            -1.0,
            "Qpj,Qjq->pq",
            (&s.b, &rows),
            (&s.bt, &Block::of(&dims, &[0, f, 0], &[m, o, n])),
            1.0,
            (&mut share_out, &square),
            &mut s.laid,
        )
    }

    /// The batch's slabs and share down from `down` and into `out`'s
    /// ends, and the staging handed back.
    ///
    /// The download is the staging's ring of one, as
    /// [`run_share`](DressPhase::run_share) states it: the host waits on
    /// the upload that last used the staging, then on this copy alone.
    fn bring_down<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        walk: &Walk<'_>,
        batch: Batch,
        staging_up: Ring<'_, H>,
        slabs: &Slabs,
        down: &impl DeviceSlice<f64>,
        out: &Mutex<Dressed<'_>>,
    ) -> Result<H> {
        let (q, sq) = (self.n_aux, self.n_mo() * self.n_mo());
        let Batch { p, q0, m } = batch;
        // Down, then into the host's ends.
        let host = staging_up.home()?;
        let copy = Ring::download(
            walk.gpu.stream(),
            walk.ring,
            host,
            &part(down, 0, slabs.share_at + sq),
        )?;
        let host = copy.home()?;
        let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
        let Dressed {
            oo,
            vo,
            ov,
            vv,
            shares,
        } = &mut *out;
        let ends = [&mut **oo, &mut **vo, &mut **ov, &mut **vv];
        let mut from = 0;
        for (end, pairs) in ends.into_iter().zip(slabs.pairs) {
            for pair in 0..pairs {
                end[q0 + q * pair..][..m].copy_from_slice(&host[from + m * pair..][..m]);
            }
            from += pairs * m;
        }
        shares[p * sq..][..sq].copy_from_slice(&host[from..][..sq]);
        drop(out);
        Ok(host)
    }
}

/// What a share of the dress reads on the host.
#[derive(Clone, Copy, Debug)]
pub struct Undressed<'a> {
    /// The MO store's three blocks (`docs/memory.md`, "The MO store").
    ///
    /// `(ij|Q)`, `(ai|Q)` and `(ab|Q)` over every occupied and every
    /// virtual orbital, row `Q` of each contiguous: the triangles' `(p,
    /// q)`, `p ≥ q`, at `p (p + 1) / 2 + q` and `(ai|Q)`'s at `a + n_vir i`.
    pub store: [&'a [f64]; 3],
    /// `t_i^a` at `a + n_vir i` over the active occupied orbitals.
    pub t1: &'a [f64],
}

/// Where a share of the dress leaves its results.
pub struct Ends<'a, 'd, 'p> {
    /// The host's ends, locked only while a batch's results are copied in.
    pub host: &'a Mutex<Dressed<'d>>,
    /// The caller's `B̃_vv` on this GPU, in [`Dressed::vv`]'s layout.
    ///
    /// With it the share's rows of `B̃_vv` are written there and stay on
    /// the device: the host's `vv` is not read or written, and may be empty.
    pub vv: Option<PartMut<'p, f64>>,
}

/// What one GPU's share of the walk reads.
pub(crate) struct Walk<'a> {
    /// The GPU's index among those the phase is dealt over.
    k: usize,
    /// How many GPUs the phase is dealt over.
    n_gpus: usize,
    /// The GPU the share is enqueued on.
    gpu: &'a GpuResources,
    /// The stream the staging's copies run on.
    ring: &'a ForkStream,
    /// The MO store's three blocks.
    store: [&'a [f64]; 3],
    /// A first-order store's three blocks, in `store`'s layout.
    pub(crate) first: Option<[&'a [f64]; 3]>,
    /// `t_i^a` at `a + n_vir i`.
    t1: &'a [f64],
    /// A singles vector the walk runs along, in `t1`'s layout.
    pub(crate) r1: Option<&'a [f64]>,
}

/// One batch of the walk.
#[derive(Clone, Copy)]
struct Batch {
    /// The batch's index in the phase.
    p: usize,
    /// Its first aux row.
    q0: usize,
    /// Its rows.
    m: usize,
}

/// The device scratch of a share's walk, cut in the order
/// [`device_len`](DressPhase::device_len) counts it.
struct Scratch<'a> {
    /// The three constant matrices, `n_mo²` each.
    consts: PartMut<'a, f64>,
    /// The batch's undressed rows, `B_Q,pq` at `r n² + p n + q`.
    b: PartMut<'a, f64>,
    /// The batch's dressed rows, in `b`'s layout.
    bt: PartMut<'a, f64>,
    /// The batch's dressed first-order rows, in `b`'s layout.
    btx: PartMut<'a, f64>,
    /// An `n_mo × n_mo` intermediate.
    x: PartMut<'a, f64>,
    /// `G`, `n_mo × n_mo`.
    g: PartMut<'a, f64>,
    /// The batch's Coulomb sums, one a row.
    j: PartMut<'a, f64>,
    /// The slabs that come down and the share after them.
    down: PartMut<'a, f64>,
    /// The contractions' scratch.
    laid: PartMut<'a, f64>,
}

/// What a batch laid in the scratch's `down`.
struct Slabs {
    /// The pairs of each slab that comes down, in [`Dressed`]'s order
    /// oo, vo, ov, vv, laid in turn `m` doubles a pair; none for a slab
    /// that does not come down.
    pairs: [usize; 4],
    /// Where the share lies, past the slabs.
    share_at: usize,
}

/// The device room [`fock_part`] writes.
struct Room<'a, 'b> {
    /// The Coulomb sums, one a row.
    j: &'a mut PartMut<'b, f64>,
    /// `G`, `n_mo × n_mo`.
    out: &'a mut PartMut<'b, f64>,
    /// The contractions' scratch.
    laid: &'a mut PartMut<'b, f64>,
}

/// `G = Σ_Q [2 B_Q J_Q − B_Q,po′ B_Q,o′q]` over the batch's `m` rows of
/// `rows` into `room.out`, `J_Q = Σ_o′ B_Q,o′o′` by the occupied projector.
fn fock_part(
    gpu: &GpuResources,
    phase: &DressPhase,
    m: usize,
    rows: &impl DeviceSlice<f64>,
    projector: &impl DeviceSlice<f64>,
    room: Room<'_, '_>,
) -> Result<()> {
    let Room { j, out, laid } = room;
    let (n, n_occ) = (phase.n_mo(), phase.n_occ());
    let (whole, square) = (Block::whole(&[m, n, n]), Block::whole(&[n, n]));
    let sums = Block::whole(&[m]);
    let none = &mut part_mut(laid, 0, 0);
    contract(
        gpu,
        1.0,
        "Qrs,rs->Q",
        (rows, &whole),
        (projector, &square),
        0.0,
        (&mut *j, &sums),
        none,
    )?;
    contract(
        gpu,
        2.0,
        "Q,Qpq->pq",
        (&*j, &sums),
        (rows, &whole),
        0.0,
        (&mut *out, &square),
        none,
    )?;
    let left = Block::of(&[m, n, n], &[0, 0, 0], &[m, n, n_occ]);
    let right = Block::of(&[m, n, n], &[0, 0, 0], &[m, n_occ, n]);
    contract(
        gpu,
        -1.0,
        "Qpo,Qoq->pq",
        (rows, &left),
        (rows, &right),
        1.0,
        (out, &square),
        laid,
    )
}
