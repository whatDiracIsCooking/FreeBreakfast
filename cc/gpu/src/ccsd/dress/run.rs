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
use crate::dress;

impl DressPhase {
    /// Enqueue one GPU's share of the phase on `gpu`'s stream and bring
    /// its results down into `out`: `share` is `(k, n)`, GPU `k` of the
    /// `n` the phase is dealt over, its batches those `p ≡ k (mod n)`. One
    /// GPU's run is the share `(0, 1)`. The shares are independent, each
    /// enqueued from its GPU's thread; `out` is locked only while a
    /// batch's results are copied into it.
    ///
    /// `store` is the MO store's three blocks (`docs/memory.md`, "The MO
    /// store"), `(ij|Q)`, `(ai|Q)` and `(ab|Q)` over every occupied and
    /// every virtual orbital, row `Q` of each contiguous: the triangles'
    /// `(p, q)`, `p ≥ q`, at `p (p + 1) / 2 + q` and `(ai|Q)`'s at
    /// `a + n_vir i`. `t1` is `t_i^a` at `a + n_vir i` over the active
    /// occupied orbitals. `scratch` is [`device_len`](DressPhase::device_len)
    /// doubles and `staging` [`staging_len`](DressPhase::staging_len);
    /// neither's contents on entry are read, and the staging is handed
    /// back. `out`'s slices are [`host_lens`](DressPhase::host_lens) long,
    /// and only the share's batches' elements of them are written. With
    /// `vv`, the caller's `B̃_vv` on this GPU in `out.vv`'s layout, the
    /// share's rows of `B̃_vv` are written there instead and stay on the
    /// device: `out.vv` is not read or written, and may be empty.
    ///
    /// The staging is a ring of one on `ring`, a stream of its own, forked
    /// from the GPU's stream behind what last read the device end and
    /// joined back into it; the host waits on that one copy, never on the
    /// GPU's stream (`docs/gpu_layer.md`, "The runtime"), before it
    /// rewrites the buffer or reads what came down.
    ///
    /// # Errors
    /// An enqueue's or a contraction's failure, or a fault a wait on the
    /// staging's copy surfaces; the staging is then leaked, since a copy of
    /// it may still run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * self.n_occ() * (self.n_occ() + 1) / 2)
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * self.n_vir * (self.n_vir + 1) / 2),
        "the store's blocks are n_aux rows of the occupied triangle, the vir-occ block and the virtual triangle"
    )]
    #[debug_requires(eq!(t1.len(), self.n_act * self.n_vir), "t1 is n_act × n_vir")]
    #[debug_requires(
        eq!(self.device_len(), scratch.len()) && eq!(self.staging_len(), staging.len()),
        "the scratch and the staging are what the phase declared"
    )]
    #[debug_requires(
        vv.as_ref().is_none_or(|vv| vv.len() == self.host_lens()[3]),
        "a device B_vv is n_aux × n_vir × n_vir"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        store: [&[f64]; 3],
        t1: &[f64],
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &Mutex<Dressed<'_>>,
        vv: Option<PartMut<'_, f64>>,
    ) -> Result<H> {
        self.run(
            share,
            gpu,
            ring,
            staging,
            (store, None),
            (t1, None),
            scratch,
            out,
            vv,
        )
    }

    /// Enqueue one GPU's share of the first-order dress along the singles
    /// vector `r1` (`docs/eom_ccsd.md`, "The first-order dress") and bring
    /// its results down into `out`: [`run_share`](DressPhase::run_share)'s
    /// batches, deal, scratch, staging and ring, each batch dressed at
    /// `t1` as there and then carried to `B̃ˣ_Q = [B̃_Q, x]`, `x` the
    /// `n_mo × n_mo` matrix whose one block is `x_ai = R_i^a`. `r1` is
    /// `R_i^a` at `a + n_vir i` over the active occupied orbitals, as `t1`.
    ///
    /// `out.oo`, `out.vo` and `out.vv` take `B̃ˣ`'s blocks in
    /// [`Dressed`]'s layouts; `B_ov` has none, and `out.ov` is not read or
    /// written, and may be empty. `out.shares` takes each batch's share of
    /// `Σ_Q (2 J̃ˣ_Q B̃_Q − B̃_Q x B̃_Q)`, `J̃ˣ_Q = Σ_kc B_Q,kc R_k^c`, which
    /// [`first_order_fock`](DressPhase::first_order_fock) adds to
    /// `[F̃, x]`. With `vv`, the share's rows of `B̃ˣ_vv` are written there
    /// instead, as `run_share`'s of `B̃_vv` are.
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
    /// use fb_cc::ccsd::dress::DressPhase;
    ///
    /// // B_ov has no first-order block: oo, vo and vv come down.
    /// let phase = DressPhase::new(116, (1, 4, 19), usize::MAX).unwrap();
    /// let [oo, vo, _, vv, shares] = phase.host_lens();
    /// assert_eq!((oo, vo, vv, shares), (116 * 16, 116 * 76, 116 * 361, 576));
    /// ```
    ///
    /// # Errors
    /// [`run_share`](DressPhase::run_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * self.n_occ() * (self.n_occ() + 1) / 2)
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * self.n_vir * (self.n_vir + 1) / 2),
        "the store's blocks are n_aux rows of the occupied triangle, the vir-occ block and the virtual triangle"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir) && eq!(r1.len(), self.n_act * self.n_vir),
        "t1 and r1 are n_act × n_vir"
    )]
    #[debug_requires(
        eq!(self.device_len(), scratch.len()) && eq!(self.staging_len(), staging.len()),
        "the scratch and the staging are what the phase declared"
    )]
    #[debug_requires(
        vv.as_ref().is_none_or(|vv| vv.len() == self.host_lens()[3]),
        "a device B_vv is n_aux × n_vir × n_vir"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_first_order_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        store: [&[f64]; 3],
        (t1, r1): (&[f64], &[f64]),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &Mutex<Dressed<'_>>,
        vv: Option<PartMut<'_, f64>>,
    ) -> Result<H> {
        self.run(
            share,
            gpu,
            ring,
            staging,
            (store, None),
            (t1, Some(r1)),
            scratch,
            out,
            vv,
        )
    }

    /// The body of [`run_share`](DressPhase::run_share); along `r1`, of
    /// [`run_first_order_share`](DressPhase::run_first_order_share); and
    /// along a first-order store `first`, with or without `r1`, of
    /// [`FirstOrderDress::run_share`](super::hessian::dress::FirstOrderDress::run_share),
    /// whose phase holds three stacks.
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    #[expect(clippy::too_many_lines, reason = "one batch's walk, three ends")]
    pub(crate) fn run<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        (store, first): ([&[f64]; 3], Option<[&[f64]; 3]>),
        (t1, r1): (&[f64], Option<&[f64]>),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &Mutex<Dressed<'_>>,
        mut vv: Option<PartMut<'_, f64>>,
    ) -> Result<H> {
        // INVARIANT: only FirstOrderDress passes a first-order store, and
        // its phase is cut at three stacks.
        debug_assert!(first.is_none() || self.stacks == 3);
        let (k, n_gpus) = share;
        let (q, w) = (self.n_aux, self.width);
        let (f, o, v, n_occ, n) = (
            self.n_frz,
            self.n_act,
            self.n_vir,
            self.n_occ(),
            self.n_mo(),
        );
        let sq = n * n;
        if (k..self.batches()).step_by(n_gpus).next().is_none() {
            return Ok(staging);
        }
        let (mut consts, rest) = split_at_mut(scratch, 3 * sq);
        let mut rest = rest;
        let (mut b, rest) = split_at_mut(&mut rest, w * sq);
        let mut rest = rest;
        let (mut bt, rest) = split_at_mut(&mut rest, w * sq);
        let mut rest = rest;
        let (mut btx, rest) = split_at_mut(&mut rest, (self.stacks - 2) * w * sq);
        let mut rest = rest;
        let (mut x, rest) = split_at_mut(&mut rest, sq);
        let mut rest = rest;
        let (mut g, rest) = split_at_mut(&mut rest, sq);
        let mut rest = rest;
        let (mut j, rest) = split_at_mut(&mut rest, w);
        let mut rest = rest;
        let active = o + v;
        let (mut down, mut laid) = split_at_mut(&mut rest, w * active * active + sq);

        // 1 + t, row-major n × n; then 1 − t and the occupied projector;
        // or, at first order, along r1 R at r1's layout, o × v, and x's
        // active columns, n × o, whose virtual rows are Rᵀ, and the
        // occupied projector.
        let mut host = staging;
        host[..3 * sq].fill(0.0);
        for p in 0..n {
            host[p * n + p] = 1.0;
        }
        for i in 0..o {
            for a in 0..v {
                host[(n_occ + a) * n + f + i] = t1[a + v * i];
            }
        }
        match (r1, first) {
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
        let mut staging = Ring::upload(gpu.stream(), ring, host, &mut consts, true)?;
        let square = Block::whole(&[n, n]);

        for p in (k..self.batches()).step_by(n_gpus) {
            let (q0, m) = (p * w, w.min(q - p * w));
            // The batch's rows of the store, packed as it holds them, up
            // into the head of the dressed rows' scratch, then unpacked
            // into B_Q,pq at r n² + p n + q and dressed beside it.
            let mut host = staging.home()?;
            let packed = self.pack(store, q0, m, &mut host);
            let staging_up = Ring::upload(
                gpu.stream(),
                ring,
                host,
                &mut part_mut(&mut bt, 0, packed),
                true,
            )?;
            self.unpack_batch(gpu, m, &part(&bt, 0, packed), &mut b)?;
            // B̃ by "The dressing"'s blocks, t_j^b read from 1 + t's
            // virtual-by-active block.
            let t = part(&consts, n_occ * n + f, (v.max(1) - 1) * n + o);
            dress(gpu, m, (f, o, v), (&t, n), &b, &mut bt)?;
            // Along a first-order store, its batch's rows up behind B's
            // into the head of their dressed rows' room, unpacked into the
            // undressed rows' and dressed by the same blocks.
            let staging_up = match first {
                None => staging_up,
                Some(first) => {
                    let mut host = staging_up.home()?;
                    let packed = self.pack(first, q0, m, &mut host);
                    let up = Ring::upload(
                        gpu.stream(),
                        ring,
                        host,
                        &mut part_mut(&mut btx, 0, packed),
                        true,
                    )?;
                    self.unpack_batch(gpu, m, &part(&btx, 0, packed), &mut b)?;
                    dress(gpu, m, (f, o, v), (&t, n), &b, &mut btx)?;
                    up
                }
            };
            let batch = [m, n, n];
            // The slabs that come down, each its index in Dressed's
            // [oo, vo, ov, vv] and its pairs, none for a slab that does
            // not, laid in `down` in turn, and the share after them.
            let (slabs, at) = if let (None, None) = (r1, first) {
                // The four slabs' rows of the batch, aux-fastest: oo
                // (i, k, Q), vo (i, a, Q), ov (i, a, Q) undressed, vv
                // (a, c, Q).
                let lay = [
                    (
                        &bt,
                        Block::of(&batch, &[0, f, f], &[m, o, o]).permuted(&[2, 1, 0]),
                        o * o,
                    ),
                    (
                        &bt,
                        Block::of(&batch, &[0, n_occ, f], &[m, v, o]).permuted(&[2, 1, 0]),
                        v * o,
                    ),
                    (
                        &b,
                        Block::of(&batch, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
                        o * v,
                    ),
                    (
                        &bt,
                        Block::of(&batch, &[0, n_occ, n_occ], &[m, v, v]).permuted(&[1, 2, 0]),
                        v * v,
                    ),
                ];
                // B̃_vv's rows into the caller's device copy, where
                // given: the three host slabs alone come down.
                let mut slabs = [(0, o * o), (1, v * o), (2, o * v), (3, v * v)];
                if let Some(vv) = vv.as_mut() {
                    let (from, block, _) = &lay[3];
                    let to = Block::of(&[v, v, q], &[0, 0, q0], &[v, v, m]);
                    permute(gpu, 1.0, (*from, block), 0.0, (vv, &to))?;
                    slabs[3].1 = 0;
                }
                let mut at = 0;
                for (from, block, pairs) in &lay[..if vv.is_some() { 3 } else { 4 }] {
                    let to = Block::whole(block.dims());
                    permute(
                        gpu,
                        1.0,
                        (*from, block),
                        0.0,
                        (&mut part_mut(&mut down, at, pairs * m), &to),
                    )?;
                    at += pairs * m;
                }
                let mut share_out = part_mut(&mut down, at, sq);
                // The share: −𝒯(G) over B, then G̃ over B̃ added.
                let one_plus = part(&consts, 0, sq);
                let one_minus = part(&consts, sq, sq);
                let projector = part(&consts, 2 * sq, sq);
                fock_part(gpu, self, m, &b, (&projector, &mut j), &mut g, &mut laid)?;
                contract(
                    gpu,
                    1.0,
                    "pr,rs->ps",
                    (&g, &square),
                    (&one_plus, &square),
                    0.0,
                    (&mut x, &square),
                    &mut part_mut(&mut laid, 0, 0),
                )?;
                contract(
                    gpu,
                    -1.0,
                    "pr,rs->ps",
                    (&one_minus, &square),
                    (&x, &square),
                    0.0,
                    (&mut share_out, &square),
                    &mut part_mut(&mut laid, 0, 0),
                )?;
                // G̃ apart, then added: at t1 = 0 it is 𝒯(G) bitwise,
                // and the share is zero.
                fock_part(gpu, self, m, &bt, (&projector, &mut j), &mut x, &mut laid)?;
                permute(gpu, 1.0, (&x, &square), 1.0, (&mut share_out, &square))?;
                (slabs, at)
            } else {
                let projector = part(&consts, 2 * sq, sq);
                let (oo, vo) = (m * o * o, m * v * o);
                let ov = if first.is_some() { m * o * v } else { 0 };
                // The slabs in `down`: oo, vo, ov along B^x alone, vv
                // where it comes down, then the share; a device vv
                // past the share, up into the caller's copy at the end.
                let on_device = vv.is_some();
                let at = oo + vo + ov + if on_device { 0 } else { m * v * v };
                let vv_at = if on_device { at + sq } else { oo + vo + ov };
                let slabs = [
                    (0, o * o),
                    (1, v * o),
                    (2, if first.is_some() { o * v } else { 0 }),
                    (3, if on_device { 0 } else { v * v }),
                ];
                let into = Block::whole(&[v, v, m]);
                let whole = Block::whole(&batch);
                let sums = Block::whole(&[m]);
                // Along t1^x, onto what B^x wrote, or in its place.
                let beta = if first.is_some() { 1.0 } else { 0.0 };
                if first.is_some() {
                    // 𝒯(B^x)'s four blocks, its ov block undressed, as
                    // run_share lays B̃'s.
                    for (from, at, len) in [
                        (
                            Block::of(&batch, &[0, f, f], &[m, o, o]).permuted(&[2, 1, 0]),
                            0,
                            oo,
                        ),
                        (
                            Block::of(&batch, &[0, n_occ, f], &[m, v, o]).permuted(&[2, 1, 0]),
                            oo,
                            vo,
                        ),
                        (
                            Block::of(&batch, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
                            oo + vo,
                            ov,
                        ),
                        (
                            Block::of(&batch, &[0, n_occ, n_occ], &[m, v, v]).permuted(&[1, 2, 0]),
                            vv_at,
                            m * v * v,
                        ),
                    ] {
                        let to = Block::whole(from.dims());
                        permute(
                            gpu,
                            1.0,
                            (&btx, &from),
                            0.0,
                            (&mut part_mut(&mut down, at, len), &to),
                        )?;
                    }
                    // The share along B^x: 2 Σ_Q (J̃_Q 𝒯(B^x)_Q +
                    // J̃^x_Q B̃_Q) − Σ_Q (𝒯(B^x)_Q O B̃_Q + B̃_Q O
                    // 𝒯(B^x)_Q).
                    let mut share_out = part_mut(&mut down, at, sq);
                    for (traced, scaled, beta) in [(&bt, &btx, 0.0), (&btx, &bt, 1.0)] {
                        contract(
                            gpu,
                            1.0,
                            "Qrs,rs->Q",
                            (traced, &whole),
                            (&projector, &square),
                            0.0,
                            (&mut j, &sums),
                            &mut part_mut(&mut laid, 0, 0),
                        )?;
                        contract(
                            gpu,
                            2.0,
                            "Q,Qpq->pq",
                            (&j, &sums),
                            (scaled, &whole),
                            beta,
                            (&mut share_out, &square),
                            &mut part_mut(&mut laid, 0, 0),
                        )?;
                    }
                    let left = Block::of(&batch, &[0, 0, 0], &[m, n, n_occ]);
                    let right = Block::of(&batch, &[0, 0, 0], &[m, n_occ, n]);
                    for (a, c) in [(&btx, &bt), (&bt, &btx)] {
                        contract(
                            gpu,
                            -1.0,
                            "Qpo,Qoq->pq",
                            (a, &left),
                            (c, &right),
                            1.0,
                            (&mut share_out, &square),
                            &mut laid,
                        )?;
                    }
                }
                if r1.is_some() {
                    let r = part(&consts, sq, o * v);
                    let columns = part(&consts, sq + o * v, n * o);
                    let rows = Block::whole(&[m, n, o]);
                    // Y_Q,pj = Σ_b B̃_Q,pb R_j^b over every row p, into
                    // the undressed rows' room, which no more is read.
                    contract(
                        gpu,
                        1.0,
                        "Qpr,rj->Qpj",
                        (&bt, &whole),
                        (&columns, &Block::whole(&[n, o])),
                        0.0,
                        (&mut b, &rows),
                        &mut part_mut(&mut laid, 0, 0),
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
                            (&b, &from),
                            beta,
                            (&mut part_mut(&mut down, at, len), &to),
                        )?;
                    }
                    contract(
                        gpu,
                        -1.0,
                        "ka,Qki->iaQ",
                        (&r, &Block::whole(&[o, v])),
                        (&bt, &Block::of(&batch, &[0, f, f], &[m, o, o])),
                        1.0,
                        (&mut part_mut(&mut down, oo, vo), &Block::whole(&[o, v, m])),
                        &mut laid,
                    )?;
                    // B̃ˣ_vv = −Σ_k R_k^a B_Q,kb, B_ov undressed in B̃.
                    contract(
                        gpu,
                        -1.0,
                        "ak,kbQ->abQ",
                        (&columns, &Block::of(&[n, o], &[n_occ, 0], &[v, o])),
                        (
                            &bt,
                            &Block::of(&batch, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
                        ),
                        beta,
                        (&mut part_mut(&mut down, vv_at, m * v * v), &into),
                        &mut laid,
                    )?;
                    // The share: 2 Σ_Q J̃ˣ_Q B̃_Q, J̃ˣ_Q = Σ_kc B_Q,kc
                    // R_k^c, less Σ_Q Σ_j Y_Q,pj B̃_Q,jq.
                    let mut share_out = part_mut(&mut down, at, sq);
                    contract(
                        gpu,
                        1.0,
                        "Qkc,kc->Q",
                        (&bt, &Block::of(&batch, &[0, f, n_occ], &[m, o, v])),
                        (&r, &Block::whole(&[o, v])),
                        0.0,
                        (&mut j, &sums),
                        &mut laid,
                    )?;
                    contract(
                        gpu,
                        2.0,
                        "Q,Qpq->pq",
                        (&j, &sums),
                        (&bt, &whole),
                        beta,
                        (&mut share_out, &square),
                        &mut part_mut(&mut laid, 0, 0),
                    )?;
                    contract(
                        gpu,
                        -1.0,
                        "Qpj,Qjq->pq",
                        (&b, &rows),
                        (&bt, &Block::of(&batch, &[0, f, 0], &[m, o, n])),
                        1.0,
                        (&mut share_out, &square),
                        &mut laid,
                    )?;
                }
                if let Some(vv) = vv.as_mut() {
                    let to = Block::of(&[v, v, q], &[0, 0, q0], &[v, v, m]);
                    permute(
                        gpu,
                        1.0,
                        (&part(&down, vv_at, m * v * v), &into),
                        0.0,
                        (vv, &to),
                    )?;
                }
                (slabs, at)
            };
            // Down, then into the host's ends.
            let host = staging_up.home()?;
            let copy = Ring::download(gpu.stream(), ring, host, &part(&down, 0, at + sq))?;
            let host = copy.home()?;
            {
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
                for (slab, pairs) in slabs {
                    for pair in 0..pairs {
                        ends[slab][q0 + q * pair..][..m]
                            .copy_from_slice(&host[from + m * pair..][..m]);
                    }
                    from += pairs * m;
                }
                shares[p * sq..][..sq].copy_from_slice(&host[from..][..sq]);
            }
            staging = Ring::Home(host);
        }
        staging.home()
    }
}

/// `G = Σ_Q [2 B_Q J_Q − B_Q,po′ B_Q,o′q]` over the batch's `m` rows of
/// `rows` into `out`, `J_Q = Σ_o′ B_Q,o′o′` by the occupied projector.
fn fock_part(
    gpu: &GpuResources,
    phase: &DressPhase,
    m: usize,
    rows: &impl DeviceSlice<f64>,
    (projector, j): (&impl DeviceSlice<f64>, &mut impl DeviceSliceMut<f64>),
    out: &mut impl DeviceSliceMut<f64>,
    laid: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let (n, n_occ) = (phase.n_mo(), phase.n_occ());
    let (batch, square) = (Block::whole(&[m, n, n]), Block::whole(&[n, n]));
    let sums = Block::whole(&[m]);
    let none = &mut part_mut(laid, 0, 0);
    contract(
        gpu,
        1.0,
        "Qrs,rs->Q",
        (rows, &batch),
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
        (rows, &batch),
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
