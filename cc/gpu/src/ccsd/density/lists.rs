//! Holds the densities' operation lists over one batch's slots.
//!
//! The slots of the densities' scratch and their lengths, and each list
//! in order: the intermediates every GPU forms once, D, a batch's B̃, Γ̃3
//! and Γ3, and Λ1's commutator and one-electron term.

use fb_recipes::einsum::Block;

use super::DensityPhase;
use super::ops::{At, L1, L2, Op, Span, T1, T2, joined, scratch_len};

// The densities' slots, in the scratch's order; `IN` holds a batch's rows
// of B, then its rows of the ladder's part, as one upload.
pub(super) const IN: usize = 0;
pub(super) const BT: usize = 1;
pub(super) const G: usize = 2;
pub(super) const H: usize = 3;
pub(super) const ZB: usize = 4;
pub(super) const VB: usize = 5;
pub(super) const Z: usize = 6;
pub(super) const V: usize = 7;
pub(super) const JQ: usize = 8;
pub(super) const PQ: usize = 9;
pub(super) const U: usize = 10;
pub(super) const XB: usize = 11;
pub(super) const YB: usize = 12;
pub(super) const OB: usize = 13;
pub(super) const OS: usize = 14;
pub(super) const WB: usize = 15;
pub(super) const FB: usize = 16;
pub(super) const XM: usize = 17;
pub(super) const YM: usize = 18;
pub(super) const SLOTS: usize = 19;

/// The ops of [`DensityPhase::batch_ops`] that form B̃ and Γ̃3, before
/// the undressing.
pub(super) const BLOCKS: usize = 29;

/// The occupied, active, virtual and every orbital, each its first and
/// count.
struct Orbitals {
    occ: Span,
    act: Span,
    vir: Span,
    all: Span,
}

/// Where [`DensityPhase::commutator`] reads and writes: B̃'s rows at the
/// head of slot `b` and Γ̃3's at `g`'s, into `to`'s head as `[i, a]` at
/// `beta` on what is there.
#[derive(Clone, Copy)]
pub(super) struct Commutator {
    pub(super) b: usize,
    pub(super) g: usize,
    pub(super) to: usize,
    pub(super) beta: f64,
}

impl DensityPhase {
    /// The doubles of each slot of the densities' scratch at a batch of
    /// `nb` rows, in slot order.
    pub(super) fn batch_slots(&self, nb: usize) -> [usize; SLOTS] {
        let (n, o, v) = (self.n_mo(), self.n_act, self.n_vir);
        let (oovv, rows) = (o * o * v * v, nb * n * n);
        let mut lens = [0; SLOTS];
        lens[IN] = nb * (n * n + v * v);
        for s in [BT, G, H] {
            lens[s] = rows;
        }
        for s in [ZB, VB, Z, V] {
            lens[s] = nb * o * v;
        }
        lens[JQ] = nb;
        lens[PQ] = nb;
        for s in [U, XB, YB, OB, OS] {
            lens[s] = oovv;
        }
        lens[WB] = o * o * o * o;
        for s in [FB, XM, YM] {
            lens[s] = n * n;
        }
        lens
    }

    /// The densities' family's scratch at a batch of `nb` rows, in
    /// doubles: its slots and the largest of its contractions' scratch.
    pub(super) fn batch_len(&self, nb: usize) -> usize {
        let at = Commutator {
            b: BT,
            g: G,
            to: Z,
            beta: 0.0,
        };
        let scratch = [
            scratch_len(&self.setup_ops()),
            scratch_len(&self.d_ops()),
            scratch_len(&self.batch_ops(nb)),
            scratch_len(&self.commutator(nb, at)),
            scratch_len(&self.one_electron(Z)),
        ];
        match scratch
            .into_iter()
            .try_fold(0, |most, s| Some(most.max(s?)))
        {
            Some(scratch) => self.batch_slots(nb).iter().sum::<usize>() + scratch,
            None => usize::MAX,
        }
    }

    /// The `n_mo × n_mo` block of rows `r` and columns `c`.
    fn square(&self, r: Span, c: Span) -> Block {
        let n = self.n_mo();
        Block::of(&[n, n], &[r.first, c.first], &[r.count, c.count])
    }

    /// The block of rows `r` and columns `c` of each of `nr` aux rows'
    /// `n_mo × n_mo` matrices.
    fn rows_block(&self, nr: usize, r: Span, c: Span) -> Block {
        let n = self.n_mo();
        Block::of(&[nr, n, n], &[0, r.first, c.first], &[nr, r.count, c.count])
    }

    /// The occupied, active, virtual and every orbital.
    fn ranges(&self) -> Orbitals {
        let (f, o, v) = (self.n_frz, self.n_act, self.n_vir);
        let span = |first, count| Span { first, count };
        Orbitals {
            occ: span(0, f + o),
            act: span(f, o),
            vir: span(f + o, v),
            all: span(0, f + o + v),
        }
    }

    /// What every GPU forms once, from the unit matrix in `XM`: x and y, u,
    /// F̄, X̄, Ȳ, W̄, and `Ō + Ōᵀ` (in `OS`).
    pub(super) fn setup_ops(&self) -> [Op; 24] {
        joined(&[
            &self.xyu_ops(),
            &self.f_bar_ops(),
            &self.xyw_bar_ops(),
            &self.o_bar_ops(),
        ])
    }

    /// x and y from the unit matrix in `XM`, and u, the head of
    /// [`setup_ops`](DensityPhase::setup_ops).
    fn xyu_ops(&self) -> [Op; 5] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, .. } = self.ranges();
        let n = self.n_mo();
        let nn = Block::whole(&[n, n]);
        let s = |r, c| self.square(r, c);
        let ov = Block::whole(&[o, v]);
        let oovv = Block::whole(&[o, o, v, v]);
        let slot = |k| At::Slot(k, 0);
        [
            // x = 1 − t and y = 1 + t, t_ai = t_i^a.
            Op::Permute(1.0, (slot(XM), nn), 0.0, (YM, 0, nn)),
            Op::Permute(-1.0, (T1, ov.permuted(&[1, 0])), 1.0, (XM, 0, s(vir, act))),
            Op::Permute(1.0, (T1, ov.permuted(&[1, 0])), 1.0, (YM, 0, s(vir, act))),
            // u = 2 t − tᵀ, a and b exchanged.
            Op::Permute(2.0, (T2, oovv), 0.0, (U, 0, oovv)),
            Op::Permute(-1.0, (T2, oovv.permuted(&[0, 1, 3, 2])), 1.0, (U, 0, oovv)),
        ]
    }

    /// F̄, after u.
    fn f_bar_ops(&self) -> [Op; 5] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, .. } = self.ranges();
        let s = |r, c| self.square(r, c);
        let ov = Block::whole(&[o, v]);
        let oovv = Block::whole(&[o, o, v, v]);
        let slot = |k| At::Slot(k, 0);
        [
            // F̄ = ∂L/∂F̃.
            Op::Zero(FB),
            Op::Permute(1.0, (L1, ov.permuted(&[1, 0])), 1.0, (FB, 0, s(vir, act))),
            Op::Contract(
                1.0,
                "ia,ikac->kc",
                (L1, ov),
                (slot(U), oovv),
                1.0,
                (FB, 0, s(act, vir)),
            ),
            Op::Contract(
                2.0,
                "ijab,ijac->bc",
                (L2, oovv),
                (T2, oovv),
                1.0,
                (FB, 0, s(vir, vir)),
            ),
            Op::Contract(
                -2.0,
                "ijab,ikab->kj",
                (L2, oovv),
                (T2, oovv),
                1.0,
                (FB, 0, s(act, act)),
            ),
        ]
    }

    /// X̄, Ȳ and W̄, after u.
    fn xyw_bar_ops(&self) -> [Op; 4] {
        let (o, v) = (self.n_act, self.n_vir);
        let oovv = Block::whole(&[o, o, v, v]);
        let voov = Block::whole(&[v, o, o, v]);
        let oooo = Block::whole(&[o, o, o, o]);
        let slot = |k| At::Slot(k, 0);
        [
            // X̄, Ȳ and W̄, with λ̄ = 2 λ2.
            Op::Contract(
                -1.0,
                "ijab,kjbc->kiac",
                (L2, oovv),
                (T2, oovv),
                0.0,
                (XB, 0, oovv),
            ),
            Op::Contract(
                -2.0,
                "ijba,kjbc->kiac",
                (L2, oovv),
                (T2, oovv),
                1.0,
                (XB, 0, oovv),
            ),
            Op::Contract(
                1.0,
                "ijab,jkbc->aikc",
                (L2, oovv),
                (slot(U), oovv),
                0.0,
                (YB, 0, voov),
            ),
            Op::Contract(
                1.0,
                "ijab,klab->klij",
                (L2, oovv),
                (T2, oovv),
                0.0,
                (WB, 0, oooo),
            ),
        ]
    }

    /// Ō and `Ō + Ōᵀ` (in `OS`), after F̄, X̄, Ȳ and W̄.
    fn o_bar_ops(&self) -> [Op; 10] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, .. } = self.ranges();
        let s = |r, c| self.square(r, c);
        let oovv = Block::whole(&[o, o, v, v]);
        let ovov = Block::whole(&[o, v, o, v]);
        let voov = Block::whole(&[v, o, o, v]);
        let oooo = Block::whole(&[o, o, o, o]);
        let slot = |k| At::Slot(k, 0);
        [
            // Ō = ∂L/∂(ia|jb), as [i, a, j, b], then Ō + Ōᵀ into OS; u,
            // E's term, off in the homogeneous phase.
            Op::Permute(
                self.reference(),
                (slot(U), oovv.permuted(&[0, 2, 1, 3])),
                0.0,
                (OB, 0, ovov),
            ),
            Op::Contract(
                1.0,
                "klij,ijcd->kcld",
                (slot(WB), oooo),
                (T2, oovv),
                1.0,
                (OB, 0, ovov),
            ),
            Op::Contract(
                -0.5,
                "kiac,liad->kdlc",
                (slot(XB), oovv),
                (T2, oovv),
                1.0,
                (OB, 0, ovov),
            ),
            Op::Contract(
                -1.0,
                "bc,klbd->ldkc",
                (slot(FB), s(vir, vir)),
                (slot(U), oovv),
                1.0,
                (OB, 0, ovov),
            ),
            Op::Contract(
                1.0,
                "kj,ljcd->kdlc",
                (slot(FB), s(act, act)),
                (slot(U), oovv),
                1.0,
                (OB, 0, ovov),
            ),
            Op::Contract(
                0.5,
                "aikc,ilad->ldkc",
                (slot(YB), voov),
                (slot(U), oovv),
                0.0,
                (OS, 0, ovov),
            ),
            Op::Permute(2.0, (slot(OS), ovov), 1.0, (OB, 0, ovov)),
            Op::Permute(
                -1.0,
                (slot(OS), ovov.permuted(&[0, 3, 2, 1])),
                1.0,
                (OB, 0, ovov),
            ),
            Op::Permute(1.0, (slot(OB), ovov), 0.0, (OS, 0, ovov)),
            Op::Permute(
                1.0,
                (slot(OB), ovov.permuted(&[2, 3, 0, 1])),
                1.0,
                (OS, 0, ovov),
            ),
        ]
    }

    /// D = sym(xᵀ (F̄ + 2 O) yᵀ), after [`setup_ops`](DensityPhase::setup_ops),
    /// through `G` and `BT` into `H`'s head.
    pub(super) fn d_ops(&self) -> [Op; 6] {
        let Orbitals { occ, all, .. } = self.ranges();
        let nn = Block::whole(&[all.count, all.count]);
        let s = |r, c| self.square(r, c);
        let slot = |k| At::Slot(k, 0);
        [
            Op::Permute(1.0, (slot(FB), nn), 0.0, (H, 0, nn)),
            Op::Permute(
                2.0 * self.reference(),
                (slot(XM), s(occ, occ)),
                1.0,
                (H, 0, s(occ, occ)),
            ),
            Op::Contract(
                1.0,
                "rp,rs->ps",
                (slot(XM), nn),
                (slot(H), nn),
                0.0,
                (G, 0, nn),
            ),
            Op::Contract(
                1.0,
                "ps,qs->pq",
                (slot(G), nn),
                (slot(YM), nn),
                0.0,
                (BT, 0, nn),
            ),
            Op::Permute(0.5, (slot(BT), nn), 0.0, (H, 0, nn)),
            Op::Permute(0.5, (slot(BT), nn.permuted(&[1, 0])), 1.0, (H, 0, nn)),
        ]
    }

    /// A batch of `nr` rows' list, its rows of B and of the ladder's part in
    /// `IN`: B̃ = x B y, Γ̃3 by blocks, then Γ3 = sym(xᵀ Γ̃3 yᵀ) into `G`.
    pub(super) fn batch_ops(&self, nr: usize) -> [Op; 33] {
        joined(&[
            &self.dress_ops(nr),
            &self.reference_ops(nr),
            &self.three_index_ops(nr),
            &self.act_act_ops(nr),
            &self.act_vir_ops(nr),
            &self.vir_act_ops(nr),
            &self.vir_vir_ops(nr),
            &self.undress_ops(nr),
        ])
    }

    /// A batch's B̃ from its rows of B in `IN`, through `H` into `BT`.
    fn dress_ops(&self, nr: usize) -> [Op; 2] {
        let n = self.n_mo();
        let nn = Block::whole(&[n, n]);
        let rows = Block::whole(&[nr, n, n]);
        let slot = |k| At::Slot(k, 0);
        let b = At::Slot(IN, 0);
        [
            // B̃ = x B y.
            Op::Contract(
                1.0,
                "pr,Qrs->Qps",
                (slot(XM), nn),
                (b, rows),
                0.0,
                (H, 0, rows),
            ),
            Op::Contract(
                1.0,
                "Qps,sq->Qpq",
                (slot(H), rows),
                (slot(YM), nn),
                0.0,
                (BT, 0, rows),
            ),
        ]
    }

    /// Γ̃3's terms of a batch that hold no amplitude-sized intermediate, into
    /// `G`: the ladder's part from `IN`, the reference's and F̄'s.
    fn reference_ops(&self, nr: usize) -> [Op; 10] {
        let v = self.n_vir;
        let Orbitals { occ, vir, all, .. } = self.ranges();
        let n = self.n_mo();
        let nn = Block::whole(&[n, n]);
        let rows = Block::whole(&[nr, n, n]);
        let sub = |r, c| self.rows_block(nr, r, c);
        let q1 = Block::whole(&[nr]);
        let slot = |k| At::Slot(k, 0);
        let bt = slot(BT);
        let to = |r, c| (G, 0, sub(r, c));
        let eye = self.square(occ, occ);
        [
            // Γ̃3: the ladder's part, then the reference's (off in the
            // homogeneous phase) and F̄'s.
            Op::Zero(G),
            Op::Permute(
                1.0,
                (At::Slot(IN, nr * n * n), Block::whole(&[nr, v, v])),
                1.0,
                to(vir, vir),
            ),
            Op::Contract(
                1.0,
                "Qkl,kl->Q",
                (bt, sub(occ, occ)),
                (slot(XM), eye),
                0.0,
                (JQ, 0, q1),
            ),
            Op::Contract(
                1.0,
                "Qpq,pq->Q",
                (bt, rows),
                (slot(FB), nn),
                0.0,
                (PQ, 0, q1),
            ),
            Op::Contract(
                4.0 * self.reference(),
                "Q,kl->Qkl",
                (slot(JQ), q1),
                (slot(XM), eye),
                1.0,
                to(occ, occ),
            ),
            Op::Contract(
                2.0,
                "Q,kl->Qkl",
                (slot(PQ), q1),
                (slot(XM), eye),
                1.0,
                to(occ, occ),
            ),
            Op::Permute(
                -2.0 * self.reference(),
                (bt, sub(occ, occ).permuted(&[0, 2, 1])),
                1.0,
                to(occ, occ),
            ),
            Op::Contract(
                2.0,
                "pq,Q->Qpq",
                (slot(FB), nn),
                (slot(JQ), q1),
                1.0,
                (G, 0, rows),
            ),
            Op::Contract(
                -1.0,
                "pq,Qkq->Qpk",
                (slot(FB), nn),
                (bt, sub(occ, all)),
                1.0,
                to(all, occ),
            ),
            Op::Contract(
                -1.0,
                "Qpk,pq->Qkq",
                (bt, sub(all, occ)),
                (slot(FB), nn),
                1.0,
                to(occ, all),
            ),
        ]
    }

    /// A batch's three-index intermediates, into `ZB`, `VB`, `Z` and `V`.
    fn three_index_ops(&self, nr: usize) -> [Op; 4] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, .. } = self.ranges();
        let sub = |r, c| self.rows_block(nr, r, c);
        let ov = Block::whole(&[o, v]);
        let oovv = Block::whole(&[o, o, v, v]);
        let qov = Block::whole(&[nr, o, v]);
        let slot = |k| At::Slot(k, 0);
        let b = At::Slot(IN, 0);
        let bt = slot(BT);
        [
            // The batch's three-index intermediates.
            Op::Contract(
                1.0,
                "ia,Qad->Qid",
                (L1, ov),
                (bt, sub(vir, vir)),
                0.0,
                (ZB, 0, qov),
            ),
            Op::Contract(
                1.0,
                "Qki,ia->Qka",
                (bt, sub(act, act)),
                (L1, ov),
                0.0,
                (VB, 0, qov),
            ),
            Op::Contract(
                1.0,
                "kicd,Qkc->Qid",
                (slot(U), oovv),
                (b, sub(act, vir)),
                0.0,
                (Z, 0, qov),
            ),
            Op::Contract(
                1.0,
                "klac,Qlc->Qka",
                (slot(U), oovv),
                (b, sub(act, vir)),
                0.0,
                (V, 0, qov),
            ),
        ]
    }

    /// Γ̃3's active-active block of a batch, added into `G`.
    fn act_act_ops(&self, nr: usize) -> [Op; 4] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, .. } = self.ranges();
        let sub = |r, c| self.rows_block(nr, r, c);
        let ov = Block::whole(&[o, v]);
        let oovv = Block::whole(&[o, o, v, v]);
        let voov = Block::whole(&[v, o, o, v]);
        let oooo = Block::whole(&[o, o, o, o]);
        let qov = Block::whole(&[nr, o, v]);
        let slot = |k| At::Slot(k, 0);
        let bt = slot(BT);
        let to = |r, c| (G, 0, sub(r, c));
        [
            // Γ̃3's active-active block.
            Op::Contract(
                -1.0,
                "ia,Qka->Qki",
                (L1, ov),
                (slot(V), qov),
                1.0,
                to(act, act),
            ),
            Op::Contract(
                2.0,
                "klij,Qlj->Qki",
                (slot(WB), oooo),
                (bt, sub(act, act)),
                1.0,
                to(act, act),
            ),
            Op::Contract(
                1.0,
                "kiac,Qac->Qki",
                (slot(XB), oovv),
                (bt, sub(vir, vir)),
                1.0,
                to(act, act),
            ),
            Op::Contract(
                -1.0,
                "aikc,Qac->Qki",
                (slot(YB), voov),
                (bt, sub(vir, vir)),
                1.0,
                to(act, act),
            ),
        ]
    }

    /// Γ̃3's active-virtual block of a batch, added into `G`.
    fn act_vir_ops(&self, nr: usize) -> [Op; 4] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, .. } = self.ranges();
        let sub = |r, c| self.rows_block(nr, r, c);
        let oovv = Block::whole(&[o, o, v, v]);
        let ovov = Block::whole(&[o, v, o, v]);
        let voov = Block::whole(&[v, o, o, v]);
        let qov = Block::whole(&[nr, o, v]);
        let slot = |k| At::Slot(k, 0);
        let b = At::Slot(IN, 0);
        let bt = slot(BT);
        let to = |r, c| (G, 0, sub(r, c));
        [
            // Its active-virtual block.
            Op::Contract(
                1.0,
                "iajb,Qjb->Qia",
                (slot(OS), ovov),
                (b, sub(act, vir)),
                1.0,
                to(act, vir),
            ),
            Op::Contract(
                1.0,
                "kicd,Qid->Qkc",
                (slot(U), oovv),
                (slot(ZB), qov),
                1.0,
                to(act, vir),
            ),
            Op::Contract(
                -1.0,
                "klac,Qka->Qlc",
                (slot(U), oovv),
                (slot(VB), qov),
                1.0,
                to(act, vir),
            ),
            Op::Contract(
                2.0,
                "aikc,Qai->Qkc",
                (slot(YB), voov),
                (bt, sub(vir, act)),
                1.0,
                to(act, vir),
            ),
        ]
    }

    /// Γ̃3's virtual-active block of a batch, added into `G`.
    fn vir_act_ops(&self, nr: usize) -> [Op; 2] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, .. } = self.ranges();
        let sub = |r, c| self.rows_block(nr, r, c);
        let oovv = Block::whole(&[o, o, v, v]);
        let voov = Block::whole(&[v, o, o, v]);
        let slot = |k| At::Slot(k, 0);
        let b = At::Slot(IN, 0);
        let bt = slot(BT);
        let to = |r, c| (G, 0, sub(r, c));
        [
            // Its virtual-active block.
            Op::Contract(
                2.0,
                "ijab,Qbj->Qai",
                (L2, oovv),
                (bt, sub(vir, act)),
                1.0,
                to(vir, act),
            ),
            Op::Contract(
                2.0,
                "aikc,Qkc->Qai",
                (slot(YB), voov),
                (b, sub(act, vir)),
                1.0,
                to(vir, act),
            ),
        ]
    }

    /// Γ̃3's virtual-virtual block of a batch, added into `G` beside the
    /// ladder's part.
    fn vir_vir_ops(&self, nr: usize) -> [Op; 3] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, .. } = self.ranges();
        let sub = |r, c| self.rows_block(nr, r, c);
        let ov = Block::whole(&[o, v]);
        let oovv = Block::whole(&[o, o, v, v]);
        let voov = Block::whole(&[v, o, o, v]);
        let qov = Block::whole(&[nr, o, v]);
        let slot = |k| At::Slot(k, 0);
        let bt = slot(BT);
        let to = |r, c| (G, 0, sub(r, c));
        [
            // Its virtual-virtual block, beside the ladder's part.
            Op::Contract(
                1.0,
                "ia,Qid->Qad",
                (L1, ov),
                (slot(Z), qov),
                1.0,
                to(vir, vir),
            ),
            Op::Contract(
                1.0,
                "kiac,Qki->Qac",
                (slot(XB), oovv),
                (bt, sub(act, act)),
                1.0,
                to(vir, vir),
            ),
            Op::Contract(
                -1.0,
                "aikc,Qki->Qac",
                (slot(YB), voov),
                (bt, sub(act, act)),
                1.0,
                to(vir, vir),
            ),
        ]
    }

    /// A batch's Γ3 from Γ̃3 in `G`, through `H` and `BT` back into `G`.
    fn undress_ops(&self, nr: usize) -> [Op; 4] {
        let n = self.n_mo();
        let nn = Block::whole(&[n, n]);
        let rows = Block::whole(&[nr, n, n]);
        let slot = |k| At::Slot(k, 0);
        let bt = slot(BT);
        [
            // Γ3 = sym(xᵀ Γ̃3 yᵀ).
            Op::Contract(
                1.0,
                "rp,Qrs->Qps",
                (slot(XM), nn),
                (slot(G), rows),
                0.0,
                (H, 0, rows),
            ),
            Op::Contract(
                1.0,
                "Qps,qs->Qpq",
                (slot(H), rows),
                (slot(YM), nn),
                0.0,
                (BT, 0, rows),
            ),
            Op::Permute(0.5, (bt, rows), 0.0, (G, 0, rows)),
            Op::Permute(0.5, (bt, rows.permuted(&[0, 2, 1])), 1.0, (G, 0, rows)),
        ]
    }

    /// Λ1's commutator over a batch of `nr` rows, at the slots `at` names:
    /// `Σ_Q (B̃_Qᵀ Γ̃3_Q − Γ̃3_Q B̃_Qᵀ)_ai` (`docs/ccsd_gradient.md`, "Λ").
    pub(super) fn commutator(&self, nr: usize, at: Commutator) -> [Op; 2] {
        let Commutator { b, g, to, beta } = at;
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { act, vir, all, .. } = self.ranges();
        let sub = |r, c| self.rows_block(nr, r, c);
        let ov = (to, 0, Block::whole(&[o, v]));
        let slot = |k| At::Slot(k, 0);
        [
            Op::Contract(
                1.0,
                "Qpa,Qpi->ia",
                (slot(b), sub(all, vir)),
                (slot(g), sub(all, act)),
                beta,
                ov,
            ),
            Op::Contract(
                -1.0,
                "Qap,Qip->ia",
                (slot(g), sub(vir, all)),
                (slot(b), sub(act, all)),
                1.0,
                ov,
            ),
        ]
    }

    /// Λ1's one-electron term, added into `to`'s head as `[i, a]`, from h
    /// in `IN`'s head: `(𝒯(h)ᵀ D̃ − D̃ 𝒯(h)ᵀ)_ai` with `𝒯(h) = x h y`
    /// through `H` into `BT` and `D̃ = F̄ + 2 O` in `H`; past its first
    /// two ops, the term of a dressed matrix already in `BT`.
    pub(super) fn one_electron(&self, to: usize) -> [Op; 6] {
        let (o, v) = (self.n_act, self.n_vir);
        let Orbitals { occ, act, vir, all } = self.ranges();
        let nn = Block::whole(&[all.count, all.count]);
        let s = |r, c| self.square(r, c);
        let ov = (to, 0, Block::whole(&[o, v]));
        let slot = |k| At::Slot(k, 0);
        [
            Op::Contract(
                1.0,
                "pr,rs->ps",
                (slot(XM), nn),
                (slot(IN), nn),
                0.0,
                (H, 0, nn),
            ),
            Op::Contract(
                1.0,
                "ps,sq->pq",
                (slot(H), nn),
                (slot(YM), nn),
                0.0,
                (BT, 0, nn),
            ),
            Op::Permute(1.0, (slot(FB), nn), 0.0, (H, 0, nn)),
            Op::Permute(
                2.0 * self.reference(),
                (slot(XM), s(occ, occ)),
                1.0,
                (H, 0, s(occ, occ)),
            ),
            Op::Contract(
                1.0,
                "pa,pi->ia",
                (slot(BT), s(all, vir)),
                (slot(H), s(all, act)),
                1.0,
                ov,
            ),
            Op::Contract(
                -1.0,
                "ap,ip->ia",
                (slot(H), s(vir, all)),
                (slot(BT), s(act, all)),
                1.0,
                ov,
            ),
        ]
    }
}
