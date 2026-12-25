//! The right phase of an EOM-CCSD right sigma (`docs/eom_ccsd.md`, "The
//! right sigma", "The phases"): every term of `σ = A R` but the ladder's,
//! a task a block of active occupied orbitals as the amplitudes' residual
//! phase deals them ([`RightPhase`]); the host's gather of the tasks' rows
//! ([`RightPhase::gather`]), or on gpu0 ([`RightPhase::gather_rest`]); and
//! on gpu0 Φᴿ ([`RightPhase::phi`]) and the sum with the ladder's slices,
//! σ2 exactly symmetric ([`RightPhase::sum`]). Its R1 family, with the
//! undressed ov block first order and R2 absent, is the DF-CCSD Hessian's
//! ξ ([`omega`](crate::ccsd::hessian::omega)). Written from the safe
//! wrappers alone: the contraction and the permute-add.

#![forbid(unsafe_code)]

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, Part, Ring, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, contract, permute};

use crate::ccsd::Vv;
use crate::ccsd::residual::scratch;

#[cfg(doc)]
use crate::ccsd::residual::ResidualPhase;

/// The right phase of an EOM-CCSD right sigma on one GPU, cut from the
/// device bytes its caller grants beside the resident tensors: the
/// occupied block width, and how many virtual rows of `B̃_vv` and of
/// `B̃ˣ_vv` it holds at once.
///
/// σ is linear in R, so each term of `docs/eom_ccsd.md`, "The right
/// sigma", is two families: R2's at the dressed blocks, the residual
/// phase's arithmetic with R2 (or `u(R) = 2 R2 − R2ᵀ`) in one t2 slot,
/// and R1's at t2, the same arithmetic with the first-order blocks `B̃ˣ`
/// and `F̃ˣ` in one integral slot. A task is a block I of `width` active
/// occupied orbitals, the last one ragged, as
/// [`ResidualPhase`]'s: it forms, for its own i alone, the
/// intermediates at t, `Z`, `(ki|lc)~`, `W`, `X`, `Y`, and their
/// first-order pairs `Zᴿ`, `(ki|lc)ˣ`, `Wˣ`, `Xˣ`, `Yˣ`, and writes Ŝˣ's
/// rows I and `σ_i^a`'s rows I once:
///
/// ```text
/// σ_i^a    = A1ˣ + B1ˣ + C1ˣ + D1ˣ
/// Ŝˣ_ij^ab = ½ ((ai|bj)ˣ + B2ˣ) + C2ˣ + D2ˣ + E2ˣ
/// ```
///
/// `u(R)` is never formed: each of its contractions is two, over R2 and
/// over R2 with its virtual pair exchanged, so the resident set is the
/// amplitudes' and R2 (`docs/eom_ccsd.md`, "What it holds"). The ladder's
/// terms are `fb_cc::ccsd::ladder`'s, and the sum is gpu0's
/// ([`sum`](RightPhase::sum)).
///
/// `B̃_vv` and `B̃ˣ_vv` come as the residual phase's `B̃_vv` does, both the
/// same way: their host slabs ([`Vv::Host`]) through one pinned staging
/// buffer into the phase's own scratch, **resident** (both uploaded once a
/// share) when the grant holds them whole beside a block of one orbital,
/// else **streamed** (a block of [`vir_width`](RightPhase::vir_width)
/// virtual rows of each at a time, once a task); or **in place**
/// ([`in_place`](RightPhase::in_place)), both the caller's device copies
/// ([`Vv::Device`]), read where they are.
///
/// **Over several GPUs** the tasks are dealt in the walk's order, I
/// ascending: task `p` is GPU `p mod n`'s ([`run_share`]). One phase serves
/// them all, cut from the smallest grant any GPU has. Each slice of the
/// result is written by one task, and [`gather`] takes it from the GPU that
/// ran it, so the result does not depend on the GPU count.
///
/// [`run_share`]: RightPhase::run_share
/// [`gather`]: RightPhase::gather
///
/// ```
/// use fb_cc::eom::right::RightPhase;
///
/// // 120 aux functions, 4 active occupied orbitals, 20 virtuals.
/// let (q, o, v) = (120, 4, 20);
/// // Everything fits: both virtual slabs resident, one task.
/// let phase = RightPhase::new(q, o, v, usize::MAX).unwrap();
/// assert!(phase.width() == o && phase.vir_width() == v);
/// // The least: one occupied orbital a task, one virtual row of each slab at a time.
/// let least = RightPhase::bytes(q, o, v, 1, 1);
/// let phase = RightPhase::new(q, o, v, least).unwrap();
/// assert!(phase.width() == 1 && phase.vir_width() == 1);
/// assert_eq!(8 * phase.device_len(), least);
/// // A byte under it is refused, naming the bytes.
/// let refused = RightPhase::new(q, o, v, least - 1).unwrap_err();
/// assert!(refused.to_string().contains(&least.to_string()));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RightPhase {
    n_aux: usize,
    n_act: usize,
    n_vir: usize,
    width: usize,
    vir_width: usize,
}

/// A contraction: its spec, its two operands' blocks and its target's, as
/// [`contract`] takes them.
type Spec = (&'static str, Block, Block, Block);

/// What a share takes in first order beyond the dressed blocks' `B̃ˣ_oo`,
/// `B̃ˣ_vo`, `B̃ˣ_vv` and F̃ˣ: the right sigma's R2, or the amplitudes'
/// tangent's first-order ov block (`docs/ccsd_hessian.md`, "The
/// first-order quantities"), R2 absent.
#[derive(Clone, Copy)]
pub(crate) enum Along<'a> {
    /// R2, and its partners at t: `F̃_ov`, `F′_oo` and `F′_vv`.
    R2 {
        r2: Part<'a, f64>,
        fock: [Part<'a, f64>; 3],
    },
    /// `Bˣ_ov` and `(ia|jb)ˣ`, in `B_ov`'s and `(ia|jb)`'s layouts.
    Ov {
        ov_x: Part<'a, f64>,
        g_x: Part<'a, f64>,
    },
}

impl RightPhase {
    /// The device bytes a phase of blocks of `width` occupied orbitals and
    /// `vir_width` virtual rows of each of `B̃_vv` and `B̃ˣ_vv` takes, its
    /// [`device_len`](RightPhase::device_len) in bytes, `vir_width`
    /// `n_vir` being the resident regime and 0 the
    /// [in-place](RightPhase::in_place) one; `usize::MAX` past a `usize`
    /// or past the gemm's 32-bit extents. At widths of one it is the least
    /// the phase runs at.
    #[debug_requires(
        lt!(0, width) && le!(width, n_act) && le!(vir_width, n_vir),
        "the widths are of one orbital to every orbital, the virtual one of none to every one"
    )]
    #[must_use]
    pub fn bytes(
        n_aux: usize,
        n_act: usize,
        n_vir: usize,
        width: usize,
        vir_width: usize,
    ) -> usize {
        RightPhase {
            n_aux,
            n_act,
            n_vir,
            width,
            vir_width,
        }
        .device_len()
        .saturating_mul(size_of::<f64>())
    }

    /// The phase over `n_act` active occupied orbitals, `n_vir` virtuals
    /// and `n_aux` auxiliary functions, within `device_bytes` of device
    /// scratch beside the resident tensors, cut as
    /// [`ResidualPhase::new`] cuts: both virtual slabs resident at the
    /// widest occupied block that fits them whole, else streamed at the
    /// widest block that fits beside one virtual row of each, and then the
    /// widest virtual block beside that.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under the least, [`bytes`](RightPhase::bytes) at widths
    /// of one, naming both.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual"
    )]
    pub fn new(n_aux: usize, n_act: usize, n_vir: usize, device_bytes: usize) -> Result<Self> {
        let fits = |w, nv| Self::bytes(n_aux, n_act, n_vir, w, nv) <= device_bytes;
        // Top down, not budget::widest_in: it rests on no monotone fit.
        let widest = |top: usize, fits: &dyn Fn(usize) -> bool| (1..=top).rev().find(|&w| fits(w));
        let phase = |width, vir_width| RightPhase {
            n_aux,
            n_act,
            n_vir,
            width,
            vir_width,
        };
        if let Some(w) = widest(n_act, &|w| fits(w, n_vir)) {
            return Ok(phase(w, n_vir));
        }
        if let Some(w) = widest(n_act, &|w| fits(w, 1)) {
            let nv = widest(n_vir, &|nv| fits(w, nv)).unwrap_or(1);
            return Ok(phase(w, nv));
        }
        Err(Error::config(format!(
            "the EOM-CCSD right phase takes at least {} bytes of each GPU beside the resident \
             tensors, over the {device_bytes} granted",
            Self::bytes(n_aux, n_act, n_vir, 1, 1)
        )))
    }

    /// The phase that reads the caller's `B̃_vv` and `B̃ˣ_vv` on the
    /// device in place ([`Vv::Device`]), within `device_bytes` of device
    /// scratch beside them and the resident tensors: the widest occupied
    /// block that fits, its least [`bytes`](RightPhase::bytes) at widths of
    /// one and 0.
    ///
    /// ```
    /// use fb_cc::eom::right::RightPhase;
    ///
    /// let (q, o, v) = (120, 4, 20);
    /// let least = RightPhase::bytes(q, o, v, 1, 0);
    /// let phase = RightPhase::in_place(q, o, v, least).unwrap();
    /// assert!(phase.width() == 1 && phase.vir_width() == 0);
    /// assert!(RightPhase::in_place(q, o, v, least - 1).is_err());
    /// ```
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under that least, naming both.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual"
    )]
    pub fn in_place(n_aux: usize, n_act: usize, n_vir: usize, device_bytes: usize) -> Result<Self> {
        let fits = |w| Self::bytes(n_aux, n_act, n_vir, w, 0) <= device_bytes;
        let width = (1..=n_act).rev().find(|&w| fits(w)).ok_or_else(|| {
            Error::config(format!(
                "the EOM-CCSD right phase takes at least {} bytes of each GPU beside the \
                 resident tensors and both B_vv slabs, over the {device_bytes} granted",
                Self::bytes(n_aux, n_act, n_vir, 1, 0)
            ))
        })?;
        Ok(RightPhase {
            n_aux,
            n_act,
            n_vir,
            width,
            vir_width: 0,
        })
    }

    /// The active occupied orbitals a task's block holds.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The virtual rows of each of `B̃_vv` and `B̃ˣ_vv` the scratch holds
    /// at once: all of them when resident, none in place.
    #[must_use]
    pub fn vir_width(&self) -> usize {
        self.vir_width
    }

    /// `(n_aux, n_act, n_vir)`.
    pub(crate) fn dims(&self) -> (usize, usize, usize) {
        (self.n_aux, self.n_act, self.n_vir)
    }

    /// Whether both virtual slabs are held whole on the device, in the
    /// scratch or in place.
    fn resident(&self) -> bool {
        self.vir_width == self.n_vir || self.vir_width == 0
    }

    /// The virtual rows a contraction over a virtual slab reads at once:
    /// every one in place.
    fn vir_block(&self) -> usize {
        if self.vir_width == 0 {
            self.n_vir
        } else {
            self.vir_width
        }
    }

    /// The doubles of the task's scratch, in the order
    /// [`run_share`](RightPhase::run_share) cuts it: `Z`, `Zᴿ`,
    /// `(ki|lc)`'s, `W`, `Wˣ`, `X`, `Xˣ`, `Y`, `Yˣ`, the rows of each
    /// virtual slab, and the contractions' scratch, a task's and
    /// [`phi`](RightPhase::phi)'s. Saturating.
    fn parts(&self) -> [usize; 12] {
        let (q, o, v, w, nv) = (
            self.n_aux,
            self.n_act,
            self.n_vir,
            self.width,
            self.vir_width,
        );
        let product = |xs: &[usize]| xs.iter().fold(1usize, |n, &x| n.saturating_mul(x));
        let (z, wk, xy) = (
            product(&[w, v, q]),
            product(&[o, o, w, o]),
            product(&[w, o, v, v]),
        );
        let vv = product(&[nv, v, q]);
        let block = self.block_specs((0, w), (0, self.vir_block()));
        let cs = scratch(&self.task_specs((0, w)))
            .max(scratch(&block))
            .max(scratch(&self.phi_specs()));
        [
            z,
            z,
            product(&[w, o, o, v]),
            wk,
            wk,
            xy,
            xy,
            xy,
            xy,
            vv,
            vv,
            cs,
        ]
    }

    /// The device scratch, in doubles, the phase takes, a task's and
    /// [`phi`](RightPhase::phi)'s: eight times it is the bytes the phase
    /// uses of its grant.
    #[must_use]
    pub fn device_len(&self) -> usize {
        self.parts()
            .iter()
            .fold(0usize, |n, &x| n.saturating_add(x))
    }

    /// The pinned staging [`run_share`](RightPhase::run_share) takes, in
    /// doubles: [`vir_width`](RightPhase::vir_width) virtual rows of one
    /// slab, `n_aux × n_vir` each.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        self.vir_width * self.n_vir * self.n_aux
    }

    /// The doubles of a share's result: Ŝˣ, `n_act² n_vir²`, then σ1,
    /// `n_act n_vir`, as [`ResidualPhase::out_len`]'s.
    #[must_use]
    pub fn out_len(&self) -> usize {
        self.amplitudes() + self.n_act * self.n_vir
    }

    /// `n_act² n_vir²`, the doubles' amplitudes.
    fn amplitudes(&self) -> usize {
        let ov = self.n_act * self.n_vir;
        ov * ov
    }

    /// The tasks, I ascending, each with its index in that order, the one
    /// a deal goes by, and its block's first orbital and width.
    fn tasks(&self) -> impl Iterator<Item = (usize, (usize, usize))> {
        chunk_ranges(0..self.n_act, self.width)
            .map(|block| (block.start, block.len()))
            .enumerate()
    }

    /// The contractions of the task over block I `(i0, ni)` but those over
    /// a virtual block, in the order [`run_share`](RightPhase::run_share)
    /// runs them; a name ending `t` is its predecessor with R2's virtual
    /// pair exchanged, the second half of a `u(R)` term.
    fn task_specs(&self, (i0, ni): (usize, usize)) -> [Spec; 23] {
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let t4 = [o, o, v, v];
        let whole = Block::whole;
        let swap = |b: Block| b.permuted(&[0, 1, 3, 2]);
        // Rows I of an amplitude-shaped tensor, and its columns I.
        let rows = Block::of(&t4, &[i0, 0, 0, 0], &[ni, o, v, v]);
        let cols = Block::of(&t4, &[0, i0, 0, 0], &[o, ni, v, v]);
        let all = whole(&t4);
        // Rows I of σ_i^a, of B̃_oo and of B̃_vo (and of their first-order blocks).
        let r1 = Block::of(&[o, v], &[i0, 0], &[ni, v]);
        let oo_i = Block::of(&[o, o, q], &[i0, 0, 0], &[ni, o, q]);
        let vo_i = Block::of(&[o, v, q], &[i0, 0, 0], &[ni, v, q]);
        let (ov, z, tk, wk) = (
            whole(&[o, v, q]),
            whole(&[ni, v, q]),
            whole(&[ni, o, o, v]),
            whole(&[o, o, ni, o]),
        );
        let xy = whole(&[ni, o, v, v]);
        [
            // C1: u(R) rows I, F̃_ov; u rows I, F̃ˣ_ov → σ1 rows I.
            ("ikac,kc->ia", rows, whole(&[o, v]), r1),
            ("ikac,kc->ia", swap(rows), whole(&[o, v]), r1),
            // (ki|lc): B_ov, B̃_oo (or B̃ˣ_oo) rows I → T.
            ("lcQ,ikQ->iklc", ov, oo_i, tk),
            // B1: T, u(R) or u → σ1 rows I.
            ("iklc,klac->ia", tk, all, r1),
            ("iklc,klac->ia", tk, swap(all), r1),
            // Z, Zᴿ: u or u(R) columns I, B_ov.
            ("kicd,kcQ->idQ", cols, ov, z),
            ("kicd,kcQ->idQ", swap(cols), ov, z),
            // X, Xˣ: t2 or R2 columns I, (ia|jb).
            ("liad,lkcd->ikac", cols, all, xy),
            // (ai|kc): B̃_vo (or B̃ˣ_vo) rows I, B_ov → Y.
            ("iaQ,kcQ->ikac", vo_i, ov, xy),
            // Y's L: u or u(R) rows I, (ia|jb) twice.
            ("ilad,lkdc->ikac", rows, all, xy),
            ("ilad,lkdc->ikac", swap(rows), all, xy),
            ("ilad,lkcd->ikac", rows, all, xy),
            ("ilad,lkcd->ikac", swap(rows), all, xy),
            // (ai|bj)ˣ: B̃_vo rows I, B̃_vo, one of them first-order → Ŝˣ rows I.
            ("iaQ,jbQ->ijab", vo_i, whole(&[o, v, q]), rows),
            // W, Wˣ: B̃_oo rows I, B̃_oo; (ia|jb), t2 or R2 rows I.
            ("ikQ,jlQ->klij", oo_i, whole(&[o, o, q]), wk),
            ("klcd,ijcd->klij", all, rows, wk),
            // B2: W or Wˣ, R2 or t2 → Ŝˣ rows I.
            ("klij,klab->ijab", wk, all, rows),
            // C2: X or Xˣ, R2 or t2 → Ŝˣ rows I, twice.
            ("ikac,kjbc->ijab", xy, all, rows),
            ("ikbc,kjac->ijab", xy, all, rows),
            // D2: Y, u(R); Yˣ, u → Ŝˣ rows I.
            ("ikac,jkbc->ijab", xy, all, rows),
            ("ikac,jkbc->ijab", xy, swap(all), rows),
            // E2: R2 or t2 rows I, F′_vv or F′ˣ_vv; F′_oo or F′ˣ_oo.
            ("ijac,bc->ijab", rows, whole(&[v, v]), rows),
            ("ikab,kj->ijab", rows, whole(&[o, o]), rows),
        ]
    }

    /// The task's contractions over the virtual block A `(a0, na)` of a
    /// virtual slab as the scratch holds it: A1's and `(ki|ac)`'s.
    fn block_specs(&self, (i0, ni): (usize, usize), (a0, na): (usize, usize)) -> [Spec; 2] {
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let vv_a = if self.resident() {
            Block::of(&[v, v, q], &[a0, 0, 0], &[na, v, q])
        } else {
            Block::whole(&[na, v, q])
        };
        [
            // A1: a virtual slab's block A, Z or Zᴿ → σ1 rows I, columns A.
            (
                "adQ,idQ->ia",
                vv_a,
                Block::whole(&[ni, v, q]),
                Block::of(&[o, v], &[i0, a0], &[ni, na]),
            ),
            // (ki|ac): a virtual slab's block A, B̃_oo (or B̃ˣ_oo) rows I → X columns A.
            (
                "acQ,ikQ->ikac",
                vv_a,
                Block::of(&[o, o, q], &[i0, 0, 0], &[ni, o, q]),
                Block::of(&[ni, o, v, v], &[0, 0, a0, 0], &[ni, o, na, v]),
            ),
        ]
    }

    /// [`phi`](RightPhase::phi)'s contractions: Φᴿ_bc's and Φᴿ_kj's, each
    /// over R2 and over R2 with its virtual pair exchanged.
    fn phi_specs(&self) -> [Spec; 4] {
        let (o, v) = (self.n_act, self.n_vir);
        let all = Block::whole(&[o, o, v, v]);
        let swapped = all.permuted(&[0, 1, 3, 2]);
        let (vv, oo) = (Block::whole(&[v, v]), Block::whole(&[o, o]));
        [
            ("klbd,klcd->bc", all, all, vv),
            ("klbd,klcd->bc", swapped, all, vv),
            ("ljcd,kldc->kj", all, all, oo),
            ("ljcd,kldc->kj", swapped, all, oo),
        ]
    }

    /// Enqueue one GPU's share of the phase on `gpu`'s stream: `share` is
    /// `(k, n)`, GPU `k` of the `n` the phase is dealt over, and its tasks
    /// are those whose index, I ascending, is `k mod n`. Each writes its
    /// rows I of `out`, in [`ResidualPhase::run_share`]'s layout: Ŝˣ's,
    /// `out[(i, j, a, b)]` at `b + v (a + v (j + o i))`, then σ1's, `σ_i^a`
    /// at `o² v² + a + v i`. Nothing else of `out` is written, and nothing
    /// comes down: the caller downloads each GPU's `out` and
    /// [`gather`](RightPhase::gather)s them.
    ///
    /// The operands, each on this GPU, in the residual phase's layouts
    /// ([`ResidualPhase::run_share`]):
    ///
    /// - `amplitudes`: t2 and `u = 2 t2 − t2ᵀ` at the converged amplitudes,
    ///   then R2, `R_ij^ab = R_ji^ba`, all `o × o × v × v`.
    /// - `integrals`: the undressed `(ia|jb)`, then `B̃_oo`, `B_ov` and
    ///   `B̃_vo` at t1.
    /// - `first_order`: `B̃ˣ_oo` and `B̃ˣ_vo` along R1, in `B̃_oo`'s and
    ///   `B̃_vo`'s layouts (`fb_cc::ccsd::dress::Dressed`).
    /// - `fock`: `F̃_ov` (`o × v`), `F′_oo = F̃_oo + Φ_oo` (`[k, j]`) and
    ///   `F′_vv = F̃_vv − Φ_vv` (`[b, c]`) at t.
    /// - `fock_x`: `F̃ˣ_ov` (`o × v`), `F̃ˣ_vo` (`v × o`), `F′ˣ_oo = F̃ˣ_oo
    ///   + Φᴿ_oo` and `F′ˣ_vv = F̃ˣ_vv − Φᴿ_vv`, Φᴿ [`phi`](RightPhase::phi)'s.
    ///
    /// `vv` is `[B̃_vv, B̃ˣ_vv]` ([`Vv`]), `B̃_Q,ac` at `Q + n_aux (c + v a)`:
    /// both on the device for a phase cut [`in_place`](RightPhase::in_place),
    /// read where they are; otherwise both host slabs, which the share
    /// uploads into `scratch` through `staging` on `ring`, as the residual
    /// phase uploads its one (`docs/gpu_layer.md`, "The runtime"). `scratch`
    /// is [`device_len`](RightPhase::device_len) doubles and `staging`
    /// [`staging_len`](RightPhase::staging_len); neither's contents on
    /// entry are read.
    ///
    /// # Errors
    /// A contraction's, a permute's or an upload's failure, or a fault a
    /// wait on the staging's copy surfaces; the staging is then leaked,
    /// since a copy of it may still run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        vv.iter().all(|s| s.len() == self.n_vir * self.n_vir * self.n_aux
            && s.on_device() == (self.vir_width == 0)),
        "both virtual slabs are n_vir × n_vir × n_aux, on the device for a phase cut in place"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.out_len(), out.len()),
        "the scratch, the staging and the result hold what the phase declared"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the phase's operands and buffers"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the operands grouped as the page groups them"
    )]
    pub fn run_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        vv: [Vv<'_>; 2],
        amplitudes: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        integrals: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        first_order: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        fock: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        fock_x: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        let (t2, u, r2) = amplitudes;
        let along = Along::R2 {
            r2: part(r2, 0, r2.len()),
            fock: [
                part(fock.0, 0, fock.0.len()),
                part(fock.1, 0, fock.1.len()),
                part(fock.2, 0, fock.2.len()),
            ],
        };
        self.run(
            (share, gpu, ring),
            staging,
            vv,
            (t2, u),
            integrals,
            first_order,
            along,
            fock_x,
            scratch,
            out,
        )
    }

    /// [`run_share`](RightPhase::run_share)'s body, its first order beyond
    /// the dressed blocks `along`'s: R2's terms for the right sigma; for
    /// the amplitudes' tangent ξ none of R2's, and beside the dressed
    /// blocks' each term's in the ov block, `Bˣ_ov` in `Z`, `(ki|lc)` and
    /// `(ai|kc)`, `(ia|jb)ˣ` in W, X and Y's L (Φ's is the caller's, in
    /// F′ˣ).
    #[allow(
        clippy::too_many_arguments,
        reason = "the phase's operands and buffers"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the operands grouped as the page groups them"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "every term of the page, each in its two families"
    )]
    pub(crate) fn run<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        (share, gpu, ring): ((usize, usize), &GpuResources, &ForkStream),
        staging: H,
        vv: [Vv<'_>; 2],
        amplitudes: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        integrals: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        first_order: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        along: Along<'_>,
        fock_x: (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
        ),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let (k, n_gpus) = share;
        let (t2, u) = amplitudes;
        let (g, oo, ov, vo) = integrals;
        let (oo_x, vo_x) = first_order;
        let (fx_ov, fx_vo, fpx_oo, fpx_vv) = fock_x;
        let (sigma, tangent) = match along {
            Along::R2 { r2, fock } => (Some((r2, fock)), None),
            Along::Ov { ov_x, g_x } => (None, Some((ov_x, g_x))),
        };
        let [lz, _, lt, lw, _, lx, _, _, _, lvv, _, _] = self.parts();
        let (mut z, mut rest) = split_at_mut(scratch, lz);
        let (mut zr, mut rest) = split_at_mut(&mut rest, lz);
        let (mut tk, mut rest) = split_at_mut(&mut rest, lt);
        let (mut wk, mut rest) = split_at_mut(&mut rest, lw);
        let (mut wkx, mut rest) = split_at_mut(&mut rest, lw);
        let (mut x, mut rest) = split_at_mut(&mut rest, lx);
        let (mut xx, mut rest) = split_at_mut(&mut rest, lx);
        let (mut y, mut rest) = split_at_mut(&mut rest, lx);
        let (mut yx, mut rest) = split_at_mut(&mut rest, lx);
        let (mut vv_d, mut rest) = split_at_mut(&mut rest, lvv);
        let (mut vvx_d, mut cs) = split_at_mut(&mut rest, lvv);
        let (mut s, mut r1) = split_at_mut(out, self.amplitudes());
        // One contraction of the page's: α, its spec, its operands, β, its target.
        macro_rules! c {
            ($alpha:expr, $spec:expr, $a:expr, $b:expr, $beta:expr, $out:expr) => {
                contract(
                    gpu,
                    $alpha,
                    $spec.0,
                    ($a, &$spec.1),
                    ($b, &$spec.2),
                    $beta,
                    ($out, &$spec.3),
                    &mut cs,
                )?
            };
        }
        let run = v * q;
        let (hosts, nv) = match vv {
            [Vv::Host(vv), Vv::Host(vvx)] => ([vv, vvx], self.vir_width),
            _ => ([&[][..], &[][..]], v),
        };
        let mut staging = Ring::Home(staging);
        let mut first = true;
        for (_, (i0, ni)) in self.tasks().filter(|&(p, _)| p % n_gpus == k) {
            if self.vir_width == v && first {
                let dst = &mut part_mut(&mut vv_d, 0, run * v);
                staging = Ring::upload(gpu.stream(), ring, staging.fill(hosts[0])?, dst, true)?;
                let dst = &mut part_mut(&mut vvx_d, 0, run * v);
                staging = Ring::upload(gpu.stream(), ring, staging.fill(hosts[1])?, dst, true)?;
            }
            first = false;
            let [
                c1,
                c1t,
                tki,
                b1,
                b1t,
                zi,
                zit,
                xi,
                yai,
                y1,
                y1t,
                y2,
                y2t,
                sai,
                w1,
                w2,
                b2,
                c2a,
                c2b,
                d2,
                d2t,
                e2a,
                e2b,
            ] = self.task_specs((i0, ni));

            // The singles: D1ˣ, C1ˣ, B1ˣ, Z and Zᴿ (or Zˣ), then A1ˣ beside
            // (ki|ac)~ and (ki|ac)ˣ by virtual block.
            let d1 = Block::of(&[v, o], &[0, i0], &[v, ni]).permuted(&[1, 0]);
            permute(gpu, 1.0, (fx_vo, &d1), 0.0, (&mut r1, &c1.3))?;
            if let Some((r2, [f_ov, ..])) = sigma {
                c!(2.0, c1, &r2, &f_ov, 1.0, &mut r1);
                c!(-1.0, c1t, &r2, &f_ov, 1.0, &mut r1);
            }
            c!(1.0, c1, u, fx_ov, 1.0, &mut r1);
            if let Some((r2, _)) = sigma {
                c!(1.0, tki, ov, oo, 0.0, &mut tk);
                c!(-2.0, b1, &tk, &r2, 1.0, &mut r1);
                c!(1.0, b1t, &tk, &r2, 1.0, &mut r1);
            }
            c!(1.0, tki, ov, oo_x, 0.0, &mut tk);
            if let Some((ov_x, _)) = tangent {
                c!(1.0, tki, &ov_x, oo, 1.0, &mut tk);
            }
            c!(-1.0, b1, &tk, u, 1.0, &mut r1);
            c!(1.0, zi, u, ov, 0.0, &mut z);
            match along {
                Along::R2 { r2, .. } => {
                    c!(2.0, zi, &r2, ov, 0.0, &mut zr);
                    c!(-1.0, zit, &r2, ov, 1.0, &mut zr);
                }
                Along::Ov { ov_x, .. } => c!(1.0, zi, u, &ov_x, 0.0, &mut zr),
            }
            for a0 in (0..v).step_by(nv) {
                let na = nv.min(v - a0);
                if !self.resident() {
                    let at = &hosts[0][run * a0..][..run * na];
                    let dst = &mut part_mut(&mut vv_d, 0, run * na);
                    staging = Ring::upload(gpu.stream(), ring, staging.fill(at)?, dst, true)?;
                    let at = &hosts[1][run * a0..][..run * na];
                    let dst = &mut part_mut(&mut vvx_d, 0, run * na);
                    staging = Ring::upload(gpu.stream(), ring, staging.fill(at)?, dst, true)?;
                }
                // The rows block A's contractions read: the caller's in
                // place, else the scratch's.
                let (rows, rows_x) = match vv {
                    [Vv::Device(held), Vv::Device(held_x)] => (held, held_x),
                    _ => (part(&vv_d, 0, lvv), part(&vvx_d, 0, lvv)),
                };
                let [a1, kiac] = self.block_specs((i0, ni), (a0, na));
                c!(1.0, a1, &rows_x, &z, 1.0, &mut r1);
                c!(1.0, a1, &rows, &zr, 1.0, &mut r1);
                if sigma.is_some() {
                    c!(1.0, kiac, &rows, oo, 0.0, &mut x);
                }
                c!(1.0, kiac, &rows_x, oo, 0.0, &mut xx);
                c!(1.0, kiac, &rows, oo_x, 1.0, &mut xx);
            }

            // Y = 2 (ai|kc)~ − (ki|ac)~ + ½ Σ_ld u_il^ad L_ldkc and
            // X = (ki|ac)~ − ½ Σ_ld t_li^ad (kd|lc), which only R2's terms
            // read, then their first-order pairs, for i in I.
            let whole_xy = Block::whole(&[ni, o, v, v]);
            if sigma.is_some() {
                permute(gpu, -1.0, (&x, &whole_xy), 0.0, (&mut y, &whole_xy))?;
            }
            permute(gpu, -1.0, (&xx, &whole_xy), 0.0, (&mut yx, &whole_xy))?;
            if let Some((r2, _)) = sigma {
                c!(-0.5, xi, t2, g, 1.0, &mut x);
                c!(-0.5, xi, &r2, g, 1.0, &mut xx);
                c!(2.0, yai, vo, ov, 1.0, &mut y);
            }
            c!(2.0, yai, vo_x, ov, 1.0, &mut yx);
            if let Some((r2, _)) = sigma {
                c!(1.0, y1, u, g, 1.0, &mut y);
                c!(-0.5, y2, u, g, 1.0, &mut y);
                c!(2.0, y1, &r2, g, 1.0, &mut yx);
                c!(-1.0, y1t, &r2, g, 1.0, &mut yx);
                c!(-1.0, y2, &r2, g, 1.0, &mut yx);
                c!(0.5, y2t, &r2, g, 1.0, &mut yx);
            }
            if let Some((ov_x, g_x)) = tangent {
                c!(-0.5, xi, t2, &g_x, 1.0, &mut xx);
                c!(2.0, yai, vo, &ov_x, 1.0, &mut yx);
                c!(1.0, y1, u, &g_x, 1.0, &mut yx);
                c!(-0.5, y2, u, &g_x, 1.0, &mut yx);
            }

            // W = (ki|lj)~ + Σ_cd t_ij^cd (kc|ld), which only R2's terms
            // read, and Wˣ.
            if sigma.is_some() {
                c!(1.0, w1, oo, oo, 0.0, &mut wk);
                c!(1.0, w2, g, t2, 1.0, &mut wk);
            }
            c!(1.0, w1, oo_x, oo, 0.0, &mut wkx);
            c!(1.0, w1, oo, oo_x, 1.0, &mut wkx);
            match along {
                Along::R2 { r2, .. } => c!(1.0, w2, g, &r2, 1.0, &mut wkx),
                Along::Ov { g_x, .. } => c!(1.0, w2, &g_x, t2, 1.0, &mut wkx),
            }

            // Ŝˣ rows I: ½ (ai|bj)ˣ, ½ B2ˣ, C2ˣ, D2ˣ, E2ˣ, R2's terms beside
            // their partners'.
            c!(0.5, sai, vo_x, vo, 0.0, &mut s);
            c!(0.5, sai, vo, vo_x, 1.0, &mut s);
            if let Some((r2, _)) = sigma {
                c!(0.5, b2, &wk, &r2, 1.0, &mut s);
            }
            c!(0.5, b2, &wkx, t2, 1.0, &mut s);
            if let Some((r2, _)) = sigma {
                c!(-0.5, c2a, &x, &r2, 1.0, &mut s);
            }
            c!(-0.5, c2a, &xx, t2, 1.0, &mut s);
            if let Some((r2, _)) = sigma {
                c!(-1.0, c2b, &x, &r2, 1.0, &mut s);
            }
            c!(-1.0, c2b, &xx, t2, 1.0, &mut s);
            if let Some((r2, _)) = sigma {
                c!(1.0, d2, &y, &r2, 1.0, &mut s);
                c!(-0.5, d2t, &y, &r2, 1.0, &mut s);
            }
            c!(0.5, d2, &yx, u, 1.0, &mut s);
            if let Some((r2, [_, _, fp_vv])) = sigma {
                c!(1.0, e2a, &r2, &fp_vv, 1.0, &mut s);
            }
            c!(1.0, e2a, t2, fpx_vv, 1.0, &mut s);
            if let Some((r2, [_, fp_oo, _])) = sigma {
                c!(-1.0, e2b, &r2, &fp_oo, 1.0, &mut s);
            }
            c!(-1.0, e2b, t2, fpx_oo, 1.0, &mut s);
        }
        staging.home()
    }

    /// Every task's rows into `out`, [`out_len`](RightPhase::out_len) on
    /// the host, each from the result of the GPU that ran it: `shares[k]`
    /// is what GPU `k`'s [`run_share`](RightPhase::run_share) left in its
    /// `out`, read back, of a phase dealt over `shares.len()` GPUs. Every
    /// element of `out` is written.
    #[debug_requires(lt!(0, shares.len()), "a GPU's share at least")]
    #[debug_requires(
        eq!(out.len(), self.out_len()) && shares.iter().all(|s| s.as_ref().len() == out.len()),
        "out and every share are the phase's result"
    )]
    pub fn gather<S: AsRef<[f64]>>(&self, shares: &[S], out: &mut [f64]) {
        let (o, v) = (self.n_act, self.n_vir);
        let (row2, row1) = (o * v * v, v);
        let base = self.amplitudes();
        for (p, (i0, ni)) in self.tasks() {
            let from = shares[p % shares.len()].as_ref();
            for (at, len) in [(row2 * i0, row2 * ni), (base + row1 * i0, row1 * ni)] {
                out[at..at + len].copy_from_slice(&from[at..at + len]);
            }
        }
    }

    /// The rows of every task of a deal over `n` but gpu0's into `out`,
    /// this phase's result on gpu0, from `from` on the device, laid out as
    /// [`gather`](RightPhase::gather) leaves the host's: as
    /// [`ResidualPhase::gather_rest`] places the residual's. With gpu0's
    /// share run into the same `out`, every row is written. Enqueue-only;
    /// one GPU's deal places nothing.
    ///
    /// # Errors
    /// A copy's failure.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(from.len(), self.out_len()) && eq!(out.len(), self.out_len()),
        "from and out are the phase's result"
    )]
    pub fn gather_rest(
        &self,
        gpu: &GpuResources,
        n: usize,
        from: &impl DeviceSlice<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (o, v) = (self.n_act, self.n_vir);
        let (row2, row1) = (o * v * v, v);
        let base = self.amplitudes();
        for (p, (i0, ni)) in self.tasks() {
            if p % n == 0 {
                continue;
            }
            for (at, len) in [(row2 * i0, row2 * ni), (base + row1 * i0, row1 * ni)] {
                let src = part(from, at, len);
                gpu.stream()
                    .copy_device(&mut part_mut(out, at, len), &src)?;
            }
        }
        Ok(())
    }

    /// σ on `gpu`'s stream from the ladder's and this phase's: `sigma`
    /// holds `σ^lad` in its head on entry, `o × o × v × v`, and leaves
    /// with `σ_ij^ab = X_ij^ab + X_ji^ba`, `X = ½ σ^lad + Ŝˣ`, then σ1 as
    /// `right`, every task's rows of this phase's result, holds it; `swap`
    /// takes Xᵀ. That is `σ^lad + Ŝˣ + P Ŝˣ` for the symmetric `σ^lad` a
    /// symmetric R2 gives, and σ2 is exactly symmetric, one sum of the
    /// same two numbers each way round, where the residual phase's
    /// permute-add ([`ResidualPhase::sum`]) leaves `σ^lad`'s rounding
    /// unsymmetric: an antisymmetric direction it lets into the
    /// nonsymmetric Davidson's subspace has `vᵀ A v` near 0, the least
    /// real part, and stalled formaldehyde (`h2co_ccpvdz_fc`) at a
    /// residual of 2e-8 at 1e-9. Enqueue-only.
    ///
    /// # Errors
    /// A permute's or a copy's failure.
    #[debug_requires(
        eq!(right.len(), self.out_len()) && eq!(sigma.len(), self.out_len()),
        "the right phase's result and sigma are the phase's result"
    )]
    #[debug_requires(le!(self.amplitudes(), swap.len()), "swap holds σ2")]
    pub fn sum(
        &self,
        gpu: &GpuResources,
        right: &impl DeviceSlice<f64>,
        swap: &mut impl DeviceSliceMut<f64>,
        sigma: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (o, v, l2) = (self.n_act, self.n_vir, self.amplitudes());
        let (s, singles) = (part(right, 0, l2), part(right, l2, o * v));
        let (mut doubles, mut rest) = split_at_mut(sigma, l2);
        let mut swap = part_mut(swap, 0, l2);
        let whole = Block::whole(&[o, o, v, v]);
        let transposed = whole.permuted(&[1, 0, 3, 2]);
        permute(gpu, 1.0, (&s, &whole), 0.5, (&mut doubles, &whole))?;
        permute(gpu, 1.0, (&doubles, &transposed), 0.0, (&mut swap, &whole))?;
        permute(gpu, 1.0, (&swap, &whole), 1.0, (&mut doubles, &whole))?;
        gpu.stream().copy_device(&mut rest, &singles)
    }

    /// `Φᴿ_bc = Σ_kld u(R)_kl^bd (ld|kc)` into `phi_vv` (`v × v`,
    /// `[b, c]`) and `Φᴿ_kj = Σ_lcd u(R)_lj^cd (kd|lc)` into `phi_oo`
    /// (`o × o`, `[k, j]`), over `g`, the undressed `(ia|jb)`, and R2,
    /// on `gpu`'s stream: whole, once a sigma, for the host's `F′ˣ = F̃ˣ ∓
    /// Φᴿ`, as [`ResidualPhase::phi`] is Φ's once a turn. Enqueue-only.
    ///
    /// # Errors
    /// A contraction's failure.
    #[debug_requires(
        eq!(g.len(), self.amplitudes())
            && eq!(r2.len(), self.amplitudes())
            && eq!(phi_vv.len(), self.n_vir * self.n_vir)
            && eq!(phi_oo.len(), self.n_act * self.n_act)
            && le!(self.device_len(), scratch.len()),
        "(ia|jb) and R2 whole, Φᴿ's blocks whole, the scratch the phase's"
    )]
    pub fn phi(
        &self,
        gpu: &GpuResources,
        g: &impl DeviceSlice<f64>,
        r2: &impl DeviceSlice<f64>,
        phi_vv: &mut impl DeviceSliceMut<f64>,
        phi_oo: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let [vv, vvt, oo, oot] = self.phi_specs();
        for (alpha, spec, beta) in [(2.0, vv, 0.0), (-1.0, vvt, 1.0)] {
            let out = (&mut *phi_vv, &spec.3);
            contract(
                gpu,
                alpha,
                spec.0,
                (r2, &spec.1),
                (g, &spec.2),
                beta,
                out,
                scratch,
            )?;
        }
        for (alpha, spec, beta) in [(2.0, oo, 0.0), (-1.0, oot, 1.0)] {
            let out = (&mut *phi_oo, &spec.3);
            contract(
                gpu,
                alpha,
                spec.0,
                (r2, &spec.1),
                (g, &spec.2),
                beta,
                out,
                scratch,
            )?;
        }
        Ok(())
    }
}
