//! The density phase of the DF-CCSD gradient: the unrelaxed densities, the
//! generalized Fock matrix and the electronic energy.
//!
//! It forms the one-particle density D and the three-index density `Γ3_Q,pq =
//! Σ_rs Γ_pqrs B_Q,rs` from `t1`, `t2`, `λ1` and `λ2`, by blocks of the
//! t1-dressed B and undressed; and the generalized Fock matrix `F^g` and the
//! electronic energy of any D and Γ3 of that shape ([`DensityPhase`];
//! `docs/ccsd_gradient.md`, "The dressed densities", "The generalized Fock
//! matrix and the invariance"). Written from the safe wrappers alone.
//!
//! And the densities over it ([`densities`], [`finish`]), the
//! `ccsd_density` step's body, at the converged t and λ, with its cut and
//! layout beside it ([`Phases`], [`layout_of`], [`lens`], [`OnGpu`],
//! [`Gpu0`], [`Work`]).

#![forbid(unsafe_code)]

mod cut;
mod run;
mod tangent;

pub use cut::{Gpu0, OnGpu, Phases, Tenants, Work, layout_of, lens};
pub use run::{densities, finish};

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{chunk_ranges, lower_index, triangle_len};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, HostSliceMut, Part, PartMut,
    Ring, part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::identity;

use fb_recipes::einsum::{Block, contract, most_bytes, permute};

/// The closed-shell DF-CCSD gradient's density phase, cut from the device
/// bytes its caller grants: the ladder family's virtual block width and
/// regime, and the aux batch of the other two families.
///
/// With the conventions of `docs/ccsd_gradient.md` (orbitals frozen,
/// active occupied, virtual; `n_occ = n_frz + n_act`, `n_mo = n_occ +
/// n_vir`; `t` the `n_mo × n_mo` matrix whose one block is `t_ai = t_i^a`,
/// `x = 1 − t`, `y = 1 + t`, `B̃_Q = x B_Q y`), the phase forms the dressed
/// densities of "The dressed densities", `D̃ = F̄ + 2 O` and Γ̃3 block by
/// block, and undresses them:
///
/// ```text
/// D = sym(xᵀ D̃ yᵀ)        Γ3_Q = sym(xᵀ Γ̃3_Q yᵀ)        sym(z) = ½ (z + zᵀ)
/// F^g_pq = Σ_r h_pr D_rq + Σ_Qr B_Q,pr Γ3_Q,qr        E_el = Σ h D + ½ Σ Γ3 · B
/// ```
///
/// No four-index tensor past `n_act² n_vir²` is held, and Γ3 only on the
/// host, `n_aux n_mo²`, in aux rows. Three families of tasks, each task `p`
/// of a family's fixed order GPU `p mod n`'s, each slice of a result one
/// task's:
///
/// - **The ladder's part** ([`run_ladder_share`](DensityPhase::run_ladder_share)),
///   `Γ̃3_Q,ac += 2 Σ_bd M_abcd B̃_Q,bd`, `M_abcd = Σ_ij λ_ij^ab t_ij^cd`,
///   the one term of order `n_act² n_vir⁴`. A task is a row block A of
///   `width` virtuals: for each block B of the walk, B ascending, it forms
///   `M_{AB,cd}`, `|A| |B| n_vir²`, by one contraction over λ2's block and
///   `t2`, and adds its product with block B of `B̃_vv` into its rows A,
///   which are its own (the page's "virtual row block A over every block
///   B"). `B̃_vv` is resident when it fits beside a width of one, and
///   otherwise streamed a block B at a time. Its first-order part, the
///   Hessian's, is [`run_ladder_x_share`](DensityPhase::run_ladder_x_share)'s,
///   over the same tasks.
/// - **The densities** ([`run_share`](DensityPhase::run_share)). A task is a
///   batch of `batch` aux rows: it unpacks its rows of the MO store, dresses
///   them, forms every other term of Γ̃3 for its rows from the amplitude-sized
///   intermediates (u, F̄, X̄, Ȳ, W̄ and `Ō + Ōᵀ`, formed once a GPU before its
///   first task) and its rows of the ladder's part, undresses and
///   symmetrizes them, and writes its rows of Γ3. Every term of Γ̃3 is linear
///   in B̃'s row Q, so a row's Γ3 is its batch's alone. D is formed once a
///   GPU with the intermediates and brought down where the caller asks.
/// - **The generalized Fock matrix** ([`run_fock_share`](DensityPhase::run_fock_share)),
///   over any D and Γ3 of those shapes. A task is an aux batch: its share
///   `Σ_{Q ∈ batch} B_Q Γ3_Qᵀ` and `½ Σ Γ3 · B`, the first task's with
///   `h D` and `Σ h D`; the host adds the shares in task order
///   ([`gather_fock`](DensityPhase::gather_fock)).
/// - **Λ1's residual** ([`run_lambda_share`](DensityPhase::run_lambda_share)),
///   once a Λ iteration. A task is an aux batch: the densities' tasks'
///   rows of B̃ and of Γ̃3, not undressed but contracted into the batch's
///   share of the commutator's virtual-occupied element, `n_act n_vir`;
///   the host adds the shares in task order
///   ([`gather_lambda`](DensityPhase::gather_lambda)). Its tangent in
///   the integrals, the Hessian's, is
///   [`run_lambda_x_share`](DensityPhase::run_lambda_x_share)'s, and its
///   tangent in t [`run_lambda_t_share`](DensityPhase::run_lambda_t_share)'s,
///   over the same tasks.
///
/// [`homogeneous`](DensityPhase::homogeneous)'s phase drops the terms that
/// do not hold λ, the reference's and E's, from every family, so Λ1's
/// residual over a left vector is the left sigma's g1.
///
/// So the result holds no trace of the deal and is the same on any GPU
/// count. One phase serves every GPU: the caller cuts it from the smallest
/// grant any GPU has. Each family's device scratch is
/// [`device_len`](DensityPhase::device_len) doubles, the largest of the
/// three's; uploads go through one pinned staging buffer and downloads
/// through one pinned landing buffer, each a ring of one on a stream of its
/// own, as [`LadderPhase`](crate::ccsd::ladder::LadderPhase)'s.
///
/// ```
/// use fb_cc::ccsd::density::DensityPhase;
///
/// // 30 aux functions, one frozen and three active occupied orbitals, six
/// // virtuals.
/// let (q, f, o, v) = (30, 1, 3, 6);
/// let phase = DensityPhase::new(q, f, o, v, usize::MAX).unwrap();
/// assert_eq!((phase.width(), phase.batch(), phase.resident()), (3, 30, true));
/// assert_eq!((phase.ladder_tasks(), phase.batch_tasks()), (2, 1));
/// // At the least, batches of one aux row; the ladder's rows as wide as
/// // the densities' scratch at one row leaves room for.
/// let least = DensityPhase::least_bytes(q, f, o, v);
/// let phase = DensityPhase::new(q, f, o, v, least).unwrap();
/// assert_eq!(phase.batch(), 1);
/// // With many aux functions and few virtuals the ladder's rows are
/// // narrowest at the least, and B_vv streamed.
/// let (q, f, o, v) = (60, 1, 2, 5);
/// let least = DensityPhase::least_bytes(q, f, o, v);
/// let phase = DensityPhase::new(q, f, o, v, least).unwrap();
/// assert_eq!((phase.width(), phase.batch(), phase.resident()), (1, 1, false));
/// // A byte under it is refused, naming both.
/// let refused = DensityPhase::new(q, f, o, v, least - 1).unwrap_err();
/// assert!(refused.to_string().contains(&format!("{} bytes", least - 1)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DensityPhase {
    n_aux: usize,
    n_frz: usize,
    n_act: usize,
    n_vir: usize,
    width: usize,
    resident: bool,
    batch: usize,
    homogeneous: bool,
}

/// Where an operand of an [`Op`] lies: one of the four amplitude inputs,
/// `t1`, `t2`, `λ1`, `λ2`, or a slot of the scratch from an offset.
#[derive(Clone, Copy)]
enum At {
    In(usize),
    Slot(usize, usize),
}

const T1: At = At::In(0);
const T2: At = At::In(1);
const L1: At = At::In(2);
const L2: At = At::In(3);

/// One enqueue of a family's list: a zero of a slot, a permute-add or a
/// contraction, the target a slot from an offset.
#[derive(Clone, Copy)]
enum Op {
    Zero(usize),
    Permute(f64, (At, Block), f64, (usize, usize, Block)),
    Contract(
        f64,
        &'static str,
        (At, Block),
        (At, Block),
        f64,
        (usize, usize, Block),
    ),
}

/// What [`DensityPhase::densities`] makes of each batch: its rows of Γ3;
/// its share of g1, h's term on the first batch; or its share of g1's
/// tangent at the first-order dressed rows `rows`, in Γ3's layout, the
/// ladder's first-order part `lad_x`, in `lad`'s, and the first-order
/// dressed core Hamiltonian `h_x`.
#[derive(Clone, Copy)]
enum Batch<'a> {
    Gamma,
    Lambda(&'a [f64]),
    Tangent {
        rows: &'a [f64],
        lad_x: &'a [f64],
        h_x: &'a [f64],
    },
}

// The densities' slots, in the scratch's order; `IN` holds a batch's rows
// of B, then its rows of the ladder's part, as one upload.
const IN: usize = 0;
const BT: usize = 1;
const G: usize = 2;
const H: usize = 3;
const ZB: usize = 4;
const VB: usize = 5;
const Z: usize = 6;
const V: usize = 7;
const JQ: usize = 8;
const PQ: usize = 9;
const U: usize = 10;
const XB: usize = 11;
const YB: usize = 12;
const OB: usize = 13;
const OS: usize = 14;
const WB: usize = 15;
const FB: usize = 16;
const XM: usize = 17;
const YM: usize = 18;
const SLOTS: usize = 19;

/// The ops of [`DensityPhase::batch_ops`] that form B̃ and Γ̃3, before
/// the undressing.
const BLOCKS: usize = 29;

impl DensityPhase {
    /// The fewest device bytes the phase runs at, [`DensityPhase::new`]'s
    /// floor: the ladder's rows of one virtual with `B̃_vv` streamed, and
    /// batches of one aux row, each family's scratch at that cut, the
    /// largest of the three. `usize::MAX` when a contraction's extents pass
    /// its 32-bit gemm's or the bytes a `usize`.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual at least"
    )]
    #[must_use]
    pub fn least_bytes(n_aux: usize, n_frz: usize, n_act: usize, n_vir: usize) -> usize {
        let phase = DensityPhase {
            n_aux,
            n_frz,
            n_act,
            n_vir,
            width: 1,
            resident: false,
            batch: 1,
            homogeneous: false,
        };
        phase
            .ladder_len(1, false)
            .max(phase.batch_len(1))
            .max(phase.fock_len(1))
            .saturating_mul(size_of::<f64>())
    }

    /// The phase over `n_frz` frozen and `n_act` active occupied orbitals,
    /// `n_vir` virtuals and `n_aux` auxiliary functions, within
    /// `device_bytes` of device scratch: the ladder's rows resident at the
    /// widest block that fits when `B̃_vv` fits whole beside a width of one,
    /// streamed at the widest that fits otherwise, a block at most `n_act`
    /// virtuals wide so `M`'s block is never past `t2`; and the widest aux
    /// batch the densities and the generalized Fock matrix both fit at.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under [`least_bytes`](DensityPhase::least_bytes),
    /// naming both: the caller adds the name of the limit it cut the grant
    /// from.
    #[debug_requires(
        lt!(0, n_aux) && lt!(0, n_act) && lt!(0, n_vir),
        "an aux function, an active occupied orbital and a virtual at least"
    )]
    #[debug_requires(
        fits_i32!(n_aux) && fits_i32!(n_frz + n_act + n_vir),
        "the dimensions fit the gemm's 32-bit ones"
    )]
    pub fn new(
        n_aux: usize,
        n_frz: usize,
        n_act: usize,
        n_vir: usize,
        device_bytes: usize,
    ) -> Result<DensityPhase> {
        let least = DensityPhase::least_bytes(n_aux, n_frz, n_act, n_vir);
        if device_bytes < least {
            return Err(Error::config(format!(
                "the CCSD density phase's grant is {device_bytes} bytes, under the {least} it runs at"
            )));
        }
        let words = device_bytes / size_of::<f64>();
        let mut phase = DensityPhase {
            n_aux,
            n_frz,
            n_act,
            n_vir,
            width: 1,
            resident: false,
            batch: 1,
            homogeneous: false,
        };
        let widest = |resident| {
            (1..=n_act.min(n_vir))
                .rev()
                .find(|&w| phase.ladder_len(w, resident) <= words)
        };
        // A grant at the least holds width one streamed, by construction.
        (phase.width, phase.resident) = (widest(true).map(|w| (w, true)))
            .or_else(|| widest(false).map(|w| (w, false)))
            .unwrap_or((1, false));
        // Each family's length grows with the batch: the widest that fits.
        let fits = |nb: usize| phase.batch_len(nb).max(phase.fock_len(nb)) <= words;
        phase.batch = widest_in(1, n_aux, fits).unwrap_or(1);
        Ok(phase)
    }

    /// The phase with D̃'s and Γ̃3's terms that do not hold λ off: the
    /// reference's, `2 O` in D̃ and `4 J̃_Q δ_kl − 2 B̃_Q,lk` in Γ̃3's
    /// occupied block, and E's, `u` in Ō (`docs/eom_ccsd.md`, "The left
    /// sigma"). Every remaining term is linear in `(λ1, λ2)`, so
    /// [`run_lambda_share`](DensityPhase::run_lambda_share) with a left
    /// vector in λ's place forms g1's part of the left sigma, `g1(L) −
    /// g1(0)`, and [`run_share`](DensityPhase::run_share) D's and Γ3's
    /// parts linear in λ, `D(λ) − D(0)` and `Γ3(λ) − Γ3(0)`. The ladder's
    /// part and `F^g` are as they are; the cut is this phase's.
    ///
    /// ```
    /// use fb_cc::ccsd::density::DensityPhase;
    ///
    /// let phase = DensityPhase::new(30, 1, 3, 6, usize::MAX).unwrap();
    /// let left = phase.homogeneous();
    /// assert_ne!(left, phase);
    /// assert_eq!((left.batch(), left.device_len()), (phase.batch(), phase.device_len()));
    /// ```
    #[must_use]
    pub fn homogeneous(self) -> Self {
        DensityPhase {
            homogeneous: true,
            ..self
        }
    }

    /// The virtuals a row block of the ladder's part holds.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Whether `B̃_vv` is held whole on the device through the ladder's
    /// part; otherwise each block B is uploaded in turn.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.resident
    }

    /// The aux rows a batch of the densities and of the generalized Fock
    /// matrix holds.
    #[must_use]
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// The row blocks of the ladder's part, its tasks.
    #[must_use]
    pub fn ladder_tasks(&self) -> usize {
        self.n_vir.div_ceil(self.width)
    }

    /// The aux batches, the tasks of the densities and of the generalized
    /// Fock matrix.
    #[must_use]
    pub fn batch_tasks(&self) -> usize {
        self.n_aux.div_ceil(self.batch)
    }

    /// The device scratch each `run_*` takes, in doubles, so eight times it
    /// is the bytes the phase uses of its grant: the largest of the three
    /// families'.
    #[must_use]
    pub fn device_len(&self) -> usize {
        self.ladder_len(self.width, self.resident)
            .max(self.batch_len(self.batch))
            .max(self.fock_len(self.batch))
    }

    /// The pinned staging each `run_*` takes, in doubles: a block of
    /// `B̃_vv`'s rows, a batch's unpacked rows of B with its rows of the
    /// ladder's part, the unit matrix, and a batch's rows of B and of Γ3
    /// with h and D, whichever is largest.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        let (n, v, nb) = (self.n_mo(), self.n_vir, self.batch);
        (self.n_aux * v * self.width)
            .max(nb * (n * n + v * v))
            .max(2 * nb * n * n + 2 * n * n)
    }

    /// The pinned landing each `run_*` takes, in doubles: a row block of
    /// the ladder's part, a batch's rows of Γ3, D, or a share of the
    /// generalized Fock matrix with its energy, whichever is largest.
    #[must_use]
    pub fn landing_len(&self) -> usize {
        let n = self.n_mo();
        (self.width * self.n_vir * self.n_aux)
            .max(self.batch * n * n)
            .max(n * n + 1)
    }

    /// The doubles of the host buffer [`deal_fock`](DensityPhase::deal_fock)
    /// cuts and [`gather_fock`](DensityPhase::gather_fock) reads: each
    /// batch's energy and `n_mo²` share, in task order.
    #[must_use]
    pub fn fock_shares_len(&self) -> usize {
        let n = self.n_mo();
        self.batch_tasks() * (n * n + 1)
    }

    /// The orbitals.
    fn n_mo(&self) -> usize {
        self.n_frz + self.n_act + self.n_vir
    }

    /// The row blocks of the ladder's part in order, each its first
    /// virtual and width.
    fn row_blocks(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        chunk_ranges(0..self.n_vir, self.width).map(|block| (block.start, block.len()))
    }

    /// The aux batches in order, each its first row and row count.
    fn batches(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        chunk_ranges(0..self.n_aux, self.batch).map(|batch| (batch.start, batch.len()))
    }

    /// `host` cut into the tasks' parts of `lens` doubles in order, dealt
    /// over `n` GPUs: element `k` is GPU `k`'s, the tasks `p ≡ k (mod n)`.
    fn deal_by(
        n: usize,
        host: &mut [f64],
        lens: impl Iterator<Item = usize>,
    ) -> Vec<Vec<&mut [f64]>> {
        let mut dealt: Vec<Vec<_>> = (0..n).map(|_| Vec::new()).collect();
        let mut rest = host;
        for (p, len) in lens.enumerate() {
            let (task, tail) = rest.split_at_mut(len);
            dealt[p % n].push(task);
            rest = tail;
        }
        dealt
    }

    // ---- The ladder's part ------------------------------------------------

    /// The ladder's two contractions at row blocks `a` and `b` virtuals
    /// wide, `B̃_vv`'s block B at `b_at` of slot 0: `M` into slot 1, and its
    /// product with the block into slot 2, written over at the rows' first
    /// product and added to after it.
    fn ladder_ops(
        &self,
        (a0, wa): (usize, usize),
        (b0, wb): (usize, usize),
        b_at: usize,
        first: bool,
    ) -> [Op; 2] {
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let beta = if first { 0.0 } else { 1.0 };
        [
            Op::Contract(
                1.0,
                "ijab,ijcd->abcd",
                (
                    L2,
                    Block::of(&[o, o, v, v], &[0, 0, a0, b0], &[o, o, wa, wb]),
                ),
                (T2, Block::whole(&[o, o, v, v])),
                0.0,
                (1, 0, Block::whole(&[wa, wb, v, v])),
            ),
            Op::Contract(
                2.0,
                "abcd,bdQ->acQ",
                (At::Slot(1, 0), Block::whole(&[wa, wb, v, v])),
                (At::Slot(0, b_at), Block::whole(&[wb, v, q])),
                beta,
                (2, 0, Block::whole(&[wa, v, q])),
            ),
        ]
    }

    /// The ladder family's scratch at width `w`, in doubles: `B̃_vv` whole
    /// or a block, `M`'s block, the rows' product and the contractions'
    /// scratch.
    fn ladder_len(&self, w: usize, resident: bool) -> usize {
        let (q, v) = (self.n_aux, self.n_vir);
        let b_len = if resident { q * v * v } else { q * v * w };
        let ops = self.ladder_ops((0, w), (0, w), 0, true);
        let Some(scratch) = scratch_len(&ops) else {
            return usize::MAX;
        };
        b_len + w * w * v * v + w * v * q + scratch
    }

    /// The host ends of the ladder's part, dealt over `n` GPUs: element
    /// `k` is GPU `k`'s, what its
    /// [`run_ladder_share`](DensityPhase::run_ladder_share) takes, the row
    /// blocks `p ≡ k (mod n)` in order, each its part of `lad`.
    ///
    /// `lad` is the ladder's part of `Γ̃3_vv`, `n_vir × n_vir × n_aux` with
    /// `Γ̃3_Q,ac` at `Q + n_aux (c + n_vir a)`, `B̃_vv`'s layout, so a row
    /// block is one run. Its contents are not read.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(lad.len(), self.n_aux * self.n_vir * self.n_vir),
        "lad is n_vir × n_vir × n_aux"
    )]
    #[must_use]
    pub fn deal_ladder<'a>(&self, n: usize, lad: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let run = self.n_vir * self.n_aux;
        DensityPhase::deal_by(n, lad, self.row_blocks().map(|(_, w)| w * run))
    }

    /// Enqueue one GPU's share of the ladder's part on `gpu`'s stream and
    /// bring its rows down: `share` is `(k, n)`, GPU `k` of `n`, its tasks
    /// the row blocks `p ≡ k (mod n)`, and `tasks` their host ends as
    /// [`deal_ladder`](DensityPhase::deal_ladder) cut them. A share with no
    /// task does nothing.
    ///
    /// `b_vv` is `B̃_vv` on the host in its layout, `B̃_Q,ac` at
    /// `Q + n_aux (c + n_vir a)` ([`LadderPhase::run_share`]'s); `t2` and
    /// `l2` are `t2` and λ2 on the device, `n_act × n_act × n_vir × n_vir`
    /// row-major. `scratch` is [`device_len`](DensityPhase::device_len)
    /// doubles, `staging` and `landing`
    /// [`staging_len`](DensityPhase::staging_len) and
    /// [`landing_len`](DensityPhase::landing_len); none's contents are
    /// read, and both pinned buffers are handed back, staging first. The
    /// rings are [`LadderPhase::run_share`]'s, on `ring`.
    ///
    /// [`LadderPhase::run_share`]: crate::ccsd::ladder::LadderPhase::run_share
    ///
    /// # Errors
    /// An enqueue's failure, or a fault a wait on a pinned buffer's copy
    /// surfaces; the buffer is then leaked, since a copy of it may still
    /// run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(b_vv.len(), self.n_aux * self.n_vir * self.n_vir),
        "B_vv is n_aux × n_vir × n_vir"
    )]
    #[debug_requires(
        eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t2 and λ2 are n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_ladder_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        b_vv: &[f64],
        t2: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let terms = [(b_vv, part(t2, 0, t2.len()))];
        let l2 = part(l2, 0, l2.len());
        self.ladder_terms(
            share,
            gpu,
            ring,
            (staging, landing),
            &terms,
            l2,
            scratch,
            tasks,
        )
    }

    /// Enqueue one GPU's share of the ladder's first-order part on `gpu`'s
    /// stream and bring its rows down into `tasks`, cut as
    /// [`deal_ladder`](DensityPhase::deal_ladder) cuts the ladder's part:
    ///
    /// ```text
    /// Γ̃3^(x)_Q,ac = 2 Σ_bd M^(x)_abcd B̃_Q,bd + 2 Σ_bd M_abcd B̃^(x)_Q,bd        M^(x)_abcd = Σ_ij λ_ij^ab t^x_ij^cd
    /// ```
    ///
    /// `b_vv_x` is the first-order `B̃^(x)_vv` and `tangent` the first
    /// term's `B̃_vv` and `t2^x` on the device, both in
    /// [`run_ladder_share`](DensityPhase::run_ladder_share)'s layouts, the
    /// rest its. With `tangent` none the part is the second term alone, M
    /// against a first-order vv block at `t2^x = 0`. A row block's terms
    /// add in order, the first's blocks B ascending, then the second's,
    /// each block streamed through the staging; with `tangent` none the
    /// run is [`run_ladder_share`](DensityPhase::run_ladder_share)'s at
    /// `b_vv_x`.
    ///
    /// # Errors
    /// [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(b_vv_x.len(), self.n_aux * self.n_vir * self.n_vir),
        "B̃^(x)_vv is n_aux × n_vir × n_vir"
    )]
    #[debug_requires(
        tangent.is_none_or(|(b_vv, t2x)| {
            b_vv.len() == self.n_aux * self.n_vir * self.n_vir && t2x.len() == t2.len()
        }),
        "B̃_vv is n_aux × n_vir × n_vir and t2^x t2's length"
    )]
    #[debug_requires(
        eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t2 and λ2 are n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_ladder_x_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        b_vv_x: &[f64],
        tangent: Option<(&[f64], Part<'_, f64>)>,
        t2: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let second = (b_vv_x, part(t2, 0, t2.len()));
        let l2 = part(l2, 0, l2.len());
        let buffers = (staging, landing);
        match tangent {
            Some(first) => {
                let terms = [first, second];
                self.ladder_terms(share, gpu, ring, buffers, &terms, l2, scratch, tasks)
            }
            None => self.ladder_terms(share, gpu, ring, buffers, &[second], l2, scratch, tasks),
        }
    }

    /// The ladder's share over `terms`, each a host `B̃_vv` and the device
    /// `t2` its M contracts: each row block's sum of every term's products
    /// in order. `B̃_vv` is held whole only for one term in the resident
    /// regime, and streamed a block at a time otherwise.
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    fn ladder_terms<S, L>(
        &self,
        (k, n_gpus): (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        (staging, landing): (S, L),
        terms: &[(&[f64], Part<'_, f64>)],
        l2: Part<'_, f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let (q, v, w) = (self.n_aux, self.n_vir, self.width);
        if tasks.is_empty() {
            return Ok((staging, landing));
        }
        let run = q * v;
        let b_len = if self.resident { run * v } else { run * w };
        let resident = self.resident && terms.len() == 1;
        let mut whole = part_mut(scratch, 0, self.device_len());
        let (b, mut rest) = split_at_mut(&mut whole, b_len);
        let (m, mut rest) = split_at_mut(&mut rest, w * w * v * v);
        let (out, cs) = split_at_mut(&mut rest, w * v * q);
        let mut slots = [Some(b), Some(m), Some(out), Some(cs)];
        let mut staging = Ring::Home(staging);
        let mut landing = Ring::<L, false>::Home(landing);
        let mut up = false;
        let mine = self
            .row_blocks()
            .enumerate()
            .filter(|(p, _)| p % n_gpus == k);
        for (at, (_, rows)) in mine.enumerate() {
            for (term, &(b_vv, t2)) in terms.iter().enumerate() {
                let inputs = [part(&t2, 0, 0), t2, part(&l2, 0, 0), l2];
                for cols in self.row_blocks() {
                    let (b0, wb) = cols;
                    let stage = scope!(trace, "rows");
                    if resident && !up {
                        // B_vv whole, a block at a time through the staging,
                        // the first behind what the caller enqueued.
                        let (src, dst) = (&b_vv[..run * v], slot(&mut slots, 0)?);
                        staging = Ring::upload_chunked(
                            gpu.stream(),
                            ring,
                            staging.home()?,
                            src,
                            dst,
                            true,
                        )?;
                        up = true;
                    }
                    if !resident {
                        let len = run * wb;
                        let mut host = staging.home()?;
                        host[..len].copy_from_slice(&b_vv[run * b0..][..len]);
                        let dst = &mut part_mut(slot(&mut slots, 0)?, 0, len);
                        staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                    }
                    stage.end([gpu.stream()])?;
                    let stage = scope!(trace, "ladder");
                    let b_at = if resident { run * b0 } else { 0 };
                    let first = term == 0 && b0 == 0;
                    let ops = self.ladder_ops(rows, cols, b_at, first);
                    exec(gpu, &ops, &mut slots, &inputs, 3)?;
                    stage.end([gpu.stream()])?;
                }
            }
            let len = tasks[at].len();
            landing = download(
                gpu,
                ring,
                landing,
                slots[2].as_ref(),
                len,
                at.checked_sub(1).map(|p| &mut *tasks[p]),
            )?;
        }
        let staging = staging.home()?;
        let last = tasks.len() - 1;
        let landing = landing.land(tasks[last])?;
        Ok((staging, landing))
    }

    // ---- The densities ----------------------------------------------------

    /// The doubles of each slot of the densities' scratch at a batch of
    /// `nb` rows, in slot order.
    fn batch_slots(&self, nb: usize) -> [usize; SLOTS] {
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
    fn batch_len(&self, nb: usize) -> usize {
        let scratch = [
            scratch_len(&self.setup_ops()),
            scratch_len(&self.d_ops()),
            scratch_len(&self.batch_ops(nb)),
            scratch_len(&self.commutator(nb, (BT, G), (Z, 0.0))),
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

    /// The `n_mo × n_mo` block of rows `r0..r0 + r` and columns
    /// `c0..c0 + c`.
    fn square(&self, (r0, r): (usize, usize), (c0, c): (usize, usize)) -> Block {
        let n = self.n_mo();
        Block::of(&[n, n], &[r0, c0], &[r, c])
    }

    /// The occupied, active, virtual and every orbital, each its first and
    /// count.
    fn ranges(&self) -> [(usize, usize); 4] {
        let (f, o, v) = (self.n_frz, self.n_act, self.n_vir);
        [(0, f + o), (f, o), (f + o, v), (0, f + o + v)]
    }

    /// What every GPU forms once, from the unit matrix in `XM`: x and y, u,
    /// F̄, X̄, Ȳ, W̄, and `Ō + Ōᵀ` (in `OS`).
    #[expect(
        clippy::too_many_lines,
        reason = "one operation list over one set of slots: F̄, X̄, Ȳ, W̄ and Ō each read the intermediates before"
    )]
    fn setup_ops(&self) -> [Op; 24] {
        let (o, v) = (self.n_act, self.n_vir);
        let [_, act, vir, all] = self.ranges();
        let nn = Block::whole(&[all.1, all.1]);
        let s = |r, c| self.square(r, c);
        let ov = Block::whole(&[o, v]);
        let oovv = Block::whole(&[o, o, v, v]);
        let ovov = Block::whole(&[o, v, o, v]);
        let voov = Block::whole(&[v, o, o, v]);
        let oooo = Block::whole(&[o, o, o, o]);
        let slot = |k| At::Slot(k, 0);
        [
            // x = 1 − t and y = 1 + t, t_ai = t_i^a.
            Op::Permute(1.0, (slot(XM), nn), 0.0, (YM, 0, nn)),
            Op::Permute(-1.0, (T1, ov.permuted(&[1, 0])), 1.0, (XM, 0, s(vir, act))),
            Op::Permute(1.0, (T1, ov.permuted(&[1, 0])), 1.0, (YM, 0, s(vir, act))),
            // u = 2 t − tᵀ, a and b exchanged.
            Op::Permute(2.0, (T2, oovv), 0.0, (U, 0, oovv)),
            Op::Permute(-1.0, (T2, oovv.permuted(&[0, 1, 3, 2])), 1.0, (U, 0, oovv)),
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
    fn d_ops(&self) -> [Op; 6] {
        let [occ, .., all] = self.ranges();
        let nn = Block::whole(&[all.1, all.1]);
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
    #[expect(
        clippy::too_many_lines,
        reason = "one batch's operation list, in order: each block of Γ̃3 reads the intermediates formed before it"
    )]
    fn batch_ops(&self, nr: usize) -> [Op; 33] {
        let (o, v) = (self.n_act, self.n_vir);
        let [occ, act, vir, all] = self.ranges();
        let n = all.1;
        let nn = Block::whole(&[n, n]);
        let rows = Block::whole(&[nr, n, n]);
        let sub = |(r0, r): (usize, usize), (c0, c): (usize, usize)| {
            Block::of(&[nr, n, n], &[0, r0, c0], &[nr, r, c])
        };
        let ov = Block::whole(&[o, v]);
        let oovv = Block::whole(&[o, o, v, v]);
        let ovov = Block::whole(&[o, v, o, v]);
        let voov = Block::whole(&[v, o, o, v]);
        let oooo = Block::whole(&[o, o, o, o]);
        let qov = Block::whole(&[nr, o, v]);
        let q1 = Block::whole(&[nr]);
        let slot = |k| At::Slot(k, 0);
        let b = At::Slot(IN, 0);
        let bt = slot(BT);
        let to = |r, c| (G, 0, sub(r, c));
        let eye = self.square(occ, occ);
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

    /// Λ1's commutator over a batch of `nr` rows, B̃'s rows at the head of
    /// slot `b` and Γ̃3's at `g`'s, into `to`'s head as `[i, a]` at `beta`
    /// on what is there: `Σ_Q (B̃_Qᵀ Γ̃3_Q − Γ̃3_Q B̃_Qᵀ)_ai`
    /// (`docs/ccsd_gradient.md`, "Λ").
    fn commutator(&self, nr: usize, (b, g): (usize, usize), (to, beta): (usize, f64)) -> [Op; 2] {
        let (o, v) = (self.n_act, self.n_vir);
        let [_, act, vir, all] = self.ranges();
        let n = all.1;
        let sub = |(r0, r): (usize, usize), (c0, c): (usize, usize)| {
            Block::of(&[nr, n, n], &[0, r0, c0], &[nr, r, c])
        };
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
    fn one_electron(&self, to: usize) -> [Op; 6] {
        let (o, v) = (self.n_act, self.n_vir);
        let [occ, act, vir, all] = self.ranges();
        let nn = Block::whole(&[all.1, all.1]);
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

    /// The host ends of Γ3, dealt over `n` GPUs: element `k` is GPU `k`'s,
    /// what its [`run_share`](DensityPhase::run_share) takes, the batches
    /// `p ≡ k (mod n)` in order, each its rows of `g3`.
    ///
    /// `g3` is Γ3, `n_aux × n_mo × n_mo` in aux rows, `Γ3_Q,pq` at
    /// `q + n_mo (p + n_mo Q)`, as the MO store's rows are; its contents
    /// are not read.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(g3.len(), self.n_aux * self.n_mo() * self.n_mo()),
        "Γ3 is n_aux × n_mo × n_mo"
    )]
    #[must_use]
    pub fn deal_batches<'a>(&self, n: usize, g3: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let row = self.n_mo() * self.n_mo();
        DensityPhase::deal_by(n, g3, self.batches().map(|(_, nr)| nr * row))
    }

    /// Enqueue one GPU's share of the densities on `gpu`'s stream and bring
    /// its rows of Γ3 down, and D where asked: `share` is `(k, n)`, GPU `k`
    /// of `n`, its tasks the batches `p ≡ k (mod n)`, and `tasks` their
    /// host ends as [`deal_batches`](DensityPhase::deal_batches) cut them.
    /// The intermediates are formed once, first, when the share has a task
    /// or `d` is given; D, `n_mo × n_mo` row-major, then goes into `d`.
    ///
    /// `store` is the MO store's three blocks on the host
    /// (`docs/memory.md`, "The MO store"), every occupied orbital's, in aux
    /// rows: `(ij|Q)` the occupied triangle `i ≥ j` at `i (i + 1) / 2 + j`,
    /// `(ai|Q)` `n_vir × n_occ` column-major, `(ab|Q)` the virtual triangle.
    /// `lad` is the ladder's part as
    /// [`run_ladder_share`](DensityPhase::run_ladder_share) left it, read by
    /// every GPU. `t1` and `l1` are `t1` and λ1, `n_act × n_vir`, and `t2`
    /// and `l2` `t2` and λ2, `n_act × n_act × n_vir × n_vir`, row-major on
    /// the device, `t2` and λ2 with the pair symmetry. The buffers are as
    /// [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(lad.len(), self.n_aux * self.n_vir * self.n_vir),
        "lad is n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        d.as_ref().is_none_or(|d| d.len() == self.n_mo() * self.n_mo()),
        "D is n_mo × n_mo"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: &[f64],
        t1: &impl DeviceSlice<f64>,
        t2: &impl DeviceSlice<f64>,
        l1: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        d: Option<&mut [f64]>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let amplitudes = [
            part(t1, 0, t1.len()),
            part(t2, 0, t2.len()),
            part(l1, 0, l1.len()),
            part(l2, 0, l2.len()),
        ];
        self.densities(
            share,
            gpu,
            ring,
            staging,
            landing,
            store,
            lad,
            Batch::Gamma,
            amplitudes,
            scratch,
            d,
            tasks,
        )
    }

    /// [`run_share`](DensityPhase::run_share)'s body, and by `batch`
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s and
    /// [`run_lambda_x_share`](DensityPhase::run_lambda_x_share)'s: each
    /// batch's g1 share, or its tangent's, in place of its rows of Γ3.
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    #[expect(
        clippy::too_many_lines,
        reason = "the slots are cut from one another in order, and every batch's list names them all"
    )]
    fn densities<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: &[f64],
        batch: Batch<'_>,
        inputs: [Part<'_, f64>; 4],
        scratch: &mut impl DeviceSliceMut<f64>,
        d: Option<&mut [f64]>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let (k, n_gpus) = share;
        if tasks.is_empty() && d.is_none() {
            return Ok((staging, landing));
        }
        let (n, v, q) = (self.n_mo(), self.n_vir, self.n_aux);
        let lens = self.batch_slots(self.batch);
        let mut whole = part_mut(scratch, 0, self.device_len());
        // The slots in order, each cut from the rest; the contractions'
        // scratch last.
        let mut rest = split_at_mut(&mut whole, 0).1;
        macro_rules! cut {
            ($($name:ident = $s:expr),+; $last:ident) => {
                $(
                    let ($name, tail) = split_at_mut(&mut rest, lens[$s]);
                    #[expect(
                        clippy::allow_attributes,
                        reason = "fires only in the expansion's last cut"
                    )]
                    #[allow(unused_mut, reason = "the last cut's rest is the contractions' scratch, taken as it is")]
                    let mut rest = tail;
                )+
                let $last = rest;
            };
        }
        cut!(
            s0 = IN, s1 = BT, s2 = G, s3 = H, s4 = ZB, s5 = VB, s6 = Z, s7 = V, s8 = JQ,
            s9 = PQ, s10 = U, s11 = XB, s12 = YB, s13 = OB, s14 = OS, s15 = WB, s16 = FB,
            s17 = XM, s18 = YM; s19
        );
        let mut slots = [
            s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18,
            s19,
        ]
        .map(Some);
        let mut staging = Ring::Home(staging);
        let mut landing = Ring::<L, false>::Home(landing);
        // The intermediates, from the unit matrix in XM.
        let stage = scope!(trace, "intermediates");
        identity(gpu, n, &mut part_mut(slot(&mut slots, XM)?, 0, n * n))?;
        exec(gpu, &self.setup_ops(), &mut slots, &inputs, SLOTS)?;
        if d.is_some() {
            exec(gpu, &self.d_ops(), &mut slots, &inputs, SLOTS)?;
        }
        stage.end([gpu.stream()])?;
        if let Some(d) = d {
            let stage = scope!(trace, "download");
            landing = download(gpu, ring, landing, slots[H].as_ref(), n * n, None)?;
            landing = Ring::Home(landing.land(d)?);
            drop(stage);
        }
        let mine = self.batches().enumerate().filter(|(p, _)| p % n_gpus == k);
        for (at, (p, (q0, nr))) in mine.enumerate() {
            let stage = scope!(trace, "rows");
            let mut host = staging.home()?;
            for r in 0..nr {
                self.unpack(store, q0 + r, &mut host[r * n * n..][..n * n]);
            }
            let ladder = &mut host[nr * n * n..][..nr * v * v];
            for (r, row) in ladder.chunks_exact_mut(v * v).enumerate() {
                for (ac, x) in row.iter_mut().enumerate() {
                    *x = lad[q0 + r + q * ac];
                }
            }
            let len = nr * (n * n + v * v);
            let dst = &mut part_mut(slot(&mut slots, IN)?, 0, len);
            staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "densities");
            let ops = self.batch_ops(nr);
            let result = match batch {
                // Γ̃3 by blocks, its commutator with B̃ into Z; on the first
                // batch, h's after it from h in IN, once the batch's ops
                // have read its rows.
                Batch::Lambda(h) => {
                    exec(gpu, &ops[..BLOCKS], &mut slots, &inputs, SLOTS)?;
                    let commutator = self.commutator(nr, (BT, G), (Z, 0.0));
                    exec(gpu, &commutator, &mut slots, &inputs, SLOTS)?;
                    if p == 0 {
                        let mut host = staging.home()?;
                        host[..n * n].copy_from_slice(h);
                        let dst = &mut part_mut(slot(&mut slots, IN)?, 0, n * n);
                        staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                        exec(gpu, &self.one_electron(Z), &mut slots, &inputs, SLOTS)?;
                    }
                    Z
                }
                // Γ̃3 and B̃ by blocks; the first-order rows into IN, their
                // commutator with Γ̃3 into OB; B̃ kept in H while Γ̃3[B̃ˣ]
                // is the same ops over the first-order rows; its
                // commutator with B̃ added; on the first batch, 𝒯(h)ˣ's
                // term from IN through BT.
                Batch::Tangent { rows, lad_x, h_x } => {
                    exec(gpu, &ops[..BLOCKS], &mut slots, &inputs, SLOTS)?;
                    let mut host = staging.home()?;
                    host[..nr * n * n].copy_from_slice(&rows[q0 * n * n..][..nr * n * n]);
                    let ladder = &mut host[nr * n * n..][..nr * v * v];
                    for (r, row) in ladder.chunks_exact_mut(v * v).enumerate() {
                        for (ac, x) in row.iter_mut().enumerate() {
                            *x = lad_x[q0 + r + q * ac];
                        }
                    }
                    let dst = &mut part_mut(slot(&mut slots, IN)?, 0, len);
                    staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                    let block = Block::whole(&[nr, n, n]);
                    let first = self.commutator(nr, (IN, G), (OB, 0.0));
                    let moves = [
                        Op::Permute(1.0, (At::Slot(BT, 0), block), 0.0, (H, 0, block)),
                        Op::Permute(1.0, (At::Slot(IN, 0), block), 0.0, (BT, 0, block)),
                    ];
                    exec(gpu, &first, &mut slots, &inputs, SLOTS)?;
                    exec(gpu, &moves, &mut slots, &inputs, SLOTS)?;
                    exec(gpu, &ops[2..BLOCKS], &mut slots, &inputs, SLOTS)?;
                    let second = self.commutator(nr, (H, G), (OB, 1.0));
                    exec(gpu, &second, &mut slots, &inputs, SLOTS)?;
                    if p == 0 {
                        let mut host = staging.home()?;
                        host[..n * n].copy_from_slice(h_x);
                        let dst = &mut part_mut(slot(&mut slots, IN)?, 0, n * n);
                        staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                        let nn = Block::whole(&[n, n]);
                        let dressed = [Op::Permute(1.0, (At::Slot(IN, 0), nn), 0.0, (BT, 0, nn))];
                        exec(gpu, &dressed, &mut slots, &inputs, SLOTS)?;
                        exec(gpu, &self.one_electron(OB)[2..], &mut slots, &inputs, SLOTS)?;
                    }
                    OB
                }
                Batch::Gamma => {
                    exec(gpu, &ops, &mut slots, &inputs, SLOTS)?;
                    G
                }
            };
            stage.end([gpu.stream()])?;
            let len = tasks[at].len();
            landing = download(
                gpu,
                ring,
                landing,
                slots[result].as_ref(),
                len,
                at.checked_sub(1).map(|p| &mut *tasks[p]),
            )?;
        }
        let staging = staging.home()?;
        let landing = match tasks.last_mut() {
            Some(last) => landing.land(last)?,
            None => landing.home()?,
        };
        Ok((staging, landing))
    }

    /// The host ends of Λ1's shares, dealt over `n` GPUs: element `k` is
    /// GPU `k`'s, what its
    /// [`run_lambda_share`](DensityPhase::run_lambda_share) takes, the
    /// batches `p ≡ k (mod n)` in order, each `n_act n_vir` doubles of
    /// `shares`, which holds [`batch_tasks`](DensityPhase::batch_tasks)
    /// times that and is not read.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(shares.len(), self.batch_tasks() * self.n_act * self.n_vir),
        "shares holds every batch's"
    )]
    #[must_use]
    pub fn deal_lambda<'a>(&self, n: usize, shares: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let len = self.n_act * self.n_vir;
        DensityPhase::deal_by(n, shares, self.batches().map(|_| len))
    }

    /// Enqueue one GPU's share of Λ1's residual on `gpu`'s stream and bring
    /// its shares down (`docs/ccsd_gradient.md`, "Λ"):
    ///
    /// ```text
    /// g1_ia = [𝒯(h)ᵀ D̃ − D̃ 𝒯(h)ᵀ + Σ_Q (B̃_Qᵀ Γ̃3_Q − Γ̃3_Q B̃_Qᵀ)]_ai
    /// ```
    ///
    /// Each batch forms its rows of B̃ and of Γ̃3 as
    /// [`run_share`](DensityPhase::run_share) does, every block (the ladder's
    /// part from `lad`), and in place of undressing them contracts them into
    /// its share, `n_act × n_vir` row-major into its host end; the first
    /// batch's adds h's term. Nothing of Γ̃3 outlives its batch.
    /// [`gather_lambda`](DensityPhase::gather_lambda) adds the shares.
    ///
    /// `h` is the core Hamiltonian in the orbitals, `n_mo × n_mo` row-major
    /// on the host; `tasks` as [`deal_lambda`](DensityPhase::deal_lambda)
    /// cut them; the rest as [`run_share`](DensityPhase::run_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(h.len(), self.n_mo() * self.n_mo()) && eq!(lad.len(), self.n_aux * self.n_vir * self.n_vir),
        "h is n_mo × n_mo, lad n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_lambda_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: &[f64],
        h: &[f64],
        t1: &impl DeviceSlice<f64>,
        t2: &impl DeviceSlice<f64>,
        l1: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let amplitudes = [
            part(t1, 0, t1.len()),
            part(t2, 0, t2.len()),
            part(l1, 0, l1.len()),
            part(l2, 0, l2.len()),
        ];
        self.densities(
            share,
            gpu,
            ring,
            staging,
            landing,
            store,
            lad,
            Batch::Lambda(h),
            amplitudes,
            scratch,
            None,
            tasks,
        )
    }

    /// Enqueue one GPU's share of g1's tangent in its integrals at fixed t
    /// and λ on `gpu`'s stream and bring its shares down
    /// (`docs/ccsd_hessian.md`, "The first-order quantities"), with
    /// `Γ̃3[X]` the dressed Γ̃3 at X in every integral slot and `C(X, Y) =
    /// Σ_Q (X_Qᵀ Y_Q − Y_Q X_Qᵀ)_ai`:
    ///
    /// ```text
    /// g1ˣ_ia = [𝒯(h)ˣᵀ D̃ − D̃ 𝒯(h)ˣᵀ]_ai + C(B̃ˣ, Γ̃3[B̃]) + C(B̃, Γ̃3[B̃ˣ])
    /// ```
    ///
    /// D̃ holding no integral. Each batch forms its rows of B̃ and Γ̃3[B̃]
    /// as [`run_lambda_share`](DensityPhase::run_lambda_share) does, then
    /// `Γ̃3[B̃ˣ]` by the same ops over its rows of `B̃ˣ`, each Γ̃3 before
    /// any undressing, and contracts both into its share, the first
    /// batch's with 𝒯(h)ˣ's term; nothing first-order outlives its batch.
    /// [`gather_lambda`](DensityPhase::gather_lambda) adds the shares, as
    /// g1's.
    ///
    /// `first` is the first-order dressed rows `B̃ˣ`, in Γ3's layout
    /// ([`deal_batches`](DensityPhase::deal_batches)), along t1ˣ the
    /// commutator's `𝒯(Bˣ) + [B̃, x(t1ˣ)]`; their ov block is the undressed
    /// `Bˣ_ov`, which the dressing leaves. `lad_x` is the ladder's part at
    /// `B̃ˣ_vv`, in `lad`'s layout
    /// ([`run_ladder_x_share`](DensityPhase::run_ladder_x_share) without
    /// its tangent); `h_x` is 𝒯(h)ˣ, `n_mo × n_mo` row-major. The rest are
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s, at t.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(first.len(), self.n_aux * self.n_mo() * self.n_mo())
            && eq!(h_x.len(), self.n_mo() * self.n_mo()),
        "B̃ˣ is n_aux × n_mo × n_mo, 𝒯(h)ˣ n_mo × n_mo"
    )]
    #[debug_requires(
        eq!(lad.0.len(), self.n_aux * self.n_vir * self.n_vir) && eq!(lad.1.len(), lad.0.len()),
        "lad and lad_x are n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_lambda_x_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: (&[f64], &[f64]),
        first: &[f64],
        h_x: &[f64],
        t1: &impl DeviceSlice<f64>,
        t2: &impl DeviceSlice<f64>,
        l1: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let amplitudes = [
            part(t1, 0, t1.len()),
            part(t2, 0, t2.len()),
            part(l1, 0, l1.len()),
            part(l2, 0, l2.len()),
        ];
        let batch = Batch::Tangent {
            rows: first,
            lad_x: lad.1,
            h_x,
        };
        self.densities(
            share, gpu, ring, staging, landing, store, lad.0, batch, amplitudes, scratch, None,
            tasks,
        )
    }

    /// The device scratch [`run_lambda_t_share`](DensityPhase::run_lambda_t_share)
    /// takes, in doubles: every slot of a batch with its twin, and the
    /// largest of the tangent's contractions' scratch.
    #[must_use]
    pub fn lambda_t_len(&self) -> usize {
        self.lambda_tangent_len(self.batch)
    }

    /// Enqueue one GPU's share of g1's tangent in t at fixed integrals and
    /// λ on `gpu`'s stream and bring its shares down
    /// (`docs/ccsd_hessian.md`, "The first-order quantities"),
    /// `∂g1/∂t · (t1ˣ, t2ˣ)`, ζˣ's singles: each op of
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s with its
    /// forward-mode twin, as [`Tangent`](crate::ccsd::hessian::density::Tangent)'s
    /// for Γ3, `t2ˣ` and `uˣ` in each t2 slot and `t1ˣ` through `xˣ = −t1ˣ`
    /// and `yˣ = t1ˣ` in every dressed block, the frozen rows' included,
    /// and in 𝒯(h). [`gather_lambda`](DensityPhase::gather_lambda) adds the
    /// shares, as g1's.
    ///
    /// `lad` is the ladder's part at t and its tangent, both in `lad`'s
    /// layout of [`run_lambda_share`](DensityPhase::run_lambda_share), the
    /// tangent [`run_ladder_x_share`](DensityPhase::run_ladder_x_share)'s
    /// at `B̃_vv`'s tangent with t2ˣ; `t1x` and `t2x` are t1's and t2's
    /// layouts, `t2x` with the pair symmetry; the scratch is
    /// [`lambda_t_len`](DensityPhase::lambda_t_len) doubles. The rest are
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(h.len(), self.n_mo() * self.n_mo())
            && eq!(lad.0.len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(lad.1.len(), lad.0.len()),
        "h is n_mo × n_mo, lad and its tangent n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t1x.len(), t1.len())
            && eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len())
            && eq!(t2x.len(), t2.len()),
        "t1, λ1 and t1ˣ are n_act × n_vir, t2, λ2 and t2ˣ n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.lambda_t_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_lambda_t_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: (&[f64], &[f64]),
        h: &[f64],
        (t1, t2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (l1, l2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (t1x, t2x): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let inputs = [
            part(t1, 0, t1.len()),
            part(t2, 0, t2.len()),
            part(l1, 0, l1.len()),
            part(l2, 0, l2.len()),
            part(t1x, 0, t1x.len()),
            part(t2x, 0, t2x.len()),
        ];
        self.twins(
            share,
            gpu,
            ring,
            (staging, landing),
            store,
            lad,
            Some(h),
            inputs,
            scratch,
            None,
            tasks,
        )
    }

    /// g1 into `g1`, `n_act × n_vir` row-major, from every batch's share as
    /// [`deal_lambda`](DensityPhase::deal_lambda) cut them and
    /// [`run_lambda_share`](DensityPhase::run_lambda_share) (or a tangent's
    /// run) filled them, added in batch order, so the same whatever the GPU count.
    #[debug_requires(
        eq!(g1.len(), self.n_act * self.n_vir)
            && eq!(shares.len(), self.batch_tasks() * g1.len()),
        "g1 is n_act × n_vir, shares every batch's"
    )]
    pub fn gather_lambda(&self, shares: &[f64], g1: &mut [f64]) {
        g1.fill(0.0);
        for share in shares.chunks_exact(g1.len()) {
            g1.iter_mut().zip(share).for_each(|(g, s)| *g += s);
        }
    }

    /// The scale of the terms that do not hold λ: one, and zero in the
    /// [`homogeneous`](DensityPhase::homogeneous) phase.
    fn reference(&self) -> f64 {
        if self.homogeneous { 0.0 } else { 1.0 }
    }

    /// The occupied orbitals.
    fn n_occ(&self) -> usize {
        self.n_frz + self.n_act
    }

    /// Row `qq` of the MO store unpacked into `out`, `n_mo × n_mo`
    /// row-major and symmetric.
    fn unpack(&self, [oo, vo, vv]: [&[f64]; 3], qq: usize, out: &mut [f64]) {
        let (n, no, v) = (self.n_mo(), self.n_occ(), self.n_vir);
        let mut put = |p: usize, r: usize, x: f64| {
            out[p * n + r] = x;
            out[r * n + p] = x;
        };
        let row = &oo[qq * triangle_len(no)..];
        for i in 0..no {
            for j in 0..=i {
                put(i, j, row[lower_index(i, j)]);
            }
        }
        let row = &vo[qq * v * no..];
        for i in 0..no {
            for a in 0..v {
                put(no + a, i, row[a + v * i]);
            }
        }
        let row = &vv[qq * triangle_len(v)..];
        for a in 0..v {
            for b in 0..=a {
                put(no + a, no + b, row[lower_index(a, b)]);
            }
        }
    }

    // ---- The generalized Fock matrix --------------------------------------

    /// A batch of `nr` rows' list, slot 0 its rows of B then of Γ3, then on
    /// the first batch h and D: the energy share into slot 1's head and
    /// `F^g`'s after it. The last two are the first batch's alone.
    fn fock_ops(&self, nr: usize) -> [Op; 4] {
        let n = self.n_mo();
        let (nn, rows, one) = (
            Block::whole(&[n, n]),
            Block::whole(&[nr, n, n]),
            Block::whole(&[]),
        );
        let (b, g3) = (At::Slot(0, 0), At::Slot(0, nr * n * n));
        let (h, d) = (
            At::Slot(0, 2 * nr * n * n),
            At::Slot(0, 2 * nr * n * n + n * n),
        );
        [
            Op::Contract(1.0, "Qpr,Qqr->pq", (b, rows), (g3, rows), 0.0, (1, 1, nn)),
            Op::Contract(0.5, "Qpq,Qpq->", (b, rows), (g3, rows), 0.0, (1, 0, one)),
            Op::Contract(1.0, "pr,rq->pq", (h, nn), (d, nn), 1.0, (1, 1, nn)),
            Op::Contract(1.0, "pq,pq->", (h, nn), (d, nn), 1.0, (1, 0, one)),
        ]
    }

    /// The generalized Fock matrix's family's scratch at a batch of `nb`
    /// rows, in doubles: the batch's rows of B and Γ3 with h and D, the
    /// energy and the share, and the contractions' scratch.
    fn fock_len(&self, nb: usize) -> usize {
        let n = self.n_mo();
        match scratch_len(&self.fock_ops(nb)) {
            Some(scratch) => 2 * nb * n * n + 2 * n * n + n * n + 1 + scratch,
            None => usize::MAX,
        }
    }

    /// The host ends of the generalized Fock matrix's shares, dealt over
    /// `n` GPUs: element `k` is GPU `k`'s, the batches `p ≡ k (mod n)` in
    /// order, each `n_mo² + 1` doubles of `shares`, which holds
    /// [`fock_shares_len`](DensityPhase::fock_shares_len) and is not read.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(eq!(shares.len(), self.fock_shares_len()), "shares holds every batch's")]
    #[must_use]
    pub fn deal_fock<'a>(&self, n: usize, shares: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let len = self.n_mo() * self.n_mo() + 1;
        DensityPhase::deal_by(n, shares, self.batches().map(|_| len))
    }

    /// Enqueue one GPU's share of the generalized Fock matrix on `gpu`'s
    /// stream and bring its shares down: `share` and `tasks` as
    /// [`run_share`](DensityPhase::run_share)'s, cut by
    /// [`deal_fock`](DensityPhase::deal_fock). Each task's host end gets
    /// its batch's `½ Σ_Q Σ_pq Γ3_Q,pq B_Q,pq` then
    /// `Σ_Q Σ_r B_Q,pr Γ3_Q,qr`, `n_mo × n_mo` row-major; the first batch's
    /// with `Σ h D` and `h D`.
    ///
    /// `store` is the MO store's blocks as [`run_share`](DensityPhase::run_share)
    /// reads them; `h`, `d` and `g3` are any `n_mo × n_mo` h and D, and any
    /// Γ3 in [`deal_batches`](DensityPhase::deal_batches)'s layout, on the
    /// host. The buffers are as [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(h.len(), self.n_mo() * self.n_mo())
            && eq!(d.len(), h.len())
            && eq!(g3.len(), self.n_aux * h.len()),
        "h and D are n_mo × n_mo, Γ3 n_aux × n_mo × n_mo"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_fock_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        h: &[f64],
        d: &[f64],
        g3: &[f64],
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let (k, n_gpus) = share;
        if tasks.is_empty() {
            return Ok((staging, landing));
        }
        let n = self.n_mo();
        let nb = self.batch;
        let mut whole = part_mut(scratch, 0, self.device_len());
        let (input, mut rest) = split_at_mut(&mut whole, 2 * nb * n * n + 2 * n * n);
        let (fe, cs) = split_at_mut(&mut rest, n * n + 1);
        let mut slots = [Some(input), Some(fe), Some(cs)];
        let mut staging = Ring::Home(staging);
        let mut landing = Ring::<L, false>::Home(landing);
        let mine = self.batches().enumerate().filter(|(p, _)| p % n_gpus == k);
        for (at, (p, (q0, nr))) in mine.enumerate() {
            let stage = scope!(trace, "rows");
            let mut host = staging.home()?;
            let rows = nr * n * n;
            for r in 0..nr {
                self.unpack(store, q0 + r, &mut host[r * n * n..][..n * n]);
            }
            host[rows..2 * rows].copy_from_slice(&g3[q0 * n * n..][..rows]);
            let mut len = 2 * rows;
            if p == 0 {
                host[len..len + n * n].copy_from_slice(h);
                host[len + n * n..len + 2 * n * n].copy_from_slice(d);
                len += 2 * n * n;
            }
            let dst = &mut part_mut(slot(&mut slots, 0)?, 0, len);
            staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "fock");
            let ops = self.fock_ops(nr);
            exec(gpu, &ops[..if p == 0 { 4 } else { 2 }], &mut slots, &[], 2)?;
            stage.end([gpu.stream()])?;
            landing = download(
                gpu,
                ring,
                landing,
                slots[1].as_ref(),
                n * n + 1,
                at.checked_sub(1).map(|p| &mut *tasks[p]),
            )?;
        }
        let staging = staging.home()?;
        let last = tasks.len() - 1;
        let landing = landing.land(tasks[last])?;
        Ok((staging, landing))
    }

    /// `F^g` into `fg`, `n_mo × n_mo` row-major, from every batch's share as
    /// [`deal_fock`](DensityPhase::deal_fock) cut them and
    /// [`run_fock_share`](DensityPhase::run_fock_share) filled them, added
    /// in batch order; and the electronic energy `Σ h D + ½ Σ Γ3 · B`, the
    /// same sum. The result is the same whatever the GPU count.
    #[debug_requires(eq!(shares.len(), self.fock_shares_len()), "shares holds every batch's")]
    #[debug_requires(eq!(fg.len(), self.n_mo() * self.n_mo()), "F^g is n_mo × n_mo")]
    pub fn gather_fock(&self, shares: &[f64], fg: &mut [f64]) -> f64 {
        fg.fill(0.0);
        let mut energy = 0.0;
        for share in shares.chunks_exact(fg.len() + 1) {
            energy += share[0];
            fg.iter_mut().zip(&share[1..]).for_each(|(f, s)| *f += s);
        }
        energy
    }
}

/// A slot of the scratch to write.
fn slot<'s, 'p>(
    slots: &'s mut [Option<PartMut<'p, f64>>],
    k: usize,
) -> Result<&'s mut PartMut<'p, f64>> {
    slots[k]
        .as_mut()
        .ok_or_else(|| Error::config(format!("the density phase's slot {k} is in use")))
}

/// [`most_bytes`] over `ops`' contractions, in doubles; `None` when one is
/// no contraction of its blocks.
fn scratch_len(ops: &[Op]) -> Option<usize> {
    let contractions = ops.iter().filter_map(|op| match op {
        Op::Contract(_, spec, (_, a), (_, b), _, (_, _, out)) => Some((*spec, a, b, out)),
        _ => None,
    });
    Some(most_bytes(contractions).ok()? / size_of::<f64>())
}

/// Enqueue `ops` on `gpu`'s stream in order over `slots` and `inputs`
/// (`t1`, `t2`, `λ1`, `λ2`, or none), the contractions' scratch slot `cs`.
fn exec(
    gpu: &GpuResources,
    ops: &[Op],
    slots: &mut [Option<PartMut<'_, f64>>],
    inputs: &[Part<'_, f64>],
    cs: usize,
) -> Status {
    for op in ops {
        match *op {
            Op::Zero(s) => gpu.stream().zero(slot(slots, s)?)?,
            Op::Permute(alpha, (at, from), beta, (s, off, to)) => {
                let mut out = slots[s].take();
                let status = match (&mut out, view(slots, inputs, at)) {
                    (Some(out), Some(src)) => {
                        let len = out.len() - off;
                        permute(
                            gpu,
                            alpha,
                            (&src, &from),
                            beta,
                            (&mut part_mut(out, off, len), &to),
                        )
                    }
                    _ => Err(Error::config(format!(
                        "the density phase's slot {s} is read and written by one permute"
                    ))),
                };
                slots[s] = out;
                status?;
            }
            Op::Contract(alpha, spec, (at_a, a), (at_b, b), beta, (s, off, to)) => {
                let mut out = slots[s].take();
                let mut scratch = slots[cs].take();
                let status = match (
                    &mut out,
                    &mut scratch,
                    view(slots, inputs, at_a),
                    view(slots, inputs, at_b),
                ) {
                    (Some(out), Some(scratch), Some(pa), Some(pb)) => {
                        let len = out.len() - off;
                        contract(
                            gpu,
                            alpha,
                            spec,
                            (&pa, &a),
                            (&pb, &b),
                            beta,
                            (&mut part_mut(out, off, len), &to),
                            scratch,
                        )
                    }
                    _ => Err(Error::config(format!(
                        "contraction {spec}: a slot is read and written by it"
                    ))),
                };
                slots[s] = out;
                slots[cs] = scratch;
                status?;
            }
        }
    }
    Ok(())
}

/// The slice `at` names, to read; `None` for a slot taken for writing or
/// an input the family does not have.
fn view<'s>(
    slots: &'s [Option<PartMut<'_, f64>>],
    inputs: &[Part<'s, f64>],
    at: At,
) -> Option<Part<'s, f64>> {
    match at {
        At::In(k) => inputs.get(k).copied(),
        At::Slot(s, off) => slots[s].as_ref().map(|p| part(p, off, p.len() - off)),
    }
}

/// The head `len` doubles of device `src` down into the landing on `ring`,
/// forked from the GPU's stream behind the task's last write and joined
/// back into it; the landing's last copy waited for first and landed in
/// `last`, the task before's host end, when there is one.
fn download<'s, H: HostSliceMut<f64> + Deref<Target = [f64]>>(
    gpu: &GpuResources,
    ring: &'s ForkStream,
    landing: Ring<'s, H, false>,
    src: Option<&PartMut<'_, f64>>,
    len: usize,
    last: Option<&mut [f64]>,
) -> Result<Ring<'s, H, false>> {
    let src = src.ok_or_else(|| Error::config("the density phase's result slot is in use"))?;
    let host = match last {
        Some(last) => landing.land(last)?,
        None => landing.home()?,
    };
    Ring::download(gpu.stream(), ring, host, &part(src, 0, len))
}
