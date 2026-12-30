//! Holds the density phase of the DF-CCSD gradient.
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

mod batches;
mod cut;
mod fock;
mod ladder;
mod lambda;
mod lists;
mod ops;
mod run;
mod tangent;

pub use batches::{FirstOrder, Sources};
use contracts::debug_requires;
pub use cut::{Gpu0, OnGpu, Phases, Tenants, Work, layout_of, lens};
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::{chunk_ranges, lower_index, triangle_len};
use fb_core::{fits_i32, lt};
use fb_core_gpu::budget::widest_in;
pub use fock::FockSources;
pub use ladder::{LadderSources, LadderTerm};
pub use lambda::TangentInT;
use ops::Span;
pub use run::{Inputs, Outputs, densities, finish};
pub(crate) use tangent::TangentSources;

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
        let phase = Self {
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
    ) -> Result<Self> {
        let least = Self::least_bytes(n_aux, n_frz, n_act, n_vir);
        if device_bytes < least {
            return Err(Error::config(format!(
                "the CCSD density phase's grant is {device_bytes} bytes, under the {least} it runs at"
            )));
        }
        let words = device_bytes / size_of::<f64>();
        let mut phase = Self {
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
        Self {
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
    fn row_blocks(&self) -> impl Iterator<Item = Span> + use<> {
        chunk_ranges(0..self.n_vir, self.width).map(|block| Span {
            first: block.start,
            count: block.len(),
        })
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
}
