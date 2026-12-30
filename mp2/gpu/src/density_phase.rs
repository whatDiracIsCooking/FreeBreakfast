//! The density phase's walk by occupied block on one GPU, a GPU's share of
//! it on a run over several, the deal of its host ends, the host's add of
//! the densities and its gather of the pair energies: [`DensityPhase`].
//! Written from the safe wrappers alone.

#![forbid(unsafe_code)]

use std::ops::DerefMut;

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSliceMut, OP_N, OP_T, PartMut, Ring,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;

use crate::{BlockPair, Share, Sources, amplitudes, density_factors, pair_energies};

/// The two pinned buffers a share runs through and hands back.
#[derive(Debug)]
pub struct Pinned<H> {
    /// What goes up is copied through it.
    pub staging: H,
    /// What comes down lands in it.
    pub landing: H,
}

/// The density phase of a closed-shell DF-MP2 gradient on one GPU, cut
/// from the device bytes its caller grants.
///
/// It is the amplitude half of the
/// gradient, what `(ia|jb)` leaves behind besides the pair energies
/// (`docs/mp2_gradient.md`, "The amplitudes and the densities"). With
/// `t = (ia|jb) / Δ` and `T̃_ij^ab = 2 t_ij^ab − t_ij^ba`,
///
/// ```text
/// Γ_Q,ia = Σ_jb T̃_ij^ab B_Q,jb
/// P_ij = −2 Σ_kab t_ik^ab T̃_jk^ab        P_ab = 2 Σ_ijc t_ij^ac T̃_ij^bc
/// ```
///
/// Γ is unfitted and laid out as `B_ia`, `Σ_Qia Γ_Q,ia B_Q,ia = E_corr`
/// with the factor 1, and P_ij and P_ab are the unrelaxed density, the
/// correction to the HF one, `tr P_ij + tr P_ab = 0`.
///
/// **The walk** is by occupied block I, `width` orbitals a block and the
/// last one ragged, over every active orbital: block I's task holds its
/// row, `(ia|jb)` for i in I against every j, a contiguous
/// `n_vir × n_vir` tile a pair, `a + n_vir (b + n_vir (j + n_occ i))`. A
/// column block J at a time, an orbital i of I at a time:
///
/// 1. a gemm, `B_iᵀ B_J`, into the row's tiles of i against J;
/// 2. for J's orbitals `j ≤ i`, one launch
///    ([`pair_energies`](crate::pair_energies)) at a block of one orbital
///    reducing i's tiles against them to their pair energies, the tiles
///    being `n_vir × (nj n_vir)` at leading dimension `n_vir`, the
///    launch's own layout of a block pair;
/// 3. one launch ([`amplitudes`](crate::amplitudes)) turning J's tiles
///    into T̃ in place;
/// 4. a gemm, `Γ_i += B_J T̃_i,Jᵀ`.
///
/// So the walk gives the energy too, every pair `i ≥ j` from the row of
/// i's block, the pair phase's
/// ([`PairPhase`](crate::PairPhase)) pair energies by another order of
/// the same products: a GPU's stay in an `n_occ × n_occ × 2` buffer of its
/// own, laid out as the pair phase's, until the host
/// [`gather`](DensityPhase::gather)s them and [`sum`](crate::sum)s the
/// result (`docs/mp2_gradient.md`, "Steps").
///
/// Once the row is T̃, a second launch
/// ([`density_factors`](crate::density_factors)) turns it in place into
/// `X = s + √3 u`, s and u the symmetric and antisymmetric parts of a
/// tile of t, and the row's shares of the densities are Gram matrices of
/// it, a gemm an orbital of I for P_ij and one over the row for P_ab:
///
/// ```text
/// P_jj′ −= 2 Σ_{i ∈ I} Σ_ab X_ij^ab X_ij′^ab
/// P_ab  += 2 Σ_{i ∈ I} Σ_jc X_ij^ac X_ij^bc
/// ```
///
/// The first is the row's share as written above, `Σ t T̃′ = Σ X X′` tile
/// against tile. The second is the row's share less a term that changes
/// sign when i and j are exchanged, so it is zero over the whole walk:
/// **a row's share of P_ab is not a quantity of its own**, only the sum
/// over every block is, and each share is symmetric. No second copy of a
/// tile is held. P_ij's share is why the walk forms every ordered tile,
/// not `I ≥ J`: it needs the row's tiles against every J at once, and a
/// tile formed for one row is not held by the other
/// (`docs/mp2_gradient.md`, "The decisions").
///
/// Then the row's results come down once, Γ_I into the host's Γ and the
/// two shares into the host's per-block buffer, through one pinned
/// landing buffer. Γ_I is one task's, written once and never read back.
///
/// Its device scratch is the results (the shares of P_ij, `n_occ²`, and
/// P_ab, `n_vir²`, and Γ_I, `n_aux × n_vir × width`), then `B_ia`'s
/// share, then the row, `width n_occ n_vir²` doubles. **Resident**, when
/// `B_ia` fits whole beside one orbital's Γ and row: `B_ia` goes up once,
/// ahead of the first row, at the widest block the grant holds.
/// **Streamed** otherwise: the scratch holds two blocks, I's uploaded
/// once a row and J's once a column block, at the widest block the grant
/// holds. Either way `B_ia` goes up through the one pinned staging
/// buffer, a block at a time.
///
/// **Over several GPUs** the blocks I are independent tasks, dealt in
/// order: block `p` is GPU `p mod n`'s, of a run's `n`
/// ([`run_share`](DensityPhase::run_share)), as
/// [`PairPhase::run_share`](crate::PairPhase::run_share) deals block
/// pairs. One phase serves them all, so the caller cuts it from the
/// smallest grant any GPU has, and each GPU takes
/// [`device_len`](DensityPhase::device_len) doubles of scratch and two
/// pinned buffers, [`staging_len`](DensityPhase::staging_len) and
/// [`landing_len`](DensityPhase::landing_len). Nothing crosses between
/// GPUs. [`deal`](DensityPhase::deal) hands each GPU the host ends of its
/// own blocks, parts of the one Γ and of one buffer of the blocks'
/// shares, which [`add`](DensityPhase::add) adds in block order: the
/// result is laid out and added the same way on any GPU count.
///
/// ```
/// use fb_mp2::DensityPhase;
///
/// // 480 aux functions, 7 active occupied orbitals, 130 virtuals.
/// let (q, o, v) = (480, 7, 130);
/// // What every width takes: the two shares of the density.
/// let shares = o * o + v * v;
/// // Everything fits: B_ia resident, one block, so one row.
/// let phase = DensityPhase::new(q, o, v, usize::MAX).unwrap();
/// assert!(phase.resident() && phase.width() == 7 && phase.blocks() == 1);
/// assert_eq!(phase.device_len(), shares + q * v * 7 + q * o * v + 7 * o * v * v);
/// // The least it runs at: one orbital's Γ and row, two orbitals' B_i.
/// let least = DensityPhase::least_bytes(q, o, v);
/// assert_eq!(least, 8 * (shares + q * v + 2 * q * v + o * v * v));
/// let phase = DensityPhase::new(q, o, v, least).unwrap();
/// assert!(!phase.resident() && phase.width() == 1 && phase.blocks() == 7);
/// // A byte under it is refused.
/// assert!(DensityPhase::new(q, o, v, least - 1).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DensityPhase {
    n_aux: usize,
    n_occ: usize,
    n_vir: usize,
    width: usize,
    resident: bool,
}

impl DensityPhase {
    /// The fewest device bytes the phase runs at, [`DensityPhase::new`]'s
    /// floor: a width of one, so the two shares of the density,
    /// `n_occ² + n_vir²`, one orbital's Γ, `n_aux × n_vir`, two orbitals'
    /// blocks of `B_ia` (one, of a lone orbital) and one orbital's row,
    /// `n_occ n_vir²` doubles. `usize::MAX` when that is past a `usize`,
    /// or a tile's `n_vir²` past the gemm's 32-bit dimensions, which no
    /// grant holds; 0 with no auxiliary function, occupied orbital or
    /// virtual.
    #[must_use]
    pub fn least_bytes(n_aux: usize, n_occ: usize, n_vir: usize) -> usize {
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        if q * o * v == 0 {
            return 0;
        }
        if v * v > i32::MAX as u128 {
            return usize::MAX;
        }
        let words = o * o + v * v + q * v + o.min(2) * q * v + o * v * v;
        usize::try_from(words.saturating_mul(size_of::<f64>() as u128)).unwrap_or(usize::MAX)
    }

    /// The phase over `n_occ` active occupied orbitals, `n_vir` virtuals
    /// and `n_aux` auxiliary functions, within `device_bytes` of device
    /// scratch: resident at the widest block that fits when `B_ia` fits
    /// beside one orbital's Γ and row, streamed at the widest block that
    /// fits otherwise. A block is at most `i32::MAX / n_vir` orbitals
    /// wide, the gemm's 32-bit dimensions. With no auxiliary function,
    /// occupied orbital or virtual the phase has no block and takes
    /// nothing.
    ///
    /// `None` for a grant under [`least_bytes`](DensityPhase::least_bytes):
    /// the caller, which knows the limit's name, refuses it.
    #[requires(
        fits_i32!(n_aux) && fits_i32!(n_occ) && fits_i32!(n_vir),
        "the dimensions fit the gemm's 32-bit ones"
    )]
    #[must_use]
    pub fn new(n_aux: usize, n_occ: usize, n_vir: usize, device_bytes: usize) -> Option<Self> {
        let phase = |width: u128, resident| Self {
            n_aux,
            n_occ,
            n_vir,
            // At most n_occ.
            width: width as usize,
            resident,
        };
        if n_aux == 0 || n_occ == 0 || n_vir == 0 {
            return Some(phase(0, true));
        }
        // No overflow below: at most four factors under 2^31.
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        if v * v > i32::MAX as u128 {
            return None;
        }
        let words = (device_bytes / size_of::<f64>()) as u128;
        let widest = |b_ia: &dyn Fn(u128) -> u128| {
            (1..=o.min(i32::MAX as u128 / v))
                .rev()
                .find(|&w| o * o + v * v + q * v * w + b_ia(w) + w * o * v * v <= words)
        };
        (widest(&|_| q * o * v).map(|w| phase(w, true)))
            .or_else(|| widest(&|w| 2 * q * w * v).map(|w| phase(w, false)))
    }

    /// The occupied orbitals a block holds; 0 for a phase with no block.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Whether `B_ia` is held whole on the device, each block a slice of
    /// it; otherwise blocks I and J are uploaded in turn.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.resident
    }

    /// The blocks I of the walk, the tasks a deal goes by: `n_occ` over
    /// the width, rounded up; 0 for a phase with no block.
    #[must_use]
    pub fn blocks(&self) -> usize {
        if self.width == 0 {
            0
        } else {
            self.n_occ.div_ceil(self.width)
        }
    }

    /// The doubles of a block's two shares of the density, P_ij's
    /// `n_occ²` then P_ab's `n_vir²`: one block's part of the host buffer
    /// [`deal`](DensityPhase::deal) cuts and [`add`](DensityPhase::add)
    /// reads, which holds [`blocks`](DensityPhase::blocks) of them.
    #[must_use]
    pub fn shares_len(&self) -> usize {
        self.n_occ * self.n_occ + self.n_vir * self.n_vir
    }

    /// The doubles of `B_ia`'s part of the scratch: `B_ia` whole, or two
    /// blocks of it.
    fn b_len(&self) -> usize {
        let run = self.n_aux * self.n_vir;
        if self.resident {
            run * self.n_occ
        } else {
            2 * run * self.width
        }
    }

    /// The device scratch [`run_share`](DensityPhase::run_share) takes, in
    /// doubles, so eight times it is the bytes the phase uses of its
    /// grant: the two shares of the density, a block's Γ, `B_ia` whole or
    /// two blocks of it, then a block's row. 0 for a phase with no block.
    #[must_use]
    pub fn device_len(&self) -> usize {
        if self.width == 0 {
            return 0;
        }
        let row = self.width * self.n_occ * self.n_vir * self.n_vir;
        self.landing_len() + self.b_len() + row
    }

    /// The pinned staging [`run_share`](DensityPhase::run_share) takes, in
    /// doubles: one block of `B_ia`, on its way up.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        self.n_aux * self.n_vir * self.width
    }

    /// The pinned landing [`run_share`](DensityPhase::run_share) takes, in
    /// doubles: a block's two shares of the density and its Γ, on their
    /// way down. 0 for a phase with no block.
    #[must_use]
    pub fn landing_len(&self) -> usize {
        if self.width == 0 {
            return 0;
        }
        self.shares_len() + self.staging_len()
    }

    /// The host ends of every block, dealt over `n` GPUs: element `k` is
    /// GPU `k`'s, what its [`run_share`](DensityPhase::run_share) takes,
    /// the blocks `p ≡ k (mod n)` in order, each a pair of block `p`'s
    /// part of `gamma` and its part of `shares`. A GPU past the last block
    /// has none.
    ///
    /// `gamma` is the host's Γ, laid out as `B_ia`,
    /// `n_aux × n_occ × n_vir` with `Γ_Q,ia` at `Q + n_aux (a + n_vir i)`,
    /// so a block's part is its orbitals' contiguous run. `shares` holds
    /// [`blocks`](DensityPhase::blocks) times
    /// [`shares_len`](DensityPhase::shares_len) doubles, block `p`'s two
    /// shares at `p` times that: laid out by block, with no trace of the
    /// deal, for [`add`](DensityPhase::add). Neither's contents are read.
    ///
    /// ```
    /// use fb_mp2::DensityPhase;
    ///
    /// // Three occupied orbitals in blocks of one, over two GPUs.
    /// let (q, o, v) = (5, 3, 4);
    /// let phase = DensityPhase::new(q, o, v, DensityPhase::least_bytes(q, o, v)).unwrap();
    /// assert_eq!((phase.width(), phase.blocks(), phase.shares_len()), (1, 3, 9 + 16));
    /// let mut gamma = [0.0; 5 * 3 * 4];
    /// let mut shares = [0.0; 3 * 25];
    /// let mut dealt = phase.deal(2, &mut gamma, &mut shares);
    /// // GPU 0 has blocks 0 and 2, GPU 1 block 1.
    /// assert_eq!((dealt[0].len(), dealt[1].len()), (2, 1));
    /// dealt[1][0].0.fill(1.0);
    /// dealt[0][1].1.fill(2.0);
    /// assert_eq!((gamma[19], gamma[20], gamma[39], gamma[40]), (0.0, 1.0, 1.0, 0.0));
    /// assert_eq!((shares[49], shares[50]), (0.0, 2.0));
    /// ```
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(gamma.len(), self.n_aux * self.n_occ * self.n_vir),
        "Γ is n_aux × n_occ × n_vir"
    )]
    #[debug_requires(
        eq!(shares.len(), self.blocks() * self.shares_len()),
        "shares holds every block's two shares"
    )]
    #[must_use]
    pub fn deal<'a>(
        &self,
        n: usize,
        gamma: &'a mut [f64],
        shares: &'a mut [f64],
    ) -> Vec<Vec<(&'a mut [f64], &'a mut [f64])>> {
        let mut dealt: Vec<Vec<_>> = (0..n).map(|_| Vec::new()).collect();
        if self.width > 0 {
            let blocks = gamma
                .chunks_mut(self.staging_len())
                .zip(shares.chunks_mut(self.shares_len()));
            for (p, block) in blocks.enumerate() {
                dealt[p % n].push(block);
            }
        }
        dealt
    }

    /// Enqueue one GPU's share of the phase on its GPU's stream and bring
    /// its results down: `share` is GPU `k` of the `n` the phase
    /// is dealt over, its blocks I those `p ≡ k (mod n)`, and `blocks`
    /// their host ends in order, as [`deal`](DensityPhase::deal) cut
    /// them. For each, the row's gemms and its launches, then Γ_I into
    /// the block's first slice and its shares of P_ij and P_ab into the
    /// second, `n_occ × n_occ` then `n_vir × n_vir`, both column-major. A
    /// share with no block does nothing. One GPU's run is the share
    /// 0 of 1.
    ///
    /// The pair energies of every `i ≥ j` with i in the share's blocks go
    /// into `pairs` on the device, `n_occ × n_occ × 2`: `e_os(i, j)` at
    /// `i + n_occ j` and `e_ss(i, j)` at `n_occ² + i + n_occ j`,
    /// unweighted, as [`PairPhase::run_share`](crate::PairPhase::run_share)
    /// leaves them. No other element is written, and with no block on any
    /// share `pairs` is zeroed. Nothing of it comes down: the caller
    /// downloads each GPU's, [`gather`](DensityPhase::gather)s them and
    /// [`sum`](crate::sum)s the result.
    ///
    /// Every argument but `from.b_ia` is this GPU's own. The shares are
    /// independent, so one may be enqueued beside another, each from its
    /// GPU's thread.
    ///
    /// `from.b_ia` is `n_aux × n_occ × n_vir`, each occupied orbital's
    /// `n_aux × n_vir` matrix contiguous: `B_Q,ia` at
    /// `Q + n_aux (a + n_vir i)`. `from.eps_occ` and `from.eps_vir` are the
    /// active orbitals' energies on the device. `scratch` is
    /// [`device_len`](DensityPhase::device_len) doubles, `pinned.staging`
    /// [`staging_len`](DensityPhase::staging_len) and `pinned.landing`
    /// [`landing_len`](DensityPhase::landing_len); none's contents on
    /// entry are read, and both pinned buffers are handed back, staging
    /// first.
    ///
    /// Both pinned buffers are rings of one on `share.ring`, a stream of
    /// its own. A block of `B_ia` goes up as
    /// [`PairPhase::run_share`](crate::PairPhase::run_share)'s does. A
    /// row's results come down on that stream forked from the GPU's stream
    /// behind the row's last gemm and joined back into it, so the next
    /// row's first write waits for the copy; the host waits on that copy,
    /// once the next row is enqueued, before it reads the landing buffer
    /// and hands it to the next download, and never on the GPU's stream
    /// (`docs/gpu_layer.md`, "The runtime").
    ///
    /// # Errors
    /// `Unsupported` for a block's `n_occ` rows of tiles past the launch's
    /// `i32`. An enqueue's failure, or a fault a wait on a pinned buffer's
    /// copy surfaces; the buffer is then leaked, since a copy of it may
    /// still run.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(from.b_ia.len(), self.n_aux * self.n_occ * self.n_vir),
        "B_ia is n_aux × n_occ × n_vir"
    )]
    #[debug_requires(
        eq!(from.eps_occ.len(), self.n_occ) && eq!(from.eps_vir.len(), self.n_vir),
        "an energy an active orbital"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), pinned.staging.len())
            && le!(self.landing_len(), pinned.landing.len())
            && le!(2 * self.n_occ * self.n_occ, pairs.len()),
        "the scratch, the staging, the landing and the pair energies hold what the phase declared"
    )]
    #[debug_requires(
        eq!(blocks.len(), (self.blocks() + share.n_gpus - 1 - share.k) / share.n_gpus),
        "blocks holds the share's blocks, as deal cut them"
    )]
    pub fn run_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: Share<'_>,
        pinned: Pinned<H>,
        from: &Sources<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        pairs: &mut impl DeviceSliceMut<f64>,
        blocks: &mut [(&mut [f64], &mut [f64])],
    ) -> Result<(H, H)> {
        let (o, w) = (self.n_occ, self.width);
        let (k, n_gpus, gpu, ring) = (share.k, share.n_gpus, share.gpu, share.ring);
        let (b_ia, eps_occ, eps_vir) = (from.b_ia, &from.eps_occ, &from.eps_vir);
        let Pinned { staging, landing } = pinned;
        if w == 0 && o > 0 {
            gpu.stream().zero(&mut part_mut(pairs, 0, 2 * o * o))?;
        }
        if w == 0 || blocks.is_empty() {
            return Ok((staging, landing));
        }
        let s = self.sizes();
        let run = s.run;
        let (results, mut rest) = split_at_mut(scratch, self.landing_len());
        let (b, row) = split_at_mut(&mut rest, self.b_len());
        let mut dev = Scratch { results, b, row };
        let mut staging = Ring::Home(staging);
        let mut landing = Ring::<H, false>::Home(landing);
        // Resident, B_ia whole ahead of the first row. Only the first copy
        // is forked from the GPU's stream, behind what the caller enqueued
        // on the scratch; the rest run beside it, into parts nothing has
        // touched.
        //
        // Each stage below ends over the GPU's stream, which every copy on
        // the ring is joined back into (`docs/diagnostics.md`, "Scopes").
        let stage = scope!(trace, "rows");
        for up in (0..if self.resident { o } else { 0 }).step_by(w) {
            let len = run * w.min(o - up);
            let dst = &mut part_mut(&mut dev.b, run * up, len);
            staging = Ring::upload(
                gpu.stream(),
                ring,
                staging.fill(&b_ia[run * up..][..len])?,
                dst,
                up == 0,
            )?;
        }
        stage.end([gpu.stream()])?;
        for at in 0..blocks.len() {
            let i0 = w * (k + n_gpus * at);
            let ni = w.min(o - i0);
            let tiles = i32::try_from(ni * o).map_err(|_| {
                Error::unsupported(format!(
                    "the MP2 density: a block's {ni} × {o} tiles are past the launch's i32"
                ))
            })?;
            if !self.resident {
                let dst = &mut part_mut(&mut dev.b, 0, run * ni);
                let src = &b_ia[run * i0..][..run * ni];
                staging = stream_block(gpu, ring, staging, src, dst)?;
            }
            for j0 in (0..o).step_by(w) {
                let pair = self.pair(&s, i0, j0);
                if !self.resident && j0 != i0 {
                    let dst = &mut part_mut(&mut dev.b, run * w, run * pair.nj);
                    let src = &b_ia[run * j0..][..run * pair.nj];
                    staging = stream_block(gpu, ring, staging, src, dst)?;
                }
                integrals(gpu, &s, &pair, &mut dev)?;
                energies(gpu, &s, &pair, &dev, eps_occ, eps_vir, pairs)?;
                let stage = scope!(trace, "amplitudes");
                let row = &mut part_mut(&mut dev.row, 0, ni * s.slab);
                amplitudes(gpu, pair.block, eps_occ, eps_vir, row)?;
                stage.end([gpu.stream()])?;
                gamma(gpu, &s, &pair, &mut dev)?;
            }
            densities(gpu, &s, ni, tiles, &mut dev)?;
            // The row before's results, landed while this row was
            // enqueued: out of the landing buffer before it is rewritten.
            let stage = scope!(trace, "download");
            let host = match landing {
                Ring::Home(host) => host,
                copy => {
                    let (gamma, shares) = &mut blocks[at - 1];
                    land(copy.home()?, gamma, shares)
                }
            };
            let down = part(&dev.results, 0, s.shares + run * ni);
            landing = Ring::download(gpu.stream(), ring, host, &down)?;
            stage.end([gpu.stream()])?;
        }
        let stage = scope!(trace, "download");
        let staging = staging.home()?;
        // The last row's results; a share with a block has enqueued one.
        let last = blocks.len() - 1;
        let landing = match landing {
            Ring::Home(host) => host,
            copy => {
                let (gamma, shares) = &mut blocks[last];
                land(copy.home()?, gamma, shares)
            }
        };
        drop(stage);
        Ok((staging, landing))
    }

    /// The walk's extents, as the host indexes them and as a gemm and a launch take them.
    fn sizes(&self) -> Sizes {
        let (q, o, v) = (self.n_aux, self.n_occ, self.n_vir);
        let tile = v * v;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "DensityPhase::new's contract, and its refusal of a tile past i32"
        )]
        let (qi, oi, vi, tile_i) = (q as i32, o as i32, v as i32, tile as i32);
        Sizes {
            o,
            v,
            run: q * v,
            tile,
            slab: o * tile,
            shares: self.shares_len(),
            qi,
            oi,
            vi,
            tile_i,
        }
    }

    /// The block pair of the blocks from `i0` and `j0`, and where the two lie in the scratch: slices
    /// of `B_ia`, or the two streamed blocks, the diagonal's both I's.
    fn pair(&self, s: &Sizes, i0: usize, j0: usize) -> Pair {
        let (o, w) = (self.n_occ, self.width);
        let (ni, nj) = (w.min(o - i0), w.min(o - j0));
        let (at_i, at_j) = match (self.resident, j0 == i0) {
            (true, _) => (s.run * i0, s.run * j0),
            (false, true) => (0, 0),
            (false, false) => (0, s.run * w),
        };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "DensityPhase::new's contract: a block lies in the occupied orbitals, and its width's cut at i32::MAX / n_vir"
        )]
        let (cols, block) = (
            (nj * s.v) as i32,
            BlockPair {
                n_occ: s.oi,
                n_vir: s.vi,
                i0: i0 as i32,
                ni: ni as i32,
                j0: j0 as i32,
                nj: nj as i32,
            },
        );
        Pair {
            i0,
            ni,
            j0,
            nj,
            at_i,
            at_j,
            cols,
            block,
        }
    }

    /// P_ij and P_ab, the unrelaxed density, from every block's two
    /// shares: `shares` as [`deal`](DensityPhase::deal) cut it and every
    /// GPU's [`run_share`](DensityPhase::run_share) filled it, added in
    /// block order from zero, whatever the GPU count and the deal. `p_ij`
    /// is `n_occ × n_occ` and `p_ab` `n_vir × n_vir`, both symmetric;
    /// with no block both are zeroed.
    ///
    /// ```
    /// use fb_mp2::DensityPhase;
    ///
    /// // One occupied orbital, two virtuals: one block, P_ij then P_ab.
    /// let phase = DensityPhase::new(3, 1, 2, usize::MAX).unwrap();
    /// let (mut p_ij, mut p_ab) = ([f64::NAN; 1], [f64::NAN; 4]);
    /// phase.add(&[-3.0, 1.0, 0.5, 0.5, 2.0], &mut p_ij, &mut p_ab);
    /// assert_eq!((p_ij, p_ab), ([-3.0], [1.0, 0.5, 0.5, 2.0]));
    /// ```
    #[debug_requires(
        eq!(shares.len(), self.blocks() * self.shares_len()),
        "shares holds every block's two shares"
    )]
    #[debug_requires(
        eq!(p_ij.len(), self.n_occ * self.n_occ) && eq!(p_ab.len(), self.n_vir * self.n_vir),
        "P_ij is n_occ × n_occ and P_ab n_vir × n_vir"
    )]
    pub fn add(&self, shares: &[f64], p_ij: &mut [f64], p_ab: &mut [f64]) {
        p_ij.fill(0.0);
        p_ab.fill(0.0);
        if self.width == 0 {
            return;
        }
        for block in shares.chunks(self.shares_len()) {
            let (oo, vv) = block.split_at(p_ij.len());
            p_ij.iter_mut().zip(oo).for_each(|(sum, x)| *sum += x);
            p_ab.iter_mut().zip(vv).for_each(|(sum, x)| *sum += x);
        }
    }

    /// Every pair energy `i ≥ j` into `pairs`, `n_occ × n_occ × 2` on the
    /// host, each from the buffer of the GPU whose block I holds i:
    /// `shares[k]` is what GPU `k`'s [`run_share`](DensityPhase::run_share)
    /// left in its `pairs`, read back, of a phase dealt over
    /// `shares.len()` GPUs. The elements above the diagonal are not
    /// written; with no block, `pairs` is zeroed. Laid out by pair, as
    /// [`PairPhase::gather`](crate::PairPhase::gather)'s, so
    /// [`sum`](crate::sum) adds it in the same order on any GPU count.
    ///
    /// ```
    /// use fb_mp2::DensityPhase;
    ///
    /// // Three occupied orbitals in blocks of one, dealt to two GPUs:
    /// // blocks 0 and 2 GPU 0's, block 1 GPU 1's.
    /// let (q, o, v) = (5, 3, 4);
    /// let phase = DensityPhase::new(q, o, v, DensityPhase::least_bytes(q, o, v)).unwrap();
    /// let shares = [[0.0; 18], [1.0; 18]];
    /// let mut pairs = [f64::NAN; 18];
    /// phase.gather(&shares, &mut pairs);
    /// // e_os(i, j) at i + 3 j: the row of i is block i's.
    /// assert_eq!(pairs[0..3], [0.0, 1.0, 0.0]);
    /// assert_eq!(pairs[4..6], [1.0, 0.0]);
    /// assert_eq!(pairs[8], 0.0);
    /// // Above the diagonal nothing is written.
    /// assert!(pairs[3].is_nan() && pairs[6].is_nan() && pairs[7].is_nan());
    /// ```
    #[debug_requires(lt!(0, shares.len()), "a GPU's share at least")]
    #[debug_requires(
        eq!(pairs.len(), 2 * self.n_occ * self.n_occ)
            && shares.iter().all(|s| s.as_ref().len() == pairs.len()),
        "pairs and every share are n_occ × n_occ × 2"
    )]
    pub fn gather<S: AsRef<[f64]>>(&self, shares: &[S], pairs: &mut [f64]) {
        let o = self.n_occ;
        if self.width == 0 {
            pairs.fill(0.0);
            return;
        }
        for spin in [0, o * o] {
            for j in 0..o {
                for i in j..o {
                    let at = spin + i + o * j;
                    pairs[at] = shares[(i / self.width) % shares.len()].as_ref()[at];
                }
            }
        }
    }
}

/// A row's results out of the landing buffer's head into its block's host
/// ends, the two shares of the density then Γ_I; the buffer, to be
/// rewritten.
fn land<H: DerefMut<Target = [f64]>>(host: H, gamma: &mut [f64], shares: &mut [f64]) -> H {
    let (head, tail) = host.split_at(shares.len());
    shares.copy_from_slice(head);
    gamma.copy_from_slice(&tail[..gamma.len()]);
    host
}

/// The walk's extents: one occupied orbital's `B_i` and Γ_i (`run`), a tile, an orbital's row of
/// tiles (`slab`) and a block's two shares of the density, and the dimensions a gemm takes.
struct Sizes {
    /// The occupied orbitals.
    o: usize,
    /// The virtual orbitals.
    v: usize,
    /// One occupied orbital's `B_i`, `n_aux n_vir`.
    run: usize,
    /// A tile, `n_vir²`.
    tile: usize,
    /// An orbital's row of tiles, `n_occ n_vir²`.
    slab: usize,
    /// A block's two shares of the density.
    shares: usize,
    /// `n_aux` as a gemm takes it.
    qi: i32,
    /// `n_occ` as a gemm takes it.
    oi: i32,
    /// `n_vir` as a gemm takes it.
    vi: i32,
    /// A tile as a gemm takes it.
    tile_i: i32,
}

/// A block pair of the walk: its two blocks, where each lies in `B_ia`'s part of the scratch, and
/// the pair as a gemm and a launch take it.
pub(crate) struct Pair {
    /// Block I's first orbital.
    pub(crate) i0: usize,
    /// Block I's orbitals.
    pub(crate) ni: usize,
    /// Block J's first orbital.
    pub(crate) j0: usize,
    /// Block J's orbitals.
    pub(crate) nj: usize,
    /// Where block I lies in `B_ia`'s part.
    pub(crate) at_i: usize,
    /// Where block J lies in `B_ia`'s part.
    pub(crate) at_j: usize,
    /// Block J's columns, `nj n_vir`.
    pub(crate) cols: i32,
    /// The pair as a launch takes it.
    pub(crate) block: BlockPair,
}

/// The phase's device scratch, cut into its three parts.
struct Scratch<'a> {
    /// A block's two shares of the density, then its Γ.
    results: PartMut<'a, f64>,
    /// `B_ia` whole, or two blocks of it.
    b: PartMut<'a, f64>,
    /// A block's row of tiles.
    row: PartMut<'a, f64>,
}

/// One block of `B_ia`, `src`, up into `dst` through the staging ring, forked from the GPU's
/// stream.
///
/// It waits on the staging's last copy before it refills the buffer, as
/// [`run_share`](DensityPhase::run_share) says.
fn stream_block<'s, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    ring: &'s ForkStream,
    staging: Ring<'s, H>,
    src: &[f64],
    dst: &mut PartMut<'_, f64>,
) -> Result<Ring<'s, H>> {
    let stage = scope!(trace, "rows");
    let staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
    stage.end([gpu.stream()])?;
    Ok(staging)
}

/// `(ia|jb)` for each orbital i of block I against J: the tiles of i's row from `j0`, `n_vir × (nj
/// n_vir)`.
fn integrals(gpu: &GpuResources, s: &Sizes, at: &Pair, dev: &mut Scratch<'_>) -> Status {
    let stage = scope!(trace, "pairs");
    let b_j = part(&dev.b, at.at_j, s.run * at.nj);
    for il in 0..at.ni {
        gpu.gemm(
            OP_T,
            OP_N,
            s.vi,
            at.cols,
            s.qi,
            1.0,
            &part(&dev.b, at.at_i + s.run * il, s.run),
            s.qi,
            &b_j,
            s.qi,
            0.0,
            &mut part_mut(&mut dev.row, s.slab * il + s.tile * at.j0, s.tile * at.nj),
            s.vi,
        )?;
    }
    stage.end([gpu.stream()])?;
    Ok(())
}

/// Each orbital i of block I's pair energies against J's orbitals j ≤ i, from its tiles before they
/// turn into T̃.
///
/// The tiles are `n_vir × (nj n_vir)` at leading dimension `n_vir`, a block pair of one orbital i.
fn energies(
    gpu: &GpuResources,
    s: &Sizes,
    at: &Pair,
    dev: &Scratch<'_>,
    eps_occ: &impl DeviceSlice<f64>,
    eps_vir: &impl DeviceSlice<f64>,
    pairs: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let stage = scope!(trace, "energies");
    for il in (0..at.ni).filter(|&il| at.j0 <= at.i0 + il) {
        let i = at.i0 + il;
        let n_j = at.nj.min(i + 1 - at.j0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "DensityPhase::new's contract: each is at most n_occ"
        )]
        let (i_i, n_ji) = (i as i32, n_j as i32);
        pair_energies(
            gpu,
            BlockPair {
                i0: i_i,
                ni: 1,
                nj: n_ji,
                ..at.block
            },
            &part(&dev.row, s.slab * il + s.tile * at.j0, s.tile * n_j),
            eps_occ,
            eps_vir,
            pairs,
        )?;
    }
    stage.end([gpu.stream()])?;
    Ok(())
}

/// `Γ_i += B_J T̃_i,Jᵀ` for each orbital i of block I, the first column block's overwriting what the
/// row before left.
fn gamma(gpu: &GpuResources, s: &Sizes, at: &Pair, dev: &mut Scratch<'_>) -> Status {
    let stage = scope!(trace, "gamma");
    let b_j = part(&dev.b, at.at_j, s.run * at.nj);
    for il in 0..at.ni {
        gpu.gemm(
            OP_N,
            OP_T,
            s.qi,
            s.vi,
            at.cols,
            1.0,
            &b_j,
            s.qi,
            &part(&dev.row, s.slab * il + s.tile * at.j0, s.tile * at.nj),
            s.vi,
            if at.j0 == 0 { 0.0 } else { 1.0 },
            &mut part_mut(&mut dev.results, s.shares + s.run * il, s.run),
            s.qi,
        )?;
    }
    stage.end([gpu.stream()])?;
    Ok(())
}

/// A block's row of `ni` orbitals' `tiles` tiles from T̃ to X, then its shares of the two
/// densities, Gram matrices of it.
fn densities(
    gpu: &GpuResources,
    s: &Sizes,
    ni: usize,
    tiles: i32,
    dev: &mut Scratch<'_>,
) -> Status {
    let (o, v) = (s.o, s.v);
    let stage = scope!(trace, "densities");
    density_factors(
        gpu,
        s.vi,
        tiles,
        &mut part_mut(&mut dev.row, 0, ni * s.slab),
    )?;
    // P_ij's: an orbital of the block's tiles as the o columns of
    // a v² × o matrix.
    for il in 0..ni {
        let x_i = part(&dev.row, s.slab * il, s.slab);
        gpu.gemm(
            OP_T,
            OP_N,
            s.oi,
            s.oi,
            s.tile_i,
            -2.0,
            &x_i,
            s.tile_i,
            &x_i,
            s.tile_i,
            if il == 0 { 0.0 } else { 1.0 },
            &mut part_mut(&mut dev.results, 0, o * o),
            s.oi,
        )?;
    }
    // P_ab's: the row as one v × (ni o v) matrix, as many tiles a
    // gemm as its 32-bit column count takes.
    let most = i32::MAX as usize / v;
    for t0 in (0..ni * o).step_by(most) {
        let nt = most.min(ni * o - t0);
        let x = part(&dev.row, s.tile * t0, s.tile * nt);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "nt is at most i32::MAX / n_vir, the walk's step"
        )]
        let cols = (nt * v) as i32;
        gpu.gemm(
            OP_N,
            OP_T,
            s.vi,
            s.vi,
            cols,
            2.0,
            &x,
            s.vi,
            &x,
            s.vi,
            if t0 == 0 { 0.0 } else { 1.0 },
            &mut part_mut(&mut dev.results, o * o, s.tile),
            s.vi,
        )?;
    }
    stage.end([gpu.stream()])?;
    Ok(())
}
