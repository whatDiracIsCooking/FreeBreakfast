//! Runs a J/K call across the GPUs: [`EriManager::build_jk`].

use std::ops::Range;
use std::sync::PoisonError;
use std::sync::atomic::Ordering;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::le;
use fb_core_gpu::budget::{LockId, ManagerId};
use fb_core_gpu::device::DeviceSlice;
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;

use super::EriManager;
use crate::df_eri::dims::EriDims;
use crate::df_eri::fragments::{Fragment, broadcast, reduce};
use crate::df_eri::layout::{PassShape, jk_layout};
use crate::df_eri::pass::gpu_pass;
use crate::df_eri::{Density, GPU0, JkSum};

impl EriManager {
    /// J and K for each density of `d`, summed as each of `sums` weighs
    /// them into its matrices: one J/K call,
    ///
    /// ```text
    /// J = Σ_Q B_Q (B_Q · D)        K = Σ_Q B_Q D B_Q
    /// ```
    ///
    /// with `B_Q` row `Q` of B as a square matrix. `d[i]` is density `i`,
    /// on gpu0, and each sum is left on gpu0 ([`JkSum`]). It takes
    /// no lock: the GPU
    /// guards and the manager's come in `held`, taken by the wrapper;
    /// `dims` and `basis` are the ones it was made and built for. It reads
    /// the densities and writes the sums' matrices, and keeps nothing of the
    /// caller's.
    ///
    /// # Across the GPUs
    ///
    #[doc = include_str!("../figures/eri_pass_gpus.svg")]
    ///
    /// 1. **The densities cross through the host**, on several GPUs.
    ///    Each matrix given, D or a factor, and a shared right factor
    ///    once, is downloaded from gpu0 on
    ///    the manager's first stream, forked from gpu0's stream behind the
    ///    caller's work, and its one host end is uploaded to
    ///    every other GPU in one `Pending`.
    /// 2. **Every GPU contracts its own share of B's rows**
    ///    ([`fan_out`]) into its fragment of each sum, its resident rows
    ///    where they lie and the rest through the pass's ring, below. gpu0
    ///    reads the caller's matrices, every other GPU its copies. Each
    ///    density's J and K go into the sums at their weights as they are
    ///    contracted, so a GPU holds one matrix a sum and none a J or a K,
    ///    and a closed shell's `J - K/2` crosses as one matrix, not two.
    /// 3. **The sums are reduced onto gpu0** by the collectives
    ///    library ([`reduce`]): each GPU's half of the sum goes on its
    ///    own stream, behind its contractions, gpu0's writing each sum's
    ///    matrix, and nothing crosses the host or waits on it. The sum's
    ///    order is the library's, so a sum differs from one in GPU order by
    ///    rounding, at most `n_gpus × ε × Σ_g |fragment_g|` an element. On
    ///    one GPU its fragments are the result, copied on the GPU's
    ///    stream. Logical GPUs sharing one device, a test facility, form
    ///    no clique: their fragments are downloaded on each GPU's
    ///    manager stream, summed on the host in gpu0's pinned staging in
    ///    GPU order, and uploaded into the sums' matrices.
    ///
    /// The pass joins the manager's streams before it returns: the wrapper
    /// does not know them.
    ///
    /// **Its stages** are three scopes of the caller's step, `broadcast`,
    /// `contract` and `reduce`, consecutive from the call's first
    /// statement to its last, each ended as a stage over every GPU's
    /// stream ([`Scope::end`](fb_core_gpu::flow::Scope::end)): under the
    /// run's `sync_stages`, a measurement, each runs to the slowest GPU's
    /// end of it; without it the pass adds no sync. `contract`'s own
    /// stages, `trace` scopes on each GPU's thread, are an aux batch's
    /// `rows of B` (its host copy, upload and gather, or its gather from
    /// the resident rows, ended on its ring buffer's stream) and, on the
    /// GPU's stream, the `shared half-transform` `X_Q = B_Q R`, each
    /// density's `half-transform` (`B_Q C`, `B_Q L` or `B_Q D`), its `J`
    /// (`γ_Q` and `Σ_Q γ_Q B_Q`) and its `K` products into the sums: under
    /// `sync_stages` each ends in a sync of its stream, which also ends a
    /// batch's overlap of its upload with the last one's contraction
    /// (`docs/measured/hessian.md`, "One response pass by stage").
    ///
    /// # The pass's ring
    ///
    /// A GPU's share is contracted in aux batches of [`Self::pass_width`]
    /// rows, [`Self::jk_width`] for the densities the manager was made
    /// for, narrower for more, so their squares fit beside the batch, its resident rows' and then the rest's, each through one of
    /// the pass's ring buffers, `[eri] ring` of them, each with a pinned
    /// end and a stream of the manager's own. A batch of rows that are not
    /// resident is streamed:
    ///
    /// 1. **The host copy.** The batch's rows of B are copied into the
    ///    ring buffer's pinned end, once the upload that last read those
    ///    bytes has run: a wait on that upload's `Pending`, its stream
    ///    alone, joined at the ring buffer's first batch of the pass with
    ///    the upload of its gather tables, which [`gather_tables`](fb_integrals_sys::gather_tables) checks
    ///    and uploads once a pass on the ring buffer's stream, for every
    ///    gather on it to read.
    /// 2. **The upload and the gather, on the ring buffer's stream.** The
    ///    packed rows go up and [`packed_gather`] spreads each into a
    ///    square `n_ao × n_ao` matrix, the stream forked from the GPU's
    ///    behind the contraction that last read the buffer.
    /// 3. **The contraction, on the GPU's stream,** the ring buffer's
    ///    stream joined into it behind the gather.
    ///
    #[doc = include_str!("../figures/eri_pass_ring.svg")]
    ///
    /// So a batch's host copy and its upload both run while the batch
    /// before is contracted, and the GPU waits for the host only when the
    /// copy of a batch takes longer than its contraction. The copy is one
    /// `memcpy` on the GPU's one host thread, about 14 to 16 GB/s, against
    /// the 25 GB/s a pinned upload reaches; it binds a pass whose device
    /// work moves its streamed bytes faster than that. An fp64 pass on a
    /// card with slow fp64 is the device's, and its copy hides under the
    /// contractions; an fp32 pass is the copy's, and so is an fp64 pass on
    /// a card with fast fp64 at the sizes measured (`docs/measured/df_rhf.md`,
    /// "The host copy of a streamed pass").
    /// Under `Resident::Direct` alone the streamed rows could be a
    /// `PinnedBuf` the upload reads in place, taking the copy off the host
    /// thread; that is unmeasured.
    ///
    /// **A batch of resident rows** ([`Self::resident_rows`], the first of
    /// the share) makes neither move 1 nor the upload: its gather reads the rows where they lie on the GPU, into
    /// the ring buffer's squares, and the host waits for nothing, but at
    /// the ring buffer's first batch on its gather tables' upload. On one
    /// GPU the build placed them whole. On several the build placed each
    /// GPU's own columns of them, and the first pass after a build, unless
    /// a gradient pass or a J/K derivative came first, fills the other
    /// GPUs' columns from the host before its batches, and gives their
    /// pages of the slab back where the budget gives them back ("The host
    /// copy", on [`EriManager`]); a later pass reads only the streamed rows
    /// from the host, and with every row resident none.
    ///
    /// A batch's rows are the same doubles on the GPU however they got
    /// there, so a pass's J and K depend on the resident rows only through
    /// where the batches are cut: with every row resident, or none, or
    /// whole batches of them, the batches are the streamed pass's and so
    /// are J and K; otherwise the resident rows' last batch is short and
    /// the aux sum is reassociated, rounding of at most
    /// `n_batches × ε × Σ_Q |term_Q|` an element.
    ///
    /// # The contractions
    ///
    /// An aux batch is uploaded and gathered once, and contracted with each
    /// density in turn, its J and K added into each sum at that sum's
    /// weights (`J += …` below is `sum += j[i] …`, and likewise K; a
    /// product no sum weighs is skipped). From [`Density::Occupied`], the
    /// factor C of `D = 2 C Cᵀ`:
    ///
    /// ```text
    /// M_Q = B_Q C              one batched gemm; the blocks side by side are M
    /// γ_Q = 2 M_Q · C          one gemv: γ_Q = B_Q · D
    /// J  += Σ_Q γ_Q B_Q        one gemv
    /// K  += 2 M Mᵀ             a syrk on CUDA, a gemm on HIP
    /// ```
    ///
    /// The syrk writes K's lower triangle alone; a sum it went into is
    /// mirrored on the GPU's stream once the pass's batches are done, every
    /// other term of it being symmetric; which of the two is used is
    /// whichever measured faster on the backend. From [`Density::Shared`],
    /// `D = L Rᵀ + R Lᵀ` with R shared by every such density of the pass,
    /// `X_Q = B_Q R` once a batch for all of them, and for each:
    ///
    /// ```text
    /// X_Q = B_Q R              one batched gemm, once for every density
    /// γ_Q = 2 X_Q · L          one gemv: γ_Q = B_Q · D, B_Q symmetric
    /// J  += Σ_Q γ_Q B_Q        one gemv
    /// Y_Q = B_Q L              one batched gemm
    /// K  += Y Xᵀ               one gemm over the blocks side by side
    /// ```
    ///
    /// and, in a pass with no [`Density::Occupied`], every symmetric term
    /// (J, and K from D) at half its weight, so that once the batches are
    /// done each sum plus its transpose is the sum asked for: `Y Xᵀ + X
    /// Yᵀ` for one gemm, not two.
    ///
    /// From [`Density::Dense`]:
    ///
    /// ```text
    /// γ_Q = B_Q · D            one gemv
    /// J  += Σ_Q γ_Q B_Q        one gemv
    /// K  += Σ_Q (B_Q D) B_Qᵀ   one batched gemm for every B_Q D, then one gemm
    /// ```
    ///
    /// From D, K costs two `n_aux × n_ao³` products; from C, two
    /// `n_aux × n_ao² × n_occ` ones, and from a left factor of k columns
    /// two `n_aux × n_ao² × k` ones and its share of the third, `B_Q R`;
    /// J comes from the same half-transformed B.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`, naming
    /// `[eri] mem_per_gpu`, for more densities and sums than a pass holds
    /// at one row ([`Self::pass_width`]),
    /// before anything is enqueued: [`Self::jk_densities`] asks the same of
    /// a plan.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If a guard of [`Self::b`] or [`Self::b32`] is
    /// held across the pass that fills the resident rows and gives the
    /// host copy back.
    #[debug_requires(le!(1, d.len()), "a density at least")]
    #[debug_requires(
        sums.iter().all(|s| s.j.len() == d.len() && s.k.len() == d.len()),
        "a weight on each density's J and K"
    )]
    #[debug_requires(
        sums.iter().all(|s| s.j.iter().chain(s.k).any(|&w| w != 0.0)),
        "every sum weighs a J or a K"
    )]
    #[debug_requires(
        d.iter().filter_map(|m| m.right().zip(m.cols())).all(|(r, k)| {
            d.iter()
                .find_map(|m| m.right().zip(m.cols()))
                .is_some_and(|(r0, k0)| r.as_ptr().addr() == r0.as_ptr().addr() && r.len() == r0.len() && k == k0)
        }),
        "every left factor of the pass is against the same right factor"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[track_caller]
    pub fn build_jk(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (d, fp32): (&[Density<'_>], bool),
        sums: &mut [JkSum<'_, '_>],
    ) -> Status {
        let stage = scope!("broadcast");
        if fp32 && self.b.host32.is_none() {
            return Err(Error::unsupported(
                "[eri] fp32_copy: an fp32 J/K call reads B's fp32 copy, which the plan does not \
                 keep; set it",
            ));
        }
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let n2 = dims.n_ao * dims.n_ao;
        let weights: Vec<(&[f64], &[f64])> = sums.iter().map(|s| (s.j, s.k)).collect();
        // The shape the pass runs at: no K's half-transform where no sum
        // weighs a K, no copies on one GPU.
        let shape = PassShape::of_run(dims.n_ao, d, &weights, (self.b.resident.len(), fp32));
        let Some(jk_width) = self.width_of(dims, &shape, fp32) else {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: a J/K call of {} densities into {} sums holds no aux batch \
                 of one row in the ERI buffer; raise it",
                d.len(),
                sums.len()
            )));
        };
        let layout = jk_layout(dims, &shape, jk_width, self.depth, fp32);
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let shares: Vec<Range<usize>> = (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect();
        // A pass's layout follows its densities and sums, so its tenants
        // can lie where the last call's did, which the GPU's stream may
        // still read (the last pass's sums on their way to the caller):
        // every manager stream is forked from its GPU's stream behind that
        // work before it writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            for fork in &st.ring {
                fork.fork_from(gpu.stream())?;
            }
        }
        // The resident rows whole on every GPU, the first pass since a
        // build on several GPUs.
        self.b.fill(&mut state)?;

        // Each density, or its factor, and the shared right factor reach
        // the other GPUs through the host: a download from gpu0 on the
        // manager's stream after the caller's work, then one host end
        // uploaded to every other GPU in one `Pending`.
        if n_gpus > 1 {
            let right = d.iter().find_map(|m| m.right());
            let copies = (d.iter().zip(layout.d.iter().zip(&layout.h_d)))
                .map(|(m, (&at, &h_at))| (m.matrix(), at, h_at))
                .chain(right.map(|r| (r, layout.right, layout.h_right)));
            for (m, at, h_at) in copies {
                let (device, host) = (
                    layout.r.span::<f64>(at, m.len()),
                    layout.p.span::<f64>(h_at, m.len()),
                );
                broadcast(&mut state, &m, &device, &host)?;
            }
        }
        stage.end(gpus.iter().map(|g| g.stream()))?;
        let stage = scope!("contract");
        // The host copy while it holds a row a batch reads, a streamed
        // one: with every row resident no batch reads the host.
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        let host32 =
            (self.b.host32.as_ref()).map(|h| h.read().unwrap_or_else(PoisonError::into_inner));
        let streams = self.b.streams(n_gpus);
        let b = if streams { &host[..] } else { &[] };
        let b32 = host32.as_ref().map(|h| if streams { &h[..] } else { &[] });
        let work: Vec<_> = gpus.iter_mut().zip(state.iter_mut()).zip(&shares).collect();
        let l = &layout;
        let resident = &self.b.resident;
        fan_out(work, |((gpu, st), share)| {
            // gpu0 reads the caller's densities, every other GPU its copies.
            let source = (gpu.gpu() == GPU0).then_some(d);
            let pass = if fp32 {
                gpu_pass::<f32>
            } else {
                gpu_pass::<f64>
            };
            pass(
                dims,
                basis,
                (b, b32),
                share.clone(),
                resident[gpu.gpu()],
                jk_width,
                gpu,
                st,
                l,
                source,
                d,
                &weights,
            )
        })?;
        stage.end(gpus.iter().map(|g| g.stream()))?;
        drop((host, host32));
        let stage = scope!("reduce");

        // The reduction onto gpu0: every sum in one call, so the host
        // sum's waits are shared.
        let mut fragments: Vec<_> = (sums.iter_mut().zip(layout.sums.iter().zip(&layout.h_sums)))
            .map(|(s, (&at, &h_at))| {
                Fragment::new(layout.r.span(at, n2), layout.p.span(h_at, n2), &mut s.into)
            })
            .collect();
        reduce(&mut gpus, &mut state, &mut fragments)?;
        drop(fragments);
        stage.end(gpus.iter().map(|g| g.stream()))?;
        self.passes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
