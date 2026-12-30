//! Builds and loads B across the GPUs: [`EriManager::build`] and
//! [`EriManager::load`].

use std::ops::Range;
use std::sync::PoisonError;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::le;
use fb_core_gpu::budget::{DeviceBuf, Lease};
use fb_core_gpu::flow::{Held, StepStreams, fan_out};

use super::EriManager;
use crate::df_eri::GPU0;
use crate::df_eri::builder::{Build, Card, Rows, gpu_build, gpu_load};
use crate::df_eri::dims::EriDims;
use crate::df_eri::gradient::Bases;
use crate::df_eri::layout::{batches, share};

impl EriManager {
    /// Build B: factor `metric`, the fitting metric (P|Q) on each GPU of
    /// `streams`, on every GPU, and build the fitted tensor,
    ///
    /// ```text
    /// B[Q][μν] = Σ_P L⁻¹[Q][P] (P|μν)
    /// ```
    ///
    /// with L the metric's Cholesky factor, into the manager's slab on the host
    /// heap. What the manager then holds, and how it is sized, is on
    /// [`EriManager`]; this section is the build.
    ///
    /// # B is built over pairs
    ///
    /// A pair column of B depends on every P, so a batch of P cannot be fitted
    /// alone; a batch of pairs can. A pair batch is a run of one class's shell
    /// pairs, at most the pair batch width in columns ([`EriManager::width`]),
    /// and the batches partition B's pair columns, which is checked when the
    /// list is made. Each GPU takes a contiguous run of batches, the `g`-th of
    /// `n` equal runs of the list, and so one contiguous range of columns in
    /// every row of B: the rows are cut at the GPUs' column boundaries by
    /// `split_at_mut`, and each GPU lands its batches in its own slices, safe
    /// code with no shared pointer. No GPU needs anything from another
    /// ([`EriManager`] draws the cut).
    ///
    /// **(μν|P) is spherical from the kernel.** `ssperi3<la, lb, lP>`
    /// ([`three_center_spherical_class`]) writes all three indices as real
    /// solid harmonics, each pair's block at its spherical pair column, the
    /// layout the fit reads. No bra transform runs, and the ring holds no
    /// Cartesian batch and no transform scratch. It is plain FP64.
    ///
    /// # The screen
    ///
    /// At a positive `[eri] schwarz_threshold`, each class's records' dressed
    /// Schwarz bounds are formed on the GPU ([`record_bound`]), read on the
    /// host once, before the first batch, and summed per shell pair. The
    /// sum is at least `sqrt((mn|mn))` for every Cartesian `m`, `n` of the
    /// pair, and carried to the spherical functions by its class's factor
    /// (`records.rs`, `spherical_factor`: 1 through p, above 1 from d) for
    /// every spherical one. A pair whose carried sum is under the threshold
    /// has no cells: the ring buffer its batch is written into is zeroed
    /// first, and its columns of B are zero ([`EriManager::dropped_pairs`]
    /// counts them). The fit is a projection, `Σ_Q B_Q,mn² <= (mn|mn)`, so
    /// a dropped column's 2-norm is under the threshold. B and the ring
    /// stay at the unscreened bound `dims` gives, so the budget does not
    /// depend on the threshold, and 0 is the unscreened build.
    ///
    /// # The build's ring
    ///
    /// `[eri] ring` pair batches are in flight on each GPU, two or one. Each
    /// ring buffer has one of the step's streams to itself, and a batch goes
    /// round in four moves:
    ///
    /// 1. **Cells, on the host.** The batch's kept pairs crossed with every
    ///    aux shell of one momentum, written into the ring buffer's pinned
    ///    cells.
    /// 2. **Kernels, on the ring buffer's stream.** The cells' upload and the
    ///    three-centre kernels, one launch per aux momentum, into the buffer's
    ///    batch of `n_aux ×` its columns.
    /// 3. **The fit, on the GPU's stream.** `B ← L⁻¹ B` in place, a blocked
    ///    triangular solve, after the ring buffer's stream is joined into
    ///    the GPU's behind the kernels ([`ForkStream::join_into`]).
    /// 4. **The placing, on the GPU's stream behind the fit, and the
    ///    download, on the ring buffer's stream** forked from the GPU's
    ///    behind them ([`ForkStream::fork_from`]). The batch's rows that
    ///    are the GPU's resident ones are transposed into their columns of
    ///    its resident rows, the batch's own columns; the rest, before
    ///    them and after, are transposed into the ring buffer's staging,
    ///    row-major in B's order, and downloaded. The host waits on the download's `Pending`, joined
    ///    with the batch's cell uploads, which waits for that stream
    ///    alone, then copies each row's run of the batch's columns into
    ///    its place in B and writes the buffer's pinned bytes again. With
    ///    every row resident nothing is downloaded and the host waits on
    ///    the cells alone. With the fp32 copy, the staged rows are cast
    ///    behind their transpose, their download follows B's, and they
    ///    land in the copy's rows; the resident rows are cast once after
    ///    the last batch ("The fp32 copy", on [`EriManager`]).
    ///
    #[doc = include_str!("../figures/eri_build_ring.svg")]
    ///
    /// The metric's factorization goes on the GPU's stream before the loop and
    /// overlaps the first batch's kernels. Before the first batch each GPU
    /// also forms its shell table, aux records and each class's records on the
    /// first ring stream, in the step's scratch, each other ring stream
    /// forked from it, and after the last it writes
    /// the gather weights a J/K call reads and checks the factorization's flag
    /// on the host: a metric that is not positive definite is a numerical
    /// error naming the GPU and the leading minor. Beside the flag it reads
    /// the factor's diagonal, gpu0's kept as [`Self::metric_pivots`].
    ///
    /// **Largest kernel stack first.** A GPU launches its batches by their
    /// class's `(la + lb, la)`, descending, and each batch's aux momenta from
    /// the highest, so the first launch on each ring stream is the largest it
    /// makes and every later one fits the stack that launch took
    /// (`docs/memory.md`, "Caps and margins"). Each batch's columns are its
    /// own, so the order moves no element of B.
    ///
    /// It takes no lock: every GPU's guard and the manager's come in
    /// `held`, taken by the wrapper for the step that owns the manager;
    /// `streams` is that step's, a stream per ring buffer on every GPU, and
    /// `scratch` its lease, declared by [`Self::new`]. Whoever fans out,
    /// joins: every GPU's batches are in B before it returns. No pass has
    /// read the new B, so [`Self::passes`] is zero again; on several GPUs
    /// the next reader fills the other GPUs' columns of the resident rows
    /// from it ("The host copy", on [`EriManager`]). The first build takes each
    /// GPU's granted remainder ([`Claim::take`](fb_core_gpu::budget::Claim::take)) as its resident rows,
    /// when `[eri] mem_per_gpu` is unset. On several GPUs, where a fill
    /// released the resident rows' pages, they are taken again here as the
    /// other GPUs' columns are written ("The host copy", on
    /// [`EriManager`]).
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure; `Numerical` for a
    /// metric that is not positive definite, naming the GPU and the
    /// leading minor.
    ///
    /// # Panics
    /// If the host copy's resident ranges the budget decided are not the
    /// resident rows: the ledger and the manager disagree on what is
    /// resident, and a pass would read rows nothing holds, or the host
    /// would keep rows the table counts as given back.
    #[debug_requires(
        le!(1, streams.gpus().len()) && le!(streams.gpus().len(), metric.len()),
        "the build runs on a device, the metric on every GPU of it"
    )]
    pub fn build(
        &mut self,
        dims: &EriDims,
        bases: Bases<'_>,
        metric: &[DeviceBuf<f64>],
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let d = dims;
        let all = batches(d, self.width);
        let n_gpus = streams.gpus().len();
        // Each GPU's contiguous run of batches, and so of columns.
        let runs: Vec<Range<usize>> = (0..n_gpus).map(|g| share(all.len(), g, n_gpus)).collect();
        let col_of = |i: usize| all.get(i).map_or(d.n_col, |b| b.first_col);
        let (width, depth, threshold) = (self.width, self.depth, self.threshold);
        self.take_claims();
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let b = &mut self.b;
        // Each GPU's resident rows, the first of its share, and its
        // columns: it places its columns of its resident rows on the
        // device as it fits them, and that part of the slab is never
        // written, so the slab is all of B only when no row is resident.
        // On several GPUs the rest of each GPU's resident rows, the other
        // GPUs' columns, land on the host and the fill uploads them
        // (`Slab::fill`); pages it gave back are taken as they are
        // written. With the slab whole it places nothing: every row lands
        // on the host and the state is a load's, no GPU's columns on it
        // ("The whole slab", on [`EriManager`]).
        let whole = b.whole;
        let placed: Vec<Range<usize>> = (0..n_gpus)
            .map(|g| {
                let start = b.share(g, n_gpus).start;
                start..start + if whole { 0 } else { b.resident[g] }
            })
            .collect();
        b.written(
            n_gpus,
            runs.iter()
                .map(|r| col_of(r.start)..col_of(r.end))
                .collect(),
        );
        let filled = if n_gpus == 1 && !whole {
            b.resident[GPU0]
        } else {
            0
        };
        if filled > 0 {
            log::info!(
                "step 'eri': {filled} of {} rows of B are resident, placed on the device by the \
                 build; the host holds none of them",
                b.n_row
            );
        }
        // B's rows cut at the GPUs' column boundaries.
        let widths: Vec<usize> = runs
            .iter()
            .map(|r| col_of(r.end) - col_of(r.start))
            .collect();
        let (rows, rows32) = b.cut(&widths);
        let work: Vec<_> = held
            .all_gpus()
            .into_iter()
            .zip(streams.gpus())
            .zip(state.iter_mut())
            .zip(self.l.iter_mut())
            .zip(rows.into_iter().zip(rows32))
            .zip(runs.iter().zip(placed))
            .collect();
        // Whoever fans out, joins: every GPU's batches are in B, and its
        // streams joined, before this returns.
        let build = Build {
            d,
            basis: bases.basis,
            aux: bases.aux,
            threshold,
            width,
            depth,
            scratch,
        };
        let built = fan_out(
            work,
            |(((((gpu, streams), st), l), (rows, rows32)), (run, placed))| {
                let mine = &all[run.clone()];
                let first_col = col_of(run.start);
                let card = Card {
                    gpu,
                    streams,
                    st,
                    metric: &metric[streams.gpu()],
                    l,
                };
                let rows = Rows {
                    rows,
                    rows32,
                    first_col,
                    placed,
                };
                gpu_build(&build, card, mine, rows)
            },
        )?;
        // Every GPU screens every pair alike and factors one metric;
        // gpu0's count and pivots are the build's.
        (self.dropped, self.pivots) = built[GPU0];
        Ok(())
    }

    /// What a build or a load takes from the budget, as [`Self::build`]
    /// says ([`Slab::take_claims`]). No pass has read B since, so
    /// [`Self::passes`] is zero.
    fn take_claims(&mut self) {
        *self.passes.get_mut() = 0;
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        self.b.take_claims(state);
    }

    /// Load B: `read` fills its slab with all of B, `n_aux` rows of `n_col`
    /// pair-fastest, as [`Self::build`] leaves it (`b.npy`, read by the
    /// `eri` step); its fp32 copy, with `[eri] fp32_copy`, is cast from it
    /// on the host, element by element, as the build casts on the GPU.
    /// Then, on every GPU of `streams`, what the build does beside B: the
    /// metric's factor from `metric` and the gather weights from `basis`,
    /// the orbital basis
    /// ([`Self::build`] has both, and its lease). No GPU holds a resident
    /// row yet: the first reader fills each GPU's resident rows whole from
    /// the slab, on one GPU too ("The host copy", on [`EriManager`]). The
    /// slab stays whole: a manager made to load is made with it whole. The
    /// screen ran in the build that wrote the file, so
    /// [`Self::dropped_pairs`] is zero here.
    ///
    /// # Errors
    /// `read`'s; a copy's or the library's failure; `Numerical` for a
    /// metric that is not positive definite, as [`Self::build`]'s.
    ///
    /// # Panics
    /// As [`Self::build`]: the ledger and the manager disagree on what is
    /// resident.
    #[debug_requires(self.b.whole, "the manager was made with its slab whole")]
    #[debug_requires(
        le!(1, streams.gpus().len()) && le!(streams.gpus().len(), metric.len()),
        "the load runs on a device, the metric on every GPU of it"
    )]
    pub fn load(
        &mut self,
        dims: &EriDims,
        (basis, metric): (&BasisSet, &[DeviceBuf<f64>]),
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
        read: impl FnOnce(&mut [f64]) -> Status,
    ) -> Status {
        let (d, depth) = (dims, self.depth);
        let n_gpus = streams.gpus().len();
        self.take_claims();
        let b = self
            .b
            .host
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        read(&mut b[..])?;
        if let Some(b32) = self.b.host32.as_mut() {
            let b32 = b32.get_mut().unwrap_or_else(PoisonError::into_inner);
            for (x, y) in b.iter().zip(b32.iter_mut()) {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the fp32 copy: each element rounds to nearest"
                )]
                {
                    *y = *x as f32;
                }
            }
        }
        // No GPU's columns are on it: every reader's fill uploads each
        // GPU's resident rows whole.
        self.b.written(n_gpus, Vec::new());
        self.dropped = (0, 0.0);
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        let work: Vec<_> = held
            .all_gpus()
            .into_iter()
            .zip(streams.gpus())
            .zip(state.iter_mut())
            .zip(self.l.iter_mut())
            .collect();
        let pivots = fan_out(work, |(((gpu, streams), st), l)| {
            let card = Card {
                gpu,
                streams,
                st,
                metric: &metric[streams.gpu()],
                l,
            };
            gpu_load(d, basis, card, scratch, depth)
        })?;
        self.pivots = pivots[GPU0];
        Ok(())
    }
}
