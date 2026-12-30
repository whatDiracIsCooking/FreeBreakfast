//! The layouts: the ERI buffer and its staging during the build and
//! during a J/K call, the build's scratch, the pair batches and each
//! GPU's share.

use std::ops::Range;

use contracts::debug_requires;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{Layout, Span, rows_under, widest_in};
use fb_core_gpu::device::DeviceSlice;
use fb_integrals_sys::{RECORD_F64_FIELDS, RECORD_I32_FIELDS, shells_len, tables_len};
use fb_recipes::CHOLESKY_TILE;

use super::{AUX_FIELDS, CELL_FIELDS, ClassDim, Density, EriDims};
use crate::records::{self, RecordsLayout};

/// One buffer's regions in order: a manager buffer's layout, whose tenants
/// are carved at a region's start with an exact length.
#[derive(Default)]
pub(crate) struct Regions(pub(crate) Vec<usize>);

impl Regions {
    /// A region of `len` elements of `U`; its index.
    pub(crate) fn add<U>(&mut self, len: usize) -> usize {
        self.0.push(len * size_of::<U>());
        self.0.len() - 1
    }

    /// The buffer's bytes.
    pub(crate) fn bytes(&self) -> usize {
        let mut l = Layout::new();
        for &b in &self.0 {
            let _ = l.span::<u8>(b);
        }
        l.bytes()
    }

    /// The first `len` elements of region `at`, as a span to carve.
    #[debug_requires(len * size_of::<U>() <= self.0[at], "the tenant fits its region")]
    pub(crate) fn span<U>(&self, at: usize, len: usize) -> Span<U> {
        let mut l = Layout::new();
        for &b in &self.0[..at] {
            let _ = l.span::<u8>(b);
        }
        l.span(len)
    }
}

/// A ring buffer of the build: its regions.
pub(crate) struct RingBuffer {
    pub(crate) cells: usize,
    pub(crate) batch: usize,
    pub(crate) h_batch: usize,
    /// One pinned region per aux momentum: that momentum's cells, or a run
    /// of its launch's sub-cells.
    pub(crate) h_cells: Vec<usize>,
}

/// The ERI buffer and its staging during the build, at a pair batch width
/// of `w` columns and a ring of `depth`.
pub(crate) struct RingLayout {
    pub(crate) r: Regions,
    pub(crate) p: Regions,
    pub(crate) buffers: Vec<RingBuffer>,
}

/// The pairs of class `c` in one batch of `w` pair columns.
pub(crate) fn pairs_per_batch(d: &EriDims, c: usize, w: usize) -> usize {
    rows_under(w, d.classes[c].sph(), d.classes[c].n_pair)
}

/// The most pair columns a batch of width `w` has.
fn batch_columns(d: &EriDims, w: usize) -> usize {
    (0..d.classes.len())
        .map(|c| pairs_per_batch(d, c, w) * d.classes[c].sph())
        .max()
        .unwrap_or(0)
}

/// The build's ring at a pair batch width of `w`, a ring of `depth`, each
/// launch's cells held in runs of at least `slot` (`docs/gpu_layer.md`,
/// "Deep contractions"): every momentum's pinned region, and the device
/// region every launch's run goes up into, hold the larger of a launch's
/// whole cells and `slot`. The width is chosen at a `slot` of 0, the whole
/// cells alone, so the sub-cells never size the batch; the build then
/// takes as large a `slot` as the buffers it was given hold
/// ([`build_slot`]).
pub(crate) fn ring_layout(d: &EriDims, w: usize, depth: usize, slot: usize) -> RingLayout {
    let per = |c: usize| pairs_per_batch(d, c, w);
    let classes = 0..d.classes.len();
    let columns = batch_columns(d, w);
    let cells_of = |n_shells: usize| {
        let whole = classes
            .clone()
            .map(|c| per(c) * n_shells)
            .max()
            .unwrap_or(0);
        if whole == 0 { 0 } else { whole.max(slot) }
    };
    let all_cells = cells_of(d.n_aux_shell);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let buffers = (0..depth)
        .map(|_| RingBuffer {
            cells: r.add::<i32>(CELL_FIELDS * all_cells),
            batch: r.add::<f64>(d.n_aux * columns),
            h_batch: p.add::<f64>(d.n_aux * columns),
            h_cells: d
                .aux_shells_of_l
                .iter()
                .map(|&n| p.add::<i32>(CELL_FIELDS * cells_of(n)))
                .collect(),
        })
        .collect();
    RingLayout { r, p, buffers }
}

/// The largest run of sub-cells the build's ring holds in `buffer`, the
/// ERI buffer's and its pinned staging's bytes, at a pair batch width of
/// `w` and a ring of `depth`: at most a launch's whole cells and `4 T`
/// more, the most sub-cells a launch is cut into (`split.rs`), and never
/// below its whole cells, which the width was cut to hold.
pub(crate) fn build_slot(
    d: &EriDims,
    (w, depth): (usize, usize),
    target: usize,
    buffer: (usize, usize),
) -> usize {
    let whole = (0..d.classes.len())
        .map(|c| pairs_per_batch(d, c, w) * d.n_aux_shell)
        .max()
        .unwrap_or(0);
    widest_in(0, whole + 4 * target, |slot| {
        let l = ring_layout(d, w, depth, slot);
        l.r.bytes() <= buffer.0 && l.p.bytes() <= buffer.1
    })
    .unwrap_or(0)
}

/// What a pass is sized at: its densities and the depth of its ring.
#[derive(Clone, Copy)]
pub struct PassSize {
    /// The densities of the pass, each D with its J and K apart.
    pub densities: usize,
    /// The depth of the pass's ring, one or two.
    pub ring: usize,
}

impl PassSize {
    /// A pass of `densities` densities at a ring of `ring`.
    #[must_use]
    pub const fn new(densities: usize, ring: usize) -> Self {
        Self { densities, ring }
    }
}

/// What a J/K call's layout is sized by: each density's matrix, in
/// doubles, copied to a GPU past gpu0; the most columns a density's
/// half-transform of an aux row has, `n_ao` from D; the shared right
/// factor's columns, 0 with none; and the sums.
pub(crate) struct PassShape {
    pub(crate) copies: Vec<usize>,
    pub(crate) cols: usize,
    pub(crate) shared: usize,
    pub(crate) sums: usize,
}

impl PassShape {
    /// The shape a pass over `densities` into `weights`' sums runs at on
    /// `n_gpus` GPUs: [`PassShape::of`]'s, its half-transform's
    /// columns the J's alone where no sum weighs a K ([`bd_cols`]), and
    /// [`PassShape::uncopied`].
    pub(crate) fn of_run(
        n_ao: usize,
        densities: &[Density<'_>],
        weights: &[(&[f64], &[f64])],
        (n_gpus, fp32): (usize, bool),
    ) -> Self {
        let mut shape = Self::of(n_ao, densities, weights.len());
        shape.cols = bd_cols(n_ao, densities, weights);
        shape.uncopied(n_gpus, fp32)
    }

    /// This shape with no copy of a density on one GPU, where gpu0 reads
    /// the caller's; an fp32 pass keeps them, its casts' sizes.
    pub(crate) fn uncopied(mut self, n_gpus: usize, fp32: bool) -> Self {
        if n_gpus <= 1 && !fp32 {
            self.copies.iter_mut().for_each(|c| *c = 0);
        }
        self
    }

    /// The shape of a pass over `densities` into `sums` sums.
    pub(crate) fn of(n_ao: usize, densities: &[Density<'_>], sums: usize) -> Self {
        Self {
            copies: densities
                .iter()
                .map(|m| DeviceSlice::len(&m.matrix()))
                .collect(),
            cols: (densities.iter())
                .map(|m| m.cols().unwrap_or(n_ao))
                .max()
                .unwrap_or(0),
            shared: (densities.iter())
                .find_map(|m| m.right().and(m.cols()))
                .unwrap_or(0),
            sums,
        }
    }

    /// The shape of a pass over `densities` densities, each with `each`
    /// sums of its own: D with `factor` `None`, else left factors of that
    /// many columns against a shared right factor.
    pub(crate) fn uniform(
        n_ao: usize,
        factor: Option<usize>,
        densities: usize,
        each: usize,
    ) -> Self {
        let cols = factor.unwrap_or(n_ao);
        Self {
            copies: std::iter::repeat_n(n_ao * cols, densities).collect(),
            cols,
            shared: factor.unwrap_or(0),
            sums: densities * each,
        }
    }
}

/// The most columns an aux row's half-transform `B_Q X` takes in a pass
/// over `densities` into `weights`' sums: a factor's columns for J from
/// [`Density::Occupied`] (`M_Q = B_Q C`), and for K from any density (`n_ao`
/// from D); none from D or a shared factor's left one in a pass with no K,
/// whose J reads `B_Q` or the shared half-transform alone.
pub(crate) fn bd_cols(
    n_ao: usize,
    densities: &[Density<'_>],
    weights: &[(&[f64], &[f64])],
) -> usize {
    let wants_k = weights.iter().any(|(_, k)| k.iter().any(|&w| w != 0.0));
    (densities.iter())
        .map(|m| match m {
            Density::Occupied(_, k) => *k,
            _ if wants_k => m.cols().unwrap_or(n_ao),
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

/// The ERI buffer and its staging during a J/K call, at an aux batch width
/// of `w` rows and a ring of `depth`.
pub(crate) struct JkLayout {
    pub(crate) r: Regions,
    pub(crate) p: Regions,
    pub(crate) weights: usize,
    pub(crate) d: Vec<usize>,
    pub(crate) right: usize,
    pub(crate) sums: Vec<usize>,
    pub(crate) bd: usize,
    pub(crate) x: usize,
    pub(crate) gamma: usize,
    pub(crate) tables: Vec<usize>,
    pub(crate) staging: Vec<usize>,
    pub(crate) squares: Vec<usize>,
    pub(crate) h_d: Vec<usize>,
    pub(crate) h_right: usize,
    pub(crate) h_sums: Vec<usize>,
    pub(crate) h_tables: Vec<usize>,
    pub(crate) h_packed: Vec<usize>,
    /// An fp32 pass's own regions, `None` in an fp64 pass's layout: each
    /// density cast to `f32`, the shared right factor cast, and one aux
    /// batch's J or K in `f32`, folded from there into the sums.
    pub(crate) cast: Option<(Vec<usize>, usize, usize)>,
}

/// The layout of a pass of `shape`: a copy of each density and of the
/// shared right factor, one matrix a sum, an aux batch's half-transforms
/// (a density's, and the right factor's), its γ, and the ring. An fp32
/// pass (`fp32`) holds the batch's tenants, its half-transforms, γ,
/// packed rows and squares, in `f32`, so its batches of `2w` rows take the
/// bytes an fp64 pass's of `w` do, and adds its [`JkLayout::cast`]
/// regions; the copies, the sums, the gather weights and tables stay as
/// they are.
pub(crate) fn jk_layout(
    d: &EriDims,
    shape: &PassShape,
    w: usize,
    depth: usize,
    fp32: bool,
) -> JkLayout {
    let (n, n_col) = (d.n_ao, d.n_col);
    let n2 = n * n;
    let (mut r, mut p) = (Regions::default(), Regions::default());
    // A batch tenant's region of `len` elements of the pass's precision.
    let batch = |r: &mut Regions, len: usize| -> usize {
        if fp32 {
            r.add::<f32>(len)
        } else {
            r.add::<f64>(len)
        }
    };
    let copies = |r: &mut Regions| -> Vec<usize> {
        shape.copies.iter().map(|&len| r.add::<f64>(len)).collect()
    };
    let sums =
        |r: &mut Regions| -> Vec<usize> { (0..shape.sums).map(|_| r.add::<f64>(n2)).collect() };
    let ring = |r: &mut Regions, len: usize, of_i32: bool| -> Vec<usize> {
        (0..depth)
            .map(|_| {
                if of_i32 {
                    r.add::<i32>(len)
                } else {
                    batch(r, len)
                }
            })
            .collect()
    };
    let mut l = JkLayout {
        weights: r.add::<f64>(n_col),
        d: copies(&mut r),
        right: r.add::<f64>(n * shape.shared),
        sums: sums(&mut r),
        bd: batch(&mut r, w * n * shape.cols),
        x: batch(&mut r, w * n * shape.shared),
        gamma: batch(&mut r, w),
        tables: ring(&mut r, 2 * n_col, true),
        staging: ring(&mut r, w * n_col, false),
        squares: ring(&mut r, w * n2, false),
        h_d: copies(&mut p),
        h_right: p.add::<f64>(n * shape.shared),
        h_sums: sums(&mut p),
        h_tables: ring(&mut p, 2 * n_col, true),
        h_packed: ring(&mut p, w * n_col, false),
        cast: None,
        r,
        p,
    };
    if fp32 {
        let d32 = shape
            .copies
            .iter()
            .map(|&len| l.r.add::<f32>(len))
            .collect();
        let right32 = l.r.add::<f32>(n * shape.shared);
        l.cast = Some((d32, right32, l.r.add::<f32>(n2)));
    }
    l
}

/// The step's scratch on one GPU, laid out: the bra records' and the
/// screen's (`RecordsLayout`), the aux records, the Cholesky tile and
/// flag, the gather weights, and the factor's diagonal on the device and
/// its host end.
/// The bounds are laid out at every threshold, so the budget does not
/// depend on it.
pub(crate) struct ScratchLayout {
    pub(crate) device: Layout,
    pub(crate) pinned: Layout,
    pub(crate) records: RecordsLayout,
    pub(crate) aux: Span<f64>,
    pub(crate) h_aux: Span<f64>,
    pub(crate) tile: Span<f64>,
    pub(crate) flag: Span<i32>,
    pub(crate) h_flag: Span<i32>,
    pub(crate) h_weights: Span<f64>,
    pub(crate) pivots: Span<f64>,
    pub(crate) h_pivots: Span<f64>,
}

/// The bytes at the start of a scratch's regions that are another
/// tenant's.
///
/// A `*_scratch` function returns a region's whole length, so its result
/// is the `Past` of the tenant laid out after it; a layout's own
/// `(device, pinned)` bytes convert:
///
/// ```
/// use fb_integrals::df_eri::Past;
///
/// let after: Past = (1024, 128).into();
/// assert_eq!((after.device, after.pinned), (1024, 128));
/// assert_eq!((Past::NONE.device, Past::NONE.pinned), (0, 0));
/// ```
#[derive(Clone, Copy)]
pub struct Past {
    /// Of the device region.
    pub device: usize,
    /// Of the pinned host region.
    pub pinned: usize,
}

impl Past {
    /// Nothing: the tenant opens its regions.
    pub const NONE: Self = Self {
        device: 0,
        pinned: 0,
    };
}

impl From<(usize, usize)> for Past {
    fn from((device, pinned): (usize, usize)) -> Self {
        Self { device, pinned }
    }
}

pub(crate) fn scratch_layout(d: &EriDims) -> ScratchLayout {
    scratch_layout_past(d, Past::NONE)
}

/// [`scratch_layout`] in a region whose first `past` bytes are another
/// tenant's: every span starts past them, at the next 64-byte boundary,
/// and the layout's bytes are the region's whole length, `past` included.
/// At [`Past::NONE`] it is [`scratch_layout`], span for span.
pub(crate) fn scratch_layout_past(d: &EriDims, past: Past) -> ScratchLayout {
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    // The caller's bytes, a tenant of no one here: the next span opens at
    // the boundary past them, and none at all moves nothing.
    let _ = (dev.span::<u8>(past.device), pin.span::<u8>(past.pinned));
    let n_shells = shells_len(d.n_shell, d.n_prim);
    let table = |n_pair: usize| tables_len(d.n_shell, n_pair);
    // In the order the spans were always carved: the aux records after
    // the shell table.
    let (shells, h_shells) = (dev.span(n_shells), pin.span(n_shells));
    let aux = dev.span(AUX_FIELDS * d.n_aux_prim);
    let h_aux = pin.span(AUX_FIELDS * d.n_aux_prim);
    let records = RecordsLayout {
        shells,
        h_shells,
        tables: d
            .classes
            .iter()
            .map(|c| dev.span(table(c.n_pair)))
            .collect(),
        h_tables: d
            .classes
            .iter()
            .map(|c| pin.span(table(c.n_pair)))
            .collect(),
        rec_f: d
            .classes
            .iter()
            .map(|c| dev.span(RECORD_F64_FIELDS * c.n_rec))
            .collect(),
        rec_i: d
            .classes
            .iter()
            .map(|c| dev.span(RECORD_I32_FIELDS * c.n_rec))
            .collect(),
        bounds: d.classes.iter().map(|c| dev.span(c.n_rec)).collect(),
        h_bounds: d.classes.iter().map(|c| pin.span(c.n_rec)).collect(),
        h_prefix: pin.span(d.n_shell_pair + d.classes.len()),
        h_diagonal: pin.span(d.n_shell_pair),
    };
    ScratchLayout {
        records,
        aux,
        h_aux,
        tile: dev.span(CHOLESKY_TILE * CHOLESKY_TILE),
        flag: dev.span(1),
        h_flag: pin.span(1),
        h_weights: pin.span(d.n_col),
        pivots: dev.span(d.n_aux),
        h_pivots: pin.span(d.n_aux),
        device: dev,
        pinned: pin,
    }
}

/// The build's staging in its scratch, after `sl`'s, at a pair batch
/// width of `w` columns and a ring of `depth`: per ring buffer, a fitted
/// batch's streamed rows, at most every row,
/// transposed on the device, row-major, and with `fp32` (`[eri]
/// fp32_copy`) their cast to `f32` on the device and its host end on the
/// way down, `(device, Some((device, pinned)))`. Declared by
/// `EriManager::new` and carved by the build, so the ERI buffer and the
/// batch widths are those without it, and it is the same whichever rows
/// are resident.
#[expect(
    clippy::type_complexity,
    reason = "a ring buffer's three spans, spelled out"
)]
pub(crate) fn staging_layout(
    sl: &mut ScratchLayout,
    d: &EriDims,
    (w, depth): (usize, usize),
    fp32: bool,
) -> Vec<(Span<f64>, Option<(Span<f32>, Span<f32>)>)> {
    let len = d.n_aux * batch_columns(d, w);
    (0..depth)
        .map(|_| {
            let wide = sl.device.span(len);
            (
                wide,
                fp32.then(|| (sl.device.span(len), sl.pinned.span(len))),
            )
        })
        .collect()
}

/// A pair batch: a run of one class's pairs, and where its columns lie in
/// B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Batch {
    pub(crate) class: usize,
    pub(crate) first_pair: usize,
    pub(crate) n_pair: usize,
    pub(crate) first_col: usize,
}

impl Batch {
    /// Its columns.
    pub(crate) fn cols(&self, d: &EriDims) -> usize {
        self.n_pair * d.classes[self.class].sph()
    }
}

/// The pair batches at width `w`, class by class: a batch never spans two
/// classes. Checked to partition the pair columns as it is made.
pub(crate) fn batches(d: &EriDims, w: usize) -> Vec<Batch> {
    let mut out = Vec::new();
    let mut col = 0;
    for (c, class) in d.classes.iter().enumerate() {
        let per = pairs_per_batch(d, c, w);
        for pairs in chunk_ranges(0..class.n_pair, per) {
            out.push(Batch {
                class: c,
                first_pair: pairs.start,
                n_pair: pairs.len(),
                first_col: col + pairs.start * class.sph(),
            });
        }
        col += class.n_pair * class.sph();
    }
    check_partition(d, &out);
    out
}

/// A class's place in the build's launch order, largest kernel stack
/// first: `(la + lb, la)`. At every aux momentum, `ssperi3`'s stack per lane
/// does not fall as the rank rises, nor, within a class, as the momentum
/// does (`tests::the_stack_rank_orders_ssperis_stack`, on gfx1200 through
/// f and i). With g in play, `(gg|P)` ranks first and has the largest
/// frame at every `lP` under nvcc for sm_90 (9,352 B at `lP = 0` to
/// 18,872 B at 8); the g rows on gfx1200 are not measured.
pub(crate) fn stack_rank(class: &ClassDim) -> (i32, i32) {
    (class.la + class.lb, class.la)
}

/// That `batches` partition the pair columns: each opens where the one
/// before it ends, and the last ends at `n_col`. What lets the GPUs write
/// B at once, each its own columns.
///
/// # Panics
/// At the first batch that does not, naming it.
fn check_partition(d: &EriDims, batches: &[Batch]) {
    let mut end = 0;
    for (i, b) in batches.iter().enumerate() {
        assert!(
            b.first_col == end,
            "eri: pair batch {i} opens at column {}, not {end}: the batches do not partition B's columns",
            b.first_col
        );
        end += b.cols(d);
    }
    assert!(
        end == d.n_col,
        "eri: the pair batches end at column {end}, not {}",
        d.n_col
    );
}

/// GPU `g` of `n`'s share of `q` items: the `g`-th of `n` contiguous
/// ranges, the first `q % n` one longer.
pub(crate) fn share(q: usize, g: usize, n: usize) -> Range<usize> {
    let at = |k: usize| k * (q / n) + k.min(q % n);
    at(g)..at(g + 1)
}

/// The class index of `(la, lb)` in the dimensions' ascending list.
pub(crate) fn class_of(d: &EriDims, la: i32, lb: i32) -> usize {
    records::class_of(&d.classes, la, lb)
}

#[cfg(test)]
mod tests {
    //! The pair batches' partition and the build's launch order (host
    //! arithmetic, no device).

    use super::*;

    /// Water's dimensions in cc-pVDZ with cc-pVDZ-JKFIT.
    fn water() -> EriDims {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        EriDims::count(&basis, Some(&aux))
    }

    /// The batches partition the columns at every width from one pair up
    /// past the widest class, and a list with a gap is refused, naming the
    /// batch.
    #[test]
    fn the_pair_batches_partition_the_columns() {
        let d = &water();
        let widest = d.classes.iter().map(|c| c.n_pair * c.sph()).max().unwrap();
        for w in [1, 9, 25, 100, widest, widest + 1] {
            let list = batches(d, w);
            assert_eq!(
                list.iter().map(|b| b.cols(d)).sum::<usize>(),
                d.n_col,
                "w {w}"
            );
        }
        let mut gap = batches(d, 25);
        gap[1].first_col += 1;
        let message = panic_message(|| check_partition(d, &gap));
        assert!(
            message.contains("eri: pair batch 1 opens at column"),
            "{message}"
        );
    }

    /// The scratch past a caller's bytes (`scratch_layout_past`): with
    /// none its bytes are `scratch_layout`'s, the same spans in the same
    /// order from the same start, so the build's, the gradient's and the
    /// Hessian's layouts do not move; past `(device, pinned)` bytes the
    /// first span opens at the 64-byte boundary at or past them, and the
    /// layout, every later span with it, grows by exactly that.
    #[test]
    fn the_scratch_past_a_callers_bytes_grows_by_them_and_none_moves_nothing() {
        let d = &water();
        let bytes = |(device, pinned): (usize, usize)| {
            let sl = scratch_layout_past(d, Past { device, pinned });
            (sl.device.bytes(), sl.pinned.bytes())
        };
        let plain = scratch_layout(d);
        let plain = (plain.device.bytes(), plain.pinned.bytes());
        assert_eq!(bytes((0, 0)), plain);
        assert_eq!(bytes((1000, 70)), (plain.0 + 1024, plain.1 + 128));
        assert_eq!(bytes((1024, 128)), (plain.0 + 1024, plain.1 + 128));
    }

    /// The build's run of sub-cells (`build_slot`): a slot of 0 is the
    /// whole cells' ring, the run never below a launch's whole cells nor
    /// past them and `4 T`, and its ring fits the buffer it was taken
    /// from; a buffer with no room past the whole cells' ring gives the
    /// whole cells, and every momentum region holds the run.
    #[test]
    fn the_build_slot_fills_the_room_and_never_shrinks_the_cells() {
        let d = &water();
        let (w, depth, target) = (25, 2, 1_000);
        let whole_ring = ring_layout(d, w, depth, 0);
        let whole = (0..d.classes.len())
            .map(|c| pairs_per_batch(d, c, w) * d.n_aux_shell)
            .max()
            .unwrap();
        let tight = (whole_ring.r.bytes(), whole_ring.p.bytes());
        assert!(build_slot(d, (w, depth), target, tight) <= whole);
        for extra in [1usize << 10, 1 << 16, 1 << 30] {
            let room = (tight.0 + extra, tight.1 + extra);
            let slot = build_slot(d, (w, depth), target, room);
            assert!(slot <= whole + 4 * target, "extra {extra}");
            let ring = ring_layout(d, w, depth, slot);
            assert!(ring.r.bytes() <= room.0 && ring.p.bytes() <= room.1);
            for (&n, &at) in d.aux_shells_of_l.iter().zip(&ring.buffers[0].h_cells) {
                if n > 0 {
                    assert!(ring.p.0[at] >= CELL_FIELDS * size_of::<i32>() * slot.max(1));
                }
            }
        }
        let wide = (usize::MAX / 2, usize::MAX / 2);
        assert_eq!(build_slot(d, (w, depth), target, wide), whole + 4 * target);
    }

    /// `ssperi3<la, lb, lp>`'s kernel stack per lane, bytes: each class's
    /// `.private_segment_fixed_size` in the gfx1200 code objects
    /// (`llvm-readelf --notes`), row `(la, lb)` in the launcher's order
    /// (`la <= lb`), column `lp`. The f and i classes only: the table
    /// reaches g orbitals and l = 8 aux now, and the rows and columns past
    /// f and i wait for a gfx1200 card to read them from.
    const STACK: [((i32, i32), [u32; 7]); 10] = [
        ((0, 0), [0, 0, 0, 0, 0, 0, 0]),
        ((0, 1), [0, 0, 0, 0, 24, 188, 1232]),
        ((0, 2), [0, 0, 56, 244, 1040, 1840, 2432]),
        ((0, 3), [0, 164, 836, 1260, 2464, 3040, 3376]),
        ((1, 1), [0, 0, 288, 552, 1440, 2160, 2800]),
        ((1, 2), [304, 816, 1632, 2192, 3360, 4032, 4304]),
        ((1, 3), [1296, 2048, 3504, 3744, 4000, 4880, 5792]),
        ((2, 2), [1680, 2128, 3536, 4000, 4528, 5392, 6416]),
        ((2, 3), [2672, 3616, 5440, 5920, 6720, 8048, 9232]),
        ((3, 3), [4176, 5952, 7232, 8704, 10032, 11504, 13072]),
    ];

    /// The build's launch order is largest kernel stack first: within a
    /// class the stack rises with the aux momentum, and at every momentum
    /// a class of higher [`stack_rank`] has at least the stack of one
    /// below it, so each ring stream's first launch is its largest.
    #[test]
    fn the_stack_rank_orders_ssperis_stack() {
        let rank = |(la, lb): (i32, i32)| {
            stack_rank(&ClassDim {
                la,
                lb,
                n_pair: 1,
                n_rec: 1,
            })
        };
        for (class, row) in STACK {
            assert!(row.is_sorted(), "{class:?}: {row:?}");
        }
        for (a, row_a) in STACK {
            for (b, row_b) in STACK {
                if rank(a) < rank(b) {
                    for lp in 0..7 {
                        assert!(
                            row_a[lp] <= row_b[lp],
                            "{a:?} ranks below {b:?} with more stack at lp {lp}"
                        );
                    }
                }
            }
        }
    }

    /// The panic message of `f`.
    fn panic_message(f: impl FnOnce()) -> String {
        let payload =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("the call panics");
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
            .unwrap_or_default()
    }
}
