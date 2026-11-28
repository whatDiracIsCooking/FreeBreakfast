//! The layouts: the ERI buffer and its staging during the build and
//! during a J/K pass, the build's scratch, the pair batches and each
//! GPU's share.

use std::ops::Range;

use contracts::debug_requires;
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::device::CHOLESKY_TILE;
use fb_integrals_sys::{RECORD_F64_FIELDS, RECORD_I32_FIELDS};

use super::{AUX_FIELDS, CELL_FIELDS, ClassDim, EriDims};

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
    /// One pinned region per aux momentum: that momentum's cells.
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
    (w / d.classes[c].sph()).clamp(1, d.classes[c].n_pair.max(1))
}

pub(crate) fn ring_layout(d: &EriDims, w: usize, depth: usize) -> RingLayout {
    let per = |c: usize| pairs_per_batch(d, c, w);
    let classes = 0..d.classes.len();
    let columns = classes.clone().map(|c| per(c) * d.classes[c].sph()).max();
    let cells_of = |n_shells: usize| classes.clone().map(|c| per(c) * n_shells).max();
    let all_cells = cells_of(d.n_aux_shell).unwrap_or(0);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let buffers = (0..depth)
        .map(|_| RingBuffer {
            cells: r.add::<i32>(CELL_FIELDS * all_cells),
            batch: r.add::<f64>(d.n_aux * columns.unwrap_or(0)),
            h_batch: p.add::<f64>(d.n_aux * columns.unwrap_or(0)),
            h_cells: d
                .aux_shells_of_l
                .iter()
                .map(|&n| p.add::<i32>(CELL_FIELDS * cells_of(n).unwrap_or(0)))
                .collect(),
        })
        .collect();
    RingLayout { r, p, buffers }
}

/// The ERI buffer and its staging during a J/K pass, at an aux batch width
/// of `w` rows and a ring of `depth`.
pub(crate) struct JkLayout {
    pub(crate) r: Regions,
    pub(crate) p: Regions,
    pub(crate) weights: usize,
    pub(crate) d: Vec<usize>,
    pub(crate) j: Vec<usize>,
    pub(crate) k: Vec<usize>,
    pub(crate) bd: usize,
    pub(crate) gamma: usize,
    pub(crate) tables: Vec<usize>,
    pub(crate) staging: Vec<usize>,
    pub(crate) squares: Vec<usize>,
    pub(crate) h_d: Vec<usize>,
    pub(crate) h_j: Vec<usize>,
    pub(crate) h_k: Vec<usize>,
    pub(crate) h_tables: Vec<usize>,
    pub(crate) h_packed: Vec<usize>,
}

/// The layout, its buffers sized for `densities` densities a pass.
pub(crate) fn jk_layout(d: &EriDims, densities: usize, w: usize, depth: usize) -> JkLayout {
    let (n2, n_col) = (d.n_ao * d.n_ao, d.n_col);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let each =
        |r: &mut Regions| -> Vec<usize> { (0..densities).map(|_| r.add::<f64>(n2)).collect() };
    let ring = |r: &mut Regions, len: usize, of_i32: bool| -> Vec<usize> {
        (0..depth)
            .map(|_| {
                if of_i32 {
                    r.add::<i32>(len)
                } else {
                    r.add::<f64>(len)
                }
            })
            .collect()
    };
    JkLayout {
        weights: r.add::<f64>(n_col),
        d: each(&mut r),
        j: each(&mut r),
        k: each(&mut r),
        bd: r.add::<f64>(w * n2),
        gamma: r.add::<f64>(w),
        tables: ring(&mut r, 2 * n_col, true),
        staging: ring(&mut r, w * n_col, false),
        squares: ring(&mut r, w * n2, false),
        h_d: each(&mut p),
        h_j: each(&mut p),
        h_k: each(&mut p),
        h_tables: ring(&mut p, 2 * n_col, true),
        h_packed: ring(&mut p, w * n_col, false),
        r,
        p,
    }
}

/// The step's scratch on one GPU, laid out: the records' and the screen's
/// (`RecordsLayout`), the Cholesky tile and flag, and the gather weights.
/// The bounds are laid out at every threshold, so the budget does not
/// depend on it.
pub(crate) struct ScratchLayout {
    pub(crate) device: Layout,
    pub(crate) pinned: Layout,
    pub(crate) records: RecordsLayout,
    pub(crate) tile: Span<f64>,
    pub(crate) flag: Span<i32>,
    pub(crate) h_flag: Span<i32>,
    pub(crate) h_weights: Span<f64>,
}

/// The records' part of the scratch: the shell table, the aux records,
/// each class's records tables, records and record bounds, and the pair
/// prefixes the cells read.
pub(crate) struct RecordsLayout {
    pub(crate) shells: Span<f64>,
    pub(crate) h_shells: Span<f64>,
    pub(crate) aux: Span<f64>,
    pub(crate) h_aux: Span<f64>,
    pub(crate) tables: Vec<Span<i32>>,
    pub(crate) h_tables: Vec<Span<i32>>,
    pub(crate) rec_f: Vec<Span<f64>>,
    pub(crate) rec_i: Vec<Span<i32>>,
    pub(crate) bounds: Vec<Span<f64>>,
    pub(crate) h_bounds: Vec<Span<f64>>,
    pub(crate) h_prefix: Span<i32>,
    pub(crate) h_diagonal: Span<i32>,
}

pub(crate) fn scratch_layout(d: &EriDims) -> ScratchLayout {
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    let n_shells = 2 * d.n_prim + 3 * d.n_shell;
    let table = |n_pair: usize| 3 * d.n_shell + 3 * n_pair + 2;
    let records = RecordsLayout {
        shells: dev.span(n_shells),
        h_shells: pin.span(n_shells),
        aux: dev.span(AUX_FIELDS * d.n_aux_prim),
        h_aux: pin.span(AUX_FIELDS * d.n_aux_prim),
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
        tile: dev.span(CHOLESKY_TILE * CHOLESKY_TILE),
        flag: dev.span(1),
        h_flag: pin.span(1),
        h_weights: pin.span(d.n_col),
        device: dev,
        pinned: pin,
    }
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
        for first_pair in (0..class.n_pair).step_by(per) {
            out.push(Batch {
                class: c,
                first_pair,
                n_pair: per.min(class.n_pair - first_pair),
                first_col: col + first_pair * class.sph(),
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
/// does (`tests::the_stack_rank_orders_ssperis_stack`).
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
    d.classes
        .iter()
        .position(|c| (c.la, c.lb) == (la, lb))
        .expect("every pair's class was counted")
}

/// The widest of `lo..=hi` that `fits`, `lo` when none past it does.
pub(crate) fn widest(lo: usize, hi: usize, fits: &dyn Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (lo, hi.max(lo));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[cfg(test)]
mod tests {
    //! The pair batches' partition and the build's launch order (host
    //! arithmetic, no device).

    use super::*;

    /// Water's dimensions in cc-pVDZ with cc-pVDZ-JKFIT.
    fn water() -> EriDims {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io_xyz::read_xyz(&xyz, 0, 1).unwrap();
        let basis = fb_io_basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let aux = fb_io_basis::resolve_aux_basis("cc-pvdz-jkfit")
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

    /// `ssperi3<la, lb, lp>`'s kernel stack per lane, bytes: each class's
    /// `.private_segment_fixed_size` in the gfx1200 code objects
    /// (`llvm-readelf --notes`), row `(la, lb)` in the launcher's order
    /// (`la <= lb`), column `lp`.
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
