//! Sizes a derivative J/K: its layout of the ERI buffer and its staging, and
//! the plan's questions, [`EriManager::jk_derivative_least`] and
//! [`EriManager::jk_derivative_fits`].

use fb_basis::BasisSet;

use super::blocks::{BlockSizes, CELL_FIELDS, Sizing, block_sizes};
use crate::df_eri::layout::Regions;
use crate::df_eri::{DEFAULT_MEM_PER_GPU, EriDims, EriManager};

/// The ERI buffer and its staging during a derivative J/K, at aux batches
/// of `rows` rows of B and runs of `atoms` atoms: the gather weights (the
/// J/K call's first region, written by the build), the gather tables, a
/// batch's packed rows and squares, its half-transformed rows `Rᵀ B_Q`
/// (then `Lᵀ B_Q`); D, d, the fitted half-transformed pairs, `c` over R
/// then, with two factors, over L (`n_aux × n_ao cols` in all), the
/// run's `u^x − M^x d` (`n_aux × 3 s`); the run's four AO stacks (J's and
/// K's halves, K, and `Σ_Q B_Q (L⁻¹ g)_Q`); one aux atom's X and its
/// per-function transpose (then a run atom's rows of it), its rows of Z in
/// two orders and the one over a run atom's rows of L, its packed rows of c
/// and of `M¹ c` (then of a run atom's rows of X times L); and
/// the cells of the largest launch; and on a GPU past gpu0 its copy of the
/// factors. Pinned: the tables, the packed rows, a block's cells, and the
/// host end of what crosses between the GPUs (`max(n_ao², n_ao cols,
/// n_aux, 3 s n_aux)`: D, a factor, G, and a GPU's partial sums a piece at
/// a time). `cols` is a block's columns of the factors in all, `b` or
/// `2 b`, which sizes every region a factor's columns do. With `lefts`
/// left factors a block ([`EriManager::jk_derivative_first_order`]), R
/// folded into K's right side, `cols` is R's `k`: Z's three regions are
/// `n_ao × k` a function where the derivative J/K's are `n_ao²`, K's half
/// is empty, and the output region (K's) holds `K R`, then V, one
/// `n_ao × k` matrix a coordinate and left factor.
pub(super) struct DerivativeLayout {
    pub(super) r: Regions,
    pub(super) p: Regions,
    pub(super) weights: usize,
    pub(super) tables: usize,
    pub(super) staging: usize,
    pub(super) squares: usize,
    pub(super) half: usize,
    pub(super) dm: Vec<usize>,
    pub(super) dv: Vec<usize>,
    pub(super) cf: Vec<usize>,
    pub(super) g: usize,
    pub(super) jh: usize,
    pub(super) kh: usize,
    pub(super) ko: usize,
    pub(super) jp: usize,
    pub(super) x: usize,
    pub(super) e: usize,
    pub(super) zb: usize,
    pub(super) zv: usize,
    pub(super) za: usize,
    pub(super) cfb: usize,
    pub(super) fm: usize,
    pub(super) cells: usize,
    pub(super) cc: usize,
    pub(super) h_tables: usize,
    pub(super) h_packed: usize,
    pub(super) h_cells: usize,
    pub(super) h_x: usize,
}

/// The widths a derivative J/K is laid out at.
#[derive(Clone, Copy)]
pub(super) struct Widths {
    /// The rows of B a batch.
    pub(super) rows: usize,
    /// The atoms a run.
    pub(super) atoms: usize,
    /// A block's columns of the factors in all.
    pub(super) cols: usize,
    /// The densities a group ([`EriManager::jk_derivative_densities`]), 1
    /// for every other call.
    pub(super) dens: usize,
    /// The left factors a block of the first-order call, `None` for the
    /// derivative J/K.
    pub(super) lefts: Option<usize>,
}

/// The layout at the widths `w`, the largest aux atom `sizes.nb`
/// functions, the largest launch `sizes.cells` cells and a block's cells
/// `sizes.h_cells` bytes.
///
/// Each density of a group has its own D, d and c, a region each, in
/// turn; G and the four AO stacks hold the group's side by side, a
/// density's `3 s` columns or slabs after the last's.
pub(super) fn derivative_layout(d: &EriDims, w: Widths, sizes: BlockSizes) -> DerivativeLayout {
    let Widths {
        rows,
        atoms,
        cols,
        dens,
        lefts,
    } = w;
    let BlockSizes { nb, cells, h_cells } = sizes;
    let (n, n2, n_col, q) = (d.n_ao, d.n_ao * d.n_ao, d.n_col, d.n_aux);
    let (no, stack) = (n * cols, 3 * atoms * n2 * dens);
    // K's right side's width, K's half and its output: n_ao and a stack
    // each, or R's k folded in, no half and a run's K R a left factor.
    let (nr, kh, ko) = lefts.map_or((n, stack, stack), |m| (cols, 0, m * 3 * atoms * no));
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let weights = r.add::<f64>(n_col);
    let tables = r.add::<i32>(2 * n_col);
    let staging = r.add::<f64>(rows * n_col);
    let squares = r.add::<f64>(rows * n2);
    let half = r.add::<f64>(rows * no);
    let (mut dm, mut dv, mut cf) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..dens {
        dm.push(r.add::<f64>(n2));
        dv.push(r.add::<f64>(q));
        cf.push(r.add::<f64>(q * no));
    }
    DerivativeLayout {
        weights,
        tables,
        staging,
        squares,
        half,
        dm,
        dv,
        cf,
        g: r.add::<f64>(q * 3 * atoms * dens),
        jh: r.add::<f64>(stack),
        kh: r.add::<f64>(kh),
        ko: r.add::<f64>(ko),
        jp: r.add::<f64>(stack),
        x: r.add::<f64>(3 * n2 * nb),
        e: r.add::<f64>(n2 * nb),
        zb: r.add::<f64>(nb * n * nr),
        zv: r.add::<f64>(nb * n * nr),
        za: r.add::<f64>(nb * n * nr),
        cfb: r.add::<f64>(nb * no),
        fm: r.add::<f64>(nb * no),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        cc: r.add::<f64>(no),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>(rows * n_col),
        h_cells: p.add::<u8>(h_cells),
        h_x: p.add::<f64>(crossing(d, atoms, cols, dens)),
        r,
        p,
    }
}

/// The elements of the host end of what crosses between the GPUs at runs
/// of `atoms` atoms, factors of `cols` columns and groups of `dens`
/// densities: D, a factor or a run's G whole, and every partial sum a
/// piece of it at a time, so at least `n_aux` (one column of c).
pub(super) fn crossing(d: &EriDims, atoms: usize, cols: usize, dens: usize) -> usize {
    let (n, q) = (d.n_ao, d.n_aux);
    (n * n).max(n * cols).max(q).max(3 * atoms * q * dens)
}

/// The regions of the fitted derivative transform's c when it rides a
/// derivative J/K ([`EriManager::jk_derivative_and_transform`]), with c's
/// region.
///
/// `pairs` is the pairs of its two blocks' orbitals, `n_left n_right`.
/// They are `l`'s regions through c, the run's D, d and c, then the
/// transform's c, over what the run's own tenants past c are carved from
/// once its metric term is done.
pub(super) fn rider_regions(l: &DerivativeLayout, d: &EriDims, pairs: usize) -> (Regions, usize) {
    let mut r = Regions(l.r.0[..=l.cf[l.cf.len() - 1]].to_vec());
    let at = r.add::<f64>(d.n_aux * pairs);
    (r, at)
}

/// Whether a derivative J/K at the widths `w` and the block sizes `sizes`
/// (as [`derivative_layout`] takes them) fits an ERI buffer of `buf` bytes
/// and a pinned staging of `pinned`, and every BLAS and kernel extent is
/// an i32.
pub(super) fn run_fits(
    d: &EriDims,
    w: Widths,
    sizes: BlockSizes,
    buf: usize,
    pinned: usize,
) -> bool {
    let Widths {
        rows,
        atoms,
        cols,
        dens,
        lefts,
    } = w;
    let nb = sizes.nb;
    let (n2, max) = (d.n_ao * d.n_ao, i32::MAX as usize);
    let l = derivative_layout(d, w, sizes);
    // K's output: a group's stacks, or a run's K R a left factor.
    let ko = lefts.map_or(3 * atoms * n2 * dens, |m| 3 * atoms * d.n_ao * cols * m);
    let extents = [
        3 * n2 * nb,
        d.n_aux * d.n_ao * cols,
        ko,
        3 * atoms * d.n_aux * dens,
        rows * n2,
        rows * d.n_col,
    ];
    extents.iter().all(|&e| e <= max) && l.r.bytes() <= buf && l.p.bytes() <= pinned
}

impl EriManager {
    /// The `(device, pinned)` bytes of a [`Self::jk_derivative`] run of
    /// `atoms` atoms at aux batches of one row, at blocks of `cols` of the
    /// factors' columns in all (`b` for one factor taken `b` columns a
    /// block, `2 b` for two; `k` or `2 k` for factors of `k` columns
    /// whole) and every shell pair of `dims` kept: what a plan that calls
    /// it hands [`Self::new`] as its `least`, so the ERI buffer and its
    /// staging hold such a run. One atom at one column a factor, `cols` 1
    /// or 2, is the least a call can run; a plan that must not pay a walk
    /// a block (the SCF's, `n_occ` whole) asks for its columns whole. It
    /// holds the run on any number of GPUs: with room for a copy of the
    /// block's factors and for the host end of what crosses between them.
    #[must_use]
    pub fn jk_derivative_least(
        dims: &EriDims,
        aux: &BasisSet,
        cols: usize,
        atoms: usize,
    ) -> (usize, usize) {
        Self::jk_derivative_densities_least(dims, aux, cols, atoms, 1)
    }

    /// [`Self::jk_derivative_least`] at a group of `densities` densities
    /// ([`Self::jk_derivative_densities`]): the bytes of a run of `atoms`
    /// atoms at blocks of `cols` columns for each of them, whose plan hands
    /// it [`Self::new`] as its `least` so the call walks them in one group.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// let one = EriManager::jk_derivative_least(&dims, &aux, 2, 1);
    /// let three = EriManager::jk_derivative_densities_least(&dims, &aux, 2, 1, 3);
    /// assert_eq!(EriManager::jk_derivative_densities_least(&dims, &aux, 2, 1, 1), one);
    /// assert!(three.0 > one.0);
    /// ```
    #[must_use]
    pub fn jk_derivative_densities_least(
        dims: &EriDims,
        aux: &BasisSet,
        cols: usize,
        atoms: usize,
        densities: usize,
    ) -> (usize, usize) {
        let sizes = BlockSizes::from(block_sizes(aux, &Sizing::Plan(dims)));
        let w = Widths {
            rows: 1,
            atoms,
            cols,
            dens: densities,
            lefts: None,
        };
        let l = derivative_layout(dims, w, sizes);
        (l.r.bytes(), l.p.bytes())
    }

    /// Whether [`Self::jk_derivative`] holds a run of one atom within
    /// `mem_per_gpu` (unset, [`DEFAULT_MEM_PER_GPU`]) at blocks of `cols`
    /// of the factors' columns in all, as [`Self::jk_derivative_least`]
    /// counts them,
    /// with [`Self::jk_derivative_least`] at one atom or more
    /// handed to [`Self::new`]: the plan's question, the same on any
    /// number of GPUs (`_n_gpus`). It is `false` where an extent of the
    /// run passes the kernels' or the BLAS calls' 32-bit indices. A caller's
    /// `mem_budget` that is given `false` refuses the plan, as the call
    /// would after everything before it had run.
    #[must_use]
    pub fn jk_derivative_fits(
        dims: &EriDims,
        aux: &BasisSet,
        mem_per_gpu: Option<u64>,
        cols: usize,
        _n_gpus: usize,
    ) -> bool {
        let (device, pinned) = Self::jk_derivative_least(dims, aux, cols, 1);
        device as u64 <= mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU)
            && run_fits(
                dims,
                Widths {
                    rows: 1,
                    atoms: 1,
                    cols,
                    dens: 1,
                    lefts: None,
                },
                BlockSizes::from(block_sizes(aux, &Sizing::Plan(dims))),
                device,
                pinned,
            )
    }

    /// The `(device, pinned)` bytes of a
    /// [`Self::jk_derivative_and_transform`] run of one atom at aux batches
    /// of one row, one column a factor (`cols` 1 or 2, as
    /// [`Self::jk_derivative_least`] counts them), between blocks of
    /// `(n_left, n_right)` orbitals, every shell pair of `dims` kept: what
    /// a plan that calls it hands [`Self::new`] as its `least`. It is the
    /// derivative J/K's least, or the transform's c past that run's D, d
    /// and c where that is the more.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // The active density's two factors; oxygen's fourteen orbitals
    /// // against four active ones.
    /// let both = EriManager::jk_derivative_and_transform_least(&dims, &aux, 2, (14, 4));
    /// let jk = EriManager::jk_derivative_least(&dims, &aux, 2, 1);
    /// assert!(both.0 >= jk.0 && both.1 == jk.1);
    /// ```
    #[must_use]
    pub fn jk_derivative_and_transform_least(
        dims: &EriDims,
        aux: &BasisSet,
        cols: usize,
        blocks: (usize, usize),
    ) -> (usize, usize) {
        let sizes = BlockSizes::from(block_sizes(aux, &Sizing::Plan(dims)));
        let w = Widths {
            rows: 1,
            atoms: 1,
            cols,
            dens: 1,
            lefts: None,
        };
        let l = derivative_layout(dims, w, sizes);
        let (r, _) = rider_regions(&l, dims, blocks.0 * blocks.1);
        (l.r.bytes().max(r.bytes()), l.p.bytes())
    }
}
