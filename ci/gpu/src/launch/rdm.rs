//! The rdm family's launches (`ci/kernels/rdm/rdm.h`): the gather of D over
//! the unpacked orbital pairs and Γ's assembly; and the 3-RDM's gather of R
//! and L2, two hops and one, the consume's copy of (tu|vw), fdm2, the traced
//! dm2 and the pair wedge's rebuild, and the transposes for the adjoints. Each gather
//! skips a link outside its set or the orbitals, so what a launch trusts is
//! the lengths of the slices it is handed against the counts it is given,
//! which its contracts check.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use super::sigma::{MAX_ORBITALS, per, rows, rows_over, string_count};
use crate::strings::DeviceStringSet;
use crate::{
    fb_ci_rdm_assemble, fb_ci_rdm_gather_d, fb_ci_rdm3_consume_eri, fb_ci_rdm3_fdm2,
    fb_ci_rdm3_gather, fb_ci_rdm3_gather_b, fb_ci_rdm3_gather_l2, fb_ci_rdm3_gather_phi,
    fb_ci_rdm3_pair_index, fb_ci_rdm3_rebuild, fb_ci_rdm3_traced_dm2,
};

mod adjoint;

pub(crate) use adjoint::{
    dm1_adjoint, eri_adjoint, fdm2_adjoint, gather_adjoint, gather_b_adjoint, gather_l2_adjoint,
    gather_phi_adjoint, mirror, rebuild_adjoint, traced_dm2_adjoint,
};

/// The string sets and the stretch of their determinants one gather walks.
///
/// `[begin, begin + count)` is in the gather's own units, which its doc
/// names: a vector's rows, determinants, or over a fold the triangle's
/// elements.
#[derive(Clone, Copy)]
pub(crate) struct Span<'a> {
    /// The orbitals both sets span.
    pub(crate) n: usize,
    /// The α strings' set, which carries a restricted space's tables.
    pub(crate) alpha: &'a DeviceStringSet<'a>,
    /// The β strings' set.
    pub(crate) beta: &'a DeviceStringSet<'a>,
    /// Over a restricted space, the sigma family's pair: the α copy's space
    /// the gather's rows are over, then the one its vector or Φ is over, 0
    /// the space and 1 the extended space. `None` is the plain layout, the
    /// only one a transpose takes.
    pub(crate) space: Option<(usize, usize)>,
    /// The first row, determinant or triangle element.
    pub(crate) begin: usize,
    /// How many the gather walks from `begin`.
    pub(crate) count: usize,
}

/// The two sets' pair indices, [`pair_index`]'s, which the one-hop L2 and
/// its transpose read.
#[derive(Clone, Copy)]
pub(crate) struct PairIndex<'a, A, B> {
    /// The α set's, `n²` doubles a string.
    pub(crate) alpha: &'a A,
    /// The β set's, `n²` doubles a string.
    pub(crate) beta: &'a B,
}

/// `D` of rows `[begin, begin + count)` of `span`, of `c`, column
/// `p n + q` of row K `⟨c|E_pq|K⟩`, added into `d`, `count × n²` at
/// leading dimension `count` (`fb_ci_rdm_gather_d`). In the symmetric
/// layout each off-diagonal row is scaled by √2. Over a restricted space
/// (`span.space`) a link to a determinant the read space does not hold reads zero.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts or over a space, rows past the vector's); a fault
/// inside the kernel surfaces at the next sync.
#[requires(le!(1, span.n) && le!(span.n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(span.begin.checked_add(span.count)),
    "the rows' end fits a 32-bit index"
)]
#[requires(
    le!(rows_over(symmetric, span.alpha, span.beta, span.space.map(|s| s.1)), c.len()),
    "c holds the vector"
)]
#[requires(le!(span.count * span.n * span.n, d.len()), "d holds the rows' D")]
#[track_caller]
pub(crate) fn gather_pairs(
    gpu: &GpuResources,
    symmetric: bool,
    span: &Span<'_>,
    c: &impl DeviceSlice<f64>,
    d: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Span {
        n,
        alpha,
        beta,
        space,
        begin: row_begin,
        count: row_count,
    } = *span;
    let _current = ScopedDevice::new(gpu.physical());
    let d = write_address(d, gpu.stream());
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    let tables = space.and_then(|(rows, read)| alpha.space(gpu.stream(), beta, rows, read));
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_pairs's contracts"
    )]
    let (n, row_begin, row_count) = (n as i32, row_begin as i32, row_count as i32);
    // SAFETY: `c` holds the vector's rows over the two sets' counts, or
    // over the read space's dimension, and `d` the rows' D (the
    // contracts); each table holds its count's lists, and the kernel skips
    // a link outside its set or the n orbitals, and a row or a target the
    // space's tables do not place within its dimensions, so no index
    // passes those counts. `tables` outlives the call, and its arrays are
    // the two copies' live device memory. `d` has no other user until the
    // work enqueued here finishes (DeviceSliceMut's promise), so it is
    // apart from what it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_ci_rdm_gather_d(
            gpu.stream().raw(),
            symmetric,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            at,
            row_begin,
            row_count,
            c.as_ptr().on(gpu.stream()),
            d,
        )
    };
    launch_status("fb_ci_rdm_gather_d", launch)
}

/// `Γ_tuvw = M(tu, wv) − δ_uv γ_tw` into `gamma2`, `n⁴` row-major, from
/// `m`, `n² × n²` column-major with its lower triangle read, and `gamma`,
/// `n × n` (`fb_ci_rdm_assemble`). Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    le!(n.pow(4), m.len()) && le!(n * n, gamma.len()) && le!(n.pow(4), gamma2.len()),
    "m and gamma2 hold n⁴ and gamma n²"
)]
#[track_caller]
pub(crate) fn assemble(
    gpu: &GpuResources,
    n: usize,
    m: &impl DeviceSlice<f64>,
    gamma: &impl DeviceSlice<f64>,
    gamma2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let gamma2 = write_address(gamma2, gpu.stream());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "assemble's contracts"
    )]
    let n = n as i32;
    // SAFETY: `m` and `gamma2` hold n⁴ doubles and `gamma` n² (the
    // contracts); `gamma2` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm_assemble(
            gpu.stream().raw(),
            n,
            m.as_ptr().on(gpu.stream()),
            gamma.as_ptr().on(gpu.stream()),
            gamma2,
        )
    };
    launch_status("fb_ci_rdm_assemble", launch)
}

/// R and L2 of `span`'s determinants `[begin, begin + count)` between the
/// full-layout vectors `bra` ⟨I| and `ket` |J⟩: `R[tu, K] = ⟨K|E_tu|J⟩` into
/// `r`, `n² × count`, and `L2[pqrs, K] = ⟨I|E_pq E_rs|K⟩` into `l2` over
/// the pair wedge's rows `(pq) ≥ (rs)` alone, [`wedge_rows`]` × count`
/// (Out's columns' order), both row-major and overwritten
/// (`fb_ci_rdm3_gather`). One
/// vector's are `bra` and `ket` the same. `folded`, over one set for both
/// spins, takes `[begin, begin + count)` as triangle elements `(a, b)`,
/// `a ≥ b`, each off-diagonal column scaled by √2, the vectors still in the
/// full layout. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (determinants or triangle elements
/// past the vectors', a fold over two sets of different counts); a fault
/// inside the kernel surfaces at the next sync.
#[requires(le!(1, span.n) && le!(span.n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(span.begin.checked_add(span.count)),
    "the determinants' end fits a 32-bit index"
)]
#[requires(
    le!(rows(false, span.alpha, span.beta), bra.len()) && le!(rows(false, span.alpha, span.beta), ket.len()),
    "bra and ket hold the vectors"
)]
#[requires(
    le!(span.count * span.n * span.n, r.len()) && le!(span.count * wedge_rows(span.n), l2.len()),
    "r and l2 hold the tile's R and L2"
)]
#[track_caller]
pub(crate) fn gather_r_l2(
    gpu: &GpuResources,
    folded: bool,
    span: &Span<'_>,
    bra: &impl DeviceSlice<f64>,
    ket: &impl DeviceSlice<f64>,
    r: &mut impl DeviceSliceMut<f64>,
    l2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Span {
        n,
        alpha,
        beta,
        space: _,
        begin,
        count: width,
    } = *span;
    let _current = ScopedDevice::new(gpu.physical());
    let (r, l2) = (
        write_address(r, gpu.stream()),
        write_address(l2, gpu.stream()),
    );
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_r_l2's contracts"
    )]
    let (n, begin, width) = (n as i32, begin as i32, width as i32);
    // SAFETY: `bra` and `ket` hold the vectors over the two sets' counts and
    // `r` and `l2` the tile's R and L2 (the contracts); each table holds its
    // count's lists, and the kernel skips a link outside its set or the n
    // orbitals, so no index passes those counts. `r` and `l2` have no other
    // user until the work enqueued here finishes (DeviceSliceMut's promise),
    // so they are apart from each other and from what the kernel reads.
    let launch = || unsafe {
        fb_ci_rdm3_gather(
            gpu.stream().raw(),
            folded,
            true,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            begin,
            width,
            bra.as_ptr().on(gpu.stream()),
            ket.as_ptr().on(gpu.stream()),
            r,
            l2,
        )
    };
    launch_status("fb_ci_rdm3_gather", launch)
}

/// The most orbitals the one-hop kernels take (`fb_ci_rdm3_gather_b`'s row
/// of `3 n²` doubles, four warps' of it in shared memory).
pub(crate) const ONE_HOP_MAX_ORBITALS: usize = 16;

/// `Φ[J, pq] = ⟨c|E_pq|J⟩` of every determinant of the full-layout `c` into
/// `phi`, `n_det × n²` row-major, or `folded`, the triangle's rows alone,
/// overwritten (`fb_ci_rdm3_gather_phi`). Over a restricted space (`space`,
/// [`Span::space`]'s pair), J runs over the rows of space `space.0` of
/// `alpha`'s tables and `c` is over space `space.1`. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a fold over a space); a fault
/// inside the kernel surfaces at the next sync.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(fits_i32!(rows(false, alpha, beta)), "the determinants fit a 32-bit index")]
#[requires(
    le!(rows_over(false, alpha, beta, space.map(|s| s.1)), c.len()),
    "c holds the vector"
)]
#[requires(
    le!(rows_over(folded, alpha, beta, space.map(|s| s.0)) * n * n, phi.len()),
    "phi holds Φ"
)]
#[track_caller]
pub(crate) fn gather_phi(
    gpu: &GpuResources,
    folded: bool,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    space: Option<(usize, usize)>,
    c: &impl DeviceSlice<f64>,
    phi: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let phi = write_address(phi, gpu.stream());
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    let tables = space.and_then(|(rows, read)| alpha.space(gpu.stream(), beta, rows, read));
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_phi's contracts"
    )]
    let n = n as i32;
    // SAFETY: `c` holds the vector over the two sets' counts, or over the
    // read space's dimension, and `phi` its Φ over the rows (the
    // contracts); each table holds its count's lists, and the kernel skips
    // a link outside its set or the n orbitals, and a row or a target the
    // space's tables do not place within its dimensions, so no index passes
    // those counts. `tables` outlives the call, and its arrays are the two
    // copies' live device memory. `phi` has no other user until the work
    // enqueued here finishes (DeviceSliceMut's promise), so it is apart from
    // what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_gather_phi(
            gpu.stream().raw(),
            folded,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            at,
            c.as_ptr().on(gpu.stream()),
            phi,
        )
    };
    launch_status("fb_ci_rdm3_gather_phi", launch)
}

/// `set`'s pair index into `index`, `count × n²` doubles overwritten:
/// `s (J + 1)` for each string's link of the pair `(p, q)` to J with sign
/// s, 0 for none (`fb_ci_rdm3_pair_index`). Enqueue-only.
///
/// # Errors
/// The launch's failure.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    le!(set.strings().len() * n * n, index.len()),
    "index holds the set's"
)]
#[track_caller]
pub(crate) fn pair_index(
    gpu: &GpuResources,
    n: usize,
    set: &DeviceStringSet,
    index: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let index = write_address(index, gpu.stream());
    let links = set.replacements();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "pair_index's contracts"
    )]
    let n = n as i32;
    // SAFETY: the table holds the set's count of lists and `index` the
    // count's n² entries (the contract); a link outside the set or the
    // orbitals is none. `index` has no other user until the work enqueued
    // here finishes, so it is apart from the table.
    let launch = || unsafe {
        fb_ci_rdm3_pair_index(
            gpu.stream().raw(),
            n,
            string_count(set),
            links.as_ptr().on(gpu.stream()),
            per(set),
            index,
        )
    };
    launch_status("fb_ci_rdm3_pair_index", launch)
}

/// The one-hop B of `span`'s columns `[begin, begin + count)` into `b`,
/// `count` rows row-major, overwritten (`fb_ci_rdm3_gather_b`): with `with_w`,
/// `[R | W_ca | W_ac]`, `3 n²` a row, through `phi_tilde`,
/// `Φ̃ = Φ consumeᵀ` (`n_det × n²`), and without, R alone, `n²`, of the
/// full-layout `c`, `phi_tilde` unread. `parity` 0 walks every
/// determinant; 1 or −1, the vectors' swap parity, folds as
/// [`gather_r_l2`] does, over a folded Φ̃ ([`gather_phi`]'s). Over a
/// restricted space (`span.space`), R alone, the columns are the rows of
/// its first space of `alpha`'s tables and `c` is over its second.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (columns past the vector's, a fold
/// over two sets of different counts, W or a fold over a space); a fault
/// inside the kernel surfaces at the next sync.
#[requires(
    le!(1, span.n) && le!(span.n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(span.begin.checked_add(span.count)),
    "the columns' end fits a 32-bit index"
)]
#[requires(
    le!(rows_over(false, span.alpha, span.beta, span.space.map(|s| s.1)), c.len()),
    "c holds the vector"
)]
#[requires(
    le!(rows_over(parity != 0, span.alpha, span.beta, span.space.map(|s| s.0)) * span.n * span.n, phi_tilde.len()),
    "phi_tilde holds Φ̃ over the columns' rows"
)]
#[requires(
    le!(span.count * span.n * span.n * if with_w { 3 } else { 1 }, b.len()),
    "b holds the tile's B"
)]
#[track_caller]
pub(crate) fn gather_b(
    gpu: &GpuResources,
    parity: i32,
    with_w: bool,
    span: &Span<'_>,
    c: &impl DeviceSlice<f64>,
    phi_tilde: &impl DeviceSlice<f64>,
    b: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Span {
        n,
        alpha,
        beta,
        space,
        begin,
        count: width,
    } = *span;
    let _current = ScopedDevice::new(gpu.physical());
    let b = write_address(b, gpu.stream());
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    let tables = space.and_then(|(rows, read)| alpha.space(gpu.stream(), beta, rows, read));
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_b's contracts"
    )]
    let (n, begin, width) = (n as i32, begin as i32, width as i32);
    // SAFETY: `c` holds the vector, over the read space's dimension over a
    // space, `phi_tilde` its Φ̃ where W is read and `b` the tile's rows (the
    // contracts); each table holds its count's lists, and the kernel skips
    // a link outside its set or the n orbitals, and a column or a target
    // the space's tables do not place within its dimensions, and the
    // wrapper columns past the vector's rows, so no index passes those
    // counts. `tables` outlives the call. `b` has no other user until the
    // work enqueued here finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_gather_b(
            gpu.stream().raw(),
            parity,
            with_w,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            at,
            begin,
            width,
            c.as_ptr().on(gpu.stream()),
            phi_tilde.as_ptr().on(gpu.stream()),
            b,
        )
    };
    launch_status("fb_ci_rdm3_gather_b", launch)
}

/// The one-hop L2 of `span`'s columns `[begin, begin + count)` into `l2`,
/// `count` rows of [`l2_rows`]`(n, wedge)` row-major, overwritten: with `wedge` the
/// pair wedge's rows `(pq) ≥ (rs)`, rs-major within a column, and without
/// every pair's, pq-major, from `phi` ([`gather_phi`]'s) through the two
/// sets' pair indices ([`pair_index`]'s) (`fb_ci_rdm3_gather_l2`). `parity`
/// as [`gather_b`]'s. Over a restricted space (`span.space`) the columns are
/// the rows of its first space of `alpha`'s tables and Φ is over its
/// second's. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (columns past the vector's, a fold
/// over two sets of different counts or over a space); a fault inside the
/// kernel surfaces at the next sync.
#[requires(
    le!(1, span.n) && le!(span.n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(span.begin.checked_add(span.count)),
    "the columns' end fits a 32-bit index"
)]
#[requires(
    le!(span.alpha.strings().len() * span.n * span.n, index.alpha.len())
        && le!(span.beta.strings().len() * span.n * span.n, index.beta.len()),
    "the indices hold the sets'"
)]
#[requires(
    le!(rows_over(parity != 0, span.alpha, span.beta, span.space.map(|s| s.1)) * span.n * span.n, phi.len()),
    "phi holds Φ"
)]
#[requires(le!(span.count * l2_rows(span.n, wedge), l2.len()), "l2 holds the tile's L2")]
#[track_caller]
pub(crate) fn gather_l2(
    gpu: &GpuResources,
    parity: i32,
    wedge: bool,
    span: &Span<'_>,
    index: &PairIndex<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    phi: &impl DeviceSlice<f64>,
    l2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Span {
        n,
        alpha,
        beta,
        space,
        begin,
        count: width,
    } = *span;
    let _current = ScopedDevice::new(gpu.physical());
    let l2 = write_address(l2, gpu.stream());
    let tables = space.and_then(|(rows, read)| alpha.space(gpu.stream(), beta, rows, read));
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_l2's contracts"
    )]
    let (n, begin, width) = (n as i32, begin as i32, width as i32);
    // SAFETY: the indices hold the sets' entries, `phi` the vector's Φ over
    // the read space's rows over a space, and `l2` the tile's L2 (the
    // contracts); an entry naming no string of its set is none, and a
    // column or a J the space's tables do not place within its dimensions
    // is skipped, so no index passes the counts. `tables` outlives the
    // call. `l2` has no other user until the work enqueued here finishes,
    // so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_gather_l2(
            gpu.stream().raw(),
            parity,
            wedge,
            n,
            string_count(alpha),
            string_count(beta),
            index.alpha.as_ptr().on(gpu.stream()),
            index.beta.as_ptr().on(gpu.stream()),
            at,
            begin,
            width,
            phi.as_ptr().on(gpu.stream()),
            l2,
        )
    };
    launch_status("fb_ci_rdm3_gather_l2", launch)
}

/// The doubles of the pair wedge's rows over `n` orbitals, `(pq) ≥ (rs)`:
/// `n² (n² + 1) / 2`, a one-hop L2 column's and Out's columns.
pub(crate) fn wedge_rows(n: usize) -> usize {
    n * n * (n * n + 1) / 2
}

/// The rows of a one-hop L2 column over `n` orbitals: the pair wedge's
/// [`wedge_rows`] with `wedge`, and every pair's `n⁴` without.
pub(crate) fn l2_rows(n: usize, wedge: bool) -> usize {
    if wedge { wedge_rows(n) } else { n.pow(4) }
}

/// The `n⁶` tensor `x` of tensor `block` of Out, column-major
/// `tensors n² × wedge_rows(n)`, its rows `(pq) < (rs)` through the
/// commutator with `y`, `n⁴` (`fb_ci_rdm3_rebuild`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a block past the tensors, other
/// than one or three tensors).
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    le!(tensors * n * n * wedge_rows(n), out.len())
        && le!(n.pow(4), y.len())
        && le!(n.pow(6), x.len()),
    "out holds its tensors, y n⁴ and x n⁶"
)]
#[requires(
    fits_i32!(tensors) && fits_i32!(block),
    "the tensors and the block fit a 32-bit count"
)]
#[track_caller]
pub(crate) fn rebuild(
    gpu: &GpuResources,
    n: usize,
    tensors: usize,
    block: usize,
    out: &impl DeviceSlice<f64>,
    y: &impl DeviceSlice<f64>,
    x: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let x = write_address(x, gpu.stream());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "rebuild's contracts"
    )]
    let (n, tensors, block) = (n as i32, tensors as i32, block as i32);
    // SAFETY: `out` holds its tensors, `y` n⁴ and `x` n⁶ (the contracts),
    // and the kernel refuses a block past the tensors. `x` has no other user
    // until the work enqueued here finishes, so it is apart from what it
    // reads.
    let launch = || unsafe {
        fb_ci_rdm3_rebuild(
            gpu.stream().raw(),
            n,
            tensors,
            block,
            out.as_ptr().on(gpu.stream()),
            y.as_ptr().on(gpu.stream()),
            x,
        )
    };
    launch_status("fb_ci_rdm3_rebuild", launch)
}

/// dm2 into `dm2`, `n⁴`, traced from the dm3 in Out's tensor 0 (of
/// `tensors`) over a ket of `electrons` electrons, its rows `(ab) < (cd)`
/// through the commutator with `dm1`, `n²` (`fb_ci_rdm3_traced_dm2`).
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (other than one or three tensors).
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(electrons) && fits_i32!(tensors),
    "the electrons and the tensors fit a 32-bit count"
)]
#[requires(
    le!(tensors * n * n * wedge_rows(n), out.len())
        && le!(n * n, dm1.len())
        && le!(n.pow(4), dm2.len()),
    "out holds its tensors, dm1 n² and dm2 n⁴"
)]
#[track_caller]
pub(crate) fn traced_dm2(
    gpu: &GpuResources,
    n: usize,
    electrons: usize,
    tensors: usize,
    out: &impl DeviceSlice<f64>,
    dm1: &impl DeviceSlice<f64>,
    dm2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let dm2 = write_address(dm2, gpu.stream());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "traced_dm2's contracts"
    )]
    let (n, electrons, tensors) = (n as i32, electrons as i32, tensors as i32);
    // SAFETY: `out` holds its tensors, `dm1` n² and `dm2` n⁴ (the
    // contracts); `dm2` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_traced_dm2(
            gpu.stream().raw(),
            n,
            electrons,
            tensors,
            out.as_ptr().on(gpu.stream()),
            dm1.as_ptr().on(gpu.stream()),
            dm2,
        )
    };
    launch_status("fb_ci_rdm3_traced_dm2", launch)
}

/// The consume's copy of (tu|vw), `consume[x, a, p, q] = (ax|qp)`, `n⁴`
/// row-major, from `eri`, `n⁴` row-major chemists' order
/// (`fb_ci_rdm3_consume_eri`). Enqueue-only.
///
/// # Errors
/// The launch's failure.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    le!(n.pow(4), eri.len()) && le!(n.pow(4), consume.len()),
    "eri and consume hold n⁴"
)]
#[track_caller]
pub(crate) fn consume_eri(
    gpu: &GpuResources,
    n: usize,
    eri: &impl DeviceSlice<f64>,
    consume: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let consume = write_address(consume, gpu.stream());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "consume_eri's contracts"
    )]
    let n = n as i32;
    // SAFETY: both hold n⁴ doubles (the contracts); `consume` has no other
    // user until the work enqueued here finishes, so it is apart from `eri`.
    let launch = || unsafe {
        fb_ci_rdm3_consume_eri(
            gpu.stream().raw(),
            n,
            eri.as_ptr().on(gpu.stream()),
            consume,
        )
    };
    launch_status("fb_ci_rdm3_consume_eri", launch)
}

/// One order's fdm2 into `fdm2`, `n⁴`, from `eri`, `n⁴` chemists', and the
/// summed `dm3`, `n⁶` (`fb_ci_rdm3_fdm2`; `ac` picks the order, and
/// `transition` a dm3 between two vectors, which the ca order then reads as
/// it stands rather than as its own reverse). Enqueue-only.
///
/// # Errors
/// The launch's failure.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    le!(n.pow(4), eri.len()) && le!(n.pow(6), dm3.len()) && le!(n.pow(4), fdm2.len()),
    "eri and fdm2 hold n⁴ and dm3 n⁶"
)]
#[track_caller]
pub(crate) fn fdm2(
    gpu: &GpuResources,
    ac: bool,
    transition: bool,
    n: usize,
    eri: &impl DeviceSlice<f64>,
    dm3: &impl DeviceSlice<f64>,
    fdm2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let fdm2 = write_address(fdm2, gpu.stream());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "fdm2's contracts"
    )]
    let n = n as i32;
    // SAFETY: `eri` and `fdm2` hold n⁴ doubles and `dm3` n⁶ (the
    // contracts); `fdm2` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_fdm2(
            gpu.stream().raw(),
            ac,
            transition,
            n,
            eri.as_ptr().on(gpu.stream()),
            dm3.as_ptr().on(gpu.stream()),
            fdm2,
        )
    };
    launch_status("fb_ci_rdm3_fdm2", launch)
}
