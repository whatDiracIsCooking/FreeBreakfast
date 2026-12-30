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
    fb_ci_rdm_assemble, fb_ci_rdm_gather_d, fb_ci_rdm3_consume_eri, fb_ci_rdm3_dm1_adjoint,
    fb_ci_rdm3_eri_adjoint, fb_ci_rdm3_fdm2, fb_ci_rdm3_fdm2_adjoint, fb_ci_rdm3_gather,
    fb_ci_rdm3_gather_adjoint, fb_ci_rdm3_gather_b, fb_ci_rdm3_gather_b_adjoint,
    fb_ci_rdm3_gather_l2, fb_ci_rdm3_gather_l2_adjoint, fb_ci_rdm3_gather_phi,
    fb_ci_rdm3_gather_phi_adjoint, fb_ci_rdm3_mirror, fb_ci_rdm3_pair_index, fb_ci_rdm3_rebuild,
    fb_ci_rdm3_rebuild_adjoint, fb_ci_rdm3_traced_dm2, fb_ci_rdm3_traced_dm2_adjoint,
};

/// `D` of rows `[row_begin, row_begin + row_count)` of `c`, column
/// `p n + q` of row K `⟨c|E_pq|K⟩`, added into `d`, `row_count × n²` at
/// leading dimension `row_count` (`fb_ci_rdm_gather_d`). In the symmetric
/// layout each off-diagonal row is scaled by √2. Over a restricted space
/// (`space`, the sigma family's: the α copy's spaces the rows and `c` are
/// over, 0 the space and 1 the extended space; `None` the plain layout) a
/// link to a determinant the read space does not hold reads zero.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts or over a space, rows past the vector's); a fault
/// inside the kernel surfaces at the next sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(row_begin.checked_add(row_count)),
    "the rows' end fits a 32-bit index"
)]
#[requires(
    le!(rows_over(symmetric, alpha, beta, space.map(|s| s.1)), c.len()),
    "c holds the vector"
)]
#[requires(le!(row_count * n * n, d.len()), "d holds the rows' D")]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_pairs(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    symmetric: bool,
    space: Option<(usize, usize)>,
    (row_begin, row_count): (usize, usize),
    c: &impl DeviceSlice<f64>,
    d: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let d = write_address(d);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    let tables = space.and_then(|(rows, read)| alpha.space(beta, rows, read));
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
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            at,
            row_begin,
            row_count,
            c.as_ptr(),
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
    let gamma2 = write_address(gamma2);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "assemble's contracts"
    )]
    let n = n as i32;
    // SAFETY: `m` and `gamma2` hold n⁴ doubles and `gamma` n² (the
    // contracts); `gamma2` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch =
        || unsafe { fb_ci_rdm_assemble(gpu.stream().raw(), n, m.as_ptr(), gamma.as_ptr(), gamma2) };
    launch_status("fb_ci_rdm_assemble", launch)
}

/// R and L2 of determinants `[begin, begin + width)` between the
/// full-layout vectors `bra` ⟨I| and `ket` |J⟩: `R[tu, K] = ⟨K|E_tu|J⟩` into
/// `r`, `n² × width`, and `L2[pqrs, K] = ⟨I|E_pq E_rs|K⟩` into `l2` over
/// the pair wedge's rows `(pq) ≥ (rs)` alone, [`wedge_rows`]` × width`
/// (Out's columns' order), both row-major and overwritten
/// (`fb_ci_rdm3_gather`). One
/// vector's are `bra` and `ket` the same. `folded`, over one set for both
/// spins, takes `[begin, begin + width)` as triangle elements `(a, b)`,
/// `a ≥ b`, each off-diagonal column scaled by √2, the vectors still in the
/// full layout. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (determinants or triangle elements
/// past the vectors', a fold over two sets of different counts); a fault
/// inside the kernel surfaces at the next sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(begin.checked_add(width)),
    "the determinants' end fits a 32-bit index"
)]
#[requires(
    le!(rows(false, alpha, beta), bra.len()) && le!(rows(false, alpha, beta), ket.len()),
    "bra and ket hold the vectors"
)]
#[requires(
    le!(width * n * n, r.len()) && le!(width * wedge_rows(n), l2.len()),
    "r and l2 hold the tile's R and L2"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_r_l2(
    gpu: &GpuResources,
    folded: bool,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (begin, width): (usize, usize),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    r: &mut impl DeviceSliceMut<f64>,
    l2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let (r, l2) = (write_address(r), write_address(l2));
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
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            begin,
            width,
            bra.as_ptr(),
            ket.as_ptr(),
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
/// [`gather_pairs`]'s), J runs over the rows of space `space.0` of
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
    let phi = write_address(phi);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    let tables = space.and_then(|(rows, read)| alpha.space(beta, rows, read));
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
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            at,
            c.as_ptr(),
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
    let index = write_address(index);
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
            links.as_ptr(),
            per(set),
            index,
        )
    };
    launch_status("fb_ci_rdm3_pair_index", launch)
}

/// The one-hop B of columns `[begin, begin + width)` into `b`, `width` rows
/// row-major, overwritten (`fb_ci_rdm3_gather_b`): with `with_w`,
/// `[R | W_ca | W_ac]`, `3 n²` a row, through `phi_tilde`,
/// `Φ̃ = Φ consumeᵀ` (`n_det × n²`), and without, R alone, `n²`, of the
/// full-layout `c`, `phi_tilde` unread. `parity` 0 walks every
/// determinant; 1 or −1, the vectors' swap parity, folds as
/// [`gather_r_l2`] does, over a folded Φ̃ ([`gather_phi`]'s). Over a
/// restricted space (`space`, [`gather_pairs`]'s), R alone, the columns are
/// the rows of space `space.0` of `alpha`'s tables and `c` is over space
/// `space.1`. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (columns past the vector's, a fold
/// over two sets of different counts, W or a fold over a space); a fault
/// inside the kernel surfaces at the next sync.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(begin.checked_add(width)),
    "the columns' end fits a 32-bit index"
)]
#[requires(
    le!(rows_over(false, alpha, beta, space.map(|s| s.1)), c.len()),
    "c holds the vector"
)]
#[requires(
    le!(rows_over(parity != 0, alpha, beta, space.map(|s| s.0)) * n * n, phi_tilde.len()),
    "phi_tilde holds Φ̃ over the columns' rows"
)]
#[requires(
    le!(width * n * n * if with_w { 3 } else { 1 }, b.len()),
    "b holds the tile's B"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_b(
    gpu: &GpuResources,
    (parity, with_w): (i32, bool),
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    space: Option<(usize, usize)>,
    (begin, width): (usize, usize),
    (c, phi_tilde): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    b: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let b = write_address(b);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    let tables = space.and_then(|(rows, read)| alpha.space(beta, rows, read));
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
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            at,
            begin,
            width,
            c.as_ptr(),
            phi_tilde.as_ptr(),
            b,
        )
    };
    launch_status("fb_ci_rdm3_gather_b", launch)
}

/// The one-hop L2 of columns `[begin, begin + width)` into `l2`, `width`
/// rows of [`l2_rows`]`(n, wedge)` row-major, overwritten: with `wedge` the
/// pair wedge's rows `(pq) ≥ (rs)`, rs-major within a column, and without
/// every pair's, pq-major, from `phi` ([`gather_phi`]'s) through the two
/// sets' pair indices ([`pair_index`]'s) (`fb_ci_rdm3_gather_l2`). `parity`
/// as [`gather_b`]'s. Over a restricted space (`space`, [`gather_pairs`]'s)
/// the columns are the rows of space `space.0` of `alpha`'s tables and Φ is
/// over space `space.1`'s. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (columns past the vector's, a fold
/// over two sets of different counts or over a space); a fault inside the
/// kernel surfaces at the next sync.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(begin.checked_add(width)),
    "the columns' end fits a 32-bit index"
)]
#[requires(
    le!(alpha.strings().len() * n * n, index.0.len())
        && le!(beta.strings().len() * n * n, index.1.len()),
    "the indices hold the sets'"
)]
#[requires(
    le!(rows_over(parity != 0, alpha, beta, space.map(|s| s.1)) * n * n, phi.len()),
    "phi holds Φ"
)]
#[requires(le!(width * l2_rows(n, wedge), l2.len()), "l2 holds the tile's L2")]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_l2(
    gpu: &GpuResources,
    (parity, wedge): (i32, bool),
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    space: Option<(usize, usize)>,
    (begin, width): (usize, usize),
    index: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    phi: &impl DeviceSlice<f64>,
    l2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let l2 = write_address(l2);
    let tables = space.and_then(|(rows, read)| alpha.space(beta, rows, read));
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
            index.0.as_ptr(),
            index.1.as_ptr(),
            at,
            begin,
            width,
            phi.as_ptr(),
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
    (tensors, block): (usize, usize),
    out: &impl DeviceSlice<f64>,
    y: &impl DeviceSlice<f64>,
    x: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let x = write_address(x);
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
            out.as_ptr(),
            y.as_ptr(),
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
    (electrons, tensors): (usize, usize),
    out: &impl DeviceSlice<f64>,
    dm1: &impl DeviceSlice<f64>,
    dm2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let dm2 = write_address(dm2);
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
            out.as_ptr(),
            dm1.as_ptr(),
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
    let consume = write_address(consume);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "consume_eri's contracts"
    )]
    let n = n as i32;
    // SAFETY: both hold n⁴ doubles (the contracts); `consume` has no other
    // user until the work enqueued here finishes, so it is apart from `eri`.
    let launch = || unsafe { fb_ci_rdm3_consume_eri(gpu.stream().raw(), n, eri.as_ptr(), consume) };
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
    (ac, transition): (bool, bool),
    n: usize,
    eri: &impl DeviceSlice<f64>,
    dm3: &impl DeviceSlice<f64>,
    fdm2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let fdm2 = write_address(fdm2);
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
            eri.as_ptr(),
            dm3.as_ptr(),
            fdm2,
        )
    };
    launch_status("fb_ci_rdm3_fdm2", launch)
}

/// The two fdm2s' transpose onto dm3: `dm3_total_bar`, `n⁶`, overwritten
/// with `dm3_bar` plus what `fdm2_ca_bar` and `fdm2_ac_bar`, `n⁴` each,
/// carry back through `eri`, `n⁴` chemists' (`fb_ci_rdm3_fdm2_adjoint`).
/// Enqueue-only.
///
/// # Errors
/// The launch's failure.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    le!(n.pow(4), eri.len())
        && le!(n.pow(4), fdm2_ca_bar.len())
        && le!(n.pow(4), fdm2_ac_bar.len()),
    "eri and the fdm2 bars hold n⁴"
)]
#[requires(
    le!(n.pow(6), dm3_bar.len()) && le!(n.pow(6), dm3_total_bar.len()),
    "the dm3 bars hold n⁶"
)]
#[track_caller]
pub(crate) fn fdm2_adjoint(
    gpu: &GpuResources,
    n: usize,
    eri: &impl DeviceSlice<f64>,
    (fdm2_ca_bar, fdm2_ac_bar): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    dm3_bar: &impl DeviceSlice<f64>,
    dm3_total_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let dm3_total_bar = write_address(dm3_total_bar);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "fdm2_adjoint's contracts"
    )]
    let n = n as i32;
    // SAFETY: every operand holds its n⁴ or n⁶ doubles (the contracts);
    // `dm3_total_bar` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_fdm2_adjoint(
            gpu.stream().raw(),
            n,
            eri.as_ptr(),
            fdm2_ca_bar.as_ptr(),
            fdm2_ac_bar.as_ptr(),
            dm3_bar.as_ptr(),
            dm3_total_bar,
        )
    };
    launch_status("fb_ci_rdm3_fdm2_adjoint", launch)
}

/// The bar on `(tu|vw)` into `eri_bar`, `n⁴` row-major chemists',
/// overwritten: `consume_bar`'s, `n⁴`, plus what `fdm2_ca_bar` and
/// `fdm2_ac_bar`, `n⁴` each, carry back through the summed `dm3`, `n⁶`
/// (`fb_ci_rdm3_eri_adjoint`). Enqueue-only.
///
/// # Errors
/// The launch's failure.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    le!(n.pow(4), fdm2_ca_bar.len())
        && le!(n.pow(4), fdm2_ac_bar.len())
        && le!(n.pow(4), consume_bar.len())
        && le!(n.pow(4), eri_bar.len()),
    "the fdm2 and consume bars and eri_bar hold n⁴"
)]
#[requires(le!(n.pow(6), dm3.len()), "dm3 holds n⁶")]
#[track_caller]
pub(crate) fn eri_adjoint(
    gpu: &GpuResources,
    n: usize,
    dm3: &impl DeviceSlice<f64>,
    (fdm2_ca_bar, fdm2_ac_bar): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    consume_bar: &impl DeviceSlice<f64>,
    eri_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let eri_bar = write_address(eri_bar);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "eri_adjoint's contracts"
    )]
    let n = n as i32;
    // SAFETY: every operand holds its n⁴ or n⁶ doubles (the contracts);
    // `eri_bar` has no other user until the work enqueued here finishes, so
    // it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_eri_adjoint(
            gpu.stream().raw(),
            n,
            dm3.as_ptr(),
            fdm2_ca_bar.as_ptr(),
            fdm2_ac_bar.as_ptr(),
            consume_bar.as_ptr(),
            eri_bar,
        )
    };
    launch_status("fb_ci_rdm3_eri_adjoint", launch)
}

/// [`gather_r_l2`] transposed: from `r_bar`, `n² × width`, and `l2_bar`,
/// [`wedge_rows`]` × width`, the bars on the R and L2 of determinants
/// `[begin, begin + width)` in its layout, `r_bar` added into `r_y` and
/// `l2_bar` into `l2_y`, or into `r_y` too when `l2_y` is `None`
/// (`fb_ci_rdm3_gather_adjoint`). One vector's bar is `r_y` alone; between
/// two vectors `r_y` is the ket's and `l2_y` the bra's. `folded` as
/// [`gather_r_l2`]'s, each off-diagonal column's adds scaled by √2: the
/// targets gain the gradient of the triangle's sum, which [`mirror`] makes
/// the full layout's. The adds are atomic, so their order follows the
/// schedule. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (determinants or triangle elements
/// past the vectors', a fold over two sets of different counts); a fault
/// inside the kernel surfaces at the next sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(begin.checked_add(width)),
    "the determinants' end fits a 32-bit index"
)]
#[requires(
    le!(rows(false, alpha, beta), r_y.len())
        && le!(rows(false, alpha, beta), l2_y.as_ref().map_or(usize::MAX, |y| y.len())),
    "r_y and l2_y, when given, hold the vector"
)]
#[requires(
    le!(width * n * n, r_bar.len()) && le!(width * wedge_rows(n), l2_bar.len()),
    "r_bar and l2_bar hold the tile's bars"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_adjoint<Y: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    folded: bool,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (begin, width): (usize, usize),
    (r_bar, l2_bar): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    r_y: &mut Y,
    l2_y: Option<&mut Y>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let r_y = write_address(r_y);
    let l2_y = l2_y.map_or(r_y, |y| write_address(y));
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_adjoint's contracts"
    )]
    let (n, begin, width) = (n as i32, begin as i32, width as i32);
    // SAFETY: `r_y` and `l2_y` hold the vector over the two sets' counts
    // and `r_bar` and `l2_bar` the tile's bars (the contracts); each table
    // holds its count's lists, and the kernel skips a link outside its set
    // or the n orbitals, so no index passes those counts. `r_y` and `l2_y`,
    // one buffer or two, have no other user until the work enqueued here
    // finishes (DeviceSliceMut's promise), so they are apart from what the
    // kernel reads, and it adds to them by atomics alone.
    let launch = || unsafe {
        fb_ci_rdm3_gather_adjoint(
            gpu.stream().raw(),
            folded,
            true,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            begin,
            width,
            r_bar.as_ptr(),
            l2_bar.as_ptr(),
            r_y,
            l2_y,
        )
    };
    launch_status("fb_ci_rdm3_gather_adjoint", launch)
}

/// The full-layout bar `y`, `m × m` row-major over one set of `m` strings
/// for both spins, of a vector of swap parity `parity`, 1 or −1, from the
/// gradient of the triangle's sum that [`gather_adjoint`]'s folded adds
/// leave there, in place: `(y + σ S y) / 2`, S the swap of the two strings,
/// the diagonal counted once (`fb_ci_rdm3_mirror`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a parity of neither sign).
#[requires(
    le!(1, m) && fits_i32!(m.checked_mul(m)),
    "at least one string, the m² determinants within a 32-bit index"
)]
#[requires(le!(m * m, y.len()), "y holds the vector")]
#[track_caller]
pub(crate) fn mirror(
    gpu: &GpuResources,
    parity: i32,
    m: usize,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let y = write_address(y);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "mirror's contracts"
    )]
    let m = m as i32;
    // SAFETY: `y` holds the m² full-layout vector (the contracts), the
    // kernel reads and writes `(a, b)` and `(b, a)` for a ≥ b within it
    // alone, and `y` has no other user until the work enqueued here
    // finishes (DeviceSliceMut's promise).
    let launch = || unsafe { fb_ci_rdm3_mirror(gpu.stream().raw(), parity, m, y) };
    launch_status("fb_ci_rdm3_mirror", launch)
}

/// [`gather_phi`] transposed: `phi_bar`, the bar on Φ in its layout, added
/// onto `c_bar`, the full-layout vector's, by fp64 atomics
/// (`fb_ci_rdm3_gather_phi_adjoint`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a fold over two sets of different
/// counts); a fault inside the kernel surfaces at the next sync.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(fits_i32!(rows(false, alpha, beta)), "the determinants fit a 32-bit index")]
#[requires(le!(rows(false, alpha, beta), c_bar.len()), "c_bar holds the vector")]
#[requires(
    le!(rows(folded, alpha, beta) * n * n, phi_bar.len()),
    "phi_bar holds Φ's bar"
)]
#[track_caller]
pub(crate) fn gather_phi_adjoint(
    gpu: &GpuResources,
    folded: bool,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    phi_bar: &impl DeviceSlice<f64>,
    c_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let c_bar = write_address(c_bar);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_phi_adjoint's contracts"
    )]
    let n = n as i32;
    // SAFETY: `c_bar` holds the vector over the two sets' counts and
    // `phi_bar` its Φ's bar (the contracts); each table holds its count's
    // lists, and the kernel skips a link outside its set or the n orbitals,
    // so no index passes those counts. `c_bar` has no other user until the
    // work enqueued here finishes, so it is apart from what it reads, and
    // the kernel adds to it by atomics alone.
    let launch = || unsafe {
        fb_ci_rdm3_gather_phi_adjoint(
            gpu.stream().raw(),
            folded,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            phi_bar.as_ptr(),
            c_bar,
        )
    };
    launch_status("fb_ci_rdm3_gather_phi_adjoint", launch)
}

/// [`gather_b`] transposed over columns `[begin, begin + width)`: `b_bar`,
/// the bar on the tile's B in its layout, R's part added onto `c_bar`, the
/// full-layout vector's, and with `with_w` the W parts onto `phi_tilde_bar`,
/// Φ̃'s bar in its layout, by fp64 atomics (`fb_ci_rdm3_gather_b_adjoint`).
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (columns past the vector's, a fold
/// over two sets of different counts); a fault inside the kernel surfaces
/// at the next sync.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(begin.checked_add(width)),
    "the columns' end fits a 32-bit index"
)]
#[requires(le!(rows(false, alpha, beta), c_bar.len()), "c_bar holds the vector")]
#[requires(
    le!(rows(parity != 0, alpha, beta) * n * n, phi_tilde_bar.len()),
    "phi_tilde_bar holds Φ̃'s bar"
)]
#[requires(
    le!(width * n * n * if with_w { 3 } else { 1 }, b_bar.len()),
    "b_bar holds the tile's bar"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_b_adjoint(
    gpu: &GpuResources,
    (parity, with_w): (i32, bool),
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (begin, width): (usize, usize),
    b_bar: &impl DeviceSlice<f64>,
    c_bar: &mut impl DeviceSliceMut<f64>,
    phi_tilde_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let c_bar = write_address(c_bar);
    let phi_tilde_bar = write_address(phi_tilde_bar);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_b_adjoint's contracts"
    )]
    let (n, begin, width) = (n as i32, begin as i32, width as i32);
    // SAFETY: `c_bar` holds the vector, `phi_tilde_bar` its Φ̃'s bar and
    // `b_bar` the tile's (the contracts); each table holds its count's
    // lists, and the kernel skips a link outside its set or the n orbitals,
    // so no index passes those counts. The two targets have no other user
    // until the work enqueued here finishes, so they are apart from each
    // other and from what the kernel reads, and it adds to them by atomics
    // alone.
    let launch = || unsafe {
        fb_ci_rdm3_gather_b_adjoint(
            gpu.stream().raw(),
            parity,
            with_w,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            begin,
            width,
            b_bar.as_ptr(),
            c_bar,
            phi_tilde_bar,
        )
    };
    launch_status("fb_ci_rdm3_gather_b_adjoint", launch)
}

/// [`gather_l2`] transposed over columns `[begin, begin + width)`:
/// `l2_bar`, the bar on the tile's L2 in its layout, added onto `phi_bar`,
/// Φ's bar in its layout, by fp64 atomics (`fb_ci_rdm3_gather_l2_adjoint`).
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (columns past the vector's, a fold
/// over two sets of different counts); a fault inside the kernel surfaces
/// at the next sync.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(begin.checked_add(width)),
    "the columns' end fits a 32-bit index"
)]
#[requires(
    le!(alpha.strings().len() * n * n, index.0.len())
        && le!(beta.strings().len() * n * n, index.1.len()),
    "the indices hold the sets'"
)]
#[requires(
    le!(rows(parity != 0, alpha, beta) * n * n, phi_bar.len()),
    "phi_bar holds Φ's bar"
)]
#[requires(
    le!(width * l2_rows(n, wedge), l2_bar.len()),
    "l2_bar holds the tile's bar"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_l2_adjoint(
    gpu: &GpuResources,
    (parity, wedge): (i32, bool),
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (begin, width): (usize, usize),
    index: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    l2_bar: &impl DeviceSlice<f64>,
    phi_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let phi_bar = write_address(phi_bar);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_l2_adjoint's contracts"
    )]
    let (n, begin, width) = (n as i32, begin as i32, width as i32);
    // SAFETY: the indices hold the sets' entries, `phi_bar` the vector's
    // Φ's bar and `l2_bar` the tile's (the contracts); an entry naming no
    // string of its set is none, so no index passes the counts. `phi_bar`
    // has no other user until the work enqueued here finishes, so it is
    // apart from what the kernel reads, and it adds to it by atomics alone.
    let launch = || unsafe {
        fb_ci_rdm3_gather_l2_adjoint(
            gpu.stream().raw(),
            parity,
            wedge,
            n,
            string_count(alpha),
            string_count(beta),
            index.0.as_ptr(),
            index.1.as_ptr(),
            begin,
            width,
            l2_bar.as_ptr(),
            phi_bar,
        )
    };
    launch_status("fb_ci_rdm3_gather_l2_adjoint", launch)
}

/// [`rebuild`] transposed: from `x_bar`, `n⁶`, the bar on tensor `block`
/// of Out (of `tensors`) into `out_bar`, that tensor's rows overwritten and
/// the others' untouched, and on `y` into `y_bar`, `n⁴`, overwritten
/// (`fb_ci_rdm3_rebuild_adjoint`). Enqueue-only.
///
/// # Errors
/// The first failing launch's, or its refusal (a block past the tensors,
/// other than one or three tensors).
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    le!(n.pow(6), x_bar.len())
        && le!(tensors * n * n * wedge_rows(n), out_bar.len())
        && le!(n.pow(4), y_bar.len()),
    "x_bar holds n⁶, out_bar its tensors and y_bar n⁴"
)]
#[requires(
    fits_i32!(tensors) && fits_i32!(block),
    "the tensors and the block fit a 32-bit count"
)]
#[track_caller]
pub(crate) fn rebuild_adjoint(
    gpu: &GpuResources,
    n: usize,
    (tensors, block): (usize, usize),
    x_bar: &impl DeviceSlice<f64>,
    out_bar: &mut impl DeviceSliceMut<f64>,
    y_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let (out_bar, y_bar) = (write_address(out_bar), write_address(y_bar));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "rebuild_adjoint's contracts"
    )]
    let (n, tensors, block) = (n as i32, tensors as i32, block as i32);
    // SAFETY: `x_bar` holds n⁶ doubles, `out_bar` its tensors and `y_bar`
    // n⁴ (the contracts), and the kernel refuses a block past the tensors.
    // The two written have no other user until the work enqueued here
    // finishes, so they are apart from each other and from `x_bar`.
    let launch = || unsafe {
        fb_ci_rdm3_rebuild_adjoint(
            gpu.stream().raw(),
            n,
            tensors,
            block,
            x_bar.as_ptr(),
            out_bar,
            y_bar,
        )
    };
    launch_status("fb_ci_rdm3_rebuild_adjoint", launch)
}

/// [`traced_dm2`] transposed over a ket of `electrons` electrons: from
/// `dm2_bar`, `n⁴`, the trace's bar added onto Out's tensor 0 (of
/// `tensors`) in `out_bar`, and the commutator's onto dm1's into `dm1_bar`,
/// `n²`, overwritten (`fb_ci_rdm3_traced_dm2_adjoint`). Enqueue-only.
///
/// # Errors
/// The first failing launch's, or its refusal (other than one or three
/// tensors).
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(electrons) && fits_i32!(tensors),
    "the electrons and the tensors fit a 32-bit count"
)]
#[requires(
    le!(n.pow(4), dm2_bar.len())
        && le!(tensors * n * n * wedge_rows(n), out_bar.len())
        && le!(n * n, dm1_bar.len()),
    "dm2_bar holds n⁴, out_bar its tensors and dm1_bar n²"
)]
#[track_caller]
pub(crate) fn traced_dm2_adjoint(
    gpu: &GpuResources,
    n: usize,
    (electrons, tensors): (usize, usize),
    dm2_bar: &impl DeviceSlice<f64>,
    out_bar: &mut impl DeviceSliceMut<f64>,
    dm1_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let (out_bar, dm1_bar) = (write_address(out_bar), write_address(dm1_bar));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "traced_dm2_adjoint's contracts"
    )]
    let (n, electrons, tensors) = (n as i32, electrons as i32, tensors as i32);
    // SAFETY: `dm2_bar` holds n⁴ doubles, `out_bar` its tensors and
    // `dm1_bar` n² (the contracts). The two written have no other user
    // until the work enqueued here finishes, so they are apart from each
    // other and from `dm2_bar`.
    let launch = || unsafe {
        fb_ci_rdm3_traced_dm2_adjoint(
            gpu.stream().raw(),
            n,
            electrons,
            tensors,
            dm2_bar.as_ptr(),
            out_bar,
            dm1_bar,
        )
    };
    launch_status("fb_ci_rdm3_traced_dm2_adjoint", launch)
}

/// The bar `dm1_bar`, `n²`, of `dm1[pq] = ⟨bra|E_pq|ket⟩` carried onto a
/// vector: `y += Σ_pq dm1_bar[pq] E_pq v`, or with `transpose`
/// `dm1_bar[qp]`, over every determinant of the full layout, by fp64
/// atomics (`fb_ci_rdm3_dm1_adjoint`): `v` the ket gives the bra's bar and,
/// transposed, `v` the bra the ket's. Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(fits_i32!(rows(false, alpha, beta)), "the determinants fit a 32-bit index")]
#[requires(
    le!(rows(false, alpha, beta), v.len()) && le!(rows(false, alpha, beta), y.len()),
    "v and y hold the vector"
)]
#[requires(le!(n * n, dm1_bar.len()), "dm1_bar holds n²")]
#[track_caller]
pub(crate) fn dm1_adjoint(
    gpu: &GpuResources,
    transpose: bool,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    dm1_bar: &impl DeviceSlice<f64>,
    v: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let y = write_address(y);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "dm1_adjoint's contracts"
    )]
    let n = n as i32;
    // SAFETY: `v` and `y` hold the vector over the two sets' counts and
    // `dm1_bar` n² doubles (the contracts); each table holds its count's
    // lists, and the kernel skips a link outside its set or the n orbitals,
    // so no index passes those counts. `y` has no other user until the work
    // enqueued here finishes, so it is apart from what it reads, and the
    // kernel adds to it by atomics alone.
    let launch = || unsafe {
        fb_ci_rdm3_dm1_adjoint(
            gpu.stream().raw(),
            transpose,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            dm1_bar.as_ptr(),
            v.as_ptr(),
            y,
        )
    };
    launch_status("fb_ci_rdm3_dm1_adjoint", launch)
}
