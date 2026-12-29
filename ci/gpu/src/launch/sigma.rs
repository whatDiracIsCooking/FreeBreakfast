//! The sigma family's launches (`ci/kernels/sigma/sigma.h`): the two
//! gathers, the diagonal, the 1-RDM's unpacking, and the symmetric layout's
//! [`pack`] and [`unpack`]. Each kernel skips a link outside its set or the
//! orbitals, and over a restricted space a target or a row its tables do not
//! place, so what a launch trusts is the lengths of the slices it is handed
//! against the counts it is given, which its contracts check.
//!
//! A launch over a restricted space names which of the α copy's two spaces
//! ([`DeviceStringSet::upload_space`]) its rows and the vector it reads are
//! over, 0 the space and 1 the extended space; `None` is the plain layout.
//!
//! A string block ([`gather_d_strings`], [`sigma_from_g_strings`]) is strings
//! `[first, first + count)` of one spin, the β with `beta_major` and else
//! the α, against every string of the other: `count` times the other's
//! count rows, the major string slowest.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::primitives::triangle_len;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use crate::strings::DeviceStringSet;
use crate::{
    fb_ci_diagonal, fb_ci_gather_d, fb_ci_gather_d_strings, fb_ci_pack, fb_ci_sigma_from_g,
    fb_ci_sigma_from_g_strings, fb_ci_space, fb_ci_unpack, fb_ci_unpack_rdm1,
};

/// The most orbitals a string's `u64` spans, and so a sigma.
pub(crate) const MAX_ORBITALS: usize = 64;

/// The rows of a vector over `alpha` and `beta`: every determinant, or with
/// `symmetric` the triangle's `m (m + 1) / 2` of `alpha`'s `m` strings.
pub(crate) fn rows(symmetric: bool, alpha: &DeviceStringSet, beta: &DeviceStringSet) -> usize {
    let m = alpha.strings().len();
    if symmetric {
        triangle_len(m)
    } else {
        m * beta.strings().len()
    }
}

/// The rows of a vector over `alpha` and `beta` in a launch over space
/// `over` of `alpha`'s tables (0 the space, 1 the extended space), or
/// [`rows`] for `None`; `usize::MAX`, which no slice holds, when `alpha`
/// carries no space's tables.
pub(crate) fn rows_over(
    symmetric: bool,
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    over: Option<usize>,
) -> usize {
    match over {
        None => rows(symmetric, alpha, beta),
        Some(k) => alpha.dimensions().map_or(usize::MAX, |d| d[k]),
    }
}

/// The tables of a launch whose rows are over space `rows` of `alpha`'s
/// and whose vector is over space `read`, or a null pointer's for the
/// plain layout.
fn tables(
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    space: Option<(usize, usize)>,
) -> Option<fb_ci_space> {
    space.and_then(|(rows, read)| alpha.space(beta, rows, read))
}

/// A set's links a string: its lists' words over its strings.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "a list is N (n − N + 1) links, and StringSet::restricted refuses more than 64 orbitals"
)]
pub(crate) fn per(set: &DeviceStringSet) -> i32 {
    (set.replacements().len() / set.strings().len().max(1)) as i32
}

/// A set's strings, as a launch counts them.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "StringSet::restricted refuses a count an int32_t does not hold"
)]
pub(crate) fn string_count(set: &DeviceStringSet) -> i32 {
    set.strings().len() as i32
}

/// `D` of rows `[row_begin, row_begin + rows)` of the rows' space, from
/// `c` over the read space (`space`, the module's; `None` both the plain
/// layout), packed over the orbital pairs and added into `d`,
/// `rows × triangle_len(n)` at leading dimension `rows` (`fb_ci_gather_d`).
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
#[requires(le!(row_count * triangle_len(n), d.len()), "d holds the rows' D")]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_d(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    symmetric: bool,
    space: Option<(usize, usize)>,
    (row_begin, row_count): (usize, usize),
    scale_off_diagonal: bool,
    c: &impl DeviceSlice<f64>,
    d: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let d = write_address(d);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    let tables = tables(alpha, beta, space);
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_d's contracts"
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
        fb_ci_gather_d(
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
            scale_off_diagonal,
            c.as_ptr(),
            d,
        )
    };
    launch_status("fb_ci_gather_d", launch)
}

/// σ of every row of `c` from `g`, `rows × (triangle_len(n) + 1)` at leading
/// dimension `rows`, into `sigma` (`fb_ci_sigma_from_g`); over a space
/// (`space`, the module's) σ's rows are the rows' space's and `g`'s the
/// read space's. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts or over a space); a fault inside the kernel
/// surfaces at the next sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(rows_over(symmetric, alpha, beta, space.map(|s| s.0))),
    "the rows fit a 32-bit index"
)]
#[requires(
    le!(rows_over(symmetric, alpha, beta, space.map(|s| s.0)), c.len())
        && le!(rows_over(symmetric, alpha, beta, space.map(|s| s.0)), sigma.len()),
    "c and sigma hold the vector"
)]
#[requires(
    le!(rows_over(symmetric, alpha, beta, space.map(|s| s.1)) * (triangle_len(n) + 1), g.len()),
    "g holds every row's G"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn sigma_from_g(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    symmetric: bool,
    space: Option<(usize, usize)>,
    e_core: f64,
    c: &impl DeviceSlice<f64>,
    g: &impl DeviceSlice<f64>,
    sigma: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let sigma = write_address(sigma);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    let tables = tables(alpha, beta, space);
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "sigma_from_g's contracts"
    )]
    let n = n as i32;
    // SAFETY: `c`, `sigma` and `g` hold the vector's rows over the two
    // sets' counts, or over the spaces' dimensions (the contracts); the
    // tables and the links are as in `gather_d`. `sigma` has no other user
    // until the work enqueued here finishes, so it is apart from what it
    // reads.
    let launch = || unsafe {
        fb_ci_sigma_from_g(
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
            e_core,
            c.as_ptr(),
            g.as_ptr(),
            sigma,
        )
    };
    launch_status("fb_ci_sigma_from_g", launch)
}

/// The rows of a string block of `count` strings of the β set with
/// `beta_major`, else of the α, against every string of the other.
pub(crate) fn block_rows(
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    beta_major: bool,
    count: usize,
) -> usize {
    let minor = if beta_major { alpha } else { beta };
    count * minor.strings().len()
}

/// `D` of rows `[row_begin, row_begin + rows)` of the string block
/// `(first, count)` (the module's), from `c` over the plain layout, packed
/// over the orbital pairs and added into `d`, `rows × triangle_len(n)` at leading
/// dimension `rows` (`fb_ci_gather_d_strings`). In the symmetric layout a
/// block row is a determinant of the unpacked vector and D is unscaled.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a block past its spin's strings,
/// rows past the block's, a symmetric layout over two sets of different
/// counts or by β blocks); a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(first.checked_add(count)) && fits_i32!(row_begin.checked_add(row_count)),
    "the block's and the rows' ends fit a 32-bit index"
)]
#[requires(le!(rows(symmetric, alpha, beta), c.len()), "c holds the vector")]
#[requires(le!(row_count * triangle_len(n), d.len()), "d holds the rows' D")]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_d_strings(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (symmetric, beta_major): (bool, bool),
    (first, count): (usize, usize),
    (row_begin, row_count): (usize, usize),
    c: &impl DeviceSlice<f64>,
    d: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let d = write_address(d);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_d_strings's contracts"
    )]
    let (n, first, count, row_begin, row_count) = (
        n as i32,
        first as i32,
        count as i32,
        row_begin as i32,
        row_count as i32,
    );
    // SAFETY: `c` holds the vector's rows over the two sets' counts and
    // `d` the rows' D (the contracts); the kernel refuses a block or rows
    // past the sets' counts, and skips a link outside its set or the n
    // orbitals, so no index passes those counts. `d` has no other user
    // until the work enqueued here finishes (DeviceSliceMut's promise), so
    // it is apart from what it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_ci_gather_d_strings(
            gpu.stream().raw(),
            symmetric,
            beta_major,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            first,
            count,
            row_begin,
            row_count,
            c.as_ptr(),
            d,
        )
    };
    launch_status("fb_ci_gather_d_strings", launch)
}

/// Add to `sigma` what the G of the string block `(first, count)` (the
/// module's) serves, `g` its rows `× (triangle_len(n) + 1)` at leading dimension
/// its rows (`fb_ci_sigma_from_g_strings`): `sigma` zero before the first
/// block, σ of `c` once every block of the layout's passes has added.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (as [`gather_d_strings`]'s); a fault
/// inside the kernel surfaces at the next sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(first.checked_add(count)) && fits_i32!(rows(symmetric, alpha, beta)),
    "the block's end and the rows fit a 32-bit index"
)]
#[requires(
    le!(rows(symmetric, alpha, beta), c.len()) && le!(rows(symmetric, alpha, beta), sigma.len()),
    "c and sigma hold the vector"
)]
#[requires(
    le!(block_rows(alpha, beta, beta_major, count) * (triangle_len(n) + 1), g.len()),
    "g holds the block's G"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn sigma_from_g_strings(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (symmetric, beta_major): (bool, bool),
    (first, count): (usize, usize),
    e_core: f64,
    c: &impl DeviceSlice<f64>,
    g: &impl DeviceSlice<f64>,
    sigma: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let sigma = write_address(sigma);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "sigma_from_g_strings's contracts"
    )]
    let (n, first, count) = (n as i32, first as i32, count as i32);
    // SAFETY: `c` and `sigma` hold the vector's rows over the two sets'
    // counts and `g` the block's rows of G (the contracts); the kernel
    // refuses a block past its spin's strings, so a G row it reads, the
    // block's string less `first` times the other's count plus a string of
    // the other, is within them, and skips a link outside its set or the n
    // orbitals. `sigma` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_sigma_from_g_strings(
            gpu.stream().raw(),
            symmetric,
            beta_major,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            first,
            count,
            e_core,
            c.as_ptr(),
            g.as_ptr(),
            sigma,
        )
    };
    launch_status("fb_ci_sigma_from_g_strings", launch)
}

/// diag(H) of every determinant over `alpha` and `beta`, or of the
/// space's (`space`, 0 alone), into `diagonal`, from `terms`, `n + 2 n²`
/// doubles (`fb_ci_diagonal`). Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(le!(n + 2 * n * n, terms.len()), "terms holds h_ii, (ii|jj) and (ij|ji)")]
#[requires(
    le!(rows_over(false, alpha, beta, space), diagonal.len()),
    "diagonal holds every determinant"
)]
#[track_caller]
pub(crate) fn diagonal(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    space: Option<usize>,
    e_core: f64,
    terms: &impl DeviceSlice<f64>,
    diagonal: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let diagonal = write_address(diagonal);
    let (strings_a, strings_b) = (alpha.strings(), beta.strings());
    let tables = tables(alpha, beta, space.map(|k| (k, k)));
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "diagonal's contracts"
    )]
    let n = n as i32;
    // SAFETY: `terms` holds n + 2 n² doubles and `diagonal` every
    // determinant of the two sets' counts, or of the space's dimension,
    // each set's strings its count's words (the contracts), and the kernel
    // skips a row the space's tables do not place among them; `diagonal`
    // has no other user until the work enqueued here finishes, so it is
    // apart from what it reads.
    let launch = || unsafe {
        fb_ci_diagonal(
            gpu.stream().raw(),
            n,
            string_count(alpha),
            string_count(beta),
            strings_a.as_ptr(),
            strings_b.as_ptr(),
            at,
            e_core,
            terms.as_ptr(),
            diagonal,
        )
    };
    launch_status("fb_ci_diagonal", launch)
}

/// γ, `n × n`, from its packed sums (`fb_ci_unpack_rdm1`). Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    le!(triangle_len(n), packed.len()) && le!(n * n, gamma.len()),
    "packed holds the pairs and gamma n²"
)]
#[track_caller]
pub(crate) fn unpack_rdm1(
    gpu: &GpuResources,
    n: usize,
    packed: &impl DeviceSlice<f64>,
    gamma: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let gamma = write_address(gamma);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "unpack_rdm1's contracts"
    )]
    let n = n as i32;
    // SAFETY: `packed` holds the n (n + 1) / 2 pairs and `gamma` n²
    // doubles (the contracts); `gamma` has no other user until the work
    // enqueued here finishes, so it is apart from `packed`.
    let launch = || unsafe { fb_ci_unpack_rdm1(gpu.stream().raw(), n, packed.as_ptr(), gamma) };
    launch_status("fb_ci_unpack_rdm1", launch)
}

/// The `k` symmetric-layout vectors `x`, `m (m + 1) / 2` each over one set
/// of `n_strings = m` strings, unpacked into the `k` full-layout ones `y`,
/// `m²` each, on `gpu`'s stream.
///
/// Element `(a, b)` of `y` is `x`'s triangle
/// element of `(max, min)`, divided by √2 off the diagonal. Both blocks are
/// columns side by side. The library's [`fb_ci_unpack`]. Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n_strings), "a string")]
#[requires(fits_i32!(n_strings) && fits_i32!(k), "the counts fit a 32-bit index")]
#[requires(le!(k * triangle_len(n_strings), x.len()), "x holds the k packed vectors")]
#[requires(le!(k * n_strings * n_strings, y.len()), "y holds the k full vectors")]
#[track_caller]
pub fn unpack(
    gpu: &GpuResources,
    n_strings: usize,
    k: usize,
    x: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let y = write_address(y);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "unpack's contracts"
    )]
    let (n_strings, k) = (n_strings as i32, k as i32);
    // SAFETY: `x` holds the k packed and `y` the k full vectors (the
    // contracts); `y` has no other user until the work enqueued here
    // finishes, so it is apart from `x`.
    let launch = || unsafe { fb_ci_unpack(gpu.stream().raw(), n_strings, k, x.as_ptr(), y) };
    launch_status("fb_ci_unpack", launch)
}

/// The `k` full-layout vectors `x`, `m²` each over one set of
/// `n_strings = m` strings, packed into the `k` symmetric-layout ones `y`,
/// `m (m + 1) / 2` each, on `gpu`'s stream.
///
/// Element `(a, b)`, `a > b`, of
/// `y` is `(x(a, b) + x(b, a)) / √2`, and `(a, a)` is `x(a, a)`. [`unpack`]'s
/// inverse on vectors symmetric under the swap of the two strings, and its
/// adjoint, so any `x` goes to the packing of its symmetric part. The
/// library's [`fb_ci_pack`]. Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n_strings), "a string")]
#[requires(fits_i32!(n_strings) && fits_i32!(k), "the counts fit a 32-bit index")]
#[requires(le!(k * n_strings * n_strings, x.len()), "x holds the k full vectors")]
#[requires(le!(k * triangle_len(n_strings), y.len()), "y holds the k packed vectors")]
#[track_caller]
pub fn pack(
    gpu: &GpuResources,
    n_strings: usize,
    k: usize,
    x: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let y = write_address(y);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "pack's contracts"
    )]
    let (n_strings, k) = (n_strings as i32, k as i32);
    // SAFETY: `x` holds the k full and `y` the k packed vectors (the
    // contracts); `y` has no other user until the work enqueued here
    // finishes, so it is apart from `x`.
    let launch = || unsafe { fb_ci_pack(gpu.stream().raw(), n_strings, k, x.as_ptr(), y) };
    launch_status("fb_ci_pack", launch)
}
