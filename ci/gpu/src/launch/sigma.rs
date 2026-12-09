//! The sigma family's launches (`ci/kernels/sigma/sigma.h`): the two
//! gathers, the diagonal, the 1-RDM's unpacking, and the symmetric layout's
//! [`pack`] and [`unpack`]. Each kernel skips a link outside its set or the
//! orbitals, so what a launch trusts is the lengths of the slices it is
//! handed against the counts it is given, which its contracts check.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use crate::strings::DeviceStringSet;
use crate::{
    fb_ci_diagonal, fb_ci_gather_d, fb_ci_pack, fb_ci_sigma_from_g, fb_ci_unpack, fb_ci_unpack_rdm1,
};

/// The most orbitals a string's `u64` spans, and so a sigma.
pub(crate) const MAX_ORBITALS: usize = 64;

/// `n (n + 1) / 2`, the packed orbital pairs of n orbitals.
pub(crate) fn pairs(n: usize) -> usize {
    n * (n + 1) / 2
}

/// The rows of a vector over `alpha` and `beta`: every determinant, or with
/// `symmetric` the triangle's `m (m + 1) / 2` of `alpha`'s `m` strings.
pub(crate) fn rows(symmetric: bool, alpha: &DeviceStringSet, beta: &DeviceStringSet) -> usize {
    let m = alpha.strings().len();
    if symmetric {
        m * (m + 1) / 2
    } else {
        m * beta.strings().len()
    }
}

/// A set's links a string: its lists' words over its strings.
pub(crate) fn per(set: &DeviceStringSet) -> i32 {
    // A list's length is at most 64 · 65, and a set holds a string.
    (set.replacements().len() / set.strings().len().max(1)) as i32
}

/// `D` of rows `[row_begin, row_begin + rows)` of `c`, packed over the
/// orbital pairs and added into `d`, `rows × pairs(n)` at leading
/// dimension `rows` (`fb_ci_gather_d`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts, rows past the vector's); a fault inside the kernel
/// surfaces at the next sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(row_begin.checked_add(row_count)),
    "the rows' end fits a 32-bit index"
)]
#[requires(le!(rows(symmetric, alpha, beta), c.len()), "c holds the vector")]
#[requires(le!(row_count * pairs(n), d.len()), "d holds the rows' D")]
#[allow(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_d(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    symmetric: bool,
    (row_begin, row_count): (usize, usize),
    scale_off_diagonal: bool,
    c: &impl DeviceSlice<f64>,
    d: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let d = write_address(d);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    // SAFETY: `c` holds the vector's rows over the two sets' counts and `d`
    // the rows' D (the contracts); each table holds its count's lists, and
    // the kernel skips a link outside its set or the n orbitals, so no
    // index passes those counts. `d` has no other user until the work
    // enqueued here finishes (DeviceSliceMut's promise), so it is apart
    // from what it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_ci_gather_d(
            gpu.stream().raw(),
            symmetric,
            n as i32,
            alpha.strings().len() as i32,
            beta.strings().len() as i32,
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            row_begin as i32,
            row_count as i32,
            scale_off_diagonal,
            c.as_ptr(),
            d,
        )
    };
    launch_status("fb_ci_gather_d", launch)
}

/// σ of every row of `c` from `g`, `rows × (pairs(n) + 1)` at leading
/// dimension `rows`, into `sigma` (`fb_ci_sigma_from_g`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts); a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(fits_i32!(rows(symmetric, alpha, beta)), "the rows fit a 32-bit index")]
#[requires(
    le!(rows(symmetric, alpha, beta), c.len()) && le!(rows(symmetric, alpha, beta), sigma.len()),
    "c and sigma hold the vector"
)]
#[requires(
    le!(rows(symmetric, alpha, beta) * (pairs(n) + 1), g.len()),
    "g holds every row's G"
)]
#[allow(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn sigma_from_g(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    symmetric: bool,
    e_core: f64,
    c: &impl DeviceSlice<f64>,
    g: &impl DeviceSlice<f64>,
    sigma: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let sigma = write_address(sigma);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    // SAFETY: `c`, `sigma` and `g` hold the vector's rows over the two
    // sets' counts (the contracts); the tables and the links are as in
    // `gather_d`. `sigma` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_sigma_from_g(
            gpu.stream().raw(),
            symmetric,
            n as i32,
            alpha.strings().len() as i32,
            beta.strings().len() as i32,
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            e_core,
            c.as_ptr(),
            g.as_ptr(),
            sigma,
        )
    };
    launch_status("fb_ci_sigma_from_g", launch)
}

/// diag(H) of every determinant over `alpha` and `beta` into `diagonal`,
/// from `terms`, `n + 2 n²` doubles (`fb_ci_diagonal`). Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(le!(n + 2 * n * n, terms.len()), "terms holds h_ii, (ii|jj) and (ij|ji)")]
#[requires(le!(rows(false, alpha, beta), diagonal.len()), "diagonal holds every determinant")]
#[track_caller]
pub(crate) fn diagonal(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    e_core: f64,
    terms: &impl DeviceSlice<f64>,
    diagonal: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let diagonal = write_address(diagonal);
    let (strings_a, strings_b) = (alpha.strings(), beta.strings());
    // SAFETY: `terms` holds n + 2 n² doubles and `diagonal` every
    // determinant of the two sets' counts, each set's strings its count's
    // words (the contracts); `diagonal` has no other user until the work
    // enqueued here finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_diagonal(
            gpu.stream().raw(),
            n as i32,
            strings_a.len() as i32,
            strings_b.len() as i32,
            strings_a.as_ptr(),
            strings_b.as_ptr(),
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
    le!(pairs(n), packed.len()) && le!(n * n, gamma.len()),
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
    // SAFETY: `packed` holds the n (n + 1) / 2 pairs and `gamma` n²
    // doubles (the contracts); `gamma` has no other user until the work
    // enqueued here finishes, so it is apart from `packed`.
    let launch =
        || unsafe { fb_ci_unpack_rdm1(gpu.stream().raw(), n as i32, packed.as_ptr(), gamma) };
    launch_status("fb_ci_unpack_rdm1", launch)
}

/// The `k` symmetric-layout vectors `x`, `m (m + 1) / 2` each over one set
/// of `n_strings = m` strings, unpacked into the `k` full-layout ones `y`,
/// `m²` each, on `gpu`'s stream: element `(a, b)` of `y` is `x`'s triangle
/// element of `(max, min)`, divided by √2 off the diagonal. Both blocks are
/// columns side by side. The library's [`fb_ci_unpack`]. Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n_strings), "a string")]
#[requires(fits_i32!(n_strings) && fits_i32!(k), "the counts fit a 32-bit index")]
#[requires(le!(k * (n_strings * (n_strings + 1) / 2), x.len()), "x holds the k packed vectors")]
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
    // SAFETY: `x` holds the k packed and `y` the k full vectors (the
    // contracts); `y` has no other user until the work enqueued here
    // finishes, so it is apart from `x`.
    let launch = || unsafe {
        fb_ci_unpack(
            gpu.stream().raw(),
            n_strings as i32,
            k as i32,
            x.as_ptr(),
            y,
        )
    };
    launch_status("fb_ci_unpack", launch)
}

/// The `k` full-layout vectors `x`, `m²` each over one set of
/// `n_strings = m` strings, packed into the `k` symmetric-layout ones `y`,
/// `m (m + 1) / 2` each, on `gpu`'s stream: element `(a, b)`, `a > b`, of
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
#[requires(le!(k * (n_strings * (n_strings + 1) / 2), y.len()), "y holds the k packed vectors")]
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
    // SAFETY: `x` holds the k full and `y` the k packed vectors (the
    // contracts); `y` has no other user until the work enqueued here
    // finishes, so it is apart from `x`.
    let launch = || unsafe {
        fb_ci_pack(
            gpu.stream().raw(),
            n_strings as i32,
            k as i32,
            x.as_ptr(),
            y,
        )
    };
    launch_status("fb_ci_pack", launch)
}
