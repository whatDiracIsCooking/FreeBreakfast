//! The rdm family's launches (`ci/kernels/rdm/rdm.h`): the gather of D over
//! the unpacked orbital pairs and Γ's assembly. The gather skips a link
//! outside its set or the orbitals, so what a launch trusts is the lengths
//! of the slices it is handed against the counts it is given, which its
//! contracts check.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use super::sigma::{MAX_ORBITALS, per, rows};
use crate::strings::DeviceStringSet;
use crate::{fb_ci_rdm_assemble, fb_ci_rdm_gather_d};

/// `D` of rows `[row_begin, row_begin + row_count)` of `c`, column
/// `p n + q` of row K `⟨c|E_pq|K⟩`, added into `d`, `row_count × n²` at
/// leading dimension `row_count` (`fb_ci_rdm_gather_d`). In the symmetric
/// layout each off-diagonal row is scaled by √2. Enqueue-only.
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
#[requires(le!(row_count * n * n, d.len()), "d holds the rows' D")]
#[track_caller]
pub(crate) fn gather_pairs(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    symmetric: bool,
    (row_begin, row_count): (usize, usize),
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
        fb_ci_rdm_gather_d(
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
    // SAFETY: `m` and `gamma2` hold n⁴ doubles and `gamma` n² (the
    // contracts); `gamma2` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm_assemble(
            gpu.stream().raw(),
            n as i32,
            m.as_ptr(),
            gamma.as_ptr(),
            gamma2,
        )
    };
    launch_status("fb_ci_rdm_assemble", launch)
}
