//! The rdm family's transposes, the launches the 3-RDM's adjoints run
//! (`ci/kernels/rdm/rdm.h`), each checked as its forward is.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use super::{
    MAX_ORBITALS, ONE_HOP_MAX_ORBITALS, PairIndex, Span, l2_rows, per, rows, string_count,
    wedge_rows,
};
use crate::strings::DeviceStringSet;
use crate::{
    fb_ci_rdm3_dm1_adjoint, fb_ci_rdm3_eri_adjoint, fb_ci_rdm3_fdm2_adjoint,
    fb_ci_rdm3_gather_adjoint, fb_ci_rdm3_gather_b_adjoint, fb_ci_rdm3_gather_l2_adjoint,
    fb_ci_rdm3_gather_phi_adjoint, fb_ci_rdm3_mirror, fb_ci_rdm3_rebuild_adjoint,
    fb_ci_rdm3_traced_dm2_adjoint,
};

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
    fdm2_ca_bar: &impl DeviceSlice<f64>,
    fdm2_ac_bar: &impl DeviceSlice<f64>,
    dm3_bar: &impl DeviceSlice<f64>,
    dm3_total_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let dm3_total_bar = write_address(dm3_total_bar, gpu.stream());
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
            eri.as_ptr().on(gpu.stream()),
            fdm2_ca_bar.as_ptr().on(gpu.stream()),
            fdm2_ac_bar.as_ptr().on(gpu.stream()),
            dm3_bar.as_ptr().on(gpu.stream()),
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
    fdm2_ca_bar: &impl DeviceSlice<f64>,
    fdm2_ac_bar: &impl DeviceSlice<f64>,
    consume_bar: &impl DeviceSlice<f64>,
    eri_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let eri_bar = write_address(eri_bar, gpu.stream());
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
            dm3.as_ptr().on(gpu.stream()),
            fdm2_ca_bar.as_ptr().on(gpu.stream()),
            fdm2_ac_bar.as_ptr().on(gpu.stream()),
            consume_bar.as_ptr().on(gpu.stream()),
            eri_bar,
        )
    };
    launch_status("fb_ci_rdm3_eri_adjoint", launch)
}

/// [`gather_r_l2`] transposed: from `r_bar`, `n² × count`, and `l2_bar`,
/// [`wedge_rows`]` × count`, the bars on the R and L2 of `span`'s
/// determinants `[begin, begin + count)` in its layout, `r_bar` added into
/// `r_y` and `l2_bar` into `l2_y`, or into `r_y` too when `l2_y` is `None`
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
#[requires(le!(1, span.n) && le!(span.n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(span.begin.checked_add(span.count)),
    "the determinants' end fits a 32-bit index"
)]
#[requires(
    le!(rows(false, span.alpha, span.beta), r_y.len())
        && le!(rows(false, span.alpha, span.beta), l2_y.as_ref().map_or(usize::MAX, |y| y.len())),
    "r_y and l2_y, when given, hold the vector"
)]
#[requires(
    le!(span.count * span.n * span.n, r_bar.len()) && le!(span.count * wedge_rows(span.n), l2_bar.len()),
    "r_bar and l2_bar hold the tile's bars"
)]
#[debug_requires(span.space.is_none(), "the transposes are not over a restricted space")]
#[track_caller]
pub(crate) fn gather_adjoint<Y: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    folded: bool,
    span: &Span<'_>,
    r_bar: &impl DeviceSlice<f64>,
    l2_bar: &impl DeviceSlice<f64>,
    r_y: &mut Y,
    l2_y: Option<&mut Y>,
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
    let r_y = write_address(r_y, gpu.stream());
    let l2_y = l2_y.map_or(r_y, |y| write_address(y, gpu.stream()));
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
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            begin,
            width,
            r_bar.as_ptr().on(gpu.stream()),
            l2_bar.as_ptr().on(gpu.stream()),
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
    let y = write_address(y, gpu.stream());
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
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    phi_bar: &impl DeviceSlice<f64>,
    c_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let c_bar = write_address(c_bar, gpu.stream());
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
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            phi_bar.as_ptr().on(gpu.stream()),
            c_bar,
        )
    };
    launch_status("fb_ci_rdm3_gather_phi_adjoint", launch)
}

/// [`gather_b`] transposed over `span`'s columns `[begin, begin + count)`: `b_bar`,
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
    le!(1, span.n) && le!(span.n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    fits_i32!(span.begin.checked_add(span.count)),
    "the columns' end fits a 32-bit index"
)]
#[requires(le!(rows(false, span.alpha, span.beta), c_bar.len()), "c_bar holds the vector")]
#[requires(
    le!(rows(parity != 0, span.alpha, span.beta) * span.n * span.n, phi_tilde_bar.len()),
    "phi_tilde_bar holds Φ̃'s bar"
)]
#[requires(
    le!(span.count * span.n * span.n * if with_w { 3 } else { 1 }, b_bar.len()),
    "b_bar holds the tile's bar"
)]
#[debug_requires(span.space.is_none(), "the transposes are not over a restricted space")]
#[track_caller]
pub(crate) fn gather_b_adjoint(
    gpu: &GpuResources,
    parity: i32,
    with_w: bool,
    span: &Span<'_>,
    b_bar: &impl DeviceSlice<f64>,
    c_bar: &mut impl DeviceSliceMut<f64>,
    phi_tilde_bar: &mut impl DeviceSliceMut<f64>,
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
    let c_bar = write_address(c_bar, gpu.stream());
    let phi_tilde_bar = write_address(phi_tilde_bar, gpu.stream());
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
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            begin,
            width,
            b_bar.as_ptr().on(gpu.stream()),
            c_bar,
            phi_tilde_bar,
        )
    };
    launch_status("fb_ci_rdm3_gather_b_adjoint", launch)
}

/// [`gather_l2`] transposed over `span`'s columns `[begin, begin + count)`:
/// `l2_bar`, the bar on the tile's L2 in its layout, added onto `phi_bar`,
/// Φ's bar in its layout, by fp64 atomics (`fb_ci_rdm3_gather_l2_adjoint`).
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (columns past the vector's, a fold
/// over two sets of different counts); a fault inside the kernel surfaces
/// at the next sync.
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
    le!(rows(parity != 0, span.alpha, span.beta) * span.n * span.n, phi_bar.len()),
    "phi_bar holds Φ's bar"
)]
#[requires(
    le!(span.count * l2_rows(span.n, wedge), l2_bar.len()),
    "l2_bar holds the tile's bar"
)]
#[debug_requires(span.space.is_none(), "the transposes are not over a restricted space")]
#[track_caller]
pub(crate) fn gather_l2_adjoint(
    gpu: &GpuResources,
    parity: i32,
    wedge: bool,
    span: &Span<'_>,
    index: &PairIndex<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    l2_bar: &impl DeviceSlice<f64>,
    phi_bar: &mut impl DeviceSliceMut<f64>,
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
    let phi_bar = write_address(phi_bar, gpu.stream());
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
            index.alpha.as_ptr().on(gpu.stream()),
            index.beta.as_ptr().on(gpu.stream()),
            begin,
            width,
            l2_bar.as_ptr().on(gpu.stream()),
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
    tensors: usize,
    block: usize,
    x_bar: &impl DeviceSlice<f64>,
    out_bar: &mut impl DeviceSliceMut<f64>,
    y_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let (out_bar, y_bar) = (
        write_address(out_bar, gpu.stream()),
        write_address(y_bar, gpu.stream()),
    );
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
            x_bar.as_ptr().on(gpu.stream()),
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
    electrons: usize,
    tensors: usize,
    dm2_bar: &impl DeviceSlice<f64>,
    out_bar: &mut impl DeviceSliceMut<f64>,
    dm1_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let (out_bar, dm1_bar) = (
        write_address(out_bar, gpu.stream()),
        write_address(dm1_bar, gpu.stream()),
    );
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
            dm2_bar.as_ptr().on(gpu.stream()),
            out_bar,
            dm1_bar,
        )
    };
    launch_status("fb_ci_rdm3_traced_dm2_adjoint", launch)
}

/// The bar `dm1_bar`, `n²`, of `dm1[pq] = ⟨bra|E_pq|ket⟩` carried onto a
/// vector: `y += Σ_pq dm1_bar[pq] E_pq v`, or with `transpose`
/// `dm1_bar[qp]`, over every determinant of `span`'s sets in the full
/// layout, whatever stretch it names, by fp64
/// atomics (`fb_ci_rdm3_dm1_adjoint`): `v` the ket gives the bra's bar and,
/// transposed, `v` the bra the ket's. Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, span.n) && le!(span.n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(fits_i32!(rows(false, span.alpha, span.beta)), "the determinants fit a 32-bit index")]
#[requires(
    le!(rows(false, span.alpha, span.beta), v.len()) && le!(rows(false, span.alpha, span.beta), y.len()),
    "v and y hold the vector"
)]
#[requires(le!(span.n * span.n, dm1_bar.len()), "dm1_bar holds n²")]
#[track_caller]
pub(crate) fn dm1_adjoint(
    gpu: &GpuResources,
    transpose: bool,
    span: &Span<'_>,
    dm1_bar: &impl DeviceSlice<f64>,
    v: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Span { n, alpha, beta, .. } = *span;
    let _current = ScopedDevice::new(gpu.physical());
    let y = write_address(y, gpu.stream());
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
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            dm1_bar.as_ptr().on(gpu.stream()),
            v.as_ptr().on(gpu.stream()),
            y,
        )
    };
    launch_status("fb_ci_rdm3_dm1_adjoint", launch)
}
