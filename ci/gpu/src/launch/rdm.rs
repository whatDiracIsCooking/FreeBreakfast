//! The rdm family's launches (`ci/kernels/rdm/rdm.h`): the gather of D over
//! the unpacked orbital pairs and Γ's assembly; and the 3-RDM's gather of R
//! and L2, the consume's copy of (tu|vw), fdm2 and the wedge, and their
//! transposes for the adjoints. Each gather
//! skips a link outside its set or the orbitals, so what a launch trusts is
//! the lengths of the slices it is handed against the counts it is given,
//! which its contracts check.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, PartMut, ScopedDevice, launch_status, write_address,
};

use super::sigma::{MAX_ORBITALS, per, rows};
use crate::strings::DeviceStringSet;
use crate::{
    fb_ci_rdm_assemble, fb_ci_rdm_gather_d, fb_ci_rdm3_consume_eri, fb_ci_rdm3_eri_adjoint,
    fb_ci_rdm3_fdm2, fb_ci_rdm3_fdm2_adjoint, fb_ci_rdm3_fold_pack, fb_ci_rdm3_gather,
    fb_ci_rdm3_gather_adjoint, fb_ci_rdm3_gather_b, fb_ci_rdm3_gather_l2, fb_ci_rdm3_gather_phi,
    fb_ci_rdm3_pair_index, fb_ci_rdm3_scatter, fb_ci_rdm3_wedge, fb_ci_rdm3_wedge_adjoint,
};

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

/// R and L2 of determinants `[begin, begin + width)` between the
/// full-layout vectors `bra` ⟨I| and `ket` |J⟩: `R[tu, K] = ⟨K|E_tu|J⟩` into
/// `r`, `n² × width`, and `L2[pqrs, K] = ⟨I|E_pq E_rs|K⟩` into `l2`,
/// `n⁴ × width`, both row-major and overwritten (`fb_ci_rdm3_gather`). One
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
    le!(width * n * n, r.len()) && le!(width * n.pow(4), l2.len()),
    "r and l2 hold the tile's R and L2"
)]
#[allow(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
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
            n as i32,
            alpha.strings().len() as i32,
            beta.strings().len() as i32,
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            begin as i32,
            width as i32,
            bra.as_ptr(),
            ket.as_ptr(),
            r,
            l2,
        )
    };
    launch_status("fb_ci_rdm3_gather", launch)
}

/// The full-layout vector `c`, `m²` over one set of `m` strings for both
/// spins, packed onto its triangle into `packed`, `m (m + 1) / 2`: element
/// `(a, b)`, `a ≥ b`, is `c(a, b)` as stored, times √2 off the diagonal
/// (`fb_ci_rdm3_fold_pack`), the other vector of a folded
/// [`gather_r_l2`]'s gemvs. Enqueue-only.
///
/// # Errors
/// The launch's failure.
#[requires(le!(1, m) && fits_i32!(m), "a string, its count a 32-bit index")]
#[requires(
    le!(m * m, c.len()) && le!(m * (m + 1) / 2, packed.len()),
    "c holds the vector and packed its triangle"
)]
#[track_caller]
pub(crate) fn fold_pack(
    gpu: &GpuResources,
    m: usize,
    c: &impl DeviceSlice<f64>,
    packed: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let packed = write_address(packed);
    // SAFETY: `c` holds the m² vector and `packed` its triangle (the
    // contracts); `packed` has no other user until the work enqueued here
    // finishes, so it is apart from `c`.
    let launch =
        || unsafe { fb_ci_rdm3_fold_pack(gpu.stream().raw(), m as i32, c.as_ptr(), packed) };
    launch_status("fb_ci_rdm3_fold_pack", launch)
}

/// The most orbitals the one-hop kernels take (`fb_ci_rdm3_gather_b`'s row
/// of `3 n²` doubles, four warps' of it in shared memory).
pub(crate) const ONE_HOP_MAX_ORBITALS: usize = 16;

/// `Φ[J, pq] = ⟨c|E_pq|J⟩` of every determinant of the full-layout `c` into
/// `phi`, `n_det × n²` row-major, overwritten (`fb_ci_rdm3_gather_phi`).
/// Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(fits_i32!(rows(false, alpha, beta)), "the determinants fit a 32-bit index")]
#[requires(le!(rows(false, alpha, beta), c.len()), "c holds the vector")]
#[requires(le!(rows(false, alpha, beta) * n * n, phi.len()), "phi holds Φ")]
#[track_caller]
pub(crate) fn gather_phi(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    c: &impl DeviceSlice<f64>,
    phi: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let phi = write_address(phi);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    // SAFETY: `c` holds the vector over the two sets' counts and `phi` its
    // Φ (the contracts); each table holds its count's lists, and the kernel
    // skips a link outside its set or the n orbitals, so no index passes
    // those counts. `phi` has no other user until the work enqueued here
    // finishes (DeviceSliceMut's promise), so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_gather_phi(
            gpu.stream().raw(),
            n as i32,
            alpha.strings().len() as i32,
            beta.strings().len() as i32,
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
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
    // SAFETY: the table holds the set's count of lists and `index` the
    // count's n² entries (the contract); a link outside the set or the
    // orbitals is none. `index` has no other user until the work enqueued
    // here finishes, so it is apart from the table.
    let launch = || unsafe {
        fb_ci_rdm3_pair_index(
            gpu.stream().raw(),
            n as i32,
            set.strings().len() as i32,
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
/// full-layout `c`, `phi_tilde` unread. `folded` as [`gather_r_l2`]'s.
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
#[requires(le!(rows(false, alpha, beta), c.len()), "c holds the vector")]
#[requires(
    le!(rows(false, alpha, beta) * n * n, phi_tilde.len()),
    "phi_tilde holds Φ̃"
)]
#[requires(
    le!(width * n * n * if with_w { 3 } else { 1 }, b.len()),
    "b holds the tile's B"
)]
#[allow(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_b(
    gpu: &GpuResources,
    (folded, with_w): (bool, bool),
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (begin, width): (usize, usize),
    (c, phi_tilde): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    b: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let b = write_address(b);
    let (links_a, links_b) = (alpha.replacements(), beta.replacements());
    // SAFETY: `c` holds the vector, `phi_tilde` its Φ̃ and `b` the tile's
    // rows (the contracts); each table holds its count's lists, and the
    // kernel skips a link outside its set or the n orbitals, so no index
    // passes those counts. `b` has no
    // other user until the work enqueued here finishes, so it is apart from
    // what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_gather_b(
            gpu.stream().raw(),
            folded,
            with_w,
            n as i32,
            alpha.strings().len() as i32,
            beta.strings().len() as i32,
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            begin as i32,
            width as i32,
            c.as_ptr(),
            phi_tilde.as_ptr(),
            b,
        )
    };
    launch_status("fb_ci_rdm3_gather_b", launch)
}

/// The one-hop L2 of columns `[begin, begin + width)` into `l2`,
/// `width × n⁴` row-major `(K, rs, pq)`, overwritten, from `phi`
/// ([`gather_phi`]'s) through the two sets' pair indices
/// ([`pair_index`]'s) (`fb_ci_rdm3_gather_l2`). `folded` as
/// [`gather_r_l2`]'s. Enqueue-only.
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
#[requires(le!(rows(false, alpha, beta) * n * n, phi.len()), "phi holds Φ")]
#[requires(le!(width * n.pow(4), l2.len()), "l2 holds the tile's L2")]
#[allow(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_l2(
    gpu: &GpuResources,
    folded: bool,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (begin, width): (usize, usize),
    index: (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    phi: &impl DeviceSlice<f64>,
    l2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let l2 = write_address(l2);
    // SAFETY: the indices hold the sets' entries, `phi` the vector's Φ and
    // `l2` the tile's L2 (the contracts); an entry naming no string of its
    // set is none, so no index passes the counts. `l2` has no other user
    // until the work enqueued here finishes, so it is apart from what it
    // reads.
    let launch = || unsafe {
        fb_ci_rdm3_gather_l2(
            gpu.stream().raw(),
            folded,
            n as i32,
            alpha.strings().len() as i32,
            beta.strings().len() as i32,
            index.0.as_ptr(),
            index.1.as_ptr(),
            begin as i32,
            width as i32,
            phi.as_ptr(),
            l2,
        )
    };
    launch_status("fb_ci_rdm3_gather_l2", launch)
}

/// Out, column-major `blocks n² × n⁴` with one or three blocks, into
/// `x0` and, for three, the two of `rest`, each `n⁶` row-major and
/// overwritten (`fb_ci_rdm3_scatter`). Enqueue-only.
///
/// # Errors
/// The launch's failure.
#[requires(
    le!(1, n) && le!(n, ONE_HOP_MAX_ORBITALS),
    "one to 16 orbitals"
)]
#[requires(
    le!(n.pow(6) * if rest.is_some() { 3 } else { 1 }, out.len()) && le!(n.pow(6), x0.len()),
    "out holds its blocks and x0 n⁶"
)]
#[requires(
    le!(n.pow(6), rest.as_ref().map_or(usize::MAX, |(x1, _)| x1.len()))
        && le!(n.pow(6), rest.as_ref().map_or(usize::MAX, |(_, x2)| x2.len())),
    "x1 and x2, when given, hold n⁶"
)]
#[allow(clippy::type_complexity, reason = "the two other blocks' tensors")]
#[track_caller]
pub(crate) fn scatter(
    gpu: &GpuResources,
    n: usize,
    out: &impl DeviceSlice<f64>,
    x0: &mut impl DeviceSliceMut<f64>,
    rest: Option<(&mut PartMut<'_, f64>, &mut PartMut<'_, f64>)>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let blocks = if rest.is_some() { 3 } else { 1 };
    let x0 = write_address(x0);
    let (x1, x2) = rest.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(x1, x2)| {
        (write_address(x1), write_address(x2))
    });
    // SAFETY: `out` holds its blocks and each tensor n⁶ (the contracts), and
    // the kernel writes x1 and x2 only for three blocks. The tensors have no
    // other user until the work enqueued here finishes, so they are apart
    // from `out` and from each other.
    let launch = || unsafe {
        fb_ci_rdm3_scatter(
            gpu.stream().raw(),
            n as i32,
            blocks,
            out.as_ptr(),
            x0,
            x1,
            x2,
        )
    };
    launch_status("fb_ci_rdm3_scatter", launch)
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
    // SAFETY: both hold n⁴ doubles (the contracts); `consume` has no other
    // user until the work enqueued here finishes, so it is apart from `eri`.
    let launch =
        || unsafe { fb_ci_rdm3_consume_eri(gpu.stream().raw(), n as i32, eri.as_ptr(), consume) };
    launch_status("fb_ci_rdm3_consume_eri", launch)
}

/// One order's fdm2 into `fdm2`, `n⁴`, from `eri`, `n⁴` chemists', and the
/// summed `dm3`, `n⁶` (`fb_ci_rdm3_fdm2`; `ac` picks the order).
/// Enqueue-only.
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
    n: usize,
    eri: &impl DeviceSlice<f64>,
    dm3: &impl DeviceSlice<f64>,
    fdm2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let fdm2 = write_address(fdm2);
    // SAFETY: `eri` and `fdm2` hold n⁴ doubles and `dm3` n⁶ (the
    // contracts); `fdm2` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_fdm2(
            gpu.stream().raw(),
            ac,
            n as i32,
            eri.as_ptr(),
            dm3.as_ptr(),
            fdm2,
        )
    };
    launch_status("fb_ci_rdm3_fdm2", launch)
}

/// PySCF's wedge reconstruction of one order's `f3`, `n⁶`, in place, from
/// its `fdm2`, `n⁴` (`fb_ci_rdm3_wedge`). Enqueue-only.
///
/// # Errors
/// The launch's failure.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    le!(n.pow(4), fdm2.len()) && le!(n.pow(6), f3.len()),
    "fdm2 holds n⁴ and f3 n⁶"
)]
#[track_caller]
pub(crate) fn wedge(
    gpu: &GpuResources,
    n: usize,
    fdm2: &impl DeviceSlice<f64>,
    f3: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let f3 = write_address(f3);
    // SAFETY: `fdm2` holds n⁴ doubles and `f3` n⁶ (the contracts); `f3` has
    // no other user until the work enqueued here finishes, so it is apart
    // from `fdm2`.
    let launch = || unsafe { fb_ci_rdm3_wedge(gpu.stream().raw(), n as i32, fdm2.as_ptr(), f3) };
    launch_status("fb_ci_rdm3_wedge", launch)
}

/// The wedge's transpose for one order: from `f3_bar`, `n⁶`, the bar on f3
/// before the wedge into `raw_bar`, `n⁶`, and on its fdm2 into `fdm2_bar`,
/// `n⁴`, both overwritten (`fb_ci_rdm3_wedge_adjoint`). Enqueue-only.
///
/// # Errors
/// The first failing launch's.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    le!(n.pow(6), f3_bar.len()) && le!(n.pow(6), raw_bar.len()) && le!(n.pow(4), fdm2_bar.len()),
    "f3_bar and raw_bar hold n⁶ and fdm2_bar n⁴"
)]
#[track_caller]
pub(crate) fn wedge_adjoint(
    gpu: &GpuResources,
    n: usize,
    f3_bar: &impl DeviceSlice<f64>,
    raw_bar: &mut impl DeviceSliceMut<f64>,
    fdm2_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let (raw_bar, fdm2_bar) = (write_address(raw_bar), write_address(fdm2_bar));
    // SAFETY: `f3_bar` and `raw_bar` hold n⁶ doubles and `fdm2_bar` n⁴ (the
    // contracts); the two written have no other user until the work
    // enqueued here finishes, so they are apart from each other and from
    // `f3_bar`.
    let launch = || unsafe {
        fb_ci_rdm3_wedge_adjoint(
            gpu.stream().raw(),
            n as i32,
            f3_bar.as_ptr(),
            raw_bar,
            fdm2_bar,
        )
    };
    launch_status("fb_ci_rdm3_wedge_adjoint", launch)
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
    // SAFETY: every operand holds its n⁴ or n⁶ doubles (the contracts);
    // `dm3_total_bar` has no other user until the work enqueued here
    // finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_fdm2_adjoint(
            gpu.stream().raw(),
            n as i32,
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
    // SAFETY: every operand holds its n⁴ or n⁶ doubles (the contracts);
    // `eri_bar` has no other user until the work enqueued here finishes, so
    // it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_rdm3_eri_adjoint(
            gpu.stream().raw(),
            n as i32,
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
/// `n⁴ × width`, the bars on the R and L2 of determinants
/// `[begin, begin + width)` in its layout, `r_bar` added into `r_y` and
/// `l2_bar` into `l2_y`, or into `r_y` too when `l2_y` is `None`
/// (`fb_ci_rdm3_gather_adjoint`). One vector's bar is `r_y` alone; between
/// two vectors `r_y` is the ket's and `l2_y` the bra's. The adds are
/// atomic, so their order follows the schedule. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (determinants past the vectors');
/// a fault inside the kernel surfaces at the next sync.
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
    le!(width * n * n, r_bar.len()) && le!(width * n.pow(4), l2_bar.len()),
    "r_bar and l2_bar hold the tile's bars"
)]
#[allow(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn gather_adjoint<Y: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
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
            n as i32,
            alpha.strings().len() as i32,
            beta.strings().len() as i32,
            links_a.as_ptr(),
            per(alpha),
            links_b.as_ptr(),
            per(beta),
            begin as i32,
            width as i32,
            r_bar.as_ptr(),
            l2_bar.as_ptr(),
            r_y,
            l2_y,
        )
    };
    launch_status("fb_ci_rdm3_gather_adjoint", launch)
}
