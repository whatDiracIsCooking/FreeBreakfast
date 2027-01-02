//! The bordered DIIS solve's safe launch, [`diis_solve`], and the EDIIS
//! solve's and blend's, [`ediis_solve`], on a GPU's guarded stream
//! (`docs/gpu_layer.md`, "The safe wrapper").

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use crate::{FB_DIIS_SOLVE_MAX_DIM, FB_EDIIS_SOLVE_MAX_HISTORY, fb_diis_solve, fb_ediis_solve};

/// The elements the first `m` columns of a Gram at leading dimension `ld`
/// span, 0 for none.
fn gram_extent(m: usize, ld: usize) -> usize {
    match m {
        0 => 0,
        _ => ld.saturating_mul(m - 1).saturating_add(m),
    }
}

/// The `m` DIIS extrapolation coefficients into `coeff` on `gpu`'s
/// stream: [`fb_diis_solve`], one block solving the bordered system
///
/// ```text
/// [ <e_i|e_j>  -1 ] [ c ]   [ 0  ]
/// [   -1^T      0 ] [ l ] = [ -1 ]
/// ```
///
/// over the residual Gram `gram` at leading dimension `ld`, of which
/// the upper triangle of the first `m` columns is read. A pivot below
/// `1e-14` makes the subspace singular: `coeff` is then the unit
/// selector at `newest` and `singular[0]` 1; otherwise 0, on the device.
///
/// # Errors
/// The launch's failure; the launcher's refusal (`m` of 0, `ld` under
/// `m` or at the kernel's largest order, `newest` outside the subspace)
/// as an error, before anything is read. A fault inside the kernel
/// surfaces at the next sync.
#[requires(le!(gram_extent(m, ld), gram.len()), "gram holds the m × m Gram at ld")]
#[requires(le!(m, coeff.len()), "coeff holds the m coefficients")]
#[requires(le!(1, singular.len()), "singular holds the flag")]
#[track_caller]
pub fn diis_solve(
    gpu: &GpuResources,
    m: usize,
    ld: usize,
    newest: usize,
    gram: &impl DeviceSlice<f64>,
    coeff: &mut impl DeviceSliceMut<f64>,
    singular: &mut impl DeviceSliceMut<i32>,
) -> Status {
    // Past the system's largest order the launcher refuses before
    // reading anything; clamped so each fits the C ABI's i32, and so
    // the extent the contract checked bounds the one the kernel reads.
    let bound = FB_DIIS_SOLVE_MAX_DIM;
    let [m, ld, newest] = [m, ld, newest].map(|x| i32::try_from(x).map_or(bound, |x| x.min(bound)));
    let stream = gpu.stream();
    let _current = ScopedDevice::new(stream.physical());
    let (coeff, singular) = (
        write_address(coeff, stream),
        write_address(singular, stream),
    );
    // SAFETY: the guard's stream is live; gram covers the m × m Gram at
    // ld, coeff m doubles and singular one flag, by the contracts, each
    // until the enqueued work finishes and the two written ones their
    // memory's only users (DeviceSliceMut's promise); m, ld and newest
    // are at most the bound, an i32, and the launcher refuses any the
    // kernel cannot take before it reads a pointer.
    let launch = || unsafe {
        fb_diis_solve(
            stream.raw(),
            m,
            ld,
            newest,
            gram.as_ptr().on(stream),
            coeff,
            singular,
        )
    };
    launch_status("fb_diis_solve", launch)
}

/// The EDIIS coefficients of `m` pairs into `ediis`, and their blend with
/// the CDIIS coefficients `coeff` holds into `coeff`, on `gpu`'s stream:
/// [`fb_ediis_solve`], one block minimising the model energy
///
/// ```text
/// E(c) = Σ_i c_i E_i − ¼ Σ_ij c_i c_j tr[(F_i − F_j)(D_i − D_j)]
/// ```
///
/// (an open shell's traces summed over its spins, [`Spins`](crate::diis::Spins))
/// over the simplex `c_i ≥ 0`, `Σ c_i = 1` exactly, by the stationary
/// point of each of its `2^m − 1` faces, its least `E(c)` into `model[0]`.
/// `energies` holds the `E_i`, `traces` `tr(F_i D_j)` at `i + j ld` and
/// `gram` the ring's residual Gram at `ld`, of which the newest's diagonal
/// element is read: its residual's Frobenius norm `ε` is its square root
/// over `scale`. Above `ediis_above` `coeff` becomes the EDIIS
/// coefficients; below `cdiis_below` it is left as it is, bitwise; between,
/// `w c^E + (1 − w) c^C` at `w = ε / ediis_above`.
///
/// # Errors
/// The launch's failure; the launcher's refusal (`m` of 0, `ld` under
/// `m` or past [`FB_EDIIS_SOLVE_MAX_HISTORY`], `newest` outside the
/// history, a `scale` that is not positive, thresholds not ordered
/// `0 < cdiis_below ≤ ediis_above`) as an error, before anything is read.
/// A fault inside the kernel surfaces at the next sync.
#[expect(clippy::too_many_arguments, reason = "the C ABI's signature")]
#[requires(le!(m, energies.len()), "energies holds the m energies")]
#[requires(le!(gram_extent(m, ld), traces.len()), "traces holds the m × m traces at ld")]
#[requires(le!(gram_extent(m, ld), gram.len()), "gram holds the m × m Gram at ld")]
#[requires(le!(m, coeff.len()), "coeff holds the m coefficients")]
#[requires(le!(m, ediis.len()), "ediis holds the m coefficients")]
#[requires(le!(1, model.len()), "model holds the model energy")]
#[track_caller]
pub fn ediis_solve(
    gpu: &GpuResources,
    m: usize,
    ld: usize,
    newest: usize,
    energies: &impl DeviceSlice<f64>,
    traces: &impl DeviceSlice<f64>,
    gram: &impl DeviceSlice<f64>,
    (scale, cdiis_below, ediis_above): (f64, f64, f64),
    coeff: &mut impl DeviceSliceMut<f64>,
    ediis: &mut impl DeviceSliceMut<f64>,
    model: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // One past the largest history the launcher refuses before reading
    // anything; clamped so each fits the C ABI's i32, and so the extents
    // the contracts checked bound the ones the kernel reads.
    let bound = FB_EDIIS_SOLVE_MAX_HISTORY + 1;
    let [m, ld, newest] = [m, ld, newest].map(|x| i32::try_from(x).map_or(bound, |x| x.min(bound)));
    let stream = gpu.stream();
    let _current = ScopedDevice::new(stream.physical());
    let (coeff, ediis, model) = (
        write_address(coeff, stream),
        write_address(ediis, stream),
        write_address(model, stream),
    );
    // SAFETY: the guard's stream is live; energies covers m doubles,
    // traces and gram the m × m at ld, coeff and ediis m doubles and model
    // one, by the contracts, each until the enqueued work finishes and the
    // three written ones their memory's only users (DeviceSliceMut's
    // promise); m, ld and newest are at most the bound, an i32, and the
    // launcher refuses any the kernel cannot take before it reads a
    // pointer.
    let launch = || unsafe {
        fb_ediis_solve(
            stream.raw(),
            m,
            ld,
            newest,
            energies.as_ptr().on(stream),
            traces.as_ptr().on(stream),
            gram.as_ptr().on(stream),
            scale,
            cdiis_below,
            ediis_above,
            coeff,
            ediis,
            model,
        )
    };
    launch_status("fb_ediis_solve", launch)
}
