//! The rotation `exp(κ)` of a full real antisymmetric `n × n` κ on a GPU,
//! by a real route: no complex eigensolve and no kernel of its own.
//!
//! κ is normal with eigenvalues `±iθ`, so `−κ² = κᵀκ` is symmetric and
//! positive semidefinite, `−κ² = V Θ² Vᵀ`, and splitting the series of
//! `exp(κ)` into its even and odd powers, `κ^(2k) = (−1)^k (κᵀκ)^k`,
//!
//! ```text
//! exp(κ) = cos √(−κ²) + κ sinc √(−κ²) = V cos Θ Vᵀ + κ V (sin Θ / Θ) Vᵀ,
//! ```
//!
//! κ commuting with κ². One `syevd` gives V and Θ²; the eigenvalues are
//! read once, and the two diagonals `cos θ` and `sin θ / θ` formed on the
//! host, `sin θ / θ` by its series where θ² is under 1e-8; the
//! rest is gemms and `dgmm`s.
//!
//! GDM's rotation (`fb_orbital_opt::gdm`) is for the occupied–virtual
//! block alone, `K = [[0, −κᵀ], [κ, 0]]`, and does not serve a κ with an
//! active space between: a CASSCF's κ holds core–active and active–virtual
//! pairs too, so the whole `nmo × nmo` κ is exponentiated here
//! (the packed order of `cpp-final:src/response/README.md`).
//! The C++ tree exponentiated it with `cpp-final:src/recipes/expm`, by a
//! Hermitian eigensolve of iκ; the route here stays real.
//!
//! **Its error**: `syevd`'s backward error, `n ε ‖κ‖²` in V Θ² Vᵀ, which
//! the cos and sinc diagonals, Lipschitz in θ² with constants under one,
//! carry over to `exp(κ)`: `exp(κ)ᵀ exp(κ)` is the identity to it.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Pending, part, split_at_mut,
};
use fb_core_gpu::turn_read;

use crate::{OP_N, OP_T, RIGHT, as_i32};

/// The θ² under which `sin θ / θ` is its series `1 − θ²/6 + θ⁴/120`, whose
/// first dropped term, `θ⁶ / 5040`, is then under 2e-28, and which holds
/// at θ = 0, where the quotient is 0/0; at and above it the quotient is
/// computed as written, to a few ε.
const SINC_SERIES: f64 = 1e-8;

/// Returns the device scratch [`exp`] takes at `n`, in elements.
///
/// It holds `−κ²` and then V, two `n × n` products, Θ² and the two
/// diagonals, and `syevd`'s work buffer at `n`, which `lwork` gives (a
/// guard's `syevd_lwork` in a body, the budget's in `mem_budget`).
///
/// # Errors
/// `lwork`'s refusal.
pub fn scratch_len(n: usize, lwork: impl FnOnce(usize) -> Result<usize>) -> Result<usize> {
    Ok(3 * n * n + 3 * n + lwork(n)?)
}

/// `exp(κ)` of the `n × n` column-major antisymmetric device matrix
/// `kappa` into `into`, on `gpu`'s stream (the module's route), with
/// `scratch` at least [`scratch_len`] at `n` and `info` the eigensolve's
/// flag.
///
/// **One read**: Θ² and the flag come down into `host` and `host_info`,
/// joined into one wait after the eigensolve; the two diagonals are formed
/// in `host`'s first `2n` and go back up, and the products are enqueued
/// after that upload. The upload's [`Pending`] is returned holding `host`,
/// which its wait hands back, with `host_info` read: a lease's pinned
/// tenant may be dropped unsynced, at no cost, since its bytes are the
/// step's until the step-end sync.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve, its flag in the message.
///
/// # Panics
/// If `scratch` is shorter than [`scratch_len`] at `n`, at the cut or the
/// eigensolve's work check that runs past it.
#[debug_requires(
    fits_i32!(n.checked_mul(n)) && le!(n * n, kappa.len()) && le!(n * n, into.len()),
    "kappa and into hold the n × n matrix, n² within the BLAS's i32"
)]
#[debug_requires(le!(2 * n, host.len()), "host holds the two diagonals")]
#[debug_requires(le!(1, host_info.len()), "host_info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
pub fn exp<'g, H, I>(
    gpu: &'g GpuResources,
    n: usize,
    kappa: &impl DeviceSlice<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    host: H,
    host_info: I,
    into: &mut impl DeviceSliceMut<f64>,
) -> Result<(Pending<'g, H>, I)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let ni = as_i32(n)?;
    let n2 = n * n;
    let (mut v, mut rest) = split_at_mut(scratch, n2);
    let (mut w1, mut rest) = split_at_mut(&mut rest, n2);
    let (mut w2, mut rest) = split_at_mut(&mut rest, n2);
    let (mut theta2, mut rest) = split_at_mut(&mut rest, n);
    let (mut diagonals, mut work) = split_at_mut(&mut rest, 2 * n);

    // −κ² = κᵀκ = V Θ² Vᵀ.
    gpu.gemm(
        OP_T, OP_N, ni, ni, ni, 1.0, kappa, ni, kappa, ni, 0.0, &mut v, ni,
    )?;
    gpu.syevd(n, &mut v, &mut theta2, &mut work, info)?;

    // The one read: Θ² and the flag.
    let on = gpu.stream();
    let read = on
        .download(host, &theta2)?
        .join(on.download(host_info, &part(&*info, 0, 1))?)?;
    let (mut host, host_info) = turn_read!(read)?;
    if host_info[0] != 0 {
        return Err(Error::numerical(format!(
            "mcscf: the syevd of −κ² in exp(κ): info = {}",
            host_info[0]
        )));
    }
    diagonals_of(n, &mut host[..2 * n]);
    let up = on.upload(&mut diagonals, host)?;
    let (cos, sinc) = (part(&diagonals, 0, n), part(&diagonals, n, n));

    // exp(κ) = (V cos Θ) Vᵀ + (κ V sinc Θ) Vᵀ.
    gpu.gemm(
        OP_N, OP_N, ni, ni, ni, 1.0, kappa, ni, &v, ni, 0.0, &mut w1, ni,
    )?;
    gpu.dgmm(RIGHT, ni, ni, &w1, ni, &sinc, &mut w2, ni)?;
    gpu.dgmm(RIGHT, ni, ni, &v, ni, &cos, &mut w1, ni)?;
    gpu.gemm(OP_N, OP_T, ni, ni, ni, 1.0, &w1, ni, &v, ni, 0.0, into, ni)?;
    gpu.gemm(OP_N, OP_T, ni, ni, ni, 1.0, &w2, ni, &v, ni, 1.0, into, ni)?;
    Ok((up, host_info))
}

/// The two diagonals from Θ² in `host`'s first `n`: `cos θ` over them and
/// `sin θ / θ` into the next `n`. A θ² under 0 is rounding, and is 0.
fn diagonals_of(n: usize, host: &mut [f64]) {
    let (cos, sinc) = host.split_at_mut(n);
    for (c, s) in cos.iter_mut().zip(sinc) {
        let t2 = c.max(0.0);
        let t = t2.sqrt();
        *s = if t2 < SINC_SERIES {
            1.0 - t2 / 6.0 * (1.0 - t2 / 20.0)
        } else {
            t.sin() / t
        };
        *c = t.cos();
    }
}

#[cfg(test)]
mod tests {
    use super::{SINC_SERIES, diagonals_of};

    /// The series and `sin θ / θ` as written agree where they meet, to the
    /// quotient's rounding, a few ε; and θ² = 0 and a rounded negative θ²
    /// are the identity's diagonals.
    #[test]
    fn the_sinc_series_meets_the_quotient() {
        let below = SINC_SERIES * (1.0 - f64::EPSILON);
        let mut host = [below, SINC_SERIES, 0.0, -1e-30, 0.0, 0.0, 0.0, 0.0];
        diagonals_of(4, &mut host);
        let quotient = below.sqrt().sin() / below.sqrt();
        assert!((host[4] - quotient).abs() <= 4.0 * f64::EPSILON);
        assert!((host[4] - host[5]).abs() <= 4.0 * f64::EPSILON);
        assert_eq!((host[2], host[6]), (1.0, 1.0));
        assert_eq!((host[3], host[7]), (1.0, 1.0));
    }
}
