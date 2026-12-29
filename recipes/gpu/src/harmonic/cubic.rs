//! A cubic force-constant tensor's checks and its normal modes
//! (`docs/cubic.md`, "Steps", the `cubic` step).
//!
//! The tensor is
//! `E^xyz = ∂³E / ∂x ∂y ∂z`, `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k` in the atoms' order.
//! Here it is
//! symmetrized over its indices' permutations ([`symmetrize`]), its
//! translational sum rule's residual taken ([`sum_rule`]), and transformed to
//! the harmonic analysis's internal modes ([`to_modes`]),
//!
//! ```text
//! Φ_ijk = Σ_xyz L_xi L_yj L_zk E^xyz
//! ```
//!
//! over L, the modes [`Harmonic::analyse`](super::Harmonic::analyse)
//! leaves, by three gemms on gpu0 in [`ModeSpans`]' scratch. `fb-steps`'
//! `cubic` step calls them after its sum of the four groups.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::device::{OP_N, OP_T};
use fb_core_gpu::turn_read;

/// gpu0, where the transform runs.
const GPU0: usize = 0;

/// Each orbit of `e`, `x³` at `(a x + b) x + c`, under the permutations of
/// its indices set to its six orderings' mean, the same sum in every
/// element; returns the largest spread within an orbit, `max − min`.
///
/// ```
/// use fb_recipes::harmonic::cubic::symmetrize;
///
/// // Two coordinates: (0, 0, 1) and its orderings, 1, 2 and 3.
/// let mut e = [0.0, 1.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0];
/// assert_eq!(symmetrize(&mut e, 2), 2.0);
/// assert_eq!(e[1], 2.0);
/// assert_eq!(e[2], 2.0);
/// assert_eq!(e[4], 2.0);
/// ```
pub fn symmetrize(e: &mut [f64], x: usize) -> f64 {
    let at = |a: usize, b: usize, c: usize| (a * x + b) * x + c;
    let mut asymmetry = 0.0_f64;
    for a in 0..x {
        for b in a..x {
            for c in b..x {
                let orbit = [
                    at(a, b, c),
                    at(a, c, b),
                    at(b, a, c),
                    at(b, c, a),
                    at(c, a, b),
                    at(c, b, a),
                ];
                let values = orbit.map(|i| e[i]);
                let (lo, hi) = values
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
                        (l.min(v), h.max(v))
                    });
                asymmetry = asymmetry.max(hi - lo);
                let mean = values.iter().sum::<f64>() / 6.0;
                for i in orbit {
                    e[i] = mean;
                }
            }
        }
    }
    asymmetry
}

/// The largest `|Σ_A e[3 A + k][y][z]|` of `e`, `x³`: the translational
/// sum rule's residual, zero in exact arithmetic.
///
/// ```
/// use fb_recipes::harmonic::cubic::sum_rule;
///
/// // One atom: the sum over it is the element itself.
/// let e: Vec<f64> = (0..27).map(f64::from).collect();
/// assert_eq!(sum_rule(&e, 3), 26.0);
/// ```
#[must_use]
pub fn sum_rule(e: &[f64], x: usize) -> f64 {
    let mut largest = 0.0_f64;
    for k in 0..3 {
        for yz in 0..x * x {
            let sum: f64 = (k..x).step_by(3).map(|r| e[r * x * x + yz]).sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}

/// [`to_modes`]' tenants of gpu0's scratch at `x = 3 n_atom` modes, the
/// most there are: on the device the tensor, L, the two half-transformed
/// stacks and Φ; pinned, the tensor's staging and Φ's.
pub struct ModeSpans {
    e: Span<f64>,
    l: Span<f64>,
    t1: Span<f64>,
    t2: Span<f64>,
    phi: Span<f64>,
    h_e: Span<f64>,
    h_phi: Span<f64>,
}

impl ModeSpans {
    /// The transform's spans over `n_atom` atoms, laid out in `device` and
    /// `pinned` after what a caller has there.
    #[must_use]
    pub fn new(device: &mut Layout, pinned: &mut Layout, n_atom: usize) -> ModeSpans {
        let x = 3 * n_atom;
        let (x2, x3) = (x * x, x * x * x);
        ModeSpans {
            e: device.span(x3),
            l: device.span(x2),
            t1: device.span(x3),
            t2: device.span(x3),
            phi: device.span(x3),
            h_e: pinned.span(x3),
            h_phi: pinned.span(x3),
        }
    }
}

/// `Φ = Σ L L L E` into `phi`, `m³` at `(i m + j) m + k`, of the tensor
/// `total`, `x³`, and the `m` internal modes `modes`, by three gemms on
/// gpu0.
///
/// `modes` is `x × m`
/// column-major, staged in the caller's pinned `h_l`. The gemms are
/// `T1 = Lᵀ E` over the last index, `T2 = T1 L` over the first, and
/// per mode j of the first index `Φ_j = T2_j L` over the middle one; one
/// read of Φ. The caller carved `spans` in `scratch`.
///
/// # Errors
/// An enqueue's or the read's.
#[requires(
    le!(m, x) && fits_i32!(x.checked_mul(x).and_then(|x2| x2.checked_mul(x))),
    "at most x modes, and the x³ tensor fits a 32-bit index"
)]
pub fn to_modes(
    gpu: &GpuResources,
    (scratch, spans): (&Lease<'_>, ModeSpans),
    (total, h_l): (&[f64], PinnedScratch<'_, f64>),
    (x, m): (usize, usize),
    phi_out: &mut [f64],
) -> Status {
    let mut h_e = scratch.pinned(GPU0, spans.h_e);
    h_e.copy_from_slice(total);
    let (mut e, mut l) = (scratch.device(GPU0, spans.e), scratch.device(GPU0, spans.l));
    let (mut t1, mut t2, mut phi) = (
        scratch.device(GPU0, spans.t1),
        scratch.device(GPU0, spans.t2),
        scratch.device(GPU0, spans.phi),
    );
    // Dropped: each staging is a tenant of the lease, carved until the
    // step-end sync, and nothing rewrites it.
    drop(gpu.stream().upload(&mut e, h_e)?);
    drop(gpu.stream().upload(&mut l, h_l)?);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "to_modes' contract"
    )]
    let (xi, mi) = (x as i32, m as i32);
    let l_xm = &part(&l, 0, x * m);
    // T1[i + m (a x + b)] = Σ_z L_zi E_abz.
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        xi * xi,
        xi,
        1.0,
        l_xm,
        xi,
        &e,
        xi,
        0.0,
        &mut part_mut(&mut t1, 0, m * x * x),
        mi,
    )?;
    // T2[(i + m b) + m x j] = Σ_a T1[i + m b + m x a] L_aj.
    gpu.gemm(
        OP_N,
        OP_N,
        mi * xi,
        mi,
        xi,
        1.0,
        &part(&t1, 0, m * x * x),
        mi * xi,
        l_xm,
        xi,
        0.0,
        &mut part_mut(&mut t2, 0, m * x * m),
        mi * xi,
    )?;
    // Φ[i + m k + m² j] = Σ_b T2[i + m b + m x j] L_bk.
    for j in 0..m {
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            mi,
            xi,
            1.0,
            &part(&t2, m * x * j, m * x),
            mi,
            l_xm,
            xi,
            0.0,
            &mut part_mut(&mut phi, m * m * j, m * m),
            mi,
        )?;
    }
    let read = gpu
        .stream()
        .download(scratch.pinned(GPU0, spans.h_phi), &part(&phi, 0, m * m * m))?;
    let h_phi = turn_read!(read)?;
    for i in 0..m {
        for j in 0..m {
            for k in 0..m {
                phi_out[(i * m + j) * m + k] = h_phi[i + m * k + m * m * j];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{sum_rule, symmetrize};

    /// Symmetrizing sets each orbit to its mean, exactly symmetric, and
    /// reports the largest spread within an orbit; the sum rule sums the
    /// first index over the atoms.
    #[test]
    fn symmetrizing_takes_each_orbits_mean_and_reports_its_spread() {
        let x = 6;
        let mut e: Vec<f64> = (0..x * x * x).map(|i| (i % 7) as f64).collect();
        let at = |a: usize, b: usize, c: usize| (a * x + b) * x + c;
        let orbit = [
            at(0, 1, 2),
            at(0, 2, 1),
            at(1, 0, 2),
            at(1, 2, 0),
            at(2, 0, 1),
            at(2, 1, 0),
        ];
        let values = orbit.map(|i| e[i]);
        let mean = values.iter().sum::<f64>() / 6.0;
        let spread = values.iter().fold(0.0_f64, |m, v| m.max(*v))
            - values.iter().fold(f64::INFINITY, |m, v| m.min(*v));
        let asymmetry = symmetrize(&mut e, x);
        assert!(asymmetry >= spread);
        for i in orbit {
            assert_eq!(e[i], mean);
        }
        for a in 0..x {
            for b in 0..x {
                for c in 0..x {
                    assert_eq!(e[at(a, b, c)].to_bits(), e[at(c, a, b)].to_bits());
                    assert_eq!(e[at(a, b, c)].to_bits(), e[at(b, a, c)].to_bits());
                }
            }
        }
        let mut z = vec![0.0; x * x * x];
        z[at(4, 1, 5)] = 0.25;
        assert_eq!(sum_rule(&z, x), 0.25);
        z[at(1, 1, 5)] = -0.25;
        assert_eq!(sum_rule(&z, x), 0.0);
    }
}
