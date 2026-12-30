//! The `cubic` step's body (the parent's "The tensor"): the four groups'
//! sum, its checks and its symmetrized form on the host, then the
//! harmonic analysis and the transform into the normal modes on gpu0.

use contracts::debug_requires;
use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::error_handling::Result;
use fb_core::types::Double3;
use fb_core::{eq, le};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::GpuResources;
use fb_recipes::harmonic::Harmonic;
use fb_recipes::harmonic::cubic::{ModeSpans, sum_rule, symmetrize, to_modes};

use crate::GPU0;

/// The four groups E3, E2, E1 and E0 summed into `total`, `x³` at `(x' x
/// + y) x + z`, and each group as summed into `groups`, `4 x³` in that
/// order, when it is handed; then `total`'s asymmetry, which symmetrizing
/// it discards, and its sum rule (`fb_recipes`' [`symmetrize`] and
/// [`sum_rule`]). E3 is `third`'s four one-electron terms and `fit`'s
/// first pair, E2 `second`'s three and `fit`'s second, E1 `e1` and
/// `fit`'s third and E0 `e0`, each `fit` pair Coulomb's then exchange's.
/// Returns the Frobenius norms of `fit`'s pairs, then the asymmetry and
/// the sum rule.
#[debug_requires(eq!(total.len(), x * x * x), "the total holds x³")]
#[must_use]
pub fn sum_groups(
    x: usize,
    (third, second): ([&[f64]; 4], [&[f64]; 3]),
    fit: [[&[f64]; 2]; 3],
    (e1, e0): (&[f64], &[f64]),
    (total, groups): (&mut [f64], Option<&mut [f64]>),
) -> ([[f64; 2]; 3], f64, f64) {
    let group = |g: usize, i: usize| match g {
        0 => third.iter().map(|t| t[i]).sum::<f64>() + fit[0][0][i] + fit[0][1][i],
        1 => second.iter().map(|t| t[i]).sum::<f64>() + fit[1][0][i] + fit[1][1][i],
        2 => e1[i] + fit[2][0][i] + fit[2][1][i],
        _ => e0[i],
    };
    let norm = |a: &[f64]| a.iter().map(|e| e * e).sum::<f64>().sqrt();
    let parts = fit.map(|[j, k]| [norm(j), norm(k)]);
    let len = total.len();
    for (i, v) in total.iter_mut().enumerate() {
        *v = (0..4).map(|g| group(g, i)).sum();
    }
    if let Some(groups) = groups {
        for (g, slab) in groups.chunks_exact_mut(len.max(1)).enumerate() {
            for (i, v) in slab.iter_mut().enumerate() {
                *v = group(g, i);
            }
        }
    }
    let asymmetry = symmetrize(total, x);
    (parts, asymmetry, sum_rule(total, x))
}

/// [`normal_modes`]' scratch on gpu0.
///
/// The harmonic analysis's at syevd's
/// `lwork`, its pinned landing of V and its modes L, `(3 n_atom)²` each,
/// then the transform's ([`ModeSpans`]). The caller declares the two
/// layouts' bytes; [`normal_modes`] carves the spans again.
#[must_use]
pub fn normal_modes_tenants(
    n_atom: usize,
    lwork: usize,
) -> (Layout, Layout, Harmonic, [Span<f64>; 2], ModeSpans) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let harmonic = Harmonic::new(&mut device, &mut pinned, n_atom, lwork);
    let x = 3 * n_atom;
    let landing = [pinned.span(x * x), pinned.span(x * x)];
    let modes = ModeSpans::new(&mut device, &mut pinned, n_atom);
    (device, pinned, harmonic, landing, modes)
}

/// The harmonic analysis of `hessian` on gpu0, then the cubic tensor
/// `total` carried to its internal modes; returns the modes' count.
///
/// `hessian` is `(3 n_atom)²`, analysed at the
/// atoms' `masses` and `positions`, its internal modes' wavenumbers into
/// `frequencies` and L into `modes`, `3 n_atom` rows a mode column after
/// column; then `Φ = Σ L L L E` of the symmetrized tensor `total` into
/// `phi` by `fb_recipes`' [`to_modes`]. Returns the internal modes' count.
///
/// # Errors
/// syevd's size query's; the analysis's, its eigensolve's `Numerical`;
/// an enqueue's or the read's.
#[debug_requires(
    le!(9 * n_atom * n_atom, hessian.len()) && le!(9 * n_atom * n_atom, modes.len()),
    "the Hessian and the modes hold (3 n_atom)²"
)]
pub fn normal_modes(
    gpu: &GpuResources,
    scratch: &Lease<'_>,
    (masses, positions): (&[f64], &[Double3]),
    (hessian, total): (&[f64], &[f64]),
    n_atom: usize,
    (frequencies, modes, phi): (&mut [f64], &mut [f64], &mut [f64]),
) -> Result<usize> {
    let x = 3 * n_atom;
    let lwork = gpu.syevd_lwork(x)?;
    let (_, _, harmonic, [h_v, h_l], spans) = normal_modes_tenants(n_atom, lwork);
    let mut h_l = scratch.pinned(GPU0, h_l);
    let vibrations = harmonic.analyse(
        gpu,
        scratch,
        (masses, positions),
        hessian,
        frequencies,
        None,
        Some((h_v, &mut h_l[..])),
    )?;
    let m = vibrations.modes;
    modes[..x * m].copy_from_slice(&h_l[..x * m]);
    if m == 0 {
        return Ok(0);
    }
    to_modes(gpu, (scratch, spans), (total, h_l), (x, m), phi)?;
    Ok(m)
}

/// `Φ_ijk` of hartree/(bohr³ Da^(3/2)) in the reduced coordinates, cm⁻¹,
/// at the modes' wavenumbers `w` in cm⁻¹: `Φ / (m_u/m_e)^(3/2) / √|ω_i ω_j
/// ω_k|` in hartree, ω in hartree, times the wavenumbers a hartree.
#[must_use]
pub fn reduced_constant(phi: f64, w: [f64; 3]) -> f64 {
    let per = WAVENUMBERS_PER_HARTREE;
    let omega = w.iter().map(|f| f.abs() / per).product::<f64>().sqrt();
    phi / ELECTRON_MASSES_PER_DALTON.powf(1.5) / omega * per
}

#[cfg(test)]
mod tests {
    use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};

    use super::reduced_constant;

    /// The reduced constant of a mode at 1 hartree of ω in atomic units:
    /// Φ in hartree/(bohr³ m_e^(3/2)), so φ in cm⁻¹ is Φ's hartree times
    /// the wavenumbers a hartree.
    #[test]
    fn the_reduced_constant_at_one_hartree_is_phi_in_atomic_units() {
        let w = WAVENUMBERS_PER_HARTREE;
        let phi = ELECTRON_MASSES_PER_DALTON.powf(1.5);
        let got = reduced_constant(phi, [w, -w, w]);
        assert!((got / w - 1.0).abs() < 1e-14, "{got}");
    }
}
