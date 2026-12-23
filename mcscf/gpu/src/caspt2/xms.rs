//! XMS's model space (`docs/caspt2.md`, "The multistate forms"): the
//! roots' transition dm1, the average density at the reference's weights
//! whose Fock ([`super::fock`]) defines H0, the model Fock
//! F_IJ = ⟨I|F̂|J⟩ over that Fock, the rotation U that diagonalizes it, and
//! the rotated roots |Ĩ⟩ = Σ_J |J⟩ U_JI on the device.
//!
//! ```text
//! γ^IJ_tu = ⟨I|E_tu|J⟩                 D = Σ_I w_I γ^II
//! F_IJ    = 2 δ_IJ Σ_i f_ii + Σ_tu f_tu γ^IJ_tu
//! ```
//!
//! U's sign and order convention is [`rotation`]'s.
//!
//! The weights are the reference's, fixed or dynamic: a dynamic one's are
//! [`crate::dynamic_weights::DynamicWeights::weights`] at the reference's
//! energies, which reach here through the converged state average alone.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::trans_rdm1;
use fb_ci::sigma::Layout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Pending, part, part_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::davidson::{ascending, jacobi};

use super::Canonical;
use crate::{OP_N, OP_T};

/// The doubles [`model_dm1`] takes on the device and on the host: one
/// `n_act²` transition dm1 for each pair I ≤ J of `roots`.
///
/// ```
/// assert_eq!(fb_mcscf::caspt2::model_dm1_len(3, 4), 6 * 16);
/// ```
#[must_use]
pub fn model_dm1_len(roots: usize, n_act: usize) -> usize {
    roots * (roots + 1) / 2 * n_act * n_act
}

/// Every γ^IJ of the `roots` vectors of `vectors`, each `rows` long in
/// `layout` side by side, on `gpu`'s stream: `trans_rdm1` for each pair
/// I ≤ J into `dm1` ([`model_dm1_len`]'s doubles), in `scratch`
/// (`fb_ci::rdm::scratch_len`'s), read back through `host`
/// ([`model_dm1_len`]'s). Returned on the host row-major
/// `[I][J][t][u]`, `n² n_act²`, γ^JI = γ^IJᵀ, with `host` read.
///
/// # Errors
/// A launch's, a gemv's, an enqueue's or the read's failure.
#[debug_requires(le!(1, roots) && eq!(vectors.len(), roots * rows), "roots vectors of rows")]
#[debug_requires(
    le!(model_dm1_len(roots, sets.0.n_orbitals()), dm1.len())
        && le!(model_dm1_len(roots, sets.0.n_orbitals()), host.len()),
    "dm1 and the host end hold every pair's γ"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "trans_rdm1's operands, the pairs' γ and their host end"
)]
pub fn model_dm1<H>(
    gpu: &GpuResources,
    sets: (&DeviceStringSet, &DeviceStringSet),
    layout: Layout,
    (roots, rows): (usize, usize),
    vectors: &impl DeviceSlice<f64>,
    dm1: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
    host: H,
) -> Result<(Vec<f64>, H)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (n, aa) = (roots, sets.0.n_orbitals().pow(2));
    let mut at = 0;
    for i in 0..n {
        for j in i..n {
            let (bra, ket) = (part(vectors, i * rows, rows), part(vectors, j * rows, rows));
            let mut gamma = part_mut(dm1, at * aa, aa);
            trans_rdm1(gpu, sets, layout, &bra, &ket, &mut gamma, scratch)?;
            at += 1;
        }
    }
    let pairs = part(&*dm1, 0, model_dm1_len(n, sets.0.n_orbitals()));
    let host = turn_read!(gpu.stream().download(host, &pairs)?)?;
    let a = sets.0.n_orbitals();
    let pair = |i: usize, j: usize| (i * (2 * n - i + 1)) / 2 + j - i;
    let full = (0..n * n * aa)
        .map(|k| {
            let (ij, tu) = (k / aa, k % aa);
            let (i, j, t, u) = (ij / n, ij % n, tu / a, tu % a);
            match i <= j {
                true => host[pair(i, j) * aa + t * a + u],
                false => host[pair(j, i) * aa + u * a + t],
            }
        })
        .collect();
    Ok((full, host))
}

/// D = Σ_I w_I γ^II of [`model_dm1`]'s `dm1` at `weights`, the reference's,
/// `n_act²`: the density whose Fock defines XMS's H0.
///
/// ```
/// use fb_mcscf::caspt2::average_dm1;
///
/// // Two roots over one active orbital: γ^00 = 2, γ^11 = 0.
/// assert_eq!(average_dm1(&[2.0, 0.3, 0.3, 0.0], &[0.75, 0.25]), vec![1.5]);
/// ```
#[debug_requires(
    le!(1, weights.len()) && eq!(dm1.len() % weights.len().pow(2), 0),
    "an n_act² γ for each ordered pair of the weights' roots"
)]
#[must_use]
pub fn average_dm1(dm1: &[f64], weights: &[f64]) -> Vec<f64> {
    let n = weights.len();
    let aa = dm1.len() / (n * n);
    (0..aa)
        .map(|tu| {
            (0..n)
                .map(|i| weights[i] * dm1[(i * n + i) * aa + tu])
                .sum()
        })
        .collect()
}

/// F_IJ = ⟨I|F̂|J⟩ over the Fock of `canonical` from [`model_dm1`]'s
/// `dm1` of `roots` roots, row-major `n²`, symmetric: E0 on the diagonal,
/// E0^act's sum over γ^IJ off it.
#[debug_requires(
    le!(1, roots) && eq!(dm1.len(), roots * roots * canonical.f_act.len()),
    "an n_act² γ for each ordered pair of roots"
)]
#[must_use]
pub fn model_fock(canonical: &Canonical, dm1: &[f64], roots: usize) -> Vec<f64> {
    let (n, aa) = (roots, canonical.f_act.len());
    let gamma = |i: usize, j: usize| &dm1[(i * n + j) * aa..(i * n + j + 1) * aa];
    (0..n * n)
        .map(|ij| {
            let (i, j) = (ij / n, ij % n);
            match i == j {
                true => canonical.e0(gamma(i, i)),
                // γ^JI = γ^IJᵀ and f_tu is symmetric: the mean of the two
                // orders makes F symmetric to the bit.
                false => 0.5 * (canonical.e0_act(gamma(i, j)) + canonical.e0_act(gamma(j, i))),
            }
        })
        .collect()
}

/// The eigenvalues of the `roots × roots` symmetric `model_fock` ascending
/// and U, row-major `U[J n + I]` = U_JI, by Jacobi on the host: U's
/// columns are the eigenvectors in the eigenvalues' order, each signed so
/// its largest-magnitude component is positive. Two eigenvalues within
/// 100 ε n of the largest in magnitude are refused, never rotated
/// arbitrarily.
///
/// ```
/// use fb_mcscf::caspt2::rotation;
///
/// // F = [[1, 0.5], [0.5, 1]]: 0.5 along (1, −1)/√2, 1.5 along (1, 1)/√2.
/// let (values, u) = rotation(&[1.0, 0.5, 0.5, 1.0], 2).unwrap();
/// assert!((values[0] - 0.5).abs() < 1e-15 && (values[1] - 1.5).abs() < 1e-15);
/// let h = std::f64::consts::FRAC_1_SQRT_2;
/// // Column 0 ties its two components' magnitudes; the first is the
/// // largest and positive.
/// assert!((u[0] - h).abs() < 1e-15 && (u[2] + h).abs() < 1e-15);
/// assert!((u[1] - h).abs() < 1e-15 && (u[3] - h).abs() < 1e-15);
/// ```
///
/// # Errors
/// `Numerical` naming the pair of rotated states whose eigenvalues lie
/// within 100 ε n of the largest in magnitude.
#[debug_requires(
    le!(1, roots) && eq!(model_fock.len(), roots * roots),
    "F is roots × roots"
)]
pub fn rotation(model_fock: &[f64], roots: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = roots;
    let mut a = model_fock.to_vec();
    let mut vectors = a.clone();
    jacobi(&mut a, &mut vectors, n);
    let order = ascending(&a, n);
    let values: Vec<f64> = order.iter().map(|&k| a[k + n * k]).collect();
    let largest = values.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let floor = 100.0 * f64::EPSILON * n as f64 * largest;
    if let Some(k) = (1..n).find(|&k| values[k] - values[k - 1] <= floor) {
        return Err(Error::numerical(format!(
            "caspt2 XMS: the model Fock's eigenvalues of rotated states {} and {k} are {:e} \
             and {:e}, within {floor:e}: degenerate, so the rotation is not defined",
            k - 1,
            values[k - 1],
            values[k]
        )));
    }
    // Column k of `vectors` (column-major) is eigenvector k; U[J n + I]
    // is column order[I]'s component J, signed by its largest.
    let signs: Vec<f64> = (order.iter())
        .map(|&k| {
            let column = &vectors[k * n..(k + 1) * n];
            column
                .iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b })
                .signum()
        })
        .collect();
    let u = (0..n * n)
        .map(|ji| {
            let (j, i) = (ji / n, ji % n);
            signs[i] * vectors[order[i] * n + j]
        })
        .collect();
    Ok((values, u))
}

/// The rotated roots |Ĩ⟩ = Σ_J |J⟩ U_JI into `rotated` from the `roots`
/// vectors of `vectors`, each `rows` long side by side in any one layout,
/// on `gpu`'s stream by one gemm: `u` ([`rotation`]'s) goes up through
/// `host` (at least `roots²` doubles) into `u_dev`, and the upload's
/// [`Pending`] is returned holding it; the rest is enqueue-only.
///
/// # Errors
/// An enqueue's or the gemm's failure.
#[debug_requires(
    le!(1, roots) && eq!(u.len(), roots * roots)
        && le!(roots * roots, host.len()) && le!(roots * roots, u_dev.len()),
    "U is roots × roots, and its host and device ends hold it"
)]
#[debug_requires(
    eq!(vectors.len(), roots * rows) && eq!(rotated.len(), roots * rows),
    "roots vectors of rows, in and out"
)]
#[debug_requires(fits_i32!(roots.checked_mul(rows)), "the vectors within the BLAS's i32")]
#[allow(
    clippy::too_many_arguments,
    reason = "U, its two ends, and the vectors in and out"
)]
pub fn rotate<'g, H>(
    gpu: &'g GpuResources,
    (roots, rows): (usize, usize),
    u: &[f64],
    mut host: H,
    u_dev: &mut impl DeviceSliceMut<f64>,
    vectors: &impl DeviceSlice<f64>,
    rotated: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'g, H>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let nn = roots * roots;
    host[..nn].copy_from_slice(u);
    let mut ud = part_mut(u_dev, 0, nn);
    let up = gpu.stream().upload(&mut ud, host)?;
    // Column-major, the vectors are `rows × n` and U's row-major `[J][I]`
    // is Uᵀ: C̃ = C U = C (Uᵀ)ᵀ. In range: the contract's.
    let (n, r) = (roots as i32, rows as i32);
    gpu.gemm(
        OP_N, OP_T, r, n, n, 1.0, vectors, r, &ud, n, 0.0, rotated, r,
    )?;
    Ok(up)
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::rotation;

    /// `Q diag(values) Qᵀ`, row-major, Q a fixed rotation of three
    /// angles.
    fn built(values: [f64; 3]) -> Vec<f64> {
        let (c1, s1) = (0.3_f64.cos(), 0.3_f64.sin());
        let (c2, s2) = (1.1_f64.cos(), 1.1_f64.sin());
        let (c3, s3) = (0.7_f64.cos(), 0.7_f64.sin());
        let r1 = [[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]];
        let r2 = [[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]];
        let r3 = [[c3, 0.0, -s3], [0.0, 1.0, 0.0], [s3, 0.0, c3]];
        let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
            let mut o = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
                }
            }
            o
        };
        let q = mul(mul(r1, r2), r3);
        (0..9)
            .map(|ij| {
                let (i, j) = (ij / 3, ij % 3);
                (0..3).map(|k| q[i][k] * values[k] * q[j][k]).sum()
            })
            .collect()
    }

    #[test]
    fn a_degenerate_pair_is_refused() {
        let refused = rotation(&built([-5.2, -5.2, -5.0]), 3).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Numerical);
        assert!(
            refused.message.contains("rotated states 0 and 1"),
            "{}",
            refused.message
        );
        let (values, u) = rotation(&built([-5.2, -5.1, -5.0]), 3).unwrap();
        assert!((values[0] + 5.2).abs() < 1e-14 && (values[2] + 5.0).abs() < 1e-14);
        for i in 0..3 {
            let column: Vec<f64> = (0..3).map(|j| u[j * 3 + i]).collect();
            let big = column
                .iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b });
            assert!(big > 0.0, "column {i} signed by its largest: {column:?}");
        }
    }
}
