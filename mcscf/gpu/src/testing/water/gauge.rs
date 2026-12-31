//! The signs of [`super::Sa::gauged`]'s orbitals and roots.

use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::flow::Held;
use fb_core_gpu::testing::upload_at;

use super::super::fd;
use super::{Shared, read};

/// The least projection a gauge's sign is read from: rounding moves one
/// by about 1e-13, so a projection past this cannot change sign between
/// cards.
pub const GAUGE_MARGIN: f64 = 1e-6;

/// The sign of `v`'s projection on the fixed random vector of `seed`
/// ([`fd::direction`]), a gauge's choice.
///
/// # Panics
/// If the projection is under [`GAUGE_MARGIN`], where it reads no sign.
pub fn gauge_sign(seed: u64, v: &[f64]) -> f64 {
    let along: f64 = fd::direction(seed, v.len())
        .iter()
        .zip(v)
        .map(|(r, x)| r * x)
        .sum();
    assert!(
        along.abs() >= GAUGE_MARGIN,
        "a projection of {along:e} reads no sign"
    );
    along.signum()
}

/// The active orbitals of `flipped` (bit i the active orbital i)
/// negated in the `nr` roots and the RDMs, where [`super::Sa::gauged`] negated their
/// columns of C: a determinant's coefficient by the parity of its
/// flipped occupations, α's and β's (`CiLayout::Full`), each root then
/// in its gauge of `roots` again, and γ_pq and Γ_pqrs by the product of
/// their indices' signs. The energy, F and g are then those of the
/// solve, in the new orbitals.
pub(super) fn flip_active<E>(
    s: &Shared<E>,
    held: &mut Held<'_>,
    (flipped, roots, nr): (u64, u64, usize),
    [ci, gamma_dev, gamma2_dev]: [&mut DeviceBuf<f64>; 3],
    staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    let (a, dim) = (s.water.n_act, s.dim());
    let parity = |set: &StringSet| -> Vec<f64> {
        (set.strings().iter())
            .map(|&i| {
                if (i & flipped).count_ones() % 2 == 1 {
                    -1.0
                } else {
                    1.0
                }
            })
            .collect()
    };
    let (alpha, beta) = (parity(&s.alpha), parity(&s.beta));
    assert_eq!(
        alpha.len() * beta.len(),
        dim,
        "the roots are CiLayout::Full"
    );
    let sign = |p: usize| if flipped >> p & 1 == 1 { -1.0 } else { 1.0 };
    let (mut host, mut staging) = read(held, &*ci, nr * dim, staging)?;
    for root in host.chunks_exact_mut(dim) {
        for (i, v) in root.iter_mut().enumerate() {
            *v *= alpha[i / beta.len()] * beta[i % beta.len()];
        }
        if gauge_sign(roots, root) < 0.0 {
            root.iter_mut().for_each(|v| *v = -*v);
        }
    }
    let (mut gamma, back) = read(held, &*gamma_dev, a * a, staging)?;
    let (mut gamma2, back) = read(held, &*gamma2_dev, a.pow(4), back)?;
    staging = back;
    for (i, v) in gamma.iter_mut().enumerate() {
        *v *= sign(i / a) * sign(i % a);
    }
    for (i, v) in gamma2.iter_mut().enumerate() {
        *v *= sign(i / a.pow(3)) * sign(i / (a * a) % a) * sign(i / a % a) * sign(i % a);
    }
    for (from, to) in [
        (&host[..nr * dim], ci),
        (&gamma[..], gamma_dev),
        (&gamma2[..], gamma2_dev),
    ] {
        staging = upload_at(held.gpu(0).stream(), from, to, 0, staging)?;
    }
    Ok(staging)
}
