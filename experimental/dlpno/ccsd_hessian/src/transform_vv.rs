//! The two like-index transformations to first order, both ways (#6580;
//! `../README.md`, "The CCSD Hessian", "The two like-index transformations
//! to first order"):
//!
//! - [`transform_like_tangent`], of
//!   `fb_dlpno_ccsd::transform_vv::transform_like`;
//! - [`transform_like_adjoint_tangent`], of
//!   `fb_dlpno_ccsd_gradient::transform_vv::transform_like_adjoint`.
//!
//! Both are sums of the functions they differentiate. The integrals and the
//! sets' adjoint enter linearly, and are replaced by their derivative. The
//! coefficients stand on both sides of `C_Kᵀ I_K C_K` and of
//! `C_K X̄^K C_Kᵀ`, and a function f at most quadratic in them has
//!
//! `f'(C; C^v) = [f(C + s C^v) − f(C − s C^v)] / 2s`,
//!
//! exact at any s.
//!
//! The maps are frozen and cut every term as they cut the forward: an
//! element they leave out has no first-order value either.
//! `notes/transform_vv.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals, transform_like};
use fb_dlpno_ccsd_gradient::transform_vv::{LikeInputs, transform_like_adjoint};
use fb_dlpno_mp2::eri3::PackedTensor;
use fb_dlpno_mp2_gradient::transform::TransformAdjoint;
use fb_dlpno_mp2_hessian::transform::TransformInputsTangent;
use fb_host_scf::three_center::pair_count;

/// Whether `at_v` has the shapes of `at`'s arguments.
fn shapes_agree(at: &LikeInputs<'_>, at_v: &TransformInputsTangent<'_>) -> bool {
    at_v.eri.len() == pair_count(at.eri.nao()) * at.eri.naux()
        && at_v.c.len() == at.c.len()
        && at_v.paos.len() == at.paos.len()
}

/// The derivative along v of both sets, over the sets' own lists, `C_K`
/// standing for either set's coefficients:
///
/// `(C_Kᵀ I_K C_K)^v = C_Kᵀ I_K^v C_K + C_K^vᵀ I_K C_K + C_Kᵀ I_K C_K^v`.
///
/// `at_v` is what [`fb_dlpno_mp2_hessian::transform::transform_tangent`]
/// takes for `(i μ̃|K)`.
#[debug_requires(shapes_agree(at, at_v), "each tangent has its argument's shape")]
#[must_use]
pub fn transform_like_tangent(
    at: &LikeInputs<'_>,
    at_v: &TransformInputsTangent<'_>,
) -> PairIntegrals {
    let eri_v = PackedTensor::new(at.basis, at.aux, at_v.eri);
    let sets =
        |at: &LikeInputs<'_>| transform_like(at.eri, at.basis, at.aux, at.c, at.paos, &at.maps);
    let mut out = sets(&LikeInputs { eri: &eri_v, ..*at });
    let (c, paos) = (Moved::new(at.c, at_v.c), Moved::new(at.paos, at_v.paos));
    for side in [1.0, -1.0] {
        let term = sets(&LikeInputs {
            c: &c.to(side),
            paos: &paos.to(side),
            ..*at
        });
        add_scaled(&mut out.pao, side * paos.weight, &term.pao);
        add_scaled(&mut out.lmo, side * c.weight, &term.lmo);
    }
    out
}

/// The derivative along v of `transform_like_adjoint(at, sets_bar)`, `P̃̄^v`,
/// `C̄^v` and `Γ^v` **added** to what `out` holds; `sets_bar_v` is
/// `sets_bar`'s derivative, in its layout. With `C_K` either set's
/// coefficients,
///
/// `C̄^v = 2 (I_K C_K X̄^{K,v} + I_K^v C_K X̄^K + I_K C_K^v X̄^K)`,
/// `Γ_K^v = C_K X̄^{K,v} C_Kᵀ + C_K^v X̄^K C_Kᵀ + C_K X̄^K C_K^vᵀ`.
///
/// The result does not depend on the thread count.
#[debug_requires(shapes_agree(at, at_v), "each tangent has its argument's shape")]
#[debug_requires(
    layouts_agree(&sets_bar.pao, &sets_bar_v.pao) && layouts_agree(&sets_bar.lmo, &sets_bar_v.lmo),
    "sets_bar_v has sets_bar's layout"
)]
#[debug_requires(eq!(out.gamma.len(), at_v.eri.len()), "out.gamma is npairs × naux")]
pub fn transform_like_adjoint_tangent(
    at: &LikeInputs<'_>,
    at_v: &TransformInputsTangent<'_>,
    sets_bar: &PairIntegrals,
    sets_bar_v: &PairIntegrals,
    out: &mut TransformAdjoint<'_>,
) {
    transform_like_adjoint(at, sets_bar_v, out);

    // Γ does not read the integrals.
    let mut unread = vec![0.0; out.gamma.len()];
    transform_like_adjoint(
        &LikeInputs {
            eri: &PackedTensor::new(at.basis, at.aux, at_v.eri),
            ..*at
        },
        sets_bar,
        &mut TransformAdjoint {
            c: out.c,
            paos: out.paos,
            gamma: &mut unread,
        },
    );
    drop(unread);

    // The adjoint is linear in the sets', which carries the difference's
    // weights: each set's are its own coefficients'.
    let (c, paos) = (Moved::new(at.c, at_v.c), Moved::new(at.paos, at_v.paos));
    for side in [1.0, -1.0] {
        let mut weighted = PairIntegrals {
            pao: sets_bar.pao.zeroed(),
            lmo: sets_bar.lmo.zeroed(),
        };
        add_scaled(&mut weighted.pao, side * paos.weight, &sets_bar.pao);
        add_scaled(&mut weighted.lmo, side * c.weight, &sets_bar.lmo);
        transform_like_adjoint(
            &LikeInputs {
                c: &c.to(side),
                paos: &paos.to(side),
                ..*at
            },
            &weighted,
            out,
        );
    }
}

/// Coefficients C and their derivative, with the step s at which `s C^v` is
/// of C's size, so that the difference cancels no digits. It is a power of
/// two: scaling by it rounds nothing.
struct Moved<'a> {
    c: &'a [f64],
    c_v: &'a [f64],
    step: f64,
    /// `1 / 2s`, or zero where `C^v` is.
    weight: f64,
}

impl<'a> Moved<'a> {
    fn new(c: &'a [f64], c_v: &'a [f64]) -> Moved<'a> {
        let largest = |x: &[f64]| x.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let (size, size_v) = (largest(c), largest(c_v));
        let step = if size > 0.0 && size_v > 0.0 {
            (size / size_v).log2().round().exp2()
        } else {
            1.0
        };
        Moved {
            c,
            c_v,
            step,
            weight: if size_v > 0.0 { 0.5 / step } else { 0.0 },
        }
    }

    /// `C + side s C^v`.
    fn to(&self, side: f64) -> Vec<f64> {
        let mut out = self.c.to_vec();
        add(&mut out, side * self.step, self.c_v);
        out
    }
}

/// `x += a y`, over one set's lists.
fn add_scaled(x: &mut LikePairs, a: f64, y: &LikePairs) {
    for (x, y) in x.shells.iter_mut().zip(&y.shells) {
        add(&mut x.values, a, &y.values);
    }
}

/// Whether two sets are over the same lists.
fn layouts_agree(x: &LikePairs, y: &LikePairs) -> bool {
    x.shells.len() == y.shells.len()
        && x.shells
            .iter()
            .zip(&y.shells)
            .all(|(x, y)| x.members == y.members && x.values.len() == y.values.len())
}
