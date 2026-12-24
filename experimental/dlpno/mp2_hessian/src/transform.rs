//! The sparse transformation to first order, and its adjoint's tangent
//! (#6102; `../README.md`, "The Hessian", "The forward tangents").
//!
//! The slabs are linear in each of `(μν|K)`, `C_loc` and `P̃`, and each
//! output of the adjoint in three of those and the slabs' `w`. So both
//! tangents are sums of the functions they differentiate, one argument
//! replaced by its derivative along v:
//!
//! - [`transform_tangent`], of `fb_dlpno_mp2::transform::transform`;
//! - [`transform_adjoint_tangent`], of
//!   `fb_dlpno_mp2_gradient::transform::transform_adjoint`.
//!
//! The maps are frozen and cut every term as they cut the forward: an
//! element they leave out has no first-order value either.
//! `notes/transform.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_mp2::eri3::PackedTensor;
use fb_dlpno_mp2::transform::{Slab, transform};
use fb_dlpno_mp2_gradient::transform::{TransformAdjoint, TransformInputs, transform_adjoint};
use fb_host_scf::three_center::pair_count;

use crate::pno::add;

/// The derivatives along v of the three arguments of
/// [`TransformInputs`] that move.
#[derive(Clone, Copy, Debug)]
pub struct TransformInputsTangent<'a> {
    /// `(μν|K)^v`, `npairs × naux` in `IntegralsTangent::eri`'s layout.
    pub eri: &'a [f64],
    /// `C_loc^v`, `nao × n_lmo`.
    pub c: &'a [f64],
    /// `P̃^v`, `nao × n_pao`.
    pub paos: &'a [f64],
}

/// Whether `at_v` has the shapes of `at`'s arguments.
fn shapes_agree(at: &TransformInputs<'_>, at_v: &TransformInputsTangent<'_>) -> bool {
    at_v.eri.len() == pair_count(at.eri.nao()) * at.eri.naux()
        && at_v.c.len() == at.c.len()
        && at_v.paos.len() == at.paos.len()
}

/// The slabs' derivative along v, over the slabs' own lists:
///
/// `B^v = B[I^v; C, P̃] + B[I; C^v, P̃] + B[I; C, P̃^v]`.
#[debug_requires(shapes_agree(at, at_v), "each tangent has its argument's shape")]
#[must_use]
pub fn transform_tangent(at: &TransformInputs<'_>, at_v: &TransformInputsTangent<'_>) -> Vec<Slab> {
    let eri_v = PackedTensor::new(at.basis, at.aux, at_v.eri);
    let slabs = |at: &TransformInputs<'_>| {
        transform(at.eri, at.basis, at.aux, at.c, at.paos, &at.maps).slabs
    };
    let mut out = slabs(&TransformInputs { eri: &eri_v, ..*at });
    let moved = [
        TransformInputs { c: at_v.c, ..*at },
        TransformInputs {
            paos: at_v.paos,
            ..*at
        },
    ];
    for at in &moved {
        for (sum, term) in out.iter_mut().zip(slabs(at)) {
            add(&mut sum.values, 1.0, &term.values);
        }
    }
    out
}

/// The derivative along v of `transform_adjoint(at, slabs_bar)`, `C̄^v`,
/// `P̃̄^v` and `Γ^v` accumulated into `out`, each a buffer of
/// [`TransformAdjoint`]'s; `slabs_bar_v` is `slabs_bar`'s derivative, in its
/// layout. Written as `[w; I, C, P̃]`,
///
/// `C̄^v  = C̄[w^v; I, P̃] + C̄[w; I^v, P̃] + C̄[w; I, P̃^v]`,
/// `P̃̄^v  = P̃̄[w^v; I, C] + P̃̄[w; I^v, C] + P̃̄[w; I, C^v]`,
/// `Γ^v  = Γ[w^v; C, P̃] + Γ[w; C^v, P̃] + Γ[w; C, P̃^v]`:
///
/// four adjoints, each output a replaced argument does not reach dropped.
/// The result does not depend on the thread count.
#[debug_requires(shapes_agree(at, at_v), "each tangent has its argument's shape")]
#[debug_requires(
    slabs_bar.len() == slabs_bar_v.len()
        && slabs_bar.iter().zip(slabs_bar_v).all(|(w, w_v)| w.len() == w_v.len()),
    "slabs_bar_v has slabs_bar's layout"
)]
#[debug_requires(eq!(out.gamma.len(), at_v.eri.len()), "out.gamma is npairs × naux")]
pub fn transform_adjoint_tangent(
    at: &TransformInputs<'_>,
    at_v: &TransformInputsTangent<'_>,
    slabs_bar: &[Vec<f64>],
    slabs_bar_v: &[Vec<f64>],
    out: &mut TransformAdjoint<'_>,
) {
    transform_adjoint(at, slabs_bar_v, out);

    // Γ does not read the integrals.
    let mut unread = vec![0.0; out.gamma.len()];
    transform_adjoint(
        &TransformInputs {
            eri: &PackedTensor::new(at.basis, at.aux, at_v.eri),
            ..*at
        },
        slabs_bar,
        &mut TransformAdjoint {
            c: out.c,
            paos: out.paos,
            gamma: &mut unread,
        },
    );
    drop(unread);

    // Nor C̄ the LMOs, nor P̃̄ the PAOs.
    let mut unread = vec![0.0; out.c.len()];
    transform_adjoint(
        &TransformInputs { c: at_v.c, ..*at },
        slabs_bar,
        &mut TransformAdjoint {
            c: &mut unread,
            paos: out.paos,
            gamma: out.gamma,
        },
    );
    let mut unread = vec![0.0; out.paos.len()];
    transform_adjoint(
        &TransformInputs {
            paos: at_v.paos,
            ..*at
        },
        slabs_bar,
        &mut TransformAdjoint {
            c: out.c,
            paos: &mut unread,
            gamma: out.gamma,
        },
    );
}
