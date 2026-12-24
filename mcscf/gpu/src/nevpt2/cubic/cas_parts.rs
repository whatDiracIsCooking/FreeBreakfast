//! One root's CASSCF parts along (κ_nr, c) (`docs/nevpt2_cubic.md`, "One
//! root, assembled", "The κ_oo rows at third order"): `cas`, E_cas's
//! state-specific k = 2, 1 and 0 at the Hessian's CP columns, and
//! `z_terms`, Z's at the Lagrangian's (Z, z), each `(3 n_atom)³` at
//! `(A n + B) n + C`. The CP columns carry no κ_oo, so the two are Ψ^nr's
//! CASSCF share past k = 3, in the CASSCF cubic's global form
//! (`docs/casscf_cubic.md`, "A state average's root"): z·∇_λ E at e^K.
//!
//! Both run over one layout ([`spans`]): the averaged one at one root of
//! weight 1, which `df_cubic`'s z entries take, `cas` at z = z^x = 0.

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::Layout;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::df_cubic::{
    K2Average, K2Inputs, K2Spans, K2Tenants, K10Inputs, K10Spans, K10Tenants, k0, k0_z, k1, k1_z,
    k2_averaged, k2_z,
};

/// The one root's weight.
const ONE: [f64; 1] = [1.0];

/// [`groups`]' layout, the next tenants of `layouts` on gpu0: [`K2Spans`]
/// then [`K10Spans`], at one root of weight 1, for `n_atom` atoms at
/// `(n_mo, n_core, n_act)` orbitals of the manager of `dims` and the
/// root's strings `sets`, the walks in runs of at most `most` atoms. The
/// manager is made at a least holding `df_cubic::response_least`.
///
/// # Errors
/// [`K2Spans::averaged`]'s and [`K10Spans::new`]'s.
pub fn spans(
    (device, pinned): (&mut Layout, &mut Layout),
    (dims, n_atom): (&EriDims, usize),
    orbitals: (usize, usize, usize),
    sets: &(StringSet, StringSet),
    most: usize,
) -> Result<(K2Spans, K10Spans)> {
    let k2 = K2Spans::averaged(
        (&mut *device, &mut *pinned),
        (dims, n_atom),
        orbitals,
        (&sets.0, &sets.1),
        (&ONE, 0),
        most,
    )?;
    let k10 = K10Spans::new(
        (device, pinned),
        (dims, n_atom),
        orbitals,
        sets,
        most,
        Some((&ONE, 0)),
    )?;
    Ok((k2, k10))
}

/// `cas` and `z_terms` (the module's) added into `into`, at `input`'s
/// point and CP columns and the Lagrangian's multiplier `z` (the packed
/// pairs, then the root's CI part), `zero` the null z^x: on gpu0 under the
/// manager's lock and every GPU's, `sigma` and `sets` the root's CI
/// tables, the tenants [`spans`]' carved.
///
/// # Errors
/// `df_cubic`'s k = 2, 1 and 0 and their z entries' (`Unsupported` for a
/// basis past the derivative kernels, before anything is launched).
///
/// # Panics
/// As `df_cubic::k2_averaged`'s, `k1`'s and `k0`'s.
#[debug_requires(eq!(input.point.weights, &ONE[..]), "the point is one root of weight 1")]
#[debug_requires(
    eq!(zero.len(), input.lambda.len())
        && eq!(input.lambda.len() % z.len(), 0)
        && zero.iter().all(|&v| v == 0.0),
    "zero is λ^x's shape, all zero, and z one of its columns"
)]
#[debug_requires(
    eq!(into[0].len(), into[1].len())
        && eq!(into[0].len(), (input.lambda.len() / z.len()).pow(3)),
    "each part is (3 n_atom)³"
)]
#[track_caller]
pub fn groups(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (k2, k10, sigma, sets): (
        &mut K2Tenants<'_>,
        &mut K10Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K2Inputs<'_>,
    (z, zero): (&[f64], &[f64]),
    into: [&mut [f64]; 2],
) -> Status {
    let n3 = input.lambda.len() / z.len();
    let [cas, z_terms] = into;
    for (multiplier, own) in [(&zero[..z.len()], true), (z, false)] {
        let average = K2Average {
            point: input.point,
            rdms: input.rdms,
            z: multiplier,
            zx: zero,
        };
        let operators = K10Inputs {
            basis: input.basis,
            h_c: (input.point.h, input.point.c),
            roots: input.point.roots,
            first: input.first,
            m1: input.fit.1,
            lambda: input.lambda,
            z: Some((multiplier, zero)),
        };
        let k2_tenants = (&mut *k2, &mut *sigma, sets);
        match own {
            true => {
                k2_averaged(manager, dims, held, k2_tenants, input, &average, 0..n3, cas)?;
                k1(manager, dims, held, (&mut *k10, sets), &operators, cas)?;
                k0(
                    manager,
                    dims,
                    held,
                    (&mut *k10, sets),
                    &operators,
                    0..n3,
                    cas,
                )?;
            }
            false => {
                k2_z(
                    manager,
                    dims,
                    held,
                    k2_tenants,
                    input,
                    &average,
                    0..n3,
                    z_terms,
                )?;
                k1_z(manager, dims, held, (&mut *k10, sets), &operators, z_terms)?;
                k0_z(manager, dims, held, (&mut *k10, sets), &operators, z_terms)?;
            }
        }
    }
    Ok(())
}
