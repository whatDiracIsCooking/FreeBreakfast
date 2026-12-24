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
//!
//! Eq. koo3's Ψ^nr is in the own frame; its difference from the two is
//! the multiplier term at ½ λ_M^C ([`frame_multipliers`]).

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, lt};
use fb_core_gpu::budget::Layout;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::orbital_pairs::Pairs;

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
                k1(
                    manager,
                    dims,
                    held,
                    (&mut *k10, sets),
                    &operators,
                    0..n3,
                    cas,
                )?;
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

/// Each coordinate's frame multiplier λ_M^C (`docs/nevpt2_cubic.md`, "The
/// κ_oo rows at third order") in the operator's layout, `count + dim` a
/// coordinate: M = [κ_nr^C, K(Z)]'s nonredundant block packed by `pairs`,
/// then its active block X carried to the root `c0` as X̂ c₀ = Σ_tu X_tu
/// E_tu c₀ over the strings `sets` (`Layout::Full`'s determinants), its
/// inactive block dropped. `kappa_nr` is the coordinates' κ_nr, `n_mo²`
/// column-major each, and `z` the Lagrangian's packed orbital multiplier.
///
/// ```
/// use fb_ci::strings::StringSet;
/// use fb_mcscf::nevpt2::cubic::cas_parts::frame_multipliers;
/// use fb_mcscf::orbital_pairs::Pairs;
///
/// // One core, two active of one electron a spin, one virtual: with no κ
/// // there is no frame.
/// let (m, pairs) = (4, Pairs::new(4, 1, 2).unwrap());
/// let set = StringSet::new(2, 1).unwrap();
/// let c0 = [1.0, 0.0, 0.0, 0.0];
/// let z = vec![0.5; pairs.count()];
/// let got = frame_multipliers(&pairs, (m, 1, 2), &vec![0.0; m * m], &z, (&c0, (&set, &set)));
/// assert_eq!(got, vec![0.0; pairs.count() + 4]);
/// ```
#[debug_requires(eq!(z.len(), pairs.count()), "z is the packed orbital multiplier")]
#[debug_requires(
    eq!(kappa_nr.len() % (n_mo * n_mo), 0),
    "the κ_nr stack is whole coordinates"
)]
#[debug_requires(
    eq!(c0.len(), sets.0.count() * sets.1.count())
        && eq!(sets.0.n_orbitals(), n_act)
        && eq!(sets.1.n_orbitals(), n_act),
    "the root is over the active strings' determinants"
)]
#[debug_requires(lt!(n_core + n_act, n_mo + 1), "the core and active orbitals are of n_mo")]
#[must_use]
pub fn frame_multipliers(
    pairs: &Pairs,
    (n_mo, n_core, n_act): (usize, usize, usize),
    kappa_nr: &[f64],
    z: &[f64],
    (c0, sets): (&[f64], (&StringSet, &StringSet)),
) -> Vec<f64> {
    let (m, m2) = (n_mo, n_mo * n_mo);
    let (count, dim) = (pairs.count(), c0.len());
    let k = kappa_nr.len().checked_div(m2).unwrap_or(0);
    #[allow(clippy::disallowed_methods, reason = "K(Z), n_mo² on the host")]
    let zk: Vec<f64> = (0..m2)
        .map(|e| {
            let (p, q) = (e % m, e / m);
            match (pairs.position(p, q), pairs.position(q, p)) {
                (Some(at), _) => z[at],
                (_, Some(at)) => -z[at],
                _ => 0.0,
            }
        })
        .collect();
    #[allow(clippy::disallowed_macros, reason = "the k columns on the host")]
    let mut out = vec![0.0; k * (count + dim)];
    #[allow(clippy::disallowed_macros, reason = "an n_act² block on the host")]
    let mut x = vec![0.0; n_act * n_act];
    for (kappa, column) in kappa_nr.chunks(m2).zip(out.chunks_mut(count + dim)) {
        let at = |p: usize, q: usize| -> f64 {
            (0..m)
                .map(|r| kappa[p + m * r] * zk[r + m * q] - zk[p + m * r] * kappa[r + m * q])
                .sum()
        };
        for q in 0..m {
            for p in q + 1..m {
                if let Some(pos) = pairs.position(p, q) {
                    column[pos] = at(p, q);
                }
            }
        }
        for u in 0..n_act {
            for t in 0..n_act {
                x[t + n_act * u] = at(n_core + t, n_core + u);
            }
        }
        excite(&x, n_act, (c0, sets), &mut column[count..]);
    }
    out
}

/// Σ_tu X_tu E_tu c added into `into`, X `n_act²` column-major (X_tu at
/// `t + n_act u`), c over `sets`' determinants at `I_α n_β + I_β`:
/// E_tu = a†_tα a_uα + a†_tβ a_uβ by each string's replacement list.
fn excite(
    x: &[f64],
    n_act: usize,
    (c, (alpha, beta)): (&[f64], (&StringSet, &StringSet)),
    into: &mut [f64],
) {
    let n_beta = beta.count();
    for ia in 0..alpha.count() {
        for link in alpha.replacements(ia) {
            let Ok(ja) = usize::try_from(link.target) else {
                continue;
            };
            if link.target == u32::MAX {
                continue;
            }
            let w = f64::from(link.sign) * x[usize::from(link.p) + n_act * usize::from(link.q)];
            for ib in 0..n_beta {
                into[ja * n_beta + ib] += w * c[ia * n_beta + ib];
            }
        }
    }
    for ib in 0..n_beta {
        for link in beta.replacements(ib) {
            let Ok(jb) = usize::try_from(link.target) else {
                continue;
            };
            if link.target == u32::MAX {
                continue;
            }
            let w = f64::from(link.sign) * x[usize::from(link.p) + n_act * usize::from(link.q)];
            for ia in 0..alpha.count() {
                into[ia * n_beta + jb] += w * c[ia * n_beta + ib];
            }
        }
    }
}
