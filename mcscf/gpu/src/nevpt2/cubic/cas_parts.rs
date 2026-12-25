//! The CASSCF parts along (κ_nr, c) at one root or a state average
//! (`docs/nevpt2_cubic.md`, "One root, assembled", "A QD state", "The κ_oo
//! rows at third order"): `cas`, E_cas's state-specific k = 2, 1 and 0 at
//! the Hessian's CP columns (one root's alone), and `z_terms`, Z's at the
//! Lagrangian's (Z, {z_r}, Θ), each `(3 n_atom)³` at `(A n + B) n + C`.
//! The CP columns carry no κ_oo, so the two are Ψ^nr's CASSCF share past
//! k = 3, in the CASSCF cubic's global form (`docs/casscf_cubic.md`, "A
//! state average's root"): z·∇_λ E at e^K.
//!
//! Both run over one layout ([`spans`]): the averaged one at the point's
//! weights, which `df_cubic`'s z entries take, `cas` at z = z^x = 0.
//!
//! **An equal pair's θ is no parameter of these parts.** [`groups`] takes
//! λ^x and z at every pair's rotation, as k = 1 and 0 lay them out, and
//! hands k = 2 its own layout at the weights, Θ at the rotating pairs
//! alone. k = 2 has no slot for an equal pair's θ, and
//! k = 1 and 0 are given it zero, so the three agree. At an equal-weight
//! state average the energy E_SA, and with it g_SA, is invariant under a
//! rotation among the equal-weight roots: the rotation is no CASSCF
//! parameter, g_SA has no row for it, and Z's terms along it vanish. The
//! QD coupling across such a pair is ζ's, the multiplier of its
//! ⟨c_s|H|c_r⟩, whose shares are `qd_body::casscf`'s
//! (`docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third order":
//! the equal pairs' multiplier ζ unturned).
//!
//! Eq. koo3's Ψ^nr is in the own frame; its difference from the two is
//! the multiplier term at ½ λ_M^C ([`frame_multipliers`]). The rest of
//! eq. koo3 is the multiplier term at λ̃^C = λ^C + ([κ_oo^C, Z], 0) +
//! ½ λ_M^C, which [`frame_multipliers`] at κ_oo^C + ½ κ_nr^C forms, and
//! the κ_oo rows ([`rows`]).

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::Layout;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::nevpt2::cubic::koo::koo_rows;
use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;

use crate::df_cubic::{
    K2Average, K2Inputs, K2Spans, K2Tenants, K10Inputs, K10Spans, K10Tenants, k0, k0_z, k1, k1_z,
    k2_averaged, k2_z,
};

/// [`groups`]' layout, the next tenants of `layouts` on gpu0: [`K2Spans`]
/// then [`K10Spans`], averaged at `weights` (at root 0 of them; `[1.0]`
/// one root's), for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
/// the manager of `dims` and the roots' strings `sets`, the walks in runs
/// of at most `most` atoms. The manager is made at a least holding
/// `df_cubic::response_least`.
///
/// # Errors
/// [`K2Spans::averaged`]'s and [`K10Spans::new`]'s.
pub fn spans(
    (device, pinned): (&mut Layout, &mut Layout),
    (dims, n_atom): (&EriDims, usize),
    orbitals: (usize, usize, usize),
    sets: &(StringSet, StringSet),
    weights: &[f64],
    most: usize,
) -> Result<(K2Spans, K10Spans)> {
    let k2 = K2Spans::averaged(
        (&mut *device, &mut *pinned),
        (dims, n_atom),
        orbitals,
        (&sets.0, &sets.1),
        (weights, 0),
        most,
    )?;
    let k10 = K10Spans::new(
        (device, pinned),
        (dims, n_atom),
        orbitals,
        sets,
        most,
        Some((weights, 0)),
    )?;
    Ok((k2, k10))
}

/// `cas` and `z_terms` (the module's) added into `into`, at `input`'s
/// point and CP columns and the Lagrangian's multiplier `z` in the
/// operator's layout at every pair's rotation (the packed pairs, every
/// root's CI rows, then Θ at every pair r < s; an equal pair's taken as
/// zero, the module's), `zero` the null z^x: on
/// gpu0 under the manager's lock and every GPU's, `sigma` and `sets` the
/// roots' CI tables, the tenants [`spans`]' carved. At a state average
/// the point is the average's and `cas`, root I's own terms at I's
/// one-hot point, is not taken: `into[0]` is left as it is.
///
/// # Errors
/// `df_cubic`'s k = 2, 1 and 0 and their z entries' (`Unsupported` for a
/// basis past the derivative kernels, before anything is launched).
///
/// # Panics
/// As `df_cubic::k2_averaged`'s, `k1`'s and `k0`'s.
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
    let weights = input.point.weights;
    let one_root = weights.len() == 1;
    let size = z.len();
    // k = 1 and 0 at every pair, an equal pair's Θ zero; k = 2 at the
    // weights' rotating pairs.
    let ((lambda_every, lambda_weights), (z_every, z_weights)) = (
        at_weights(input.lambda, size, weights),
        at_weights(z, size, weights),
    );
    let (zero_every, zero_weights) = (&zero[..lambda_every.len()], &zero[..lambda_weights.len()]);
    let narrowed = K2Inputs {
        lambda: &lambda_weights,
        ..*input
    };
    let null = (&zero_every[..size], &zero_weights[..z_weights.len()]);
    for ((multiplier_every, multiplier_weights), own) in
        [(null, true), ((&z_every[..], &z_weights[..]), false)]
    {
        if own && !one_root {
            continue;
        }
        let average = K2Average {
            point: input.point,
            rdms: input.rdms,
            z: multiplier_weights,
            zx: zero_weights,
        };
        let operators = K10Inputs {
            basis: input.basis,
            h_c: (input.point.h, input.point.c),
            roots: input.point.roots,
            first: input.first,
            m1: input.fit.1,
            lambda: &lambda_every,
            z: Some((multiplier_every, zero_every)),
        };
        let input = &narrowed;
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

/// `columns`, each `size` long at every pair's rotation of `weights`, as
/// [`groups`]' consumers take them (the module's): at every pair with an
/// equal pair's Θ zero, and at the weights' rotating pairs alone.
fn at_weights(columns: &[f64], size: usize, weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let r = weights.len();
    let head = size - r * (r - 1) / 2;
    let kept = head + rotating_pairs(weights).filter(|&p| p).count();
    #[allow(
        clippy::disallowed_macros,
        reason = "a column a coordinate in each layout, small host stacks"
    )]
    let (mut every, mut narrow) = (
        vec![0.0; columns.len()],
        vec![0.0; columns.len() / size * kept],
    );
    for ((from, to), short) in columns
        .chunks_exact(size)
        .zip(every.chunks_exact_mut(size))
        .zip(narrow.chunks_exact_mut(kept))
    {
        to[..head].copy_from_slice(&from[..head]);
        short[..head].copy_from_slice(&from[..head]);
        let mut slot = head;
        for (at, rotates) in rotating_pairs(weights).enumerate() {
            if rotates {
                to[head + at] = from[head + at];
                short[slot] = from[head + at];
                slot += 1;
            }
        }
    }
    (every, narrow)
}

/// Each coordinate's frame multiplier λ_M^C (`docs/nevpt2_cubic.md`, "The
/// κ_oo rows at third order", eq. frame) in the operator's layout at
/// `weights`, `count + n_roots dim + n_Θ` a coordinate: M = [κ^C, K(Z)]'s
/// nonredundant block packed by `pairs`; its active block X carried to
/// each root c_r (`roots` side by side over the strings `sets`,
/// `Layout::Full`'s determinants) as X̂ c_r = Σ_tu X_tu E_tu c_r, its
/// part off every root in root r's CI rows and its part along c_s,
/// Θ_sr = ⟨c_s|X̂|c_r⟩, at each rotating pair r < s
/// (`zvector::rotating_pairs`; an equal pair has no row); its inactive
/// block dropped. `kappa` is the coordinates' κ, `n_mo²` column-major
/// each, and `z` the Lagrangian's packed orbital multiplier.
///
/// ```
/// use fb_ci::strings::StringSet;
/// use fb_mcscf::nevpt2::cubic::cas_parts::frame_multipliers;
/// use fb_mcscf::orbital_pairs::Pairs;
///
/// // One core, two active of one electron a spin, one virtual: with no κ
/// // there is no frame, at one root or at two of unequal weights (Θ a row).
/// let (m, pairs) = (4, Pairs::new(4, 1, 2).unwrap());
/// let set = StringSet::new(2, 1).unwrap();
/// let z = vec![0.5; pairs.count()];
/// let kappa = vec![0.0; m * m];
/// let one = [1.0, 0.0, 0.0, 0.0];
/// let got = frame_multipliers(&pairs, (m, 1, 2), &kappa, &z, (&one, &[1.0], (&set, &set)));
/// assert_eq!(got, vec![0.0; pairs.count() + 4]);
/// let two = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
/// let got = frame_multipliers(&pairs, (m, 1, 2), &kappa, &z, (&two, &[0.6, 0.4], (&set, &set)));
/// assert_eq!(got, vec![0.0; pairs.count() + 8 + 1]);
/// ```
#[debug_requires(eq!(z.len(), pairs.count()), "z is the packed orbital multiplier")]
#[debug_requires(
    eq!(kappa.len() % (n_mo * n_mo), 0),
    "the κ stack is whole coordinates"
)]
#[debug_requires(
    le!(1, weights.len())
        && eq!(roots.len(), weights.len() * sets.0.count() * sets.1.count())
        && eq!(sets.0.n_orbitals(), n_act)
        && eq!(sets.1.n_orbitals(), n_act),
    "a root a weight, each over the active strings' determinants"
)]
#[debug_requires(lt!(n_core + n_act, n_mo + 1), "the core and active orbitals are of n_mo")]
#[must_use]
pub fn frame_multipliers(
    pairs: &Pairs,
    (n_mo, n_core, n_act): (usize, usize, usize),
    kappa: &[f64],
    z: &[f64],
    (roots, weights, sets): (&[f64], &[f64], (&StringSet, &StringSet)),
) -> Vec<f64> {
    let (m, m2) = (n_mo, n_mo * n_mo);
    let nr = weights.len();
    let (count, lr) = (pairs.count(), roots.len());
    let dim = lr / nr;
    let rotating: Vec<bool> = rotating_pairs(weights).collect();
    let size = count + lr + rotating.iter().filter(|&&r| r).count();
    let k = kappa.len().checked_div(m2).unwrap_or(0);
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
    let root = |r: usize| &roots[r * dim..][..dim];
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    #[allow(clippy::disallowed_macros, reason = "the k columns on the host")]
    let mut out = vec![0.0; k * size];
    #[allow(clippy::disallowed_macros, reason = "an n_act² block on the host")]
    let mut x = vec![0.0; n_act * n_act];
    #[allow(
        clippy::disallowed_macros,
        reason = "each root's ⟨c_s|X̂|c_r⟩ on the host"
    )]
    let mut along = vec![0.0; nr * nr];
    for (kappa, column) in kappa.chunks(m2).zip(out.chunks_mut(size)) {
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
        let (ci, theta) = column[count..].split_at_mut(lr);
        for (r, block) in ci.chunks_mut(dim).enumerate() {
            excite(&x, n_act, (root(r), sets), block);
            for s in 0..nr {
                along[s + nr * r] = dot(root(s), block);
            }
            for s in 0..nr {
                let o = along[s + nr * r];
                block.iter_mut().zip(root(s)).for_each(|(b, c)| *b -= o * c);
            }
        }
        let ordered = (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
        let kept = ordered.zip(&rotating).filter(|(_, rotates)| **rotates);
        for (slot, ((r, s), _)) in theta.iter_mut().zip(kept) {
            *slot = along[s + nr * r];
        }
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

/// Eq. koo3's rows (`koo::koo_rows`) at the source term `x_n`, the
/// coordinates' `kappa` (κ_nr, κ_oo), `n_mo²` column-major each, and W^A
/// from each coordinate's packed covectors over `pairs`, half of each on
/// its entry of ∇_K's antisymmetric matrix: `shares` b^A's E_cas and Z
/// shares, in the own frame along the whole x^A, and `gamma` the CASSCF
/// operator's orbital rows at λ^A, with at an equal-weight average ζ^A's
/// ∇_K T, Σ_sr ζ^A_sr g^(sr). W^A is their sum plus [M_A, G] on the
/// nonredundant block, M_A = κ_oo^A + ½ κ_nr^A and G = −½ (X_N − X_Nᵀ)
/// (`docs/nevpt2_cubic.md`, "The κ_oo rows at third order", eq. wsh).
///
/// ```
/// use fb_mcscf::nevpt2::cubic::cas_parts::rows;
/// use fb_mcscf::orbital_pairs::Pairs;
///
/// // With no κ_oo there are no rows.
/// let (m, pairs) = (4, Pairs::new(4, 1, 2).unwrap());
/// let x_n: Vec<f64> = (0..m * m).map(|e| e as f64).collect();
/// let zero = vec![0.0; m * m];
/// let covector = vec![0.5; pairs.count()];
/// let got = rows(&pairs, m, &x_n, (&zero, &zero), (&covector, &covector));
/// assert_eq!(got, vec![0.0]);
/// ```
#[debug_requires(eq!(x_n.len(), n_mo * n_mo), "X_N is n_mo²")]
#[debug_requires(
    eq!(kappa.0.len() % (n_mo * n_mo), 0)
        && eq!(kappa.1.len(), kappa.0.len())
        && eq!(covectors.0.len(), kappa.0.len() / (n_mo * n_mo) * pairs.count())
        && eq!(covectors.1.len(), covectors.0.len()),
    "the stacks are whole coordinates"
)]
#[must_use]
pub fn rows(
    pairs: &Pairs,
    n_mo: usize,
    x_n: &[f64],
    kappa: (&[f64], &[f64]),
    covectors: (&[f64], &[f64]),
) -> Vec<f64> {
    let (m, count) = (n_mo, pairs.count());
    let (shares, gamma) = covectors;
    let g = |p: usize, q: usize| -0.5 * (x_n[p + m * q] - x_n[q + m * p]);
    let turn = |a: usize, p: usize, q: usize| {
        let at = |r: usize, s: usize| {
            let e = a * m * m + r + m * s;
            kappa.1[e] + 0.5 * kappa.0[e]
        };
        (0..m)
            .map(|r| at(p, r) * g(r, q) - g(p, r) * at(r, q))
            .sum::<f64>()
    };
    #[allow(clippy::disallowed_macros, reason = "the k W^A on the host")]
    let mut w = vec![0.0; kappa.0.len()];
    for (a, block) in w.chunks_mut(m * m).enumerate() {
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    let v = 0.5 * (shares[a * count + at] + gamma[a * count + at]) + turn(a, p, q);
                    block[p + m * q] = v;
                    block[q + m * p] = -v;
                }
            }
        }
    }
    koo_rows(m, x_n, kappa, &w)
}

#[cfg(test)]
mod tests {
    use fb_ci::strings::StringSet;

    use super::{at_weights, excite, frame_multipliers};
    use crate::orbital_pairs::Pairs;

    /// At an equal pair the column's Θ is zero at every pair and gone at
    /// the weights'; the rotating pairs' and the head pass through, and one
    /// root's columns are left as they are.
    #[test]
    fn an_equal_pairs_theta_is_zero_at_every_pair_and_gone_at_the_weights() {
        // Two columns: a head of two, then Θ at (0, 1), (0, 2), (1, 2).
        let columns = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let (every, narrow) = at_weights(&columns, 5, &[0.4, 0.4, 0.2]);
        assert_eq!(every, [1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 0.0, 9.0, 10.0]);
        assert_eq!(narrow, [1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 9.0, 10.0]);
        let (every, narrow) = at_weights(&columns, 5, &[0.5, 0.3, 0.2]);
        assert_eq!((&every[..], &narrow[..]), (&columns[..], &columns[..]));
        let (every, narrow) = at_weights(&columns[..4], 2, &[1.0]);
        assert_eq!((&every[..], &narrow[..]), (&columns[..4], &columns[..4]));
    }

    /// At one root the frame's CI rows are X̂ c₀ itself, ⟨c₀|X̂|c₀⟩ = 0 (X
    /// antisymmetric), within 1e-14 of the largest: the one-root output.
    #[test]
    #[allow(clippy::disallowed_macros, reason = "a test's host arrays")]
    fn at_one_root_the_ci_rows_are_the_excitation() {
        let (m, nc, a) = (6, 1, 3);
        let pairs = Pairs::new(m, nc, a).unwrap();
        let set = StringSet::new(a, 2).unwrap();
        let dim = set.count() * set.count();
        let seeded = |k: usize, salt: f64| -> Vec<f64> {
            (0..k).map(|i| ((i as f64 + 1.0) * salt).sin()).collect()
        };
        let mut kappa = seeded(m * m, 0.37);
        for q in 0..m {
            for p in 0..=q {
                let v = kappa[p + m * q];
                kappa[q + m * p] = -v;
                if p == q {
                    kappa[p + m * q] = 0.0;
                }
            }
        }
        let z = seeded(pairs.count(), 0.61);
        let mut c0 = seeded(dim, 0.53);
        let norm = c0.iter().map(|c| c * c).sum::<f64>().sqrt();
        c0.iter_mut().for_each(|c| *c /= norm);
        let got = frame_multipliers(&pairs, (m, nc, a), &kappa, &z, (&c0, &[1.0], (&set, &set)));
        assert_eq!(got.len(), pairs.count() + dim);
        // X: M's active block, M = [κ, K(Z)], as the function forms it.
        let mut zk = vec![0.0; m * m];
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    zk[p + m * q] = z[at];
                    zk[q + m * p] = -z[at];
                }
            }
        }
        let mut x = vec![0.0; a * a];
        for u in 0..a {
            for t in 0..a {
                let (p, q) = (nc + t, nc + u);
                x[t + a * u] = (0..m)
                    .map(|r| kappa[p + m * r] * zk[r + m * q] - zk[p + m * r] * kappa[r + m * q])
                    .sum();
            }
        }
        let mut want = vec![0.0; dim];
        excite(&x, a, (&c0, (&set, &set)), &mut want);
        let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let off = (got[pairs.count()..].iter().zip(&want))
            .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        assert!(largest > 0.1, "the excitation is not empty: {largest}");
        assert!(off <= 1e-14 * largest, "off {off:e} of {largest:e}");
    }
}
