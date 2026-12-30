//! Builds the CASSCF parts along (κ_nr, c) at one root or a state average
//! (`docs/nevpt2_cubic.md`, "One root, assembled", "A QD state", "The κ_oo
//! rows at third order").
//!
//! They are `cas`, E_cas's state-specific k = 2, 1 and 0 at the Hessian's
//! CP columns (one root's alone), and `z_terms`, Z's at the Lagrangian's
//! (Z, {z_r}, Θ), each `(3 n_atom)³` at `(A n + B) n + C`. The CP columns
//! carry no κ_oo, so the two are Ψ^nr's CASSCF share past k = 3, in the
//! CASSCF cubic's global form (`docs/casscf_cubic.md`, "A state average's
//! root"): z·∇_λ E at e^K.
//!
//! Both run over one layout ([`spans`]): the averaged one at the point's
//! weights, which `df_cubic`'s z entries take, `cas` at z = z^x = 0.
//!
//! **An equal pair's θ is a column's and no multiplier's.** E_SA is
//! invariant under a rotation among equal-weight roots, so g_SA has no row
//! for it and Z's Θ is zero there ([`groups`]' contract): the pair's
//! multiplier is ζ, of ⟨c_s|H|c_r⟩, whose shares are `qd_body::casscf`'s.
//! But the CP columns turn those roots, θ^x keeping ⟨c_s|H|c_r⟩ zero along
//! the path, and in the global chart d/dε E_SA(e^{x + ελ}) θ^x and z_r do
//! not commute: ½ [θ^x, z] is a CI generator past the roots. So all of
//! k = 2, 1 and 0 take λ^x with every pair's θ
//! (`df_cubic::K2Spans::with_every_rotation`), as E_ρ's and T's parts do.
//!
//! Eq. koo3's Ψ^nr is in the own frame; its difference from the two is
//! the multiplier term at ½ λ_M^C ([`frame_multipliers`]). The rest of
//! eq. koo3 is the multiplier term at λ̃^C = λ^C + ([κ_oo^C, Z], 0) +
//! ½ λ_M^C, which [`frame_multipliers`] at κ_oo^C + ½ κ_nr^C forms, and
//! the κ_oo rows ([`rows`]). At a state average λ̃^C has the CI chart's
//! share too ([`chart_multipliers`]), and ζ^C its equal pairs'
//! ([`zeta_shifts`]).

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::Layout;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::nevpt2::cubic::koo::koo_rows;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

use fb_mcscf::df_cubic::{
    K2Average, K2Inputs, K2Spans, K2Tenants, K10Inputs, K10Spans, K10Tenants, k0, k0_z, k1, k1_z,
    k2_averaged, k2_z,
};

/// Lays out [`groups`], the next tenants of `layouts` on gpu0: [`K2Spans`]
/// then [`K10Spans`].
///
/// They are averaged at `weights` (at root 0 of them; `[1.0]` one root's),
/// for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of the manager
/// of `dims` and the roots' strings `sets`, the walks in runs of at most
/// `most` atoms. The manager is made at a least holding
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
    )?
    .with_every_rotation();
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

/// Adds the parts `cas` and `z_terms` (the module's) into `into`.
///
/// They are taken at `input`'s point and CP columns and the Lagrangian's
/// multiplier `z` in the operator's layout at every pair's rotation (the
/// packed pairs, every root's CI rows, then Θ at every pair r < s; an
/// equal pair's zero, the module's), `zero` the null z^x: on gpu0 under
/// the manager's lock and every GPU's, `sigma` and `sets` the roots' CI
/// tables, the tenants [`spans`]' carved. At a state average the point is
/// the average's and `cas`, root I's own terms at I's one-hot point, is
/// not taken: `into[0]` is left as it is.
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
    rotating_pairs(input.point.weights)
        .zip(&z[z.len() - input.point.weights.len() * (input.point.weights.len() - 1) / 2..])
        .all(|(rotates, &theta)| rotates || theta == 0.0),
    "z has no Θ at an equal pair"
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
    for (multiplier, own) in [(&zero[..z.len()], true), (z, false)] {
        if own && !one_root {
            continue;
        }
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

/// Returns each coordinate's frame multiplier λ_M^C in the operator's
/// layout at `weights` (`docs/nevpt2_cubic.md`, "The κ_oo rows at third
/// order", eq. frame).
///
/// It is `count + n_roots dim + n_Θ` a coordinate: M = [κ^C, K(Z)]'s
/// nonredundant block packed by `pairs`; its active block X carried to
/// each root c_r (`roots` side by side over the strings `sets`,
/// `Layout::Full`'s determinants) as X̂ c_r = Σ_tu X_tu E_tu c_r, its part
/// off every root in root r's CI rows and its part along c_s, Θ_sr =
/// ⟨c_s|X̂|c_r⟩, at each rotating pair r < s (`zvector::rotating_pairs`;
/// an equal pair has no row); its inactive block dropped. `kappa` is the
/// coordinates' κ, `n_mo²` column-major each, and `z` the Lagrangian's
/// packed orbital multiplier.
///
/// ```
/// use fb_ci::strings::StringSet;
/// use fb_mrpt::nevpt2::cubic::cas_parts::frame_multipliers;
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
    #[expect(clippy::disallowed_macros, reason = "the k columns on the host")]
    let mut out = vec![0.0; k * size];
    #[expect(clippy::disallowed_macros, reason = "an n_act² block on the host")]
    let mut x = vec![0.0; n_act * n_act];
    #[expect(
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

/// Returns each coordinate's CI-chart multiplier at a state average, in
/// the operator's layout at every pair's rotation, its orbital rows zero.
///
/// It is the CI half of what the multiplier term's λ̃^C adds to λ^C when
/// λ^C is solved over the Rayleigh rows `Σ_r 2 w_r z_r·(H − E_r) c_r +
/// Σ_{r<s} 2 (w_r − w_s) Θ_sr ⟨c_s|H|c_r⟩` at z_r held, and Z's k = 2, 1
/// and 0 ([`groups`]) are along the global chart d/dε E_SA(e^{x + ελ}).
/// With (ξ^C, Θ^C) a column of `columns` and (z, Θ) the Lagrangian's `z`,
/// over `third_derivative`'s chart (c_r gains ξ_r + Σ_s Θ_sr c_s, Θ
/// antisymmetric):
///
/// ```text
/// root r's CI rows:  ½ Σ_s (ξ^C_s Θ_sr − Θ^C_sr z_s)
/// pair r < s:        ½ (w_r + w_s)/(w_r − w_s) (ξ^C_s·z_r + ξ^C_r·z_s) + ½ [Θ^C, Θ]_sr
/// ```
///
/// Θ is a multiplier at the rotating pairs alone (`zvector::rotating_pairs`),
/// so an equal pair's of `z` is taken as zero and its row is zero, the
/// pair's part being ζ's ([`zeta_shifts`]); Θ^C is every pair's.
///
/// Zero at one root. `columns` and `z` are in the operator's layout: the
/// `count` packed pairs, which are not read, every root's CI rows side by
/// side, `lr` in all and each off every root, then Θ_sr at every pair
/// r < s. The CI rows of both are the parameters ξ_r themselves, no weight
/// in them.
///
/// ```
/// use fb_mrpt::nevpt2::cubic::cas_parts::chart_multipliers;
///
/// // Two roots e₀ and e₁ of three determinants, one packed pair:
/// // ξ^C_1 = z_0 = e₂, so the pair's row is ½ (¾ + ¼)/(¾ − ¼) = 1.
/// let z = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
/// let column = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
/// let got = chart_multipliers((1, 6), &column, &z, &[0.75, 0.25]);
/// assert_eq!(got, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
/// ```
#[debug_requires(
    le!(1, weights.len()) && eq!(lr % weights.len(), 0),
    "the CI rows are whole roots"
)]
#[debug_requires(
    eq!(z.len(), count + lr + weights.len() * (weights.len() - 1) / 2)
        && eq!(columns.len() % z.len(), 0),
    "z is one column of the operator's layout and the stack whole ones"
)]
#[must_use]
pub fn chart_multipliers(
    (count, lr): (usize, usize),
    columns: &[f64],
    z: &[f64],
    weights: &[f64],
) -> Vec<f64> {
    let (nr, size) = (weights.len(), z.len());
    let dim = lr / nr;
    let ordered = || (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
    // A column's Θ whole, Θ_sr at `s + nr r`.
    let whole = |column: &[f64]| {
        #[expect(clippy::disallowed_macros, reason = "an n_roots² block on the host")]
        let mut theta = vec![0.0; nr * nr];
        for ((r, s), &v) in ordered().zip(&column[count + lr..]) {
            theta[s + nr * r] = v;
            theta[r + nr * s] = -v;
        }
        theta
    };
    let mut theta = whole(z);
    for ((r, s), rotates) in ordered().zip(rotating_pairs(weights)) {
        if !rotates {
            (theta[s + nr * r], theta[r + nr * s]) = (0.0, 0.0);
        }
    }
    #[expect(clippy::disallowed_macros, reason = "the k columns on the host")]
    let mut out = vec![0.0; columns.len()];
    for (column, into) in columns.chunks(size).zip(out.chunks_mut(size)) {
        let theta_c = whole(column);
        let xi = |r: usize| &column[count + r * dim..][..dim];
        let z = |r: usize| &z[count + r * dim..][..dim];
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let (ci, pairs) = into[count..].split_at_mut(lr);
        for (r, block) in ci.chunks_mut(dim).enumerate() {
            for s in 0..nr {
                let (t, tc) = (theta[s + nr * r], theta_c[s + nr * r]);
                for ((o, x), z) in block.iter_mut().zip(xi(s)).zip(z(s)) {
                    *o += 0.5 * (x * t - tc * z);
                }
            }
        }
        let kept = ordered().zip(rotating_pairs(weights));
        for (o, ((r, s), _)) in (pairs.iter_mut().zip(kept)).filter(|(_, (_, rotates))| *rotates) {
            let (wr, ws) = (weights[r], weights[s]);
            let (a_sr, b_rs) = (dot(xi(s), z(r)), dot(xi(r), z(s)));
            let bracket: f64 = (0..nr)
                .map(|t| {
                    theta_c[s + nr * t] * theta[t + nr * r]
                        - theta[s + nr * t] * theta_c[t + nr * r]
                })
                .sum();
            *o = 0.5 * (a_sr - b_rs) + (wr * b_rs + ws * a_sr) / (wr - ws) + 0.5 * bracket;
        }
    }
    out
}

/// Returns each coordinate's shift of ζ^C at the equal pairs, a value a
/// pair r < s in ζ's layout and zero at a rotating pair.
///
/// It is [`chart_multipliers`]' pair row where 2 (w_r − w_s) ⟨c_s|H|c_r⟩
/// is no row of g_SA. The Rayleigh rows at z_r held have z_r's part along
/// the moved c_s, which leaves 2 (w_r ξ_s·z_r + w_s ξ_r·z_s) ⟨c_s|H|c_r⟩
/// to first order, so the multiplier term takes ζ's constraint at ζ^C plus
///
/// ```text
/// 2 (w_r ξ^C_s·z_r + w_s ξ^C_r·z_s)
/// ```
///
/// the limit of 2 (w_r − w_s) times the rotating pair's row. `columns` and
/// `z` are [`chart_multipliers`]'.
///
/// ```
/// use fb_mrpt::nevpt2::cubic::cas_parts::zeta_shifts;
///
/// // Two roots e₀ and e₁ of three determinants at equal weights, one
/// // packed pair: ξ^C_1 = z_0 = e₂, so the shift is 2 · ½.
/// let z = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
/// let column = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
/// assert_eq!(zeta_shifts((1, 6), &column, &z, &[0.5, 0.5]), [1.0]);
/// assert_eq!(zeta_shifts((1, 6), &column, &z, &[0.75, 0.25]), [0.0]);
/// ```
#[debug_requires(
    le!(1, weights.len()) && eq!(lr % weights.len(), 0),
    "the CI rows are whole roots"
)]
#[debug_requires(
    eq!(z.len(), count + lr + weights.len() * (weights.len() - 1) / 2)
        && eq!(columns.len() % z.len(), 0),
    "z is one column of the operator's layout and the stack whole ones"
)]
#[must_use]
pub fn zeta_shifts(
    (count, lr): (usize, usize),
    columns: &[f64],
    z: &[f64],
    weights: &[f64],
) -> Vec<f64> {
    let nr = weights.len();
    let dim = lr / nr;
    let along = |column: &[f64], s: usize, r: usize| -> f64 {
        let (xi, z) = (&column[count + s * dim..], &z[count + r * dim..]);
        xi[..dim].iter().zip(&z[..dim]).map(|(x, z)| x * z).sum()
    };
    let mut out = Vec::new();
    for column in columns.chunks(z.len()) {
        let ordered = (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
        out.extend(
            ordered
                .zip(rotating_pairs(weights))
                .map(|((r, s), rotates)| {
                    let held = weights[r] * along(column, s, r) + weights[s] * along(column, r, s);
                    if rotates { 0.0 } else { 2.0 * held }
                }),
        );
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

/// Returns Eq. koo3's rows (`koo::koo_rows`) at the source term `x_n`, the
/// coordinates' `kappa` and W^A from each coordinate's packed covectors
/// over `pairs`.
///
/// `kappa` is (κ_nr, κ_oo), `n_mo²` column-major each. The covectors, half
/// of each on its entry of ∇_K's antisymmetric matrix, are `shares` b^A's
/// E_cas and Z shares, in the own frame along the whole x^A, and `gamma`
/// the CASSCF operator's orbital rows at λ^A, with at an equal-weight
/// average ζ^A's ∇_K T, Σ_sr ζ^A_sr g^(sr). W^A is their sum plus [M_A, G]
/// on the nonredundant block, M_A = κ_oo^A + ½ κ_nr^A and G = −½ (X_N −
/// X_Nᵀ) (`docs/nevpt2_cubic.md`, "The κ_oo rows at third order", eq.
/// wsh).
///
/// ```
/// use fb_mrpt::nevpt2::cubic::cas_parts::rows;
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
    #[expect(clippy::disallowed_macros, reason = "the k W^A on the host")]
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
#[expect(clippy::disallowed_macros, reason = "the tests' host arrays")]
mod tests {
    use fb_ci::strings::StringSet;
    use fb_core::dense::{ascending, jacobi, matmul};
    use fb_core::stencil::SECOND_7;
    use fb_core::testing::Seeded;

    use super::{chart_multipliers, excite, frame_multipliers, zeta_shifts};
    use fb_mcscf::orbital_pairs::Pairs;
    use fb_mcscf::zvector::rotating_pairs;

    /// At one root the frame's CI rows are X̂ c₀ itself, ⟨c₀|X̂|c₀⟩ = 0 (X
    /// antisymmetric), within 1e-14 of the largest: the one-root output.
    #[test]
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

    /// The model's determinants, and the packed pairs ahead of the CI rows.
    const N: usize = 8;
    const COUNT: usize = 2;

    /// A dense symmetric H over [`N`] determinants, `roots` its chosen
    /// eigenvectors side by side at `weights`: E_SA(x) = Σ_r w_r
    /// ⟨c_r|e^−A H e^A|c_r⟩ at a generator A.
    struct Model {
        h: Vec<f64>,
        roots: Vec<f64>,
        weights: Vec<f64>,
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    fn norm(a: &[f64]) -> f64 {
        dot(a, a).sqrt()
    }

    impl Model {
        fn new(seed: &mut Seeded, picks: &[usize], weights: &[f64]) -> Self {
            let h = seed.symmetric(N);
            let (mut a, mut v) = (h.clone(), vec![0.0; N * N]);
            jacobi(&mut a, &mut v, N);
            let order = ascending(&a, N);
            Self {
                h,
                roots: (picks.iter())
                    .flat_map(|&p| v[N * order[p]..][..N].to_vec())
                    .collect(),
                weights: weights.to_vec(),
            }
        }

        fn ordered(&self) -> Vec<(usize, usize)> {
            let n = self.weights.len();
            (0..n)
                .flat_map(|r| (r + 1..n).map(move |s| (r, s)))
                .collect()
        }

        /// A seeded column of the operator's layout, each root's CI rows
        /// off every root; the orbital rows are drawn too, to be ignored.
        fn column(&self, seed: &mut Seeded) -> Vec<f64> {
            let nr = self.weights.len();
            let mut x = seed.uniform(COUNT + nr * N + self.ordered().len());
            for row in x[COUNT..COUNT + nr * N].chunks_mut(N) {
                for c in self.roots.chunks(N) {
                    let along = dot(c, row);
                    row.iter_mut().zip(c).for_each(|(x, c)| *x -= along * c);
                }
            }
            x
        }

        /// A column's generator, `N²` column-major: A = Σ_r (ξ_r c_rᵀ −
        /// c_r ξ_rᵀ) + Σ_rs c_s Θ_sr c_rᵀ.
        fn generator(&self, column: &[f64]) -> Vec<f64> {
            let mut a = vec![0.0; N * N];
            let mut add = |x: &[f64], y: &[f64], f: f64| {
                for j in 0..N {
                    for i in 0..N {
                        a[i + N * j] += f * (x[i] * y[j] - y[i] * x[j]);
                    }
                }
            };
            let c: Vec<&[f64]> = self.roots.chunks(N).collect();
            let theta = COUNT + self.roots.len();
            for (xi, c) in column[COUNT..theta].chunks(N).zip(&c) {
                add(xi, c, 1.0);
            }
            for ((r, s), &t) in self.ordered().into_iter().zip(&column[theta..]) {
                add(c[s], c[r], t);
            }
            a
        }

        /// e^X's roots and d/dε e^{X + εM}'s at ε = 0, by the series and
        /// its derivative term by term.
        fn moved(&self, x: &[f64], m: &[f64]) -> (Vec<f64>, Vec<f64>) {
            let nr = self.weights.len();
            let (mut term, mut slope) = (self.roots.clone(), vec![0.0; N * nr]);
            let (mut c, mut d) = (term.clone(), slope.clone());
            for k in 1..30 {
                let scale = 1.0 / f64::from(k);
                let (xs, mt) = (matmul(x, &slope, N, N, nr), matmul(m, &term, N, N, nr));
                slope = xs.iter().zip(&mt).map(|(a, b)| scale * (a + b)).collect();
                term = matmul(x, &term, N, N, nr);
                term.iter_mut().for_each(|t| *t *= scale);
                c.iter_mut().zip(&term).for_each(|(c, t)| *c += t);
                d.iter_mut().zip(&slope).for_each(|(d, s)| *d += s);
            }
            (c, d)
        }

        /// The Rayleigh rows at `lambda` held less the global chart's
        /// d/dε E_SA(e^{x + ε λ}), at the generator `x`.
        fn forms_differ(&self, x: &[f64], lambda: &[f64]) -> f64 {
            let nr = self.weights.len();
            let (c, d) = self.moved(x, &self.generator(lambda));
            let hc = matmul(&self.h, &c, N, N, nr);
            let row = |v: &[f64], r: usize| v[N * r..][..N].to_vec();
            let mut out = 0.0;
            for (r, w) in self.weights.iter().enumerate() {
                let (z, hc, c) = (row(&lambda[COUNT..], r), row(&hc, r), row(&c, r));
                out += 2.0 * w * (dot(&z, &hc) - dot(&c, &hc) * dot(&z, &c));
                out -= 2.0 * w * dot(&row(&d, r), &hc);
            }
            for ((r, s), t) in (self.ordered().into_iter()).zip(&lambda[COUNT + N * nr..]) {
                let w = self.weights[r] - self.weights[s];
                out += 2.0 * w * t * dot(&row(&c, s), &row(&hc, r));
            }
            out
        }

        /// ∇²E_SA(a, b) at the roots: Σ_r w_r (2 (A c)·H (B c) + c·H (AB +
        /// BA) c).
        fn hessian(&self, a: &[f64], b: &[f64]) -> f64 {
            let on = |m: &[f64], v: &[f64]| matmul(m, v, N, N, 1);
            (self.weights.iter().zip(self.roots.chunks(N)))
                .map(|(w, c)| {
                    let (ac, bc, hc) = (on(a, c), on(b, c), on(&self.h, c));
                    let second = dot(&hc, &on(a, &bc)) + dot(&hc, &on(b, &ac));
                    w * (2.0 * dot(&ac, &on(&self.h, &bc)) + second)
                })
                .sum()
        }
    }

    impl Model {
        /// D_𝒦 ⟨c_s|H|c_r⟩ at the generator `a` = 𝒦, a value a pair r < s.
        fn couplings_slope(&self, a: &[f64]) -> Vec<f64> {
            let nr = self.weights.len();
            let (hc, ac) = (
                matmul(&self.h, &self.roots, N, N, nr),
                matmul(a, &self.roots, N, N, nr),
            );
            let at = |v: &[f64], r: usize| v[N * r..][..N].to_vec();
            (self.ordered().into_iter())
                .map(|(r, s)| dot(&at(&ac, s), &at(&hc, r)) + dot(&at(&hc, s), &at(&ac, r)))
                .collect()
        }
    }

    /// The identity [`chart_multipliers`] and [`zeta_shifts`] are defined
    /// by, at two seeded directions 𝒦 of one stack, with `z`'s CI rows and Θ each kept or
    /// zeroed: ½ d²/dt² of the Rayleigh rows less the global chart's along
    /// t𝒦 is ∇²E_SA(𝒦, M^𝒦 λ), M^𝒦 λ the first function's, plus the
    /// second's ζ shifts on D_𝒦 ⟨c_s|H|c_r⟩ (the first derivative is zero
    /// whatever M is, the point being stationary). λ has no Θ at an equal
    /// pair; 𝒦 has.
    ///
    /// **The bar.** With κ = ‖𝒦‖_F/√2 ≥ ‖𝒦‖₂, the difference f(t) is a
    /// sum of exponentials of frequency at most 3κ (E_r c_r's three e^{t𝒦}),
    /// bounded by F = ‖H‖_F (Σ_r 2 w_r (2 ‖z_r‖ + ‖Λ‖_F) + Σ_{r<s}
    /// 2 |w_r − w_s| |Θ_sr|), so |f⁽⁸⁾| ≤ (3κ)⁸ F by Bernstein, and
    /// `SECOND_7`'s truncation is at most h⁶ (3κ)⁸ F Σ_k |w_k| k⁸ / (8! W).
    /// One value of f, three products of order N deep past the series, is
    /// within 8 N ε F, and the stencil carries that to
    /// 8 N ε F Σ_k |w_k| / (W h²). The ladder's three steps are each held
    /// at their own bar.
    fn the_forms_differ_by_the_output(weights: &[f64], (keep_z, keep_theta): (bool, bool)) {
        let mut seed = Seeded::splitmix64(20_261_225);
        let nr = weights.len();
        let model = Model::new(&mut seed, &[0, 3, 6][..nr], weights);
        let mut lambda = model.column(&mut seed);
        let theta = COUNT + N * nr;
        if !keep_z {
            lambda[COUNT..theta].fill(0.0);
        }
        if !keep_theta {
            lambda[theta..].fill(0.0);
        }
        for (t, rotates) in lambda[theta..].iter_mut().zip(rotating_pairs(weights)) {
            *t *= f64::from(u8::from(rotates));
        }
        let columns = [model.column(&mut seed), model.column(&mut seed)].concat();
        let shifts = zeta_shifts((COUNT, N * nr), &columns, &lambda, weights);
        let n_pairs = model.ordered().len();
        let got = chart_multipliers((COUNT, N * nr), &columns, &lambda, weights);
        assert_eq!(got.len(), columns.len());
        for ((column, got), shift) in (columns.chunks(lambda.len()))
            .zip(got.chunks(lambda.len()))
            .zip(shifts.chunks(n_pairs))
        {
            assert_eq!(got[..COUNT], [0.0; COUNT], "the orbital rows are zero");
            let along = model.generator(column);
            let want = model.hessian(&along, &model.generator(got))
                + dot(shift, &model.couplings_slope(&along));

            let mut size = 0.0;
            for (w, z) in weights.iter().zip(lambda[COUNT..].chunks(N)) {
                size += 2.0 * w * (2.0 * norm(z) + norm(&model.generator(&lambda)));
            }
            for ((r, s), t) in model.ordered().into_iter().zip(&lambda[theta..]) {
                size += 2.0 * (weights[r] - weights[s]).abs() * t.abs();
            }
            size *= norm(&model.h);
            let frequency = 3.0 * norm(&along) / 2.0_f64.sqrt();
            let over = f64::from(SECOND_7.denominator());
            let moment = |p: i32| -> f64 {
                (SECOND_7.points().iter())
                    .map(|&(k, w)| f64::from(w.abs()) * f64::from(k).powi(p))
                    .sum::<f64>()
                    / over
            };
            for scaled in [0.2, 0.1, 0.05] {
                let h = scaled / frequency;
                let half = 0.5
                    * SECOND_7.accumulate(h, |k| {
                        let t = f64::from(k) * h;
                        let x: Vec<f64> = along.iter().map(|a| t * a).collect();
                        [model.forms_differ(&x, &lambda)]
                    })[0];
                let truncation = h.powi(6) * frequency.powi(8) * size * moment(8) / 40_320.0;
                let rounding = 8.0 * N as f64 * f64::EPSILON * size * moment(0) / (h * h);
                let bar = 0.5 * (truncation + rounding);
                println!("h {h:.2e}: {half:.12e} against {want:.12e}, bar {bar:.1e}");
                assert!(
                    (half - want).abs() <= bar,
                    "h {h:e}: {half:e} against {want:e}, past the bar {bar:.1e}"
                );
                assert!(
                    want.abs() > 1e3 * bar,
                    "{want:e} is not past the bar {bar:.1e}"
                );
            }
        }
    }

    #[test]
    fn at_three_roots_the_chart_is_the_two_forms_second_difference() {
        the_forms_differ_by_the_output(&[0.5, 0.3, 0.2], (true, true));
    }

    #[test]
    fn at_two_roots_the_chart_is_the_two_forms_second_difference() {
        the_forms_differ_by_the_output(&[0.6, 0.4], (true, true));
    }

    /// Three equal weights: every pair's part is ζ's.
    #[test]
    fn at_equal_weights_the_pairs_part_is_a_shift_of_zeta() {
        the_forms_differ_by_the_output(&[1.0 / 3.0; 3], (true, true));
    }

    /// One equal pair of three: both functions at once, [Θ^C, Θ] and Θ^C z
    /// taking the equal pair's Θ^C.
    #[test]
    fn at_mixed_weights_the_two_functions_share_the_pairs() {
        the_forms_differ_by_the_output(&[0.4, 0.4, 0.2], (true, true));
    }

    /// The equal pairs' shift is the rotating pairs' limit: at weights
    /// (⅓ + δ, ⅓, ⅓ − δ), 2 (w_r − w_s) times a pair's row is off the shift
    /// at ⅓ each by a term linear in δ, [Θ^C, Θ]'s and the weights' own, so
    /// halving δ halves it, within 1e-12: the rounding of values of order
    /// one over the division by w_r − w_s ≥ 1/128.
    #[test]
    fn the_rotating_pairs_rows_tend_to_the_shift() {
        let mut seed = Seeded::splitmix64(20_261_226);
        let third = 1.0 / 3.0;
        let model = Model::new(&mut seed, &[0, 3, 6], &[third; 3]);
        let (lambda, column) = (model.column(&mut seed), model.column(&mut seed));
        let limit = zeta_shifts((COUNT, 3 * N), &column, &lambda, &[third; 3]);
        let off = |delta: f64| -> Vec<f64> {
            let w = [third + delta, third, third - delta];
            let rows = chart_multipliers((COUNT, 3 * N), &column, &lambda, &w);
            (model.ordered().into_iter().zip(&rows[COUNT + 3 * N..]))
                .zip(&limit)
                .map(|(((r, s), row), limit)| 2.0 * (w[r] - w[s]) * row - limit)
                .collect()
        };
        let (coarse, fine) = (off(1.0 / 64.0), off(1.0 / 128.0));
        for ((coarse, fine), limit) in coarse.iter().zip(&fine).zip(&limit) {
            println!("limit {limit:e}: off {coarse:e}, {fine:e}");
            assert!(limit.abs() > 1e-3 && fine.abs() > 1e-6, "neither is zero");
            assert!((coarse - 2.0 * fine).abs() <= 1e-12, "linear in δ");
        }
    }

    /// The z rows' terms gone: ½ Σ_s ξ^C_s Θ_sr and ½ [Θ^C, Θ] alone.
    #[test]
    fn with_no_z_the_chart_is_the_pairs_terms() {
        the_forms_differ_by_the_output(&[0.5, 0.3, 0.2], (false, true));
    }

    /// Θ's terms gone: −½ Σ_s Θ^C_sr z_s and the pairs' ξ^C·z alone, which
    /// the Hessian, zero between the CI rows and Θ at eigenvectors, holds
    /// as their sum.
    #[test]
    fn with_no_theta_the_chart_is_the_ci_rows_terms() {
        the_forms_differ_by_the_output(&[0.5, 0.3, 0.2], (true, false));
    }

    /// At two roots the rotations commute, and at one there is no chart.
    #[test]
    fn two_roots_rotations_commute_and_one_root_has_no_chart() {
        // One determinant past the roots, no CI rows: Θ and Θ^C alone.
        let theta = |t: f64| [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t];
        let got = chart_multipliers((0, 6), &theta(0.7), &theta(-0.4), &[0.6, 0.4]);
        assert_eq!(got, [0.0; 7]);
        let got = chart_multipliers((1, 3), &[0.3, 0.0, 0.5, 0.2], &[0.9, 0.0, 0.1, 0.8], &[1.0]);
        assert_eq!(got, [0.0; 4]);
    }
}
