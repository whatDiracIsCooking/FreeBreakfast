//! `tools/atomic_cd`: acCD's auxiliary (density-fitting) shells for an
//! element from its orbital shells, the uncontracted selection (Lehtola,
//! J. Chem. Theory Comput. 17, 6886 (2021), Sec. 3) and its SVD contraction
//! against the atom's own orbital products (Lehtola, J. Chem. Theory
//! Comput. 19, 6242 (2023), after Kállay's natural auxiliary functions).
//! Host code that links nothing; the contraction's integrals are
//! `one_center`'s.
//!
//! **Candidates.** The orbital shells are uncontracted to their distinct
//! `(l, exponent)` primitives; contraction coefficients play no role. Every
//! unordered pair of them, a primitive with itself included, is a product
//! `r^(la+lb) exp(-(a+b) r²)` times two real spherical harmonics, which
//! couples to every target l with `|la − lb| ≤ l ≤ la + lb` and `la + lb + l`
//! even (the Gaunt rule). Each such l gets one candidate from the pair, the
//! pure spherical Gaussian `r^l exp(−ζ r²)` of the product's `⟨r⟩`
//! (Lehtola's Eq. 16): `ζ = s² (a + b)` with
//! `s = Γ(l+2) Γ(L+3/2) / (Γ(L+2) Γ(l+3/2)) = Π_{k=l}^{L−1} (k + 3/2)/(k + 2)`,
//! `L = la + lb`, so `ζ = a + b` exactly at `l = L`. Candidates are sorted
//! ascending and one within `1e-12` relative of the previous kept is dropped.
//!
//! **The metric.** Two same-center unit-normalized pure-l Gaussians have the
//! Coulomb integral `sech(ln(a/b)/2)^(l+1/2)`, the same for every m: a
//! function of the log-exponent spacing alone, with a diagonal of exactly 1.
//!
//! **The selection.** A pivoted Cholesky of each l's metric, the largest
//! diagonal residual (the first, on a tie) the next pivot, stops once every
//! residual is below `primitive_candidate_threshold`, a relative residual
//! since the diagonal is 1; the pivots are that l's shells. Every target l
//! from 0 to `2 l_obs` is decomposed (`l_obs` the element's highest orbital
//! l), capped at [`MAX_L`], the aux ceiling of the energy kernels,
//! unless `max_l` says otherwise or Lehtola 2023's Eq. 9 cap `prune_l`
//! lowers it. The cap binds only where the orbital set has h or above, which
//! no carried set does (cc-pVTZ's Sc–Zn, with g, reach it exactly), and each
//! element it binds on is logged at `info`,
//! `Fe: aux truncated at l=8 (full span 10)`.
//!
//! **The defaults.** [`contracted_shells`] at
//! [`PRIMITIVE_CANDIDATE_THRESHOLD`] and [`CONTRACTION_THRESHOLD`], with no
//! `max_l` and no `prune_l`, is the one per-element generator of the
//! `*-acCD-6-6` sets: `tools/stamps`' `free-breakfast-accd` writes each
//! committed set with it, so a carried orbital set's generated aux set is
//! its committed one, shell for shell.
//!
//! **The contraction.** The pivots fit every candidate product, but the
//! atom's actual orbital products use little of that span. Over the atom's
//! own orbital functions, each contraction normalized exactly, take
//! `I[μν, P] = (μν|P)` for every orbital pair and the pivots `P` of one l,
//! Coulomb-orthonormalize the aux side, `J = I X` with `Xᵀ V X = 1`,
//! `V = (P|Q)`, and keep the right singular vectors `w` of `J` whose
//! `s² ≥ contraction_threshold`: dropping a direction of `JᵀJ` changes a
//! fitted `(μν|κλ)` by at most its `s²`. On one center `V` and `JᵀJ` couple
//! only one `(l, m)`, the same block for every m, so the first component of
//! each pivot is the whole problem, and each l becomes one general
//! contraction, `X w` per kept vector, over normalized primitives.
//! `JᵀJ` is never formed: the SVD is one-sided Jacobi on `J`. `X` is taken
//! from `V` scaled to unit diagonal: near-duplicate pivots (Fe p: 4.334e6
//! and 4.316e6) push `V`'s condition number to 1e14, which leaves
//! `contract.py`'s unscaled `V^{-1/2}` good to about 1e-3; any `X` with
//! `Xᵀ V X = 1` gives the same functions. Both decompositions sweep in a
//! fixed order on one thread, and each function's largest-magnitude
//! coefficient is made positive, so the output is the same bytes on every
//! run.
//!
//! | Python (`tools/atomic_cd`) | Here |
//! |---|---|
//! | `cli.build_aux_shells(element, basis, threshold, max_l, prune_l)`, no contraction, unscreened (`--no-contract`) | [`uncontracted_shells`], `--threshold` named `primitive_candidate_threshold` |
//! | `eri_quartet.primitives`, `all_pairs` | `primitives`, and the pair loop of `candidates` |
//! | `compact.effective_exponent` | `effective_exponent`, the Γ ratio as its finite product, not through `lgamma` |
//! | `compact.build_candidates`, `coulomb_metric`, `pruned_max_l` | the private functions `candidates`, `metric`, `pruned_max_l` |
//! | `cholesky.pivoted_cholesky` | `pivots` |
//! | `compact.to_aux_shells` | each l's pivots as one-primitive [`ShellStamp`]s, tightest first |
//! | `cli.build_aux_shells(..., contract_threshold)`, unscreened | [`contracted_shells`], `--contract-threshold` named `contraction_threshold` |
//! | `cli.THRESHOLD`, `cli.CONTRACT_THRESHOLD` (1e-7 and 1e-5) | [`PRIMITIVE_CANDIDATE_THRESHOLD`] and [`CONTRACTION_THRESHOLD`], both 1e-6, the `*-acCD-6-6` sets' setting |
//! | `aux_set.py`'s `--max-l 6` | [`MAX_L`], the default cap, l = 8, read from the energy kernels' header |
//! | `aux_set.aux_set`, every element of a document | `tools/stamps`' `free-breakfast-accd` |
//! | `contract.contract` | `contraction`, with `V` scaled to unit diagonal before its eigendecomposition and the sign fixed |
//! | `contract._inverse_sqrt` (`numpy.linalg.eigh`), `numpy.linalg.svd` | `atomic_scf::svd`'s `jacobi_eigen` (the atomic SCF's) and `jacobi_svd` |
//! | `--screen` (`eri_quartet.screen_pairs`, aCD) | not ported: it never shrank the contracted set and cost accuracy (`tools/atomic_cd/README.md`) |
//! | `compact.reconstruction_error`, `AccdResult.vectors` | nothing: a diagnostic no caller reads |

use std::f64::consts::{PI, SQRT_2};

use contracts::debug_requires;
use fb_basis::molecule::atom::Element;
use fb_basis::{Primitive, Shell, ShellStamp};
use fb_core::primitives::double_factorial_odd;
use fb_core::types::Double3;

use crate::atomic_scf::svd::{jacobi_eigen, jacobi_svd};
use crate::one_center::{three_center, two_center};

/// The default `primitive_candidate_threshold`, the `*-acCD-6-6` sets' first
/// `6`.
pub const PRIMITIVE_CANDIDATE_THRESHOLD: f64 = 1e-6;

/// The default `contraction_threshold`, the `*-acCD-6-6` sets' second `6`.
pub const CONTRACTION_THRESHOLD: f64 = 1e-6;

/// The highest target l when no `max_l` is given, l = 8: the energy
/// kernels' aux ceiling, `FB_THREE_CENTER_AUX_MAX_MOMENTUM`, read from
/// `integrals/kernels/eri/density_fitting/three_center/three_center.h` as
/// this crate compiles, since a crate that links nothing cannot take it from
/// `fb-integrals-sys`. Every set within it serves the energy; the gradient
/// and Hessian refuse one past their own, lower aux ceiling
/// (`FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM`), which a set over a g
/// orbital basis passes, but they refuse that orbital g shell first.
///
/// ```
/// assert_eq!(fb_stamps::accd::MAX_L, 8);
/// ```
pub const MAX_L: i32 = header_value(
    include_str!("../../integrals/kernels/eri/density_fitting/three_center/three_center.h"),
    b"#define FB_THREE_CENTER_AUX_MAX_MOMENTUM ((int32_t)",
);

/// The decimal that follows `prefix` in `header`, up to its `)`: a C
/// header's `#define NAME ((int32_t)N)`, read at compile time, so a header
/// that lost the define fails the build.
const fn header_value(header: &str, prefix: &[u8]) -> i32 {
    let text = header.as_bytes();
    let mut at = 0;
    while at + prefix.len() <= text.len() {
        let mut k = 0;
        while k < prefix.len() && text[at + k] == prefix[k] {
            k += 1;
        }
        if k == prefix.len() {
            let mut value = 0;
            let mut digit = at + k;
            while digit < text.len() && text[digit].is_ascii_digit() {
                value = (value * 10) + (text[digit] - b'0') as i32;
                digit += 1;
            }
            if digit > at + k && digit < text.len() && text[digit] == b')' {
                return value;
            }
            break;
        }
        at += 1;
    }
    panic!("the header has no such #define of an integer")
}

/// Two candidate exponents closer than this, relative, are one candidate.
const DUPLICATE_RTOL: f64 = 1e-12;

/// Eigenvalues of the unit-diagonal metric below this, relative to the
/// largest, leave `V^{-1/2}`: `contract.py`'s `_METRIC_RCOND`.
const METRIC_RCOND: f64 = 1e-14;

/// The uncontracted acCD auxiliary shells of element `z` with orbital
/// `shells` (one element's, as [`fb_basis::BasisStamp::shells_for`] gives
/// them): per target l ascending, the pivots of that l's candidate metric at
/// `primitive_candidate_threshold`, each a one-primitive shell of coefficient
/// 1 over the normalized primitive, as a basis file's coefficients are,
/// tightest first.
///
/// The target l run from 0 to `max_l`, default `2 l_obs` with `l_obs` the
/// highest l of `shells`, capped at [`MAX_L`] and logged where the cap binds
/// (module doc); `prune_l = Some(l_inc)` caps them further at
/// Lehtola 2023's Eq. 9, `max(2 l_occ, l_occ + l_obs + l_inc)`, `l_occ` the
/// neutral atom's highest occupied l. A target l with no candidate gives no
/// shell.
#[debug_requires(!shells.is_empty(), "the element has orbital shells")]
#[debug_requires(primitive_candidate_threshold > 0.0, "the threshold is positive")]
#[debug_requires(max_l.is_none_or(|l| l >= 0), "max_l is not negative")]
#[debug_requires(prune_l.is_none_or(|l| l >= 0), "prune_l is not negative")]
pub fn uncontracted_shells(
    z: i32,
    shells: &[ShellStamp],
    primitive_candidate_threshold: f64,
    max_l: Option<i32>,
    prune_l: Option<i32>,
) -> Vec<ShellStamp> {
    selection(z, shells, primitive_candidate_threshold, max_l, prune_l)
        .0
        .into_iter()
        .flat_map(|(l, exponents)| {
            exponents.into_iter().map(move |exponent| {
                ShellStamp::new(
                    l,
                    vec![Primitive {
                        exponent,
                        coefficient: 1.0,
                    }],
                )
            })
        })
        .collect()
}

/// The contracted acCD auxiliary shells of element `z` with orbital
/// `shells`: [`uncontracted_shells`]' pivots at
/// `primitive_candidate_threshold`, `max_l` (default `2 l_obs` capped at
/// [`MAX_L`]) and `prune_l`, then per l one
/// general contraction over that l's pivots (module doc), one shell per
/// singular value `s` of `J` with `s² ≥ contraction_threshold`, largest
/// first, each over the l's exponents tightest first with coefficients over
/// normalized primitives, as a basis file's are, and its largest-magnitude
/// coefficient positive (the first such, on a tie). An l whose every `s²`
/// falls below `contraction_threshold` gives no shell.
///
/// At the defaults this is the element's `*-acCD-6-6` set, the one
/// `tools/stamps`' `free-breakfast-accd` writes, function for function
/// within 1e-8 in the Coulomb norm ([`coulomb_distance`]; the same bytes on
/// the machine that wrote it):
///
/// ```
/// use fb_stamps::accd::{CONTRACTION_THRESHOLD, PRIMITIVE_CANDIDATE_THRESHOLD, contracted_shells, coulomb_distance};
///
/// let orbital = fb_io::basis::resolve_basis("cc-pvdz").unwrap();
/// let aux = contracted_shells(
///     1,
///     orbital.shells_for(1).unwrap(),
///     PRIMITIVE_CANDIDATE_THRESHOLD,
///     CONTRACTION_THRESHOLD,
///     None,
///     None,
/// );
/// let committed = fb_io::basis::resolve_aux_basis("cc-pvdz-accd-6-6").unwrap();
/// let committed = committed.shells_for(1).unwrap();
/// assert_eq!(aux.len(), committed.len());
/// for (mine, theirs) in aux.iter().zip(committed) {
///     assert!(coulomb_distance(mine, theirs) <= 1e-8);
/// }
/// ```
#[debug_requires(!shells.is_empty(), "the element has orbital shells")]
#[debug_requires(primitive_candidate_threshold > 0.0, "the threshold is positive")]
#[debug_requires(contraction_threshold > 0.0, "the contraction threshold is positive")]
#[debug_requires(max_l.is_none_or(|l| l >= 0), "max_l is not negative")]
#[debug_requires(prune_l.is_none_or(|l| l >= 0), "prune_l is not negative")]
pub fn contracted_shells(
    z: i32,
    shells: &[ShellStamp],
    primitive_candidate_threshold: f64,
    contraction_threshold: f64,
    max_l: Option<i32>,
    prune_l: Option<i32>,
) -> Vec<ShellStamp> {
    let (pivots, _) = selection(z, shells, primitive_candidate_threshold, max_l, prune_l);
    contraction(shells, &pivots, contraction_threshold).0
}

/// The Coulomb norm `√(δᵀ V δ)` of the difference `δ` of two contracted
/// functions over the same normalized primitives, `V` their unit-diagonal
/// metric (module doc): the norm in which each of [`contracted_shells`]'
/// functions is a unit vector, and the one an acCD set is held to, since
/// its ill-conditioned contraction can move a coefficient by more than the
/// function moves. The exponents are `theirs`'.
///
/// A function is at no distance from itself, and one coefficient moved
/// moves it:
///
/// ```
/// use fb_basis::ShellStamp;
/// use fb_stamps::accd::coulomb_distance;
///
/// let a = ShellStamp::zipped(1, &[4.0, 1.0], &[0.6, 0.5]);
/// let b = ShellStamp::zipped(1, &[4.0, 1.0], &[0.6, 0.5 + 1e-6]);
/// assert_eq!(coulomb_distance(&a, &a), 0.0);
/// assert!(coulomb_distance(&a, &b) > 0.0);
/// ```
#[debug_requires(
    mine.angular_momentum() == theirs.angular_momentum(),
    "the two functions share a momentum"
)]
#[debug_requires(
    mine.nprimitives() == theirs.nprimitives(),
    "the two functions share their primitives"
)]
pub fn coulomb_distance(mine: &ShellStamp, theirs: &ShellStamp) -> f64 {
    let exponents: Vec<f64> = theirs.primitives().iter().map(|p| p.exponent).collect();
    let v = first_component_metric(&pivot_shells(theirs.angular_momentum(), &exponents));
    let k = exponents.len();
    let delta: Vec<f64> = mine
        .primitives()
        .iter()
        .zip(theirs.primitives())
        .map(|(p, q)| p.coefficient - q.coefficient)
        .collect();
    let mut norm2 = 0.0;
    for q in 0..k {
        for p in 0..k {
            norm2 += delta[p] * v[p + (k * q)] * delta[q];
        }
    }
    norm2.max(0.0).sqrt()
}

/// Per target l with a pivot, the pivots' exponents, tightest first, and
/// the smallest relative margin `|d − τ| / τ` of a diagonal residual the
/// stopping test read: each pivot's, and the largest left when it stopped
/// ([`uncontracted_shells`]).
fn selection(
    z: i32,
    shells: &[ShellStamp],
    primitive_candidate_threshold: f64,
    max_l: Option<i32>,
    prune_l: Option<i32>,
) -> (Vec<(i32, Vec<f64>)>, f64) {
    let primitives = primitives(shells);
    let l_obs = primitives.iter().map(|&(l, _)| l).max().unwrap_or(0);
    let span = 2 * l_obs;
    let mut top = max_l.unwrap_or_else(|| {
        if span > MAX_L {
            let symbol = u8::try_from(z).ok().and_then(Element::from_z);
            let symbol = symbol.map_or_else(|| format!("Z={z}"), |e| e.symbol().to_string());
            log::info!("{symbol}: aux truncated at l={MAX_L} (full span {span})");
        }
        span.min(MAX_L)
    });
    if let Some(l_inc) = prune_l {
        top = top.min(pruned_max_l(z, l_obs, l_inc));
    }
    let mut out = Vec::new();
    let mut margin = f64::INFINITY;
    for l in 0..=top {
        let exponents = candidates(&primitives, l);
        let (picked, m) = pivots(&metric(l, &exponents), primitive_candidate_threshold);
        margin = margin.min(m);
        let mut kept: Vec<f64> = picked.into_iter().map(|p| exponents[p]).collect();
        if kept.is_empty() {
            continue;
        }
        kept.sort_by(|a, b| b.total_cmp(a));
        out.push((l, kept));
    }
    (out, margin)
}

/// The contracted shells of each `(l, exponents)` of `pivots` against the
/// orbital `shells` at `threshold` ([`contracted_shells`]), and the
/// smallest relative margin `|s² − ε| / ε` of a singular value.
///
/// Per l: `V = (P|Q)` and `I = (μν|P)` over the first spherical component
/// of each normalized primitive and every orbital function pair, the
/// orbital contractions normalized exactly; `V` scaled to unit diagonal,
/// `D^{-1/2} V D^{-1/2} = U Λ Uᵀ` by Jacobi, eigenvalues past
/// [`METRIC_RCOND`] of the largest kept, so `X = D^{-1/2} U Λ^{-1/2}` has
/// `Xᵀ V X = 1`; the one-sided Jacobi SVD of `J = I X`; each kept right
/// singular vector `w` the coefficients `X w`. Any `X` with `Xᵀ V X = 1`
/// gives the same coefficients; this one's conditioning is the scaled
/// metric's, not `V`'s, which near-duplicate pivots push to 1e14.
fn contraction(
    shells: &[ShellStamp],
    pivots: &[(i32, Vec<f64>)],
    threshold: f64,
) -> (Vec<ShellStamp>, f64) {
    let origin = Double3::default();
    let orbital: Vec<Shell> = shells
        .iter()
        .map(|s| normalized(&s.primitive_normalized()).place(origin))
        .collect();
    let mut out = Vec::new();
    let mut margin = f64::INFINITY;
    for (l, exponents) in pivots {
        let (l, k) = (*l, exponents.len());
        let width = (2 * l as usize) + 1;
        let aux = pivot_shells(l, exponents);
        let naux = k * width;
        let v = first_component_metric(&aux);
        let d: Vec<f64> = (0..k).map(|p| 1.0 / v[p + (k * p)].sqrt()).collect();
        let scaled: Vec<f64> = (0..k * k).map(|at| d[at % k] * v[at] * d[at / k]).collect();
        let eig = jacobi_eigen(scaled, k);
        let largest = eig.values.iter().copied().fold(0.0, f64::max);
        // X, k × r column-major.
        let mut x = Vec::new();
        for (j, &w) in eig.values.iter().enumerate() {
            if w > METRIC_RCOND * largest {
                let scale = 1.0 / w.sqrt();
                x.extend((0..k).map(|p| d[p] * eig.vectors[p + (k * j)] * scale));
            }
        }
        let r = x.len() / k;
        // J = I X over the AO pairs a ≥ b, a pair off the diagonal weighted
        // √2 (it stands for both orders), rows that are zero dropped.
        let three = three_center(&orbital, &aux);
        let n = (three.len() / naux).isqrt();
        let mut j = Vec::new();
        let mut rows = 0;
        for a in 0..n {
            for b in 0..=a {
                let weight = if a == b { 1.0 } else { SQRT_2 };
                let row: Vec<f64> = (0..k)
                    .map(|p| weight * three[a + (n * (b + (n * p * width)))])
                    .collect();
                if row.iter().all(|&e| e == 0.0) {
                    continue;
                }
                j.push(row);
                rows += 1;
            }
        }
        let mut jx = vec![0.0; rows * r];
        for (row, values) in j.iter().enumerate() {
            for c in 0..r {
                jx[row + (rows * c)] = values
                    .iter()
                    .zip(&x[k * c..k * (c + 1)])
                    .map(|(e, w)| e * w)
                    .sum();
            }
        }
        let svd = jacobi_svd(jx, rows, r);
        for (c, &s) in svd.values.iter().enumerate() {
            let s2 = s * s;
            margin = margin.min((s2 - threshold).abs() / threshold);
            if s2 < threshold {
                continue;
            }
            let mut coefficients: Vec<f64> = (0..k)
                .map(|p| {
                    (0..r)
                        .map(|q| x[p + (k * q)] * svd.right[q + (r * c)])
                        .sum()
                })
                .collect();
            let mut top = 0;
            for (p, value) in coefficients.iter().enumerate() {
                if value.abs() > coefficients[top].abs() {
                    top = p;
                }
            }
            if coefficients[top] < 0.0 {
                coefficients.iter_mut().for_each(|value| *value = -*value);
            }
            out.push(ShellStamp::zipped(l, exponents, &coefficients));
        }
    }
    (out, margin)
}

/// One shell per exponent of momentum `l`, each a normalized primitive at
/// the origin.
fn pivot_shells(l: i32, exponents: &[f64]) -> Vec<Shell> {
    exponents
        .iter()
        .map(|&exponent| {
            ShellStamp::new(
                l,
                vec![Primitive {
                    exponent,
                    coefficient: 1.0,
                }],
            )
            .primitive_normalized()
            .place(Double3::default())
        })
        .collect()
}

/// `(P|Q)` over the first spherical component of each of `aux`, shells of
/// one momentum: `k × k`, column-major.
fn first_component_metric(aux: &[Shell]) -> Vec<f64> {
    let k = aux.len();
    let width = aux.first().map_or(1, |s| s.function_count_sphe() as usize);
    let full = two_center(aux);
    (0..k * k)
        .map(|at| full[((at % k) * width) + (k * width * (at / k) * width)])
        .collect()
}

/// `shell`, whose coefficients multiply its unnormalized primitives, with
/// its contraction scaled to unit overlap: under the tree's harmonics two
/// primitives of one shell overlap `(2l−1)!! (π/p)^{3/2} / (2p)^l`,
/// `p` their exponent sum.
fn normalized(shell: &ShellStamp) -> ShellStamp {
    let l = shell.angular_momentum();
    let primitives = shell.primitives();
    let mut overlap = 0.0;
    for a in primitives {
        for b in primitives {
            let p = a.exponent + b.exponent;
            overlap += a.coefficient
                * b.coefficient
                * double_factorial_odd((2 * l) - 1)
                * (PI / p).powf(1.5)
                / (2.0 * p).powi(l);
        }
    }
    let scale = 1.0 / overlap.sqrt();
    ShellStamp::new(
        l,
        primitives
            .iter()
            .map(|p| Primitive {
                exponent: p.exponent,
                coefficient: p.coefficient * scale,
            })
            .collect(),
    )
}

/// `shells` uncontracted: their distinct `(l, exponent)`, sorted.
fn primitives(shells: &[ShellStamp]) -> Vec<(i32, f64)> {
    let mut out: Vec<(i32, f64)> = shells
        .iter()
        .flat_map(|s| {
            s.primitives()
                .iter()
                .map(move |p| (s.angular_momentum(), p.exponent))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    out.dedup();
    out
}

/// Lehtola's Eq. 16 exponent at target `l` for a pair product of combined
/// momentum `combined` and exponent sum `zeta` (module doc).
fn effective_exponent(l: i32, combined: i32, zeta: f64) -> f64 {
    let scale: f64 = (l..combined)
        .map(|k| (f64::from(k) + 1.5) / (f64::from(k) + 2.0))
        .product();
    scale * scale * zeta
}

/// Every distinct candidate exponent at target `l`, ascending: one per pair
/// of `primitives` the Gaunt rule couples to `l` (module doc).
fn candidates(primitives: &[(i32, f64)], l: i32) -> Vec<f64> {
    let mut exponents = Vec::new();
    for (i, &(la, a)) in primitives.iter().enumerate() {
        for &(lb, b) in &primitives[i..] {
            if (la - lb).abs() <= l && l <= la + lb && (la + lb - l) % 2 == 0 {
                exponents.push(effective_exponent(l, la + lb, a + b));
            }
        }
    }
    exponents.sort_by(f64::total_cmp);
    let mut distinct: Vec<f64> = Vec::with_capacity(exponents.len());
    for e in exponents {
        if distinct
            .last()
            .is_none_or(|&last| e - last > DUPLICATE_RTOL * e)
        {
            distinct.push(e);
        }
    }
    distinct
}

/// The unit-diagonal Coulomb metric of same-center pure-`l` Gaussians, one
/// per exponent, `n × n` row-major: `sech(ln(a/b)/2)^(l+1/2)`, through the
/// log-exponents so nothing overflows.
fn metric(l: i32, exponents: &[f64]) -> Vec<f64> {
    let logs: Vec<f64> = exponents.iter().map(|e| e.ln()).collect();
    let power = -(f64::from(l) + 0.5);
    logs.iter()
        .flat_map(|&ti| {
            logs.iter()
                .map(move |&tj| (0.5 * (ti - tj)).cosh().powf(power))
        })
        .collect()
}

/// The pivots, in pivot order, of a pivoted Cholesky of the symmetric
/// positive semidefinite `n × n` row-major `m`, stopping once every diagonal
/// residual is below `threshold`, and the smallest `|d − threshold| /
/// threshold` of a residual `d` the stopping test read. A pivot's own
/// residual is set to zero, so rounding never picks it twice.
fn pivots(m: &[f64], threshold: f64) -> (Vec<usize>, f64) {
    let n = m.len().isqrt();
    let mut d: Vec<f64> = (0..n).map(|k| m[k * n + k]).collect();
    let mut vectors: Vec<Vec<f64>> = Vec::new();
    let mut pivots = Vec::new();
    let mut margin = f64::INFINITY;
    while pivots.len() < n {
        let mut p = 0;
        for k in 1..n {
            if d[k] > d[p] {
                p = k;
            }
        }
        margin = margin.min((d[p] - threshold).abs() / threshold);
        if d[p] < threshold {
            break;
        }
        let mut col = m[p * n..(p + 1) * n].to_vec();
        for v in &vectors {
            let vp = v[p];
            for (c, x) in col.iter_mut().zip(v) {
                *c -= vp * x;
            }
        }
        let scale = 1.0 / d[p].sqrt();
        for (c, dk) in col.iter_mut().zip(&mut d) {
            *c *= scale;
            *dk -= *c * *c;
        }
        d[p] = 0.0;
        vectors.push(col);
        pivots.push(p);
    }
    (pivots, margin)
}

/// Lehtola 2023's Eq. 9 cap on the target l, `max(2 l_occ, l_occ + l_obs +
/// l_inc)`, `l_occ` the neutral atom's highest occupied l by Z (Yang et
/// al.'s ranges).
fn pruned_max_l(z: i32, l_obs: i32, l_inc: i32) -> i32 {
    let l_occ = match z {
        ..=2 => 0,
        3..=18 => 1,
        19..=54 => 2,
        _ => 3,
    };
    (2 * l_occ).max(l_occ + l_obs + l_inc)
}

#[cfg(test)]
mod tests;
