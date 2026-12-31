//! The NEVPT2 cubic harness's multiplier term λ·D_ab g at the fixed-weight
//! QD points (`docs/nevpt2_cubic.md`, "The 2n+1 form", eq. cubic's second
//! sum, "A QD state"), SC and PC alike, g being no functional of the
//! contraction: the constraints of term (i)'s Lagrangian, g = (g_SA, each
//! root's g_ci, the pairs' ⟨c_s|H|c_r⟩, f^SA), row by row at a moved
//! point, in the one-root [`Constraint`]'s layout, so that the one-root's
//! [`Second`] and its terms take them as they are.
//!
//! - **The rows** ([`constraints_at`]), in L's own convention, the one
//!   `qd::responses` solves (Z, {z_r}, Θ)^A in: `orbital` is g_SA = Σ_r
//!   w_r g_orb,r; `ci` is each root's w_r · 2 (H − E_r) c_r side by side,
//!   then each rotating pair's 2 (w_r − w_s) ⟨c_s|H|c_r⟩; `f` is f^SA = Σ_r
//!   w_r f_r; at equal weights each equal pair's row is ⟨c_s|H|c_r⟩
//!   itself, its multiplier ζ_sr, in the same place. Each root's g_orb,r,
//!   2 (H − E_r) c_r and f_r = F^I + F^A are the one-root probe's
//!   (`multiplier::Probe`) at C′ and that root, one plan a root at R; the
//!   Fock and the orbital gradient are linear in the RDMs at fixed
//!   orbitals, and Σ_r w_r = 1, so the sums are the state average's.
//!   ⟨c_s|H|c_r⟩ is ½ c_s·g_ci,r, c_s·c_r being zero along the one
//!   parametrization's roots (an orthogonal e^𝒦 of orthonormal ones) to a
//!   rounding under the probe's own.
//! - **The multipliers** ([`own`]): a [`Qd`]'s (Z, {z_r} and each pair's
//!   Θ or ζ, z^c) as [`Multipliers`] over those rows, so ⟨λ, g⟩'s shares
//!   are L's Z·g_SA + CI + pairs terms and its ⟨z^c, f^SA⟩ (`QdTerms`).
//! - **The differences** ([`second`], [`first`]): the one-root's, the
//!   corners R₀ + r with the inputs moved along x^r (`qd::b::displaced`).
//! - **At the dynamic weights** (`docs/nevpt2_cubic.md`, "Dynamic
//!   weights"): every row reads its weights at the corner's ω = w + ẇ^r
//!   (`qd::b::displaced_dynamic`), and the weights' constraint ω − w(E),
//!   E the roots' energies at the corner (`Constraint::energy`), follows
//!   the pairs' rows in `ci`, its multiplier μ after the pairs' in [`own`],
//!   so ⟨λ, g⟩'s first share takes L's weights' term too.
//! - **The sets' guard** ([`guard`]): the `qd_*_multiplier` sets hold g
//!   itself, not its difference: its rows, a block a name
//!   (`qd::second::named`), at R₀, then at the generator's farthest corner
//!   along its first pair of directions, R₀ + 4h (a + b), with the
//!   parameters held and with them moved along the path. At R₀ g_SA, the
//!   CI rows, the pairs' and the weights' are zero whatever their scale;
//!   with the parameters held they are first order in the corner, so a
//!   change of a row shows at its size, and along the path second order,
//!   so a change of a CP column stands clear of them. The multipliers are
//!   the points' and the responses' sets' to hold.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::{BTreeMap, HashMap};

use serde_json::json;

use super::super::super::fd;
use super::super::super::nevpt2_reference_point::Tangent;
use super::super::super::nevpt2_water::{self as water, Multipliers};
use super::super::multiplier::{Constraint, Probe, RUNGS, Second};
use super::super::{Manifest, command, path};
use super::b as qd_b;
use super::point::{CONTRACTIONS, Point, Qd};
use super::second::named;

/// What [`guard`] holds, a record's `layout`'s words for it.
pub(crate) const GUARD: &str = "g by blocks at R0, then at R0 + 4h (a + b) with the parameters \
                                held and along the path; ci, f and orbital projected on \
                                qd_equal_multiplier_term's seeds";
/// [`guard`]'s bars by name at the three H₂CO points, two evaluations'
/// distance, `qd::second::BARS`' analysis at the largest of the points'
/// ‖A⁻¹‖, 50 (their `qd_*_responses.json`'s `inverse_norm` and
/// `j_inverse_norm`: 50, 36 and 46.5): the solves' and the CP columns'
/// 3e-11 leave the state off by 1.5e-9.
///
/// - `orbital`, `ci` and `pairs`: 3e-11 itself, 1.5e-10 by A's change over
///   the corner, under 0.1 Eh, and the rows' rounding, at most 4e-11 an
///   evaluation.
/// - `f`: 1.5e-9 times 2 ‖f^SA‖ = 52 Eh, 7.8e-8, and along the path 2.8e-8
///   more: the 7.8e-8 over an inactive pair's gap turns its κ_oo, at most
///   37 a bohr, by its own size over the corner's 9.6e-3 bohr, and the gap
///   takes the turn back into f.
/// - `energy`: the points' guards'.
/// - `weights`: ω and w(E) each follow the roots' energies, 1e-9 of them,
///   by at most W′'s largest row sum, 1.53 Eh⁻¹ at β = 3.
pub(crate) const BARS: [(&str, f64); 6] = [
    ("ci", 3e-10),
    ("energy", 1e-9),
    ("f", 1.1e-7),
    ("orbital", 3e-10),
    ("pairs", 3e-10),
    ("weights", 3e-9),
];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// g's rows at R₀ + each of `corners` (the module's "The rows"), the
/// inputs moved along x^r: one plan a root at each.
///
/// # Panics
/// If a plan fails.
pub(crate) fn constraints_at(p: &Point, corners: &[Vec<f64>]) -> Vec<Constraint> {
    let n = p.weights.len();
    let rotating: Vec<bool> = fb_mcscf::zvector::rotating_pairs(&p.weights).collect();
    (corners.iter())
        .map(|r| {
            let (r, (c, roots, omega)) = if p.dynamic.is_some() {
                qd_b::displaced_dynamic(p, (1.0, r))
            } else {
                let (r, (c, roots)) = qd_b::displaced(p, (1.0, r));
                (r, (c, roots, p.weights.clone()))
            };
            let w = &omega;
            let dim = roots.len() / n;
            let root = |k: usize| &roots[k * dim..(k + 1) * dim];
            let each: Vec<Constraint> = (0..n)
                .map(|k| {
                    let water = p.water_at(&r, c.clone());
                    let plan =
                        water::run_on(water, p.case.bases, Probe, (c.clone(), root(k).to_vec()));
                    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
                    got.expect("the probe ran")
                })
                .collect();
            let weighted = |of: fn(&Constraint) -> &Vec<f64>| {
                let mut out = vec![0.0; of(&each[0]).len()];
                for (k, g) in each.iter().enumerate() {
                    out.iter_mut().zip(of(g)).for_each(|(o, x)| *o += w[k] * x);
                }
                out
            };
            let mut ci: Vec<f64> = (0..n)
                .flat_map(|k| each[k].ci.iter().map(move |x| w[k] * x))
                .collect();
            let mut rotates = rotating.iter();
            for r_ in 0..n {
                for s in r_ + 1..n {
                    let scale = if *rotates.next().expect("a pair's") {
                        w[r_] - w[s]
                    } else {
                        0.5
                    };
                    ci.push(scale * dot(root(s), &each[r_].ci));
                }
            }
            if let Some(function) = p.dynamic {
                let e: Vec<f64> = each.iter().map(|g| g.energy).collect();
                let target = function.weights(&e);
                ci.extend(w.iter().zip(&target).map(|(o, t)| o - t));
            }
            Constraint {
                orbital: weighted(|g| &g.orbital),
                ci,
                f: weighted(|g| &g.f),
                rounding: each.iter().fold(0.0, |l, g| l.max(g.rounding)),
                energy: dot(w, &each.iter().map(|g| g.energy).collect::<Vec<f64>>()),
            }
        })
        .collect()
}

/// `qd`'s multipliers over [`constraints_at`]'s rows at `p`'s weights,
/// owned: Z, then {z_r}, each pair's Θ or ζ and at dynamic weights μ
/// (`Point::mu`), then z^c.
pub(crate) fn own(p: &Point, qd: &Qd) -> [Vec<f64>; 3] {
    let mut z_c = qd.z_c.clone();
    let mut theta = qd.theta.iter();
    for (rotates, zeta) in fb_mcscf::zvector::rotating_pairs(&p.weights).zip(&qd.zeta) {
        z_c.push(if rotates {
            *theta.next().expect("a Θ a rotating pair")
        } else {
            *zeta
        });
    }
    if p.dynamic.is_some() {
        let at = CONTRACTIONS
            .iter()
            .position(|&k| k == qd.contraction)
            .expect("one of the point's contractions");
        z_c.extend_from_slice(&p.mu[at]);
    }
    [qd.z_o.clone(), z_c, qd.zc.clone()]
}

/// [`own`]'s as [`Multipliers`].
pub(crate) fn as_multipliers(l: &[Vec<f64>; 3]) -> Multipliers<'_> {
    Multipliers {
        z_o: &l[0],
        z_c: &l[1],
        zc: &l[2],
    }
}

/// The mixed second central difference of g along the unit Cartesian
/// directions `(a, b)` at `p`, at h, 2h and 4h, corners that coincide
/// taken once (the one-root's `multiplier::second`).
///
/// # Panics
/// [`constraints_at`]'s.
pub(crate) fn second(p: &Point, (a, b): (&[f64], &[f64]), h: f64) -> Second {
    let signs = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)];
    let mut corners: Vec<Vec<f64>> = Vec::new();
    let mut index: HashMap<Vec<u64>, usize> = HashMap::new();
    let mut at: Vec<[(f64, usize); 4]> = Vec::new();
    for k in RUNGS {
        let s = k * h;
        let mut rung = [(0.0, 0); 4];
        for (slot, (u, v)) in rung.iter_mut().zip(signs) {
            let r: Vec<f64> = a
                .iter()
                .zip(b)
                .map(|(a, b)| u * s * a + v * s * b)
                .collect();
            let key: Vec<u64> = r.iter().map(|x| (x + 0.0).to_bits()).collect();
            let i = *index.entry(key).or_insert_with(|| {
                corners.push(r);
                corners.len() - 1
            });
            *slot = (u * v / (4.0 * s * s), i);
        }
        at.push(rung);
    }
    let g = constraints_at(p, &corners);
    let d = [0, 1, 2].map(|k| {
        let terms: Vec<(f64, &Constraint)> = at[k].iter().map(|&(w, i)| (w, &g[i])).collect();
        Constraint::combined(&terms)
    });
    Second { h, d }
}

/// The first central difference of g along the unit Cartesian direction
/// `a` at `p`, at h and 2h: zero to the CP columns' residuals and the
/// stencil's truncation, the path being the CP path (the one-root's
/// `multiplier::first`).
///
/// # Panics
/// [`constraints_at`]'s.
pub(crate) fn first(p: &Point, a: &[f64], h: f64) -> [Constraint; 2] {
    let at = |s: f64| a.iter().map(|x| s * x).collect::<Vec<f64>>();
    let g = constraints_at(p, &[at(h), at(-h), at(2.0 * h), at(-2.0 * h)]);
    [(0, h), (2, 2.0 * h)].map(|(i, s)| {
        let w = 0.5 / s;
        Constraint::combined(&[(w, &g[i]), (-w, &g[i + 1])])
    })
}

/// A set's guard at `p` (the module's "The sets' guard"), `h` its step and
/// `[a, b]` its first pair of directions: each block's values at R₀, at
/// the corner with the parameters held, and along the path.
///
/// # Panics
/// [`constraints_at`]'s.
pub(crate) fn guard(p: &mut Point, [a, b]: [&[f64]; 2], h: f64) -> BTreeMap<String, Vec<f64>> {
    let corner: Vec<f64> = (a.iter().zip(b))
        .map(|(a, b)| RUNGS[2] * h * (a + b))
        .collect();
    println!(
        "the guard's corner {:.3e} bohr, ‖f^SA‖ {:.2} Eh",
        dot(&corner, &corner).sqrt(),
        dot(&p.f_sa, &p.f_sa).sqrt()
    );
    let mut at = constraints_at(p, &[vec![0.0; corner.len()], corner.clone()]);
    let zero = |v: &[f64]| vec![0.0; v.len()];
    let still = Tangent {
        kappa: zero(&p.tangents.kappa),
        c_dot: zero(&p.tangents.c_dot),
        w_dot: zero(&p.tangents.w_dot),
        ..Tangent::default()
    };
    let moving = std::mem::replace(&mut p.tangents, still);
    let held = constraints_at(p, &[corner]);
    p.tangents = moving;
    at.splice(1..1, held);
    let mut out = named(p, &at);
    if p.dynamic.is_some() {
        let n = p.weights.len();
        let rows = out.remove("pairs").expect("the rows past the roots'");
        let (mut pairs, mut weights) = (Vec::new(), Vec::new());
        for at in rows.chunks(rows.len() / 3) {
            let (pair, weight) = at.split_at(at.len() - n);
            pairs.extend_from_slice(pair);
            weights.extend_from_slice(weight);
        }
        out.insert("pairs".to_owned(), pairs);
        out.insert("weights".to_owned(), weights);
    }
    out
}

/// Writes `guard` alone into `set`'s manifest, its command, revision and
/// card beside it (`guard_provenance`), the arrays and their provenance as
/// they are: for a guard that changes what it holds over arrays that this
/// tree still computes.
///
/// # Panics
/// If the set is stale or the manifest cannot be written.
pub(crate) fn write_guard(set: &str, guard: &BTreeMap<String, Vec<f64>>) {
    let manifest = Manifest::read(set);
    if let Err(e) = manifest.stale() {
        panic!("{e}");
    }
    let mut doc = manifest.doc;
    doc["guard"] = json!(guard);
    doc["guard_provenance"] = json!({
        "command": command(set).replace("writes_the_difference_references", "writes_the_guard"),
        "revision": fd::revision(),
        "card": fb_core_gpu::device::name(0).unwrap(),
    });
    doc["record"]["layout"]["guard"] = json!(GUARD);
    let at = path(&format!("{set}.json"));
    std::fs::write(&at, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
    println!("wrote {}: {}", at.display(), json!(guard));
}
