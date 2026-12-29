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

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;

use super::super::super::nevpt2_water::{self as water, Multipliers};
use super::super::multiplier::{Constraint, Probe, RUNGS, Second};
use super::b as qd_b;
use super::point::{CONTRACTIONS, Point, Qd};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// g's rows at R₀ + each of `corners` (the module's "The rows"), the
/// inputs moved along x^r: one plan a root at each.
///
/// # Panics
/// If a plan fails.
pub fn constraints_at(p: &Point, corners: &[Vec<f64>]) -> Vec<Constraint> {
    let n = p.weights.len();
    let rotating: Vec<bool> = fb_mcscf::zvector::rotating_pairs(&p.weights).collect();
    (corners.iter())
        .map(|r| {
            let (r, (c, roots, omega)) = match p.dynamic {
                Some(_) => qd_b::displaced_dynamic(p, (1.0, r)),
                None => {
                    let (r, (c, roots)) = qd_b::displaced(p, (1.0, r));
                    (r, (c, roots, p.weights.clone()))
                }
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
pub fn own(p: &Point, qd: &Qd) -> [Vec<f64>; 3] {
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
pub fn as_multipliers(l: &[Vec<f64>; 3]) -> Multipliers<'_> {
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
pub fn second(p: &Point, (a, b): (&[f64], &[f64]), h: f64) -> Second {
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
pub fn first(p: &Point, a: &[f64], h: f64) -> [Constraint; 2] {
    let at = |s: f64| a.iter().map(|x| s * x).collect::<Vec<f64>>();
    let g = constraints_at(p, &[at(h), at(-h), at(2.0 * h), at(-2.0 * h)]);
    [(0, h), (2, 2.0 * h)].map(|(i, s)| {
        let w = 0.5 / s;
        Constraint::combined(&[(w, &g[i]), (-w, &g[i + 1])])
    })
}
