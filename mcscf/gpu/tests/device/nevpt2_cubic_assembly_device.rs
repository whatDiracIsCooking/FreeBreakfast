//! The one-root assembly (tier 4; `docs/nevpt2_cubic.md`, "One root,
//! assembled", "The bars"), SC and PC, at the harness's one-root point:
//! the parts the probes already produce, summed by `cubic::accumulate`,
//! against the one-root directional reference.
//!
//! - **The parts** ([`assembly`]), each `(3 n_atom)³`, every one from its
//!   own plan at the point:
//!   - k = 3, the committed `k3_relaxed_<scheme>.npy` (E_cas's and Z's,
//!     `e3`) and `k3_adjoint_<scheme>.npy` (N's, `skeleton`);
//!   - `cas` and `z_terms`, `nevpt2_cubic_cas_parts_device`'s probe;
//!   - `skeleton_second`, `rotation` and `product`, `nevpt2_cubic_n_parts_device`'s probe;
//!   - `koo_rows`, `cas_parts::rows` by eq. wsh, and `multiplier_z` at
//!     λ̃^C = λ^C + `frame_multipliers` at κ_oo^C + ½ κ_nr^C, as
//!     `nevpt2_cubic_cas_parts_device`'s whole sum takes them;
//!   - `multiplier_zc`, `nevpt2_cubic_multiplier_zc_device`'s probe at
//!     the committed z^c,C (`zcx_<scheme>.npy`).
//! - **The coordinates under SC**: N's parts are over the unit Cartesians
//!   projected into the molecule's plane, the rest over the unit
//!   Cartesians, so the rest are projected on every index (the parts are
//!   multilinear) before the sum; PC's are all over the unit Cartesians.
//! - **Check (a)**: aᵀ T b along v, a and b the straight set's directions
//!   over `nevpt2_cubic_multiplier_gcas_device`'s pairs and v the
//!   reference's (`total::in_plane` of it under SC), against aᵀ R(v) b
//!   of `directional_<scheme>.npy`, within twice the reference's bar and
//!   the k = 3 arrays' (their bars through |a| |b| |v|) plus S
//!   (`total::residual_estimate`), under PC plus ε / kept of R(v)'s
//!   largest. The sum's asymmetry and its sum over the atoms on each index
//!   are printed, not gated.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the four probes' plans.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use fb_ci::strings::StringSet;
use fb_mcscf::nevpt2::cubic::{accumulate, cas_parts};
use fb_mcscf::orbital_pairs::Pairs;

use crate::common;

use common::nevpt2_cubic::Manifest;
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::total::{self, Reference};
use common::water::{self, Contraction};

use super::nevpt2_cubic_cas_parts_device as cas_probe;
use super::nevpt2_cubic_multiplier_device::read;
use super::nevpt2_cubic_multiplier_gcas_device::PAIRS;
use super::nevpt2_cubic_multiplier_z_device as multiplier_z;
use super::nevpt2_cubic_multiplier_zc_device as multiplier_zc;
use super::nevpt2_cubic_n_parts_device as n_probe;
use super::nevpt2_cubic_straight_device::directions;

/// The parts' names, in [`Assembly::parts`]' order.
pub(crate) const PARTS: [&str; 10] = [
    "e3",
    "skeleton",
    "cas",
    "z_terms",
    "skeleton_second",
    "rotation",
    "product",
    "koo_rows",
    "multiplier_z",
    "multiplier_zc",
];

/// The one-root cubic at a point from its probed parts (the module's
/// "The parts").
pub(crate) struct Assembly {
    /// Each part, in [`PARTS`]' order, over the module's coordinates.
    pub(crate) parts: Vec<Vec<f64>>,
    /// The k = 3 arrays' bars, `e3`'s then `skeleton`'s.
    pub(crate) bars: [Vec<f64>; 2],
    /// Their sum, symmetrized.
    pub(crate) total: Vec<f64>,
    /// The sum's largest asymmetry before it, and its sum rule.
    pub(crate) asymmetry: f64,
    pub(crate) sum_rule: f64,
}

/// `t`, `n³`, projected by the symmetric `n × n` `proj` on every index.
pub(crate) fn projected(t: &[f64], proj: &[f64], n: usize) -> Vec<f64> {
    let mut out = t.to_vec();
    for axis in 0..3 {
        let stride = n.pow(2 - axis);
        let mut next = vec![0.0; out.len()];
        for (e, o) in next.iter_mut().enumerate() {
            let (hi, i, lo) = (e / (stride * n), e / stride % n, e % stride);
            *o = (0..n)
                .map(|j| proj[i * n + j] * out[(hi * n + j) * stride + lo])
                .sum();
        }
        out = next;
    }
    out
}

/// The parts at `p` and their sum (the module's "The parts").
///
/// # Panics
/// If a probe's plan fails or a committed array is missing or misshapen.
pub(crate) fn assembly(p: &Point) -> Assembly {
    let tag = match p.contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count, dim) = (p.coordinates(), pairs.count(), p.root.len());
    let (n3, size) = (n.pow(3), count + dim);

    let k3 = |set: &str| {
        let (shape, v) = read(&format!("{set}_{tag}.npy"));
        assert_eq!(shape, [5, n, n, n], "{set}_{tag}.npy's shape");
        (v[..n3].to_vec(), v[n3..2 * n3].to_vec())
    };
    let (e3, e3_bar) = k3("k3_relaxed");
    let (skeleton, skeleton_bar) = k3("k3_adjoint");

    let cas = cas_probe::probe_at(p).parts;

    let extra = n_probe::Extra {
        contraction: p.contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        zc: p.multipliers.zc.clone(),
        stacks: n_probe::stacks(p),
    };
    let water = p.water_at(&vec![0.0; n], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, n_probe::Probe, extra);
    let got = plan
        .output(n_probe::Probe)
        .got
        .lock()
        .expect("unpoisoned")
        .take();
    let n_parts = got.expect("the n_parts probe ran").parts;

    let sets = (
        StringSet::new(a, w.electrons.0).expect("the α strings"),
        StringSet::new(a, w.electrons.1).expect("the β strings"),
    );
    let (nr, oo) = cas_probe::split(&p.tangents.kappa, &pairs, m);
    let half: Vec<f64> = (oo.iter().zip(&nr)).map(|(o, r)| o + 0.5 * r).collect();
    let turn = cas_parts::frame_multipliers(
        &pairs,
        (m, nc, a),
        &half,
        &p.multipliers.z_o,
        (&p.root, &[1.0], (&sets.0, &sets.1)),
    );
    let (_, zx) = read(&format!("responses_zx_{tag}.npy"));
    let lambda = &zx[..n * size];
    let tilde: Vec<f64> = (lambda.iter().zip(turn)).map(|(l, t)| l + t).collect();
    let at_lambda = multiplier_z::probe_at(p, lambda);
    let at_tilde = multiplier_z::probe_at(p, &tilde);

    let (shape, shares) = read(&format!("b_shares_{tag}.npy"));
    let n_param = shape[1];
    assert_eq!(shape, [3, n_param, n], "b_shares_{tag}.npy's shape");
    let (mut cas_z, mut gamma) = (vec![0.0; n * count], vec![0.0; n * count]);
    for c in 0..n {
        for q in 0..m {
            for pp in q + 1..m {
                if let Some(at) = pairs.position(pp, q) {
                    cas_z[c * count + at] =
                        shares[(n_param + at) * n + c] + shares[(2 * n_param + at) * n + c];
                    gamma[c * count + at] = at_lambda.hats[c][pp + m * q];
                }
            }
        }
    }
    let koo = cas_parts::rows(&pairs, m, &p.multipliers.x, (&nr, &oo), (&cas_z, &gamma));

    let (_, zcx) = read(&format!("zcx_{tag}.npy"));
    let zc = multiplier_zc::probe_at(p, &zcx).a;

    let [cas, z_terms] = cas;
    let [skeleton_second, rotation, product] = n_parts;
    let mut parts = vec![
        e3,
        skeleton,
        cas,
        z_terms,
        skeleton_second,
        rotation,
        product,
        koo,
        at_tilde.a,
        zc,
    ];
    let mut bars = [e3_bar, skeleton_bar];
    if p.contraction == Contraction::Sc {
        let mut proj = vec![0.0; n * n];
        for x in 0..n {
            let mut e = vec![0.0; n];
            e[x] = 1.0;
            for (y, v) in total::in_plane(p, &e).into_iter().enumerate() {
                proj[y * n + x] = v;
            }
        }
        for (part, name) in parts.iter_mut().zip(PARTS) {
            if !["skeleton_second", "rotation", "product"].contains(&name) {
                *part = projected(part, &proj, n);
            }
        }
        // A bar through |P| on every index bounds the projected array's.
        let abs: Vec<f64> = proj.iter().map(|x| x.abs()).collect();
        bars = bars.map(|b| projected(&b, &abs, n));
    }
    let mut total = vec![0.0; n3];
    let refs: Vec<&[f64]> = parts.iter().map(Vec::as_slice).collect();
    let (asymmetry, sum_rule) = accumulate(&refs, &mut total, n);
    Assembly {
        parts,
        bars,
        total,
        asymmetry,
        sum_rule,
    }
}

/// Σ_ABC a_A b_B c_C t_ABC.
fn along(t: &[f64], (a, b, c): (&[f64], &[f64], &[f64])) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            for (k, z) in c.iter().enumerate() {
                sum += x * y * z * t[(i * n + j) * n + k];
            }
        }
    }
    sum
}

/// Check (a) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_assembled_parts_are_the_directional_reference_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let responses = Manifest::read("responses").doc;
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = Instant::now();
        let p = Point::build(contraction);
        let got = assembly(&p);
        let n = p.coordinates();
        let largest = got.total.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!(
            "{contraction:?}: the parts in {:.1} s; the sum's asymmetry {:.3e} and sum rule \
             {:.3e} of its largest {largest:.3e}",
            start.elapsed().as_secs_f64(),
            got.asymmetry,
            got.sum_rule
        );

        let reference = Reference::read(contraction);
        let v = match contraction {
            Contraction::Sc => total::in_plane(&p, &reference.direction),
            Contraction::Pc => reference.direction.clone(),
        };
        let inverse_norm = responses["record"][tag]["inverse_norm"]
            .as_f64()
            .expect("responses.json's ‖A⁻¹‖");
        let s = total::residual_estimate(&p, inverse_norm, reference.max_hessian);
        let kept = (reference.least_kept).map_or(0.0, |k| f64::EPSILON / k * reference.largest());
        let dirs = directions(&p);
        let abs = |d: &[f64]| d.iter().map(|x| x.abs()).collect::<Vec<f64>>();
        for (i, j) in PAIRS {
            let d = (&dirs[i][..], &dirs[j][..], &v[..]);
            let value = along(&got.total, d);
            let (want, want_bar) = reference.contract(&dirs[i], &dirs[j]);
            let (aa, ab, av) = (abs(d.0), abs(d.1), abs(d.2));
            let k3_bar: f64 = got.bars.iter().map(|b| along(b, (&aa, &ab, &av))).sum();
            let allowance = 2.0 * (want_bar + k3_bar) + s + kept;
            let miss = (value - want).abs();
            let shares: Vec<String> = (PARTS.iter().zip(&got.parts))
                .map(|(name, t)| format!("{name} {:+.6e}", along(t, d)))
                .collect();
            println!(
                "{contraction:?} ({i}, {j}): {value:+.10e} against {want:+.10e} ± {want_bar:.2e}, \
                 miss {miss:.3e}, {:.3} of the allowance {allowance:.3e} (k = 3's bars \
                 {k3_bar:.2e}, S {s:.2e}, kept {kept:.2e}); {}",
                miss / allowance,
                shares.join(", ")
            );
            assert!(
                miss <= allowance,
                "{contraction:?} ({i}, {j}): the assembly {value:e} against the reference \
                 {want:e}, off {miss:e}, past {allowance:e}"
            );
        }
        println!(
            "{contraction:?}: done in {:.1} s over {n} coordinates",
            start.elapsed().as_secs_f64()
        );
    }
}
