//! `fb_mrpt::nevpt2::cubic::qd_body::functional` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "One root, assembled", "The
//! bars"): the QD body's E^corr\[W^P\] + Φ^SA side at the harness's QD
//! points, unequal and equal weights, SC and PC (PC's walk at
//! `point::PC_FLOOR`), and at dynamic weights SC with the weight slot, in one plan a point and a contraction: the
//! skeleton's tenants at the region's start, the CASCI's, then
//! `functional::Spans`.
//!
//! - **The inputs** are `qd::body_functional`'s, with the plan.
//! - **The raw ẏ** (`Task::Raw`, a case of its own at the unequal
//!   point), the products' fields contracted along the straight set's
//!   seeded direction a, by linearity the product along t_a: ẏ, ḣ̄ and Λ̇
//!   against the five-point stencil D(s) of N's adjoint along
//!   (h, B, C) + s t_a at s = [`STEPS`], within 2 |D(s) − D(2s)|, thirty
//!   times D(s)'s leading truncation, plus its rounding 1.5 σ / s, 1.5 the
//!   stencil's Σ|w| and σ the adjoint's noise, the largest element's by
//!   its eighth difference over i s, i = −4..4. The generators'
//!   image of the raw ẏ, K* formed densely on the host (`hessian_product`'s
//!   "The QD product"), is the product's own ẏ, and the raw one is not:
//!   they part by more than ten bars. The image is linear in N's adjoint
//!   ȳ, which the product computes for itself and the case takes from a
//!   call of its own, two evaluations each within ȳ's noise σ of one
//!   value. So the bar is 2 σ L, L the largest Σ_e |∂image_i/∂ȳ_e| at the
//!   direction (0.580), plus [`ROUNDOFF`] of the largest of ẏ and its image.
//! - **Check (a)**, along each of the straight set's seeded triples
//!   (`SEEDS`, `TRIPLES`):
//!   - (i) `skeleton_second` + `rotation` + `product` contracted, plus
//!     `qd_<point>_skeleton_adjoint_<sc|pc>.npy`'s row (k = 3 at N's
//!     adjoint), against `qd_<point>_third`'s `e_corr` + `phi`, within
//!     twice their error bars and the k = 3 row's;
//!   - (ii) `multiplier_zc` contracted against `qd_<point>_multiplier`'s
//!     `f` column within twice its `f_error`;
//!   - under PC each adds ε / kept of the parts' largest element through
//!     ‖a‖₁ ‖b‖₁ ‖c‖₁, kept the reference's least kept eigenvalue.
//!   - every row is held to its bar; a row counts when its fixture
//!     records it past [`VISIBLE`] times its bar (the third's `e_corr` and
//!     `phi` rows both, the multiplier's `f` share), and each group needs
//!     one counted row at each point and contraction.
//!
//! - **Along the total's rows**, at unequal weights (`qd::invariant_n`):
//!   (i) again in the same plan along `qd_unequal_total`'s rows (a, b, v)
//!   and (b, c, v), at its own array and bars, under that set's guard.
//! - **At dynamic weights** (`docs/nevpt2_cubic.md`, "Dynamic weights"):
//!   ẇ^C = W′ D_C E beside every tangent, in the Hessian product along t_C,
//!   the lines and Φ^SA's parts, against the fixtures, which move ω along
//!   the path. k = 3 is the library's (`adjoint_xyz`, `k3_at`), the row's
//!   own error half of the other terms', so (i)'s bar is twice `e_corr`'s
//!   and `phi`'s alone.
//! - **The slot's control**, in the same plan: everything again with ẇ
//!   dropped, the first-order adjoints and `functional` with no slot, but
//!   N‴ over the straight set's directions alone, its nine lines for the
//!   coordinates' n². `multiplier_zc`'s rows then each miss by more than
//!   ten bars. (i)'s do not and are printed: the slot's shares of N‴ and of
//!   the adjoints' terms cancel to 0.8 to 2.7 of its bars. So N‴ is held
//!   apart, to `qd_dynamic_straight`'s rows within twice their error bars,
//!   where at least one row must miss by more than ten without the slot.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the harness's fixtures' fast
//! cases are this set's, `qd_unequal_invariant_n`'s for the rows.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::nevpt2_cubic;
use common::nevpt2_cubic::qd::body::k3_at;
use common::nevpt2_cubic::qd::body_functional::{Got, Task, array, contract, parts, run, stacks};
use common::nevpt2_cubic::qd::invariant_n;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::straight::TRIPLES;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_water::Contraction;
use fb_core::stencil::FIRST_5;
use fb_core::testing::max_abs_diff;
use serde_json::Value;

use crate::common;

/// A row counts when the fixture records its |value| at this many times
/// its bar.
const VISIBLE: f64 = 10.0;
/// The raw ẏ's stencil steps, SC and PC: PC's adjoint along the direction
/// is analytic over a shorter radius, its small kept eigenvalues'.
const STEPS: (f64, f64) = (1.0 / 16384.0, 1.0 / 131_072.0);
/// The image's own round-off, relative to the largest element of the raw ẏ
/// and its image.
const ROUNDOFF: f64 = 1e-12;

/// The third's recorded |R| over its bar for `term` at triple `t`.
fn over_error(record: &Value, term: &str, t: usize) -> f64 {
    let triple = TRIPLES[t];
    (record.as_array().expect("the third's visibility").iter())
        .find(|row| {
            row["term"] == term
                && (0..3).all(|i| row["triple"][i].as_u64() == Some(triple[i] as u64))
        })
        .and_then(|row| row["over_error"].as_f64())
        .unwrap_or_else(|| panic!("the third's visibility of {term} at {triple:?}"))
}

/// One group's rows: each triple's mine, want and bar.
struct Group {
    name: &'static str,
    rows: Vec<(f64, f64, f64, bool)>,
}

impl Group {
    /// The rows held (the module's "Check (a)"): every row within its bar,
    /// one the fixture records visible at least; the invisible reported.
    fn hold(&self, at: &str) {
        let mut counted = 0;
        for (t, &(mine, want, bar, visible)) in self.rows.iter().enumerate() {
            let off = (mine - want).abs();
            println!(
                "{at} {} triple {t}: mine {mine:.9e}, the fixture's {want:.9e}, off {off:.3e}, \
                 {:.3e} of the bar {bar:.3e}{}",
                self.name,
                off / bar,
                if visible {
                    ""
                } else {
                    " (not visible: not counted)"
                }
            );
            assert!(
                off <= bar,
                "{at} {} triple {t}: off {off:e}, past the bar {bar:e}",
                self.name
            );
            counted += usize::from(visible);
        }
        assert!(
            counted > 0,
            "{at} {}: no visible row was checked",
            self.name
        );
    }
}

/// ε / kept at the reference's least kept eigenvalue under PC, zero under
/// SC.
fn kept(prefix: &str, contraction: Contraction) -> f64 {
    match contraction {
        Contraction::Sc => 0.0,
        Contraction::Pc => {
            let least = Reference::read_case(prefix, Contraction::Pc)
                .least_kept
                .expect("PC's kept span");
            f64::EPSILON / least
        }
    }
}

/// Check (a) at `p` under `contraction` (the module's), its sets' files
/// under `prefix`.
#[expect(
    clippy::too_many_lines,
    reason = "the check's sets, row and bar, read once for every direction it holds"
)]
fn check(p: &Point, prefix: &str, contraction: Contraction) {
    let dirs = directions(p);
    let one = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    let stacks = stacks(p);
    let along_rows = prefix == invariant_n::PREFIX;
    if along_rows {
        invariant_n::guard(p);
    }
    for (qd, tag) in (p.qd.iter().zip(["sc", "pc"])).filter(|(qd, _)| qd.contraction == contraction)
    {
        let start = std::time::Instant::now();
        let ([skeleton, rotation, product, multiplier_zc], slot) = parts(p, qd, prefix, &stacks);
        let at = format!("{prefix}{tag}");
        println!("{at}: the plan in {:.1} s", start.elapsed().as_secs_f64());

        let kept = kept(prefix, qd.contraction);
        let past = if along_rows {
            let parts = [&skeleton[..], &rotation, &product];
            invariant_n::rows(p, qd.contraction, parts, kept)
        } else {
            Vec::new()
        };
        let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let third = array(&format!("{prefix}third_{tag}.npy"));
        // The set's row and its bar, and k = 3 itself: the library's at
        // dynamic weights, whose own error is under the others'.
        let k3_row = array(&format!("{prefix}skeleton_adjoint_{tag}.npy"));
        let library = slot.is_some().then(|| k3_at(p, qd));
        let terms = 7 + usize::from(slot.is_some());
        let multiplier = array(&format!("{prefix}multiplier_{tag}.npy"));
        let k3_rows = k3_row.len() / 5;
        let json = |set: &str| -> Value {
            let at = nevpt2_cubic::path(&format!("{prefix}{set}.json"));
            serde_json::from_str(&std::fs::read_to_string(&at).expect("the set's json")).unwrap()
        };
        let third_record = json("third")["record"]["visibility"][tag].clone();
        let multiplier_seen: Vec<[f64; 2]> = (json("multiplier")["record"][tag]["visibility"]
            .as_array()
            .expect("the multiplier's visibility"))
        .iter()
        .map(|pair| [0, 1].map(|i| pair[i].as_f64().expect("a visibility")))
        .collect();
        let (mut n_side, mut zc_side, mut third_side) = (
            Group {
                name: "N's side",
                rows: Vec::new(),
            },
            Group {
                name: "multiplier_zc",
                rows: Vec::new(),
            },
            Group {
                name: "N‴",
                rows: Vec::new(),
            },
        );
        let mut dropped = Vec::new();
        for (t, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| dirs[i].as_slice());
            let through = one(d[0]) * one(d[1]) * one(d[2]);
            let row = |term: usize, col: usize| third[(t * terms + term) * 6 + col];
            // e_corr (2) and phi (6), each value then error.
            let want = row(2, 0) + row(6, 0);
            let (k3, k3_bar) = match &library {
                Some(phi) => (contract(phi, d), 0.0),
                None => (k3_row[t], k3_row[k3_rows + t]),
            };
            let mine = contract(&skeleton, d) + contract(&rotation, d) + contract(&product, d) + k3;
            let kept_n = kept * (largest(&skeleton) + largest(&rotation) + largest(&product));
            let bar = 2.0 * (row(2, 1) + row(6, 1) + k3_bar) + kept_n * through;
            let straight = array(&format!("{prefix}straight_{tag}.npy"));
            println!(
                "{at} triple {t}: skeleton_second {:.6e}, rotation {:.6e}, product {:.6e} (the \
                 straight third {:.6e} ± {:.1e}), k3 {k3:.6e} (the row's {:.6e} ± {:.1e}); e_corr {:.6e}, phi {:.6e}",
                contract(&skeleton, d),
                contract(&rotation, d),
                contract(&product, d),
                straight[t * 6],
                straight[t * 6 + 1],
                k3_row[t],
                k3_row[k3_rows + t],
                row(2, 0),
                row(6, 0)
            );
            let seen = |term: &str| over_error(&third_record, term, t) >= VISIBLE;
            if let Some(slot) = &slot {
                let [x, y, z] = *triple;
                let [skeleton, rotation, _] = &slot.others;
                let without =
                    contract(skeleton, d) + contract(rotation, d) + slot.product[9 * x + 3 * y + z];
                dropped.push(("N's side", t, without + k3 - want, bar));
                // N‴ alone against the straight set's row.
                let (value, error) = (straight[t * 6], straight[t * 6 + 1]);
                let bar = 2.0 * error;
                let without = slot.product[9 * x + 3 * y + z];
                dropped.push(("N‴", t, without - value, bar));
                let visible = value.abs() >= VISIBLE * error;
                third_side
                    .rows
                    .push((contract(&product, d), value, bar, visible));
            }
            n_side
                .rows
                .push((mine, want, bar, seen("e_corr") && seen("phi")));
            let (f_value, f_error) = (multiplier[t * 11 + 5], multiplier[t * 11 + 6]);
            let bar = 2.0 * f_error + kept * largest(&multiplier_zc) * through;
            if let Some(slot) = &slot {
                let without = contract(&slot.others[2], d);
                dropped.push(("multiplier_zc", t, without - f_value, bar));
            }
            zc_side.rows.push((
                contract(&multiplier_zc, d),
                f_value,
                bar,
                multiplier_seen[t][1] >= VISIBLE,
            ));
        }
        assert!(past.is_empty(), "{at}: past their bars: {past:#?}");
        n_side.hold(&at);
        zc_side.hold(&at);
        if slot.is_some() {
            third_side.hold(&at);
        }
        let mut third_seen = 0;
        for (name, t, miss, bar) in dropped {
            let over = miss.abs() / bar;
            println!("{at} {name} triple {t} without the slot: off {miss:.3e}, {over:.2} bars");
            assert!(
                name != "multiplier_zc" || over > VISIBLE,
                "{at} {name} triple {t}: without the weight slot it is off by {over:.2} bars alone"
            );
            third_seen += usize::from(name == "N‴" && over > VISIBLE);
        }
        assert!(
            slot.is_none() || third_seen > 0,
            "{at} N‴: no row tells the weight slot's absence"
        );
    }
}

/// The generators' image of the raw `y_dot` along `c_dot` at the roots `c`
/// with N's adjoint `y` (`hessian_product`'s "The QD product"), every root
/// `dim` long and side by side, formed densely:
/// K*(Σ_r ẏ_r c_rᵀ + ½ Σ_r [ȳ_r u_rᵀ − (K_u ȳ_r) c_rᵀ]).
fn image([c, c_dot, y, y_dot]: [&[f64]; 4], dim: usize) -> Vec<f64> {
    let n = c.len() / dim;
    let dot = |a: &[f64], i: usize, b: &[f64], j: usize| -> f64 {
        (0..dim).map(|e| a[i * dim + e] * b[j * dim + e]).sum()
    };
    let mut u = c_dot.to_vec();
    for r in 0..n {
        for s in 0..n {
            let half = 0.5 * (dot(c, s, c_dot, r) + dot(c, r, c_dot, s));
            (0..dim).for_each(|e| u[r * dim + e] -= half * c[s * dim + e]);
        }
    }
    let mut xi = u.clone();
    for r in 0..n {
        for s in 0..n {
            let along = dot(c, s, &u, r);
            (0..dim).for_each(|e| xi[r * dim + e] -= along * c[s * dim + e]);
        }
    }
    // M, dim × dim at `row dim + column`.
    let mut m = vec![0.0; dim * dim];
    for r in 0..n {
        let mut turned = vec![0.0; dim];
        for s in 0..n {
            let (cy, xy) = (dot(c, s, y, r), dot(&xi, s, y, r));
            (0..dim).for_each(|e| turned[e] += u[s * dim + e] * cy - c[s * dim + e] * xy);
        }
        for i in 0..dim {
            for j in 0..dim {
                let (ri, rj) = (r * dim + i, r * dim + j);
                m[i * dim + j] += (y_dot[ri] - 0.5 * turned[i]) * c[rj] + 0.5 * y[ri] * u[rj];
            }
        }
    }
    // (M − Mᵀ) C − ½ C (Q − Qᵀ), Q = Cᵀ M C.
    let mut out = vec![0.0; n * dim];
    for r in 0..n {
        for i in 0..dim {
            out[r * dim + i] = (0..dim)
                .map(|j| (m[i * dim + j] - m[j * dim + i]) * c[r * dim + j])
                .sum();
        }
    }
    // Cᵀ (M − Mᵀ) C is Q − Qᵀ.
    let first = out.clone();
    for r in 0..n {
        for s in 0..n {
            let q = dot(c, s, &first, r);
            (0..dim).for_each(|i| out[r * dim + i] -= 0.5 * c[s * dim + i] * q);
        }
    }
    out
}

/// The most an element of [`image`] moves by where every element of ȳ moves
/// by at most one: the largest row sum of |∂image/∂ȳ| at `c_dot`.
fn image_per_adjoint(c: &[f64], c_dot: &[f64], dim: usize) -> f64 {
    let none = vec![0.0; c.len()];
    let mut rows = none.clone();
    for e in 0..c.len() {
        let mut unit = none.clone();
        unit[e] = 1.0;
        let column = image([c, c_dot, &unit, &none], dim);
        (rows.iter_mut().zip(&column)).for_each(|(sum, v)| *sum += v.abs());
    }
    rows.into_iter().fold(0.0, f64::max)
}

/// The QD Hessian products' raw ẏ (the module's "The raw ẏ"), SC and PC. The
/// image's bar takes the stencil's σ, an estimate from the run's nine samples
/// of ȳ and no bound: under SC it is 8.5e-12 to 4.3e-11 from run to run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_hessian_products_raw_y_is_the_adjoints_difference_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = Point::unequal();
    let prefix = "qd_unequal_";
    let [d, ..] = directions(&p);
    let stacks = stacks(&p);
    let c_dot = p.along(&d).c_dot;
    let dim = p.roots.len() / p.weights.len();
    let largest = |v: &[f64]| v.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    let off = |a: &[f64], b: &[f64]| max_abs_diff(a, b);
    for qd in &p.qd {
        let start = std::time::Instant::now();
        let at = format!("{:?}", qd.contraction);
        let step = match qd.contraction {
            Contraction::Sc => STEPS.0,
            Contraction::Pc => STEPS.1,
        };
        let Got::Raw(got) = run(&p, qd, prefix, &stacks, Task::Raw(d.clone(), step)) else {
            unreachable!("the task is the raw ẏ");
        };
        println!("{at}: the plan in {:.1} s", start.elapsed().as_secs_f64());
        let (mut y_bar, mut noise) = (0.0, 0.0);
        for (i, name) in ["ḣ̄", "Λ̇", "the raw ẏ"].into_iter().enumerate() {
            let along = |e: usize| got.samples.iter().map(move |f| f[i][e]);
            // D(s) and D(2s), and σ the largest element's by its eighth
            // difference over i = −4..4.
            let [fine, coarse] = [1_i32, 2].map(|rung| -> Vec<f64> {
                let over = f64::from(FIRST_5.denominator() * rung) * step;
                (0..got.product[i].len())
                    .map(|e| {
                        (FIRST_5.points().iter())
                            .map(|&(k, w)| {
                                f64::from(w) * got.samples[(4 + rung * k) as usize][i][e]
                            })
                            .sum::<f64>()
                            / over
                    })
                    .collect()
            });
            // √((8!)² / 16!), an eighth difference's scale at unit noise.
            let gamma: f64 = (1..=8).map(|i| f64::from(i) / f64::from(8 + i)).product();
            let sigma = (0..got.product[i].len()).fold(0.0_f64, |l, e| {
                let mut table: Vec<f64> = along(e).collect();
                while table.len() > 1 {
                    table = table.windows(2).map(|w| w[1] - w[0]).collect();
                }
                l.max(gamma.sqrt() * table[0].abs())
            });
            let spread = off(&fine, &coarse);
            let miss = off(&got.product[i], &fine);
            let bar = 2.0 * spread + 1.5 * sigma / step;
            println!(
                "{at} {name}: {:.6e} at its largest, off the stencil by {miss:.3e}, {:.3} of the \
                 bar {bar:.3e} (spread {spread:.3e}, σ {sigma:.1e})",
                largest(&got.product[i]),
                miss / bar
            );
            assert!(
                miss <= bar,
                "{at}: {name} is off the adjoint's difference by {miss:e}, past {bar:e}"
            );
            (y_bar, noise) = (bar, sigma);
        }
        let raw = &got.product[2];
        let mine = image([&p.roots, &c_dot, &got.y, raw], dim);
        let (miss, scale) = (
            off(&mine, &got.image),
            largest(&got.image).max(largest(raw)),
        );
        let parted = off(raw, &got.image);
        let per_adjoint = image_per_adjoint(&p.roots, &c_dot, dim);
        let bar = 2.0 * noise * per_adjoint + ROUNDOFF * scale;
        println!(
            "{at}: the image off the product's ẏ by {miss:.3e} of {scale:.3e}, {:.3} of the bar \
             {bar:.3e} (σ {noise:.1e}, L {per_adjoint:.3}), the raw ẏ by {parted:.3e}",
            miss / bar
        );
        assert!(
            miss <= bar,
            "{at}: the raw ẏ's image is off the product's ẏ by {miss:e}, past {bar:e}"
        );
        assert!(
            parted > 10.0 * y_bar,
            "{at}: the raw ẏ and its image part by {parted:e}, under ten bars of {y_bar:e}"
        );
    }
}

/// Check (a) at the unequal-weight point (the module's doc), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_unequal_weights_is_the_harnesss_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal_", Contraction::Sc);
}

/// Check (a) at the unequal-weight point (the module's doc), PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_unequal_weights_is_the_harnesss_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal_", Contraction::Pc);
}

/// Check (a) at the equal-weight point (the module's doc), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_equal_weights_is_the_harnesss_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::equal(), "qd_equal_", Contraction::Sc);
}

/// Check (a) at the equal-weight point (the module's doc), PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_equal_weights_is_the_harnesss_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::equal(), "qd_equal_", Contraction::Pc);
}

/// Check (a) and the slot's control at the dynamic-weight point (the
/// module's doc), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_dynamic_weights_is_the_harnesss_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::dynamic(), "qd_dynamic_", Contraction::Sc);
}
