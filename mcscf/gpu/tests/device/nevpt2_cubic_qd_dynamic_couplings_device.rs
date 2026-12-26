//! `common::nevpt2_cubic::qd::couplings` (tier 4; `docs/nevpt2_cubic.md`,
//! "A QD state", eqs. qd3 and hab, "Dynamic weights", "The bars"): the
//! NEVPT2 cubic harness's couplings at the QD point at dynamic weights (β
//! = 3), SC and PC, its set `qd_dynamic_couplings` over
//! `qd_dynamic_point.json`, by `nevpt2_cubic_qd_unequal_couplings_device`'s
//! arrays, steps, bars, checks and guard at this point: every re-solve at
//! its own dynamic weights w(E) (`couplings::at`, the weights following
//! R), check (a) against the pairs' dynamic Lagrangians' numerators
//! (`couplings::numerators`, `Tenants::qd_lagrangian_dynamic`) and state
//! P's dynamic QD-NEVPT2 gradient.
//!
//! - **The control** (the generator, after the shared one): h^AB_PQ's
//!   ladders again at each contraction's `h_second` with the weights held
//!   at R₀'s converged ones (`couplings::held`), into
//!   `qd_dynamic_couplings_control_<sc|pc>.npy` (the `_second_` layout),
//!   R(h) and its bar at the set's σ scaled by the held re-solves'
//!   largest ‖g_SA‖ over the following ones' where it is larger; the
//!   record's `control` holds, under each contraction, its step and the
//!   largest |R_held − R| over the sum of the two bars across the Q ≠ P
//!   elements, [`SEPARATION`] its acceptance (the weights' terms
//!   resolved), and `separated` whether it is past it.
//! - **The row** (the generator, last; [`appends_the_row`] alone): what
//!   eq. qd3 needs along (e, e, v), e the unit Cartesian of coordinate
//!   [`COORDINATE`] and v the directional reference's
//!   (`directional.json`'s `qd_dynamic_<sc|pc>`), where the weights' W‴
//!   term is past ten times the total's bar (`qd_dynamic_total`): over
//!   the pairs (e, e) and (e, v) [`ROW_PAIRS`] at the rungs s, h^AB_PQ's
//!   ladders into `qd_dynamic_couplings_row_second_<sc|pc>.npy` (`[3
//!   rungs][2 pairs][n]`) and every pair's h^A_QQ′ along e and v into
//!   `qd_dynamic_couplings_row_first_<sc|pc>.npy` (`[3 rungs][2][n][n]`).
//!   - h^A is [M(R₀ + s d) − M(R₀ − s d)] / 2s, h^AB_PQ along (u, w) the
//!     same difference along w of u·h_PQ, the analytic numerator at
//!     W^PQ held (`couplings::numerators_at`). H_eff's own second
//!     difference, the arrays' above, does not reach the row's bar: along
//!     e SC's least width is 1.9e-3 bohr, so its ladder settles at 2⁻¹²
//!     alone, where the rounding σ / h² leaves h^AB_PQ 9.9e-5, and with
//!     φ 0.18 per bohr the pair bound 2.1e-4: the W‴ term five bars.
//!   - Each order's step is the largest 2⁻ⁿ from the set's own down at
//!     which the arrays' conditions hold. σ of h^A is the set's scaled by
//!     the row's largest ‖g_SA‖ over the set's where it is larger; of
//!     u·h_PQ, τ ‖J⁻ᵀ‖ (2 + ‖(Z, z)‖) max|H|, a third of the total's S
//!     (`qd::total::residual_estimate`), at τ the largest ‖g_SA‖ plus the
//!     Z-vector's largest residual, plus [`UNIT`] of H_eff's largest.
//!   - Checked: h^A against the numerators at R₀ (check (a)); h^AB_PQ
//!     along (e, v) against (v, e), and against H_eff's own second
//!     difference along (e, e), within both bars.
//!   - The record's `row` holds its steps, σ, bars past 1e-7 and checks.
//!     No array above changes with it.
//! - **The fast case** also reads the control back and holds its
//!   recorded separation, the miss a cubic with the weights' terms
//!   dropped is to show, and holds the row's ladders to their ratio.
//!
//! Slow: `the_qd_dynamic_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_couplings_device::{
    CHECK_A, SECOND, UNIT, directions, generate, the_couplings_are_the_numerators,
    the_ladders_hold_and_the_guard_fails_on_a_changed_point,
};
use crate::nevpt2_cubic_straight_device::name;

use common::fd;
use common::nevpt2_cubic::qd::couplings::{self, Couplings, Geometry, Numerator, PAIRS};
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::skeleton::RUNGS;
use common::nevpt2_cubic::total::{Reference, reference_path};
use common::nevpt2_cubic::{self, Manifest};
use common::water::Contraction;

/// The set's files' prefix: the set is `qd_dynamic_couplings`, its
/// point's `qd_dynamic_point`.
const PREFIX: &str = "qd_dynamic_";
/// The set.
const SET: &str = "qd_dynamic_couplings";
/// The control's least separation from h^AB_PQ, in the two bars' sum.
const SEPARATION: f64 = 10.0;
/// The row's coordinate, `3 A + k`: the W‴ term's largest over the pairs
/// of unit Cartesians is at (2, 2), 2.2e-3 hartree/bohr³.
pub(crate) const COORDINATE: usize = 2;
/// The row's pairs (u, w) over (e, v): u·h_PQ's difference along w.
const ROW_PAIRS: [(usize, usize); 2] = [(0, 0), (0, 1)];

/// The record's floats at `key` under `record`.
fn floats(record: &serde_json::Value, key: &str) -> Vec<f64> {
    (record[key].as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a float"))
        .collect()
}

/// One contraction's h^AB_PQ ladder `d` at step `h` and σ `sigma`: R(h)
/// and its bar.
fn second(d: &[Vec<f64>; 3], h: f64, sigma: &[f64]) -> couplings::Richardson {
    couplings::richardson(d, (h, 2), sigma).unwrap_or_else(|e| panic!("h^AB's {e}"))
}

/// The largest |a − b| / (bar_a + bar_b) over the Q ≠ P elements, P
/// `state`.
fn separation(a: &couplings::Richardson, b: &couplings::Richardson, state: usize) -> f64 {
    let n = a.value.len() / PAIRS.len();
    (0..a.value.len())
        .filter(|at| at % n != state)
        .map(|at| (a.value[at] - b.value[at]).abs() / (a.bar[at] + b.bar[at]))
        .fold(0.0, f64::max)
}

/// The committed ladder `<SET>_<order>_<c>.npy`, a rung each.
fn ladder(order: &str, c: Contraction) -> [Vec<f64>; 3] {
    let at = nevpt2_cubic::path(&format!("{SET}_{order}_{}.npy", name(c)));
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(SET)
        )
    });
    let mut all = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut all).unwrap();
    let per = all.len() / RUNGS.len();
    std::array::from_fn(|k| all[k * per..(k + 1) * per].to_vec())
}

/// The control's separation from the committed h^AB_PQ under `c`.
fn committed_separation(manifest: &Manifest, c: Contraction) -> f64 {
    let record = &manifest.doc["record"];
    let one = &record[name(c)];
    let h = one["h_second"].as_f64().expect("the second's step");
    let state = one["state"].as_u64().expect("state P") as usize;
    let control = &record["control"][name(c)];
    let (want, held) = (
        second(&ladder("second", c), h, &floats(one, "sigma_second")),
        second(&ladder("control", c), h, &floats(control, "sigma")),
    );
    separation(&want, &held, state)
}

/// `manifest`'s inputs' paths.
fn inputs(manifest: &Manifest) -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    (manifest.doc["inputs"].as_object().expect("inputs").keys())
        .map(|k| root.join(k))
        .collect()
}

/// `manifest`'s guard, by name.
fn guard(manifest: &Manifest) -> BTreeMap<String, Vec<f64>> {
    let guard = &manifest.doc["guard"];
    (guard.as_object().expect("a guard").keys())
        .map(|k| (k.clone(), floats(guard, k)))
        .collect()
}

/// The control (the module's doc), then the manifest again with its
/// arrays and record beside the shared generator's.
fn control(p: &Point) {
    let manifest = Manifest::read(SET);
    let dirs = directions(p);
    let mut files = inputs(&manifest);
    let mut record = manifest.doc["record"].clone();
    let mut controls = serde_json::Map::new();
    let mut by_step: Vec<(f64, Vec<Geometry>)> = Vec::new();
    for (c, qd) in CONTRACTIONS.into_iter().zip(&p.qd) {
        let one = &record[name(c)];
        let h = one["h_second"].as_f64().expect("the second's step");
        if !by_step.iter().any(|(x, _)| *x == h) {
            let start = std::time::Instant::now();
            let all = couplings::corners(&dirs, h);
            let geometries: Vec<Geometry> = all.iter().map(|r| couplings::held(p, r)).collect();
            println!(
                "the control at h {h:e}: {} geometries in {:.1} s",
                all.len(),
                start.elapsed().as_secs_f64()
            );
            by_step.push((h, geometries));
        }
        let geometries = &by_step.iter().find(|(x, _)| *x == h).expect("taken").1;
        assert!(
            geometries.iter().all(Geometry::matched),
            "{}: a held-weight root is not R₀'s",
            name(c)
        );
        assert!(
            c != Contraction::Pc || geometries.iter().all(|g| g.holds(p)),
            "PC's dropped counts move with the weights held"
        );
        let stop = geometries
            .iter()
            .fold(0.0_f64, |l, g| l.max(g.gradient_norm));
        let scale = (stop / floats(one, "largest_gradient_norm")[1]).max(1.0);
        let sigma: Vec<f64> = (floats(one, "sigma_second").iter())
            .map(|s| s * scale)
            .collect();
        let ms: Vec<Vec<f64>> = geometries.iter().map(|g| g.projected(qd)).collect();
        let d = Couplings::from(&dirs, h, &ms, qd.state).second;
        let at = nevpt2_cubic::path(&format!("{SET}_control_{}.npy", name(c)));
        let n = qd.eigenvalues.len();
        let flat: Vec<f64> = d.iter().flatten().copied().collect();
        fb_io::npy::write_npy_c(&at, &[RUNGS.len(), PAIRS.len(), n], &flat).unwrap();
        println!("wrote {}", at.display());
        files.push(at);
        let (want, held) = (
            second(&ladder("second", c), h, &floats(one, "sigma_second")),
            second(&d, h, &sigma),
        );
        let apart = separation(&want, &held, qd.state);
        println!(
            "{}: the control's largest separation {apart:.1} bars (h^AB {:?}, held {:?})",
            name(c),
            want.value,
            held.value
        );
        controls.insert(
            name(c).to_owned(),
            json!({"h": h, "sigma": sigma, "largest_gradient_norm": stop, "separation": apart, "separated": apart > SEPARATION}),
        );
    }
    record["control"] = serde_json::Value::Object(controls);
    Manifest::write(SET, &files, &guard(&manifest), record);
}

/// e, the unit Cartesian of [`COORDINATE`], in `n` coordinates.
pub(crate) fn unit(n: usize) -> Vec<f64> {
    let mut e = vec![0.0; n];
    e[COORDINATE] = 1.0;
    e
}

/// The row's committed couplings under `c`, h^A_QQ′ along e and v (`[2]
/// [n²]`) then h^AB_PQ along (e, e) and (e, v) (`[2][n]`), each R(h) with
/// its bar.
///
/// # Panics
/// If an array is missing or a ladder's ratio is off 4.
pub(crate) fn committed_row(
    manifest: &Manifest,
    c: Contraction,
) -> (couplings::Richardson, couplings::Richardson) {
    let one = &manifest.doc["record"]["row"][name(c)];
    let step = |key: &str| one[key].as_f64().expect("a step");
    let first = couplings::richardson(
        &ladder("row_first", c),
        (step("h_first"), 1),
        &floats(one, "sigma_first"),
    )
    .unwrap_or_else(|e| panic!("{}: the row's h^A's {e}", name(c)));
    let second = couplings::richardson(
        &ladder("row_second", c),
        (step("h_second"), 1),
        &floats(one, "sigma_second"),
    )
    .unwrap_or_else(|e| panic!("{}: the row's h^AB's {e}", name(c)));
    (first, second)
}

/// Check (a) on the row: each pair's analytic numerator along e and v
/// against `first` under `c`, within its bar plus [`CHECK_A`]: the lines
/// and whether every one holds.
fn row_check_a(
    dirs: [&[f64]; 2],
    numerators: &[Numerator],
    (c, n): (Contraction, usize),
    first: &couplings::Richardson,
) -> (Vec<serde_json::Value>, bool) {
    let (mut lines, mut holds) = (Vec::new(), true);
    for (k, d) in dirs.into_iter().enumerate() {
        for num in numerators.iter().filter(|x| x.contraction == c) {
            let (q, qq) = num.states;
            let at = k * n * n + q + n * qq;
            let got: f64 = d.iter().zip(&num.value).map(|(x, y)| x * y).sum();
            let (miss, bar) = ((got - first.value[at]).abs(), first.bar[at] + CHECK_A);
            println!(
                "{}: along {}, ({q}, {qq}): d·h {got:+.9e}, miss {miss:.2e} of {bar:.2e}",
                name(c),
                ["e", "v"][k]
            );
            holds &= miss <= bar;
            lines.push(json!({"direction": k, "states": [q, qq], "miss": miss, "bar": bar}));
        }
    }
    (lines, holds)
}

/// The largest |x − y| over x's and y's summed bars.
fn agreement(x: (&[f64], &[f64]), y: (&[f64], &[f64])) -> f64 {
    (0..x.0.len()).fold(0.0_f64, |l, e| {
        l.max((x.0[e] - y.0[e]).abs() / (x.1[e] + y.1[e]))
    })
}

/// One displaced geometry of the row and its numerators.
type Solved = (Geometry, Vec<Numerator>);
/// The geometries of the row's lines, each solved once, by displacement.
type Seen = HashMap<Vec<u64>, Solved>;

/// The row's lines at one step: at each rung s the geometries at ± s d
/// with their numerators, d over e and v.
struct Lines<'a> {
    at: Vec<[[&'a Solved; 2]; 2]>,
}

impl<'a> Lines<'a> {
    /// The lines along `dirs` at `h`, solved into `seen` where missing.
    fn at(p: &Point, dirs: [&[f64]; 2], h: f64, seen: &'a mut Seen) -> Lines<'a> {
        let r = |rung: f64, d: &[f64], sign: f64| -> Vec<f64> {
            d.iter().map(|x| sign * rung * h * x + 0.0).collect()
        };
        let key = |r: &[f64]| -> Vec<u64> { r.iter().map(|x| x.to_bits()).collect() };
        for rung in RUNGS {
            for d in dirs {
                for sign in [1.0, -1.0] {
                    let r = r(rung, d, sign);
                    (seen.entry(key(&r))).or_insert_with(|| couplings::numerators_at(p, &r));
                }
            }
        }
        let seen = &*seen;
        let at = (RUNGS.into_iter())
            .map(|rung| dirs.map(|d| [1.0, -1.0].map(|sign| &seen[&key(&r(rung, d, sign))])))
            .collect();
        Lines { at }
    }

    fn all(&self) -> impl Iterator<Item = &Solved> {
        self.at.iter().flatten().flatten().copied()
    }

    /// The largest ‖g_SA‖ the solves stopped at.
    fn stop(&self) -> f64 {
        self.all().fold(0.0_f64, |l, (g, _)| l.max(g.gradient_norm))
    }

    /// Whether every root is R₀'s and, under PC, every dropped count.
    fn holds(&self, p: &Point, c: Contraction) -> bool {
        self.all()
            .all(|(g, _)| g.matched() && (c == Contraction::Sc || g.holds(p)))
    }

    /// The ladder of the first difference along each of `along`'s lines
    /// (0, e; 1, v) of `f`'s values.
    fn ladder(
        &self,
        h: f64,
        along: &[usize],
        f: impl Fn(usize, &Solved) -> Vec<f64>,
    ) -> [Vec<f64>; 3] {
        std::array::from_fn(|k| {
            (along.iter().enumerate())
                .flat_map(|(at, &w)| {
                    let [plus, minus] = self.at[k][w].map(|g| f(at, g));
                    (plus.into_iter().zip(minus))
                        .map(|(x, y)| (x - y) / (2.0 * RUNGS[k] * h))
                        .collect::<Vec<f64>>()
                })
                .collect()
        })
    }
}

/// u·h_PQ over Q under `c`, P `state`.
fn along(
    numerators: &[Numerator],
    (c, state, n): (Contraction, usize, usize),
    u: &[f64],
) -> Vec<f64> {
    (0..n)
        .map(|q| {
            let value = &pair(numerators, c, (q, state)).value;
            u.iter().zip(value).map(|(x, y)| x * y).sum()
        })
        .collect()
}

/// The pair (Q, Q′)'s numerator under `c`, in either order.
fn pair(numerators: &[Numerator], c: Contraction, (q, qq): (usize, usize)) -> &Numerator {
    (numerators.iter())
        .find(|x| x.contraction == c && x.states == (q.min(qq), q.max(qq)))
        .expect("every pair's numerator")
}

/// One order of the row: its step, ladder, σ, R(h) and the solves' stop.
struct Order {
    h: f64,
    d: [Vec<f64>; 3],
    sigma: Vec<f64>,
    r: couplings::Richardson,
    stop: f64,
}

/// The largest step from `from` down to 2⁻¹⁵ at which `take`'s lines hold
/// and its ladder, with its σ, settles.
fn settled(
    p: &Point,
    (c, dirs, from): (Contraction, [&[f64]; 2], f64),
    seen: &mut Seen,
    take: impl Fn(&Lines<'_>, f64) -> ([Vec<f64>; 3], Vec<f64>),
) -> Order {
    let mut h = from;
    while h >= 2.0_f64.powi(-15) {
        let lines = Lines::at(p, dirs, h, seen);
        if lines.holds(p, c) {
            let (d, sigma) = take(&lines, h);
            match couplings::richardson(&d, (h, 1), &sigma) {
                Ok(r) => {
                    let stop = lines.stop();
                    return Order {
                        h,
                        d,
                        sigma,
                        r,
                        stop,
                    };
                }
                Err(e) => println!("{}: 2^{}: {e}", name(c), h.log2()),
            }
        } else {
            println!("{}: 2^{}: a root or PC's counts move", name(c), h.log2());
        }
        h /= 2.0;
    }
    panic!("{}: no step down to 2^-15 settles the row", name(c));
}

/// The row (the module's doc), then the manifest again with its arrays
/// and record beside the set's.
#[allow(
    clippy::too_many_lines,
    reason = "the two orders, their checks and record"
)]
fn row(p: &Point) {
    let manifest = Manifest::read(SET);
    let reference = CONTRACTIONS.map(|c| Reference::read_case(PREFIX, c));
    let v = reference[0].direction.clone();
    assert_eq!(v, reference[1].direction, "one v under both");
    let e = unit(p.coordinates());
    let dirs = [&e[..], &v[..]];
    let responses = format!("{PREFIX}responses");
    let inverse_norm = Manifest::read(&responses).doc["record"]["operator"]["j_inverse_norm"]
        .as_f64()
        .expect("‖J⁻ᵀ‖");
    let mut files = inputs(&manifest);
    files.push(reference_path("directional.json"));
    files.push(nevpt2_cubic::path(&format!("{responses}.json")));
    let mut record = manifest.doc["record"].clone();
    let start = std::time::Instant::now();
    let (r0, numerators) = couplings::numerators(p);
    let mut seen = Seen::new();
    let mut rows = serde_json::Map::new();
    for (k, (c, qd)) in CONTRACTIONS.into_iter().zip(&p.qd).enumerate() {
        let one = &record[name(c)];
        let (n, state) = (qd.eigenvalues.len(), qd.state);
        let step = |key: &str| one[key].as_f64().expect("a step");
        let scaled = |order: &str, at: usize, stop: f64| -> Vec<f64> {
            let scale = (stop / floats(one, "largest_gradient_norm")[at]).max(1.0);
            (floats(one, &format!("sigma_{order}")).iter())
                .map(|s| s * scale)
                .collect()
        };
        let first = settled(p, (c, dirs, step("h_first")), &mut seen, |lines, h| {
            let d = lines.ladder(h, &[0, 1], |_, (g, _)| g.projected(qd));
            (d, scaled("first", 0, lines.stop()))
        });
        let largest = r0.h_eff[k].iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        let analytic = |lines: &Lines<'_>| -> Vec<f64> {
            (0..n)
                .map(|q| {
                    let (residual, z) = lines.all().fold((0.0_f64, 0.0_f64), |l, (_, x)| {
                        let x = pair(x, c, (q, state));
                        (l.0.max(x.residual), l.1.max(x.z_norm))
                    });
                    (residual + lines.stop()) * inverse_norm * (2.0 + z) * reference[k].max_hessian
                        + UNIT * largest
                })
                .collect()
        };
        // u·h_PQ's differences: (e, e), (e, v), then the check's (v, e).
        let mut second = settled(p, (c, dirs, step("h_second")), &mut seen, |lines, h| {
            let d = lines.ladder(h, &[0, 1, 0], |at, (_, x)| {
                along(x, (c, state, n), [&e, &e, &v][at])
            });
            (d, analytic(lines))
        });
        let own = {
            let lines = Lines::at(p, dirs, second.h, &mut seen);
            let centre = r0.projected(qd);
            let row_p = |m: &[f64], q: usize| m[state + n * q];
            let d: [Vec<f64>; 3] = std::array::from_fn(|k| {
                let [plus, minus] = lines.at[k][0].map(|(g, _)| g.projected(qd));
                let s = RUNGS[k] * second.h;
                (0..n)
                    .map(|q| {
                        (row_p(&plus, q) - 2.0 * row_p(&centre, q) + row_p(&minus, q)) / (s * s)
                    })
                    .collect()
            });
            // Its rounding is four evaluations' over s², `sigma_second` one's.
            let sigma: Vec<f64> = (scaled("second", 1, lines.stop()).iter())
                .map(|s| 4.0 * s)
                .collect();
            self::second(&d, second.h, &sigma)
        };
        let swapped = agreement(
            (&second.r.value[n..2 * n], &second.r.bar[n..2 * n]),
            (&second.r.value[2 * n..], &second.r.bar[2 * n..]),
        );
        let energies = agreement(
            (&second.r.value[..n], &second.r.bar[..n]),
            (&own.value, &own.bar),
        );
        println!(
            "{}: h^AB_PQ along (e, v) and (v, e) agree within {swapped:.2} of both bars, along \
             (e, e) with H_eff's second difference within {energies:.2}",
            name(c)
        );
        assert!(
            swapped <= 1.0 && energies <= 1.0,
            "{}: the row's h^AB_PQ taken twice disagree",
            name(c)
        );
        let (lines, holds) = row_check_a(dirs, &numerators, (c, n), &first.r);
        assert!(holds, "the row's check (a) misses: {lines:?}");
        (second.d.iter_mut()).for_each(|rung| rung.truncate(ROW_PAIRS.len() * n));
        let over: Vec<_> = (0..ROW_PAIRS.len() * n)
            .filter(|&at| at % n != state && second.r.bar[at] >= SECOND)
            .map(|at| json!({"pair": ROW_PAIRS[at / n], "q": at % n, "bar": second.r.bar[at]}))
            .collect();
        for (order, one, shape) in [
            ("first", &first, vec![RUNGS.len(), 2, n, n]),
            ("second", &second, vec![RUNGS.len(), ROW_PAIRS.len(), n]),
        ] {
            println!(
                "{}: the row's {order} at 2^{}, {} geometries so far, {:.1} s: {} resolved, worst \
                 ratio {:.3}; σ {:?}; {:?} ± {:?}",
                name(c),
                one.h.log2(),
                seen.len() + 1,
                start.elapsed().as_secs_f64(),
                one.r.resolved,
                one.r.worst,
                one.sigma,
                one.r.value,
                one.r.bar
            );
            let at = nevpt2_cubic::path(&format!("{SET}_row_{order}_{}.npy", name(c)));
            let flat: Vec<f64> = one.d.iter().flatten().copied().collect();
            fb_io::npy::write_npy_c(&at, &shape, &flat).unwrap();
            println!("wrote {}", at.display());
            files.push(at);
        }
        rows.insert(
            name(c).to_owned(),
            json!({
                "state": state,
                "h_first": first.h,
                "h_second": second.h,
                "sigma_first": first.sigma,
                "sigma_second": second.sigma,
                "largest_gradient_norm": [first.stop, second.stop],
                "over": over,
                "check_a": lines,
                "swapped": swapped,
                "energies": energies,
            }),
        );
    }
    rows.insert("coordinate".to_owned(), json!(COORDINATE));
    rows.insert("v".to_owned(), json!(v));
    rows.insert("pairs".to_owned(), json!(ROW_PAIRS));
    rows.insert("inverse_norm".to_owned(), json!(inverse_norm));
    rows.insert(
        "layout".to_owned(),
        json!({"second": "[rung][pair (u, w) over (e, v)][Q]: the first difference along w of u·h_PQ", "first": "[rung][e, v][Q′][Q]: the first difference of M along e, then v"}),
    );
    record["row"] = serde_json::Value::Object(rows);
    Manifest::write(SET, &files, &guard(&manifest), record);
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

#[test]
fn the_qd_dynamic_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_ladders_hold_and_the_guard_fails_on_a_changed_point(PREFIX);
    let manifest = Manifest::read(SET);
    for c in CONTRACTIONS {
        let recorded = &manifest.doc["record"]["control"][name(c)];
        let apart = committed_separation(&manifest, c);
        println!("{}: the control is {apart:.1} bars from h^AB_PQ", name(c));
        let want = recorded["separation"].as_f64().expect("a separation");
        assert!(
            (apart - want).abs() <= 1e-9 * want.abs(),
            "{}: the control's separation {apart} is not the record's {want}",
            name(c)
        );
        assert_eq!(
            recorded["separated"].as_bool(),
            Some(apart > SEPARATION),
            "{}: the record's `separated`",
            name(c)
        );
        let (first, second) = committed_row(&manifest, c);
        println!(
            "{}: the row's h^A's: {} resolved, worst ratio {:.3}; h^AB_PQ's: {} resolved, worst \
             {:.3}, bars {:?}",
            name(c),
            first.resolved,
            first.worst,
            second.resolved,
            second.worst,
            second.bar
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_couplings_are_the_numerators() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    the_couplings_are_the_numerators(PREFIX, &p);
    let manifest = Manifest::read(SET);
    let v = floats(&manifest.doc["record"]["row"], "v");
    let numerators = couplings::numerators(&p).1;
    for (c, qd) in CONTRACTIONS.into_iter().zip(&p.qd) {
        let first = committed_row(&manifest, c).0;
        let dirs = [&unit(p.coordinates())[..], &v[..]];
        let (lines, holds) = row_check_a(dirs, &numerators, (c, qd.eigenvalues.len()), &first);
        assert!(holds, "the row's check (a) misses: {lines:?}");
    }
}

/// The generator: the ladders into `qd_dynamic_couplings_<second|first>_<sc|pc>.npy`,
/// the control into `qd_dynamic_couplings_control_<sc|pc>.npy`, the row
/// into `qd_dynamic_couplings_row_<second|first>_<sc|pc>.npy` and the
/// manifest into `qd_dynamic_couplings.json`, refused off the ratio or
/// check (a).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let p = point();
    generate(PREFIX, &p);
    control(&p);
    row(&p);
}

/// The row alone, beside the committed set: no other array is taken again.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn appends_the_row() {
    if !fd::writing() {
        return;
    }
    Manifest::read(SET).stale().unwrap();
    row(&point());
}
