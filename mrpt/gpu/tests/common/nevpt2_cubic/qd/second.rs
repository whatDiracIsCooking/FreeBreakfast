//! D_ab g at the equal-weight QD point, committed (`docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eq. cubic's second sum, "A QD state"): the set
//! `qd_equal_multiplier_term`, `qd::multiplier::second`'s rows along each
//! of the triples' pairs of directions, which a case contracts with its own
//! multipliers on the host (`Second::term`). One set for SC and PC: g and
//! the CP columns the paths take are the state average's, no functional of
//! the contraction.
//!
//! - **The array** (`qd_equal_multiplier_term.npy`, `[path][pair][rung]
//!   [row]`): along each path, the CP path with κ_oo in it, then (κ_nr, c)
//!   alone, κ_oo zero, for each of `multiplier::pairs`, D(k h)
//!   at k in `RUNGS` from h = [`H`]: g's rows over the packed pairs, the
//!   roots' CI rows and the pairs' ⟨c_s|H|c_r⟩, f^SA, then the energy's
//!   difference and one evaluation's rounding.
//! - **The guard** ([`held`]): g itself at R₀, and at R₀ + r, r = 4h (a +
//!   b + c), with the parameters held and with them moved along each path.
//!   At R₀ alone it would hold f^SA and the energy only: the point is
//!   stationary, so g_SA, the CI rows and the pairs' are zero there
//!   whatever their scale, and no path enters. With the parameters held
//!   the rows are first order in r, so a row's own change shows at its
//!   full size; along a path they are second order, so a change in a CP
//!   column, first order, stands clear of them. The pairs' rows, the ones
//!   ζ takes, are held each; the others in their projections on seeded
//!   unit vectors.
//! - **The bars** ([`BARS`]), from what one evaluation can move by.

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use fb_mcscf::orbital_pairs::Pairs;
use serde_json::{Value, json};

use super::super::super::fd;
use super::super::assembly::split;
use super::super::multiplier::{Constraint, RUNGS, Second, pairs};
use super::super::straight::SEEDS;
use super::super::{Manifest, command, path, read_in};
use super::multiplier::{constraints_at, second};
use super::point::Point;
use super::straight::directions;

/// The set, its manifest's and its array's name.
pub(crate) const SET: &str = "qd_equal_multiplier_term";
/// The step, bohr: `qd_equal_multiplier`'s, 2⁻⁹.
const H: f64 = 1.0 / 512.0;
/// The guard's projections' seeds.
const PROJECTIONS: [u64; 2] = [76_760, 76_761];
/// The guard's bars by name, two evaluations' distance:
///
/// - `orbital`, `ci` and `pairs`: the point is stationary, so its two
///   solves' ‖g_SA‖ (`SA_POINT_TOL_GRAD`, 1e-11 each) and the CP columns'
///   residuals (1e-10 each, over the corner's 0.05 bohr of coordinates)
///   enter g directly at 3e-11. They leave the state off by ‖A⁻¹‖ = 50
///   times that, 1.5e-9, which A's change over the corner, under 0.1 Eh,
///   takes to 1.5e-10 of g. A row's rounding is n_aux unit roundoffs of
///   |E|, 2.4e-12, on a unit vector over 279 rows at most 4e-11 an
///   evaluation.
/// - `f`: no row of it is stationary, and those 1.5e-9 turn it by at most
///   2 ‖f‖ = 41 Eh of themselves.
/// - `energy`: `qd_equal_point`'s guard's.
const BARS: [(&str, f64); 5] = [
    ("ci", 3e-10),
    ("energy", 1e-9),
    ("f", 6e-8),
    ("orbital", 3e-10),
    ("pairs", 3e-10),
];

/// `run` at `p` with the tangents' (κ, ċ) `moved` in place of its own.
fn along<T>(p: &mut Point, moved: [Vec<f64>; 2], run: impl FnOnce(&Point) -> T) -> T {
    let [kappa, c_dot] = moved;
    let kappa = std::mem::replace(&mut p.tangents.kappa, kappa);
    let c_dot = std::mem::replace(&mut p.tangents.c_dot, c_dot);
    let out = run(p);
    (p.tangents.kappa, p.tangents.c_dot) = (kappa, c_dot);
    out
}

/// The tangents at `p` with κ_oo out.
fn turnless(p: &Point) -> [Vec<f64>; 2] {
    let w = &p.water;
    let pairs = Pairs::new(w.n_mo, w.n_core, w.n_act).expect("the pairs");
    let nr = split(&p.tangents.kappa, &pairs, w.n_mo).0;
    [nr, p.tangents.c_dot.clone()]
}

/// g's extents at `p`: the packed pairs', the CI rows' with the pairs'
/// after them, f^SA's.
fn extents(p: &Point) -> [usize; 3] {
    [
        p.responses.z_o.len() / p.coordinates(),
        p.roots.len() + p.qd[0].zeta.len(),
        p.h_mo.len(),
    ]
}

/// The guard's values at `p` (the module's "The guard"), each name's at
/// R₀, then at R₀ + r with the parameters held and along each path.
///
/// # Panics
/// If a plan fails.
fn held(p: &mut Point) -> BTreeMap<String, Vec<f64>> {
    let n = p.coordinates();
    let dirs = directions(p);
    let corner: Vec<f64> = (0..n)
        .map(|x| 4.0 * H * dirs.iter().map(|d| d[x]).sum::<f64>())
        .collect();
    let mut at = constraints_at(p, &[vec![0.0; n], corner.clone()]);
    let still = [&p.tangents.kappa, &p.tangents.c_dot].map(|v| vec![0.0; v.len()]);
    for moved in [still, turnless(p)] {
        at.extend(along(p, moved, |p| {
            constraints_at(p, std::slice::from_ref(&corner))
        }));
    }
    // R₀, the whole path, the parameters held, κ_oo out: in the doc's order.
    at.swap(1, 2);
    named(p, &at)
}

/// `at`'s rows as a guard holds them (the module's "The guard"), each
/// name's at every one of `at` in turn.
pub(crate) fn named(p: &Point, at: &[Constraint]) -> BTreeMap<String, Vec<f64>> {
    let roots = p.roots.len();
    let projected = |v: &[f64]| {
        PROJECTIONS.map(|seed| {
            let unit = fd::direction(seed, v.len());
            v.iter().zip(&unit).map(|(v, u)| v * u).sum::<f64>()
        })
    };
    let each = |of: &dyn Fn(&Constraint) -> Vec<f64>| at.iter().flat_map(of).collect::<Vec<f64>>();
    [
        ("ci", each(&|g| projected(&g.ci[..roots]).to_vec())),
        ("energy", each(&|g| vec![g.energy])),
        ("f", each(&|g| projected(&g.f).to_vec())),
        ("orbital", each(&|g| projected(&g.orbital).to_vec())),
        ("pairs", each(&|g| g.ci[roots..].to_vec())),
    ]
    .map(|(name, v)| (name.to_owned(), v))
    .into()
}

/// What the array was taken at, which a reader shares.
fn taken() -> Value {
    json!({"h": H, "rungs": RUNGS, "seeds": SEEDS, "pairs": pairs()})
}

/// The committed D_ab g along each path, the whole one then the one with
/// κ_oo out, by its pair of directions, the guard held at `p`: the inputs unchanged and g within its bars, and the guard
/// told from one whose whole path lost κ_oo.
///
/// # Panics
/// If the set is missing, was taken at another step, seed or point, or is
/// stale, naming the command that writes it again; if a plan fails.
pub(crate) fn read(p: &mut Point) -> [HashMap<(usize, usize), Second>; 2] {
    let start = Instant::now();
    let manifest = Manifest::read(SET);
    let mut got = held(p);
    let moved = manifest.hold(&got, &BARS);
    println!(
        "{SET}: the guard moved {moved:.2e}, {:.1} s",
        start.elapsed().as_secs_f64()
    );
    for v in got.values_mut() {
        let k = v.len() / 4;
        v.copy_within(3 * k.., 2 * k);
    }
    assert!(
        manifest.moved(&got, &BARS).is_err(),
        "{SET}: the guard does not see κ_oo leave the path"
    );
    let extents = extents(p);
    let record = &manifest.doc["record"];
    assert!(
        record["taken"] == taken() && record["extents"] == json!(extents),
        "{SET} was taken at another step, seed or point; write it again with `{}`",
        command(SET)
    );
    let (shape, v) = read_in(SET, &format!("{SET}.npy"));
    let rows = extents.iter().sum::<usize>() + 2;
    assert_eq!(shape, [2, pairs().len(), RUNGS.len(), rows], "{SET}.npy");
    let size = v.len() / 2;
    let [orbital, ci, _] = extents;
    [0, 1].map(|path| {
        (pairs().into_iter())
            .zip(v[path * size..][..size].chunks(RUNGS.len() * rows))
            .map(|(pair, v)| {
                let d = [0, 1, 2].map(|k| {
                    let row = &v[k * rows..(k + 1) * rows];
                    Constraint {
                        orbital: row[..orbital].to_vec(),
                        ci: row[orbital..orbital + ci].to_vec(),
                        f: row[orbital + ci..rows - 2].to_vec(),
                        energy: row[rows - 2],
                        rounding: row[rows - 1],
                    }
                });
                (pair, Second { h: H, d })
            })
            .collect()
    })
}

/// The generator's body: the point, D_ab g along each path, and the guard,
/// into the set's array and manifest.
///
/// # Panics
/// If a plan fails or a file cannot be written.
pub(crate) fn write() {
    let start = Instant::now();
    let mut p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let differences = |p: &Point| -> Vec<f64> {
        let dirs = directions(p);
        let mut out = Vec::new();
        for (i, j) in pairs() {
            let begun = Instant::now();
            for d in second(p, (&dirs[i], &dirs[j]), H).d {
                out.extend([d.orbital, d.ci, d.f].concat());
                out.extend([d.energy, d.rounding]);
            }
            println!(
                "D_ab g along ({i}, {j}): {:.1} s",
                begun.elapsed().as_secs_f64()
            );
        }
        out
    };
    let mut all = differences(&p);
    let moved = turnless(&p);
    all.extend(along(&mut p, moved, differences));
    let begun = Instant::now();
    let guard = held(&mut p);
    println!(
        "the guard: {:.1} s, {}",
        begun.elapsed().as_secs_f64(),
        json!(guard)
    );
    let extents = extents(&p);
    let rows = extents.iter().sum::<usize>() + 2;
    let file = path(&format!("{SET}.npy"));
    fb_io::npy::write_npy_c(&file, &[2, pairs().len(), RUNGS.len(), rows], &all).unwrap();
    println!("wrote {}", file.display());
    let record = json!({
        "taken": taken(),
        "extents": extents,
        "layout": {
            "paths": ["whole", "kappa_oo out"],
            "rows": ["orbital", "ci then the pairs", "f", "energy", "rounding"],
            "guard": "g at R0, then at R0 + 4h (a + b + c) with the parameters held and along each path",
            "projections": PROJECTIONS,
        },
    });
    Manifest::write(SET, &[path("qd_equal_point.json"), file], &guard, record);
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}

/// The fast check of the committed set: its inputs are unchanged, and its
/// guard fails on a ten-thousandth's change of any one of g's shares, the
/// readers' own bars over their terms.
///
/// # Panics
/// If either does not hold.
pub(crate) fn the_guard_fails_on_a_changed_share() {
    fails_on_a_changed_share(&Manifest::read(SET), &BARS);
}

/// Whether `manifest`'s inputs are unchanged and its guard, within `bars`,
/// fails on a ten-thousandth's change of any one of its names.
///
/// # Panics
/// If either does not hold.
pub(crate) fn fails_on_a_changed_share(manifest: &Manifest, bars: &[(&str, f64)]) {
    manifest.stale().unwrap();
    let recorded: BTreeMap<String, Vec<f64>> =
        serde_json::from_value(manifest.doc["guard"].clone()).unwrap();
    assert_eq!(manifest.moved(&recorded, bars), Ok(0.0));
    for name in recorded.keys() {
        let mut changed = recorded.clone();
        for v in changed.get_mut(name).unwrap() {
            *v *= 1.0 + 1e-4;
        }
        let e = manifest.moved(&changed, bars).expect_err(name);
        assert!(
            e.contains(name) && e.contains(&command(&manifest.set)),
            "the message names {name} and the command: {e}"
        );
    }
}
