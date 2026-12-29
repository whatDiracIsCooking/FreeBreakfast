//! `common::nevpt2_cubic::total` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", "The residuals", "The bars"): the NEVPT2 cubic harness's
//! check (a), its total E^abv along the one-root directional reference's
//! v against aᵀ R(v) b, SC and PC; and the report on every set.
//!
//! - **The array** (`total_<sc|pc>.npy`, the generator below): along the
//!   pairs (a, b) of `nevpt2_cubic_multiplier_gcas_device`'s `PAIRS`
//!   over the straight set's directions (under SC in the molecule's plane),
//!   and v the reference's (under SC its in-plane part, `total::in_plane`),
//!   each row's E^abv and its bar (`total::Total::richardson`), its L part
//!   and its multiplier part with theirs, aᵀ R(v) b and its bar, and the
//!   parts' ladder ratios ([`COLUMNS`]).
//! - **Check (a)** (the fast case, from the committed rows and the record):
//!   E^abv against aᵀ R(v) b within twice the sum of both bars plus S
//!   (`total::residual_estimate`), under PC plus ε / kept of R(v)'s largest
//!   element; without the multiplier term, L's part alone misses by more
//!   than ten times that bar, unless the record names the term invisible.
//! - **The steps**: the multiplier term's the multiplier set's, 2⁻⁹ bohr;
//!   L's third difference [`H_THIRD`]. Along v L's ladder at 2⁻⁹ does not
//!   settle under SC (ratios 2.2 and −0.9): x^v turns the inactive pair
//!   3.0e-3 Eh apart by κ_oo's 37 a bohr, past 4h's reach.
//! - **The ladder**: each part's ratio within 4 ± a fifth wherever its
//!   spread is past ten times its rounding (`total::Total::ratios`), or
//!   nothing is written.
//! - **The guard** (`total.json`, `nevpt2_cubic::Manifest`): the inputs'
//!   SHA-256s (`point.json`, `responses.json`, `zc.json`, the multiplier
//!   columns and the reference), and L at each point within [`GUARD`],
//!   which the slow case recomputes.
//! - **The report** ([`every_sets_arrays_are_visible_and_named_and_guarded`]):
//!   each array of every set at each point (its [`Report`]'s lists)
//!   against ten times its error bar, printed, or named invisible by that
//!   total's record (at the water `total_pc[0]`: under PC E^abv's bar is
//!   the multiplier term's at 2⁻⁹, `multiplier_pc[0]` itself within ten
//!   bars, so the rows' 0.4 and 0.5 stand at two); every file of the sets'
//!   directory named by a row of `tests/data/README.md`; and every set's
//!   manifest holding its inputs and failing on a changed one.
//! - **At the doublet** ([`DOUBLET_TOTAL`],
//!   `nevpt2_cubic_doublet_total_device`): the same checks over the
//!   `doublet_` files and `directional.json`'s `doublet_<sc|pc>`.
//! - **At the unequal- and equal-weight QD points** (the report alone,
//!   [`REPORTS`]' third and fourth): the `qd_unequal_` and `qd_equal_`
//!   sets' arrays, each invisible one named with its reason here
//!   ([`QD_UNEQUAL_INVISIBLE`], [`QD_EQUAL_INVISIBLE`]) and held to its own
//!   set's recorded visibility, since neither point's total names any;
//!   as at the dynamic weights and at the SA-3 of doublets (SC alone, its
//!   [`Report`]'s `tags`).
//!
//! Slow: `the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_multiplier_device::{
    self as multiplier, DOUBLET_MULTIPLIER, MULTIPLIER, columns,
};
use crate::nevpt2_cubic_third_device::across_irreps;
use common::fd;
use common::nevpt2_cubic::multiplier::RUNGS;
use common::nevpt2_cubic::point::{Case, DOUBLET, Point, WATER};
use common::nevpt2_cubic::straight::{PAIRS, directions};
use common::nevpt2_cubic::total::{self, Reference};
use common::nevpt2_cubic::{self, Manifest, third};
use common::nevpt2_water::Contraction;

/// A total: its name, its case and its point's files' prefix, L's third
/// difference's least step along v (bohr, SC's and PC's) and the
/// multiplier set whose step the term takes.
pub(crate) struct Set {
    name: &'static str,
    case: &'static Case,
    prefix: &'static str,
    h: (f64, f64),
    multiplier: &'static multiplier::Set,
}

/// The report's lists at one point: the total whose record's `invisible`
/// names arrays, the sets, their arrays with a bar, the arrays without,
/// and the arrays named invisible by their own set's record.
struct Report {
    total: &'static str,
    /// The contractions its arrays are written under.
    tags: &'static [&'static str],
    sets: &'static [&'static str],
    arrays: &'static [(&'static str, &'static str, Layout)],
    without_bars: &'static [(&'static str, &'static str)],
    invisible: &'static [Invisible],
}

/// An array named invisible by its set's record: its name, the set, the
/// JSON pointer into the record of the array's largest |value| over its
/// bar, and why the bar is past it.
struct Invisible {
    name: &'static str,
    set: &'static str,
    at: &'static str,
    why: &'static str,
}

/// The set (the module's doc, "The steps").
const TOTAL: Set = Set {
    name: "total",
    case: &WATER,
    prefix: "",
    h: (1.0 / 2048.0, 1.0 / 2048.0),
    multiplier: &MULTIPLIER,
};

/// `doublet_total`, the set at `point::DOUBLET`'s point
/// (`nevpt2_cubic_doublet_total_device`), L's step `doublet_third`'s and
/// the term's `doublet_multiplier`'s: the doublet's κ_oo is far smaller
/// than the water's.
pub(crate) const DOUBLET_TOTAL: Set = Set {
    name: "doublet_total",
    case: &DOUBLET,
    prefix: "doublet_",
    h: (1.0 / 512.0, 1.0 / 512.0),
    multiplier: &DOUBLET_MULTIPLIER,
};

/// Both contractions' tags, the reports' that write each.
const BOTH: [&str; 2] = ["sc", "pc"];

/// The points the report covers: the water's, the doublet's and the
/// unequal-weight QD point's.
static REPORTS: [Report; 6] = [
    Report {
        total: "total",
        tags: &BOTH,
        sets: &SETS,
        arrays: &ARRAYS,
        without_bars: &WITHOUT_BARS,
        invisible: &[],
    },
    Report {
        total: "doublet_total",
        tags: &BOTH,
        sets: &DOUBLET_SETS,
        arrays: &DOUBLET_ARRAYS,
        without_bars: &DOUBLET_WITHOUT_BARS,
        invisible: &[],
    },
    Report {
        total: "qd_unequal_total",
        tags: &BOTH,
        sets: &QD_UNEQUAL_SETS,
        arrays: &QD_UNEQUAL_ARRAYS,
        without_bars: &QD_UNEQUAL_WITHOUT_BARS,
        invisible: &QD_UNEQUAL_INVISIBLE,
    },
    Report {
        total: "qd_equal_total",
        tags: &BOTH,
        sets: &QD_EQUAL_SETS,
        arrays: &QD_EQUAL_ARRAYS,
        without_bars: &QD_EQUAL_WITHOUT_BARS,
        invisible: &QD_EQUAL_INVISIBLE,
    },
    Report {
        total: "qd_dynamic_total",
        tags: &BOTH,
        sets: &QD_DYNAMIC_SETS,
        arrays: &QD_DYNAMIC_ARRAYS,
        without_bars: &QD_DYNAMIC_WITHOUT_BARS,
        invisible: &QD_DYNAMIC_INVISIBLE,
    },
    Report {
        total: "qd_doublet_total",
        tags: &["sc"],
        sets: &QD_DOUBLET_SETS,
        arrays: &QD_DOUBLET_ARRAYS,
        without_bars: &QD_DOUBLET_WITHOUT_BARS,
        invisible: &QD_DOUBLET_INVISIBLE,
    },
];

impl Set {
    fn step(&self, c: Contraction) -> (f64, f64) {
        let third = match c {
            Contraction::Sc => self.h.0,
            Contraction::Pc => self.h.1,
        };
        (third, self.multiplier.step(c))
    }

    /// The report's lists at the total's point.
    fn report(&self) -> &'static Report {
        (REPORTS.iter().find(|r| r.total == self.name))
            .unwrap_or_else(|| panic!("{} has a report", self.name))
    }
}

/// The ladder's ratio, 4 within a fifth.
const RATIO: (f64, f64) = (4.0, 0.8);
/// A row's columns.
const COLUMNS: [&str; 10] = [
    "value",
    "error",
    "third",
    "third_error",
    "multiplier",
    "multiplier_error",
    "reference",
    "reference_error",
    "third_ratio",
    "multiplier_ratio",
];
/// The guard's bar on L at each point, hartree: two Lagrangian solves'
/// multipliers move about 1e-10.
const GUARD: f64 = 1e-8;
/// SC's κ across the irreps along v's in-plane part, of its largest: the
/// tangents' 1e-10 solve.
const SYMMETRIC: f64 = 1e-9;
/// A visible array: some component past ten times its bar.
const VISIBLE: f64 = 10.0;
/// The kept span's repeatability under PC: one rounding in a class
/// metric.
const ETA: f64 = f64::EPSILON;
const SCHEMES: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

/// The water's sets, each with a manifest `<set>.json`.
const SETS: [&str; 10] = [
    "point",
    "zc",
    "b",
    "straight",
    "responses",
    "b_shares",
    "multiplier",
    "skeleton",
    "third",
    "total",
];

/// How an array holds its values and bars.
#[derive(Clone, Copy)]
enum Layout {
    /// `<name>.npy` and `<name>_error_bar.npy`, `parts` arrays stacked.
    Beside { parts: usize },
    /// `[2][…]`: the values, then the bars.
    Halves,
    /// `[5][…]`: R, the bar, then the ladder.
    Fifths,
    /// Rows of `width` columns, value and bar at `at` and `at + 1`; `terms`
    /// arrays interleaved row by row.
    Rows {
        width: usize,
        at: usize,
        terms: usize,
    },
}

/// The water's arrays with a bar, `<file>_<tag>`, by set, and their
/// layouts.
const ARRAYS: [(&str, &str, Layout); 14] = [
    ("b", "b", Layout::Beside { parts: 1 }),
    ("b_shares", "b_shares", Layout::Beside { parts: 3 }),
    ("zc", "zcx", Layout::Halves),
    ("responses", "responses_zx", Layout::Halves),
    ("responses", "responses_zcx_from_b", Layout::Halves),
    ("skeleton", "k3_adjoint", Layout::Fifths),
    ("skeleton", "k3_relaxed", Layout::Fifths),
    ("skeleton", "k3_relaxed_moved", Layout::Fifths),
    ("skeleton", "k3_root", Layout::Fifths),
    ("skeleton", "k3_root_moved", Layout::Fifths),
    (
        "straight",
        "straight",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 1,
        },
    ),
    (
        "multiplier",
        "multiplier",
        Layout::Rows {
            width: 11,
            at: 0,
            terms: 1,
        },
    ),
    (
        "third",
        "third",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 6,
        },
    ),
    (
        "total",
        "total",
        Layout::Rows {
            width: COLUMNS.len(),
            at: 0,
            terms: 1,
        },
    ),
];

/// The water's arrays with no bar of their own, and why.
const WITHOUT_BARS: [(&str, &str); 2] = [
    (
        "point_fd.npy",
        "a five-point difference of the inputs, t_A's check, no bar",
    ),
    ("zc_ladder_", "zcx's ladder and rounding, the bar zcx's own"),
];

/// The doublet's sets.
const DOUBLET_SETS: [&str; 10] = [
    "doublet_point",
    "doublet_zc",
    "doublet_b",
    "doublet_straight",
    "doublet_responses",
    "doublet_b_shares",
    "doublet_multiplier",
    "doublet_skeleton",
    "doublet_third",
    "doublet_total",
];

/// The doublet's arrays with a bar, as [`ARRAYS`].
const DOUBLET_ARRAYS: [(&str, &str, Layout); 14] = [
    ("doublet_b", "doublet_b", Layout::Beside { parts: 1 }),
    (
        "doublet_b_shares",
        "doublet_b_shares",
        Layout::Beside { parts: 3 },
    ),
    ("doublet_zc", "doublet_zcx", Layout::Halves),
    ("doublet_responses", "doublet_responses_zx", Layout::Halves),
    (
        "doublet_responses",
        "doublet_responses_zcx_from_b",
        Layout::Halves,
    ),
    (
        "doublet_skeleton",
        "doublet_skeleton_adjoint",
        Layout::Fifths,
    ),
    (
        "doublet_skeleton",
        "doublet_skeleton_relaxed",
        Layout::Fifths,
    ),
    (
        "doublet_skeleton",
        "doublet_skeleton_relaxed_moved",
        Layout::Fifths,
    ),
    ("doublet_skeleton", "doublet_skeleton_root", Layout::Fifths),
    (
        "doublet_skeleton",
        "doublet_skeleton_root_moved",
        Layout::Fifths,
    ),
    (
        "doublet_straight",
        "doublet_straight",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 1,
        },
    ),
    (
        "doublet_multiplier",
        "doublet_multiplier",
        Layout::Rows {
            width: 11,
            at: 0,
            terms: 1,
        },
    ),
    (
        "doublet_third",
        "doublet_third",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 6,
        },
    ),
    (
        "doublet_total",
        "doublet_total",
        Layout::Rows {
            width: COLUMNS.len(),
            at: 0,
            terms: 1,
        },
    ),
];

/// The doublet's arrays with no bar of their own, as [`WITHOUT_BARS`].
const DOUBLET_WITHOUT_BARS: [(&str, &str); 2] = [
    (
        "doublet_point_fd.npy",
        "a five-point difference of the inputs, t_A's check, no bar",
    ),
    (
        "doublet_zc_ladder_",
        "zcx's ladder and rounding, the bar zcx's own",
    ),
];

/// The unequal-weight QD point's sets (`qd_unequal_lx` has no array).
const QD_UNEQUAL_SETS: [&str; 12] = [
    "qd_unequal_point",
    "qd_unequal_zc",
    "qd_unequal_lx",
    "qd_unequal_b",
    "qd_unequal_straight",
    "qd_unequal_responses",
    "qd_unequal_b_shares",
    "qd_unequal_multiplier",
    "qd_unequal_skeleton",
    "qd_unequal_third",
    "qd_unequal_couplings",
    "qd_unequal_total",
];

/// The unequal-weight QD point's arrays with a bar, as [`ARRAYS`]: b^A's
/// four shares (n, ρ, z, the pairs), `qd::third::TERMS`' seven terms, and
/// the total's couplings along v, values then bars.
const QD_UNEQUAL_ARRAYS: [(&str, &str, Layout); 15] = [
    ("qd_unequal_b", "qd_unequal_b", Layout::Beside { parts: 1 }),
    (
        "qd_unequal_b_shares",
        "qd_unequal_b_shares",
        Layout::Beside { parts: 4 },
    ),
    ("qd_unequal_zc", "qd_unequal_zcx", Layout::Halves),
    (
        "qd_unequal_responses",
        "qd_unequal_responses_zx",
        Layout::Halves,
    ),
    (
        "qd_unequal_responses",
        "qd_unequal_responses_zcx_from_b",
        Layout::Halves,
    ),
    (
        "qd_unequal_skeleton",
        "qd_unequal_skeleton_adjoint",
        Layout::Fifths,
    ),
    (
        "qd_unequal_skeleton",
        "qd_unequal_skeleton_relaxed",
        Layout::Fifths,
    ),
    (
        "qd_unequal_skeleton",
        "qd_unequal_skeleton_relaxed_moved",
        Layout::Fifths,
    ),
    (
        "qd_unequal_skeleton",
        "qd_unequal_skeleton_root",
        Layout::Fifths,
    ),
    (
        "qd_unequal_skeleton",
        "qd_unequal_skeleton_root_moved",
        Layout::Fifths,
    ),
    (
        "qd_unequal_straight",
        "qd_unequal_straight",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_unequal_multiplier",
        "qd_unequal_multiplier",
        Layout::Rows {
            width: 11,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_unequal_third",
        "qd_unequal_third",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 7,
        },
    ),
    (
        "qd_unequal_total",
        "qd_unequal_total",
        Layout::Rows {
            width: 10,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_unequal_total",
        "qd_unequal_total_couplings",
        Layout::Halves,
    ),
];

/// The unequal-weight QD point's arrays with no bar of their own, as
/// [`WITHOUT_BARS`].
const QD_UNEQUAL_WITHOUT_BARS: [(&str, &str); 4] = [
    (
        "qd_unequal_point_fd.npy",
        "a five-point difference of the inputs, t_A's check, no bar",
    ),
    (
        "qd_unequal_zc_ladder_",
        "zcx's ladder and rounding, the bar zcx's own",
    ),
    (
        "qd_unequal_couplings_first_",
        "the first differences' ladder, each rung's; the bar the record's σ through the \
         Richardson step, which the total's couplings carry",
    ),
    (
        "qd_unequal_couplings_second_",
        "the second differences' ladder, each rung's; the bar the record's σ through the \
         Richardson step, which the total's couplings carry",
    ),
];

/// The unequal-weight QD point's arrays within ten bars, each with its
/// record's visibility.
const QD_UNEQUAL_INVISIBLE: [Invisible; 4] = [
    Invisible {
        name: "qd_unequal_third_sc[0]",
        set: "qd_unequal_third",
        at: "/visibility/sc/7/over_error",
        why: "L whole at E^corr's SC step, 2⁻¹⁵ or 2⁻¹⁴ under the least SC width, where \
              E_ρ's 114 Eh rounding over h³ is its bar; its six terms, each at its own step, \
              are visible",
    },
    Invisible {
        name: "qd_unequal_multiplier_pc[0]",
        set: "qd_unequal_multiplier",
        at: "/pc/visibility/0/0",
        why: "the committed λ^d's bars through |R_ab g| dominate the term's; over the \
              difference's own bar, the record's next visibility, it is visible",
    },
    Invisible {
        name: "qd_unequal_total_sc[0]",
        set: "qd_unequal_total",
        at: "/sc/rows/0/visibility",
        why: "E_P^abv's bar is the multiplier term's, the committed λ^d's bars through \
              |R_ab g|; the record's rows name the term and eq. qd3's invisible",
    },
    Invisible {
        name: "qd_unequal_total_pc[0]",
        set: "qd_unequal_total",
        at: "/pc/rows/0/visibility",
        why: "E_P^abv's bar is the multiplier term's, the committed λ^d's bars through \
              |R_ab g|; the record's rows name the term and eq. qd3's invisible",
    },
];

/// The equal-weight QD point's sets.
const QD_EQUAL_SETS: [&str; 11] = [
    "qd_equal_point",
    "qd_equal_zc",
    "qd_equal_b",
    "qd_equal_straight",
    "qd_equal_responses",
    "qd_equal_b_shares",
    "qd_equal_multiplier",
    "qd_equal_skeleton",
    "qd_equal_third",
    "qd_equal_couplings",
    "qd_equal_total",
];

/// The equal-weight QD point's arrays with a bar, as [`QD_UNEQUAL_ARRAYS`],
/// and each pair's ζ^A.
const QD_EQUAL_ARRAYS: [(&str, &str, Layout); 16] = [
    ("qd_equal_b", "qd_equal_b", Layout::Beside { parts: 1 }),
    (
        "qd_equal_b_shares",
        "qd_equal_b_shares",
        Layout::Beside { parts: 4 },
    ),
    ("qd_equal_zc", "qd_equal_zcx", Layout::Halves),
    (
        "qd_equal_responses",
        "qd_equal_responses_zx",
        Layout::Halves,
    ),
    (
        "qd_equal_responses",
        "qd_equal_responses_zcx_from_b",
        Layout::Halves,
    ),
    (
        "qd_equal_responses",
        "qd_equal_responses_zetax",
        Layout::Halves,
    ),
    (
        "qd_equal_skeleton",
        "qd_equal_skeleton_adjoint",
        Layout::Fifths,
    ),
    (
        "qd_equal_skeleton",
        "qd_equal_skeleton_relaxed",
        Layout::Fifths,
    ),
    (
        "qd_equal_skeleton",
        "qd_equal_skeleton_relaxed_moved",
        Layout::Fifths,
    ),
    (
        "qd_equal_skeleton",
        "qd_equal_skeleton_root",
        Layout::Fifths,
    ),
    (
        "qd_equal_skeleton",
        "qd_equal_skeleton_root_moved",
        Layout::Fifths,
    ),
    (
        "qd_equal_straight",
        "qd_equal_straight",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_equal_multiplier",
        "qd_equal_multiplier",
        Layout::Rows {
            width: 11,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_equal_third",
        "qd_equal_third",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 7,
        },
    ),
    (
        "qd_equal_total",
        "qd_equal_total",
        Layout::Rows {
            width: 10,
            at: 0,
            terms: 1,
        },
    ),
    ("qd_equal_total", "qd_equal_total_couplings", Layout::Halves),
];

/// The equal-weight QD point's arrays with no bar of their own, as
/// [`WITHOUT_BARS`].
const QD_EQUAL_WITHOUT_BARS: [(&str, &str); 4] = [
    (
        "qd_equal_point_fd.npy",
        "a five-point difference of the inputs, t_A's check, no bar",
    ),
    (
        "qd_equal_zc_ladder_",
        "zcx's ladder and rounding, the bar zcx's own",
    ),
    (
        "qd_equal_couplings_first_",
        "the first differences' ladder, each rung's; the bar the record's σ through the \
         Richardson step, which the total's couplings carry",
    ),
    (
        "qd_equal_couplings_second_",
        "the second differences' ladder, each rung's; the bar the record's σ through the \
         Richardson step, which the total's couplings carry",
    ),
];

/// The equal-weight QD point's arrays within ten bars, as
/// [`QD_UNEQUAL_INVISIBLE`].
const QD_EQUAL_INVISIBLE: [Invisible; 6] = [
    Invisible {
        name: "qd_equal_third_sc[0]",
        set: "qd_equal_third",
        at: "/visibility/sc/7/over_error",
        why: "L whole at E^corr's SC step, 2⁻¹³ under the least SC width, where E_ρ's \
              rounding over h³ is its bar; its six terms, each at its own step, are visible",
    },
    Invisible {
        name: "qd_equal_third_pc[0]",
        set: "qd_equal_third",
        at: "/visibility/pc/7/over_error",
        why: "L whole at E^corr's PC step, 2⁻¹¹, where E_ρ's rounding over h³ is its bar; \
              its six terms, each at its own step, are visible",
    },
    Invisible {
        name: "qd_equal_multiplier_sc[0]",
        set: "qd_equal_multiplier",
        at: "/sc/visibility/2/0",
        why: "the committed λ^d's bars through |R_ab g| dominate the term's; over the \
              difference's own bar, the record's next visibility, it is visible",
    },
    Invisible {
        name: "qd_equal_multiplier_pc[0]",
        set: "qd_equal_multiplier",
        at: "/pc/visibility/2/0",
        why: "the committed λ^d's bars through |R_ab g| dominate the term's; over the \
              difference's own bar, the record's next visibility, it is visible",
    },
    Invisible {
        name: "qd_equal_total_sc[0]",
        set: "qd_equal_total",
        at: "/sc/rows/0/visibility",
        why: "E_P^abv's bar is the multiplier term's, the committed λ^d's bars through \
              |R_ab g|; the record's rows name the term and eq. qd3's invisible",
    },
    Invisible {
        name: "qd_equal_total_pc[0]",
        set: "qd_equal_total",
        at: "/pc/rows/0/visibility",
        why: "E_P^abv's bar is the multiplier term's, the committed λ^d's bars through \
              |R_ab g|; the record's rows name the term and eq. qd3's invisible",
    },
];

/// The QD point at dynamic weights' sets.
const QD_DYNAMIC_SETS: [&str; 12] = [
    "qd_dynamic_point",
    "qd_dynamic_zc",
    "qd_dynamic_b",
    "qd_dynamic_scalars",
    "qd_dynamic_couplings",
    "qd_dynamic_skeleton",
    "qd_dynamic_straight",
    "qd_dynamic_b_shares",
    "qd_dynamic_responses",
    "qd_dynamic_third",
    "qd_dynamic_multiplier",
    "qd_dynamic_total",
];

/// The QD point at dynamic weights' arrays with a bar, as
/// [`QD_UNEQUAL_ARRAYS`]: b^A's five shares (the weights' term the fifth),
/// μ^A beside (Z, {z_r}, Θ)^A, and `qd::third::TERMS_DYNAMIC`'s eight.
const QD_DYNAMIC_ARRAYS: [(&str, &str, Layout); 16] = [
    ("qd_dynamic_b", "qd_dynamic_b", Layout::Beside { parts: 1 }),
    (
        "qd_dynamic_b_shares",
        "qd_dynamic_b_shares",
        Layout::Beside { parts: 5 },
    ),
    ("qd_dynamic_zc", "qd_dynamic_zcx", Layout::Halves),
    (
        "qd_dynamic_responses",
        "qd_dynamic_responses_zx",
        Layout::Halves,
    ),
    (
        "qd_dynamic_responses",
        "qd_dynamic_responses_zcx_from_b",
        Layout::Halves,
    ),
    (
        "qd_dynamic_responses",
        "qd_dynamic_responses_mu",
        Layout::Halves,
    ),
    (
        "qd_dynamic_skeleton",
        "qd_dynamic_skeleton_adjoint",
        Layout::Fifths,
    ),
    (
        "qd_dynamic_skeleton",
        "qd_dynamic_skeleton_relaxed",
        Layout::Fifths,
    ),
    (
        "qd_dynamic_skeleton",
        "qd_dynamic_skeleton_relaxed_moved",
        Layout::Fifths,
    ),
    (
        "qd_dynamic_skeleton",
        "qd_dynamic_skeleton_root",
        Layout::Fifths,
    ),
    (
        "qd_dynamic_skeleton",
        "qd_dynamic_skeleton_root_moved",
        Layout::Fifths,
    ),
    (
        "qd_dynamic_straight",
        "qd_dynamic_straight",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_dynamic_multiplier",
        "qd_dynamic_multiplier",
        Layout::Rows {
            width: 11,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_dynamic_third",
        "qd_dynamic_third",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 8,
        },
    ),
    (
        "qd_dynamic_total",
        "qd_dynamic_total",
        Layout::Rows {
            width: 10,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_dynamic_total",
        "qd_dynamic_total_couplings",
        Layout::Halves,
    ),
];

/// The QD point at dynamic weights' arrays with no bar of their own or no
/// contraction's tag, as [`WITHOUT_BARS`].
const QD_DYNAMIC_WITHOUT_BARS: [(&str, &str); 7] = [
    (
        "qd_dynamic_point_fd.npy",
        "a five-point difference of the inputs, t_A's check, no bar",
    ),
    (
        "qd_dynamic_zc_ladder_",
        "zcx's ladder and rounding, the bar zcx's own",
    ),
    (
        "qd_dynamic_couplings_first_",
        "the first differences' ladder, each rung's; the bar the record's σ through the \
         Richardson step, which the total's couplings carry",
    ),
    (
        "qd_dynamic_couplings_second_",
        "the second differences' ladder, each rung's; the bar the record's σ through the \
         Richardson step, which the total's couplings carry",
    ),
    (
        "qd_dynamic_couplings_control_",
        "h^AB_PQ's ladders at the weights held, the second's layout; its separation from \
         h^AB_PQ is its own set's check",
    ),
    (
        "qd_dynamic_couplings_row_",
        "the row (e, e, v)'s first and second ladders, each rung's; their bars the record's σ \
         through the Richardson step, which the total's row carries",
    ),
    (
        "qd_dynamic_scalars_",
        "the path scalars, one file for both contractions, no `_<sc|pc>` tag; its own fast \
         case holds a component of each past ten bars",
    ),
];

/// The SA-3 of doublets' QD point's sets, SC alone.
const QD_DOUBLET_SETS: [&str; 11] = [
    "qd_doublet_point",
    "qd_doublet_zc",
    "qd_doublet_b",
    "qd_doublet_straight",
    "qd_doublet_responses",
    "qd_doublet_b_shares",
    "qd_doublet_multiplier",
    "qd_doublet_skeleton",
    "qd_doublet_third",
    "qd_doublet_couplings",
    "qd_doublet_total",
];

/// The SA-3 of doublets' QD point's arrays with a bar, as
/// [`QD_EQUAL_ARRAYS`], SC alone.
const QD_DOUBLET_ARRAYS: [(&str, &str, Layout); 16] = [
    ("qd_doublet_b", "qd_doublet_b", Layout::Beside { parts: 1 }),
    (
        "qd_doublet_b_shares",
        "qd_doublet_b_shares",
        Layout::Beside { parts: 4 },
    ),
    ("qd_doublet_zc", "qd_doublet_zcx", Layout::Halves),
    (
        "qd_doublet_responses",
        "qd_doublet_responses_zx",
        Layout::Halves,
    ),
    (
        "qd_doublet_responses",
        "qd_doublet_responses_zcx_from_b",
        Layout::Halves,
    ),
    (
        "qd_doublet_responses",
        "qd_doublet_responses_zetax",
        Layout::Halves,
    ),
    (
        "qd_doublet_skeleton",
        "qd_doublet_skeleton_adjoint",
        Layout::Fifths,
    ),
    (
        "qd_doublet_skeleton",
        "qd_doublet_skeleton_relaxed",
        Layout::Fifths,
    ),
    (
        "qd_doublet_skeleton",
        "qd_doublet_skeleton_relaxed_moved",
        Layout::Fifths,
    ),
    (
        "qd_doublet_skeleton",
        "qd_doublet_skeleton_root",
        Layout::Fifths,
    ),
    (
        "qd_doublet_skeleton",
        "qd_doublet_skeleton_root_moved",
        Layout::Fifths,
    ),
    (
        "qd_doublet_straight",
        "qd_doublet_straight",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_doublet_multiplier",
        "qd_doublet_multiplier",
        Layout::Rows {
            width: 11,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_doublet_third",
        "qd_doublet_third",
        Layout::Rows {
            width: 6,
            at: 0,
            terms: 7,
        },
    ),
    (
        "qd_doublet_total",
        "qd_doublet_total",
        Layout::Rows {
            width: 10,
            at: 0,
            terms: 1,
        },
    ),
    (
        "qd_doublet_total",
        "qd_doublet_total_couplings",
        Layout::Halves,
    ),
];

/// The SA-3 of doublets' QD point's arrays with no bar of their own, as
/// [`QD_EQUAL_WITHOUT_BARS`].
const QD_DOUBLET_WITHOUT_BARS: [(&str, &str); 4] = [
    (
        "qd_doublet_point_fd.npy",
        "a five-point difference of the inputs, t_A's check, no bar",
    ),
    (
        "qd_doublet_zc_ladder_",
        "zcx's ladder and rounding, the bar zcx's own",
    ),
    (
        "qd_doublet_couplings_first_",
        "the first differences' ladder, each rung's; the bar the record's σ through the \
         Richardson step, which the total's couplings carry",
    ),
    (
        "qd_doublet_couplings_second_",
        "the second differences' ladder, each rung's; the bar the record's σ through the \
         Richardson step, which the total's couplings carry",
    ),
];

/// The SA-3 of doublets' QD point's arrays within ten bars, as
/// [`QD_UNEQUAL_INVISIBLE`].
const QD_DOUBLET_INVISIBLE: [Invisible; 0] = [];

/// The QD point at dynamic weights' arrays within ten bars, as
/// [`QD_UNEQUAL_INVISIBLE`].
const QD_DYNAMIC_INVISIBLE: [Invisible; 4] = [
    Invisible {
        name: "qd_dynamic_third_sc[0]",
        set: "qd_dynamic_third",
        at: "/visibility/sc/0/over_error",
        why: "L whole at E^corr's SC step, 2⁻¹³ under the least SC width, where E_ρ's \
              rounding over h³ is its bar; its seven terms, each at its own step, are visible",
    },
    Invisible {
        name: "qd_dynamic_multiplier_pc[0]",
        set: "qd_dynamic_multiplier",
        at: "/pc/visibility/0/0",
        why: "the committed λ^d's bars through |R_ab g| dominate the term's; over the \
              difference's own bar, the record's next visibility, it is visible",
    },
    Invisible {
        name: "qd_dynamic_total_sc[0]",
        set: "qd_dynamic_total",
        at: "/sc/rows/2/visibility",
        why: "E_P^abv's bar is the multiplier term's, the committed λ^d's bars through \
              |R_ab g|; the record's rows name the term and eq. qd3's invisible",
    },
    Invisible {
        name: "qd_dynamic_total_pc[0]",
        set: "qd_dynamic_total",
        at: "/pc/rows/2/visibility",
        why: "E_P^abv's bar is the multiplier term's, the committed λ^d's bars through \
              |R_ab g|; the record's rows name the term and eq. qd3's invisible",
    },
];

/// The committed `file` under `dir`: its shape and its values in C order.
fn read_in(at: &std::path::Path, set: &str) -> (Vec<usize>, Vec<f64>) {
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(set)
        )
    };
    let shape = fb_io::npy::read_npy_shape(at).unwrap_or_else(|e| again(&e));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    (shape, v)
}

/// `case`'s point under `c`, timed.
fn point(case: &'static Case, c: Contraction) -> Point {
    let start = std::time::Instant::now();
    let p = Point::on(case, c, &[]).0;
    println!("the {c:?} point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// L at `p`, the guard's value.
fn guarded(p: &Point) -> Vec<f64> {
    vec![third::terms_at(p, &vec![0.0; p.coordinates()])[0]]
}

fn floats(v: &Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// Check (a) on one committed row: the bar, the miss, and L's part
/// alone's miss (the module's "Check (a)").
fn check_a(row: &[f64], extra: f64) -> (f64, f64, f64) {
    let bar = 2.0 * (row[1] + row[7]) + extra;
    ((row[0] - row[6]).abs(), (row[2] - row[6]).abs(), bar)
}

/// The committed rows meet the reference, L's part alone does not, and
/// the guard fails on a changed input.
#[test]
fn the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input() {
    the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input_of(&TOTAL);
}

/// The fast case's checks over `set`.
pub(crate) fn the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input_of(
    set: &Set,
) {
    let manifest = Manifest::read(set.name);
    manifest.stale().unwrap();
    let record = &manifest.doc["record"];
    for (c, tag) in SCHEMES {
        let file = format!("{}_{tag}.npy", set.name);
        let (shape, v) = read_in(&nevpt2_cubic::path(&file), set.name);
        assert_eq!(shape, [PAIRS.len(), COLUMNS.len()], "{tag}'s shape");
        let reference = Reference::read_case(set.prefix, c);
        let at = &record[tag];
        let dirs: Vec<Vec<f64>> = (at["directions"].as_array().unwrap().iter())
            .map(floats)
            .collect();
        assert_eq!(
            floats(&at["reference_direction"]),
            reference.direction,
            "{tag}: the record's v is the reference's"
        );
        let extra = at["extra"].as_f64().unwrap();
        let invisible = at["term_invisible"].as_bool().unwrap();
        for ((i, j), row) in PAIRS.iter().zip(v.chunks(COLUMNS.len())) {
            let (want, bar) = reference.contract(&dirs[*i], &dirs[*j]);
            assert!(
                (want - row[6]).abs() <= 1e-12 * want.abs().max(1.0)
                    && (bar - row[7]).abs() <= 1e-12 * bar,
                "{tag} ({i}, {j}): the committed aᵀ R(v) b {} is not the reference's {want}",
                row[6]
            );
            let (miss, without, allowed) = check_a(row, extra);
            println!(
                "{tag} ({i}, {j}): E^abv {:+.8e} ± {:.1e} against {want:+.8e} ± {bar:.1e}: off \
                 {miss:.1e}, allowed {allowed:.1e}; L alone off {without:.1e}",
                row[0], row[1]
            );
            assert!(
                miss <= allowed,
                "{tag} ({i}, {j}): E^abv misses the reference by {miss:e}, past {allowed:e}"
            );
            assert!(
                invisible || without > 10.0 * allowed,
                "{tag} ({i}, {j}): without the multiplier term L misses by {without:e}, within \
                 ten bars of {allowed:e}"
            );
        }
    }
    let command = nevpt2_cubic::command(set.name);
    let (point, responses) = (
        format!("{}point.json", set.prefix),
        format!("{}responses.json", set.prefix),
    );
    for input in [point.as_str(), responses.as_str(), "directional.json"] {
        let mut doc = manifest.doc.clone();
        let key = (doc["inputs"].as_object().unwrap().keys())
            .find(|k| k.ends_with(&format!("/{input}")))
            .unwrap_or_else(|| panic!("{input} is an input"))
            .clone();
        doc["inputs"][&key] = json!("0".repeat(64));
        let e = Manifest {
            set: set.name.to_owned(),
            doc,
        }
        .stale()
        .unwrap_err();
        assert!(
            e.contains(&command) && e.contains(&key),
            "the digest's message names {input} and the command: {e}"
        );
    }
}

/// An array's values and bars by its layout, each part apart, named.
fn split(
    (set, name, layout): (&str, &str, Layout),
    tag: &str,
) -> Vec<(String, Vec<f64>, Vec<f64>)> {
    let file = format!("{name}_{tag}");
    let load = |f: &str| read_in(&nevpt2_cubic::path(f), set);
    match layout {
        Layout::Beside { parts } => {
            let (_, v) = load(&format!("{file}.npy"));
            let (_, e) = load(&format!("{file}_error_bar.npy"));
            let n = v.len() / parts;
            (0..parts)
                .map(|k| {
                    (
                        format!("{file}[{k}]"),
                        v[k * n..(k + 1) * n].to_vec(),
                        e[k * n..(k + 1) * n].to_vec(),
                    )
                })
                .collect()
        }
        Layout::Halves | Layout::Fifths => {
            let (shape, v) = load(&format!("{file}.npy"));
            let n = v.len() / shape[0];
            vec![(file, v[..n].to_vec(), v[n..2 * n].to_vec())]
        }
        Layout::Rows { width, at, terms } => {
            let (shape, v) = load(&format!("{file}.npy"));
            assert_eq!(shape.last(), Some(&width), "{file}'s rows are {width} wide");
            let rows: Vec<&[f64]> = v.chunks(width).collect();
            (0..terms)
                .map(|t| {
                    let of: Vec<&&[f64]> = rows.iter().skip(t).step_by(terms).collect();
                    (
                        format!("{file}[{t}]"),
                        of.iter().map(|r| r[at]).collect(),
                        of.iter().map(|r| r[at + 1]).collect(),
                    )
                })
                .collect()
        }
    }
}

/// An array's largest |value| over its bar; a nonzero value at a zero bar
/// counts as infinitely visible, a zero one at a zero bar not at all.
fn visibility(value: &[f64], bar: &[f64]) -> f64 {
    value.iter().zip(bar).fold(0.0_f64, |l, (v, b)| {
        l.max(match (*v == 0.0, *b == 0.0) {
            (true, _) => 0.0,
            (false, true) => f64::INFINITY,
            _ => v.abs() / b,
        })
    })
}

/// Every array's visibility at `set`'s point, by name.
fn visibilities(set: &Report) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    for tag in set.tags {
        for &array in set.arrays {
            for (n, v, b) in split(array, tag) {
                out.push((n, visibility(&v, &b)));
            }
        }
    }
    out
}

/// `{a,b}` groups of a README cell expanded.
fn expand(pattern: &str) -> Vec<String> {
    let Some(open) = pattern.find('{') else {
        return vec![pattern.to_owned()];
    };
    let close = open + pattern[open..].find('}').expect("a closing brace");
    (pattern[open + 1..close].split(','))
        .flat_map(|alt| {
            expand(&format!(
                "{}{alt}{}",
                &pattern[..open],
                &pattern[close + 1..]
            ))
        })
        .collect()
}

/// The report (the module's "The report"): each array's visibility, the
/// sets' files named by the README, every set's manifest holding and
/// failing on a changed input.
#[test]
fn every_sets_arrays_are_visible_and_named_and_guarded() {
    for set in &REPORTS {
        let invisible: Vec<String> = (Manifest::read(set.total).doc["record"]["invisible"]
            .as_array())
        .map(|v| v.iter().map(|x| x.as_str().unwrap().to_owned()).collect())
        .unwrap_or_default();
        let seen_all = visibilities(set);
        for named in set.invisible {
            let seen = (seen_all.iter().find(|(n, _)| n == named.name))
                .unwrap_or_else(|| panic!("{} is an array of the report", named.name))
                .1;
            let recorded = (Manifest::read(named.set).doc["record"].pointer(named.at))
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("{}'s record holds {}", named.set, named.at));
            println!(
                "{}: named invisible by {}'s {} at {recorded:.2e} bars: {}",
                named.name, named.set, named.at, named.why
            );
            assert!(
                (recorded - seen).abs() <= 1e-12 * seen && seen <= VISIBLE,
                "{}: {}'s record has {recorded:e} bars at {}, the array {seen:e}",
                named.name,
                named.set,
                named.at
            );
        }
        for (name, seen) in seen_all {
            let named = invisible.contains(&name) || set.invisible.iter().any(|i| i.name == name);
            println!(
                "{name}: visible at {seen:.1e} bars{}",
                if named { " (named invisible)" } else { "" }
            );
            assert!(
                seen > VISIBLE || named,
                "{name}: no component is past {VISIBLE} times its bar ({seen:e}) and {}'s \
                 record does not name it",
                set.total
            );
        }
    }
    let dir = nevpt2_cubic::path("");
    let readme =
        std::fs::read_to_string(crate::common::mcscf_data_dir().join("README.md")).unwrap();
    let named: Vec<String> = (readme.lines())
        .filter_map(|l| l.strip_prefix("| "))
        .filter_map(|l| l.split(" | ").next())
        .flat_map(|cell| cell.split('`').skip(1).step_by(2).map(str::to_owned))
        .flat_map(|p| expand(&p))
        .filter_map(|p| p.strip_prefix("nevpt2_cubic_point/").map(str::to_owned))
        .collect();
    let mut files: Vec<String> = (std::fs::read_dir(&dir).unwrap())
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    for file in &files {
        assert!(
            named.contains(file),
            "{file}: no row of tests/data/README.md names it"
        );
        let reported = REPORTS.iter().any(|set| {
            set.arrays.iter().any(|(_, n, _)| {
                SCHEMES
                    .iter()
                    .any(|(_, t)| file.starts_with(&format!("{n}_{t}")))
            }) || set.without_bars.iter().any(|(p, _)| file.starts_with(p))
        });
        if file.ends_with(".npy") && !reported {
            println!("{file}: not in the report's arrays");
        }
    }
    for set in REPORTS.iter().flat_map(|t| t.sets.iter().copied()) {
        let manifest = Manifest::read(set);
        manifest.stale().unwrap();
        assert!(
            files.contains(&format!("{set}.json")),
            "{set}.json is a file"
        );
        let mut doc = manifest.doc.clone();
        let key = (doc["inputs"].as_object().unwrap().keys().next())
            .unwrap_or_else(|| panic!("{set} has an input"))
            .clone();
        doc["inputs"][&key] = json!("0".repeat(64));
        let e = Manifest {
            set: set.to_owned(),
            doc,
        }
        .stale()
        .unwrap_err();
        assert!(
            e.contains(&nevpt2_cubic::command(set)) && e.contains(&key),
            "{set}: the digest's message names {key} and the command: {e}"
        );
    }
}

/// The guard: the points rebuilt and L at each against the recorded one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_totals_guard_holds() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_totals_guard_holds_of(&TOTAL);
}

/// The slow case's guard over `set`.
pub(crate) fn the_totals_guard_holds_of(set: &Set) {
    let manifest = Manifest::read(set.name);
    let mut guard = BTreeMap::new();
    for (c, tag) in SCHEMES {
        guard.insert(tag.to_owned(), guarded(&point(set.case, c)));
    }
    let moved = manifest.hold(&guard, &[("sc", GUARD), ("pc", GUARD)]);
    println!("the guard moved {moved:.2e}");
}

/// The generator: each contraction's rows, refused off the ratio or off
/// check (a), into `total_<sc|pc>.npy`, and the manifest, the report's
/// visibilities among its record, into `total.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    writes_the_difference_references_of(&TOTAL);
}

/// The generator over `set`.
#[expect(
    clippy::too_many_lines,
    reason = "the generator's refusals, then its files and the manifest that records them"
)]
pub(crate) fn writes_the_difference_references_of(set: &Set) {
    if !fd::writing() {
        return;
    }
    let begun = std::time::Instant::now();
    let prefix = set.prefix;
    let mut files: Vec<_> = ["point.json", "responses.json", "zc.json"]
        .map(|f| nevpt2_cubic::path(&format!("{prefix}{f}")))
        .to_vec();
    files.push(total::reference_path("directional.json"));
    let responses = Manifest::read(&format!("{prefix}responses")).doc;
    let mut guard = BTreeMap::new();
    let mut record = serde_json::Map::new();
    for (c, tag) in SCHEMES {
        let p = point(set.case, c);
        let h = set.step(c);
        for file in [
            format!("{prefix}responses_zx_{tag}.npy"),
            format!("{prefix}zcx_{tag}.npy"),
        ] {
            files.push(nevpt2_cubic::path(&file));
        }
        files.push(total::reference_path(&format!(
            "directional_{prefix}{tag}.npy"
        )));
        let reference = Reference::read_case(prefix, c);
        let dirs = directions(&p);
        let v = match c {
            Contraction::Sc => total::in_plane(&p, &reference.direction),
            Contraction::Pc => reference.direction.clone(),
        };
        if c == Contraction::Sc {
            let across = across_irreps(&p, &[dirs[0].clone(), dirs[1].clone(), v.clone()]);
            println!("SC's κ across the irreps along v's in-plane part: {across:.1e}");
            assert!(
                across <= SYMMETRIC,
                "SC's v breaks the symmetry: {across:e}"
            );
        }
        let cols = columns(prefix, tag);
        let along = [&dirs[0], &dirs[1], &dirs[2], &v].map(|d| cols.along(&p, d));
        let inverse_norm = responses["record"][tag]["inverse_norm"].as_f64().unwrap();
        let s = total::residual_estimate(&p, inverse_norm, reference.max_hessian);
        let kept = reference
            .least_kept
            .map_or(0.0, |k| ETA / k * reference.largest());
        let extra = s + kept;
        let mut all = Vec::new();
        let mut invisible = true;
        let mut checks = Vec::new();
        for (i, j) in PAIRS {
            let start = std::time::Instant::now();
            let t = total::total(
                &p,
                (&dirs[i], &dirs[j], &v),
                [
                    (&along[i].value(), &along[i].bar()),
                    (&along[j].value(), &along[j].bar()),
                    (&along[3].value(), &along[3].bar()),
                ],
                h,
            );
            let (value, error) = t.richardson();
            let (l, l_error) = t.third_part();
            let (m, m_error) = t.term.richardson(2);
            let (want, want_error) = reference.contract(&dirs[i], &dirs[j]);
            let ratios = t.ratios();
            let row = [
                value,
                error,
                l,
                l_error,
                m,
                m_error,
                want,
                want_error,
                ratios[0].0,
                ratios[1].0,
            ];
            let (miss, without, allowed) = check_a(&row, extra);
            println!(
                "{tag} ({i}, {j}): E^abv {value:+.10e} ± {error:.1e} (L {l:+.6e} ± {l_error:.1e}, \
                 Σ λ·D g {m:+.6e} ± {m_error:.1e}), ratios (resolved) {ratios:?}; aᵀ R(v) b \
                 {want:+.10e} ± {want_error:.1e}; off {miss:.2e}, allowed {allowed:.2e} (S \
                 {s:.1e}, kept {kept:.1e}); L alone off {without:.2e} ({:.1} bars); {:.1} s",
                without / allowed,
                start.elapsed().as_secs_f64()
            );
            for (part, (ratio, resolved)) in ["L", "the multiplier term"].iter().zip(ratios) {
                assert!(
                    !resolved || (ratio - RATIO.0).abs() <= RATIO.1,
                    "{tag} ({i}, {j}): {part}'s ladder's ratio is {ratio}"
                );
            }
            assert!(
                miss <= allowed,
                "{tag} ({i}, {j}): E^abv misses the reference by {miss:e}, past {allowed:e}"
            );
            invisible &= without <= 10.0 * allowed;
            checks.push(json!({"pair": [i, j], "off": miss, "allowed": allowed,
                "without_term": without, "ratios": ratios}));
            all.extend(row);
        }
        let at = nevpt2_cubic::path(&format!("{}_{tag}.npy", set.name));
        fb_io::npy::write_npy_c(&at, &[PAIRS.len(), COLUMNS.len()], &all).unwrap();
        println!("wrote {}", at.display());
        files.push(at);
        guard.insert(tag.to_owned(), guarded(&p));
        record.insert(
            tag.to_owned(),
            json!({
                "h": h,
                "directions": [&dirs[0], &dirs[1], &dirs[2]],
                "reference_direction": reference.direction,
                "v": v,
                "s": s,
                "inverse_norm": inverse_norm,
                "max_hessian": reference.max_hessian,
                "kept": kept,
                "extra": extra,
                "check_a": checks,
                "term_invisible": invisible,
            }),
        );
    }
    let mut seen = serde_json::Map::new();
    let mut invisible = Vec::new();
    for (name, v) in visibilities(set.report()) {
        if v <= VISIBLE {
            invisible.push(name.clone());
        }
        seen.insert(name, json!(v));
    }
    record.insert("visibility".to_owned(), Value::Object(seen));
    record.insert("invisible".to_owned(), json!(invisible));
    record.insert(
        "layout".to_owned(),
        json!({
            "rows": "PAIRS over the straight set's directions, then v",
            "columns": COLUMNS,
            "pairs": PAIRS,
            "rungs": RUNGS,
            "without_bars": WITHOUT_BARS,
        }),
    );
    Manifest::write(set.name, &files, &guard, Value::Object(record));
    println!("the generator: {:.1} s", begun.elapsed().as_secs_f64());
}
