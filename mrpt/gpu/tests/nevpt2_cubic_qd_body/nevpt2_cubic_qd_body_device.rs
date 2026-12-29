//! `fb_mrpt::nevpt2::cubic::qd_body` (tier 4; `docs/nevpt2_cubic.md`, "A
//! QD state", "One root, assembled", "The bars"): term (i) at the
//! harness's QD points, unequal and equal weights, SC and PC (PC at
//! `point::PC_FLOOR`), in one plan a point and a contraction: the
//! skeleton's tenants at the region's start, the point's, then
//! `qd_body::Spans`.
//!
//! - **The plan, its inputs, check (a) and the reordering identity** are
//!   `qd::body`'s (`tests/common/nevpt2_cubic/qd/body.rs`), run by
//!   `nevpt2_cubic_qd_body_<unequal|equal>_<sc|pc>_device`, a case and a
//!   binary each.
//! - **k = 3 at N's adjoint** (`qd::body::Skeleton3`, a case of its own):
//!   `adjoint_xyz` at the state's extra MO adjoint, the skeleton step's
//!   analytic term, along `qd_<point>_skeleton`'s five rows against its
//!   `adjoint` column, the same functional ⟨h̄, h_MO⟩ + ⟨Λ, B_MO⟩ on the
//!   one parametrization with no V_nn, within the rows' bars. Those bars
//!   are most of check (a)'s; the case prints the difference of each row
//!   with v, by which check (a)'s miss moves at the analytic term.
//!
//! **At dynamic weights** (`fb_mrpt::nevpt2::cubic::qd_dynamic::body`; the
//! page's "Dynamic weights"), the harness's dynamic point, SC, in one plan:
//!
//! - **The inputs** past the fixed-weight ones: the weight slot ẇ
//!   (`Rates::slot`) in the first-order adjoints and the product's lines,
//!   and the CASSCF side's call as `nevpt2_cubic_qd_dynamic_casscf_device`
//!   builds it. k = 3 is the library's in both sides, N's `adjoint_xyz`
//!   and `k3_averaged` at the mix v, neither with a bar of its own.
//! - **Check (a)** along `qd_dynamic_total`'s three rows, against aᵀ R(v)
//!   b less eq. qd3's terms, within twice R(v)'s bar and the pair bound,
//!   plus S (`energies_bar`). On the third, less the W‴ term
//!   (`qd::total::weight_third`), it misses by more than [`CONTROL`] bars.
//! - **At zero rates** (β = `qd::body::STILL`, W′, W″ and W‴ zero to rounding) it
//!   is `qd_body`, elementwise within [`SAME`] of the parts' largest
//!   elements added. Both are handed the first call's lines, kept on the
//!   host, and its first-order adjoints, so neither runs a product.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the harness's fixtures' fast
//! cases are this set's.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;

use crate::common;

use common::nevpt2_cubic::qd::body::{
    COLUMNS, CONTROL, DYNAMIC_NAMES, EIGENVALUE, HARNESS, NAMES, Probe, REFERENCE, SAME, extra,
    k3_at,
};
use common::nevpt2_cubic::qd::body_functional::contract;
use common::nevpt2_cubic::qd::body_probe::{self, tag};
use common::nevpt2_cubic::qd::couplings::unit;
use common::nevpt2_cubic::qd::dynamic_side::dynamic_side;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::skeleton::TRIPLES;
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::qd::total::{self, ROWS, energies_bar};
use common::nevpt2_cubic::straight::PAIRS;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_water as water;

/// k = 3 at N's adjoint (the module's doc), both points, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_librarys_k3_at_ns_adjoint_is_the_committed_rows_at_both_qd_points() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let mut past = Vec::new();
    for (at, p) in [
        ("qd_unequal", Point::unequal()),
        ("qd_equal", Point::equal()),
    ] {
        for qd in &p.qd {
            let start = Instant::now();
            let t = tag(qd.contraction);
            let phi = &k3_at(&p, qd);
            println!("{at} {t}: the plan, {:.1} s", start.elapsed().as_secs_f64());
            let [a, b, c] = directions(&p);
            let v = Reference::read_case(&format!("{at}_"), qd.contraction).direction;
            let dirs = [a, b, c, v];
            let set = format!("{at}_skeleton");
            let (shape, rows) = read_in(&set, &format!("{set}_adjoint_{t}.npy"));
            assert_eq!(shape, [5, TRIPLES.len()], "{set}_adjoint_{t}'s rows");
            for (row, triple) in TRIPLES.iter().enumerate() {
                let mine = contract(phi, triple.map(|i| &dirs[i][..]));
                let (want, bar) = (rows[row], rows[TRIPLES.len() + row]);
                let off = mine - want;
                println!(
                    "{at} {t} {triple:?}: the library's k = 3 {mine:+.10e} against the row's \
                     {want:+.10e}, off {off:+.6e}, {:.3} of its bar {bar:.3e}",
                    off.abs() / bar
                );
                if off.abs() > bar {
                    past.push(format!("{at} {t} {triple:?}: off {off:e}, past {bar:e}"));
                }
            }
        }
    }
    assert!(past.is_empty(), "past their bars: {past:#?}");
}

/// The dynamic body's check (a), its W‴ control and zero rates (the
/// module's "At dynamic weights"), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the inputs, zero rates, then each row's sum"
)]
fn the_dynamic_body_is_the_energies_term_i_and_at_zero_rates_the_fixed_body_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::dynamic();
    let (k, at) = (0, "qd_dynamic");
    let (qd, n) = (&p.qd[k], p.coordinates());
    let (side, k3_mix) = dynamic_side(&p, k);
    let k3_n = k3_at(&p, qd);
    let mut extra = extra(&p, at, k);
    extra.side = side;
    let water = p.water_at(&vec![0.0; n], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    let got = got.expect("the probe ran");
    println!("the plans: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (r, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {r}: the plan's is not the point's, overlap {overlap}"
        );
    }
    let mut past = Vec::new();

    // Zero rates against the fixed-weight body.
    let [(still, its_total), (fixed, fixed_total)] = &got.still[..] else {
        panic!("the plan ran both");
    };
    let mut bar = 0.0;
    for (i, (mine, theirs)) in still.iter().zip(fixed).enumerate() {
        let size = max_abs(theirs);
        bar += SAME * size;
        println!(
            "zero rates: {} / {} {size:.6e} at its largest, off by {:.3e}",
            DYNAMIC_NAMES[i],
            NAMES[i],
            max_abs_diff(mine, theirs)
        );
    }
    let off = max_abs_diff(its_total, fixed_total);
    println!(
        "zero rates: the totals off by {off:.3e}, {:.4} of the bar {bar:.3e}, the largest {:.3e}",
        off / bar,
        max_abs(fixed_total)
    );
    if off > bar {
        past.push(format!("zero rates: off {off:e}, past {bar:e}"));
    }

    // Check (a), along the total's rows.
    let [a, b, c] = directions(&p);
    let v = Reference::read_case(&format!("{at}_"), qd.contraction).direction;
    let dirs = [a, b, c, unit(n)];
    let set = format!("{at}_total");
    let (shape, rows) = read_in(&set, &format!("{set}_sc.npy"));
    assert_eq!(shape, [ROWS.len(), COLUMNS], "{set}_sc's rows");
    let rows_extra = Manifest::read(&set).doc["record"]["sc"]["extra"]
        .as_f64()
        .expect("the rows' S");
    let (asymmetry, body_asymmetry, body_rule) = got.sums;
    println!(
        "the product's raw asymmetry {asymmetry:.3e}, the sum's {body_asymmetry:.3e}, its sum \
         over the atoms without k = 3 {body_rule:.3e}"
    );
    for (row, (&(i, j), line)) in ROWS.iter().zip(rows.chunks(COLUMNS)).enumerate() {
        let d = [&dirs[i][..], &dirs[j][..], &v[..]];
        let (n_side, mix) = (contract(&k3_n, d), contract(&k3_mix, d));
        let mine = contract(&got.total, d) + n_side + mix;
        let want = line[REFERENCE.0] - line[EIGENVALUE.0];
        let bar = energies_bar(line, rows_extra);
        let miss = mine - want;
        let third = total::weight_third(
            p.dynamic.expect("dynamic weights"),
            (&p.energies, &p.mu[k], &p.responses.total),
            d,
        );
        let table: Vec<String> = (DYNAMIC_NAMES.iter().zip(&got.parts))
            .map(|(name, part)| format!("{name} {:+.6e}", body_probe::along(part, d)))
            .collect();
        println!(
            "row {row}: {}, k3 of N {n_side:+.6e}, at the mix {mix:+.6e}",
            table.join(", ")
        );
        let without = (miss - third).abs() / bar;
        println!(
            "row {row}: term (i) {mine:+.10e} against the energies' {want:+.10e}, off \
             {miss:+.3e}, {:.4} of the bar {bar:.3e} (R(v) {:.1e}, the pair bound {:.1e}, S \
             {rows_extra:.1e}); without the W‴ term {third:+.3e}, {without:.1} bars; the \
             harness's own term (i) off by {:+.3e}",
            miss.abs() / bar,
            line[REFERENCE.1],
            line[EIGENVALUE.1],
            line[HARNESS.0] + line[HARNESS.1] - want
        );
        if miss.abs() > bar {
            past.push(format!("row {row}: off {miss:e}, past {bar:e}"));
        }
        if row == PAIRS.len() && without <= CONTROL {
            past.push(format!(
                "row {row}: without the W‴ term {without:.1} bars off"
            ));
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
