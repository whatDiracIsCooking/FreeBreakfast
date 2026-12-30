//! Property tests of the budget, with its contracts as the oracle
//! (`docs/testing.md`, "Fuzzing"): each property drives the ledger or an
//! `Output` buffer's tenant records with a random sequence of calls, and
//! asserts nothing of its own but that a plan's grants and table are the
//! same under a shuffled budget order. The ledger's postconditions (each counter its
//! rows' sum, an accepted plan within every cap, a claim granted a unit
//! only with every lower rank whole), a claim's grant within the cap, the
//! packer's postconditions under finish,
//! and the tenant records' invariant are the checks, and the calls'
//! always-on contracts and panics hold the rest. So the file is compiled
//! in a debug build alone, where the debug contracts are on. No
//! property needs a device: the ledger is dry, and the buffers are on the
//! plain heap ([`Backing::Host`]).
//!
//! Each property runs from a fixed seed over a fixed case count: the
//! gate's, or `PROPTEST_RNG_SEED` and `PROPTEST_CASES` where the caller
//! sets them, as the weekly does for its large count. A failure names
//! both and the command that runs the property alone.

#![expect(
    clippy::print_stderr,
    clippy::let_underscore_must_use,
    reason = "a test binary"
)]
#![cfg(debug_assertions)]

use std::mem::ManuallyDrop;

use fb_core_gpu::budget::{
    Backing, Cap, Caps, Kind, Layout, Ledger, Rank, Resident, rows_under, widest, widest_in,
};
use fb_core_gpu::device::HANDLE_WORKSPACE_BYTES;
use proptest::prelude::*;

#[path = "../../host/tests/common/property.rs"]
mod property;

use property::check;

const MIB: usize = 1 << 20;

/// The handle workspace each gpu's device cap holds first.
const WORKSPACE: u64 = HANDLE_WORKSPACE_BYTES as u64;

/// The most steps a drawn plan has, and their names.
const NAMES: [&str; 8] = ["a", "b", "c", "d", "e", "f", "g", "h"];

/// The ranks a claim is drawn at.
const RANKS: [Rank; 5] = [
    Rank::EriRows,
    Rank::LambdaCore,
    Rank::BMoCorners,
    Rank::BMoWhole,
    Rank::LambdaRest,
];

fn cap(used: u64) -> Cap {
    Cap {
        written: Some(used),
        used,
        reading: None,
    }
}

/// One call of a step's `mem_budget`, its gpu drawn past the run's and
/// taken modulo it.
#[derive(Clone, Debug)]
enum Call {
    Device(usize, usize),
    Pinned(usize, usize),
    Heap(usize),
    Scratch(usize, Kind, usize),
    /// A claim: its gpu, its rank's index in [`RANKS`], its run's first
    /// element and its units.
    Claim(usize, usize, usize, Vec<(usize, usize)>),
    /// A resident heap buffer of `f64`: its elements, and how its resident
    /// rows reach the device.
    HeapResident(usize, Resident),
}

fn call() -> impl Strategy<Value = Call> {
    let bytes = || 0..64 * MIB;
    let gpu = || 0usize..3;
    prop_oneof![
        (gpu(), bytes()).prop_map(|(g, b)| Call::Device(g, b)),
        (gpu(), bytes()).prop_map(|(g, b)| Call::Pinned(g, b)),
        bytes().prop_map(Call::Heap),
        (
            gpu(),
            prop_oneof![Just(Kind::Device), Just(Kind::Pinned)],
            bytes()
        )
            .prop_map(|(g, k, b)| Call::Scratch(g, k, b)),
        (
            gpu(),
            0..RANKS.len(),
            0usize..1 << 20,
            // Units of no bytes, rows a limit holds, and an empty list
            // among them.
            proptest::collection::vec((0..16 * MIB, 0usize..1 << 16), 0..8)
        )
            .prop_map(|(g, r, at, u)| Call::Claim(g, r, at, u)),
        (
            0usize..1 << 20,
            prop_oneof![Just(Resident::Direct), Just(Resident::ViaHost)]
        )
            .prop_map(|(l, r)| Call::HeapResident(l, r)),
    ]
}

/// A drawn plan: the gpus, each one's device cap and the host cap, each
/// step's predecessors and calls, and a second order to budget the steps
/// in beside step order.
#[derive(Clone, Debug)]
struct Plan {
    gpus: usize,
    device: Vec<u64>,
    host: u64,
    steps: Vec<(Vec<usize>, Vec<Call>)>,
    order: Vec<usize>,
}

fn plan() -> impl Strategy<Value = Plan> {
    // A cap of none, one the workspace alone fills, or one a few charges
    // fill: refused and accepted plans both, and grants of every size.
    let device = prop_oneof![
        1 => Just(u64::MAX),
        4 => (0..512 * MIB as u64).prop_map(|b| WORKSPACE + b),
    ];
    let host = prop_oneof![1 => Just(u64::MAX), 4 => 0..1024 * MIB as u64];
    (1usize..=3, 1..=NAMES.len()).prop_flat_map(move |(gpus, n)| {
        let steps = (0..n)
            .map(|i| {
                (
                    proptest::collection::vec(0..i.max(1), 0..=i.min(3)),
                    proptest::collection::vec(call(), 0..6),
                )
            })
            .collect::<Vec<_>>();
        (
            proptest::collection::vec(device.clone(), gpus),
            host.clone(),
            steps,
            Just((0..n).collect::<Vec<_>>()).prop_shuffle(),
        )
            .prop_map(move |(device, host, steps, order)| Plan {
                gpus,
                device,
                host,
                order,
                steps: (steps.into_iter().enumerate())
                    .map(|(i, (mut preds, calls))| {
                        preds.retain(|&p| p < i);
                        preds.sort_unstable();
                        preds.dedup();
                        (preds, calls)
                    })
                    .collect(),
            })
    })
}

/// Budget `plan` with its steps in `order` on a dry budget, each call of
/// a step's `mem_budget` in its own order, the claims `claims` names alone,
/// then finish over its DAG and the reads of what it decided: each gpu's
/// remainder, each claim's units by its step and call, and the table.
fn budget(
    plan: &Plan,
    order: &[usize],
    claims: &[(usize, usize)],
) -> (Vec<u64>, Vec<usize>, String) {
    let caps = Caps {
        device: plan.device.iter().map(|&b| cap(b)).collect(),
        host: cap(plan.host),
    };
    let ledger = Ledger::new(caps, Backing::Dry, vec![0; plan.gpus], false);
    // The handles finish fills, held through it.
    let (mut held, mut heaps) = (Vec::new(), Vec::new());
    for &i in order {
        let budget = ledger.budget(NAMES[i]);
        for (j, call) in plan.steps[i].1.iter().enumerate() {
            match *call {
                Call::Device(g, b) => drop(budget.device::<u8>(g % plan.gpus, b)),
                Call::Pinned(g, b) => drop(budget.pinned::<u8>(g % plan.gpus, b)),
                Call::Heap(b) => drop(budget.heap::<u8>(b)),
                Call::Scratch(g, kind, b) => budget.scratch(g % plan.gpus, kind, b),
                Call::Claim(g, r, at, ref units) if claims.contains(&(i, j)) => {
                    let claim = budget.claim(g % plan.gpus, RANKS[r], at, units.clone());
                    held.push(((i, j), claim));
                }
                Call::Claim(..) => {}
                Call::HeapResident(len, resident) => {
                    heaps.push(budget.heap_resident::<f64>(len, resident));
                }
            }
        }
    }
    let names = &NAMES[..plan.steps.len()];
    let preds: Vec<Vec<usize>> = plan.steps.iter().map(|s| s.0.clone()).collect();
    // Refused or accepted: the postconditions hold either way.
    let _ = ledger.finish(names, &preds);
    for step in names {
        let _ = ledger.released(step);
    }
    held.sort_by_key(|h| h.0);
    (
        (0..plan.gpus).map(|gpu| ledger.remainder(gpu)).collect(),
        held.iter().map(|h| h.1.units()).collect(),
        ledger.table(),
    )
}

/// The ledger's contracts over random plans on a dry budget, budgeted in
/// step order and again in a shuffled one, which grants the same and
/// prints the same table. A
/// second claim of a rank of a gpu's remainder is a caller's mistake the
/// ledger refuses: of the drawn claims, the first in step order of each
/// rank and gpu is made, in both orders.
#[test]
fn a_plan_keeps_its_counters_and_its_caps() {
    check("a_plan_keeps_its_counters_and_its_caps", plan(), |plan| {
        let mut ranks = Vec::new();
        let mut claims = Vec::new();
        for (i, (_, calls)) in plan.steps.iter().enumerate() {
            for (j, call) in calls.iter().enumerate() {
                if let Call::Claim(g, r, ..) = *call
                    && !ranks.contains(&(g % plan.gpus, r))
                {
                    ranks.push((g % plan.gpus, r));
                    claims.push((i, j));
                }
            }
        }
        let in_step_order: Vec<usize> = (0..plan.steps.len()).collect();
        prop_assert_eq!(
            budget(&plan, &in_step_order, &claims),
            budget(&plan, &plan.order, &claims)
        );
        Ok(())
    });
}

/// One step of a buffer's tenancy: carve span `i`'s tenant, drop it, or
/// reach the whole buffer once no tenant with a byte is live.
#[derive(Clone, Copy, Debug)]
enum Turn {
    Carve(usize),
    Drop(usize),
    Whole,
}

/// A drawn tenancy: the buffer's kind, its spans' elements in layout
/// order, the bytes past the layout's end, and the turns.
type Tenancy = (Kind, Vec<usize>, usize, Vec<Turn>);

fn tenancy() -> impl Strategy<Value = Tenancy> {
    let turn = prop_oneof![
        (0usize..12).prop_map(Turn::Carve),
        (0usize..12).prop_map(Turn::Drop),
        Just(Turn::Whole),
    ];
    (
        prop_oneof![Just(Kind::Device), Just(Kind::Pinned)],
        proptest::collection::vec(0usize..64, 1..12),
        1usize..128,
        proptest::collection::vec(turn, 0..40),
    )
}

/// The tenant records' invariant over random carves and drops of an
/// `Output`'s device or pinned buffer, its spans laid out over its bytes,
/// some empty, the buffer reached whole between them: every record is a
/// run of the allocation's bytes.
#[test]
fn a_buffers_tenants_stay_inside_it() {
    check(
        "a_buffers_tenants_stay_inside_it",
        tenancy(),
        |(kind, lens, slack, turns)| {
            let caps = Caps {
                device: vec![cap(u64::MAX)],
                host: cap(u64::MAX),
            };
            let ledger = Ledger::new(caps, Backing::Host, vec![0], false);
            let budget = ledger.budget("t");
            let mut layout = Layout::new();
            let spans: Vec<_> = lens.iter().map(|&n| layout.span::<f64>(n)).collect();
            let bytes = layout.bytes() + slack;
            let index = |i: usize| i % spans.len();
            let empty = |i: usize| spans[i].is_empty();
            // The live tenants are dropped by a turn or at the end, never
            // by an unwind: a broken invariant panics in the carve, and
            // again in a tenant's drop while unwinding, which aborts the
            // process before the runner can shrink the case.
            macro_rules! turns {
                ($buf:ident, $whole:expr) => {{
                    let mut live: Vec<Option<ManuallyDrop<_>>> =
                        spans.iter().map(|_| None).collect();
                    for turn in turns {
                        match turn {
                            Turn::Carve(i) if live[index(i)].is_none() => {
                                live[index(i)] =
                                    Some(ManuallyDrop::new($buf.tenant(&spans[index(i)])));
                            }
                            Turn::Drop(i) => {
                                drop(live[index(i)].take().map(ManuallyDrop::into_inner))
                            }
                            Turn::Whole
                                if (0..spans.len()).all(|i| live[i].is_none() || empty(i)) =>
                            {
                                $whole;
                            }
                            Turn::Carve(_) | Turn::Whole => {}
                        }
                    }
                    live.into_iter()
                        .flatten()
                        .for_each(|t| drop(ManuallyDrop::into_inner(t)));
                }};
            }
            match kind {
                Kind::Device => {
                    let mut buf = budget.device::<u8>(0, bytes);
                    turns!(buf, buf.host());
                }
                Kind::Pinned => {
                    let mut buf = budget.pinned::<u8>(0, bytes);
                    turns!(buf, {
                        let _: &[u8] = &buf;
                    });
                }
            }
            Ok(())
        },
    );
}

/// A drawn adaptive task (`docs/memory.md`, "Adaptive widths"): its
/// admissible widths, ascending; its bytes per width in each kind, a
/// constant and a coefficient of `w` and of `w²`, so non-decreasing; and
/// the room, device and pinned.
type Adaptive = (Vec<usize>, [(usize, usize, usize); 2], (u64, u64));

fn adaptive() -> impl Strategy<Value = Adaptive> {
    let kind = || (0usize..4096, 0usize..512, 0usize..16);
    (
        proptest::collection::btree_set(1usize..256, 0..24),
        kind(),
        kind(),
        (0u64..1 << 20, 0u64..1 << 20),
    )
        .prop_map(|(widths, device, pinned, room)| {
            (widths.into_iter().collect(), [device, pinned], room)
        })
}

/// `widest`'s search against a linear scan over random admissible widths,
/// bytes and rooms: the widest whose bytes are within the room in both
/// kinds, or none when the least is not.
#[test]
fn the_widest_is_the_linear_scans() {
    check(
        "the_widest_is_the_linear_scans",
        adaptive(),
        |(widths, kinds, room)| {
            let at = |(c, l, q): (usize, usize, usize), w: usize| c + l * w + q * w * w;
            let bytes = |w: usize| (at(kinds[0], w), at(kinds[1], w));
            let fits = |w: usize| {
                let (device, pinned) = bytes(w);
                device as u64 <= room.0 && pinned as u64 <= room.1
            };
            let scan = widths.iter().copied().filter(|&w| fits(w)).max();
            prop_assert_eq!(widest(&widths, room, bytes), scan);
            Ok(())
        },
    );
}

/// `widest_in`'s search against a linear scan for a monotone predicate,
/// true up to a random widest and false past it, over a random range:
/// the largest of the range that fits, none when its least does not; and
/// none for a predicate false everywhere.
#[test]
fn the_widest_in_a_range_is_the_linear_scans() {
    check(
        "the_widest_in_a_range_is_the_linear_scans",
        (0..2000usize, 0..2000usize, 0..2000usize),
        |(lo, hi, widest)| {
            let fits = |w: usize| w <= widest;
            let scan = (lo..=hi).filter(|&w| fits(w)).max();
            prop_assert_eq!(widest_in(lo, hi, fits), scan);
            prop_assert_eq!(widest_in(lo, hi, |_| false), None);
            Ok(())
        },
    );
}

/// `rows_under` is in `[1, rows]` (one when `rows` is 0), and its rows'
/// bytes are within the cap whenever one row is.
#[test]
fn rows_under_the_cap_are_within_it() {
    check(
        "rows_under_the_cap_are_within_it",
        (0..1usize << 40, 0..1usize << 24, 0..1usize << 20),
        |(cap_bytes, bytes_per_row, rows)| {
            let got = rows_under(cap_bytes, bytes_per_row, rows);
            prop_assert!((1..=rows.max(1)).contains(&got), "{got} of {rows}");
            if bytes_per_row <= cap_bytes {
                prop_assert!(got * bytes_per_row <= cap_bytes, "{got} × {bytes_per_row}");
            }
            if got < rows {
                // As many as the cap holds: one more is past it.
                prop_assert!((got + 1) * bytes_per_row > cap_bytes || bytes_per_row > cap_bytes);
            }
            Ok(())
        },
    );
}
