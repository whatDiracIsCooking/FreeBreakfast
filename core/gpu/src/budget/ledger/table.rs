//! The ledger's table ([`Ledger::table`]): what each step's `Output`s hold,
//! the packed scratch, the remainders, the claims, the give-backs and the
//! resident heap buffers, and the totals
//! against the caps, as the text a refused plan and a run's report print.

use std::fmt::Write as _;
use std::ops::Range;

use crate::budget::Resident;
use crate::budget::bytes;
use crate::budget::ledger::{Column, Ledger, ScratchPool, UnitClaim, WORKSPACE, locked};
use crate::budget::raw::live::peak_bytes;

impl Ledger {
    /// Each physical device the gpus are on, in the order of its first gpu:
    /// the device, the most bytes the budget's buffers have held on it at
    /// once, and the device bytes charged to its gpus
    /// ([`Ledger::device_total`]). The peak is the process's, every plan's
    /// buffers alike, so it is the run's where the process makes one plan,
    /// as the `free-breakfast` binary does; it counts the budget's own
    /// allocations alone, none of the runtime's or the libraries'
    /// (`docs/memory.md`, "The budget"). A dry or host-backed plan
    /// allocates nothing on a device, so its peaks are other plans'.
    #[must_use]
    pub fn device_peaks(&self) -> Vec<(i32, u64, u64)> {
        let mut peaks: Vec<(i32, u64, u64)> = Vec::new();
        for (gpu, &device) in self.physical.iter().enumerate() {
            match peaks.iter_mut().find(|p| p.0 == device) {
                Some(p) => p.2 += self.device_total(gpu),
                None => peaks.push((device, peak_bytes(device), self.device_total(gpu))),
            }
        }
        peaks
    }

    /// The table: one row per step and column for what the `Output`s hold,
    /// each slab's scratch regions with the packed peak beside the plain
    /// sum and the lower bound, the handle workspace, the remainder
    /// granted where a step claimed one ([`Budget::remainder`](crate::budget::Budget::remainder),
    /// [`Budget::claim`](crate::budget::Budget::claim)), the totals against
    /// the caps, the totals once the runs have given back what they
    /// declared (and below, per declaring step, a `ViaHost` buffer's
    /// among them, the bytes and how many of them are given back, and why
    /// the rest are kept; per slab whose first rows a device holds, a
    /// `Direct` buffer's among them, the bytes held and the rows placed,
    /// or a `Direct` buffer's resident ranges on several gpus (`docs/memory.md`,
    /// "One declaration of resident rows")), each cap as written beside the value used; below the state, whether
    /// the caps and the solvers' work buffers were read from the cards
    /// ([`Backing::reads_cards`](crate::budget::Backing::reads_cards)). Rows in
    /// step-name order, so the text is the same every run.
    #[must_use]
    pub fn table(&self) -> String {
        let n = self.gpus();
        let mut columns: Vec<(String, Column)> = Vec::new();
        for c in 0..n {
            columns.push((format!("device {c}"), Column::Device(c)));
            columns.push((format!("pinned {c}"), Column::Pinned(c)));
        }
        columns.push(("heap".to_owned(), Column::Heap));
        let rows = locked(&self.rows);
        let claims = locked(&self.remainders);
        let units = locked(&self.claims);
        let heaps = locked(&self.heaps);
        // A claim on memory of the remainder: one of zero-byte units alone
        // holds rows a limit placed, and prints nothing.
        let on_memory = |u: &&UnitClaim| u.units.iter().any(|x| x.0 > 0);
        // Each `ViaHost` step's buffers' bytes and the resident ones its
        // body releases, as a give-back declared and decided.
        let mut via: Vec<(&'static str, u64, u64)> = Vec::new();
        // One whose claims can make nothing resident declares nothing.
        let can =
            |step: &str| (units.iter()).any(|u| u.step == step && u.units.iter().any(|x| x.1 > 0));
        for h in (heaps.iter()).filter(|h| h.resident == Resident::ViaHost && can(h.step)) {
            let resident: usize = h.ranges.iter().map(ExactSizeIterator::len).sum();
            let (whole, given) = ((h.len * h.size) as u64, (resident * h.size) as u64);
            match via.iter_mut().find(|v| v.0 == h.step) {
                Some(v) => (v.1, v.2) = (v.1 + whole, v.2 + given),
                None => via.push((h.step, whole, given)),
            }
        }
        let mut steps: Vec<&'static str> = rows.iter().map(|r| r.step).collect();
        steps.sort_unstable();
        steps.dedup();
        let sealed = self.sealed();
        let state = match (sealed, self.over()) {
            (false, _) => "not finished",
            (true, false) => "accepted",
            (true, true) => "REFUSED",
        };
        let mut out = format!("memory budget: {state}\n");
        out.push_str(if self.backing.reads_cards() {
            "cards: read, each defaulted device cap and solver work buffer from its card\n"
        } else {
            "cards: none read, a defaulted device cap none and a solver work buffer 0\n"
        });
        let line = |out: &mut String, name: &str, cell: &dyn Fn(Column) -> String| {
            let _ = write!(out, "{name:<22}");
            for (_, column) in &columns {
                let _ = write!(out, "{:>13}", cell(*column));
            }
            out.push('\n');
        };
        let index = |c: Column| columns.iter().position(|(_, k)| *k == c);
        line(&mut out, "step", &|c| {
            index(c).map_or_else(String::new, |i| columns[i].0.clone())
        });
        let cell_of = |step: &str, c: Column| {
            rows.iter()
                .find(|r| r.step == step && r.column == c)
                .map(|r| r.bytes)
        };
        let mut outputs = vec![0u64; columns.len()];
        for step in &steps {
            line(&mut out, step, &|c| {
                cell_of(step, c).map_or_else(|| "-".to_owned(), bytes)
            });
            for (i, (_, c)) in columns.iter().enumerate() {
                outputs[i] += cell_of(step, *c).unwrap_or(0);
            }
        }
        line(&mut out, "outputs (sum)", &|c| {
            bytes(index(c).map_or(0, |i| outputs[i]))
        });
        let slab_of = |c: Column| self.slabs.get()?.iter().find(|s| s.column == c);
        let slab_cell = |c: Column, f: &dyn Fn(&ScratchPool) -> u64| match slab_of(c) {
            Some(slab) => bytes(f(slab)),
            None => "-".to_owned(),
        };
        if sealed {
            line(&mut out, "scratch (packed)", &|c| {
                slab_cell(c, &|s| s.packed.peak)
            });
            line(&mut out, "  plain sum", &|c| {
                slab_cell(c, &|s| s.packed.sum)
            });
            line(&mut out, "  lower bound", &|c| {
                slab_cell(c, &|s| s.packed.bound)
            });
            line(&mut out, "blas workspace", &|c| match c {
                Column::Device(_) => bytes(WORKSPACE),
                _ => "-".to_owned(),
            });
            if !claims.is_empty() || units.iter().any(|u| on_memory(&u)) {
                line(&mut out, "remainder", &|c| match c {
                    Column::Device(gpu) => (claims.iter().find(|r| r.gpu == gpu))
                        .map(|r| r.bytes(r.granted))
                        .or_else(|| {
                            (units.iter().filter(on_memory))
                                .find(|u| u.gpu == gpu)
                                .map(UnitClaim::bytes)
                        })
                        .map_or_else(|| "-".to_owned(), bytes),
                    _ => "-".to_owned(),
                });
            }
        }
        line(&mut out, "total", &|c| {
            bytes(match c {
                Column::Device(gpu) => self.device_total(gpu),
                Column::Pinned(gpu) => self.pinned_total(gpu),
                Column::Heap => self.heap_total(),
            })
        });
        let gives = locked(&self.gives);
        if sealed && (!gives.is_empty() || !via.is_empty()) {
            let given: u64 = (gives.iter().map(|g| g.given))
                .chain(via.iter().map(|v| v.2))
                .sum();
            line(&mut out, "total, given back", &|c| {
                bytes(match c {
                    Column::Device(gpu) => self.device_total(gpu),
                    Column::Pinned(gpu) => self.pinned_total(gpu),
                    Column::Heap => self.heap_total() - given,
                })
            });
        }
        line(&mut out, "cap used", &|c| match c {
            Column::Device(gpu) => bytes(self.caps.device[gpu].used),
            _ => "-".to_owned(),
        });
        line(&mut out, "cap as written", &|c| match c {
            Column::Device(gpu) => self.caps.device[gpu]
                .written
                .map_or_else(|| "default".to_owned(), bytes),
            _ => "-".to_owned(),
        });
        let _ = writeln!(
            out,
            "host: heap + pinned {} against {} used ({} as written)",
            bytes(self.host_total()),
            bytes(self.caps.host.used),
            self.caps
                .host
                .written
                .map_or_else(|| "default".to_owned(), bytes)
        );
        let _ = writeln!(
            out,
            "heap, unbudgeted: {}",
            self.heap_growth().map_or_else(
                || "not measured (no execute yet, or no allocation record)".to_owned(),
                |g| format!("the last execute's peak growth {}", bytes(g))
            )
        );
        if let Some(slabs) = self.slabs.get() {
            for slab in slabs.iter().filter(|s| !s.steps.is_empty()) {
                // The column's own heading, `device 0` or `pinned 0`.
                let name = index(slab.column).map_or("", |i| columns[i].0.as_str());
                let bound: Vec<&str> = slab
                    .packed
                    .bound_set
                    .iter()
                    .map(|&i| slab.steps[i].0)
                    .collect();
                let _ = writeln!(
                    out,
                    "scratch {name}: packed {}, plain sum {}, lower bound {} ({})",
                    bytes(slab.packed.peak),
                    bytes(slab.packed.sum),
                    bytes(slab.packed.bound),
                    bound.join(" + ")
                );
                for &(step, size, offset) in &slab.steps {
                    let _ = writeln!(
                        out,
                        "  {step:<20}{:>13} at offset {}",
                        bytes(size),
                        bytes(offset)
                    );
                }
            }
        }
        if sealed {
            for gpu in 0..n {
                if let Some(r) = claims.iter().find(|r| r.gpu == gpu) {
                    let unit = if r.steps.is_empty() {
                        format!(" of {} bytes", r.unit)
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        out,
                        "remainder device {gpu}: {} takes {} of {} units{unit}, {}",
                        r.step,
                        r.granted,
                        r.most,
                        bytes(r.bytes(r.granted))
                    );
                }
                if let Some(u) = units.iter().filter(on_memory).find(|u| u.gpu == gpu) {
                    // Equal units are named by their bytes, as a
                    // `Budget::remainder` claim's.
                    let unit = if u.units.windows(2).all(|w| w[0].0 == w[1].0) {
                        format!(" of {} bytes", u.units[0].0)
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        out,
                        "remainder device {gpu}: {} takes {} of {} units{unit}, {}",
                        u.step,
                        u.granted,
                        u.units.len(),
                        bytes(u.bytes())
                    );
                }
            }
        }
        if sealed {
            let declared = (gives.iter().map(|g| (g.step, g.bytes, g.given))).chain(via);
            for (step, declared, given) in declared {
                let why: Vec<String> = (claims.iter())
                    .filter(|r| r.step == step && r.granted < r.most)
                    .map(|r| (r.gpu, r.granted, r.most as usize))
                    .chain(
                        (units.iter())
                            .filter(|u| u.step == step && u.granted < u.units.len())
                            .map(|u| (u.gpu, u.granted as u64, u.units.len())),
                    )
                    .map(|(gpu, granted, most)| {
                        format!("device {gpu}'s remainder holds {granted} of {most} units")
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "heap of {step}: {declared} bytes, {}, {}",
                    bytes(declared),
                    if given == declared {
                        "given back by its body".to_owned()
                    } else if given == 0 {
                        format!("kept: {}", why.join(", "))
                    } else {
                        format!(
                            "{given} bytes, {}, given back by its body, the rest kept: {}",
                            bytes(given),
                            why.join(", ")
                        )
                    }
                );
            }
        }
        if sealed {
            for p in locked(&self.pasts).iter() {
                let (whole, held) = (
                    (p.len * p.size) as u64,
                    ((p.len - p.placed) * p.size) as u64,
                );
                let _ = writeln!(
                    out,
                    "heap of {}: {held} bytes, {}, held of a slab of {whole}, its first {} rows \
                     on a device",
                    p.step,
                    bytes(held),
                    p.placed / p.row.max(1)
                );
            }
            for h in heaps.iter().filter(|h| h.resident == Resident::Direct) {
                let mine = || units.iter().filter(|u| u.step == h.step);
                // A buffer whose claims make no element resident prints
                // nothing, as a whole `Budget::heap` slab; one with no
                // claim is a slab none of whose rows a device holds.
                if mine().next().is_some() && !can(h.step) {
                    continue;
                }
                let whole = (h.len * h.size) as u64;
                let resident: usize = h.ranges.iter().map(ExactSizeIterator::len).sum();
                let held = ((h.len - resident) * h.size) as u64;
                if let [] | [Range { start: 0, .. }] = h.ranges[..] {
                    // Its first rows, as a `Budget::heap_past` slab's: a
                    // row the elements of every unit where they are equal.
                    let mut each = mine().flat_map(|u| u.units.iter().map(|x| x.1));
                    let first = each.next().unwrap_or(1);
                    let row = if first > 0 && each.all(|e| e == first) {
                        first
                    } else {
                        1
                    };
                    let _ = writeln!(
                        out,
                        "heap of {}: {held} bytes, {}, held of a slab of {whole}, its first {} \
                         rows on a device",
                        h.step,
                        bytes(held),
                        resident / row
                    );
                } else {
                    let ranges = (h.ranges.iter())
                        .map(|r| format!("{}..{}", r.start, r.end))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(
                        out,
                        "heap of {}: {held} bytes, {}, held of a slab of {whole}, its elements \
                         [{ranges}] on the devices",
                        h.step,
                        bytes(held),
                    );
                }
            }
        }
        let locks = locked(&self.locks);
        let mut users: Vec<String> = locks
            .iter()
            .map(|(step, lock)| format!("{step}: {lock:?}"))
            .collect();
        users.sort();
        users.dedup();
        let _ = write!(
            out,
            "locks declared: {}",
            if users.is_empty() {
                "none".to_owned()
            } else {
                users.join(", ")
            }
        );
        out
    }
}
