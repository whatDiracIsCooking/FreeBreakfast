//! The ledger's table ([`Ledger::table`]): what each step's `Output`s hold,
//! the packed scratch, the claims and the resident heap buffers, and the
//! totals against the caps, as the text a refused plan and a run's report
//! print.

use std::fmt::Write as _;
use std::ops::Range;

use crate::budget::Resident;
use crate::budget::bytes;
use crate::budget::ledger::{Column, Ledger, ScratchPool, UnitClaim, WORKSPACE, locked};
use crate::budget::raw::live::peak_bytes;

impl Ledger {
    /// Each physical device the gpus are on, in the order of its first gpu:
    /// the device, the peak of the budget's live bytes on it, and the
    /// device bytes charged to its gpus
    /// ([`Ledger::device_total`]). The peak is the process's, every plan's
    /// buffers alike, so it is the run's where the process makes one plan,
    /// as the `fbf` binary does; it counts the budget's own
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

    /// The table, as text.
    ///
    /// Below its state, a line says whether the caps and the solvers'
    /// work buffers were read from the cards
    /// ([`Backing::reads_cards`](crate::budget::Backing::reads_cards)).
    /// Then a line per step, with a cell per column for what its `Output`s
    /// hold. Then each scratch pool's packed peak, beside its plain sum and
    /// its lower bound, and the handle workspace. Then the remainder
    /// granted where a step claimed one
    /// ([`Budget::claim`](crate::budget::Budget::claim)), summed over a
    /// gpu's claims, and the totals
    /// against the caps. Where a step has `ViaHost` buffers, the totals
    /// follow once their resident ranges are released, and below them a
    /// line per such step: its bytes, how many are released, and why the
    /// rest stream. Each `Direct` buffer has a line of its streamed bytes
    /// and its resident rows or ranges (`docs/memory.md`, "One
    /// declaration of resident rows"). Each cap is printed as written
    /// beside the value used, and on a refused plan each defaulted device
    /// cap that was read from its card is followed by that reading, the
    /// gpu's free memory, and the margin taken from it.
    ///
    /// Steps are in name order, so the text is the same every run.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "one text, its sections in the order they print, over columns every section shares"
    )]
    #[expect(
        clippy::let_underscore_must_use,
        clippy::use_debug,
        reason = "a write to a String cannot fail; a rank's name is its Debug form"
    )]
    pub fn table(&self) -> String {
        let n = self.gpus();
        let mut columns: Vec<(String, Column)> = Vec::new();
        for c in 0..n {
            columns.push((format!("device {c}"), Column::Device(c)));
            columns.push((format!("pinned {c}"), Column::Pinned(c)));
        }
        columns.push(("heap".to_owned(), Column::Heap));
        let rows = locked(&self.rows);
        let units = locked(&self.claims);
        let heaps = locked(&self.heaps);
        // A claim on memory of the remainder: one of zero-byte units alone
        // is rows a limit holds, and prints nothing.
        let on_memory = |u: &&UnitClaim| u.units.iter().any(|x| x.0 > 0);
        // Each `ViaHost` step's buffers' bytes and the resident ones its
        // body releases.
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
        via.sort_by_key(|v| v.0);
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
        let pool_of = |c: Column| self.pools.get()?.iter().find(|s| s.column == c);
        let pool_cell = |c: Column, f: &dyn Fn(&ScratchPool) -> u64| match pool_of(c) {
            Some(pool) => bytes(f(pool)),
            None => "-".to_owned(),
        };
        if sealed {
            line(&mut out, "scratch (packed)", &|c| {
                pool_cell(c, &|s| s.packed.peak)
            });
            line(&mut out, "  plain sum", &|c| {
                pool_cell(c, &|s| s.packed.sum)
            });
            line(&mut out, "  lower bound", &|c| {
                pool_cell(c, &|s| s.packed.bound)
            });
            line(&mut out, "blas workspace", &|c| match c {
                Column::Device(_) => bytes(WORKSPACE),
                _ => "-".to_owned(),
            });
            if units.iter().any(|u| on_memory(&u)) {
                line(&mut out, "remainder", &|c| match c {
                    Column::Device(gpu) => {
                        let mut on = (units.iter().filter(on_memory)).filter(|u| u.gpu == gpu);
                        match on.next() {
                            Some(first) => {
                                bytes(first.bytes() + on.map(UnitClaim::bytes).sum::<u64>())
                            }
                            None => "-".to_owned(),
                        }
                    }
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
        if sealed && !via.is_empty() {
            let given: u64 = via.iter().map(|v| v.2).sum();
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
        // The reading `Caps::read` kept, never a second one: a refusal on a
        // contended card names the card.
        let read = |gpu: usize| {
            let cap = &self.caps.device[gpu];
            (cap.reading.filter(|_| cap.written.is_none()))
                .map(|free| (free, free.saturating_sub(cap.used)))
        };
        if sealed && self.over() && (0..n).any(|gpu| read(gpu).is_some()) {
            line(&mut out, "  card free", &|c| match c {
                Column::Device(gpu) => read(gpu).map_or_else(|| "-".to_owned(), |r| bytes(r.0)),
                _ => "-".to_owned(),
            });
            line(&mut out, "  margin taken", &|c| match c {
                Column::Device(gpu) => read(gpu).map_or_else(|| "-".to_owned(), |r| bytes(r.1)),
                _ => "-".to_owned(),
            });
        }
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
        if let Some(pools) = self.pools.get() {
            for pool in pools.iter().filter(|s| !s.steps.is_empty()) {
                // The column's own heading, `device 0` or `pinned 0`.
                let name = index(pool.column).map_or("", |i| columns[i].0.as_str());
                let bound: Vec<&str> = pool
                    .packed
                    .bound_set
                    .iter()
                    .map(|&i| pool.steps[i].0)
                    .collect();
                let _ = writeln!(
                    out,
                    "scratch {name}: packed {}, plain sum {}, lower bound {} ({})",
                    bytes(pool.packed.peak),
                    bytes(pool.packed.sum),
                    bytes(pool.packed.bound),
                    bound.join(" + ")
                );
                for &(step, size, offset) in &pool.steps {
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
            // The claims are kept in gpu and rank order.
            for u in units.iter().filter(on_memory) {
                // Equal units are named by their bytes.
                let unit = if u.units.windows(2).all(|w| w[0].0 == w[1].0) {
                    format!(" of {} bytes", u.units[0].0)
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "remainder device {}: {:?}, {} takes {} of {} units{unit}, {}",
                    u.gpu,
                    u.rank,
                    u.step,
                    u.granted,
                    u.units.len(),
                    bytes(u.bytes())
                );
            }
        }
        if sealed {
            for (step, declared, given) in via {
                let why: Vec<String> = (units.iter())
                    .filter(|u| u.step == step && u.granted < u.units.len())
                    .map(|u| {
                        format!(
                            "device {}'s remainder holds {} of {} units",
                            u.gpu,
                            u.granted,
                            u.units.len()
                        )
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
            // In step-name order, a step's own in its declaration order.
            let mut direct: Vec<_> = (heaps.iter())
                .filter(|h| h.resident == Resident::Direct)
                .collect();
            direct.sort_by_key(|h| h.step);
            for h in direct {
                let mine = || units.iter().filter(|u| u.step == h.step);
                // A buffer whose claims make no element resident prints
                // nothing, as a whole `Budget::heap` buffer; one with no
                // claim is a buffer none of whose rows is resident.
                if mine().next().is_some() && !can(h.step) {
                    continue;
                }
                let whole = (h.len * h.size) as u64;
                let resident: usize = h.ranges.iter().map(ExactSizeIterator::len).sum();
                let streamed = ((h.len - resident) * h.size) as u64;
                if let [] | [Range { start: 0, .. }] = h.ranges[..] {
                    // Its first rows: a row the elements of every unit
                    // that makes any resident, where they are equal.
                    let mut each =
                        (mine().flat_map(|u| u.units.iter().map(|x| x.1))).filter(|&e| e > 0);
                    let first = each.next().unwrap_or(1);
                    let row = if first > 0 && each.all(|e| e == first) {
                        first
                    } else {
                        1
                    };
                    let _ = writeln!(
                        out,
                        "heap of {}: {streamed} bytes, {}, held of a slab of {whole}, its first {} \
                         rows on a device",
                        h.step,
                        bytes(streamed),
                        resident / row
                    );
                } else {
                    let ranges = (h.ranges.iter())
                        .map(|r| format!("{}..{}", r.start, r.end))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(
                        out,
                        "heap of {}: {streamed} bytes, {}, held of a slab of {whole}, its elements \
                         [{ranges}] on the devices",
                        h.step,
                        bytes(streamed),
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
