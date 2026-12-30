//! The ledger's table ([`Ledger::table`]): what each step's `Output`s hold,
//! the packed scratch, the claims and the resident heap buffers, and the
//! totals against the caps, as the text a refused plan and a run's report
//! print.

use std::fmt::Write as _;
use std::ops::Range;

use crate::budget::ledger::{
    Column, Ledger, ResidentHeap, Row, ScratchPool, UnitClaim, WORKSPACE, locked,
};
use crate::budget::raw::live::peak_bytes;
use crate::budget::{Resident, bytes};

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
        let view = Sections {
            ledger: self,
            columns,
            rows: &rows,
            units: &units,
            heaps: &heaps,
        };
        let via = view.via_host();
        let sealed = self.sealed();
        let mut out = view.heading(sealed);
        view.outputs(&mut out);
        if sealed {
            view.scratch(&mut out);
        }
        view.totals(&mut out, sealed, &via);
        view.caps(&mut out, sealed);
        view.host(&mut out);
        view.pools(&mut out);
        if sealed {
            view.remainders(&mut out);
            view.via_lines(&mut out, &via);
            view.direct(&mut out);
        }
        view.locks(&mut out);
        out
    }
}

/// A `ViaHost` step's buffers: their bytes, and the resident ones its
/// body releases.
struct ViaHost {
    step: &'static str,
    declared: u64,
    given: u64,
}

/// A claim on memory of the remainder: one of zero-byte units alone is
/// rows a limit holds, and prints nothing.
fn on_memory(u: &&UnitClaim) -> bool {
    u.units.iter().any(|x| x.0 > 0)
}

/// What every section of the table reads: the ledger, its columns by
/// heading, and its rows, claims and resident heap buffers, held locked
/// for the length of one text.
struct Sections<'a> {
    ledger: &'a Ledger,
    columns: Vec<(String, Column)>,
    rows: &'a [Row],
    units: &'a [UnitClaim],
    heaps: &'a [ResidentHeap],
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "a write to a String cannot fail"
)]
impl Sections<'_> {
    /// One line of the table: `name`, then `cell` of each column.
    fn line(&self, out: &mut String, name: &str, cell: &dyn Fn(Column) -> String) {
        let _ = write!(out, "{name:<22}");
        for (_, column) in &self.columns {
            let _ = write!(out, "{:>13}", cell(*column));
        }
        out.push('\n');
    }

    /// Where `c` stands among the columns.
    fn index(&self, c: Column) -> Option<usize> {
        self.columns.iter().position(|(_, k)| *k == c)
    }

    /// Whether `step`'s claims can make anything resident: one whose
    /// claims can make nothing resident declares nothing.
    fn can(&self, step: &str) -> bool {
        (self.units.iter()).any(|u| u.step == step && u.units.iter().any(|x| x.1 > 0))
    }

    /// Each `ViaHost` step's buffers' bytes and the resident ones its body
    /// releases, in step-name order.
    fn via_host(&self) -> Vec<ViaHost> {
        let mut via: Vec<ViaHost> = Vec::new();
        for h in (self.heaps.iter()).filter(|h| h.resident == Resident::ViaHost && self.can(h.step))
        {
            let resident: usize = h.ranges.iter().map(ExactSizeIterator::len).sum();
            let (whole, given) = ((h.len * h.size) as u64, (resident * h.size) as u64);
            match via.iter_mut().find(|v| v.step == h.step) {
                Some(v) => (v.declared, v.given) = (v.declared + whole, v.given + given),
                None => via.push(ViaHost {
                    step: h.step,
                    declared: whole,
                    given,
                }),
            }
        }
        via.sort_by_key(|v| v.step);
        via
    }

    /// The table's state, whether the cards were read, and the columns'
    /// headings.
    fn heading(&self, sealed: bool) -> String {
        let ledger = self.ledger;
        let state = match (sealed, ledger.over()) {
            (false, _) => "not finished",
            (true, false) => "accepted",
            (true, true) => "REFUSED",
        };
        let mut out = format!("memory budget: {state}\n");
        out.push_str(if ledger.backing.reads_cards() {
            "cards: read, each defaulted device cap and solver work buffer from its card\n"
        } else {
            "cards: none read, a defaulted device cap none and a solver work buffer 0\n"
        });
        self.line(&mut out, "step", &|c| {
            self.index(c)
                .map_or_else(String::new, |i| self.columns[i].0.clone())
        });
        out
    }

    /// A line per step, in name order, with a cell per column for what its
    /// `Output`s hold, and their sum.
    fn outputs(&self, out: &mut String) {
        let mut steps: Vec<&'static str> = self.rows.iter().map(|r| r.step).collect();
        steps.sort_unstable();
        steps.dedup();
        let cell_of = |step: &str, c: Column| {
            (self.rows.iter())
                .find(|r| r.step == step && r.column == c)
                .map(|r| r.bytes)
        };
        let mut outputs = vec![0u64; self.columns.len()];
        for step in &steps {
            self.line(out, step, &|c| {
                cell_of(step, c).map_or_else(|| "-".to_owned(), bytes)
            });
            for (i, (_, c)) in self.columns.iter().enumerate() {
                outputs[i] += cell_of(step, *c).unwrap_or(0);
            }
        }
        self.line(out, "outputs (sum)", &|c| {
            bytes(self.index(c).map_or(0, |i| outputs[i]))
        });
    }

    /// Each scratch pool's packed peak, beside its plain sum and its lower
    /// bound, the handle workspace, and the remainder granted where a step
    /// claimed one, summed over a gpu's claims.
    fn scratch(&self, out: &mut String) {
        let units = self.units;
        let pool_of = |c: Column| self.ledger.pools.get()?.iter().find(|s| s.column == c);
        let pool_cell = |c: Column, f: &dyn Fn(&ScratchPool) -> u64| match pool_of(c) {
            Some(pool) => bytes(f(pool)),
            None => "-".to_owned(),
        };
        self.line(out, "scratch (packed)", &|c| {
            pool_cell(c, &|s| s.packed.peak)
        });
        self.line(out, "  plain sum", &|c| pool_cell(c, &|s| s.packed.sum));
        self.line(out, "  lower bound", &|c| pool_cell(c, &|s| s.packed.bound));
        self.line(out, "blas workspace", &|c| match c {
            Column::Device(_) => bytes(WORKSPACE),
            _ => "-".to_owned(),
        });
        if units.iter().any(|u| on_memory(&u)) {
            self.line(out, "remainder", &|c| match c {
                Column::Device(gpu) => {
                    let mut on = (units.iter().filter(on_memory)).filter(|u| u.gpu == gpu);
                    match on.next() {
                        Some(first) => bytes(first.bytes() + on.map(UnitClaim::bytes).sum::<u64>()),
                        None => "-".to_owned(),
                    }
                }
                _ => "-".to_owned(),
            });
        }
    }

    /// The totals, and on a finished plan with `ViaHost` buffers the
    /// totals once their resident ranges are released.
    fn totals(&self, out: &mut String, sealed: bool, via: &[ViaHost]) {
        let ledger = self.ledger;
        self.line(out, "total", &|c| {
            bytes(match c {
                Column::Device(gpu) => ledger.device_total(gpu),
                Column::Pinned(gpu) => ledger.pinned_total(gpu),
                Column::Heap => ledger.heap_total(),
            })
        });
        if sealed && !via.is_empty() {
            let given: u64 = via.iter().map(|v| v.given).sum();
            self.line(out, "total, given back", &|c| {
                bytes(match c {
                    Column::Device(gpu) => ledger.device_total(gpu),
                    Column::Pinned(gpu) => ledger.pinned_total(gpu),
                    Column::Heap => ledger.heap_total() - given,
                })
            });
        }
    }

    /// Each device cap as used and as written, and on a refused plan each
    /// defaulted cap's reading of its card and the margin taken from it.
    fn caps(&self, out: &mut String, sealed: bool) {
        let ledger = self.ledger;
        self.line(out, "cap used", &|c| match c {
            Column::Device(gpu) => bytes(ledger.caps.device[gpu].used),
            _ => "-".to_owned(),
        });
        self.line(out, "cap as written", &|c| match c {
            Column::Device(gpu) => ledger.caps.device[gpu]
                .written
                .map_or_else(|| "default".to_owned(), bytes),
            _ => "-".to_owned(),
        });
        // The reading `Caps::read` kept, never a second one: a refusal on a
        // contended card names the card.
        let read = |gpu: usize| {
            let cap = &ledger.caps.device[gpu];
            (cap.reading.filter(|_| cap.written.is_none()))
                .map(|free| (free, free.saturating_sub(cap.used)))
        };
        if sealed && ledger.over() && (0..ledger.gpus()).any(|gpu| read(gpu).is_some()) {
            self.line(out, "  card free", &|c| match c {
                Column::Device(gpu) => {
                    read(gpu).map_or_else(|| "-".to_owned(), |(free, _)| bytes(free))
                }
                _ => "-".to_owned(),
            });
            self.line(out, "  margin taken", &|c| match c {
                Column::Device(gpu) => {
                    read(gpu).map_or_else(|| "-".to_owned(), |(_, margin)| bytes(margin))
                }
                _ => "-".to_owned(),
            });
        }
    }

    /// The host total against its cap, and the heap's unbudgeted growth.
    fn host(&self, out: &mut String) {
        let ledger = self.ledger;
        let _ = writeln!(
            out,
            "host: heap + pinned {} against {} used ({} as written)",
            bytes(ledger.host_total()),
            bytes(ledger.caps.host.used),
            ledger
                .caps
                .host
                .written
                .map_or_else(|| "default".to_owned(), bytes)
        );
        let _ = writeln!(
            out,
            "heap, unbudgeted: {}",
            ledger.heap_growth().map_or_else(
                || "not measured (no execute yet, or no allocation record)".to_owned(),
                |g| format!("the last execute's peak growth {}", bytes(g))
            )
        );
    }

    /// Each scratch pool that has a step: its packing, then a line per
    /// step with its bytes and its offset.
    fn pools(&self, out: &mut String) {
        let Some(pools) = self.ledger.pools.get() else {
            return;
        };
        for pool in pools.iter().filter(|s| !s.steps.is_empty()) {
            // The column's own heading, `device 0` or `pinned 0`.
            let name = self
                .index(pool.column)
                .map_or("", |i| self.columns[i].0.as_str());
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

    /// A line per claim on memory of a remainder; the claims are kept in
    /// gpu and rank order.
    #[expect(clippy::use_debug, reason = "a rank's name is its Debug form")]
    fn remainders(&self, out: &mut String) {
        for u in self.units.iter().filter(on_memory) {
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

    /// A line per step with `ViaHost` buffers: its bytes, how many are
    /// released, and why the rest stream.
    fn via_lines(&self, out: &mut String, via: &[ViaHost]) {
        for &ViaHost {
            step,
            declared,
            given,
        } in via
        {
            let why: Vec<String> = (self.units.iter())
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

    /// A line per `Direct` buffer: its streamed bytes and its resident
    /// rows or ranges, in step-name order, a step's own in its declaration
    /// order.
    fn direct(&self, out: &mut String) {
        let units = self.units;
        let mut direct: Vec<_> = (self.heaps.iter())
            .filter(|h| h.resident == Resident::Direct)
            .collect();
        direct.sort_by_key(|h| h.step);
        for h in direct {
            let mine = || units.iter().filter(|u| u.step == h.step);
            // A buffer whose claims make no element resident prints
            // nothing, as a whole `Budget::heap` buffer; one with no
            // claim is a buffer none of whose rows is resident.
            if mine().next().is_some() && !self.can(h.step) {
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

    /// The locks the steps declared, each once, in order.
    fn locks(&self, out: &mut String) {
        let locks = locked(&self.ledger.locks);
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
    }
}
