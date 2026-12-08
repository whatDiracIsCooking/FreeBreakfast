//! The ledger's table ([`Ledger::table`]): what each step's `Output`s hold,
//! the packed scratch, the remainders and give-backs, and the totals
//! against the caps, as the text a refused plan and a run's report print.

use std::fmt::Write as _;

use crate::budget::ledger::{Column, Ledger, Slab, WORKSPACE, locked};
use crate::budget::{Kind, bytes};

impl Ledger {
    /// The table: one row per step and column for what the `Output`s hold,
    /// each slab's scratch regions with the packed peak beside the plain
    /// sum and the lower bound, the handle workspace, the remainder
    /// granted where a step claimed one, the totals against
    /// the caps, the totals once the runs have given back what they
    /// declared (and below, per declaring step, the bytes and how many of
    /// them are given back, and why the rest are kept; per slab whose first
    /// rows a device holds, the bytes held and the rows placed), each cap as written beside the value used; below the state, whether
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
        let slab_of = |c: Column| {
            let (gpu, kind) = match c {
                Column::Device(gpu) => (gpu, Kind::Device),
                Column::Pinned(gpu) => (gpu, Kind::Pinned),
                Column::Heap => return None,
            };
            self.slabs
                .get()?
                .iter()
                .find(|s| s.gpu == gpu && s.kind == kind)
        };
        let slab_cell = |c: Column, f: &dyn Fn(&Slab) -> u64| match slab_of(c) {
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
            if !claims.is_empty() {
                line(&mut out, "remainder", &|c| match c {
                    Column::Device(gpu) => claims
                        .iter()
                        .find(|r| r.gpu == gpu)
                        .map_or_else(|| "-".to_owned(), |r| bytes(r.bytes(r.granted))),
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
        if sealed && !gives.is_empty() {
            let given: u64 = gives.iter().map(|g| g.given).sum();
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
                let kind = match slab.kind {
                    Kind::Device => "device",
                    Kind::Pinned => "pinned",
                };
                let bound: Vec<&str> = slab
                    .packed
                    .bound_set
                    .iter()
                    .map(|&i| slab.steps[i].0)
                    .collect();
                let _ = writeln!(
                    out,
                    "scratch {kind} {}: packed {}, plain sum {}, lower bound {} ({})",
                    slab.gpu,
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
            }
        }
        if sealed {
            for give in gives.iter() {
                let why: Vec<String> = claims
                    .iter()
                    .filter(|r| r.step == give.step && r.granted < r.most)
                    .map(|r| {
                        format!(
                            "device {}'s remainder holds {} of {} units",
                            r.gpu, r.granted, r.most
                        )
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "heap of {}: {} bytes, {}, {}",
                    give.step,
                    give.bytes,
                    bytes(give.bytes),
                    if give.given == give.bytes {
                        "given back by its body".to_owned()
                    } else if give.given == 0 {
                        format!("kept: {}", why.join(", "))
                    } else {
                        format!(
                            "{} bytes, {}, given back by its body, the rest kept: {}",
                            give.given,
                            bytes(give.given),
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
