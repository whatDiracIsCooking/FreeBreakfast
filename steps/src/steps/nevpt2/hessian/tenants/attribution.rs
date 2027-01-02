//! [`Tenants`]' bytes by tenant: a row a span or a constructor's tenants
//! [`layout()`](super::layout()) lays out, named by its field, which `layout`
//! logs at `debug` ([`Attribution`]).

use std::fmt;

use fb_core_gpu::budget::{Layout, Span};

use super::{Own, Tenants};

/// A tenant `layout` lays out through a constructor of its own, whose
/// spans it does not hold apart.
#[derive(Clone, Copy)]
pub(super) enum Composite {
    Strings,
    Sigma,
    ActiveSpace,
    Walk,
    Op,
    Connection,
    Terms,
    Qd,
}

/// What `layout` measures beside its spans: each [`Composite`]'s bytes,
/// device and pinned, from each layout's end before it to its end after,
/// its leading pad among them; and `work`'s contenders in doubles, the
/// tangents, the product at `directions`, the rotation terms, and the
/// product at a direction more.
#[derive(Default)]
pub(super) struct Measured {
    composites: [[usize; 2]; 8],
    pub(super) work: [usize; 4],
}

impl Measured {
    /// What `lay` lays out into `device` and `pinned`, its bytes `c`'s.
    pub(super) fn of<T>(
        &mut self,
        c: Composite,
        device: &mut Layout,
        pinned: &mut Layout,
        lay: impl FnOnce(&mut Layout, &mut Layout) -> T,
    ) -> T {
        let before = [device.bytes(), pinned.bytes()];
        let value = lay(device, pinned);
        self.composites[c as usize] = [device.bytes() - before[0], pinned.bytes() - before[1]];
        value
    }
}

/// One tenant's bytes: a span's, laid at the next 64-byte boundary
/// (`padded`), or a [`Composite`]'s, its pad included.
struct Row {
    name: &'static str,
    pinned: bool,
    bytes: usize,
    padded: bool,
}

fn span<T>(name: &'static str, pinned: bool, s: &Span<T>) -> Row {
    let bytes = s.len() * size_of::<T>();
    Row {
        name,
        pinned,
        bytes,
        padded: true,
    }
}

fn spans<T, const N: usize>(names: [&'static str; N], s: &[Span<T>; N]) -> [Row; N] {
    std::array::from_fn(|i| span(names[i], false, &s[i]))
}

/// `c`'s two rows of `t`, device then pinned, under `name`.
fn both(t: &Tenants, name: &'static str, c: Composite) -> [Row; 2] {
    let [device, pinned] = t.measured.composites[c as usize];
    [(false, device), (true, pinned)].map(|(pinned, bytes)| Row {
        name,
        pinned,
        bytes,
        padded: false,
    })
}

/// The rows of the point's tenants: one root's explicit pass's region, the
/// strings, the sigma, the integrals, the RDMs, the Fock and the point.
fn point_rows(t: &Tenants) -> impl Iterator<Item = Row> + '_ {
    let explicit = match &t.own {
        Own::One(l_ab) => l_ab.explicit.gpu0(),
        Own::Qd(_) => (0, 0),
    };
    let head = [false, true].map(|pinned| Row {
        name: "explicit",
        pinned,
        bytes: if pinned { explicit.1 } else { explicit.0 },
        padded: true,
    });
    let integrals = [
        "integrals[0] h_eff",
        "integrals[1] the active ERIs",
        "integrals[2] ppaa",
        "integrals[3] papa",
    ];
    let rdms = ["rdms[0] γ", "rdms[1] Γ", "rdms[2] the RDMs' scratch"];
    let matrices = [
        "matrices[0] F^I",
        "matrices[1] F^A",
        "matrices[2] F",
        "matrices[3] g",
    ];
    (head.into_iter())
        .chain(both(t, "strings", Composite::Strings))
        .chain(both(t, "sigma", Composite::Sigma))
        .chain(spans(integrals, &t.integrals))
        .chain(both(t, "active_space", Composite::ActiveSpace))
        .chain(spans(rdms, &t.rdms))
        .chain(spans(matrices, &t.matrices))
        .chain([span("fock", false, &t.fock)])
        .chain(spans(
            ["point[0] h C", "point[1] h_MO", "point[2] B_MO"],
            &t.point,
        ))
}

/// The rows of the walk's, the operator's and the terms' tenants, then
/// the runs', the stacks', the columns' and the multipliers'.
fn operator_rows(t: &Tenants) -> impl Iterator<Item = Row> + '_ {
    let stacks = [
        "stacks[0] ḣ",
        "stacks[1] Ḃ, the Ḃ stack",
        "stacks[2] κ",
        "stacks[3] κ_nr",
        "stacks[4] ċ",
        "stacks[5] λ_o",
        "stacks[6] the Cartesian λ_c",
        "stacks[7] the Cartesian λ_o",
    ];
    let chunk = [
        "chunk[0] ḣ",
        "chunk[1] Ḃ",
        "chunk[2] κ",
        "chunk[3] every root's ċ",
    ];
    let batch = ["batch[0] a batch's Ḃ and products", "batch[1] T, τ and κ"];
    let multipliers = [
        "multipliers[0] Z",
        "multipliers[1] z^c",
        "multipliers[2] h̄",
        "multipliers[3] Λ",
        "multipliers[4] X(t)",
    ];
    (both(t, "walk", Composite::Walk).into_iter())
        .chain(both(t, "op", Composite::Op))
        .chain(both(t, "connection", Composite::Connection))
        .chain(both(t, "terms", Composite::Terms))
        .chain(spans(["run[0] h^x", "run[1] τ^x", "run[2] W^x"], &t.run))
        .chain(spans(stacks, &t.stacks))
        .chain(spans(chunk, &t.chunk))
        .chain(spans(batch, &t.batch))
        .chain([span("q_t", false, &t.q_t)])
        .chain(spans(["columns[0] Λ", "columns[1] Y"], &t.columns))
        .chain(spans(multipliers, &t.multipliers))
}

/// The rows of the product's tenants, a QD state's, the work and M¹,
/// then the host ends.
fn product_rows(t: &Tenants) -> impl Iterator<Item = Row> + '_ {
    let p = &t.pc_tenants;
    let h_first = [
        "h_first[0] M¹",
        "h_first[1] S^x",
        "h_first[2] h^x",
        "h_first[3] V^x",
    ];
    let pinned = [
        span("h_lxl", true, &t.h_lxl),
        span("h_work", true, &t.h_work),
        span("h_end", true, &t.h_end),
        span("h_slab", true, &t.h_slab),
        span("h_b", true, &t.h_b),
        span("h_io", true, &t.h_io),
        span("h_kappa", true, &t.h_kappa),
        span("h_energy", true, &t.h_energy),
    ];
    let h_first = spans(h_first, &t.h_first).map(|r| Row { pinned: true, ..r });
    let products = [
        "pc_tenants.products[0] every direction's",
        "pc_tenants.products[1] their pairing",
    ];
    (spans(products, &p.products).into_iter())
        .chain([
            span("pc_tenants.info", false, &p.info),
            span("pc_tenants.h_info", true, &p.h_info),
            span("pc_tenants.h_hvp", true, &p.h_hvp),
            span("pc_tenants.degenerate", false, &p.degenerate),
        ])
        .chain(both(t, "qd", Composite::Qd))
        .chain([span("work", false, &t.work), span("m1", false, &t.m1)])
        .chain(h_first)
        .chain(pinned)
}

/// `t`'s rows, in the order `layout` lays them out.
fn rows(t: &Tenants) -> impl Iterator<Item = Row> + '_ {
    point_rows(t).chain(operator_rows(t)).chain(product_rows(t))
}

/// Whether `t`'s rows, each kind's laid out in turn, end where its
/// layouts do.
pub(super) fn balanced(t: &Tenants) -> bool {
    [(false, t.device.bytes()), (true, t.pinned.bytes())]
        .into_iter()
        .all(|(pinned, bytes)| {
            let end = rows(t).filter(|r| r.pinned == pinned).fold(0usize, |b, r| {
                (if r.padded { b.next_multiple_of(64) } else { b }) + r.bytes
            });
            end == bytes
        })
}

/// [`Tenants`]' table: a line a tenant that holds a byte, then `work`'s
/// contenders and the product's share of a direction.
pub(super) struct Attribution<'t>(pub(super) &'t Tenants);

impl fmt::Display for Attribution<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = self.0;
        let gib = |b: usize| b as f64 / f64::from(1u32 << 30);
        let line = |out: &mut fmt::Formatter<'_>, name: &str, kind: &str, b: usize| {
            writeln!(out, "  {name:<44} {kind:<6} {b:>16} B {:>10.3} GiB", gib(b))
        };
        writeln!(out, "nevpt2_hessian_response: gpu0 scratch by tenant")?;
        for r in rows(t).filter(|r| r.bytes > 0) {
            line(
                out,
                r.name,
                if r.pinned { "pinned" } else { "device" },
                r.bytes,
            )?;
        }
        line(out, "total", "device", t.device.bytes())?;
        line(out, "total", "pinned", t.pinned.bytes())?;
        let [tangents, product, rotation, next] = t.measured.work.map(|d| 8 * d);
        line(out, "work's contender: tangents", "device", tangents)?;
        let at = format!("work's contender: product, {} directions", t.directions);
        line(out, &at, "device", product)?;
        line(out, "work's contender: rotation terms", "device", rotation)?;
        let share = next.saturating_sub(product);
        line(
            out,
            "the product's share of a direction more",
            "device",
            share,
        )
    }
}
