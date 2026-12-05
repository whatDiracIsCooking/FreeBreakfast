//! `multipoles`, the multipole moments of the SCF's density
//! (`[multipoles]`). This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`MultipolesStep`]'s page.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's end
//! by default, under a temporary name then renamed, and read in place of
//! the work by its load, which writes the bytes it read:
//! `multipoles.json`, `origin` and `max_order`, which a load holds to the
//! config's, and `scf`, the record of the SCF's density: an object per
//! order through `max_order`, `dipole`, `quadrupole` and `octupole`, each
//! with its `components` (`"x"`, `"xy"`, `"xyz"`, …) and its
//! `electronic`, `nuclear` and `total` parts, one number a component,
//! which a load reads; and `traceless_quadrupole`, a report's.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::r_moment::{MAX_ORDER, components, moment_into};
use fb_integrals_host::v_potential_en::point_charges;
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, MultipolesTable, Shared};
use crate::steps::scf::ScfStep;
use crate::steps::{Files, GPU0, Report, staging, table};
use crate::write::write_json;

/// The SCF density's multipole moments (`[multipoles]`): `multipoles`,
/// after the SCF, on the host. For each order k from 1 to `[multipoles]
/// max_order` and each Cartesian power `e` of it, in
/// [`components`]`(k)`'s lexicographic order (x, y, z; xx, xy, xz, yy,
/// yz, zz; xxx, …, zzz), about the fixed origin O, `[multipoles] origin`
/// in bohr:
///
/// ```text
/// electronic_e = −Σ_μν D_μν ⟨μ| (r − O)^e |ν⟩
/// nuclear_e    =  Σ_A Z_A (R_A − O)^e
/// total_e      =  electronic_e + nuclear_e
/// ```
///
/// in atomic units (e bohr^k), raw Cartesian: the quadrupole is the plain
/// second moment, not its traceless form, and the octupole the third. D is
/// the SCF's total density ([`ScfOutput::d`](crate::ScfOutput::d)), the two
/// spins' sum for an open shell; the integrals are
/// [`moment_into`]'s, one order at a time in the host pool, and Z_A each
/// nucleus's charge. The dipole of a neutral molecule is the same about
/// any origin; the higher moments are not, so the origin is part of the
/// record. `multipoles.json` also carries the total quadrupole's traceless
/// form, Buckingham's `Θ_ab = (3 Q_ab − δ_ab tr Q) / 2`, as a report.
///
/// **What it holds.** On the host, each part's components through
/// `max_order`, 19 a part at the octupole. Its scratch: the largest order's
/// moment matrices, `n_ao²` a component, pinned, the host's one scratch
/// kind. No GPU, no lock.
#[derive(Clone, Copy)]
pub struct MultipolesStep;

/// The moments of the SCF's density ([`MultipolesOutput::scf`]).
pub struct MultipolesOutput {
    scf: Moments,
}

impl MultipolesOutput {
    /// The moments of the SCF's total density.
    #[must_use]
    pub fn scf(&self) -> &Moments {
        &self.scf
    }
}

/// One density's moments through `max_order`: each order's components, in
/// [`components`]' order, of each part.
pub struct Moments {
    max_order: usize,
    electronic: HeapSlab<f64>,
    nuclear: HeapSlab<f64>,
    total: HeapSlab<f64>,
}

impl Moments {
    /// The highest order held, `[multipoles] max_order`.
    #[must_use]
    pub fn max_order(&self) -> usize {
        self.max_order
    }

    /// The electronic part at `order`, `−Σ D M^e` a component.
    #[debug_requires(le!(1, order) && le!(order, self.max_order), "order is held")]
    #[must_use]
    pub fn electronic(&self, order: usize) -> &[f64] {
        &self.electronic[at(order)]
    }

    /// The nuclear part at `order`, `Σ_A Z_A (R_A − O)^e` a component.
    #[debug_requires(le!(1, order) && le!(order, self.max_order), "order is held")]
    #[must_use]
    pub fn nuclear(&self, order: usize) -> &[f64] {
        &self.nuclear[at(order)]
    }

    /// The moment at `order`, the electronic part plus the nuclear one.
    #[debug_requires(le!(1, order) && le!(order, self.max_order), "order is held")]
    #[must_use]
    pub fn total(&self, order: usize) -> &[f64] {
        &self.total[at(order)]
    }

    /// The three parts on the heap at `max_order`.
    fn new(budget: &Budget<'_>, max_order: usize) -> Moments {
        let len = held(max_order);
        Moments {
            max_order,
            electronic: budget.heap(len),
            nuclear: budget.heap(len),
            total: budget.heap(len),
        }
    }
}

/// The components through `max_order`: 3, 9 and 19.
fn held(max_order: usize) -> usize {
    (1..=max_order).map(|k| (k + 1) * (k + 2) / 2).sum()
}

/// Where `order`'s components sit among those held.
fn at(order: usize) -> std::ops::Range<usize> {
    held(order - 1)..held(order)
}

/// Each order's name in `multipoles.json`, from the first.
const ORDERS: [&str; MAX_ORDER] = ["dipole", "quadrupole", "octupole"];

/// A power's name, `[1, 1, 0]` as `"xy"`.
fn label(power: [usize; 3]) -> String {
    let mut name = String::new();
    for (axis, n) in ['x', 'y', 'z'].into_iter().zip(power) {
        name.extend(std::iter::repeat_n(axis, n));
    }
    name
}

/// The moment matrices of `max_order`'s components, `n_ao²` each: the
/// step's scratch.
fn scratch_len(dims: &Dims, max_order: usize) -> usize {
    dims.n_ao * dims.n_ao * components(max_order).len()
}

impl Step<MainBus> for MultipolesStep {
    const NAME: &'static str = "multipoles";
    type Output = MultipolesOutput;
    type Reads = (ScfStep,);

    fn slot(bus: &MainBus) -> &Slot<MultipolesOutput> {
        &bus.multipoles
    }

    /// The three parts on the heap, and the largest order's moment
    /// matrices in the pinned scratch.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[multipoles]`, and, loading, for a
    /// `multipoles.json` that is not the record at the config's `origin`
    /// and `max_order`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MultipolesOutput> {
        let options = table::<Self, _>(shared.config.multipoles.as_ref())?;
        if shared.config.loads(Self::NAME) {
            read_record(shared, options)?;
        }
        let len = scratch_len(&shared.dims, options.max_order);
        budget.scratch(GPU0, Kind::Pinned, staging(len).0.bytes());
        Ok(MultipolesOutput {
            scf: Moments::new(budget, options.max_order),
        })
    }

    /// The moments of the SCF's density, or, loading, the file in their
    /// place; then the file when it writes.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[multipoles]`; a file's `Io`.
    fn run(
        out: &mut MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let options = table::<Self, _>(shared.config.multipoles.as_ref())?;
        if shared.loads(Self::NAME) {
            let record = read_record(shared, options)?;
            let moments = &mut out.scf;
            for (k, order) in record.scf.iter().enumerate() {
                let range = at(k + 1);
                moments.electronic[range.clone()].copy_from_slice(&order.electronic);
                moments.nuclear[range.clone()].copy_from_slice(&order.nuclear);
                moments.total[range].copy_from_slice(&order.total);
            }
            return write_file(out, shared);
        }
        let _moments = scope!(info, "moments");
        let n2 = shared.dims.n_ao * shared.dims.n_ao;
        let len = scratch_len(&shared.dims, options.max_order);
        let mut matrices = scratch.pinned(GPU0, staging(len).1);
        let scf = view.read(ScfStep);
        let d = scf.d();
        let charges = point_charges(&shared.molecule);
        let origin = options.origin;
        let moments = &mut out.scf;
        for order in 1..=options.max_order {
            let powers = components(order);
            let matrices = &mut matrices[..powers.len() * n2];
            shared
                .host_pool()
                .install(|| moment_into(&shared.basis, origin, order, matrices));
            let range = at(order);
            for (c, power) in powers.iter().enumerate() {
                let m = &matrices[c * n2..(c + 1) * n2];
                let electronic = -d.iter().zip(m).map(|(d, m)| d * m).sum::<f64>();
                let nuclear: f64 = charges
                    .iter()
                    .map(|q| {
                        let r = [0, 1, 2].map(|k| q.position[k] - origin[k]);
                        (0..3).fold(q.charge, |p, k| (0..power[k]).fold(p, |p, _| p * r[k]))
                    })
                    .sum();
                let i = range.start + c;
                moments.electronic[i] = electronic;
                moments.nuclear[i] = nuclear;
                moments.total[i] = electronic + nuclear;
            }
        }
        write_file(out, shared)
    }
}

/// Buckingham's traceless form of the quadrupole `q`, six components in
/// [`components`]`(2)`'s order: `Θ_ab = (3 Q_ab − δ_ab tr Q) / 2`.
fn traceless(q: &[f64]) -> [f64; 6] {
    let trace = q[0] + q[3] + q[5];
    let diagonal = [true, false, false, true, false, true];
    std::array::from_fn(|c| (3.0 * q[c] - if diagonal[c] { trace } else { 0.0 }) / 2.0)
}

/// `multipoles.json`'s name.
const RECORD: &str = "multipoles.json";

/// The parts of one order in a record of `multipoles.json` a load reads.
#[derive(Deserialize)]
struct OrderRecord {
    electronic: Vec<f64>,
    nuclear: Vec<f64>,
    total: Vec<f64>,
}

/// The fields of `multipoles.json` a load reads beside the origin and
/// `max_order` it holds to the config's: the SCF's record, an order each
/// from the first.
struct Record {
    scf: Vec<OrderRecord>,
}

/// `multipoles.json` from `input`, read as [`Record`] at `options`'
/// origin and `max_order`.
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming
/// `[multipoles]` and the file, for one that does not parse as the record,
/// is taken about another origin or to another order, or holds other than
/// an order's components a part.
fn read_record(shared: &Shared, options: &MultipolesTable) -> Result<Record> {
    let refused = |why: String| Error::config(format!("[multipoles] load = true: {why}"));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    let path = input.join(RECORD);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| refused(format!("'{}': {e}", path.display())))?;
    let origin: [f64; 3] = serde_json::from_value(json["origin"].clone())
        .map_err(|e| refused(format!("'{}': origin: {e}", path.display())))?;
    let max_order = json["max_order"].as_u64();
    if origin != options.origin || max_order != Some(options.max_order as u64) {
        return Err(refused(format!(
            "'{}' is the record about {origin:?} to max_order {}, not about {:?} to {}",
            path.display(),
            json["max_order"],
            options.origin,
            options.max_order
        )));
    }
    let scf = ORDERS
        .iter()
        .enumerate()
        .take(options.max_order)
        .map(|(k, name)| {
            let order: OrderRecord = serde_json::from_value(json["scf"][name].clone())
                .map_err(|e| refused(format!("'{}': scf.{name}: {e}", path.display())))?;
            let want = components(k + 1).len();
            let lengths = [&order.electronic, &order.nuclear, &order.total].map(Vec::len);
            if lengths != [want; 3] {
                return Err(refused(format!(
                    "'{}': scf.{name} holds {lengths:?} components a part, not {want}",
                    path.display()
                )));
            }
            Ok(order)
        })
        .collect::<Result<_>>()?;
    Ok(Record { scf })
}

/// `moments`' record in `multipoles.json`: an object per order held, and
/// the traceless quadrupole from the second order on.
fn record_of(moments: &Moments) -> serde_json::Value {
    let mut record = json!({});
    for (k, name) in ORDERS.iter().enumerate().take(moments.max_order) {
        let order = k + 1;
        let labels: Vec<String> = components(order).into_iter().map(label).collect();
        record[name] = json!({
            "components": labels,
            "electronic": moments.electronic(order),
            "nuclear": moments.nuclear(order),
            "total": moments.total(order),
        });
    }
    if moments.max_order >= 2 {
        record["traceless_quadrupole"] = json!(traceless(moments.total(2)));
    }
    record
}

/// `multipoles.json` into `output` when the step writes, at its end
/// (`docs/step_files.md`, "Writing"). Nothing with `output` unset (a
/// test's).
///
/// # Errors
/// `InvalidConfig` with no `[multipoles]`; `Io`, naming the file that
/// cannot be written.
fn write_file(out: &MultipolesOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(MultipolesStep::NAME))
    else {
        return Ok(());
    };
    let options = table::<MultipolesStep, _>(config.multipoles.as_ref())?;
    let record = json!({
        "origin": options.origin,
        "max_order": options.max_order,
        "scf": record_of(&out.scf),
    });
    write_json(&dir.join(RECORD), &record)
}

/// `multipoles.json` (the module doc's "Its file").
impl Files for MultipolesStep {
    fn files(_: &Config, _: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(RECORD, Vec::new())])
    }
}

impl Report for MultipolesStep {
    const STEP: Self = MultipolesStep;

    /// A line an order: its components' totals, atomic units, about the
    /// origin.
    fn lines(out: &MultipolesOutput, shared: &Shared) -> Vec<String> {
        let origin = shared
            .config
            .multipoles
            .as_ref()
            .map_or([0.0; 3], |t| t.origin);
        let moments = &out.scf;
        (1..=moments.max_order)
            .map(|order| {
                let values: Vec<String> = components(order)
                    .into_iter()
                    .zip(moments.total(order))
                    .map(|(power, v)| format!("{} {v:.8}", label(power)))
                    .collect();
                format!(
                    "multipoles: {} about {origin:?} bohr, a.u.: {}",
                    ORDERS[order - 1],
                    values.join(", ")
                )
            })
            .collect()
    }
}
