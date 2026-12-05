//! `multipoles`, the multipole moments of the SCF's density, and beside
//! `calculation = "mp2_gradient"` of the MP2 relaxed density too
//! (`[multipoles]`). This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`MultipolesStep`]'s page and
//! [`Mp2MultipolesStep`]'s.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's end
//! by default, under a temporary name then renamed, and read in place of
//! the work by its load, which writes the bytes it read:
//! `multipoles.json`, `origin` and `max_order`, which a load holds to the
//! config's, and `scf`, the record of the SCF's density: an object per
//! order through `max_order`, `dipole`, `quadrupole` and `octupole`, each
//! with its `components` (`"x"`, `"xy"`, `"xyz"`, …) and its
//! `electronic`, `nuclear` and `total` parts, one number a component,
//! which a load reads; and `traceless_quadrupole`, a report's. Planned as
//! [`Mp2MultipolesStep`] the file holds `mp2` too, the MP2 relaxed
//! density's record in the same form, which its load reads as well.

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
use crate::steps::mp2_gradient::Mp2ResponseStep;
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
///
/// The plan holds it beside every calculation that runs the SCF but
/// `"mp2_gradient"`, which plans [`Mp2MultipolesStep`] in its place: the
/// same step, table, file and slot, reading the MP2 response as well.
#[derive(Clone, Copy)]
pub struct MultipolesStep;

/// `multipoles` beside `calculation = "mp2_gradient"`: [`MultipolesStep`]'s
/// moments of the SCF's density, and from the same moment matrices those
/// of the MP2 relaxed density ([`MultipolesOutput::mp2`]),
///
/// ```text
/// electronic_e = −Σ_μν (D + P_AO)_μν ⟨μ| (r − O)^e |ν⟩
/// ```
///
/// D the SCF's and `P_AO` the relaxed correction
/// ([`Mp2ResponseOutput::p_ao`](crate::Mp2ResponseOutput::p_ao),
/// `docs/mp2_gradient.md`, "The Z-vector"), the nuclear part the SCF
/// record's. It is `multipoles` by name, table, file and `Output`, and
/// differs from [`MultipolesStep`] in its reads alone, `scf` and
/// `mp2_response`: a step's reads are its type's
/// (`docs/programming_model.md`, "Steps on rustflow"), and
/// `calculation = "mp2"` plans no `mp2_response`, so the calculation picks
/// the type. What it holds is [`MultipolesStep`]'s and a second record's
/// three parts.
#[derive(Clone, Copy)]
pub struct Mp2MultipolesStep;

/// The moments of the SCF's density ([`MultipolesOutput::scf`]), and under
/// [`Mp2MultipolesStep`] of the MP2 relaxed density
/// ([`MultipolesOutput::mp2`]).
pub struct MultipolesOutput {
    scf: Moments,
    mp2: Option<Moments>,
}

impl MultipolesOutput {
    /// The moments of the SCF's total density.
    #[must_use]
    pub fn scf(&self) -> &Moments {
        &self.scf
    }

    /// The moments of the MP2 relaxed density, `D + P_AO`; `None` unless
    /// the plan holds [`Mp2MultipolesStep`].
    #[must_use]
    pub fn mp2(&self) -> Option<&Moments> {
        self.mp2.as_ref()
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
        output(shared, budget, false)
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
        if shared.loads(Self::NAME) {
            return load(out, shared);
        }
        let scf = view.read(ScfStep);
        compute(out, shared, scratch, scf.d(), None)
    }
}

impl Step<MainBus> for Mp2MultipolesStep {
    const NAME: &'static str = MultipolesStep::NAME;
    type Output = MultipolesOutput;
    type Reads = (ScfStep, Mp2ResponseStep);

    fn slot(bus: &MainBus) -> &Slot<MultipolesOutput> {
        &bus.multipoles
    }

    /// [`MultipolesStep`]'s, and the MP2 record's three parts on the heap.
    ///
    /// # Errors
    /// [`MultipolesStep`]'s, and, loading, for a `multipoles.json` with no
    /// `mp2` record of the same shape.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MultipolesOutput> {
        output(shared, budget, true)
    }

    /// The moments of the SCF's density and of the MP2 relaxed density from
    /// the same moment matrices, or, loading, the file in their place; then
    /// the file when it writes.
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
        if shared.loads(Self::NAME) {
            return load(out, shared);
        }
        let (scf, response) = (view.read(ScfStep), view.read(Mp2ResponseStep));
        compute(out, shared, scratch, scf.d(), Some(response.p_ao()))
    }
}

/// Either type's `Output`, the MP2 record's with `mp2`, and the largest
/// order's moment matrices in the pinned scratch; a load's record read
/// for its refusals.
///
/// # Errors
/// [`MultipolesStep::mem_budget`]'s.
fn output(shared: &Shared, budget: &Budget<'_>, mp2: bool) -> Result<MultipolesOutput> {
    let options = table::<MultipolesStep, _>(shared.config.multipoles.as_ref())?;
    if shared.config.loads(MultipolesStep::NAME) {
        read_record(shared, options, mp2)?;
    }
    let len = scratch_len(&shared.dims, options.max_order);
    budget.scratch(GPU0, Kind::Pinned, staging(len).0.bytes());
    Ok(MultipolesOutput {
        scf: Moments::new(budget, options.max_order),
        mp2: mp2.then(|| Moments::new(budget, options.max_order)),
    })
}

/// The file's records into `out`'s, then the file when the step writes.
///
/// # Errors
/// [`read_record`]'s; [`write_file`]'s.
fn load(out: &mut MultipolesOutput, shared: &Shared) -> Status {
    let options = table::<MultipolesStep, _>(shared.config.multipoles.as_ref())?;
    let record = read_record(shared, options, out.mp2.is_some())?;
    let pairs = [
        Some((&mut out.scf, record.scf)),
        out.mp2.as_mut().zip(record.mp2),
    ];
    for (moments, orders) in pairs.into_iter().flatten() {
        for (k, order) in orders.iter().enumerate() {
            let range = at(k + 1);
            moments.electronic[range.clone()].copy_from_slice(&order.electronic);
            moments.nuclear[range.clone()].copy_from_slice(&order.nuclear);
            moments.total[range].copy_from_slice(&order.total);
        }
    }
    write_file(out, shared)
}

/// The moments of the SCF's density `d` into `out.scf`, and with `p`, the
/// MP2 relaxed correction, those of `d + p` into `out.mp2` from the same
/// moment matrices, built once an order; then the file when the step
/// writes.
///
/// # Errors
/// `InvalidConfig` with no `[multipoles]`; [`write_file`]'s.
fn compute(
    out: &mut MultipolesOutput,
    shared: &Shared,
    scratch: &Lease<'_>,
    d: &[f64],
    p: Option<&[f64]>,
) -> Status {
    let options = table::<MultipolesStep, _>(shared.config.multipoles.as_ref())?;
    let _moments = scope!(info, "moments");
    let n2 = shared.dims.n_ao * shared.dims.n_ao;
    let len = scratch_len(&shared.dims, options.max_order);
    let mut matrices = scratch.pinned(GPU0, staging(len).1);
    let charges = point_charges(&shared.molecule);
    let origin = options.origin;
    for order in 1..=options.max_order {
        let powers = components(order);
        let matrices = &mut matrices[..powers.len() * n2];
        shared
            .host_pool()
            .install(|| moment_into(&shared.basis, origin, order, matrices));
        let range = at(order);
        for (c, power) in powers.iter().enumerate() {
            let m = &matrices[c * n2..(c + 1) * n2];
            let nuclear: f64 = charges
                .iter()
                .map(|q| {
                    let r = [0, 1, 2].map(|k| q.position[k] - origin[k]);
                    (0..3).fold(q.charge, |p, k| (0..power[k]).fold(p, |p, _| p * r[k]))
                })
                .sum();
            let i = range.start + c;
            let electronic = -d.iter().zip(m).map(|(d, m)| d * m).sum::<f64>();
            let scf = &mut out.scf;
            scf.electronic[i] = electronic;
            scf.nuclear[i] = nuclear;
            scf.total[i] = electronic + nuclear;
            if let Some((mp2, p)) = out.mp2.as_mut().zip(p) {
                let electronic = -(d.iter().zip(p).zip(m))
                    .map(|((d, p), m)| (d + p) * m)
                    .sum::<f64>();
                mp2.electronic[i] = electronic;
                mp2.nuclear[i] = nuclear;
                mp2.total[i] = electronic + nuclear;
            }
        }
    }
    write_file(out, shared)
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
/// `max_order` it holds to the config's: the SCF's record and, read for
/// [`Mp2MultipolesStep`], the MP2 one, an order each from the first.
struct Record {
    scf: Vec<OrderRecord>,
    mp2: Option<Vec<OrderRecord>>,
}

/// `multipoles.json` from `input`, read as [`Record`] at `options`'
/// origin and `max_order`, its `mp2` record with `mp2`.
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming
/// `[multipoles]` and the file, for one that does not parse as the record,
/// is taken about another origin or to another order, holds other than an
/// order's components a part, or, with `mp2`, has no `mp2` record.
fn read_record(shared: &Shared, options: &MultipolesTable, mp2: bool) -> Result<Record> {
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
    let orders = |part: &str| {
        ORDERS
            .iter()
            .enumerate()
            .take(options.max_order)
            .map(|(k, name)| {
                let order: OrderRecord = serde_json::from_value(json[part][name].clone())
                    .map_err(|e| refused(format!("'{}': {part}.{name}: {e}", path.display())))?;
                let want = components(k + 1).len();
                let lengths = [&order.electronic, &order.nuclear, &order.total].map(Vec::len);
                if lengths != [want; 3] {
                    return Err(refused(format!(
                        "'{}': {part}.{name} holds {lengths:?} components a part, not {want}",
                        path.display()
                    )));
                }
                Ok(order)
            })
            .collect::<Result<Vec<_>>>()
    };
    Ok(Record {
        scf: orders("scf")?,
        mp2: if mp2 { Some(orders("mp2")?) } else { None },
    })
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
    let mut record = json!({
        "origin": options.origin,
        "max_order": options.max_order,
        "scf": record_of(&out.scf),
    });
    if let Some(mp2) = &out.mp2 {
        record["mp2"] = record_of(mp2);
    }
    write_json(&dir.join(RECORD), &record)
}

/// `multipoles.json` (the module doc's "Its file").
impl Files for MultipolesStep {
    fn files(_: &Config, _: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(RECORD, Vec::new())])
    }
}

/// [`MultipolesStep`]'s file, the `mp2` record in it.
impl Files for Mp2MultipolesStep {
    fn files(config: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        MultipolesStep::files(config, dims)
    }
}

impl Report for MultipolesStep {
    const STEP: Self = MultipolesStep;

    /// A line an order and record: its components' totals, atomic units,
    /// about the origin, the MP2 record's after the SCF's. It reports for
    /// [`Mp2MultipolesStep`] too, whose `Output` is this one's.
    fn lines(out: &MultipolesOutput, shared: &Shared) -> Vec<String> {
        let origin = shared
            .config
            .multipoles
            .as_ref()
            .map_or([0.0; 3], |t| t.origin);
        let records = [
            Some(("scf", &out.scf)),
            out.mp2.as_ref().map(|m| ("mp2", m)),
        ];
        (records.into_iter().flatten())
            .flat_map(|(density, moments)| {
                (1..=moments.max_order).map(move |order| {
                    let values: Vec<String> = components(order)
                        .into_iter()
                        .zip(moments.total(order))
                        .map(|(power, v)| format!("{} {v:.8}", label(power)))
                        .collect();
                    format!(
                        "multipoles: {density} {} about {origin:?} bohr, a.u.: {}",
                        ORDERS[order - 1],
                        values.join(", ")
                    )
                })
            })
            .collect()
    }
}
