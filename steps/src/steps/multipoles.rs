//! `multipoles`, the multipole moments of the SCF's density
//! (`[multipoles]`), and what the step of the MP2 relaxed density's
//! moments, `mp2/multipoles.rs`, shares with it. This module is private,
//! so rustdoc publishes no page for this header; the spec is on
//! [`MultipolesStep`]'s page.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's end
//! by default, under a temporary name then renamed, and read in place of
//! the work by its load, which writes the bytes it read:
//! `multipoles.json`, `origin` and `max_order`, which a load holds to the
//! config's, and `scf`, the record of the SCF's density: an object per
//! order through `max_order`, `dipole`, `quadrupole` and `octupole`, each
//! with its `components` (`"x"`, `"xy"`, `"xyz"`, …) and its
//! `electronic`, `nuclear` and `total` parts, one number a component,
//! which a load reads; and `traceless_quadrupole`, a report's. With
//! `[multipoles] moment_matrices` also `moment_matrices.npy`, the moment
//! matrices, `components × n_ao × n_ao` in C order, the components of
//! each order through `max_order` in turn, a report's: a load builds them
//! again in place of reading them.

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease, staging};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::r_moment::{components, moment_into};
use fb_integrals_host::v_potential_en::point_charges;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, StepKind};

pub mod options;
mod record;

use record::{ORDERS, RECORD, label, record, set_record};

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
/// kind; under `[multipoles] moment_matrices` every order's on the heap
/// instead, its file's, and no scratch. No GPU, no lock.
///
/// The plan holds it beside every calculation that runs the SCF but
/// `"mp2_gradient"`, which plans [`Mp2MultipolesStep`](crate::Mp2MultipolesStep) in its place: the
/// same step, table, file and slot, reading the MP2 response as well.
#[derive(Clone, Copy)]
pub struct MultipolesStep;

/// The moments of the SCF's density ([`MultipolesOutput::scf`]), and under
/// [`Mp2MultipolesStep`](crate::Mp2MultipolesStep) of the MP2 relaxed density
/// ([`MultipolesOutput::mp2`]).
pub struct MultipolesOutput {
    scf: Moments,
    mp2: Option<Moments>,
    /// Every order's moment matrices, `moment_matrices.npy`'s, under
    /// `[multipoles] moment_matrices`.
    matrices: Option<HeapSlab<f64>>,
    /// Whether `matrices` are built, by the work or after a load: the
    /// file is held then alone, so the generic load passes it by.
    built: bool,
}

impl MultipolesOutput {
    /// The moments of the SCF's total density.
    #[must_use]
    pub fn scf(&self) -> &Moments {
        &self.scf
    }

    /// The moments of the MP2 relaxed density, `D + P_AO`; `None` unless
    /// the plan holds [`Mp2MultipolesStep`](crate::Mp2MultipolesStep).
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

/// The moment matrices of `max_order`'s components, `n_ao²` each: the
/// step's scratch.
fn scratch_len(dims: &Dims, max_order: usize) -> usize {
    dims.n_ao * dims.n_ao * components(max_order).len()
}

impl Step<MainBus> for MultipolesStep {
    const NAME: &'static str = "multipoles";
    type Output = MultipolesOutput;
    type Reads = (ScfStep,);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<MultipolesOutput> {
        &bus.multipoles
    }

    /// The three parts on the heap, and the largest order's moment
    /// matrices in the pinned scratch.
    ///
    /// # Errors
    /// `InvalidConfig`, loading, for a `multipoles.json` that is not the
    /// record at the config's `origin` and `max_order`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MultipolesOutput> {
        output(shared, budget, false)
    }

    /// The moments of the SCF's density.
    fn compute(
        out: &mut MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let scf = view.read(ScfStep);
        compute(out, shared, scratch, scf.d(), None);
        Ok(())
    }

    /// `multipoles.json` in place of the work: the generic load's; then
    /// the kept moment matrices built again on the host.
    fn load(
        out: &mut MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        load(out, view, held, streams, scratch)
    }

    fn write(
        out: &MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Either type's `Output`, the MP2 record's with `mp2`, and the largest
/// order's moment matrices in the pinned scratch, or under
/// `[multipoles] moment_matrices` every order's on the heap; a load's
/// record read for its refusals.
///
/// # Errors
/// [`MultipolesStep::mem_budget`]'s.
pub(super) fn output(shared: &Shared, budget: &Budget<'_>, mp2: bool) -> Result<MultipolesOutput> {
    let options = shared.options::<MultipolesStep>();
    if options.load {
        record::check(shared, mp2)?;
    }
    let n2 = shared.dims.n_ao * shared.dims.n_ao;
    if !options.moment_matrices {
        let len = scratch_len(&shared.dims, options.max_order);
        budget.scratch(GPU0, Kind::Pinned, staging(len).0.bytes());
    }
    Ok(MultipolesOutput {
        scf: Moments::new(budget, options.max_order),
        mp2: mp2.then(|| Moments::new(budget, options.max_order)),
        matrices: (options.moment_matrices).then(|| budget.heap(held(options.max_order) * n2)),
        built: false,
    })
}

/// Either type's load: `multipoles.json` by the generic load, then the
/// moment matrices `out` keeps built again, a report's the load does not
/// read.
///
/// # Errors
/// The generic load's.
pub(super) fn load<S: Entry<Output = MultipolesOutput>>(
    out: &mut MultipolesOutput,
    view: &View<'_, MainBus, S>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    files::load(out, view, held, streams, scratch)?;
    let shared = view.shared();
    let n2 = shared.dims.n_ao * shared.dims.n_ao;
    if let Some(matrices) = &mut out.matrices {
        let options = shared.options::<MultipolesStep>();
        for order in 1..=options.max_order {
            let m = &mut matrices[at(order).start * n2..at(order).end * n2];
            (shared.host_pool()).install(|| moment_into(&shared.basis, options.origin, order, m));
        }
        out.built = true;
    }
    Ok(())
}

/// The moments of the SCF's density `d` into `out.scf`, and with `p`, the
/// MP2 relaxed correction, those of `d + p` into `out.mp2` from the same
/// moment matrices, built once an order.
pub(super) fn compute(
    out: &mut MultipolesOutput,
    shared: &Shared,
    scratch: &Lease<'_>,
    d: &[f64],
    p: Option<&[f64]>,
) {
    let options = shared.options::<MultipolesStep>();
    let _moments = scope!(info, "moments");
    let n2 = shared.dims.n_ao * shared.dims.n_ao;
    let MultipolesOutput {
        scf,
        mp2,
        matrices: kept,
        built,
    } = out;
    // Every order's matrices kept for the file, else each in turn in the
    // scratch.
    let mut pinned;
    let (all, keeps) = if let Some(kept) = kept {
        (&mut kept[..], true)
    } else {
        let len = scratch_len(&shared.dims, options.max_order);
        pinned = scratch.pinned(GPU0, staging(len).1);
        (&mut pinned[..], false)
    };
    let charges = point_charges(&shared.molecule);
    let origin = options.origin;
    for order in 1..=options.max_order {
        let powers = components(order);
        let start = if keeps { at(order).start * n2 } else { 0 };
        let matrices = &mut all[start..start + powers.len() * n2];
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
            scf.electronic[i] = electronic;
            scf.nuclear[i] = nuclear;
            scf.total[i] = electronic + nuclear;
            if let Some((mp2, p)) = mp2.as_mut().zip(p) {
                let electronic = -(d.iter().zip(p).zip(m))
                    .map(|((d, p), m)| (d + p) * m)
                    .sum::<f64>();
                mp2.electronic[i] = electronic;
                mp2.nuclear[i] = nuclear;
                mp2.total[i] = electronic + nuclear;
            }
        }
    }
    *built = keeps;
}

/// `multipoles.json`, and `moment_matrices.npy` under `[multipoles]
/// moment_matrices`, kept where built (the module doc's "Its file").
impl Entry for MultipolesStep {
    type Options = options::MultipolesTable;
    const KIND: StepKind = StepKind::Property;

    fn files(config: &Config, dims: &Dims) -> Vec<File<MultipolesOutput>> {
        let mut files = Vec::from([File::record(RECORD, record, set_record)]);
        let options = config.options::<MultipolesStep>();
        if options.moment_matrices {
            let shape = Vec::from([held(options.max_order), dims.n_ao, dims.n_ao]);
            let arrays: files::HostArray<MultipolesOutput> = (
                |o| o.matrices.as_deref().unwrap_or_default(),
                |o| o.matrices.as_deref_mut().unwrap_or_default(),
            );
            files.push(File::host("moment_matrices.npy", shape, true, arrays).kept(|o| o.built));
        }
        files
    }

    /// A line an order and record: its components' totals, atomic units,
    /// about the origin, the MP2 record's after the SCF's. It reports for
    /// [`Mp2MultipolesStep`](crate::Mp2MultipolesStep) too, whose `Output` is this one's.
    fn lines(out: &MultipolesOutput, shared: &Shared) -> Vec<String> {
        let origin = shared.options::<MultipolesStep>().origin;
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
