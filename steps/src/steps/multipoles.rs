//! `multipoles` (`docs/derivatives.md`, "The property steps"), the
//! multipole moments of the run's method's density (`[multipoles]`): the
//! methods' unit structs each fill the one slot with an impl of their own
//! of [`Multipoles<M>`], with their own `Reads`, one to a file:
//!
//! - **`Multipoles<Scf>`** (`scf.rs`): the SCF's total density D,
//!   [`ScfOutput::d`](crate::ScfOutput::d), the two spins' sum for an
//!   open shell; it reads `scf` alone.
//! - **`Multipoles<Mp2>`** (`mp2.rs`): the MP2 relaxed density D + P_AO,
//!   `P_AO` the relaxed correction
//!   ([`Mp2ResponseOutput::p_ao`](crate::Mp2ResponseOutput::p_ao),
//!   `docs/mp2_gradient.md`, "The Z-vector"); it reads `scf` and
//!   `mp2_response`, so it plans the relaxed density's chain,
//!   `mp2_density`, `mp2_lagrangian` and `mp2_response`, beside the MP2
//!   energy alone too.
//!
//! A flat property reports the run's method, no more and no less
//! (`docs/step.md`, "The spelling"): each holds one record, its
//! method's density's. This module is private, so rustdoc publishes no
//! page for this header; the spec is on [`Multipoles`]' page.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's end
//! by default, under a temporary name then renamed, and read in place of
//! the work by its load, which writes the bytes it read:
//! `multipoles.json`, `origin` and `max_order`, which a load holds to the
//! config's, and the record of the method's density, keyed by the
//! method's name, `scf` or `mp2`: an object per order through
//! `max_order`, `dipole`, `quadrupole` and `octupole`, each with its
//! `components` (`"x"`, `"xy"`, `"xyz"`, …) and its `electronic`,
//! `nuclear` and `total` parts, one number a component, which a load
//! reads; and `traceless_quadrupole`, a report's. With `[multipoles]
//! moment_matrices` also `moment_matrices.npy`, the moment matrices,
//! `components × n_ao × n_ao` in C order, the components of each order
//! through `max_order` in turn, a report's: a load builds them again in
//! place of reading them.

use std::marker::PhantomData;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::flow::{Held, StepStreams, View, staging};
use fb_core_gpu::scope;
use fb_integrals_host::r_moment::{components, moment_into};
use fb_integrals_host::v_potential_en::point_charges;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::densities::Scf;
use crate::steps::{Entry, GPU0};

mod mp2;
pub(crate) mod options;
mod record;
mod scf;

use record::{ORDERS, RECORD, label, record, set_record};

/// The `multipoles` step of method `M` (`[multipoles]`), one impl a method,
/// runs after the method's density, on the host.
///
/// For each order k from 1 to `[multipoles] max_order` and each Cartesian
/// power `e` of it, in [`components`]`(k)`'s lexicographic order (x, y, z;
/// xx, xy, xz, yy, yz, zz; xxx, …, zzz), about the fixed origin O,
/// `[multipoles] origin` in bohr:
///
/// ```text
/// electronic_e = −Σ_μν D_μν ⟨μ| (r − O)^e |ν⟩
/// nuclear_e    =  Σ_A Z_A (R_A − O)^e
/// total_e      =  electronic_e + nuclear_e
/// ```
///
/// in atomic units (e bohr^k), raw Cartesian: the quadrupole is the plain
/// second moment, not its traceless form, and the octupole the third. D is
/// the method's density: the SCF's total density under `[scf]`
/// ([`ScfOutput::d`](crate::ScfOutput::d)), the two spins' sum for an
/// open shell, and the MP2 relaxed density `D + P_AO` under `[mp2]`
/// ([`Mp2ResponseOutput::p_ao`](crate::Mp2ResponseOutput::p_ao)), whose
/// read of `mp2_response` plans the relaxed density's chain. The
/// integrals are [`moment_into`]'s, one order at a time in the host pool,
/// and Z_A each nucleus's charge. The dipole of a neutral molecule is the
/// same about any origin; the higher moments are not, so the origin is
/// part of the record. `multipoles.json` also carries the total
/// quadrupole's traceless form, Buckingham's `Θ_ab = (3 Q_ab − δ_ab tr Q)
/// / 2`, as a report.
///
/// **What it holds.** On the host, each part's components through
/// `max_order`, 19 a part at the octupole. Its scratch: the largest order's
/// moment matrices, `n_ao²` a component, pinned, the host's one scratch
/// kind; under `[multipoles] moment_matrices` every order's on the heap
/// instead, its file's, and no scratch. No GPU, no lock.
#[derive(Clone, Copy)]
pub struct Multipoles<M>(pub PhantomData<M>);

/// The moments of the method's density ([`MultipolesOutput::moments`]).
pub struct MultipolesOutput {
    /// The method's name, its record's key in `multipoles.json`.
    method: &'static str,
    moments: Moments,
    /// Every order's moment matrices, `moment_matrices.npy`'s, under
    /// `[multipoles] moment_matrices`.
    matrices: Option<HeapBuf<f64>>,
    /// Whether `matrices` are built, by the work or after a load: the
    /// file is held then alone, so the generic load passes it by.
    built: bool,
}

impl MultipolesOutput {
    /// The moments of the method's density.
    #[must_use]
    pub fn moments(&self) -> &Moments {
        &self.moments
    }
}

/// One density's moments through `max_order`: each order's components, in
/// [`components`]' order, of each part.
pub struct Moments {
    max_order: usize,
    electronic: HeapBuf<f64>,
    nuclear: HeapBuf<f64>,
    total: HeapBuf<f64>,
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

/// Every method's `Output`, its record `method`'s: the three parts on the
/// heap, and the largest order's moment matrices in the pinned scratch,
/// or under `[multipoles] moment_matrices` every order's on the heap; a
/// load's record read for its refusals.
///
/// # Errors
/// `InvalidConfig`, loading, for a `multipoles.json` that is not the
/// record at the config's `origin` and `max_order`, or holds no record of
/// `method`.
fn output(shared: &Shared, budget: &Budget<'_>, method: &'static str) -> Result<MultipolesOutput> {
    let options = shared.options::<Multipoles<Scf>>();
    if options.load {
        record::check(shared, method)?;
    }
    let n2 = shared.dims.n_ao * shared.dims.n_ao;
    if !options.moment_matrices {
        let len = scratch_len(&shared.dims, options.max_order);
        budget.scratch(GPU0, Kind::Pinned, staging(len).0.bytes());
    }
    let len = held(options.max_order);
    Ok(MultipolesOutput {
        method,
        moments: Moments {
            max_order: options.max_order,
            electronic: budget.heap(len),
            nuclear: budget.heap(len),
            total: budget.heap(len),
        },
        matrices: (options.moment_matrices).then(|| budget.heap(len * n2)),
        built: false,
    })
}

/// Every method's load: `multipoles.json` by the generic load, then the
/// moment matrices `out` keeps built again, a report's the load does not
/// read.
///
/// # Errors
/// The generic load's.
fn load<S: Entry<Output = MultipolesOutput>>(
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
        let options = shared.options::<Multipoles<Scf>>();
        for order in 1..=options.max_order {
            let m = &mut matrices[at(order).start * n2..at(order).end * n2];
            (shared.host_pool()).install(|| moment_into(&shared.basis, options.origin, order, m));
        }
        out.built = true;
    }
    Ok(())
}

/// The moments of the density `d`, and with `p` of `d + p`, into
/// `out.moments`, the moment matrices built once an order.
fn compute(
    out: &mut MultipolesOutput,
    shared: &Shared,
    scratch: &Lease<'_>,
    d: &[f64],
    p: Option<&[f64]>,
) {
    let options = shared.options::<Multipoles<Scf>>();
    let _moments = scope!(info, "moments");
    let n2 = shared.dims.n_ao * shared.dims.n_ao;
    let MultipolesOutput {
        moments,
        matrices: kept,
        built,
        ..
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
            let electronic = match p {
                None => -d.iter().zip(m).map(|(d, m)| d * m).sum::<f64>(),
                Some(p) => -(d.iter().zip(p).zip(m))
                    .map(|((d, p), m)| (d + p) * m)
                    .sum::<f64>(),
            };
            moments.electronic[i] = electronic;
            moments.nuclear[i] = nuclear;
            moments.total[i] = electronic + nuclear;
        }
    }
    *built = keeps;
}

/// `multipoles.json`, and `moment_matrices.npy` under `[multipoles]
/// moment_matrices`, kept where built (the module doc's "Its file").
fn files_of(config: &Config, dims: &Dims) -> Vec<File<MultipolesOutput>> {
    let mut files = Vec::from([File::record(RECORD, record, set_record)]);
    let options = config.options::<Multipoles<Scf>>();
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

/// A line an order: its components' totals, atomic units, about the
/// origin, named by the method.
fn lines_of(out: &MultipolesOutput, shared: &Shared) -> Vec<String> {
    let origin = shared.options::<Multipoles<Scf>>().origin;
    let moments = &out.moments;
    (1..=moments.max_order)
        .map(|order| {
            let values: Vec<String> = components(order)
                .into_iter()
                .zip(moments.total(order))
                .map(|(power, v)| format!("{} {v:.8}", label(power)))
                .collect();
            format!(
                "multipoles: {} {} about {origin:?} bohr, a.u.: {}",
                out.method,
                ORDERS[order - 1],
                values.join(", ")
            )
        })
        .collect()
}
