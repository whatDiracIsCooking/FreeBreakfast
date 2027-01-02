//! The initial guess: the superposition of atomic densities, read from the
//! compiled-in stamps (or computed, for a basis that carries none), on the
//! host into the step's pinned staging, and uploaded to gpu0. A host step:
//! no library, no lock.
//!
//! **From orbitals** (`[guess] type = "orbitals"`, `docs/step_files.md`,
//! "The guess's paths") it is a gpu0 step instead, under gpu0's lock: C is
//! read from `input`'s `orbitals.npy`, an earlier run's SCF orbitals, into
//! the same staging, uploaded to its device scratch, carried into this
//! run's overlap by the CASSCF start's Löwdin routine, so a file from a
//! nearby geometry seeds the SCF there (an MD step's from the last one's),
//! and D formed from it there by the SCF's own routine at this config's
//! occupations,
//! [`closed_density`] or, for an open shell, [`spin_densities`] in the
//! SCF's open-shell tenants. The `Output` is the same spinless D on gpu0,
//! which the SCF factors on its first pass as it does SAD's; an open
//! shell's adds C, which the SCF starts from instead, as a replay starts
//! from its own: the spinless D's even split loses the open shell, and the
//! water cation reseeded from its own orbitals took 12 builds through it,
//! 2 from C. Setup refuses it with no `input`, and with
//! `orbitals.npy` missing or not square.
//!
//! Its file is `guess.npy`, D square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"), declared as D's host copy, which the
//! SAD step keeps when it writes and the generic write writes from; from
//! orbitals, where D is formed on gpu0, as D there, which the generic
//! write downloads through the step's pinned staging when the step
//! writes, and only then. A load (`[guess] load = true`) reads it
//! into the staging the SAD density would fill and that copy, so the
//! upload is the one a run makes; a loaded step writes the bytes it read.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf, Kind, Lease, LockId, PinnedScratch};
use fb_core_gpu::flow::{
    Held, Placement, Slot, Step, StepStreams, View, WriteScratch, staging, upload,
};
use fb_io::sad::builtin_sad_density;
use fb_stamps::SadStampLookup;
use orbitals::{check_orbitals, orbitals_density, orbitals_layout};
use serde::Deserialize;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::registry::Table;
use crate::steps::overlap::OverlapStep;
use crate::steps::{Entry, GPU0, host_copy, read_file};

mod orbitals;

/// The step.
#[derive(Clone, Copy)]
pub struct GuessStep;

/// The `[guess]` table chooses the SCF's starting density.
///
/// It is the SAD density when the table or its `type` is absent, the density
/// of an earlier run's SCF orbitals under `type = "orbitals"`, or the density
/// a previous run wrote, its `guess.npy` read from `input` under `load`
/// (`docs/step_files.md`, "The guess's paths"). An external density is loaded
/// the same way, a float64 `.npy` named `guess.npy`, `n_ao × n_ao` in the
/// basis's spherical AO order; only its shape is checked (setup's refusals of
/// a load).
///
/// Setup refuses `load = true` beside a spelled `type`, `InvalidConfig`
/// at the table's line (`<file>:<line>: [guess] load = true beside type
/// ...`): a loaded guess is read, not built. The `from` key of old is
/// gone, refused as any unknown key is.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, GuessStep};
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [guess]\nload = true\n";
/// let config = Config::parse(text, Path::new("/data")).unwrap();
/// let guess = config.options::<GuessStep>();
/// assert!(guess.load && guess.r#type.is_none());
/// let from = text.replace("load = true", "from = \"run/d.npy\"");
/// assert!(Config::parse(&from, Path::new("/data")).is_err());
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuessTable {
    /// The guess built: `"sad"`, the superposition of atomic densities
    /// from the compiled-in stamps (or computed, for a basis that carries
    /// none), or `"orbitals"`, the density of `input`'s `orbitals.npy`, an
    /// earlier run's SCF orbitals, at this config's occupations. Absent,
    /// `"sad"`; refused beside `load = true`.
    pub r#type: Option<GuessType>,
    /// Whether the `guess` step reads `guess.npy` from the run's input
    /// instead of building its density. Default false.
    #[serde(default)]
    pub load: bool,
    /// Whether the `guess` step writes `guess.npy` at its end; absent, the
    /// step's default, true where `[guess]` is the request, in a run with
    /// no method table, else false ([`Config::writes`]). When it writes, the guess keeps a host copy
    /// of its density.
    pub write: Option<bool>,
}

/// `[guess] type`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuessType {
    /// `"sad"`: the superposition of atomic densities.
    #[default]
    Sad,
    /// `"orbitals"`: D formed on gpu0 by the SCF's own routine from
    /// `input`'s `orbitals.npy`, C's first `n_alpha` and `n_beta` columns
    /// at this config's occupations (`docs/step_files.md`, "The guess's
    /// paths"). Setup refuses it with no `input`, and with `orbitals.npy`
    /// missing or not `n_ao × n_ao`.
    Orbitals,
}

impl Table for GuessTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Refuse `load = true` beside a spelled `type`.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        if self.load && self.r#type.is_some() {
            return Err(Error::config(format!(
                "{}: [guess] load = true beside type: a loaded guess is read from guess.npy, \
                 not built",
                config.tables.at(GuessStep::TABLE).unwrap_or_default()
            )));
        }
        Ok(())
    }
}

/// The guess density D on gpu0, and an open shell's orbitals from
/// `orbitals.npy` beside it.
pub struct GuessOutput {
    d: DeviceBuf<f64>,
    d_host: Option<HeapBuf<f64>>,
    c: Option<DeviceBuf<f64>>,
}

impl GuessOutput {
    /// D, `n_ao × n_ao`.
    #[must_use]
    pub fn d(&self) -> &DeviceBuf<f64> {
        &self.d
    }

    /// D on the host, `n_ao × n_ao`, for a SAD or loaded guess that writes
    /// `guess.npy` (`[guess] write`); `None` for any other, a load that
    /// does not write and a guess from orbitals, whose write downloads D,
    /// among them.
    #[must_use]
    pub fn d_host(&self) -> Option<&[f64]> {
        self.d_host.as_deref()
    }

    /// C, `n_ao × n_ao`, for an open shell's guess from orbitals, which
    /// the SCF starts from; `None` for any other.
    pub(crate) fn c(&self) -> Option<&DeviceBuf<f64>> {
        self.c.as_ref()
    }
}

/// The file's name.
const FILE: &str = "guess.npy";

/// Whether the guess is formed from `input`'s orbitals, `[guess] type =
/// "orbitals"`.
fn from_orbitals(shared: &Shared) -> bool {
    shared.options::<GuessStep>().r#type == Some(GuessType::Orbitals)
}

/// The SAD density of the run's molecule, on the host, into `density`. A
/// stamp is taken only for a basis resolved by name.
fn sad_density(shared: &Shared, density: &mut [f64]) -> Status {
    let baked: Option<SadStampLookup> =
        (!shared.basis.name().is_empty()).then_some(builtin_sad_density);
    fb_stamps::sad_density_into(&shared.basis, shared.molecule.atoms(), baked, density)
}

impl Step<MainBus> for GuessStep {
    const NAME: &'static str = "guess";
    type Output = GuessOutput;
    type Reads = (OverlapStep,);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<GuessOutput> {
        &bus.guess
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GuessOutput> {
        let n = shared.dims.n_ao;
        let mut d_host = None;
        if from_orbitals(shared) {
            check_orbitals(shared, n)?;
            let l = orbitals_layout(&shared.dims, |k| shared.syevd_lwork(budget, k))?;
            budget.scratch(GPU0, Kind::Device, l.device_bytes);
            budget.scratch(GPU0, Kind::Pinned, l.pinned_bytes);
            files::declare_staging::<Self>(shared, budget);
            budget.locks([LockId::Gpu(GPU0)]);
        } else {
            d_host = host_copy::<Self>(shared, budget, n * n);
            budget.scratch(GPU0, Kind::Pinned, staging(n * n).0.bytes());
        }
        let open = shared.dims.n_alpha > shared.dims.n_beta;
        Ok(GuessOutput {
            d: budget.device(GPU0, n * n),
            d_host,
            c: (from_orbitals(shared) && open).then(|| budget.device(GPU0, n * n)),
        })
    }

    fn compute(
        out: &mut GuessOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let n = shared.dims.n_ao;
        if from_orbitals(shared) {
            if streams.gpus().is_empty() {
                return Err(Error::config(
                    "[guess] type = \"orbitals\" forms D on a device",
                ));
            }
            let overlap = view.read(OverlapStep);
            return orbitals_density(out, (shared, overlap.s()), held, scratch);
        }
        let mut staged = scratch.pinned(GPU0, staging(n * n).1);
        sad_density(shared, &mut staged)?;
        upload_d(out, streams, staged)
    }

    /// `guess.npy` read into the staging the SAD density fills, and
    /// uploaded; `[guess] load` beside a `type` is refused at setup.
    fn load(
        out: &mut GuessOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let mut staged = scratch.pinned(GPU0, staging(n * n).1);
        read_file::<Self>(shared, FILE, &[n, n], &mut staged)?;
        upload_d(out, streams, staged)
    }

    fn write(
        out: &GuessOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// D in `staged` copied into the host copy, when the step keeps one, and
/// uploaded to gpu0.
///
/// # Errors
/// [`upload`]'s.
fn upload_d(
    out: &mut GuessOutput,
    streams: &StepStreams,
    staged: PinnedScratch<'_, f64>,
) -> Status {
    if let Some(host) = out.d_host.as_mut() {
        let len = host.len();
        host.copy_from_slice(&staged[..len]);
    }
    upload(streams, std::slice::from_mut(&mut out.d), staged)
}

/// `guess.npy`, from D's host copy, or from orbitals D on gpu0.
impl Entry for GuessStep {
    type Options = GuessTable;
    fn files(config: &Config, dims: &Dims) -> Vec<File<GuessOutput>> {
        let shape = Vec::from([dims.n_ao, dims.n_ao]);
        if config.options::<Self>().r#type == Some(GuessType::Orbitals) {
            return Vec::from([File::<GuessOutput>::device(
                FILE,
                shape,
                |o| std::slice::from_ref(&o.d),
                |o| std::slice::from_mut(&mut o.d),
            )]);
        }
        Vec::from([File::<GuessOutput>::host(
            FILE,
            shape,
            false,
            (
                |o| o.d_host().unwrap_or_default(),
                |o| o.d_host.as_deref_mut().unwrap_or_default(),
            ),
        )])
    }
}
