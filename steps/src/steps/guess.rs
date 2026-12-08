//! The initial guess: the superposition of atomic densities, read from the
//! compiled-in stamps (or computed, for a basis that carries none), on the
//! host into the step's pinned staging, and uploaded to gpu0. A host step:
//! no library, no lock.
//!
//! **From orbitals** (`[guess] type = "orbitals"`, `docs/step_files.md`,
//! "The guess's paths") it is a gpu0 step instead, under gpu0's lock: C is
//! read from `input`'s `orbitals.npy`, an earlier run's SCF orbitals, into
//! the same staging, uploaded to its device scratch, and D formed from it
//! there by the SCF's own routine at this config's occupations,
//! [`closed_density`] or, for an open shell, [`spin_densities`] in the
//! SCF's open-shell tenants. The `Output` is the same spinless D on gpu0,
//! which the SCF factors on its first pass as it does SAD's; an open
//! shell's adds C, which the SCF starts from instead, as a replay starts
//! from its own: the spinless D's even split loses the open shell, and the
//! water cation reseeded from its own orbitals took 12 builds through it,
//! 2 from C (#2264). Setup refuses it with no `input`, and with
//! `orbitals.npy` missing or not square.
//!
//! Its file is `guess.npy`, D square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"), declared as D's host copy, which the
//! step keeps when it writes and the generic write writes from (from
//! orbitals, D downloaded into it by `compute`, the one download a
//! `compute` makes for a file). A load (`[guess] load = true`) reads it
//! into the staging the SAD density would fill and that copy, so the
//! upload is the one a run makes; a loaded step writes the bytes it read.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Budget, DeviceBuf, HeapSlab, Kind, Layout, Lease, LockId, PinnedScratch, Span, staging,
};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, upload};
use fb_io::sad::builtin_sad_density;
use fb_scf::{Open, OpenSpans, closed_density, spin_densities};
use fb_stamps::SadStampLookup;
use serde::Deserialize;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::registry::Table;
use crate::steps::scf::ORBITALS;
use crate::steps::{Entry, GPU0, check_file, host_copy, read_file};

/// The step.
#[derive(Clone, Copy)]
pub struct GuessStep;

/// `[guess]`: the SCF's starting density, the SAD density when the
/// table or its `type` is absent, the density of an earlier run's SCF
/// orbitals under `type = "orbitals"`, or the density a previous run wrote, its
/// `guess.npy` read from `input` under `load` (`docs/step_files.md`, "The
/// guess's paths"). An external density is loaded the same way, a float64
/// `.npy` named `guess.npy`, `n_ao × n_ao` in the basis's spherical AO
/// order; only its shape is checked (setup's refusals of a load).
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
    /// step's default, true under `calculation = "guess"`, else false
    /// ([`Config::writes`]). When it writes, the guess keeps a host copy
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
    d_host: Option<HeapSlab<f64>>,
    c: Option<DeviceBuf<f64>>,
}

impl GuessOutput {
    /// D, `n_ao × n_ao`.
    #[must_use]
    pub fn d(&self) -> &DeviceBuf<f64> {
        &self.d
    }

    /// D on the host, `n_ao × n_ao`, for a guess that writes
    /// `guess.npy` (`[guess] write`); `None` for any other, a load that
    /// does not write among them.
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

/// The orbitals path's tenants, one layout for `mem_budget`'s declaration
/// and `run`'s carving: C's pinned source and its device copy, D's pinned
/// host end when the step keeps a host copy (`with_host`), and an open
/// shell's tenants of the SCF's layout, of which [`spin_densities`] reads
/// its spin densities' two.
struct OrbitalsLayout {
    h_c: Span<f64>,
    h_d: Option<Span<f64>>,
    c: Span<f64>,
    open: Option<OpenSpans>,
    device_bytes: usize,
    pinned_bytes: usize,
}

/// [`OrbitalsLayout`] at `dims`.
fn orbitals_layout(dims: &Dims, with_host: bool) -> OrbitalsLayout {
    let n2 = dims.n_ao * dims.n_ao;
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    let (h_c, c) = (pin.span(n2), dev.span(n2));
    let h_d = with_host.then(|| pin.span(n2));
    let open = (dims.n_alpha > dims.n_beta).then(|| {
        let h_identity = pin.span(n2);
        OpenSpans::new(&mut dev, h_identity, dims.n_ao, dims.n_alpha - dims.n_beta)
    });
    OrbitalsLayout {
        h_c,
        h_d,
        c,
        open,
        device_bytes: dev.bytes(),
        pinned_bytes: pin.bytes(),
    }
}

/// Setup's refusals of `[guess] type = "orbitals"`, each `InvalidConfig`
/// naming the table and its key: no `input`, `orbitals.npy` missing from
/// it, and an array not `n × n`, read from its header alone.
///
/// # Errors
/// Those refusals.
fn check_orbitals(shared: &Shared, n: usize) -> Result<()> {
    let refused = |why: String| Error::config(format!("[guess] type = \"orbitals\": {why}"));
    let Some(input) = &shared.config.input else {
        return Err(refused(format!(
            "no input is set, the directory {ORBITALS} is read from"
        )));
    };
    check_file(input, ORBITALS, &[n, n], refused)
}

/// D from `input`'s orbitals into `out` on gpu0 (`docs/step_files.md`,
/// "The guess's paths"): C read into its pinned source and uploaded (and,
/// for an open shell, copied into `out`'s), D formed by the SCF's routine
/// at the config's occupations, and with a host copy D downloaded into
/// it, read after the step's last enqueue.
///
/// # Errors
/// The read's, an enqueue's or the sync's failure.
fn orbitals_density(
    out: &mut GuessOutput,
    shared: &Shared,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let dims = &shared.dims;
    let n = dims.n_ao;
    let l = orbitals_layout(dims, out.d_host.is_some());
    let mut h_c = scratch.pinned(GPU0, l.h_c);
    read_file::<GuessStep>(shared, ORBITALS, &[n, n], &mut h_c)?;
    let mut c = scratch.device(GPU0, l.c);
    let gpu = held.gpu(GPU0);
    // C's copy is dropped: its host end is a tenant of the lease, and D's
    // product after it is on the same stream.
    drop(gpu.stream().upload(&mut c, h_c)?);
    // An open shell's C, kept for the SCF.
    if let Some(keep) = out.c.as_mut() {
        gpu.stream().copy_device(keep, &c)?;
    }
    match l.open {
        Some(spans) => {
            let mut o = Open::carve(gpu, scratch, spans, n)?;
            let occ = (dims.n_alpha, dims.n_beta);
            spin_densities(gpu, n, occ, &c, &mut o, &mut out.d)
        }
        None => closed_density(gpu, n, dims.n_beta, &c, &mut out.d),
    }?;
    let (Some(host), Some(h_d)) = (out.d_host.as_mut(), l.h_d) else {
        return Ok(());
    };
    let read = gpu.stream().download(scratch.pinned(GPU0, h_d), &out.d)?;
    #[allow(
        clippy::disallowed_methods,
        reason = "a guess formed from orbitals reads its D on the host for guess.npy after the step's last enqueue (docs/gpu_layer.md, \"The runtime\")"
    )]
    let h_d = read.sync()?;
    host.copy_from_slice(&h_d[..n * n]);
    Ok(())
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
    type Reads = ();
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<GuessOutput> {
        &bus.guess
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GuessOutput> {
        let n = shared.dims.n_ao;
        let d_host = host_copy::<Self>(shared, budget, n * n);
        if from_orbitals(shared) {
            check_orbitals(shared, n)?;
            let l = orbitals_layout(&shared.dims, d_host.is_some());
            budget.scratch(GPU0, Kind::Device, l.device_bytes);
            budget.scratch(GPU0, Kind::Pinned, l.pinned_bytes);
            budget.locks([LockId::Gpu(GPU0)]);
        } else {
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
            return orbitals_density(out, shared, held, scratch);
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
        scratch: &Lease<'_>,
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

/// `guess.npy`, from D's host copy.
impl Entry for GuessStep {
    type Options = GuessTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<GuessOutput>> {
        let shape = Vec::from([dims.n_ao, dims.n_ao]);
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
