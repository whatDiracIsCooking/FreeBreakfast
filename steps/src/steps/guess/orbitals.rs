//! The guess from orbitals (`[guess] type = "orbitals"`,
//! `docs/step_files.md`, "The guess's paths"): `input`'s `orbitals.npy`
//! read and uploaded, carried into this run's overlap by the CASSCF
//! start's routine ([`Carry`]), and D formed from it by the SCF's. In a
//! module of its own beside the step, which would pass its length's cap
//! with it.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::DeviceSlice;
use fb_core_gpu::flow::Held;
use fb_scf::{Open, OpenSpans, closed_density, spin_densities};

use super::{GuessOutput, GuessStep};
use crate::bus::{Dims, Shared};
use crate::steps::carry::Carry;
use crate::steps::scf::ORBITALS;
use crate::steps::{GPU0, check_file, read_file};

/// The orbitals path's tenants, one layout for `mem_budget`'s declaration
/// and `compute`'s carving: C's pinned source and its device copy, its
/// carry into this run's overlap over the doubly occupied, the singly
/// occupied and the virtual orbitals, and an open shell's tenants of the
/// SCF's layout, of which [`spin_densities`] reads its spin densities'
/// two.
pub(super) struct OrbitalsLayout {
    h_c: Span<f64>,
    c: Span<f64>,
    carry: Carry,
    open: Option<OpenSpans>,
    pub(super) device_bytes: usize,
    pub(super) pinned_bytes: usize,
}

/// [`OrbitalsLayout`] at `dims`; `lwork` is syevd's work at an order on
/// gpu0.
///
/// # Errors
/// `lwork`'s.
pub(super) fn orbitals_layout(
    dims: &Dims,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<OrbitalsLayout> {
    let (n, n_open) = (dims.n_ao, dims.n_alpha - dims.n_beta);
    let n2 = n * n;
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    let (h_c, c) = (pin.span(n2), dev.span(n2));
    let carry = Carry::new((&mut dev, &mut pin), (n, dims.n_beta, n_open), lwork)?;
    let open = (n_open > 0).then(|| OpenSpans::new(&mut dev, n, n_open));
    Ok(OrbitalsLayout {
        h_c,
        c,
        carry,
        open,
        device_bytes: dev.bytes(),
        pinned_bytes: pin.bytes(),
    })
}

/// Setup's refusals of `[guess] type = "orbitals"`, each `InvalidConfig`
/// naming the table and its key: no `input`, `orbitals.npy` missing from
/// it, and an array not `n × n`, read from its header alone.
///
/// # Errors
/// Those refusals.
pub(super) fn check_orbitals(shared: &Shared, n: usize) -> Result<()> {
    let refused = |why: String| Error::config(format!("[guess] type = \"orbitals\": {why}"));
    let Some(input) = &shared.config.input else {
        return Err(refused(format!(
            "no input is set, the directory {ORBITALS} is read from"
        )));
    };
    check_file(input, ORBITALS, &[n, n], refused)
}

/// D from `input`'s orbitals into `out` on gpu0 (`docs/step_files.md`,
/// "The guess's paths"): C read into its pinned source, uploaded, carried
/// into the overlap `s` (and, for an open shell, copied into `out`'s),
/// and D formed by the SCF's routine at the config's occupations.
///
/// # Errors
/// The read's, the carry's ([`Carrier::run`](crate::steps::carry::Carrier::run)) or an enqueue's failure.
pub(super) fn orbitals_density(
    out: &mut GuessOutput,
    (shared, s): (&Shared, &impl DeviceSlice<f64>),
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let dims = &shared.dims;
    let n = dims.n_ao;
    let gpu = held.gpu(GPU0);
    let l = orbitals_layout(dims, |k| gpu.syevd_lwork(k))?;
    let mut h_c = scratch.pinned(GPU0, l.h_c);
    read_file::<GuessStep>(shared, ORBITALS, &[n, n], &mut h_c)?;
    let mut c = scratch.device(GPU0, l.c);
    // C's copy is dropped: its host end is a tenant of the lease, and the
    // carry after it is on the same stream.
    drop(gpu.stream().upload(&mut c, h_c)?);
    l.carry.carve(scratch).run(gpu, s, &mut c)?;
    // An open shell's C, kept for the SCF.
    if let Some(keep) = out.c.as_mut() {
        gpu.stream().copy_device(keep, &c)?;
    }
    match l.open {
        Some(spans) => {
            let mut o = Open::carve(gpu, scratch, spans, n)?;
            let occ = fb_scf::Occupations {
                n,
                alpha: dims.n_alpha,
                beta: dims.n_beta,
            };
            spin_densities(gpu, occ, &c, &mut o, &mut out.d)
        }
        None => closed_density(gpu, n, dims.n_beta, &c, &mut out.d),
    }
}
