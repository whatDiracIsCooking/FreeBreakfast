//! `[rasci] transition_dipoles` (`docs/rasscf.md`, "Transition dipoles"):
//! its refusals, what the step holds for it, and the wiring of
//! [`fb_mcscf::transition_dipoles`] over the input's `[rasscf]` run, in a
//! module of its own beside the steps' shared body.

use std::fmt;
use std::path::Path;

use fb_core::constants::EV_PER_HARTREE;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Layout, Lease, Span};
use fb_core_gpu::device::{GpuResources, Part, part};
use fb_core_gpu::scope;
use fb_integrals_host::r_moment::moment_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::ras;
use fb_mcscf::transition_dipoles::{PER_PAIR, Spaces, Spans};
use serde::Serialize;

use super::body::Strings;
use super::options::{CasciStart, Limits};
use crate::bus::{Config, Shared};
use crate::steps::casscf::rasscf::{CI, RECORD};
use crate::steps::casscf::record::own_orbitals;
use crate::steps::selection::Space;
use crate::steps::{GPU0, check_file, read_file_in};

/// The key as its refusals name it.
pub(super) const KEY: &str = "transition_dipoles = true";

/// The dipoles of a `[rasci]`'s roots I from the roots J of the `[rasscf]`
/// run in `input`.
pub(super) struct Dipoles {
    spaces: Spaces,
    /// The roots J, and their energies, hartree.
    states: usize,
    from: HeapBuf<f64>,
    /// [`fb_mcscf::transition_dipoles::Tenants::run`]'s rows.
    pairs: HeapBuf<f64>,
}

/// A pair of `rasci.json`'s `transition_dipoles`, atomic units but for the
/// energy's second spelling.
#[derive(Serialize)]
pub(super) struct Stick {
    /// J, a root of the input's `[rasscf]` run, and I, one of this.
    from: usize,
    to: usize,
    /// E_I − E_J.
    excitation_energy: f64,
    excitation_energy_ev: f64,
    /// ⟨J|I⟩.
    overlap: f64,
    /// ⟨J|μ|I⟩: x, y and z.
    dipole: [f64; 3],
    /// f = ⅔ (E_I − E_J) |μ|².
    oscillator_strength: f64,
}

impl fmt::Display for Stick {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [x, y, z] = self.dipole;
        write!(
            f,
            "dipole {} -> {}: {:.6} eV, <J|I> = {:.3e}, mu = [{x:.8}, {y:.8}, {z:.8}] a.u., f = \
             {:.6e}",
            self.from, self.to, self.excitation_energy_ev, self.overlap, self.oscillator_strength
        )
    }
}

/// The spec and the root energies of the `[rasscf]` run in `input`, held
/// to this run's orbitals for the key `key`.
///
/// # Errors
/// [`own_orbitals`]'s; [`Limits::spec`]'s for a record no run writes, and
/// one of no restricted space, `InvalidConfig` naming the key.
fn partner(
    key: &str,
    input: &Path,
    (space, spec): (&Space, &ras::Spec),
) -> Result<(ras::Spec, Vec<f64>)> {
    let path = input.join(RECORD);
    let record = own_orbitals(key, &path, space, Some(Limits::of(spec)))?;
    let refused = |why: &str| Error::config(format!("{key}: '{}' {why}", path.display()));
    let limits = (record.limits).ok_or_else(|| refused("is over no restricted space"))?;
    let from = (limits.spec(space.electrons)).map_err(|e| refused(&e.message))?;
    Ok((from, record.energies))
}

/// The refusals of `transition_dipoles = true`, named `key` at the table's
/// line, over this run's space and spec: `start` other than `"input"`, and
/// the input's `rasscf.json` or `rasscf_ci.npy` missing, of another shape,
/// or over another `ras`, `nelecas`, core or `active`.
///
/// # Errors
/// Those refusals, `InvalidConfig`.
pub(super) fn check(
    key: &str,
    start: CasciStart,
    config: &Config,
    (space, spec): (&Space, &ras::Spec),
) -> Status {
    let refused = |why: String| Error::config(format!("{key}: {why}"));
    let Some(input) = config.input.as_ref().filter(|_| start == CasciStart::Input) else {
        return Err(refused(
            "needs start = \"input\", the [rasscf] run whose roots the dipoles are from".to_owned(),
        ));
    };
    check_file(input, RECORD, &[], refused)?;
    let (from, energies) = partner(key, input, (space, spec))?;
    let (dim, _) = Spaces::new(&from, spec)?.dimensions();
    check_file(input, CI, &[dim, energies.len()], refused)
}

impl Dipoles {
    /// What the step holds for `roots` states I over `space` at `spec`, the
    /// input's record read.
    ///
    /// # Errors
    /// [`check`]'s, which setup makes first.
    pub(super) fn new(
        input: &Path,
        budget: &Budget<'_>,
        (space, spec): (&Space, &ras::Spec),
        roots: usize,
    ) -> Result<Dipoles> {
        let (from, energies) = partner(&format!("[rasci] {KEY}"), input, (space, spec))?;
        let states = energies.len();
        Ok(Dipoles {
            spaces: Spaces::new(&from, spec)?,
            states,
            from: budget.heap(states),
            pairs: budget.heap(PER_PAIR * states * roots),
        })
    }

    /// Each pair, J major, `energies` the roots I's.
    pub(super) fn sticks<'a>(&'a self, energies: &'a [f64]) -> impl Iterator<Item = Stick> + 'a {
        let pairs = self.pairs.as_chunks::<PER_PAIR>().0.iter();
        pairs.enumerate().map(|(k, pair)| {
            let (from, to) = (k / energies.len(), k % energies.len());
            let excitation_energy = energies[to] - self.from[from];
            let dipole = [pair[1], pair[2], pair[3]];
            let square: f64 = dipole.iter().map(|x| x * x).sum();
            Stick {
                from,
                to,
                excitation_energy,
                excitation_energy_ev: excitation_energy * EV_PER_HARTREE,
                overlap: pair[0],
                dipole,
                oscillator_strength: 2.0 / 3.0 * excitation_energy * square,
            }
        })
    }
}

/// The dipoles' tenants of the step's scratch: the input's CI vectors, the
/// position's matrices and the strings, each with its staging, then the
/// body's.
pub(super) struct Tenants {
    ci: (Span<f64>, Span<f64>),
    r: (Span<f64>, Span<f64>),
    strings: Strings,
    body: Spans,
}

impl Tenants {
    /// The tenants after what `device` and `pinned` hold, at `n_ao` AOs for
    /// `roots` states I over `space`.
    pub(super) fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dipoles: &Dipoles,
        (n_ao, space): (usize, &Space),
        roots: usize,
    ) -> Tenants {
        let spaces = &dipoles.spaces;
        let (na, nb) = space.electrons;
        let mut both = |len| (device.span(len), pinned.span(len));
        let ci = both(spaces.dimensions().0 * dipoles.states);
        let r = both(3 * n_ao * n_ao);
        let strings = Strings::new(device, pinned, spaces.sets(), na != nb);
        let shape = (n_ao, space.n_core);
        let body = Spans::new(device, pinned, spaces, shape, (dipoles.states, roots));
        Tenants {
            ci,
            r,
            strings,
            body,
        }
    }

    /// The dipoles into `dipoles`, from the input's `rasscf_ci.npy`, whose
    /// record's energies it reads again, to `vectors`, this run's roots
    /// over the space and spec `over`, at the core and active orbitals `c`.
    /// r is about the centre of nuclear charge.
    ///
    /// # Errors
    /// The files' reads and [`partner`]'s, a record of another count of
    /// roots than at setup, and [`fb_mcscf::transition_dipoles::Tenants::run`]'s.
    pub(super) fn run(
        self,
        shared: &Shared,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        (dipoles, over): (&mut Dipoles, (&Space, &ras::Spec)),
        (c, vectors): (Part<'_, f64>, Part<'_, f64>),
    ) -> Status {
        let _dipoles = scope!(info, "transition_dipoles");
        let stream = gpu.stream();
        let input = shared.config.input.as_deref();
        let input = input.ok_or_else(|| Error::config(format!("[rasci] {KEY}: no input")))?;
        let (_, energies) = partner(&format!("[rasci] {KEY}"), input, over)?;
        let states = dipoles.states;
        if energies.len() != states {
            return Err(Error::config(format!(
                "[rasci] {KEY}: '{RECORD}' has {} roots, and had {states} at setup",
                energies.len()
            )));
        }
        dipoles.from.copy_from_slice(&energies);
        let mut h_ci = scratch.pinned(GPU0, self.ci.1);
        let dim = dipoles.spaces.dimensions().0;
        read_file_in(input, CI, &[dim, states], &mut h_ci)?;
        let mut ci = scratch.device(GPU0, self.ci.0);
        // Each copy is dropped: its host end is a tenant of the lease, and
        // what reads it is on the same stream.
        drop(stream.upload(&mut ci, h_ci)?);

        let charges = point_charges(&shared.molecule);
        let total: f64 = charges.iter().map(|q| q.charge).sum();
        let moment = |k: usize| {
            charges
                .iter()
                .map(|q| q.charge * q.position[k])
                .sum::<f64>()
        };
        let origin = [0, 1, 2].map(|k| moment(k) / total);
        let nuclear = [0, 1, 2].map(|k| moment(k) - total * origin[k]);
        let mut h_r = scratch.pinned(GPU0, self.r.1);
        (shared.host_pool()).install(|| moment_into(&shared.basis, origin, 1, &mut h_r));
        let mut r = scratch.device(GPU0, self.r.0);
        drop(stream.upload(&mut r, h_r)?);

        let Dipoles { spaces, pairs, .. } = dipoles;
        let tables = Some((spaces.both(), spaces.both()));
        let (alpha, beta) = self.strings.carve(stream, spaces.sets(), tables, scratch)?;
        let sets = (&alpha, beta.as_ref().unwrap_or(&alpha));
        let n = shared.dims.n_ao;
        self.body.carve(scratch).run(
            gpu,
            (spaces, sets),
            (part(&r, 0, 3 * n * n), nuclear),
            c,
            (part(&ci, 0, dim * states), vectors),
            pairs,
        )
    }
}
