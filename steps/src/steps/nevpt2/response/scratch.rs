//! `nevpt2_response`'s class walks' scratch ([`walk`]): the
//! contraction's, QD's and the uniform perturber space's, each kind
//! capped at [`WALK_BYTES`] (`docs/nevpt2_gradient.md`, "What it holds").

use fb_ci::rdm::Parity;
use fb_core::error_handling::Result;
use fb_core_gpu::device::syevd_lwork;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::sc::Batch;
use fb_mcscf::nevpt2::{nac, pc, pc_adjoint, qd_adjoint, sc, sc_adjoint};

/// The most bytes, of each kind, a class walk's scratch takes backwards: the
/// whole walk's where it is under this, else the widest batch under it, never
/// under one row's, as the energy's walk is bounded (`fb_mcscf::nevpt2::state`).
pub(super) const WALK_BYTES: usize = 1 << 30;

/// The `(device, pinned)` doubles of the step's walks over `f` at
/// `roots` of `n_det` determinants of the declared `parity`, PC's where
/// `pc`, the uniform space's where `uniform` ([`uniform`], at `coupling`), else
/// [`contraction`]'s at `coupling` and `seeds`; PC's `syevd` work, by
/// `lwork` at an order, at every order of its largest basis,
/// `max(n_act³, 2 n_act²)`, of the roots' stacked under the uniform
/// space; 0 for SC.
///
/// # Errors
/// `lwork`'s and the walks' refusals at these counts.
pub(super) fn walk(
    f: &Functional,
    (pc, uniform): (bool, bool),
    lwork: impl FnMut(usize) -> Result<usize>,
    (roots, n_det, parity): (usize, usize, Parity),
    (coupling, seeds): (bool, usize),
) -> Result<(usize, usize)> {
    let a = f.counts.act;
    let order = if uniform { roots } else { 1 } * a.pow(3).max(2 * a * a);
    let work = if pc {
        syevd_lwork(1..=order, lwork)?
    } else {
        0
    };
    match uniform {
        true => self::uniform(f, work, (roots, n_det, parity), coupling),
        false => contraction(&f.counts, pc, work, (roots, coupling, seeds)),
    }
}

/// The `(device, pinned)` doubles of the class walk's scratch backwards: the whole walk's,
/// each kind capped at [`WALK_BYTES`] but never under a batch of one row's, so
/// [`Batch::Budget`] fits the widest batch it holds. Over `roots` past one, QD's: the walk
/// backwards over `seeds` and the forward one ([`fb_mcscf::nevpt2::qd`]), the more of the
/// two, and of a `coupling` D^PT2's ([`nac::sc_scratch`], [`nac::pc_scratch`]).
fn contraction(
    counts: &Counts,
    pc: bool,
    work: usize,
    (roots, coupling, seeds): (usize, bool, usize),
) -> Result<(usize, usize)> {
    let qd = |batch| -> Result<(usize, usize)> {
        let (back, forward) = match pc {
            false => (
                sc_adjoint::sc_effective_hamiltonian_adjoint_seeds_scratch(counts, batch, seeds)?,
                sc::class_energies_scratch(counts, batch)?,
            ),
            true => (
                pc_adjoint::pc_effective_hamiltonian_adjoint_seeds_scratch(
                    counts, roots, batch, work, seeds,
                )?,
                pc::class_energies_scratch(counts, batch, work)?,
            ),
        };
        let density = match (coupling, pc) {
            (false, _) => (0, 0),
            (true, false) => nac::sc_scratch(counts, roots, batch)?,
            (true, true) => nac::pc_scratch(counts)?,
        };
        let most = |x: [usize; 3]| x.into_iter().fold(0, usize::max);
        Ok((
            most([back.0, forward.0, density.0]),
            most([back.1, forward.1, density.1]),
        ))
    };
    let of = |batch| match (pc, roots > 1) {
        (_, true) => qd(batch),
        (false, false) => sc_adjoint::class_energies_adjoint_scratch(counts, batch),
        (true, false) => pc_adjoint::class_energies_adjoint_scratch(counts, batch, work),
    };
    let (whole, least) = (of(Batch::Width(0))?, of(Batch::Budget)?);
    let cap = WALK_BYTES / size_of::<f64>();
    let bound = |whole: usize, least: usize| whole.min(least.max(cap));
    Ok((bound(whole.0, least.0), bound(whole.1, least.1)))
}

/// The `(device, pinned)` doubles of the uniform perturber space's walks
/// ([`qd_adjoint::uniform_streamed_scratch`]): the more of its adjoint's
/// and its forward's, each kind capped as [`contraction`] caps it, with every
/// ordered pair's f3s and bars beside them, over `roots` of `n_det`
/// determinants at their declared `parity`, `work` syevd's at the
/// roots' stacked bases; of a `coupling` D^PT2's too
/// ([`nac::pc_scratch`], beside the forward walk it runs in).
///
/// # Errors
/// The walks' and the streamed layout's refusals at these counts.
fn uniform(
    f: &Functional,
    work: usize,
    (roots, n_det, parity): (usize, usize, Parity),
    coupling: bool,
) -> Result<(usize, usize)> {
    let density = match coupling {
        true => nac::pc_scratch(&f.counts)?,
        false => (0, 0),
    };
    let of = |batch| -> Result<(usize, usize)> {
        let back = pc_adjoint::uniform_adjoint_scratch(&f.counts, roots, batch, work)?;
        let forward = pc::uniform_scratch(&f.counts, roots, batch, work)?;
        let most = |x: [usize; 3]| x.into_iter().fold(0, usize::max);
        Ok((
            most([back.0, forward.0, density.0]),
            most([back.1, forward.1, density.1]),
        ))
    };
    let (whole, least) = (of(Batch::Width(0))?, of(Batch::Budget)?);
    let cap = WALK_BYTES / size_of::<f64>();
    let bound = |whole: usize, least: usize| whole.min(least.max(cap));
    let walk = (bound(whole.0, least.0), bound(whole.1, least.1));
    qd_adjoint::uniform_streamed_scratch(f, roots, (n_det, parity), walk)
}
