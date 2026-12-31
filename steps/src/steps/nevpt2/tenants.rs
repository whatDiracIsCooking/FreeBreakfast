//! The `nevpt2` step's scratch on gpu0 ([`layout`]): the strings, then
//! [`fb_mrpt::nevpt2::state::Spans`]', QD's among them with
//! `quasi_degenerate`, the uniform perturber space's with `perturbers
//! = "uniform"` and the projection's with `naf_threshold`; and the reference's space ([`space`]).

use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Layout;
use fb_mrpt::nevpt2::state::Spans;

use super::Nevpt2Step;
use super::options::{Contraction, Perturbers};
use crate::bus::{Config, Dims, Shared};
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::selection::Space;

/// The reference's space and roots: `[casci]`'s where the config writes
/// it, else `[casscf]`'s (`docs/nevpt2.md`, "The two references").
///
/// # Errors
/// [`Space::new`]'s, which setup refuses first.
pub(in crate::steps) fn reference(config: &Config, dims: &Dims) -> Result<(Space, usize)> {
    if config.written::<CasciStep>() {
        let table = config.options::<CasciStep>();
        Ok((table.space(config, dims)?, table.nroots))
    } else {
        let table = config.options::<CasscfStep>();
        Ok((table.space(config, dims)?, table.nroots))
    }
}

/// The reference's space, and its strings.
///
/// # Errors
/// [`Space::new`]'s and [`StringSet::new`]'s, which setup refuses first.
pub(in crate::steps::nevpt2) fn space(shared: &Shared) -> Result<(Space, (StringSet, StringSet))> {
    let (space, _) = reference(&shared.config, &shared.dims)?;
    let (na, nb) = space.electrons;
    let sets = (
        StringSet::new(space.n_act, na)?,
        StringSet::new(space.n_act, nb)?,
    );
    Ok((space, sets))
}

/// The step's scratch on gpu0: the strings, then the body's
/// ([`Spans::new`]); pinned, the strings' staging, then the body's.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) strings: StringSpans,
    pub(super) body: Spans,
}

/// [`Tenants`] over the space and its strings, PC's or SC's walks by
/// `[nevpt2] contraction`, `lwork` syevd's work at an order on gpu0.
///
/// # Errors
/// [`Spans::new`]'s.
pub(super) fn layout(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    mut lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (na, nb) = space.electrons;
    let strings = StringSpans::new(&mut device, &mut pinned, sets, na != nb);
    let (_, roots) = reference(&shared.config, &shared.dims)?;
    let options = shared.options::<Nevpt2Step>();
    let body = Spans::new(
        &mut device,
        &mut pinned,
        &shared.dims.eri,
        (options.frozen(&shared.dims), space.n_core, space.n_act),
        (sets.0.count() * sets.1.count(), roots, options.tile_bytes()),
        options.contraction == Contraction::Pc,
        &mut lwork,
    )?;
    let body = match options.quasi_degenerate {
        true => body.quasi_degenerate(&mut device, &mut pinned, &mut lwork)?,
        false => body,
    };
    let body = match options.perturbers {
        Perturbers::Uniform => body.uniform(&mut device, &mut pinned, &mut lwork)?,
        Perturbers::StateSpecific => body,
    };
    let body = match options.naf_threshold {
        Some(t) => body.natural(&mut device, &mut pinned, t, &mut lwork)?,
        None => body,
    };
    Ok(Tenants {
        device,
        pinned,
        strings,
        body,
    })
}
