//! The `ccsd` step's cut (`docs/ccsd.md`, "What it holds"): its
//! [`Cut`] at the SCF's fit and `[ccsd]`'s frozen count ([`cut_of`]), and
//! the context a device cap's refusal names ([`beside_the_grant`]). The
//! cut's dimensions, its phases and the one layout of each GPU's scratch
//! are `fb_cc::ccsd::iteration`'s (#3645); `mem_budget` declares that
//! layout and the body carves it.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::flow::Step;

#[allow(
    unused_imports,
    reason = "the Λ and density cuts' doc links name it here until #3677 moves them"
)]
pub(crate) use fb_cc::ccsd::iteration::DENSITY_BATCH;
pub(crate) use fb_cc::ccsd::iteration::{Cut, Phases, tenants};

use super::CcsdStep;
use crate::bus::Shared;

/// The context [`crate::run`] puts on a device cap's refusal of a plan
/// under `[ccsd]`: gpu0's bytes beside the grant, the DIIS ring of
/// `[ccsd] diis_space` pairs the most of them, so a smaller `diis_space`
/// or `mem_per_gpu` lowers gpu0's. `None` with no `[ccsd]`.
pub(crate) fn beside_the_grant(shared: &Shared) -> Option<String> {
    if !shared.config.written::<CcsdStep>() {
        return None;
    }
    let options = shared.options::<CcsdStep>();
    let cut = cut_of(shared).ok()?;
    let phases = cut.phases(options.grant(cut.wide())).ok()?;
    let t = tenants(&cut, &phases, options.diis_space);
    let ring = 8 * (2 * options.diis_space * cut.column());
    Some(format!(
        "[ccsd] diis_space = {}: gpu0 holds the DIIS ring's {ring} bytes, of {} beside the \
         grant of [ccsd] mem_per_gpu; a smaller diis_space or mem_per_gpu lowers gpu0's",
        options.diis_space,
        t.device.bytes() - t.device_common
    ))
}

/// The cut at `shared`: the frozen, active and virtual orbitals of
/// `[ccsd]` over the SCF's fit.
///
/// # Errors
/// `Unsupported` past the 32-bit extents, which setup refuses first.
pub(crate) fn cut_of(shared: &Shared) -> Result<Cut> {
    let dims = &shared.dims;
    let f = shared.options::<CcsdStep>().frozen(dims);
    let (o, v) = (
        dims.n_beta.saturating_sub(f),
        dims.n_ao.saturating_sub(dims.n_beta),
    );
    Cut::extents(dims.eri.n_aux, (f, o, v)).ok_or_else(|| {
        Error::unsupported(format!(
            "the {} step's {o} active occupied and {v} virtual orbitals over {} aux functions \
             are past its 32-bit extents",
            CcsdStep::NAME,
            dims.eri.n_aux
        ))
    })
}
