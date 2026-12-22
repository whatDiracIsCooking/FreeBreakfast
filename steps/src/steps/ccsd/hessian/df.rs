//! `DfHessian<Ccsd>`'s hook (`docs/ccsd_hessian.md`, "The Hessian",
//! "Steps"; `docs/derivatives.md`, "The Hessian's steps"): the explicit
//! pass at CCSD's `df_gradient` store, with no Coulomb pair and no cross
//! side. Its cross term is the amplitudes' step's, through the
//! first-order store.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Layout, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Step, View};
use fb_integrals::df_eri::Store;

use crate::bus::{MainBus, Shared};
use crate::steps::densities::Ccsd;
use crate::steps::gradient::df::DfGradient;
use crate::steps::hessian::df::{DfHessian, HessianContract, HessianSides};
use crate::steps::scf::ScfStep;

/// CCSD's hook: `df_gradient`'s fitted store `L⁻ᵀ S⁰`, `S⁰ = −½ Γ3_rel`,
/// against C on both sides at s = −1, as the gradient's pass takes it,
/// no Coulomb pair, and no sides, so the pass leaves the cross terms
/// zero. No tenants of its own.
impl HessianSides for Ccsd {
    const PAIRS: usize = 0;
    const SIDE_COLUMNS: usize = 0;

    /// None; refuses `[df_gradient] load` where `df_hessian` does not
    /// load, the store being in no file.
    fn tenants(shared: &Shared, _: (&mut Layout, &mut Layout)) -> Result<()> {
        if shared.options::<DfGradient<Ccsd>>().load && !shared.options::<DfHessian<Ccsd>>().load {
            return Err(Error::config(format!(
                "[{}] load = true beside [{}]: the store the Hessian's pass takes is in no file",
                <DfGradient<Ccsd> as Step<MainBus>>::NAME,
                <DfHessian<Ccsd> as Step<MainBus>>::NAME
            )));
        }
        Ok(())
    }

    fn sides(
        view: &View<'_, MainBus, DfHessian<Self>>,
        held: &mut Held<'_>,
        _: &Lease<'_>,
        _: (&mut Layout, &mut Layout),
        pass: &mut dyn FnMut(&mut Held<'_>, HessianContract<'_>) -> Status,
    ) -> Status {
        let n = view.shared().dims.n_ao;
        let scf = view.read(ScfStep);
        let c = part(scf.c_device(), 0, n * n);
        let gradient = view.read(DfGradient::<Ccsd>(PhantomData));
        pass(
            held,
            HessianContract {
                coulomb: &[],
                store: Store::new(gradient.store(), c, c, -1.0),
                sides: None,
                localized: None,
            },
        )
    }
}
