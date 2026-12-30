//! `DfHessian<M>`'s hook, [`HessianSides`], what it hands the pass,
//! [`HessianContract`], and the SCF's and MP2's impls of it (the parent's
//! module doc); CCSD's, which hands no sides, is `ccsd/hessian/df.rs`.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{CoulombPair, CrossSide, Store};
use fb_localization::block_layout;

use super::DfHessian;
use crate::bus::{Config, MainBus, Shared};
use crate::steps::GPU0;
use crate::steps::ccsd::CcsdStep;
use crate::steps::densities::{Ccsd, Densities, Method, Mp2, Scf};
use crate::steps::gradient::df::DfGradient;
use crate::steps::hessian::pieces::{Localizing, localize};
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;

/// Supplies the method's hook of [`DfHessian<M>`] (`docs/derivatives.md`,
/// "The Hessian's steps").
///
/// It is what its explicit pass takes, the Coulomb pairs, the store and the
/// cross terms' two sides, or none where the method's cross terms are its own
/// (CCSD's), filled from the method's reads of the step's `Reads`.
pub trait HessianSides: Method {
    /// The Coulomb pairs the method's pass takes, at which the pass's
    /// scratch is sized ([`EriManager::hessian_scratch`]).
    ///
    /// [`EriManager::hessian_scratch`]: crate::EriManager::hessian_scratch
    const PAIRS: usize;

    /// The ERI buffer's store columns a column of the cross terms' batch
    /// takes ([`EriManager::hessian_least`]): one for a store that is its
    /// own partner, the SCF's, two for one with a partner of its own,
    /// MP2's, none for a method that hands no sides, CCSD's.
    ///
    /// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
    const SIDE_COLUMNS: usize;

    /// Carves the method's tenants on gpu0 into `layouts`, device and pinned,
    /// past the pass's and M¹'s: what `mem_budget` declares, and the same
    /// spans [`HessianSides::sides`] carves again.
    ///
    /// # Errors
    /// The method's refusals of the plan, `InvalidConfig`.
    fn tenants(shared: &Shared, layouts: (&mut Layout, &mut Layout)) -> Result<()>;

    /// Fills the Coulomb pairs, the store and the two cross sides, if any, into
    /// the method's tenants (carved from `layouts`, as
    /// [`HessianSides::tenants`] does) and hands them to `pass`, with the
    /// localized rotation U and the pair threshold τ where the method
    /// screens the cross terms' pairs; `pass` is the one
    /// [`EriManager::hessian`] call.
    ///
    /// # Errors
    /// The method's work's and `pass`'.
    ///
    /// [`EriManager::hessian`]: crate::EriManager::hessian
    fn sides(
        view: &View<'_, MainBus, DfHessian<Self>>,
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        layouts: (&mut Layout, &mut Layout),
        pass: &mut dyn FnMut(&mut Held<'_>, HessianContract<'_>) -> Status,
    ) -> Status
    where
        DfHessian<Self>: Step<MainBus>;
}

/// The cross terms' store columns of the run's method,
/// [`HessianSides::SIDE_COLUMNS`]: MP2's under `[mp2]` with `[hessian]`,
/// CCSD's under `[ccsd]` with it, the SCF's otherwise.
pub(crate) fn side_columns(config: &Config) -> usize {
    let hessian = config.written::<crate::Hessian<Scf>>();
    if crate::steps::mp2::hessian::planned(config) {
        Mp2::SIDE_COLUMNS
    } else if hessian && config.written::<CcsdStep>() {
        Ccsd::SIDE_COLUMNS
    } else {
        Scf::SIDE_COLUMNS
    }
}

/// What a method hands `df_hessian`'s one [`EriManager::hessian`] call
/// (`docs/derivatives.md`, "The density contract").
///
/// [`EriManager::hessian`]: crate::EriManager::hessian
pub struct HessianContract<'a> {
    /// The Coulomb pairs `(d, D)`, [`HessianSides::PAIRS`] of them.
    pub coulomb: &'a [CoulombPair<'a>],
    /// The store, its fitted slab against its two factors.
    pub store: Store<'a>,
    /// The cross terms' two sides; `None` for a method whose
    /// [`HessianSides::SIDE_COLUMNS`] is 0, whose cross terms the pass
    /// skips and leaves zero.
    pub sides: Option<[CrossSide<'a>; 2]>,
    /// U and τ where the method screens the cross terms' pairs.
    pub localized: Option<(&'a [f64], f64)>,
}

/// The SCF's tenants on gpu0: the pair's fitted vector d, `n_aux`
/// pinned, then under `[df_hessian] cross_pair_threshold` the
/// [`Localizing`] spans.
fn scf_tenants(
    shared: &Shared,
    (device, pinned): (&mut Layout, &mut Layout),
) -> (Span<f64>, Option<Localizing>) {
    let dims = &shared.dims;
    let h_d = pinned.span(dims.eri.n_aux);
    let threshold = shared.options::<DfHessian<Scf>>().cross_pair_threshold;
    let localizing = threshold.is_some().then(|| {
        let (n, o) = (dims.n_ao, dims.n_beta);
        Localizing {
            block: block_layout(device, pinned, n, dims.n_atom, o),
            c: device.span(n * o),
            w: device.span(n * o),
            u: device.span(o * o),
            h_c: pinned.span(n * o),
            h_w: pinned.span(n * o),
            h_u: pinned.span(o * o),
            h_sorted: pinned.span(o * o),
            h_centroids: pinned.span(4 * o),
            h_order: pinned.span(o),
        }
    });
    (h_d, localizing)
}

/// The SCF's hook (`docs/hessian.md`, "The passes", items 1 and 2): the
/// gradient pass's fitted occupied pairs against the occupied C on both
/// sides at s = −1, one Coulomb pair `(d, D)` with `d = 2 Σ_i c_ii` the
/// pairs' fitted Coulomb vector and D `densities`', and the cross terms'
/// store its own partner, against C or, under `[df_hessian]
/// cross_pair_threshold`, against the localized `C U` with U and τ.
impl HessianSides for Scf {
    const PAIRS: usize = 1;
    const SIDE_COLUMNS: usize = 1;

    fn tenants(shared: &Shared, layouts: (&mut Layout, &mut Layout)) -> Result<()> {
        scf_tenants(shared, layouts);
        Ok(())
    }

    fn sides(
        view: &View<'_, MainBus, DfHessian<Self>>,
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        layouts: (&mut Layout, &mut Layout),
        pass: &mut dyn FnMut(&mut Held<'_>, HessianContract<'_>) -> Status,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let (h_d, localizing) = scf_tenants(shared, layouts);
        let scf = view.read(ScfStep);
        let pass_one = view.read(DfGradient::<Self>(PhantomData));
        let pairs = pass_one.pairs();
        let densities = view.read(Densities::<Self>(PhantomData));
        // The cross terms' factors: C, or localized, C U.
        let threshold = shared.options::<DfHessian<Self>>().cross_pair_threshold;
        let localized = match (localizing, threshold) {
            (Some(spans), Some(tau)) => {
                let _stage = scope!(info, "localization");
                let overlap = view.read(OverlapStep);
                Some((
                    localize(held.gpu(GPU0), shared, scratch, spans, (&scf, overlap.s()))?,
                    tau,
                ))
            }
            _ => None,
        };
        let mut h_d = scratch.pinned(GPU0, h_d);
        for (row, v) in h_d.iter_mut().enumerate() {
            *v = 2.0 * (0..o).map(|i| pairs[q * (i + o * i) + row]).sum::<f64>();
        }
        let c_o = part(scf.c_device(), 0, n * o);
        let pair = (&h_d[..], part(densities.d_gpu0(), 0, n * n));
        let side = match &localized {
            Some(((c_loc, _), _)) => {
                let c_loc = part(c_loc, 0, n * o);
                CrossSide::new(pairs, c_loc, c_loc, pair)
            }
            None => CrossSide::new(pairs, c_o, c_o, pair),
        };
        pass(
            held,
            HessianContract {
                coulomb: &[pair],
                store: Store::new(pairs, c_o, c_o, -1.0),
                sides: Some([side, side]),
                localized: localized.as_ref().map(|((_, u), tau)| (&u[..], *tau)),
            },
        )
    }
}

/// MP2's hook (`docs/mp2_hessian.md`, "The Hessian"): its `df_gradient`'s
/// store S against C_occ and C at s = −1, two Coulomb pairs, `(d, D_rel)`
/// with D_rel `densities`' and `(d_rel − d, D)` with D the SCF's, and the
/// two cross sides `df_gradient` keeps for the Hessian's sum
/// ([`DfGradientOutput::cross_sides`]): `(L⁻ᵀ T, C_occ, C, (d, D))` and
/// `(L⁻ᵀ T D̄, C_occ, C D̄, (d′, D′))`. No tenants of its own: what it
/// hands the pass is the steps' it reads.
///
/// [`DfGradientOutput::cross_sides`]: crate::DfGradientOutput::cross_sides
impl HessianSides for Mp2 {
    const PAIRS: usize = 2;
    const SIDE_COLUMNS: usize = 2;

    /// None; refuses `[df_gradient] load` where `df_hessian` does not load,
    /// the sides it keeps for the Hessian being in no file.
    fn tenants(shared: &Shared, _: (&mut Layout, &mut Layout)) -> Result<()> {
        if shared.options::<DfGradient<Self>>().load && !shared.options::<DfHessian<Self>>().load {
            return Err(Error::config(format!(
                "[{}] load = true beside [{}]: the sides it keeps for the Hessian are in no file",
                <DfGradient<Self> as Step<MainBus>>::NAME,
                <DfHessian<Self> as Step<MainBus>>::NAME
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
        let dims = &view.shared().dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let scf = view.read(ScfStep);
        let gradient = view.read(DfGradient::<Self>(PhantomData));
        let densities = view.read(Densities::<Self>(PhantomData));
        let (c, c_occ, d) = (
            part(scf.c_device(), 0, n * n),
            part(scf.c_device(), 0, n * o),
            part(scf.d_device(), 0, n * n),
        );
        let sides = gradient.cross_sides(c, c_occ, d).ok_or_else(|| {
            Error::config("df_gradient kept no cross sides: the plan has no Hessian's sum")
        })?;
        let [d_fit, d_diff] = gradient.coulomb_vectors();
        pass(
            held,
            HessianContract {
                coulomb: &[(d_fit, part(densities.d_gpu0(), 0, n * n)), (d_diff, d)],
                store: Store::new(gradient.store(), c_occ, c, -1.0),
                sides: Some(sides),
                localized: None,
            },
        )
    }
}
