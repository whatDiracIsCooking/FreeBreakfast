//! `Nac<Caspt2>`, CASPT2's `nac` (`docs/caspt2_gradient.md`, "The
//! coupling", "Steps"), a host step: the derivative coupling ⟨P|∂Q/∂R⟩
//! between the XMS-, XDW- or RMS-CASPT2 states `[nac] states = [P, Q]`, bra
//! and ket, from `df_gradient`'s passes and
//! `caspt2_response`'s basis-motion matrices, by
//! [`fb_mrpt::coupling::coupling`], `Nac<Nevpt2>`'s with d^XMS's pass
//! between d^CAS's and d^PT2's. With `[gradient]` beside it, the passes'
//! one-electron terms are `one_electron_gradient`'s, swept there with the
//! states', an optional read; without, the step sweeps them. Its table is
//! `[nac]`.
//!
//! **Its files** (`docs/step_files.md`, "Files"), on by default where
//! planned: `nac.npy`, the total d_PQ, `n_atom × 3` in C order, and
//! `nac.json`, whose `states`, `multistate`, `shift`, `imaginary_shift`,
//! `mult_ediff`, `use_etfs`, `pieces`, H_eff's `eigenvalues` and
//! `eigenvectors` (R by rows, rotated state I of state P at `I n + P`),
//! `rotation` (U by rows, root J in rotated state I at `J n + I`), of XDW
//! and RMS `omega` by rows with XDW's `zeta`, `ediff`
//! (E_Q − E_P), `heff_gap`, `root_gap` (null where no term divides by one),
//! `max_zeta`, and h_PQ's, d^CAS's, d^XMS's and d^PT2's `residuals` and
//! `products` a load reads; with `pieces`, `numerator` (h_PQ), `cas`,
//! `xms`, `pt2` and `csf`, `n_atom` rows of 3 each; with `[casscf]
//! dynamic_weights_beta`, `dynamic_weights_beta`, the converged `weights`
//! and `mix`, a root each of h_PQ's diag V + q + u, d^CAS's u, d^XMS's
//! q + u and d^PT2's u, without `pieces` the folded sum's and zeros. A
//! record of another pair, form, ζ, shift, options or β, or over another count
//! of roots, is refused.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
use fb_mrpt::coupling::coupling;
use fb_mrpt::intermediates::Lowerings;

pub use self::record::Caspt2NacRecord;
use self::record::{Scalars, coupling_record, set_coupling_record};
use super::Caspt2Step;
use super::response::{Caspt2ResponseStep, pair_states};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Caspt2, Casscf, Method};
use crate::steps::gradient::df::DfGradient;
use crate::steps::nac::{FILE, Nac, NacOutput, NacTable, RECORD};
use crate::steps::one_electron_gradient::OneElectronGradient;
use crate::steps::{Entry, StepKind, aux_basis};

mod record;

/// [`coupling`]'s order, h_PQ, d^CAS, d^XMS and d^PT2, in `df_gradient`'s
/// with `[nac] pieces`, which takes the two with an extra MO adjoint first.
const APART: [usize; 4] = [0, 2, 1, 3];

impl Step<MainBus> for Nac<Caspt2> {
    const NAME: &'static str = "nac";
    type Output = NacOutput;
    type Reads = (
        CasscfStep,
        Caspt2ResponseStep,
        DfGradient<Casscf>,
        Option<OneElectronGradient<Casscf>>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<NacOutput> {
        &bus.nac
    }

    /// The total, the numerator and the CSF terms on the heap, `3 n_atom`
    /// each, with `pieces` four more, H_eff's eigenvalues, R and U, of XDW
    /// and RMS ω, with dynamic weights the weights and the four mixes. No
    /// scratch: the passes are `df_gradient`'s.
    ///
    /// # Errors
    /// None past setup's: the pair is `[nac]`'s, checked there.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<NacOutput> {
        let _lowerings = Lowerings::scope();
        let config = &shared.config;
        let (nac, caspt2) = (config.options::<Self>(), config.options::<Caspt2Step>());
        let (len, r) = (
            3 * shared.dims.n_atom,
            config.options::<CasscfStep>().nroots,
        );
        let (p, q) = pair_states(config).unwrap_or_default();
        let beta = config.options::<CasscfStep>().dynamic_weights_beta;
        let dynamic = beta.map_or(0, |_| r);
        Ok(NacOutput {
            total: budget.heap(len),
            numerator: budget.heap(len),
            csf: budget.heap(len),
            casscf: None,
            nevpt2: None,
            caspt2: Some(Caspt2NacRecord {
                pieces: budget.heap(if nac.pieces { 4 * len } else { 0 }),
                eigenvalues: budget.heap(r),
                eigenvectors: budget.heap(r * r),
                rotation: budget.heap(r * r),
                omega: budget.heap(caspt2.zeta().map_or(0, |_| r * r)),
                weights: budget.heap(dynamic),
                mix: budget.heap(4 * dynamic),
                record: Scalars {
                    states: [p, q],
                    multistate: caspt2.multistate,
                    zeta: caspt2.zeta().filter(|zeta| zeta.is_finite()),
                    shift: caspt2.shift,
                    imaginary_shift: caspt2.imaginary_shift,
                    mult_ediff: nac.mult_ediff,
                    use_etfs: nac.use_etfs,
                    pieces: nac.pieces,
                    dynamic_weights_beta: beta,
                    ..Scalars::default()
                },
            }),
        })
    }

    /// [`fb_mrpt::coupling::coupling`] over `df_gradient`'s passes,
    /// `one_electron_gradient`'s terms of them where it holds them, and the
    /// combinations' basis motions, inside the host pool.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`, or without `caspt2_response`'s
    /// coupling.
    fn compute(
        out: &mut NacOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let _lowerings = Lowerings::scope();
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let (pass, response) = (
            view.read(DfGradient::<Casscf>(PhantomData)),
            view.read(Caspt2ResponseStep),
        );
        let (Some(k), Some(n)) = (response.coupling(), out.caspt2.as_mut()) else {
            return Err(Error::config("nac: caspt2_response holds no coupling"));
        };
        let stage = scope!("one-electron terms");
        // The coupling's passes are the last, after the states' beside it.
        let order = if n.pieces.is_empty() {
            &APART[..1]
        } else {
            &APART[..]
        };
        let first = pass.passes() - order.len();
        let passes: Vec<_> = order.iter().map(|k| pass.pass(first + k)).collect();
        let swept = view.read_optional(OneElectronGradient::<Casscf>(PhantomData));
        let swept = swept.as_ref().map(|o| o.coupling());
        let one_electron: Option<Vec<_>> = (swept.as_ref())
            .filter(|terms| terms.len() == order.len())
            .map(|terms| order.iter().map(|&k| terms[k]).collect());
        let (into, motion) = (
            (&mut out.total[..], &mut out.numerator[..], &mut out.csf[..]),
            &k.combined.motion,
        );
        let options = (n.record.mult_ediff, n.record.use_etfs);
        shared.host_pool().install(|| {
            coupling(
                (&shared.basis, aux, &shared.molecule),
                &passes,
                one_electron.as_deref(),
                motion.split_at(motion.len() / 2),
                (k.report.ediff, options),
                (into.0, into.1, into.2, &mut n.pieces[..]),
            );
        });
        drop(stage);
        n.eigenvalues.copy_from_slice(response.eigenvalues());
        n.eigenvectors.copy_from_slice(&k.eigenvectors);
        n.rotation.copy_from_slice(&k.rotation);
        n.omega.copy_from_slice(response.omega());
        if !n.weights.is_empty() {
            n.weights.copy_from_slice(view.read(CasscfStep).weights());
            // The functionals with an extra MO adjoint are the response's
            // last: h_PQ's or the fold's, then d^XMS's. Folded, d^CAS's and
            // d^PT2's own stay zeros.
            let adjoints = response.passes();
            let own = adjoints.len() - if k.pieces { 2 } else { 1 };
            let xms = match k.pieces {
                true => adjoints[own + 1].mix,
                false => &k.combined.u[0],
            };
            let mixes = [adjoints[own].mix, &k.combined.u[0], xms, &k.combined.u[1]];
            for (to, mix) in n.mix.chunks_mut(n.weights.len()).zip(mixes) {
                to.copy_from_slice(mix);
            }
        }
        let r = &k.report;
        n.record = Scalars {
            ediff: r.ediff,
            heff_gap: r.heff_gap,
            root_gap: r.root_gap,
            max_zeta: r.max_zeta,
            residuals: r.residuals,
            products: r.products,
            ..n.record
        };
        Ok(())
    }

    fn load(
        out: &mut NacOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &NacOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `nac.json` and `nac.npy` (the module doc's "Its files").
impl Entry for Nac<Caspt2> {
    type Options = NacTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Caspt2::ENERGY);

    fn files(_: &Config, dims: &Dims) -> Vec<File<NacOutput>> {
        let total: HostArray<NacOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::record(RECORD, coupling_record, set_coupling_record),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &NacOutput, _: &Shared) -> Vec<String> {
        let Some(r) = out.caspt2.as_ref().map(|n| &n.record) else {
            return Vec::new();
        };
        Vec::from([format!(
            "nac: {:?} <{}|d{}> at an H_eff gap of {:.6e} hartree: max |d| = {:.6e}, max |csf| = \
             {:.6e}{}{}; the Z-vectors' residuals {:?}",
            r.multistate,
            r.states[0],
            r.states[1],
            r.ediff,
            max_abs(&out.total),
            max_abs(&out.csf),
            if r.mult_ediff { ", times the gap" } else { "" },
            if r.use_etfs { ", no CSF term" } else { "" },
            r.residuals
        )])
    }
}
