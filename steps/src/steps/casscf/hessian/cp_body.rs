//! `casscf_hessian_response`'s `compute`: its inputs read off the bus,
//! `fb_mcscf::df_hessian::cp_response` over them and the step's lease,
//! a state average's M¹, S^x and h^x filled from
//! `hessian_shell`'s store ([`every_first`]); beside a QD `[nevpt2]`
//! [`cp_columns`](fb_mcscf::df_hessian::cp_columns) alone, with
//! dynamic weights at `nevpt2_response`'s z, mix and roots' solves, its
//! Woodbury term, g_s·λ^x and each root's D_x a_r, and under
//! [`CouplingPairs`](super::CouplingPairs)
//! [`cp_pair_columns`](fb_mcscf::df_hessian::cp_pair_columns) at each
//! pair's kept multipliers.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Layout, Lease};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{Held, Step, View};
use fb_mcscf::df_hessian::{
    CpInputs, CpOutput, CpRun, CpStacks, CpZ, cp_columns, cp_layout, cp_pair_columns, cp_response,
};

use super::cp::cp_run;
use super::files::CasscfHessianResponseOutput;
use super::response::CasscfHessianResponseStep;
use super::tenants::{atoms, every_first, own};
use crate::bus::MainBus;
use crate::steps::aux_basis;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::{CasscfResponseOutput, Nevpt2EigenvectorResponseOutput, Nevpt2ResponseOutput};

/// The step's `compute` (its doc).
pub(super) fn compute(
    out: &mut CasscfHessianResponseOutput,
    view: &View<'_, MainBus, CasscfHessianResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let (space, _) = space_of(shared)?;
    let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let (eri, stacks) = (
        view.read(EriStep),
        view.read(DfHessian::<Casscf>(PhantomData)),
    );
    let z = view.read_optional(CasscfResponseStep);
    // Beside a QD [nevpt2] with dynamic weights its Lagrangian's z, mix
    // and roots' solves in casscf_response's place.
    let qd = view
        .read_optional(Nevpt2ResponseStep)
        .filter(|l| !l.roots()[0].is_empty());
    let store = view.read(HessianShellStep);
    let averaged = stacks.one_hot().len() > 1;
    let single = [1.0];
    let weights: &[f64] = if averaged { casscf.weights() } else { &single };
    let options = shared.options::<CasscfStep>();
    let dynamic = options.dynamic_weights()?.filter(|_| averaged);
    let orbitals = (dims.n_ao, space.n_core, space.n_act);
    let most = atoms(shared);
    let at = (out.columns, (most, own(shared, most)), dims.n_atom);
    // Under CouplingPairs each pair's kept (Z, z, Θ), mem_budget's
    // slab its count's.
    let r = weights.len();
    let pairs = r * r.saturating_sub(1) / 2;
    let ev = view.read_optional(Nevpt2EigenvectorResponseStep);
    let kept = if out.pairs_h_lambda.is_empty() {
        Vec::new()
    } else {
        kept_pairs(ev.as_deref(), pairs)?
    };
    let run = cp_run(shared);
    let t = cp_layout(
        (&mut Layout::new(), &mut Layout::new()),
        &dims.eri,
        orbitals,
        &out.sets,
        (weights, dynamic.is_some(), run),
        at,
    )?
    .with_pair_columns(kept.len());
    let aux = aux_basis::<CasscfHessianResponseStep>(shared)?;
    let x = CpInputs {
        basis: &shared.basis,
        aux,
        dims: &dims.eri,
        manager: eri.fitted()?,
        e_nuc: shared.e_nuc,
        pool: shared.host_pool(),
        origin: ORIGIN,
        n_atom: dims.n_atom,
        orbitals,
        sets: &out.sets,
        h: part(h.h(), 0, h.h().len()),
        c: part(casscf.c(), 0, casscf.c().len()),
        vectors: part(casscf.vectors(), 0, casscf.vectors().len()),
        energies: casscf.energies(),
        weights,
        one_hot: stacks.one_hot(),
        tolerance: options.response_tolerance,
        dynamic,
        corrections: !super::corrections_off(),
        stacks: CpStacks {
            rhs: [stacks.rhs_orbital(), stacks.rhs_ci(), stacks.rhs_theta()],
            root_rhs: stacks.root_rhs(),
            hamiltonian: stacks.hamiltonian(),
            energy_x: stacks.energy_x(),
            z_g_x: stacks.z_g_x(),
        },
        z: cp_z(qd.as_deref(), z.as_deref()),
    };
    // g_s·λ^x, and beside a QD [nevpt2] each root's D_x a_r past it.
    let half = out.g_lambda.len() / if qd.is_some() { 2 } else { 1 };
    let (g_lambda, d_a) = out.g_lambda.split_at_mut(half);
    let mut into = CpOutput {
        lambda_orbital: &mut out.lambda_orbital,
        lambda_ci: &mut out.lambda_ci,
        lambda_theta: &mut out.lambda_theta,
        response: &mut out.response,
        field: &mut out.field,
        field_terms: &mut out.field_terms,
        terms: &mut out.terms,
        products: &mut out.products,
        residuals: &mut out.residuals,
        g_lambda,
        d_a,
        rho: &mut out.rho,
        columns: out.columns,
    };
    // Beside a QD [nevpt2] the CP columns alone: the root's terms are
    // nevpt2_hessian_response's (`docs/nevpt2_hessian.md`, "Steps").
    if run == CpRun::Columns {
        if !kept.is_empty() {
            let further = (&kept[..], &mut out.pairs_h_lambda[..]);
            return cp_pair_columns(x, held, (t, scratch), further, &mut into);
        }
        return cp_columns(x, held, (t, scratch), &mut into);
    }
    let first = |to: (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
        every_first(shared, aux, &store, to);
    };
    cp_response(x, held, (t, scratch), first, &mut into)
}

/// Each of the `pairs` coupling pairs' kept (Z, z, Θ),
/// `nevpt2_eigenvector_response`'s.
///
/// # Errors
/// `InvalidConfig` for a pair the plan keeps no multipliers of.
fn kept_pairs(
    ev: Option<&Nevpt2EigenvectorResponseOutput>,
    pairs: usize,
) -> Result<Vec<[&[f64]; 3]>> {
    (0..pairs)
        .map(|at| {
            let pair = ev.and_then(|ev| ev.pair(at)).ok_or_else(|| {
                Error::config(format!(
                    "the {} step: coupling pair {at}'s multipliers are \
                     nevpt2_eigenvector_response's under coupling_pairs, which the plan does \
                     not keep",
                    CasscfHessianResponseStep::NAME
                ))
            })?;
            Ok([pair.z, pair.z_ci, pair.theta])
        })
        .collect()
}

/// The multipliers the columns are at: the QD Lagrangian's z, mix and
/// roots' solves (`qd`) in `casscf_response`'s place (`z`), none with
/// neither.
fn cp_z<'a>(
    qd: Option<&'a Nevpt2ResponseOutput>,
    z: Option<&'a CasscfResponseOutput>,
) -> Option<CpZ<'a>> {
    match (qd, z) {
        (Some(l), _) => {
            let (z_o, z_c) = l.multipliers();
            Some(CpZ {
                z_o: part(z_o, 0, z_o.len()),
                z_c: part(z_c, 0, z_c.len()),
                theta: l.theta(0),
                mix: l.mix(0),
                roots: l.roots(),
            })
        }
        (None, Some(z)) => {
            let (z_o, z_c) = z.z();
            Some(CpZ {
                z_o: part(z_o, 0, z_o.len()),
                z_c: part(z_c, 0, z_c.len()),
                theta: z.theta(),
                mix: z.mix(),
                roots: z.roots(),
            })
        }
        (None, None) => None,
    }
}
