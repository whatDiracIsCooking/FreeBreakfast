//! `DfHessian<Casscf>`'s files (the parent module's "Its files") and
//! `casscf_hessian_response`'s (its module's), in a module of their own
//! beside the steps, which would pass their length's cap with them.

use fb_ci::strings::StringSet;
use fb_core::error_handling::Error;
use fb_mcscf::df_hessian::DYNAMIC_TERMS;
use fb_mcscf::hessian_response::RESPONSE_TERMS;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;
use serde::Deserialize;
use serde_json::json;

use super::files::{CasscfHessianResponseOutput, FIELD_TERMS};
use super::response::CasscfHessianResponseStep;
use super::{TERMS, beside_qd, stack_columns};
use crate::bus::{Config, Dims};
use crate::files::{File, HostArray, read_back};
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::hessian::df::DfHessianOutput;
use crate::steps::hessian_response::DIPOLE;

/// The pieces' file, `7 × 3 n_atom × 3 n_atom` in C order.
const TERMS_FILE: &str = "casscf_explicit_hessian.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT: &str = "casscf_hessian_metric_weight.npy";
/// D and W's file, `n_ao × n_ao × 2`.
const DENSITIES: &str = "casscf_hessian_densities.npy";
/// F^[x]'s file, `n_mo × n_mo × n_x`, `n_x` the stacks' [`stack_columns`].
const FOCK: &str = "casscf_fock_derivative.npy";
/// The orbital right-hand sides' file, the pairs × `n_x`.
const RHS_ORBITAL: &str = "casscf_rhs_orbital.npy";
/// The CI right-hand sides' file, `dim × nroots × n_x`.
const RHS_CI: &str = "casscf_rhs_ci.npy";
/// H̃^x's file, `nroots × nroots × n_x`.
const HAMILTONIAN: &str = "casscf_hamiltonian_derivative.npy";
/// The field's connection's file, `3 n_atom × 3` in C order.
const FIELD_CONNECTION: &str = "casscf_field_connection.npy";
/// A state average's Θ right-hand sides' file, the rotating pairs ×
/// `n_x`.
const RHS_THETA: &str = "casscf_rhs_theta.npy";
/// A state average's root's own right-hand sides' files, as the
/// average's.
const ROOT_RHS: [&str; 3] = [
    "casscf_root_rhs_orbital.npy",
    "casscf_root_rhs_ci.npy",
    "casscf_root_rhs_theta.npy",
];

/// Beside a QD `[nevpt2]` ζ's shares' files: ∂²T/∂R∂R, `3 n_atom × 3
/// n_atom` in C order, and ∂²T/∂R∂λ, `count + dim nroots + nroots (nroots
/// − 1) / 2` a coordinate × `3 n_atom`.
const ZETA: [&str; 2] = ["casscf_zeta_skeleton.npy", "casscf_zeta_mixed.npy"];

/// With dynamic weights every root's one-hot F^\[x\], orbital, CI and Θ
/// stacks' files, a root the last axis, held where the step holds every
/// root's: not where it walked a root at a time.
const ROOTS: [&str; 4] = [
    "casscf_roots_fock_derivative.npy",
    "casscf_roots_rhs_orbital.npy",
    "casscf_roots_rhs_ci.npy",
    "casscf_roots_rhs_theta.npy",
];
/// With dynamic weights E_s^(x) + V_nn^x's file, then the field's E_s^(F),
/// `nroots × n_x`.
const ENERGY_X: &str = "casscf_energy_derivative.npy";
/// With dynamic weights z·G_s^x's file, `nroots × n_x`.
const Z_G_X: &str = "casscf_roots_z_rhs.npy";

/// The step's files (the module doc's "Its files"), none where `[casscf]`
/// names no space, which setup refuses first.
#[expect(
    clippy::too_many_lines,
    reason = "a table of the step's files, one entry a file with its shape and its home"
)]
pub(super) fn hessian_files(config: &Config, dims: &Dims) -> Vec<File<DfHessianOutput>> {
    let casscf = config.options::<CasscfStep>();
    let Ok(space) = casscf.space(config, dims) else {
        return Vec::new();
    };
    let (n, q, x, r) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom, casscf.nroots);
    let nx = stack_columns(dims.n_atom);
    let (na, nb) = space.electrons;
    let dim = [na, nb]
        .map(|e| StringSet::new(space.n_act, e).map_or(0, |s| s.count()))
        .iter()
        .product();
    let count = Pairs::new(n, space.n_core, space.n_act).map_or(0, |p| p.count());
    let array = |name, shape: &[usize], c_order, held: HostArray<DfHessianOutput>| {
        File::host(name, shape.to_vec(), c_order, held)
    };
    let mut files = Vec::from([
        array(
            TERMS_FILE,
            &[TERMS.len(), x, x],
            true,
            (|o| &o.terms, |o| &mut o.terms),
        ),
        array(
            METRIC_WEIGHT,
            &[q, q],
            false,
            (|o| &o.w_pq, |o| &mut o.w_pq),
        ),
        array(
            DENSITIES,
            &[n, n, 2],
            false,
            (|o| &o.densities, |o| &mut o.densities),
        ),
        array(FOCK, &[n, n, nx], false, (|o| &o.fock, |o| &mut o.fock)),
        array(
            RHS_ORBITAL,
            &[count, nx],
            false,
            (|o| &o.rhs_orbital, |o| &mut o.rhs_orbital),
        ),
        array(
            RHS_CI,
            &[dim, r, nx],
            false,
            (|o| &o.rhs_ci, |o| &mut o.rhs_ci),
        ),
        array(
            HAMILTONIAN,
            &[r, r, nx],
            false,
            (|o| &o.hamiltonian, |o| &mut o.hamiltonian),
        ),
    ]);
    files.push(array(
        FIELD_CONNECTION,
        &[x, DIPOLE],
        true,
        (|o| &o.field_connection, |o| &mut o.field_connection),
    ));
    if r > 1 {
        let dynamic = casscf.dynamic_weights_beta.is_some();
        let Ok(weights) = resolved(&casscf.weights, r, None) else {
            return files;
        };
        // With dynamic weights every pair rotates, at the average's and
        // at the mix's; one-hot, root I's pair with each other root; at a
        // QD state's ρ every pair, zero where it does not rotate.
        let (every, qd) = (r * (r - 1) / 2, beside_qd(config));
        let (theta, root_theta) = if dynamic {
            (every, every)
        } else {
            let theta = rotating_pairs(&weights).filter(|&p| p).count();
            (theta, if qd { every } else { r - 1 })
        };
        if qd {
            files.extend([
                array(ZETA[0], &[x, x], true, (|o| &o.zeta[0], |o| &mut o.zeta[0])),
                array(
                    ZETA[1],
                    &[count + dim * r + every, x],
                    false,
                    (|o| &o.zeta[1], |o| &mut o.zeta[1]),
                ),
            ]);
            // At `CouplingPairs` every pair's parts, a pair a row.
            let lens = [TERMS.len() * x * x, q * q, 2 * n * n, x * x];
            let [terms, w_pq, densities, skeleton] = lens;
            let mixed = (count + dim * r + every) * x;
            let rhs = [count, dim * r, every].map(|len| len * nx);
            let lens = [
                terms, w_pq, densities, skeleton, mixed, rhs[0], rhs[1], rhs[2],
            ];
            let z_g_x = if dynamic { r * nx } else { 0 };
            files.extend(super::coupling_dw::files(lens, every, z_g_x));
        }
        files.extend([
            array(
                RHS_THETA,
                &[theta, nx],
                false,
                (|o| &o.rhs_theta, |o| &mut o.rhs_theta),
            ),
            array(
                ROOT_RHS[0],
                &[count, nx],
                false,
                (|o| &o.root_rhs[0], |o| &mut o.root_rhs[0]),
            ),
            array(
                ROOT_RHS[1],
                &[dim, r, nx],
                false,
                (|o| &o.root_rhs[1], |o| &mut o.root_rhs[1]),
            ),
            array(
                ROOT_RHS[2],
                &[root_theta, nx],
                false,
                (|o| &o.root_rhs[2], |o| &mut o.root_rhs[2]),
            ),
        ]);
        if dynamic {
            files.push(array(
                Z_G_X,
                &[r, nx],
                false,
                (|o| &o.z_g_x, |o| &mut o.z_g_x),
            ));
            // Every root's stacks where the step holds them, not walked.
            let resident = |o: &DfHessianOutput| !o.walked;
            files.extend([
                array(
                    ROOTS[0],
                    &[n, n, nx, r],
                    false,
                    (|o| &o.roots[0], |o| &mut o.roots[0]),
                )
                .kept(resident),
                array(
                    ROOTS[1],
                    &[count, nx, r],
                    false,
                    (|o| &o.roots[1], |o| &mut o.roots[1]),
                )
                .kept(resident),
                array(
                    ROOTS[2],
                    &[dim, r, nx, r],
                    false,
                    (|o| &o.roots[2], |o| &mut o.roots[2]),
                )
                .kept(resident),
                array(
                    ROOTS[3],
                    &[r - 1, nx, r],
                    false,
                    (|o| &o.roots[3], |o| &mut o.roots[3]),
                )
                .kept(resident),
                array(
                    ENERGY_X,
                    &[r, nx],
                    false,
                    (|o| &o.energy_x, |o| &mut o.energy_x),
                ),
            ]);
        }
    }
    files
}

/// The fields of `casscf_hessian_response.json` a load reads; a record
/// of another count of columns is refused.
#[derive(Deserialize)]
struct Record {
    rho: f64,
    products: Vec<usize>,
    residuals: Vec<f64>,
}

/// The record's name.
const RECORD: &str = "casscf_hessian_response.json";

/// `casscf_hessian_response`'s files (its module's "Its files"), none
/// where `[casscf]` names no space, which setup refuses first.
#[expect(
    clippy::too_many_lines,
    reason = "a table of the step's files, one entry a file with its shape and its home"
)]
pub(super) fn response_files(
    config: &Config,
    dims: &Dims,
) -> Vec<File<CasscfHessianResponseOutput>> {
    let n3 = 3 * dims.n_atom;
    let casscf = config.options::<CasscfStep>();
    let Ok(space) = casscf.space(config, dims) else {
        return Vec::new();
    };
    let r = casscf.nroots;
    let nx = stack_columns(dims.n_atom);
    let (na, nb) = space.electrons;
    let dim: usize = [na, nb]
        .map(|e| StringSet::new(space.n_act, e).map_or(0, |s| s.count()))
        .iter()
        .product();
    let count = Pairs::new(dims.n_ao, space.n_core, space.n_act).map_or(0, |p| p.count());
    let response: HostArray<CasscfHessianResponseOutput> = (|o| &o.response, |o| &mut o.response);
    let orbital: HostArray<CasscfHessianResponseOutput> =
        (|o| &o.lambda_orbital, |o| &mut o.lambda_orbital);
    let ci: HostArray<CasscfHessianResponseOutput> = (|o| &o.lambda_ci, |o| &mut o.lambda_ci);
    let mut files = Vec::from([
        File::<CasscfHessianResponseOutput>::record(
            RECORD,
            |out, _| {
                json!({
                    "rho": out.rho,
                    "products": out.products.to_vec(),
                    "residuals": out.residuals.to_vec(),
                })
            },
            |out, _, record| {
                let r: Record = read_back::<CasscfHessianResponseStep, _>(RECORD, record)?;
                if r.products.len() != out.products.len()
                    || r.residuals.len() != out.residuals.len()
                {
                    return Err(Error::config(format!(
                        "[{}] load = true: '{RECORD}' holds {} columns, not the stacks' {}",
                        CasscfHessianResponseStep::TABLE,
                        r.products.len(),
                        out.products.len()
                    )));
                }
                out.rho = r.rho;
                out.products.copy_from_slice(&r.products);
                out.residuals.copy_from_slice(&r.residuals);
                Ok(())
            },
        ),
        File::host(
            "casscf_response_hessian.npy",
            Vec::from([n3, n3]),
            true,
            response,
        ),
        File::host(
            "casscf_lambda_orbital.npy",
            Vec::from([count, nx]),
            false,
            orbital,
        ),
        File::host("casscf_lambda_ci.npy", Vec::from([dim, r, nx]), false, ci),
    ]);
    let field: HostArray<CasscfHessianResponseOutput> = (|o| &o.field, |o| &mut o.field);
    files.push(File::host(
        "casscf_response_field.npy",
        Vec::from([n3, DIPOLE]),
        true,
        field,
    ));
    if r > 1 {
        let Ok(weights) = resolved(&casscf.weights, r, None) else {
            return files;
        };
        // With dynamic weights every pair rotates: the converged weights
        // differ wherever the energies do.
        let dynamic = casscf.dynamic_weights_beta.is_some();
        let theta = if dynamic {
            r * (r - 1) / 2
        } else {
            rotating_pairs(&weights).filter(|&p| p).count()
        };
        let lambda_theta: HostArray<CasscfHessianResponseOutput> =
            (|o| &o.lambda_theta, |o| &mut o.lambda_theta);
        let terms: HostArray<CasscfHessianResponseOutput> = (|o| &o.terms, |o| &mut o.terms);
        let named = RESPONSE_TERMS.len() + if dynamic { DYNAMIC_TERMS.len() } else { 0 };
        files.extend([
            File::host(
                "casscf_lambda_theta.npy",
                Vec::from([theta, nx]),
                false,
                lambda_theta,
            ),
            File::host(
                "casscf_response_terms.npy",
                Vec::from([named, n3, n3]),
                true,
                terms,
            ),
        ]);
        let field_terms: HostArray<CasscfHessianResponseOutput> =
            (|o| &o.field_terms, |o| &mut o.field_terms);
        let field_named = FIELD_TERMS.len() + if dynamic { DYNAMIC_TERMS.len() } else { 0 };
        files.push(File::host(
            "casscf_response_field_terms.npy",
            Vec::from([field_named, n3, DIPOLE]),
            true,
            field_terms,
        ));
        if dynamic {
            let g_lambda: HostArray<CasscfHessianResponseOutput> =
                (|o| &o.g_lambda, |o| &mut o.g_lambda);
            // Beside a QD [nevpt2] each root's D_x a_r past g_s·λ^x.
            let shape = match beside_qd(config) {
                true => Vec::from([r, nx, 2]),
                false => Vec::from([r, nx]),
            };
            files.push(File::host("casscf_g_lambda.npy", shape, false, g_lambda));
            // Under CouplingPairs each pair's z·H_r·λ^x, then the state's.
            let pairs: HostArray<CasscfHessianResponseOutput> =
                (|o| &o.pairs_h_lambda, |o| &mut o.pairs_h_lambda);
            let shape = Vec::from([r, nx, r * (r - 1) / 2 + 1]);
            files.push(
                File::host("casscf_pairs_h_lambda.npy", shape, false, pairs)
                    .kept(|o| !o.pairs_h_lambda.is_empty()),
            );
        }
    }
    files
}
