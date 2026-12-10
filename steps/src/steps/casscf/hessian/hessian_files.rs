//! `casscf_df_hessian`'s files (the parent module's "Its files"), in a
//! module of their own beside the step, which would pass its length's cap
//! with them.

use fb_ci::strings::StringSet;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;

use super::{CasscfDfHessianOutput, TERMS};
use crate::bus::{Config, Dims};
use crate::files::{File, HostArray};
use crate::steps::casscf::CasscfStep;

/// The pieces' file, `7 × 3 n_atom × 3 n_atom` in C order.
const TERMS_FILE: &str = "casscf_explicit_hessian.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT: &str = "casscf_hessian_metric_weight.npy";
/// D and W's file, `n_ao × n_ao × 2`.
const DENSITIES: &str = "casscf_hessian_densities.npy";
/// F^[x]'s file, `n_mo × n_mo × 3 n_atom`.
const FOCK: &str = "casscf_fock_derivative.npy";
/// The orbital right-hand sides' file, the pairs × `3 n_atom`.
const RHS_ORBITAL: &str = "casscf_rhs_orbital.npy";
/// The CI right-hand sides' file, `dim × nroots × 3 n_atom`.
const RHS_CI: &str = "casscf_rhs_ci.npy";
/// H̃^x's file, `nroots × nroots × 3 n_atom`.
const HAMILTONIAN: &str = "casscf_hamiltonian_derivative.npy";
/// A state average's Θ right-hand sides' file, the rotating pairs × `3
/// n_atom`.
const RHS_THETA: &str = "casscf_rhs_theta.npy";
/// A state average's root's own right-hand sides' files, as the
/// average's.
const ROOT_RHS: [&str; 3] = [
    "casscf_root_rhs_orbital.npy",
    "casscf_root_rhs_ci.npy",
    "casscf_root_rhs_theta.npy",
];

/// With dynamic weights every root's one-hot F^\[x\], orbital, CI and Θ
/// stacks' files, a root the last axis.
const ROOTS: [&str; 4] = [
    "casscf_roots_fock_derivative.npy",
    "casscf_roots_rhs_orbital.npy",
    "casscf_roots_rhs_ci.npy",
    "casscf_roots_rhs_theta.npy",
];
/// With dynamic weights E_s^(x) + V_nn^x's file, `nroots × 3 n_atom`.
const ENERGY_X: &str = "casscf_energy_derivative.npy";

/// The step's files (the module doc's "Its files"), none where `[casscf]`
/// names no space, which setup refuses first.
pub(super) fn hessian_files(config: &Config, dims: &Dims) -> Vec<File<CasscfDfHessianOutput>> {
    let casscf = config.options::<CasscfStep>();
    let Ok(space) = casscf.space(config, dims) else {
        return Vec::new();
    };
    let (n, q, x, r) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom, casscf.nroots);
    let (na, nb) = space.electrons;
    let dim = [na, nb]
        .map(|e| StringSet::new(space.n_act, e).map_or(0, |s| s.count()))
        .iter()
        .product();
    let count = Pairs::new(n, space.n_core, space.n_act).map_or(0, |p| p.count());
    let array = |name, shape: &[usize], c_order, held: HostArray<CasscfDfHessianOutput>| {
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
        array(FOCK, &[n, n, x], false, (|o| &o.fock, |o| &mut o.fock)),
        array(
            RHS_ORBITAL,
            &[count, x],
            false,
            (|o| &o.rhs_orbital, |o| &mut o.rhs_orbital),
        ),
        array(
            RHS_CI,
            &[dim, r, x],
            false,
            (|o| &o.rhs_ci, |o| &mut o.rhs_ci),
        ),
        array(
            HAMILTONIAN,
            &[r, r, x],
            false,
            (|o| &o.hamiltonian, |o| &mut o.hamiltonian),
        ),
    ]);
    if r > 1 {
        let dynamic = casscf.dynamic_weights_beta.is_some();
        let Ok(weights) = resolved(&casscf.weights, r, None) else {
            return files;
        };
        // With dynamic weights every pair rotates, at the average's and
        // at the mix's; one-hot, root I's pair with each other root.
        let every = r * (r - 1) / 2;
        let (theta, root_theta) = if dynamic {
            (every, every)
        } else {
            (rotating_pairs(&weights).filter(|&p| p).count(), r - 1)
        };
        files.extend([
            array(
                RHS_THETA,
                &[theta, x],
                false,
                (|o| &o.rhs_theta, |o| &mut o.rhs_theta),
            ),
            array(
                ROOT_RHS[0],
                &[count, x],
                false,
                (|o| &o.root_rhs[0], |o| &mut o.root_rhs[0]),
            ),
            array(
                ROOT_RHS[1],
                &[dim, r, x],
                false,
                (|o| &o.root_rhs[1], |o| &mut o.root_rhs[1]),
            ),
            array(
                ROOT_RHS[2],
                &[root_theta, x],
                false,
                (|o| &o.root_rhs[2], |o| &mut o.root_rhs[2]),
            ),
        ]);
        if dynamic {
            files.extend([
                array(
                    ROOTS[0],
                    &[n, n, x, r],
                    false,
                    (|o| &o.roots[0], |o| &mut o.roots[0]),
                ),
                array(
                    ROOTS[1],
                    &[count, x, r],
                    false,
                    (|o| &o.roots[1], |o| &mut o.roots[1]),
                ),
                array(
                    ROOTS[2],
                    &[dim, r, x, r],
                    false,
                    (|o| &o.roots[2], |o| &mut o.roots[2]),
                ),
                array(
                    ROOTS[3],
                    &[r - 1, x, r],
                    false,
                    (|o| &o.roots[3], |o| &mut o.roots[3]),
                ),
                array(
                    ENERGY_X,
                    &[r, x],
                    false,
                    (|o| &o.energy_x, |o| &mut o.energy_x),
                ),
            ]);
        }
    }
    files
}
