//! `DfHessian<Casscf>`'s files (the parent module's "Its files") and, in
//! [`response`], `casscf_hessian_response`'s (its module's), in a module
//! of their own beside the steps, which would pass their length's cap
//! with them.

use fb_ci::strings::StringSet;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;

use super::{TERMS, beside_qd, stack_columns};
use crate::bus::{Config, Dims};
use crate::files::{File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::hessian::df::DfHessianOutput;
use crate::steps::hessian_response::DIPOLE;

mod response;
pub(super) use response::response_files;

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

/// The extents the files' shapes are of: `n` orbitals, `q` aux functions,
/// `x` Cartesians, `nx` columns a stack ([`stack_columns`]), `r` roots,
/// `dim` determinants a root and `count` pairs.
struct Extents {
    n: usize,
    q: usize,
    x: usize,
    nx: usize,
    r: usize,
    dim: usize,
    count: usize,
}

impl Extents {
    /// The run's, none where `[casscf]` names no space.
    fn new(config: &Config, dims: &Dims) -> Option<Self> {
        let casscf = config.options::<CasscfStep>();
        let space = casscf.space(config, dims).ok()?;
        let (na, nb) = space.electrons;
        let dim = [na, nb]
            .map(|e| StringSet::new(space.n_act, e).map_or(0, |s| s.count()))
            .iter()
            .product();
        Some(Self {
            n: dims.n_ao,
            q: dims.eri.n_aux,
            x: 3 * dims.n_atom,
            nx: stack_columns(dims.n_atom),
            r: casscf.nroots,
            dim,
            count: Pairs::new(dims.n_ao, space.n_core, space.n_act).map_or(0, |p| p.count()),
        })
    }
}

/// One host array's file of `DfHessian<Casscf>`.
fn array(
    name: &'static str,
    shape: &[usize],
    c_order: bool,
    held: HostArray<DfHessianOutput>,
) -> File<DfHessianOutput> {
    File::host(name, shape.to_vec(), c_order, held)
}

/// The step's files (the module doc's "Its files"), none where `[casscf]`
/// names no space, which setup refuses first.
pub(super) fn hessian_files(config: &Config, dims: &Dims) -> Vec<File<DfHessianOutput>> {
    let casscf = config.options::<CasscfStep>();
    let Some(e) = Extents::new(config, dims) else {
        return Vec::new();
    };
    let r = e.r;
    let mut files = one_root(&e);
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
            files.extend(zeta_files(&e, every, dynamic));
        }
        files.extend(average_files(&e, theta, root_theta));
        if dynamic {
            files.extend(dynamic_files(&e));
        }
    }
    files
}

/// The files of any count of roots: the pieces, W_PQ, D and W, the
/// stacks and the field's connection.
fn one_root(e: &Extents) -> Vec<File<DfHessianOutput>> {
    let &Extents {
        n,
        q,
        x,
        nx,
        r,
        dim,
        count,
    } = e;
    Vec::from([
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
        array(
            FIELD_CONNECTION,
            &[x, DIPOLE],
            true,
            (|o| &o.field_connection, |o| &mut o.field_connection),
        ),
    ])
}

/// Beside a QD `[nevpt2]` ζ's shares' files, at `every` pairs, then at
/// `CouplingPairs` every pair's parts', a pair a row
/// ([`coupling_dw::files`](super::coupling_dw::files)), z·G_s^x's among
/// them at `dynamic` weights.
fn zeta_files(e: &Extents, every: usize, dynamic: bool) -> Vec<File<DfHessianOutput>> {
    let &Extents {
        n,
        q,
        x,
        nx,
        r,
        dim,
        count,
    } = e;
    let mut files = Vec::from([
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
    files
}

/// A state average's files: the Θ right-hand sides', `theta` pairs, and
/// the root's own right-hand sides', its Θ's `root_theta` pairs.
fn average_files(e: &Extents, theta: usize, root_theta: usize) -> [File<DfHessianOutput>; 4] {
    let &Extents {
        nx, r, dim, count, ..
    } = e;
    [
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
    ]
}

/// Dynamic weights' files: z·G_s^x's, every root's stacks' where the
/// step holds them, not walked, and E_s^(x)'s.
fn dynamic_files(e: &Extents) -> [File<DfHessianOutput>; 6] {
    let &Extents {
        n,
        nx,
        r,
        dim,
        count,
        ..
    } = e;
    // Every root's stacks where the step holds them, not walked.
    let resident = |o: &DfHessianOutput| !o.walked;
    [
        array(Z_G_X, &[r, nx], false, (|o| &o.z_g_x, |o| &mut o.z_g_x)),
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
    ]
}
