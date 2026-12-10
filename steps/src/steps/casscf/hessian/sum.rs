//! `casscf_hessian` (`docs/casscf_hessian.md`, "Steps"), a host step and
//! gpu0's eigensolve: the host's one-electron, overlap, metric and
//! nuclear terms at `casscf_df_hessian`'s D, W and W_PQ, the sum with its
//! device pieces and `casscf_hessian_response`'s response, its asymmetry
//! and symmetrized form, its sum rule, where the field runs the dipole
//! derivative, and the harmonic analysis with, where it runs, the IR
//! intensities.
//!
//! **Its files** (the parent module's "Its files"), on by default where
//! planned: `hessian.npy`, the symmetrized total, symmetric, so its
//! Fortran order is its rows', and `hessian.json`, as the DF-RHF
//! Hessian's (`docs/hessian.md`, "What a run writes"), whose `asymmetry`,
//! `sum_rule`, `energy` (the root's), `gradient_norm` (the CASSCF's ‖g‖),
//! `root`, `weights` (with dynamic weights the converged ones), of a
//! state average `z` (`casscf_response`'s `products`, all of them, and
//! largest true `residual`) and with dynamic weights
//! `dynamic_weights_beta` and `mix` (v), and of one root and of a state
//! average's root at distinct fixed weights `dipole_derivative` (`3
//! n_atom` rows of three, e), a load reads, refusing another root, count
//! of roots, β or count of rows (at a pair of equal weights or with
//! dynamic weights none yet, its `notice` naming the issues that add
//! it), and
//! whose `cp` (the CP columns' `products`, all of them, largest unreduced
//! `residual` and the probe's `rho`), `frequencies`, `intensities` (where
//! `dipole_derivative` is written, each internal mode's in km/mol) and
//! `terms` are a report's: a loaded step runs the harmonic analysis again
//! on the total it read, the intensities from the `dipole_derivative` it
//! read. A load beside `[hessian] terms` is refused at setup.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::r_moment_gradient::moment_gradient;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use super::df::CasscfDfHessianStep;
use super::fields;
pub use super::files::CasscfHessianOutput;
use super::files::{DW_TERMS, SA_TERMS, TERMS};
use super::response::CasscfHessianResponseStep;
use super::total::total_files;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::root;
use crate::steps::hessian::sum::HessianStep;
use crate::steps::hessian::{ORIGIN, harmonic_layout, sum_rule};
use crate::steps::hessian_response::DIPOLE;
use crate::steps::{Entry, GPU0, StepKind, aux_basis};

/// The `casscf_hessian` step: a host step and gpu0's eigensolve under its
/// lock (`docs/casscf_hessian.md`, "The state-specific Hessian", "The
/// state-averaged Hessian"):
///
/// ```text
/// d²E/dx dy   = E_xy + E_xλ λ^y                                one root
/// d²E_I/dx dy = L_xy + L_xλ λ^y + λ^xᵀ L_λy + λ^xᵀ L_λλ λ^y    a state average's root I
/// ```
///
/// E_xy (of a state average's root L_xy, E_xy at the Lagrangian with z's
/// part folded in) `casscf_df_hessian`'s device pieces and, on the host
/// pool, `Σ D (T + V)^xy`, `−Σ W S^xy`, `Σ W_PQ (P|Q)^xy` and V_nn^xy at
/// its D, W and W_PQ; the response `casscf_hessian_response`'s, E_xλ λ^y
/// or the root's four terms summed; each `3 n_atom × 3 n_atom` at
/// `x 3 n_atom + y`, `x = 3 A + k`, in hartree/bohr². The step sums them, takes the
/// sum's asymmetry `max |H − Hᵀ|`, keeps its symmetrized form, each
/// pair's mean, takes its sum rule `max |Σ_A H[3 A + k][y]|`, and runs
/// the harmonic analysis on gpu0 as the DF-RHF `hessian` step does. Of
/// one root and of a state average's root at distinct fixed weights it
/// forms the dipole derivative
/// ([`CasscfHessianOutput::dipole_derivative`]), which a load reads, and
/// hands it to the analysis for the IR intensities
/// ([`CasscfHessianOutput::intensities`]). No
/// nuclear gradient is formed, so the frequencies are written whether or
/// not the geometry is stationary.
#[derive(Clone, Copy)]
pub struct CasscfHessianStep;

impl Step<MainBus> for CasscfHessianStep {
    const NAME: &'static str = "casscf_hessian";
    type Output = CasscfHessianOutput;
    type Reads = (
        CasscfStep,
        Option<CasscfResponseStep>,
        CasscfDfHessianStep,
        CasscfHessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfHessianOutput> {
        &bus.casscf_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 (syevd's work at order
    /// `3 n_atom`) and gpu0's lock; the Hessian, the frequencies, the
    /// weights, where the field runs the dipole derivative and the
    /// intensities and, under `[hessian] terms`, the parts (three of one
    /// root, five of a state average's) on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[hessian] terms`; syevd's size
    /// query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfHessianOutput> {
        let terms = shared.options::<HessianStep>().terms;
        if shared.options::<Self>().load && terms {
            return Err(Error::config(format!(
                "[{}] load = true: [hessian] terms = true splits parts no file a load reads \
                 holds; a load reads the total alone",
                Self::TABLE
            )));
        }
        let x = 3 * shared.dims.n_atom;
        let casscf = shared.options::<CasscfStep>();
        let roots = casscf.nroots;
        let beta = casscf.dynamic_weights_beta.filter(|_| roots > 1);
        let names: &[&str] = match (roots > 1, beta.is_some()) {
            (false, _) => &TERMS,
            (true, false) => &SA_TERMS,
            (true, true) => &DW_TERMS,
        };
        // One where the field runs, so the dipole derivative and the
        // intensities are formed; none where not.
        let field = usize::from(fields(&shared.config) > 0);
        let lwork = shared.syevd_lwork(budget, x)?;
        let (device, pinned, _) = harmonic_layout(&shared.dims, lwork);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(CasscfHessianOutput {
            total: budget.heap(x * x),
            terms: terms.then(|| budget.heap(names.len() * x * x)),
            names,
            root: root(&shared.config),
            weights: budget.heap(roots),
            beta,
            mix: budget.heap(if beta.is_some() { roots } else { 0 }),
            z: None,
            frequencies: budget.heap(x),
            modes: 0,
            projected: 0.0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            energy: f64::NAN,
            gradient_norm: f64::NAN,
            cp: (0, f64::NAN, f64::NAN),
            dipole_derivative: budget.heap(field * DIPOLE * x),
            intensities: budget.heap(field * x),
            field: field > 0,
        })
    }

    /// The sum and its checks on the host, then the analysis on gpu0.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the analysis's failures, its
    /// eigensolve's `Numerical`.
    fn compute(
        out: &mut CasscfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        sum_parts(out, view)?;
        dipole_derivative(out, view);
        let casscf = view.read(CasscfStep);
        out.energy = casscf.energies().get(out.root).copied().unwrap_or(f64::NAN);
        out.gradient_norm = casscf.gradient_norm();
        out.weights.copy_from_slice(casscf.weights());
        let z = view.read_optional(CasscfResponseStep);
        if let Some(z) = z.as_ref().filter(|_| out.beta.is_some()) {
            out.mix.copy_from_slice(z.mix());
        }
        out.z = z.map(|z| z.report());
        analyse(out, view, held, scratch)
    }

    /// The total and its checks from the files, then the analysis as a
    /// run's.
    fn load(
        out: &mut CasscfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        analyse(out, view, held, scratch)
    }

    fn write(
        out: &CasscfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The step after the total and its checks, a run's and a load's alike:
/// the CP record and the harmonic analysis on gpu0, with the intensities
/// where the dipole derivative is formed.
///
/// # Errors
/// The analysis's failures, its eigensolve's `Numerical`.
fn analyse(
    out: &mut CasscfHessianOutput,
    view: &View<'_, MainBus, CasscfHessianStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let cp = view.read(CasscfHessianResponseStep);
    let residual = cp.residuals().iter().fold(0.0_f64, |m, r| m.max(*r));
    out.cp = (cp.products().iter().sum(), residual, cp.rho());
    let lwork = held.gpu(GPU0).syevd_lwork(3 * shared.dims.n_atom)?;
    let (_, _, harmonic) = harmonic_layout(&shared.dims, lwork);
    let _harmonic = scope!(info, "harmonic analysis");
    let vibrations = harmonic.analyse(
        held.gpu(GPU0),
        scratch,
        (&shared.molecule.masses(), &shared.molecule.positions()),
        &out.total,
        &mut out.frequencies,
        out.field
            .then_some((&out.dipole_derivative[..], &mut out.intensities[..])),
        None,
    )?;
    (out.modes, out.projected) = (vibrations.modes, vibrations.projected);
    Ok(())
}

/// The parts' sum into `out`, the parts under `[hessian] terms`, its
/// asymmetry, its symmetrized form and its sum rule: the step's work
/// before the harmonic analysis. The total is E_xy and the response,
/// `casscf_hessian_response`'s whole of a state average's root too; the
/// parts are one root's three, or a state average's E_xy and the
/// response's four terms by name.
///
/// # Errors
/// `InvalidConfig` with no `[eri]`.
fn sum_parts(out: &mut CasscfHessianOutput, view: &View<'_, MainBus, CasscfHessianStep>) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<CasscfHessianStep>(shared)?;
    let x = 3 * shared.dims.n_atom;
    let (df, response) = (
        view.read(CasscfDfHessianStep),
        view.read(CasscfHessianResponseStep),
    );
    let (basis, charges) = (&shared.basis, point_charges(&shared.molecule));
    let stage = scope!("one-electron terms");
    let (one_electron, overlap, metric) = shared.host_pool().install(|| {
        let mut one = kinetic_hessian(basis, df.d());
        let potential = potential_en_hessian(basis, &charges, df.d());
        one.iter_mut().zip(&potential).for_each(|(t, v)| *t += v);
        (
            one,
            overlap_hessian(basis, df.energy_weighted()),
            metric_hessian(aux, df.w()),
        )
    });
    drop(stage);
    let _sum = scope!("sum and symmetrize");
    let nuclear = fb_basis::molecule::nuclear_repulsion_hessian(&shared.molecule);
    let pieces: Vec<(&str, &[f64])> = df.terms().collect();
    let piece = |name: &str, i: usize| -> f64 {
        (pieces.iter().find(|(n, _)| *n == name)).map_or(0.0, |(_, p)| p[i])
    };
    let part = |t: usize, i: usize| match t {
        0 => {
            one_electron[i]
                + metric[i]
                + nuclear[i]
                + [
                    "three_center",
                    "coulomb_cross",
                    "exchange_cross",
                    "active_cross",
                ]
                .iter()
                .map(|name| piece(name, i))
                .sum::<f64>()
        }
        1 => {
            -overlap[i]
                + ["connection_second", "connection_fock", "connection_twice"]
                    .iter()
                    .map(|name| piece(name, i))
                    .sum::<f64>()
        }
        _ => response.response()[i],
    };
    for (i, h) in out.total.iter_mut().enumerate() {
        *h = (0..TERMS.len()).map(|t| part(t, i)).sum();
    }
    // A state average's parts by name: E_xy's two, then the response's.
    let names = out.names;
    let response_terms: Vec<(&str, &[f64])> = response.terms().collect();
    let named = |t: usize, i: usize| match names[t] {
        "explicit" | "connection" | "response" => part(t, i),
        "exy" => part(0, i) + part(1, i),
        name => (response_terms.iter().find(|(n, _)| *n == name)).map_or(0.0, |(_, p)| p[i]),
    };
    if let Some(terms) = out.terms.as_mut() {
        for (t, term) in terms.chunks_exact_mut(x * x).enumerate() {
            for (i, v) in term.iter_mut().enumerate() {
                *v = named(t, i);
            }
        }
    }
    // The asymmetry, then the symmetrized form: each pair's mean, the same
    // sum on both sides.
    out.asymmetry = 0.0;
    for r in 0..x {
        for c in r + 1..x {
            let (a, b) = (out.total[r * x + c], out.total[c * x + r]);
            out.asymmetry = out.asymmetry.max((a - b).abs());
            let mean = 0.5 * (a + b);
            out.total[r * x + c] = mean;
            out.total[c * x + r] = mean;
        }
    }
    out.sum_rule = sum_rule(&out.total, x);
    Ok(())
}

/// The dipole derivative into `out` ([`CasscfHessianOutput::dipole_derivative`]),
/// wherever the field runs ([`super::fields`]): the dipole integrals'
/// derivative at `casscf_df_hessian`'s D^AO on the host pool (at a state
/// average the Lagrangian's relaxed D, so with z's part in), its field
/// connection, `casscf_hessian_response`'s field block and the nuclei's
/// charges; nothing where the field runs no column.
fn dipole_derivative(out: &mut CasscfHessianOutput, view: &View<'_, MainBus, CasscfHessianStep>) {
    if out.dipole_derivative.is_empty() {
        return;
    }
    let shared = view.shared();
    let (df, response) = (
        view.read(CasscfDfHessianStep),
        view.read(CasscfHessianResponseStep),
    );
    let _dipole = scope!("dipole derivative");
    let explicit = shared
        .host_pool()
        .install(|| moment_gradient(&shared.basis, ORIGIN, 1, df.d()));
    let atoms = shared.molecule.atoms();
    let (connection, field) = (df.field_connection(), response.field());
    for (i, d) in out.dipole_derivative.iter_mut().enumerate() {
        let (coordinate, c) = (i / DIPOLE, i % DIPOLE);
        let nucleus = if coordinate % 3 == c {
            f64::from(fb_basis::molecule::nuclear_charge(&atoms[coordinate / 3]))
        } else {
            0.0
        };
        *d = nucleus - (explicit[i] + connection[i] + field[i]);
    }
}

/// `hessian.json` and `hessian.npy` (the module doc's "Its files").
impl Entry for CasscfHessianStep {
    type Options = crate::StepTable;
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CasscfHessianOutput>> {
        total_files(dims)
    }

    fn lines(out: &CasscfHessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
        let modes = out.frequencies();
        Vec::from([format!(
            "casscf_hessian: root {}: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, \
             sum rule {:.2e} at |g| = {:.1e}; {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid \
             motions' eigenvalues {:.1e} of the largest",
            out.root,
            out.asymmetry,
            out.sum_rule,
            out.gradient_norm,
            modes.len(),
            modes.first().copied().unwrap_or(0.0),
            modes.last().copied().unwrap_or(0.0),
            out.projected
        )])
    }
}
