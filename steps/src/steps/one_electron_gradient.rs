//! The one-electron part of the closed-shell gradient, at the SCF's
//! converged orbitals: `Σ D dT`, `Σ D dV`, `−Σ W dS` and the nuclear
//! repulsion's derivative, each `n_atom × 3` in hartree/bohr at `3 A + k`,
//! in the atoms' order (`docs/gradient.md`, "The equations"). D is the
//! SCF's host copy; W = 2 C_occ diag(ε_occ) C_occᵀ is formed on the host
//! into the step's pinned scratch from the SCF's host orbitals and
//! energies. The three derivatives are `fb-integrals-host`'s, each
//! contracted with its matrix inside the host integrals' pool, and write
//! nothing but their `n_atom × 3`. A host step: no GPU, no library, no
//! lock, so the executor runs it beside the device work.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_integrals_host::v_potential_en::PointCharge;

use crate::bus::{MainBus, Shared};
use crate::steps::scf::ScfStep;
use crate::steps::{GPU0, staging};

/// The step.
#[derive(Clone, Copy)]
pub struct OneElectronGradientStep;

/// The four terms on the host, each `n_atom × 3` at `3 A + k`, hartree/bohr.
pub struct OneElectronGradientOutput {
    kinetic: HeapSlab<f64>,
    potential: HeapSlab<f64>,
    overlap: HeapSlab<f64>,
    nuclear_repulsion: HeapSlab<f64>,
}

impl OneElectronGradientOutput {
    /// `Σ_μν D_μν ∂T_μν/∂R_Ak`.
    #[must_use]
    pub fn kinetic(&self) -> &[f64] {
        &self.kinetic
    }

    /// `Σ_μν D_μν ∂V_μν/∂R_Ak`, the nuclei's own motion included.
    #[must_use]
    pub fn potential(&self) -> &[f64] {
        &self.potential
    }

    /// `−Σ_μν W_μν ∂S_μν/∂R_Ak`, the sign included.
    #[must_use]
    pub fn overlap(&self) -> &[f64] {
        &self.overlap
    }

    /// `∂V_nn/∂R_Ak`.
    #[must_use]
    pub fn nuclear_repulsion(&self) -> &[f64] {
        &self.nuclear_repulsion
    }
}

/// W = 2 C_occ diag(ε_occ) C_occᵀ into `w`, `n × n` column-major, from
/// `c`, `n × n` column-major, its first `n_occ` columns the occupied
/// orbitals, and their energies `epsilon`: the lower triangle summed, the
/// upper its mirror.
fn energy_weighted_density(n: usize, n_occ: usize, c: &[f64], epsilon: &[f64], w: &mut [f64]) {
    for q in 0..n {
        for p in q..n {
            let v = (0..n_occ)
                .map(|i| epsilon[i] * c[p + n * i] * c[q + n * i])
                .sum::<f64>();
            w[p + n * q] = 2.0 * v;
            w[q + n * p] = 2.0 * v;
        }
    }
}

/// `∂V_nn/∂R_Ak` of the point nuclei `charges` into `g`, `3 n_atom`:
/// `−Σ_{B ≠ A} Z_A Z_B (R_A − R_B)_k / |R_A − R_B|³`.
fn nuclear_repulsion_gradient(charges: &[PointCharge], g: &mut [f64]) {
    for (a, ca) in charges.iter().enumerate() {
        let mut row = [0.0; 3];
        for (b, cb) in charges.iter().enumerate() {
            if a == b {
                continue;
            }
            let r = [0, 1, 2].map(|k| ca.position[k] - cb.position[k]);
            let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            let scale = ca.charge * cb.charge / (d2 * d2.sqrt());
            for k in 0..3 {
                row[k] -= scale * r[k];
            }
        }
        g[3 * a..3 * a + 3].copy_from_slice(&row);
    }
}

impl Step<MainBus> for OneElectronGradientStep {
    const NAME: &'static str = "one_electron_gradient";
    type Output = OneElectronGradientOutput;
    type Reads = (ScfStep,);

    fn slot(bus: &MainBus) -> &Slot<OneElectronGradientOutput> {
        &bus.one_electron_gradient
    }

    /// The four terms on the heap, `3 n_atom` doubles each, and W's
    /// `n_ao²` in the pinned scratch, the host's one scratch kind.
    ///
    /// # Errors
    /// `Unsupported` for an open shell: W is the closed shell's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OneElectronGradientOutput> {
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step takes a closed shell, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        let n = dims.n_ao;
        budget.scratch(GPU0, Kind::Pinned, staging(n * n).0.bytes());
        let terms = 3 * dims.n_atom;
        Ok(OneElectronGradientOutput {
            kinetic: budget.heap(terms),
            potential: budget.heap(terms),
            overlap: budget.heap(terms),
            nuclear_repulsion: budget.heap(terms),
        })
    }

    fn run(
        out: &mut OneElectronGradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let scf = view.read(ScfStep);
        let n = shared.dims.n_ao;
        let mut w = scratch.pinned(GPU0, staging(n * n).1);
        energy_weighted_density(n, shared.dims.n_beta, scf.c(), scf.epsilon(), &mut w);
        let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
        let basis = &shared.basis;
        let (kinetic, potential, overlap) = shared.host_pool().install(|| {
            (
                fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, scf.d()),
                fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
                    basis,
                    &charges,
                    scf.d(),
                ),
                fb_integrals_host::s_overlap_gradient::overlap_gradient(basis, &w),
            )
        });
        out.kinetic.copy_from_slice(&kinetic);
        out.potential.copy_from_slice(&potential);
        for (o, s) in out.overlap.iter_mut().zip(&overlap) {
            *o = -s;
        }
        nuclear_repulsion_gradient(&charges, &mut out.nuclear_repulsion);
        Ok(())
    }
}
