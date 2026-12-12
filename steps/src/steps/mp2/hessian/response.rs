//! The DF-MP2 Hessian's response part (`docs/mp2_hessian.md`, "The
//! Hessian"): `mp2_hessian_response`, the eight terms the orbitals'
//! first-order response gives, over every pair of nuclear coordinates and
//! against the field. This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`Mp2HessianResponseStep`]'s page.
//!
//! `[mp2]` with `[hessian]` plans it ([`planned`]); it demands its
//! two calls' least of the `eri` step, which makes the ERI buffer at it.
//!
//! **Its files** (`docs/step_files.md`, "Files"): `mp2_response_hessian.npy`,
//! the terms, `8 × 3 n_atom × 3 n_atom` in C order, and
//! `mp2_response_field.npy`, the field's, `8 × (3 n_atom + 3) × 3`.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_mp2::hessian::{self, ResponseBuffers};

use super::amplitudes::Mp2HessianAmplitudesStep;
use super::{planned, response_atoms};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::{DIPOLE, HessianResponseStep};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mp2::gradient::{Mp2DensityStep, Mp2ResponseStep};
use crate::steps::mp2::orbitals;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The response part's terms' names, as [`Mp2HessianResponseOutput::terms`] orders them.
const RESPONSE_TERMS: [&str; 8] = [
    "first_order_y",
    "first_order_fock",
    "energies_and_w",
    "skeleton_fock",
    "derivative_jk_p",
    "store_of_gamma",
    "rotated_gamma",
    "response_densities",
];

/// The step's file, the terms `8 × 3 n_atom × 3 n_atom` in C order.
const RESPONSE_FILE: &str = "mp2_response_hessian.npy";
/// The field's file, its terms `8 × (3 n_atom + 3) × 3` in C order.
const RESPONSE_FIELD_FILE: &str = "mp2_response_field.npy";

/// The `mp2_hessian_response` step: all-GPU under the manager's lock,
/// reading the manager, the SCF, the overlap, `hessian_shell`'s
/// M¹, `hessian_response`'s U and whole stacks, Γ, the relaxed density, W
/// and `G(P_AO)` of `mp2_response`, and `mp2_hessian_amplitudes`'
/// first-order stacks. It solves no linear system.
///
/// With x and y nuclear coordinates `3 A + k`, U^x over every orbital pair
/// (as `mp2_hessian_amplitudes` forms it), `δ^x X = U^x X + X U^xᵀ`,
/// `δ^xy X = U^x X U^yᵀ + U^y X U^xᵀ`, D = 2·1_occ, P the relaxed
/// density's correction and D̄ = D + P in the MO basis, W the
/// energy-weighted density, E = diag ε, the part is
/// (`docs/mp2_hessian.md`, "The Hessian"):
///
/// ```text
/// first_order_y        4 Y^(x)·[U^y]_{:,act+vir}
/// first_order_fock     P^(x)_ij·F̃^y_ij + P^(x)_ab·F̃^y_ab
/// energies_and_w       δ^xy D̄·E − δ^x W·S^y − δ^y W·S^x − δ^xy W·1
/// skeleton_fock        δ^y D̄·F^[x] + δ^x D̄·F^[y]
/// derivative_jk_p      δ^y D·G^[x](P) + δ^x D·G^[y](P)
/// store_of_gamma       4 U^x·Zns^y + 4 U^y·Zns^x
/// rotated_gamma        4 (K^x·U^y_v + K^y·U^x_v)
/// response_densities   δ^x D̄·G(D^y) + δ^y P·G(D^x) + δ^xy D·G(P)
/// ```
///
/// with S^y, the skeleton `F^[y]` and G(D^y) `hessian_response`'s stacks,
/// `F̃^y = F^[y] + G(D^y) + U^yᵀ E + E U^y`, `G^[x](P)` the fixed-orbital
/// derivative of `J − ½ K` over the fit at P, `Zns^y_rp = Σ_Q,q (L⁻¹
/// T^[y])_Q,rq Λns_Q,pq` the store of Γ alone against the derivative
/// integrals with one orbital index open, `Λns` Γ on the `ia` and `ai`
/// blocks, and Y^(x), K^x and P^(x) `mp2_hessian_amplitudes`'. The part is
/// not symmetric alone; with the amplitudes' part it is.
///
/// The step makes three calls of the manager, then the products:
///
/// 1. `Zns`: [`EriManager::lambda_derivative`] over the store
///    `(L⁻ᵀ Γ, C_vir, C_act, 1)` with one Coulomb pair of zeros, L⁻ᵀ Γ by
///    [`EriManager::fit`] against a partner of zeros; each run's matrices carried to the MO basis on
///    gpu0, `Cᵀ Z (S C)`, the store's index a density's;
/// 2. `G^[x](P)`: one [`EriManager::jk_derivative`] at `P_AO = 2 L Rᵀ`,
///    `L = C` and `R = ½ C P`, every run's `Cᵀ (J − ½ K) C` on gpu0;
/// 3. for each coordinate, U^x up to gpu0 and `U^x D̄`, `U^x W`, `U^x P`
///    and `G(P) U^x` by gemms against the MO-basis densities, made there
///    once (`W_MO = (S C)ᵀ W (S C)`, `G(P)_MO = Cᵀ G(P_AO) C`);
/// 4. on the host, each element the sum of the terms' traces of two
///    `n_mo²` matrices, the factor 2 of `δ^x X·M = 2 (U^x X)·M` and
///    `δ^xy X·M = 2 (U^x X)·(M U^y)` (X and M symmetric) taken in.
///
/// **The field's column** (`docs/mp2_hessian.md`, "The dipole
/// derivative", "The polarizability"): the same eight terms at y a field
/// component F_c, the second perturbation, whose U^F, `F^[F] = μ_c` and
/// G(D^F) are `hessian_response`'s ([`HessianResponseOutput::field`]), K^F
/// `mp2_hessian_amplitudes`', and `S^[F]`, `Zns^F` and `G^[F](P)` zero;
/// x a nuclear coordinate, or a field component F_d with its own Y^(F),
/// P^(F)_ij and P^(F)_ab from `mp2_hessian_amplitudes`. Step 3 runs over
/// the field's three columns after the coordinates', and the terms'
/// `(3 n_atom + 3) × 3` are [`Mp2HessianResponseOutput::field`]'s.
///
/// [`HessianResponseOutput::field`]: crate::HessianResponseOutput::field
#[derive(Clone, Copy)]
pub struct Mp2HessianResponseStep;

/// The response part's terms and their sum on the host, each
/// `3 n_atom × 3 n_atom`, element `(x, y)` at `x 3 n_atom + y`; and the
/// per-coordinate stacks the products read.
pub struct Mp2HessianResponseOutput {
    /// The terms, the field's, the stacks the products read and the fit's
    /// buffers (`fb_mp2::hessian::ResponseBuffers`).
    b: ResponseBuffers,
    total: HeapSlab<f64>,
    /// [`Mp2HessianResponseOutput::field`], the field's terms' sum.
    field: HeapSlab<f64>,
    /// The run width of the two derivative calls.
    atoms: usize,
}

impl Mp2HessianResponseOutput {
    /// The response part, the terms' sum: not symmetric alone.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Each term by name: `first_order_y`, `first_order_fock`,
    /// `energies_and_w`, `skeleton_fock`, `derivative_jk_p`,
    /// `store_of_gamma`, `rotated_gamma` and `response_densities`.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        RESPONSE_TERMS
            .into_iter()
            .zip(self.b.terms.chunks_exact(len))
    }

    /// The part with a field component F_c the second perturbation,
    /// `H_response(x, F_c)`, `(3 n_atom + 3) × 3` at `3 x + c`: below
    /// `3 n_atom` rows, x a nuclear coordinate, in e (`docs/mp2_hessian.md`,
    /// "The dipole derivative"); the last three, x the field component F_d,
    /// in bohr³ ("The polarizability"). The amplitudes' part with the field
    /// second is zero. The terms' sum as [`Self::terms`] name them, at the
    /// field's U^F, `F^[F] = μ_c`, G(D^F), K^F and its own Y^(F), P^(F)_ij
    /// and P^(F)_ab, and a zero S, Zns and `G^[F](P)`.
    #[must_use]
    pub fn field(&self) -> &[f64] {
        &self.field
    }
}

impl Step<MainBus> for Mp2HessianResponseStep {
    const NAME: &'static str = "mp2_hessian_response";
    type Output = Mp2HessianResponseOutput;
    type Reads = (
        EriStep,
        ScfStep,
        OverlapStep,
        HessianShellStep,
        HessianResponseStep,
        Mp2DensityStep,
        Mp2ResponseStep,
        Mp2HessianAmplitudesStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2HessianResponseOutput> {
        &bus.mp2_hessian_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer: the store of Γ against the
    /// derivative integrals, its fit, and the derivative J/K at P; and of
    /// `hessian_response` its whole stacks and a tighter tolerance.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some((_, a, v)), Some(aux), Ok(())) = (
            orbitals(&shared.config, d),
            &shared.aux,
            EriManager::derivatives_reach(&d.eri),
        ) else {
            return;
        };
        let fit = 2 * d.eri.n_aux * size_of::<f64>();
        let (device, pinned) = [
            EriManager::lambda_derivative_least(&d.eri, aux, (a, v), 1),
            (fit, fit),
            EriManager::jk_derivative_least(&d.eri, aux, 2, 1),
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, super::REQUEST);
    }

    /// On the heap the terms and their sum, `8 (3 n_atom)²` doubles, the seven
    /// stacks, `7 n_mo² 3 n_atom` and the field's three columns of the first
    /// five, `15 n_mo²`, F̃'s two blocks, `(n_act² + n_vir²) (3 n_atom + 3)`,
    /// the field's terms and their sum, `9 · 3 (3 n_atom + 3)`, `L⁻ᵀ Γ` and the
    /// fit's partner, `n_aux n_act n_vir` each, and its weight, `n_aux²`; on
    /// gpu0 the tenants of `ResponseTenants`, the run `s` `hessian_response`'s
    /// atom batch. The manager's lock and every GPU's; the two derivative
    /// calls' batches are tenants of the ERI buffer, which the `eri` step makes
    /// at the least this step demands of it.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or `[eri]`, with no `[hessian]`, or with `mp2_response` loaded, which keeps no
    /// `G(P_AO)`. `Unsupported`: a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu` under a
    /// call's least ([`EriManager::lambda_derivative_fits`],
    /// [`EriManager::jk_derivative_fits`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2HessianResponseOutput> {
        let config = &shared.config;
        let dims = &shared.dims;
        let (_, a, v) = orbitals(config, dims)
            .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", Self::NAME)))?;
        if !planned(config) {
            return Err(Error::config(format!(
                "the {} step runs under [mp2] with [hessian]",
                Self::NAME
            )));
        }
        if config.options::<Mp2ResponseStep>().load {
            return Err(Error::config(format!(
                "[mp2_response] load = true: the {} step reads G(P_AO), which a loaded \
                 mp2_response does not keep",
                Self::NAME
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = config.options::<EriStep>();
        let (n, x) = (dims.n_ao, 3 * dims.n_atom);
        EriManager::derivatives_reach(&dims.eri)?;
        EriManager::lambda_derivative_fits(&dims.eri, aux, (a, v), 1, eri.mem_per_gpu)?;
        if !EriManager::jk_derivative_fits(&dims.eri, aux, eri.mem_per_gpu, 2, budget.gpus()) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the {} step's derivative J/K at P's two factors of {n} \
                 columns holds no run of one atom at one column of each; raise it",
                eri.mem_per_gpu
                    .map_or_else(|| "unset".to_owned(), |m| m.to_string()),
                Self::NAME
            )));
        }
        let s = response_atoms(shared, budget.gpus());
        let t = hessian::response_tenants((&dims.eri, dims.n_atom), s);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        // The fit runs on every GPU, in the same place past the records.
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.fit.0);
            budget.scratch(gpu, Kind::Pinned, t.fit.1);
        }
        lock_eri_and_every_gpu(budget);
        Ok(Mp2HessianResponseOutput {
            b: ResponseBuffers {
                terms: budget.heap(RESPONSE_TERMS.len() * x * x),
                field_terms: budget.heap(RESPONSE_TERMS.len() * (x + DIPOLE) * DIPOLE),
                stacks: std::array::from_fn(|k| {
                    budget.heap(n * n * (x + if k < 5 { DIPOLE } else { 0 }))
                }),
                fock: budget.heap((a * a + v * v) * (x + DIPOLE)),
                c_gamma: budget.heap(dims.eri.n_aux * a * v),
                zeros: budget.heap(dims.eri.n_aux * a * v),
                omega: budget.heap(dims.eri.n_aux * dims.eri.n_aux),
            },
            total: budget.heap(x * x),
            field: budget.heap((x + DIPOLE) * DIPOLE),
            atoms: s,
        })
    }

    /// The calls and products of the struct's doc,
    /// `fb_mp2::hessian::response_part` (#3828), then the terms' sums.
    ///
    /// # Errors
    /// The manager's, a gemm's, a trsm's or a copy's failure.
    fn compute(
        out: &mut Mp2HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let Some((nf, a, v)) = orbitals(&shared.config, dims) else {
            return Err(Error::config(format!(
                "the {} step runs with [mp2]",
                Self::NAME
            )));
        };
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let overlap = view.read(OverlapStep);
        let shell = view.read(HessianShellStep);
        let response = view.read(HessianResponseStep);
        let density = view.read(Mp2DensityStep);
        let relaxed = view.read(Mp2ResponseStep);
        let amplitudes = view.read(Mp2HessianAmplitudesStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        hessian::response_part(
            manager,
            (&dims.eri, &shared.basis, aux),
            shared.host_pool(),
            held,
            scratch,
            ((nf, a, v), out.atoms),
            &hessian::ResponseInputs {
                eps: scf.epsilon(),
                c_device: scf.c_device(),
                d_device: scf.d_device(),
                s: overlap.s(),
                metric_first: shell.metric_first(),
                u: response.u(),
                frozen_active: response.frozen_active(),
                stacks: response.stacks(),
                field: response.field(),
                gamma: density.gamma(),
                p_mo: relaxed.p_mo(),
                w_ao: relaxed.w_ao(),
                g_ao: relaxed.g_ao(),
                p_ij: amplitudes.p_ij(),
                p_ab: amplitudes.p_ab(),
                y: amplitudes.y(),
                rotated: amplitudes.rotated(),
            },
            &mut out.b,
        )?;
        sum(out);
        Ok(())
    }

    fn load(
        out: &mut Mp2HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        sum(out);
        Ok(())
    }

    fn write(
        out: &Mp2HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The terms' sums, the part and its field's: the run's last work, and a
/// load's, which reads the terms alone.
fn sum(out: &mut Mp2HessianResponseOutput) {
    for (sum, terms) in [
        (&mut out.total, &out.b.terms),
        (&mut out.field, &out.b.field_terms),
    ] {
        let len = sum.len().max(1);
        sum.fill(0.0);
        for term in terms.chunks_exact(len) {
            sum.iter_mut().zip(term).for_each(|(s, t)| *s += t);
        }
    }
}

/// `mp2_response_hessian.npy`, the terms, and `mp2_response_field.npy`,
/// the field's.
///
/// The run width and the part's largest element.
impl Entry for Mp2HessianResponseStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<Mp2HessianResponseOutput>> {
        let (x, terms) = (3 * dims.n_atom, RESPONSE_TERMS.len());
        Vec::from([
            File::<Mp2HessianResponseOutput>::host(
                RESPONSE_FILE,
                Vec::from([terms, x, x]),
                true,
                (|out| &out.b.terms, |out| &mut out.b.terms),
            ),
            File::<Mp2HessianResponseOutput>::host(
                RESPONSE_FIELD_FILE,
                Vec::from([terms, x + DIPOLE, DIPOLE]),
                true,
                (|out| &out.b.field_terms, |out| &mut out.b.field_terms),
            ),
        ])
    }

    fn lines(out: &Mp2HessianResponseOutput, shared: &Shared) -> Vec<String> {
        let largest = out.total().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "mp2_hessian_response: derivative runs of {} of {} atoms; max |response part| = \
             {largest:.6e} hartree/bohr²",
            out.atoms, shared.dims.n_atom
        )])
    }
}
