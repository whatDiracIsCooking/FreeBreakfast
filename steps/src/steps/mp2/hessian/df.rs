//! The DF-MP2 Hessian's explicit part (`docs/mp2_hessian.md`, "The
//! Hessian"): `mp2_df_hessian`, every fixed-orbital second derivative at
//! the relaxed densities and the total Γ,
//!
//! ```text
//! H_explicit = Σ D̄ h^[xy] − Σ W S^[xy] + V_nn^xy
//!            + 2 Σ (L⁻ᵀ Λ) T^[xy] − Σ M^xy (L⁻ᵀ G_Λ L⁻¹)
//!            + 2 Σ Γ4ˢᵉᵖ r^x r^y
//! ```
//!
//! each term `3 n_atom × 3 n_atom` at `(3 A + k) 3 n_atom + 3 B + l`, in
//! hartree/bohr².
//!
//! `[mp2]` with `[hessian]` plans it ([`planned`]); with it the
//! Hessian's sum requests `df_gradient`'s cross sides, which the step
//! reads, and the step demands its cross terms' least of the `eri` step,
//! which makes the ERI buffer at it.
//!
//! **Its file** (`docs/step_files.md`, "Files"), off by default:
//! `mp2_explicit_hessian.npy`, the terms in [`Mp2DfHessianOutput::terms`]'
//! order, `8 × 3 n_atom × 3 n_atom` in C order as they are held, which its
//! load reads and sums again.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;

use super::planned;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::densities::Mp2;
use crate::steps::eri::EriStep;
use crate::steps::gradient::df::DfGradient;
use crate::steps::mp2::gradient::Mp2ResponseStep;
use crate::steps::mp2::orbitals;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The cross terms' least batch: one column of the store and one of its
/// partner ([`EriManager::hessian_least`] at two).
const CROSS_COLUMNS: usize = 2;

/// The terms' names, in [`Mp2DfHessianOutput::terms`]' order.
const TERMS: [&str; 8] = [
    "kinetic",
    "potential",
    "overlap",
    "nuclear_repulsion",
    "three_center",
    "metric",
    "coulomb_cross",
    "exchange_cross",
];

/// The step's file, the terms `8 × 3 n_atom × 3 n_atom` in C order.
const FILE: &str = "mp2_explicit_hessian.npy";

/// The `mp2_df_hessian` step: all-GPU under the manager's lock, reading
/// the manager, the SCF, the response's densities and `df_gradient`'s
/// store, its fitted sides and Coulomb vectors.
#[derive(Clone, Copy)]
pub struct Mp2DfHessianStep;

/// The explicit part's terms on the host and their sum, each
/// `3 n_atom × 3 n_atom`. With D_rel = D + P_AO and W the response's, and
/// `df_gradient`'s store S, its pairs d and d_rel and its metric
/// weight W_PQ:
///
/// ```text
/// kinetic, potential     Σ D_rel d²T, Σ D_rel d²V
/// overlap                −Σ W d²S
/// three_center           Σ Γ d²(mn|P),  Γ = −2 Σ S C_occ C + d ⊗ D_rel + (d_rel − d) ⊗ D
/// metric                 Σ W_PQ d²(P|Q)
/// coulomb_cross          ½ (t_Dᵀ t_D′ + t_D′ᵀ t_D),  D′ = D + 2 P_AO
/// exchange_cross         −Σ_ip (r_ip · (r D̄)_ip + (r D̄)_ip · r_ip)
/// ```
///
/// the cross terms `2 Σ Γ4ˢᵉᵖ r^x r^y`, the separable density's, with D̄
/// the unit matrix on the occupied block plus P in the MO basis.
pub struct Mp2DfHessianOutput {
    terms: HeapSlab<f64>,
    total: HeapSlab<f64>,
}

impl Mp2DfHessianOutput {
    /// The explicit part, the terms' sum.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Each term by name: `kinetic`, `potential`, `overlap`,
    /// `nuclear_repulsion`, `three_center`, `metric`, `coulomb_cross` and
    /// `exchange_cross`.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        TERMS.into_iter().zip(self.terms.chunks_exact(len))
    }
}

/// The step's scratch on GPU `gpu`: [`EriManager::hessian_scratch`]'s
/// bytes at two Coulomb pairs at the start of each kind, then on gpu0 D̄
/// in the MO basis, `C D̄`, D_rel and D′ = D + 2 P_AO, and M¹, `3 n_aux²`;
/// pinned, their host ends and d′, the fit of D′, `n_aux`. One layout for
/// `mem_budget`'s declaration and the body's carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    gpu0: Option<Gpu0>,
}

/// gpu0's tenants past the pass's.
struct Gpu0 {
    d_bar: Span<f64>,
    left: Span<f64>,
    d_rel: Span<f64>,
    d_prime: Span<f64>,
    m1: Span<f64>,
    h_d_bar: Span<f64>,
    h_d_rel: Span<f64>,
    h_d_prime: Span<f64>,
    h_m1: Span<f64>,
    h_fit: Span<f64>,
}

/// The layout at `dims` on GPU `gpu`.
fn tenants(dims: &Dims, gpu: usize) -> Tenants {
    let (n2, q) = (dims.n_ao * dims.n_ao, dims.eri.n_aux);
    let pass = EriManager::hessian_scratch(&dims.eri, dims.n_atom, 2, (0, 0));
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(pass.0);
    let _: Span<u8> = pinned.span(pass.1);
    let gpu0 = (gpu == GPU0).then(|| Gpu0 {
        d_bar: device.span(n2),
        left: device.span(n2),
        d_rel: device.span(n2),
        d_prime: device.span(n2),
        m1: device.span(3 * q * q),
        h_d_bar: pinned.span(n2),
        h_d_rel: pinned.span(n2),
        h_d_prime: pinned.span(n2),
        h_m1: pinned.span(3 * q * q),
        h_fit: pinned.span(q),
    });
    Tenants {
        device,
        pinned,
        gpu0,
    }
}

impl Step<MainBus> for Mp2DfHessianStep {
    const NAME: &'static str = "mp2_df_hessian";
    type Output = Mp2DfHessianOutput;
    type Reads = (EriStep, ScfStep, Mp2ResponseStep, DfGradient<Mp2>);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2DfHessianOutput> {
        &bus.mp2_df_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The cross terms' least of the ERI buffer, one column a side
    /// ([`EriManager::hessian_least`] at two).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        if let (Some(aux), Ok(())) = (&shared.aux, EriManager::derivatives_reach(&d.eri)) {
            let (device, pinned) = EriManager::hessian_least(&d.eri, aux, d.n_beta, CROSS_COLUMNS);
            on.bytes(EriStep, device, pinned);
        }
    }

    /// The terms and their sum on the heap. On every GPU
    /// [`EriManager::hessian_scratch`]'s bytes at two pairs, and on gpu0
    /// beside them D̄, `C D̄`, D_rel, D′ and M¹ with their host ends and d′
    /// (`Tenants`). The manager's lock and every GPU's; the pass's and the
    /// cross terms' batches are tenants of the ERI buffer, which the `eri`
    /// step makes at the least the two steps demand. What it reads of
    /// `df_gradient`'s is charged there.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`; when the plan does
    /// not keep `df_gradient`'s sides (no `[mp2]` with `[hessian]`); for a load of
    /// `df_gradient` when this step does not load, its kept sides being
    /// in no file. `Unsupported`: a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu` under
    /// the cross terms' batch of one column a side
    /// ([`EriManager::hessian_least`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2DfHessianOutput> {
        let config = &shared.config;
        let dims = &shared.dims;
        orbitals(config, dims)
            .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", Self::NAME)))?;
        if !planned(config) {
            return Err(Error::config(format!(
                "the {} step runs under [mp2] with [hessian], whose sum requests \
                 df_gradient's cross sides",
                Self::NAME
            )));
        }
        if config.options::<DfGradient<Mp2>>().load && !config.options::<Self>().load {
            return Err(Error::config(format!(
                "[{}] load = true beside [{}]: the sides it keeps for the Hessian are in no file",
                DfGradient::<Mp2>::NAME,
                Self::NAME
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = config.options::<EriStep>();
        EriManager::derivatives_reach(&dims.eri)?;
        let cross = EriManager::hessian_least(&dims.eri, aux, dims.n_beta, CROSS_COLUMNS).0;
        if let Some(limit) = eri.mem_per_gpu.filter(|&limit| limit < cross as u64) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the {} cross terms' batch of one column of the \
                 store and of its partner takes {cross} bytes of the ERI buffer; raise it",
                Self::NAME
            )));
        }
        for gpu in 0..budget.gpus() {
            let t = tenants(dims, gpu);
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * dims.n_atom;
        Ok(Mp2DfHessianOutput {
            terms: budget.heap(TERMS.len() * x * x),
            total: budget.heap(x * x),
        })
    }

    /// [`EriManager::mp2_hessian`] over the carved D̄, `C D̄`, D_rel, D′
    /// and M¹ and their host ends and d′, at the SCF's C, C_occ and D, the
    /// response's P and W, and `df_gradient`'s store, sides, Coulomb
    /// vectors and metric weights (its W_PQ and the exchange's), into the
    /// eight terms; then the sum.
    ///
    /// # Errors
    /// The manager's; the wrapper names the step.
    fn compute(
        out: &mut Mp2DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let x = 3 * dims.n_atom;
        let aux = aux_basis::<Self>(shared)?;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let n2 = n * n;
        let scf = view.read(ScfStep);
        let response = view.read(Mp2ResponseStep);
        let pass = view.read(DfGradient::<Mp2>(PhantomData));
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let c_device = scf.c_device();
        let sides = pass
            .cross_sides(
                part(c_device, 0, n2),
                part(c_device, 0, n * o),
                part(scf.d_device(), 0, n2),
            )
            .ok_or_else(|| {
                Error::config("df_gradient kept no cross sides: the plan has no Hessian's sum")
            })?
            .map(|side| side.slab);
        let t = tenants(dims, GPU0)
            .gpu0
            .ok_or_else(|| Error::config("mp2_df_hessian's densities are gpu0's"))?;
        let exchange = pass.exchange().map(|(_, w)| w);
        let weights = [pass.w(), exchange.unwrap_or_default()];
        let weights = &weights[..1 + usize::from(exchange.is_some())];
        let [
            kinetic,
            potential,
            overlap,
            nuclear,
            three_center,
            metric,
            j,
            k,
        ] = split(&mut out.terms, x * x);
        manager.mp2_hessian(
            &dims.eri,
            (&shared.basis, aux, &shared.molecule, shared.host_pool()),
            held,
            scratch,
            (
                [t.d_bar, t.left, t.d_rel, t.d_prime, t.m1].map(|s| scratch.device(GPU0, s)),
                [t.h_d_bar, t.h_d_rel, t.h_d_prime, t.h_m1, t.h_fit]
                    .map(|s| scratch.pinned(GPU0, s)),
            ),
            (
                part(c_device, 0, n2),
                part(c_device, 0, n * o),
                scf.d(),
                part(scf.d_device(), 0, n2),
            ),
            (response.p_mo(), response.p_ao(), response.w_ao()),
            (pass.store(), sides, pass.coulomb_vectors()),
            weights,
            (
                [kinetic, potential, overlap, nuclear, metric],
                three_center,
                [j, k],
            ),
        )?;
        sum(out);
        Ok(())
    }

    fn load(
        out: &mut Mp2DfHessianOutput,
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
        out: &Mp2DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The terms' slab cut into its eight terms of `len` each.
fn split(terms: &mut [f64], len: usize) -> [&mut [f64]; 8] {
    let mut parts = terms.chunks_exact_mut(len.max(1));
    std::array::from_fn(|_| parts.next().unwrap_or_default())
}

/// The total, the terms' sum: a run's last work, and a load's.
fn sum(out: &mut Mp2DfHessianOutput) {
    let len = out.total.len().max(1);
    out.total.fill(0.0);
    for term in out.terms.chunks_exact(len) {
        out.total.iter_mut().zip(term).for_each(|(s, t)| *s += t);
    }
}

/// `mp2_explicit_hessian.npy` (the module doc's "Its file").
///
/// The explicit part's largest element.
impl Entry for Mp2DfHessianStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<Mp2DfHessianOutput>> {
        let (x, terms) = (3 * dims.n_atom, TERMS.len());
        let held: HostArray<Mp2DfHessianOutput> = (|out| &out.terms, |out| &mut out.terms);
        Vec::from([File::host(FILE, Vec::from([terms, x, x]), true, held)])
    }

    fn lines(out: &Mp2DfHessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "mp2_df_hessian: max |explicit part| = {largest:.6e} hartree/bohr²"
        )])
    }
}
