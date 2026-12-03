//! The response part of the closed-shell DF-RHF Hessian, the
//! `hessian_response` step (`docs/hessian.md`, "Steps"). This module is
//! private, so rustdoc publishes no page for this header; the spec is on
//! [`HessianResponseStep`]'s page.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! at the step's end when it writes, each under a temporary name then
//! renamed, and read in place of the work by its load, which writes the
//! bytes it read. Each array is in C order as the `Output` holds it, with
//! `x = 3 A + k` the coordinate and the slowest index:
//!
//! - `response_hessian.npy`, H_resp, `3 n_atom × 3 n_atom`;
//! - `orbital_response.npy`, the CPHF's solutions U, and
//!   `cphf_right_hand_side.npy`, B, each `3 n_atom × n_occ × n_vir`,
//!   element `[x][i][a]` the `(a, i)` of coordinate x;
//! - `cphf_residuals.npy`, each column's true residual, `3 n_atom`;
//! - `overlap_derivative_mo.npy`, `fock_derivative_mo.npy` and
//!   `overlap_density_two_electron_mo.npy`, the MO stacks `C_pᵀ X C_o` of
//!   S^x, F^(x) and G(D_S^x), each `3 n_atom × n_occ × n_ao`, element
//!   `[x][i][p]` the `(p, i)` of coordinate x;
//! - `hessian_response.json`, `sweeps` and `passes`, which a load reads.
//!
//! The batch width and the J/K weights are rebuilt, as a run makes them.
//! No option changes what the files hold beyond what a stale config
//! loads: `[hessian] terms` leaves the response part whole, and
//! `tolerance` and `max_iterations` only bound the solve.

use std::ops::Range;

use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{Density, EriManager, JkSum};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;

use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::{EriStep, densities};
use crate::steps::hessian::eri_limit;
use crate::steps::pcg::Pcg;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Files, GPU0, LEFT, OP_N, OP_T, RIGHT, Report, aux_basis, lock_eri_and_every_gpu, table,
};
use crate::write::write_json;

/// The response part of the closed-shell DF-RHF Hessian (`docs/hessian.md`,
/// "The equations", "Steps"): `hessian_response`, after the SCF, on gpu0
/// under the [`EriManager`]'s lock. With `x = 3 A + k` a nuclear
/// coordinate, `X_pi = C_pᵀ X C_i` an MO block, the skeleton Fock
/// derivative `F^(x) = T^x + V^x + J^(x) − ½ K^(x)` at the SCF's D,
/// `D_S^x = 2 C_o S^x_oo C_oᵀ` and `G = J − ½ K` over the fit:
///
/// ```text
/// B^x_ai = −F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai
/// M U^x  = B^x,      (M U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ G(D_U) C_o]_ai
/// H_resp = −2 (B^x·U^y + B^y·U^x) − 2 (Σ_xy + Σ_yx) + 2 Ω_xy + Θ_xy
/// Σ_xy = Σ_ij S^x_ij F^(y)_ij,  Ω_xy = Σ_ij S^x_ij S^y_ij (ε_i + ε_j),
/// Θ_xy = 2 Σ_ij S^x_ij G(D_S^y)_ij
/// ```
///
/// with `D_U = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)`. Both response densities are
/// a left factor against C_o (`Density::Shared`): `C_o S^x_oo` for D_S^x,
/// `2 C_v U` for D_U. A port of `cpp-final:src/hessian`'s
/// `df_rhf_response` over `cpp-final:src/response/cphf`, batched.
///
/// **A batch of atoms at a time.** The batch axis is atoms, `s` of them,
/// `3 s` coordinates: the widest whose derivative J/K run and whose pass of
/// `3 s` response densities at one aux row the ERI buffer `[eri]
/// mem_per_gpu` gives holds, which the `eri` step makes the manager for. The run is four phases, every one on gpu0's stream:
///
/// 1. **The MO stacks S_po and F_po**, inside the one
///    [`EriManager::jk_derivative`] of the run, a lease's records being
///    carved once a run: each run of atoms' S^x, T^x and V^x are built on
///    the host pool into pinned scratch and uploaded, `T^x + V^x + J^(x) −
///    ½ K^(x)` formed, and both carried to `Cᵀ X C_o`, which come down to
///    the host heap.
/// 2. **G and B, a batch at a time**: the batch's `C_o S^x_oo` against C_o
///    through one [`EriManager::build_jk`], `G_po = Cᵀ G C_o` to the heap,
///    and B, one geam, one dgmm and one geam.
/// 3. **The CPHF of the batch**, at once, by the lockstep preconditioned
///    conjugate gradient, the preconditioner `(ε_a − ε_i)⁻¹`, each sweep's
///    product one `build_jk` over the active columns' `2 C_v U`; U to the
///    heap. A direction with `p·Mp ≤ 0` is an unstable reference.
/// 4. **The closing products**, a pair of batches at a time over the
///    heap's stacks: `P = Bᵀ U + S_ooᵀ F_oo` and `Q = S_ooᵀ (G_oo + S_oo ∘
///    E)`, `E_ij = ε_i + ε_j`, then `H_resp = R + Rᵀ` with `R = −2 P + Q`,
///    symmetric by construction.
///
/// Each batch's host round trip is a turn of a loop deciding on the host:
/// its copies' `Pending` joined and read once, after the turn's last
/// enqueue (`turn_read!`); its copies run on the step's own stream, forked
/// from gpu0's behind the work they follow and joined back ahead of the
/// work that reads them. The whole stacks, B and U are on the host heap;
/// a batch of them is on the device (`docs/memory.md`, "Batched only").
/// Every GPU of the run takes its share of B's rows in the derivative J/K
/// and each J/K pass (`docs/hessian.md`, "Every GPU"); the rest is gpu0's.
///
/// [`EriManager::jk_derivative`]: crate::EriManager::jk_derivative
/// [`EriManager::build_jk`]: crate::EriManager::build_jk
#[derive(Clone, Copy)]
pub struct HessianResponseStep;

/// The response part and what the CPHF left, on the host; and the MO
/// stacks over every coordinate, the run's own.
pub struct HessianResponseOutput {
    /// `H_resp`, `3 n_atom × 3 n_atom`, element `(x, y)` at `x 3 n_atom + y`.
    response: HeapSlab<f64>,
    /// U, `n_vir n_occ × 3 n_atom`, `U^x_ai` at `a + n_vir i` of column x.
    u: HeapSlab<f64>,
    /// Each column's true residual `‖M U^x − B^x‖`.
    residuals: HeapSlab<f64>,
    /// The MO stacks `C_pᵀ X C_o` of S^x, F^(x) and G(D_S^x), `n_ao n_occ`
    /// a coordinate; and B, as U.
    s_po: HeapSlab<f64>,
    f_po: HeapSlab<f64>,
    g_po: HeapSlab<f64>,
    b: HeapSlab<f64>,
    /// The J/K weights of a pass of `3 s` densities, each its own sum:
    /// the `3 s` identity, then it times −½.
    weights: HeapSlab<f64>,
    atoms: usize,
    sweeps: usize,
    passes: usize,
}

impl HessianResponseOutput {
    /// `H_resp`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)` at
    /// `x 3 n_atom + y`, exactly symmetric.
    #[must_use]
    pub fn response(&self) -> &[f64] {
        &self.response
    }

    /// The CPHF's solutions U, `n_vir n_occ × 3 n_atom` column-major,
    /// `U^x_ai` at `a + n_vir i` of column `x`.
    #[must_use]
    pub fn u(&self) -> &[f64] {
        &self.u
    }

    /// Each column's true residual `‖M U^x − B^x‖`, at or under
    /// `[hessian] tolerance` up to the recurrence's drift.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// The most sweeps a batch's CPHF took.
    #[must_use]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// The J/K passes the step made: one a batch for G(D_S^x), and one a
    /// sweep and one for the true residuals for each batch's CPHF.
    #[must_use]
    pub fn passes(&self) -> usize {
        self.passes
    }

    /// The atoms a batch: the widest whose derivative J/K run and pass of
    /// its `3 s` response densities the ERI buffer `[eri] mem_per_gpu`
    /// gives holds; unset, the buffer is never under a run of one atom
    /// (`docs/hessian.md`, "What it holds").
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }
}

/// The `(device, pinned)` bytes of a `hessian_response` batch of `s`
/// atoms at aux batches of one row, what the `eri` step hands
/// [`EriManager::new`] as its `least`: the larger, each, of the batch's
/// derivative J/K run ([`EriManager::jk_derivative_least`]) and its pass
/// of `3 s` response densities ([`EriManager::jk_least`], each a left
/// factor of `n_occ` columns with its own sum). So the buffer's staging is
/// sized to the pass too, and a larger `[eri] mem_per_gpu` widens the
/// batch (`docs/hessian.md`, "The atom batch's width").
///
/// [`EriManager::new`]: crate::EriManager::new
/// [`EriManager::jk_derivative_least`]: crate::EriManager::jk_derivative_least
/// [`EriManager::jk_least`]: crate::EriManager::jk_least
pub(crate) fn batch_least(shared: &Shared, aux: &fb_basis::BasisSet, s: usize) -> (usize, usize) {
    let dims = &shared.dims;
    let ring = shared.config.eri.as_ref().map_or(2, |eri| eri.ring);
    let run = EriManager::jk_derivative_least(&dims.eri, aux, dims.n_beta, s);
    let pass = EriManager::jk_least(&dims.eri, (Some(dims.n_beta), 1), (3 * s, ring));
    (run.0.max(pass.0), run.1.max(pass.1))
}

/// The atoms a batch of `hessian_response` takes: the most, `s`, whose
/// [`batch_least`], its derivative J/K run and its pass of `3 s` response
/// densities at one aux row, is within the Hessian's limit
/// ([`eri_limit`]: the key, or unset at least a batch of one atom), device
/// and pinned, and whose pass the ERI buffer holds when the manager is
/// made with it as its `least` ([`EriManager::jk_densities`]), every
/// extent of the batch a 32-bit index; 0 when no batch of one atom fits,
/// which the step refuses. The `eri` step makes the manager at this
/// batch's least, so the two agree. The widest is the fastest: a response
/// pass costs by its densities, not by itself, and the derivative J/K
/// walks the aux atoms once a batch (`docs/hessian.md`, "The atom batch's
/// width").
///
/// [`EriManager::jk_densities`]: crate::EriManager::jk_densities
pub(crate) fn atom_batch(shared: &Shared, n_gpus: usize) -> usize {
    let (Some(aux), Some(eri)) = (shared.aux.as_ref(), shared.config.eri.as_ref()) else {
        return 0;
    };
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    let (v, coordinates) = (n.saturating_sub(o), 3 * dims.n_atom);
    let limit = eri_limit(shared);
    let fits_i32 = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    (1..=dims.n_atom)
        .filter(|&s| {
            let w = 3 * s;
            let least = batch_least(shared, aux, s);
            fits_i32(w.checked_mul(n * n))
                && fits_i32(coordinates.checked_mul(coordinates))
                && fits_i32(w.checked_mul(n * o.max(v)))
                && least.0 as u64 <= limit
                && least.1 as u64 <= limit
                && EriManager::jk_densities(
                    &dims.eri,
                    (Some(o), 1),
                    (densities(dims), eri.ring),
                    eri.mem_per_gpu,
                    least,
                    n_gpus,
                ) >= w
        })
        .max()
        .unwrap_or(0)
}

/// The step's scratch on gpu0: the gradient pass's at the start of each
/// kind (the derivative J/K's records), then its own, for batches of `w`
/// coordinates. One layout for `mem_budget`'s declaration and `run`'s
/// carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// M¹, `3 n_aux²`, and its host end.
    m1: Span<f64>,
    h_m1: Span<f64>,
    /// The run's constants side by side ([`SMALL`]'s order): ε_o tiled
    /// `w` times, `ε_a − ε_i` and its floored inverse at `a + n_vir i`, and
    /// `E_ij = ε_i + ε_j`; and their host end.
    small: Span<f64>,
    h_small: Span<f64>,
    /// A batch's AO stacks S^x and h^x → F^(x), `w n_ao²` each.
    sx: Span<f64>,
    hx: Span<f64>,
    /// A pass's sums, `n_ao²` each, one per density.
    sums: Vec<Span<f64>>,
    /// A batch's MO blocks, `n_ao n_occ w` each: S_po, F_po, G_po, the
    /// half-transformed `X C_o`, and the left factors.
    s_mo: Span<f64>,
    f_mo: Span<f64>,
    g_mo: Span<f64>,
    half: Span<f64>,
    left: Span<f64>,
    /// A batch's B and U, `n_vir n_occ w` each.
    b: Span<f64>,
    u: Span<f64>,
    /// The closing products' packed occupied blocks, `n_occ² w` each: a
    /// row batch's S_oo; a column batch's S_oo, F_oo, G_oo, `S_oo ∘ E` and
    /// W = `G_oo + S_oo ∘ E`.
    oo: [Span<f64>; 6],
    /// P, Q and R, `(3 n_atom)²` each; the response part's host end.
    products: [Span<f64>; 3],
    h_products: Span<f64>,
    /// The pinned staging: three AO stacks, `w n_ao²` each, which the later
    /// phases' MO blocks reuse, and one block of `n_ao n_occ w`.
    stage: [Span<f64>; 3],
    stage_mo: Span<f64>,
    /// The solver's vectors.
    pcg: Pcg,
}

/// The lengths of the run's constants in [`Tenants`]' `small`, in order,
/// at `n_occ`, `n_vir` and `w`: ε_o tiled, `ε_a − ε_i`, its floored
/// inverse, E.
fn small(o: usize, v: usize, w: usize) -> [usize; 4] {
    [o * w, v * o, v * o, o * o]
}

impl Tenants {
    /// The layout at `shared`'s dimensions and batches of `atoms` atoms.
    fn new(shared: &Shared, atoms: usize) -> Tenants {
        let dims = &shared.dims;
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let (v, w, n2) = (n - o, 3 * atoms, n * n);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The derivative J/K's records: the gradient pass's scratch, at the
        // start of each kind.
        let (records, h_records) = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
        let _: Span<u8> = device.span(records);
        let _: Span<u8> = pinned.span(h_records);
        let constants: usize = small(o, v, w).iter().sum();
        let (m1, h_m1) = (device.span(3 * q * q), pinned.span(3 * q * q));
        let (small, h_small) = (device.span(constants), pinned.span(constants));
        let (sx, hx) = (device.span(w * n2), device.span(w * n2));
        let sums = (0..w).map(|_| device.span(n2)).collect();
        let mut mo = || device.span(n * o * w);
        let (s_mo, f_mo, g_mo, half, left) = (mo(), mo(), mo(), mo(), mo());
        let (b, u) = (device.span(v * o * w), device.span(v * o * w));
        let oo = std::array::from_fn(|_| device.span(o * o * w));
        let products = std::array::from_fn(|_| device.span(x * x));
        let h_products = pinned.span(x * x);
        let stage = std::array::from_fn(|_| pinned.span(w * n2));
        let stage_mo = pinned.span(n * o * w);
        let pcg = Pcg::new(&mut device, &mut pinned, v * o, w);
        Tenants {
            device,
            pinned,
            m1,
            h_m1,
            small,
            h_small,
            sx,
            hx,
            sums,
            s_mo,
            f_mo,
            g_mo,
            half,
            left,
            b,
            u,
            oo,
            products,
            h_products,
            stage,
            stage_mo,
            pcg,
        }
    }
}

impl Step<MainBus> for HessianResponseStep {
    const NAME: &'static str = "hessian_response";
    type Output = HessianResponseOutput;
    type Reads = (EriStep, ScfStep);

    fn slot(bus: &MainBus) -> &Slot<HessianResponseOutput> {
        &bus.hessian_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its scratch on gpu0 (the gradient pass's records
    /// first, which the derivative J/K reads, then M¹, a batch's AO stacks,
    /// MO blocks, B and U, the solver's vectors, the closing products and
    /// the pinned staging); the manager's lock and every GPU's; and on the
    /// heap the response part, U, the residuals and the MO stacks over
    /// every coordinate.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[hessian]` or no `[eri]`, and, loading,
    /// for a `hessian_response.json` that is not the record. `Unsupported`
    /// for a basis past the derivative kernels' momenta
    /// ([`EriManager::derivatives_reach`]: f orbitals, i aux), with no
    /// virtual orbital, and, naming `[eri] mem_per_gpu` and its value, when the
    /// ERI buffer it gives holds no batch of one atom, so
    /// `--budget-only` and the plan refuse what the run would refuse after
    /// the SCF.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianResponseOutput> {
        table::<Self, _>(shared.config.hessian.as_ref())?;
        if shared.config.loads(Self::NAME) {
            read_record(shared)?;
        }
        let aux = aux_basis::<Self>(shared)?;
        table::<EriStep, _>(shared.config.eri.as_ref())?;
        let dims = &shared.dims;
        EriManager::derivatives_reach(&dims.eri)?;
        let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
        if o >= n {
            return Err(Error::unsupported(format!(
                "{}: {o} occupied orbitals of {n} leave no virtual one to respond",
                Self::NAME
            )));
        }
        let atoms = atom_batch(shared, budget.gpus());
        if atoms == 0
            || !EriManager::jk_derivative_fits(
                &dims.eri,
                aux,
                Some(eri_limit(shared)),
                o,
                budget.gpus(),
            )
        {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the ERI buffer it gives holds no {} batch of one atom, \
                 its derivative J/K run and a pass of its three response densities at one aux \
                 row; raise it",
                eri_limit(shared),
                Self::NAME
            )));
        }
        let tenants = Tenants::new(shared, atoms);
        budget.scratch(GPU0, Kind::Device, tenants.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, tenants.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let (vo, w) = ((n - o) * o, 3 * atoms);
        Ok(HessianResponseOutput {
            response: budget.heap(x * x),
            u: budget.heap(vo * x),
            residuals: budget.heap(x),
            s_po: budget.heap(n * o * x),
            f_po: budget.heap(n * o * x),
            g_po: budget.heap(n * o * x),
            b: budget.heap(vo * x),
            weights: budget.heap(2 * w * w),
            atoms,
            sweeps: 0,
            passes: 0,
        })
    }

    /// The four phases of the module's header; or, loading, the step's
    /// files in their place.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[hessian]` or `[eri]`; the manager's calls'
    /// and the copies' failures; the CPHF's `MaxIterationsExceeded` after
    /// `[hessian] max_iterations` sweeps of a batch, and its `Divergence`
    /// for a direction with `p·Mp ≤ 0`, worded as an unstable reference;
    /// the wrapper names the step. A file's `Io`.
    #[allow(clippy::too_many_lines, reason = "the four phases, in order")]
    fn run(
        out: &mut HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let w = 3 * out.atoms;
        identity_weights(&mut out.weights, w);
        if shared.loads(Self::NAME) {
            return load(out, shared);
        }
        let side = side(streams)?;
        let options = table::<Self, _>(shared.config.hessian.as_ref())?;
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let basis = &shared.basis;
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let (v, n2, no) = (n - o, n * n, n * o);
        let vo = v * o;
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let eps = scf.epsilon();
        let c_all = part(scf.c_device(), 0, n2);
        let c_o = part(scf.c_device(), 0, no);
        let c_v = part(scf.c_device(), no, n * v);
        // In range: `atom_batch` held every extent of a batch to i32.
        let (ni, oi, vi, vo_i, xi) = (n as i32, o as i32, v as i32, vo as i32, x as i32);

        progress(format_args!(
            "{} coordinates in batches of {} atoms",
            x, out.atoms
        ));
        let t = Tenants::new(shared, out.atoms);
        let mut m1 = scratch.device(GPU0, t.m1);
        let mut h_m1 = scratch.pinned(GPU0, t.h_m1);
        let mut constants = scratch.device(GPU0, t.small);
        let mut h_small = scratch.pinned(GPU0, t.h_small);
        let mut sx = scratch.device(GPU0, t.sx);
        let mut hx = scratch.device(GPU0, t.hx);
        let mut sums: Vec<DeviceScratch<'_, f64>> = t
            .sums
            .into_iter()
            .map(|s| scratch.device(GPU0, s))
            .collect();
        let mut s_mo = scratch.device(GPU0, t.s_mo);
        let mut f_mo = scratch.device(GPU0, t.f_mo);
        let mut g_mo = scratch.device(GPU0, t.g_mo);
        let mut half = scratch.device(GPU0, t.half);
        let mut left = scratch.device(GPU0, t.left);
        let mut b_dev = scratch.device(GPU0, t.b);
        let mut u_dev = scratch.device(GPU0, t.u);
        let [oo_sa, oo_sc, oo_fc, oo_gc, oo_t, oo_wc] = t.oo.map(|s| scratch.device(GPU0, s));
        let (mut oo_sa, mut oo_sc, mut oo_fc, mut oo_gc, mut oo_t, mut oo_wc) =
            (oo_sa, oo_sc, oo_fc, oo_gc, oo_t, oo_wc);
        let [p_acc, q_acc, r_acc] = t.products.map(|s| scratch.device(GPU0, s));
        let (mut p_acc, mut q_acc, mut r_acc) = (p_acc, q_acc, r_acc);
        let mut h_products = Some(scratch.pinned(GPU0, t.h_products));
        let [s0, s1, s2] = t.stage.map(|s| scratch.pinned(GPU0, s));
        let mut stage = [Some(s0), Some(s1), Some(s2)];
        let mut stage_mo = Some(scratch.pinned(GPU0, t.stage_mo));
        let mut solver = t.pcg.carve(scratch);

        let constants_scope = scope!("constants");
        // The run's constants: M¹, ε_o tiled, ε_a − ε_i and its floored
        // inverse, E; uploaded once from tenants nothing rewrites, so their
        // `Pending`s are dropped (the bytes stay carved to the step-end
        // sync).
        shared
            .host_pool()
            .install(|| metric_derivative_into(aux, &mut h_m1));
        {
            let (tiled, rest) = h_small.split_at_mut(o * w);
            let (gaps, rest) = rest.split_at_mut(vo);
            let (inverse, weights) = rest.split_at_mut(vo);
            for (j, value) in tiled.iter_mut().enumerate() {
                *value = eps[j % o];
            }
            for i in 0..o {
                for a in 0..v {
                    let d = eps[o + a] - eps[i];
                    gaps[a + v * i] = d;
                    inverse[a + v * i] = if d > DENOMINATOR_FLOOR { 1.0 / d } else { 1.0 };
                }
                for j in 0..o {
                    weights[i + o * j] = eps[i] + eps[j];
                }
            }
        }
        let gpu = held.gpu(GPU0);
        drop(gpu.stream().upload(&mut m1, h_m1)?);
        drop(gpu.stream().upload(&mut constants, h_small)?);
        let [l_eps, l_gap, l_prec, l_e] = small(o, v, w);
        let d_eps = part(&constants, 0, l_eps);
        let gap = part(&constants, l_eps, l_gap);
        let prec = part(&constants, l_eps + l_gap, l_prec);
        let e = part(&constants, l_eps + l_gap + l_prec, l_e);
        drop(constants_scope);

        // 1. S_po and F_po, a run of atoms at a time, inside the one
        // derivative J/K.
        let phase = scope!(info, "derivative J/K");
        let charges = point_charges(&shared.molecule);
        let (s_po, f_po) = (&mut out.s_po, &mut out.f_po);
        let pool = shared.host_pool();
        manager.jk_derivative(
            &dims.eri,
            (basis, aux),
            held,
            scratch,
            (c_o, o),
            part(&m1, 0, 3 * q * q),
            out.atoms,
            |gpu, atoms, j_x, k_x| {
                let len = 3 * atoms.len();
                let (stack, nob) = (len * n2, len * no);
                let [h_s, h_t, h_v] = stage.each_mut().map(|s| s.take().expect("staged"));
                let (mut h_s, mut h_t, mut h_v) = (h_s, h_t, h_v);
                pool.install(|| {
                    overlap_derivative_into(basis, atoms.clone(), &mut h_s[..stack]);
                    kinetic_derivative_into(basis, atoms.clone(), &mut h_t[..stack]);
                    potential_en_derivative_into(basis, &charges, atoms.clone(), &mut h_v[..stack]);
                });
                for (t, v) in h_t[..stack].iter_mut().zip(&h_v[..stack]) {
                    *t += *v;
                }
                side.fork_from(gpu.stream())?;
                let up_s = side
                    .stream()
                    .upload(&mut part_mut(&mut sx, 0, stack), h_s)?;
                let up_h = side
                    .stream()
                    .upload(&mut part_mut(&mut hx, 0, stack), h_t)?;
                side.record_join()?;
                side.join_into(gpu.stream())?;
                // F^(x) = h^x + J^(x) − ½ K^(x), a coordinate at a time
                // through a sum's space.
                for (c, tmp) in sums.iter_mut().enumerate().take(len) {
                    let at = c * n2;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        ni,
                        ni,
                        1.0,
                        &part(&hx, at, n2),
                        ni,
                        1.0,
                        &part(&j_x, at, n2),
                        ni,
                        tmp,
                        ni,
                    )?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        ni,
                        ni,
                        1.0,
                        &*tmp,
                        ni,
                        -0.5,
                        &part(&k_x, at, n2),
                        ni,
                        &mut part_mut(&mut hx, at, n2),
                        ni,
                    )?;
                }
                to_mo(gpu, (n, o, len), &c_all, (&sx, n2), &mut half, &mut s_mo)?;
                to_mo(gpu, (n, o, len), &c_all, (&hx, n2), &mut half, &mut f_mo)?;
                side.fork_from(gpu.stream())?;
                let down_s = side.stream().download(h_v, &part(&s_mo, 0, nob))?;
                let mo_f = stage_mo.take().expect("staged");
                let down_f = side.stream().download(mo_f, &part(&f_mo, 0, nob))?;
                let (((h_s, h_t), h_v), mo_f) =
                    turn_read!(up_s.join(up_h)?.join(down_s)?.join(down_f)?)?;
                let at = 3 * atoms.start * no;
                s_po[at..at + nob].copy_from_slice(&h_v[..nob]);
                f_po[at..at + nob].copy_from_slice(&mo_f[..nob]);
                stage = [Some(h_s), Some(h_t), Some(h_v)];
                stage_mo = Some(mo_f);
                progress(format_args!(
                    "derivative J/K of atoms {}..{} of {} done",
                    atoms.start, atoms.end, dims.n_atom
                ));
                Ok(())
            },
        )?;

        drop(phase);

        // 2 and 3, a batch at a time: G and B, then the batch's CPHF.
        let phase = scope!(info, "response");
        let passes = manager.passes();
        out.sweeps = 0;
        let batches = batches(dims.n_atom, out.atoms);
        for atoms in batches.clone() {
            let _batch = scope!(trace, "batch");
            let g_and_b = scope!("G and B");
            let (x0, len) = (3 * atoms.start, 3 * atoms.len());
            let (nob, vob) = (len * no, len * vo);
            let li = len as i32;
            let [h_a, h_b, h_c] = stage.each_mut().map(|s| s.take().expect("staged"));
            let (mut h_a, mut h_b) = (h_a, h_b);
            h_a[..nob].copy_from_slice(&out.s_po[x0 * no..x0 * no + nob]);
            h_b[..nob].copy_from_slice(&out.f_po[x0 * no..x0 * no + nob]);
            let gpu = held.gpu(GPU0);
            side.fork_from(gpu.stream())?;
            let up_s = side
                .stream()
                .upload(&mut part_mut(&mut s_mo, 0, nob), h_a)?;
            let up_f = side
                .stream()
                .upload(&mut part_mut(&mut f_mo, 0, nob), h_b)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            // The left factors C_o S^x_oo.
            gpu.gemm_strided_batched(
                OP_N, OP_N, ni, oi, oi, 1.0, &c_o, ni, 0, &s_mo, ni, no as i64, 0.0, &mut left, ni,
                no as i64, li,
            )?;
            g_of(
                (manager, dims, basis),
                held,
                (&c_o, o),
                (&left, len),
                &out.weights,
                &mut sums,
            )?;
            let gpu = held.gpu(GPU0);
            for (c, sum) in sums.iter().take(len).enumerate() {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    oi,
                    ni,
                    1.0,
                    sum,
                    ni,
                    &c_o,
                    ni,
                    0.0,
                    &mut part_mut(&mut half, c * no, no),
                    ni,
                )?;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                ni,
                oi * li,
                ni,
                1.0,
                &c_all,
                ni,
                &half,
                ni,
                0.0,
                &mut g_mo,
                ni,
            )?;
            // B = (−F_vo + G_vo) + S_vo diag(ε_o), the vo blocks rows o.. of
            // the MO blocks at leading dimension n.
            gpu.geam(
                OP_N,
                OP_N,
                vi,
                oi * li,
                -1.0,
                &part(&f_mo, o, nob - o),
                ni,
                1.0,
                &part(&g_mo, o, nob - o),
                ni,
                &mut half,
                vi,
            )?;
            gpu.dgmm(
                RIGHT,
                vi,
                oi * li,
                &part(&s_mo, o, nob - o),
                ni,
                &part(&d_eps, 0, o * len),
                &mut u_dev,
                vi,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                vi,
                oi * li,
                1.0,
                &part(&half, 0, vob),
                vi,
                1.0,
                &part(&u_dev, 0, vob),
                vi,
                &mut b_dev,
                vi,
            )?;
            side.fork_from(gpu.stream())?;
            let down_g = side.stream().download(h_c, &part(&g_mo, 0, nob))?;
            let mo_b = stage_mo.take().expect("staged");
            let down_b = side.stream().download(mo_b, &part(&b_dev, 0, vob))?;
            let (((h_a, h_b), h_c), mo_b) =
                turn_read!(up_s.join(up_f)?.join(down_g)?.join(down_b)?)?;
            out.g_po[x0 * no..x0 * no + nob].copy_from_slice(&h_c[..nob]);
            out.b[x0 * vo..x0 * vo + vob].copy_from_slice(&mo_b[..vob]);

            drop(g_and_b);
            let _cphf = scope!("cphf");
            // The batch's CPHF: M's product is (ε_a − ε_i) ∘ U plus
            // C_vᵀ G(D_U) C_o, D_U against C_o with the left factor 2 C_v U.
            let weights = &out.weights;
            let residuals = &mut out.residuals[x0..x0 + len];
            let sweeps = solver
                .solve(
                    held,
                    Self::NAME,
                    (&part(&b_dev, 0, vob), &prec),
                    &mut part_mut(&mut u_dev, 0, vob),
                    (options.tolerance, options.max_iterations),
                    residuals,
                    |held, columns, input, output| {
                        let m = columns.len();
                        let mi = m as i32;
                        let gpu = held.gpu(GPU0);
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            oi * mi,
                            vi,
                            2.0,
                            &c_v,
                            ni,
                            input,
                            vi,
                            0.0,
                            &mut left,
                            ni,
                        )?;
                        g_of(
                            (manager, dims, basis),
                            held,
                            (&c_o, o),
                            (&left, m),
                            weights,
                            &mut sums,
                        )?;
                        let gpu = held.gpu(GPU0);
                        for (c, sum) in sums.iter().take(m).enumerate() {
                            gpu.gemm(
                                OP_N,
                                OP_N,
                                ni,
                                oi,
                                ni,
                                1.0,
                                sum,
                                ni,
                                &c_o,
                                ni,
                                0.0,
                                &mut part_mut(&mut half, c * no, no),
                                ni,
                            )?;
                        }
                        gpu.dgmm(LEFT, vo_i, mi, input, vo_i, &gap, output, vo_i)?;
                        gpu.gemm(
                            OP_T,
                            OP_N,
                            vi,
                            oi * mi,
                            ni,
                            1.0,
                            &c_v,
                            ni,
                            &half,
                            ni,
                            1.0,
                            output,
                            vi,
                        )
                    },
                )
                .map_err(unstable_reference)?;
            out.sweeps = out.sweeps.max(sweeps);
            progress(format_args!(
                "CPHF of atoms {}..{} of {} in {sweeps} sweeps",
                atoms.start, atoms.end, dims.n_atom
            ));
            let gpu = held.gpu(GPU0);
            let h_b = turn_read!(gpu.stream().download(h_b, &part(&u_dev, 0, vob))?)?;
            out.u[x0 * vo..x0 * vo + vob].copy_from_slice(&h_b[..vob]);
            stage = [Some(h_a), Some(h_b), Some(h_c)];
            stage_mo = Some(mo_b);
        }
        out.passes = manager.passes() - passes;
        drop(phase);

        // 4. P = Bᵀ U + S_ooᵀ F_oo and Q = S_ooᵀ W, a column batch then
        // each row batch against it.
        let _products = scope!(info, "products");
        let o2 = o * o;
        let oo_i = o2 as i32;
        for cols in batches.clone() {
            let (c0, wc) = (3 * cols.start, 3 * cols.len());
            let wci = wc as i32;
            let [h_u, h_s, h_f] = stage.each_mut().map(|s| s.take().expect("staged"));
            let (mut h_u, mut h_s, mut h_f) = (h_u, h_s, h_f);
            let mut h_g = stage_mo.take().expect("staged");
            h_u[..wc * vo].copy_from_slice(&out.u[c0 * vo..(c0 + wc) * vo]);
            pack_oo(&out.s_po, (n, o), c0..c0 + wc, &mut h_s);
            pack_oo(&out.f_po, (n, o), c0..c0 + wc, &mut h_f);
            pack_oo(&out.g_po, (n, o), c0..c0 + wc, &mut h_g);
            let gpu = held.gpu(GPU0);
            side.fork_from(gpu.stream())?;
            let up = side.stream();
            let ups = up
                .upload(&mut part_mut(&mut u_dev, 0, wc * vo), h_u)?
                .join(up.upload(&mut part_mut(&mut oo_sc, 0, wc * o2), h_s)?)?
                .join(up.upload(&mut part_mut(&mut oo_fc, 0, wc * o2), h_f)?)?
                .join(up.upload(&mut part_mut(&mut oo_gc, 0, wc * o2), h_g)?)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            gpu.dgmm(LEFT, oo_i, wci, &oo_sc, oo_i, &e, &mut oo_t, oo_i)?;
            gpu.geam(
                OP_N, OP_N, oo_i, wci, 1.0, &oo_gc, oo_i, 1.0, &oo_t, oo_i, &mut oo_wc, oo_i,
            )?;
            let (((h_u, h_s), h_f), h_g) = turn_read!(ups)?;
            stage_mo = Some(h_g);
            let (mut h_b, mut h_sa) = (h_u, h_s);
            for rows in batches.clone() {
                let (a0, wa) = (3 * rows.start, 3 * rows.len());
                let wai = wa as i32;
                h_b[..wa * vo].copy_from_slice(&out.b[a0 * vo..(a0 + wa) * vo]);
                pack_oo(&out.s_po, (n, o), a0..a0 + wa, &mut h_sa);
                let gpu = held.gpu(GPU0);
                side.fork_from(gpu.stream())?;
                let up = side.stream();
                let ups = up
                    .upload(&mut part_mut(&mut b_dev, 0, wa * vo), h_b)?
                    .join(up.upload(&mut part_mut(&mut oo_sa, 0, wa * o2), h_sa)?)?;
                side.record_join()?;
                side.join_into(gpu.stream())?;
                let at = a0 + x * c0;
                let block = (wc - 1) * x + wa;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    vo_i,
                    1.0,
                    &b_dev,
                    vo_i,
                    &u_dev,
                    vo_i,
                    0.0,
                    &mut part_mut(&mut p_acc, at, block),
                    xi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    oo_i,
                    1.0,
                    &oo_sa,
                    oo_i,
                    &oo_fc,
                    oo_i,
                    1.0,
                    &mut part_mut(&mut p_acc, at, block),
                    xi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    oo_i,
                    1.0,
                    &oo_sa,
                    oo_i,
                    &oo_wc,
                    oo_i,
                    0.0,
                    &mut part_mut(&mut q_acc, at, block),
                    xi,
                )?;
                (h_b, h_sa) = turn_read!(ups)?;
            }
            stage = [Some(h_b), Some(h_sa), Some(h_f)];
        }
        // H_resp = R + Rᵀ, R = −2 P + Q: exactly symmetric.
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N, OP_N, xi, xi, -2.0, &p_acc, xi, 1.0, &q_acc, xi, &mut r_acc, xi,
        )?;
        gpu.geam(
            OP_N, OP_T, xi, xi, 1.0, &r_acc, xi, 1.0, &r_acc, xi, &mut p_acc, xi,
        )?;
        let h = h_products.take().expect("staged");
        let h = turn_read!(gpu.stream().download(h, &p_acc)?)?;
        out.response.copy_from_slice(&h[..x * x]);
        write_files(out, shared)
    }
}

/// `hessian_response.json`'s name.
const RECORD: &str = "hessian_response.json";

/// The step's arrays' files and shapes, in [`arrays`]' order (the module
/// doc's "Its files").
fn array_files(dims: &Dims) -> [(&'static str, Vec<usize>); 7] {
    let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
    let v = n.saturating_sub(o);
    [
        ("response_hessian.npy", Vec::from([x, x])),
        ("orbital_response.npy", Vec::from([x, o, v])),
        ("cphf_residuals.npy", Vec::from([x])),
        ("overlap_derivative_mo.npy", Vec::from([x, o, n])),
        ("fock_derivative_mo.npy", Vec::from([x, o, n])),
        ("overlap_density_two_electron_mo.npy", Vec::from([x, o, n])),
        ("cphf_right_hand_side.npy", Vec::from([x, o, v])),
    ]
}

/// The `Output`'s arrays, in [`array_files`]' order.
fn arrays(out: &mut HessianResponseOutput) -> [&mut [f64]; 7] {
    [
        &mut out.response,
        &mut out.u,
        &mut out.residuals,
        &mut out.s_po,
        &mut out.f_po,
        &mut out.g_po,
        &mut out.b,
    ]
}

/// The fields of `hessian_response.json` a load reads: the CPHF's record.
#[derive(Deserialize)]
struct Record {
    sweeps: usize,
    passes: usize,
}

/// `hessian_response.json` from `input`, read as [`Record`].
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming
/// `[hessian_response]` and the file, for one that does not parse as the
/// record.
fn read_record(shared: &Shared) -> Result<Record> {
    let refused = |why: String| Error::config(format!("[hessian_response] load = true: {why}"));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    let path = input.join(RECORD);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| refused(format!("'{}': {e}", path.display())))
}

/// The step's load: each array from its file in `input` in C order, the
/// CPHF's record from `hessian_response.json`, then the files written
/// again from the bytes read; setup checked the shapes and the record.
///
/// # Errors
/// `Io` for a file gone or cut short since setup, or one that cannot be
/// written.
fn load(out: &mut HessianResponseOutput, shared: &Shared) -> Status {
    let Some(input) = &shared.config.input else {
        return Err(Error::config(
            "[hessian_response] load = true with no input",
        ));
    };
    for ((file, shape), data) in array_files(&shared.dims).into_iter().zip(arrays(out)) {
        fb_io::npy::read_npy_c_into(&input.join(file), &shape, data)?;
    }
    let record = read_record(shared)?;
    (out.sweeps, out.passes) = (record.sweeps, record.passes);
    write_files(out, shared)
}

/// The step's files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"): each array in C order as it is held
/// ([`fb_io::npy::write_npy_c`]), and `hessian_response.json`. Nothing
/// with `output` unset (a test's).
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_files(out: &mut HessianResponseOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(HessianResponseStep::NAME))
    else {
        return Ok(());
    };
    let record = json!({ "sweeps": out.sweeps, "passes": out.passes });
    for ((file, shape), data) in array_files(&shared.dims).into_iter().zip(arrays(out)) {
        fb_io::npy::write_npy_c(&dir.join(file), &shape, data)?;
    }
    write_json(&dir.join(RECORD), &record)
}

/// `hessian_response.json` and the seven arrays' files (the module doc's
/// "Its files").
impl Files for HessianResponseStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        std::iter::once((RECORD, Vec::new()))
            .chain(array_files(dims))
            .collect()
    }
}

/// The J/K weights of a pass of `w` densities, each its own sum, into
/// `weights`, `2 w²`: the `w` identity, then it times −½.
fn identity_weights(weights: &mut [f64], w: usize) {
    for (j, row) in weights.chunks_exact_mut(w).enumerate() {
        let (coordinate, scale) = (j % w, if j < w { 1.0 } else { -0.5 });
        for (i, value) in row.iter_mut().enumerate() {
            *value = if i == coordinate { scale } else { 0.0 };
        }
    }
}

/// The step's stream on gpu0, which its copies run on: forked from gpu0's
/// stream behind the work a copy must follow, and joined into it ahead of
/// the work that reads an upload, so a copy's `Pending` borrows no BLAS
/// handle's stream.
///
/// # Errors
/// `InvalidConfig` when the step has no stream on gpu0: a plan with no
/// device.
/// One line of the step's progress at `info`, flushed at once, so a run
/// stopped part way (a time cap's SIGTERM skips the logger's flush at
/// exit) says how far it got.
fn progress(args: std::fmt::Arguments<'_>) {
    log::info!("hessian_response: {args}");
    fb_core::log::flush();
}

fn side(streams: &StepStreams) -> Result<&ForkStream> {
    streams
        .gpus()
        .iter()
        .find(|g| g.gpu() == GPU0)
        .and_then(|g| g.streams().first())
        .ok_or_else(|| Error::config("the hessian_response step runs on a device"))
}

/// A pair `ε_a − ε_i` under this is left unscaled by the preconditioner:
/// above an aufbau RHF's gap it guards only a non-aufbau one
/// (`cpp-final:src/response/cphf`'s `kCphfDenominatorFloor`).
const DENOMINATOR_FLOOR: f64 = 1e-8;

/// The batches of `atoms` atoms a batch over `n_atom`, the last shorter.
fn batches(n_atom: usize, atoms: usize) -> impl Iterator<Item = Range<usize>> + Clone {
    (0..n_atom)
        .step_by(atoms)
        .map(move |a| a..(a + atoms).min(n_atom))
}

/// The CPHF's `Divergence`, `p·Mp ≤ 0`, worded as what it means here: the
/// orbital Hessian is not positive definite, so the SCF found an unstable
/// reference, not a minimum, and the solver did not fail. Every other
/// error passes unchanged.
fn unstable_reference(mut error: Error) -> Error {
    if error.kind == ErrorKind::Divergence {
        error.message = format!(
            "{}: the RHF solution is an unstable reference (the orbital Hessian M has a \
             direction of non-positive curvature), so it has no Hessian of a minimum",
            error.message
        );
    }
    error
}

/// `out[.., c] = Cᵀ X_c C_o` for the first `len` matrices `X_c` of `x`, at
/// a stride of `stride`, `half` taking each `X_c C_o`: `n_ao × n_occ len`.
fn to_mo(
    gpu: &mut GpuResources,
    (n, o, len): (usize, usize, usize),
    c: &Part<'_, f64>,
    (x, stride): (&impl DeviceSlice<f64>, usize),
    half: &mut DeviceScratch<'_, f64>,
    out: &mut DeviceScratch<'_, f64>,
) -> Status {
    // In range: `atom_batch` held a batch's extents to i32.
    let (ni, oi, li) = (n as i32, o as i32, len as i32);
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        oi,
        ni,
        1.0,
        x,
        ni,
        stride as i64,
        c,
        ni,
        0,
        0.0,
        half,
        ni,
        (n * o) as i64,
        li,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        ni,
        oi * li,
        ni,
        1.0,
        c,
        ni,
        &*half,
        ni,
        0.0,
        out,
        ni,
    )
}

/// `G = J − ½ K` of the first `m` densities `L_c C_oᵀ + C_o L_cᵀ`, `L_c`
/// the `n_ao × n_occ` blocks of `left`, into `sums[c]`: one
/// [`EriManager::build_jk`], each density its own sum, at the weights'
/// `3 s` identity's first `m` columns.
///
/// [`EriManager::build_jk`]: crate::EriManager::build_jk
fn g_of(
    (manager, dims, basis): (&EriManager, &crate::bus::Dims, &fb_basis::BasisSet),
    held: &mut Held<'_>,
    (c_o, o): (&Part<'_, f64>, usize),
    (left, m): (&DeviceScratch<'_, f64>, usize),
    weights: &[f64],
    sums: &mut [DeviceScratch<'_, f64>],
) -> Status {
    let (n, w) = (dims.n_ao, sums.len());
    let no = n * o;
    let (eye, minus_half) = weights.split_at(w * w);
    #[allow(
        clippy::disallowed_methods,
        reason = "a pass's densities and sums, 3 s of each"
    )]
    let densities: Vec<Density<'_>> = (0..m)
        .map(|c| Density::Shared(part(left, c * no, no), *c_o, o))
        .collect();
    let mut into: Vec<JkSum<'_, '_>> = (sums.iter_mut().take(m).enumerate())
        .map(|(c, sum)| JkSum {
            j: &eye[c * w..c * w + m],
            k: &minus_half[c * w..c * w + m],
            into: part_mut(sum, 0, n * n),
        })
        .collect();
    manager.build_jk(&dims.eri, basis, held, (&densities, false), &mut into, None)
}

/// The occupied blocks of coordinates `range` of `stack` (each `n_ao ×
/// n_occ`, its first `n_occ` rows the block), packed `n_occ × n_occ` side
/// by side into the head of `into`.
fn pack_oo(stack: &[f64], (n, o): (usize, usize), range: Range<usize>, into: &mut [f64]) {
    for (c, x) in range.enumerate() {
        for j in 0..o {
            let from = x * n * o + n * j;
            into[c * o * o + o * j..c * o * o + o * j + o].copy_from_slice(&stack[from..from + o]);
        }
    }
}

impl Report for HessianResponseStep {
    const STEP: Self = HessianResponseStep;

    fn lines(out: &HessianResponseOutput, shared: &Shared) -> Vec<String> {
        let largest = out.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
        Vec::from([format!(
            "hessian_response: {} coordinates in batches of {} atoms, CPHF at most {} sweeps a \
             batch, largest residual {largest:.2e}, {} J/K passes",
            3 * shared.dims.n_atom,
            out.atoms,
            out.sweeps,
            out.passes
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A divergence is worded as an unstable reference and keeps the
    /// solver's message; any other error passes unchanged.
    #[test]
    fn a_divergence_is_an_unstable_reference() {
        let error = unstable_reference(Error::divergence(
            "hessian_response: p·Ap = -1.0e-3 in column 2 at sweep 1",
        ));
        assert_eq!(error.kind, ErrorKind::Divergence);
        assert!(
            error
                .message
                .starts_with("hessian_response: p·Ap = -1.0e-3")
                && error.message.contains("unstable reference"),
            "{}",
            error.message
        );
        let other = unstable_reference(Error::max_iterations_exceeded("hessian_response: 3"));
        assert_eq!(other.message, "hessian_response: 3");
    }

    /// The batches cover every atom once, in order, the last shorter.
    #[test]
    fn the_batches_cover_every_atom() {
        let cut: Vec<_> = batches(7, 3).collect();
        assert_eq!(cut, [0..3, 3..6, 6..7]);
        let whole: Vec<_> = batches(4, 4).map(|r| (r.start, r.end)).collect();
        assert_eq!(whole, [(0, 4)]);
    }
}
