//! The fit's part of the closed-shell DF-RHF cubic force constants
//! (`docs/cubic.md`, "The four groups", "The passes" items 1 to 3 and the
//! host metric items, "Steps"): E3's three-centre and metric terms, E2's,
//! and E1's fit terms, each `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k`, in the atoms' order,
//! Coulomb's and exchange's apart. On every GPU under the manager's lock.
//!
//! With the gradient pass's fitted pairs c and `d = 2 Σ_i c_ii`, its
//! `Wᴶ = −½ d dᵀ` and `Wᴷ = Σ_ij c_ij c_ijᵀ` (`docs/gradient.md`), and the
//! Hessian's first-order orbitals `C^z = C U^z_o` (`U^z_ai` the CPHF's,
//! `U^z_ji = −½ S^z_ji`, "The first-order quantities"):
//!
//! **E3** is `Σ Γ d³(mn|P)` by [`EriManager::cubic`] at the pairs against
//! C_o on both sides at s = −1 and the pair `(d, D)`, its Coulomb and
//! exchange launches apart, and `Σ W d³(P|Q)` by [`metric_cubic_into`] at Wᴶ and
//! at Wᴷ in the host pool.
//!
//! **E2** comes from [`EriManager::cubic_first_order`] over runs of
//! coordinates: its explicit pass at Γ^z, Coulomb's and exchange's apart,
//! is E2's `Σ Γ^z d²(mn|P)` slice z. The call hands back the run's `d^z`
//! and `c^z`, the full first-order fits, from which E2's metric weights
//! are formed,
//!
//! ```text
//! W^z_J = −½ (d^z dᵀ + d d^zᵀ),   W^z_K = X + Xᵀ,   X = Σ_ij c^z_ij c_ijᵀ
//! ```
//!
//! X by one gemm a coordinate on gpu0, and `Σ W^z d²(P|Q)` by
//! [`metric_second_into`] over the run's weights, one walk each kind, into
//! slice z. The call's cross terms, the Hessian's cross terms
//! differentiated at fixed integrals, are not E1's fit terms (#2824) and
//! are not asked.
//!
//! **E1's fit terms** are formed a pair (c, y) of first orders at a time
//! (`docs/cubic.md`, "The passes", item 3): for every x,
//!
//! ```text
//! A_J[c][x][y] = Σ_P d^y_P (T^x_P, D^c) − ½ d^yᵀ M^x d^c
//! A_K[c][x][y] = −2 Σ_ij c^y_ij · (T^x[C U^c_o, C_o]_ij − ½ M^x c^c_ij)
//! ```
//!
//! and slice c is `A[c][x][y] + A[c][y][x]`, over every pair of runs
//! `(a, b)`, `a ≤ b`, both ways round: c of one run, y of the other. The
//! three-centre parts are two [`EriManager::three_center_walk`] calls a
//! pair and way round, every c of one run against every y of the other at
//! once, between `C^c` and C_o: the stores `d^y ⊗ δ_ij` (the gradient
//! pass's s = 2) and `c^y` (s = −2), each transposed on gpu0, so the
//! derivative integrals are formed once a call rather than once a c. The
//! halved metric parts are row-dots over each
//! atom's aux rows, `Σ_ij Σ_(P ∈ A) c^y_P,ij (M¹_k c^c)_P,ij` and Coulomb's
//! of `d^y` alike: exchange's by gemms on gpu0 over the two runs' `c^y`
//! transposed, a pair of occupied orbitals fastest, Coulomb's on the host.
//! `tests/pytest/test_cubic_formula.py` holds this grouping to the page's
//! E1 fit terms on the model.
//!
//! After the last pair E2's and E1's terms are each summed over the three
//! ways to split `(x, y, z)` into a pair and a single, so every group is
//! symmetric by construction, as `one_electron_cubic`'s.
//!
//! **What it holds.** The fits `c^y` of a pair of runs, `n_aux n_occ²` a
//! coordinate, on the host and transposed on gpu0, and their Coulomb
//! stores a run at a time (`docs/cubic.md`, "What it holds"). Run a's are
//! the first-order call's with its explicit pass; each later run b's are
//! formed again by the call with neither pass, so a molecule of m runs
//! forms `m (m − 1) / 2` runs' fits twice over; at one run, every
//! coordinate's, nothing is formed again.
//!
//! **The run's width** is the widest, at most `3 n_atom` coordinates,
//! whose caller's buffers on gpu0 ([`EriManager::cubic_first_order_work`],
//! the pair's `C^z`, `c^z` transposed and the row-dots, and X) fit beside
//! the call's least ([`EriManager::cubic_first_order_least`]) within the
//! Hessian's limit, `[eri] mem_per_gpu` or its default, which unset holds
//! a run of one coordinate ([`DfCubicStep::mem_per_gpu`]; "The runs'
//! widths come from `[eri] mem_per_gpu`"). A width changes only which
//! coordinates share a derivative transform or a pass, and a coordinate's
//! slices then only by the order of the kernels' atomic adds. The run
//! logs one line of it before its first group, the width and the bytes it
//! was sized within, at `info`, or at `warn` for a run of one coordinate
//! short of every one, as `hessian_response` logs its batch.
//!
//! It writes no file: the `cubic` step writes the groups.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Budget, DeviceScratch, HeapSlab, Kind, Layout, Lease, PinnedScratch, Span,
};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{CubicInto, EriManager, ResidentScratch};
use fb_integrals_host::df_metric_cubic::metric_cubic_into;
use fb_integrals_host::df_metric_hessian::{metric_first_gather, metric_second_into};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::gradient::DfGradientStep;
use crate::steps::hessian::eri_limit;
use crate::steps::hessian_response::{HessianResponseStep, keeps_first_order};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::one_electron_cubic::sum_splits;
use crate::steps::scf::ScfStep;
use crate::steps::{Files, GPU0, OP_N, OP_T, aux_basis, lock_eri_and_every_gpu, table};

/// The step.
#[derive(Clone, Copy)]
pub struct DfCubicStep;

/// The three groups' fit parts on the host, each `[coulomb, exchange]`,
/// `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³,
/// symmetric under every permutation of its indices; and the run's
/// width.
pub struct DfCubicOutput {
    e3: [HeapSlab<f64>; 2],
    e2: [HeapSlab<f64>; 2],
    e1: [HeapSlab<f64>; 2],
    width: usize,
}

impl DfCubicOutput {
    /// E3's fit part, `Σ Γ d³(mn|P) + Σ W d³(P|Q)`, Coulomb's (Γᴶ, Wᴶ)
    /// then exchange's (Γᴷ, Wᴷ).
    #[must_use]
    pub fn e3(&self) -> [&[f64]; 2] {
        self.e3.each_ref().map(|s| &s[..])
    }

    /// E2's fit part, `Σ_(xy|z) [Σ_P ⟨Γ^z_P, T_P^xy⟩ + ⟨W^z_PQ, M^xy⟩]`,
    /// Coulomb's then exchange's.
    #[must_use]
    pub fn e2(&self) -> [&[f64]; 2] {
        self.e2.each_ref().map(|s| &s[..])
    }

    /// E1's fit terms, `Σ_(xy|z)` of the cross terms' derivative
    /// (`docs/cubic.md`, "The passes", item 3), Coulomb's then exchange's;
    /// E1's derivative J/K and one-electron terms are `cubic_response`'s.
    #[must_use]
    pub fn e1(&self) -> [&[f64]; 2] {
        self.e1.each_ref().map(|s| &s[..])
    }

    /// The coordinates a run of the first-order call took.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }
}

/// The coordinates of the second run of a pair at runs of `w` of `x`: as
/// many as follow the first run, at most `w`; none at one run.
fn second(x: usize, w: usize) -> usize {
    w.min(x - w.min(x))
}

/// The step's scratch at runs of `w` coordinates: on every GPU the
/// Hessian's resident scratch at two Coulomb pairs, the fitted derivative
/// transform's past it (whose records the three-centre walk reads too)
/// and the cubic pass's at one pair past that; then on gpu0 its own. One
/// layout for `mem_budget`'s declaration and `run`'s carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// Where the transform's and the cubic pass's records start.
    past: [(usize, usize); 2],
    /// gpu0's, the pair's runs a and b: M¹, `3 n_aux²`; the call's device
    /// work; a run's `U^z_o`, `n_ao n_occ w`; a's and b's `C^z`, as many
    /// each as its run; c, `n_aux n_occ²`; a's and b's `c^z` transposed,
    /// `n_occ² × n_aux` a coordinate; a run's `c^z`, then `(M¹_k c^z)ᵀ`,
    /// then a run's Coulomb stores transposed, `w n_aux n_occ²`; X, `w
    /// n_aux²`; the row-dots both ways round, `2 w² 3 n_atom`; and the
    /// three-centre walk's terms, `w² 3 n_atom`.
    m1: Span<f64>,
    work: Span<f64>,
    uo: Span<f64>,
    cz: [Span<f64>; 2],
    c: Span<f64>,
    yt: [Span<f64>; 2],
    zt: Span<f64>,
    x: Span<f64>,
    dots: Span<f64>,
    tc: Span<f64>,
    /// Pinned: the call's host work; d, `n_aux`; every coordinate's
    /// `d^z`, `n_aux 3 n_atom`, and `M¹_k d^z`, three times that; a's and
    /// b's `c^z`; a run's Coulomb stores `d^z ⊗ δ_ij` transposed, as its
    /// `c^z`; the walk's three-centre terms, `w² 3 n_atom`; the run's W^z,
    /// Coulomb's then exchange's, `2 w n_aux²`; their metric terms, `w (3
    /// n_atom)²`; the row-dots; and the staging, as long as the longest
    /// host end.
    h_work: Span<f64>,
    h_d: Span<f64>,
    h_m1: Span<f64>,
    h_dz: Span<f64>,
    h_mdz: Span<f64>,
    h_c: [Span<f64>; 2],
    h_sj: Span<f64>,
    h_tc: Span<f64>,
    h_w: Span<f64>,
    h_metric: Span<f64>,
    h_dots: Span<f64>,
    stage: Span<f64>,
}

impl Tenants {
    fn new(shared: &Shared, gpu: usize, w: usize) -> Tenants {
        let dims = &shared.dims;
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let (blk, wb) = (q * o * o, second(x, w));
        let h = EriManager::hessian_scratch(&dims.eri, dims.n_atom, 2, (0, 0));
        let t = EriManager::transform_derivative_scratch(&dims.eri, h);
        let end = EriManager::cubic_scratch(&dims.eri, dims.n_atom, 1, t);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(end.0);
        let _: Span<u8> = pinned.span(end.1);
        // gpu0 alone holds the rest: another GPU's spans are empty.
        let own = usize::from(gpu == GPU0);
        let (work, host) = EriManager::cubic_first_order_work(&dims.eri, dims.n_atom, o, w);
        let lens = [3 * q * q, n * o * w, blk, w * q * q];
        Tenants {
            past: [h, t],
            m1: device.span(own * 3 * q * q),
            work: device.span(own * work),
            uo: device.span(own * n * o * w),
            cz: [device.span(own * n * o * w), device.span(own * n * o * wb)],
            c: device.span(own * blk),
            yt: [device.span(own * w * blk), device.span(own * wb * blk)],
            zt: device.span(own * w * blk),
            x: device.span(own * w * q * q),
            dots: device.span(own * 2 * w * w * x),
            tc: device.span(own * w * w * x),
            h_work: pinned.span(own * host),
            h_d: pinned.span(own * q),
            h_m1: pinned.span(own * 3 * q * q),
            h_dz: pinned.span(own * q * x),
            h_mdz: pinned.span(own * 3 * q * x),
            h_c: [pinned.span(own * w * blk), pinned.span(own * wb * blk)],
            h_sj: pinned.span(own * w * blk),
            h_tc: pinned.span(own * w * w * x),
            h_w: pinned.span(own * 2 * w * q * q),
            h_metric: pinned.span(own * w * x * x),
            h_dots: pinned.span(own * 2 * w * w * x),
            stage: pinned.span(own * lens.into_iter().max().unwrap_or(0)),
            device,
            pinned,
        }
    }
}

/// gpu0's device bytes of the caller's buffers at runs of `w`
/// coordinates ([`Tenants`]'s gpu0 spans): the call's work, a run's
/// `U^z_o`, the pair's `C^z` and `c^z` transposed, a run's `c^z`, X, the
/// row-dots and the walk's terms, and c and M¹.
fn run_bytes(dims: &Dims, w: usize) -> u64 {
    let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
    let (blk, wb) = (q * o * o, second(x, w));
    let work = EriManager::cubic_first_order_work(&dims.eri, dims.n_atom, o, w).0;
    let doubles = work
        + n * o * (2 * w + wb)
        + blk * (1 + 2 * w + wb)
        + w * q * q
        + 3 * w * w * x
        + 3 * q * q;
    (doubles * size_of::<f64>()) as u64
}

/// The run's width: the most coordinates, one to `3 n_atom`, whose
/// [`DfCubicStep::mem_per_gpu`] is within the Hessian's limit
/// ([`eri_limit`]) and whose BLAS extents are 32-bit; 0 when one
/// coordinate's is not, which `mem_budget` refuses.
fn width(shared: &Shared, n_gpus: usize) -> usize {
    let Some(aux) = shared.aux.as_ref() else {
        return 0;
    };
    let dims = &shared.dims;
    let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
    let limit = eri_limit(shared);
    let fits_i32 = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    (1..=3 * dims.n_atom)
        .take_while(|&w| {
            DfCubicStep::mem_per_gpu(dims, aux, n_gpus, w) <= limit
                && fits_i32((n * o).checked_mul(w))
                && fits_i32((q * q).checked_mul(w))
                && fits_i32((q * o).checked_mul(o))
                && fits_i32(w.checked_mul(w))
        })
        .last()
        .unwrap_or(0)
}

impl DfCubicStep {
    /// The `[eri] mem_per_gpu` its runs of `width` coordinates take on
    /// `n_gpus` GPUs, bytes: the larger of the first-order call's least
    /// ([`EriManager::cubic_first_order_least`]) and the three-centre
    /// walk's ([`EriManager::three_center_walk_least`]) beside gpu0's
    /// buffers of a pair of such runs. The step's width is the widest whose bytes the
    /// key holds, and unset the key's default holds a width of one.
    ///
    /// ```
    /// use fb_steps::DfCubicStep;
    ///
    /// let molecule = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = fb_steps::Dims::count(&molecule, &basis, Some(&aux), (5, 5));
    /// let one = DfCubicStep::mem_per_gpu(&dims, &aux, 1, 1);
    /// assert!(one < DfCubicStep::mem_per_gpu(&dims, &aux, 1, 2));
    /// ```
    #[must_use]
    pub fn mem_per_gpu(d: &Dims, aux: &BasisSet, n_gpus: usize, width: usize) -> u64 {
        let first = EriManager::cubic_first_order_least(&d.eri, aux, d.n_beta, n_gpus).0;
        let walk = EriManager::three_center_walk_least(&d.eri, aux, d.n_beta).0;
        (first.max(walk) as u64).saturating_add(run_bytes(d, width))
    }
}

impl Step<MainBus> for DfCubicStep {
    const NAME: &'static str = "df_cubic";
    type Output = DfCubicOutput;
    type Reads = (
        EriStep,
        ScfStep,
        DfGradientStep,
        HessianShellStep,
        HessianResponseStep,
    );

    fn slot(bus: &MainBus) -> &Slot<DfCubicOutput> {
        &bus.df_cubic
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The six terms on the heap, `(3 n_atom)³` doubles each; on every GPU
    /// the Hessian's, the derivative transform's and the cubic pass's
    /// resident scratch, and on gpu0 the run's buffers and their pinned
    /// host ends (the module doc's "The run's width"); the manager's lock
    /// and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` for an open shell, for a basis past the cubic
    /// kernels' reach ([`EriManager::cubic_reach`]), and, naming `[eri]
    /// mem_per_gpu`, when it holds no batch of the cubic pass or of the
    /// first-order call ([`EriManager::cubic_first_order_fits`]), or no
    /// run of one coordinate beside it. `InvalidConfig` without `[eri]` or
    /// `[hessian] first_order_fock`, whose stacks give `C^z`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfCubicOutput> {
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step takes a closed shell, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        if !keeps_first_order(&shared.config) {
            return Err(Error::config(format!(
                "the {} step reads S^x whole: it runs with [hessian] first_order_fock = true",
                Self::NAME
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
        EriManager::cubic_reach(&dims.eri)?;
        EriManager::derivatives_reach(&dims.eri)?;
        let (o, gpus) = (dims.n_beta, budget.gpus());
        EriManager::three_center_fits(&dims.eri, aux, (o, o), 1, gpus, eri.mem_per_gpu)?;
        EriManager::cubic_first_order_fits(&dims.eri, aux, o, gpus, eri.mem_per_gpu)?;
        let w = width(shared, gpus);
        if w == 0 {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: it holds no {} run of one coordinate beside the \
                 first-order call's least, or an extent passes a 32-bit index; raise it",
                eri_limit(shared),
                Self::NAME
            )));
        }
        for gpu in 0..gpus {
            let t = Tenants::new(shared, gpu, w);
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * dims.n_atom;
        let terms = x * x * x;
        Ok(DfCubicOutput {
            e3: std::array::from_fn(|_| budget.heap(terms)),
            e2: std::array::from_fn(|_| budget.heap(terms)),
            e1: std::array::from_fn(|_| budget.heap(terms)),
            width: w,
        })
    }

    /// E3, then the runs of coordinates: each run a's `C^z` on gpu0, the
    /// first-order call, X and the metric weights, and the metric's
    /// second derivative at them; then every pair of runs (a, b), `b ≥ a`,
    /// b's fits formed again, their row-dots and three-centre passes; then
    /// E2 and E1 summed over the splits.
    ///
    /// # Errors
    /// The manager's calls', a copy's or a gemm's failure.
    #[allow(clippy::too_many_lines, reason = "the groups, in order")]
    fn run(
        out: &mut DfCubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let bases = (&shared.basis, aux);
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let (no, oo, blk, qq, xx) = (n * o, o * o, q * o * o, q * q, x * x);
        let w = out.width;
        let key = match shared.config.eri.as_ref().and_then(|e| e.mem_per_gpu) {
            Some(_) => "[eri] mem_per_gpu",
            None => "[eri] mem_per_gpu unset: the Hessian's limit, raised to a run of one",
        };
        let wider = if w < x {
            "; a larger [eri] mem_per_gpu widens them"
        } else {
            ""
        };
        let line = format!(
            "step '{}': runs of {w} of the {x} coordinates, the widest within {} B ({key}){wider}",
            Self::NAME,
            eri_limit(shared)
        );
        if w == 1 && w < x {
            log::warn!("{line}");
        } else {
            log::info!("{line}");
        }
        fb_core::log::flush();
        let scf = view.read(ScfStep);
        let pass = view.read(DfGradientStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let store = view.read(HessianShellStep);
        let response = view.read(HessianResponseStep);
        let pool = shared.host_pool();
        let pairs = pass.pairs();
        let (c_all, density) = (scf.c_device(), part(scf.d_device(), 0, n * n));
        let c_o = part(c_all, 0, no);
        // In range: `mem_budget` held every extent to an i32.
        let (qi, ooi) = (q as i32, oo as i32);

        let t = Tenants::new(shared, GPU0, w);
        let mut m1 = scratch.device(GPU0, t.m1);
        let mut work = scratch.device(GPU0, t.work);
        let mut uo = scratch.device(GPU0, t.uo);
        let [mut cz_a, mut cz_b] = t.cz.map(|s| scratch.device(GPU0, s));
        let mut c = scratch.device(GPU0, t.c);
        let [mut yt_a, mut yt_b] = t.yt.map(|s| scratch.device(GPU0, s));
        let mut zt = scratch.device(GPU0, t.zt);
        let mut xd = scratch.device(GPU0, t.x);
        let mut dots = scratch.device(GPU0, t.dots);
        let mut tc = scratch.device(GPU0, t.tc);
        let mut h_work = scratch.pinned(GPU0, t.h_work);
        let mut h_d = scratch.pinned(GPU0, t.h_d);
        let mut h_m1 = scratch.pinned(GPU0, t.h_m1);
        let mut h_dz = scratch.pinned(GPU0, t.h_dz);
        let mut h_mdz = scratch.pinned(GPU0, t.h_mdz);
        let [mut h_ca, mut h_cb] = t.h_c.map(|s| scratch.pinned(GPU0, s));
        let mut h_sj = scratch.pinned(GPU0, t.h_sj);
        let mut h_tc = scratch.pinned(GPU0, t.h_tc);
        let mut h_w = scratch.pinned(GPU0, t.h_w);
        let mut h_metric = scratch.pinned(GPU0, t.h_metric);
        let mut h_dots = scratch.pinned(GPU0, t.h_dots);
        let mut stage = Some(scratch.pinned(GPU0, t.stage));

        // d, M¹ and c on gpu0.
        for (row, value) in h_d.iter_mut().enumerate() {
            *value = 2.0 * (0..o).map(|i| pairs[q * (i + o * i) + row]).sum::<f64>();
        }
        {
            let gpu = held.gpu(GPU0);
            let mut h = stage.take().expect("the staging is home");
            pool.install(|| metric_first_gather(aux, store.metric_first(), &mut h_m1));
            h[..3 * qq].copy_from_slice(&h_m1);
            let mut h = turn_read!(gpu.stream().upload(&mut m1, h)?)?;
            h[..blk].copy_from_slice(pairs);
            stage = Some(turn_read!(gpu.stream().upload(&mut c, h)?)?);
        }

        // E3: the cubic pass, then the metric's at Wᴶ and Wᴷ.
        let third = scope!(info, "E3's fit part");
        {
            let [e3_j, e3_k] = &mut out.e3;
            manager.cubic(
                &dims.eri,
                bases,
                held,
                &mut ResidentScratch::new(scratch, t.past[1]),
                &[(&h_d[..], density)],
                (pairs, c_o, c_o, -1.0),
                CubicInto {
                    three_center: &mut e3_j[..],
                    exchange: Some(&mut e3_k[..]),
                    hessian: None,
                },
            )?;
            // Wᴶ = −½ d dᵀ, and Wᴷ the pass's W less it.
            let wj = &mut h_w[..qq];
            for b in 0..q {
                for a in 0..q {
                    wj[a + q * b] = -0.5 * h_d[a] * h_d[b];
                }
            }
            // The metric's terms into E1's slabs, zeroed before E1's.
            let [m_j, m_k] = &mut out.e1;
            pool.install(|| metric_cubic_into(aux, wj, m_j));
            let exchange_w = pass.exchange().map(|(_, w)| w);
            let (wj, wk) = h_w[..2 * qq].split_at_mut(qq);
            for (i, k) in wk.iter_mut().enumerate() {
                *k = pass.w()[i] + exchange_w.map_or(0.0, |w| w[i]) - wj[i];
            }
            pool.install(|| metric_cubic_into(aux, wk, m_k));
            for (to, from) in [(e3_j, m_j), (e3_k, m_k)] {
                to.iter_mut().zip(from.iter()).for_each(|(t, f)| *t += f);
            }
        }
        drop(third);

        // E2 a run a at a time, and E1's fit terms a pair of runs (a, b)
        // at a time, b from a on: each run's two scopes, accumulated.
        let [s_first, _] = response.first_order();
        let orders = (s_first, response.u());
        let mut h_scratch = ResidentScratch::new(scratch, (0, 0));
        let mut t_scratch = ResidentScratch::new(scratch, t.past[0]);
        let aux_rows: Vec<Range<usize>> = (0..dims.n_atom as u32)
            .map(|atom| {
                let first = aux.atom_shell_offset(atom);
                let end = first + aux.atom_shell_count(atom);
                let at = |shell: u32| {
                    if shell < aux.nshells() {
                        aux.ao_offset_sphe(shell) as usize
                    } else {
                        q
                    }
                };
                at(first)..at(end)
            })
            .collect();
        for term in &mut out.e1 {
            term.fill(0.0);
        }
        let runs: Vec<Range<usize>> = (0..x).step_by(w).map(|z| z..(z + w).min(x)).collect();
        for (ia, ra) in runs.iter().enumerate() {
            let runs_scope = scope!(info, "E2 and E1's fit terms");
            let ka = ra.len();
            // Run a's C^z, then the call with its explicit pass: E2's
            // three-centre slices, and a's d^z and c^z.
            stage = Some(first_orders(
                held.gpu(GPU0),
                (ra.clone(), (n, o)),
                orders,
                c_all,
                stage.take().expect("the staging is home"),
                (&mut uo, &mut cz_a),
            )?);
            {
                let [e2_j, e2_k] = &mut out.e2;
                manager.cubic_first_order(
                    &dims.eri,
                    bases,
                    held,
                    [&mut h_scratch, &mut t_scratch],
                    ((pairs, &h_d[..]), c_o, density),
                    part(&m1, 0, 3 * qq),
                    (ra.clone(), part(&cz_a, 0, no * ka)),
                    (&mut work, &mut h_work[..]),
                    (
                        Some((&mut e2_j[..], Some(&mut e2_k[..]))),
                        None,
                        &mut h_dz[..],
                        &mut h_ca[..blk * ka],
                    ),
                )?;
            }
            metric_first(&h_m1, &h_dz, &mut h_mdz, (ra.clone(), q, x));
            // a's c^z up, X = Σ_ij c^z_ij c_ijᵀ by a gemm a coordinate, and
            // c^z transposed into a's.
            {
                let gpu = held.gpu(GPU0);
                h_ca = transposed(gpu, (h_ca, ka), (q, oo), &mut zt, &mut yt_a)?;
                for zl in 0..ka {
                    gpu.gemm(
                        OP_N,
                        OP_T,
                        qi,
                        qi,
                        ooi,
                        1.0,
                        &part(&zt, blk * zl, blk),
                        qi,
                        &c,
                        qi,
                        0.0,
                        &mut part_mut(&mut xd, qq * zl, qq),
                        qi,
                    )?;
                }
                let h = stage.take().expect("the staging is home");
                let h = turn_read!(gpu.stream().download(h, &part(&xd, 0, qq * ka))?)?;
                // W^z_J = −½ (d^z dᵀ + d d^zᵀ) and W^z_K = X + Xᵀ.
                let (wj, wk) = h_w[..2 * w * qq].split_at_mut(w * qq);
                for (zl, z) in ra.clone().enumerate() {
                    let dz = &h_dz[q * z..q * (z + 1)];
                    for b in 0..q {
                        for a in 0..q {
                            let at = qq * zl + a + q * b;
                            wj[at] = -0.5 * (dz[a] * h_d[b] + h_d[a] * dz[b]);
                            wk[at] = h[at] + h[qq * zl + b + q * a];
                        }
                    }
                }
                stage = Some(h);
            }
            // Σ W^z d²(P|Q), one walk a kind, into slice z.
            let slices = ra.start * xx..ra.end * xx;
            for (kind, term) in out.e2.iter_mut().enumerate() {
                let weights = &h_w[kind * w * qq..][..ka * qq];
                let metric = &mut h_metric[..ka * xx];
                pool.install(|| metric_second_into(aux, weights, metric));
                let slab = &mut term[slices.clone()];
                slab.iter_mut()
                    .zip(metric.iter())
                    .for_each(|(t, m)| *t += m);
            }
            drop(runs_scope);

            let fit = scope!(info, "E1's fit terms");
            for rb in &runs[ia..] {
                let (kb, same) = (rb.len(), rb.start == ra.start);
                // A later run b's C^z and fits, formed again: the call
                // with neither pass.
                if !same {
                    stage = Some(first_orders(
                        held.gpu(GPU0),
                        (rb.clone(), (n, o)),
                        orders,
                        c_all,
                        stage.take().expect("the staging is home"),
                        (&mut uo, &mut cz_b),
                    )?);
                    manager.cubic_first_order(
                        &dims.eri,
                        bases,
                        held,
                        [&mut h_scratch, &mut t_scratch],
                        ((pairs, &h_d[..]), c_o, density),
                        part(&m1, 0, 3 * qq),
                        (rb.clone(), part(&cz_b, 0, no * kb)),
                        (&mut work, &mut h_work[..]),
                        (None, None, &mut h_dz[..], &mut h_cb[..blk * kb]),
                    )?;
                    metric_first(&h_m1, &h_dz, &mut h_mdz, (rb.clone(), q, x));
                    h_cb = transposed(held.gpu(GPU0), (h_cb, kb), (q, oo), &mut zt, &mut yt_b)?;
                }
                // The exchange metric's row-dots on gpu0: y of b against c
                // of a, then, b another run, y of a against c of b.
                let len = w * w * x;
                let sides = usize::from(!same) + 1;
                {
                    let gpu = held.gpu(GPU0);
                    let yb = if same { &yt_a } else { &yt_b };
                    let (a_side, b_side) =
                        ((part(&yt_a, 0, ka * blk), ka), (part(yb, 0, kb * blk), kb));
                    let m1 = part(&m1, 0, 3 * qq);
                    let shape = (&aux_rows[..], oo, w);
                    row_dots(
                        gpu,
                        (b_side, a_side),
                        m1,
                        &mut zt,
                        shape,
                        &mut part_mut(&mut dots, 0, len),
                    )?;
                    if !same {
                        row_dots(
                            gpu,
                            (a_side, b_side),
                            m1,
                            &mut zt,
                            shape,
                            &mut part_mut(&mut dots, len, len),
                        )?;
                    }
                    h_dots = turn_read!(
                        gpu.stream()
                            .download(h_dots, &part(&dots, 0, sides * len))?
                    )?;
                }
                // The three-centre terms, c of one run against y of the
                // other, both ways round unless the runs are one, by the
                // walk: Coulomb's stores d^y ⊗ δ_ij at s = 2, transposed
                // into zt, then exchange's c^y at s = −2, each between C^c
                // and C_o; and each element's metric part.
                for flip in [false, true].into_iter().take(sides) {
                    let (cs, ys) = if flip { (rb, ra) } else { (ra, rb) };
                    let (cz_c, yt_y) = match (flip, same) {
                        (true, _) => (&cz_b, &yt_a),
                        (false, true) => (&cz_a, &yt_a),
                        (false, false) => (&cz_a, &yt_b),
                    };
                    // T[y][c] at `yc`, (y, c), and T[c][y] at `cy`, (c, y).
                    let (yc, cy) = match (flip, same) {
                        (_, true) => (0, 0),
                        (false, false) => (0, len),
                        (true, false) => (len, 0),
                    };
                    let (kc, ky) = (cs.len(), ys.len());
                    h_sj[..ky * blk].fill(0.0);
                    for (yl, y) in ys.clone().enumerate() {
                        for (p, &dy) in h_dz[q * y..q * (y + 1)].iter().enumerate() {
                            for i in 0..o {
                                h_sj[blk * yl + oo * p + i + o * i] = dy;
                            }
                        }
                    }
                    h_sj = turn_read!(
                        held.gpu(GPU0)
                            .stream()
                            .upload(&mut part_mut(&mut zt, 0, ky * blk), h_sj)?
                    )?;
                    for (kind, scale) in [(0, 2.0), (1, -2.0)] {
                        let stores = if kind == 0 { &zt } else { yt_y };
                        manager.three_center_walk(
                            &dims.eri,
                            bases,
                            held,
                            &mut t_scratch,
                            (part(cz_c, 0, no * kc), c_o),
                            part(stores, 0, ky * blk),
                            &mut part_mut(&mut tc, 0, kc * ky * x),
                        )?;
                        h_tc = turn_read!(
                            held.gpu(GPU0)
                                .stream()
                                .download(h_tc, &part(&tc, 0, kc * ky * x))?
                        )?;
                        let e1 = &mut out.e1[kind];
                        for (cl, c) in cs.clone().enumerate() {
                            for (yl, y) in ys.clone().enumerate() {
                                for xi in 0..x {
                                    let metric = if kind == 0 {
                                        let (rows, axis) = (aux_rows[xi / 3].clone(), xi % 3);
                                        let (dy, dc) = (&h_dz[q * y..], &h_dz[q * c..]);
                                        let (my, mc) = (
                                            &h_mdz[q * (axis * x + y)..],
                                            &h_mdz[q * (axis * x + c)..],
                                        );
                                        -0.5 * rows
                                            .map(|p| dy[p] * mc[p] + dc[p] * my[p])
                                            .sum::<f64>()
                                    } else {
                                        let at = xi * w * w;
                                        h_dots[yc + at + yl + w * cl]
                                            + h_dots[cy + at + cl + w * yl]
                                    };
                                    // The walk's term is the pass's at
                                    // s = ½: its Γ is 2 s times the walk's.
                                    let a = 2.0 * scale * h_tc[cl + kc * (yl + ky * xi)] + metric;
                                    e1[(c * x + xi) * x + y] += a;
                                    e1[(c * x + y) * x + xi] += a;
                                }
                            }
                        }
                    }
                }
            }
            drop(fit);
        }
        for term in out.e2.iter_mut().chain(out.e1.iter_mut()) {
            sum_splits(x, term);
        }
        Ok(())
    }
}

/// A run's `C^z = C U^z_o` into `into` on gpu0, `U^z_o` up through `uo`
/// by the staging, which it hands back.
fn first_orders<'s>(
    gpu: &GpuResources,
    (zs, (n, o)): (Range<usize>, (usize, usize)),
    orders: (&[f64], &[f64]),
    c_all: &impl DeviceSlice<f64>,
    mut h: PinnedScratch<'s, f64>,
    (uo, into): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
) -> Result<PinnedScratch<'s, f64>> {
    let (no, k) = (n * o, zs.len());
    for (zl, z) in zs.enumerate() {
        first_order_orbitals(z, (n, o), orders, &mut h[no * zl..no * (zl + 1)]);
    }
    let h = turn_read!(gpu.stream().upload(&mut part_mut(uo, 0, no * k), h)?)?;
    // In range: `mem_budget` held `n_ao n_occ w` to an i32.
    let ni = n as i32;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        (o * k) as i32,
        ni,
        1.0,
        &part(c_all, 0, n * n),
        ni,
        &*uo,
        ni,
        0.0,
        &mut part_mut(into, 0, no * k),
        ni,
    )?;
    Ok(h)
}

/// A run's `k` fits `c^z` up from the host into `zt`, `n_aux × n_occ²`
/// a coordinate, and each transposed into `yt`, `n_occ² × n_aux`, a pair
/// of occupied orbitals fastest; the host end handed back.
fn transposed<'s>(
    gpu: &GpuResources,
    (h, k): (PinnedScratch<'s, f64>, usize),
    (q, oo): (usize, usize),
    zt: &mut DeviceScratch<'_, f64>,
    yt: &mut DeviceScratch<'_, f64>,
) -> Result<PinnedScratch<'s, f64>> {
    let blk = q * oo;
    let h = turn_read!(gpu.stream().upload(&mut part_mut(zt, 0, blk * k), h)?)?;
    // In range: `mem_budget` held `n_aux n_occ²` to an i32.
    let (qi, ooi) = (q as i32, oo as i32);
    for zl in 0..k {
        let from = part(&*zt, blk * zl, blk);
        gpu.geam(
            OP_T,
            OP_N,
            ooi,
            qi,
            1.0,
            &from,
            qi,
            0.0,
            &from,
            ooi,
            &mut part_mut(yt, blk * zl, blk),
            ooi,
        )?;
    }
    Ok(h)
}

/// The exchange metric's row-dots of an ordered pair of runs `(ys, cs)`
/// on gpu0, each its fits transposed ([`transposed`]) and its count: for
/// every y of the first, c of the second and `x = 3 A + k`,
/// `Σ_ij Σ_(P ∈ A) c^y_P,ij (M¹_k c^c)_P,ij` into `dots` at `x w² + y +
/// w c`, the runs' own indices; `(M¹_k c^c)ᵀ` formed in `zt` an axis at
/// a time, then a gemm an atom over its aux rows, `n_occ²` of them a row.
fn row_dots(
    gpu: &GpuResources,
    ((yt_y, ky), (yt_c, kc)): ((Part<'_, f64>, usize), (Part<'_, f64>, usize)),
    m1: Part<'_, f64>,
    zt: &mut DeviceScratch<'_, f64>,
    (rows, oo, w): (&[Range<usize>], usize, usize),
    dots: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let q = yt_c.len() / (oo * kc);
    let blk = q * oo;
    // In range: `mem_budget` held `n_aux n_occ²` and `w²` to an i32.
    let (qi, ooi, wi, blk_i) = (q as i32, oo as i32, w as i32, blk as i32);
    let at = |k: usize, r: &Range<usize>| (k - 1) * blk + oo * r.len();
    for axis in 0..3 {
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            ooi,
            qi,
            qi,
            1.0,
            &yt_c,
            ooi,
            blk as i64,
            &part(&m1, axis * q * q, q * q),
            qi,
            0,
            0.0,
            zt,
            ooi,
            blk as i64,
            kc as i32,
        )?;
        for (atom, r) in rows.iter().enumerate() {
            let mut into = part_mut(dots, (3 * atom + axis) * w * w, w * w);
            if r.is_empty() {
                gpu.stream().zero(&mut into)?;
                continue;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                ky as i32,
                kc as i32,
                (oo * r.len()) as i32,
                1.0,
                &part(&yt_y, oo * r.start, at(ky, r)),
                blk_i,
                &part(&*zt, oo * r.start, at(kc, r)),
                blk_i,
                0.0,
                &mut into,
                wi,
            )?;
        }
    }
    Ok(())
}

/// `M¹_k d^z` for the run's coordinates z, `n_aux` at `(k 3 n_atom + z)
/// n_aux` of `into`, on the host: Coulomb's metric row-dots read it.
fn metric_first(
    m1: &[f64],
    dz: &[f64],
    into: &mut [f64],
    (zs, q, x): (Range<usize>, usize, usize),
) {
    for axis in 0..3 {
        for z in zs.clone() {
            let d = &dz[q * z..q * (z + 1)];
            for p in 0..q {
                into[q * (axis * x + z) + p] =
                    (0..q).map(|r| m1[axis * q * q + p + q * r] * d[r]).sum();
            }
        }
    }
}

/// `U^z_o`, every row p and occupied column i, into `into`, `n × o`
/// column-major: `−½ S^z_pi` on the occupied rows, the CPHF's `U^z_ai` on
/// the virtual (`docs/cubic.md`, "The first-order quantities").
fn first_order_orbitals(
    z: usize,
    (n, o): (usize, usize),
    (s_first, u_vo): (&[f64], &[f64]),
    into: &mut [f64],
) {
    let v = n - o;
    for i in 0..o {
        for p in 0..n {
            into[p + n * i] = if p < o {
                -0.5 * s_first[n * n * z + p + n * i]
            } else {
                u_vo[v * o * z + (p - o) + v * i]
            };
        }
    }
}

/// None: the step writes no file (the module doc).
impl Files for DfCubicStep {
    fn files(_: &Config, _: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::new()
    }
}
