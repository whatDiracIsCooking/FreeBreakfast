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
//! exchange launches apart, and `Σ W d³(P|Q)` by [`metric_cubic`] at Wᴶ and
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
//! are not read.
//!
//! **E1's fit terms** are formed a pair (c, y) of first orders at a time,
//! after the runs, from every coordinate's `d^y` and `c^y` (`docs/cubic.md`,
//! "The passes", item 3): for every x,
//!
//! ```text
//! A_J[c][x][y] = Σ_P d^y_P (T^x_P, D^c) − ½ d^yᵀ M^x d^c
//! A_K[c][x][y] = −2 Σ_ij c^y_ij · (T^x[C U^c_o, C_o]_ij − ½ M^x c^c_ij)
//! ```
//!
//! and slice c is `A[c][x][y] + A[c][y][x]`. For each c the three-centre
//! parts are two [`EriManager::three_center`] passes over every y as its
//! several densities, between `C^c` and C_o: the stores `d^y ⊗ δ_ij` at
//! s = 2 and `c^y` at s = −2, beside a zero Coulomb pair. The halved
//! metric parts read `M¹_k d^y` (on the host) and `M¹_k c^y` (gemms on
//! gpu0, a run at a time), summed over each atom's aux rows on the host.
//! `tests/pytest/test_cubic_formula.py` holds this grouping to the page's
//! E1 fit terms on the model.
//!
//! After the last pair E2's and E1's terms are each summed over the three
//! ways to split `(x, y, z)` into a pair and a single, so every group is
//! symmetric by construction, as `one_electron_cubic`'s.
//!
//! **What it holds.** Every coordinate's `c^y` and `M¹_k c^y` on the
//! host, `n_aux n_occ² 3 n_atom` and three times that, in its pinned
//! scratch, and the Coulomb stores beside them: whole, not a pair of runs
//! at a time (`docs/cubic.md`, "What it holds").
//!
//! **The run's width** is the widest, at most `3 n_atom` coordinates,
//! whose caller's buffers on gpu0 ([`EriManager::cubic_first_order_work`]
//! and the run's `C^z`, `c^z` and X) fit beside the call's least
//! ([`EriManager::cubic_first_order_least`]) within the Hessian's
//! limit, `[eri] mem_per_gpu` or its default ("The runs' widths come from
//! `[eri] mem_per_gpu`"). A width changes only which coordinates share a
//! derivative transform, and a coordinate's slices then only by the order
//! of the kernels' atomic adds.
//!
//! It writes no file: the `cubic` step writes the groups.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{CubicInto, EriManager, ResidentScratch};
use fb_integrals_host::df_metric_cubic::metric_cubic;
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

/// The step's scratch at runs of `w` coordinates: on every GPU the
/// Hessian's resident scratch at two Coulomb pairs, the fitted derivative
/// transform's past it and the cubic pass's at one pair past that; then on
/// gpu0 its own. One layout for `mem_budget`'s declaration and `run`'s
/// carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// Where the transform's, the cubic pass's and the three-centre
    /// pass's records start.
    past: [(usize, usize); 3],
    /// gpu0's: M¹, `3 n_aux²`; the call's device work; a run's `U^z_o`
    /// and `C^z`, `n_ao n_occ w` each; c, `n_aux n_occ²`; a run's `c^z`,
    /// `w n_aux n_occ²`, `M¹_k c^z` of the run, likewise, and X, `w n_aux²`.
    m1: Span<f64>,
    work: Span<f64>,
    uo: Span<f64>,
    cz: Span<f64>,
    c: Span<f64>,
    stores: Span<f64>,
    z1: Span<f64>,
    x: Span<f64>,
    /// Pinned: the call's host work; d and a zero vector, `n_aux` each;
    /// every coordinate's `d^z`, `n_aux 3 n_atom`, `M¹_k d^z`, three times
    /// that, `c^z`, `n_aux n_occ² 3 n_atom`, `M¹_k c^z`, three times that,
    /// and the Coulomb stores `d^z ⊗ δ_ij`, as `c^z`; a pass's three-centre
    /// terms, `(3 n_atom)²`; the run's W^z, Coulomb's then exchange's,
    /// `2 w n_aux²`; their metric terms, `w (3 n_atom)²`; and the staging,
    /// as long as the longest host end.
    h_work: Span<f64>,
    h_d: Span<f64>,
    h_zero: Span<f64>,
    h_m1: Span<f64>,
    h_dz: Span<f64>,
    h_mdz: Span<f64>,
    h_stores: Span<f64>,
    h_mstores: Span<f64>,
    h_sj: Span<f64>,
    h_tc: Span<f64>,
    h_w: Span<f64>,
    h_metric: Span<f64>,
    stage: Span<f64>,
}

impl Tenants {
    fn new(shared: &Shared, gpu: usize, w: usize) -> Tenants {
        let dims = &shared.dims;
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let blk = q * o * o;
        let h = EriManager::hessian_scratch(&dims.eri, dims.n_atom, 2, (0, 0));
        let t = EriManager::transform_derivative_scratch(&dims.eri, h);
        let cubic = EriManager::cubic_scratch(&dims.eri, dims.n_atom, 1, t);
        let end = EriManager::three_center_scratch(&dims.eri, dims.n_atom, 1, cubic);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(end.0);
        let _: Span<u8> = pinned.span(end.1);
        // gpu0 alone holds the rest: another GPU's spans are empty.
        let own = usize::from(gpu == GPU0);
        let (work, host) = EriManager::cubic_first_order_work(&dims.eri, dims.n_atom, o, w);
        let lens = [3 * q * q, n * o * w, blk, w * q * q, q * q, w * blk];
        Tenants {
            past: [h, t, cubic],
            m1: device.span(own * 3 * q * q),
            work: device.span(own * work),
            uo: device.span(own * n * o * w),
            cz: device.span(own * n * o * w),
            c: device.span(own * blk),
            stores: device.span(own * w * blk),
            z1: device.span(own * w * blk),
            x: device.span(own * w * q * q),
            h_work: pinned.span(own * host),
            h_d: pinned.span(own * q),
            h_zero: pinned.span(own * q),
            h_m1: pinned.span(own * 3 * q * q),
            h_dz: pinned.span(own * q * x),
            h_mdz: pinned.span(own * 3 * q * x),
            h_stores: pinned.span(own * x * blk),
            h_mstores: pinned.span(own * 3 * x * blk),
            h_sj: pinned.span(own * x * blk),
            h_tc: pinned.span(own * x * x),
            h_w: pinned.span(own * 2 * w * q * q),
            h_metric: pinned.span(own * w * x * x),
            stage: pinned.span(own * lens.into_iter().max().unwrap_or(0)),
            device,
            pinned,
        }
    }
}

/// gpu0's device bytes of the caller's buffers at runs of `w`
/// coordinates: the call's work, the run's `U^z_o`, `C^z`, `c^z` and X,
/// and c and M¹.
fn run_bytes(dims: &Dims, w: usize) -> u64 {
    let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
    let work = EriManager::cubic_first_order_work(&dims.eri, dims.n_atom, o, w).0;
    let doubles = work + 2 * n * o * w + (2 * w + 1) * q * o * o + w * q * q + 3 * q * q;
    (doubles * size_of::<f64>()) as u64
}

/// The run's width: the most coordinates, one to `3 n_atom`, whose
/// buffers ([`run_bytes`]) beside the call's least fit the Hessian's
/// limit ([`eri_limit`]) and whose BLAS extents are 32-bit; 0 when one
/// coordinate's do not, which `mem_budget` refuses.
fn width(shared: &Shared, n_gpus: usize) -> usize {
    let Some(aux) = shared.aux.as_ref() else {
        return 0;
    };
    let dims = &shared.dims;
    let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
    let least = EriManager::cubic_first_order_least(&dims.eri, aux, o, n_gpus).0 as u64;
    let limit = eri_limit(shared);
    let fits_i32 = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    (1..=3 * dims.n_atom)
        .take_while(|&w| {
            least.saturating_add(run_bytes(dims, w)) <= limit
                && fits_i32((n * o).checked_mul(w))
                && fits_i32((q * q).checked_mul(w))
                && fits_i32((q * o).checked_mul(o))
        })
        .last()
        .unwrap_or(0)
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

    /// E3, then the runs of coordinates: each run's `C^z` on gpu0, the
    /// first-order call, X and the metric weights, and the metric's
    /// second derivative at them; then E2 and E1 summed over the splits.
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
        let (no, blk, qq, xx) = (n * o, q * o * o, q * q, x * x);
        let w = out.width;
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
        let (ni, qi, ooi) = (n as i32, q as i32, (o * o) as i32);

        let t = Tenants::new(shared, GPU0, w);
        let mut m1 = scratch.device(GPU0, t.m1);
        let mut work = scratch.device(GPU0, t.work);
        let mut uo = scratch.device(GPU0, t.uo);
        let mut cz = scratch.device(GPU0, t.cz);
        let mut c = scratch.device(GPU0, t.c);
        let mut stores = scratch.device(GPU0, t.stores);
        let mut z1 = scratch.device(GPU0, t.z1);
        let mut xd = scratch.device(GPU0, t.x);
        let mut h_work = scratch.pinned(GPU0, t.h_work);
        let mut h_d = scratch.pinned(GPU0, t.h_d);
        let mut h_zero = scratch.pinned(GPU0, t.h_zero);
        let mut h_m1 = scratch.pinned(GPU0, t.h_m1);
        let mut h_dz = scratch.pinned(GPU0, t.h_dz);
        let mut h_mdz = scratch.pinned(GPU0, t.h_mdz);
        let mut h_stores = scratch.pinned(GPU0, t.h_stores);
        let mut h_mstores = scratch.pinned(GPU0, t.h_mstores);
        let mut h_sj = scratch.pinned(GPU0, t.h_sj);
        let mut h_tc = scratch.pinned(GPU0, t.h_tc);
        let mut h_w = scratch.pinned(GPU0, t.h_w);
        let mut h_metric = scratch.pinned(GPU0, t.h_metric);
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
            let metric_j = pool.install(|| metric_cubic(aux, wj));
            let exchange_w = pass.exchange().map(|(_, w)| w);
            let (wj, wk) = h_w[..2 * qq].split_at_mut(qq);
            for (i, k) in wk.iter_mut().enumerate() {
                *k = pass.w()[i] + exchange_w.map_or(0.0, |w| w[i]) - wj[i];
            }
            let metric_k = pool.install(|| metric_cubic(aux, wk));
            for (to, from) in [(e3_j, metric_j), (e3_k, metric_k)] {
                to.iter_mut().zip(from).for_each(|(t, f)| *t += f);
            }
        }
        drop(third);

        // E2 and E1's fit terms, a run of coordinates at a time.
        let runs = scope!(info, "E2 and E1's fit terms");
        let [s_first, _] = response.first_order();
        let u_vo = response.u();
        let mut h_scratch = ResidentScratch::new(scratch, (0, 0));
        let mut t_scratch = ResidentScratch::new(scratch, t.past[0]);
        for zs in (0..x).step_by(w).map(|z| z..(z + w).min(x)) {
            let k = zs.len();
            // U^z_o, every row p and occupied column i, then C^z = C U^z_o.
            {
                let gpu = held.gpu(GPU0);
                let mut h = stage.take().expect("the staging is home");
                for (zl, z) in zs.clone().enumerate() {
                    first_order_orbitals(
                        z,
                        (n, o),
                        (s_first, u_vo),
                        &mut h[no * zl..no * (zl + 1)],
                    );
                }
                stage = Some(turn_read!(
                    gpu.stream().upload(&mut part_mut(&mut uo, 0, no * k), h)?
                )?);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    (o * k) as i32,
                    ni,
                    1.0,
                    &part(c_all, 0, n * n),
                    ni,
                    &uo,
                    ni,
                    0.0,
                    &mut cz,
                    ni,
                )?;
            }
            {
                let [e2_j, e2_k] = &mut out.e2;
                let [e1_j, e1_k] = &mut out.e1;
                manager.cubic_first_order(
                    &dims.eri,
                    bases,
                    held,
                    [&mut h_scratch, &mut t_scratch],
                    ((pairs, &h_d[..]), c_o, density),
                    part(&m1, 0, 3 * qq),
                    (zs.clone(), part(&cz, 0, no * k)),
                    (&mut work, &mut h_work[..]),
                    (
                        &mut e2_j[..],
                        Some(&mut e2_k[..]),
                        [&mut e1_j[..], &mut e1_k[..]],
                        &mut h_dz[..],
                        &mut h_stores[blk * zs.start..blk * zs.end],
                    ),
                )?;
            }
            // X = Σ_ij c^z_ij c_ijᵀ on gpu0, a gemm a coordinate, and the
            // run's `M¹_k c^z` down for E1's metric terms.
            {
                let gpu = held.gpu(GPU0);
                let mut h = stage.take().expect("the staging is home");
                h[..blk * k].copy_from_slice(&h_stores[blk * zs.start..blk * zs.end]);
                let mut h = turn_read!(
                    gpu.stream()
                        .upload(&mut part_mut(&mut stores, 0, blk * k), h)?
                )?;
                for axis in 0..3 {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        qi,
                        (o * o * k) as i32,
                        qi,
                        1.0,
                        &part(&m1, axis * qq, qq),
                        qi,
                        &stores,
                        qi,
                        0.0,
                        &mut z1,
                        qi,
                    )?;
                    h = turn_read!(gpu.stream().download(h, &part(&z1, 0, blk * k))?)?;
                    h_mstores[blk * (axis * x + zs.start)..blk * (axis * x + zs.end)]
                        .copy_from_slice(&h[..blk * k]);
                }
                stage = Some(h);
                for zl in 0..k {
                    gpu.gemm(
                        OP_N,
                        OP_T,
                        qi,
                        qi,
                        ooi,
                        1.0,
                        &part(&stores, blk * zl, blk),
                        qi,
                        &c,
                        qi,
                        0.0,
                        &mut part_mut(&mut xd, qq * zl, qq),
                        qi,
                    )?;
                }
                let h = stage.take().expect("the staging is home");
                let h = turn_read!(gpu.stream().download(h, &part(&xd, 0, qq * k))?)?;
                // W^z_J = −½ (d^z dᵀ + d d^zᵀ) and W^z_K = X + Xᵀ.
                let (wj, wk) = h_w[..2 * w * qq].split_at_mut(w * qq);
                for (zl, z) in zs.clone().enumerate() {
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
            let slices = zs.start * xx..zs.end * xx;
            for (kind, term) in out.e2.iter_mut().enumerate() {
                let weights = &h_w[kind * w * qq..][..k * qq];
                let metric = &mut h_metric[..k * xx];
                pool.install(|| metric_second_into(aux, weights, metric));
                let slab = &mut term[slices.clone()];
                slab.iter_mut()
                    .zip(metric.iter())
                    .for_each(|(t, m)| *t += m);
            }
        }
        drop(runs);

        // E1's fit terms, a pair (c, y) of first orders at a time.
        let fit = scope!(info, "E1's fit terms");
        h_zero.fill(0.0);
        h_sj.fill(0.0);
        for y in 0..x {
            for i in 0..o {
                let at = blk * y + q * (i + o * i);
                h_sj[at..at + q].copy_from_slice(&h_dz[q * y..q * (y + 1)]);
            }
        }
        for axis in 0..3 {
            for y in 0..x {
                let dy = &h_dz[q * y..q * (y + 1)];
                for p in 0..q {
                    h_mdz[q * (axis * x + y) + p] =
                        (0..q).map(|r| h_m1[axis * qq + p + q * r] * dy[r]).sum();
                }
            }
        }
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
        let mut records = ResidentScratch::new(scratch, t.past[2]);
        for c in 0..x {
            // C^c = C U^c_o into C^z's head.
            {
                let gpu = held.gpu(GPU0);
                let mut h = stage.take().expect("the staging is home");
                first_order_orbitals(c, (n, o), (s_first, u_vo), &mut h[..no]);
                stage = Some(turn_read!(
                    gpu.stream().upload(&mut part_mut(&mut uo, 0, no), h)?
                )?);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    o as i32,
                    ni,
                    1.0,
                    &part(c_all, 0, n * n),
                    ni,
                    &uo,
                    ni,
                    0.0,
                    &mut cz,
                    ni,
                )?;
            }
            // Coulomb's, the stores d^y ⊗ δ_ij at s = 2, then exchange's,
            // the stores c^y at s = −2, each between C^c and C_o.
            for (kind, scale) in [(0, 2.0), (1, -2.0)] {
                let slab = if kind == 0 { &h_sj } else { &h_stores };
                manager.three_center(
                    &dims.eri,
                    bases,
                    held,
                    &mut records,
                    &[(&h_zero[..], density)],
                    (&slab[..], part(&cz, 0, no), c_o, scale),
                    &mut h_tc[..],
                    None,
                )?;
                let e1 = &mut out.e1[kind];
                for y in 0..x {
                    for xi in 0..x {
                        let (rows, axis) = (aux_rows[xi / 3].clone(), xi % 3);
                        let metric = if kind == 0 {
                            let (dy, dc) = (&h_dz[q * y..], &h_dz[q * c..]);
                            let (my, mc) =
                                (&h_mdz[q * (axis * x + y)..], &h_mdz[q * (axis * x + c)..]);
                            -0.5 * rows.map(|p| dy[p] * mc[p] + dc[p] * my[p]).sum::<f64>()
                        } else {
                            let (cy, cc) = (&h_stores[blk * y..], &h_stores[blk * c..]);
                            let (my, mc) = (
                                &h_mstores[blk * (axis * x + y)..],
                                &h_mstores[blk * (axis * x + c)..],
                            );
                            (0..o * o)
                                .map(|ij| {
                                    rows.clone()
                                        .map(|p| {
                                            let at = q * ij + p;
                                            cy[at] * mc[at] + cc[at] * my[at]
                                        })
                                        .sum::<f64>()
                                })
                                .sum::<f64>()
                        };
                        let a = h_tc[x * y + xi] + metric;
                        e1[(c * x + xi) * x + y] += a;
                        e1[(c * x + y) * x + xi] += a;
                    }
                }
            }
        }
        drop(fit);
        for term in out.e2.iter_mut().chain(out.e1.iter_mut()) {
            sum_splits(x, term);
        }
        Ok(())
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
