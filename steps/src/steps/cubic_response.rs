//! The response groups of the closed-shell DF-RHF cubic force constants
//! that need no second-derivative integral (`docs/cubic.md`, "The four
//! groups", "The passes" items 4 and 5, "Steps"): E1's derivative J/K and
//! one-electron terms, and E0, each `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k`, in the atoms' order,
//! symmetric by construction. On every GPU under the manager's lock, its
//! BLAS on gpu0.
//!
//! With U^x the Hessian's first-order orbitals ("The first-order
//! quantities": `U^x_ai` the CPHF's, `U^x_ji = −½ S^x_ji`), `U^x_o` their
//! occupied columns and `L_x = C U^x_o`, `n_ao × n_occ`, the left factors:
//!
//! **E1** is `Σ_(xy|z) [⟨D_2^xy, J_d^(z)⟩ + (C U^x_o | T^z | C U^y_o) ·
//! c + ⟨D_2^xy, h^z⟩] = Σ_(xy|z) 4 ⟨L_x, V^z_y + h^z L_y⟩`, `V^z_y = Σ_P
//! T^z_P L_y (d_P I − c_P)` from [`EriManager::jk_derivative_first_order`] at
//! every left factor against C_o, the fit held fixed, and h^z = T^z + V^z
//! the one-electron first derivatives gathered from `hessian_shell`'s
//! store (built a run of atoms at a time past the host cap, as
//! `hessian_response` builds them). Each block of V the call hands over is
//! contracted with every left factor by one gemm before the next.
//!
//! **E0** is the page's three terms. Its MO products, `Σ_(xy|z) 4 ⟨(F^[z]
//! + ε U^z) P, Q^xy⟩ + 4 Σ_i ε_i X̃^xyz_ii`, are triple products of the
//! stacks S^x, κ^x = −U^x − ½ S^x and `F̄^z = (F^[z] + ε U^z)_{:,o}`,
//! each a sum over every permutation of `(x, y, z)`:
//!
//! ```text
//! T_ABC(a, b, c) = ⟨X^a, B^b C^c_o⟩ = Σ_pi X^a_pi (B^b C^c)_pi
//! E0_MO = Σ_perm [ 3/2 T(F̄, S, S) + 2 T(F̄, S, κ) + 2 T(F̄, κ, κ)
//!                  − 5/4 T(S̃, S, S) − 2/3 T(κ̃, κ, κ) − 3/2 T(S̃, S, κ) − T(S̃, κ, κ) ]
//! ```
//!
//! `S̃^x_pi = ε_i S^x_pi` and `κ̃^x_pi = −ε_i κ^x_pi`, so `⟨Ã^a, B^b C^c_o⟩ =
//! Σ_i ε_i (A^a B^b C^c)_ii`: two gemms a middle index b, each term
//! weighted into one `(3 n_atom)³` accumulator on gpu0. The middle stacks
//! S^x and κ^x, `n_ao²` a coordinate, are on gpu0 a run of coordinates at
//! a time; the outer and right ones, `n_ao n_occ` a coordinate, whole, as
//! the left factors are, since each middle index meets every outer and
//! right one. Its fit terms,
//! `Σ_(yz|x) [Σ_P d^x_P ⟨T_P, D_2^yz⟩ − 2 Σ_P ⟨T_P, U^y c̃^x_P U^zᵀ + U^z
//! c̃^x_P U^yᵀ⟩]`, are, in B's gauge (`B = L⁻¹ T`, `M = L Lᵀ`, `c = L⁻ᵀ
//! B_oo`),
//!
//! ```text
//! f(x, y; z) = −4 Σ_Q ⟨H^xy_Q, ṽ^z_Q⟩,   H^xy = (L_x | B | L_y),   ṽ^z = v^z − 2 tr(v^z) I
//! v^z = L c^z = r^z + Z^z,   r^z = B^[z] − ½ L⁻¹ M^z c,   Z^z_ij = (L_z | B | C_o)_ij + (L_z | B | C_o)_ji
//! ```
//!
//! `n_occ × n_occ` an aux row, `B^[z]` [`EriManager::transform_derivative`]'s
//! between C_o and C_o: d^x enters as `L⁻ᵀ 2 tr(v^x)` and c^x as `L⁻ᵀ
//! v^x` ("The first-order quantities"' `d^x = M⁻¹ (g^x + u(D^x))`, `c^x_ij
//! = M⁻¹ (R^x_ij + (U^xᵀ T + Tᵀ U^x)_ij)`, `L⁻¹ g^x = 2 Σ_i r^x_ii`). It is
//! formed a run of atoms at a time: the run's `v^z` on gpu0, its `B^[z]`
//! carried in a slab of atoms at a time, then down to the host, and for
//! each block of left factors one pass over B, [`EriManager::lambda_stack`]
//! with the block the stack and the run's `ṽ^z` the slab,
//!
//! ```text
//! Λ^xz = Σ_Q (B_Q L_x) ṽ^z_Q,   f(y, x; z) = −4 ⟨L_y, Λ^xz⟩
//! ```
//!
//! then one gemm of the block's Λ against every `L_y` (`ṽ^z` is symmetric
//! in its two occupied indices). The run's coordinates are the second
//! gemm's columns, so its cost, `n_aux n_ao n_occ² 3 n_atom` a run
//! coordinate, is the same at any run; only B's half-transform by every
//! left factor, `n_aux n_ao² n_occ 3 n_atom`, `n_ao / (3 s n_occ)` of it,
//! is made again a run. No `n_mo²` object is held for every pair, nor any
//! left factor's `(L_x | B | C)`.
//!
//! **The widths** are the step's own (`docs/cubic.md`, "What it holds"):
//! the run the widest, at most every atom, and at it the block of left
//! factors the widest, at most every one, whose buffers on gpu0, the run's
//! `v^z` (`n_aux n_occ²` a coordinate) the largest at scale, fit beside
//! the least of the calls a run makes within `[eri] mem_per_gpu`, as
//! `df_cubic`'s run is planned; unset, the Hessian's limit (the larger of
//! 2 GiB and the least a Hessian runs at) raised to a run of one atom at a
//! block of every left factor, one pass over B a run; a run of one atom
//! is logged at `warn`. The run is widened first, at a block of one and
//! `B^[z]` an atom at a time: a run half-transforms B by every left factor
//! again, a block only makes fewer passes. Then the block, and last the
//! slab of `B^[z]`, at most the run, since a narrower slab only walks the
//! derivative integrals' cells again.
//! The derivative J/K takes its own blocks within the run. A width changes
//! only the order of the sums. The run logs one line of its widths before
//! its first group, the run, the block, the slab and the bytes they were
//! sized within, at `info`, or at `warn` for a run of one atom short of
//! every one, as `hessian_response` logs its batch. At `debug` a line,
//! flushed, as the derivative J/K carries each run's block of left
//! factors: the stamps time its walk and sums.
//!
//! **Its files** ([`cube_files`]), each a group `(3 n_atom)³` in C order
//! as held, written by the generic write under `[cubic_response] write`
//! and read into the groups by the generic load, which makes no pass
//! over B.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, PinnedScratch, Span, widest};
use fb_core_gpu::device::{part, part_mut, wwr_blas_diag_type, wwr_blas_fill_mode};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriManager, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::cubes::{cube_files, extents_fit, sum_splits, triple};
use crate::steps::eri::EriStep;
use crate::steps::hessian::eri_limit;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, LEFT, OP_N, OP_T, aux_basis, lock_eri_and_every_gpu, log_widths};

const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;

/// The step.
#[derive(Clone, Copy)]
pub struct CubicResponseStep;

/// The two groups on the host, each `(3 n_atom)³` at `(x 3 n_atom + y) 3
/// n_atom + z`, hartree/bohr³, symmetric under every permutation of its
/// indices; and what the run took.
pub struct CubicResponseOutput {
    e1: HeapSlab<f64>,
    e0: HeapSlab<f64>,
    atoms: usize,
    block: usize,
    slab: usize,
    passes: usize,
}

impl CubicResponseOutput {
    /// E1's terms this step takes, `Σ_(xy|z) [⟨D_2^xy, J_d^(z)⟩ + (C U^x_o
    /// | T^z | C U^y_o) · c + ⟨D_2^xy, h^z⟩]` (`docs/cubic.md`, "The passes",
    /// item 4); E1's fit terms are `df_cubic`'s.
    #[must_use]
    pub fn e1(&self) -> &[f64] {
        &self.e1
    }

    /// E0 whole (`docs/cubic.md`, "The four groups").
    #[must_use]
    pub fn e0(&self) -> &[f64] {
        &self.e0
    }

    /// The atoms a run: the widest whose buffers fit beside the run's
    /// calls' least within `[eri] mem_per_gpu` (the module doc's "The
    /// widths").
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }

    /// The left factors a block of the fit terms' passes over B.
    #[must_use]
    pub fn block(&self) -> usize {
        self.block
    }

    /// The passes over B the run made: the derivative J/K's walk, a
    /// derivative transform a run, each orbital-block transform and each
    /// block's [`EriManager::lambda_stack`].
    #[must_use]
    pub fn passes(&self) -> usize {
        self.passes
    }
}

/// The run's widths, `(s, b, a)`, each the [`widest`]: the most atoms a
/// run, `s`, from one to `n_atom`, at a block of one left factor and
/// `B^[z]` an atom at a time; at it the most left factors a block, `b`, at
/// most `3 n_atom`; then the most atoms of `B^[z]` a slab, `a`, at most
/// `s`; each with every BLAS extent a 32-bit index and its [`run_bytes`],
/// the device's alone, within [`run_limit`]. `(0, 0, 0)` when a run of one
/// atom at a block of one does not fit, which `mem_budget` refuses.
fn widths(shared: &Shared) -> (usize, usize, usize) {
    let Some(aux) = shared.aux.as_ref() else {
        return (0, 0, 0);
    };
    let dims = &shared.dims;
    let limit = run_limit(shared, aux);
    let bytes = |w| (run_bytes(shared, aux, w) as usize, 0);
    let atoms: Vec<usize> = (1..=dims.n_atom)
        .filter(|&s| extents_fit(dims, s, 1))
        .collect();
    let Some(s) = widest(&atoms, (limit, limit), |s| bytes((s, 1, 1))) else {
        return (0, 0, 0);
    };
    let blocks: Vec<usize> = (1..=3 * dims.n_atom)
        .filter(|&b| extents_fit(dims, s, b))
        .collect();
    let b = widest(&blocks, (limit, limit), |b| bytes((s, b, 1))).unwrap_or(0);
    let a = widest(&Vec::from_iter(1..=s), (limit, limit), |a| bytes((s, b, a))).unwrap_or(0);
    (s, b, a)
}

/// The bytes a run of `s` atoms at blocks of `b` left factors is sized
/// within: `[eri] mem_per_gpu`, or unset the Hessian's limit
/// ([`eri_limit`], the larger of 2 GiB and the least a Hessian runs at)
/// raised to a run of one atom at a block of every left factor and
/// `B^[z]` an atom at a time, so an unset key runs a large molecule at the
/// narrowest run, one pass over B, rather than refusing it.
fn run_limit(shared: &Shared, aux: &BasisSet) -> u64 {
    match shared.options::<EriStep>().mem_per_gpu {
        Some(limit) => limit,
        None => {
            let every = 3 * shared.dims.n_atom;
            eri_limit(shared).max(run_bytes(shared, aux, (1, every, 1)))
        }
    }
}

/// A run's bytes at [`widths`]' `(s, b, a)`: the step's own buffers on
/// gpu0 ([`Tenants::own`]) beside the least of the calls a run makes of
/// the ERI buffer ([`calls_least`]), as `df_cubic`'s run is sized beside
/// its call's.
fn run_bytes(shared: &Shared, aux: &BasisSet, (s, b, a): (usize, usize, usize)) -> u64 {
    let least = calls_least(&shared.dims, aux, (s, b)).0;
    (least + Tenants::new(shared, (s, b, a)).own()) as u64
}

/// The `(device, pinned)` bytes of the ERI buffer the calls of a run of
/// `s` atoms at blocks of `b` left factors take at their least: the
/// derivative J/K's at one atom and R's `n_occ` columns whole, the
/// derivative transform's between C_o and C_o, the transform's of a block
/// of the run's left factors against C_o ([`z_block`]), and the stack's,
/// a block of left factors against the run's `ṽ^z`.
fn calls_least(dims: &Dims, aux: &BasisSet, (s, b): (usize, usize)) -> (usize, usize) {
    let (n, o) = (dims.n_ao, dims.n_beta);
    [
        EriManager::jk_derivative_least(&dims.eri, aux, o, 1),
        EriManager::transform_derivative_least(&dims.eri, aux, (o, o)),
        EriManager::transform_least(&dims.eri, (z_block(n, o, s, b) * o, o)),
        EriManager::lambda_stack_least(&dims.eri, (o, 3 * s * o), b),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// The left factors a transform of `Z^z` takes: the block, at most the
/// run's `3 s` and `n_ao / n_occ` (a left block of at most `n_ao`).
fn z_block(n: usize, o: usize, s: usize, b: usize) -> usize {
    b.min(3 * s).min(n / o.max(1)).max(1)
}

/// The step's scratch on gpu0: the derivative J/K's records at the start
/// of each kind, the derivative transform's past them, then its own, at
/// [`widths`]' `(s, b, a)`. One layout for
/// `mem_budget`'s declaration and the body's carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// Where the derivative transform's records start.
    past: (usize, usize),
    /// Where the step's own device tenants start, past every record.
    start: usize,
    /// The left factors `L_x`, `n_ao n_occ` each, and `U^x_o`, likewise.
    lall: Span<f64>,
    uo: Span<f64>,
    /// L, its factorization's tile and flag; M¹, `3 n_aux²`; c, `n_aux
    /// n_occ²`; `vec(I)`, `n_occ²`; a run's traces, `n_aux`.
    l: Span<f64>,
    tile: Span<f64>,
    flag: Span<i32>,
    m1: Span<f64>,
    c: Span<f64>,
    e: Span<f64>,
    tr: Span<f64>,
    /// A slab of `a` atoms' `B^[z]`, `3 a n_aux n_occ²`; a run's `v^z`, `3
    /// s n_aux n_occ²`; one `L⁻¹ M^z c`.
    slab: Span<f64>,
    vt: Span<f64>,
    zm: Span<f64>,
    /// A block's `Λ^x = Σ_Q B_Q L_x ṽ^z_Q` for the run's z, `n_ao n_occ 3
    /// s b`; a block's f, `3 n_atom 3 s b`.
    y: Span<f64>,
    f: Span<f64>,
    /// E1: a block of V's products, `3 n_atom 3 s 3 n_atom`; a run's h^z,
    /// `3 s n_ao²`; `h^z L`, `n_ao n_occ 3 n_atom`; its products, `(3
    /// n_atom)²`.
    a1: Span<f64>,
    hx: Span<f64>,
    hl: Span<f64>,
    e1h: Span<f64>,
    /// E0's MO products: a run's S^x and κ^x, `3 s n_ao²` each; F̄, S_o,
    /// κ_o, S̃ and κ̃, `n_ao n_occ 3 n_atom` each; a middle factor's
    /// product, likewise; the accumulator, `(3 n_atom)³`.
    s_x: Span<f64>,
    k_x: Span<f64>,
    occ: [Span<f64>; 5],
    product: Span<f64>,
    t3: Span<f64>,
    /// The pinned staging, as long as the longest host end; the run's
    /// `ṽ^z` on the host, the stack's slab, `3 s n_aux n_occ²`.
    stage: Span<f64>,
    vh: Span<f64>,
}

impl Tenants {
    fn new(shared: &Shared, (s, b, a): (usize, usize, usize)) -> Tenants {
        let dims = &shared.dims;
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let (w, oo) = (3 * s, o * o);
        let records = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
        let past = EriManager::transform_derivative_scratch(&dims.eri, records);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(past.0);
        let _: Span<u8> = pinned.span(past.1);
        let start = device.bytes();
        let tile = fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE;
        let lens = [
            n * o * x,
            3 * q * q,
            q * oo * z_block(n, o, s, b),
            n * o * w * b,
            x * w * x,
            x * x * x,
            2 * w * n * n,
        ];
        Tenants {
            past: records,
            start,
            lall: device.span(n * o * x),
            uo: device.span(n * o * x),
            l: device.span(q * q),
            tile: device.span(tile),
            flag: device.span(1),
            m1: device.span(3 * q * q),
            c: device.span(q * oo),
            e: device.span(oo),
            tr: device.span(q),
            slab: device.span(3 * a * q * oo),
            vt: device.span(q * oo * w),
            zm: device.span(q * oo),
            y: device.span(n * o * w * b),
            f: device.span(x * w * b),
            a1: device.span(x * w * x),
            hx: device.span(w * n * n),
            hl: device.span(n * o * x),
            e1h: device.span(x * x),
            s_x: device.span(w * n * n),
            k_x: device.span(w * n * n),
            occ: std::array::from_fn(|_| device.span(n * o * x)),
            product: device.span(n * o * x),
            t3: device.span(x * x * x),
            stage: pinned.span(lens.into_iter().max().unwrap_or(0)),
            vh: pinned.span(q * oo * w),
            device,
            pinned,
        }
    }

    /// The device bytes of the step's own tenants, past the derivative J/K's
    /// and the derivative transform's records.
    fn own(&self) -> usize {
        self.device.bytes() - self.start
    }
}

impl Step<MainBus> for CubicResponseStep {
    const NAME: &'static str = "cubic_response";
    type Output = CubicResponseOutput;
    type Reads = (
        EriStep,
        ScfStep,
        MetricStep,
        HessianShellStep,
        HessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CubicResponseOutput> {
        &bus.cubic_response
    }

    /// Its calls' least of the ERI buffer at its widths, a run of one atom
    /// at a block of one left factor where none fits: the first-order
    /// derivative J/K, the derivative transform, the run's transform and
    /// the stack's (`calls_least`). And of `hessian_response`, S^x and
    /// `F^[x]` kept and the CPHF's tolerance tightened
    /// ([`ResponseRequest`](crate::ResponseRequest)).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some(aux), Ok(())) = (&shared.aux, EriManager::derivatives_reach(&d.eri)) else {
            return;
        };
        let (s, b, _) = widths(shared);
        let (device, pinned) = calls_least(d, aux, (s.max(1), b.max(1)));
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, crate::steps::cubes::REQUEST);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The two groups on the heap, `(3 n_atom)³` doubles each; its scratch
    /// on gpu0 (the derivative J/K's and the derivative transform's
    /// records, the left factors, the fit's constants, an atom's `B^[z]`, a
    /// run's `v^z`, a block's Λ, the occupied-column stacks, a run's S^x
    /// and κ^x and their accumulator) at the run's widths (the module
    /// doc's "The widths"), the pinned staging and the run's `ṽ^z` on the
    /// host; the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` for an open shell, for a basis past the derivative
    /// kernels' reach ([`EriManager::derivatives_reach`]), and, naming
    /// `[eri] mem_per_gpu` and its value, when it holds no run of one atom
    /// at a block of one left factor beside the run's calls' least, or an
    /// extent passes a 32-bit index. `InvalidConfig` without `[eri]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CubicResponseOutput> {
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step takes a closed shell, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = shared.options::<EriStep>();
        EriManager::derivatives_reach(&dims.eri)?;
        let o = dims.n_beta;
        let (s, b, a) = widths(shared);
        let fits = s > 0
            && EriManager::jk_derivative_fits(&dims.eri, aux, eri.mem_per_gpu, o, budget.gpus())
            && EriManager::transform_derivative_fits(&dims.eri, aux, (o, o), eri.mem_per_gpu)
                .is_ok();
        if !fits {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: it holds no {} run of one atom and block of one left \
                 factor beside its calls' least, or an extent passes a 32-bit index; raise it",
                run_limit(shared, aux),
                Self::NAME
            )));
        }
        let t = Tenants::new(shared, (s, b, a));
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let x = 3 * dims.n_atom;
        Ok(CubicResponseOutput {
            e1: budget.heap(x * x * x),
            e0: budget.heap(x * x * x),
            atoms: s,
            block: b,
            slab: a,
            passes: 0,
        })
    }

    /// The module header's groups: the left factors and the MO stacks on
    /// gpu0, E0's MO products, E0's fit terms a run of atoms at a time,
    /// then E1's derivative J/K and one-electron terms.
    ///
    /// # Errors
    /// The manager's calls', a copy's, a gemm's or a trsm's failure.
    #[allow(clippy::too_many_lines, reason = "the groups, in order")]
    fn compute(
        out: &mut CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let basis = &shared.basis;
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let (v, oo, no) = (n - o, o * o, n * o);
        let (s, b, a) = (out.atoms, out.block, out.slab);
        let w = 3 * s;
        let key = match shared.options::<EriStep>().mem_per_gpu {
            Some(_) => "[eri] mem_per_gpu",
            None => "[eri] mem_per_gpu unset: the Hessian's limit raised to one pass over B a run",
        };
        let wider = if s < dims.n_atom {
            "; a larger [eri] mem_per_gpu widens them"
        } else {
            ""
        };
        log_widths::<Self>(
            format_args!(
                "runs of {s} of the {} atoms, blocks of {b} left factors and B^[z] {a} atoms a \
                 slab, the widest within {} B ({key}){wider}",
                dims.n_atom,
                run_limit(shared, aux)
            ),
            s == 1 && s < dims.n_atom,
        );
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let metric = view.read(MetricStep);
        let store = view.read(HessianShellStep);
        let response = view.read(HessianResponseStep);
        let (eps, c_all) = (scf.epsilon(), scf.c_device());
        let c_o = part(c_all, 0, no);
        let [s_first, f_first] = response.first_order();
        let u_vo = response.u();
        // In range: `mem_budget` held every extent to an i32.
        let (ni, oi, qi, xi, ooi, noi) =
            (n as i32, o as i32, q as i32, x as i32, oo as i32, no as i32);
        let qoo = q * oo;

        let t = Tenants::new(shared, (s, b, a));
        let mut lall = scratch.device(GPU0, t.lall);
        let mut uo = scratch.device(GPU0, t.uo);
        let mut l = scratch.device(GPU0, t.l);
        let mut tile = scratch.device(GPU0, t.tile);
        let mut flag = scratch.device(GPU0, t.flag);
        let mut m1 = scratch.device(GPU0, t.m1);
        let mut c = scratch.device(GPU0, t.c);
        let mut e = scratch.device(GPU0, t.e);
        let mut tr = scratch.device(GPU0, t.tr);
        let mut slab = scratch.device(GPU0, t.slab);
        let mut vt = scratch.device(GPU0, t.vt);
        let mut zm = scratch.device(GPU0, t.zm);
        let mut yb = scratch.device(GPU0, t.y);
        let mut fb = scratch.device(GPU0, t.f);
        let mut a1 = scratch.device(GPU0, t.a1);
        let mut hx = scratch.device(GPU0, t.hx);
        let mut hl = scratch.device(GPU0, t.hl);
        let mut e1h = scratch.device(GPU0, t.e1h);
        let mut s_x = scratch.device(GPU0, t.s_x);
        let mut k_x = scratch.device(GPU0, t.k_x);
        let [o0, o1, o2, o3, o4] = t.occ.map(|sp| scratch.device(GPU0, sp));
        let (mut f_bar, mut s_o, mut k_o, mut s_t, mut k_t) = (o0, o1, o2, o3, o4);
        let mut product = scratch.device(GPU0, t.product);
        let mut t3 = scratch.device(GPU0, t.t3);
        let mut stage = Some(scratch.pinned(GPU0, t.stage));
        let mut vh = Some(scratch.pinned(GPU0, t.vh));
        let mut passes = 0;

        // U^x_pi, every row p and occupied column i.
        let u_at = |z: usize, p: usize, i: usize| -> f64 {
            if p < o {
                -0.5 * s_first[n * n * z + p + n * i]
            } else {
                u_vo[v * o * z + (p - o) + v * i]
            }
        };
        // κ^x_pq = −U^x_pq − ½ S^x_pq on the vir-occ blocks, zero elsewhere.
        let kappa_at = |z: usize, p: usize, r: usize| -> f64 {
            match (p < o, r < o) {
                (false, true) => -u_at(z, p, r) - 0.5 * s_first[n * n * z + p + n * r],
                (true, false) => u_at(z, r, p) + 0.5 * s_first[n * n * z + r + n * p],
                _ => 0.0,
            }
        };

        // The left factors and the occupied-column stacks.
        let stacks = scope!(info, "first-order stacks");
        {
            let gpu = held.gpu(GPU0);
            let mut h = stage.take().expect("the staging is home");
            let fill = |h: &mut PinnedScratch<'_, f64>, f: &dyn Fn(usize, usize, usize) -> f64| {
                for z in 0..x {
                    for i in 0..o {
                        for p in 0..n {
                            h[no * z + p + n * i] = f(z, p, i);
                        }
                    }
                }
            };
            fill(&mut h, &u_at);
            let mut h = turn_read!(gpu.stream().upload(&mut uo, h)?)?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                oi * xi,
                ni,
                1.0,
                &part(c_all, 0, n * n),
                ni,
                &uo,
                ni,
                0.0,
                &mut lall,
                ni,
            )?;
            fill(&mut h, &|z, p, i| {
                f_first[n * n * z + p + n * i] + eps[p] * u_at(z, p, i)
            });
            let mut h = turn_read!(gpu.stream().upload(&mut f_bar, h)?)?;
            fill(&mut h, &|z, p, i| s_first[n * n * z + p + n * i]);
            let mut h = turn_read!(gpu.stream().upload(&mut s_o, h)?)?;
            fill(&mut h, &kappa_at);
            let mut h = turn_read!(gpu.stream().upload(&mut k_o, h)?)?;
            fill(&mut h, &|z, p, i| eps[i] * s_first[n * n * z + p + n * i]);
            let mut h = turn_read!(gpu.stream().upload(&mut s_t, h)?)?;
            fill(&mut h, &|z, p, i| -eps[i] * kappa_at(z, p, i));
            let h = turn_read!(gpu.stream().upload(&mut k_t, h)?)?;
            stage = Some(h);
        }
        drop(stacks);

        // E0's MO products into the accumulator, a run of middle
        // coordinates at a time: the run's S^x and κ^x, then its products.
        let products = scope!(info, "E0's MO products");
        {
            let gpu = held.gpu(GPU0);
            gpu.stream().zero(&mut t3)?;
            let dims3 = (n, o, x);
            for zs in (0..x).step_by(w).map(|z| z..(z + w).min(x)) {
                let len = n * n * zs.len();
                let mut h = stage.take().expect("the staging is home");
                h[..len].copy_from_slice(&s_first[n * n * zs.start..][..len]);
                let mut h = turn_read!(gpu.stream().upload(&mut part_mut(&mut s_x, 0, len), h)?)?;
                for (zl, z) in zs.clone().enumerate() {
                    for r in 0..n {
                        for p in 0..n {
                            h[n * n * zl + p + n * r] = kappa_at(z, p, r);
                        }
                    }
                }
                let h = turn_read!(gpu.stream().upload(&mut part_mut(&mut k_x, 0, len), h)?)?;
                stage = Some(h);
                for (alpha, outer, middle, right) in [
                    (1.5, &f_bar, &s_x, &s_o),
                    (2.0, &f_bar, &s_x, &k_o),
                    (2.0, &f_bar, &k_x, &k_o),
                    (-1.25, &s_t, &s_x, &s_o),
                    (-2.0 / 3.0, &k_t, &k_x, &k_o),
                    (-1.5, &s_t, &s_x, &k_o),
                    (-1.0, &s_t, &k_x, &k_o),
                ] {
                    triple(
                        gpu,
                        dims3,
                        alpha,
                        (outer, middle, right),
                        zs.clone(),
                        &mut product,
                        &mut t3,
                    )?;
                }
            }
        }
        drop(products);

        // E0's fit terms, a run of atoms at a time.
        let fit = scope!(info, "E0's fit terms");
        out.e0.fill(0.0);
        {
            let gpu = held.gpu(GPU0);
            let mut h = stage.take().expect("the staging is home");
            shared
                .host_pool()
                .install(|| metric_first_gather(aux, store.metric_first(), &mut h[..3 * q * q]));
            let h = turn_read!(gpu.stream().upload(&mut m1, h)?)?;
            stage = Some(h);
            gpu.stream().copy_device(&mut l, &metric.gpus()[GPU0])?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read again.
            fb_recipes::cholesky(gpu, q, &mut l, &mut tile, &mut flag)?;
        }
        {
            // vec(I), whose leading 1 also scales a gemm's single column.
            let mut h = stage.take().expect("the staging is home");
            h[..oo].fill(0.0);
            for i in 0..o {
                h[i * (o + 1)] = 1.0;
            }
            let gpu = held.gpu(GPU0);
            let h = turn_read!(gpu.stream().upload(&mut e, h)?)?;
            stage = Some(h);
        }
        {
            let mut h = stage.take().expect("the staging is home");
            manager.transform(&dims.eri, basis, held, (c_o, o), (c_o, o), &mut h[..qoo])?;
            passes += 1;
            let gpu = held.gpu(GPU0);
            let h = turn_read!(gpu.stream().upload(&mut c, h)?)?;
            stage = Some(h);
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, ooi, 1.0, &l, qi, &mut c, qi,
            )?;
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
        // The derivative transform's records, carved by its first call.
        let mut records = ResidentScratch::new(scratch, t.past);
        for run in (0..dims.n_atom)
            .step_by(s)
            .map(|a| a..(a + s).min(dims.n_atom))
        {
            let (z0, wz) = (3 * run.start, 3 * run.len());
            // Z^z into v, a block of left factors at a time.
            let zb = z_block(n, o, s, b);
            for zs in (z0..z0 + wz).step_by(zb).map(|z| z..(z + zb).min(z0 + wz)) {
                let k = zs.len();
                let mut h = stage.take().expect("the staging is home");
                let lz = part(&lall, no * zs.start, no * k);
                manager.transform(
                    &dims.eri,
                    basis,
                    held,
                    (lz, k * o),
                    (c_o, o),
                    &mut h[..qoo * k],
                )?;
                passes += 1;
                for zl in 0..k {
                    let y = &mut h[qoo * zl..][..qoo];
                    for i in 0..o {
                        for j in 0..=i {
                            for p in 0..q {
                                let (a, bb) = (p + q * (j + o * i), p + q * (i + o * j));
                                let sum = y[a] + y[bb];
                                y[a] = sum;
                                y[bb] = sum;
                            }
                        }
                    }
                }
                let gpu = held.gpu(GPU0);
                let at = qoo * (zs.start - z0);
                let h = turn_read!(
                    gpu.stream()
                        .upload(&mut part_mut(&mut vt, at, qoo * k), h)?
                )?;
                stage = Some(h);
            }
            // v^z += B^[z] − ½ L⁻¹ M^z c, then ṽ^z: the run's B^[z] a slab
            // of atoms at a time, each into its place in the run's v.
            manager.transform_derivative(
                &dims.eri,
                (basis, aux),
                held,
                &mut records,
                run.clone(),
                (c_o, o),
                (c_o, o),
                part(&m1, 0, 3 * q * q),
                (&mut slab, a),
                |gpu, atoms, blocks| {
                    for zl in 0..3 * atoms.len() {
                        let (atom, axis) = ((3 * atoms.start + zl) / 3, zl % 3);
                        let rows = aux_rows[atom].clone();
                        let at = 3 * (atoms.start - run.start) + zl;
                        let mut vz = part_mut(&mut vt, qoo * at, qoo);
                        let one = part(&e, 0, 1);
                        let bz = part(&blocks, qoo * zl, qoo);
                        gpu.gemm(
                            OP_N, OP_N, qoo as i32, 1, 1, 1.0, &bz, qoo as i32, &one, 1, 1.0,
                            &mut vz, qoo as i32,
                        )?;
                        gpu.stream().zero(&mut zm)?;
                        if !rows.is_empty() {
                            let (p0, na) = (rows.start, rows.len() as i32);
                            let m1_rows = part(&m1, axis * q * q + p0, q * q - p0);
                            gpu.gemm(
                                OP_N,
                                OP_N,
                                na,
                                ooi,
                                qi,
                                1.0,
                                &m1_rows,
                                qi,
                                &c,
                                qi,
                                1.0,
                                &mut part_mut(&mut zm, p0, qoo - p0),
                                qi,
                            )?;
                            gpu.gemm(
                                OP_T,
                                OP_N,
                                qi,
                                ooi,
                                na,
                                1.0,
                                &m1_rows,
                                qi,
                                &part(&c, p0, qoo - p0),
                                qi,
                                1.0,
                                &mut zm,
                                qi,
                            )?;
                        }
                        fb_recipes::trsm(
                            gpu, LEFT, LOWER, OP_N, NON_UNIT, qi, ooi, 1.0, &l, qi, &mut zm, qi,
                        )?;
                        gpu.gemm(
                            OP_N, OP_N, qoo as i32, 1, 1, -0.5, &zm, qoo as i32, &one, 1, 1.0,
                            &mut vz, qoo as i32,
                        )?;
                        // ṽ = v − 2 tr(v) I, tr over each aux row's block.
                        gpu.gemm(
                            OP_N, OP_N, qi, 1, ooi, 1.0, &vz, qi, &e, ooi, 0.0, &mut tr, qi,
                        )?;
                        gpu.gemm(
                            OP_N, OP_N, qi, ooi, 1, -2.0, &tr, qi, &e, 1, 1.0, &mut vz, qi,
                        )?;
                    }
                    Ok(())
                },
            )?;
            passes += 1;
            // The run's ṽ^z to the host, the stack's slab: (Q, j, (i, z)) at
            // Q + n_aux (j + n_occ (i + n_occ z)).
            let len = qoo * wz;
            let gpu = held.gpu(GPU0);
            let v_host = vh.take().expect("the run's host ṽ is home");
            let v_host = turn_read!(gpu.stream().download(v_host, &part(&vt, 0, len))?)?;
            // f(y, x; z) = −4 ⟨L_y, Λ^xz⟩, Λ^xz = Σ_Q B_Q L_x ṽ^z_Q a block
            // of left factors a pass over B, then one gemm against every L_y.
            for xs in (0..x).step_by(b).map(|a| a..(a + b).min(x)) {
                let k = xs.len();
                let mut h = stage.take().expect("the staging is home");
                let lx = part(&lall, no * xs.start, no * k);
                let ylen = no * wz * k;
                manager.lambda_stack(
                    &dims.eri,
                    basis,
                    held,
                    (&v_host[..len], o * wz),
                    (lx, o, k),
                    &mut h[..ylen],
                )?;
                passes += 1;
                let gpu = held.gpu(GPU0);
                let h = turn_read!(gpu.stream().upload(&mut part_mut(&mut yb, 0, ylen), h)?)?;
                stage = Some(h);
                // The block's Λ: rows (μ, i), columns (z, x).
                gpu.gemm(
                    OP_T,
                    OP_N,
                    xi,
                    (wz * k) as i32,
                    noi,
                    -4.0,
                    &lall,
                    noi,
                    &part(&yb, 0, ylen),
                    noi,
                    0.0,
                    &mut part_mut(&mut fb, 0, x * wz * k),
                    xi,
                )?;
                let h = stage.take().expect("the staging is home");
                let h = turn_read!(gpu.stream().download(h, &part(&fb, 0, x * wz * k))?)?;
                for xl in 0..k {
                    for zl in 0..wz {
                        for y in 0..x {
                            let at = ((z0 + zl) * x + xs.start + xl) * x + y;
                            out.e0[at] += h[y + x * (zl + wz * xl)];
                        }
                    }
                }
                stage = Some(h);
            }
            vh = Some(v_host);
        }
        sum_splits(x, &mut out.e0);
        {
            let gpu = held.gpu(GPU0);
            let h = stage.take().expect("the staging is home");
            let h = turn_read!(gpu.stream().download(h, &t3)?)?;
            // T(a, b, c) at a + x c + x² b, summed over every permutation.
            let at = |a: usize, b: usize, c: usize| h[a + x * c + x * x * b];
            for i in 0..x {
                for j in 0..x {
                    for k in 0..x {
                        out.e0[(i * x + j) * x + k] += at(i, j, k)
                            + at(i, k, j)
                            + at(j, i, k)
                            + at(j, k, i)
                            + at(k, i, j)
                            + at(k, j, i);
                    }
                }
            }
            stage = Some(h);
        }
        drop(fit);

        // E1: 4 ⟨L_x, V^z_y⟩ for every block of V, then 4 ⟨L_x, h^z L_y⟩.
        let jk = scope!(info, "E1's derivative J/K");
        out.e1.fill(0.0);
        {
            let e1 = &mut out.e1;
            let mut records = ResidentScratch::new(scratch, (0, 0));
            manager.jk_derivative_first_order(
                &dims.eri,
                (basis, aux),
                held,
                &mut records,
                0..dims.n_atom,
                (part(&lall, 0, no * x), c_o, o),
                s,
                |gpu, atoms, lefts, got| {
                    let cols = 3 * atoms.len() * lefts.len();
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        xi,
                        cols as i32,
                        noi,
                        4.0,
                        &part(&lall, 0, no * x),
                        noi,
                        &got,
                        noi,
                        0.0,
                        &mut part_mut(&mut a1, 0, x * cols),
                        xi,
                    )?;
                    let h = stage.take().expect("the staging is home");
                    let h = turn_read!(gpu.stream().download(h, &part(&a1, 0, x * cols))?)?;
                    let wz = 3 * atoms.len();
                    for (yl, y) in lefts.clone().enumerate() {
                        for zl in 0..wz {
                            let z = 3 * atoms.start + zl;
                            for xx in 0..x {
                                e1[(z * x + xx) * x + y] += h[xx + x * (zl + wz * yl)];
                            }
                        }
                    }
                    stage = Some(h);
                    log::debug!(
                        "step 'cubic_response': E1's derivative J/K: run {atoms:?}, left factors \
                         {lefts:?} carried"
                    );
                    fb_core::log::flush();
                    Ok(())
                },
            )?;
            passes += 1;
        }
        drop(jk);
        let one = scope!(info, "E1's one-electron terms");
        let charges = (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule));
        let layout = store.layout();
        let pool = shared.host_pool();
        for run in (0..dims.n_atom)
            .step_by(s)
            .map(|a| a..(a + s).min(dims.n_atom))
        {
            let wz = 3 * run.len();
            let stack = wz * n * n;
            let mut h = stage.take().expect("the staging is home");
            // h^x = T^x + V^x: T into the staging's head, V after it.
            {
                let (t_x, v_x) = h[..2 * stack].split_at_mut(stack);
                pool.install(|| {
                    if let Some(charges) = &charges {
                        kinetic_derivative_into(basis, run.clone(), t_x);
                        potential_en_derivative_into(basis, charges, run.clone(), v_x);
                    } else {
                        layout.gather_invariant(store.kinetic_first(), run.clone(), t_x);
                        layout.gather_potential_en(store.potential_first(), run.clone(), v_x);
                    }
                });
                for (t, v) in t_x.iter_mut().zip(v_x.iter()) {
                    *t += *v;
                }
            }
            let gpu = held.gpu(GPU0);
            h = turn_read!(gpu.stream().upload(&mut part_mut(&mut hx, 0, stack), h)?)?;
            let gpu = held.gpu(GPU0);
            for zl in 0..wz {
                let z = 3 * run.start + zl;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    oi * xi,
                    ni,
                    1.0,
                    &part(&hx, n * n * zl, n * n),
                    ni,
                    &lall,
                    ni,
                    0.0,
                    &mut hl,
                    ni,
                )?;
                gpu.gemm(
                    OP_T, OP_N, xi, xi, noi, 4.0, &lall, noi, &hl, noi, 0.0, &mut e1h, xi,
                )?;
                h = turn_read!(gpu.stream().download(h, &e1h)?)?;
                for y in 0..x {
                    for xx in 0..x {
                        out.e1[(z * x + xx) * x + y] += h[xx + x * y];
                    }
                }
            }
            stage = Some(h);
        }
        drop(one);
        sum_splits(x, &mut out.e1);
        out.passes = passes;
        Ok(())
    }

    fn load(
        out: &mut CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Its two groups' files (the module doc's "Its files").
impl Entry for CubicResponseStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<CubicResponseOutput>> {
        let groups: [(&str, HostArray<CubicResponseOutput>); 2] = [
            ("cubic_response_e1.npy", (|o| &o.e1, |o| &mut o.e1)),
            ("cubic_response_e0.npy", (|o| &o.e0, |o| &mut o.e0)),
        ];
        cube_files(dims, groups)
    }
}
