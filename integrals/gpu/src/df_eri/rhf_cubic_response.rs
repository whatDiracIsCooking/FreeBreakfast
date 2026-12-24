//! The response groups of the closed-shell DF-RHF cubic force constants
//! that need no second-derivative integral (`docs/cubic.md`, "The four
//! groups", "The passes" items 4 and 5, "Steps"): E1's derivative J/K and
//! one-electron terms, and E0, each `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k`, in the atoms' order,
//! symmetric by construction: [`EriManager::rhf_cubic_response`], its
//! scratch laid out by [`CubicResponseSpans`]. On every GPU under the
//! manager's lock, its BLAS on gpu0. `fb-steps`' `cubic_response` step
//! is its wrapper: the widths, the budget, its first line and the files
//! are the step's.
//!
//! With U^x the Hessian's first-order orbitals ("The first-order
//! quantities": `U^x_ai` the CPHF's, `U^x_ji = −½ S^x_ji`), `U^x_o` their
//! occupied columns and `L_x = C U^x_o`, `n_ao × n_occ`, the left factors:
//!
//! **E1** is `Σ_(xy|z) [⟨D_2^xy, J_d^(z)⟩ + (C U^x_o | T^z | C U^y_o) ·
//! c + ⟨D_2^xy, h^z⟩] = Σ_(xy|z) 4 ⟨L_x, V^z_y + h^z L_y⟩`, `V^z_y = Σ_P
//! T^z_P L_y (d_P I − c_P)` from [`EriManager::jk_derivative_first_order`] ([`EriManager::rhf_cubic_e1`]) at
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

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::pool::HostPool;

use super::{CubicE1Buffers, EriDims, EriManager, FirstDerivatives, ResidentScratch, sum_splits};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;
/// gpu0, where every buffer of the call lives.
const GPU0: usize = 0;

/// [`EriManager::rhf_cubic_response`]'s scratch on gpu0: the derivative J/K's records at the start
/// of each kind, the derivative transform's past them, then its own, at
/// a run of `s` atoms, blocks of `b` left factors and `B^[z]` `a` atoms a
/// slab, `(s, b, a)`. One layout for a caller's declaration and the
/// call's carving.
pub struct CubicResponseSpans {
    device: Layout,
    pinned: Layout,
    /// `(s, b, a)`.
    widths: (usize, usize, usize),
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

impl CubicResponseSpans {
    /// The scratch over `dims` with `n_atom` atoms and `n_occ` occupied
    /// orbitals at the widths `(s, b, a)`.
    #[must_use]
    pub fn new(
        dims: &EriDims,
        (n_atom, n_occ): (usize, usize),
        (s, b, a): (usize, usize, usize),
    ) -> CubicResponseSpans {
        let (n, o, q, x) = (dims.n_ao, n_occ, dims.n_aux, 3 * n_atom);
        let (w, oo) = (3 * s, o * o);
        let records = EriManager::gradient_scratch(dims, n_atom);
        let past = EriManager::transform_derivative_scratch(dims, records);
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
        CubicResponseSpans {
            widths: (s, b, a),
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

    /// The device and pinned bytes the call carves on gpu0.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        (self.device.bytes(), self.pinned.bytes())
    }

    /// The device bytes of the call's own tenants, past the derivative
    /// J/K's and the derivative transform's records.
    #[must_use]
    pub fn own(&self) -> usize {
        self.device.bytes() - self.start
    }
}

/// The left factors a transform of `Z^z` takes: the block, at most the
/// run's `3 s` and `n_ao / n_occ` (a left block of at most `n_ao`).
#[must_use]
pub fn z_block(n: usize, o: usize, s: usize, b: usize) -> usize {
    b.min(3 * s).min(n / o.max(1)).max(1)
}

/// `t3 += alpha T`, `T(a, b, c) = ⟨X^a, Y^b R^c⟩` at `a + n_x c + n_x² b`,
/// for every a and c and the middle indices b of `run`: X and R `n × o` a
/// coordinate, `n_x` coordinates each, Y `n × n` a coordinate, the run's
/// from its start. For each b, `Y^b R` into `product` and `Xᵀ` against
/// it, two gemms.
fn triple(
    gpu: &GpuResources,
    (n, o, nx): (usize, usize, usize),
    alpha: f64,
    (outer, middle, right): (
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
    ),
    run: Range<usize>,
    product: &mut impl DeviceSliceMut<f64>,
    t3: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // In range: the caller held every extent to an i32.
    let (ni, oxi, noi, xi) = (n as i32, (o * nx) as i32, (n * o) as i32, nx as i32);
    for (bl, b) in run.enumerate() {
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            oxi,
            ni,
            1.0,
            &part(middle, n * n * bl, n * n),
            ni,
            right,
            ni,
            0.0,
            product,
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            xi,
            xi,
            noi,
            alpha,
            outer,
            noi,
            &*product,
            noi,
            1.0,
            &mut part_mut(t3, nx * nx * b, nx * nx),
            xi,
        )?;
    }
    Ok(())
}

impl EriManager {
    /// The `(device, pinned)` bytes of the ERI buffer the calls of a run of
    /// `s` atoms at blocks of `b` left factors take at their least: the
    /// derivative J/K's at one atom and R's `n_occ` columns whole, the
    /// derivative transform's between C_o and C_o, the transform's of a block
    /// of the run's left factors against C_o ([`z_block`]), and the stack's,
    /// a block of left factors against the run's `ṽ^z`.
    #[must_use]
    pub fn rhf_cubic_response_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        (s, b): (usize, usize),
    ) -> (usize, usize) {
        let (n, o) = (dims.n_ao, n_occ);
        [
            EriManager::jk_derivative_least(dims, aux, o, 1),
            EriManager::transform_derivative_least(dims, aux, (o, o)),
            EriManager::transform_least(dims, (z_block(n, o, s, b) * o, o)),
            EriManager::lambda_stack_least(dims, (o, 3 * s * o), b),
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
    }

    /// The response groups (the module doc) into `e1` and `e0`, each
    /// `(3 n_atom)³`, symmetric under every permutation of its indices: the
    /// left factors and the occupied-column stacks on gpu0, E0's MO
    /// products, E0's fit terms a run of atoms at a time, then E1
    /// ([`EriManager::rhf_cubic_e1`]); at the SCF's orbitals `c_all`,
    /// `n_ao²` on gpu0, and energies `eps`, `n_occ` occupied orbitals over
    /// `n_atom` atoms; the first-order quantities `(s_first, f_first,
    /// u_vo)`, S^x and `F^[x]`, `n_ao²` a coordinate, and the CPHF's
    /// `U^x_ai`, `n_vir n_occ` a coordinate; `metric_first_store`,
    /// `hessian_shell`'s store of M¹; the metric (P|Q) `metric` on gpu0;
    /// and the one-electron first derivatives from `derivatives`. The runs
    /// are `spans`' widths, every extent held to an i32 by the caller; the
    /// host parts run in `pool`; `passes` counts the passes over B. The
    /// caller holds the manager's lock and every GPU's and carved
    /// `spans` in `scratch`.
    ///
    /// # Errors
    /// The manager's calls', a copy's, a gemm's or a trsm's failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "the pass's guards, bases, orbitals, first orders, stores and groups"
    )]
    #[allow(clippy::too_many_lines, reason = "the groups, in order")]
    pub fn rhf_cubic_response(
        &self,
        dims: &EriDims,
        (basis, aux, pool): (&BasisSet, &BasisSet, &HostPool),
        held: &mut Held<'_>,
        (scratch, spans): (&Lease<'_>, CubicResponseSpans),
        (c_all, eps): (Part<'_, f64>, &[f64]),
        (n_atom, n_occ): (usize, usize),
        (s_first, f_first, u_vo): (&[f64], &[f64], &[f64]),
        (metric_first_store, metric): (&[f64], Part<'_, f64>),
        derivatives: FirstDerivatives<'_>,
        [e1, e0]: [&mut [f64]; 2],
        passes: &mut usize,
    ) -> Status {
        let (n, o, q, x) = (dims.n_ao, n_occ, dims.n_aux, 3 * n_atom);
        let (v, oo, no) = (n - o, o * o, n * o);
        let (s, b, a) = spans.widths;
        let w = 3 * s;
        let c_o = part(&c_all, 0, no);
        // In range: the caller held every extent to an i32.
        let (ni, oi, qi, xi, ooi, noi) =
            (n as i32, o as i32, q as i32, x as i32, oo as i32, no as i32);
        let qoo = q * oo;

        let t = spans;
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
        let mut stage = scratch.pinned(GPU0, t.stage);
        let mut vh = scratch.pinned(GPU0, t.vh);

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
            let mut h = stage;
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
                &c_all,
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
            stage = h;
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
                let mut h = stage;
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
                stage = h;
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
        e0.fill(0.0);
        {
            let gpu = held.gpu(GPU0);
            let mut h = stage;
            pool.install(|| metric_first_gather(aux, metric_first_store, &mut h[..3 * q * q]));
            let h = turn_read!(gpu.stream().upload(&mut m1, h)?)?;
            stage = h;
            gpu.stream().copy_device(&mut l, &metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read again.
            fb_recipes::cholesky(gpu, q, &mut l, &mut tile, &mut flag)?;
        }
        {
            // vec(I), whose leading 1 also scales a gemm's single column.
            let mut h = stage;
            h[..oo].fill(0.0);
            for i in 0..o {
                h[i * (o + 1)] = 1.0;
            }
            let gpu = held.gpu(GPU0);
            let h = turn_read!(gpu.stream().upload(&mut e, h)?)?;
            stage = h;
        }
        {
            let mut h = stage;
            self.transform(dims, basis, held, (c_o, o), (c_o, o), (None, &mut h[..qoo]))?;
            *passes += 1;
            let gpu = held.gpu(GPU0);
            let h = turn_read!(gpu.stream().upload(&mut c, h)?)?;
            stage = h;
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, ooi, 1.0, &l, qi, &mut c, qi,
            )?;
        }
        let aux_rows: Vec<Range<usize>> = (0..n_atom as u32)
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
        for run in (0..n_atom).step_by(s).map(|a| a..(a + s).min(n_atom)) {
            let (z0, wz) = (3 * run.start, 3 * run.len());
            // Z^z into v, a block of left factors at a time.
            let zb = z_block(n, o, s, b);
            for zs in (z0..z0 + wz).step_by(zb).map(|z| z..(z + zb).min(z0 + wz)) {
                let k = zs.len();
                let mut h = stage;
                let lz = part(&lall, no * zs.start, no * k);
                self.transform(
                    dims,
                    basis,
                    held,
                    (lz, k * o),
                    (c_o, o),
                    (None, &mut h[..qoo * k]),
                )?;
                *passes += 1;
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
                stage = h;
            }
            // v^z += B^[z] − ½ L⁻¹ M^z c, then ṽ^z: the run's B^[z] a slab
            // of atoms at a time, each into its place in the run's v.
            self.transform_derivative(
                dims,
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
            *passes += 1;
            // The run's ṽ^z to the host, the stack's slab: (Q, j, (i, z)) at
            // Q + n_aux (j + n_occ (i + n_occ z)).
            let len = qoo * wz;
            let gpu = held.gpu(GPU0);
            let v_host = vh;
            let v_host = turn_read!(gpu.stream().download(v_host, &part(&vt, 0, len))?)?;
            // f(y, x; z) = −4 ⟨L_y, Λ^xz⟩, Λ^xz = Σ_Q B_Q L_x ṽ^z_Q a block
            // of left factors a pass over B, then one gemm against every L_y.
            for xs in (0..x).step_by(b).map(|a| a..(a + b).min(x)) {
                let k = xs.len();
                let mut h = stage;
                let lx = part(&lall, no * xs.start, no * k);
                let ylen = no * wz * k;
                self.lambda_stack(
                    dims,
                    basis,
                    held,
                    (&v_host[..len], o * wz),
                    (lx, o, k),
                    &mut h[..ylen],
                )?;
                *passes += 1;
                let gpu = held.gpu(GPU0);
                let h = turn_read!(gpu.stream().upload(&mut part_mut(&mut yb, 0, ylen), h)?)?;
                stage = h;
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
                let h = stage;
                let h = turn_read!(gpu.stream().download(h, &part(&fb, 0, x * wz * k))?)?;
                for xl in 0..k {
                    for zl in 0..wz {
                        for y in 0..x {
                            let at = ((z0 + zl) * x + xs.start + xl) * x + y;
                            e0[at] += h[y + x * (zl + wz * xl)];
                        }
                    }
                }
                stage = h;
            }
            vh = v_host;
        }
        sum_splits(x, e0);
        {
            let gpu = held.gpu(GPU0);
            let h = stage;
            let h = turn_read!(gpu.stream().download(h, &t3)?)?;
            // T(a, b, c) at a + x c + x² b, summed over every permutation.
            let at = |a: usize, b: usize, c: usize| h[a + x * c + x * x * b];
            for i in 0..x {
                for j in 0..x {
                    for k in 0..x {
                        e0[(i * x + j) * x + k] += at(i, j, k)
                            + at(i, k, j)
                            + at(j, i, k)
                            + at(j, k, i)
                            + at(k, i, j)
                            + at(k, j, i);
                    }
                }
            }
            stage = h;
        }
        drop(fit);

        // E1: the derivative J/K and one-electron terms.
        e1.fill(0.0);
        let mut staged = Some(stage);
        self.rhf_cubic_e1(
            dims,
            (basis, aux, pool),
            (held, &mut ResidentScratch::new(scratch, (0, 0))),
            ((n_atom, o), s),
            (part(&lall, 0, no * x), c_o),
            derivatives,
            CubicE1Buffers {
                products: &mut a1,
                h: &mut hx,
                hl: &mut hl,
                e1h: &mut e1h,
            },
            &mut staged,
            e1,
        )?;
        *passes += 1;
        Ok(())
    }
}
