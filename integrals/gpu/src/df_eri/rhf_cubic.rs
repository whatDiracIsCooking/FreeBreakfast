//! The fit's part of the closed-shell DF-RHF cubic force constants
//! (`docs/cubic.md`, "The four groups", "The passes" items 1 to 3 and the
//! host metric items): [`EriManager::rhf_cubic_fit`], E3's three-centre
//! and metric terms, E2's and E1's fit terms, each `(3 n_atom)³` in
//! hartree/bohr³ at `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k`, in
//! the atoms' order, Coulomb's and exchange's apart, its scratch laid out
//! by [`CubicFitSpans`]. `fb-steps`' `df_cubic` step is its wrapper: the
//! run's width, the step's budget, files and its first log line are the
//! step's.
//!
//! With the gradient pass's fitted pairs c and `d = 2 Σ_i c_ii`, its
//! `Wᴶ = −½ d dᵀ` and `Wᴷ = Σ_ij c_ij c_ijᵀ` (`docs/gradient.md`), and the
//! Hessian's first-order orbitals `C^z = C U^z_o` (`U^z_ai` the CPHF's,
//! `U^z_ji = −½ S^z_ji`, "The first-order quantities"):
//!
//! **E3** is `Σ Γ d³(mn|P)` by [`EriManager::cubic`] at the pairs against
//! C_o on both sides at s = −1 and the pair `(d, D)`, its Coulomb and
//! exchange launches apart, and `Σ W d³(P|Q)` by [`metric_cubic_into`] at
//! Wᴶ and at Wᴷ in the host pool.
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
//! differentiated at fixed integrals, are not E1's fit terms and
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
//! halved metric parts are row-dots over each atom's aux rows,
//! `Σ_ij Σ_(P ∈ A) c^y_P,ij (M¹_k c^c)_P,ij` and Coulomb's of `d^y` alike:
//! exchange's by gemms on gpu0 over the two runs' `c^y` transposed, a pair
//! of occupied orbitals fastest, Coulomb's on the host. A model holds the
//! grouping to the page's E1 fit terms, `tests/pytest/test_cubic_formula.py`.
//!
//! After the last pair E2's and E1's terms are each summed over the three
//! ways to split `(x, y, z)` into a pair and a single ([`sum_splits`]), so
//! every group is symmetric by construction.
//!
//! **What it holds.** The fits `c^y` of a pair of runs, `n_aux n_occ²` a
//! coordinate, on the host and transposed on gpu0, and their Coulomb
//! stores a run at a time (`docs/cubic.md`, "What it holds"). Run a's are
//! the first-order call's with its explicit pass; each later run b's are
//! formed again by the call with neither pass, so a molecule of m runs
//! forms `m (m − 1) / 2` runs' fits twice over; at one run, every
//! coordinate's, nothing is formed again. A line, flushed, at `info` as E3
//! and each run's E2 and E1 fit terms end, and at `debug` as each part of a
//! pair ends: b's fits formed again, the exchange row-dots, the Coulomb
//! stores up, and each walk and its host metric parts, Coulomb's then
//! exchange's, each way round.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, blas_extent, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals_host::pool::HostPool;

use super::{EriDims, EriManager, ResidentScratch};
use crate::df_eri::Past;

mod stages;

/// gpu0, where the run's own buffers live.
const GPU0: usize = 0;

/// The coordinates of the second run of a pair at runs of `w` of `x`: as
/// many as follow the first run, at most `w`; none at one run.
fn second(x: usize, w: usize) -> usize {
    w.min(x - w.min(x))
}

/// Holds the scratch of [`EriManager::rhf_cubic_fit`] at runs of `w`
/// coordinates on one GPU.
///
/// It is laid out so: on every GPU the Hessian's resident scratch at two
/// Coulomb pairs, the fitted derivative transform's past it (whose records
/// the three-centre walk reads too) and the cubic pass's at one pair past
/// that; then on gpu0 its own. One layout for a caller's declaration and the
/// call's carving.
pub struct CubicFitSpans {
    device: Layout,
    pinned: Layout,
    width: usize,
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

impl CubicFitSpans {
    /// The scratch of runs of `width` coordinates on `gpu` over `dims`
    /// with `n_atom` atoms and `n_occ` occupied orbitals: gpu0's holds the
    /// run's own buffers beside the calls', another GPU's the calls'
    /// alone.
    #[must_use]
    pub fn new(dims: &EriDims, (n_atom, n_occ): (usize, usize), width: usize, gpu: usize) -> Self {
        let (n, o, q, x, w) = (dims.n_ao, n_occ, dims.n_aux, 3 * n_atom, width);
        let (blk, wb) = (q * o * o, second(x, w));
        let h = EriManager::hessian_scratch(dims, n_atom, 2, Past::NONE);
        let t = EriManager::transform_derivative_scratch(dims, h.into());
        let end = EriManager::cubic_scratch(dims, n_atom, 1, t.into());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(end.0);
        let _: Span<u8> = pinned.span(end.1);
        // gpu0 alone holds the rest: another GPU's spans are empty.
        let own = usize::from(gpu == GPU0);
        let (work, host) = EriManager::cubic_first_order_work(dims, n_atom, o, w);
        let lens = [3 * q * q, n * o * w, blk, w * q * q];
        Self {
            width,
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

    /// The device and pinned bytes the call carves on this GPU.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        (self.device.bytes(), self.pinned.bytes())
    }
}

/// Sums `t` in place over the three ways to split each triple of indices
/// into a pair and a single.
///
/// `t` is `(3 n_atom)³` with `t[a][b][c]` symmetric in b and c:
/// `t[z][x][y] + t[x][y][z] + t[y][x][z]` at every permutation of `(x, y,
/// z)`. Every part of the cubic is so summed.
///
/// ```
/// use fb_integrals::df_eri::sum_splits;
///
/// // One coordinate: the one triple, three times itself.
/// let mut t = [2.0];
/// sum_splits(1, &mut t);
/// assert_eq!(t, [6.0]);
/// ```
pub fn sum_splits(x3: usize, t: &mut [f64]) {
    let at = |a: usize, b: usize, c: usize| (a * x3 + b) * x3 + c;
    for x in 0..x3 {
        for y in x..x3 {
            for z in y..x3 {
                let sum = t[at(z, x, y)] + t[at(x, y, z)] + t[at(y, x, z)];
                for (a, b, c) in [
                    (x, y, z),
                    (x, z, y),
                    (y, x, z),
                    (y, z, x),
                    (z, x, y),
                    (z, y, x),
                ] {
                    t[at(a, b, c)] = sum;
                }
            }
        }
    }
}

/// The first-order quantities: S^z, `n_ao²` a coordinate, and the CPHF's
/// `U^z_ai`, `n_vir n_occ` a coordinate.
#[derive(Clone, Copy)]
struct Orders<'a> {
    s_first: &'a [f64],
    u_vo: &'a [f64],
}

/// The extents of a call: `n_ao`, `n_occ`, `n_aux`, `3 n_atom`, the runs'
/// width and their products.
#[derive(Clone, Copy)]
struct Sizes {
    n: usize,
    o: usize,
    q: usize,
    x: usize,
    w: usize,
    no: usize,
    oo: usize,
    blk: usize,
    qq: usize,
    xx: usize,
}

/// A pinned end that leaves with a copy and is home again at its turn's
/// read.
pub(super) struct Pinned<'s>(Option<PinnedScratch<'s, f64>>);

impl<'s> Pinned<'s> {
    /// The end `h`, at home.
    pub(super) fn new(h: PinnedScratch<'s, f64>) -> Self {
        Self(Some(h))
    }

    /// The end, out for a copy.
    pub(super) fn out(&mut self) -> PinnedScratch<'s, f64> {
        self.0.take().expect("the host end is home")
    }

    /// The end `h` home again.
    pub(super) fn home(&mut self, h: PinnedScratch<'s, f64>) {
        self.0 = Some(h);
    }

    /// The end at home, to read.
    fn read(&self) -> &[f64] {
        self.0.as_deref().expect("the host end is home")
    }

    /// The end at home, to write.
    fn write(&mut self) -> &mut [f64] {
        self.0.as_deref_mut().expect("the host end is home")
    }
}

/// Each atom's aux rows over `n_atom` atoms of `aux`, `q` functions.
pub(super) fn atom_aux_rows(aux: &BasisSet, n_atom: usize, q: usize) -> Vec<Range<usize>> {
    (0..u32::try_from(n_atom).unwrap_or(u32::MAX))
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
        .collect()
}

/// gpu0's device tenants of a call ([`CubicFitSpans`]' own).
struct Device<'s> {
    m1: DeviceScratch<'s, f64>,
    work: DeviceScratch<'s, f64>,
    uo: DeviceScratch<'s, f64>,
    cz: [DeviceScratch<'s, f64>; 2],
    c: DeviceScratch<'s, f64>,
    yt: [DeviceScratch<'s, f64>; 2],
    zt: DeviceScratch<'s, f64>,
    x: DeviceScratch<'s, f64>,
    dots: DeviceScratch<'s, f64>,
    tc: DeviceScratch<'s, f64>,
}

/// gpu0's pinned tenants of a call ([`CubicFitSpans`]' own).
struct Host<'s> {
    work: PinnedScratch<'s, f64>,
    d: PinnedScratch<'s, f64>,
    m1: PinnedScratch<'s, f64>,
    dz: PinnedScratch<'s, f64>,
    mdz: PinnedScratch<'s, f64>,
    c: [Pinned<'s>; 2],
    sj: Pinned<'s>,
    tc: Pinned<'s>,
    w: PinnedScratch<'s, f64>,
    metric: PinnedScratch<'s, f64>,
    dots: Pinned<'s>,
    stage: Pinned<'s>,
}

/// What a call holds in its scratch: gpu0's tenants and the records of the
/// first-order call's Hessian and transform, the walk reading the latter.
struct Tenants<'s> {
    dev: Device<'s>,
    host: Host<'s>,
    records: [ResidentScratch<'s>; 2],
}

impl<'s> Tenants<'s> {
    /// The tenants carved in `scratch` at `t`.
    fn carve(scratch: &'s Lease<'_>, t: CubicFitSpans) -> Self {
        let dev = Device {
            m1: scratch.device(GPU0, t.m1),
            work: scratch.device(GPU0, t.work),
            uo: scratch.device(GPU0, t.uo),
            cz: t.cz.map(|s| scratch.device(GPU0, s)),
            c: scratch.device(GPU0, t.c),
            yt: t.yt.map(|s| scratch.device(GPU0, s)),
            zt: scratch.device(GPU0, t.zt),
            x: scratch.device(GPU0, t.x),
            dots: scratch.device(GPU0, t.dots),
            tc: scratch.device(GPU0, t.tc),
        };
        let host = Host {
            work: scratch.pinned(GPU0, t.h_work),
            d: scratch.pinned(GPU0, t.h_d),
            m1: scratch.pinned(GPU0, t.h_m1),
            dz: scratch.pinned(GPU0, t.h_dz),
            mdz: scratch.pinned(GPU0, t.h_mdz),
            c: t.h_c.map(|s| Pinned::new(scratch.pinned(GPU0, s))),
            sj: Pinned::new(scratch.pinned(GPU0, t.h_sj)),
            tc: Pinned::new(scratch.pinned(GPU0, t.h_tc)),
            w: scratch.pinned(GPU0, t.h_w),
            metric: scratch.pinned(GPU0, t.h_metric),
            dots: Pinned::new(scratch.pinned(GPU0, t.h_dots)),
            stage: Pinned::new(scratch.pinned(GPU0, t.stage)),
        };
        let records = [
            ResidentScratch::new(scratch, Past::NONE),
            ResidentScratch::new(scratch, t.past[0].into()),
        ];
        Self { dev, host, records }
    }
}

/// A pair of runs `(a, b)`, `a ≤ b`, of E1's fit terms.
struct Pair<'a> {
    a: &'a Range<usize>,
    b: &'a Range<usize>,
}

impl Pair<'_> {
    /// Whether the pair is one run twice.
    fn same(&self) -> bool {
        self.b.start == self.a.start
    }

    /// The ways round the pair is taken: one at one run, else two.
    fn sides(&self) -> usize {
        usize::from(!self.same()) + 1
    }

    /// A line, flushed, as the part `what` of the pair ends.
    fn done(&self, what: &str) {
        let (ra, rb) = (self.a, self.b);
        log::debug!("step 'df_cubic': runs {ra:?} and {rb:?}: E1's {what} done");
        fb_core::log::flush();
    }
}

/// What every stage of [`EriManager::rhf_cubic_fit`] reads: the manager,
/// the bases and the pool, the pass's stores, the orbitals and the first
/// orders, and the extents.
struct Call<'a> {
    eri: &'a EriManager,
    dims: &'a EriDims,
    basis: &'a BasisSet,
    aux: &'a BasisSet,
    pool: &'a HostPool,
    metric_first_store: &'a [f64],
    pairs: &'a [f64],
    w_pass: &'a [f64],
    w_exchange: Option<&'a [f64]>,
    c_all: Part<'a, f64>,
    c_o: Part<'a, f64>,
    density: Part<'a, f64>,
    orders: Orders<'a>,
    sizes: Sizes,
    /// `n_aux` and `n_occ²` as BLAS extents.
    qi: i32,
    ooi: i32,
}

/// One way round of a pair: c of one run against y of the other, c of a
/// and y of b unless `flip`.
struct Way<'a> {
    pair: &'a Pair<'a>,
    flip: bool,
}

impl Way<'_> {
    /// The runs `(cs, ys)`.
    fn runs(&self) -> (&Range<usize>, &Range<usize>) {
        if self.flip {
            (self.pair.b, self.pair.a)
        } else {
            (self.pair.a, self.pair.b)
        }
    }

    /// Which of the pair's tenants hold `C^c` and `c^y` transposed.
    fn tenants(&self) -> (usize, usize) {
        match (self.flip, self.pair.same()) {
            (true, _) => (1, 0),
            (false, true) => (0, 0),
            (false, false) => (0, 1),
        }
    }

    /// Where the row-dots `T[y][c]`, (y, c), and `T[c][y]`, (c, y), start,
    /// each way round `len` long.
    fn dots(&self, len: usize) -> (usize, usize) {
        match (self.flip, self.pair.same()) {
            (_, true) => (0, 0),
            (false, false) => (0, len),
            (true, false) => (len, 0),
        }
    }
}

impl EriManager {
    /// gpu0's device bytes of [`EriManager::rhf_cubic_fit`]'s own buffers
    /// at runs of `width` coordinates ([`CubicFitSpans`]' gpu0 spans past
    /// the calls'): the first-order call's work, a run's `U^z_o`, the
    /// pair's `C^z` and `c^z` transposed, a run's `c^z`, X, the row-dots
    /// and the walk's terms, and c and M¹.
    #[must_use]
    pub fn rhf_cubic_fit_bytes(
        dims: &EriDims,
        (n_atom, n_occ): (usize, usize),
        width: usize,
    ) -> u64 {
        let (n, o, q, x, w) = (dims.n_ao, n_occ, dims.n_aux, 3 * n_atom, width);
        let (blk, wb) = (q * o * o, second(x, w));
        let work = Self::cubic_first_order_work(dims, n_atom, o, w).0;
        let doubles = work
            + n * o * (2 * w + wb)
            + blk * (1 + 2 * w + wb)
            + w * q * q
            + 3 * w * w * x
            + 3 * q * q;
        (doubles * size_of::<f64>()) as u64
    }

    /// The fit's part of the DF-RHF cubic (the module doc) into `e3`,
    /// `e2` and `e1`, each `[coulomb, exchange]`, `(3 n_atom)³`, symmetric
    /// under every permutation of its indices, at the SCF's orbitals
    /// `c_all`, `n_ao²` on gpu0, its density `density`, `n_ao²` on gpu0,
    /// and `n_occ` occupied orbitals; the gradient pass's fitted occupied
    /// pairs `pairs`, `n_aux × n_occ × n_occ`, its metric weight `w_pass`
    /// and with the split pass its exchange's `w_exchange`, `n_aux²` each;
    /// `metric_first`, `hessian_shell`'s store of M¹; and the first-order
    /// quantities `(s_first, u_vo)`, S^z, `n_ao²` a coordinate, and the
    /// CPHF's `U^z_ai`, `n_vir n_occ` a coordinate. The runs are
    /// `spans`' width, each extent held to an i32 by the caller; the host
    /// parts run in `pool`. The caller holds the manager's lock and every
    /// GPU's, and carved each GPU's [`CubicFitSpans`] in `scratch`.
    ///
    /// # Errors
    /// The manager's calls', a copy's or a gemm's failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's guards, bases, orbitals, pairs, first orders and terms; its callers are outside this file group"
    )]
    pub fn rhf_cubic_fit(
        &self,
        dims: &EriDims,
        (basis, aux, pool): (&BasisSet, &BasisSet, &HostPool),
        held: &mut Held<'_>,
        (scratch, spans): (&Lease<'_>, CubicFitSpans),
        metric_first_store: &[f64],
        (pairs, w_pass, w_exchange): (&[f64], &[f64], Option<&[f64]>),
        ((c_all, density), (n_atom, o)): ((Part<'_, f64>, Part<'_, f64>), (usize, usize)),
        (s_first, u_vo): (&[f64], &[f64]),
        [e3, e2, e1]: [[&mut [f64]; 2]; 3],
    ) -> Status {
        let (mut e2, mut e1) = (e2, e1);
        let (n, q, x) = (dims.n_ao, dims.n_aux, 3 * n_atom);
        let (no, oo, blk, qq, xx) = (n * o, o * o, q * o * o, q * q, x * x);
        let w = spans.width;
        let sizes = Sizes {
            n,
            o,
            q,
            x,
            w,
            no,
            oo,
            blk,
            qq,
            xx,
        };
        // In range: the caller held every extent to an i32.
        let (qi, ooi) = (blas_extent("q", q)?, blas_extent("oo", oo)?);
        let call = Call {
            eri: self,
            dims,
            basis,
            aux,
            pool,
            metric_first_store,
            pairs,
            w_pass,
            w_exchange,
            c_all,
            c_o: part(&c_all, 0, no),
            density,
            orders: Orders { s_first, u_vo },
            sizes,
            qi,
            ooi,
        };
        let past = spans.past[1];
        let mut t = Tenants::carve(scratch, spans);
        call.inputs(held.gpu(GPU0), &mut t)?;
        // E3: the cubic pass, then the metric's at Wᴶ and Wᴷ.
        let mut records = ResidentScratch::new(scratch, past.into());
        call.third(held, &mut records, &mut t.host, e3, &mut e1)?;

        // E2 a run a at a time, and E1's fit terms a pair of runs (a, b)
        // at a time, b from a on: each run's two scopes, accumulated.
        let rows = atom_aux_rows(aux, n_atom, q);
        e1.iter_mut().for_each(|term| term.fill(0.0));
        let runs: Vec<Range<usize>> = (0..x).step_by(w).map(|z| z..(z + w).min(x)).collect();
        for (ia, ra) in runs.iter().enumerate() {
            call.second(held, &mut t, ra, &mut e2)?;
            let fit = scope!(info, "E1's fit terms");
            for rb in &runs[ia..] {
                call.pair(held, &mut t, &rows, &Pair { a: ra, b: rb }, &mut e1)?;
            }
            drop(fit);
            log::info!("step 'df_cubic': coordinates {ra:?} of {x}: E1's fit terms done");
            fb_core::log::flush();
        }
        for term in e2.iter_mut().chain(e1.iter_mut()) {
            sum_splits(x, term);
        }
        Ok(())
    }
}
