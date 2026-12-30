//! Stage 4 of the response part, the SCF's own step's body
//! (`docs/derivatives.md`, "The Hessian's steps"): the closing products
//! over the response's stacks on the host heap, in scratch of their own
//! ([`ProductSpans`]), and `H_resp = R + Rᵀ`.

use std::ops::Range;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{ForkStream, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};

use crate::{Dims, GPU0, LEFT, OP_N, OP_T, blas_dims};

/// The closing products' scratch on gpu0 for column and row batches of
/// `atoms` atoms, `w = 3 atoms` coordinates.
///
/// It holds `E_ij = ε_i + ε_j` and its
/// host end; a batch's U, then each row batch's `B̃`, `n_vir n_occ w`; the
/// packed occupied blocks, `n_occ² w` each, a row batch's S_oo and a
/// column batch's S_oo, F_oo, G_oo, `S_oo ∘ E` and `W = G_oo + S_oo ∘ E`;
/// P, Q and R, `(3 n_atom)²` each, and H_resp's host end; and the pinned
/// staging, a batch's U or `B̃` and its S_oo, F_oo and G_oo. One layout
/// for the step's `mem_budget` and its body ([`ProductSpans::run`]).
pub struct ProductSpans {
    device: Layout,
    pinned: Layout,
    /// The AOs, the occupied orbitals, the molecule's atoms and the atoms
    /// a batch.
    n: usize,
    o: usize,
    n_atom: usize,
    atoms: usize,
    e: Span<f64>,
    h_e: Span<f64>,
    u: Span<f64>,
    b: Span<f64>,
    oo: [Span<f64>; 6],
    products: [Span<f64>; 3],
    h_products: Span<f64>,
    /// U or `B̃`, then S_oo, F_oo and G_oo.
    stage: [Span<f64>; 4],
}

/// The response part's stacks on the host heap that [`ProductSpans::run`]
/// reads ([`ResponseHeap`](super::ResponseHeap)'s layouts).
#[derive(Clone, Copy)]
pub struct ProductStacks<'a> {
    /// S_po, `n_ao n_occ` a coordinate.
    pub s_po: &'a [f64],
    /// F_po, in S_po's layout.
    pub f_po: &'a [f64],
    /// G_po, in S_po's layout.
    pub g_po: &'a [f64],
    /// U, `n_vir n_occ` a coordinate.
    pub u: &'a [f64],
    /// `B̃`, in U's layout.
    pub stationary: &'a [f64],
}

impl ProductSpans {
    /// The layout at `dims`, over `n_atom` atoms in batches of `atoms`.
    #[debug_requires(
        le!(1, dims.o) && le!(dims.o + 1, dims.n) && le!(1, atoms) && le!(atoms, n_atom),
        "an occupied and a virtual orbital, and a batch of the molecule's atoms"
    )]
    #[debug_requires(
        fits_i32!((3 * n_atom).checked_mul(3 * n_atom)),
        "the products fit a 32-bit index"
    )]
    #[debug_requires(
        fits_i32!((3 * atoms).checked_mul(dims.n * dims.o)),
        "a batch's blocks fit a 32-bit index"
    )]
    #[must_use]
    pub fn new(dims: Dims, n_atom: usize, atoms: usize) -> Self {
        let Dims { n, o } = dims;
        let (vo, oo, w, x) = ((n - o) * o, o * o, 3 * atoms, 3 * n_atom);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let (e, h_e) = (device.span(oo), pinned.span(oo));
        let (u, b) = (device.span(w * vo), device.span(w * vo));
        let oo_blocks = std::array::from_fn(|_| device.span(w * oo));
        let products = std::array::from_fn(|_| device.span(x * x));
        let h_products = pinned.span(x * x);
        let stage = std::array::from_fn(|i| pinned.span(w * if i == 0 { vo } else { oo }));
        Self {
            device,
            pinned,
            n,
            o,
            n_atom,
            atoms,
            e,
            h_e,
            u,
            b,
            oo: oo_blocks,
            products,
            h_products,
            stage,
        }
    }

    /// gpu0's device scratch the layout takes, bytes.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.device.bytes()
    }

    /// gpu0's pinned scratch the layout takes, bytes.
    #[must_use]
    pub fn pinned_bytes(&self) -> usize {
        self.pinned.bytes()
    }

    /// The closing products, carved from `scratch` on gpu0 once: `P = B̃ᵀ U
    /// + S_ooᵀ F_oo` and `Q = S_ooᵀ (G_oo + S_oo ∘ E)`, `E_ij = ε_i + ε_j`
    /// from the orbital energies `eps`, a column batch then each row batch
    /// against it, then `H_resp = R + Rᵀ` with `R = −2 P + Q`, symmetric by
    /// construction, into `response`, `3 n_atom × 3 n_atom`, element `(x,
    /// y)` at `x 3 n_atom + y` (`docs/hessian.md`, "The equations"). Its
    /// copies run on `side`, the step's stream on gpu0,
    /// forked from gpu0's behind the work they follow and joined back
    /// ahead of the work that reads them; each batch's host round trip is
    /// a turn (`turn_read!`). The caller holds gpu0's lock.
    ///
    /// # Errors
    /// `Unsupported` for an extent past the BLAS's `i32`;
    /// an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[debug_requires(le!(self.o, eps.len()), "an energy an occupied orbital")]
    pub fn run(
        self,
        held: &mut Held<'_>,
        side: &ForkStream,
        scratch: &Lease<'_>,
        eps: &[f64],
        stacks: ProductStacks<'_>,
        response: &mut [f64],
    ) -> Status {
        let ProductStacks {
            s_po,
            f_po,
            g_po,
            u,
            stationary,
        } = stacks;
        let _products = scope!(info, "products");
        let (n, o, n_atom, x) = (self.n, self.o, self.n_atom, 3 * self.n_atom);
        let vo = (n - o) * o;
        let o2 = o * o;
        let [oo_i, _, xi] = blas_dims([o2, vo, x])?;
        let mut e = scratch.device(GPU0, self.e);
        let mut h_e = scratch.pinned(GPU0, self.h_e);
        for i in 0..o {
            for j in 0..o {
                h_e[i + o * j] = eps[i] + eps[j];
            }
        }
        // Nothing rewrites E's host end, which stays carved to the
        // step-end sync.
        drop(held.gpu(GPU0).stream().upload(&mut e, h_e)?);
        let d_u = scratch.device(GPU0, self.u);
        let d_b = scratch.device(GPU0, self.b);
        let [oo_sa, mut oo_sc, oo_fc, mut oo_gc, mut oo_t, oo_wc] =
            self.oo.map(|s| scratch.device(GPU0, s));
        let [p_acc, q_acc, mut r_acc] = self.products.map(|s| scratch.device(GPU0, s));
        let mut stage = self.stage.map(|s| Some(scratch.pinned(GPU0, s)));
        let mut t = Closing {
            side,
            n,
            o,
            n_atom,
            atoms: self.atoms,
            s_po,
            stationary,
            d_u,
            d_b,
            oo_sa,
            oo_fc,
            oo_wc,
            p_acc,
            q_acc,
        };
        for cols in chunk_ranges(0..n_atom, self.atoms) {
            let (c0, wc) = (3 * cols.start, 3 * cols.len());
            let [wci] = blas_dims([wc])?;
            let [h_u, h_s, h_f, h_g] = stage.each_mut().map(|s| s.take().expect("staged"));
            let (mut h_u, mut h_s, mut h_f, mut h_g) = (h_u, h_s, h_f, h_g);
            h_u[..wc * vo].copy_from_slice(&u[c0 * vo..(c0 + wc) * vo]);
            pack_oo(s_po, n, o, c0..c0 + wc, &mut h_s);
            pack_oo(f_po, n, o, c0..c0 + wc, &mut h_f);
            pack_oo(g_po, n, o, c0..c0 + wc, &mut h_g);
            let gpu = held.gpu(GPU0);
            side.fork_from(gpu.stream())?;
            let up = side.stream();
            let ups = up
                .upload(&mut part_mut(&mut t.d_u, 0, wc * vo), h_u)?
                .join(up.upload(&mut part_mut(&mut oo_sc, 0, wc * o2), h_s)?)?
                .join(up.upload(&mut part_mut(&mut t.oo_fc, 0, wc * o2), h_f)?)?
                .join(up.upload(&mut part_mut(&mut oo_gc, 0, wc * o2), h_g)?)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            gpu.dgmm(LEFT, oo_i, wci, &oo_sc, oo_i, &e, &mut oo_t, oo_i)?;
            gpu.geam(
                OP_N,
                OP_N,
                oo_i,
                wci,
                1.0,
                &oo_gc,
                oo_i,
                1.0,
                &oo_t,
                oo_i,
                &mut t.oo_wc,
                oo_i,
            )?;
            let (((h_u, h_s), h_f), h_g) = turn_read!(ups)?;
            let (h_b, h_sa) = t.rows(held, cols, h_u, h_s)?;
            stage = [Some(h_b), Some(h_sa), Some(h_f), Some(h_g)];
        }
        // H_resp = R + Rᵀ, R = −2 P + Q: exactly symmetric.
        let (mut p_acc, q_acc) = (t.p_acc, t.q_acc);
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N, OP_N, xi, xi, -2.0, &p_acc, xi, 1.0, &q_acc, xi, &mut r_acc, xi,
        )?;
        gpu.geam(
            OP_N, OP_T, xi, xi, 1.0, &r_acc, xi, 1.0, &r_acc, xi, &mut p_acc, xi,
        )?;
        let h = scratch.pinned(GPU0, self.h_products);
        let h = turn_read!(gpu.stream().download(h, &p_acc)?)?;
        response.copy_from_slice(&h[..x * x]);
        Ok(())
    }
}

/// A run of the closing products between its column batches: the step's
/// stream, the extents, the host stacks every row batch reads, and the
/// device blocks a column batch leaves for its row batches.
struct Closing<'a> {
    side: &'a ForkStream,
    /// The AOs, the occupied orbitals, the molecule's atoms and the atoms
    /// a batch.
    n: usize,
    o: usize,
    n_atom: usize,
    atoms: usize,
    s_po: &'a [f64],
    stationary: &'a [f64],
    /// The column batch's U, then a row batch's `B̃`.
    d_u: DeviceScratch<'a, f64>,
    d_b: DeviceScratch<'a, f64>,
    /// A row batch's S_oo, then the column batch's F_oo and W.
    oo_sa: DeviceScratch<'a, f64>,
    oo_fc: DeviceScratch<'a, f64>,
    oo_wc: DeviceScratch<'a, f64>,
    /// P's and Q's accumulators.
    p_acc: DeviceScratch<'a, f64>,
    q_acc: DeviceScratch<'a, f64>,
}

impl Closing<'_> {
    /// Each row batch against the column batch of atoms `cols`: its `B̃`
    /// and S_oo staged through `h_b` and `h_sa` and uploaded, then P's and
    /// Q's blocks; the staging, handed back.
    ///
    /// # Errors
    /// `Unsupported` for an extent past the BLAS's `i32`; an enqueue's or
    /// a read's failure.
    fn rows<'p>(
        &mut self,
        held: &mut Held<'_>,
        cols: Range<usize>,
        mut h_b: PinnedScratch<'p, f64>,
        mut h_sa: PinnedScratch<'p, f64>,
    ) -> Result<(PinnedScratch<'p, f64>, PinnedScratch<'p, f64>)> {
        let (n, o, x, side) = (self.n, self.o, 3 * self.n_atom, self.side);
        let (vo, o2) = ((n - o) * o, o * o);
        let (c0, wc) = (3 * cols.start, 3 * cols.len());
        let [oo_i, vo_i, xi, wci] = blas_dims([o2, vo, x, wc])?;
        for rows in chunk_ranges(0..self.n_atom, self.atoms) {
            let (a0, wa) = (3 * rows.start, 3 * rows.len());
            let [wai] = blas_dims([wa])?;
            h_b[..wa * vo].copy_from_slice(&self.stationary[a0 * vo..(a0 + wa) * vo]);
            pack_oo(self.s_po, n, o, a0..a0 + wa, &mut h_sa);
            let gpu = held.gpu(GPU0);
            side.fork_from(gpu.stream())?;
            let up = side.stream();
            let ups = up
                .upload(&mut part_mut(&mut self.d_b, 0, wa * vo), h_b)?
                .join(up.upload(&mut part_mut(&mut self.oo_sa, 0, wa * o2), h_sa)?)?;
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
                &self.d_b,
                vo_i,
                &self.d_u,
                vo_i,
                0.0,
                &mut part_mut(&mut self.p_acc, at, block),
                xi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                wai,
                wci,
                oo_i,
                1.0,
                &self.oo_sa,
                oo_i,
                &self.oo_fc,
                oo_i,
                1.0,
                &mut part_mut(&mut self.p_acc, at, block),
                xi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                wai,
                wci,
                oo_i,
                1.0,
                &self.oo_sa,
                oo_i,
                &self.oo_wc,
                oo_i,
                0.0,
                &mut part_mut(&mut self.q_acc, at, block),
                xi,
            )?;
            (h_b, h_sa) = turn_read!(ups)?;
        }
        Ok((h_b, h_sa))
    }
}

/// The occupied blocks of coordinates `range` of `stack` (each `n` AOs ×
/// `o` occupied orbitals, its first `o` rows the block), packed `o × o`
/// side by side into the head of `into`.
fn pack_oo(stack: &[f64], n: usize, o: usize, range: Range<usize>, into: &mut [f64]) {
    for (c, x) in range.enumerate() {
        for j in 0..o {
            let from = x * n * o + n * j;
            into[c * o * o + o * j..c * o * o + o * j + o].copy_from_slice(&stack[from..from + o]);
        }
    }
}
