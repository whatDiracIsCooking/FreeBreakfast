//! The response part's scratch on gpu0: one layout for the step's
//! `mem_budget` and its body's carve ([`ResponseSpans`]), and the tenants
//! carved from it ([`ResponseTenants`]), with the run's constants
//! uploaded.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span, widest};
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager, KeptExchange, Past};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::r_moment::components;
use fb_recipes::pcg::FlexibleCounts;

use super::columns;
use crate::{Cphf, Dims, GPU0, System};

/// The response part's tenants of the step's scratch on gpu0, for batches
/// of `atoms` atoms and CPHF blocks of `block` coordinates.
///
/// They are the gradient
/// pass's records at the start of each kind (the derivative J/K's), then
/// M¹, ε_o tiled, the moments' right-hand sides, a batch's AO stacks and
/// MO blocks, a block's B and U, the pinned staging and the CPHF's system
/// ([`Cphf`]). The block is the batch's `3 atoms` coordinates but where
/// the step widens it over the explicit orbital Hessian's triangle
/// (`docs/hessian.md`, "The CPHF's column block"). One layout for `mem_budget`'s
/// declaration and the body's carving. The closing products are the SCF's
/// own step's, in scratch of their own
/// ([`ProductSpans`](super::ProductSpans)).
pub struct ResponseSpans {
    device: Layout,
    pinned: Layout,
    /// The AOs, the occupied orbitals, the atoms a batch, the coordinates
    /// a CPHF block, the highest order of the moments' columns
    /// ([`columns`]).
    n: usize,
    o: usize,
    atoms: usize,
    block: usize,
    highest: usize,
    /// M¹, `3 n_aux²`, and its host end.
    m1: Span<f64>,
    h_m1: Span<f64>,
    /// ε_o tiled `w` times, and its host end.
    small: Span<f64>,
    h_small: Span<f64>,
    /// The moments' right-hand sides `M_e,vo`, `n_vir n_occ` each.
    mu_vo: Span<f64>,
    /// A batch's AO stacks S^x and h^x → F^(x), `w n_ao²` each, S^x's
    /// wide enough for the highest order's moment integrals, `n_c n_ao²`.
    sx: Span<f64>,
    hx: Span<f64>,
    /// A batch's MO blocks, `n_ao n_occ w` each: S_po, F_po and G_po,
    /// G_po's wide enough for a block's `B̃`, `n_vir n_occ` a coordinate.
    s_mo: Span<f64>,
    f_mo: Span<f64>,
    g_mo: Span<f64>,
    /// A block's B and U, `n_vir n_occ (block + m)` each: its
    /// coordinates' columns, then the last block's moments'.
    b: Span<f64>,
    u: Span<f64>,
    /// The pinned staging: three AO stacks, `w n_ao²` each, or the
    /// highest order's moment integrals, `n_c n_ao²`, or a last block's U,
    /// `n_vir n_occ (block + m)`, if longer, which the later phases' MO
    /// blocks reuse; and one block of `n_ao n_occ w`, or of a block's B
    /// and U if longer.
    stage: [Span<f64>; 3],
    stage_mo: Span<f64>,
    /// The CPHF's system: its product's left factors, half-transformed
    /// block and a pass's sums, `n_ao²` each, one per density where the
    /// batch makes fitted passes and else one, which the other phases
    /// borrow, for `w + m` columns; its diagonal; and the solver's vectors,
    /// for `block + m`.
    cphf: Cphf,
}

impl ResponseSpans {
    /// The bytes a CPHF block wider than the batch may add to the response
    /// part's scratch on gpu0, device and pinned each
    /// ([`ResponseSpans::widest_block`]): the block's own room
    /// (`docs/hessian.md`, "The CPHF's column block"), a fixed constant as a
    /// step limit is by default (`docs/memory.md`, "Batched only"), never
    /// what the card leaves. 512 MiB holds about 100 of gly10's columns, and
    /// the plan the RTX 3080 runs gly10 at keeps it beside the ERI buffer.
    pub const BLOCK_ROOM: u64 = 512 << 20;

    /// The layout at the ERI's dimensions `dims` (`n_ao`, `n_aux`),
    /// `n_atom` atoms and `o` occupied orbitals, for batches of `atoms`
    /// atoms and CPHF blocks of `block` coordinates, the last block
    /// solving the moments' columns through order `highest` beside its
    /// own. `fitted` is whether a batch makes fitted J/K calls, which
    /// sizes the CPHF's sums ([`Cphf::new`], at the block's columns) or
    /// else takes one ([`Cphf::for_store`]).
    #[debug_requires(
        le!(1, o) && le!(o + 1, dims.n_ao) && le!(1, atoms) && le!(atoms, n_atom)
            && le!(3 * atoms, block) && le!(block, 3 * n_atom),
        "an occupied and a virtual orbital, a batch of the molecule's atoms, and a block of \
         its coordinates at least the batch's"
    )]
    #[must_use]
    pub fn new(
        dims: &EriDims,
        (n_atom, o): (usize, usize),
        (atoms, block, highest): (usize, usize, usize),
        fitted: bool,
    ) -> Self {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (v, w, n2) = (n - o, 3 * atoms, n * n);
        let m = columns(highest);
        let (k, nc) = (block + m, components(highest).len());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The derivative J/K's records: the gradient pass's scratch, at the
        // start of each kind.
        let Past {
            device: records,
            pinned: h_records,
        } = EriManager::gradient_scratch(dims, n_atom);
        let _: Span<u8> = device.span(records);
        let _: Span<u8> = pinned.span(h_records);
        let (m1, h_m1) = (device.span(3 * q * q), pinned.span(3 * q * q));
        let (small, h_small) = (device.span(o * w), pinned.span(o * w));
        let mu_vo = device.span(m * v * o);
        let (sx, hx) = (device.span(w.max(nc) * n2), device.span(w * n2));
        let mut mo = || device.span(n * o * w);
        let (s_mo, f_mo) = (mo(), mo());
        let g_mo = device.span((n * o * w).max(v * o * block));
        let (b, u) = (device.span(v * o * k), device.span(v * o * k));
        let stage = std::array::from_fn(|_| pinned.span((w.max(nc) * n2).max(v * o * k)));
        let stage_mo = pinned.span((n * o * w).max(v * o * k));
        let cphf = if fitted {
            Cphf::new(&mut device, &mut pinned, Dims { n, o }, k)
        } else {
            Cphf::for_store(&mut device, &mut pinned, Dims { n, o }, w + m, k)
        };
        Self {
            device,
            pinned,
            n,
            o,
            atoms,
            block,
            highest,
            m1,
            h_m1,
            small,
            h_small,
            mu_vo,
            sx,
            hx,
            s_mo,
            f_mo,
            g_mo,
            b,
            u,
            stage,
            stage_mo,
            cphf,
        }
    }

    /// The widest CPHF block beside batches of `atoms` atoms with no
    /// fitted pass, [`ResponseSpans::new`]'s other arguments: of `3 atoms`
    /// to `3 n_atom` coordinates, the widest ([`widest`]) whose layout adds
    /// at most [`Self::BLOCK_ROOM`] to the batch's block's, device and pinned
    /// each; admissible, its columns and the moments' a 32-bit index at
    /// `n_ao` rows. The batch's `3 atoms` where none wider is.
    #[debug_requires(
        le!(1, o) && le!(o + 1, dims.n_ao) && le!(1, atoms) && le!(atoms, n_atom),
        "an occupied and a virtual orbital, and a batch of the molecule's atoms"
    )]
    #[must_use]
    pub fn widest_block(
        dims: &EriDims,
        (n_atom, o): (usize, usize),
        (atoms, highest): (usize, usize),
    ) -> usize {
        let (w, m, rows) = (
            3 * atoms,
            columns(highest),
            dims.n_ao * o.max(dims.n_ao - o),
        );
        let fits = |k: usize| {
            (k + m)
                .checked_mul(rows)
                .is_some_and(|e| i32::try_from(e).is_ok())
        };
        let admissible: Vec<usize> = (w..=3 * n_atom).filter(|&k| fits(k)).collect();
        let bytes = |k: usize| {
            let spans = Self::new(dims, (n_atom, o), (atoms, k, highest), false);
            (spans.device_bytes(), spans.pinned_bytes())
        };
        let batch = bytes(w);
        let room = (Self::BLOCK_ROOM, Self::BLOCK_ROOM);
        widest(&admissible, room, |k| {
            let block = bytes(k);
            (block.0 - batch.0, block.1 - batch.1)
        })
        .unwrap_or(w)
    }

    /// The layout with [`Cphf::flexible`]'s tenants after its own, for the
    /// inner-outer CPHF (`docs/hessian.md`, "The solver"): `5 n_vir n_occ
    /// (block + m)` doubles more of gpu0's device scratch.
    #[must_use]
    pub fn flexible(mut self) -> Self {
        self.cphf = self.cphf.flexible(&mut self.device);
        self
    }

    /// The device and pinned layouts, for a caller's own tenants after the
    /// response part's: their bytes join [`Self::device_bytes`] and
    /// [`Self::pinned_bytes`], and the caller carves its spans from the
    /// same lease beside [`Self::carve`]'s.
    pub fn layouts(&mut self) -> (&mut Layout, &mut Layout) {
        (&mut self.device, &mut self.pinned)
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

    /// The tenants carved from `scratch` on gpu0, once for the body, and
    /// the run's constants uploaded on `gpu`'s stream: M¹ gathered from
    /// `hessian_shell`'s store `metric_first` of the aux basis `aux` on
    /// `pool`, ε_o tiled from the orbital energies `eps`, `n_ao` of them
    /// ascending, then the CPHF's diagonal
    /// ([`Cphf::carve`]). Their `Pending`s are dropped: nothing rewrites
    /// their host ends, which stay carved until the body returns.
    ///
    /// # Errors
    /// An upload's enqueue's failure.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[debug_requires(le!(self.n, eps.len()), "an energy an orbital")]
    pub fn carve<'a>(
        self,
        scratch: &'a Lease<'_>,
        gpu: &GpuResources,
        eps: &[f64],
        (aux, metric_first, pool): (&BasisSet, &[f64], &HostPool),
    ) -> Result<ResponseTenants<'a>> {
        let o = self.o;
        let mut m1 = scratch.device(GPU0, self.m1);
        let mut h_m1 = scratch.pinned(GPU0, self.h_m1);
        let mut small = scratch.device(GPU0, self.small);
        let mut h_small = scratch.pinned(GPU0, self.h_small);
        let gather = scope!("first-derivative gathers");
        pool.install(|| metric_first_gather(aux, metric_first, &mut h_m1));
        drop(gather);
        for (j, value) in h_small.iter_mut().enumerate() {
            *value = eps[j % o];
        }
        drop(gpu.stream().upload(&mut m1, h_m1)?);
        drop(gpu.stream().upload(&mut small, h_small)?);
        let [s0, s1, s2] = self.stage.map(|s| scratch.pinned(GPU0, s));
        Ok(ResponseTenants {
            n: self.n,
            o,
            atoms: self.atoms,
            block: self.block,
            highest: self.highest,
            m1,
            small,
            mu_vo: scratch.device(GPU0, self.mu_vo),
            sx: scratch.device(GPU0, self.sx),
            hx: scratch.device(GPU0, self.hx),
            s_mo: scratch.device(GPU0, self.s_mo),
            f_mo: scratch.device(GPU0, self.f_mo),
            g_mo: scratch.device(GPU0, self.g_mo),
            b: scratch.device(GPU0, self.b),
            u: scratch.device(GPU0, self.u),
            stage: [Some(s0), Some(s1), Some(s2)],
            stage_mo: Some(scratch.pinned(GPU0, self.stage_mo)),
            cphf: self.cphf.carve(scratch, gpu, eps)?,
            inner: None,
            flexible: FlexibleCounts::default(),
        })
    }
}

/// The response part's tenants carved from a lease for one body
/// ([`ResponseSpans::carve`]), M¹ and the constants on the device.
///
/// Its
/// phases run in them, in order: [`ResponseTenants::stacks`],
/// [`ResponseTenants::moments`] and [`ResponseTenants::solve`].
pub struct ResponseTenants<'a> {
    pub(super) n: usize,
    pub(super) o: usize,
    pub(super) atoms: usize,
    pub(super) block: usize,
    pub(super) highest: usize,
    pub(super) m1: DeviceScratch<'a, f64>,
    pub(super) small: DeviceScratch<'a, f64>,
    pub(super) mu_vo: DeviceScratch<'a, f64>,
    pub(super) sx: DeviceScratch<'a, f64>,
    pub(super) hx: DeviceScratch<'a, f64>,
    pub(super) s_mo: DeviceScratch<'a, f64>,
    pub(super) f_mo: DeviceScratch<'a, f64>,
    pub(super) g_mo: DeviceScratch<'a, f64>,
    pub(super) b: DeviceScratch<'a, f64>,
    pub(super) u: DeviceScratch<'a, f64>,
    pub(super) stage: [Option<PinnedScratch<'a, f64>>; 3],
    pub(super) stage_mo: Option<PinnedScratch<'a, f64>>,
    pub(super) cphf: System<'a>,
    /// The inner-outer CPHF's kept pairs and each GPU's blocks, where the
    /// run takes it ([`run`](super::run)'s `inner`).
    pub(super) inner: Option<(KeptExchange, Vec<DeviceScratch<'a, f32>>)>,
    /// What its solves did, summed over the blocks.
    pub(super) flexible: FlexibleCounts,
}
