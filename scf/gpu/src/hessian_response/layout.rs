//! The response part's scratch on gpu0: one layout for the step's
//! `mem_budget` and its body's carve ([`ResponseSpans`]), and the tenants
//! carved from it ([`ResponseTenants`]), with the run's constants
//! uploaded.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::r_moment::components;

use super::columns;
use crate::{Cphf, GPU0, System};

/// The response part's tenants of the step's scratch on gpu0, for batches
/// of `atoms` atoms: the gradient pass's records at the start of each kind
/// (the derivative J/K's), then M¹, the run's constants, the moments'
/// right-hand sides, a batch's AO stacks, MO blocks, B and U, the closing
/// products' blocks, the pinned staging and the CPHF's system
/// ([`Cphf`]). One layout for `mem_budget`'s declaration and the body's
/// carving.
pub struct ResponseSpans {
    device: Layout,
    pinned: Layout,
    /// The AOs, the occupied orbitals, the atoms a batch, the highest
    /// order of the moments' columns ([`columns`]).
    n: usize,
    o: usize,
    atoms: usize,
    highest: usize,
    /// M¹, `3 n_aux²`, and its host end.
    m1: Span<f64>,
    h_m1: Span<f64>,
    /// The run's constants side by side ([`small`]'s order): ε_o tiled
    /// `w` times and `E_ij = ε_i + ε_j`; and their host end.
    small: Span<f64>,
    h_small: Span<f64>,
    /// The moments' right-hand sides `M_e,vo`, `n_vir n_occ` each.
    mu_vo: Span<f64>,
    /// A batch's AO stacks S^x and h^x → F^(x), `w n_ao²` each, S^x's
    /// wide enough for the highest order's moment integrals, `n_c n_ao²`.
    sx: Span<f64>,
    hx: Span<f64>,
    /// A batch's MO blocks, `n_ao n_occ w` each: S_po, F_po and G_po.
    s_mo: Span<f64>,
    f_mo: Span<f64>,
    g_mo: Span<f64>,
    /// A batch's B and U, `n_vir n_occ (w + m)` each: its coordinates'
    /// columns, then the last batch's moments'.
    b: Span<f64>,
    u: Span<f64>,
    /// The closing products' packed occupied blocks, `n_occ² w` each: a
    /// row batch's S_oo; a column batch's S_oo, F_oo, G_oo, `S_oo ∘ E` and
    /// W = `G_oo + S_oo ∘ E`.
    oo: [Span<f64>; 6],
    /// P, Q and R, `(3 n_atom)²` each; the response part's host end.
    products: [Span<f64>; 3],
    h_products: Span<f64>,
    /// The pinned staging: three AO stacks, `w n_ao²` each, or the
    /// highest order's moment integrals, `n_c n_ao²`, or a last batch's U,
    /// `n_vir n_occ (w + m)`, if longer, which the later phases' MO blocks
    /// reuse; and one block of `n_ao n_occ w`, or of a batch's B and U if
    /// longer.
    stage: [Span<f64>; 3],
    stage_mo: Span<f64>,
    /// The CPHF's system: its product's left factors, half-transformed
    /// block and a pass's sums, `n_ao²` each, one per density where the
    /// batch makes fitted passes and else one, which the other phases
    /// borrow; its diagonal; and the solver's vectors: for `w + m`
    /// columns.
    cphf: Cphf,
}

/// The lengths of the run's constants in [`ResponseSpans`]' `small`, in
/// order, at `n_occ` and `w`: ε_o tiled, E.
pub(super) fn small(o: usize, w: usize) -> [usize; 2] {
    [o * w, o * o]
}

impl ResponseSpans {
    /// The layout at the ERI's dimensions `dims` (`n_ao`, `n_aux`),
    /// `n_atom` atoms and `o` occupied orbitals, for batches of `atoms`
    /// atoms whose last solves the moments' columns through order
    /// `highest` beside its own. `fitted` is whether a batch makes fitted
    /// J/K passes, which sizes the CPHF's sums ([`Cphf::new`]) or else
    /// takes one ([`Cphf::for_store`]).
    #[debug_requires(
        le!(1, o) && le!(o + 1, dims.n_ao) && le!(1, atoms) && le!(atoms, n_atom),
        "an occupied and a virtual orbital, and a batch of the molecule's atoms"
    )]
    #[must_use]
    pub fn new(
        dims: &EriDims,
        (n_atom, o): (usize, usize),
        (atoms, highest): (usize, usize),
        fitted: bool,
    ) -> ResponseSpans {
        let (n, q, x) = (dims.n_ao, dims.n_aux, 3 * n_atom);
        let (v, w, n2) = (n - o, 3 * atoms, n * n);
        let m = columns(highest);
        let (k, nc) = (w + m, components(highest).len());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The derivative J/K's records: the gradient pass's scratch, at the
        // start of each kind.
        let (records, h_records) = EriManager::gradient_scratch(dims, n_atom);
        let _: Span<u8> = device.span(records);
        let _: Span<u8> = pinned.span(h_records);
        let constants: usize = small(o, w).iter().sum();
        let (m1, h_m1) = (device.span(3 * q * q), pinned.span(3 * q * q));
        let (small, h_small) = (device.span(constants), pinned.span(constants));
        let mu_vo = device.span(m * v * o);
        let (sx, hx) = (device.span(w.max(nc) * n2), device.span(w * n2));
        let mut mo = || device.span(n * o * w);
        let (s_mo, f_mo, g_mo) = (mo(), mo(), mo());
        let (b, u) = (device.span(v * o * k), device.span(v * o * k));
        let oo = std::array::from_fn(|_| device.span(o * o * w));
        let products = std::array::from_fn(|_| device.span(x * x));
        let h_products = pinned.span(x * x);
        let stage = std::array::from_fn(|_| pinned.span((w.max(nc) * n2).max(v * o * k)));
        let stage_mo = pinned.span((n * o * w).max(v * o * k));
        let cphf = if fitted {
            Cphf::new(&mut device, &mut pinned, (n, o), k)
        } else {
            Cphf::for_store(&mut device, &mut pinned, (n, o), k)
        };
        ResponseSpans {
            device,
            pinned,
            n,
            o,
            atoms,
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
            oo,
            products,
            h_products,
            stage,
            stage_mo,
            cphf,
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

    /// The tenants carved from `scratch` on gpu0, once for the body, and
    /// the run's constants uploaded on `gpu`'s stream: M¹ gathered from
    /// `hessian_shell`'s store `metric_first` of the aux basis `aux` on
    /// `pool`, ε_o tiled and `E_ij = ε_i + ε_j` from the orbital energies
    /// `eps`, `n_ao` of them ascending, then the CPHF's diagonal
    /// ([`Cphf::carve`]). Their `Pending`s are dropped: nothing rewrites
    /// their host ends, which stay carved to the step-end sync.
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
        let (o, w) = (self.o, 3 * self.atoms);
        let mut m1 = scratch.device(GPU0, self.m1);
        let mut h_m1 = scratch.pinned(GPU0, self.h_m1);
        let mut small = scratch.device(GPU0, self.small);
        let mut h_small = scratch.pinned(GPU0, self.h_small);
        let gather = scope!("first-derivative gathers");
        pool.install(|| metric_first_gather(aux, metric_first, &mut h_m1));
        drop(gather);
        {
            let (tiled, weights) = h_small.split_at_mut(o * w);
            for (j, value) in tiled.iter_mut().enumerate() {
                *value = eps[j % o];
            }
            for i in 0..o {
                for j in 0..o {
                    weights[i + o * j] = eps[i] + eps[j];
                }
            }
        }
        drop(gpu.stream().upload(&mut m1, h_m1)?);
        drop(gpu.stream().upload(&mut small, h_small)?);
        let [s0, s1, s2] = self.stage.map(|s| scratch.pinned(GPU0, s));
        Ok(ResponseTenants {
            n: self.n,
            o,
            atoms: self.atoms,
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
            oo: self.oo.map(|s| scratch.device(GPU0, s)),
            products: self.products.map(|s| scratch.device(GPU0, s)),
            h_products: Some(scratch.pinned(GPU0, self.h_products)),
            stage: [Some(s0), Some(s1), Some(s2)],
            stage_mo: Some(scratch.pinned(GPU0, self.stage_mo)),
            cphf: self.cphf.carve(scratch, gpu, eps)?,
        })
    }
}

/// The response part's tenants carved from a lease for one body
/// ([`ResponseSpans::carve`]), M¹ and the constants on the device: its
/// phases run in them, in order: [`ResponseTenants::stacks`],
/// [`ResponseTenants::moments`], [`ResponseTenants::solve`] and
/// [`ResponseTenants::products`].
pub struct ResponseTenants<'a> {
    pub(super) n: usize,
    pub(super) o: usize,
    pub(super) atoms: usize,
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
    pub(super) oo: [DeviceScratch<'a, f64>; 6],
    pub(super) products: [DeviceScratch<'a, f64>; 3],
    pub(super) h_products: Option<PinnedScratch<'a, f64>>,
    pub(super) stage: [Option<PinnedScratch<'a, f64>>; 3],
    pub(super) stage_mo: Option<PinnedScratch<'a, f64>>,
    pub(super) cphf: System<'a>,
}
