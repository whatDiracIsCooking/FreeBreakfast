//! Lays out the gradient's scratch: the spans a plan reserves past the
//! manager's regions, and their carving into one body's tenants.

use fb_ci::rdm;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Lease, Span, rows_under};
use fb_integrals::df_eri::{EriDims, EriManager, Past, ResidentScratch};

#[cfg(doc)]
use super::assemble::stage_fock;
#[cfg(doc)]
use super::build;
use super::widened::Space;
#[cfg(doc)]
use super::widened::widened_rows;
use super::{GPU0, LAGRANGIAN_PAIRS, PAIRS, Tenants};

/// The most bytes of one chunk of the store's occupied rows a widened
/// store's products move up or down at a time ([`widened_rows`]): a round
/// bound, its orbitals the most whose `n_aux × n_occ` rows fit, one at
/// least.
const CHUNK_BYTES: usize = 1 << 26;

/// Holds the layout of the tenants [`build`] lays in the caller's step
/// scratch.
///
/// On every GPU the manager's (the fit's, then pass two's) at the start of
/// the regions, as [`EriManager::gradient_stores`] takes them, and on gpu0
/// past them D_c, D_a, an `n_ao × n_mo` product, sym(F) and γ on the device,
/// and γ's host end and the three fitted vectors pinned.
pub struct Spans {
    /// `(n_ao, n_mo, n_act, n_aux)`, which [`build`] holds its call to.
    pub(super) shape: (usize, usize, usize, usize),
    manager: (usize, usize),
    gpu0: (usize, usize),
    pub(super) d_core: Span<f64>,
    pub(super) d_act: Span<f64>,
    pub(super) half: Span<f64>,
    pub(super) sym: Span<f64>,
    pub(super) gamma: Span<f64>,
    pub(super) h_gamma: Span<f64>,
    pub(super) h_vectors: Span<f64>,
    /// [`Spans::lagrangian`]'s, past the rest.
    lagrange: Option<Lagrange>,
}

/// [`Tenants::lagrangian`]'s own tenants on gpu0, past [`build`]'s: `(n_core,
/// n_roots, dim)` it was laid out at, the response's AO densities, factors
/// and J/K sums, `F + F_L`, its inputs and work ([`fock_len`]), Γ and the
/// RDMs' scratch, the rotated z_c, c ± z, Θ's matrix, and the widened
/// store's `n_aux × n_occ²` product and chunk ([`widened_rows`]) on the
/// device; an upload and download end, the chunk's end and the host's work
/// ([`work_len`]) pinned.
struct Lagrange {
    shape: (usize, usize, usize),
    /// The fit's bytes at the regions' start, which pass two's follow.
    fit: (usize, usize),
    /// Where the pass of k adjoints' tenants start, past pass two's (laid
    /// out at `k > 1` alone); and k.
    run: (usize, usize),
    k: usize,
    d_response: Span<f64>,
    d_average: Span<f64>,
    l_core: Span<f64>,
    l_act: Span<f64>,
    jk_core: Span<f64>,
    jk_act: Span<f64>,
    fock: Span<f64>,
    fock_in: Span<f64>,
    fock_work: Span<f64>,
    gamma2: Span<f64>,
    rdm: Span<f64>,
    z: Span<f64>,
    plus_minus: Span<f64>,
    theta: Span<f64>,
    wide: Span<f64>,
    chunk: Span<f64>,
    h_io: Span<f64>,
    h_chunk: Span<f64>,
    h_work: Span<f64>,
}

/// The doubles of one chunk of [`widened_rows`] at `m = n_mo`, `q = n_aux`
/// and `o = n_occ`: `n_aux × n_occ` rows an orbital, as many orbitals as
/// [`CHUNK_BYTES`] holds, one at least and `n_mo` at most.
pub(super) fn chunk_len(m: usize, q: usize, o: usize) -> usize {
    let row = q * o;
    row * rows_under(CHUNK_BYTES, row * size_of::<f64>(), m)
}

/// The host work [`Tenants::lagrangian`] takes, in doubles, at the store's
/// `space` and `m = n_mo`: six fitted vectors an adjoint of `k`; γ̄, Γ̄,
/// γ_L and Γ_L; the two left factors (`n_mo × n_occ`); κ (`n_mo²`); the
/// store's scratch (`n_aux n_occ²`); a one-hot mix of `n_roots`.
fn work_len(space: Space, m: usize, n_roots: usize, k: usize) -> usize {
    let (nc, a, q) = (space.n_core, space.n_act, space.n_aux);
    let o = nc + a;
    6 * q * k + 2 * (a * a + a.pow(4)) + 2 * m * o + m * m + q * o * o + n_roots
}

/// The doubles of `F + F_L`'s device upload and work at `m = n_mo` and
/// `a = n_act`.
///
/// The upload ([`stage_fock`]): κ (`n_mo²`); `[κ_act | E_act]` (`n_mo × 2
/// n_act`, E_act the identity's active columns); Γ̄'s and Γ_L's `Γ_tuvw`
/// at row u of column `v + n_act (w + n_act t)`, stacked (`2 n_act ×
/// n_act³`); Γ̄'s `Γ_tαyβ + Γ_tαβy` at row y of column `α + n_act (β +
/// n_act t)` (`n_act⁴`); γ̄ beside γ_L (`n_act² × 2`). The work: F^A(γ̄),
/// F^A(γ_L) and F̄ (`n_mo²` each), `F^I κ_act + V_cL,act` (`n_mo ×
/// n_act`), and the Γ contractions' `n_mo n_act² × n_act` factor.
pub(super) fn fock_len(m: usize, a: usize) -> (usize, usize) {
    let upload = m * m + 2 * m * a + 3 * a.pow(4) + 2 * a * a;
    (upload, 3 * m * m + m * a + m * a.pow(3))
}

impl Spans {
    /// The layout for `n_atom` atoms and `n_mo` orbitals of which `n_act`
    /// active, over the manager of `dims`.
    #[must_use]
    pub fn new(dims: &EriDims, n_atom: usize, (n_mo, n_act): (usize, usize)) -> Self {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let manager = EriManager::three_center_scratch(
            dims,
            n_atom,
            PAIRS,
            EriManager::fit_scratch(dims, Past::NONE).into(),
        );
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(manager.0);
        let _: Span<u8> = pinned.span(manager.1);
        let d_core = device.span(n * n);
        let d_act = device.span(n * n);
        let half = device.span(n * n_mo);
        let sym = device.span(n_mo * n_mo);
        let gamma = device.span(n_act * n_act);
        let h_gamma = pinned.span(n_act * n_act);
        let h_vectors = pinned.span(3 * q);
        Self {
            shape: (n, n_mo, n_act, q),
            manager,
            gpu0: (device.bytes(), pinned.bytes()),
            d_core,
            d_act,
            half,
            sym,
            gamma,
            h_gamma,
            h_vectors,
            lagrange: None,
        }
    }

    /// The layout for [`Tenants::lagrangian`]: [`Spans::new`]'s with the manager's
    /// tenants sized for four pairs, then [`Tenants::lagrangian`]'s own, for
    /// up to `n_roots` roots of `dim` determinants each in the full layout;
    /// at `k > 1` adjoints for [`Tenants::with_adjoints`] the manager's
    /// tenants of a pass at `4 k` pairs past those, and the densities and
    /// fitted vectors of a pass k times over.
    #[must_use]
    pub fn lagrangian(
        dims: &EriDims,
        n_atom: usize,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (n_roots, dim): (usize, usize),
        k: usize,
    ) -> Self {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, a, o, k) = (n_mo, n_act, n_core + n_act, k.max(1));
        let fit = EriManager::fit_scratch(dims, Past::NONE);
        let pass = EriManager::three_center_scratch(dims, n_atom, LAGRANGIAN_PAIRS, fit.into());
        let (run, manager) = match k {
            1 => (pass, pass),
            _ => (
                pass,
                EriManager::three_center_scratch(dims, n_atom, LAGRANGIAN_PAIRS * k, pass.into()),
            ),
        };
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(manager.0);
        let _: Span<u8> = pinned.span(manager.1);
        let d_core = device.span(n * n);
        let d_act = device.span(k * n * n);
        let half = device.span(n * m);
        let sym = device.span(m * m);
        let gamma = device.span(a * a);
        let lagrange = Lagrange {
            shape: (n_core, n_roots, dim),
            fit,
            run,
            k,
            d_response: device.span(k * n * n),
            d_average: device.span(n * n),
            l_core: device.span(n * o),
            l_act: device.span(n * o),
            jk_core: device.span(n * n),
            jk_act: device.span(n * n),
            fock: device.span(m * m),
            fock_in: device.span(fock_len(m, a).0),
            fock_work: device.span(fock_len(m, a).1),
            gamma2: device.span(a.pow(4)),
            rdm: device.span(rdm::scratch_len(a, dim)),
            z: device.span(n_roots * dim),
            plus_minus: device.span(n_roots * dim),
            theta: device.span(n_roots * n_roots),
            wide: device.span(q * o * o),
            chunk: device.span(chunk_len(m, q, o)),
            h_io: pinned.span(
                [m * m, a.pow(4), m * o, n_roots * n_roots, fock_len(m, a).0]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
            ),
            h_chunk: pinned.span(chunk_len(m, q, o)),
            h_work: pinned.span(work_len(
                Space {
                    n_aux: q,
                    n_core,
                    n_act: a,
                },
                m,
                n_roots,
                k,
            )),
        };
        let h_gamma = pinned.span(0);
        let h_vectors = pinned.span(0);
        Self {
            shape: (n, n_mo, n_act, q),
            manager,
            gpu0: (device.bytes(), pinned.bytes()),
            d_core,
            d_act,
            half,
            sym,
            gamma,
            h_gamma,
            h_vectors,
            lagrange: Some(lagrange),
        }
    }

    /// The `(device, pinned)` bytes the step declares on gpu0, the
    /// manager's tenants included.
    #[must_use]
    pub fn gpu0(&self) -> (usize, usize) {
        self.gpu0
    }

    /// The `(device, pinned)` bytes on every other GPU: the manager's
    /// tenants alone.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.manager
    }

    /// [`Spans::lagrangian`]'s tenants carved from `scratch` on gpu0, once
    /// for the body: [`Tenants::lagrangian`] runs in them as often as it is
    /// called.
    ///
    /// # Errors
    /// `InvalidConfig` for a layout of [`Spans::new`], which has none.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Result<Tenants<'a>> {
        let Some(l) = self.lagrange else {
            return Err(Error::config(
                "mcscf gradient: the Lagrangian's tenants are Spans::lagrangian's, not \
                 Spans::new's",
            ));
        };
        let dev = |span| scratch.device(GPU0, span);
        Ok(Tenants {
            shape: self.shape,
            roots: l.shape,
            d_core: dev(self.d_core),
            d_act: dev(self.d_act),
            half: dev(self.half),
            sym: dev(self.sym),
            gamma: dev(self.gamma),
            gamma2: dev(l.gamma2),
            d_response: dev(l.d_response),
            d_average: dev(l.d_average),
            l_core: dev(l.l_core),
            l_act: dev(l.l_act),
            jk_core: dev(l.jk_core),
            jk_act: dev(l.jk_act),
            fock: dev(l.fock),
            fock_in: dev(l.fock_in),
            fock_work: dev(l.fock_work),
            rdm: dev(l.rdm),
            z: dev(l.z),
            plus_minus: dev(l.plus_minus),
            theta: dev(l.theta),
            wide: dev(l.wide),
            chunk: dev(l.chunk),
            h_io: Some(scratch.pinned(GPU0, l.h_io)),
            h_chunk: Some(scratch.pinned(GPU0, l.h_chunk)),
            h_work: scratch.pinned(GPU0, l.h_work),
            fit: ResidentScratch::new(scratch, Past::NONE),
            pass: ResidentScratch::new(scratch, l.fit.into()),
            run: ResidentScratch::new(scratch, l.run.into()),
            k: l.k,
        })
    }
}
