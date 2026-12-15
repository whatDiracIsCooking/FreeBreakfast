//! `nevpt2_hessian_response`'s scratch on gpu0 ([`layout`]), in a module
//! of its own beside the step, which would pass its length's cap with it:
//! `hessian_explicit`'s tenants at the region's start, which lay
//! themselves out from it, then the point's (the strings, a sigma, the
//! active-space integrals, γ and Γ, the Fock matrices, h and B over every
//! orbital), the derivative's walk, the third-derivative operator, the
//! connection, `sa_terms`' with L_xy's, the run's first derivatives, its
//! Cartesian tangents, Qᵀ, the coordinates' stacks, the columns and the
//! multipliers, and one scratch the tangents, the product and the
//! rotation terms take in turn; pinned, the host ends of every first
//! derivative, I^x Z and the reads.

use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, PinnedScratch, Span, widest};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceScratch, EriManager};
use fb_mcscf::fock;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian::{
    rotation_scratch, sc_product_terms_direction, sc_product_terms_scratch,
};
use fb_mcscf::nevpt2::hessian_product::sc_hessian_product_scratch;
use fb_mcscf::nevpt2::hessian_tangents::tangents_scratch;
use fb_mcscf::nevpt2::sc::Batch;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{derivative, exy, hessian_explicit, sa_terms, third_derivative};

use crate::DEFAULT_MEM_PER_GPU;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::eri::EriStep;
use crate::steps::selection::Space;

/// The one root's weight.
pub(super) const WEIGHTS: [f64; 1] = [1.0];

/// The atoms a run of the derivative takes: one, the least the ERI
/// buffer is made at.
pub(super) const RUN: usize = 1;

/// The class walks' batch: the widest the product's scratch holds.
pub(super) const BATCH: Batch = Batch::Budget;

/// The fewest directions a chunk of the product takes: one direction and
/// its SC partner, two sets (`sc_hessian_product`'s least where
/// partnered).
const LEAST_DIRECTIONS: usize = 2;

/// The directions a chunk of the SC product takes over `k` coordinates
/// (`docs/nevpt2_hessian.md`, "What it holds"): the widest, from
/// [`LEAST_DIRECTIONS`] to the more of k and four (every coordinate's in
/// one chunk, and a pair's two directions and two partners), whose
/// [`sc_hessian_product_scratch`] is within `limit` (`[eri] mem_per_gpu`,
/// unset [`DEFAULT_MEM_PER_GPU`], the ERI's batch widths' own), device
/// and pinned: the step's limit, never what a cap leaves
/// (`docs/memory.md`, "Batched only"). The product takes its
/// directions in chunks of the most its scratch holds, so a narrower
/// width costs passes, not answers.
///
/// # Errors
/// `Unsupported` where not even one direction and its partner fit,
/// naming the key, its value and the least's bytes;
/// [`sc_hessian_product_scratch`]'s.
pub(super) fn directions(
    f: &Functional,
    sigma: &SigmaSpans,
    k: usize,
    limit: Option<u64>,
) -> Result<usize> {
    let bytes = |w: usize| {
        sc_hessian_product_scratch(f, sigma, w, BATCH)
            .map(|(device, pinned, _)| (8 * device, 8 * pinned))
    };
    let least = bytes(LEAST_DIRECTIONS)?;
    let room = limit.unwrap_or(DEFAULT_MEM_PER_GPU);
    #[allow(
        clippy::disallowed_methods,
        reason = "a few widths, at most k, on the host"
    )]
    let widths: Vec<usize> = (LEAST_DIRECTIONS..=k.max(4)).collect();
    widest(&widths, (room, room), |w| {
        bytes(w).unwrap_or((usize::MAX, usize::MAX))
    })
    .ok_or_else(|| {
        let key = match limit {
            Some(l) => format!("[eri] mem_per_gpu = {l}"),
            None => format!("[eri] mem_per_gpu unset, its default {DEFAULT_MEM_PER_GPU} B"),
        };
        Error::unsupported(format!(
            "nevpt2_hessian_response: the SC product's least, one direction and its partner, \
             is {} B on gpu0 and {} B pinned, past {key}; raise [eri] mem_per_gpu",
            least.0, least.1
        ))
    })
}

/// The step's tenants of its scratch on gpu0, and their host ends.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    /// The directions a chunk of the product takes ([`directions`]).
    pub(super) directions: usize,
    /// The explicit pass's, at the region's start.
    pub(super) explicit: hessian_explicit::Spans,
    pub(super) strings: StringSpans,
    pub(super) sigma: SigmaSpans,
    /// h_eff, the active ERIs, ppaa and papa.
    pub(super) integrals: [Span<f64>; 4],
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    /// γ, Γ and the RDMs' scratch.
    pub(super) rdms: [Span<f64>; 3],
    /// F^I, F^A, F and the packed gradient, then the Fock's scratch.
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    /// h C, h_MO and B_MO.
    pub(super) point: [Span<f64>; 3],
    pub(super) walk: derivative::Spans,
    pub(super) op: third_derivative::Spans,
    pub(super) connection: exy::Spans,
    pub(super) terms: sa_terms::Spans,
    /// A run's h^x, τ^x and W^x.
    pub(super) run: [Span<f64>; 3],
    /// Every coordinate's ḣ, Ḃ, κ, κ_nr and ċ, then λ_o, in the
    /// coordinates; then the Cartesian CP columns λ_c and λ_o.
    pub(super) stacks: [Span<f64>; 8],
    /// A run's Cartesian ḣ, Ḃ and κ, before [`accumulate`] takes them into
    /// the coordinates.
    ///
    /// [`accumulate`]: fb_mcscf::nevpt2::hessian::accumulate
    pub(super) chunk: [Span<f64>; 3],
    /// Q's rows on gpu0, Qᵀ column-major.
    pub(super) q_t: Span<f64>,
    /// The operator's columns Λ and their Y, every coordinate's.
    pub(super) columns: [Span<f64>; 2],
    /// Z in the operator's layout, z^c, h̄ and Λ.
    pub(super) multipliers: [Span<f64>; 4],
    /// The tangents', the product's and the rotation terms' device scratch.
    pub(super) work: Span<f64>,
    /// M¹ on gpu0.
    pub(super) m1: Span<f64>,
    /// M¹, S^x, h^x and V^x on the host, every coordinate's.
    pub(super) h_first: [Span<f64>; 4],
    /// I^x Z, a column a coordinate.
    pub(super) h_lxl: Span<f64>,
    /// The product's host work.
    pub(super) h_work: Span<f64>,
    /// The three calls' host end.
    pub(super) h_end: Span<f64>,
    /// The active-space integrals' slab and every other copy's.
    pub(super) h_slab: Span<f64>,
    pub(super) h_io: Span<f64>,
    /// κ_nr's read, beside κ's in `h_io`, and the Fock's energies.
    pub(super) h_kappa: Span<f64>,
    pub(super) h_energy: Span<f64>,
}

/// [`Tenants`] over `space` and its strings `sets`, at the functional `f`;
/// the derivative's runs of [`RUN`] atoms.
///
/// # Errors
/// `Unsupported` past a 32-bit extent; [`directions`]'; [`Pairs::new`]'s,
/// [`SigmaSpans::new`]'s, [`third_derivative::Spans::new`]'s,
/// [`sa_terms::Spans::new`]'s and the three scratches' size queries'.
pub(super) fn layout(
    shared: &Shared,
    space: &Space,
    sets: &(StringSet, StringSet),
    f: &Functional,
) -> Result<Tenants> {
    let dims = &shared.dims;
    let (n, q, a, nc, n_atom) = (
        dims.n_ao,
        dims.eri.n_aux,
        space.n_act,
        space.n_core,
        dims.n_atom,
    );
    let m = n;
    let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    let x = 3 * n_atom;
    if !(fits(q.checked_mul(m * m).and_then(|v| v.checked_mul(x)))
        && fits(m.checked_mul(m * a * a)))
    {
        return Err(Error::unsupported(format!(
            "nevpt2_hessian_response: {x} coordinates of {m} orbitals and {q} aux functions \
             pass a 32-bit extent"
        )));
    }
    let count = Pairs::new(m, nc, a)?.count();
    let dim = sets.0.count() * sets.1.count();
    let orbitals = (m, nc, a);
    let s = RUN;
    let explicit = hessian_explicit::Spans::new(&dims.eri, n_atom, orbitals, 1).with_rotation();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(explicit.gpu0().0);
    let _: Span<u8> = pinned.span(explicit.gpu0().1);
    let at = (&mut device, &mut pinned);
    let strings = StringSpans::new(at.0, at.1, sets, true);
    let sigma = SigmaSpans::new(&mut device, &sets.0, &sets.1)?;
    let integrals = [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(|l| device.span(l));
    let active_space = EriManager::active_space_scratch(&mut device, &dims.eri, (m, a));
    let rdms = [a * a, a.pow(4), rdm::scratch_len(a, dim)].map(|l| device.span(l));
    let matrices = [m * m, m * m, m * m, count].map(|l| device.span(l));
    let fock = device.span(fock::scratch_len(n, m, a));
    let point = [n * m, m * m, q * m * m].map(|l| device.span(l));
    let walk = derivative::Spans::new(
        (&mut device, &mut pinned),
        &dims.eri,
        &sigma,
        orbitals,
        (1, s),
    )
    .with_rotation((&mut device, &mut pinned));
    let op = third_derivative::Spans::new(
        (&mut device, &mut pinned),
        &dims.eri,
        (&sets.0, &sets.1),
        orbitals,
        1,
    )?;
    let connection = exy::Spans::new((&mut device, &mut pinned), &dims.eri, n_atom, orbitals, 1)
        .with_rotation(&mut device);
    let terms = sa_terms::Spans::new(
        (&mut device, &mut pinned),
        &dims.eri,
        orbitals,
        (dim, &WEIGHTS),
        (s, s),
    )?
    .with_lxy((&mut device, &mut pinned), n_atom);
    let run = [3 * s * m * m, 3 * s * m * m, 3 * s * q * m * m].map(|l| device.span(l));
    let stacks =
        [m * m, q * m * m, m * m, m * m, dim, count, dim, count].map(|l| device.span(x * l));
    let chunk = [m * m, q * m * m, m * m].map(|l| device.span(3 * s * l));
    let q_t = device.span(x * x);
    let size = count + dim;
    let columns = [x * size, x * size].map(|l| device.span(l));
    let multipliers = [size, m * m, m * m, q * m * m].map(|l| device.span(l));
    let (tangents, tangents_host) = tangents_scratch(f, dim, 3 * s)?;
    // `sc_product_terms_scratch` holds the more of k and four directions'
    // sets: charged at the chunk's width instead.
    let directions = directions(f, &sigma, x, shared.options::<EriStep>().mem_per_gpu)?;
    let (all, product_host, product_work) = sc_product_terms_scratch(f, &sigma, x, BATCH)?;
    let product = all - (x.max(4) - directions) * sc_product_terms_direction(f, &sigma);
    let (rotation, rotation_host) = rotation_scratch(f, x);
    let work = device.span(tangents.max(product).max(rotation));
    let m1 = device.span(3 * q * q);
    let ao = x * n * n;
    let h_first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
    let h_lxl = pinned.span(x * size);
    let h_work = pinned.span(product_work);
    let h_end = pinned.span(tangents_host.max(product_host).max(rotation_host));
    let h_slab = pinned.span(q * a * m);
    let io = [q * m * m, x * size, x * m * m, x * count, x * dim, x * x];
    let h_io = pinned.span(io.into_iter().max().unwrap_or(0));
    let (h_kappa, h_energy) = (pinned.span(x * m * m), pinned.span(2));
    Ok(Tenants {
        device,
        pinned,
        directions,
        explicit,
        strings,
        sigma,
        integrals,
        active_space,
        rdms,
        matrices,
        fock,
        point,
        walk,
        op,
        connection,
        terms,
        run,
        stacks,
        chunk,
        q_t,
        columns,
        multipliers,
        work,
        m1,
        h_first,
        h_lxl,
        h_work,
        h_end,
        h_slab,
        h_io,
        h_kappa,
        h_energy,
    })
}

/// The head of the pinned end `end`, `len` doubles, up into `dst`'s
/// head; the end handed back once the copy is done.
pub(super) fn up<'l>(
    held: &mut Held<'_>,
    end: PinnedScratch<'l, f64>,
    len: usize,
    dst: &mut impl DeviceSliceMut<f64>,
) -> Result<PinnedScratch<'l, f64>> {
    let stream = held.gpu(GPU0).stream();
    Ok(turn_read!(stream.upload(&mut part_mut(dst, 0, len), end)?)?)
}

/// `src`, `len` doubles of gpu0, down into the head of the pinned end
/// `end`, handed back once the copy is done.
pub(super) fn down<'l>(
    held: &mut Held<'_>,
    end: PinnedScratch<'l, f64>,
    src: &impl DeviceSlice<f64>,
    len: usize,
) -> Result<PinnedScratch<'l, f64>> {
    let stream = held.gpu(GPU0).stream();
    Ok(turn_read!(stream.download(end, &part(src, 0, len))?)?)
}

/// `host` up into `dst`'s head through the pinned end `end`.
pub(super) fn copy_up<'l>(
    held: &mut Held<'_>,
    mut end: PinnedScratch<'l, f64>,
    host: &[f64],
    dst: &mut impl DeviceSliceMut<f64>,
) -> Result<PinnedScratch<'l, f64>> {
    end[..host.len()].copy_from_slice(host);
    up(held, end, host.len(), dst)
}

/// The parts into `parts`, `x × x` blocks in [`PARTS`]' order, `x 3
/// n_atom + y` each, but L_AB's, whose block it hands back: I^x Z against
/// λ^y in both orders and λ^xᵀ Y_y, from the CP columns `lambda`, I^x Z
/// `lxl` and Y = T(·, Λ, Z) `y`, a column of the operator's layout a
/// coordinate each; then the product's and the three rotation terms',
/// each `x × x` column-major.
///
/// [`PARTS`]: super::files::PARTS
pub(super) fn pair<'p>(
    parts: &'p mut [f64],
    (lambda, lxl, y): (&Columns<'_>, &[f64], &[f64]),
    (hvp, rotation): (&[f64], [&[f64]; 3]),
) -> &'p mut [f64] {
    let x = hvp.len().isqrt();
    let size = lxl.len() / x.max(1);
    let mut blocks = parts.chunks_exact_mut(x * x);
    let [z_lxy, z_lx, z_third, product, tau, kappa, koo] =
        std::array::from_fn(|_| blocks.next().unwrap_or_default());
    for i in 0..x {
        for j in 0..x {
            let (lxl_i, lxl_j) = (&lxl[i * size..][..size], &lxl[j * size..][..size]);
            z_lx[i * x + j] = lambda.dot(j, lxl_i) + lambda.dot(i, lxl_j);
            z_third[i * x + j] = lambda.dot(i, &y[j * size..][..size]);
            product[i * x + j] = hvp[i + x * j];
            for (to, from) in [&mut *tau, &mut *kappa, &mut *koo]
                .into_iter()
                .zip(rotation)
            {
                to[i * x + j] = from[i + x * j];
            }
        }
    }
    z_lxy
}
