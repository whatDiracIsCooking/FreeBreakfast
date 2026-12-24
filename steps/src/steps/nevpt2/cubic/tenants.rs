//! `nevpt2_cubic_response`'s scratch on gpu0 ([`layout`]), in a module of
//! its own beside the step, as the Hessian's: its own tenants from the
//! region's start (a spare sigma, the first derivatives' host ends and M¹,
//! the derivative's walk and a run's integrals, the coordinates' (h^A,
//! τ^A, W^A), the kept stacks ḣ, Ḃ and ċ, z^c, a chunk's products, the
//! operator along (Z, z) and its λ, the block solve, one scratch the
//! product, Z's share and the solve take in turn, and the host ends), then
//! `nevpt2_response`'s point past them
//! ([`layout_past`](crate::steps::nevpt2::response::tenants::layout_past)).

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span, widest};
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::cubic_response::solve::solve_scratch;
use fb_mcscf::nevpt2::cubic_response::z_share::z_share_scratch;
use fb_mcscf::nevpt2::hessian_product::{product_len, sc_hessian_product_scratch};
use fb_mcscf::nevpt2::sc::Batch;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::BlockSpans;
use fb_mcscf::{derivative, third_derivative};

use crate::DEFAULT_MEM_PER_GPU;
use crate::bus::Shared;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::response::tenants::{self as point, layout_past};
use crate::steps::selection::Space;

/// The class walks' batch: the widest the product's scratch holds.
pub(super) const BATCH: Batch = Batch::Budget;

/// The step's tenants on gpu0 and their host ends, past which
/// `nevpt2_response`'s point lies (`point`, its layouts the region's).
pub(super) struct Tenants {
    pub(super) point: point::Tenants,
    /// The coordinates a chunk of the first-order product takes.
    pub(super) width: usize,
    /// The product's, Z's share's and the solve's, in turn.
    pub(super) sigma: SigmaSpans,
    /// M¹ on gpu0.
    pub(super) m1: Span<f64>,
    /// Qᵀ on gpu0, `3 n_atom × k` column-major.
    pub(super) q_t: Span<f64>,
    pub(super) walk: derivative::Spans,
    /// An atom's Cartesian h^x, τ^x and W^x.
    pub(super) run: [Span<f64>; 3],
    /// The coordinates' h^A, τ^A and W^A.
    pub(super) integrals: [Span<f64>; 3],
    /// The kept ḣ, Ḃ and ċ, every coordinate's.
    pub(super) stacks: [Span<f64>; 3],
    pub(super) zc: Span<f64>,
    /// A chunk's products, `product_len` a coordinate.
    pub(super) products: Span<f64>,
    pub(super) op: third_derivative::Spans,
    /// (Z, z), the operator's column.
    pub(super) lambda: Span<f64>,
    pub(super) block: BlockSpans,
    pub(super) work: Span<f64>,
    /// M¹, S^x, h^x and V^x on the host, every Cartesian's.
    pub(super) h_first: [Span<f64>; 4],
    /// The calls' host end.
    pub(super) h_end: Span<f64>,
    /// The copies' host end.
    pub(super) h_io: Span<f64>,
    /// The product's and the solve's host work, doubles.
    pub(super) host_work: usize,
}

/// [`Tenants`] over `space` and its strings `sets` at the functional `f`,
/// for `k` coordinates, `lwork` syevd's work at an order on gpu0 (the
/// point's).
///
/// # Errors
/// `Unsupported` past a 32-bit extent, or where not one coordinate's
/// product fits `[eri] mem_per_gpu` (unset, [`DEFAULT_MEM_PER_GPU`]);
/// [`Pairs::new`]'s, [`SigmaSpans::new`]'s, the scratch queries' and
/// [`layout_past`]'s.
pub(super) fn layout(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    (f, k): (&Functional, usize),
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let dims = &shared.dims;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let (m, x) = (n, 3 * dims.n_atom);
    let (m2, qm2) = (m * m, q * m * m);
    let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    if !fits(q.checked_mul(m2)) {
        return Err(Error::unsupported(format!(
            "nevpt2_cubic_response: {m} orbitals and {q} aux functions pass a 32-bit extent"
        )));
    }
    let orbitals = (m, nc, a);
    let count = Pairs::new(m, nc, a)?.count();
    let dim = sets.0.count() * sets.1.count();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let sigma = SigmaSpans::new(&mut device, &sets.0, &sets.1)?;
    let room = shared.options::<EriStep>().mem_per_gpu;
    let room = room.unwrap_or(DEFAULT_MEM_PER_GPU);
    let product = |w: usize| sc_hessian_product_scratch(f, &sigma, w, BATCH);
    #[allow(
        clippy::disallowed_methods,
        reason = "a few widths, at most k, on the host"
    )]
    let widths: Vec<usize> = (1..=k.max(1)).collect();
    let width = widest(&widths, (room, room), |w| {
        let len = w * product_len(f, dim);
        (product(w)).map_or((usize::MAX, usize::MAX), |(d, p, _)| (8 * (d + len), 8 * p))
    })
    .ok_or_else(|| {
        Error::unsupported(format!(
            "nevpt2_cubic_response: one coordinate's SC product passes [eri] mem_per_gpu, \
             {room} B; raise it"
        ))
    })?;
    let (own, product_host, product_work) = product(width)?;
    let (share, share_host) = z_share_scratch(&sigma, orbitals, k)?;
    let (solve, solve_host, solve_work) = solve_scratch(f, &sigma);
    let m1 = device.span(3 * q * q);
    let q_t = device.span(x * k);
    let walk = derivative::Spans::new(
        (&mut device, &mut pinned),
        &dims.eri,
        &sigma,
        orbitals,
        (1, 1),
    );
    let run = [3 * m2, 3 * m2, 3 * qm2].map(|l| device.span(l));
    let integrals = [m2, m2, qm2].map(|l| device.span(k * l));
    let stacks = [m2, qm2, dim].map(|l| device.span(k * l));
    let zc = device.span(m2);
    let products = device.span(width * product_len(f, dim));
    let op = third_derivative::Spans::new(
        (&mut device, &mut pinned),
        &dims.eri,
        (&sets.0, &sets.1),
        orbitals,
        1,
    )?;
    let lambda = device.span(count + dim);
    let block = BlockSpans::new(&mut device, &mut pinned, (count, 1, dim), 1);
    let work = device.span(own.max(share).max(solve));
    let ao = x * n * n;
    let h_first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
    let ends = [product_host, share_host, solve_host, m2.max(dim)];
    let h_end = pinned.span(ends.into_iter().max().unwrap_or(0));
    let io = [k * qm2, x * k, count + dim, m2];
    let h_io = pinned.span(io.into_iter().max().unwrap_or(0));
    let point = layout_past(shared, space, sets, false, lwork, (device, pinned))?;
    Ok(Tenants {
        point,
        width,
        sigma,
        m1,
        q_t,
        walk,
        run,
        integrals,
        stacks,
        zc,
        products,
        op,
        lambda,
        block,
        work,
        h_first,
        h_end,
        h_io,
        host_work: product_work.max(solve_work),
    })
}
