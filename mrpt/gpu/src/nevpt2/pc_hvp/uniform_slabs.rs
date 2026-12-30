//! Sizes the uniform product's scratch and lends its held sets from the
//! pool.
//!
//! [`uniform_class_hvp`] lends from its caller's [`HeldPool`] what it
//! forms on the host: every root's ẏ and ȳ̇, a slab each, and each fixed
//! walk's held set, U, V, M and M_Δ a slab each (the inject's U the
//! identity), with the leak's `Vᵀ Ū` and U̇ read back beside them, so its
//! uniform walks take [`Pooled`] held sets; at its most two rows slabs
//! and five of the stack's `(n d)²` are lent at once, which
//! [`pc_effective_hamiltonian_uniform_hvp_pool`](super::super::qd_hvp::pc_effective_hamiltonian_uniform_hvp_pool)
//! declares. The base walk's rows are the caller's.

use fb_core::error_handling::Result;

use super::super::pc_adjoint::{Held, HeldPool, Pooled, Report as Lender, uniform_adjoint_scratch};
#[cfg(doc)]
use super::super::sc_hvp::shift;
use super::super::sc_hvp::shifted_lens;
use super::energy::ENTRY;
#[cfg(doc)]
use super::uniform::uniform_class_hvp;
use crate::class::{Batch, Class, shares, sizes, tuples};
use crate::integrals::Counts;

/// Returns the `(device, pinned)` doubles of scratch [`uniform_class_hvp`]
/// takes over `counts` and `roots` states at `batch`, `lwork` as
/// [`uniform_adjoint_scratch`]'s.
///
/// They are every pair's shifted inputs (the first pair's with the five B
/// blocks, the others' without), the product's algebra on the device
/// (seventeen `(roots d)²` and one, d the largest class's basis, nine of
/// them the kept span's rotation's) and [`uniform_adjoint_scratch`]'s,
/// which the fixed walks, the builds of the stack and the multipliers'
/// tiles take in turn; pinned, [`uniform_adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::uniform_adjoint_scratch;
/// use fb_mrpt::nevpt2::pc_hvp::uniform_hvp_scratch;
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (reverse, pinned) = uniform_adjoint_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// let product = uniform_hvp_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// assert!(product.0 > reverse && product.1 == pinned.max(8));
/// ```
///
/// # Errors
/// [`uniform_adjoint_scratch`]'s.
pub fn uniform_hvp_scratch(
    counts: &Counts,
    roots: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let (device, pinned) = uniform_adjoint_scratch(counts, roots, batch, lwork)?;
    let n = counts.act;
    let big = roots * n.pow(3).max(2 * n * n);
    Ok((
        shifted_pairs_len(counts, roots) + uniform_algebra_len(big) + device,
        pinned.max(8),
    ))
}

/// The doubles every pair's shifted inputs take: the first pair's whole
/// [`shift`] layout, the others' its first [`ENTRY`] fields.
pub(super) fn shifted_pairs_len(counts: &Counts, roots: usize) -> usize {
    let lens = shifted_lens(counts);
    lens.iter().sum::<usize>()
        + (roots * roots).saturating_sub(1) * lens[..ENTRY].iter().sum::<usize>()
}

/// The uniform product's algebra at a stack of order `big`: U, Ṡ and Ȧ,
/// their symmetrized copy, Ṡ′ and K̇′, Ṁ and Ṁ_Δ, the kept span's V, E,
/// Θ, Θ′, U̇, `Vᵀ A U` and `Vᵀ Ū` and two tiles, `big²` each, and the one
/// a sum by gemm reads.
pub(super) fn uniform_algebra_len(big: usize) -> usize {
    17 * big * big + 1
}

/// The doubles of a rows slab and of a square slab [`uniform_class_hvp`]
/// lends for `class` over `counts` at `roots` roots, at its most
/// `m = roots · d` kept modes (the module's "What it holds"): every root's
/// rows, ẏ's or ȳ̇'s, and the stack's `(roots d)²`, a held set's U, V, M
/// or M_Δ, the leak's or U̇'s.
pub(in crate::nevpt2) fn uniform_slab_lens(
    class: Class,
    counts: &Counts,
    roots: usize,
) -> (usize, usize) {
    let (d, extent) = sizes(class, counts);
    let big = roots * d;
    (
        roots * shares(class) * tuples(class, counts, extent) * big,
        big * big,
    )
}

/// The rows slabs and the square slabs [`uniform_class_hvp`] holds at
/// once at its most: ẏ and ȳ̇ across the multipliers' tangent, and U̇
/// beside U's tangent's held set.
pub(in crate::nevpt2) const UNIFORM_SLABS: (usize, usize) = (2, 5);

/// `len` zeros, the row or field `what`, lent from `pool`.
pub(super) fn lend(pool: &HeldPool, what: &str, len: usize) -> Result<Pooled> {
    <&HeldPool as Lender>::lend(&pool, what, len)
}

/// A held set's lengths and spectrum before anything is held on it.
pub(super) struct Unheld {
    /// The doubles of U, of V, and of M and M_Δ each.
    pub(super) u: usize,
    pub(super) v: usize,
    pub(super) m: usize,
    /// ω and σ.
    pub(super) lambda: Vec<f64>,
    pub(super) sigma: Vec<f64>,
}

/// A uniform held set on `pool`'s slabs over `counts` at `roots` roots.
///
/// U, V, and M and M_Δ each are zero at `of`'s lengths, ω and σ `of`'s,
/// and every bar zero.
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital energies' and H̄′'s zero bars, n_core, n_virt and n² doubles"
)]
pub(super) fn lent(
    pool: &HeldPool,
    of: Unheld,
    counts: &Counts,
    roots: usize,
) -> Result<Held<Pooled>> {
    Ok(Held {
        u: lend(pool, "a held set's U", of.u)?,
        lambda: of.lambda,
        v: lend(pool, "a held set's V", of.v)?,
        sigma: of.sigma,
        m: lend(pool, "a held set's M", of.m)?,
        m_delta: lend(pool, "a held set's M_Δ", of.m)?,
        core_bar: vec![0.0; counts.core],
        virt_bar: vec![0.0; counts.virt],
        h_frame: vec![0.0; roots * roots],
        ..Held::empty()
    })
}
