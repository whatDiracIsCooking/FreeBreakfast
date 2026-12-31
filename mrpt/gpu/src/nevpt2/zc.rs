//! Computes the inactive multipliers z^c of a correlation energy's
//! Lagrangian and the term Φ = ⟨z^c, f⟩ they add, with its adjoints
//! (`docs/nevpt2_gradient.md`, "The inactive multipliers z^c").
//!
//! It is the port of `cpp-final:src/nevpt2/gradient/zc.cpp` and its
//! README's "The inactive multipliers z^c". [`multipliers`] is one
//! division a pair from A and ε; [`adjoint`] is Φ over the generalized
//! Fock at γ_SA and its adjoints, added onto a correlation energy's.
//!
//! # The multipliers
//!
//! SC- and PC-NEVPT2 are not invariant to a core–core or virtual–virtual
//! rotation, so the Lagrangian carries the pseudocanonical conditions
//! f_pq = 0 there, L = E + ⟨z, f⟩, f the generalized Fock over D = 2 on the
//! core's diagonal and γ_SA = Σ_r w_r γ_r on the active block. Along
//! κ_pq = −κ_qp = t, p > q in one inactive space, f_pq and f_qp each move by
//! t (ε_p − ε_q) where f is diagonal, and nothing else f reads moves at
//! first order (D is fixed in the MO indices, and the core's and the
//! virtuals' densities are invariant), so stationarity,
//! A_pq + 2 z_pq (ε_p − ε_q) = 0, is
//!
//! ```text
//! z_pq = z_qp = −A_pq / (2 (ε_p − ε_q))       p ≠ q, both core or both virtual
//! ```
//!
//! ⟨z, f⟩ the full Frobenius sum, A = X − Xᵀ with dE = Σ_{p>q} κ_pq A_pq
//! along C exp(κ), as [`super::adjoint::orbital_source`] gives it. It takes
//! A and ε and nothing else, so it is SC's, PC's and QD's alike. The core
//! is the whole core, a frozen one's included: the orbitals are canonical
//! over it whole, so a frozen core changes nothing here.
//!
//! **The degenerate-pair rule**, under a gap of 1e-6 Eh:
//!
//! - |A_pq| above 1e-8: refused, `Numerical`, naming both orbitals, the
//!   gap and |A|. SC's z grows as the inverse gap there, with no limit.
//! - |A_pq| at or under A's rounding bound, n_mo² unit roundoffs of A's
//!   largest element: z = 0. A pair across irreps, or at a symmetric point,
//!   where A carries no ratio.
//! - Otherwise the division, PC's limit −K_pq / 2 where A_pq =
//!   (ε_p − ε_q) K_pq; and 0, as the C++ tree's, on the corner where the
//!   quotient passes 1e-8 / (2 · 1e-6), the largest the floor's boundary
//!   admits (the degenerate pairs of
//!   `cpp-final:src/nevpt2/gradient/README.md`), which also keeps an
//!   exactly zero gap from dividing.
//!
//! # Φ's adjoints
//!
//! At fixed z, with g_L = Σ B^L_rs D_rs and w_L = Σ B^L_pq z_pq, B in the
//! MO basis whole (z spans the virtual block, which nothing else reads off
//! its diagonal):
//!
//! ```text
//! f    = h + Σ_L g_L B^L − ½ Σ_L B^L D B^L
//! Φ    = ⟨z, f⟩
//! h̄^Φ  = z          Λ^Φ_L = z g_L + D w_L − ½ (z B^L D + D B^L z)
//! 𝒲    = ∂Φ/∂γ = Σ_L w_L B^L_aa − ½ Σ_L (B^L z B^L)_aa
//! y^c_r = w_r Σ_tu (𝒲 + 𝒲ᵀ)_tu E_tu c_r
//! ```
//!
//! [`adjoint`] adds h̄^Φ, Λ^Φ and y^c onto the caller's, field by field, so
//! after [`super::adjoint::sc_adjoint`] or [`super::qd_adjoint::qd_adjoint`]
//! one [`super::adjoint::orbital_source`] over the sums gives X and A of
//! E + Φ (`docs/nevpt2_gradient.md`, "The reverse pass and the orbital
//! source term"). Each left product D B^L and z B^L is one strided-batched
//! gemm over the slow index, B^L's `(L, r)` rows a packed `n_aux n_mo`
//! block, and every sum over `(L, r)` one gemm with B read as an
//! `(n_aux n_mo) × n_mo` matrix by its symmetry in the pair. Each γ_r is
//! `Sigma::rdm1` of its root, summed on the host at its weight, and y^c one
//! `Sigma::apply` over the one-body operator 𝒲 + 𝒲ᵀ with no two-electron
//! part, batched over the roots, each column then added at w_r: spin-free,
//! so each y^c_r is in c_r's spin and symmetry sector.
//!
//! **y^c is raw**, as the energy's y is: the derivative of Φ as a function
//! of unnormalized vectors, not projected (⟨c_r, y^c_r⟩ = 2 w_r ⟨𝒲, γ_r⟩).
//! One root is weight 1, the same operations.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::max_abs;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::adjoint::Functional;

mod batched;
mod seed;

pub use batched::{adjoint_batched, adjoint_batched_scratch};
pub use seed::add_seed_source;

/// Below this gap (Eh) a core or virtual pair is near-degenerate, and its
/// z is divided only where A resolves it. The demo's `PC_GAP_FLOOR`.
pub(super) const GAP_FLOOR: f64 = 1e-6;
/// Past this |A_pq| a near-degenerate pair is refused: SC's 1/gap growth,
/// not PC's limit. The demo's `PC_ZERO_TOL`.
pub(super) const ZERO_SOURCE: f64 = 1e-8;

/// What [`multipliers`] reports beside z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Multipliers {
    /// The largest |z_pq| written.
    pub max_z: f64,
    /// The smallest |ε_p − ε_q| over every inactive pair, the degenerate
    /// ones' included; infinite with no pair.
    pub min_gap: f64,
}

/// Writes the multipliers z^c into `z` from `a`, A over every orbital, and
/// `epsilon`, the orbital energies, at `f`'s shape.
///
/// `z` is `n_mo²`, symmetric, zero off the core–core and the
/// virtual–virtual pairs and on the diagonal; `a` is `n_mo²` column-major
/// with A_pq at `p + n_mo q` as [`super::adjoint::orbital_source`] leaves
/// it; `epsilon` is `n_mo`, the active ones not read. It is the module's
/// division and its degenerate-pair rule over the whole core, the frozen
/// orbitals the first, and the virtuals.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::zc::multipliers;
///
/// // Two core orbitals, one active, no virtual.
/// let f = Functional { counts: Counts { aux: 1, core: 2, act: 1, virt: 0 }, frozen: 0, electrons: 2, tile_bytes: TILE_BYTES };
/// let mut a = [0.0; 9];
/// (a[1], a[3]) = (0.3, -0.3); // A_10 = −A_01
/// let mut z = [0.0; 9];
/// let got = multipliers(&f, &a, &[-1.0, -0.5, 0.0], &mut z).unwrap();
/// assert_eq!(z[1], -0.3 / (2.0 * 0.5));
/// assert_eq!(z[3], z[1]);
/// assert_eq!((got.max_z, got.min_gap), (0.3, 0.5));
/// ```
///
/// # Errors
/// `Numerical` for a pair under the gap floor whose |A_pq| passes 1e-8,
/// naming both orbitals, the gap and |A_pq|.
#[debug_requires(
    eq!(a.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "A and z are n_mo²"
)]
#[debug_requires(eq!(epsilon.len(), f.n_mo()), "an energy an orbital")]
pub fn multipliers(
    f: &Functional,
    a: &[f64],
    epsilon: &[f64],
    z: &mut [f64],
) -> Result<Multipliers> {
    let m = f.n_mo();
    let core = f.frozen + f.counts.core;
    let v0 = core + f.counts.act;
    let a_max = max_abs(a);
    // A's rounding bound: n_mo² unit roundoffs of its largest element.
    let resolution = (m * m) as f64 * (f64::EPSILON / 2.0) * a_max;
    z.fill(0.0);
    let mut out = Multipliers {
        max_z: 0.0,
        min_gap: f64::INFINITY,
    };
    for (first, last) in [(0, core), (v0, m)] {
        for p in first..last {
            for q in first..p {
                let gap = epsilon[p] - epsilon[q];
                let a_pq = a[p + m * q];
                out.min_gap = out.min_gap.min(gap.abs());
                if gap.abs() < GAP_FLOOR {
                    if a_pq.abs() > ZERO_SOURCE {
                        return Err(Error::numerical(format!(
                            "nevpt2 z^c: orbitals {p} and {q} are {:.2e} Eh apart (floor \
                             {GAP_FLOOR:e}) but |A_pq| is {:.2e} (past {ZERO_SOURCE:e}): their \
                             z^c is not determined by the state, and dividing through would \
                             manufacture one",
                            gap.abs(),
                            a_pq.abs()
                        )));
                    }
                    // Unresolved, or a quotient past the floor's largest: 0.
                    if a_pq.abs() <= resolution || a_pq.abs() * GAP_FLOOR > ZERO_SOURCE * gap.abs()
                    {
                        continue;
                    }
                }
                let value = -a_pq / (2.0 * gap);
                z[p + m * q] = value;
                z[q + m * p] = value;
                out.max_z = out.max_z.max(value.abs());
            }
        }
    }
    Ok(out)
}

/// Returns the `(device, host end, host work)` doubles [`adjoint`] takes
/// at `f`'s shape over `roots` vectors of the sigma `sigma` lays out, in
/// its full layout.
///
/// On gpu0 D, g, w, f, 𝒲 and Φ, then the most of each root's γ beside the
/// sigma's scratch, the two `n_aux n_mo²` products, and y^c beside the
/// sigma's scratch; the host end the γs coming down, D going up, 𝒲 and Φ
/// coming down and the sigma's staging; and the host work γ_SA, then 𝒲 +
/// 𝒲ᵀ and the operator's zero two-electron part.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::zc::adjoint_scratch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 1, electrons: 4, tile_bytes: TILE_BYTES };
/// let (device, host, work) = adjoint_scratch(&f, 3, &sigma);
/// assert!(device >= 2 * 10 * 12 * 12);
/// assert!(host >= 12 * 12 && host >= sigma.staging_len());
/// assert_eq!(work, 16 + 256);
/// ```
#[must_use]
pub fn adjoint_scratch(f: &Functional, roots: usize, sigma: &SigmaSpans) -> (usize, usize, usize) {
    lens(
        f,
        roots,
        (
            sigma.dim(CiLayout::Full),
            sigma.scratch_len(CiLayout::Full),
            sigma.staging_len(),
        ),
    )
}

/// [`adjoint_scratch`]'s, over the sigma's dimension, scratch and staging.
pub(super) fn lens(
    f: &Functional,
    roots: usize,
    (n_det, work, staging): (usize, usize, usize),
) -> (usize, usize, usize) {
    let (m, a, q) = (f.n_mo(), f.counts.act, f.counts.aux);
    let held = 2 * m * m + 2 * q + a * a + 1;
    let phases = (a * a * roots + work)
        .max(2 * q * m * m)
        .max(n_det * roots + work);
    let host = (a * a * roots).max(m * m).max(a * a + 1).max(staging);
    (held + phases, host, a * a + a.pow(4))
}

/// Returns Φ = ⟨z, f⟩ of the module's "Φ's adjoints", adds its adjoints
/// onto the caller's and writes 𝒲 into `w_act`.
///
/// The adjoints are `h_bar` (`n_mo²`) += z, `lambda` (`n_aux n_mo²` in
/// B_MO's `[p][q][Q]` layout) += Λ^Φ, exactly symmetric in the pair where
/// it was, and `y` (the vectors' layout) += y^c, raw; and 𝒲 (`n_act²`,
/// symmetric, `𝒲_tu` at `t + n_act u`) written into `w_act`. `h_mo` is h
/// (`n_mo²`) and `b_mo` B_MO over every orbital, `z` the multipliers
/// ([`multipliers`]'), the roots `vectors`, `weights.len()` side by side
/// in the sigma's full layout at those weights; one root is weight 1.
/// Everything is on gpu0, enqueued on `gpu`'s stream; the sigma's
/// integrals are left the one-body operator 𝒲 + 𝒲ᵀ's. Three reads: the γs,
/// 𝒲 and Φ, and the sigma's staging's upload, each through the host end;
/// `work` is host scratch, `scratch` device, each at least
/// [`adjoint_scratch`]'s.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch, a host end
/// or a host work under [`adjoint_scratch`]'s, or an extent past the BLAS's
/// 32-bit dispatch; an enqueue's, a read's, the sigma's or a BLAS call's
/// failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo())
        && eq!(z.len(), f.n_mo() * f.n_mo())
        && eq!(h_bar.len(), f.n_mo() * f.n_mo()),
    "h, z and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo())
        && eq!(lambda.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(le!(1, f.counts.act), "an active orbital")]
#[debug_requires(eq!(w_act.len(), f.counts.act * f.counts.act), "𝒲 is n_act²")]
#[debug_requires(
    !weights.is_empty() && weights.iter().all(|w| *w >= 0.0)
        && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
    "the weights are an average: non-negative, summing to 1"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * sigma.dim(CiLayout::Full)) && eq!(y.len(), vectors.len()),
    "a vector a weight, and y the vectors'"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the integrals, the sigma, the roots, z, the four adjoints and the three scratches"
)]
#[track_caller]
pub fn adjoint<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    z: Part<'_, f64>,
    (h_bar, lambda, y, w_act): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<f64> {
    let roots = weights.len();
    let n_det = sigma.dim(CiLayout::Full);
    let sigma_work = sigma.scratch_len(CiLayout::Full);
    let (need, pinned, host_work) = lens(f, roots, (n_det, sigma_work, sigma.staging_len()));
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || room < pinned || work.len() < host_work {
        return Err(Error::config(format!(
            "nevpt2 z^c adjoint: the scratch is {} doubles, the host end {room} and the host \
             work {}, under the {need}, {pinned} and {host_work} it takes",
            scratch.len(),
            work.len()
        )));
    }
    let e = Extents::new(f, roots, n_det)?;
    let qmi = blas("n_aux n_mo", e.q * e.m)?;
    let (mm, aa) = (e.m * e.m, e.a * e.a);

    let (d, mut rest) = split_at_mut(scratch, mm);
    let (g, mut rest) = split_at_mut(&mut rest, e.q);
    let (w, mut rest) = split_at_mut(&mut rest, e.q);
    let (fock, mut rest) = split_at_mut(&mut rest, mm);
    let (w_phi, mut rest) = split_at_mut(&mut rest, aa + 1);
    let mut held = Held {
        d,
        g,
        w,
        fock,
        w_phi,
    };
    let set = Roots {
        alpha: strings.0,
        beta: strings.1,
        weights,
        vectors,
    };
    let mut host = Host { end: host, work };
    let b = Whole { h_mo, b_mo, z, qmi };

    density(gpu, sigma, &e, &set, &mut host, &mut held.d, &mut rest)?;
    {
        let (mut left, mut prod) = split_at_mut(&mut rest, e.q * mm);
        let mut prod = part_mut(&mut prod, 0, e.q * mm);
        fock_and_phi(gpu, &e, &b, &mut held, &mut left)?;
        lambda_phi(gpu, &e, &b, &held, &mut left, &mut prod, lambda)?;
        w_active(gpu, &e, &b, &mut held, &mut left, w_act)?;
    }
    let phi = operator(gpu, sigma, &e, &mut host, &held.w_phi)?;
    y_c(gpu, sigma, &e, &set, &mut rest, y)?;
    let square = Block::whole(&[e.m, e.m]);
    permute(gpu, 1.0, (&b.z, &square), 1.0, (h_bar, &square))?;
    Ok(phi)
}

/// Returns `extent` as the BLAS's 32-bit one, refused as a configuration's.
///
/// Not `blas_extent`, whose refusal is `Unsupported`.
#[track_caller]
fn blas(what: &str, extent: usize) -> Result<i32> {
    i32::try_from(extent).map_err(|_| {
        Error::config(format!(
            "nevpt2 z^c adjoint: {what} of {extent} is past the BLAS's 32-bit dispatch"
        ))
    })
}

/// One call's extents, as counts and as the BLAS's 32-bit ones.
#[derive(Clone, Copy)]
struct Extents {
    /// `n_mo`.
    m: usize,
    /// The whole core's orbitals, the frozen ones included.
    nc: usize,
    /// `n_act`.
    a: usize,
    /// `n_aux`.
    q: usize,
    /// The roots averaged over.
    roots: usize,
    /// A vector's length, the sigma's full layout's.
    n_det: usize,
    /// `n_mo` for the BLAS.
    mi: i32,
    /// `n_mo²` for the BLAS.
    mmi: i32,
    /// `n_aux` for the BLAS.
    qi: i32,
    /// `n_act` for the BLAS.
    ai: i32,
}

impl Extents {
    /// Returns `f`'s extents over `roots` vectors of `n_det` each.
    #[track_caller]
    fn new(f: &Functional, roots: usize, n_det: usize) -> Result<Self> {
        let (m, a, q) = (f.n_mo(), f.counts.act, f.counts.aux);
        Ok(Self {
            m,
            nc: f.frozen + f.counts.core,
            a,
            q,
            roots,
            n_det,
            mi: blas("n_mo", m)?,
            mmi: blas("n_mo²", m * m)?,
            qi: blas("n_aux", q)?,
            ai: blas("n_act", a)?,
        })
    }
}

/// The scratch a call holds from its first enqueue to its last read.
struct Held<'a> {
    /// D, `n_mo²`.
    d: PartMut<'a, f64>,
    /// g = B vec(D), `n_aux`.
    g: PartMut<'a, f64>,
    /// w = B vec(z), `n_aux`.
    w: PartMut<'a, f64>,
    /// f, `n_mo²`.
    fock: PartMut<'a, f64>,
    /// 𝒲 then Φ, `n_act² + 1`.
    w_phi: PartMut<'a, f64>,
}

/// The roots a call averages over: the sigma's string sets, the weights
/// and the vectors side by side.
struct Roots<'a> {
    /// The alpha strings.
    alpha: &'a DeviceStringSet<'a>,
    /// The beta strings.
    beta: &'a DeviceStringSet<'a>,
    /// A weight a root.
    weights: &'a [f64],
    /// The vectors, in the sigma's full layout.
    vectors: Part<'a, f64>,
}

/// The caller's host scratch: the pinned end the reads go through and the
/// pageable work.
struct Host<'a, H> {
    /// The host end, home between reads.
    end: &'a mut Option<H>,
    /// γ_SA, then 𝒲 + 𝒲ᵀ and the operator's zero two-electron part.
    work: &'a mut [f64],
}

/// The integrals [`adjoint`] reads whole on gpu0, and z.
struct Whole<'a> {
    /// h, `n_mo²`.
    h_mo: Part<'a, f64>,
    /// B_MO, `[p][q][Q]`.
    b_mo: Part<'a, f64>,
    /// The multipliers, `n_mo²`.
    z: Part<'a, f64>,
    /// `n_aux n_mo` for the BLAS.
    qmi: i32,
}

/// Writes D into `d`: each root's γ down, γ_SA on the host, symmetrized,
/// and D up.
///
/// `rest` holds the γs beside the sigma's scratch.
#[track_caller]
fn density<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    sigma: &Sigma<'_>,
    e: &Extents,
    set: &Roots<'_>,
    host: &mut Host<'_, H>,
    d: &mut PartMut<'_, f64>,
    rest: &mut PartMut<'_, f64>,
) -> Result<()> {
    let (m, nc, a, roots, n_det) = (e.m, e.nc, e.a, e.roots, e.n_det);
    let (mm, aa) = (m * m, a * a);
    let stream = gpu.stream();
    let (mut gammas, mut sigma_scratch) = split_at_mut(rest, aa * roots);
    for r in 0..roots {
        sigma.rdm1(
            gpu,
            set.alpha,
            set.beta,
            CiLayout::Full,
            &part(&set.vectors, r * n_det, n_det),
            &mut part_mut(&mut gammas, r * aa, aa),
            &mut sigma_scratch,
        )?;
    }
    let end = fb_mcscf::home(host.end, "nevpt2 z^c adjoint's");
    let mut end = turn_read!(stream.download(end, &part(&gammas, 0, aa * roots))?)?;
    let gamma = &mut host.work[..aa];
    gamma.fill(0.0);
    for (r, &weight) in set.weights.iter().enumerate() {
        for (k, g) in gamma.iter_mut().enumerate() {
            *g += weight * end[r * aa + k];
        }
    }
    let dens = &mut end[..mm];
    dens.fill(0.0);
    for i in 0..nc {
        dens[i * (m + 1)] = 2.0;
    }
    for t in 0..a {
        for u in 0..a {
            dens[(nc + t) + m * (nc + u)] = 0.5 * (gamma[t * a + u] + gamma[u * a + t]);
        }
    }
    *host.end = Some(turn_read!(stream.upload(d, end)?)?);
    Ok(())
}

/// Forms g, w and f from B whole, D B^L into `left`, and Φ = ⟨z, f⟩ after
/// 𝒲 in its read.
#[track_caller]
fn fock_and_phi(
    gpu: &GpuResources,
    e: &Extents,
    b: &Whole<'_>,
    held: &mut Held<'_>,
    left: &mut PartMut<'_, f64>,
) -> Result<()> {
    let (mi, mmi, qi, qmi) = (e.mi, e.mmi, e.qi, b.qmi);
    let stride = i64::from(qmi);
    let (b_mo, z) = (&b.b_mo, &b.z);
    // g = B vec(D) and w = B vec(z), B an n_aux × n_mo² matrix.
    gpu.gemv(OP_N, qi, mmi, 1.0, b_mo, qi, &held.d, 0.0, &mut held.g)?;
    gpu.gemv(OP_N, qi, mmi, 1.0, b_mo, qi, z, 0.0, &mut held.w)?;

    // (L, r, p) = Σ_s B_L,sp M_sr = (M B_L)_rp for a symmetric M: per p,
    // the n_aux × n_mo block of B times M, one strided-batched gemm.
    // f = h + Σ_L g_L B_L − ½ Σ_{L,r} B_L,rp (D B_L)_rq.
    gpu.gemm_strided_batched(
        OP_N, OP_N, qi, mi, mi, 1.0, b_mo, qi, stride, &held.d, mi, 0, 0.0, left, qi, stride, mi,
    )?;
    gpu.stream().copy_device(&mut held.fock, &b.h_mo)?;
    gpu.gemv(OP_T, qi, mmi, 1.0, b_mo, qi, &held.g, 1.0, &mut held.fock)?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        qmi,
        -0.5,
        b_mo,
        qmi,
        &*left,
        qmi,
        1.0,
        &mut held.fock,
        mi,
    )?;
    // Φ = ⟨z, f⟩, after 𝒲 in its read.
    gpu.gemv(
        OP_T,
        mmi,
        1,
        1.0,
        z,
        mmi,
        &held.fock,
        0.0,
        &mut part_mut(&mut held.w_phi, e.a * e.a, 1),
    )?;
    Ok(())
}

/// Adds Λ^Φ = g zᵀ + w Dᵀ − ½ S onto `lambda`, S = (D B^L z) + its
/// transpose per L, from D B^L in `left`.
#[track_caller]
fn lambda_phi(
    gpu: &GpuResources,
    e: &Extents,
    b: &Whole<'_>,
    held: &Held<'_>,
    left: &mut PartMut<'_, f64>,
    prod: &mut PartMut<'_, f64>,
    lambda: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let (m, q, mi, mmi, qi, qmi) = (e.m, e.q, e.mi, e.mmi, e.qi, b.qmi);
    let z = &b.z;
    // Λ += g zᵀ + w Dᵀ, rank one each over (L, pq).
    gpu.gemm(
        OP_N, OP_T, qi, mmi, 1, 1.0, &held.g, qi, z, mmi, 1.0, lambda, qi,
    )?;
    gpu.gemm(
        OP_N, OP_T, qi, mmi, 1, 1.0, &held.w, qi, &held.d, mmi, 1.0, lambda, qi,
    )?;
    // (D B_L z)_rq into prod; S = prod + prodᵀ per L into left, exactly
    // symmetric, and Λ −= ½ S.
    gpu.gemm(
        OP_N, OP_N, qmi, mi, mi, 1.0, &*left, qmi, z, mi, 0.0, prod, qmi,
    )?;
    let whole = Block::whole(&[m, m, q]);
    permute(gpu, 1.0, (&*prod, &whole), 0.0, (&mut *left, &whole))?;
    permute(
        gpu,
        1.0,
        (&*prod, &whole.permuted(&[1, 0, 2])),
        1.0,
        (&mut *left, &whole),
    )?;
    permute(gpu, -0.5, (&*left, &whole), 1.0, (lambda, &whole))?;
    Ok(())
}

/// Writes 𝒲 = Σ_L w_L B_L,aa − ½ Σ_{L,r} B_L,rt (z B_L)_ru, the active
/// columns, into the scratch's and into `w_act`.
///
/// `left` is left z B^L.
#[track_caller]
fn w_active(
    gpu: &GpuResources,
    e: &Extents,
    b: &Whole<'_>,
    held: &mut Held<'_>,
    left: &mut PartMut<'_, f64>,
    w_act: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let (m, nc, a, q) = (e.m, e.nc, e.a, e.q);
    let (mi, qi, ai, qmi) = (e.mi, e.qi, e.ai, b.qmi);
    let (qm, aa, stride) = (q * m, a * a, i64::from(qmi));
    let (b_mo, z) = (&b.b_mo, &b.z);
    // The first per u, A_u the n_aux × n_act block of column n_core + u.
    gpu.gemm_strided_batched(
        OP_N, OP_N, qi, mi, mi, 1.0, b_mo, qi, stride, z, mi, 0, 0.0, left, qi, stride, mi,
    )?;
    let mut w_aa = part_mut(&mut held.w_phi, 0, aa);
    gpu.gemm(
        OP_T,
        OP_N,
        ai,
        ai,
        qmi,
        -0.5,
        &part(b_mo, qm * nc, qm * a),
        qmi,
        &part(&*left, qm * nc, qm * a),
        qmi,
        0.0,
        &mut w_aa,
        ai,
    )?;
    let at = q * (nc + m * nc);
    gpu.gemm_strided_batched(
        OP_T,
        OP_N,
        ai,
        1,
        qi,
        1.0,
        &part(b_mo, at, b_mo.len() - at),
        qi,
        stride,
        &held.w,
        qi,
        0,
        1.0,
        &mut w_aa,
        ai,
        i64::from(ai),
        ai,
    )?;
    gpu.stream().copy_device(w_act, &w_aa)?;
    Ok(())
}

/// Returns Φ: 𝒲 and Φ down, and 𝒲 + 𝒲ᵀ, row-major, set as the sigma's
/// one-body operator.
#[track_caller]
fn operator<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    sigma: &mut Sigma<'_>,
    e: &Extents,
    host: &mut Host<'_, H>,
    w_phi: &PartMut<'_, f64>,
) -> Result<f64> {
    let a = e.a;
    let aa = a * a;
    let stream = gpu.stream();
    let end = fb_mcscf::home(host.end, "nevpt2 z^c adjoint's");
    let end = turn_read!(stream.download(end, w_phi)?)?;
    let phi = end[aa];
    let (operator, eri) = host.work[..aa + a.pow(4)].split_at_mut(aa);
    for t in 0..a {
        for u in 0..a {
            operator[t * a + u] = end[t + a * u] + end[u + a * t];
        }
    }
    eri.fill(0.0);
    *host.end = Some(turn_read!(
        sigma.set_integrals(stream, 0.0, operator, eri, end)?
    )?);
    Ok(phi)
}

/// Adds y^c onto `y`: one sigma of the roots, each column added at its
/// weight.
///
/// `rest` holds y^c beside the sigma's scratch.
#[track_caller]
fn y_c(
    gpu: &GpuResources,
    sigma: &Sigma<'_>,
    e: &Extents,
    set: &Roots<'_>,
    rest: &mut PartMut<'_, f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let n_det = e.n_det;
    let (mut y_c, mut sigma_scratch) = split_at_mut(rest, n_det * e.roots);
    sigma.apply(
        gpu,
        set.alpha,
        set.beta,
        CiLayout::Full,
        &set.vectors,
        &mut y_c,
        &mut sigma_scratch,
    )?;
    let one = Block::whole(&[n_det]);
    for (r, &weight) in set.weights.iter().enumerate() {
        permute(
            gpu,
            weight,
            (&part(&y_c, r * n_det, n_det), &one),
            1.0,
            (&mut part_mut(y, r * n_det, n_det), &one),
        )?;
    }
    Ok(())
}
