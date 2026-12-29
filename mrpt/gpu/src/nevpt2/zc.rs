//! The inactive multipliers z^c of a correlation energy's Lagrangian and
//! the term Φ = ⟨z^c, f⟩ they add, with its adjoints
//! (`docs/nevpt2_gradient.md`, "The inactive multipliers z^c"): the port of
//! `cpp-final:src/nevpt2/gradient/zc.cpp` and its README's "The inactive
//! multipliers z^c". [`multipliers`] is one division a pair from A and ε;
//! [`adjoint`] is Φ over the generalized Fock at γ_SA and its adjoints,
//! added onto a correlation energy's.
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
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{BMo, BPieces, BRead, Functional, LambdaAt, LambdaMo, rows};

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

/// z^c into `z` (`n_mo²`, symmetric, zero off the core–core and the
/// virtual–virtual pairs and on the diagonal) from `a`, A over every
/// orbital, `n_mo²` column-major with A_pq at `p + n_mo q` as
/// [`super::adjoint::orbital_source`] leaves it, and `epsilon`, the
/// orbital energies (`n_mo`; the active ones not read), at `f`'s shape:
/// the module's division and its degenerate-pair rule over the whole core,
/// the frozen orbitals the first, and the virtuals.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::integrals::Counts;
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

/// The `(device, host end, host work)` doubles [`adjoint`] takes at `f`'s
/// shape over `roots` vectors of the sigma `sigma` lays out, in its full
/// layout: on gpu0 D, g, w, f, 𝒲 and Φ, then the most of each root's γ
/// beside the sigma's scratch, the two `n_aux n_mo²` products, and y^c
/// beside the sigma's scratch; the host end the γs coming down, D going
/// up, 𝒲 and Φ coming down and the sigma's staging; and the host work
/// γ_SA, then 𝒲 + 𝒲ᵀ and the operator's zero two-electron part.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::integrals::Counts;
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

/// Φ = ⟨z, f⟩ of the module's "Φ's adjoints", returned, with its adjoints
/// added onto the caller's: `h_bar` (`n_mo²`) += z, `lambda` (`n_aux n_mo²`
/// in B_MO's `[p][q][Q]` layout) += Λ^Φ, exactly symmetric in the pair
/// where it was, and `y` (the vectors' layout) += y^c, raw; and 𝒲
/// (`n_act²`, symmetric, `𝒲_tu` at `t + n_act u`) written into `w_act`.
/// `h_mo` is h (`n_mo²`) and `b_mo` B_MO over every orbital, `z` the
/// multipliers ([`multipliers`]'), the roots `vectors`, `weights.len()`
/// side by side in the sigma's full layout at those weights; one root is
/// weight 1. Everything is on gpu0, enqueued on `gpu`'s stream; the
/// sigma's integrals are left the one-body operator 𝒲 + 𝒲ᵀ's. Three reads:
/// the γs, 𝒲 and Φ, and the sigma's staging's upload, each through the
/// host end; `work` is host scratch, `scratch` device, each at least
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
#[allow(
    clippy::too_many_arguments,
    reason = "the integrals, the sigma, the roots, z, the four adjoints and the three scratches"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the module's table, quantity by quantity"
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
    let (m, nc, a, q) = (
        f.n_mo(),
        f.frozen + f.counts.core,
        f.counts.act,
        f.counts.aux,
    );
    let roots = weights.len();
    let n_det = sigma.dim(CiLayout::Full);
    let sigma_work = sigma.scratch_len(CiLayout::Full);
    let (need, pinned, host_work) = lens(f, roots, (n_det, sigma_work, sigma.staging_len()));
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned || work.len() < host_work {
        return Err(Error::config(format!(
            "nevpt2 z^c adjoint: the scratch is {} doubles, the host end {room} and the host \
             work {}, under the {need}, {pinned} and {host_work} it takes",
            scratch.len(),
            work.len()
        )));
    }
    // Not `blas_extent`, whose refusal is `Unsupported`.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 z^c adjoint: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, mmi, qi, qmi, ai) = (
        blas("n_mo", m)?,
        blas("n_mo²", m * m)?,
        blas("n_aux", q)?,
        blas("n_aux n_mo", q * m)?,
        blas("n_act", a)?,
    );
    let (mm, qm, aa) = (m * m, q * m, a * a);
    let stride = qm as i64;
    let stream = gpu.stream();

    let (mut d, mut rest) = split_at_mut(scratch, mm);
    let (mut g, mut rest) = split_at_mut(&mut rest, q);
    let (mut w, mut rest) = split_at_mut(&mut rest, q);
    let (mut fock, mut rest) = split_at_mut(&mut rest, mm);
    let (mut w_phi, mut rest) = split_at_mut(&mut rest, aa + 1);

    // Each root's γ, down; γ_SA on the host, symmetrized, and D up.
    {
        let (mut gammas, mut sigma_scratch) = split_at_mut(&mut rest, aa * roots);
        for r in 0..roots {
            sigma.rdm1(
                gpu,
                strings.0,
                strings.1,
                CiLayout::Full,
                &part(&vectors, r * n_det, n_det),
                &mut part_mut(&mut gammas, r * aa, aa),
                &mut sigma_scratch,
            )?;
        }
        let end = fb_mcscf::home(host, "nevpt2 z^c adjoint's");
        let mut end = turn_read!(stream.download(end, &part(&gammas, 0, aa * roots))?)?;
        let gamma = &mut work[..aa];
        gamma.fill(0.0);
        for (r, &weight) in weights.iter().enumerate() {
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
        *host = Some(turn_read!(stream.upload(&mut d, end)?)?);
    }

    // g = B vec(D) and w = B vec(z), B an n_aux × n_mo² matrix.
    gpu.gemv(OP_N, qi, mmi, 1.0, &b_mo, qi, &d, 0.0, &mut g)?;
    gpu.gemv(OP_N, qi, mmi, 1.0, &b_mo, qi, &z, 0.0, &mut w)?;

    let (mut left, mut prod) = split_at_mut(&mut rest, q * mm);
    let mut prod = part_mut(&mut prod, 0, q * mm);
    // (L, r, p) = Σ_s B_L,sp M_sr = (M B_L)_rp for a symmetric M: per p,
    // the n_aux × n_mo block of B times M, one strided-batched gemm.
    // f = h + Σ_L g_L B_L − ½ Σ_{L,r} B_L,rp (D B_L)_rq.
    gpu.gemm_strided_batched(
        OP_N, OP_N, qi, mi, mi, 1.0, &b_mo, qi, stride, &d, mi, 0, 0.0, &mut left, qi, stride, mi,
    )?;
    stream.copy_device(&mut fock, &h_mo)?;
    gpu.gemv(OP_T, qi, mmi, 1.0, &b_mo, qi, &g, 1.0, &mut fock)?;
    gpu.gemm(
        OP_T, OP_N, mi, mi, qmi, -0.5, &b_mo, qmi, &left, qmi, 1.0, &mut fock, mi,
    )?;
    // Φ = ⟨z, f⟩, after 𝒲 in its read.
    gpu.gemv(
        OP_T,
        mmi,
        1,
        1.0,
        &z,
        mmi,
        &fock,
        0.0,
        &mut part_mut(&mut w_phi, aa, 1),
    )?;

    // Λ += g zᵀ + w Dᵀ, rank one each over (L, pq).
    gpu.gemm(
        OP_N, OP_T, qi, mmi, 1, 1.0, &g, qi, &z, mmi, 1.0, lambda, qi,
    )?;
    gpu.gemm(
        OP_N, OP_T, qi, mmi, 1, 1.0, &w, qi, &d, mmi, 1.0, lambda, qi,
    )?;
    // (D B_L z)_rq into prod; S = prod + prodᵀ per L into left, exactly
    // symmetric, and Λ −= ½ S.
    gpu.gemm(
        OP_N, OP_N, qmi, mi, mi, 1.0, &left, qmi, &z, mi, 0.0, &mut prod, qmi,
    )?;
    let whole = Block::whole(&[m, m, q]);
    permute(gpu, 1.0, (&prod, &whole), 0.0, (&mut left, &whole))?;
    permute(
        gpu,
        1.0,
        (&prod, &whole.permuted(&[1, 0, 2])),
        1.0,
        (&mut left, &whole),
    )?;
    permute(gpu, -0.5, (&left, &whole), 1.0, (lambda, &whole))?;

    // 𝒲 = Σ_L w_L B_L,aa − ½ Σ_{L,r} B_L,rt (z B_L)_ru, the active
    // columns; the first per u, A_u the n_aux × n_act block of column
    // n_core + u.
    gpu.gemm_strided_batched(
        OP_N, OP_N, qi, mi, mi, 1.0, &b_mo, qi, stride, &z, mi, 0, 0.0, &mut left, qi, stride, mi,
    )?;
    {
        let mut w_aa = part_mut(&mut w_phi, 0, aa);
        gpu.gemm(
            OP_T,
            OP_N,
            ai,
            ai,
            qmi,
            -0.5,
            &part(&b_mo, qm * nc, qm * a),
            qmi,
            &part(&left, qm * nc, qm * a),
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
            &part(&b_mo, at, b_mo.len() - at),
            qi,
            stride,
            &w,
            qi,
            0,
            1.0,
            &mut w_aa,
            ai,
            a as i64,
            ai,
        )?;
        stream.copy_device(w_act, &w_aa)?;
    }

    // 𝒲 and Φ down; 𝒲 + 𝒲ᵀ, row-major, the sigma's one-body operator.
    let end = fb_mcscf::home(host, "nevpt2 z^c adjoint's");
    let end = turn_read!(stream.download(end, &w_phi)?)?;
    let phi = end[aa];
    let (operator, eri) = work[..aa + a.pow(4)].split_at_mut(aa);
    for t in 0..a {
        for u in 0..a {
            operator[t * a + u] = end[t + a * u] + end[u + a * t];
        }
    }
    eri.fill(0.0);
    *host = Some(turn_read!(
        sigma.set_integrals(stream, 0.0, operator, eri, end)?
    )?);

    // y^c: one sigma of the roots, each column added at its weight.
    {
        let (mut y_c, mut sigma_scratch) = split_at_mut(&mut rest, n_det * roots);
        sigma.apply(
            gpu,
            strings.0,
            strings.1,
            CiLayout::Full,
            &vectors,
            &mut y_c,
            &mut sigma_scratch,
        )?;
        let one = Block::whole(&[n_det]);
        for (r, &weight) in weights.iter().enumerate() {
            permute(
                gpu,
                weight,
                (&part(&y_c, r * n_det, n_det), &one),
                1.0,
                (&mut part_mut(y, r * n_det, n_det), &one),
            )?;
        }
    }
    let square = Block::whole(&[m, m]);
    permute(gpu, 1.0, (&z, &square), 1.0, (h_bar, &square))?;
    Ok(phi)
}

/// Φ = ⟨z, f⟩ of the module's "Φ's adjoints", returned, with its adjoints
/// added onto the caller's: `h_bar` (`n_mo²`) += z, `lambda` (`n_aux n_mo²`
/// in B_MO's `[p][q][Q]` layout) += Λ^Φ, exactly symmetric in the pair
/// where it was, and `y` (the vectors' layout) += y^c, raw; and 𝒲
/// (`n_act²`, symmetric, `𝒲_tu` at `t + n_act u`) written into `w_act`.
/// `h_mo` is h (`n_mo²`) and `b_mo` B_MO over every orbital, `z` the
/// multipliers ([`multipliers`]'), the roots `vectors`, `weights.len()`
/// side by side in the sigma's full layout at those weights; one root is
/// weight 1. Everything is on gpu0, enqueued on `gpu`'s stream; the
/// sigma's integrals are left the one-body operator 𝒲 + 𝒲ᵀ's. Three reads:
/// the γs, 𝒲 and Φ, and the sigma's staging's upload, each through the
/// host end; `work` is host scratch, `scratch` device, each at least
/// [`adjoint_batched_scratch`]'s.
///
/// [`adjoint`]'s arithmetic with B read a batch of aux rows at a time
/// (`docs/nevpt2_gradient.md`, "What it holds"): each batch's rows of B
/// packed, permuted out of B lent whole on gpu0 (g and w whole first);
/// else, its rows of g and w then of the batch, copied in one 2D copy
/// out of B whole among B's pieces ([`BPieces`]), or uploaded in one 2D
/// copy from B's pinned host end, or with B lent on the host
/// ([`BMo::Host`]) gathered on the host into the host end, `n_mo²` runs
/// of the batch's width, and uploaded; each of these three the same
/// doubles at the same batch width, so the same calls follow. Its products D B^L and z B^L and (D B^L z) formed
/// in two batch-sized runs, its rows of Λ^Φ added onto the caller's and
/// its terms of f and 𝒲 summed onto theirs. The batch is the widest
/// `scratch` holds under the tile's cap
/// ([`Functional::tile_bytes`]), and with B on the host the host
/// end too, never under one row; every element of Λ^Φ is a sum over its
/// own aux row alone, and f's and 𝒲's take their sums over the rows in the
/// batches' order.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under one
/// aux row's, a host end or a host work under [`adjoint_batched_scratch`]'s,
/// B's host end away or under `n_aux n_mo²` or B whole not that length,
/// or an extent past the BLAS's 32-bit dispatch; an enqueue's, a read's, the sigma's or a BLAS call's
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
    le!(f.counts.aux * f.n_mo() * f.n_mo(), b_mo.len())
        && eq!(lambda.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B holds n_aux n_mo² and Λ is that"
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
#[allow(
    clippy::too_many_arguments,
    reason = "the integrals, the sigma, the roots, z, the four adjoints and the three scratches"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the module's table, quantity by quantity"
)]
#[track_caller]
pub fn adjoint_batched<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, mut b_mo): (Part<'_, f64>, BRead<'_, '_, H>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    z: Part<'_, f64>,
    (h_bar, lambda, y, w_act): (
        &mut impl DeviceSliceMut<f64>,
        impl LambdaMo,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<f64> {
    let (m, nc, a, q) = (
        f.n_mo(),
        f.frozen + f.counts.core,
        f.counts.act,
        f.counts.aux,
    );
    let roots = weights.len();
    let n_det = sigma.dim(CiLayout::Full);
    let sigma_work = sigma.scratch_len(CiLayout::Full);
    let (need, pinned, host_work) =
        batched_lens(f, roots, (n_det, sigma_work, sigma.staging_len()), 1);
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned || work.len() < host_work {
        return Err(Error::config(format!(
            "nevpt2 z^c adjoint: the scratch is {} doubles, the host end {room} and the host \
             work {}, under the {need}, {pinned} and {host_work} it takes",
            scratch.len(),
            work.len()
        )));
    }
    // Not `blas_extent`, whose refusal is `Unsupported`.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 z^c adjoint: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, mmi, qi, ai) = (
        blas("n_mo", m)?,
        blas("n_mo²", m * m)?,
        blas("n_aux", q)?,
        blas("n_act", a)?,
    );
    let (mm, aa) = (m * m, a * a);
    let stream = gpu.stream();
    let b_len = q * mm;
    let short = match &b_mo {
        BRead::Owned(BPieces {
            resident: [_, Some(whole)],
            ..
        }) => whole.len() != b_len,
        BRead::Owned(BPieces { end, .. }) => end.as_ref().is_none_or(|h| h.len() < b_len),
        BRead::Lent(_) => false,
    };
    if short {
        return Err(Error::config(format!(
            "nevpt2 z^c adjoint: B whole is not, or B's host end is away or under, its {b_len} \
             doubles"
        )));
    }

    let (mut d, mut rest) = split_at_mut(scratch, mm);
    let (mut g, mut rest) = split_at_mut(&mut rest, q);
    let (mut w, mut rest) = split_at_mut(&mut rest, q);
    let (mut fock, mut rest) = split_at_mut(&mut rest, mm);
    let (mut w_phi, mut rest) = split_at_mut(&mut rest, aa + 1);

    // Each root's γ, down; γ_SA on the host, symmetrized, and D up.
    {
        let _gamma = scope!(trace, "γ and D");
        let (mut gammas, mut sigma_scratch) = split_at_mut(&mut rest, aa * roots);
        for r in 0..roots {
            sigma.rdm1(
                gpu,
                strings.0,
                strings.1,
                CiLayout::Full,
                &part(&vectors, r * n_det, n_det),
                &mut part_mut(&mut gammas, r * aa, aa),
                &mut sigma_scratch,
            )?;
        }
        let end = fb_mcscf::home(host, "nevpt2 z^c adjoint's");
        let mut end = turn_read!(stream.download(end, &part(&gammas, 0, aa * roots))?)?;
        let gamma = &mut work[..aa];
        gamma.fill(0.0);
        for (r, &weight) in weights.iter().enumerate() {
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
        *host = Some(turn_read!(stream.upload(&mut d, end)?)?);
    }

    // g = B vec(D) and w = B vec(z), B an n_aux × n_mo² matrix, whole
    // where B is; from the host, a batch's rows with its batch.
    if let BRead::Lent(BMo::Device(b_mo)) = b_mo {
        gpu.gemv(OP_N, qi, mmi, 1.0, &b_mo, qi, &d, 0.0, &mut g)?;
        gpu.gemv(OP_N, qi, mmi, 1.0, &b_mo, qi, &z, 0.0, &mut w)?;
    }
    stream.copy_device(&mut fock, &h_mo)?;
    stream.zero(&mut part_mut(&mut w_phi, 0, aa))?;

    // A batch of aux rows at a time, `width` the widest the two runs (and
    // from the host the host end) hold.
    let mut lambda = lambda;
    let mut lambda = lambda.at();
    let width = match (&b_mo, &lambda) {
        (BRead::Lent(BMo::Device(_)), LambdaAt::Device(_)) => {
            rows(f.tile_bytes, 2 * mm, q).min(rest.len() / (2 * mm))
        }
        _ => rows(f.tile_bytes, 2 * mm, q)
            .min(rest.len() / (2 * mm))
            .min(room / mm),
    };
    if width == 0 {
        return Err(Error::config(format!(
            "nevpt2 z^c adjoint: the host end is {room} doubles, under the {mm} of an aux row"
        )));
    }
    let (mut one, mut two) = split_at_mut(&mut rest, width * mm);
    let whole = [m, m, q];
    let mut q0 = 0;
    while q0 < q {
        let nb = width.min(q - q0);
        let (wi, wmi) = (blas("an aux batch", nb)?, blas("its n_mo rows", nb * m)?);
        let stride = (nb * m) as i64;
        let (rows_of, packed) = (
            Block::of(&whole, &[0, 0, q0], &[m, m, nb]),
            Block::whole(&[m, m, nb]),
        );
        let mut b = part_mut(&mut one, 0, nb * mm);
        let mut left = part_mut(&mut two, 0, nb * mm);
        // The batch's rows of B, `[p][r][Q]` over its rows: from B lent
        // whole on gpu0 by a permute, else `n_mo²` runs of the batch's
        // width `n_aux` apart, then their rows of g and w.
        let batched = match &mut b_mo {
            BRead::Lent(BMo::Device(b_mo)) => {
                permute(gpu, 1.0, (&*b_mo, &rows_of), 0.0, (&mut b, &packed))?;
                false
            }
            BRead::Owned(BPieces {
                resident: [_, Some(b_whole)],
                ..
            }) => {
                let _copy = scope!(trace, "B's rows copied on gpu0");
                let from = part(&*b_whole, q0, b_len - q0);
                stream.copy_2d(&mut b, wi, &from, qi, wi, mmi)?;
                true
            }
            BRead::Owned(BPieces { end, .. }) => {
                let _up = scope!(trace, "B's rows up");
                let from = (fb_mcscf::home(end, "nevpt2 z^c adjoint's B"), q0);
                **end = Some(turn_read!(stream.upload_2d(
                    &mut b,
                    wi,
                    from,
                    qi,
                    (wi, mmi)
                )?)?);
                true
            }
            BRead::Lent(BMo::Host(b_mo)) => {
                let gather = scope!(trace, "B's rows gathered, a host loop");
                let mut end = fb_mcscf::home(host, "nevpt2 z^c adjoint's");
                for (to, from) in end[..nb * mm]
                    .chunks_exact_mut(nb)
                    .zip(b_mo.chunks_exact(q))
                {
                    to.copy_from_slice(&from[q0..q0 + nb]);
                }
                drop(gather);
                let _up = scope!(trace, "B's rows up");
                *host = Some(turn_read!(stream.upload(&mut b, end)?)?);
                true
            }
        };
        if batched {
            gpu.gemv(
                OP_N,
                wi,
                mmi,
                1.0,
                &b,
                wi,
                &d,
                0.0,
                &mut part_mut(&mut g, q0, nb),
            )?;
            gpu.gemv(
                OP_N,
                wi,
                mmi,
                1.0,
                &b,
                wi,
                &z,
                0.0,
                &mut part_mut(&mut w, q0, nb),
            )?;
        }
        let (g_b, w_b) = (part(&g, q0, nb), part(&w, q0, nb));
        let contract = scope!(trace, "the batch's contractions");
        // 𝒲 = Σ_L w_L B_L,aa − ½ Σ_{L,r} B_L,rt (z B_L)_ru over the batch,
        // as `adjoint`'s.
        gpu.gemm_strided_batched(
            OP_N, OP_N, wi, mi, mi, 1.0, &b, wi, stride, &z, mi, 0, 0.0, &mut left, wi, stride, mi,
        )?;
        {
            let mut w_aa = part_mut(&mut w_phi, 0, aa);
            let (at, len) = (nb * m * nc, nb * m * a);
            gpu.gemm(
                OP_T,
                OP_N,
                ai,
                ai,
                wmi,
                -0.5,
                &part(&b, at, len),
                wmi,
                &part(&left, at, len),
                wmi,
                1.0,
                &mut w_aa,
                ai,
            )?;
            let at = nb * (nc + m * nc);
            gpu.gemm_strided_batched(
                OP_T,
                OP_N,
                ai,
                1,
                wi,
                1.0,
                &part(&b, at, b.len() - at),
                wi,
                stride,
                &w_b,
                wi,
                0,
                1.0,
                &mut w_aa,
                ai,
                a as i64,
                ai,
            )?;
        }
        // f += Σ_L g_L B_L − ½ Σ_{L,r} B_L,rp (D B_L)_rq over the batch.
        gpu.gemv(OP_T, wi, mmi, 1.0, &b, wi, &g_b, 1.0, &mut fock)?;
        gpu.gemm_strided_batched(
            OP_N, OP_N, wi, mi, mi, 1.0, &b, wi, stride, &d, mi, 0, 0.0, &mut left, wi, stride, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, wmi, -0.5, &b, wmi, &left, wmi, 1.0, &mut fock, mi,
        )?;
        // (D B_L z)_rq into the first run, B's rows done with; S = prod +
        // prodᵀ per L into the second, exactly symmetric.
        let mut prod = b;
        gpu.gemm(
            OP_N, OP_N, wmi, mi, mi, 1.0, &left, wmi, &z, mi, 0.0, &mut prod, wmi,
        )?;
        permute(gpu, 1.0, (&prod, &packed), 0.0, (&mut left, &packed))?;
        permute(
            gpu,
            1.0,
            (&prod, &packed.permuted(&[1, 0, 2])),
            1.0,
            (&mut left, &packed),
        )?;
        // The batch's Λ^Φ = g zᵀ + w Dᵀ − ½ S into the first run, and onto
        // Λ's rows.
        gpu.gemm(
            OP_N, OP_T, wi, mmi, 1, 1.0, &g_b, wi, &z, mmi, 0.0, &mut prod, wi,
        )?;
        gpu.gemm(
            OP_N, OP_T, wi, mmi, 1, 1.0, &w_b, wi, &d, mmi, 1.0, &mut prod, wi,
        )?;
        permute(gpu, -0.5, (&left, &packed), 1.0, (&mut prod, &packed))?;
        drop(contract);
        match &mut lambda {
            LambdaAt::Device(lambda) => {
                let _onto = scope!(trace, "Λ^Φ onto Λ's rows");
                permute(gpu, 1.0, (&prod, &packed), 1.0, (lambda, &rows_of))?;
            }
            // Onto Λ's aux rows [q0, q0 + nb) of each orbital pair: a
            // device piece's rows by a permute, one rounded add an element
            // as the host's; the host rows' down, the reverse of B's gather.
            LambdaAt::Rows(lambda) => {
                let row = m * q;
                for j in 0..2 {
                    let Some((at, mut piece)) = lambda.piece(j, row) else {
                        continue;
                    };
                    let _onto = scope!(trace, "Λ^Φ onto Λ's device rows");
                    let from = Block::of(&[m, m, nb], &[at.start, 0, 0], &[at.len(), m, nb]);
                    let to = Block::of(&[at.len(), m, q], &[0, 0, q0], &[at.len(), m, nb]);
                    permute(gpu, 1.0, (&prod, &from), 1.0, (&mut piece, &to))?;
                }
                let k = lambda.on_device(row);
                if k < m {
                    let down = scope!(trace, "Λ^Φ down");
                    let end = fb_mcscf::home(host, "nevpt2 z^c adjoint's");
                    let rest = part(&prod, k * m * nb, (m - k) * m * nb);
                    let end = turn_read!(stream.download(end, &rest)?)?;
                    drop(down);
                    let _scatter = scope!(trace, "Λ^Φ scattered onto Λ's host rows, a host loop");
                    for (to, from) in lambda.host()[k * row..]
                        .chunks_exact_mut(q)
                        .zip(end[..(m - k) * m * nb].chunks_exact(nb))
                    {
                        for (t, x) in to[q0..q0 + nb].iter_mut().zip(from) {
                            *t += x;
                        }
                    }
                    *host = Some(end);
                }
            }
        }
        q0 += nb;
    }
    // Φ = ⟨z, f⟩, after 𝒲 in its read.
    let operator_scope = scope!(trace, "𝒲 and Φ down, the sigma's operator");
    gpu.gemv(
        OP_T,
        mmi,
        1,
        1.0,
        &z,
        mmi,
        &fock,
        0.0,
        &mut part_mut(&mut w_phi, aa, 1),
    )?;
    stream.copy_device(w_act, &part(&w_phi, 0, aa))?;

    // 𝒲 and Φ down; 𝒲 + 𝒲ᵀ, row-major, the sigma's one-body operator.
    let end = fb_mcscf::home(host, "nevpt2 z^c adjoint's");
    let end = turn_read!(stream.download(end, &w_phi)?)?;
    let phi = end[aa];
    let (operator, eri) = work[..aa + a.pow(4)].split_at_mut(aa);
    for t in 0..a {
        for u in 0..a {
            operator[t * a + u] = end[t + a * u] + end[u + a * t];
        }
    }
    eri.fill(0.0);
    *host = Some(turn_read!(
        sigma.set_integrals(stream, 0.0, operator, eri, end)?
    )?);

    drop(operator_scope);
    // y^c: one sigma of the roots, each column added at its weight.
    {
        let _y_c = scope!(trace, "y^c");
        let (mut y_c, mut sigma_scratch) = split_at_mut(&mut rest, n_det * roots);
        sigma.apply(
            gpu,
            strings.0,
            strings.1,
            CiLayout::Full,
            &vectors,
            &mut y_c,
            &mut sigma_scratch,
        )?;
        let one = Block::whole(&[n_det]);
        for (r, &weight) in weights.iter().enumerate() {
            permute(
                gpu,
                weight,
                (&part(&y_c, r * n_det, n_det), &one),
                1.0,
                (&mut part_mut(y, r * n_det, n_det), &one),
            )?;
        }
    }
    let square = Block::whole(&[m, m]);
    permute(gpu, 1.0, (&z, &square), 1.0, (h_bar, &square))?;
    Ok(phi)
}

/// The `(device, host end, host work)` doubles [`adjoint_batched`] takes:
/// [`adjoint_scratch`]'s with its two `n_aux n_mo²` products a batch of
/// aux rows each, the widest under the tile's cap
/// ([`Functional::tile_bytes`]), never under one row. Its host end
/// holds one aux row of B, `n_mo²`; with B on its host end the batch is
/// also the widest the caller's host end holds.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::integrals::Counts;
/// use fb_mrpt::nevpt2::zc::{adjoint_batched_scratch, adjoint_scratch};
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 1, electrons: 4, tile_bytes: TILE_BYTES };
/// // Ten rows fit the cap: one batch, the whole products'.
/// assert_eq!(adjoint_batched_scratch(&f, 3, &sigma), adjoint_scratch(&f, 3, &sigma));
/// // Two rows' bytes: the products a batch of two rows each.
/// let two = Functional { tile_bytes: 2 * 2 * 144 * 8, ..f };
/// let (device, ..) = adjoint_batched_scratch(&two, 3, &sigma);
/// assert!(device < adjoint_scratch(&f, 3, &sigma).0);
/// assert!(device >= 2 * 2 * 144);
/// ```
#[must_use]
pub fn adjoint_batched_scratch(
    f: &Functional,
    roots: usize,
    sigma: &SigmaSpans,
) -> (usize, usize, usize) {
    let m = f.n_mo();
    batched_lens(
        f,
        roots,
        (
            sigma.dim(CiLayout::Full),
            sigma.scratch_len(CiLayout::Full),
            sigma.staging_len(),
        ),
        rows(f.tile_bytes, 2 * m * m, f.counts.aux),
    )
}

/// [`lens`] with the two products `width` aux rows each.
fn batched_lens(
    f: &Functional,
    roots: usize,
    (n_det, work, staging): (usize, usize, usize),
    width: usize,
) -> (usize, usize, usize) {
    let (m, a, q) = (f.n_mo(), f.counts.act, f.counts.aux);
    let held = 2 * m * m + 2 * q + a * a + 1;
    let phases = (a * a * roots + work)
        .max(2 * width * m * m)
        .max(n_det * roots + work);
    let host = (a * a * roots).max(m * m).max(a * a + 1).max(staging);
    (held + phases, host, a * a + a.pow(4))
}
