//! Runs z^c's Φ and its adjoints with B read a batch of aux rows at a
//! time (`docs/nevpt2_gradient.md`, "What it holds").

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::{Extents, Held, Host, Roots, blas, density, operator, y_c};
#[cfg(doc)]
use super::{adjoint, adjoint_scratch, lens};
use crate::integrals::{BMo, BPieces, BRead, rows};
use crate::nevpt2::adjoint::{Functional, LambdaAt, LambdaMo};

/// Runs [`adjoint`] with B read a batch of aux rows at a time
/// (`docs/nevpt2_gradient.md`, "What it holds").
///
/// Φ, its adjoints and 𝒲 are returned, added and written as [`adjoint`]
/// does, at the same `h_mo`, `z`, roots and weights and at `b_mo`, B_MO
/// over every orbital, with the same three reads through the host end and
/// the sigma's integrals left as [`adjoint`] leaves them; `work` and
/// `scratch` are each at least [`adjoint_batched_scratch`]'s.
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
#[expect(
    clippy::too_many_arguments,
    reason = "the integrals, the sigma, the roots, z, the four adjoints and the three scratches"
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
    let roots = weights.len();
    let n_det = sigma.dim(CiLayout::Full);
    let sigma_work = sigma.scratch_len(CiLayout::Full);
    let (need, pinned, host_work) =
        batched_lens(f, roots, (n_det, sigma_work, sigma.staging_len()), 1);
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
    let (m, q, mm, aa) = (e.m, e.q, e.m * e.m, e.a * e.a);
    let (qi, mmi) = (e.qi, e.mmi);
    let stream = gpu.stream();
    b_whole_fits(&b_mo, q * mm)?;

    let (d, mut rest) = split_at_mut(scratch, mm);
    let (g, mut rest) = split_at_mut(&mut rest, q);
    let (w, mut rest) = split_at_mut(&mut rest, q);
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

    // Each root's γ, down; γ_SA on the host, symmetrized, and D up.
    {
        let _gamma = scope!(trace, "γ and D");
        density(gpu, sigma, &e, &set, &mut host, &mut held.d, &mut rest)?;
    }

    // g = B vec(D) and w = B vec(z), B an n_aux × n_mo² matrix, whole
    // where B is; from the host, a batch's rows with its batch.
    if let BRead::Lent(BMo::Device(b_mo)) = b_mo {
        gpu.gemv(OP_N, qi, mmi, 1.0, &b_mo, qi, &held.d, 0.0, &mut held.g)?;
        gpu.gemv(OP_N, qi, mmi, 1.0, &b_mo, qi, &z, 0.0, &mut held.w)?;
    }
    stream.copy_device(&mut held.fock, &h_mo)?;
    stream.zero(&mut part_mut(&mut held.w_phi, 0, aa))?;

    // A batch of aux rows at a time, `width` the widest the two runs (and
    // from the host the host end) hold.
    let mut lambda = lambda;
    let mut lambda = lambda.at();
    let on_device = matches!(
        (&b_mo, &lambda),
        (BRead::Lent(BMo::Device(_)), LambdaAt::Device(_))
    );
    let width = batch_width(f, &e, on_device, rest.len(), room)?;
    {
        let (mut one, mut two) = split_at_mut(&mut rest, width * mm);
        let mut q0 = 0;
        while q0 < q {
            let nb = width.min(q - q0);
            let at = Batch::new(&e, q0, nb)?;
            let mut b = part_mut(&mut one, 0, nb * mm);
            let mut left = part_mut(&mut two, 0, nb * mm);
            if b_rows(gpu, &e, &at, &mut b_mo, &mut host, &mut b)? {
                g_and_w_rows(gpu, &e, &at, &z, &mut held, &b)?;
            }
            let contract = scope!(trace, "the batch's contractions");
            contractions(gpu, &e, &at, &z, &mut held, &mut b, &mut left)?;
            drop(contract);
            lambda_rows(gpu, &e, &at, &b, &mut lambda, &mut host)?;
            q0 += nb;
        }
    }
    // Φ = ⟨z, f⟩, after 𝒲 in its read.
    let operator_scope = scope!(trace, "𝒲 and Φ down, the sigma's operator");
    let phi_at = &mut part_mut(&mut held.w_phi, aa, 1);
    gpu.gemv(OP_T, mmi, 1, 1.0, &z, mmi, &held.fock, 0.0, phi_at)?;
    stream.copy_device(w_act, &part(&held.w_phi, 0, aa))?;
    let phi = operator(gpu, sigma, &e, &mut host, &held.w_phi)?;
    drop(operator_scope);
    {
        let _y_c = scope!(trace, "y^c");
        y_c(gpu, sigma, &e, &set, &mut rest, y)?;
    }
    let square = Block::whole(&[m, m]);
    permute(gpu, 1.0, (&z, &square), 1.0, (h_bar, &square))?;
    Ok(phi)
}

/// Returns the batch's width, the widest the two runs of `rest_len`
/// doubles hold under the tile's cap, and off the device (`on_device`
/// false: B or Λ through the host end) the host end's `room` too.
#[track_caller]
fn batch_width(
    f: &Functional,
    e: &Extents,
    on_device: bool,
    rest_len: usize,
    room: usize,
) -> Result<usize> {
    let (q, mm) = (e.q, e.m * e.m);
    let width = if on_device {
        rows(f.tile_bytes, 2 * mm, q).min(rest_len / (2 * mm))
    } else {
        rows(f.tile_bytes, 2 * mm, q)
            .min(rest_len / (2 * mm))
            .min(room / mm)
    };
    if width == 0 {
        return Err(Error::config(format!(
            "nevpt2 z^c adjoint: the host end is {room} doubles, under the {mm} of an aux row"
        )));
    }
    Ok(width)
}

/// Refuses a B whole that is not `b_len` doubles, or a B's host end away
/// or under them.
#[track_caller]
fn b_whole_fits<H: DerefMut<Target = [f64]>>(b_mo: &BRead<'_, '_, H>, b_len: usize) -> Result<()> {
    let short = match b_mo {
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
    Ok(())
}

/// One batch of aux rows: where it starts, its width, and its blocks.
struct Batch {
    /// Its first aux row.
    q0: usize,
    /// Its rows.
    nb: usize,
    /// Its rows for the BLAS.
    wi: i32,
    /// Its rows times `n_mo` for the BLAS.
    wmi: i32,
    /// Its rows of an `[p][q][Q]` array whole.
    rows_of: Block,
    /// Its rows packed, `[p][q][Q]` over them alone.
    packed: Block,
}

impl Batch {
    /// Returns the batch of `nb` aux rows from `q0`.
    #[track_caller]
    fn new(e: &Extents, q0: usize, nb: usize) -> Result<Self> {
        let (m, q) = (e.m, e.q);
        let (wi, wmi) = (blas("an aux batch", nb)?, blas("its n_mo rows", nb * m)?);
        let whole = [m, m, q];
        Ok(Self {
            q0,
            nb,
            wi,
            wmi,
            rows_of: Block::of(&whole, &[0, 0, q0], &[m, m, nb]),
            packed: Block::whole(&[m, m, nb]),
        })
    }
}

/// Reads the batch's rows of B into `b`, and returns whether its rows of
/// g and w are still to form.
///
/// `[p][r][Q]` over its rows: from B lent whole on gpu0 by a permute, g
/// and w whole already; else `n_mo²` runs of the batch's width `n_aux`
/// apart.
#[track_caller]
fn b_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    e: &Extents,
    at: &Batch,
    b_mo: &mut BRead<'_, '_, H>,
    host: &mut Host<'_, H>,
    b: &mut PartMut<'_, f64>,
) -> Result<bool> {
    let (q, mm, qi, mmi) = (e.q, e.m * e.m, e.qi, e.mmi);
    let (q0, nb, wi) = (at.q0, at.nb, at.wi);
    let b_len = q * mm;
    let stream = gpu.stream();
    Ok(match b_mo {
        BRead::Lent(BMo::Device(b_mo)) => {
            permute(gpu, 1.0, (&*b_mo, &at.rows_of), 0.0, (b, &at.packed))?;
            false
        }
        BRead::Owned(BPieces {
            resident: [_, Some(b_whole)],
            ..
        }) => {
            let _copy = scope!(trace, "B's rows copied on gpu0");
            let from = part(&*b_whole, q0, b_len - q0);
            stream.copy_2d(b, wi, &from, qi, wi, mmi)?;
            true
        }
        BRead::Owned(BPieces { end, .. }) => {
            let _up = scope!(trace, "B's rows up");
            let from = (fb_mcscf::home(end, "nevpt2 z^c adjoint's B"), q0);
            **end = Some(turn_read!(stream.upload_2d(b, wi, from, qi, (wi, mmi))?)?);
            true
        }
        BRead::Lent(BMo::Host(b_mo)) => {
            let gather = scope!(trace, "B's rows gathered, a host loop");
            let mut end = fb_mcscf::home(host.end, "nevpt2 z^c adjoint's");
            for (to, from) in end[..nb * mm]
                .chunks_exact_mut(nb)
                .zip(b_mo.chunks_exact(q))
            {
                to.copy_from_slice(&from[q0..q0 + nb]);
            }
            drop(gather);
            let _up = scope!(trace, "B's rows up");
            *host.end = Some(turn_read!(stream.upload(b, end)?)?);
            true
        }
    })
}

/// Forms the batch's rows of g = B vec(D) and w = B vec(z) from its rows
/// of B.
#[track_caller]
fn g_and_w_rows(
    gpu: &GpuResources,
    e: &Extents,
    at: &Batch,
    z: &Part<'_, f64>,
    held: &mut Held<'_>,
    b: &PartMut<'_, f64>,
) -> Result<()> {
    let (q0, nb, wi, mmi) = (at.q0, at.nb, at.wi, e.mmi);
    gpu.gemv(
        OP_N,
        wi,
        mmi,
        1.0,
        b,
        wi,
        &held.d,
        0.0,
        &mut part_mut(&mut held.g, q0, nb),
    )?;
    gpu.gemv(
        OP_N,
        wi,
        mmi,
        1.0,
        b,
        wi,
        z,
        0.0,
        &mut part_mut(&mut held.w, q0, nb),
    )?;
    Ok(())
}

/// Sums the batch's terms of 𝒲 and f onto theirs and leaves its Λ^Φ in
/// `b`, its rows of B done with.
///
/// `left` is the second batch-sized run.
#[track_caller]
fn contractions(
    gpu: &GpuResources,
    e: &Extents,
    at: &Batch,
    z: &Part<'_, f64>,
    held: &mut Held<'_>,
    b: &mut PartMut<'_, f64>,
    left: &mut PartMut<'_, f64>,
) -> Result<()> {
    let (m, nc, a, mi, mmi, ai) = (e.m, e.nc, e.a, e.mi, e.mmi, e.ai);
    let (q0, nb, wi, wmi, packed) = (at.q0, at.nb, at.wi, at.wmi, &at.packed);
    let stride = i64::from(wmi);
    let (g_b, w_b) = (part(&held.g, q0, nb), part(&held.w, q0, nb));
    // 𝒲 = Σ_L w_L B_L,aa − ½ Σ_{L,r} B_L,rt (z B_L)_ru over the batch,
    // as `adjoint`'s.
    gpu.gemm_strided_batched(
        OP_N, OP_N, wi, mi, mi, 1.0, &*b, wi, stride, z, mi, 0, 0.0, left, wi, stride, mi,
    )?;
    {
        let mut w_aa = part_mut(&mut held.w_phi, 0, a * a);
        let (at, len) = (nb * m * nc, nb * m * a);
        gpu.gemm(
            OP_T,
            OP_N,
            ai,
            ai,
            wmi,
            -0.5,
            &part(&*b, at, len),
            wmi,
            &part(&*left, at, len),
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
            &part(&*b, at, b.len() - at),
            wi,
            stride,
            &w_b,
            wi,
            0,
            1.0,
            &mut w_aa,
            ai,
            i64::from(ai),
            ai,
        )?;
    }
    // f += Σ_L g_L B_L − ½ Σ_{L,r} B_L,rp (D B_L)_rq over the batch.
    gpu.gemv(OP_T, wi, mmi, 1.0, &*b, wi, &g_b, 1.0, &mut held.fock)?;
    gpu.gemm_strided_batched(
        OP_N, OP_N, wi, mi, mi, 1.0, &*b, wi, stride, &held.d, mi, 0, 0.0, left, wi, stride, mi,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        wmi,
        -0.5,
        &*b,
        wmi,
        &*left,
        wmi,
        1.0,
        &mut held.fock,
        mi,
    )?;
    // (D B_L z)_rq into the first run, B's rows done with; S = prod +
    // prodᵀ per L into the second, exactly symmetric.
    let prod = b;
    gpu.gemm(
        OP_N, OP_N, wmi, mi, mi, 1.0, &*left, wmi, z, mi, 0.0, prod, wmi,
    )?;
    permute(gpu, 1.0, (&*prod, packed), 0.0, (&mut *left, packed))?;
    permute(
        gpu,
        1.0,
        (&*prod, &packed.permuted(&[1, 0, 2])),
        1.0,
        (&mut *left, packed),
    )?;
    // The batch's Λ^Φ = g zᵀ + w Dᵀ − ½ S into the first run.
    gpu.gemm(OP_N, OP_T, wi, mmi, 1, 1.0, &g_b, wi, z, mmi, 0.0, prod, wi)?;
    gpu.gemm(
        OP_N, OP_T, wi, mmi, 1, 1.0, &w_b, wi, &held.d, mmi, 1.0, prod, wi,
    )?;
    permute(gpu, -0.5, (&*left, packed), 1.0, (prod, packed))?;
    Ok(())
}

/// Adds the batch's Λ^Φ, `prod`, onto Λ's rows.
#[track_caller]
fn lambda_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    e: &Extents,
    at: &Batch,
    prod: &PartMut<'_, f64>,
    lambda: &mut LambdaAt<'_>,
    host: &mut Host<'_, H>,
) -> Result<()> {
    let (m, q, q0, nb) = (e.m, e.q, at.q0, at.nb);
    match lambda {
        LambdaAt::Device(lambda) => {
            let _onto = scope!(trace, "Λ^Φ onto Λ's rows");
            permute(gpu, 1.0, (prod, &at.packed), 1.0, (lambda, &at.rows_of))?;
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
                permute(gpu, 1.0, (prod, &from), 1.0, (&mut piece, &to))?;
            }
            let k = lambda.on_device(row);
            if k < m {
                let down = scope!(trace, "Λ^Φ down");
                let end = fb_mcscf::home(host.end, "nevpt2 z^c adjoint's");
                let rest = part(prod, k * m * nb, (m - k) * m * nb);
                let end = turn_read!(gpu.stream().download(end, &rest)?)?;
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
                *host.end = Some(end);
            }
        }
    }
    Ok(())
}

/// Returns the `(device, host end, host work)` doubles [`adjoint_batched`]
/// takes.
///
/// They are [`adjoint_scratch`]'s with its two `n_aux n_mo²` products a
/// batch of aux rows each, the widest under the tile's cap
/// ([`Functional::tile_bytes`]), never under one row. Its host end holds
/// one aux row of B, `n_mo²`; with B on its host end the batch is also the
/// widest the caller's host end holds.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::adjoint::Functional;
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
