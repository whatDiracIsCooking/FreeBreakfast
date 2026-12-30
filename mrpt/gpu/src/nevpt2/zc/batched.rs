//! Runs z^c's Φ and its adjoints with B read a batch of aux rows at a
//! time (`docs/nevpt2_gradient.md`, "What it holds").

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

#[cfg(doc)]
use super::{adjoint, adjoint_scratch, lens};
use crate::nevpt2::adjoint::{BMo, BPieces, BRead, Functional, LambdaAt, LambdaMo, rows};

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
#[expect(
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
    let room = host.as_ref().map_or(0, HostSlice::len);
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
        let stride = i64::from(wmi);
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
                i64::from(ai),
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
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::integrals::Counts;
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
