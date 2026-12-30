//! Builds and reverses what the uniform perturber space adds to E\[W\]:
//! every ordered pair's transition f3s, their fold and the streamed
//! reverse.
//!
//! # The uniform perturber space
//!
//! Under `perturbers = "uniform"` (`docs/nevpt2.md`, "The uniform
//! perturber space") a class's off-root Dyall block reads every ordered
//! pair's transition f3ca and f3ac, and the solve the model-space h
//! whole. The forward is the builders as above, then [`uniform_f3s`],
//! the energy step's: (I, J), I < J, by `trans_rdm3_f3` and (J, I) by the
//! f3 reversal from them, over the shared (tu|vw) and (I, J)'s dm3
//! ([`QdBuilt::uniform_pairs`] the walk's inputs). **h_rs is ⟨c_r|H|c_s⟩
//! less the core energy** every root shares, which the solve's h less its
//! mean diagonal drops, over pair (r, s)'s entry ([`active_hamiltonian`]):
//! at the CASCI roots diag(E), the energy step's, to the CI's residual,
//! and off them h's frame turns with the roots', so the QD eigenvalues
//! hold under a rotation of the roots at fixed orbitals. h̄ whole reaches
//! (h, B, c) through the same arrays as every other bar: onto the shared
//! h1eff's and h2e's bars and each pair's dm1's and dm2's
//! ([`pc_effective_hamiltonian_uniform_adjoint`]).
//!
//! **The reverse** ([`qd_adjoint_uniform_streamed`]) holds, through the
//! walk, every ordered pair's f3s and one bar set a pair, h1eff, h2e,
//! dm1, dm2, dm3, f3ca and f3ac, which the walk adds onto in place of the
//! hand-off, and every other root's h1eff and h2e bars, all summed onto
//! the shared ones after it. Then
//! each unordered pair I < J is folded: both orders' dm1 and dm2 bars
//! into their dm3's by the traces' adjoint, (J, I)'s f3 bars by
//! [`reversed_f3_adjoint`] onto (I, J)'s dm3, f3ca and f3ac bars and
//! (tu|vw)'s, (J, I)'s dm3 bar reversed onto (I, J)'s, and (I, J)'s three
//! by `fb_ci::rdm::trans_rdm3_f3_adjoint` onto ȳ_I, ȳ_J and (tu|vw)'s
//! bar, which goes onto h2e's before the builders run backwards as above;
//! the fold past the traces is [`uniform_pair_fold`], a pair at a time.
//! Only the streamed form is built: at L-RSB's
//! CAS(12,12) SA-3 the resident one would hold Λ (`n_aux n_mo²`, 5.4 GiB)
//! and B_cv and B_vc whole on gpu0 beside the uniform solve's scratch,
//! over the card's cap (`docs/measured/nevpt2.md`, the uniform space's
//! entry).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{
    Parity, rdm3_adjoint_scratch_len, rdm3_scratch_len, trans_rdm3_f3, trans_rdm3_f3_adjoint,
};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::scope;
use fb_mcscf::cut;
use fb_recipes::einsum::{Block, permute};

use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::adjoint::{BPieces, Field, Functional, LambdaMo, capped, other_target, tile_of, whole};
use super::dm3_traces::traces_adjoint;
use super::entries::{QdAdjoint, qd_adjoint_streamed};
use super::forward::QdBuilt;
#[cfg(doc)]
use super::model_hamiltonian::{active_hamiltonian, pc_effective_hamiltonian_uniform_adjoint};
use super::reversal::{
    off_diagonal, reverse_dm3_onto, reversed_f3_adjoint, reversed_f3_adjoint_scratch,
};
use super::reverse::add;
use super::sizes::{streamed_scratch, trace_scratch};
use crate::integrals::{Streamed, StreamedBars};
use crate::intermediates::{reversed_f3, reversed_f3_scratch};

/// The doubles of every ordered pair's transition f3ca and f3ac over `a`
/// active orbitals and `roots` roots, [`uniform_f3s`]' output.
fn pairs_f3s_len(a: usize, roots: usize) -> usize {
    roots * roots.saturating_sub(1) * 2 * a.pow(6)
}

/// The doubles of one ordered pair's bars under the uniform space: its
/// h1eff's and h2e's, which a pair's walk adds onto, and its dm1's, dm2's,
/// dm3's, f3ca's and f3ac's.
fn uniform_pair_len(a: usize) -> usize {
    2 * (a * a + a.pow(4)) + 3 * a.pow(6)
}

/// The front of [`qd_adjoint_uniform_streamed`]'s scratch, held through
/// its walk: the pairs' share of ȳ, their f3s, their bars, every root's
/// but the first's h1eff and h2e bars, and the integrals' bar they
/// collect.
fn uniform_front(a: usize, roots: usize, n_det: usize) -> usize {
    let pairs = roots * roots.saturating_sub(1);
    let others = roots.saturating_sub(1) * (a * a + a.pow(4));
    roots * n_det + pairs_f3s_len(a, roots) + pairs * uniform_pair_len(a) + others + a.pow(4)
}

/// The doubles of [`uniform_f3s`]' scratch over `n_det` determinants at
/// `parity`, a tile under `f`'s cap: a pair's dm1, dm2 and dm3, which it
/// drops, beside `trans_rdm3_f3`'s tile, or the f3 reversal's.
///
/// # Errors
/// `InvalidConfig` for an f3 reversal row the lowering refuses: none of
/// the tables' is.
fn uniform_f3s_scratch(f: &Functional, n_det: usize, parity: Parity) -> Result<usize> {
    let a = f.counts.act;
    let tile = capped(f.tile_bytes, n_det, |w| {
        rdm3_scratch_len(a, n_det, w, parity)
    });
    Ok((a * a + a.pow(4) + a.pow(6) + tile).max(reversed_f3_scratch(a)?))
}

/// The doubles of the pairs' fold after the uniform walk over `n_det`
/// determinants at `parity`: the more of the traces' adjoints' and
/// [`uniform_pair_fold_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a trace's or an f3 reversal row's adjoint the
/// lowering refuses.
fn uniform_fold_scratch(f: &Functional, n_det: usize, parity: Parity) -> Result<usize> {
    Ok(trace_scratch(f.counts.act)?.max(uniform_pair_fold_scratch(f, n_det, parity)?))
}

/// Returns the doubles of scratch [`uniform_pair_fold`] takes over `n_det`
/// determinants at `parity`.
///
/// They are the more of the f3 reversal's adjoint's, the dm3 reversal's
/// `n_act⁶` and, beside the bra's, the ket's and the integrals' bars,
/// `trans_rdm3_f3_adjoint`'s tile under `f`'s cap.
///
/// ```
/// use fb_ci::rdm::Parity;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_adjoint::uniform_pair_fold_scratch;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let need = uniform_pair_fold_scratch(&f, 36, Parity::None).unwrap();
/// assert!(need >= 4usize.pow(6) && need >= 2 * 36 + 4usize.pow(4));
/// ```
///
/// # Errors
/// `InvalidConfig` for an f3 reversal row's adjoint the lowering refuses:
/// none of the tables' is.
pub fn uniform_pair_fold_scratch(f: &Functional, n_det: usize, parity: Parity) -> Result<usize> {
    let a = f.counts.act;
    let tile = capped(f.tile_bytes, n_det, |w| {
        rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
    });
    Ok((2 * n_det + a.pow(4) + tile)
        .max(a.pow(6))
        .max(reversed_f3_adjoint_scratch(a)?))
}

/// Folds one unordered pair I < J of the uniform reverse onto its roots
/// and the integrals (the module's "The uniform perturber space").
///
/// Its pairs' dm1 and dm2 bars already in their dm3's: (J, I)'s f3 bars
/// `theirs.1` and `theirs.2` by [`reversed_f3_adjoint`] at `eri` and (I,
/// J)'s transition `dm3` onto `mine` (dm3, f3ca, f3ac) and `onto.2`, (J,
/// I)'s dm3 bar `theirs.0` reversed onto `mine`'s, then `mine` by
/// `trans_rdm3_f3_adjoint` at `vectors` (c_I, c_J, of the swap `parity`)
/// onto `onto.0`, `onto.1` and `onto.2`, (tu|vw)'s bar raw. `onto` is
/// added to; `mine` and `theirs.0` are consumed, and `scratch` holds
/// [`uniform_pair_fold_scratch`]'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `scratch` under its
/// need; the reversals' and `trans_rdm3_f3_adjoint`'s failures.
#[debug_requires(
    eq!(eri.len(), f.counts.act.pow(4))
        && eq!(delta.len(), f.counts.act.pow(2))
        && eq!(dm3.len(), f.counts.act.pow(6)),
    "eri is n_act⁴, delta n_act² and dm3 n_act⁶"
)]
#[debug_requires(
    mine.iter().all(|m| m.len() == f.counts.act.pow(6))
        && eq!(theirs.0.len(), f.counts.act.pow(6))
        && eq!(theirs.1.len(), f.counts.act.pow(6))
        && eq!(theirs.2.len(), f.counts.act.pow(6)),
    "both orders' bars are n_act⁶"
)]
#[debug_requires(
    eq!(onto.0.len(), vectors.0.0.len())
        && eq!(onto.1.len(), vectors.0.1.len())
        && eq!(onto.2.len(), f.counts.act.pow(4)),
    "the vectors' bars are theirs and (tu|vw)'s n_act⁴"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the strings, the vectors, the point, both orders' bars, the three outputs and the work"
)]
#[track_caller]
pub fn uniform_pair_fold(
    gpu: &GpuResources,
    f: &Functional,
    strings: (&DeviceStringSet, &DeviceStringSet),
    vectors: ((Part<'_, f64>, Part<'_, f64>), Parity),
    (eri, delta, dm3): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    mine: [&mut PartMut<'_, f64>; 3],
    theirs: (&mut PartMut<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    onto: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    let ((bra, ket), parity) = vectors;
    let a = f.counts.act;
    let (a4, a6) = (a.pow(4), a.pow(6));
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let need = uniform_pair_fold_scratch(f, n_det, parity)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 uniform pair fold: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let [m3, mca, mac] = mine;
    let (o3, oca, oac) = theirs;
    let (bra_out, ket_out, eri_out) = onto;
    {
        let mut eri_bar = part_mut(eri_out, 0, a4);
        reversed_f3_adjoint(
            gpu,
            a,
            (eri, delta),
            dm3,
            (oca, oac),
            (
                &mut eri_bar,
                &mut whole(m3),
                &mut whole(mca),
                &mut whole(mac),
            ),
            scratch,
        )?;
    }
    {
        let mut tmp = part_mut(scratch, 0, a6);
        reverse_dm3_onto(gpu, a, o3, &mut tmp, m3)?;
    }
    let (mut bra_bar, mut rest) = split_at_mut(scratch, n_det);
    let (mut ket_bar, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut eri_one, mut tile) = split_at_mut(&mut rest, a4);
    trans_rdm3_f3_adjoint(
        gpu,
        strings,
        (&bra, &ket),
        (parity, parity),
        &eri,
        &*m3,
        (part(mca, 0, a6), part(mac, 0, a6), Some(dm3)),
        (&mut bra_bar, &mut ket_bar),
        &mut eri_one,
        &mut tile_of(f.tile_bytes, &mut tile, n_det, |w| {
            rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
        }),
    )?;
    add(gpu, &bra_bar, bra_out)?;
    add(gpu, &ket_bar, ket_out)?;
    add(gpu, &eri_one, eri_out)
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`qd_adjoint_uniform_streamed`] takes over `roots` roots of `n_det`
/// determinants at `parity`.
///
/// The uniform walk's `walk` is beside it
/// (`pc_adjoint::uniform_adjoint_scratch`'s). They are its front, held
/// through the walk, every ordered pair's f3s and their bars, h1eff's and
/// h2e's among them (`n (n − 1) (2 n_act² + 2 n_act⁴ + 5 n_act⁶)`), every
/// other root's h1eff and h2e bars, the pairs' share of ȳ and the
/// integrals' bar they collect, then [`streamed_scratch`]'s at one seed,
/// its walk's room the more of the walk's, the f3s' build and the pairs'
/// fold; pinned, the more of the walk's, [`streamed_scratch`]'s and the
/// model space's energies' read of h2e.
///
/// ```
/// use fb_ci::rdm::Parity;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_adjoint::{streamed_scratch, uniform_streamed_scratch};
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let none = Parity::None;
/// let (device, pinned) = uniform_streamed_scratch(&f, 3, (36, none), (1 << 22, 7)).unwrap();
/// let (rest, _) = streamed_scratch(&f, 3, 1, (36, none), (1 << 22, 7)).unwrap();
/// // Six ordered pairs' f3s and bars, two roots' h1eff and h2e bars, three
/// // roots' vectors, (tu|vw)'s bar.
/// let a6 = 4usize.pow(6);
/// assert_eq!(device, rest + 6 * (2 * (16 + 256) + 5 * a6) + 2 * (16 + 256) + 3 * 36 + 256);
/// assert!(pinned >= 256);
/// ```
///
/// # Errors
/// [`streamed_scratch`]'s, and `InvalidConfig` for an f3 reversal row's
/// adjoint the lowering refuses.
pub fn uniform_streamed_scratch(
    f: &Functional,
    roots: usize,
    (n_det, parity): (usize, Parity),
    walk: (usize, usize),
) -> Result<(usize, usize)> {
    let a = f.counts.act;
    let room = walk
        .0
        .max(uniform_f3s_scratch(f, n_det, parity)?)
        .max(uniform_fold_scratch(f, n_det, parity)?);
    let (device, pinned) = streamed_scratch(f, roots, 1, (n_det, parity), (room, walk.1))?;
    Ok((
        uniform_front(a, roots, n_det) + device,
        pinned.max(a.pow(4)),
    ))
}

/// Builds every ordered pair's transition f3ca and f3ac over the roots
/// `vectors` into `f3s`.
///
/// Root r is at `[r n_det, (r + 1) n_det)`, of the swap `parity`; the
/// pairs come pair after pair in [`QdBuilt::pairs`]' order without its
/// diagonal, over `qd`'s (tu|vw), the energy step's arithmetic
/// (`docs/nevpt2.md`, "The uniform perturber space"): (I, J), I < J, by
/// `trans_rdm3_f3`, its dm1, dm2 and dm3 dropped, and (J, I) by the f3
/// reversal from (I, J)'s, over `qd`'s dm3 of (I, J). `scratch` holds a
/// pair's dm1, dm2 and dm3 beside `trans_rdm3_f3`'s tile of one
/// determinant, and the reversal's. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `vectors` not one
/// vector a root or `f3s` under the pairs' `2 n (n − 1) n_act⁶`;
/// `trans_rdm3_f3`'s and the f3 reversal's.
#[track_caller]
pub fn uniform_f3s(
    gpu: &GpuResources,
    f: &Functional,
    qd: &QdBuilt<'_>,
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    f3s: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (a, n) = (qd.built.shape.a, qd.roots);
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    if vectors.len() != n * n_det || f3s.len() < pairs_f3s_len(a, n) {
        return Err(Error::config(format!(
            "nevpt2 uniform f3s: {n} roots take a vector of {n_det} determinants each and {} \
             doubles of f3s, and are given {} and {}",
            pairs_f3s_len(a, n),
            vectors.len(),
            f3s.len()
        )));
    }
    let vector = |r: usize| part(vectors, r * n_det, n_det);
    let (eri, delta) = (qd.built.get(Field::Eri), qd.built.get(Field::DeltaA));
    // (I, J)'s place among the ordered pairs, I < J: (J, I)'s mirror.
    let mirror = |bra: usize, ket: usize| ket * (n - 1) + bra - 1;
    for (p, (bra, ket)) in off_diagonal(n).enumerate() {
        let (before, mut from_p) = split_at_mut(f3s, 2 * p * a6);
        let (mut ca, mut rest) = split_at_mut(&mut from_p, a6);
        let mut ac = part_mut(&mut rest, 0, a6);
        if bra > ket {
            let at = mirror(bra, ket);
            let from = (
                qd.pair(ket, bra)[2],
                part(&before, 2 * at * a6, a6),
                part(&before, (2 * at + 1) * a6, a6),
            );
            reversed_f3(gpu, a, (eri, delta), from, (&mut ca, &mut ac), scratch)?;
        } else {
            let (mut j1, mut rest) = split_at_mut(scratch, a2);
            let (mut j2, mut rest) = split_at_mut(&mut rest, a4);
            let (mut j3, mut work) = split_at_mut(&mut rest, a6);
            trans_rdm3_f3(
                gpu,
                strings,
                (&vector(bra), &vector(ket)),
                (parity, parity),
                &eri,
                (&mut j1, &mut j2, &mut j3),
                (&mut ca, &mut ac),
                &mut tile_of(f.tile_bytes, &mut work, n_det, |w| {
                    rdm3_scratch_len(a, n_det, w, parity)
                }),
            )?;
        }
    }
    Ok(())
}

/// Runs [`qd_adjoint_streamed`] under the uniform perturber space
/// (`docs/nevpt2.md`, "The uniform perturber space").
///
/// It runs, after the streamed builders, every ordered pair's f3s by
/// [`uniform_f3s`] in the scratch's front, then `walk` over the n × n
/// [`QdBuilt::uniform_pairs`] and one [`EnergyBars`] a pair (root r's own
/// at `(r, r)`, the shared fields' on `(0, 0)`'s, each transition pair's
/// dm1, dm2, dm3, f3ca and f3ac zeroed in the front with empty shared
/// fields), with the [`Streamed`] source and the [`StreamedBars`] target;
/// its walk is [`pc_effective_hamiltonian_uniform_adjoint`], `info` and
/// `host_info` captured. Then each unordered pair I < J folded: both
/// orders' dm1 and dm2 bars into their dm3's by the traces' adjoint, (J,
/// I)'s f3 bars by the f3 reversal's adjoint and its dm3 bar by the dm3
/// reversal onto (I, J)'s, and (I, J)'s by `trans_rdm3_f3_adjoint` onto
/// ȳ_I, ȳ_J and (tu|vw)'s bar, which goes onto h2e's; then
/// [`qd_adjoint_streamed`]'s builders backwards. The outputs and the
/// result are [`qd_adjoint_streamed`]'s; `scratch` and the host end hold
/// [`uniform_streamed_scratch`]'s doubles at the walk's.
///
/// # Errors
/// [`qd_adjoint_streamed`]'s; `InvalidConfig`, before anything is
/// enqueued, for a scratch under the front; and [`uniform_f3s`]', `trans_rdm3_f3_adjoint`'s and the
/// reversals' adjoints'.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux), "Λ is n_aux n_mo²")]
#[expect(clippy::too_many_arguments, reason = "qd_adjoint_streamed's")]
#[expect(
    clippy::too_many_lines,
    reason = "the front, the walk over every pair's bars, then the pairs' fold, in order"
)]
#[track_caller]
pub fn qd_adjoint_uniform_streamed<'r, 'b, H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b): (Part<'_, f64>, impl Into<BPieces<'r, 'b, H>>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &[EnergyInputs<'_>],
        &Streamed<'_, H>,
        &mut [EnergyBars<'_>],
        &mut StreamedBars<'_, H>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        impl LambdaMo,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    stage: (&mut PartMut<'_, f64>, [&mut Option<H>; 2]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]> + 'r,
{
    let (n, a) = (weights.len(), f.counts.act);
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let front = uniform_front(a, n, n_det);
    if scratch.len() < front || y.len() != n * n_det {
        return Err(Error::config(format!(
            "nevpt2 QD uniform adjoint: the scratch is {} doubles and ȳ {}, under the {front} \
             held through the walk, or not the {} of {n} roots",
            scratch.len(),
            y.len(),
            n * n_det
        )));
    }
    let per_electron = 1.0 / f.electrons as f64;
    let plen = uniform_pair_len(a);
    let (mut y_pairs, mut rest) = split_at_mut(scratch, n * n_det);
    let (mut f3s, mut rest) = split_at_mut(&mut rest, pairs_f3s_len(a, n));
    let others = n.saturating_sub(1) * (a2 + a4);
    let pairs_len = n * n.saturating_sub(1) * plen + others;
    let (mut held, mut rest) = split_at_mut(&mut rest, pairs_len);
    let (mut eri_bar, mut rest) = split_at_mut(&mut rest, a4);
    let got = qd_adjoint_streamed(
        gpu,
        f,
        weights,
        (h_mo, b),
        strings,
        (vectors, parity),
        |qd, source, bars, target, _, host, work| {
            let stream = gpu.stream();
            {
                let _f3s = scope!("uniform f3s");
                uniform_f3s(gpu, f, qd, strings, (vectors, parity), &mut f3s, work)?;
            }
            for run in [&mut y_pairs, &mut held, &mut eri_bar] {
                stream.zero(run)?;
            }
            let pairs = qd.uniform_pairs(&f3s);
            // Each transition pair's bars: five empty shared fields, then
            // its dm1, dm2, dm3, f3ca and f3ac.
            let lens: Vec<usize> = (0..n * n.saturating_sub(1))
                .flat_map(|_| [a2, a4, 0, 0, 0, a2, a4, a6, a6, a6])
                .chain((1..n).flat_map(|_| [a2, a4]))
                .collect();
            let walked = cut(
                part_mut(&mut held, 0, pairs_len),
                &lens,
                Vec::new(),
                |runs: &mut [PartMut<'_, f64>]| -> Result<T> {
                    let (runs, extra) = runs.split_at_mut(n * n.saturating_sub(1) * 10);
                    let walked = {
                        let mut chunks = runs.chunks_mut(10);
                        let mut extras = extra.chunks_mut(2);
                        let mut own = bars.iter_mut();
                        let mut sets: Vec<EnergyBars<'_>> = Vec::new();
                        for at in 0..n * n {
                            if at % (n + 1) == 0 {
                                let b = own.next().ok_or_else(other_target)?;
                                // Root r > 0's own h1eff and h2e bars, held
                                // here: its set's are empty.
                                let (h1e, h2e) = if at == 0 {
                                    (whole(&mut b.h1e), whole(&mut b.h2e))
                                } else {
                                    let [h1e, h2e] = <&mut [PartMut<'_, f64>; 2]>::try_from(
                                        extras.next().ok_or_else(other_target)?,
                                    )
                                    .map_err(|_| other_target())?;
                                    (whole(h1e), whole(h2e))
                                };
                                sets.push(EnergyBars {
                                    h1e,
                                    h2e,
                                    h1e_v_sr: whole(&mut b.h1e_v_sr),
                                    h1e_v_si: whole(&mut b.h1e_v_si),
                                    h1e_v_sir: whole(&mut b.h1e_v_sir),
                                    dm1: whole(&mut b.dm1),
                                    dm2: whole(&mut b.dm2),
                                    dm3: whole(&mut b.dm3),
                                    f3ca: whole(&mut b.f3ca),
                                    f3ac: whole(&mut b.f3ac),
                                    e_core: &mut b.e_core[..],
                                    e_virt: &mut b.e_virt[..],
                                });
                            } else {
                                let chunk = chunks.next().ok_or_else(other_target)?;
                                let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] =
                                    <&mut [PartMut<'_, f64>; 10]>::try_from(chunk)
                                        .map_err(|_| other_target())?;
                                sets.push(EnergyBars {
                                    h1e: whole(h1e),
                                    h2e: whole(h2e),
                                    h1e_v_sr: whole(sr),
                                    h1e_v_si: whole(si),
                                    h1e_v_sir: whole(sir),
                                    dm1: whole(dm1),
                                    dm2: whole(dm2),
                                    dm3: whole(dm3),
                                    f3ca: whole(f3ca),
                                    f3ac: whole(f3ac),
                                    e_core: &mut [],
                                    e_virt: &mut [],
                                });
                            }
                        }
                        walk(qd, &pairs, source, &mut sets, target, host, work)?
                    };
                    // Every other set's h1eff and h2e bars onto the first's.
                    {
                        let first = bars.first_mut().ok_or_else(other_target)?;
                        let held = runs.chunks(10).map(|c| (&c[0], &c[1]));
                        for (h1e, h2e) in held.chain(extra.chunks(2).map(|c| (&c[0], &c[1]))) {
                            add(gpu, h1e, &mut first.h1e)?;
                            add(gpu, h2e, &mut first.h2e)?;
                        }
                    }

                    // Each unordered pair I < J folded onto ȳ_I, ȳ_J and
                    // (tu|vw)'s bar.
                    let _fold = scope!("uniform pairs backwards");
                    let (eri, delta) = (qd.built.get(Field::Eri), qd.built.get(Field::DeltaA));
                    let vector = |r: usize| part(vectors, r * n_det, n_det);
                    let index =
                        |bra: usize, ket: usize| bra * (n - 1) + ket - usize::from(ket > bra);
                    for (bra, ket) in off_diagonal(n).filter(|(i, j)| i < j) {
                        let (lo, hi) = (index(bra, ket), index(ket, bra));
                        let (front, back) = runs.split_at_mut(hi * 10);
                        let [.., m1, m2, m3, mca, mac] = <&mut [PartMut<'_, f64>; 10]>::try_from(
                            &mut front[lo * 10..lo * 10 + 10],
                        )
                        .map_err(|_| other_target())?;
                        let [.., o1, o2, o3, oca, oac] =
                            <&mut [PartMut<'_, f64>; 10]>::try_from(&mut back[..10])
                                .map_err(|_| other_target())?;
                        for (pair, d1, d2, d3) in [
                            ((bra, ket), m1, &mut *m2, &mut *m3),
                            ((ket, bra), o1, &mut *o2, &mut *o3),
                        ] {
                            let [_, dm2, dm3] = qd.pair(pair.0, pair.1);
                            traces_adjoint(
                                gpu,
                                (a, per_electron),
                                delta,
                                (dm2, dm3),
                                part(d1, 0, a2),
                                d2,
                                d3,
                                work,
                            )?;
                        }
                        let (mut y_bra, mut rest) = split_at_mut(&mut y_pairs, ket * n_det);
                        let mut y_ket = part_mut(&mut rest, 0, n_det);
                        uniform_pair_fold(
                            gpu,
                            f,
                            strings,
                            ((vector(bra), vector(ket)), parity),
                            (eri, delta, qd.pair(bra, ket)[2]),
                            [m3, mca, mac],
                            (o3, part(oca, 0, a6), part(oac, 0, a6)),
                            (
                                &mut part_mut(&mut y_bra, bra * n_det, n_det),
                                &mut y_ket,
                                &mut eri_bar,
                            ),
                            work,
                        )?;
                    }
                    Ok(walked)
                },
            )?;
            // (tu|vw)'s bar onto h2e's, h2e[t, u, v, w] = (tv|uw).
            let first = bars.first_mut().ok_or_else(other_target)?;
            let swapped = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
            permute(
                gpu,
                1.0,
                (&eri_bar, &swapped),
                1.0,
                (&mut first.h2e, &Block::whole(&[a; 4])),
            )?;
            Ok(walked)
        },
        buffers,
        (h_bar, lambda, &mut *y),
        host,
        stage,
        &mut rest,
    )?;
    add(gpu, &y_pairs, y)?;
    Ok(got)
}
