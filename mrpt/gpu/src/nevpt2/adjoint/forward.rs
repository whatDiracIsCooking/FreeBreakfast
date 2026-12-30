//! Builds every array the class walks read from `(h, B, c)` and runs
//! them through the class walk for the energy.
//!
//! [`builders`] and [`builders_streamed`] are the two layouts' entries
//! over one body, [`build`], which runs the blocks, h2e, the RDMs, the
//! table ([`BUILDS`]), the core's runs and the frame's copies in order;
//! [`sc_energy`] is the builders into the class walk.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::b_read::BMo;
use super::functional::Functional;
use super::layout::{Built, Dims, Holds, Shape, cut, put, read, split};
use super::runs::{runs_forward, terms};
use super::table::{BUILDS, Field as F, From, Space};
use super::tile::{rows, tile_of};
use crate::class::Batch;
use crate::integrals::{MoBlocks, h2e};
use crate::intermediates::{einsum, quadratic};
use crate::nevpt2::sc::{ClassEnergies, class_energies};

/// Builds every array the class walks read from `h_mo`, `b_mo` and the
/// unit CI vector `vector` into `arrays`, on `gpu`'s stream (the module's
/// "The builders").
///
/// `h_mo` is `Cᵀ h C`, `n_mo²` row-major; `b_mo` is B over every orbital,
/// [`BMo`], whole on gpu0 or on its host end; `vector` is over `alpha` and
/// `beta` in the full layout, of the swap `parity` its caller declares
/// (`rdm3`'s, `fb_ci::rdm::Parity`). It runs with `scratch` of
/// [`Functional::builders_scratch`]'s doubles and a host end of its pinned
/// ones. B on the host comes up a batch of orbital rows at a time through
/// the host end into the front of `scratch` (the widest batch under the
/// tile's cap, [`Functional::tile_bytes`], that both hold), each block's
/// rows in the batch permuted out of it: the same copies as from B whole.
/// It waits on the stream for ε, which it returns on the host with views
/// of the arrays.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::builders_scratch`]'s at one determinant
/// (`rdm3` tiles at the capped width, or the scratch's where narrower), or
/// with B on the host under one orbital row's, or an einsum the lowering
/// refuses; `rdm3`'s, for a vector not `n_α n_β` long; a permute's, a
/// gemm's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(alpha.n_orbitals(), f.counts.act) && eq!(beta.n_orbitals(), f.counts.act),
    "the strings span the active orbitals"
)]
#[debug_requires(
    le!(1, f.electrons) && le!(f.electrons, 2 * f.counts.act),
    "the active space holds the electrons"
)]
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h_mo is n_mo²")]
#[debug_requires(
    eq!(Into::<BMo<'_>>::into(b_mo).len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "b_mo is n_mo² n_aux"
)]
#[debug_requires(le!(f.arrays_len(), arrays.len()), "arrays holds every array")]
#[expect(
    clippy::too_many_arguments,
    reason = "the integrals, the vector over its strings, the arrays, the host end and the scratch"
)]
#[track_caller]
pub fn builders<'a, 'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Built<'a>> {
    let need = f.builders_scratch(1)?;
    build(
        gpu,
        (f, Shape::of(f), need),
        (h_mo, b_mo.into()),
        (alpha, beta),
        Some((vector, parity)),
        arrays,
        host,
        scratch,
    )
}

/// Runs [`builders`] with B_cv, B_vc and B_cc never on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds").
///
/// `b_mo` is B over every orbital on the host, `[p][q][Q]` as
/// [`BMo::Host`] holds it, and `arrays` holds
/// [`Functional::streamed_lens`]' first count, the layout without the
/// three. Every term the table adds over B_cv or B_cc is added a run of
/// the whole core's rows at a time instead: the run's rows of B come up
/// through the host end into the front of `scratch` (the widest run under
/// the tile's cap, [`Functional::tile_bytes`], never under one row),
/// B_cv's and B_cc's rows are permuted out of them, and each term adds the
/// run's share, its sum over the core's rows split by the runs. ε_i's
/// `ijl,jil->i` reads the run's rows of B_cc for both operands, B
/// symmetric over its pair; d is the sum of B_cc's diagonal, `jl,j->l`.
/// Every other array is [`builders`]', and [`Built::blocks`]' B_cv and
/// B_vc are empty: a walk reads them streamed from B's host end
/// ([`sc_adjoint_streamed`]). `scratch` and the host end hold
/// [`Functional::streamed_scratch`]'s doubles.
///
/// # Errors
/// [`builders`]', the scratch and host end against
/// [`Functional::streamed_scratch`]'s at one determinant.
///
/// # Panics
/// [`builders`]'.
///
/// [`sc_adjoint_streamed`]: super::sc_adjoint_streamed
#[debug_requires(
    eq!(alpha.n_orbitals(), f.counts.act) && eq!(beta.n_orbitals(), f.counts.act),
    "the strings span the active orbitals"
)]
#[debug_requires(
    le!(1, f.electrons) && le!(f.electrons, 2 * f.counts.act),
    "the active space holds the electrons"
)]
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h_mo is n_mo²")]
#[debug_requires(
    eq!(b_mo.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "b_mo is n_mo² n_aux"
)]
#[debug_requires(
    le!(f.streamed_lens().0, arrays.len()),
    "arrays holds every streamed array"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the integrals, the vector over its strings, the arrays, the host end and the scratch"
)]
#[track_caller]
pub fn builders_streamed<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, &[f64]),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Built<'a>> {
    let need = f.streamed_scratch(1, parity)?;
    build(
        gpu,
        (f, Shape::of(f).holding(Holds::Streamed), need),
        (h_mo, BMo::Host(b_mo)),
        (alpha, beta),
        Some((vector, parity)),
        arrays,
        host,
        scratch,
    )
}

/// [`builders`]' and [`builders_streamed`]' body, over `s`'s layout and
/// against the `(device, pinned)` scratch `need`. With no `vector`, step 3
/// zeroes dm3, f3ca and f3ac in place of `rdm3`, so dm2, dm1, g and ε are
/// those of no state: the QD builders' shared arrays, whose RDMs no QD
/// reader takes and whose g and ε are built again over γ_SA
/// (`super::qd_adjoint`'s "The functional").
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub(in crate::nevpt2) fn build<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (f, s, (need, pinned)): (&Functional, Shape, (usize, usize)),
    (h_mo, b_mo): (Part<'_, f64>, BMo<'_>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: Option<(&impl DeviceSlice<f64>, Parity)>,
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Built<'a>> {
    let streamed = s.held == Holds::Streamed;
    let room = host.as_ref().map_or(0, HostSlice::len);
    let (m, q) = (s.m(), s.q);
    // A batch of B's orbital rows: every row from B whole, else the widest
    // the cap, the scratch and the host end hold.
    let width = match b_mo {
        BMo::Device(_) => m,
        BMo::Host(_) => rows(s.tile, m * q, m)
            .min(scratch.len() / (m * q).max(1))
            .min(room / (m * q).max(1)),
    };
    if scratch.len() < need || room < pinned || width == 0 {
        return Err(Error::config(format!(
            "nevpt2 builders: the scratch is {} doubles and the host end {room}, under the \
             {need} and {pinned} a tile of one determinant takes, or B's {} of an orbital row",
            scratch.len(),
            m * q
        )));
    }
    if streamed && matches!(b_mo, BMo::Device(_)) {
        return Err(Error::config(
            "nevpt2 streamed builders: B is whole on gpu0, not on its host end",
        ));
    }
    let total: usize = s.lens().iter().sum();
    {
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(arrays, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        // 1. The blocks out of B_MO and the δs.
        build_blocks(gpu, &s, b_mo, width, &mut runs, host, scratch)?;
        build_deltas(gpu, &s, &mut runs, host)?;

        // 2. h2e over the walk's blocks, and (tu|vw) its permute.
        build_h2e(gpu, f, &s, &mut runs, scratch)?;

        // 3. The 3-RDMs.
        build_rdms(gpu, &s, alpha, beta, vector, &mut runs, scratch)?;

        // 4. The table.
        build_table(gpu, f, &s, h_mo, &mut runs, scratch)?;

        // Streamed, the terms over B_cv and B_cc a run of core rows at a
        // time.
        if let BMo::Host(b) = b_mo
            && streamed
        {
            runs_forward(gpu, &s, (b, None), &mut runs, host, scratch)?;
        }

        // The walk's columns of the whole core's h1e_v_si and h1e_v_sir.
        build_frame(gpu, &s, &mut runs)?;
    }

    // 5. ε down to the host.
    let arrays: &'a _ = arrays;
    let view = part(arrays, 0, total);
    let (at_c, len_c) = s.run(F::EpsC);
    let (at_v, len_v) = s.run(F::EpsV);
    let core = read(gpu, host, &part(&view, at_c, len_c))?;
    let virt = read(gpu, host, &part(&view, at_v, len_v))?;
    let active = std::iter::repeat_n(0.0, s.a);
    let epsilon = core.into_iter().chain(active).chain(virt).collect();
    Ok(Built {
        shape: s,
        arrays: view,
        epsilon,
    })
}

/// The blocks out of B_MO into their `runs`, a batch of `width` of its
/// orbital rows at a time (one batch, B itself, where it is whole on
/// gpu0), with B_vv's diagonal and, streamed, B_cc's.
#[track_caller]
fn build_blocks<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    b_mo: BMo<'_>,
    width: usize,
    runs: &mut [PartMut<'_, f64>; 27],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let streamed = s.held == Holds::Streamed;
    let (m, q) = (s.m(), s.q);
    let (c0, cw) = s.space(Space::Core);
    let (a0, na) = s.space(Space::Act);
    let (v0, nv) = s.space(Space::Virt);
    let blocks = [
        (F::Aa, (a0, na), (a0, na)),
        (F::Ca, (c0, cw), (a0, na)),
        (F::Va, (v0, nv), (a0, na)),
        (F::Cv, (c0, cw), (v0, nv)),
        (F::Vc, (v0, nv), (s.f, s.c)),
        (F::Cc, (c0, cw), (c0, cw)),
    ];
    let mut p0 = 0;
    while p0 < m {
        let nb = width.min(m - p0);
        let mut staged;
        let batch = match b_mo {
            BMo::Device(b) => b,
            BMo::Host(b) => {
                staged = part_mut(scratch, 0, nb * m * q);
                let run = b[p0 * m * q..(p0 + nb) * m * q].iter().copied();
                put(gpu, host, &mut staged, run)?;
                part(&staged, 0, nb * m * q)
            }
        };
        // Rows [lo, hi) of a block starting at row x0, inside the batch.
        let within = |x0: usize, n: usize| (x0.max(p0), (x0 + n).min(p0 + nb));
        for (field, x, y) in blocks {
            let (lo, hi) = within(x.0, x.1);
            if lo >= hi || runs[field as usize].is_empty() {
                continue;
            }
            let from = Block::of(&[nb, m, q], &[lo - p0, y.0, 0], &[hi - lo, y.1, q]);
            let to = Block::of(&[x.1, y.1, q], &[lo - x.0, 0, 0], &[hi - lo, y.1, q]);
            permute(
                gpu,
                1.0,
                (&batch, &from),
                0.0,
                (&mut runs[field as usize], &to),
            )?;
        }
        // B_vv's diagonal (and, streamed, B_cc's): row a of the batch
        // read at a stride of n_mo + 1 rows, from the batch's first
        // row's diagonal.
        let diagonals = [(F::Vvd, (v0, nv)), (F::Ccd, (c0, cw))];
        for (field, (x0, n)) in &diagonals[..=usize::from(streamed)] {
            let (lo, hi) = within(*x0, *n);
            if lo < hi {
                let from = Block::of(&[nb, (m + 1) * q], &[lo - p0, p0 * q], &[hi - lo, q]);
                let to = Block::of(&[*n, q], &[lo - x0, 0], &[hi - lo, q]);
                permute(
                    gpu,
                    1.0,
                    (&batch, &from),
                    0.0,
                    (&mut runs[*field as usize], &to),
                )?;
            }
        }
        p0 += nb;
    }
    Ok(())
}

/// B_cc's diagonal out of B_cc where the layout holds it, and the active
/// and the whole core's δs.
#[track_caller]
fn build_deltas<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    runs: &mut [PartMut<'_, f64>; 27],
    host: &mut Option<H>,
) -> Status {
    let streamed = s.held == Holds::Streamed;
    let (cw, q) = (s.cw, s.q);
    if !streamed {
        let (out, others) = split(runs, F::Ccd);
        let from = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
        permute(
            gpu,
            1.0,
            (&others.get(F::Cc), &from),
            0.0,
            (out, &Block::whole(&[cw, q])),
        )?;
    }
    fb_recipes::identity(gpu, s.a, &mut runs[F::DeltaA as usize])?;
    match streamed {
        true => put(
            gpu,
            host,
            &mut runs[F::DeltaC as usize],
            (0..cw).map(|_| 1.0),
        )?,
        false => fb_recipes::identity(gpu, cw, &mut runs[F::DeltaC as usize])?,
    }
    Ok(())
}

/// h2e over the walk's blocks, and (tu|vw) its permute.
#[track_caller]
fn build_h2e(
    gpu: &GpuResources,
    f: &Functional,
    s: &Shape,
    runs: &mut [PartMut<'_, f64>; 27],
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let q = s.q;
    {
        let (out, others) = split(runs, F::H2e);
        let (ca, cv) = (others.get(F::Ca), others.get(F::Cv));
        let skip = (s.f * s.v * q).min(cv.len());
        let blocks = MoBlocks {
            aa: others.get(F::Aa),
            ca: part(&ca, s.f * s.a * q, ca.len() - s.f * s.a * q),
            va: others.get(F::Va),
            cv: part(&cv, skip, cv.len() - skip),
            vc: others.get(F::Vc),
        };
        h2e(gpu, &f.counts, &blocks, out, scratch)?;
    }
    {
        let (out, others) = split(runs, F::Eri);
        let from = Block::whole(&[s.a; 4]).permuted(&[0, 2, 1, 3]);
        permute(
            gpu,
            1.0,
            (&others.get(F::H2e), &from),
            0.0,
            (out, &Block::whole(&[s.a; 4])),
        )?;
    }
    Ok(())
}

/// The 3-RDMs of `vector` over (tu|vw), or zeros with no vector.
#[track_caller]
fn build_rdms(
    gpu: &GpuResources,
    s: &Shape,
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    vector: Option<(&impl DeviceSlice<f64>, Parity)>,
    runs: &mut [PartMut<'_, f64>; 27],
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (front, back) = runs.split_at_mut(F::Dm3 as usize);
    let [dm3, f3ca, f3ac, ..] = back else {
        return Err(Error::config(
            "nevpt2 builders: the RDMs' runs are not laid out",
        ));
    };
    let eri = &front[F::Eri as usize];
    match vector {
        Some((vector, parity)) => {
            let mut tile = tile_of(s.tile, scratch, vector.len(), |w| {
                rdm3_scratch_len(s.a, vector.len(), w, parity)
            });
            rdm3(
                gpu,
                (alpha, beta),
                (vector, parity),
                eri,
                dm3,
                f3ca,
                f3ac,
                &mut tile,
            )?;
        }
        None => {
            for rdm in [dm3, f3ca, f3ac] {
                gpu.stream().zero(rdm)?;
            }
        }
    }
    Ok(())
}

/// The table, [`BUILDS`] in order: each output from zero or from `h_mo`,
/// then its terms.
#[track_caller]
fn build_table(
    gpu: &GpuResources,
    f: &Functional,
    s: &Shape,
    h_mo: Part<'_, f64>,
    runs: &mut [PartMut<'_, f64>; 27],
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let m = s.m();
    let per_electron = 1.0 / f.electrons as f64;
    for build in BUILDS {
        let out_dims = s.dims(build.out);
        let (out, others) = split(runs, build.out);
        match build.from {
            From::Zero => gpu.stream().zero(out)?,
            From::H(rows, cols) => {
                let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
                let from = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
                permute(
                    gpu,
                    1.0,
                    (&h_mo, &from),
                    0.0,
                    (out, &Block::whole(&[nr, nk])),
                )?;
            }
            From::Diagonal(space) => {
                let (p0, n) = s.space(space);
                let from = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
                permute(gpu, 1.0, (&h_mo, &from), 0.0, (out, &Block::whole(&[n, 1])))?;
            }
        }
        for t in terms(build, s.held) {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
            let operands: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, d)| (others.get(o), d.s()))
                .collect();
            let scale = match t.per_electron {
                true => t.scale * per_electron,
                false => t.scale,
            };
            if t.batched {
                let delta = others.get(F::DeltaA);
                quadratic(gpu, t.spec, &operands, delta, scale, out, scratch)?;
            } else {
                let delta = t.delta.map(|d| others.get(d));
                einsum(
                    gpu,
                    t.spec,
                    &operands,
                    delta,
                    scale,
                    (out, out_dims.s()),
                    scratch,
                )?;
            }
        }
    }
    Ok(())
}

/// The walk's columns of the whole core's h1e_v_si and h1e_v_sir.
#[track_caller]
fn build_frame(gpu: &GpuResources, s: &Shape, runs: &mut [PartMut<'_, f64>; 27]) -> Status {
    let cw = s.cw;
    for (field, whole, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
        let (out, others) = split(runs, field);
        let from = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
        permute(
            gpu,
            1.0,
            (&others.get(whole), &from),
            0.0,
            (out, &Block::whole(&[rows, s.c])),
        )?;
    }
    Ok(())
}

/// The SC-NEVPT2 correlation energy E(h, B, c): [`builders`] into
/// `arrays`, then [`class_energies`] over the arrays at `batch`, in one
/// `scratch` of [`Functional::sc_energy_scratch`]'s doubles and its host
/// end.
///
/// # Errors
/// [`builders`]' and [`class_energies`]'.
///
/// # Panics
/// [`builders`]' and [`class_energies`]'.
#[expect(
    clippy::too_many_arguments,
    reason = "builders' arguments and the batch"
)]
#[track_caller]
pub fn sc_energy<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    batch: Batch,
    arrays: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    let built = builders(
        gpu,
        f,
        integrals,
        strings,
        (vector, parity),
        arrays,
        host,
        scratch,
    )?;
    class_energies(
        gpu,
        &f.counts,
        &built.blocks(),
        &built.inputs(),
        batch,
        host,
        scratch,
    )
}
