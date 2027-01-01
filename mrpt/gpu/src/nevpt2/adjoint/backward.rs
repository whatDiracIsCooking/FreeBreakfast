//! Runs the builders backwards after a class walk: the frame, the table
//! the last build first, the RDMs' bars, the blocks onto Λ, and h̄ and Λ
//! symmetrized.
//!
//! [`builders_backward`] is steps 1 to 6 of `reverse`'s "The reverse
//! pass", for the SC adjoint and the QD one alike.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::functional::Functional;
use super::lambda::{
    LambdaAt, diagonal_onto, frame_bars, frame_streamed, onto_rows, symmetrize_rows,
};
use super::layout::{Built, Dims, put};
use super::reverse::{read_write, symmetrize, whole};
use super::runs::{runs_backward, terms};
use super::table::{BUILDS, Field, Field as F, From};
use crate::integrals::{Counts, Drains, MoBlocks, h2e_adjoint, mo_blocks_adjoint};
use crate::intermediates::adjoint::{einsum_adjoint, term_adjoint};

/// The builders backwards after the walk, for [`sc_adjoint`] and
/// `qd_adjoint` alike: over `built` and its bars `runs`, the walk's
/// orbital energies' bars `(e_core, e_virt)` and, streamed, B on the host
/// `b_host`, onto h̄ `h_bar` and Λ `lambda`. The frame, the table the last
/// build first but `skip`'s, B_cc's diagonal, then `rdms`, which takes the
/// RDMs' bars onto (tu|vw)'s, then that onto h2e's and h2e's onto Λ, the
/// blocks onto Λ over the whole core, and h̄ and Λ symmetrized. It returns
/// what `rdms` does.
///
/// [`sc_adjoint`]: super::sc_adjoint
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub(in crate::nevpt2) fn builders_backward<H, D, R>(
    gpu: &GpuResources,
    f: &Functional,
    (built, b_host): (&Built<'_>, Option<&[f64]>),
    runs: &mut [PartMut<'_, f64>; 27],
    (e_core, e_virt): (Vec<f64>, Vec<f64>),
    (skip, rdms): (
        &[Field],
        impl FnOnce(&mut [PartMut<'_, f64>; 27], &mut Option<H>, &mut D) -> Result<R>,
    ),
    (h_bar, mut lambda): (&mut impl DeviceSliceMut<f64>, LambdaAt<'_>),
    host: &mut Option<H>,
    scratch: &mut D,
) -> Result<R>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    D: DeviceSliceMut<f64>,
{
    let s = built.shape;
    let (m, q) = (s.m(), s.q);
    let pass = Backward {
        gpu,
        f,
        built,
        streamed: b_host.is_some(),
    };

    // 1. The frame backwards.
    pass.frame(runs, e_core, e_virt, host)?;

    // 2. The table backwards, the last build first: each term's operands'
    // bars, then the output's bar onto h̄ where it started. Streamed, the
    // terms over B_cv and B_cc first, by the core's runs: their outputs'
    // bars are whole, and d's takes their share before its own term runs.
    if let (Some(b), LambdaAt::Rows(lambda)) = (b_host, &mut lambda) {
        let _runs = scope!("core runs backwards");
        runs_backward(gpu, b, built, &mut runs[..], lambda, host, scratch)?;
    }
    pass.table(skip, runs, h_bar, scratch)?;

    // 3. B_cc's diagonal's bar onto B_cc's diagonal; streamed, onto Λ's.
    pass.core_diagonal(runs, &mut lambda, host)?;

    // 4. The RDMs' bars onto (tu|vw)'s, that onto h2e's, and h2e's onto Λ.
    let got = rdms(runs, host, scratch)?;
    pass.h2e_bars(runs, &mut lambda, host, scratch)?;

    // 5. The builders' blocks onto Λ over the whole core.
    pass.blocks_onto(runs, &mut lambda, host, scratch)?;

    // 6. h̄ and each Λ_L symmetrized.
    symmetrize(gpu, h_bar, (m, 1), scratch, f.tile_bytes)?;
    match lambda {
        LambdaAt::Device(mut lambda) => {
            symmetrize(gpu, &mut lambda, (m, q), scratch, f.tile_bytes)?;
        }
        LambdaAt::Rows(mut lambda) => {
            symmetrize_rows(gpu, &mut lambda, m, q, host, scratch, f.tile_bytes)?;
        }
    }
    Ok(got)
}

/// What every stage of [`builders_backward`] reads: the guard, the
/// functional, the built arrays and whether B is streamed.
#[derive(Clone, Copy)]
struct Backward<'a, 'b> {
    gpu: &'a GpuResources,
    f: &'a Functional,
    built: &'a Built<'b>,
    streamed: bool,
}

impl Backward<'_, '_> {
    /// The frame backwards: the walk's h1e_v columns and ε's elements,
    /// `e_core` and `e_virt`, at the correlated offsets of the whole
    /// core's.
    #[track_caller]
    fn frame<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        self,
        runs: &mut [PartMut<'_, f64>; 27],
        e_core: Vec<f64>,
        e_virt: Vec<f64>,
        host: &mut Option<H>,
    ) -> Status {
        let (gpu, s) = (self.gpu, self.built.shape);
        let (cw, a) = (s.cw, s.a);
        for (field, whole, rows) in [(F::Si, F::SiW, a), (F::Sir, F::SirW, s.v)] {
            let (bar, to) = read_write(runs, field, whole)?;
            let at = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
            permute(
                gpu,
                1.0,
                (&bar, &Block::whole(&[rows, s.c])),
                1.0,
                (to, &at),
            )?;
        }
        let frozen = std::iter::repeat_n(0.0, s.f);
        put(gpu, host, &mut runs[F::EpsC as usize], frozen.chain(e_core))?;
        put(gpu, host, &mut runs[F::EpsV as usize], e_virt.into_iter())?;
        Ok(())
    }

    /// The table backwards, the last build first but `skip`'s: each
    /// term's operands' bars, then the output's bar onto h̄ `h_bar` where
    /// it started.
    #[track_caller]
    fn table(
        self,
        skip: &[Field],
        runs: &mut [PartMut<'_, f64>; 27],
        h_bar: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (gpu, built, s) = (self.gpu, self.built, self.built.shape);
        let m = s.m();
        let per_electron = 1.0 / self.f.electrons as f64;
        let delta_a = built.get(F::DeltaA);
        for build in BUILDS.iter().rev().filter(|b| !skip.contains(&b.out)) {
            let out_dims = s.dims(build.out);
            for t in terms(build, s.held) {
                let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
                let operands: Vec<(Part<'_, f64>, &[usize])> = t
                    .ops
                    .iter()
                    .zip(&dims)
                    .map(|(&o, d)| (built.get(o), d.s()))
                    .collect();
                let scale = match t.per_electron {
                    true => t.scale * per_electron,
                    false => t.scale,
                };
                let delta = t.delta.map_or(delta_a, |d| built.get(d));
                for (k, &op) in t.ops.iter().enumerate() {
                    // The streamed d's ones are no input.
                    if op == F::DeltaC {
                        continue;
                    }
                    let (out_bar, to) = read_write(runs, build.out, op)?;
                    match t.batched {
                        true => term_adjoint(
                            gpu,
                            t.spec,
                            &operands,
                            k,
                            to,
                            (out_bar, delta),
                            scale,
                            scratch,
                        )?,
                        false => einsum_adjoint(
                            gpu,
                            t.spec,
                            &operands,
                            k,
                            to,
                            (out_bar, out_dims.s()),
                            delta,
                            scale,
                            scratch,
                        )?,
                    }
                }
            }
            let bar = &runs[build.out as usize];
            let bar = part(bar, 0, bar.len());
            match build.from {
                From::Zero => {}
                From::H(rows, cols) => {
                    let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
                    let at = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
                    permute(
                        gpu,
                        1.0,
                        (&bar, &Block::whole(&[nr, nk])),
                        1.0,
                        (h_bar, &at),
                    )?;
                }
                From::Diagonal(space) => {
                    let (p0, n) = s.space(space);
                    let at = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
                    permute(gpu, 1.0, (&bar, &Block::whole(&[n, 1])), 1.0, (h_bar, &at))?;
                }
            }
        }
        Ok(())
    }

    /// B_cc's diagonal's bar onto B_cc's diagonal; streamed, onto Λ's.
    #[track_caller]
    fn core_diagonal<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        self,
        runs: &mut [PartMut<'_, f64>; 27],
        lambda: &mut LambdaAt<'_>,
        host: &mut Option<H>,
    ) -> Status {
        let (gpu, s) = (self.gpu, self.built.shape);
        let (m, q, cw) = (s.m(), s.q, s.cw);
        if let (LambdaAt::Rows(lambda), true) = (lambda, self.streamed) {
            let bar = &runs[F::Ccd as usize];
            diagonal_onto(gpu, m, q, &part(bar, 0, cw * q), lambda, host)?;
        } else {
            let (bar, to) = read_write(runs, F::Ccd, F::Cc)?;
            let at = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
            permute(gpu, 1.0, (&bar, &Block::whole(&[cw, q])), 1.0, (to, &at))?;
        }
        Ok(())
    }

    /// (tu|vw)'s bar onto h2e's, and h2e's onto Λ.
    #[track_caller]
    fn h2e_bars<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        self,
        runs: &mut [PartMut<'_, f64>; 27],
        lambda: &mut LambdaAt<'_>,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (gpu, f, built, streamed) = (self.gpu, self.f, self.built, self.streamed);
        let (s, a) = (built.shape, built.shape.a);
        let (eri_b, h2e_b) = read_write(runs, F::Eri, F::H2e)?;
        let from = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
        permute(
            gpu,
            1.0,
            (&eri_b, &from),
            1.0,
            (h2e_b, &Block::whole(&[a; 4])),
        )?;
        let [aa_b, ca_b, va_b, cv_b, vc_b, _, _, _, _, _, h2e_b, ..] = runs;
        let h2e_b = part(&*h2e_b, 0, h2e_b.len());
        match lambda {
            LambdaAt::Device(lambda) => h2e_adjoint(
                gpu,
                &f.counts,
                &built.blocks(),
                &h2e_b,
                (lambda, f.frozen),
                scratch,
            )?,
            // Streamed, B_cv's and B_vc's runs are empty: no slot.
            LambdaAt::Rows(lambda) if streamed => {
                let drains = Drains::new(Vec::from([lambda.reborrow()]), s.f, host);
                let slots = [whole(cv_b), whole(vc_b)];
                h2e_adjoint(
                    gpu,
                    &f.counts,
                    &built.blocks(),
                    &h2e_b,
                    &mut frame_streamed(&s, [aa_b, ca_b, va_b], slots, &drains, 0),
                    scratch,
                )?;
            }
            LambdaAt::Rows(_) => h2e_adjoint(
                gpu,
                &f.counts,
                &built.blocks(),
                &h2e_b,
                &mut frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]),
                scratch,
            )?,
        }
        Ok(())
    }

    /// The builders' blocks onto Λ over the whole core; from the host, a
    /// run of Λ's rows at a time, the walk's B_vc bar among them.
    #[track_caller]
    fn blocks_onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        self,
        runs: &mut [PartMut<'_, f64>; 27],
        lambda: &mut LambdaAt<'_>,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (gpu, f, streamed) = (self.gpu, self.f, self.streamed);
        let cw = self.built.shape.cw;
        match lambda {
            LambdaAt::Rows(lambda) => {
                onto_rows(gpu, f, &runs[..], lambda, host, scratch, streamed)?;
            }
            LambdaAt::Device(lambda) => {
                let whole_core = Counts {
                    core: cw,
                    ..f.counts
                };
                let read = |field: Field| {
                    let r = &runs[field as usize];
                    part(r, 0, r.len())
                };
                let block_bars = MoBlocks {
                    aa: read(F::Aa),
                    ca: read(F::Ca),
                    va: read(F::Va),
                    cv: read(F::Cv),
                    vc: part(&runs[F::Vc as usize], 0, 0),
                };
                mo_blocks_adjoint(
                    gpu,
                    &whole_core,
                    &block_bars,
                    &read(F::Cc),
                    &read(F::Vvd),
                    (lambda, 0),
                )?;
            }
        }
        Ok(())
    }
}
