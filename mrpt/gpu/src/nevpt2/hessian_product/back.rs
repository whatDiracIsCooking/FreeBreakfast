//! Runs the stages of a sweep's reverse pass that the single-state body and
//! the QD bodies share, over the bars of one direction.
//!
//! The table and the integrals backwards and the CI slot's polarization
//! are `body`'s "Forward over reverse" and "The CI slot"; the structs here
//! name what those stages read and add onto.

use std::ops::DerefMut;

use fb_ci::rdm::{Parity, rdm3_adjoint, rdm3_adjoint_scratch_len};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::body::Spares;
use crate::functional::{Functional, symmetrize};
use crate::integrals::{Counts, MoBlocks, h2e_adjoint, mo_blocks_adjoint, tile_of};
use crate::intermediates::adjoint::{einsum_adjoint, term_adjoint};
use crate::nevpt2::adjoint::{BUILDS, Built, Dims, Field, Field as F, From, Term, put, read_write};

/// What a sweep's stages read: the functional and its three array sets.
#[derive(Clone, Copy)]
pub(super) struct Arrays<'r, 'a> {
    pub(super) f: &'r Functional,
    /// The builders' value.
    pub(super) x: &'r Built<'a>,
    /// The direction's tangent.
    pub(super) dot: &'r Built<'a>,
    /// Ē, the base point's bars.
    pub(super) fixed: &'r Built<'a>,
}

/// One CI vector and the line through it a direction moves it along.
pub(super) struct Line<'r, V> {
    pub(super) strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    pub(super) vector: &'r V,
    /// The direction's ċ.
    pub(super) c_dot: Part<'r, f64>,
    /// The polarization step, 1 / ‖ċ‖, none where ċ is zero.
    pub(super) step: Option<f64>,
}

/// The bars `rdm3_adjoint` runs at: (tu|vw), dm3's bar and the two f3s' bars.
pub(super) struct RdmBars<'r> {
    pub(super) eri: Part<'r, f64>,
    pub(super) dm3: Part<'r, f64>,
    pub(super) f3ca: Part<'r, f64>,
    pub(super) f3ac: Part<'r, f64>,
}

/// The two bars `rdm3_adjoint` adds onto: y's and (tu|vw)'s.
pub(super) struct RdmOnto<'r, Y, E> {
    pub(super) y: &'r mut Y,
    pub(super) eri: &'r mut E,
}

/// The frame's part of a table's way back: ε's bars' tangents, core and
/// virtual, and whether the traces run with the table.
pub(super) struct Frame {
    pub(super) e_core: Vec<f64>,
    pub(super) e_virt: Vec<f64>,
    pub(super) traces: bool,
}

/// One direction's product: ḣ̄, Λ̇ and ẏ, every root's where there are
/// several.
pub(super) struct Slot<'r, 'a> {
    pub(super) h: &'r mut PartMut<'a, f64>,
    pub(super) lambda: &'r mut PartMut<'a, f64>,
    pub(super) y: &'r mut PartMut<'a, f64>,
}

/// One table term's adjoint: the term, its operands, the slot `k` whose bar
/// it adds onto, δ and the scale.
#[derive(Clone, Copy)]
struct TermAt<'r, 'a> {
    t: &'r Term,
    operands: &'r [(Part<'a, f64>, &'a [usize])],
    k: usize,
    delta: Part<'a, f64>,
    scale: f64,
}

/// A term's output bar and its dimensions.
struct OutBar<'r> {
    bar: Part<'r, f64>,
    dims: &'r [usize],
}

/// `to += scale ∂/∂A_k ⟨out_bar, t(A)⟩` for the table term `t` over
/// `operands`: [`term_adjoint`] for a batched dot, [`einsum_adjoint`]
/// otherwise.
fn term_back(
    gpu: &GpuResources,
    term: &TermAt<'_, '_>,
    to: &mut PartMut<'_, f64>,
    out: OutBar<'_>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let TermAt {
        t,
        operands,
        k,
        delta,
        scale,
    } = *term;
    match t.batched {
        true => term_adjoint(gpu, t.spec, operands, k, to, (out.bar, delta), scale, work),
        false => einsum_adjoint(
            gpu,
            t.spec,
            operands,
            k,
            to,
            (out.bar, out.dims),
            delta,
            scale,
            work,
        ),
    }
}

/// The bra/ket share of `rdm3_adjoint` at Ē's dm3 and f3 bars (the
/// module's "The CI slot"): y's and (tu|vw)'s bars at `c ± step u`, their
/// difference over `2 step` onto `onto`, the spares' two bars of each and
/// the moved vector its room; nothing for a line with no step.
pub(super) fn polarized(
    gpu: &GpuResources,
    line: &Line<'_, impl DeviceSlice<f64>>,
    at: &RdmBars<'_>,
    spares: &mut Spares<'_>,
    onto: RdmOnto<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    work: &mut PartMut<'_, f64>,
    cap: usize,
) -> Status {
    let Some(step) = line.step else {
        return Ok(());
    };
    let (strings, vector) = (line.strings, line.vector);
    let Spares {
        y: [y0, y1],
        eri: [eri0, eri1],
        moved,
        ..
    } = spares;
    let (n_det, a, a4) = (vector.len(), strings.0.n_orbitals(), eri0.len());
    let len = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, true);
    let along = Block::whole(&[n_det]);
    for (sign, y, e) in [(1.0, &mut *y0, &mut *eri0), (-1.0, &mut *y1, &mut *eri1)] {
        gpu.stream().copy_device(moved, &part(vector, 0, n_det))?;
        permute(
            gpu,
            sign * step,
            (&line.c_dot, &along),
            1.0,
            (&mut *moved, &along),
        )?;
        rdm3_adjoint(
            gpu,
            strings,
            (&*moved, Parity::None),
            &at.eri,
            &at.dm3,
            Some((at.f3ca, at.f3ac, None)),
            y,
            e,
            &mut tile_of(cap, work, n_det, len),
        )?;
    }
    let half = 0.5 / step;
    let whole4 = Block::whole(&[a4]);
    for (scale, y, e) in [(half, &*y0, &*eri0), (-half, &*y1, &*eri1)] {
        permute(gpu, scale, (y, &along), 1.0, (&mut *onto.y, &along))?;
        permute(gpu, scale, (e, &whole4), 1.0, (&mut *onto.eri, &whole4))?;
    }
    Ok(())
}

/// Steps 1 to 3 of a sweep over the shared bars `runs` (the module's
/// "Forward over reverse"): the frame backwards, ε's bars' tangents up,
/// the table backwards (each term's Jᵀ Ė at Ė's output bar and its J̇ᵀ Ē,
/// one other operand at its tangent, at Ē's), the traces among them where
/// `frame.traces` (a QD sweep takes them each root's own), its h blocks
/// onto `h_k`, and B_cc's diagonal's bar onto B_cc's.
pub(super) fn table_back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    at: Arrays<'_, '_>,
    runs: &mut [PartMut<'_, f64>],
    frame: Frame,
    h_k: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let Arrays { f, x, dot, fixed } = at;
    let Frame {
        e_core,
        e_virt,
        traces,
    } = frame;
    let s = x.shape;
    let (m, q, cw) = (s.m(), s.q, s.cw);

    // 1. The frame backwards.
    for (field, whole_core, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
        let (bar, to) = read_write(runs, field, whole_core)?;
        let at = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
        permute(
            gpu,
            1.0,
            (&bar, &Block::whole(&[rows, s.c])),
            1.0,
            (to, &at),
        )?;
    }
    put(gpu, host, &mut runs[F::EpsC as usize], e_core.into_iter())?;
    put(gpu, host, &mut runs[F::EpsV as usize], e_virt.into_iter())?;

    // 2. The table backwards: each term's Jᵀ Ė at Ė's output bar, and its
    // J̇ᵀ Ē, one other operand at its tangent, at Ē's.
    let per_electron = 1.0 / f.electrons as f64;
    let delta_a = x.get(F::DeltaA);
    for build in BUILDS
        .iter()
        .rev()
        .filter(|b| traces || !matches!(b.out, F::Dm1 | F::Dm2))
    {
        let out_dims = s.dims(build.out);
        for t in build.terms {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, d)| (x.get(o), d.s()))
                .collect();
            let scale = match t.per_electron {
                true => t.scale * per_electron,
                false => t.scale,
            };
            let delta = t.delta.map_or(delta_a, |d| x.get(d));
            for (k, &op) in t.ops.iter().enumerate() {
                {
                    let (out_bar, to) = read_write(runs, build.out, op)?;
                    let term = TermAt {
                        t,
                        operands: &values,
                        k,
                        delta,
                        scale,
                    };
                    let out = OutBar {
                        bar: out_bar,
                        dims: out_dims.s(),
                    };
                    term_back(gpu, &term, to, out, work)?;
                }
                for (j, &other) in t.ops.iter().enumerate() {
                    if j == k {
                        continue;
                    }
                    let mut swapped = values.clone();
                    swapped[j].0 = dot.get(other);
                    let term = TermAt {
                        t,
                        operands: &swapped,
                        k,
                        delta,
                        scale,
                    };
                    let out = OutBar {
                        bar: fixed.get(build.out),
                        dims: out_dims.s(),
                    };
                    term_back(gpu, &term, &mut runs[op as usize], out, work)?;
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
                permute(gpu, 1.0, (&bar, &Block::whole(&[nr, nk])), 1.0, (h_k, &at))?;
            }
            From::Diagonal(space) => {
                let (p0, n) = s.space(space);
                let at = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
                permute(gpu, 1.0, (&bar, &Block::whole(&[n, 1])), 1.0, (h_k, &at))?;
            }
        }
    }

    // 3. B_cc's diagonal's bar onto B_cc's diagonal.
    let (bar, to) = read_write(runs, F::Ccd, F::Cc)?;
    let at = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
    permute(gpu, 1.0, (&bar, &Block::whole(&[cw, q])), 1.0, (to, &at))
}

/// Steps 5 and 6 of a sweep over the shared bars `runs`: (tu|vw)'s bar
/// onto h2e's, [`h2e_adjoint`] at Ė's h2e bar and at Ḃ's blocks with Ē's,
/// the builders' blocks onto Λ̇ over the whole core, and ḣ̄ and each Λ̇_L
/// symmetrized.
pub(super) fn integrals_back(
    gpu: &GpuResources,
    at: Arrays<'_, '_>,
    runs: &mut [PartMut<'_, f64>],
    h_k: &mut PartMut<'_, f64>,
    lambda_k: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let Arrays { f, x, dot, fixed } = at;
    let s = x.shape;
    let (m, q, cw) = (s.m(), s.q, s.cw);
    {
        let (eri_b, h2e_b) = read_write(runs, F::Eri, F::H2e)?;
        let from = Block::whole(&[s.a; 4]).permuted(&[0, 2, 1, 3]);
        permute(
            gpu,
            1.0,
            (&eri_b, &from),
            1.0,
            (h2e_b, &Block::whole(&[s.a; 4])),
        )?;
    }
    {
        let mut lambda = part_mut(lambda_k, 0, m * m * q);
        let h2e_b = &runs[F::H2e as usize];
        h2e_adjoint(
            gpu,
            &f.counts,
            &x.blocks(),
            &part(h2e_b, 0, h2e_b.len()),
            (&mut lambda, 0),
            work,
        )?;
        h2e_adjoint(
            gpu,
            &f.counts,
            &dot.blocks(),
            &fixed.get(F::H2e),
            (&mut lambda, 0),
            work,
        )?;
    }

    // The builders' blocks onto Λ̇ over the whole core.
    {
        let whole_core = Counts {
            core: cw,
            ..f.counts
        };
        let read_bar = |field: Field| {
            let r = &runs[field as usize];
            part(r, 0, r.len())
        };
        let block_bars = MoBlocks {
            aa: read_bar(F::Aa),
            ca: read_bar(F::Ca),
            va: read_bar(F::Va),
            cv: read_bar(F::Cv),
            vc: part(&runs[F::Vc as usize], 0, 0),
        };
        mo_blocks_adjoint(
            gpu,
            &whole_core,
            &block_bars,
            &read_bar(F::Cc),
            &read_bar(F::Vvd),
            (lambda_k, 0),
        )?;
    }

    // ḣ̄ and each Λ̇_L symmetrized.
    symmetrize(gpu, h_k, (m, 1), work, f.tile_bytes)?;
    symmetrize(gpu, lambda_k, (m, q), work, f.tile_bytes)
}
