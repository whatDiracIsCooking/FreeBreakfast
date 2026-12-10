//! The forward tangent of the functional E(h, B, c)'s builders
//! (`docs/nevpt2_hessian.md`, "The parameter response and the tangent";
//! the port of `cpp-final:src/nevpt2/gradient/tangent.cpp`'s
//! `builders_tangent` and its README's "The forward tangent of the
//! builders"). [`builders_tangent`] builds every array the class walks read
//! at a point `(h, B, c)`, as [`builders`] does, with f's two inactive
//! blocks, and per direction `(ḣ, Ḃ, ċ)` the tangent of each: ḣ symmetric
//! `n_mo²`, Ḃ in Λ's layout (B_MO's, symmetric in its orbital pair), ċ any
//! vector, raw, **all in the MO basis of the orbitals**, so the Hessian's
//! total tangent t_x goes in as it stands.
//!
//! # Every builder term by its product rule
//!
//! The tangent runs the forward's own table (`adjoint`'s "The builders")
//! once per operand of each term, that operand swapped for its tangent and
//! the others the value's, every call summed onto the output's tangent at
//! the term's scale: nothing is differentiated by hand. The δs are the only
//! constants, read from the value. An output starts from its block or its
//! diagonal of ḣ, as the value from h's, and the builds run in order, so a
//! build reading an earlier one's output (d, g, dm1) reads its tangent:
//! **ε's tangent carries γ̇**, ḋ and ġ. The blocks', B_cc's, its diagonal's
//! and B_vv diagonal's tangents are the same permutes out of Ḃ; h2e's is
//! its gemm's product rule, `tvl,uwl->tuvw` over (Ḃ_aa, B_aa) and
//! (B_aa, Ḃ_aa), and (tu|vw)'s its permute.
//!
//! # The RDMs, exactly
//!
//! dm3, f3ca and f3ac are quadratic in c, and f3 linear in (tu|vw), so
//! their tangent is exact:
//!
//! ```text
//! dm3̇ = ⟨ċ|E E E|c⟩ + ⟨c|E E E|ċ⟩
//! f3̇  = (f3(c + s ċ) − f3(c − s ċ)) / (2 s) + f3(c; (tu|vw)̇),    s = 1 / ‖ċ‖
//! ```
//!
//! dm3's by `fb_ci::rdm::trans_rdm3` at (ċ, c) and at (c, ċ), the bra/ket
//! build. `trans_rdm3` builds no f3, so f3's share of ċ is the same sum
//! taken by polarization: `rdm3` is a homogeneous quadratic form in its
//! vector (gathers linear in it, then products and traces), so the
//! difference of its two builds at `c ± s ċ` is exactly `2 s` times the
//! bra/ket sum, and at `s‖ċ‖ = ‖c‖ = 1` its rounding is a few ulps of f3.
//! Then `rdm3` at c over (tu|vw)'s tangent, its f3 kept. dm2 and dm1 are
//! dm3's traces, linear, by the table.
//!
//! # f's inactive blocks
//!
//! ```text
//! f_pq = h_pq + Σ_L B_L,pq (2 d_L + g_L) − Σ_j (pj|jq) − ½ Σ_tu γ_tu (pt|uq)
//! ```
//!
//! over the core–core and the virtual–virtual blocks, whose diagonals are
//! ε's term for term: what the Hessian's κ_oo divides,
//! κ^A_pq = −f^(A)_pq / (ε_p − ε_q). The virtual block reads **B_vv
//! whole**, a permute out of B_MO, and its tangent out of Ḃ; nothing else
//! does.
//!
//! # All-electron, and the footprint
//!
//! No frozen core: the Hessian this feeds refuses one
//! (`docs/nevpt2_hessian.md`, "The decisions"). One set of outputs a
//! direction, [`Functional::outputs_len`] doubles, three `n_act⁶` arrays
//! among them, in the caller's `tangents`: the caller sizes the batch of
//! directions from its budget and calls again for the next. The scratch
//! holds B_vv and its tangent, the RDM tangents' second triple, and the
//! builders' own ([`Functional::tangent_scratch`]).
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `builders_tangent`, `BuildersTangent` | [`builders_tangent`], the value and one [`Outputs`] a direction |
//! | `BuilderOutputs` | [`Outputs`]: [`Built`]'s views and f's blocks |
//! | `run_builds_tangent` | the private product rule over `adjoint`'s table |
//! | `integrals_tangent` | the blocks out of Ḃ, h2e's product rule |
//! | `pair_rdms_tangent` at (ċ, ċ) | `trans_rdm3` for dm3, `rdm3`'s polarization and its build at (tu\|vw)'s tangent for f3 |
//! | `f_oo_builds` | the private f table |
//! | a buffer a direction | the caller's `tangents`, [`Functional::outputs_len`] a direction |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{rdm3, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{
    BUILDS, Built, Field, From, Functional, Shape, Space, builders, cut, read, split,
};
use super::intermediates::{einsum, einsum_scratch, quadratic};
use crate::OP_T;

use Field as F;

/// An operand of f's blocks: one of the builders' arrays, or B_vv whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Of(Field),
    Vv,
}

/// One term of an f block, `out += scale · spec(ops)`.
struct FTerm {
    spec: &'static str,
    ops: &'static [Op],
    scale: f64,
}

/// f's two inactive blocks, each from its block of h, and their terms (the
/// module's "f's inactive blocks"), `[p][q]` row-major.
const F_BLOCKS: [(Space, &[FTerm]); 2] = [
    (
        Space::Core,
        &[
            FTerm {
                spec: "ijl,l->ij",
                ops: &[Op::Of(F::Cc), Op::Of(F::D)],
                scale: 2.0,
            },
            FTerm {
                spec: "ijl,l->ij",
                ops: &[Op::Of(F::Cc), Op::Of(F::G)],
                scale: 1.0,
            },
            FTerm {
                spec: "ikl,kjl->ij",
                ops: &[Op::Of(F::Cc), Op::Of(F::Cc)],
                scale: -1.0,
            },
            FTerm {
                spec: "itl,tu,jul->ij",
                ops: &[Op::Of(F::Ca), Op::Of(F::Dm1), Op::Of(F::Ca)],
                scale: -0.5,
            },
        ],
    ),
    (
        Space::Virt,
        &[
            FTerm {
                spec: "abl,l->ab",
                ops: &[Op::Vv, Op::Of(F::D)],
                scale: 2.0,
            },
            FTerm {
                spec: "abl,l->ab",
                ops: &[Op::Vv, Op::Of(F::G)],
                scale: 1.0,
            },
            FTerm {
                spec: "jal,jbl->ab",
                ops: &[Op::Of(F::Cv), Op::Of(F::Cv)],
                scale: -1.0,
            },
            FTerm {
                spec: "atl,tu,bul->ab",
                ops: &[Op::Of(F::Va), Op::Of(F::Dm1), Op::Of(F::Va)],
                scale: -0.5,
            },
        ],
    ),
];

/// h2e's gemm as an einsum over B_aa twice, `h2e[t,u,v,w] = (tv|uw)`.
const H2E: &str = "tvl,uwl->tuvw";

/// An operand's extents, at most three: f's `Vv` `[v][v][Q]`, else its
/// array's.
fn op_dims(s: &Shape, op: Op) -> ([usize; 3], usize) {
    let mut out = ([0; 3], 3);
    match op {
        Op::Of(field) => {
            let d = s.dims(field);
            out.1 = d.s().len();
            out.0[..out.1].copy_from_slice(d.s());
        }
        Op::Vv => out.0 = [s.v, s.v, s.q],
    }
    out
}

/// The scratch's head [`builders_tangent`] holds across a call over
/// `n_det` determinants: B_vv and its tangent, the RDM tangents' second
/// triple, `trans_rdm3`'s dm1 and dm2 (dropped), the moved vector and ‖ċ‖².
fn held_len(s: &Shape, n_det: usize) -> usize {
    let a2 = s.a * s.a;
    2 * s.q * s.v * s.v + 3 * a2 * a2 * a2 + a2 + a2 * a2 + n_det + 1
}

/// The working scratch beside [`held_len`]'s at a tile of `n_det`
/// determinants: the most of the builders', `rdm3`'s, h2e's product rule's
/// and f's terms'.
fn work_len(f: &Functional, n_det: usize) -> Result<usize> {
    let s = Shape::of(f);
    let aa = s.dims(F::Aa);
    let mut work = f
        .builders_scratch(n_det)?
        .0
        .max(rdm3_scratch_len(s.a, n_det.max(1)))
        .max(einsum_scratch(H2E, &[aa.s(), aa.s()], &[s.a; 4])?);
    for (space, terms) in F_BLOCKS {
        let (_, n) = s.space(space);
        for t in terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| op_dims(&s, o)).collect();
            let dims: Vec<&[usize]> = dims.iter().map(|(d, r)| &d[..*r]).collect();
            work = work.max(einsum_scratch(t.spec, &dims, &[n, n])?);
        }
    }
    Ok(work)
}

impl Functional {
    /// The doubles of one set of [`builders_tangent`]'s outputs, the value's
    /// or a direction's: [`Functional::arrays_len`]'s arrays, then f's core
    /// block, `n_core²`, and its virtual block, `n_virt²`.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::Functional;
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 4,
    /// };
    /// assert_eq!(f.outputs_len(), f.arrays_len() + 2 * 2 + 5 * 5);
    /// ```
    #[must_use]
    pub fn outputs_len(&self) -> usize {
        let s = Shape::of(self);
        self.arrays_len() + s.cw * s.cw + s.v * s.v
    }

    /// The `(device, pinned)` doubles of scratch [`builders_tangent`] takes
    /// over a CI vector of `n_det` determinants: B_vv and its tangent,
    /// `2 n_aux n_virt²`, the RDM tangents' second triple, `3 n_act⁶`,
    /// `trans_rdm3`'s dm1 and dm2 and the moved vector, beside the most of
    /// [`Self::builders_scratch`]'s, `rdm3`'s at a tile of every
    /// determinant, h2e's product rule's and f's terms'; and the host end,
    /// the builders'.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::Functional;
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 4,
    /// };
    /// let (device, pinned) = f.tangent_scratch(36).unwrap();
    /// assert!(device >= f.builders_scratch(36).unwrap().0 + 3 * 4usize.pow(6));
    /// assert_eq!(pinned, f.builders_scratch(36).unwrap().1);
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum the lowering refuses at these counts.
    pub fn tangent_scratch(&self, n_det: usize) -> Result<(usize, usize)> {
        let s = Shape::of(self);
        let pinned = self.builders_scratch(n_det)?.1.max(1);
        Ok((held_len(&s, n_det) + work_len(self, n_det)?, pinned))
    }
}

/// One set of [`builders_tangent`]'s outputs, the value's or a
/// direction's: the builders' arrays as [`builders`] lays them out, viewed
/// through [`Built`] (ε on the host), and f's two inactive blocks. A
/// direction's [`Built::inputs`] hold the walk's inputs' tangents, its δ,
/// a constant's, zero.
pub struct Outputs<'a> {
    /// The arrays, or their tangents.
    pub built: Built<'a>,
    /// f over the whole core, `f_ij` at `j + n_core i`.
    pub f_core: Part<'a, f64>,
    /// f over the virtuals, `f_ab` at `b + n_virt a`.
    pub f_virt: Part<'a, f64>,
}

/// `out` started from `from`: its block or its diagonal of `h` (`n_mo²`
/// row-major), or zero.
fn start(
    gpu: &GpuResources,
    s: &Shape,
    from: From,
    h: &Part<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let m = s.m();
    match from {
        From::Zero => gpu.stream().zero(out),
        From::H(rows, cols) => {
            let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
            let at = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
            permute(gpu, 1.0, (h, &at), 0.0, (out, &Block::whole(&[nr, nk])))
        }
        From::Diagonal(space) => {
            let (p0, n) = s.space(space);
            let at = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
            permute(gpu, 1.0, (h, &at), 0.0, (out, &Block::whole(&[n, 1])))
        }
    }
}

/// `out += scale · spec(values)`, or with `tangents` its product rule: one
/// call per operand, that operand's tangent in its place and the others'
/// values. A batched dot (`quadratic`) when `batched`, an einsum otherwise,
/// a trace through `delta`.
#[allow(
    clippy::too_many_arguments,
    reason = "a term's string, kind, operands, identity and scale, the output and the scratch"
)]
fn term_into(
    gpu: &GpuResources,
    (spec, batched): (&str, bool),
    values: &[(Part<'_, f64>, &[usize])],
    tangents: Option<&[Part<'_, f64>]>,
    delta: Option<Part<'_, f64>>,
    scale: f64,
    (out, out_dims): (&mut PartMut<'_, f64>, &[usize]),
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    let mut call = |operands: &[(Part<'_, f64>, &[usize])]| match batched {
        true => {
            let delta = delta.ok_or_else(|| {
                Error::config(format!("nevpt2 tangent: the batched dot {spec} has no δ"))
            })?;
            quadratic(gpu, spec, operands, delta, scale, out, scratch)
        }
        false => einsum(gpu, spec, operands, delta, scale, (out, out_dims), scratch),
    };
    match tangents {
        None => call(values),
        Some(tangents) => {
            for (k, &dot) in tangents.iter().enumerate() {
                let mut operands = values.to_vec();
                operands[k].0 = dot;
                call(&operands)?;
            }
            Ok(())
        }
    }
}

/// f's two blocks into `out`, `(f_core, f_virt)`, from `h` and the
/// operands `value` gives; with `tangent`, their tangents, from ḣ (`h`
/// then) and each term's product rule over `value` and `tangent`.
fn f_blocks<'p>(
    gpu: &GpuResources,
    s: &Shape,
    h: &Part<'_, f64>,
    value: &dyn Fn(Op) -> Part<'p, f64>,
    tangent: Option<&dyn Fn(Op) -> Part<'p, f64>>,
    out: [&mut PartMut<'_, f64>; 2],
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    for ((space, terms), out) in F_BLOCKS.into_iter().zip(out) {
        start(gpu, s, From::H(space, space), h, out)?;
        let (_, n) = s.space(space);
        for t in terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| op_dims(s, o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, (d, r))| (value(o), &d[..*r]))
                .collect();
            let dots: Option<Vec<Part<'_, f64>>> =
                tangent.map(|tan| t.ops.iter().map(|&o| tan(o)).collect());
            term_into(
                gpu,
                (t.spec, false),
                &values,
                dots.as_deref(),
                None,
                t.scale,
                (out, &[n, n]),
                scratch,
            )?;
        }
    }
    Ok(())
}

/// The blocks out of `b` (B over every orbital, `[p][q][Q]`) into their
/// runs of `runs`: B_aa, B_ca, B_va, B_cv, B_vc, B_cc, B_cc's diagonal and
/// B_vv's, as [`builders`]' step 1.
fn blocks_out(
    gpu: &GpuResources,
    s: &Shape,
    b: &Part<'_, f64>,
    runs: &mut [PartMut<'_, f64>],
) -> Status {
    let (m, q) = (s.m(), s.q);
    let whole_b = [m, m, q];
    let (c0, cw) = s.space(Space::Core);
    let (a0, na) = s.space(Space::Act);
    let (v0, nv) = s.space(Space::Virt);
    for (field, x, y) in [
        (F::Aa, (a0, na), (a0, na)),
        (F::Ca, (c0, cw), (a0, na)),
        (F::Va, (v0, nv), (a0, na)),
        (F::Cv, (c0, cw), (v0, nv)),
        (F::Vc, (v0, nv), (s.f, s.c)),
        (F::Cc, (c0, cw), (c0, cw)),
    ] {
        let from = Block::of(&whole_b, &[x.0, y.0, 0], &[x.1, y.1, q]);
        let to = Block::whole(&[x.1, y.1, q]);
        permute(gpu, 1.0, (b, &from), 0.0, (&mut runs[field as usize], &to))?;
    }
    let from = Block::of(&[m, (m + 1) * q], &[v0, 0], &[nv, q]);
    permute(
        gpu,
        1.0,
        (b, &from),
        0.0,
        (&mut runs[F::Vvd as usize], &Block::whole(&[nv, q])),
    )?;
    let (out, others) = split(runs, F::Ccd);
    let from = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
    permute(
        gpu,
        1.0,
        (&others.get(F::Cc), &from),
        0.0,
        (out, &Block::whole(&[cw, q])),
    )
}

/// B_vv whole, `[a][b][Q]`, out of `b` into `out`.
fn vv_out(gpu: &GpuResources, s: &Shape, b: &Part<'_, f64>, out: &mut PartMut<'_, f64>) -> Status {
    let (m, q) = (s.m(), s.q);
    let (v0, nv) = s.space(Space::Virt);
    let from = Block::of(&[m, m, q], &[v0, v0, 0], &[nv, nv, q]);
    permute(
        gpu,
        1.0,
        (b, &from),
        0.0,
        (out, &Block::whole(&[nv, nv, q])),
    )
}

/// `to += alpha · from`, `to = beta · to` first, over `from`'s length.
fn axpby(
    gpu: &GpuResources,
    alpha: f64,
    from: &impl DeviceSlice<f64>,
    beta: f64,
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let whole = Block::whole(&[from.len()]);
    permute(gpu, alpha, (from, &whole), beta, (to, &whole))
}

/// The value at `(h_mo, b_mo, vector)` and its tangent along each
/// direction (the module's doc): `h_mo` (`Cᵀ h C`, `n_mo²` row-major),
/// `b_mo` (B over every orbital, `[p][q][Q]`) and the unit CI vector
/// `vector` over `alpha` and `beta` in the full layout, as [`builders`]
/// takes them; directions stacked, direction k's ḣ at `h_dot + k n_mo²`,
/// Ḃ at `b_dot + k n_aux n_mo²` in `b_mo`'s layout and ċ at
/// `c_dot + k n_det`, as many as ḣ holds. The value goes into `value` and
/// direction k's tangent into `tangents` at `k`
/// [`Functional::outputs_len`], each in [`Outputs`]' layout, on `gpu`'s
/// stream, with `scratch` of [`Functional::tangent_scratch`]'s doubles and
/// a host end of its pinned ones. It waits on the stream for each ε and
/// each ‖ċ‖, and returns the value's views and each direction's.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::tangent_scratch`]'s at one determinant
/// past its held head, or an einsum the lowering refuses; [`builders`]',
/// `rdm3`'s and `trans_rdm3`'s; a permute's, a gemm's, a gemv's or a
/// copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(h_dot.len() % (f.n_mo() * f.n_mo()), 0),
    "ḣ is whole n_mo² directions"
)]
#[debug_requires(
    eq!(b_dot.len(), h_dot.len() * f.counts.aux),
    "Ḃ is n_aux n_mo² a direction"
)]
#[debug_requires(
    eq!(c_dot.len() * f.n_mo() * f.n_mo(), h_dot.len() * vector.len()),
    "ċ is the vector's length a direction"
)]
#[debug_requires(le!(f.outputs_len(), value.len()), "value holds the outputs")]
#[debug_requires(
    le!(h_dot.len() / (f.n_mo() * f.n_mo()) * f.outputs_len(), tangents.len()),
    "tangents holds the outputs of every direction"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "builders' arguments, the directions and the two outputs"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the value, then per direction the blocks, h2e, the RDMs, the table, the frame and f, in order"
)]
#[track_caller]
pub fn builders_tangent<'v, 't, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    (h_dot, b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (value, tangents): (
        &'v mut impl DeviceSliceMut<f64>,
        &'t mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Outputs<'v>, Vec<Outputs<'t>>)> {
    let s = Shape::of(f);
    let (m, q, a, cw, v) = (s.m(), s.q, s.a, s.cw, s.v);
    let n_det = vector.len();
    let held = held_len(&s, n_det);
    let need = held + work_len(f, 1)?;
    let pinned = f.builders_scratch(1)?.1.max(1);
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 builders' tangent: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} a tile of one determinant takes",
            scratch.len()
        )));
    }
    let n_det32 = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "nevpt2 builders' tangent: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (m2, bq, a6) = (m * m, m * m * q, a.pow(6));
    let count = h_dot.len() / m2;
    let (total, len) = (f.arrays_len(), f.outputs_len());

    let (mut vv, mut rest) = split_at_mut(scratch, q * v * v);
    let (mut vv_dot, mut rest) = split_at_mut(&mut rest, q * v * v);
    let (mut more, mut rest) = split_at_mut(&mut rest, 3 * a6);
    let (mut junk, mut rest) = split_at_mut(&mut rest, a * a + a.pow(4));
    let (mut moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut norm, mut work) = split_at_mut(&mut rest, 1);
    vv_out(gpu, &s, &b_mo, &mut vv)?;

    // The value: the builders, then f's blocks over their arrays.
    let epsilon = {
        let (mut arrays, mut f_out) = split_at_mut(&mut *value, total);
        let epsilon = builders(
            gpu,
            f,
            (h_mo, b_mo),
            (alpha, beta),
            vector,
            &mut arrays,
            host,
            &mut work,
        )?
        .epsilon;
        let (mut fc, mut fv) = split_at_mut(&mut f_out, cw * cw);
        let (arrays, vv) = (&arrays, &vv);
        let get = |op: Op| match op {
            Op::Of(field) => {
                let (at, l) = s.run(field);
                part(arrays, at, l)
            }
            Op::Vv => part(vv, 0, vv.len()),
        };
        f_blocks(
            gpu,
            &s,
            &h_mo,
            &get,
            None,
            [&mut fc, &mut part_mut(&mut fv, 0, v * v)],
            &mut work,
        )?;
        epsilon
    };

    // Each direction's tangent.
    #[allow(
        clippy::disallowed_methods,
        reason = "each direction's ε, a double an inactive orbital"
    )]
    let mut epsilons = Vec::with_capacity(count);
    for k in 0..count {
        let values = part(&*value, 0, total);
        let get = |field: Field| {
            let (at, l) = s.run(field);
            part(&values, at, l)
        };
        let hd = part(&h_dot, k * m2, m2);
        let bd = part(&b_dot, k * bq, bq);
        let cd = part(&c_dot, k * n_det, n_det);
        let mut chunk = part_mut(tangents, k * len, len);
        let (mut arrays_t, mut f_t) = split_at_mut(&mut chunk, total);
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(&mut arrays_t, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        // 1. The blocks out of Ḃ; the δs, constants, zero.
        blocks_out(gpu, &s, &bd, &mut runs)?;
        gpu.stream().zero(&mut runs[F::DeltaA as usize])?;
        gpu.stream().zero(&mut runs[F::DeltaC as usize])?;

        // 2. h2e's product rule, and (tu|vw)'s tangent its permute.
        {
            let (out, others) = split(&mut runs, F::H2e);
            gpu.stream().zero(out)?;
            let aa = s.dims(F::Aa);
            term_into(
                gpu,
                (H2E, false),
                &[(get(F::Aa), aa.s()), (get(F::Aa), aa.s())],
                Some(&[others.get(F::Aa), others.get(F::Aa)]),
                None,
                1.0,
                (out, &[a; 4]),
                &mut work,
            )?;
        }
        {
            let (out, others) = split(&mut runs, F::Eri);
            let from = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
            permute(
                gpu,
                1.0,
                (&others.get(F::H2e), &from),
                0.0,
                (out, &Block::whole(&[a; 4])),
            )?;
        }

        // 3. The RDMs' tangents.
        {
            let (front, back) = runs.split_at_mut(F::Dm3 as usize);
            let [dm3_t, f3ca_t, f3ac_t, ..] = back else {
                return Err(Error::config(
                    "nevpt2 builders' tangent: the RDMs' runs are not laid out",
                ));
            };
            let eri_t = &front[F::Eri as usize];
            let eri = get(F::Eri);
            let sets = (alpha, beta);
            let (mut e1, mut rest) = split_at_mut(&mut more, a6);
            let (mut e2, mut e3) = split_at_mut(&mut rest, a6);
            let (mut j1, mut j2) = split_at_mut(&mut junk, a * a);
            // dm3: ⟨ċ|E E E|c⟩ + ⟨c|E E E|ċ⟩.
            trans_rdm3(
                gpu,
                sets,
                (&cd, vector),
                (&mut j1, &mut j2, dm3_t),
                &mut work,
            )?;
            trans_rdm3(
                gpu,
                sets,
                (vector, &cd),
                (&mut j1, &mut j2, &mut e1),
                &mut work,
            )?;
            axpby(gpu, 1.0, &e1, 1.0, dm3_t)?;
            // f3's share of ċ, by polarization at s ‖ċ‖ = 1.
            gpu.gemv(OP_T, n_det32, 1, 1.0, &cd, n_det32, &cd, 0.0, &mut norm)?;
            let squared = read(gpu, host, &norm)?[0];
            if squared > 0.0 {
                let step = 1.0 / squared.sqrt();
                let stream = gpu.stream();
                stream.copy_device(&mut moved, &part(vector, 0, n_det))?;
                axpby(gpu, step, &cd, 1.0, &mut moved)?;
                rdm3(gpu, sets, &moved, &eri, &mut e1, f3ca_t, f3ac_t, &mut work)?;
                stream.copy_device(&mut moved, &part(vector, 0, n_det))?;
                axpby(gpu, -step, &cd, 1.0, &mut moved)?;
                rdm3(
                    gpu, sets, &moved, &eri, &mut e1, &mut e2, &mut e3, &mut work,
                )?;
                let half = 0.5 / step;
                axpby(gpu, -half, &e2, half, f3ca_t)?;
                axpby(gpu, -half, &e3, half, f3ac_t)?;
            } else {
                gpu.stream().zero(f3ca_t)?;
                gpu.stream().zero(f3ac_t)?;
            }
            // f3's share of (tu|vw).
            rdm3(
                gpu, sets, vector, eri_t, &mut e1, &mut e2, &mut e3, &mut work,
            )?;
            axpby(gpu, 1.0, &e2, 1.0, f3ca_t)?;
            axpby(gpu, 1.0, &e3, 1.0, f3ac_t)?;
        }

        // 4. The table, each term by its product rule.
        let per_electron = 1.0 / f.electrons as f64;
        for build in BUILDS {
            let out_dims = s.dims(build.out);
            let (out, others) = split(&mut runs, build.out);
            start(gpu, &s, build.from, &hd, out)?;
            for t in build.terms {
                let dims: Vec<_> = t.ops.iter().map(|&o| s.dims(o)).collect();
                let values: Vec<(Part<'_, f64>, &[usize])> = t
                    .ops
                    .iter()
                    .zip(&dims)
                    .map(|(&o, d)| (get(o), d.s()))
                    .collect();
                let dots: Vec<Part<'_, f64>> = t.ops.iter().map(|&o| others.get(o)).collect();
                let scale = match t.per_electron {
                    true => t.scale * per_electron,
                    false => t.scale,
                };
                let delta = match t.batched {
                    true => Some(get(F::DeltaA)),
                    false => t.delta.map(get),
                };
                term_into(
                    gpu,
                    (t.spec, t.batched),
                    &values,
                    Some(&dots),
                    delta,
                    scale,
                    (out, out_dims.s()),
                    &mut work,
                )?;
            }
        }

        // The walk's columns of the whole core's h1e_v_si and h1e_v_sir.
        for (field, whole, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
            let (out, others) = split(&mut runs, field);
            let from = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
            permute(
                gpu,
                1.0,
                (&others.get(whole), &from),
                0.0,
                (out, &Block::whole(&[rows, s.c])),
            )?;
        }

        // f's blocks' tangents, B_vv's out of Ḃ.
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        {
            let (fc, fv) = split_at_mut(&mut f_t, cw * cw);
            let (vv, vv_dot) = (&vv, &vv_dot);
            let runs = &runs;
            let at = |op: Op| match op {
                Op::Of(field) => get(field),
                Op::Vv => part(vv, 0, vv.len()),
            };
            let along = |op: Op| match op {
                Op::Of(field) => {
                    let r = &runs[field as usize];
                    part(r, 0, r.len())
                }
                Op::Vv => part(vv_dot, 0, vv_dot.len()),
            };
            let (mut fc, mut fv) = (fc, fv);
            f_blocks(
                gpu,
                &s,
                &hd,
                &at,
                Some(&along),
                [&mut fc, &mut fv],
                &mut work,
            )?;
        }

        // 5. ε's tangent down to the host.
        let core = read(gpu, host, &runs[F::EpsC as usize])?;
        let virt = read(gpu, host, &runs[F::EpsV as usize])?;
        let active = std::iter::repeat_n(0.0, a);
        epsilons.push(core.into_iter().chain(active).chain(virt).collect());
    }

    let value: &'v _ = value;
    let tangents: &'t _ = tangents;
    let first = outputs(&s, f, (value, 0), epsilon);
    let rest = epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| outputs(&s, f, (tangents, k * len), epsilon))
        .collect();
    Ok((first, rest))
}

/// The views of one set of outputs, [`Functional::outputs_len`] doubles in
/// [`Outputs`]' layout at `at` of `of`, with its ε.
fn outputs<'a>(
    s: &Shape,
    f: &Functional,
    (of, at): (&'a impl DeviceSlice<f64>, usize),
    epsilon: Vec<f64>,
) -> Outputs<'a> {
    let total = f.arrays_len();
    let core = s.cw * s.cw;
    Outputs {
        built: Built {
            shape: *s,
            arrays: part(of, at, total),
            epsilon,
        },
        f_core: part(of, at + total, core),
        f_virt: part(of, at + total + core, s.v * s.v),
    }
}
