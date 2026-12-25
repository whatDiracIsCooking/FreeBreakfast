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
//! # Over a state average
//!
//! [`qd_builders_tangent`] is the same over [`qd_adjoint::builders`]'
//! arrays at the weights w (`docs/nevpt2_hessian.md`, "The parameter
//! response and the tangent"), along (ḣ, Ḃ, {ċ_r}) and, when a direction
//! carries one, the weights' tangent ẇ:
//!
//! - **The shared integrals** as above, once.
//! - **Each root's own RDMs** as above at (c_r, ċ_r), dm2 and dm1 dm3's
//!   traces.
//! - **Each ordered pair's** transition dm3, ⟨ċ_M|E E E|c_N⟩ +
//!   ⟨c_M|E E E|ċ_N⟩, by the bra/ket build for M < N and, for M > N, the
//!   pair (N, M)'s reversed (the reversal is linear, so the
//!   tangent of (I, J)'s reversed is (J, I)'s), dm2 and dm1 its traces; no
//!   f3, as the value has none.
//! - **γ_SA's tangent in the shared dm1**, then g, ε_SA and f^SA's blocks
//!   by the table's product rule over it, the traces left out:
//!
//! ```text
//! γ̇_SA = Σ_r w_r γ̇_r + Σ_r ẇ_r γ_r
//! ```
//!
//! The second sum is the dynamic weights' slot (`docs/nevpt2_hessian.md`,
//! "Dynamic weights"); with no ẇ it is absent, and the path is the
//! fixed-weight one. The weights are taken as given, never normalized, so
//! ẇ need not sum to zero.
//!
//! The shared dm3, f3ca, f3ac and dm2 are zero, as the value's
//! ([`qd_adjoint`]'s "The functional"), which no walk reads. At one root of
//! weight 1 every other shared array is [`builders_tangent`]'s through the
//! same operations.
//!
//! # The uniform perturber space
//!
//! [`qd_builders_tangent_uniform`] is [`qd_builders_tangent`] with every
//! ordered pair's transition f3ca and f3ac besides, value and tangent,
//! which a class's off-root Dyall block reads (`docs/nevpt2.md`, "The
//! uniform perturber space"); every other output is the state-specific
//! one's. The value's are the energy step's: (I, J)'s, I < J, by
//! `fb_ci::rdm::trans_rdm3_f3`, (J, I)'s by `intermediates::reversed_f3`
//! from them. Their tangents are exact:
//!
//! - **(I, J), I < J**: `trans_rdm3_f3` is bilinear in the bra and the ket
//!   and linear in (tu|vw), so the forward is its own tangent, at (ċ_I,
//!   c_J) and (c_I, ċ_J) over the value's (tu|vw), then at (c_I, c_J) over
//!   (tu|vw)'s tangent; the first two calls' dm3 is the pair's dm3 tangent,
//!   in place of the two `trans_rdm3`.
//! - **(J, I)**: [`qd_adjoint::reversed_f3_tangent`] at (I, J)'s value
//!   along (I, J)'s tangents just built, dm3 still the reversal of (I, J)'s.
//!
//! # The second tangent along a line
//!
//! [`builders_second`] and [`qd_builders_second`] are the second derivative
//! of the same outputs along the line `(h + s ḣ, B + s Ḃ, c + s ċ)` (and
//! `w + s ẇ`) at s = 0 (`docs/nevpt2_cubic.md`, "The second line
//! tangent"), from the value and the first tangents
//! [`builders_tangent`] or [`qd_builders_tangent`] wrote along the same
//! directions. The inputs are linear in s, so ḧ, B̈ and c̈ are zero: a
//! term `∏_k X_k` of the table gives
//!
//! ```text
//! (∏ X)̈ = Σ_k Ẍ_k ∏_(j≠k) X_j + 2 Σ_(i<k) Ẋ_i Ẋ_k ∏_(j≠i,k) X_j
//! ```
//!
//! each the forward's own einsum, run once per operand at its second
//! tangent and once per pair of operands at their first; the blocks, the
//! diagonals and the δs, linear in B or constant, have none, and every
//! output starts from zero, h entering linearly. h2e's is `2 Ḃ_aa Ḃ_aa`.
//! The RDMs are quadratic in c and f3 linear in (tu|vw), so
//!
//! ```text
//! dm3̈ = 2 ⟨ċ|E E E|ċ⟩
//! f3̈  = 2 f3(ċ; (tu|vw)) + 2 [f3(ċ, c; (tu|vw)̇) + f3(c, ċ; (tu|vw)̇)] + f3(c; (tu|vw)̈)
//! ```
//!
//! by `rdm3` at ċ (the bra/ket build at (ċ, ċ)), `trans_rdm3_f3` at
//! (ċ, c) and (c, ċ), and `rdm3` at c, its f3 kept: four builds a
//! direction, no stencil. A pair's transition dm3 is `2 ⟨ċ_M|E E E|ċ_N⟩`
//! by `trans_rdm3`, the reversed pair's its reversal, and
//! `γ̈_SA = Σ_r w_r γ̈_r + 2 Σ_r ẇ_r γ̇_r`. Every output is a polynomial of
//! degree at most five in s, so this is exact, as the five-point second
//! difference of the forward is.
//!
//! # All-electron, and the footprint
//!
//! No frozen core: the Hessian this feeds refuses one
//! (`docs/nevpt2_hessian.md`, "The decisions"). One set of outputs a
//! direction, [`Functional::outputs_len`] doubles, three `n_act⁶` arrays
//! among them, in the caller's `tangents` (and `seconds`): the caller sizes
//! the batch of directions from its budget and calls again for the next.
//! The second tangent takes the first's scratch. The scratch
//! holds B_vv and its tangent, the RDM tangents' second triple, and the
//! builders' own ([`Functional::tangent_scratch`]).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len, trans_rdm3, trans_rdm3_f3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{
    BUILDS, Built, Field, From, Functional, Shape, Space, builders, capped, cut, read, split,
    tile_of,
};
use super::intermediates::{einsum, einsum_scratch, quadratic, reversed_f3, reversed_f3_scratch};
use super::qd_adjoint::{self, QdBuilt, off_diagonal, own_len, traces};
use super::sc_adjoint::transition_len;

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
/// determinants: the most of the builders', `rdm3`'s at that tile capped
/// as the builders' (`adjoint::capped`), h2e's product rule's, f's terms'
/// and the f3 reversal's and its tangent's.
fn work_len(f: &Functional, n_det: usize) -> Result<usize> {
    let s = Shape::of(f);
    let aa = s.dims(F::Aa);
    let mut work = f
        .builders_scratch(n_det)?
        .0
        .max(capped(f.tile_bytes, n_det, |w| {
            rdm3_scratch_len(s.a, n_det, w, Parity::None)
        }))
        .max(einsum_scratch(H2E, &[aa.s(), aa.s()], &[s.a; 4])?)
        .max(reversed_f3_scratch(s.a)?);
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
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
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
    /// determinant capped at `tile_bytes` but never under one determinant's,
    /// h2e's product rule's, f's terms' and the f3 reversal's; and the host
    /// end, the builders'.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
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
/// direction's [`Built::inputs`] hold the walk's inputs' tangents, or from
/// [`builders_second`] their second tangents, its δ, a constant's, zero.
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
    // A permute, not `fb_recipes::axpby`, whose one fma rounds otherwise.
    let whole = Block::whole(&[from.len()]);
    permute(gpu, alpha, (from, &whole), beta, (to, &whole))
}

/// What a direction's RDM tangents hold beside the work: the second
/// triple (`n_act⁶` each), `trans_rdm3`'s dm1 and dm2 (dropped), the moved
/// vector and ‖ċ‖².
struct Spare<'a> {
    more: PartMut<'a, f64>,
    junk: PartMut<'a, f64>,
    moved: PartMut<'a, f64>,
    norm: PartMut<'a, f64>,
}

/// `scratch`'s length and the host end's against the most a tile of one
/// determinant takes, and `n_det` against the BLAS's 32-bit dispatch,
/// before anything is enqueued; `n_det` as the BLAS takes it.
fn check<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    f: &Functional,
    n_det: usize,
    scratch: usize,
    host: &Option<H>,
) -> Result<i32> {
    let need = held_len(&Shape::of(f), n_det) + work_len(f, 1)?;
    let pinned = f.builders_scratch(1)?.1.max(1);
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 builders' tangent: the scratch is {scratch} doubles and the host end {room}, \
             under the {need} and {pinned} a tile of one determinant takes"
        )));
    }
    // Not `blas_extent`, whose refusal is `Unsupported`.
    i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "nevpt2 builders' tangent: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })
}

/// The integrals' tangents into `runs` (the module's "Every builder term
/// by its product rule"): the blocks, B_cc's diagonal and B_vv's out of
/// `bd`, the δs zero, h2e's product rule over B_aa's value `aa`, and
/// (tu|vw)'s its permute.
fn integrals_tangent(
    gpu: &GpuResources,
    s: &Shape,
    aa: Part<'_, f64>,
    bd: &Part<'_, f64>,
    runs: &mut [PartMut<'_, f64>],
    work: &mut PartMut<'_, f64>,
) -> Status {
    let a = s.a;
    blocks_out(gpu, s, bd, runs)?;
    gpu.stream().zero(&mut runs[F::DeltaA as usize])?;
    gpu.stream().zero(&mut runs[F::DeltaC as usize])?;
    {
        let (out, others) = split(runs, F::H2e);
        gpu.stream().zero(out)?;
        let dims = s.dims(F::Aa);
        term_into(
            gpu,
            (H2E, false),
            &[(aa, dims.s()), (aa, dims.s())],
            Some(&[others.get(F::Aa), others.get(F::Aa)]),
            None,
            1.0,
            (out, &[a; 4]),
            work,
        )?;
    }
    let (out, others) = split(runs, F::Eri);
    let from = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
    permute(
        gpu,
        1.0,
        (&others.get(F::H2e), &from),
        0.0,
        (out, &Block::whole(&[a; 4])),
    )
}

/// The transition dm3's tangent into `out`, `⟨ḃ|E E E|k⟩ + ⟨b|E E E|k̇⟩`
/// at the bra `b` and the ket `k`, by `trans_rdm3` twice.
fn dm3_tangent(
    gpu: &GpuResources,
    (sets, a): ((&DeviceStringSet, &DeviceStringSet), usize),
    (bra, bra_dot): (Part<'_, f64>, Part<'_, f64>),
    (ket, ket_dot): (Part<'_, f64>, Part<'_, f64>),
    out: &mut PartMut<'_, f64>,
    spare: &mut Spare<'_>,
    (work, cap): (&mut PartMut<'_, f64>, usize),
) -> Status {
    let (mut e1, _) = split_at_mut(&mut spare.more, a.pow(6));
    let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a * a);
    let mut tile = tile_of(cap, work, ket.len(), |w| {
        rdm3_scratch_len(a, ket.len(), w, Parity::None)
    });
    trans_rdm3(
        gpu,
        sets,
        (&bra_dot, &ket),
        (Parity::None, Parity::None),
        (&mut j1, &mut j2, out),
        &mut tile,
    )?;
    trans_rdm3(
        gpu,
        sets,
        (&bra, &ket_dot),
        (Parity::None, Parity::None),
        (&mut j1, &mut j2, &mut e1),
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e1, 1.0, out)
}

/// A pair (I, J), I < J's transition dm3, f3ca and f3ac tangents into
/// `out` at the bra `b` and the ket `k` (the module's "The uniform
/// perturber space"): `trans_rdm3_f3` at (ḃ, k) and (b, k̇) over the
/// value's `eri`, then at (b, k) over its tangent `eri_t`, that call's dm3
/// dropped.
#[allow(
    clippy::too_many_arguments,
    reason = "the strings, the bra and the ket with their directions, (tu|vw) and its tangent, the three outputs, the spare and the work"
)]
fn pair_tangent(
    gpu: &GpuResources,
    (sets, a): ((&DeviceStringSet, &DeviceStringSet), usize),
    (bra, bra_dot): (Part<'_, f64>, Part<'_, f64>),
    (ket, ket_dot): (Part<'_, f64>, Part<'_, f64>),
    (eri, eri_t): (Part<'_, f64>, Part<'_, f64>),
    dm3_t: &mut PartMut<'_, f64>,
    (f3ca_t, f3ac_t): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    spare: &mut Spare<'_>,
    (work, cap): (&mut PartMut<'_, f64>, usize),
) -> Status {
    let a6 = a.pow(6);
    let none = (Parity::None, Parity::None);
    let (mut e1, mut rest) = split_at_mut(&mut spare.more, a6);
    let (mut e2, mut e3) = split_at_mut(&mut rest, a6);
    let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a * a);
    let mut tile = tile_of(cap, work, ket.len(), |w| {
        rdm3_scratch_len(a, ket.len(), w, Parity::None)
    });
    trans_rdm3_f3(
        gpu,
        sets,
        (&bra_dot, &ket),
        none,
        &eri,
        (&mut j1, &mut j2, dm3_t),
        (f3ca_t, f3ac_t),
        &mut tile,
    )?;
    trans_rdm3_f3(
        gpu,
        sets,
        (&bra, &ket_dot),
        none,
        &eri,
        (&mut j1, &mut j2, &mut e1),
        (&mut e2, &mut e3),
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e1, 1.0, dm3_t)?;
    axpby(gpu, 1.0, &e2, 1.0, f3ca_t)?;
    axpby(gpu, 1.0, &e3, 1.0, f3ac_t)?;
    trans_rdm3_f3(
        gpu,
        sets,
        (&bra, &ket),
        none,
        &eri_t,
        (&mut j1, &mut j2, &mut e1),
        (&mut e2, &mut e3),
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e2, 1.0, f3ca_t)?;
    axpby(gpu, 1.0, &e3, 1.0, f3ac_t)
}

/// One state's own dm3, f3ca and f3ac tangents into `out` at its vector
/// `c` along `cd` (the module's "The RDMs, exactly"): dm3 by
/// [`dm3_tangent`], f3's share of ċ by `rdm3`'s polarization at
/// `s ‖ċ‖ = 1` over the value's `eri`, then f3 at `eri_t`, (tu|vw)'s
/// tangent. It waits on the stream for ‖ċ‖.
#[allow(
    clippy::too_many_arguments,
    reason = "the strings, the vector and its direction, (tu|vw) and its tangent, the three outputs, the spare, the host end and the work"
)]
fn own_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (sets, a, n_det32): ((&DeviceStringSet, &DeviceStringSet), usize, i32),
    (c, cd): (Part<'_, f64>, Part<'_, f64>),
    (eri, eri_t): (Part<'_, f64>, Part<'_, f64>),
    [dm3_t, f3ca_t, f3ac_t]: [&mut PartMut<'_, f64>; 3],
    spare: &mut Spare<'_>,
    host: &mut Option<H>,
    (work, cap): (&mut PartMut<'_, f64>, usize),
) -> Status {
    dm3_tangent(gpu, (sets, a), (c, cd), (c, cd), dm3_t, spare, (work, cap))?;
    let a6 = a.pow(6);
    let (mut e1, mut rest) = split_at_mut(&mut spare.more, a6);
    let (mut e2, mut e3) = split_at_mut(&mut rest, a6);
    let (moved, norm) = (&mut spare.moved, &mut spare.norm);
    let mut tile = tile_of(cap, work, c.len(), |w| {
        rdm3_scratch_len(a, c.len(), w, Parity::None)
    });
    // A gemv, not `fb_recipes::dot`, which sums in another order.
    gpu.gemv(OP_T, n_det32, 1, 1.0, &cd, n_det32, &cd, 0.0, norm)?;
    let squared = read(gpu, host, &*norm)?[0];
    if squared > 0.0 {
        let step = 1.0 / squared.sqrt();
        let stream = gpu.stream();
        stream.copy_device(moved, &c)?;
        axpby(gpu, step, &cd, 1.0, moved)?;
        rdm3(
            gpu,
            sets,
            (&*moved, Parity::None),
            &eri,
            &mut e1,
            f3ca_t,
            f3ac_t,
            &mut tile,
        )?;
        stream.copy_device(moved, &c)?;
        axpby(gpu, -step, &cd, 1.0, moved)?;
        rdm3(
            gpu,
            sets,
            (&*moved, Parity::None),
            &eri,
            &mut e1,
            &mut e2,
            &mut e3,
            &mut tile,
        )?;
        let half = 0.5 / step;
        axpby(gpu, -half, &e2, half, f3ca_t)?;
        axpby(gpu, -half, &e3, half, f3ac_t)?;
    } else {
        gpu.stream().zero(f3ca_t)?;
        gpu.stream().zero(f3ac_t)?;
    }
    rdm3(
        gpu,
        sets,
        (&c, Parity::None),
        &eri_t,
        &mut e1,
        &mut e2,
        &mut e3,
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e2, 1.0, f3ca_t)?;
    axpby(gpu, 1.0, &e3, 1.0, f3ac_t)
}

/// Whether `field` has no second tangent along a line: B's blocks and
/// diagonals, linear in B, and the δs, constants.
fn linear(field: Field) -> bool {
    matches!(
        field,
        F::Aa | F::Ca | F::Va | F::Cv | F::Vc | F::Cc | F::Ccd | F::Vvd | F::DeltaA | F::DeltaC
    )
}

/// `out += scale · spec`'s second tangent along a line (the module's "The
/// second tangent along a line"): one call per operand `seconds` holds,
/// that operand's second tangent in its place, and one per pair of
/// operands at their `firsts`, at twice the scale, the others the
/// `values`.
#[allow(
    clippy::too_many_arguments,
    reason = "a term's string, kind, operands at three orders, identity and scale, the output and the scratch"
)]
fn term_second(
    gpu: &GpuResources,
    kind: (&str, bool),
    values: &[(Part<'_, f64>, &[usize])],
    (firsts, seconds): (&[Part<'_, f64>], &[Option<Part<'_, f64>>]),
    delta: Option<Part<'_, f64>>,
    scale: f64,
    (out, out_dims): (&mut PartMut<'_, f64>, &[usize]),
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    let n = values.len();
    for (k, second) in seconds.iter().enumerate() {
        if let Some(second) = *second {
            let mut operands = values.to_vec();
            operands[k].0 = second;
            term_into(
                gpu,
                kind,
                &operands,
                None,
                delta,
                scale,
                (out, out_dims),
                scratch,
            )?;
        }
    }
    for i in 0..n {
        for k in i + 1..n {
            let mut operands = values.to_vec();
            operands[i].0 = firsts[i];
            operands[k].0 = firsts[k];
            term_into(
                gpu,
                kind,
                &operands,
                None,
                delta,
                2.0 * scale,
                (out, out_dims),
                scratch,
            )?;
        }
    }
    Ok(())
}

/// The integrals' second tangents into `runs`: the blocks', the
/// diagonals' and the δs' zero, h2e's twice its gemm over B_aa's tangent
/// `aa_dot` twice, and (tu|vw)'s its permute.
fn integrals_second(
    gpu: &GpuResources,
    s: &Shape,
    aa_dot: Part<'_, f64>,
    runs: &mut [PartMut<'_, f64>],
    work: &mut PartMut<'_, f64>,
) -> Status {
    let stream = gpu.stream();
    for field in Field::ALL.into_iter().filter(|&f| linear(f)) {
        stream.zero(&mut runs[field as usize])?;
    }
    {
        let (out, _) = split(runs, F::H2e);
        stream.zero(out)?;
        let dims = s.dims(F::Aa);
        term_into(
            gpu,
            (H2E, false),
            &[(aa_dot, dims.s()), (aa_dot, dims.s())],
            None,
            None,
            2.0,
            (out, &[s.a; 4]),
            work,
        )?;
    }
    let (out, others) = split(runs, F::Eri);
    let from = Block::whole(&[s.a; 4]).permuted(&[0, 2, 1, 3]);
    permute(
        gpu,
        1.0,
        (&others.get(F::H2e), &from),
        0.0,
        (out, &Block::whole(&[s.a; 4])),
    )
}

/// One state's own dm3, f3ca and f3ac second tangents into `out` at its
/// vector `c` along `cd` (the module's "The second tangent along a
/// line"): `rdm3` at ċ over the value's `eri`, twice; `trans_rdm3_f3` at
/// (ċ, c) and (c, ċ) over its tangent `eri_t`, twice, their dm3 dropped;
/// `rdm3` at c over its second tangent `eri_s`, f3 kept.
#[allow(
    clippy::too_many_arguments,
    reason = "the strings, the vector and its direction, (tu|vw) at three orders, the three outputs, the spare and the work"
)]
fn own_second(
    gpu: &GpuResources,
    (sets, a): ((&DeviceStringSet, &DeviceStringSet), usize),
    (c, cd): (Part<'_, f64>, Part<'_, f64>),
    (eri, eri_t, eri_s): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    [dm3_s, f3ca_s, f3ac_s]: [&mut PartMut<'_, f64>; 3],
    spare: &mut Spare<'_>,
    (work, cap): (&mut PartMut<'_, f64>, usize),
) -> Status {
    let a6 = a.pow(6);
    let (mut e1, mut rest) = split_at_mut(&mut spare.more, a6);
    let (mut e2, mut e3) = split_at_mut(&mut rest, a6);
    let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a * a);
    let mut tile = tile_of(cap, work, c.len(), |w| {
        rdm3_scratch_len(a, c.len(), w, Parity::None)
    });
    rdm3(
        gpu,
        sets,
        (&cd, Parity::None),
        &eri,
        &mut e1,
        &mut e2,
        &mut e3,
        &mut tile,
    )?;
    axpby(gpu, 2.0, &e1, 0.0, dm3_s)?;
    axpby(gpu, 2.0, &e2, 0.0, f3ca_s)?;
    axpby(gpu, 2.0, &e3, 0.0, f3ac_s)?;
    for (bra, ket) in [(cd, c), (c, cd)] {
        trans_rdm3_f3(
            gpu,
            sets,
            (&bra, &ket),
            (Parity::None, Parity::None),
            &eri_t,
            (&mut j1, &mut j2, &mut e1),
            (&mut e2, &mut e3),
            &mut tile,
        )?;
        axpby(gpu, 2.0, &e2, 1.0, f3ca_s)?;
        axpby(gpu, 2.0, &e3, 1.0, f3ac_s)?;
    }
    rdm3(
        gpu,
        sets,
        (&c, Parity::None),
        &eri_s,
        &mut e1,
        &mut e2,
        &mut e3,
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e2, 1.0, f3ca_s)?;
    axpby(gpu, 1.0, &e3, 1.0, f3ac_s)
}

/// The table's second tangents into `runs`, each term by
/// [`term_second`] over the value's arrays `get`, the first tangents
/// `along` and the second ones in `runs`, every output started from zero,
/// the traces too when `traces`; then the walk's columns of the whole
/// core's `h1e_v_si` and `h1e_v_sir`.
fn table_second<'p>(
    gpu: &GpuResources,
    (s, f): (&Shape, &Functional),
    get: &dyn Fn(Field) -> Part<'p, f64>,
    along: &dyn Fn(Field) -> Part<'p, f64>,
    (runs, traces): (&mut [PartMut<'_, f64>], bool),
    work: &mut PartMut<'_, f64>,
) -> Status {
    let per_electron = 1.0 / f.electrons as f64;
    for build in BUILDS
        .iter()
        .filter(|b| traces || !matches!(b.out, F::Dm1 | F::Dm2))
    {
        let out_dims = s.dims(build.out);
        let (out, others) = split(runs, build.out);
        gpu.stream().zero(out)?;
        for t in build.terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| s.dims(o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, d)| (get(o), d.s()))
                .collect();
            let firsts: Vec<Part<'_, f64>> = t.ops.iter().map(|&o| along(o)).collect();
            let seconds: Vec<Option<Part<'_, f64>>> = t
                .ops
                .iter()
                .map(|&o| (!linear(o)).then(|| others.get(o)))
                .collect();
            let scale = match t.per_electron {
                true => t.scale * per_electron,
                false => t.scale,
            };
            let delta = match t.batched {
                true => Some(get(F::DeltaA)),
                false => t.delta.map(get),
            };
            term_second(
                gpu,
                (t.spec, t.batched),
                &values,
                (&firsts, &seconds),
                delta,
                scale,
                (out, out_dims.s()),
                work,
            )?;
        }
    }
    correlated_columns(gpu, s, runs)
}

/// f's blocks' second tangents into `f_s`, `(f_core, f_virt)` back to
/// back: each term by [`term_second`] over the value's arrays `get` with
/// B_vv `vv`, the first tangents `along` with B_vv's `vv_dot`, and the
/// second ones in `runs`, B_vv's zero.
fn f_second<'p>(
    gpu: &GpuResources,
    s: &Shape,
    (get, vv): (&dyn Fn(Field) -> Part<'p, f64>, &PartMut<'_, f64>),
    (along, vv_dot): (&dyn Fn(Field) -> Part<'p, f64>, &PartMut<'_, f64>),
    runs: &[PartMut<'_, f64>],
    f_s: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (mut fc, mut fv) = split_at_mut(f_s, s.cw * s.cw);
    let mut fv = part_mut(&mut fv, 0, s.v * s.v);
    for ((space, terms), out) in F_BLOCKS.into_iter().zip([&mut fc, &mut fv]) {
        gpu.stream().zero(out)?;
        let (_, n) = s.space(space);
        for t in terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| op_dims(s, o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, (d, r))| {
                    let at = match o {
                        Op::Of(field) => get(field),
                        Op::Vv => part(vv, 0, vv.len()),
                    };
                    (at, &d[..*r])
                })
                .collect();
            let firsts: Vec<Part<'_, f64>> = t
                .ops
                .iter()
                .map(|&o| match o {
                    Op::Of(field) => along(field),
                    Op::Vv => part(vv_dot, 0, vv_dot.len()),
                })
                .collect();
            let seconds: Vec<Option<Part<'_, f64>>> = t
                .ops
                .iter()
                .map(|&o| match o {
                    Op::Of(field) if !linear(field) => {
                        let r = &runs[field as usize];
                        Some(part(r, 0, r.len()))
                    }
                    _ => None,
                })
                .collect();
            term_second(
                gpu,
                (t.spec, false),
                &values,
                (&firsts, &seconds),
                None,
                t.scale,
                (out, &[n, n]),
                work,
            )?;
        }
    }
    Ok(())
}

/// The table's tangents into `runs`, each term by its product rule over
/// the value's arrays `get` and the tangents in `runs`, every output
/// started from its block or diagonal of `hd`, the traces too when
/// `traces`; then the walk's columns of the whole core's `h1e_v_si` and
/// `h1e_v_sir`.
fn table_tangent<'p>(
    gpu: &GpuResources,
    (s, f): (&Shape, &Functional),
    get: &dyn Fn(Field) -> Part<'p, f64>,
    hd: &Part<'_, f64>,
    (runs, traces): (&mut [PartMut<'_, f64>], bool),
    work: &mut PartMut<'_, f64>,
) -> Status {
    let per_electron = 1.0 / f.electrons as f64;
    for build in BUILDS
        .iter()
        .filter(|b| traces || !matches!(b.out, F::Dm1 | F::Dm2))
    {
        let out_dims = s.dims(build.out);
        let (out, others) = split(runs, build.out);
        start(gpu, s, build.from, hd, out)?;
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
                work,
            )?;
        }
    }
    correlated_columns(gpu, s, runs)
}

/// The walk's columns of the whole core's `h1e_v_si` and `h1e_v_sir` in
/// `runs`, the correlated core's.
fn correlated_columns(gpu: &GpuResources, s: &Shape, runs: &mut [PartMut<'_, f64>]) -> Status {
    for (field, whole, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
        let (out, others) = split(runs, field);
        let from = Block::of(&[rows, s.cw], &[0, s.f], &[rows, s.c]);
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

/// f's blocks' tangents into `f_t`, `(f_core, f_virt)` back to back, from
/// `hd`, the value's arrays `get` with B_vv `vv`, and the tangents in
/// `runs` with B_vv's `vv_dot`.
#[allow(
    clippy::too_many_arguments,
    reason = "the shape, ḣ, the values and the tangents, each with B_vv, the output and the work"
)]
fn f_tangent<'p>(
    gpu: &GpuResources,
    s: &Shape,
    hd: &Part<'_, f64>,
    (get, vv): (&dyn Fn(Field) -> Part<'p, f64>, &PartMut<'_, f64>),
    (runs, vv_dot): (&[PartMut<'_, f64>], &PartMut<'_, f64>),
    f_t: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (mut fc, mut fv) = split_at_mut(f_t, s.cw * s.cw);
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
    f_blocks(gpu, s, hd, &at, Some(&along), [&mut fc, &mut fv], work)
}

/// ε's tangent over every orbital down to the host, 0 on the active.
fn epsilon_down<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    runs: &[PartMut<'_, f64>],
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    let core = read(gpu, host, &runs[F::EpsC as usize])?;
    let virt = read(gpu, host, &runs[F::EpsV as usize])?;
    let active = std::iter::repeat_n(0.0, s.a);
    Ok(core.into_iter().chain(active).chain(virt).collect())
}

/// f's blocks of the value into `f_out`, `(f_core, f_virt)` back to back,
/// over its `arrays` (γ's or γ_SA's in dm1) and B_vv `vv`.
fn f_value(
    gpu: &GpuResources,
    s: &Shape,
    h_mo: &Part<'_, f64>,
    (arrays, vv): (&PartMut<'_, f64>, &PartMut<'_, f64>),
    f_out: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (mut fc, mut fv) = split_at_mut(f_out, s.cw * s.cw);
    let get = |op: Op| match op {
        Op::Of(field) => {
            let (at, l) = s.run(field);
            part(arrays, at, l)
        }
        Op::Vv => part(vv, 0, vv.len()),
    };
    f_blocks(
        gpu,
        s,
        h_mo,
        &get,
        None,
        [&mut fc, &mut part_mut(&mut fv, 0, s.v * s.v)],
        work,
    )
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
    let (m, q, a, v) = (s.m(), s.q, s.a, s.v);
    let n_det = vector.len();
    let n_det32 = check(f, n_det, scratch.len(), host)?;
    let (m2, bq, a6) = (m * m, m * m * q, a.pow(6));
    let count = h_dot.len() / m2;
    let (total, len) = (f.arrays_len(), f.outputs_len());
    let sets = (alpha, beta);
    let vector = part(vector, 0, n_det);

    let (mut vv, mut rest) = split_at_mut(scratch, q * v * v);
    let (mut vv_dot, mut rest) = split_at_mut(&mut rest, q * v * v);
    let (more, mut rest) = split_at_mut(&mut rest, 3 * a6);
    let (junk, mut rest) = split_at_mut(&mut rest, a * a + a.pow(4));
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (norm, mut work) = split_at_mut(&mut rest, 1);
    let mut spare = Spare {
        more,
        junk,
        moved,
        norm,
    };
    vv_out(gpu, &s, &b_mo, &mut vv)?;

    // The value: the builders, then f's blocks over their arrays.
    let epsilon = {
        let (mut arrays, mut f_out) = split_at_mut(&mut *value, total);
        let epsilon = builders(
            gpu,
            f,
            (h_mo, b_mo),
            sets,
            // The Hessian's callers do not carry the roots' parity yet: none.
            (&vector, Parity::None),
            &mut arrays,
            host,
            &mut work,
        )?
        .epsilon;
        f_value(gpu, &s, &h_mo, (&arrays, &vv), &mut f_out, &mut work)?;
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

        integrals_tangent(gpu, &s, get(F::Aa), &bd, &mut runs, &mut work)?;
        {
            let (front, back) = runs.split_at_mut(F::Dm3 as usize);
            let [dm3_t, f3ca_t, f3ac_t, ..] = back else {
                return Err(Error::config(
                    "nevpt2 builders' tangent: the RDMs' runs are not laid out",
                ));
            };
            let eri_t = &front[F::Eri as usize];
            own_tangent(
                gpu,
                (sets, a, n_det32),
                (vector, cd),
                (get(F::Eri), part(eri_t, 0, eri_t.len())),
                [dm3_t, f3ca_t, f3ac_t],
                &mut spare,
                host,
                (&mut work, f.tile_bytes),
            )?;
        }
        table_tangent(gpu, (&s, f), &get, &hd, (&mut runs, true), &mut work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_tangent(
            gpu,
            &s,
            &hd,
            (&get, &vv),
            (&runs, &vv_dot),
            &mut f_t,
            &mut work,
        )?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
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

/// The second tangent of [`builders_tangent`]'s outputs along each of its
/// lines (the module's "The second tangent along a line"): `value` and
/// `tangents` that call's at `(h_mo, b_mo, vector)` along its directions,
/// whose Ḃ and ċ `b_dot` and `c_dot` stack as it stacks them (ḣ enters
/// through `tangents` alone). Direction k's second tangent goes into
/// `seconds` at `k` [`Functional::outputs_len`], in [`Outputs`]' layout,
/// on `gpu`'s stream, with `scratch` of [`Functional::tangent_scratch`]'s
/// doubles and a host end of its pinned ones. It waits on the stream for
/// each ε, and returns each direction's views.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::tangent_scratch`]'s at one determinant
/// past its held head, or an einsum the lowering refuses; `rdm3`'s,
/// `trans_rdm3_f3`'s; a permute's, a gemm's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(b_dot.len(), tangents.len() * f.counts.aux * f.n_mo() * f.n_mo()),
    "Ḃ is n_aux n_mo² a direction of the tangents'"
)]
#[debug_requires(
    eq!(c_dot.len(), tangents.len() * vector.len()),
    "ċ is the vector's length a direction of the tangents'"
)]
#[debug_requires(
    le!(tangents.len() * f.outputs_len(), seconds.len()),
    "seconds holds the outputs of every direction"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the directions, the value and its tangents, and the output"
)]
#[track_caller]
pub fn builders_second<'s, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    b_mo: Part<'_, f64>,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    (b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>),
    (value, tangents): (&Outputs<'_>, &[Outputs<'_>]),
    seconds: &'s mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<Outputs<'s>>> {
    let s = Shape::of(f);
    let (m, q, a, v) = (s.m(), s.q, s.a, s.v);
    let n_det = vector.len();
    check(f, n_det, scratch.len(), host)?;
    let (bq, a6) = (m * m * q, a.pow(6));
    let (total, len) = (f.arrays_len(), f.outputs_len());
    let sets = (alpha, beta);
    let vector = part(vector, 0, n_det);

    let (mut vv, mut rest) = split_at_mut(scratch, q * v * v);
    let (mut vv_dot, mut rest) = split_at_mut(&mut rest, q * v * v);
    let (more, mut rest) = split_at_mut(&mut rest, 3 * a6);
    let (junk, mut rest) = split_at_mut(&mut rest, a * a + a.pow(4));
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (norm, mut work) = split_at_mut(&mut rest, 1);
    let mut spare = Spare {
        more,
        junk,
        moved,
        norm,
    };
    vv_out(gpu, &s, &b_mo, &mut vv)?;
    let get = |field: Field| value.built.get(field);

    #[allow(
        clippy::disallowed_methods,
        reason = "each direction's ε, a double an inactive orbital"
    )]
    let mut epsilons = Vec::with_capacity(tangents.len());
    for (k, first) in tangents.iter().enumerate() {
        let along = |field: Field| first.built.get(field);
        let bd = part(&b_dot, k * bq, bq);
        let cd = part(&c_dot, k * n_det, n_det);
        let mut chunk = part_mut(seconds, k * len, len);
        let (mut arrays_s, mut f_s) = split_at_mut(&mut chunk, total);
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(&mut arrays_s, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        integrals_second(gpu, &s, along(F::Aa), &mut runs, &mut work)?;
        {
            let (front, back) = runs.split_at_mut(F::Dm3 as usize);
            let [dm3_s, f3ca_s, f3ac_s, ..] = back else {
                return Err(Error::config(
                    "nevpt2 builders' second tangent: the RDMs' runs are not laid out",
                ));
            };
            let eri_s = &front[F::Eri as usize];
            own_second(
                gpu,
                (sets, a),
                (vector, cd),
                (get(F::Eri), along(F::Eri), part(eri_s, 0, eri_s.len())),
                [dm3_s, f3ca_s, f3ac_s],
                &mut spare,
                (&mut work, f.tile_bytes),
            )?;
        }
        table_second(gpu, (&s, f), &get, &along, (&mut runs, true), &mut work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_second(
            gpu,
            &s,
            (&get, &vv),
            (&along, &vv_dot),
            &runs,
            &mut f_s,
            &mut work,
        )?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let seconds: &'s _ = seconds;
    Ok(epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| outputs(&s, f, (seconds, k * len), epsilon))
        .collect())
}

/// The doubles of one set of [`qd_builders_tangent`]'s outputs over
/// `roots` roots, the value's or a direction's: [`qd_adjoint::arrays_len`]'s
/// arrays (the shared ones, each root's own RDMs, each ordered pair's
/// transition ones), then f^SA's core block, `n_core²`, and its virtual
/// block, `n_virt²`.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_adjoint::arrays_len;
/// use fb_mcscf::nevpt2::tangent::qd_outputs_len;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// assert_eq!(qd_outputs_len(&f, 2), arrays_len(&f, 2).0 + 2 * 2 + 5 * 5);
/// assert_eq!(qd_outputs_len(&f, 1) - f.outputs_len(), arrays_len(&f, 1).0 - f.arrays_len());
/// ```
#[must_use]
pub fn qd_outputs_len(f: &Functional, roots: usize) -> usize {
    let s = Shape::of(f);
    qd_adjoint::arrays_len(f, roots).0 + s.cw * s.cw + s.v * s.v
}

/// The doubles of one set of [`qd_builders_tangent_uniform`]'s outputs
/// over `roots` roots: [`qd_outputs_len`]'s, then each ordered pair's
/// transition f3ca and f3ac, `2 n_act⁶` a pair.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::tangent::{qd_outputs_len, qd_uniform_outputs_len};
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// assert_eq!(qd_uniform_outputs_len(&f, 3), qd_outputs_len(&f, 3) + 6 * 2 * 4usize.pow(6));
/// assert_eq!(qd_uniform_outputs_len(&f, 1), qd_outputs_len(&f, 1));
/// ```
#[must_use]
pub fn qd_uniform_outputs_len(f: &Functional, roots: usize) -> usize {
    qd_outputs_len(f, roots) + pairs_f3s_len(f, roots)
}

/// Every ordered pair's f3ca and f3ac over `roots` roots.
fn pairs_f3s_len(f: &Functional, roots: usize) -> usize {
    roots * roots.saturating_sub(1) * 2 * f.counts.act.pow(6)
}

/// One set of [`qd_builders_tangent`]'s outputs, the value's or a
/// direction's: the shared arrays with f^SA's blocks, and the roots' and
/// the pairs' RDMs.
pub struct QdOutputs<'a> {
    /// The shared arrays, γ_SA in dm1 and ε_SA, f^SA's two blocks, or
    /// their tangents; dm2, dm3, f3ca and f3ac zero, which no walk
    /// reads.
    pub shared: Outputs<'a>,
    /// The same arrays with every root's own RDMs and every ordered pair's
    /// transition ones, [`QdBuilt::pairs`] the walk's inputs, or their
    /// tangents.
    pub qd: QdBuilt<'a>,
    /// The uniform space's every ordered pair's transition f3ca and f3ac,
    /// `n_act⁶` each, pair after pair in [`QdBuilt::pairs`]' order without
    /// its diagonal, or their tangents; `None` from
    /// [`qd_builders_tangent`].
    pub f3s: Option<Part<'a, f64>>,
}

/// The QD views of one set of outputs at `at` of `of` over `roots` roots,
/// with its ε: [`qd_uniform_outputs_len`]'s doubles when `uniform`, else
/// [`qd_outputs_len`]'s.
fn qd_outputs<'a>(
    s: &Shape,
    f: &Functional,
    (of, at, roots, uniform): (&'a impl DeviceSlice<f64>, usize, usize, bool),
    epsilon: Vec<f64>,
) -> QdOutputs<'a> {
    let total = f.arrays_len();
    let all = qd_adjoint::arrays_len(f, roots).0;
    let core = s.cw * s.cw;
    QdOutputs {
        shared: Outputs {
            built: Built {
                shape: *s,
                arrays: part(of, at, total),
                epsilon: epsilon.clone(),
            },
            f_core: part(of, at + all, core),
            f_virt: part(of, at + all + core, s.v * s.v),
        },
        qd: QdBuilt {
            built: Built {
                shape: *s,
                arrays: part(of, at, total),
                epsilon,
            },
            rdms: part(of, at + total, all - total),
            roots,
        },
        f3s: uniform.then(|| part(of, at + qd_outputs_len(f, roots), pairs_f3s_len(f, roots))),
    }
}

/// [`builders_tangent`] over a state average (the module's "Over a state
/// average"): the value of [`qd_adjoint::builders`] at `weights` over the
/// unit CI vectors `vectors` (root r at `[r n_det, (r + 1) n_det)`), with
/// f^SA's blocks, and its tangent along each direction, ḣ and Ḃ as
/// [`builders_tangent`] stacks them, every root's ċ_r at
/// `c_dot + (k n + r) n_det` (the vectors' layout a direction) and, with
/// `w_dot`, the weights' tangent ẇ_r at `w_dot[k n + r]`; with none, the
/// fixed-weight tangent. The value goes into `value` and direction k's
/// tangent into `tangents` at `k` [`qd_outputs_len`], each in
/// [`QdOutputs`]' layout, with `scratch` of
/// [`Functional::tangent_scratch`]'s doubles at one root's `n_det` and a
/// host end of its pinned ones. It waits on the stream for each ε and
/// each ‖ċ_r‖, and returns the value's views and each direction's.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a host
/// end under [`Functional::tangent_scratch`]'s at one determinant past its
/// held head, or an einsum the lowering refuses; [`qd_adjoint::builders`]',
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
    eq!(c_dot.len() * f.n_mo() * f.n_mo(), h_dot.len() * vectors.len()),
    "ċ is every root's vector a direction"
)]
#[debug_requires(
    eq!(
        w_dot.map_or(h_dot.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        h_dot.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(qd_outputs_len(f, weights.len()), value.len()),
    "value holds the outputs"
)]
#[debug_requires(
    le!(
        h_dot.len() / (f.n_mo() * f.n_mo()) * qd_outputs_len(f, weights.len()),
        tangents.len()
    ),
    "tangents holds the outputs of every direction"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the QD builders' arguments, the directions and the two outputs"
)]
#[track_caller]
pub fn qd_builders_tangent<'v, 't, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (h_dot, b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    w_dot: Option<&[f64]>,
    (value, tangents): (
        &'v mut impl DeviceSliceMut<f64>,
        &'t mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdOutputs<'v>, Vec<QdOutputs<'t>>)> {
    qd_tangent(
        gpu,
        (f, weights, false),
        (h_mo, b_mo),
        (alpha, beta),
        vectors,
        (h_dot, b_dot, c_dot),
        w_dot,
        (value, tangents),
        host,
        scratch,
    )
}

/// [`qd_builders_tangent`] under the uniform perturber space (the module's
/// "The uniform perturber space"): its outputs, then every ordered pair's
/// transition f3ca and f3ac, value and tangents, in [`QdOutputs::f3s`],
/// each set of outputs [`qd_uniform_outputs_len`] doubles; direction k's
/// at `k` of them in `tangents`.
///
/// # Errors
/// [`qd_builders_tangent`]'s, and `trans_rdm3_f3`'s and the f3 reversal's.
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
    eq!(c_dot.len() * f.n_mo() * f.n_mo(), h_dot.len() * vectors.len()),
    "ċ is every root's vector a direction"
)]
#[debug_requires(
    eq!(
        w_dot.map_or(h_dot.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        h_dot.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(qd_uniform_outputs_len(f, weights.len()), value.len()),
    "value holds the outputs"
)]
#[debug_requires(
    le!(
        h_dot.len() / (f.n_mo() * f.n_mo()) * qd_uniform_outputs_len(f, weights.len()),
        tangents.len()
    ),
    "tangents holds the outputs of every direction"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the QD builders' arguments, the directions and the two outputs"
)]
#[track_caller]
pub fn qd_builders_tangent_uniform<'v, 't, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (h_dot, b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    w_dot: Option<&[f64]>,
    (value, tangents): (
        &'v mut impl DeviceSliceMut<f64>,
        &'t mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdOutputs<'v>, Vec<QdOutputs<'t>>)> {
    qd_tangent(
        gpu,
        (f, weights, true),
        (h_mo, b_mo),
        (alpha, beta),
        vectors,
        (h_dot, b_dot, c_dot),
        w_dot,
        (value, tangents),
        host,
        scratch,
    )
}

/// The body of [`qd_builders_tangent`], and with `uniform` of
/// [`qd_builders_tangent_uniform`]: the state-specific outputs by the same
/// calls either way, the pairs' f3s besides when `uniform`.
#[allow(
    clippy::too_many_arguments,
    reason = "the QD builders' arguments, the directions and the two outputs"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the value, then per direction the integrals, the roots', the pairs', γ_SA, the table, f and ε, in order"
)]
#[track_caller]
fn qd_tangent<'v, 't, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (f, weights, uniform): (&Functional, &[f64], bool),
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (h_dot, b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    w_dot: Option<&[f64]>,
    (value, tangents): (
        &'v mut impl DeviceSliceMut<f64>,
        &'t mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdOutputs<'v>, Vec<QdOutputs<'t>>)> {
    let s = Shape::of(f);
    let (m, q, a, v) = (s.m(), s.q, s.a, s.v);
    let n = weights.len();
    let n_det = alpha.strings().len() * beta.strings().len();
    let n_det32 = check(f, n_det, scratch.len(), host)?;
    let (m2, bq, a2, a4, a6) = (m * m, m * m * q, a * a, a.pow(4), a.pow(6));
    let count = h_dot.len() / m2;
    let total = f.arrays_len();
    let all = qd_adjoint::arrays_len(f, n).0;
    let f_len = s.cw * s.cw + v * v;
    let len = match uniform {
        true => qd_uniform_outputs_len(f, n),
        false => qd_outputs_len(f, n),
    };
    let (own, pair) = (own_len(a), transition_len(a));
    let per_electron = 1.0 / f.electrons as f64;
    let sets = (alpha, beta);
    let none = (Parity::None, Parity::None);
    let c = |r: usize| part(vectors, r * n_det, n_det);
    // (I, J)'s place among the ordered pairs, I < J: (J, I)'s mirror.
    let mirror = |bra: usize, ket: usize| ket * (n - 1) + bra - 1;

    let (mut vv, mut rest) = split_at_mut(scratch, q * v * v);
    let (mut vv_dot, mut rest) = split_at_mut(&mut rest, q * v * v);
    let (more, mut rest) = split_at_mut(&mut rest, 3 * a6);
    let (junk, mut rest) = split_at_mut(&mut rest, a2 + a4);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (norm, mut work) = split_at_mut(&mut rest, 1);
    let mut spare = Spare {
        more,
        junk,
        moved,
        norm,
    };
    vv_out(gpu, &s, &b_mo, &mut vv)?;

    // The value: the QD builders, then f^SA's blocks over the shared
    // arrays, γ_SA in their dm1; under the uniform space the pairs' f3s.
    let epsilon = {
        let (mut arrays, mut f_out) = split_at_mut(&mut *value, all);
        let epsilon = qd_adjoint::builders(
            gpu,
            f,
            weights,
            (h_mo, b_mo),
            sets,
            // The Hessian's callers do not carry the roots' parity yet: none.
            (vectors, Parity::None),
            &mut arrays,
            host,
            &mut work,
        )?
        .epsilon()
        .to_vec();
        let shared = part_mut(&mut arrays, 0, total);
        f_value(gpu, &s, &h_mo, (&shared, &vv), &mut f_out, &mut work)?;
        if uniform {
            let (_, mut f3s) = split_at_mut(&mut f_out, f_len);
            let run = |field| {
                let (at, l) = s.run(field);
                part(&arrays, at, l)
            };
            let (eri, delta) = (run(F::Eri), run(F::DeltaA));
            for (p, (bra, ket)) in off_diagonal(n).enumerate() {
                let (before, mut from_p) = split_at_mut(&mut f3s, 2 * p * a6);
                let (mut ca, mut rest) = split_at_mut(&mut from_p, a6);
                let mut ac = part_mut(&mut rest, 0, a6);
                if bra > ket {
                    let at = mirror(bra, ket);
                    let dm3 = part(&arrays, total + n * own + at * pair + a2 + a4, a6);
                    let from = (
                        dm3,
                        part(&before, 2 * at * a6, a6),
                        part(&before, (2 * at + 1) * a6, a6),
                    );
                    reversed_f3(gpu, a, (eri, delta), from, (&mut ca, &mut ac), &mut work)?;
                } else {
                    let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a2);
                    let mut e1 = part_mut(&mut spare.more, 0, a6);
                    trans_rdm3_f3(
                        gpu,
                        sets,
                        (&c(bra), &c(ket)),
                        none,
                        &eri,
                        (&mut j1, &mut j2, &mut e1),
                        (&mut ca, &mut ac),
                        &mut tile_of(f.tile_bytes, &mut work, n_det, |w| {
                            rdm3_scratch_len(a, n_det, w, Parity::None)
                        }),
                    )?;
                }
            }
        }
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
        let rdms = part(&*value, total, all - total);
        let get = |field: Field| {
            let (at, l) = s.run(field);
            part(&values, at, l)
        };
        let hd = part(&h_dot, k * m2, m2);
        let bd = part(&b_dot, k * bq, bq);
        let cd = |r: usize| part(&c_dot, (k * n + r) * n_det, n_det);
        let mut chunk = part_mut(tangents, k * len, len);
        let (mut shared_t, mut rest) = split_at_mut(&mut chunk, total);
        let (mut rdms_t, mut rest) = split_at_mut(&mut rest, all - total);
        let (mut f_t, mut f3s_t) = split_at_mut(&mut rest, f_len);
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(&mut shared_t, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        integrals_tangent(gpu, &s, get(F::Aa), &bd, &mut runs, &mut work)?;
        let eri_t = &runs[F::Eri as usize];
        let eri_t = part(eri_t, 0, eri_t.len());
        // Each root's own RDMs, dm2 and dm1 dm3's traces.
        for r in 0..n {
            let mut block = part_mut(&mut rdms_t, r * own, own);
            let (mut dm12, mut rest) = split_at_mut(&mut block, a2 + a4);
            let (mut dm3, mut rest) = split_at_mut(&mut rest, a6);
            let (mut f3ca, mut f3ac) = split_at_mut(&mut rest, a6);
            own_tangent(
                gpu,
                (sets, a, n_det32),
                (c(r), cd(r)),
                (get(F::Eri), eri_t),
                [&mut dm3, &mut f3ca, &mut f3ac],
                &mut spare,
                host,
                (&mut work, f.tile_bytes),
            )?;
            traces(
                gpu,
                (a, per_electron),
                get(F::DeltaA),
                part(&dm3, 0, a6),
                &mut dm12,
                &mut work,
            )?;
        }
        // Each ordered pair's transition RDMs: a pair (J, I) with J > I
        // its (I, J)'s dm3 tangent reversed (#4004), the tangent of the
        // reversal [`qd_adjoint::reversed`] carries, through the spare's
        // a⁶; the traces of either. Under the uniform space the pair's
        // f3s besides, (I, J)'s dm3 with them.
        for (p, (bra, ket)) in off_diagonal(n).enumerate() {
            let (before, mut from_p) = split_at_mut(&mut rdms_t, n * own + p * pair);
            let mut block = part_mut(&mut from_p, 0, pair);
            let (mut dm12, mut dm3) = split_at_mut(&mut block, a2 + a4);
            let mut dm3 = part_mut(&mut dm3, 0, a6);
            if bra > ket {
                let at = mirror(bra, ket);
                let from_at = n * own + at * pair + a2 + a4;
                let from = part(&before, from_at, a6);
                let mut tmp = part_mut(&mut spare.more, 0, a6);
                qd_adjoint::reversed(gpu, a, &from, &mut tmp, &mut dm3)?;
                if uniform {
                    let (f3s_before, mut from_p) = split_at_mut(&mut f3s_t, 2 * p * a6);
                    let (mut ca, mut rest) = split_at_mut(&mut from_p, a6);
                    let mut ac = part_mut(&mut rest, 0, a6);
                    let dot = (
                        eri_t,
                        part(&before, from_at, a6),
                        part(&f3s_before, 2 * at * a6, a6),
                        part(&f3s_before, (2 * at + 1) * a6, a6),
                    );
                    qd_adjoint::reversed_f3_tangent(
                        gpu,
                        a,
                        (get(F::Eri), get(F::DeltaA)),
                        part(&rdms, from_at, a6),
                        dot,
                        (&mut ca, &mut ac),
                        &mut work,
                    )?;
                }
            } else if uniform {
                let mut from_p = part_mut(&mut f3s_t, 2 * p * a6, 2 * a6);
                let (mut ca, mut ac) = split_at_mut(&mut from_p, a6);
                pair_tangent(
                    gpu,
                    (sets, a),
                    (c(bra), cd(bra)),
                    (c(ket), cd(ket)),
                    (get(F::Eri), eri_t),
                    &mut dm3,
                    (&mut ca, &mut ac),
                    &mut spare,
                    (&mut work, f.tile_bytes),
                )?;
            } else {
                dm3_tangent(
                    gpu,
                    (sets, a),
                    (c(bra), cd(bra)),
                    (c(ket), cd(ket)),
                    &mut dm3,
                    &mut spare,
                    (&mut work, f.tile_bytes),
                )?;
            }
            traces(
                gpu,
                (a, per_electron),
                get(F::DeltaA),
                part(&dm3, 0, a6),
                &mut dm12,
                &mut work,
            )?;
        }
        // The shared RDMs: zero, as the value's, and γ̇_SA in dm1.
        {
            let stream = gpu.stream();
            for field in [F::Dm2, F::Dm3, F::F3ca, F::F3ac] {
                stream.zero(&mut runs[field as usize])?;
            }
            let square = Block::whole(&[a, a]);
            let gamma = &mut runs[F::Dm1 as usize];
            stream.zero(gamma)?;
            for (r, &w) in weights.iter().enumerate() {
                let dot = part(&rdms_t, r * own, a2);
                permute(gpu, w, (&dot, &square), 1.0, (gamma, &square))?;
                if let Some(w_dot) = w_dot {
                    let at = part(&rdms, r * own, a2);
                    permute(gpu, w_dot[k * n + r], (&at, &square), 1.0, (gamma, &square))?;
                }
            }
        }
        table_tangent(gpu, (&s, f), &get, &hd, (&mut runs, false), &mut work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_tangent(
            gpu,
            &s,
            &hd,
            (&get, &vv),
            (&runs, &vv_dot),
            &mut f_t,
            &mut work,
        )?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let value: &'v _ = value;
    let tangents: &'t _ = tangents;
    let first = qd_outputs(&s, f, (value, 0, n, uniform), epsilon);
    let rest = epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| qd_outputs(&s, f, (tangents, k * len, n, uniform), epsilon))
        .collect();
    Ok((first, rest))
}

/// [`builders_second`] over a state average (the module's "Over a state
/// average" and "The second tangent along a line"): `value` and
/// `tangents` [`qd_builders_tangent`]'s at `weights` over the unit CI
/// vectors `vectors` along its directions, whose Ḃ, every root's ċ_r and,
/// with `w_dot`, ẇ, `b_dot`, `c_dot` and `w_dot` stack as it stacks them.
/// Direction k's second tangent goes into `seconds` at `k`
/// [`qd_outputs_len`], in [`QdOutputs`]' layout ([`QdOutputs::f3s`]
/// `None`), with `scratch` of [`Functional::tangent_scratch`]'s doubles at
/// one root's `n_det` and a host end of its pinned ones. It waits on the
/// stream for each ε, and returns each direction's views.
///
/// # Errors
/// [`builders_second`]'s, and `trans_rdm3`'s and the reversal's.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(b_dot.len(), tangents.len() * f.counts.aux * f.n_mo() * f.n_mo()),
    "Ḃ is n_aux n_mo² a direction of the tangents'"
)]
#[debug_requires(
    eq!(c_dot.len(), tangents.len() * vectors.len()),
    "ċ is every root's vector a direction of the tangents'"
)]
#[debug_requires(
    eq!(
        w_dot.map_or(tangents.len() * weights.len(), <[f64]>::len),
        tangents.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(tangents.len() * qd_outputs_len(f, weights.len()), seconds.len()),
    "seconds holds the outputs of every direction"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the directions, the value and its tangents, and the output"
)]
#[allow(
    clippy::too_many_lines,
    reason = "per direction the integrals, the roots', the pairs', γ_SA, the table, f and ε, in order"
)]
#[track_caller]
pub fn qd_builders_second<'s, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    b_mo: Part<'_, f64>,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>),
    w_dot: Option<&[f64]>,
    (value, tangents): (&QdOutputs<'_>, &[QdOutputs<'_>]),
    seconds: &'s mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<QdOutputs<'s>>> {
    let s = Shape::of(f);
    let (m, q, a, v) = (s.m(), s.q, s.a, s.v);
    let n = weights.len();
    let n_det = alpha.strings().len() * beta.strings().len();
    check(f, n_det, scratch.len(), host)?;
    let (bq, a2, a4, a6) = (m * m * q, a * a, a.pow(4), a.pow(6));
    let total = f.arrays_len();
    let all = qd_adjoint::arrays_len(f, n).0;
    let f_len = s.cw * s.cw + v * v;
    let len = qd_outputs_len(f, n);
    let (own, pair) = (own_len(a), transition_len(a));
    let per_electron = 1.0 / f.electrons as f64;
    let sets = (alpha, beta);
    let c = |r: usize| part(vectors, r * n_det, n_det);
    // (I, J)'s place among the ordered pairs, I < J: (J, I)'s mirror.
    let mirror = |bra: usize, ket: usize| ket * (n - 1) + bra - 1;

    let (mut vv, mut rest) = split_at_mut(scratch, q * v * v);
    let (mut vv_dot, mut rest) = split_at_mut(&mut rest, q * v * v);
    let (more, mut rest) = split_at_mut(&mut rest, 3 * a6);
    let (junk, mut rest) = split_at_mut(&mut rest, a2 + a4);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (norm, mut work) = split_at_mut(&mut rest, 1);
    let mut spare = Spare {
        more,
        junk,
        moved,
        norm,
    };
    vv_out(gpu, &s, &b_mo, &mut vv)?;
    let get = |field: Field| value.shared.built.get(field);

    #[allow(
        clippy::disallowed_methods,
        reason = "each direction's ε, a double an inactive orbital"
    )]
    let mut epsilons = Vec::with_capacity(tangents.len());
    for (k, first) in tangents.iter().enumerate() {
        let along = |field: Field| first.shared.built.get(field);
        let rdms_t = first.qd.rdms;
        let bd = part(&b_dot, k * bq, bq);
        let cd = |r: usize| part(&c_dot, (k * n + r) * n_det, n_det);
        let mut chunk = part_mut(seconds, k * len, len);
        let (mut shared_s, mut rest) = split_at_mut(&mut chunk, total);
        let (mut rdms_s, mut rest) = split_at_mut(&mut rest, all - total);
        let mut f_s = part_mut(&mut rest, 0, f_len);
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(&mut shared_s, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        integrals_second(gpu, &s, along(F::Aa), &mut runs, &mut work)?;
        let eri_s = &runs[F::Eri as usize];
        let eri_s = part(eri_s, 0, eri_s.len());
        // Each root's own RDMs, dm2 and dm1 dm3's traces.
        for r in 0..n {
            let mut block = part_mut(&mut rdms_s, r * own, own);
            let (mut dm12, mut rest) = split_at_mut(&mut block, a2 + a4);
            let (mut dm3, mut rest) = split_at_mut(&mut rest, a6);
            let (mut f3ca, mut f3ac) = split_at_mut(&mut rest, a6);
            own_second(
                gpu,
                (sets, a),
                (c(r), cd(r)),
                (get(F::Eri), along(F::Eri), eri_s),
                [&mut dm3, &mut f3ca, &mut f3ac],
                &mut spare,
                (&mut work, f.tile_bytes),
            )?;
            traces(
                gpu,
                (a, per_electron),
                get(F::DeltaA),
                part(&dm3, 0, a6),
                &mut dm12,
                &mut work,
            )?;
        }
        // Each ordered pair's transition RDMs: (I, J), I < J, twice the
        // bra/ket build at (ċ_I, ċ_J); (J, I) its reversal; the traces of
        // either.
        for (p, (bra, ket)) in off_diagonal(n).enumerate() {
            let (before, mut from_p) = split_at_mut(&mut rdms_s, n * own + p * pair);
            let mut block = part_mut(&mut from_p, 0, pair);
            let (mut dm12, mut dm3) = split_at_mut(&mut block, a2 + a4);
            let mut dm3 = part_mut(&mut dm3, 0, a6);
            if bra > ket {
                let from = part(&before, n * own + mirror(bra, ket) * pair + a2 + a4, a6);
                let mut tmp = part_mut(&mut spare.more, 0, a6);
                qd_adjoint::reversed(gpu, a, &from, &mut tmp, &mut dm3)?;
            } else {
                let (mut e1, _) = split_at_mut(&mut spare.more, a6);
                let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a2);
                trans_rdm3(
                    gpu,
                    sets,
                    (&cd(bra), &cd(ket)),
                    (Parity::None, Parity::None),
                    (&mut j1, &mut j2, &mut e1),
                    &mut tile_of(f.tile_bytes, &mut work, n_det, |w| {
                        rdm3_scratch_len(a, n_det, w, Parity::None)
                    }),
                )?;
                axpby(gpu, 2.0, &e1, 0.0, &mut dm3)?;
            }
            traces(
                gpu,
                (a, per_electron),
                get(F::DeltaA),
                part(&dm3, 0, a6),
                &mut dm12,
                &mut work,
            )?;
        }
        // The shared RDMs: zero, as the value's, and γ̈_SA in dm1.
        {
            let stream = gpu.stream();
            for field in [F::Dm2, F::Dm3, F::F3ca, F::F3ac] {
                stream.zero(&mut runs[field as usize])?;
            }
            let square = Block::whole(&[a, a]);
            let gamma = &mut runs[F::Dm1 as usize];
            stream.zero(gamma)?;
            for (r, &w) in weights.iter().enumerate() {
                let at = part(&rdms_s, r * own, a2);
                permute(gpu, w, (&at, &square), 1.0, (gamma, &square))?;
                if let Some(w_dot) = w_dot {
                    let dot = part(&rdms_t, r * own, a2);
                    let twice = 2.0 * w_dot[k * n + r];
                    permute(gpu, twice, (&dot, &square), 1.0, (gamma, &square))?;
                }
            }
        }
        table_second(gpu, (&s, f), &get, &along, (&mut runs, false), &mut work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_second(
            gpu,
            &s,
            (&get, &vv),
            (&along, &vv_dot),
            &runs,
            &mut f_s,
            &mut work,
        )?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let seconds: &'s _ = seconds;
    Ok(epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| qd_outputs(&s, f, (seconds, k * len, n, false), epsilon))
        .collect())
}
