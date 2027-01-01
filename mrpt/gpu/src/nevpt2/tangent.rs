//! Builds the forward tangent of the functional E(h, B, c)'s builders
//! (`docs/nevpt2_hessian.md`, "The parameter response and the tangent").
//!
//! It is the port of `cpp-final:src/nevpt2/gradient/tangent.cpp`'s
//! `builders_tangent` and its README's "The forward tangent of the
//! builders". [`builders_tangent`] builds every array the class walks read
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
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};

use self::first::{
    Ci, Dual, Point, Rdms, epsilon_down, f_tangent, f_value, integrals_tangent, own_tangent,
    table_tangent,
};
use self::scratch::{Spare, check, held_len, work_len};
use self::terms::vv_out;
use crate::functional::Functional;
use crate::nevpt2::adjoint::{Built, Field as F, Field, Shape, builders, cut};
#[cfg(doc)]
use crate::nevpt2::qd_adjoint;

mod first;
mod qd;
mod qd_second;
mod scratch;
mod second;
mod terms;

pub use self::qd::{
    QdOutputs, qd_builders_tangent, qd_builders_tangent_uniform, qd_outputs_len,
    qd_uniform_outputs_len,
};
pub use self::qd_second::qd_builders_second;
pub use self::second::builders_second;

impl Functional {
    /// The doubles of one set of [`builders_tangent`]'s outputs, the value's
    /// or a direction's: [`Functional::arrays_len`]'s arrays, then f's core
    /// block, `n_core²`, and its virtual block, `n_virt²`.
    ///
    /// ```
    /// use fb_mrpt::functional::Functional;
    /// use fb_mrpt::integrals::{Counts, TILE_BYTES};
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
    /// use fb_mrpt::functional::Functional;
    /// use fb_mrpt::integrals::{Counts, TILE_BYTES};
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

/// Holds one set of [`builders_tangent`]'s outputs, the value's or a
/// direction's.
///
/// They are the builders' arrays as [`builders`] lays them out, viewed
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

/// The state's own dm3, f3ca and f3ac tangents into their runs of `runs`
/// by [`own_tangent`], over the value's `eri` and (tu|vw)'s tangent read
/// from its run.
fn own_runs_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    ci: Ci<'_>,
    c: Dual<'_>,
    eri: Part<'_, f64>,
    runs: &mut [PartMut<'_, f64>],
    spare: &mut Spare<'_>,
    host: &mut Option<H>,
) -> Status {
    let (front, back) = runs.split_at_mut(F::Dm3 as usize);
    let [dm3_t, f3ca_t, f3ac_t, ..] = back else {
        return Err(Error::config(
            "nevpt2 builders' tangent: the RDMs' runs are not laid out",
        ));
    };
    let eri_t = &front[F::Eri as usize];
    let eri = Dual {
        value: eri,
        dot: part(eri_t, 0, eri_t.len()),
    };
    let out = Rdms {
        dm3: dm3_t,
        f3ca: f3ca_t,
        f3ac: f3ac_t,
    };
    own_tangent(gpu, ci, c, eri, out, spare, host)
}

/// Builds the builders' value at `(h_mo, b_mo, vector)` and its tangent
/// along each direction (the module's doc).
///
/// The point is `h_mo` (`Cᵀ h C`, `n_mo²` row-major), `b_mo` (B over every
/// orbital, `[p][q][Q]`) and the unit CI vector `vector` over `alpha` and
/// `beta` in the full layout, as [`builders`] takes them; directions
/// stacked, direction k's ḣ at `h_dot + k n_mo²`, Ḃ at `b_dot + k n_aux
/// n_mo²` in `b_mo`'s layout and ċ at `c_dot + k n_det`, as many as ḣ
/// holds. The value goes into `value` and direction k's tangent into
/// `tangents` at `k` [`Functional::outputs_len`], each in [`Outputs`]'
/// layout, on `gpu`'s stream, with `scratch` of
/// [`Functional::tangent_scratch`]'s doubles and a host end of its pinned
/// ones. It waits on the stream for each ε and each ‖ċ‖, and returns the
/// value's views and each direction's.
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
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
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
    let ci = Ci {
        alpha,
        beta,
        act: a,
        n_det32,
        tile_bytes: f.tile_bytes,
    };
    let vector = part(vector, 0, n_det);

    let (mut vv, mut rest) = split_at_mut(scratch, q * v * v);
    let (mut vv_dot, mut rest) = split_at_mut(&mut rest, q * v * v);
    let (more, mut rest) = split_at_mut(&mut rest, 3 * a6);
    let (junk, mut rest) = split_at_mut(&mut rest, a * a + a.pow(4));
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (norm, work) = split_at_mut(&mut rest, 1);
    let mut spare = Spare {
        more,
        junk,
        moved,
        norm,
        work,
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
            &mut spare.work,
        )?
        .epsilon;
        f_value(gpu, &s, &h_mo, &arrays, &vv, &mut f_out, &mut spare.work)?;
        epsilon
    };

    // Each direction's tangent.
    #[expect(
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
        let point = Point {
            s: &s,
            f,
            get: &get,
            vv: &vv,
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

        integrals_tangent(gpu, &s, get(F::Aa), &bd, &mut runs, &mut spare.work)?;
        let c = Dual {
            value: vector,
            dot: cd,
        };
        own_runs_tangent(gpu, ci, c, get(F::Eri), &mut runs, &mut spare, host)?;
        table_tangent(gpu, point, &hd, &mut runs, true, &mut spare.work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_tangent(gpu, point, &hd, &runs, &vv_dot, &mut f_t, &mut spare.work)?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let value: &'v _ = value;
    let tangents: &'t _ = tangents;
    let first = outputs(&s, f, value, 0, epsilon);
    let rest = epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| outputs(&s, f, tangents, k * len, epsilon))
        .collect();
    Ok((first, rest))
}

/// The views of one set of outputs, [`Functional::outputs_len`] doubles in
/// [`Outputs`]' layout at `at` of `of`, with its ε.
fn outputs<'a>(
    s: &Shape,
    f: &Functional,
    of: &'a impl DeviceSlice<f64>,
    at: usize,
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
