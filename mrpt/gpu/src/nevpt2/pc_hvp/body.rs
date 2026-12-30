//! Runs a ket's product with its bras: the one body of the one-root product
//! and PC-QD's.
//!
//! # Exact by degree, not a difference
//!
//! Along a line of the inputs ([`EnergyInputs`] and the five B blocks) at
//! U and the multipliers held, the slabs are quadratic in B, S, K and the
//! intermediates they are regrouped from of degree at most two, y = Uᵀ S x
//! of degree at most four and the bars of degree at most five, and Δ is
//! linear in the orbital energies. So the derivative along ẋ of each of
//! them is
//!
//! ```text
//! Σ_k w_k (A(x + k s ẋ) − A(x − k s ẋ)) / 2ks,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//! ```
//!
//! **exactly**, [`super::super::sc_hvp`]'s weights, its line and its step: a derivative, not a
//! finite-difference approximation, with no truncation and no generated
//! reference; `s` is chosen for rounding alone, the power of two nearest an
//! eighth of the smallest ‖x‖ / ‖ẋ‖ over the groups ẋ moves (B; `h1e`,
//! `h2e` and the `h1e_v`; the RDMs and f3; the orbital energies). The six
//! fixed walks at the shifted inputs, each at its rung's share of the base
//! multipliers (the bars are linear in them), give the bars' term and,
//! from what each read, ẏ and Δ̇. Each shifted walk builds its own S, K
//! and S₁; the walk at the base inputs reads the base walk's ("One set of
//! matrices at the base inputs", the energy README's). It does **not**
//! hold for the multipliers, which is why their tangent is written
//! analytically.
//!
//! **Ṡ and K̇ are not the rungs'** but their own central polarization,
//! `(A(x + s_m ẋ) − A(x − s_m ẋ)) / 2 s_m`, exact since S and K are of
//! degree at most two along the line, at `s_m` the power of two nearest
//! the smallest ‖x‖ / ‖ẋ‖ over the integrals and the RDMs (`cpp-final`'s
//! `pc_solve_tangent`, `tangent_steps` and `polarization_step`). The two
//! carry different rounding into `Ṡ′ = Uᵀ Ṡ U`, whose thin modes amplify
//! it by 1 / kept: the six rungs at an eighth of the ratio carry about
//! Σ |w_k| / k · 8 ≈ 15 times a build's rounding over the tangent's
//! scale, the polarization about one. At a class kept near 1e-8 rungs at a 64th,
//! 117 times, left the product asymmetric by 1e-11 of its largest term,
//! `h2co_skew_ccpvdz_sa3_weighted`'s state 1 Hessian by 6e-9 of its
//! largest element against the page's 1e-9; the polarization's by 6e-11.
//! Then `Ṡ′ = Uᵀ Ṡ U` and `K̇′`.
//!
//! Seven fixed walks a direction, and two builds of S, K and S₁ (and the
//! kept span's rotation's four, below).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part,
    part_mut, split_at_mut,
};

use super::super::pc::{dispatch, relative_cut};
use super::super::pc_adjoint::{Held, HeldField, matrices_len, transition_matrices_len};
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::super::sc_hvp::{line_step, shifted_lens};
use super::algebra::{algebra_len, put};
use super::energy::{ENTRY, Rotation, TAKEN};
#[cfg(doc)]
use super::energy::{class_energy_hvp_at, couplings_hvp_scratch};
mod walks;

use crate::class::{Batch, Class, shares, sizes, tuples};
use crate::integrals::{Counts, MoBlocks};

/// Runs [`class_energy_hvp_at`] of the ket `inputs` at its weight `W̄_JJ`
/// with its `bras` beside it (the module's "PC-QD").
///
/// Each bra is the pair (J, I)'s transition entry and its `W̄_IJ`, as
/// [`class_couplings_walk`](super::super::pc_adjoint::class_couplings_walk) takes
/// them. It is the tangent along `direction`, the blocks', the ket's and
/// each bra's entry's tangents in `bras`' order, of every bar that walk
/// gives at `floor` at the weights held, added onto `bars`, Λ's onto
/// `lambda` and each bra's transition dm1, dm2 and dm3 bars' onto its set
/// of `pair_bars`, laid as that walk lays them. `base` is that walk's own
/// walk at `inputs` and `bras` at `floor`, its report on, and the S, K and
/// S₁ it kept with each bra's S^(J,I) and S₁^(J,I) after them
/// ([`transition_matrices_len`] each), which every walk at the base inputs
/// reads. A bra's shared fields (the integrals, the `h1e_v` and the
/// orbital energies) are its entry's own, each moved along its own
/// direction, so a caller gives every entry the same shared tangent.
/// `scratch` and `host` hold [`couplings_hvp_scratch`]'s doubles at the
/// bras' count, `info` and `host_info` one `i32` each. With no bra and
/// `W̄_JJ` 1 it is [`class_energy_hvp_at`]'s arithmetic.
///
/// # Errors
/// [`class_energy_hvp_at`]'s; `InvalidConfig` for a direction count that
/// is not the bras', a `base` without each bra's `y_{I←J}` and `ȳ`, base
/// matrices not the ket's and every bra's, or
/// [`Rotation::Out`] beside a bra (PC-QD always takes the kept span's
/// rotation).
///
/// # Panics
/// [`class_energy_hvp_at`]'s.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(eq!(ket.0.0.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(ket.0.0.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    direction.1.e_core.len() == counts.core && direction.1.e_virt.len() == counts.virt,
    "the direction's orbital energies are n_core and n_virt long"
)]
#[debug_requires(
    direction.1.h1e.len() == ket.0.0.h1e.len()
        && direction.1.h2e.len() == ket.0.0.h2e.len()
        && direction.1.h1e_v_sr.len() == ket.0.0.h1e_v_sr.len()
        && direction.1.h1e_v_si.len() == ket.0.0.h1e_v_si.len()
        && direction.1.h1e_v_sir.len() == ket.0.0.h1e_v_sir.len()
        && direction.1.dm1.len() == ket.0.0.dm1.len()
        && direction.1.dm2.len() == ket.0.0.dm2.len()
        && direction.1.dm3.len() == ket.0.0.dm3.len()
        && direction.1.f3ca.len() == ket.0.0.f3ca.len()
        && direction.1.f3ac.len() == ket.0.0.f3ac.len(),
    "each of the direction's fields is its input's length"
)]
#[debug_requires(
    ket.1.iter().zip(direction.2).all(|((b, _), d)| {
        d.dm1.len() == b.dm1.len() && d.dm2.len() == b.dm2.len() && d.dm3.len() == b.dm3.len()
    }),
    "each bra's direction's RDMs are its entry's lengths"
)]
#[debug_requires(
    direction.0.aa.len() == blocks.aa.len()
        && direction.0.ca.len() == blocks.ca.len()
        && direction.0.va.len() == blocks.va.len()
        && direction.0.cv.len() == blocks.cv.len()
        && direction.0.vc.len() == blocks.vc.len(),
    "each of the direction's blocks is its block's length"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn class_couplings_hvp_at<B, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    ket: ((&EnergyInputs<'_>, f64), &[(&EnergyInputs<'_>, f64)]),
    direction: (
        &MoBlocks<impl DeviceSlice<f64>>,
        &EnergyInputs<'_>,
        &[&EnergyInputs<'_>],
    ),
    (batch, floor, rotation): (Batch, f64, Rotation),
    (base, base_matrices): (&Held<B>, Part<'_, f64>),
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let ((inputs, weight), bras) = ket;
    let (dot_blocks, dot_inputs, dot_bras) = direction;
    let given = Given {
        gpu,
        class,
        counts,
        blocks,
        inputs,
        weight,
        bras,
        dot_blocks,
        dot_inputs,
        dot_bras,
        batch,
        base,
        base_matrices,
    };
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let n = given.extents(floor, rotation, scratch.len(), host_len)?;
    let weights: Vec<f64> = bras.iter().map(|&(_, w)| w).collect();
    let (held, mut rest) = split_at_mut(scratch, n.shifted_len);
    let (mats, mut rest) = split_at_mut(&mut rest, n.mats_len);
    let (mut alg, mut work) = split_at_mut(&mut rest, n.alg_len);
    let Some(s) = given.rung_step(host, &mut work)? else {
        return Ok(());
    };

    // The product's d² algebra on the device (the module's "On the
    // device"): the base walk's U, V, M and M_Δ, the held sets' M and M_Δ,
    // Ṡ and K̇, then Ṡ′ and K̇′, the kept span's matrices and
    // seven tiles, all `d²`, and the one a sum by gemm reads.
    let (d, m) = (n.d, n.m);
    let d2 = d * d;
    let (di, mi, d2i) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, d2)?,
    );
    let (mut one, mut rest) = split_at_mut(&mut alg, 1);
    let (mut ub, mut rest) = split_at_mut(&mut rest, d2);
    let (mut vb, mut rest) = split_at_mut(&mut rest, d2);
    let (mut mb, mut rest) = split_at_mut(&mut rest, d2);
    let (mut mdb, mut rest) = split_at_mut(&mut rest, d2);
    let (rm, mut rest) = split_at_mut(&mut rest, d2);
    let (rmd, mut rest) = split_at_mut(&mut rest, d2);
    let (s_prime, mut rest) = split_at_mut(&mut rest, d2);
    let (k_prime, mut rest) = split_at_mut(&mut rest, d2);
    let (e, mut rest) = split_at_mut(&mut rest, d2);
    let (theta, mut rest) = split_at_mut(&mut rest, d2);
    let (theta_u, mut rest) = split_at_mut(&mut rest, d2);
    let (u_dot, mut rest) = split_at_mut(&mut rest, d2);
    let (kvu, mut rest) = split_at_mut(&mut rest, d2);
    let (vu_bar, tiles) = split_at_mut(&mut rest, d2);
    put(gpu, host, &mut one, &[1.0])?;
    base.u.onto(gpu, host, &mut part_mut(&mut ub, 0, d * m))?;
    base.v.onto(gpu, host, &mut vb)?;
    base.m.onto(gpu, host, &mut part_mut(&mut mb, 0, m * m))?;
    base.m_delta
        .onto(gpu, host, &mut part_mut(&mut mdb, 0, m * m))?;
    let at = Fixed {
        ub: part(&ub, 0, d * m),
        vb: part(&vb, 0, d2),
        mb: part(&mb, 0, m * m),
        mdb: part(&mdb, 0, m * m),
        one: part(&one, 0, 1),
    };
    let line = Line {
        g: &given,
        n,
        at,
        weights: &weights,
        di,
        mi,
        d2i,
    };
    let mut carved = Carved {
        held,
        mats,
        rm,
        rmd,
        s_prime,
        k_prime,
        e,
        theta,
        theta_u,
        u_dot,
        kvu,
        vu_bar,
        tiles,
        work,
    };
    let mut ends = Ends {
        bars,
        pair_bars,
        lambda,
        frozen,
        host,
        host_info,
        info,
    };
    line.walks(s, rotation, &mut carved, &mut ends)
}

/// The ket at its weight, its bras, the direction and the base walk, as
/// [`class_couplings_hvp_at`] takes them.
struct Given<'a, X, Y, B> {
    gpu: &'a GpuResources,
    class: Class,
    counts: &'a Counts,
    blocks: &'a MoBlocks<X>,
    inputs: &'a EnergyInputs<'a>,
    weight: f64,
    bras: &'a [(&'a EnergyInputs<'a>, f64)],
    dot_blocks: &'a MoBlocks<Y>,
    dot_inputs: &'a EnergyInputs<'a>,
    dot_bras: &'a [&'a EnergyInputs<'a>],
    batch: Batch,
    base: &'a Held<B>,
    base_matrices: Part<'a, f64>,
}

/// The class's sizes at the base walk's kept span and the lengths of the
/// scratch's tenants.
#[derive(Clone, Copy)]
struct Extents {
    /// The class's dimension, the kept modes, the tuples, a share's rows
    /// and the ket's shares.
    d: usize,
    m: usize,
    count: usize,
    rows: usize,
    sh: usize,
    /// The shifted inputs' lengths, the ket's whole and a bra's entry.
    lens: [usize; 15],
    entry_lens: [usize; 15],
    ket_len: usize,
    entry_len: usize,
    shifted_len: usize,
    /// The ket's S, K and S₁, and those with every bra's transition
    /// metrics after them.
    mats_len: usize,
    base_len: usize,
    alg_len: usize,
}

/// The base walk's U, V, M and M_Δ on the device and the one a sum by
/// gemm reads.
#[derive(Clone, Copy)]
struct Fixed<'s> {
    ub: Part<'s, f64>,
    vb: Part<'s, f64>,
    mb: Part<'s, f64>,
    mdb: Part<'s, f64>,
    one: Part<'s, f64>,
}

/// The scratch's tenants the walks write: the shifted inputs, a build of
/// S, K and S₁, the algebra's `d²` slots after the base walk's (the
/// module's "On the device"), its tiles and the walks' own scratch.
struct Carved<'s> {
    held: PartMut<'s, f64>,
    mats: PartMut<'s, f64>,
    rm: PartMut<'s, f64>,
    rmd: PartMut<'s, f64>,
    s_prime: PartMut<'s, f64>,
    k_prime: PartMut<'s, f64>,
    e: PartMut<'s, f64>,
    theta: PartMut<'s, f64>,
    theta_u: PartMut<'s, f64>,
    u_dot: PartMut<'s, f64>,
    kvu: PartMut<'s, f64>,
    vu_bar: PartMut<'s, f64>,
    tiles: PartMut<'s, f64>,
    work: PartMut<'s, f64>,
}

/// What every fixed walk adds onto and reads through: the bars, Λ at its
/// frozen count, the host ends and the solver's status.
struct Ends<'r, 'e, P, L, H, I, N> {
    bars: &'r mut EnergyBars<'e>,
    pair_bars: &'r mut P,
    lambda: &'r mut L,
    frozen: usize,
    host: &'r mut Option<H>,
    host_info: &'r mut Option<I>,
    info: &'r mut N,
}

/// The product along one line: what it was given, its sizes, the base
/// walk's matrices on the device, each bra's weight and the BLAS extents.
struct Line<'a, 's, X, Y, B> {
    g: &'a Given<'a, X, Y, B>,
    n: Extents,
    at: Fixed<'s>,
    weights: &'a [f64],
    di: i32,
    mi: i32,
    d2i: i32,
}

impl<X: DeviceSlice<f64>, Y: DeviceSlice<f64>, B: HeldField> Given<'_, X, Y, B> {
    /// Refuses a class with no solve, directions that are not the bras',
    /// [`Rotation::Out`] beside a bra and a base walk that is not this
    /// product's at `floor`, and gives the class's dimension, its kept
    /// modes and its tuples.
    fn walked(&self, floor: f64, rotation: Rotation) -> Result<[usize; 3]> {
        let Given {
            class,
            counts,
            bras,
            dot_bras,
            base,
            ..
        } = *self;
        let nbra = bras.len();
        if !TAKEN.contains(&class) {
            return Err(Error::unsupported(format!(
                "nevpt2 PC {class:?} Hessian-vector product: only the classes with a solve are \
                 PC's (Sijrs's is sc_hvp's)"
            )));
        }
        if dot_bras.len() != nbra {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: {} bras' directions for {nbra} bras",
                dot_bras.len()
            )));
        }
        if rotation == Rotation::Out && nbra > 0 {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: Rotation::Out beside {nbra} bras, where \
                 PC-QD always takes the kept span's rotation (Rotation::In)"
            )));
        }
        let (d, extent) = sizes(class, counts);
        let m = base.lambda.len();
        if base.sigma.len() != d || m == 0 || m > d {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: its base walk holds {} of S's {d} \
                 eigenvalues and {m} kept modes",
                base.sigma.len()
            )));
        }
        let cut = relative_cut(d, floor) * base.sigma[d - 1];
        let dropped = base.sigma.iter().take_while(|&&e| e <= cut).count();
        if dropped != d - m {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: its base walk keeps {m} of {d} modes, \
                 and the cut at the floor {floor:e} keeps {}: it was walked at another floor",
                d - dropped
            )));
        }
        let count = tuples(class, counts, extent);
        let rows = count * m;
        let sh = shares(class);
        if base.y.host().len() != sh * rows || base.delta.host().len() != count {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {} of y and {} Δ, \
                 not {} and {count}: it was walked without its report",
                base.y.host().len(),
                base.delta.host().len(),
                sh * rows
            )));
        }
        if base.ys.host().len() != nbra * rows || base.ys_bar.host().len() != nbra * rows {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {} of the bras' y \
                 and {} of their ȳ, not {nbra} bras' {rows}: it was walked without its bras",
                base.ys.host().len(),
                base.ys_bar.host().len()
            )));
        }
        let fields = [
            ("U", base.u.doubles(), d * m),
            ("V", base.v.doubles(), d * d),
            ("M", base.m.doubles(), m * m),
            ("M_Δ", base.m_delta.doubles(), m * m),
        ];
        if let Some((what, got, want)) = fields.iter().find(|(_, got, want)| got != want) {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {got} doubles of \
                 {what}, not {want}: it was walked without its report"
            )));
        }
        Ok([d, m, count])
    }

    /// The sizes and the lengths of the scratch's tenants, after
    /// [`Self::walked`]'s refusals, the base matrices' and the scratch's.
    fn extents(
        &self,
        floor: f64,
        rotation: Rotation,
        scratch_len: usize,
        host_len: usize,
    ) -> Result<Extents> {
        let Given {
            class,
            counts,
            bras,
            base_matrices,
            ..
        } = *self;
        let [d, m, count] = self.walked(floor, rotation)?;
        let (nbra, rows, sh) = (bras.len(), count * m, shares(class));
        let lens = shifted_lens(counts);
        let mut entry_lens = lens;
        entry_lens[ENTRY..].fill(0);
        let entry_len: usize = entry_lens.iter().sum();
        let ket_len: usize = lens.iter().sum();
        let shifted_len = ket_len + nbra * entry_len;
        let mats_len = matrices_len(class, counts);
        // The base walk's S, K and S₁ and every bra's S^(J,I) and S₁^(J,I),
        // which each walk at the base inputs reads.
        let base_len = mats_len + nbra * transition_matrices_len(class, counts);
        if base_matrices.len() != base_len {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: its base walk's matrices are {} \
                 doubles, not the ket's {mats_len} and {nbra} bras' transition metrics, {base_len}",
                base_matrices.len()
            )));
        }
        let alg_len = algebra_len(d);
        if scratch_len < shifted_len + mats_len + alg_len + 8 || host_len < mats_len.max(8) {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} Hessian-vector product: its scratch is {} doubles and its host \
                 end {host_len}, under the {} and {} it takes before the walks'",
                scratch_len,
                shifted_len + mats_len + alg_len + 8,
                mats_len.max(8)
            )));
        }
        Ok(Extents {
            d,
            m,
            count,
            rows,
            sh,
            lens,
            entry_lens,
            ket_len,
            entry_len,
            shifted_len,
            mats_len,
            base_len,
            alg_len,
        })
    }

    /// The rungs' step: the least of the ket's and each bra's along its
    /// own direction, none where the direction moves nothing.
    #[track_caller]
    fn rung_step<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        host: &mut Option<H>,
        work: &mut PartMut<'_, f64>,
    ) -> Result<Option<f64>> {
        let Given {
            gpu,
            blocks,
            inputs,
            bras,
            dot_blocks,
            dot_inputs,
            dot_bras,
            ..
        } = *self;
        let mut step = None;
        for (at, dot) in std::iter::once((inputs, dot_inputs))
            .chain(bras.iter().map(|&(b, _)| b).zip(dot_bras.iter().copied()))
        {
            let s = line_step(gpu, (blocks, at), (dot_blocks, dot), false, host, work)?;
            step = match (step, s) {
                (Some(a), Some(b)) => Some(f64::min(a, b)),
                (a, b) => a.or(b),
            };
        }
        Ok(step)
    }
}
