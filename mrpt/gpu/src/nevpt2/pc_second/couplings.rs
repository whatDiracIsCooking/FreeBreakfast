//! Runs partially contracted NEVPT2's second line tangent of a ket with
//! its bras, the one body of [`super::class_energy_second`] (its module's
//! "The three terms" and "PC-QD").

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part,
    part_mut, split_at_mut,
};

use super::super::pc::{dispatch, relative_cut};
use super::super::pc_adjoint::{Held, HeldField, matrices_len, transition_matrices_len};
use super::super::pc_hvp::{ENTRY, Rotation, algebra_len, put_with, rows_len};
use super::super::pc_lift::kept_refusal;
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::super::sc_hvp::{line_step, shifted_lens};
use crate::class::{Batch, Class, shares, sizes, tuples};
use crate::integrals::{Counts, MoBlocks};

/// Runs [`class_energy_second`] of the ket `inputs` at its weight `W̄_JJ`
/// with its `bras` beside it (the module's "PC-QD").
///
/// Each bra is the pair (J, I)'s transition entry and its `W̄_IJ`, as
/// [`class_couplings_walk`](super::super::pc_adjoint::class_couplings_walk) takes
/// them. It is Ë along `line`, each tangent the blocks', the ket's and
/// each bra's entry's in `bras`' order, of every bar that walk gives at
/// `floor` at the weights held, added onto `bars`, Λ's onto `lambda` and
/// each bra's transition dm1, dm2 and dm3 bars' onto its set of
/// `pair_bars`, laid as that walk lays them. `base` is that walk's own
/// walk at `inputs` and `bras` at `floor`, its report on, and the S, K and
/// S₁ it kept with each bra's S^(J,I) and S₁^(J,I) after them
/// ([`transition_matrices_len`] each), which every walk at the base inputs
/// reads. A bra's shared fields are its entry's own, each moved along its
/// own tangents, so a caller gives every entry the same shared tangents.
/// `scratch` and `host` hold [`couplings_hvp_scratch`]'s doubles at the
/// bras' count, `info` and `host_info` one `i32` each. With no bra and
/// `W̄_JJ` 1 it is [`class_energy_second`]'s arithmetic.
///
/// [`couplings_hvp_scratch`]: super::super::pc_hvp::couplings_hvp_scratch
/// [`class_energy_second`]: super::class_energy_second
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`couplings_hvp_scratch`]'s,
/// a tangent's bra count that is not the bras', a `base` without its
/// report or each bra's `y_{I←J}` and `ȳ`, or whose kept count is not the
/// cut's at `floor`, matrices not the ket's and every bra's, and
/// [`Rotation::Out`] beside a bra (the module's "PC-QD"); `Numerical` for a `base` kept below [`KEPT`] of its metric's
/// largest eigenvalue; the fixed walk's errors.
///
/// [`KEPT`]: super::super::pc_lift::KEPT
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(class != Class::Sijrs, "the class has a solve: Sijrs's is sc_second's")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(
    [line.0, line.1].iter().all(|(b, d, _)| {
        d.e_core.len() == ket.0.0.e_core.len()
            && d.e_virt.len() == ket.0.0.e_virt.len()
            && d.h1e.len() == ket.0.0.h1e.len()
            && d.h2e.len() == ket.0.0.h2e.len()
            && d.h1e_v_sr.len() == ket.0.0.h1e_v_sr.len()
            && d.h1e_v_si.len() == ket.0.0.h1e_v_si.len()
            && d.h1e_v_sir.len() == ket.0.0.h1e_v_sir.len()
            && d.dm1.len() == ket.0.0.dm1.len()
            && d.dm2.len() == ket.0.0.dm2.len()
            && d.dm3.len() == ket.0.0.dm3.len()
            && d.f3ca.len() == ket.0.0.f3ca.len()
            && d.f3ac.len() == ket.0.0.f3ac.len()
            && b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
    }),
    "each tangent's fields and blocks are their inputs' lengths"
)]
#[debug_requires(
    [line.0, line.1].iter().all(|(_, _, dots)| {
        ket.1.iter().zip(*dots).all(|((b, _), d)| {
            d.dm1.len() == b.dm1.len() && d.dm2.len() == b.dm2.len() && d.dm3.len() == b.dm3.len()
        })
    }),
    "each bra's tangents' RDMs are its entry's lengths"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn class_couplings_second<B, D, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    ket: ((&EnergyInputs<'_>, f64), &[(&EnergyInputs<'_>, f64)]),
    line: (
        (&MoBlocks<D>, &EnergyInputs<'_>, &[&EnergyInputs<'_>]),
        (&MoBlocks<D>, &EnergyInputs<'_>, &[&EnergyInputs<'_>]),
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
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let ((inputs, weight), bras) = ket;
    let weights: Vec<f64> = bras.iter().map(|&(_, w)| w).collect();
    let [first, second] = [line.0, line.1].map(|(blocks, ket, bras)| Tangent { blocks, ket, bras });
    let given = Given {
        bras: bras.len(),
        first: first.bras.len(),
        second: second.bras.len(),
        base_matrices: base_matrices.len(),
        scratch: scratch.len(),
        host: host.as_ref().map_or(0, HostSlice::len),
    };
    let x = Extents::checked(class, counts, (floor, rotation), base, &given)?;
    let (held, mut rest) = split_at_mut(scratch, x.shifted_len);
    let (mats, mut rest) = split_at_mut(&mut rest, x.mats_len);
    let (mut alg, mut work) = split_at_mut(&mut rest, x.alg_len);
    let (no_bars, work) = split_at_mut(&mut work, 0);
    let mut sinks = Sinks {
        bars,
        pair_bars,
        lambda,
        frozen,
        host,
        host_info,
        held,
        mats,
        work,
        no_bars,
        info,
    };
    let (s1, s2) = steps(gpu, blocks, ket, [first, second], &mut sinks)?;
    if s1.is_none() && s2.is_none() {
        return Ok(());
    }
    let (di, mi, d2i) = (
        dispatch(class, x.d)?,
        dispatch(class, x.m)?,
        dispatch(class, x.d2)?,
    );
    let walk = Walk {
        gpu,
        class,
        counts,
        batch,
        rotation,
        blocks,
        inputs,
        weight,
        bras,
        weights: &weights,
        first,
        second,
        s1,
        s2,
        base,
        base_matrices,
        x,
        di,
        mi,
        d2i,
    };
    on_algebra(&walk, &mut sinks, &mut alg)
}

/// One tangent of the line: the blocks', the ket's and each bra's entry's.
pub(super) struct Tangent<'a, D> {
    pub(super) blocks: &'a MoBlocks<D>,
    pub(super) ket: &'a EnergyInputs<'a>,
    pub(super) bras: &'a [&'a EnergyInputs<'a>],
}

impl<D> Clone for Tangent<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for Tangent<'_, D> {}

/// The lengths the caller gave, which the refusals read.
struct Given {
    /// The bras.
    bras: usize,
    /// The first tangent's bras' tangents.
    first: usize,
    /// The second tangent's.
    second: usize,
    /// The base walk's matrices, in doubles.
    base_matrices: usize,
    /// The device scratch, in doubles.
    scratch: usize,
    /// The host end, in doubles.
    host: usize,
}

/// The extents of one call: the class's orders, its rows' layout and what
/// the scratch is cut into.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    /// The bras.
    pub(super) nbra: usize,
    /// The metric's order.
    pub(super) d: usize,
    /// The modes the base walk kept.
    pub(super) m: usize,
    /// `d²`, a slot's and a tile's doubles.
    pub(super) d2: usize,
    /// `m²`.
    pub(super) mm: usize,
    /// The class's tuples.
    pub(super) count: usize,
    /// A share's rows, `count × m`.
    pub(super) rows: usize,
    /// The ket's shares of rows.
    pub(super) sh: usize,
    /// The ket's rows, where the bras' start.
    pub(super) own: usize,
    /// The ket's and the bras' rows, where Δ's start.
    pub(super) dl: usize,
    /// The tuples of a run.
    pub(super) run: usize,
    /// A run's rows, `run × m`.
    pub(super) p: usize,
    /// The ket's matrices, in doubles.
    pub(super) mats_len: usize,
    /// The shifted entries, the ket's and each bra's, in doubles.
    shifted_len: usize,
    /// The d² algebra, in doubles.
    alg_len: usize,
    /// The shifted fields' lengths.
    pub(super) lens: [usize; 15],
}

impl Extents {
    /// The call's extents, or the refusal of a `base` or a scratch that is
    /// not this call's.
    #[track_caller]
    fn checked<B: HeldField>(
        class: Class,
        counts: &Counts,
        (floor, rotation): (f64, Rotation),
        base: &Held<B>,
        given: &Given,
    ) -> Result<Self> {
        let nbra = given.bras;
        let what = format!("nevpt2 PC {class:?} second line tangent");
        if given.first != nbra || given.second != nbra {
            return Err(Error::config(format!(
                "{what}: its tangents carry {} and {} bras' tangents for {nbra} bras",
                given.first, given.second
            )));
        }
        if rotation == Rotation::Out && nbra > 0 {
            return Err(Error::config(format!(
                "{what}: Rotation::Out beside {nbra} bras, where PC-QD always takes the kept span's \
             rotation (Rotation::In)"
            )));
        }
        base_report(&what, class, counts, floor, base, nbra)?;
        let (d, extent) = sizes(class, counts);
        let m = base.lambda.len();
        let count = tuples(class, counts, extent);
        let rows = count * m;
        let sh = shares(class);
        let lens = shifted_lens(counts);
        let entry_len: usize = lens[..ENTRY].iter().sum();
        let shifted_len = lens.iter().sum::<usize>() + nbra * entry_len;
        let mats_len = matrices_len(class, counts);
        let base_len = mats_len + nbra * transition_matrices_len(class, counts);
        if given.base_matrices != base_len {
            return Err(Error::config(format!(
                "{what}: its base walk's matrices are {} doubles, not the ket's {mats_len} and {nbra} \
             bras' transition metrics, {base_len}",
                given.base_matrices
            )));
        }
        let alg_len = algebra_len(d);
        let host_len = given.host;
        let d2 = d * d;
        // A run of tuples, its rows at most a tile and five of them the host
        // end.
        let run = d2.min(host_len / 5) / m;
        if given.scratch < shifted_len + mats_len + alg_len + 8
            || host_len < mats_len.max(8)
            || run == 0
        {
            return Err(Error::config(format!(
                "{what}: its scratch is {} doubles and its host end {host_len}, under the {} and {} \
             it takes before the walks'",
                given.scratch,
                shifted_len + mats_len + alg_len + 8,
                mats_len.max(8).max(5 * m)
            )));
        }
        Ok(Self {
            nbra,
            d,
            m,
            d2,
            mm: m * m,
            count,
            rows,
            sh,
            own: sh * rows,
            dl: (sh + nbra) * rows,
            run,
            p: run * m,
            mats_len,
            shifted_len,
            alg_len,
            lens,
        })
    }
}

/// Refuses a `base` that is not the class's walk at `floor` with its
/// report and its `nbra` bras' rows.
#[track_caller]
fn base_report<B: HeldField>(
    what: &str,
    class: Class,
    counts: &Counts,
    floor: f64,
    base: &Held<B>,
    nbra: usize,
) -> Status {
    let (d, extent) = sizes(class, counts);
    let m = base.lambda.len();
    if base.sigma.len() != d || m == 0 || m > d {
        return Err(Error::config(format!(
            "{what}: its base walk holds {} of S's {d} eigenvalues and {m} kept modes",
            base.sigma.len()
        )));
    }
    let cut = relative_cut(d, floor) * base.sigma[d - 1];
    let dropped = base.sigma.iter().take_while(|&&e| e <= cut).count();
    if dropped != d - m {
        return Err(Error::config(format!(
            "{what}: its base walk keeps {m} of {d} modes, and the cut at the floor {floor:e} \
             keeps {}: it was walked at another floor",
            d - dropped
        )));
    }
    kept_refusal(class, base, None)?;
    let count = tuples(class, counts, extent);
    let rows = count * m;
    let sh = shares(class);
    if base.y.host().len() != sh * rows
        || base.delta.host().len() != count
        || base.y_bar.host().len() != sh * rows
    {
        return Err(Error::config(format!(
            "{what}: its base walk reports {} of y, {} of ȳ and {} Δ, not {} and {count}: it was \
             walked without its report",
            base.y.host().len(),
            base.y_bar.host().len(),
            base.delta.host().len(),
            sh * rows
        )));
    }
    if base.ys.host().len() != nbra * rows || base.ys_bar.host().len() != nbra * rows {
        return Err(Error::config(format!(
            "{what}: its base walk reports {} of the bras' y and {} of their ȳ, not {nbra} bras' \
             {rows}: it was walked without its bras",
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
    if let Some((name, got, want)) = fields.iter().find(|(_, got, want)| got != want) {
        return Err(Error::config(format!(
            "{what}: its base walk reports {got} doubles of {name}, not {want}: it was walked \
             without its report"
        )));
    }
    Ok(())
}

/// The walk's fixed inputs: what every stage reads and none writes.
pub(super) struct Walk<'a, K, D, B> {
    pub(super) gpu: &'a GpuResources,
    pub(super) class: Class,
    pub(super) counts: &'a Counts,
    pub(super) batch: Batch,
    pub(super) rotation: Rotation,
    /// The MO blocks at the point.
    pub(super) blocks: &'a MoBlocks<K>,
    /// The ket's entry and its weight `W̄_JJ`.
    pub(super) inputs: &'a EnergyInputs<'a>,
    pub(super) weight: f64,
    /// Each bra's entry and its `W̄_IJ`, and the weights alone.
    pub(super) bras: &'a [(&'a EnergyInputs<'a>, f64)],
    pub(super) weights: &'a [f64],
    /// The line's first and second tangents, and each one's step.
    pub(super) first: Tangent<'a, D>,
    pub(super) second: Tangent<'a, D>,
    pub(super) s1: Option<f64>,
    pub(super) s2: Option<f64>,
    /// The base walk's held set and the matrices it kept.
    pub(super) base: &'a Held<B>,
    pub(super) base_matrices: Part<'a, f64>,
    pub(super) x: Extents,
    /// `d`, `m` and `d²` as the BLAS dispatches them.
    pub(super) di: i32,
    pub(super) mi: i32,
    pub(super) d2i: i32,
}

/// The base walk's multipliers on the host: g of a row by its index in the
/// rows' layout.
#[derive(Clone, Copy)]
pub(super) struct Multipliers<'a> {
    y0: &'a [f64],
    ys0: &'a [f64],
    pub(super) delta0: &'a [f64],
    pub(super) lam: &'a [f64],
    pub(super) own: usize,
    pub(super) m: usize,
    pub(super) rows: usize,
}

impl Multipliers<'_> {
    /// Row `at`'s g.
    pub(super) fn g(&self, at: usize) -> f64 {
        let (y0, ys0, delta0, lam) = (self.y0, self.ys0, self.delta0, self.lam);
        let (own, m, rows) = (self.own, self.m, self.rows);
        let y = if at < own { y0[at] } else { ys0[at - own] };
        y / (lam[at % m] + delta0[(at % rows) / m])
    }
}

impl<K, D, B: HeldField> Walk<'_, K, D, B> {
    /// The base walk's multipliers.
    pub(super) fn multipliers(&self) -> Multipliers<'_> {
        let base = self.base;
        let (y0, ys0, delta0, lam) = (
            base.y.host(),
            base.ys.host(),
            base.delta.host(),
            &base.lambda[..],
        );
        Multipliers {
            y0,
            ys0,
            delta0,
            lam,
            own: self.x.own,
            m: self.x.m,
            rows: self.x.rows,
        }
    }
}

/// The d² algebra's slots (the module's "On the device"): the base walk's
/// 1, U, V, M and M_Δ to read, and the ten slots and the tiles the stages
/// write.
pub(super) struct Slots<'a> {
    pub(super) one: Part<'a, f64>,
    pub(super) ub: Part<'a, f64>,
    pub(super) vb: Part<'a, f64>,
    pub(super) mb: Part<'a, f64>,
    pub(super) mdb: Part<'a, f64>,
    /// A walk's M and M_Δ.
    pub(super) rm: PartMut<'a, f64>,
    pub(super) rmd: PartMut<'a, f64>,
    /// Ṡ′, K̇′, S̈′ and K̈′.
    pub(super) s1p: PartMut<'a, f64>,
    pub(super) k1p: PartMut<'a, f64>,
    pub(super) s2p: PartMut<'a, f64>,
    pub(super) k2p: PartMut<'a, f64>,
    /// Ṁ, Ṁ_Δ, M̈ and M̈_Δ.
    pub(super) m1: PartMut<'a, f64>,
    pub(super) md1: PartMut<'a, f64>,
    pub(super) m2: PartMut<'a, f64>,
    pub(super) md2: PartMut<'a, f64>,
    /// The seven tiles.
    pub(super) tiles: PartMut<'a, f64>,
}

/// What every walk writes through: the bars, the two host ends, and the
/// scratch's four cuts.
pub(super) struct Sinks<'a, 'b, P, L, H, I, N> {
    pub(super) bars: &'a mut EnergyBars<'b>,
    pub(super) pair_bars: &'a mut P,
    /// Λ's bar and the frozen orbitals before its frame.
    pub(super) lambda: &'a mut L,
    pub(super) frozen: usize,
    pub(super) host: &'a mut Option<H>,
    pub(super) host_info: &'a mut Option<I>,
    /// The shifted entries, the ket's matrices at a shifted point, the
    /// walks' own scratch, and no pair bars.
    pub(super) held: PartMut<'a, f64>,
    pub(super) mats: PartMut<'a, f64>,
    pub(super) work: PartMut<'a, f64>,
    pub(super) no_bars: PartMut<'a, f64>,
    pub(super) info: &'a mut N,
}

/// The rows one walk leaves for the next: (ẏ, Δ̇) then ġ, and (ÿ, Δ̈) then
/// g̈.
pub(super) struct Slabs<'a> {
    pub(super) dot: &'a mut [f64],
    pub(super) ddot: &'a mut [f64],
}

/// R̈ on the orbital energies' bars, the base walk's seed.
pub(super) struct OrbitalBars {
    pub(super) core: Vec<f64>,
    pub(super) virt: Vec<f64>,
}

/// One call's stages over its inputs, slots, sinks and rows.
pub(super) struct Pass<'r, 'w, 's, 'k, 'b, K, D, B, P, L, H, I, N> {
    walk: &'r Walk<'w, K, D, B>,
    slots: &'r mut Slots<'s>,
    sinks: &'r mut Sinks<'k, 'b, P, L, H, I, N>,
    slabs: Slabs<'r>,
}

/// Each tangent's step, the smallest over the ket's and every bra's.
#[track_caller]
fn steps<K, D, P, L, H, I, N>(
    gpu: &GpuResources,
    blocks: &MoBlocks<K>,
    ket: ((&EnergyInputs<'_>, f64), &[(&EnergyInputs<'_>, f64)]),
    line: [Tangent<'_, D>; 2],
    sinks: &mut Sinks<'_, '_, P, L, H, I, N>,
) -> Result<(Option<f64>, Option<f64>)>
where
    K: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let ((inputs, _), bras) = ket;
    let [first, second] = line;
    let work = &mut sinks.work;
    // A tangent's step, the smallest over the ket's and every bra's.
    let mut step_of = |tangent: Tangent<'_, D>, host: &mut Option<H>| -> Result<Option<f64>> {
        let (b, dot, dots) = (tangent.blocks, tangent.ket, tangent.bras);
        let mut step = None;
        for (at, dot) in std::iter::once((inputs, dot))
            .chain(bras.iter().map(|&(e, _)| e).zip(dots.iter().copied()))
        {
            let s = line_step(gpu, (blocks, at), (b, dot), false, host, work)?;
            step = match (step, s) {
                (Some(a), Some(b)) => Some(f64::min(a, b)),
                (a, b) => a.or(b),
            };
        }
        Ok(step)
    };
    let s1 = step_of(first, sinks.host)?;
    let s2 = step_of(second, sinks.host)?;
    Ok((s1, s2))
}

/// Cuts the d² algebra (the module's "On the device") into its slots, puts
/// the base walk's U, V, M and M_Δ on them, and runs the call over them.
#[track_caller]
fn on_algebra<K, D, B, P, L, H, I, N>(
    walk: &Walk<'_, K, D, B>,
    sinks: &mut Sinks<'_, '_, P, L, H, I, N>,
    alg: &mut PartMut<'_, f64>,
) -> Status
where
    K: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    B: HeldField,
    P: DeviceSliceMut<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    N: DeviceSliceMut<i32>,
{
    let (gpu, base) = (walk.gpu, walk.base);
    let Extents { d, m, d2, mm, .. } = walk.x;
    let (mut one, mut rest) = split_at_mut(alg, 1);
    let (mut ub, mut rest) = split_at_mut(&mut rest, d2);
    let (mut vb, mut rest) = split_at_mut(&mut rest, d2);
    let (mut mb, mut rest) = split_at_mut(&mut rest, d2);
    let (mut mdb, mut rest) = split_at_mut(&mut rest, d2);
    let (rm, mut rest) = split_at_mut(&mut rest, d2);
    let (rmd, mut rest) = split_at_mut(&mut rest, d2);
    let (s1p, mut rest) = split_at_mut(&mut rest, d2);
    let (k1p, mut rest) = split_at_mut(&mut rest, d2);
    let (s2p, mut rest) = split_at_mut(&mut rest, d2);
    let (k2p, mut rest) = split_at_mut(&mut rest, d2);
    let (m1, mut rest) = split_at_mut(&mut rest, d2);
    let (md1, mut rest) = split_at_mut(&mut rest, d2);
    let (m2, mut rest) = split_at_mut(&mut rest, d2);
    let (md2, tiles) = split_at_mut(&mut rest, d2);
    put_with(gpu, sinks.host, &mut one, |x| x[0] = 1.0)?;
    base.u
        .onto(gpu, sinks.host, &mut part_mut(&mut ub, 0, d * m))?;
    base.v.onto(gpu, sinks.host, &mut vb)?;
    base.m
        .onto(gpu, sinks.host, &mut part_mut(&mut mb, 0, m * m))?;
    base.m_delta
        .onto(gpu, sinks.host, &mut part_mut(&mut mdb, 0, m * m))?;
    let mut slots = Slots {
        one: part(&one, 0, 1),
        ub: part(&ub, 0, d * m),
        vb: part(&vb, 0, d2),
        mb: part(&mb, 0, mm),
        mdb: part(&mdb, 0, mm),
        rm,
        rmd,
        s1p,
        k1p,
        s2p,
        k2p,
        m1,
        md1,
        m2,
        md2,
        tiles,
    };
    on_rows(walk, &mut slots, sinks)
}

/// Takes the rows the walks carry (the module's "What it holds"), lent by
/// the base walk's pool or on the heap, and runs the call's stages over
/// them.
#[expect(
    clippy::disallowed_macros,
    reason = "the rows the walks carry when the held set has no pool, as pc_hvp's"
)]
#[track_caller]
fn on_rows<K, D, B, P, L, H, I, N>(
    walk: &Walk<'_, K, D, B>,
    slots: &mut Slots<'_>,
    sinks: &mut Sinks<'_, '_, P, L, H, I, N>,
) -> Status
where
    K: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    B: HeldField,
    P: DeviceSliceMut<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    N: DeviceSliceMut<i32>,
{
    let (class, counts, base) = (walk.class, walk.counts, walk.base);
    let Extents { nbra, m, .. } = walk.x;
    // The rows the walks carry (the module's "What it holds"): (ẏ, Δ̇) and
    // (ÿ, Δ̈), the ket's rows then each bra's then Δ's, ġ and g̈ in their
    // places once the solve forms them.
    let need = rows_len(class, counts, nbra, m);
    let (mut lent1, mut lent2) = (base.u.lend(need)?, base.u.lend(need)?);
    let mut own1;
    let mut own2;
    let dot: &mut [f64] = if let Some(x) = lent1.as_deref_mut() {
        x
    } else {
        own1 = vec![0.0; need];
        &mut own1
    };
    let ddot: &mut [f64] = if let Some(x) = lent2.as_deref_mut() {
        x
    } else {
        own2 = vec![0.0; need];
        &mut own2
    };
    dot.fill(0.0);
    ddot.fill(0.0);
    Pass {
        walk,
        slots,
        sinks,
        slabs: Slabs { dot, ddot },
    }
    .run()
}

impl<K, D, B, P, L, H, I, N> Pass<'_, '_, '_, '_, '_, K, D, B, P, L, H, I, N>
where
    K: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    B: HeldField,
    P: DeviceSliceMut<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    N: DeviceSliceMut<i32>,
{
    /// The stages in order: the metrics' tangents, the walks at fixed
    /// multipliers, the solve and the multipliers' tangents, the walks at
    /// them, and the span bar where the span turned.
    #[track_caller]
    fn run(&mut self) -> Status {
        self.polarize()?;
        let turned = self.turn()?;
        self.sandwich(&turned)?;
        self.fixed_walks(&turned)?;
        self.u_second(&turned)?;
        let centre = self.centre();
        self.solve()?;
        let seeds = self.multipliers()?;
        self.tangent_walks()?;
        if let Some(tn) = &turned {
            self.u_tangent(tn)?;
        }
        self.base_walk(centre, seeds)?;
        let Some(tn) = turned else {
            return Ok(());
        };
        self.u_bar_rows(&tn)?;
        self.y_bar_dot();
        self.leak_walks()?;
        self.y_ddot(&tn)?;
        self.inject()
    }
}

mod metrics;
mod solve;
mod span_bar;
mod walks;
