//! Computes Sijrs's second line tangent, the class with no finish, for
//! [`class_energy_second`].
//!
//! # Sijrs
//!
//! Sijrs has no finish ([`crate::nevpt2::sc_hvp`], "Sijrs"): its bars are 2 θ / D
//! on the slab and −g θ / D² on the orbital energies, polynomial in B at
//! fixed ε (degree at most four) and rational in D = ε_i + ε_j − ε_a − ε_b.
//! Along the line x = (B, ε) its Ë is the sum of
//!
//! - **along B at fixed ε**, ∂²_ḂḂ + ∂_B̈: six shifted reverse walks along
//!   Ḃ by the even stencil, its centre one walk at the base point, and six
//!   along B̈ by the odd one, exact by degree as above;
//! - **the mixed part**, 2 ∂_Ḃ ∂_ε̇: the first tangent along ε̇ at fixed B,
//!   analytic ([`crate::nevpt2::sc_hvp`], "Sijrs"), at each of the six rungs along
//!   Ḃ at the odd stencil's coefficient twice, exact by degree in B;
//! - **along ε at fixed B**, ∂²_ε̇ε̇ + ∂_ε̈, analytic: one walk of the
//!   reverse's own permutes, gemms and `divide_t1` at the second tangents
//!   (1/D)″ = 2 Ḋ² / D³ − D̈ / D² and (1/D²)″ = 6 Ḋ² / D⁴ − 2 D̈ / D³, Ḋ and
//!   D̈ each applied by a scale per (i, a, b) and one per j. It gives the
//!   class's norm and energy.
//!
//! Twenty walks a line, fourteen when ẍ moves no B; the curve's walk holds
//! four slabs and both tangents' orbital energies, past the first
//! tangent's scratch, so [`second_scratch`] is its own for Sijrs.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use super::{Along, Curve, Pass, Stencil};
#[cfg(doc)]
use super::{class_energy_second, second_scratch};
use crate::class::{Batch, Class};
use crate::integrals::{Counts, ExtBlock, slab, slab_adjoint};
use crate::nevpt2::adjoint::{put, read};
use crate::nevpt2::sc::{ClassEnergy, Plan, extent, fit, slab_dims, walked};
use crate::nevpt2::sc_adjoint::{Seed, onto_energies, reverse, sijrs_along};
use crate::nevpt2::sc_hvp::{LINE, shift, shifted_lens};

/// [`class_energy_second`] of Sijrs (the module's "Sijrs") along `curve`,
/// its steps those along ẋ's and ẍ's B, none for a tangent that moves no B.
///
/// Along ẋ six shifted reverse walks by the even stencil, its centre a
/// walk at the base point, and at each the tangent along ε̇ at the odd
/// stencil's twice; along ẍ six by the odd stencil; then the curve along
/// the orbital energies, analytic, which gives the class's norm and
/// energy.
#[track_caller]
pub(super) fn sijrs_second<B, D, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    curve: &Curve<'_, '_, D>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy>
where
    B: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let lens = shifted_lens(pass.counts);
    let shifted_len: usize = lens.iter().sum();
    let (held, work) = split_at_mut(scratch, shifted_len);
    let mut rooms = Rooms { lens, held, work };
    pass.along_first(&curve.first, curve.s1, &mut rooms)?;
    if let Some(s) = curve.s1 {
        reverse(
            pass.gpu,
            Class::Sijrs,
            pass.counts,
            pass.blocks,
            pass.inputs,
            pass.batch,
            Seed::Own {
                weight: Stencil::centre(s),
                a: &[],
            },
            pass.bars,
            (&mut *pass.lambda, pass.frozen),
            pass.host,
            &mut rooms.work,
        )?;
    }
    pass.along_second(&curve.second, curve.s2, &mut rooms)?;
    sijrs_curve(pass, curve, &mut rooms.work)
}

/// The scratch's two rooms: the shifted inputs', each field `lens`' long,
/// and the walks'.
struct Rooms<'s> {
    lens: [usize; 15],
    held: PartMut<'s, f64>,
    work: PartMut<'s, f64>,
}

/// A rung of the line at the step `s`: [`LINE`]'s `(k, w)` at `sign`.
struct Rung {
    s: f64,
    sign: f64,
    k: f64,
    w: f64,
}

impl Rung {
    /// The six rungs at the step `s`, in [`LINE`]'s order, + then −; none
    /// with no step.
    fn each(s: Option<f64>) -> impl Iterator<Item = Self> {
        s.into_iter().flat_map(|s| {
            LINE.into_iter()
                .flat_map(move |(k, w)| [1.0, -1.0].map(|sign| Self { s, sign, k, w }))
        })
    }

    /// Where the rung is on the line.
    fn shift(&self) -> f64 {
        self.sign * self.k * self.s
    }

    /// The rung's coefficient in `stencil`.
    fn coefficient(&self, stencil: Stencil) -> f64 {
        stencil.coefficient(self.sign, self.k, self.w, self.s)
    }
}

impl<B, L, H> Pass<'_, '_, '_, B, L, H>
where
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    /// Along ẋ's B: six shifted reverse walks by the even stencil and, at
    /// each, the tangent along ε̇ at the odd stencil's twice.
    #[track_caller]
    fn along_first<D: DeviceSlice<f64>>(
        &mut self,
        first: &Along<'_, '_, D>,
        s1: Option<f64>,
        rooms: &mut Rooms<'_>,
    ) -> Status {
        let (e_core, e_virt) = (self.inputs.e_core, self.inputs.e_virt);
        for rung in Rung::each(s1) {
            let (at_inputs, at_blocks) = shift(
                self.gpu,
                &rooms.lens,
                (self.blocks, self.inputs),
                &[((first.blocks, first.inputs), 1.0)],
                rung.shift(),
                &mut rooms.held,
                (e_core, e_virt),
            )?;
            let seed = Seed::Own {
                weight: rung.coefficient(Stencil::Even),
                a: &[],
            };
            reverse(
                self.gpu,
                Class::Sijrs,
                self.counts,
                &at_blocks,
                &at_inputs,
                self.batch,
                seed,
                self.bars,
                (&mut *self.lambda, self.frozen),
                self.host,
                &mut rooms.work,
            )?;
            let c = 2.0 * rung.coefficient(Stencil::Odd);
            let scaled = |e: &[f64]| -> Vec<f64> { e.iter().map(|x| c * x).collect() };
            let (core_dot, virt_dot) = (scaled(first.inputs.e_core), scaled(first.inputs.e_virt));
            sijrs_along(
                self.gpu,
                self.counts,
                &at_blocks,
                &at_inputs,
                self.batch,
                (&core_dot, &virt_dot),
                self.bars,
                (&mut *self.lambda, self.frozen),
                self.host,
                &mut rooms.work,
            )?;
        }
        Ok(())
    }

    /// Along ẍ's B: six shifted reverse walks by the odd stencil.
    #[track_caller]
    fn along_second<D: DeviceSlice<f64>>(
        &mut self,
        second: &Along<'_, '_, D>,
        s2: Option<f64>,
        rooms: &mut Rooms<'_>,
    ) -> Status {
        let (e_core, e_virt) = (self.inputs.e_core, self.inputs.e_virt);
        for rung in Rung::each(s2) {
            let (at_inputs, at_blocks) = shift(
                self.gpu,
                &rooms.lens,
                (self.blocks, self.inputs),
                &[((second.blocks, second.inputs), 1.0)],
                rung.shift(),
                &mut rooms.held,
                (e_core, e_virt),
            )?;
            let seed = Seed::Own {
                weight: rung.coefficient(Stencil::Odd),
                a: &[],
            };
            reverse(
                self.gpu,
                Class::Sijrs,
                self.counts,
                &at_blocks,
                &at_inputs,
                self.batch,
                seed,
                self.bars,
                (&mut *self.lambda, self.frozen),
                self.host,
                &mut rooms.work,
            )?;
        }
        Ok(())
    }
}

/// Sijrs's walk at a batch of `width` for [`sijrs_curve`]: four slabs, D's
/// rows w = ε_a + ε_b − ε_i and each tangent's ẇ, ε, ε̇ and ε̈ of the
/// core, the norm and energy, ones and the orbital energies' partial sums
/// and bars on the device; the host end the largest upload or read.
pub(super) fn sijrs_plan(counts: &Counts, width: usize) -> Result<Plan> {
    let (nc, nv) = (counts.core, counts.virt);
    let extent = extent(Class::Sijrs, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if !walked(Class::Sijrs, counts) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let len: usize = slab_dims(ExtBlock::Sijrs, counts, step).iter().product();
    let run = nc * step * nv;
    let rows = nc * nv * nv;
    Ok(Plan {
        step,
        device: 4 * len + 3 * (rows + nc) + 2 + 2 * run + nc * step + nc + nv,
        pinned: rows.max(run).max(nc + nv).max(2),
    })
}

/// The second derivative of Sijrs's bars at the pass's point along the
/// curve of the orbital energies ε + s ε̇ + s²/2 ε̈ at fixed B, `curve`'s
/// tangents' orbital energies, added onto the bars and Λ, and Sijrs's norm
/// and energy at the point.
///
/// Analytic, the bars being rational in D (the module's "Sijrs"): with T =
/// θ / D, A = Ḋ² T / D and C = D̈ T, the slab's bar 2 θ (1/D)″ is −2 (C −
/// 2A) / D onto Λ and the orbital energies' g θ (1/D²)″ is −2 g ⊙ (C − 3A)
/// / D², each Ḋ and D̈ by a scale per (i, a, b) and one per j and each 1/D
/// by `divide_t1`. `scratch` and the host end hold [`sijrs_plan`]'s doubles
/// at the batch.
///
/// # Errors
/// `InvalidConfig` for `scratch` or the host end under the walk's, or an
/// extent past the BLAS's 32-bit dispatch; a slab's, a contraction's, a
/// copy's or a divide's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[track_caller]
fn sijrs_curve<B, D, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    curve: &Curve<'_, '_, D>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy>
where
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let class = Class::Sijrs;
    let counts = pass.counts;
    if !walked(class, counts) {
        return Ok(ClassEnergy::none());
    }
    let host_len = pass.host.as_ref().map_or(0, HostSlice::len);
    let width = match pass.batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            sijrs_plan(counts, w)
        })?,
    };
    let plan = sijrs_plan(counts, width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 Sijrs second tangent along the orbital energies: its scratch is {} doubles \
             and its host end {host_len}, under the {} and {} it takes",
            scratch.len(),
            plan.device,
            plan.pinned
        )));
    }
    let (step, (nc, nv)) = (plan.step, (counts.core, counts.virt));
    let (len, run, rows) = (step * nv * nc * nv, nc * step * nv, nc * nv * nv);
    let (g, mut rest) = split_at_mut(scratch, len);
    let (gl, mut rest) = split_at_mut(&mut rest, len);
    let (bar, mut rest) = split_at_mut(&mut rest, len);
    let (x, mut rest) = split_at_mut(&mut rest, len);
    let (w, mut rest) = split_at_mut(&mut rest, rows);
    let (w1, mut rest) = split_at_mut(&mut rest, rows);
    let (w2, mut rest) = split_at_mut(&mut rest, rows);
    let (eps, mut rest) = split_at_mut(&mut rest, nc);
    let (e1, mut rest) = split_at_mut(&mut rest, nc);
    let (e2, mut rest) = split_at_mut(&mut rest, nc);
    let (acc, mut rest) = split_at_mut(&mut rest, 2);
    let (ones, mut rest) = split_at_mut(&mut rest, run);
    let (sum_b, mut rest) = split_at_mut(&mut rest, run);
    let (sum_ab, mut e_bar) = split_at_mut(&mut rest, nc * step);
    let e_bar = part_mut(&mut e_bar, 0, nc + nv);
    let mut t = Tenants {
        g,
        gl,
        bar,
        x,
        w,
        w1,
        w2,
        eps,
        e1,
        e2,
        acc,
        ones,
        sum_b,
        sum_ab,
        e_bar,
    };
    pass.rows_up(curve, run, &mut t)?;
    let nc32 = int("n_core", nc)?;
    let mut b0 = 0;
    while b0 < nc {
        let b1 = (b0 + step).min(nc);
        let at = Slab::of(nc, nc32, nv, run, b0, b1)?;
        pass.theta(&mut t, &at)?;
        rates(pass.gpu, &mut t, &at)?;
        pass.slab_bar(&mut t, &at)?;
        pass.energies_bar(&mut t, &at)?;
        b0 = b1;
    }
    pass.sums(&t)
}

/// `extent` as a BLAS extent, `what` in its refusal.
///
/// Not `blas_extent`, whose refusal is `Unsupported`.
fn int(what: &str, extent: usize) -> Result<i32> {
    i32::try_from(extent).map_err(|_| {
        Error::config(format!(
            "nevpt2 Sijrs second tangent: {what} of {extent} is past the BLAS's 32-bit dispatch"
        ))
    })
}

/// The curve walk's tenants of its scratch, in [`sijrs_plan`]'s order.
struct Tenants<'s> {
    /// The slab, then θ, T and what each stage leaves in it.
    g: PartMut<'s, f64>,
    /// The slab laid `[j][i][a][b]`, then a stage's product.
    gl: PartMut<'s, f64>,
    /// A tangent's rows over every j, then the slab's bar.
    bar: PartMut<'s, f64>,
    /// C = D̈ T and what the bars make of it.
    x: PartMut<'s, f64>,
    /// w = ε_a + ε_b − ε_i, laid `[i][a][b]`.
    w: PartMut<'s, f64>,
    /// ẇ, the same way.
    w1: PartMut<'s, f64>,
    /// ẅ, the same way.
    w2: PartMut<'s, f64>,
    /// The core's ε.
    eps: PartMut<'s, f64>,
    /// The core's ε̇.
    e1: PartMut<'s, f64>,
    /// The core's ε̈.
    e2: PartMut<'s, f64>,
    /// The norm and the energy.
    acc: PartMut<'s, f64>,
    /// Ones, a run long.
    ones: PartMut<'s, f64>,
    /// The orbital energies' partial sum over b.
    sum_b: PartMut<'s, f64>,
    /// Their partial sum over a and b.
    sum_ab: PartMut<'s, f64>,
    /// The orbital energies' bars, the core's then the virtuals'.
    e_bar: PartMut<'s, f64>,
}

/// One slab of the curve's walk: its rows of the batch axis, its extents
/// and its layouts.
struct Slab {
    b0: usize,
    b1: usize,
    nb: usize,
    nc: usize,
    nv: usize,
    /// The slab's doubles, and as a BLAS extent.
    len: usize,
    k: i32,
    /// The slab's rows of D, `nb n_virt²`, and as a BLAS extent.
    r: usize,
    r32: i32,
    nc32: i32,
    /// The largest slab's `n_core nb n_virt`.
    run: usize,
    /// `[j][i][a][b]`.
    laid: Block,
    /// The slab as built, read as `laid`.
    from: Block,
    /// `laid`, read as the slab is built.
    back: Block,
    /// The slab as built.
    raw: Block,
}

impl Slab {
    /// The slab of the rows `b0..b1` over `n_core` (and as a BLAS extent)
    /// and `nv`.
    ///
    /// # Errors
    /// `InvalidConfig` for the slab or its row past the BLAS's 32-bit
    /// dispatch.
    fn of(nc: usize, nc32: i32, nv: usize, run: usize, b0: usize, b1: usize) -> Result<Self> {
        let nb = b1 - b0;
        let len = nb * nv * nc * nv;
        let (k, r) = (int("a slab", len)?, nb * nv * nv);
        let r32 = int("a slab's row", r)?;
        let laid = Block::whole(&[nc, nb, nv, nv]);
        let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
        let back = laid.permuted(&[1, 2, 0, 3]);
        let raw = Block::whole(&[nb, nv, nc, nv]);
        Ok(Self {
            b0,
            b1,
            nb,
            nc,
            nv,
            len,
            k,
            r,
            r32,
            nc32,
            run,
            laid,
            from,
            back,
            raw,
        })
    }
}

/// A tangent of D: its rows ẇ `[i][a][b]` and the core's ε̇.
struct Rate<'r, 's> {
    w: &'r PartMut<'s, f64>,
    e: &'r PartMut<'s, f64>,
}

/// `out = Ḋ ⊙ src`, Ḋ = ε̇_j − `ẇ[i, a, b]` laid `[j][i][a][b]` from the
/// tangent `of`: ẇ's slab over every j into `bar`, then the two scales.
fn rate(
    gpu: &GpuResources,
    at: &Slab,
    ones: &PartMut<'_, f64>,
    src: &PartMut<'_, f64>,
    of: &Rate<'_, '_>,
    bar: &mut PartMut<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let (r32, nc32) = (at.r32, at.nc32);
    let row = part(of.w, at.b0 * at.nv * at.nv, at.r);
    gpu.gemm(
        OP_N,
        OP_N,
        r32,
        nc32,
        1,
        1.0,
        &row,
        r32,
        &part(ones, 0, at.nc),
        1,
        0.0,
        bar,
        r32,
    )?;
    gpu.gemm_strided_batched(
        OP_N, OP_N, 1, 1, 1, -1.0, src, 1, 1, &*bar, 1, 1, 0.0, out, 1, 1, at.k,
    )?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        r32,
        1,
        1,
        1.0,
        src,
        r32,
        i64::from(r32),
        &part(of.e, 0, at.nc),
        1,
        1,
        1.0,
        out,
        r32,
        i64::from(r32),
        nc32,
    )
}

/// Ḋ T into `gl`, C = D̈ T into `x`, Ḋ² T into `g` and A = Ḋ² T / D.
fn rates(gpu: &GpuResources, t: &mut Tenants<'_>, at: &Slab) -> Status {
    let (mut g, mut gl, mut bar, mut x) = (
        part_mut(&mut t.g, 0, at.len),
        part_mut(&mut t.gl, 0, at.len),
        part_mut(&mut t.bar, 0, at.len),
        part_mut(&mut t.x, 0, at.len),
    );
    let eps_vir = part(&t.w, at.b0 * at.nv * at.nv, at.r);
    let eps_occ = part(&t.eps, 0, at.nc);
    let first = Rate { w: &t.w1, e: &t.e1 };
    let second = Rate { w: &t.w2, e: &t.e2 };
    rate(gpu, at, &t.ones, &g, &first, &mut bar, &mut gl)?;
    rate(gpu, at, &t.ones, &g, &second, &mut bar, &mut x)?;
    rate(gpu, at, &t.ones, &gl, &first, &mut bar, &mut g)?;
    divide_t1(gpu, &eps_occ, &eps_vir, &mut g)
}

impl<B, L, H> Pass<'_, '_, '_, B, L, H>
where
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    /// Uploads D's rows w = ε_a + ε_b − ε_i, laid `[i][a][b]`, its tangents
    /// the same way, the core's ε, ε̇ and ε̈ and `run` ones, and zeroes
    /// the sums and the orbital energies' bars.
    #[expect(
        clippy::disallowed_macros,
        reason = "the orbital energies' rows on the host, as the reverse's own Sijrs"
    )]
    #[track_caller]
    fn rows_up<D>(&mut self, curve: &Curve<'_, '_, D>, run: usize, t: &mut Tenants<'_>) -> Status {
        let inputs = self.inputs;
        let rows_of = |core: &[f64], virt: &[f64]| -> Vec<f64> {
            core.iter()
                .flat_map(|&ei| {
                    virt.iter()
                        .flat_map(move |&ea| virt.iter().map(move |&eb| ea + eb - ei))
                })
                .collect()
        };
        let (core1, virt1) = (curve.first.inputs.e_core, curve.first.inputs.e_virt);
        let (core2, virt2) = (curve.second.inputs.e_core, curve.second.inputs.e_virt);
        for (dst, values) in [
            (&mut t.w, rows_of(inputs.e_core, inputs.e_virt)),
            (&mut t.w1, rows_of(core1, virt1)),
            (&mut t.w2, rows_of(core2, virt2)),
            (&mut t.eps, inputs.e_core.to_vec()),
            (&mut t.e1, core1.to_vec()),
            (&mut t.e2, core2.to_vec()),
            (&mut t.ones, vec![1.0; run]),
        ] {
            put(self.gpu, self.host, dst, values.into_iter())?;
        }
        self.gpu.stream().zero(&mut t.acc)?;
        self.gpu.stream().zero(&mut t.e_bar)
    }

    /// The forward's θ and T = θ / D of the slab `at`, the reverse's
    /// Sijrs, its norm and energy summed onto the slabs' before.
    #[track_caller]
    fn theta(&mut self, t: &mut Tenants<'_>, at: &Slab) -> Status {
        let gpu = self.gpu;
        let (mut g, mut gl, mut x) = (
            part_mut(&mut t.g, 0, at.len),
            part_mut(&mut t.gl, 0, at.len),
            part_mut(&mut t.x, 0, at.len),
        );
        let (laid, k) = (&at.laid, at.k);
        let eps_vir = part(&t.w, at.b0 * at.nv * at.nv, at.r);
        let eps_occ = part(&t.eps, 0, at.nc);
        slab(
            gpu,
            self.counts,
            self.blocks,
            ExtBlock::Sijrs,
            at.b0..at.b1,
            &mut g,
            &mut part_mut(&mut x, 0, 0),
        )?;
        permute(gpu, 1.0, (&g, &at.from), 0.0, (&mut gl, laid))?;
        permute(gpu, 2.0, (&gl, laid), 0.0, (&mut g, laid))?;
        permute(
            gpu,
            -1.0,
            (&gl, &laid.permuted(&[0, 1, 3, 2])),
            1.0,
            (&mut g, laid),
        )?;
        // 1 × 1 gemms, not `fb_recipes::dot`: each sums onto the slabs
        // before, in its order.
        let mut norm = part_mut(&mut t.acc, 0, 1);
        gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gl, 1, &g, k, 1.0, &mut norm, 1)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        let mut energy = part_mut(&mut t.acc, 1, 1);
        gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gl, 1, &g, k, 1.0, &mut energy, 1)
    }

    /// The slab's bar −2 (C − 2A) / D, onto Λ.
    #[track_caller]
    fn slab_bar(&mut self, t: &mut Tenants<'_>, at: &Slab) -> Status {
        let gpu = self.gpu;
        let (g, mut bar, mut x) = (
            part_mut(&mut t.g, 0, at.len),
            part_mut(&mut t.bar, 0, at.len),
            part_mut(&mut t.x, 0, at.len),
        );
        let eps_vir = part(&t.w, at.b0 * at.nv * at.nv, at.r);
        let eps_occ = part(&t.eps, 0, at.nc);
        permute(gpu, -2.0, (&g, &at.laid), 1.0, (&mut x, &at.laid))?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut x)?;
        permute(gpu, -2.0, (&x, &at.back), 0.0, (&mut bar, &at.raw))?;
        slab_adjoint(
            gpu,
            self.counts,
            self.blocks,
            ExtBlock::Sijrs,
            at.b0..at.b1,
            &bar,
            (&mut *self.lambda, self.frozen),
            &mut part_mut(&mut t.sum_ab, 0, 0),
        )
    }

    /// The orbital energies' −2 g ⊙ (C − 3A) / D², g built again and
    /// laid.
    #[track_caller]
    fn energies_bar(&mut self, t: &mut Tenants<'_>, at: &Slab) -> Status {
        let gpu = self.gpu;
        let (mut g, mut gl, mut bar, mut x) = (
            part_mut(&mut t.g, 0, at.len),
            part_mut(&mut t.gl, 0, at.len),
            part_mut(&mut t.bar, 0, at.len),
            part_mut(&mut t.x, 0, at.len),
        );
        let (laid, k) = (&at.laid, at.k);
        let eps_vir = part(&t.w, at.b0 * at.nv * at.nv, at.r);
        let eps_occ = part(&t.eps, 0, at.nc);
        divide_t1(gpu, &eps_occ, &eps_vir, &mut x)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        permute(gpu, -1.0, (&g, laid), 1.0, (&mut x, laid))?;
        slab(
            gpu,
            self.counts,
            self.blocks,
            ExtBlock::Sijrs,
            at.b0..at.b1,
            &mut g,
            &mut part_mut(&mut bar, 0, 0),
        )?;
        permute(gpu, 1.0, (&g, &at.from), 0.0, (&mut bar, laid))?;
        gpu.gemm_strided_batched(
            OP_N, OP_N, 1, 1, 1, -2.0, &bar, 1, 1, &x, 1, 1, 0.0, &mut gl, 1, 1, k,
        )?;
        onto_energies(
            gpu,
            (at.nc, at.nv),
            (at.b0, at.nb),
            &part(&gl, 0, at.len),
            &part(&t.ones, 0, at.run),
            (&mut t.sum_b, &mut t.sum_ab),
            &mut t.e_bar,
        )
    }

    /// Reads the norm, the energy and the orbital energies' bars, the
    /// last added onto the pass's.
    #[track_caller]
    fn sums(&mut self, t: &Tenants<'_>) -> Result<ClassEnergy> {
        let nc = self.counts.core;
        let sums = read(self.gpu, self.host, &part(&t.acc, 0, 2))?;
        let e = read(self.gpu, self.host, &t.e_bar)?;
        for (to, v) in self.bars.e_core.iter_mut().zip(&e[..nc]) {
            *to += v;
        }
        for (to, v) in self.bars.e_virt.iter_mut().zip(&e[nc..]) {
            *to += v;
        }
        Ok(ClassEnergy {
            norm: sums[0],
            energy: sums[1],
            amplitudes: Vec::new(),
        })
    }
}
