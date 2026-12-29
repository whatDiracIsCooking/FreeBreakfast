//! The coupled first-order equation over every class's amplitudes and the
//! total (`docs/caspt2.md`, "The coupled solve"): [`solve`] over the
//! scratch [`solve_scratch`] sizes.
//!
//! **The coordinates** are each class's orthonormal ones, one vector over
//! the eight in [`CLASSES`]' order: Sr's, Si's and Sir's PC's per-tuple
//! coordinates over U
//! ([`ClassEnergy::g`](crate::nevpt2::pc::ClassEnergy::g)'s layout), and
//! the paired classes' ± ones ([`Paired`], the + block then the −). There
//! the metric is 1 and the equation is
//!
//! ```text
//! (D + Σ + C) x = −V      D = λ_k + Δ_t,  Σ = σ(D),  V = g D
//! ```
//!
//! V the covariant right-hand side `⟨Ω U|H|0⟩` (the classes' `g` over the
//! unshifted denominators), Σ the shift ([`Shift::sigma`]) and C the
//! couplings: [`sigma_it`], [`sigma_ta`] and [`sigma_ia`], each pair both
//! ways, over the per-tuple coordinates, a paired class's side wrapped as
//! `Tᵀ σ T` on the host ([`Paired::to_tuples`], [`Paired::to_pm`]).
//!
//! **PCG** from zero, `M = (D + Σ)⁻¹` the preconditioner: with C = 0 its
//! first iterate is `−M V`, the uncoupled amplitudes, and its residual
//! zero. A sweep is one product and two reads, `p·Ap`, then `‖r‖²` and
//! `r·z`, each a one-column gemm into a device scalar; every update is a
//! one-column gemm against a device 1.0 and the preconditioner a dgmm. A
//! denominator may be negative ("Poles, not signs"), so `p·Ap ≤ 0` is no
//! refusal; only a zero or non-finite one is. It stops at the
//! recurrence's `‖r‖` at most [`Options::tolerance`]; one product more
//! gives the true residual and
//!
//! ```text
//! E_shift = 2 x·V + x·(D + Σ + C) x      E2 = E_shift − Σ_k σ(D_k) x_k²
//! ```
//!
//! the Hylleraas value, quadratic in the residual, and the unshifted one at
//! the shifted amplitudes ("The shifts").
//!
//! Safe Rust, as the rest of the crate: every step is a BLAS call, a
//! recipe or a class's function on the caller's stream and scratch.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, LEFT, Part, PartMut, part, part_mut,
    split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;

use super::classes::{
    Paired, block_scratch, class_block, class_scratch, paired_shifted, pairs_up, run, tuple_delta,
};
use super::sigma_it::{basis, tuples};
use super::sigma_ta::{TaPair, Toward, sigma_ta, sigma_ta_scratch};
use super::{Inputs, Shift, Space, sigma_ia, sigma_it};
use crate::class::{Batch, Class};
use fb_core_gpu::device::{OP_N, OP_T};

/// The classes in PySCF's order, the order of the amplitudes and of
/// [`Solution::classes`].
pub const CLASSES: [Class; 8] = [
    Class::Sr,
    Class::Si,
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
];

/// The f_ta pairs.
const TA: [TaPair; 5] = [
    TaPair::SiSir,
    TaPair::SrSrs,
    TaPair::SijSijr,
    TaPair::SirSrsi,
    TaPair::SijrSijrs,
];

/// The f_ia pairs, the smaller class first.
const IA: [(Class, Class); 3] = [
    (Class::Si, Class::Sijr),
    (Class::Sr, Class::Srsi),
    (Class::Sir, Class::Sijrs),
];

/// The solve's stop: the residual norm in the orthonormal coordinates
/// and the sweeps allowed.
///
/// ```
/// use fb_mrpt::caspt2::Options;
///
/// let options = Options::default();
/// assert_eq!((options.tolerance, options.max_iterations), (1e-8, 200));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// The recurrence's `‖r‖` it stops at.
    pub tolerance: f64,
    /// The sweeps after which a solve still above it is refused.
    pub max_iterations: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            tolerance: 1e-8,
            max_iterations: 200,
        }
    }
}

/// One class of a [`Solution`]: where its coordinates lie and its bases.
#[derive(Clone, Debug, PartialEq)]
pub struct Solved {
    /// The class.
    pub class: Class,
    /// Its coordinates, `len` of them from `at` of the amplitudes.
    pub at: usize,
    /// How many.
    pub len: usize,
    /// PC's U, `d × m` column-major; Sijrs's `[1]`.
    pub u: Vec<f64>,
    /// A paired class's ± blocks, which its coordinates are over.
    pub paired: Option<Paired>,
    /// Its uncoupled energy at the shift, E_shift's, hartree.
    pub uncoupled: f64,
    /// Its uncoupled E2, the shift's correction taken.
    pub corrected: f64,
    /// Its share of the coupled E_shift, `2 x·V + x·(A x)` over its own
    /// coordinates.
    pub contribution: f64,
}

/// The coupled solve's result.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    /// Each class in [`CLASSES`]' order.
    pub classes: Vec<Solved>,
    /// The first-order amplitudes x in the orthonormal coordinates, every
    /// class's (the module's "The coordinates"); uncoupled, −g.
    pub amplitudes: Vec<f64>,
    /// ⟨0|H|Ψ1⟩ at the shifted amplitudes, the Hylleraas value, hartree.
    pub e_shift: f64,
    /// The unshifted Hylleraas value there, the reported E2.
    pub e2: f64,
    /// ⟨Ψ1|Ψ1⟩ = x·x.
    pub norm: f64,
    /// The sweeps run.
    pub iterations: usize,
    /// The true residual norm `‖(D + Σ + C) x + V‖`.
    pub residual: f64,
    /// The smallest `|D + σ(D)|`, infinite with no coordinate.
    pub least_denominator: f64,
}

/// Whether a class is an f_ta pair's lower, whose S σ reads.
fn lower(class: Class) -> bool {
    TA.iter().any(|p| p.classes().0 == class)
}

/// The device regions, in doubles, at most every mode kept.
struct Lens {
    /// Each class's U, `d²`, in [`CLASSES`]' order.
    u: [usize; 8],
    /// Each lower class's S, `d²` (0 for the rest).
    s: [usize; 8],
    /// Each f_it pair's factors.
    factors: [usize; 5],
    /// Each paired class's per-tuple coordinates, `tuples × d` (0 for
    /// the rest).
    tuples: [usize; 8],
    /// The amplitudes: every class's tuples times its basis.
    m: usize,
    /// The largest scratch a class, a block or a σ takes.
    work: usize,
    /// The pinned doubles.
    pinned: usize,
}

/// The solve's regions over `space` at syevd's work `lwork`.
fn lens(space: &Space, lwork: usize) -> Result<Lens> {
    let c = &space.counts;
    let n = c.act;
    let mut l = Lens {
        u: [0; 8],
        s: [0; 8],
        factors: [0; 5],
        tuples: [0; 8],
        m: 0,
        work: 0,
        pinned: 3.max(n * n),
    };
    for (k, &class) in CLASSES.iter().enumerate() {
        let d = basis(class, c.act);
        let t = tuples(class, c);
        l.u[k] = d * d;
        l.m += t * d;
        let (device, pinned) = class_scratch(class, c, Batch::Budget, lwork)?;
        l.work = l.work.max(device);
        l.pinned = l.pinned.max(pinned);
        if pairs_up(class) {
            l.tuples[k] = t * d;
            l.pinned = l.pinned.max(t * d);
        }
        if lower(class) && n > 0 {
            l.s[k] = d * d;
            l.work = l.work.max(d * d + block_scratch(class, c)?);
        }
    }
    l.pinned = l.pinned.max(l.m);
    if n == 0 {
        return Ok(l);
    }
    for (k, &pair) in sigma_it::PAIRS.iter().enumerate() {
        l.factors[k] = sigma_it::factor_len(pair, c)?;
        l.work = l.work.max(sigma_it::scratch(pair, c)?);
    }
    for pair in TA {
        let (lo, up) = pair.classes();
        let modes = (basis(lo, c.act), basis(up, c.act));
        l.work = l.work.max(sigma_ta_scratch(pair, space, modes)?);
    }
    for (small, big) in IA {
        l.work = l
            .work
            .max(sigma_ia::sigma_scratch(space, small, big)?)
            .max(sigma_ia::sigma_scratch(space, big, small)?);
    }
    Ok(l)
}

impl Lens {
    /// The device doubles: the bases, the metrics, the factors, the
    /// per-tuple coordinates twice, PCG's seven vectors (x, r, z, p, A p,
    /// D + Σ and its inverse) and four scalars, and the work.
    fn device(&self) -> usize {
        let sum = |a: &[usize]| a.iter().sum::<usize>();
        sum(&self.u)
            + sum(&self.s)
            + sum(&self.factors)
            + 2 * sum(&self.tuples)
            + 7 * self.m
            + 4
            + self.work
    }
}

/// The `(device, pinned)` doubles of scratch [`solve`] takes over `space`,
/// `lwork` syevd's work at every order up to the largest class basis
/// (`fb_core_gpu::device::syevd_lwork(1..=d, …)`): every class's U, the
/// f_ta lower classes' S, the f_it factors, the paired classes'
/// per-tuple coordinates and σ, PCG's seven vectors over the amplitudes
/// at every mode kept, `Σ tuples × d`, and the largest scratch a class, a
/// block or a coupling takes, which the classes walk at the widest batch
/// it holds; pinned, the classes' and the amplitudes. A budget that cannot
/// hold them refuses the run before anything is allocated.
///
/// ```
/// use fb_mrpt::caspt2::{Space, solve_scratch};
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 2, virt: 3 }, frozen: 0 };
/// let (device, pinned) = solve_scratch(&space, 64).unwrap();
/// // PCG's seven vectors over Sijrs's 36 functions alone, at least.
/// assert!(device > 7 * 36 && pinned >= 36);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch, or
/// amplitudes past a 32-bit index.
pub fn solve_scratch(space: &Space, lwork: usize) -> Result<(usize, usize)> {
    let l = lens(space, lwork)?;
    if i32::try_from(l.m).is_err() {
        return Err(Error::config(format!(
            "caspt2: {} amplitudes are past the BLAS's 32-bit index",
            l.m
        )));
    }
    Ok((l.device(), l.pinned))
}

/// A class while it is solved: its [`Solved`] and what the product reads.
struct Slot {
    solved: Solved,
    /// PC's modes a tuple, U's columns; Sijrs's 1.
    m: usize,
    /// Its per-tuple coordinates' place in the paired classes' region.
    tin: usize,
    /// Its tuples.
    tuples: usize,
}

impl Slot {
    /// Its per-tuple coordinates' doubles.
    fn tuple_len(&self) -> usize {
        self.tuples * self.m
    }

    /// The modes its U holds and its σ is over, 0 for none.
    fn kept(&self) -> usize {
        if self.solved.len == 0 { 0 } else { self.m }
    }
}

/// `src` read back through `host`.
fn down<H>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    src: &impl DeviceSlice<f64>,
) -> Result<Vec<f64>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let end = fb_mcscf::home(host, "caspt2 solve's");
    let end = turn_read!(gpu.stream().download(end, src)?)?;
    let out = end[..src.len()].to_vec();
    *host = Some(end);
    Ok(out)
}

/// `values` up into the head of `dst` through `host`.
fn up<H>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
    values: &[f64],
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    if values.is_empty() {
        return Ok(());
    }
    let mut end = fb_mcscf::home(host, "caspt2 solve's");
    end[..values.len()].copy_from_slice(values);
    let mut to = part_mut(dst, 0, values.len());
    *host = Some(turn_read!(gpu.stream().upload(&mut to, end)?)?);
    Ok(())
}

/// What the product reads, fixed for the solve.
struct Operator<'a, 'i> {
    gpu: &'a GpuResources,
    inputs: &'a Inputs<'i>,
    slots: &'a [Slot],
    /// Each class's U, `d × m`.
    u: [Part<'a, f64>; 8],
    /// Each lower class's S.
    s: [Part<'a, f64>; 8],
    /// Each f_it pair's factors.
    factors: [Part<'a, f64>; 5],
    /// D + Σ on the device and on the host.
    shifted: Part<'a, f64>,
    shifted_host: &'a [f64],
    /// Whether any coupling acts: an active orbital.
    coupled: bool,
}

/// The index of `class` in [`CLASSES`].
fn at(class: Class) -> usize {
    CLASSES.iter().position(|&c| c == class).unwrap_or(0)
}

/// The class `k`'s per-tuple amplitudes: `p`'s own, or the paired
/// region's.
fn input<'a>(
    slot: &Slot,
    p: &'a impl DeviceSlice<f64>,
    tin: &'a impl DeviceSlice<f64>,
) -> Part<'a, f64> {
    if pairs_up(slot.solved.class) {
        part(tin, slot.tin, slot.tuple_len())
    } else {
        part(p, slot.solved.at, slot.solved.len)
    }
}

/// The class `k`'s per-tuple σ: `q`'s own, or the paired region's.
fn output<'a>(
    slot: &Slot,
    q: &'a mut impl DeviceSliceMut<f64>,
    tout: &'a mut impl DeviceSliceMut<f64>,
) -> PartMut<'a, f64> {
    if pairs_up(slot.solved.class) {
        part_mut(tout, slot.tin, slot.tuple_len())
    } else {
        part_mut(q, slot.solved.at, slot.solved.len)
    }
}

impl Operator<'_, '_> {
    /// `q = (D + Σ + C) p` (the module's equation), `tin` and `tout` the
    /// paired classes' per-tuple coordinates and σ, `work` the couplings'
    /// scratch.
    #[expect(
        clippy::disallowed_methods,
        reason = "the T wrap's host coordinates, as Paired's"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "the operator's one product: every class's coordinates in, the couplings, then every σ back"
    )]
    fn apply<H>(
        &self,
        p: &impl DeviceSlice<f64>,
        q: &mut impl DeviceSliceMut<f64>,
        (tin, tout): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        work: &mut impl DeviceSliceMut<f64>,
        host: &mut Option<H>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, inputs) = (self.gpu, self.inputs);
        let m = p.len();
        // In range: the amplitudes are within the 32-bit index
        // (`solve_scratch`).
        let mi = m as i32;
        gpu.dgmm(LEFT, mi, 1, p, mi, &self.shifted, q, mi)?;
        if !self.coupled {
            return Ok(());
        }
        // The paired classes' ± coordinates to their per-tuple ones, T z.
        let mut pm_host: Vec<Vec<f64>> = Vec::with_capacity(self.slots.len());
        for slot in self.slots {
            let Some(pm) = &slot.solved.paired else {
                pm_host.push(Vec::new());
                continue;
            };
            let z = down(gpu, host, &part(p, slot.solved.at, slot.solved.len))?;
            let plus = pm.pairs(0) * pm.lambda[0].len();
            let y = pm.to_tuples([&z[..plus], &z[plus..]]);
            up(gpu, host, &mut part_mut(tin, slot.tin, y.len()), &y)?;
            gpu.stream()
                .zero(&mut part_mut(tout, slot.tin, slot.tuple_len()))?;
            pm_host.push(z);
        }
        let s = |class: Class| &self.slots[at(class)];
        let u = |class: Class| &self.u[at(class)];
        for (k, &(pc, qc)) in sigma_it::PAIRS.iter().enumerate() {
            let (sp, sq) = (s(pc), s(qc));
            if sp.kept() * sq.kept() == 0 {
                continue;
            }
            let h = &self.factors[k];
            sigma_it::sigma(
                gpu,
                (pc, qc),
                inputs,
                h,
                (sp.kept(), sq.kept()),
                &input(sq, p, tin),
                &mut output(sp, q, tout),
                work,
            )?;
            sigma_it::sigma(
                gpu,
                (qc, pc),
                inputs,
                h,
                (sq.kept(), sp.kept()),
                &input(sp, p, tin),
                &mut output(sq, q, tout),
                work,
            )?;
        }
        for pair in TA {
            let (lo, hi) = pair.classes();
            let (sl, sh) = (s(lo), s(hi));
            if sl.kept() * sh.kept() == 0 {
                continue;
            }
            let metric = &self.s[at(lo)];
            let bases = ((u(lo), sl.kept()), (u(hi), sh.kept()));
            sigma_ta(
                gpu,
                inputs,
                pair,
                Toward::Lower,
                metric,
                bases.0,
                bases.1,
                &input(sh, p, tin),
                &mut output(sl, q, tout),
                work,
            )?;
            sigma_ta(
                gpu,
                inputs,
                pair,
                Toward::Upper,
                metric,
                bases.0,
                bases.1,
                &input(sl, p, tin),
                &mut output(sh, q, tout),
                work,
            )?;
        }
        for (small, big) in IA {
            let (ss, sb) = (s(small), s(big));
            if ss.kept() * sb.kept() == 0 {
                continue;
            }
            for (from, to) in [(small, big), (big, small)] {
                let (sf, st) = (s(from), s(to));
                sigma_ia::sigma(
                    gpu,
                    inputs,
                    (from, u(from), &input(sf, p, tin)),
                    (to, u(to), &mut output(st, q, tout)),
                    work,
                )?;
            }
        }
        // Each paired class's σ back, Tᵀ σ, beside its diagonal.
        for (slot, z) in self.slots.iter().zip(&pm_host) {
            let Some(pm) = &slot.solved.paired else {
                continue;
            };
            let sigma = down(gpu, host, &part(&*tout, slot.tin, slot.tuple_len()))?;
            let [plus, minus] = pm.to_pm(&sigma);
            let at = slot.solved.at;
            let d = &self.shifted_host[at..at + slot.solved.len];
            let out: Vec<f64> = plus
                .iter()
                .chain(&minus)
                .zip(d.iter().zip(z))
                .map(|(s, (d, z))| d * z + s)
                .collect();
            up(gpu, host, &mut part_mut(q, at, out.len()), &out)?;
        }
        Ok(())
    }
}

/// The coupled first-order solve of the state `inputs` at `shift` and
/// `ipea` on gpu0 (the module's): every class's uncoupled walk at the
/// shift ([`super::classes::shifted_class_energy`]'s, the paired classes'
/// [`super::classes::paired`]'s), its U up, the f_ta lower classes' S
/// ([`class_block`]) and the f_it factors built once, then PCG over every
/// class's amplitudes to `options`' tolerance. `scratch` and `host` hold
/// [`solve_scratch`]'s doubles at syevd's work over the classes' orders,
/// which this queries on `gpu`; `info` and `host_info` one `i32` each,
/// the eigensolves' flag. A class's poles are its walk's, judged at the
/// shifted denominators.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`solve_scratch`]'s, or a
/// class's refusal; `Numerical` for a class's pole or intruder, a
/// direction with `p·Ap` zero or not finite, or a solve still above the
/// tolerance after [`Options::max_iterations`] sweeps; an enqueue's or a
/// read's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && inputs.dm3.len() == inputs.space.counts.act.pow(6),
    "dm1 is n_act², dm2 n_act⁴ and dm3 n_act⁶"
)]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[debug_requires(
    inputs.ras.is_none_or(|spec| inputs.canonical.block_diagonal_in(&spec)),
    "over a RAS reference f_tu is F̂′'s, zero between the subspaces"
)]
#[debug_requires(
    inputs.ras.is_none_or(|s| s.min_holes() == 0 || s.min_holes() == s.max_holes()),
    "a core-excited reference has one number of holes in RAS1"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the state, its shifts, the stop and the four tenants"
)]
#[expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the classes' bases and the amplitudes, returned whole as ClassEnergy's are; sized once"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the classes, then the recurrence, turn for turn"
)]
#[track_caller]
pub fn solve<H, I>(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    (shift, ipea): (Shift, f64),
    options: &Options,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Solution>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let space = inputs.space;
    let c = space.counts;
    let largest = CLASSES.iter().map(|&k| basis(k, c.act)).max().unwrap_or(1);
    let lwork = syevd_lwork(1..=largest, |k| gpu.syevd_lwork(k))?;
    let l = lens(&space, lwork)?;
    let (device, pinned) = solve_scratch(&space, lwork)?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < device || host_len < pinned {
        return Err(Error::config(format!(
            "caspt2 solve: its scratch is {} doubles and its host end {host_len}, under the \
             {device} and {pinned} it takes",
            scratch.len()
        )));
    }
    let sum = |a: &[usize]| a.iter().sum::<usize>();
    let (mut u_all, mut rest) = split_at_mut(scratch, sum(&l.u));
    let (mut s_all, mut rest) = split_at_mut(&mut rest, sum(&l.s));
    let (mut f_all, mut rest) = split_at_mut(&mut rest, sum(&l.factors));
    let (mut tin, mut rest) = split_at_mut(&mut rest, sum(&l.tuples));
    let (mut tout, mut rest) = split_at_mut(&mut rest, sum(&l.tuples));
    let (mut vectors, mut work) = split_at_mut(&mut rest, 7 * l.m + 4);
    let offsets = |a: &[usize]| -> Vec<usize> {
        a.iter()
            .scan(0, |o, &x| {
                *o += x;
                Some(*o - x)
            })
            .collect()
    };
    let (u_at, s_at, f_at, t_at) = (
        offsets(&l.u),
        offsets(&l.s),
        offsets(&l.factors),
        offsets(&l.tuples),
    );
    let energies = (
        &inputs.canonical.e_core[space.frozen..],
        &inputs.canonical.e_virt[..],
    );

    // Every class's walk at the shift: its U, its coordinates' unshifted
    // denominators and its right-hand side V.
    let mut slots = Vec::with_capacity(CLASSES.len());
    let (mut dens, mut rhs) = (Vec::with_capacity(l.m), Vec::with_capacity(l.m));
    for (k, &class) in CLASSES.iter().enumerate() {
        let batch = Batch::Budget;
        let (energy, corrected, pm, m, d) = if pairs_up(class) {
            let (energy, corrected, pm) = paired_shifted(
                gpu,
                class,
                inputs,
                batch,
                (shift, ipea),
                host,
                host_info,
                &mut work,
                info,
            )?;
            let [dp, dm] = pm.denominators(energies);
            let d: Vec<f64> = dp.into_iter().chain(dm).collect();
            let (m, pm) = (pm.m, Some(pm));
            (energy, corrected, pm, m, d)
        } else {
            let (energy, corrected, lambda) = run(
                gpu, class, inputs, batch, shift, ipea, host, host_info, &mut work, info,
            )?;
            let m = lambda.len();
            let d: Vec<f64> = (0..energy.g.len())
                .map(|x| lambda[x % m] + tuple_delta(class, energies, x / m))
                .collect();
            (energy, corrected, None, m, d)
        };
        // V = g D: the classes' g over the unshifted denominators, the
        // per-tuple ones over the shifted.
        let g: Vec<f64> = match &pm {
            Some(pm) => pm.g[0].iter().chain(&pm.g[1]).copied().collect(),
            None => energy.g.clone(),
        };
        let v: Vec<f64> = if pm.is_some() {
            g.iter().zip(&d).map(|(g, d)| g * d).collect()
        } else {
            g.iter()
                .zip(&d)
                .map(|(g, d)| g * (d + shift.sigma(*d)))
                .collect()
        };
        let u = if class == Class::Sijrs {
            vec![1.0]
        } else {
            energy.u.clone()
        };
        let mut to = part_mut(&mut u_all, u_at[k], u.len());
        up(gpu, host, &mut to, &u)?;
        if l.s[k] > 0 && !d.is_empty() {
            let dd = basis(class, c.act).pow(2);
            let (mut a, mut rest) = split_at_mut(&mut work, dd);
            let mut s = part_mut(&mut s_all, s_at[k], dd);
            class_block(gpu, class, inputs, host, &mut s, &mut a, &mut rest)?;
        }
        let count = tuples(class, &c);
        slots.push(Slot {
            solved: Solved {
                class,
                at: dens.len(),
                len: d.len(),
                u,
                paired: pm,
                uncoupled: energy.energy,
                corrected,
                contribution: 0.0,
            },
            m: if class == Class::Sijrs { 1 } else { m },
            tin: t_at[k],
            tuples: count,
        });
        dens.extend(d);
        rhs.extend(v);
    }
    let m = dens.len();
    let coupled = c.act > 0;

    // The f_it factors, once a state.
    if coupled {
        for (k, &(pc, qc)) in sigma_it::PAIRS.iter().enumerate() {
            let (sp, sq) = (&slots[at(pc)], &slots[at(qc)]);
            if sp.kept() * sq.kept() == 0 {
                continue;
            }
            let bases = (
                part(&u_all, u_at[at(pc)], sp.solved.u.len()),
                part(&u_all, u_at[at(qc)], sq.solved.u.len()),
            );
            let mut out = part_mut(&mut f_all, f_at[k], l.factors[k]);
            sigma_it::factor(
                gpu,
                (pc, qc),
                inputs,
                bases,
                (sp.kept(), sq.kept()),
                host,
                &mut out,
                &mut work,
            )?;
        }
    }

    // PCG's vectors: x, r, z, p, A p, D + Σ and M, the three scalars and
    // the 1.0.
    let shifted: Vec<f64> = dens.iter().map(|d| d + shift.sigma(*d)).collect();
    let least = shifted
        .iter()
        .fold(f64::INFINITY, |a: f64, d| a.min(d.abs()));
    let inverse: Vec<f64> = shifted.iter().map(|d| 1.0 / d).collect();
    let (mut x, mut rest) = split_at_mut(&mut vectors, m);
    let (mut r, mut rest) = split_at_mut(&mut rest, m);
    let (mut z, mut rest) = split_at_mut(&mut rest, m);
    let (mut p, mut rest) = split_at_mut(&mut rest, m);
    let (mut q, mut rest) = split_at_mut(&mut rest, m);
    let (mut dsh, mut rest) = split_at_mut(&mut rest, m);
    let (mut minv, mut rest) = split_at_mut(&mut rest, m);
    let (mut scalars, mut one) = split_at_mut(&mut rest, 3);
    let mut one = part_mut(&mut one, 0, 1);
    up(gpu, host, &mut one, &[1.0])?;
    up(gpu, host, &mut dsh, &shifted)?;
    up(gpu, host, &mut minv, &inverse)?;
    let minus_v: Vec<f64> = rhs.iter().map(|v| -v).collect();
    up(gpu, host, &mut r, &minus_v)?;
    let on = gpu.stream();
    on.zero(&mut x)?;

    let solved: Vec<Solved> = slots.iter().map(|s| s.solved.clone()).collect();
    let mut solution = Solution {
        classes: solved,
        amplitudes: Vec::new(),
        e_shift: 0.0,
        e2: 0.0,
        norm: 0.0,
        iterations: 0,
        residual: 0.0,
        least_denominator: least,
    };
    if m == 0 {
        return Ok(solution);
    }
    // In range: the amplitudes are within the 32-bit index
    // (`solve_scratch`).
    let mi = m as i32;
    let op = Operator {
        gpu,
        inputs,
        slots: &slots,
        u: std::array::from_fn(|k| part(&u_all, u_at[k], slots[k].solved.u.len())),
        s: std::array::from_fn(|k| part(&s_all, s_at[k], l.s[k])),
        factors: std::array::from_fn(|k| part(&f_all, f_at[k], l.factors[k])),
        shifted: part(&dsh, 0, m),
        shifted_host: &shifted,
        coupled,
    };
    let one = part(&one, 0, 1);
    let minv = part(&minv, 0, m);
    // Each scalar `a·b` into its slot, read after the turn's last enqueue.
    let dot = |a: &PartMut<'_, f64>, b: &PartMut<'_, f64>, to: &mut PartMut<'_, f64>| {
        gpu.gemm(OP_T, OP_N, 1, 1, mi, 1.0, a, mi, b, mi, 0.0, to, 1)
    };
    let read = |host: &mut Option<H>, scalars: &PartMut<'_, f64>| -> Result<[f64; 3]> {
        let v = down(gpu, host, &part(scalars, 0, 3))?;
        Ok([v[0], v[1], v[2]])
    };
    gpu.dgmm(LEFT, mi, 1, &r, mi, &minv, &mut z, mi)?;
    on.copy_device(&mut p, &z)?;
    dot(&r, &r, &mut part_mut(&mut scalars, 1, 1))?;
    dot(&r, &z, &mut part_mut(&mut scalars, 2, 1))?;
    let [_, mut rr, mut rz] = read(host, &scalars)?;
    let mut iterations = 0;
    while rr.sqrt() > options.tolerance {
        if iterations == options.max_iterations {
            return Err(Error::numerical(format!(
                "caspt2 solve: the residual is {:.3e} after {iterations} sweeps, above the {:.1e} \
                 it stops at",
                rr.sqrt(),
                options.tolerance
            )));
        }
        iterations += 1;
        op.apply(&p, &mut q, (&mut tin, &mut tout), &mut work, host)?;
        dot(&p, &q, &mut part_mut(&mut scalars, 0, 1))?;
        let [pq, _, _] = read(host, &scalars)?;
        if pq == 0.0 || !pq.is_finite() {
            return Err(Error::numerical(format!(
                "caspt2 solve: a direction's p·Ap is {pq:e} at sweep {iterations}"
            )));
        }
        let alpha = rz / pq;
        gpu.gemm(
            OP_N, OP_N, mi, 1, 1, alpha, &p, mi, &one, 1, 1.0, &mut x, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, 1, 1, -alpha, &q, mi, &one, 1, 1.0, &mut r, mi,
        )?;
        gpu.dgmm(LEFT, mi, 1, &r, mi, &minv, &mut z, mi)?;
        dot(&r, &r, &mut part_mut(&mut scalars, 1, 1))?;
        dot(&r, &z, &mut part_mut(&mut scalars, 2, 1))?;
        let [_, next_rr, next_rz] = read(host, &scalars)?;
        rr = next_rr;
        if rr.sqrt() <= options.tolerance {
            break;
        }
        let beta = next_rz / rz;
        rz = next_rz;
        gpu.gemm(OP_N, OP_N, mi, 1, 1, 1.0, &z, mi, &one, 1, beta, &mut p, mi)?;
    }

    // One product more: the Hylleraas value and the true residual.
    op.apply(&x, &mut q, (&mut tin, &mut tout), &mut work, host)?;
    let xs = down(gpu, host, &x)?;
    let ax = down(gpu, host, &q)?;
    let residual = ax
        .iter()
        .zip(&rhs)
        .map(|(a, v)| (a + v) * (a + v))
        .sum::<f64>()
        .sqrt();
    for (slot, solved) in slots.iter().zip(&mut solution.classes) {
        let range = slot.solved.at..slot.solved.at + slot.solved.len;
        solved.contribution = range.map(|k| 2.0 * xs[k] * rhs[k] + xs[k] * ax[k]).sum();
    }
    solution.e_shift = solution.classes.iter().map(|s| s.contribution).sum();
    let correction: f64 = xs
        .iter()
        .zip(&dens)
        .map(|(x, d)| shift.sigma(*d) * x * x)
        .sum();
    solution.e2 = solution.e_shift - correction;
    solution.norm = xs.iter().map(|x| x * x).sum();
    solution.iterations = iterations;
    solution.residual = residual;
    solution.amplitudes = xs;
    Ok(solution)
}
