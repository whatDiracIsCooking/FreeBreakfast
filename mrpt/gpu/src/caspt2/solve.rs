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
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, PartMut, part, part_mut,
    split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;

use super::classes::{
    Held, Level, OrbitalEnergies, Paired, block_scratch, class_block, class_scratch,
    paired_shifted, pairs_up, run, tuple_delta,
};
use super::sigma_it::{basis, tuples};
use super::sigma_ta::{TaPair, sigma_ta_scratch};
use super::{Inputs, Shift, Space, sigma_ia, sigma_it};
use crate::class::{Batch, Class};

mod operator;

use operator::{Iterates, Operator, Scratch, at};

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
    fn default() -> Self {
        Self {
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

/// Returns the `(device, pinned)` doubles of scratch [`solve`] takes over
/// `space`.
///
/// `lwork` is syevd's work at every order up to the largest class basis
/// (`fb_core_gpu::device::syevd_lwork(1..=d, …)`). On the device: every
/// class's U, the f_ta lower classes' S, the f_it factors, the paired
/// classes' per-tuple coordinates and σ, PCG's seven vectors over the
/// amplitudes at every mode kept, `Σ tuples × d`, and the largest scratch
/// a class, a block or a coupling takes, which the classes walk at the
/// widest batch it holds; pinned, the classes' and the amplitudes. A
/// budget that cannot hold them refuses the run before anything is
/// allocated.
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
pub(super) fn down<H>(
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
pub(super) fn up<H>(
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

/// The solve's device regions, in [`Lens`]' order.
struct Regions<'a> {
    /// Every class's U.
    u: PartMut<'a, f64>,
    /// The f_ta lower classes' S.
    s: PartMut<'a, f64>,
    /// The f_it factors.
    factors: PartMut<'a, f64>,
    scratch: Scratch<'a>,
}

/// Where each class's or pair's share of a region starts.
struct Places {
    u: Vec<usize>,
    s: Vec<usize>,
    factors: Vec<usize>,
    tuples: Vec<usize>,
}

impl Places {
    /// The running offsets of `l`'s lengths.
    fn of(l: &Lens) -> Self {
        let offsets = |a: &[usize]| -> Vec<usize> {
            a.iter()
                .scan(0, |o, &x| {
                    *o += x;
                    Some(*o - x)
                })
                .collect()
        };
        Self {
            u: offsets(&l.u),
            s: offsets(&l.s),
            factors: offsets(&l.factors),
            tuples: offsets(&l.tuples),
        }
    }
}

/// The system's host side: each coordinate's unshifted denominator and
/// its right-hand side V.
struct System {
    dens: Vec<f64>,
    rhs: Vec<f64>,
}

/// What the stages before the recurrence read: the state, its level and
/// the solve's layout.
struct Stages<'a, 'i> {
    gpu: &'a GpuResources,
    inputs: &'a Inputs<'i>,
    at: Level,
    /// The correlated core's and the virtuals' orbital energies.
    energies: OrbitalEnergies<'a>,
    lens: &'a Lens,
    places: &'a Places,
}

impl Stages<'_, '_> {
    /// Every class's walk at the shift, in [`CLASSES`]' order: its slot,
    /// and the system's denominators and right-hand side laid class by
    /// class.
    #[expect(
        clippy::disallowed_methods,
        reason = "the classes' slots and the system's host side, sized once"
    )]
    #[track_caller]
    fn walks<H, I>(
        &self,
        regions: &mut Regions<'_>,
        host: &mut Option<H>,
        host_info: &mut Option<I>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<(Vec<Slot>, System)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let m = self.lens.m;
        let mut slots = Vec::with_capacity(CLASSES.len());
        let (mut dens, mut rhs) = (Vec::with_capacity(m), Vec::with_capacity(m));
        for k in 0..CLASSES.len() {
            let (slot, d, v) = self.class_walk(k, dens.len(), regions, host, host_info, info)?;
            slots.push(slot);
            dens.extend(d);
            rhs.extend(v);
        }
        Ok((slots, System { dens, rhs }))
    }

    /// The walk of [`CLASSES`]' class `k` at the shift, its coordinates
    /// from `first` of the amplitudes: its U up, its S built where σ reads
    /// it, and beside its slot its coordinates' unshifted denominators and
    /// its right-hand side V.
    #[expect(
        clippy::disallowed_macros,
        reason = "the class's basis, returned whole as ClassEnergy's is; sized once"
    )]
    #[track_caller]
    fn class_walk<H, I>(
        &self,
        k: usize,
        first: usize,
        regions: &mut Regions<'_>,
        host: &mut Option<H>,
        host_info: &mut Option<I>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<(Slot, Vec<f64>, Vec<f64>)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, inputs, energies) = (self.gpu, self.inputs, self.energies);
        let (class, c, shift) = (CLASSES[k], inputs.space.counts, self.at.shift);
        let work = &mut regions.scratch.work;
        let batch = Batch::Budget;
        let held = Held {
            host: &mut *host,
            host_info,
            scratch: &mut *work,
            info,
        };
        let (energy, corrected, pm, m, d) = if pairs_up(class) {
            let (energy, corrected, pm) = paired_shifted(gpu, class, inputs, batch, self.at, held)?;
            let [dp, dm] = pm.denominators(energies);
            let d: Vec<f64> = dp.into_iter().chain(dm).collect();
            let (m, pm) = (pm.m, Some(pm));
            (energy, corrected, pm, m, d)
        } else {
            let (energy, corrected, lambda) = run(gpu, class, inputs, batch, self.at, held)?;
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
        let mut to = part_mut(&mut regions.u, self.places.u[k], u.len());
        up(gpu, host, &mut to, &u)?;
        if self.lens.s[k] > 0 && !d.is_empty() {
            let dd = basis(class, c.act).pow(2);
            let (mut a, mut rest) = split_at_mut(work, dd);
            let mut s = part_mut(&mut regions.s, self.places.s[k], dd);
            class_block(gpu, class, inputs, host, &mut s, &mut a, &mut rest)?;
        }
        let slot = Slot {
            solved: Solved {
                class,
                at: first,
                len: d.len(),
                u,
                paired: pm,
                uncoupled: energy.energy,
                corrected,
                contribution: 0.0,
            },
            m: if class == Class::Sijrs { 1 } else { m },
            tin: self.places.tuples[k],
            tuples: tuples(class, &c),
        };
        Ok((slot, d, v))
    }

    /// The f_it factors of the classes `slots` solved, once a state.
    #[track_caller]
    fn factors<H>(&self, slots: &[Slot], regions: &mut Regions<'_>, host: &mut Option<H>) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (l, places) = (self.lens, self.places);
        for (k, &(pc, qc)) in sigma_it::PAIRS.iter().enumerate() {
            let (sp, sq) = (&slots[at(pc)], &slots[at(qc)]);
            if sp.kept() * sq.kept() == 0 {
                continue;
            }
            let bases = (
                part(&regions.u, places.u[at(pc)], sp.solved.u.len()),
                part(&regions.u, places.u[at(qc)], sq.solved.u.len()),
            );
            let mut out = part_mut(&mut regions.factors, places.factors[k], l.factors[k]);
            sigma_it::factor(
                self.gpu,
                (pc, qc),
                self.inputs,
                bases,
                (sp.kept(), sq.kept()),
                host,
                &mut out,
                &mut regions.scratch.work,
            )?;
        }
        Ok(())
    }
}

impl Solution {
    /// The solution before the recurrence: `slots`' classes, nothing
    /// solved, at the least shifted denominator `least`.
    fn before(slots: &[Slot], least: f64) -> Self {
        Self {
            classes: slots.iter().map(|s| s.solved.clone()).collect(),
            amplitudes: Vec::new(),
            e_shift: 0.0,
            e2: 0.0,
            norm: 0.0,
            iterations: 0,
            residual: 0.0,
            least_denominator: least,
        }
    }
}

/// Runs the coupled first-order solve of the state `inputs` at `shift` and
/// `ipea` on gpu0 (the module's).
///
/// It runs every class's uncoupled walk at the shift
/// ([`super::classes::shifted_class_energy`]'s, the paired classes'
/// [`super::classes::paired`]'s), its U up, the f_ta lower classes' S
/// ([`class_block`]) and the f_it factors built once, then PCG over every
/// class's amplitudes to `options`' tolerance. `scratch` and `host` hold
/// [`solve_scratch`]'s doubles at syevd's work over the classes' orders,
/// which this queries on `gpu`; `info` and `host_info` one `i32` each, the
/// eigensolves' flag. A class's poles are its walk's, judged at the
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
    reason = "its callers are outside this file group"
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
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < device || host_len < pinned {
        return Err(Error::config(format!(
            "caspt2 solve: its scratch is {} doubles and its host end {host_len}, under the \
             {device} and {pinned} it takes",
            scratch.len()
        )));
    }
    let sum = |a: &[usize]| a.iter().sum::<usize>();
    let (u, mut rest) = split_at_mut(scratch, sum(&l.u));
    let (s, mut rest) = split_at_mut(&mut rest, sum(&l.s));
    let (factors, mut rest) = split_at_mut(&mut rest, sum(&l.factors));
    let (tin, mut rest) = split_at_mut(&mut rest, sum(&l.tuples));
    let (tout, mut rest) = split_at_mut(&mut rest, sum(&l.tuples));
    let (mut vectors, work) = split_at_mut(&mut rest, 7 * l.m + 4);
    let scratch = Scratch { tin, tout, work };
    let mut regions = Regions {
        u,
        s,
        factors,
        scratch,
    };
    let places = Places::of(&l);
    let energies = OrbitalEnergies {
        core: &inputs.canonical.e_core[space.frozen..],
        virt: &inputs.canonical.e_virt[..],
    };
    let stages = Stages {
        gpu,
        inputs,
        at: Level { shift, ipea },
        energies,
        lens: &l,
        places: &places,
    };

    let (slots, system) = stages.walks(&mut regions, host, host_info, info)?;
    let m = system.dens.len();
    let coupled = c.act > 0;
    if coupled {
        stages.factors(&slots, &mut regions, host)?;
    }

    // PCG's vectors: x, r, z, p, A p, D + Σ and M, the three scalars and
    // the 1.0.
    let shifted: Vec<f64> = system.dens.iter().map(|d| d + shift.sigma(*d)).collect();
    let least = shifted
        .iter()
        .fold(f64::INFINITY, |a: f64, d| a.min(d.abs()));
    let inverse: Vec<f64> = shifted.iter().map(|d| 1.0 / d).collect();
    let (mut x, mut rest) = split_at_mut(&mut vectors, m);
    let (mut r, mut rest) = split_at_mut(&mut rest, m);
    let (z, mut rest) = split_at_mut(&mut rest, m);
    let (p, mut rest) = split_at_mut(&mut rest, m);
    let (q, mut rest) = split_at_mut(&mut rest, m);
    let (mut dsh, mut rest) = split_at_mut(&mut rest, m);
    let (mut minv, mut rest) = split_at_mut(&mut rest, m);
    let (scalars, mut one) = split_at_mut(&mut rest, 3);
    let mut one = part_mut(&mut one, 0, 1);
    up(gpu, host, &mut one, &[1.0])?;
    up(gpu, host, &mut dsh, &shifted)?;
    up(gpu, host, &mut minv, &inverse)?;
    let minus_v: Vec<f64> = system.rhs.iter().map(|v| -v).collect();
    up(gpu, host, &mut r, &minus_v)?;
    gpu.stream().zero(&mut x)?;

    let mut solution = Solution::before(&slots, least);
    if m == 0 {
        return Ok(solution);
    }
    let op = Operator {
        gpu,
        inputs,
        slots: &slots,
        u: std::array::from_fn(|k| part(&regions.u, places.u[k], slots[k].solved.u.len())),
        s: std::array::from_fn(|k| part(&regions.s, places.s[k], l.s[k])),
        factors: std::array::from_fn(|k| part(&regions.factors, places.factors[k], l.factors[k])),
        shifted: part(&dsh, 0, m),
        shifted_host: &shifted,
        inverse: part(&minv, 0, m),
        one: part(&one, 0, 1),
        coupled,
    };
    let mut it = Iterates {
        x,
        r,
        z,
        p,
        q,
        scalars,
    };
    let scratch = &mut regions.scratch;
    solution.iterations = op.recurrence(&mut it, scratch, options, host)?;
    op.hylleraas(&system, shift, &mut it, scratch, host, &mut solution)?;
    Ok(solution)
}
