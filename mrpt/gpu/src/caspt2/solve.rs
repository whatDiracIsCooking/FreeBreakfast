//! The coupled first-order equation over every class's amplitudes and the
//! total (`docs/caspt2.md`, "The coupled solve"): [`solve`] over the
//! scratch [`solve_scratch`] sizes, and [`multipliers`], the same
//! operator's solve at a caller's right-hand side over a solved state's
//! bases (`docs/caspt2_gradient.md`, "The amplitudes' multiplier").
//!
//! **The coordinates** are each class's orthonormal ones, one vector over
//! the eight in [`CLASSES`]' order: Sr's, Si's and Sir's PC's per-tuple
//! coordinates over U
//! ([`ClassEnergy::g`](crate::class_solve::ClassEnergy::g)'s layout), and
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
//! The operator is symmetric, so an adjoint of the amplitudes is one more
//! solve with it: [`multipliers`] runs the recurrence from r = s in the
//! place of −V.
//!
//! Safe Rust, as the rest of the crate: every step is a BLAS call, a
//! recipe or a class's function on the caller's stream and scratch.

use std::borrow::Cow;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, PartMut, part, part_mut,
    split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;

use super::classes::{Level, OrbitalEnergies, Paired, block_scratch, class_scratch, pairs_up};
use super::sigma_it::{basis, tuples};
use super::sigma_ta::{PAIRS as TA, sigma_ta_scratch};
use super::{Inputs, Shift, Space, sigma_ia, sigma_it};
use crate::class::{Batch, Class};
use crate::integrals::Counts;

mod operator;
mod walks;

use operator::{Iterates, Operator, Scratch, at};
use walks::{Stages, System};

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

/// The f_ia pairs, the smaller class first.
pub(super) const IA: [(Class, Class); 3] = [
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
    /// A floor under the cut of each class's metric, relative to its
    /// largest eigenvalue; at 0 the cut is PC's own
    /// (`docs/caspt2.md`, "The classes"). An IPEA ε ≠ 0 reads none.
    pub floor: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            max_iterations: 200,
            floor: 0.0,
        }
    }
}

/// The eigenbasis of a class's metric without its null modes, which no
/// residual reaches: the modes a cut dropped, then the kept ones.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    /// The dropped modes among [`Span::sigma`], the first.
    pub dropped: usize,
    /// S's eigenvalues, ascending.
    pub sigma: Vec<f64>,
    /// Their eigenvectors, a column each, `d` long.
    pub v: Vec<f64>,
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
    /// The eigenbasis of S its U spans the kept part of, where the cut
    /// dropped a mode that is not null; at an IPEA ε ≠ 0 none.
    pub span: Option<Span>,
    /// Its uncoupled energy at the shift, E_shift's, hartree.
    pub uncoupled: f64,
    /// Its uncoupled E2, the shift's correction taken.
    pub corrected: f64,
    /// Its share of the coupled E_shift, `2 x·V + x·(A x)` over its own
    /// coordinates.
    pub contribution: f64,
}

impl Solved {
    /// The modes a tuple of its per-tuple coordinates, U's columns over `n`
    /// active orbitals; Sijrs's 1.
    pub(super) fn modes(&self, n: usize) -> usize {
        match &self.paired {
            _ if self.class == Class::Sijrs => 1,
            Some(pm) => pm.m,
            None => (self.u.len())
                .checked_div(basis(self.class, n))
                .unwrap_or(0),
        }
    }

    /// Its coordinates `own` as the couplings read them, one a tuple and
    /// mode: a paired class's ± ones through T.
    pub(super) fn per_tuple<'a>(&self, own: &'a [f64]) -> Cow<'a, [f64]> {
        match &self.paired {
            Some(pm) => {
                let (plus, minus) = own.split_at(pm.pairs(0) * pm.lambda[0].len());
                Cow::Owned(pm.to_tuples([plus, minus]))
            }
            None => Cow::Borrowed(own),
        }
    }
}

/// The coupled solve's result.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    /// The denominators' shift it was solved at.
    pub shift: Shift,
    /// Each class in [`CLASSES`]' order.
    pub classes: Vec<Solved>,
    /// The first-order amplitudes x in the orthonormal coordinates, every
    /// class's (the module's "The coordinates"); uncoupled, −g.
    pub amplitudes: Vec<f64>,
    /// Each coordinate's unshifted denominator D = λ_k + Δ_t.
    pub denominators: Vec<f64>,
    /// Each coordinate's V = Uᵀb, what E2 = 2 y·V + y·(D + C) y reads
    /// beside the operator.
    pub rhs: Vec<f64>,
    /// Each class's S in [`CLASSES`]' order, `d × d` row-major, of those
    /// the f_ta couplings read it of; empty for the rest.
    pub metrics: Vec<Vec<f64>>,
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
        // S, A and their build, then S's eigensolve over the two.
        let block = 2 * d * d + block_scratch(class, c)?;
        l.work = l.work.max(block).max(2 * d * d + d + lwork);
        l.pinned = l.pinned.max(d * d);
        if lower(class) && n > 0 {
            l.s[k] = d * d;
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

/// A solved class as the product reads it: its [`Solved`] and where its
/// per-tuple coordinates lie.
struct Slot<'a> {
    solved: &'a Solved,
    /// PC's modes a tuple, U's columns; Sijrs's 1.
    m: usize,
    /// Its per-tuple coordinates' place in the paired classes' region.
    tin: usize,
    /// Its tuples.
    tuples: usize,
}

impl<'a> Slot<'a> {
    /// The slot of [`CLASSES`]' class `k`, `solved`, over `counts`.
    fn of(k: usize, solved: &'a Solved, counts: &Counts, places: &Places) -> Self {
        let class = solved.class;
        Self {
            solved,
            m: solved.modes(counts.act),
            tin: places.tuples[k],
            tuples: tuples(class, counts),
        }
    }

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
    /// PCG's vectors and scalars.
    vectors: PartMut<'a, f64>,
    scratch: Scratch<'a>,
}

/// Lends `run` the regions of `scratch`, cut to `l`'s lengths.
fn with_regions<R>(
    l: &Lens,
    scratch: &mut impl DeviceSliceMut<f64>,
    run: impl FnOnce(&mut Regions<'_>) -> Result<R>,
) -> Result<R> {
    let sum = |a: &[usize]| a.iter().sum::<usize>();
    let (u, mut rest) = split_at_mut(scratch, sum(&l.u));
    let (s, mut rest) = split_at_mut(&mut rest, sum(&l.s));
    let (factors, mut rest) = split_at_mut(&mut rest, sum(&l.factors));
    let (tin, mut rest) = split_at_mut(&mut rest, sum(&l.tuples));
    let (tout, mut rest) = split_at_mut(&mut rest, sum(&l.tuples));
    let (vectors, work) = split_at_mut(&mut rest, 7 * l.m + 4);
    run(&mut Regions {
        u,
        s,
        factors,
        vectors,
        scratch: Scratch { tin, tout, work },
    })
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

/// What a solve with the coupled operator ends at.
struct Ended {
    /// The solution x.
    x: Vec<f64>,
    /// `(D + Σ + C) x`, one product more.
    product: Vec<f64>,
    /// The true residual norm against the right-hand side.
    residual: f64,
    /// The sweeps run.
    iterations: usize,
}

/// A state and the solve's layout over it: what [`solve`] and
/// [`multipliers`] both run on.
struct Laid<'a, 'i> {
    gpu: &'a GpuResources,
    inputs: &'a Inputs<'i>,
    lens: &'a Lens,
    places: &'a Places,
    /// The function an error names.
    what: &'static str,
}

impl Laid<'_, '_> {
    /// The f_it factors of the classes `slots` solved, once a state.
    #[track_caller]
    fn factors<H>(
        &self,
        slots: &[Slot<'_>],
        regions: &mut Regions<'_>,
        host: &mut Option<H>,
    ) -> Status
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

    /// Solves `(D + Σ + C) x = rhs` from zero to `options`' tolerance over
    /// `classes`, whose U and S `regions` hold, at the shifted denominators
    /// `shifted`; it builds the f_it factors, once a call.
    #[track_caller]
    fn run<H>(
        &self,
        classes: &[Solved],
        shifted: &[f64],
        rhs: &[f64],
        regions: &mut Regions<'_>,
        options: &Options,
        host: &mut Option<H>,
    ) -> Result<Ended>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, l, places) = (self.gpu, self.lens, self.places);
        let (m, counts) = (rhs.len(), &self.inputs.space.counts);
        let slots: Vec<Slot<'_>> = (classes.iter().enumerate())
            .map(|(k, solved)| Slot::of(k, solved, counts, places))
            .collect();
        let coupled = counts.act > 0;
        if coupled {
            self.factors(&slots, regions, host)?;
        }

        // PCG's vectors: x, r, z, p, A p, D + Σ and M, the three scalars
        // and the 1.0.
        let inverse: Vec<f64> = shifted.iter().map(|d| 1.0 / d).collect();
        let (mut x, mut rest) = split_at_mut(&mut regions.vectors, m);
        let (mut r, mut rest) = split_at_mut(&mut rest, m);
        let (z, mut rest) = split_at_mut(&mut rest, m);
        let (p, mut rest) = split_at_mut(&mut rest, m);
        let (q, mut rest) = split_at_mut(&mut rest, m);
        let (mut dsh, mut rest) = split_at_mut(&mut rest, m);
        let (mut minv, mut rest) = split_at_mut(&mut rest, m);
        let (scalars, mut one) = split_at_mut(&mut rest, 3);
        let mut one = part_mut(&mut one, 0, 1);
        up(gpu, host, &mut one, &[1.0])?;
        up(gpu, host, &mut dsh, shifted)?;
        up(gpu, host, &mut minv, &inverse)?;
        up(gpu, host, &mut r, rhs)?;
        gpu.stream().zero(&mut x)?;

        let op = Operator {
            what: self.what,
            gpu,
            inputs: self.inputs,
            slots: &slots,
            u: std::array::from_fn(|k| part(&regions.u, places.u[k], classes[k].u.len())),
            s: std::array::from_fn(|k| part(&regions.s, places.s[k], l.s[k])),
            factors: std::array::from_fn(|k| {
                part(&regions.factors, places.factors[k], l.factors[k])
            }),
            shifted: part(&dsh, 0, m),
            shifted_host: shifted,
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
        let iterations = op.recurrence(&mut it, scratch, options, host)?;
        op.apply(&it.x, &mut it.q, scratch, host)?;
        let x = down(gpu, host, &it.x)?;
        let product = down(gpu, host, &it.q)?;
        let residual = (product.iter().zip(rhs))
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        Ok(Ended {
            x,
            product,
            residual,
            iterations,
        })
    }
}

impl Solution {
    /// The solution of `system` at `shift` before the recurrence, nothing
    /// solved.
    fn before(system: System, shift: Shift) -> Self {
        let least = (system.dens.iter())
            .map(|d| d + shift.sigma(*d))
            .fold(f64::INFINITY, |a: f64, d| a.min(d.abs()));
        Self {
            shift,
            classes: system.classes,
            amplitudes: Vec::new(),
            denominators: system.dens,
            rhs: system.rhs,
            metrics: system.metrics,
            e_shift: 0.0,
            e2: 0.0,
            norm: 0.0,
            iterations: 0,
            residual: 0.0,
            least_denominator: least,
        }
    }

    /// The shifted denominators D + σ(D).
    fn shifted(&self) -> Vec<f64> {
        (self.denominators.iter())
            .map(|d| d + self.shift.sigma(*d))
            .collect()
    }

    /// Takes the amplitudes `ended` and, from them and V, the Hylleraas
    /// value, each class's share of it and E2.
    fn close(&mut self, ended: Ended) {
        let (xs, ax, rhs) = (ended.x, ended.product, &self.rhs);
        for solved in &mut self.classes {
            let range = solved.at..solved.at + solved.len;
            solved.contribution = range.map(|k| 2.0 * xs[k] * rhs[k] + xs[k] * ax[k]).sum();
        }
        self.e_shift = self.classes.iter().map(|s| s.contribution).sum();
        let correction: f64 = (xs.iter().zip(&self.denominators))
            .map(|(x, d)| self.shift.sigma(*d) * x * x)
            .sum();
        self.e2 = self.e_shift - correction;
        self.norm = xs.iter().map(|x| x * x).sum();
        self.residual = ended.residual;
        self.iterations = ended.iterations;
        self.amplitudes = xs;
    }
}

/// Refuses a device scratch of `scratch` doubles or a host end `host`
/// under [`solve_scratch`]'s over `space` at `lwork`, naming `what`.
fn check_scratch<H: HostSliceMut<f64>>(
    what: &str,
    space: &Space,
    lwork: usize,
    scratch: usize,
    host: Option<&H>,
) -> Status {
    let (device, pinned) = solve_scratch(space, lwork)?;
    let host = host.map_or(0, HostSlice::len);
    if scratch < device || host < pinned {
        return Err(Error::config(format!(
            "{what}: its scratch is {scratch} doubles and its host end {host}, under the {device} \
             and {pinned} it takes"
        )));
    }
    Ok(())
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
    let what = "caspt2 solve";
    check_scratch(what, &space, lwork, scratch.len(), host.as_ref())?;
    let laid = Laid {
        gpu,
        inputs,
        lens: &l,
        places: &Places::of(&l),
        what,
    };
    let stages = Stages {
        laid: &laid,
        at: Level {
            shift,
            ipea,
            floor: options.floor,
        },
        energies: OrbitalEnergies {
            core: &inputs.canonical.e_core[space.frozen..],
            virt: &inputs.canonical.e_virt[..],
        },
    };
    with_regions(&l, scratch, |regions| {
        let system = stages.walks(regions, host, host_info, info)?;
        let mut solution = Solution::before(system, shift);
        if solution.rhs.is_empty() {
            return Ok(solution);
        }
        let minus_v: Vec<f64> = solution.rhs.iter().map(|v| -v).collect();
        let shifted = solution.shifted();
        let ended = laid.run(
            &solution.classes,
            &shifted,
            &minus_v,
            regions,
            options,
            host,
        )?;
        solution.close(ended);
        Ok(solution)
    })
}

/// The amplitudes' multipliers λ of [`multipliers`].
#[derive(Clone, Debug, PartialEq)]
pub struct Multipliers {
    /// λ over [`Solution::amplitudes`]' coordinates.
    pub lambda: Vec<f64>,
    /// The sweeps run.
    pub iterations: usize,
    /// The true residual norm `‖(D + Σ + C) λ − s‖`.
    pub residual: f64,
}

/// Solves `(D + Σ + C) λ = s` for a caller's `seed` s over the amplitudes
/// of `solution`, one state's solve over `inputs`.
///
/// It is [`solve`]'s recurrence, `options` and refusals on that solve's
/// bases, denominators, metrics and shift: no class's block is built and
/// no eigensolve runs, the f_it factors aside. s is the equation's whole
/// right-hand side, sign included: a functional `w E2(y) + s̄·y` of the
/// amplitudes takes `s = 2 w Σ y − s̄` ([`Solution::multiplier_seed`]). A
/// seed of zeros returns zeros without a sweep, nothing enqueued.
///
/// The bars of a derivative are first order in the residual, so its caller
/// sets a tolerance under the default's (`docs/caspt2_gradient.md`, "The
/// amplitudes' multiplier"). `scratch` and `host` hold [`solve_scratch`]'s
/// doubles, at any syevd work: the regions are the solve's own, free once
/// it returned.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`solve_scratch`]'s;
/// `Numerical` for a direction with `p·Ap` zero or not finite, a seed that
/// is not finite among them, or a solve still above the tolerance after
/// [`Options::max_iterations`] sweeps; an enqueue's or a read's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(seed.len(), solution.amplitudes.len()) && eq!(solution.classes.len(), CLASSES.len()),
    "the seed is over the amplitudes, the solve every class's"
)]
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && inputs.dm3.len() == inputs.space.counts.act.pow(6),
    "dm1 is n_act², dm2 n_act⁴ and dm3 n_act⁶"
)]
#[track_caller]
pub fn multipliers<H>(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    solution: &Solution,
    seed: &[f64],
    options: &Options,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Multipliers>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    if seed.iter().all(|s| *s == 0.0) {
        return Ok(Multipliers {
            lambda: seed.iter().map(|_| 0.0).collect(),
            iterations: 0,
            residual: 0.0,
        });
    }
    let l = lens(&inputs.space, 0)?;
    let what = "caspt2 multipliers";
    check_scratch(what, &inputs.space, 0, scratch.len(), host.as_ref())?;
    let laid = Laid {
        gpu,
        inputs,
        lens: &l,
        places: &Places::of(&l),
        what,
    };
    with_regions(&l, scratch, |regions| {
        for (k, solved) in solution.classes.iter().enumerate() {
            let (u, s) = (&solved.u, &solution.metrics[k]);
            let mut to = part_mut(&mut regions.u, laid.places.u[k], u.len());
            up(gpu, host, &mut to, u)?;
            let mut to = part_mut(&mut regions.s, laid.places.s[k], s.len());
            up(gpu, host, &mut to, s)?;
        }
        let shifted = solution.shifted();
        let ended = laid.run(&solution.classes, &shifted, seed, regions, options, host)?;
        Ok(Multipliers {
            lambda: ended.x,
            iterations: ended.iterations,
            residual: ended.residual,
        })
    })
}
