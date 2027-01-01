//! Runs one state's functional backwards ([`energy_adjoint`]), from its
//! solve to its bars on h, B, f and the CI vector
//! (`docs/caspt2_gradient.md`, "The amplitudes' multiplier" to "f̄, z^c and
//! Φ").
//!
//! For a functional `w E2(y) + s̄·y` of the solved amplitudes, in order:
//!
//! ```text
//! M λ = 2 w Σ y − s̄
//! Q   = L·(Ĥ + C) y + M_b·V + the shift's pairs     L = w y + λ,  M_b = 2 w y + λ
//! ```
//!
//! 1. λ by [`multipliers`], no sweep where its right-hand side is zero.
//! 2. Each class's bars at its share of the operands ([`class_adjoint`]),
//!    the shift's pairs beside (L, y), then each coupling's at (L, y) alone,
//!    a paired class's coordinates through T.
//! 3. E0^act's bar onto f_tu and γ; dm2f's and dm3f's onto dm2, dm3 and
//!    f_tu; dm4f's onto c and f_tu; and dm1's to dm3's, folded into dm3's
//!    by the traces, onto c.
//! 4. f's bars, symmetrized once, onto f̄; F^I's onto h and B through the
//!    core's density, `F^I = h + Σ_L (g_L B^L − ½ B^L D B^L)`, D = 2 on the
//!    whole core.
//!
//! **f is a variable of its own here.** f̄ is the functional's whole bar on
//! it, and what f owes to h, B and γ is in no other bar: that is Φ's,
//! `crate::nevpt2::zc::adjoint` at z = f̄, which a caller runs once at f̄ +
//! z^c. The bars and Φ's together are the functional's derivative.
//!
//! **The kept span turns with S** where a class's cut drops a function of
//! nonzero norm ([`Solved::span`](crate::caspt2::Solved::span)): before
//! step 2 `residuals` takes the couplings' residuals over its dropped
//! modes, and the class's adjoint the turn onto S's bar. A function that is
//! zero as a wavefunction has no residual, and dropping it leaves the bars
//! whole; [`Reversed::dropped`] counts both.

mod residuals;

use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_ci::rdm::{
    Parity as Swap, Rdm4FInputs, rdm3_adjoint_scratch_len, rdm4_f_adjoint,
    rdm4_f_adjoint_scratch_len, trans_rdm3_adjoint,
};
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, Part, PartMut,
    blas_extent, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, most_bytes, permute};
use fb_recipes::{Parity, axpy, symmetrize};

use self::residuals::residuals_len;
use super::stages::orbital_lens;
use super::{Built, Functional, Point};
use crate::caspt2::classes::delta_up;
use crate::caspt2::classes_adjoint::{
    self, AmplitudePair, Form, class_adjoint, class_adjoint_scratch,
};
use crate::caspt2::sigma_it::{basis, tuples};
use crate::caspt2::sigma_it_adjoint::Side;
use crate::caspt2::solve::{IA, up};
use crate::caspt2::{
    CLASSES, FockBlock, Inputs, Multipliers, Options, ShiftPairs, Solution, Space, Span,
    multipliers, sigma_ia_adjoint, sigma_it, sigma_it_adjoint, sigma_ta, sigma_ta_adjoint,
    solve_scratch,
};
use crate::class::{Batch, Class};
use crate::integrals::TILE_BYTES;
use crate::intermediates::adjoint::whole_mut;
use crate::nevpt2::adjoint::symmetrize as symmetrize_pairs;
use crate::nevpt2::qd_adjoint::{trace_scratch, traces_adjoint};

/// What [`energy`](super::energy) left of a state: where, the arrays it
/// built and its solve.
#[derive(Clone, Copy)]
pub struct Forward<'a> {
    /// Where it was evaluated, one CI vector.
    pub at: &'a Point<'a>,
    /// The arrays it built there.
    pub built: &'a Built<'a>,
    /// Its solve.
    pub solution: &'a Solution,
}

/// The functional of a state's amplitudes that is differentiated,
/// `w E2(y) + s̄·y`.
///
/// ```
/// use fb_mrpt::caspt2::adjoint::Seed;
///
/// // The state's own energy.
/// assert_eq!(Seed::default(), Seed { weight: 1.0, outside: None, dropped: None });
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seed<'a> {
    /// w, the weight on the state's E2.
    pub weight: f64,
    /// s̄, a caller's gradient over [`Solution::amplitudes`]' coordinates,
    /// which stands for a functional of the first-order function: what s̄
    /// itself reads of h, B and c is the caller's to differentiate.
    pub outside: Option<&'a [f64]>,
    /// What s̄ reads through the bases, `V_nᵀ b^s̄ yᵀ` where `s̄ = Uᵀ b^s̄`
    /// (`xms_adjoint::KetSeed::dropped`, its layout): read where a class
    /// has a [`Solved::span`](crate::caspt2::Solved::span), and none for an
    /// s̄ that does not turn with them.
    pub dropped: Option<&'a [f64]>,
}

impl Default for Seed<'_> {
    fn default() -> Self {
        Self {
            weight: 1.0,
            outside: None,
            dropped: None,
        }
    }
}

/// The bars [`energy_adjoint`] adds onto, on gpu0; the caller zeroes them.
pub struct EnergyBars<'a> {
    /// h̄, `n_mo²`: F^I's share, symmetric.
    pub h: PartMut<'a, f64>,
    /// Λ in B's layout: the MO blocks' and F^I's share, each Λ_L left
    /// symmetric whole, what it held among it.
    pub lambda: PartMut<'a, f64>,
    /// f̄, `n_mo²`, symmetric, over every orbital; the frozen core's rows
    /// and columns take nothing.
    pub fock: PartMut<'a, f64>,
    /// c̄, the CI vector's length, raw, through the RDMs alone. It is the
    /// derivative among the unit vectors of c's spin; its component along
    /// c is no derivative, the metrics' hole terms taking ⟨c∣c⟩ = 1.
    pub vector: PartMut<'a, f64>,
}

/// What [`energy_adjoint`] reports beside its bars.
#[derive(Clone, Debug, PartialEq)]
pub struct Reversed {
    /// λ and its solve.
    pub multipliers: Multipliers,
    /// The functions of each class's basis its cut dropped, in
    /// [`CLASSES`]' order, those zero as wavefunctions among them (the
    /// module's).
    pub dropped: [usize; 8],
}

/// The contractions of dm2f's and dm3f's bars with f and with their RDM,
/// onto that RDM's bar and onto f_tu's.
const CLOSURES: [[&str; 2]; 2] = [
    ["pq,tu->pqtu", "pq,pqtu->tu"],
    ["pqrs,tu->pqrstu", "pqrs,pqrstu->tu"],
];

/// F^I's exchange backwards, D B^L's core rows against z.
const EXCHANGE: &str = "pr,riQ->piQ";

/// B's or Λ's core columns, `[p][i][Q]`, of `[p][q][Q]`.
fn core_columns(space: &Space) -> Block {
    let (m, q) = (space.n_mo(), space.counts.aux);
    Block::of(&[m, m, q], &[0; 3], &[m, space.n_core(), q])
}

/// The reverse's device tenants, in order, and what every stage works in.
struct Lens {
    /// Each class's U, `d²`.
    u: [usize; 8],
    /// Each class's per-tuple coordinates, `tuples × d`, once for L and
    /// once for y.
    sides: [usize; 8],
    /// [`RawBars`]' in its fields' order.
    bars: [usize; 9],
    /// The most a stage takes.
    work: usize,
    pinned: usize,
}

impl Lens {
    /// `space`'s over `n_det` determinants, the RDMs' tiles `width` wide.
    fn new(space: &Space, n_det: usize, width: usize) -> Result<Self> {
        let c = &space.counts;
        let (n, mm) = (c.act, space.n_mo().pow(2));
        let [n2, n4, n6] = [2, 4, 6].map(|k| n.pow(k));
        let mut pinned = mm;
        let mut work = Self::rdms_work(n, n_det, width)?.max(Self::fock_work(space)?);
        work = work.max(residuals_len(space)?);
        for class in CLASSES {
            let (device, host) = class_adjoint_scratch(class, c, Batch::Budget)?;
            work = work.max(device);
            pinned = pinned.max(host).max(tuples(class, c) * basis(class, n));
            pinned = pinned.max(basis(class, n).pow(2));
        }
        for (p, q) in sigma_it::PAIRS {
            work = work.max(sigma_it_adjoint::sigma_adjoint_scratch(p, q, c)?);
        }
        for pair in sigma_ta::PAIRS {
            let (p, q) = pair.classes();
            work = work.max(sigma_ta_adjoint::sigma_ta_adjoint_scratch(p, q, space)?);
        }
        for (p, q) in IA {
            work = work.max(sigma_ia_adjoint::sigma_adjoint_scratch(p, q, space)?);
        }
        Ok(Self {
            u: CLASSES.map(|class| basis(class, n).pow(2)),
            sides: CLASSES.map(|class| tuples(class, c) * basis(class, n)),
            bars: [n2, n4, n6, n2, n4, n6, n2, mm, mm],
            work,
            pinned,
        })
    }

    /// The RDMs' bars' way onto the vector and f_tu.
    fn rdms_work(n: usize, n_det: usize, width: usize) -> Result<usize> {
        let [f, dm2, dm3] = [2, 4, 6].map(|k| Block::whole(&[n; 6][..k]));
        let closures = most_bytes([
            (CLOSURES[0][0], &f, &f, &dm2),
            (CLOSURES[0][1], &f, &dm2, &f),
            (CLOSURES[1][0], &dm2, &f, &dm3),
            (CLOSURES[1][1], &dm2, &dm3, &f),
        ])?;
        let width = width.clamp(1, n_det.max(1));
        let dm3s = rdm3_adjoint_scratch_len(n, n_det, width, Swap::None, false);
        Ok((closures.div_ceil(size_of::<f64>()))
            .max(n * n + trace_scratch(n)?)
            .max(rdm4_f_adjoint_scratch_len(n, n_det, width))
            .max(2 * n_det + dm3s))
    }

    /// F^I's bar's way onto h and Λ: z, D, g and w, and the exchange's.
    fn fock_work(space: &Space) -> Result<usize> {
        let (m, columns) = (space.n_mo(), core_columns(space));
        let z = Block::whole(&[m, m]);
        let exchange = most_bytes([(EXCHANGE, &z, &columns, &columns)])?;
        Ok(2 * m * m + 2 * space.counts.aux + (exchange.div_ceil(size_of::<f64>())).max(m * m))
    }

    /// The device doubles.
    fn device(&self) -> usize {
        let sum = |a: &[usize]| a.iter().sum::<usize>();
        sum(&self.u) + 2 * sum(&self.sides) + sum(&self.bars) + self.work
    }
}

impl Functional {
    /// The `(device, pinned)` doubles of scratch [`energy_adjoint`] takes
    /// over a CI vector of `n_det` determinants, the RDMs' tiles `width` of
    /// them wide (clamped to `[1, n_det]`): the more of the multipliers'
    /// solve and of the reverse, every class's U, two sets of per-tuple
    /// coordinates, the RDMs' and the Fock's bars and the most a stage
    /// takes, the classes' slabs a batch of one at least and as wide as it
    /// holds.
    ///
    /// ```
    /// use fb_mrpt::caspt2::adjoint::Functional;
    /// use fb_mrpt::caspt2::{Shift, Space, solve_scratch};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let space = Space { counts: Counts { aux: 10, core: 2, act: 2, virt: 3 }, frozen: 0 };
    /// let f = Functional { space, shift: Shift::None };
    /// let (device, pinned) = f.energy_adjoint_scratch(4, 4).unwrap();
    /// let (solve, host) = solve_scratch(&space, 0).unwrap();
    /// assert!(device >= solve && pinned >= host);
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for counts past the BLAS's 32-bit dispatch.
    pub fn energy_adjoint_scratch(&self, n_det: usize, width: usize) -> Result<(usize, usize)> {
        let lens = Lens::new(&self.space, n_det, width)?;
        let (device, pinned) = solve_scratch(&self.space, 0)?;
        Ok((device.max(lens.device()), pinned.max(lens.pinned)))
    }
}

/// The bars on what the classes and the couplings read, raw.
struct RawBars<'a> {
    dm1: PartMut<'a, f64>,
    dm2: PartMut<'a, f64>,
    dm3: PartMut<'a, f64>,
    dm2f: PartMut<'a, f64>,
    dm3f: PartMut<'a, f64>,
    dm4f: PartMut<'a, f64>,
    f_act: PartMut<'a, f64>,
    fock: PartMut<'a, f64>,
    inactive: PartMut<'a, f64>,
}

/// The reverse's tenants, in [`Lens`]' order.
struct Tenants<'a> {
    u: PartMut<'a, f64>,
    left: PartMut<'a, f64>,
    right: PartMut<'a, f64>,
    bars: RawBars<'a>,
    work: PartMut<'a, f64>,
}

/// Lends `run` the tenants of `scratch`, cut to `lens`, the bars zeroed.
fn with_tenants(
    gpu: &GpuResources,
    lens: &Lens,
    scratch: &mut impl DeviceSliceMut<f64>,
    run: impl FnOnce(&mut Tenants<'_>) -> Status,
) -> Status {
    let sum = |a: &[usize]| a.iter().sum::<usize>();
    let (u, mut rest) = split_at_mut(scratch, sum(&lens.u));
    let (left, mut rest) = split_at_mut(&mut rest, sum(&lens.sides));
    let (right, mut rest) = split_at_mut(&mut rest, sum(&lens.sides));
    let (mut bars, work) = split_at_mut(&mut rest, sum(&lens.bars));
    gpu.stream().zero(&mut bars)?;
    let l = &lens.bars;
    let (dm1, mut rest) = split_at_mut(&mut bars, l[0]);
    let (dm2, mut rest) = split_at_mut(&mut rest, l[1]);
    let (dm3, mut rest) = split_at_mut(&mut rest, l[2]);
    let (dm2f, mut rest) = split_at_mut(&mut rest, l[3]);
    let (dm3f, mut rest) = split_at_mut(&mut rest, l[4]);
    let (dm4f, mut rest) = split_at_mut(&mut rest, l[5]);
    let (f_act, mut rest) = split_at_mut(&mut rest, l[6]);
    let (fock, inactive) = split_at_mut(&mut rest, l[7]);
    run(&mut Tenants {
        u,
        left,
        right,
        bars: RawBars {
            dm1,
            dm2,
            dm3,
            dm2f,
            dm3f,
            dm4f,
            f_act,
            fock,
            inactive,
        },
        work,
    })
}

/// The functions of each class's basis `solution`'s cut dropped.
fn dropped(solution: &Solution, space: &Space) -> [usize; 8] {
    let (c, n) = (&space.counts, space.counts.act);
    CLASSES.map(|class| {
        let Some(solved) = solution.classes.iter().find(|s| s.class == class) else {
            return 0;
        };
        if class == Class::Sijrs || tuples(class, c) == 0 {
            return 0;
        }
        // Sijr's and Srsi's ± blocks are over the whole basis each, Srs's
        // and Sij's over the pairs' halves of it.
        let (blocks, kept) = match &solved.paired {
            Some(pm) => {
                let twice = matches!(class, Class::Sijr | Class::Srsi);
                let kept = pm.lambda.iter().map(Vec::len).sum();
                (1 + usize::from(twice), kept)
            }
            None => (1, solved.modes(n)),
        };
        (blocks * basis(class, n)).saturating_sub(kept)
    })
}

/// The amplitude sets of a state's form (the module's), host.
struct Operands {
    /// L = w y + λ.
    left: Vec<f64>,
    /// M_b = 2 w y + λ.
    linear: Vec<f64>,
    shift: ShiftPairs,
}

impl Operands {
    fn new(solution: &Solution, weight: f64, lambda: &[f64]) -> Self {
        let plus = |w: f64| -> Vec<f64> {
            (solution.amplitudes.iter().zip(lambda))
                .map(|(y, l)| w * y + l)
                .collect()
        };
        Self {
            left: plus(weight),
            linear: plus(2.0 * weight),
            shift: solution.shift_pairs(lambda),
        }
    }
}

/// `x`'s `range` between, one [`AmplitudePair`] a pair of `pairs`.
fn on<'a>(pairs: &'a [[Vec<f64>; 2]], range: &Range<usize>) -> Vec<AmplitudePair<'a>> {
    (pairs.iter())
        .map(|[left, right]| AmplitudePair {
            left: &left[range.clone()],
            right: &right[range.clone()],
        })
        .collect()
}

/// The index of `class` in [`CLASSES`].
fn index(class: Class) -> usize {
    CLASSES.iter().position(|&c| c == class).unwrap_or(0)
}

/// Each class's place among the tenants' U's and among their sides, its
/// modes and its sides' length.
struct Laid([[usize; 4]; 8]);

/// One state's reverse at its operands.
struct Reverse<'a> {
    gpu: &'a GpuResources,
    state: &'a Forward<'a>,
    inputs: Inputs<'a>,
    lens: &'a Lens,
    of: Operands,
}

impl Reverse<'_> {
    /// Each class's bars, the slabs' onto `lambda`, E0^act's onto f_tu and
    /// dm1, and ε's onto f's diagonal.
    #[track_caller]
    fn classes<H>(
        &self,
        t: &mut Tenants<'_>,
        residuals: &[Option<Vec<f64>>; 8],
        lambda: &mut PartMut<'_, f64>,
        host: &mut Option<H>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (space, y) = (&self.inputs.space, &self.state.solution.amplitudes);
        let c = &space.counts;
        let mut e0_act = 0.0;
        let mut energies: Vec<f64> = std::iter::repeat_n(0.0, space.n_mo()).collect();
        let (core, rest) = energies[space.frozen..].split_at_mut(c.core);
        let mut bars = classes_adjoint::Bars {
            dm1: whole_mut(&mut t.bars.dm1),
            dm2: whole_mut(&mut t.bars.dm2),
            dm3: whole_mut(&mut t.bars.dm3),
            dm2f: whole_mut(&mut t.bars.dm2f),
            dm3f: whole_mut(&mut t.bars.dm3f),
            dm4f: whole_mut(&mut t.bars.dm4f),
            f_act: whole_mut(&mut t.bars.f_act),
            inactive: whole_mut(&mut t.bars.inactive),
            e0_act: &mut e0_act,
            e_core: core,
            e_virt: &mut rest[c.act..],
        };
        for (solved, residual) in self.state.solution.classes.iter().zip(residuals) {
            let range = solved.at..solved.at + solved.len;
            let mut fock = on(&self.of.shift.fock, &range);
            fock.push(AmplitudePair {
                left: &self.of.left[range.clone()],
                right: &y[range.clone()],
            });
            let form = Form {
                basis: solved,
                fock: &fock,
                metric: &on(&self.of.shift.metric, &range),
                linear: &self.of.linear[range],
                outside: residual.as_deref(),
            };
            let onto = (&mut *lambda, space.frozen);
            class_adjoint(
                self.gpu,
                &self.inputs,
                &form,
                &mut bars,
                onto,
                host,
                &mut t.work,
            )?;
        }
        axpy(self.gpu, e0_act, &self.inputs.dm1, &mut t.bars.f_act)?;
        axpy(self.gpu, e0_act, &self.f_act(), &mut t.bars.dm1)?;
        let m = space.n_mo();
        let diagonal: Vec<f64> = (0..m * m)
            .map(|pq| {
                if pq % (m + 1) == 0 {
                    energies[pq / m]
                } else {
                    0.0
                }
            })
            .collect();
        up(self.gpu, host, &mut t.bars.fock, &diagonal)
    }

    /// f_tu, `n_act²`, among the built arrays.
    fn f_act(&self) -> Part<'_, f64> {
        let [inactive, fock, active, ..] = orbital_lens(&self.inputs.space);
        part(&self.state.built.arrays, inactive + fock, active)
    }

    /// Each class's U, L and y over the per-tuple coordinates, up.
    #[track_caller]
    fn lay<H>(&self, t: &mut Tenants<'_>, host: &mut Option<H>) -> Result<Laid>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, n) = (self.gpu, self.inputs.space.counts.act);
        let mut places = [[0; 4]; 8];
        let mut at = [0; 2];
        for (k, solved) in self.state.solution.classes.iter().enumerate() {
            let range = solved.at..solved.at + solved.len;
            let left = solved.per_tuple(&self.of.left[range.clone()]);
            let right = solved.per_tuple(&self.state.solution.amplitudes[range]);
            let modes = if solved.len == 0 { 0 } else { solved.modes(n) };
            places[k] = [at[0], at[1], modes, left.len()];
            let mut u = part_mut(&mut t.u, at[0], solved.u.len());
            up(gpu, host, &mut u, &solved.u)?;
            for (to, x) in [(&mut t.left, &left), (&mut t.right, &right)] {
                up(gpu, host, &mut part_mut(to, at[1], x.len()), x)?;
            }
            at = [at[0] + self.lens.u[k], at[1] + self.lens.sides[k]];
        }
        Ok(Laid(places))
    }

    /// Each coupling's bars at (L, y), over the per-tuple coordinates.
    #[track_caller]
    fn couplings<H>(&self, t: &mut Tenants<'_>, laid: &Laid, host: &mut Option<H>) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let gpu = self.gpu;
        let side = |class: Class| {
            let k = index(class);
            let [u, at, kept, len] = laid.0[k];
            Side {
                class,
                u: part(&t.u, u, self.state.solution.classes[k].u.len()),
                kept,
                left: part(&t.left, at, len),
                right: part(&t.right, at, len),
            }
        };
        let mut bars = sigma_it_adjoint::Bars {
            fock: whole_mut(&mut t.bars.fock),
            dm1: whole_mut(&mut t.bars.dm1),
            dm2: whole_mut(&mut t.bars.dm2),
            dm3: whole_mut(&mut t.bars.dm3),
        };
        let (inputs, work) = (&self.inputs, &mut t.work);
        for (p, q) in sigma_it::PAIRS {
            let (p, q) = (side(p), side(q));
            sigma_it_adjoint::sigma_adjoint(gpu, inputs, [&p, &q], &mut bars, host, work)?;
        }
        for pair in sigma_ta::PAIRS {
            let (p, q) = pair.classes();
            let (p, q) = (side(p), side(q));
            sigma_ta_adjoint::sigma_ta_adjoint(gpu, inputs, [&p, &q], &mut bars, host, work)?;
        }
        for (p, q) in IA {
            let (p, q) = (side(p), side(q));
            sigma_ia_adjoint::sigma_adjoint(gpu, inputs, [&p, &q], &mut bars, work)?;
        }
        Ok(())
    }

    /// The RDMs' bars and the f-contracted ones' onto `vector` and f_tu.
    #[track_caller]
    fn rdms<H>(
        &self,
        t: &mut Tenants<'_>,
        vector: &mut PartMut<'_, f64>,
        host: &mut Option<H>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, n, at) = (self.gpu, self.inputs.space.counts.act, self.state.at);
        let (bars, work) = (&mut t.bars, &mut t.work);
        let (f, dm1) = (self.f_act(), Block::whole(&[n; 2]));
        let closed = [
            (&bars.dm2f, &self.inputs.dm2, &mut bars.dm2),
            (&bars.dm3f, &self.inputs.dm3, &mut bars.dm3),
        ];
        for (([onto_dm, onto_f], (bar, dm, dm_bar)), rank) in
            CLOSURES.iter().zip(closed).zip([4, 6])
        {
            let [of, over] = [rank - 2, rank].map(|k| Block::whole(&[n; 6][..k]));
            let bar = (bar, &of);
            contract(
                gpu,
                1.0,
                onto_dm,
                bar,
                (&f, &dm1),
                1.0,
                (dm_bar, &over),
                work,
            )?;
            let onto = (&mut bars.f_act, &dm1);
            contract(gpu, 1.0, onto_f, bar, (dm, &over), 1.0, onto, work)?;
        }
        let sets = (at.alpha, at.beta);
        let of = Rdm4FInputs {
            alpha: at.alpha,
            beta: at.beta,
            vector: &at.vectors,
            parity: at.parity,
            f: &f,
        };
        rdm4_f_adjoint(gpu, &of, &bars.dm4f, vector, &mut bars.f_act, work)?;
        {
            let (mut delta, mut rest) = split_at_mut(work, n * n);
            delta_up(gpu, n, host, &mut delta)?;
            let electrons = at.alpha.n_electrons() + at.beta.n_electrons();
            traces_adjoint(
                gpu,
                (n, 1.0 / electrons as f64),
                part(&delta, 0, n * n),
                (self.inputs.dm2, self.inputs.dm3),
                part(&bars.dm1, 0, n * n),
                &mut bars.dm2,
                &mut bars.dm3,
                &mut rest,
            )?;
        }
        let n_det = vector.len();
        let (mut bra, mut rest) = split_at_mut(work, n_det);
        let (mut ket, mut rest) = split_at_mut(&mut rest, n_det);
        trans_rdm3_adjoint(
            gpu,
            sets,
            (&at.vectors, &at.vectors),
            (at.parity, at.parity),
            &bars.dm3,
            (&mut bra, &mut ket),
            &mut rest,
        )?;
        axpy(gpu, 1.0, &bra, vector)?;
        axpy(gpu, 1.0, &ket, vector)
    }

    /// f's raw bars, symmetrized, onto `fock`.
    #[track_caller]
    fn fock(&self, t: &mut Tenants<'_>, fock: &mut PartMut<'_, f64>) -> Status {
        let (gpu, space) = (self.gpu, &self.inputs.space);
        let (m, n) = (space.n_mo(), space.counts.act);
        let (active, within) = (Block::whole(&[n, n]), space.block(FockBlock::Active));
        let onto = (&mut t.bars.fock, &within);
        permute(gpu, 1.0, (&t.bars.f_act, &active), 1.0, onto)?;
        let mut whole = part_mut(&mut t.work, 0, m * m);
        symmetrize(gpu, m, (0.5, Parity::Symmetric), &t.bars.fock, &mut whole)?;
        axpy(gpu, 1.0, &whole, fock)
    }
}

/// F^I's bar `raw`, symmetrized to z, onto `bars`' h̄, and through g_L B^L
/// and ½ B^L D B^L onto its Λ, which it leaves symmetric: `b` is B over
/// `space`, and `work` holds [`Lens::fock_work`]'s doubles, which
/// [`Functional::energy_adjoint_scratch`]'s cover.
#[track_caller]
pub(super) fn inactive_adjoint<H>(
    gpu: &GpuResources,
    space: &Space,
    b: &Part<'_, f64>,
    raw: &impl DeviceSlice<f64>,
    bars: &mut EnergyBars<'_>,
    host: &mut Option<H>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (h, lambda) = (&mut bars.h, &mut bars.lambda);
    let (m, q) = (space.n_mo(), space.counts.aux);
    let qi = blas_extent("caspt2 energy_adjoint: n_aux", q)?;
    let mm = blas_extent("caspt2 energy_adjoint: n_mo²", m * m)?;
    let (mut z, mut rest) = split_at_mut(work, m * m);
    let (mut d, mut rest) = split_at_mut(&mut rest, m * m);
    let (mut g, mut rest) = split_at_mut(&mut rest, q);
    let (mut w, mut rest) = split_at_mut(&mut rest, q);
    symmetrize(gpu, m, (0.5, Parity::Symmetric), raw, &mut z)?;
    axpy(gpu, 1.0, &z, h)?;
    let density: Vec<f64> = (0..m * m)
        .map(|pq| {
            if pq % (m + 1) == 0 && pq / m < space.n_core() {
                2.0
            } else {
                0.0
            }
        })
        .collect();
    up(gpu, host, &mut d, &density)?;
    // g_L = Σ B^L D and w_L = Σ B^L z, then Λ += g z + w D.
    gpu.gemv(OP_N, qi, mm, 1.0, b, qi, &d, 0.0, &mut g)?;
    gpu.gemv(OP_N, qi, mm, 1.0, b, qi, &z, 0.0, &mut w)?;
    for (x, y) in [(&g, &z), (&w, &d)] {
        gpu.gemm(OP_N, OP_N, qi, mm, 1, 1.0, x, qi, y, 1, 1.0, lambda, qi)?;
    }
    // −z B^L D on the core's columns, the whole of ½ (z B^L D + its
    // transpose) once symmetrized.
    let (square, columns) = (Block::whole(&[m, m]), core_columns(space));
    let onto = (&mut *lambda, &columns);
    contract(
        gpu,
        -2.0,
        EXCHANGE,
        (&z, &square),
        (b, &columns),
        1.0,
        onto,
        &mut rest,
    )?;
    symmetrize_pairs(gpu, lambda, (m, q), &mut rest, TILE_BYTES)
}

/// Adds the bars of `w E2(y) + s̄·y`, the functional `seed` of the state
/// `state`, onto `bars` (the module's), and returns λ's solve and what the
/// classes' cuts dropped.
///
/// The state's arrays, solution and bases are the forward's own: nothing
/// is built or diagonalized again but each class's block. The multipliers'
/// solve stops at `options`, whose residual, and the state's own, the bars
/// are first order in (`docs/caspt2_gradient.md`, "The amplitudes'
/// multiplier"). `host` and `scratch` hold
/// [`Functional::energy_adjoint_scratch`]'s.
///
/// The derivative of the functional along (h, B, c) is that of the bars
/// and of Φ = ⟨f̄, f⟩ at f̄ held.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under
/// [`Functional::energy_adjoint_scratch`]'s; [`multipliers`]'; a class's,
/// a coupling's or an RDM's adjoint's; an enqueue's or a read's failure,
/// the bars then unspecified.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(bars.h.len(), state.at.h.len())
        && eq!(bars.lambda.len(), state.at.b.len())
        && eq!(bars.fock.len(), state.at.h.len())
        && eq!(bars.vector.len(), state.at.vectors.len()),
    "each bar is its input's length"
)]
#[debug_requires(
    seed.outside.is_none_or(|s| s.len() == state.solution.amplitudes.len()),
    "the outside gradient is over the amplitudes"
)]
#[debug_requires(
    seed.dropped.is_none_or(|s| {
        let spans = state.solution.classes.iter().filter_map(|c| c.span.as_ref());
        s.len() == spans.map(Span::residuals).sum::<usize>()
    }),
    "its share over the dropped modes is every span's"
)]
#[debug_requires(eq!(state.solution.classes.len(), CLASSES.len()), "the solve is every class's")]
#[debug_requires(
    state.at.alpha.n_electrons() + state.at.beta.n_electrons() > 0,
    "an active electron, over whose count dm3 traces"
)]
#[track_caller]
pub fn energy_adjoint<H>(
    gpu: &GpuResources,
    state: &Forward<'_>,
    seed: &Seed<'_>,
    options: &Options,
    bars: &mut EnergyBars<'_>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Reversed>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (solution, inputs) = (state.solution, state.built.inputs());
    let space = inputs.space;
    let n_det = state.at.vectors.len();
    let mut lens = Lens::new(&space, n_det, 1)?;
    let (solve, solve_host) = solve_scratch(&space, 0)?;
    let (need, pinned) = (lens.device().max(solve), lens.pinned.max(solve_host));
    let end = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || end < pinned {
        return Err(Error::config(format!(
            "caspt2 energy_adjoint: its scratch is {} doubles and its host end {end}, under the \
             {need} and {pinned} it takes",
            scratch.len()
        )));
    }
    // The stages take what is left as they can use it.
    lens.work += scratch.len() - lens.device();
    let s = solution.multiplier_seed(seed.weight, seed.outside);
    let multipliers = multipliers(gpu, &inputs, solution, &s, options, host, scratch)?;
    let reverse = Reverse {
        gpu,
        state,
        inputs,
        lens: &lens,
        of: Operands::new(solution, seed.weight, &multipliers.lambda),
    };
    with_tenants(gpu, &lens, scratch, |t| {
        let laid = reverse.lay(t, host)?;
        let residuals = reverse.residuals(t, &laid, seed.dropped, host)?;
        reverse.classes(t, &residuals, &mut bars.lambda, host)?;
        reverse.couplings(t, &laid, host)?;
        reverse.rdms(t, &mut bars.vector, host)?;
        reverse.fock(t, &mut bars.fock)?;
        let (raw, b) = (&t.bars.inactive, &state.at.b);
        inactive_adjoint(gpu, &space, b, raw, bars, host, &mut t.work)
    })?;
    Ok(Reversed {
        multipliers,
        dropped: dropped(solution, &space),
    })
}
