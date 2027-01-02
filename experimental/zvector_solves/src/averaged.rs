//! The CI Davidson and the response's CG under a diagonal averaged over
//! each spatial configuration, against today's (#7429,
//! `../sigma_split/averaged.md`).
//!
//! Both solvers divide a CI vector by a shifted diag(H), each
//! determinant's own, which takes a singlet out of the singlets. The mean
//! over each configuration ([`Configurations::averaged`]) keeps it one.
//! The Davidson here is `fb_ci::solver`'s penalty path, its call of
//! `fb_recipes::davidson` with the same block, subspace, bar, floor and
//! penalty, and the CG `fb_mcscf::relaxed_hessian`'s call of
//! `fb_recipes::pcg`, same operator, floor and stop.
//!
//! The crates' own solves run beside them: `fb_ci::solver`'s, which keeps
//! its Davidson in the singlets, cold and from the warm start's roots in
//! the same rounds, and the response's, checked against the CG's count
//! here at the averaged diagonal, its own.
//!
//! The kept Davidson is called here too, from the crate's start, by three
//! diagonals ([`KEPT`], #7775): the mean with the spin penalty in it, the
//! mean of diag(H) alone, the crate's, and that of diag(H) over the
//! configuration's singlets. With K the sum of the exchange integrals over
//! the pairs of its k open orbitals, a configuration's determinants of
//! M_s = 0 hold `−K (k − 2) / (2 (k − 1))` of exchange on average and its
//! singlets `−K (k − 4) / (2 (k − 1))`, so the last is the second plus
//! `K / (k − 1)`.
//!
//! - **The Davidson**, two roots at the point's H₀, to 1e-12 of
//!   `max |H̃_ii|`: cold from the crate's start (unit vectors and
//!   `(H̃_ii − σ)⁻¹`), which is no singlet; cold from singlets, one of each
//!   of the three lowest configurations and one over all the others at
//!   `(H̄ − σ)⁻¹`; and warm, from the roots of an H₀ whose h_eff is
//!   scaled by 1 + 1e-3, as a macro iteration's are off the last's.
//! - **The CG**, `P (H₀ − E_r) P x = P H′(x_o) c_r` over both roots in one
//!   solve, each right-hand side unit, to 1e-10: x_o the coupling's first
//!   direction, `g^(01)` over diag(H). It is run plain, and deflated by the
//!   four vectors a root that a solve at root 1's gradient's direction
//!   harvested, each diagonal its own.
//!
//! - **The CG's put-back** (#7755): the same three solves at the averaged
//!   diagonal with nothing put back, the operator's output alone, and the
//!   right-hand sides, W and AW too, as the response's own; each over today's
//!   product and over one that reads its input's pivots alone.
//!
//! The point step is the harness's (`crate::PointS`), its body copied up
//! to H̃.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, pack, unpack};
use fb_ci::singlets::{DeviceSinglets, SingletSpans};
use fb_ci::solver::{Solver as CiSolver, penalize};
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::zvector::BlockSpans;
use fb_recipes::axpy;
use fb_recipes::davidson::{Davidson, Eigensolver, Preconditioner, Start, Within};
use fb_recipes::pcg::{Deflation, Pcg, Solver};

use crate::configurations::{Configurations, Pairing};
use crate::inner_block::{H0, off_roots};
use crate::{
    EriS, Point, PointOutput, PointS, RING, Run, Shared, Tables, download, norm, random, upload,
};

/// The Davidson's stop, relative to `max |H̃_ii|` (`fb_mcscf::solve`'s
/// floor).
const DAVIDSON_TOLERANCE: f64 = 1e-12;
/// The CG's stop on each unit right-hand side's residual
/// (`fb_mcscf::zvector::response_tolerance_for` at a 1e-10 Z-vector).
pub const CG_TOLERANCE: f64 = 1e-10;
/// The denominators' floor, both solvers'.
const FLOOR: f64 = 1e-3;
/// A pair whose diag(H) is under this is left unscaled
/// (`fb_mcscf::zvector`'s).
const DIAGONAL_FLOOR: f64 = 1e-8;
/// λ, `fb_ci::solver`'s penalty.
const PENALTY: f64 = 1.0;
/// The roots, and the Davidson's block.
const R: usize = 2;
const BLOCK: usize = 2 * R;
/// The CG's deflation vectors a root (`fb_mcscf::relaxed_hessian`'s).
const M: usize = 4;
/// The most iterations and sweeps, above the crates' 100 and 200: a cold
/// Davidson at a converged decapentaene takes about 130.
const MAX_ITERATIONS: usize = 400;
const MAX_SWEEPS: usize = 400;
/// How far off h_eff is, relative, where the warm start's roots are of: a
/// scale, so the point's symmetry is kept as a macro iteration keeps it.
const WARM: f64 = 1e-3;
/// The residuals' bar of the warm start's roots and of the third root.
const LOOSE: f64 = 1e-6;
/// The rounds the solves are timed over, alternated.
pub const ROUNDS: usize = 3;

/// The last point's results, as the step made them.
static RESULTS: Mutex<Option<Averaged>> = Mutex::new(None);

/// The Davidson's starts, in [`Averaged::davidson`]'s order.
pub const STARTS: [&str; 3] = ["cold, the crate's start", "cold, from singlets", "warm"];
/// The put-backs of [`Averaged::put_backs`], in its order.
pub const PUTS: [Put; 3] = [Put::No, Put::Output, Put::Every];
/// One of [`Averaged::put_backs`]' solves, or its refusal.
pub type Ran = std::result::Result<Solve, String>;
/// The kept Davidson's diagonals, in [`Averaged::within`]'s order.
pub const KEPT: [&str; 3] = ["with the penalty", "without", "the singlets' mean"];
/// The CG's solves, in [`Averaged::cg`]'s order.
pub const SOLVES: [&str; 3] = [
    "root 1's direction, harvesting",
    "the coupling's direction",
    "the coupling's, deflated",
];

/// One solve: its iterations or sweeps, the vectors its sigmas took, its
/// seconds in each round, synced, each root's residual at its end, and its
/// packed vectors, a root's after another.
#[derive(Clone, Debug, Default)]
pub struct Solve {
    pub sweeps: usize,
    pub sigmas: usize,
    pub seconds: Vec<f64>,
    pub residuals: Vec<f64>,
    pub x: Vec<f64>,
    /// ⟨S²⟩ of each vector.
    pub spin: Vec<f64>,
    /// Whether a later round took another count than the first's, which is
    /// the one kept.
    pub moved: bool,
    /// The largest part outside the singlets of the vectors a followed CG's
    /// product took, over the vector's norm and itself.
    pub outside: [f64; 2],
    /// The Davidson's Ritz values.
    pub values: Vec<f64>,
}

impl Solve {
    /// The median of the rounds' seconds.
    #[must_use]
    pub fn median(&self) -> f64 {
        let mut s = self.seconds.clone();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    }

    /// Joins a later round of the same solve: its seconds, and whether it
    /// took another count.
    fn round(&mut self, later: Solve) {
        if self.seconds.is_empty() {
            *self = later;
        } else {
            self.moved |= (self.sweeps, self.sigmas) != (later.sweeps, later.sigmas);
            self.seconds.extend(later.seconds);
        }
    }
}

/// A point's results, `[start or solve][today's, averaged]`.
#[derive(Clone, Debug, Default)]
pub struct Averaged {
    pub length: usize,
    pub configurations: usize,
    pub davidson: [[Solve; 2]; 3],
    pub cg: [[Solve; 2]; 3],
    /// The Davidson's bar on a residual.
    pub bar: f64,
    /// The gaps the solutions' bars divide by: `E_1 − E_0`, `E_2 − E_1`.
    pub gaps: [f64; 2],
    /// `fb_ci::solver`'s solves, cold and warm: their iterations, seconds,
    /// energies and ⟨S²⟩, no sigmas, residuals or vectors.
    pub kept: [Solve; 2],
    /// The crate's Davidson as this module calls it, cold and warm by each
    /// of [`KEPT`]: its sigmas, residuals and vectors.
    pub within: [[Solve; 3]; 2],
    /// The put-back of a block of four vectors, synced, the median of 21,
    /// in seconds.
    pub put_back: f64,
    /// The CG at the coupling's right-hand sides with a seeded part of every
    /// even spin, today's diagonal and the averaged one: ⟨S²⟩ of the
    /// right-hand sides, and each solve or its refusal.
    pub outside: (f64, Vec<std::result::Result<Solve, String>>),
    /// The CG at the averaged diagonal by [`PUTS`], over today's product and
    /// over one that reads its input's pivots alone.
    pub put_backs: [[Vec<Ran>; 3]; 2],
    /// The response's own CG's sweeps and sigmas at the coupling's
    /// direction.
    pub library: (usize, usize),
    /// ⟨S²⟩ of a seeded singlet divided once by each diagonal.
    pub divided: [f64; 2],
    /// ⟨S²⟩ of the coupling's right-hand sides.
    pub rhs_spin: Vec<f64>,
    /// One vector's sigma, synced, the median of 21, in seconds.
    pub sigma: f64,
}

/// This module's tenants past the harness's.
struct Spans {
    davidson: Davidson,
    library: CiSolver,
    singlets: SingletSpans,
    pcg: Pcg,
    /// A block of four packed vectors each: the Davidson's start and its
    /// Ritz vectors.
    blocks: [Span<f64>; 2],
    /// Two packed vectors each: the roots, today's and the averaged
    /// preconditioner, the two right-hand sides, x and a projected input.
    pairs: [Span<f64>; 7],
    /// W and AW, `M` packed vectors a root.
    deflation: [Span<f64>; 2],
    projection: Span<f64>,
    sigma_scratch: Span<f64>,
    /// The roots' full layout each: a product's CI rows and a response.
    full: [Span<f64>; 2],
    orbital: [Span<f64>; 2],
    h_io: Span<f64>,
}

/// [`Spans`] carved.
struct Tenants<'a> {
    eigensolver: Eigensolver<'a>,
    solver: Solver<'a>,
    blocks: [DeviceScratch<'a, f64>; 2],
    pairs: [DeviceScratch<'a, f64>; 7],
    deflation: [DeviceScratch<'a, f64>; 2],
    projection: DeviceScratch<'a, f64>,
    sigma_scratch: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
}

/// The point step's scratch: the harness's bytes (device, pinned), as
/// `PointS` lays them, this module's spans after them, and the whole's
/// bytes.
#[allow(clippy::type_complexity, reason = "two byte counts and the spans")]
fn laid(s: &Shared) -> Result<((usize, usize), Spans, (usize, usize))> {
    let (m, nc, a) = s.point.space;
    if s.point.electrons.0 != s.point.electrons.1 || s.point.weights.len() != R {
        return Err(Error::config("averaged: two roots of a singlet sector"));
    }
    let count = Pairs::new(m, nc, a)?.count();
    let full = s.alpha.count() * s.beta.count();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let tables = Tables::new(&mut device, s)?;
    let _ = Response::new(
        &mut device,
        &mut pinned,
        &tables.sigmas.0,
        (&s.alpha, &s.beta),
        (m, nc, a),
        (R, 1),
    )
    .deflating(&mut device, &mut pinned);
    let _ = BlockSpans::new(&mut device, &mut pinned, (count, R, full), 1);
    let base = (device.bytes(), pinned.bytes());
    let l = tables.sigmas.0.dim(CiLayout::Symmetric);
    let no_vendor = |_| -> Result<usize> {
        Err(Error::numerical(
            "averaged: a subspace of 32 takes no syevd",
        ))
    };
    let spans = Spans {
        davidson: Davidson::new(&mut device, &mut pinned, l, BLOCK, l.min(16 * R), no_vendor)?
            .shifted(&mut device, &mut pinned),
        library: CiSolver::new(
            &mut device,
            &mut pinned,
            &tables.sigmas.0,
            (&s.alpha, &s.beta),
            R,
            no_vendor,
        )?,
        singlets: SingletSpans::new(
            &mut device,
            &mut pinned,
            s.alpha
                .singlets()
                .expect("a CAS of at most 14 open orbitals"),
        ),
        pcg: Pcg::new(&mut device, &mut pinned, l, R).deflating(&mut device, &mut pinned, M, R),
        blocks: [(); 2].map(|()| device.span(l * BLOCK)),
        pairs: [(); 7].map(|()| device.span(l * R)),
        deflation: [(); 2].map(|()| device.span(l * M * R)),
        projection: device.span(R * R),
        sigma_scratch: device.span(tables.sigmas.0.scratch_len(CiLayout::Symmetric)),
        full: [(); 2].map(|()| device.span(full * R)),
        orbital: [(); 2].map(|()| device.span(count)),
        h_io: pinned.span((l * BLOCK).max(full * R).max(count)),
    };
    Ok((base, spans, (device.bytes(), pinned.bytes())))
}

/// `host` up into the head of `to` through the host end `io`, synced.
fn up(
    held: &mut Held<'_>,
    io: &mut Option<PinnedScratch<'_, f64>>,
    host: &[f64],
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut staged = io.take().expect("the host end is home");
    staged[..host.len()].copy_from_slice(host);
    let staged = held
        .gpu(0)
        .stream()
        .upload(&mut part_mut(to, 0, host.len()), staged)?
        .sync()?;
    *io = Some(staged);
    Ok(())
}

/// The first `len` of `from` down through the host end `io`.
fn down(
    held: &mut Held<'_>,
    io: &mut Option<PinnedScratch<'_, f64>>,
    from: &impl DeviceSlice<f64>,
    len: usize,
) -> Result<Vec<f64>> {
    let staged = io.take().expect("the host end is home");
    let staged = held
        .gpu(0)
        .stream()
        .download(staged, &part(from, 0, len))?
        .sync()?;
    let host = staged[..len].to_vec();
    *io = Some(staged);
    Ok(host)
}

/// A Davidson's start.
enum From<'s> {
    /// Unit vectors, and a column with its scale (`Start::Dense`).
    Dense(&'s [usize], f64, &'s [f64]),
    /// Whole packed vectors.
    Vectors(&'s [f64]),
}

/// The crate's cold start on `h`: its three lowest elements, and
/// `1 / max(h − σ, FLOOR)` with the scale that makes it unit off them.
fn dense(h: &[f64]) -> (Vec<usize>, f64, Vec<f64>) {
    let lowest = h.iter().copied().fold(f64::INFINITY, f64::min);
    let units = Start::lowest(h, BLOCK - 1);
    let column: Vec<f64> = h.iter().map(|d| 1.0 / (d - lowest).max(FLOOR)).collect();
    let square: f64 = (column.iter().enumerate())
        .filter(|(i, _)| !units.contains(i))
        .map(|(_, v)| v * v)
        .sum();
    (units, 1.0 / square.sqrt(), column)
}

/// The same start in singlets, from the averaged `h`: a singlet of each of
/// the three lowest configurations, and one over all the others at
/// `1 / max(h − σ, FLOOR)`.
fn singlets(of: &Configurations, h: &[f64]) -> Vec<f64> {
    let lowest = h.iter().copied().fold(f64::INFINITY, f64::min);
    let (values, units) = (of.values(h), of.lowest(h, BLOCK - 1));
    let mut block = Vec::with_capacity(BLOCK * h.len());
    let mut push = |v: Vec<f64>| {
        let size = norm(&v);
        block.extend(v.iter().map(|x| x / size));
    };
    for &unit in &units {
        push(of.singlet(Pairing::Neighbours, |id| f64::from(id == unit)));
    }
    push(of.singlet(Pairing::Neighbours, |id| {
        if units.contains(&id) {
            0.0
        } else {
            1.0 / (values[id] - lowest).max(FLOOR)
        }
    }));
    block
}

/// The crate's cold start in the singlets on the averaged `h`, before its
/// put-back: a unit vector at the first pivot of each of the three lowest
/// configurations, and `1 / max(h − σ, h₄ − σ)`. A configuration's first
/// pivot holds the lower half of its open orbitals' α.
fn kept_start(strings: &[u64], h: &[f64]) -> Vec<f64> {
    let half = |a: u64, b: u64| {
        let (mut open, mut low) = (a ^ b, 0);
        for _ in 0..open.count_ones() / 2 {
            low |= open & open.wrapping_neg();
            open &= open - 1;
        }
        low
    };
    let mut firsts: Vec<usize> = (strings.iter().enumerate())
        .flat_map(|(ia, &a)| strings[..=ia].iter().map(move |&b| (a, b)))
        .enumerate()
        .filter(|&(_, (a, b))| [a, b].contains(&((a & b) | half(a, b))))
        .map(|(i, _)| i)
        .collect();
    firsts.sort_by(|&i, &j| h[i].total_cmp(&h[j]));
    let sigma = h[firsts[0]];
    let floor = (h[firsts[BLOCK - 1]] - sigma).max(FLOOR);
    let mut block = vec![0.0; BLOCK * h.len()];
    for (j, &i) in firsts[..BLOCK - 1].iter().enumerate() {
        block[j * h.len() + i] = 1.0;
    }
    for (x, d) in block[(BLOCK - 1) * h.len()..].iter_mut().zip(h) {
        *x = 1.0 / (d - sigma).max(floor);
    }
    block
}

/// `fb_ci::solver`'s Davidson for the `want` lowest roots of the H₀ in
/// `h0`, preconditioned by `h`, each residual at or under `bar`.
///
/// # Errors
/// The Davidson's.
fn davidson(
    u: &mut Tenants<'_>,
    held: &mut Held<'_>,
    (sigma, alpha, beta, layout): H0<'_>,
    (h, bar, want): (&[f64], f64, usize),
    from: &From<'_>,
    kept: Option<&DeviceSinglets<'_>>,
) -> Result<Solve> {
    let l = h.len();
    let Tenants {
        eigensolver,
        blocks: [start, ritz],
        sigma_scratch,
        h_io,
        ..
    } = u;
    let start = match from {
        From::Dense(units, scale, column) => {
            up(held, h_io, column, start)?;
            Start::Dense(units, *scale, part(&*start, 0, l))
        }
        From::Vectors(block) => {
            up(held, h_io, block, start)?;
            // As the crate does: a kept solve's start is in the singlets.
            if let Some(singlets) = kept {
                singlets.put_back(&*held.gpu(0), &mut part_mut(start, 0, block.len()))?;
            }
            Start::Vectors(part(&*start, 0, block.len()))
        }
    };
    let mut sigmas = 0;
    let mut op = |held: &mut Held<'_>, input: &Part<'_, f64>, output: &mut PartMut<'_, f64>| {
        sigmas += input.len() / l;
        let gpu = held.gpu(0);
        sigma.apply(gpu, alpha, beta, layout, input, output, sigma_scratch)?;
        penalize(gpu, sigma, (alpha, beta), layout, input, output)
    };
    let (mut values, mut residuals) = (vec![0.0; want], vec![0.0; want]);
    let clock = Instant::now();
    let sweeps = if let Some(singlets) = kept {
        let keep = |gpu: &GpuResources, x: &mut PartMut<'_, f64>| singlets.put_back(gpu, x);
        let Start::Vectors(start) = start else {
            return Err(Error::config("averaged: a kept solve starts from vectors"));
        };
        eigensolver.solve_within(
            held,
            &Within {
                step: "averaged's Davidson",
                diagonal: h,
                floor: FLOOR,
                keep: &keep,
                start,
                tolerance: bar,
                max_iterations: MAX_ITERATIONS,
            },
            &mut values,
            &mut residuals,
            &mut part_mut(ritz, 0, l * BLOCK),
            &mut op,
        )?
    } else {
        eigensolver.solve(
            held,
            "averaged's Davidson",
            Preconditioner::Shifted(h, FLOOR),
            start,
            (bar, MAX_ITERATIONS, f64::NEG_INFINITY),
            (&mut values, &mut residuals),
            &mut part_mut(ritz, 0, l * BLOCK),
            &mut op,
        )?
    };
    let seconds = vec![clock.elapsed().as_secs_f64()];
    println!("  Davidson: {sweeps} iterations, {sigmas} sigmas, {seconds:?} s, {residuals:?}");
    Ok(Solve {
        sweeps,
        sigmas,
        seconds,
        residuals,
        x: down(held, h_io, ritz, l * want)?,
        values,
        ..Solve::default()
    })
}

/// What a CG does past its recurrence.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Space {
    Harvest,
    Plain,
    Deflated,
}

/// What a CG puts back in the singlets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Put {
    /// Nothing.
    No,
    /// The operator's output alone.
    Output,
    /// The right-hand sides, W and AW too.
    Every,
}

/// A CG: its right-hand sides, whether its diagonal is averaged, its
/// deflation, what it puts back, and whether its product reads its input's
/// pivots alone, the shift aside, as `compressed.md`'s does.
#[derive(Clone, Copy)]
struct Cg<'c> {
    rhs: usize,
    averaged: bool,
    space: Space,
    put: Put,
    blind: bool,
    singlets: &'c DeviceSinglets<'c>,
    /// `E_core`, which the blind product's shift takes with it.
    e_core: f64,
    /// Follow each direction's part outside the singlets.
    follow: Option<&'c Configurations>,
}

/// The part of `x` outside the singlets over its norm, to within the
/// factor S(S + 1) / 6 of a quintet's.
fn outside(of: &Configurations, x: &[f64]) -> f64 {
    (of.spin_square(x) / 6.0).sqrt()
}

/// `fb_mcscf::relaxed_hessian`'s response solve: `P (H₀ − E_r) P x = b_r`
/// over both roots in one `pcg`, b the right-hand sides at `pairs[3 +
/// rhs]`, the preconditioner today's or the averaged one, x off the roots
/// at its end. [`Space::Harvest`] leaves W and AW for the
/// [`Space::Deflated`] solves after it, AW's sigmas not in its count.
///
/// # Errors
/// `pcg`'s; `Numerical` for a harvest short of [`M`].
fn cg(
    u: &mut Tenants<'_>,
    held: &mut Held<'_>,
    h0: H0<'_>,
    (l, energies): (usize, &[f64]),
    cg: Cg<'_>,
) -> Result<Solve> {
    let Cg {
        rhs,
        averaged,
        space,
        put,
        blind,
        singlets,
        e_core,
        follow,
    } = cg;
    let Tenants {
        solver,
        blocks: [read, _],
        pairs: [roots, own, mean, b0, b1, x, projected],
        deflation: [w, aw],
        projection,
        sigma_scratch,
        h_io,
        ..
    } = u;
    let b = if rhs == 0 { b0 } else { b1 };
    let precondition = if averaged { mean } else { own };
    if put == Put::Every {
        singlets.put_back(held.gpu(0), &mut part_mut(b, 0, l * R))?;
    }
    let mut apply = |gpu: &GpuResources,
                     projection: &mut DeviceScratch<'_, f64>,
                     shifts: &[f64],
                     input: &Part<'_, f64>,
                     output: &mut PartMut<'_, f64>|
     -> Status {
        let n = shifts.len();
        let (sigma, alpha, beta, layout) = h0;
        let mut from = part_mut(projected, 0, l * n);
        gpu.stream()
            .copy_device(&mut from, &part(input, 0, l * n))?;
        off_roots(gpu, (&*roots, projection), (l, R, n), &mut from)?;
        let mut off = part_mut(read, 0, l * n);
        if blind {
            gpu.stream().copy_device(&mut off, &from)?;
            singlets.put_back(gpu, &mut from)?;
        }
        let mut to = part_mut(output, 0, l * n);
        sigma.apply_shifted(
            gpu,
            alpha,
            beta,
            layout,
            &from,
            &mut to,
            sigma_scratch,
            shifts,
        )?;
        if blind {
            for (i, e) in shifts.iter().enumerate() {
                let mut to = part_mut(output, i * l, l);
                axpy(gpu, e_core - e, &part(&off, i * l, l), &mut to)?;
                axpy(gpu, e - e_core, &part(&from, i * l, l), &mut to)?;
            }
        }
        let mut to = part_mut(output, 0, l * n);
        off_roots(gpu, (&*roots, projection), (l, R, n), &mut to)?;
        if put != Put::No {
            singlets.put_back(gpu, &mut to)?;
        }
        Ok(())
    };
    let mut sigmas = 0;
    let mut residuals = vec![0.0; R];
    let mut followed = [0.0_f64; 2];
    let mut harvested = [0; R];
    let mut op = |held: &mut Held<'_>,
                  block: &[usize],
                  input: &Part<'_, f64>,
                  output: &mut PartMut<'_, f64>,
                  _: bool|
     -> Status {
        sigmas += block.len();
        let shifts: Vec<f64> = block.iter().map(|&i| energies[i]).collect();
        apply(held.gpu(0), projection, &shifts, input, output)?;
        if let Some(of) = follow {
            let p = down(held, h_io, input, l * block.len())?;
            for p in p.chunks(l) {
                let relative = outside(of, p);
                followed[0] = followed[0].max(relative);
                followed[1] = followed[1].max(relative * norm(p));
            }
        }
        Ok(())
    };
    let clock = Instant::now();
    let sweeps = {
        let whole = l * M * R;
        let (mut w_out, w_in, aw_in);
        let deflation = match space {
            Space::Plain => None,
            Space::Harvest => {
                w_out = part_mut(w, 0, whole);
                Some(Deflation::Harvest(&mut w_out, &mut harvested))
            }
            Space::Deflated => {
                (w_in, aw_in) = (part(&*w, 0, whole), part(&*aw, 0, whole));
                Some(Deflation::By(&w_in, &aw_in))
            }
        };
        solver.solve_grouped(
            held,
            "averaged's CG",
            (&part(b, 0, l * R), &part(precondition, 0, l * R), &|i| i),
            &mut part_mut(x, 0, l * R),
            (CG_TOLERANCE, MAX_SWEEPS),
            (&mut residuals, deflation),
            &mut op,
        )?
    };
    let seconds = vec![clock.elapsed().as_secs_f64()];
    println!(
        "  CG {rhs}, {put:?}, blind {blind}, averaged {averaged}: {sweeps} sweeps, {sigmas} sigmas, {seconds:?} s, \
         {residuals:?}"
    );
    off_roots(
        held.gpu(0),
        (&*roots, &mut *projection),
        (l, R, R),
        &mut part_mut(x, 0, l * R),
    )?;
    let x = down(held, h_io, x, l * R)?;
    if space == Space::Harvest {
        if harvested != [M; R] {
            return Err(Error::numerical(format!(
                "averaged: harvested {harvested:?} of {M} a root"
            )));
        }
        let gpu = held.gpu(0);
        for at in 0..M * R {
            let mut one = part_mut(w, at * l, l);
            if put == Put::Every {
                singlets.put_back(gpu, &mut one)?;
            }
            apply(
                gpu,
                projection,
                &energies[at / M..=at / M],
                &part(&*w, at * l, l),
                &mut part_mut(aw, at * l, l),
            )?;
        }
    }
    Ok(Solve {
        sweeps,
        sigmas,
        seconds,
        residuals,
        x,
        outside: followed,
        ..Solve::default()
    })
}

/// The largest ⟨S²⟩ of `x`'s vectors.
fn most_spin(of: &Configurations, x: &[f64], l: usize) -> f64 {
    x.chunks(l).map(|x| of.spin_square(x)).fold(0.0, f64::max)
}

/// The harness's point step, then this module's solves on its H₀.
#[derive(Clone, Copy)]
struct AveragedS;

impl Step<Run> for AveragedS {
    const NAME: &'static str = "averaged";
    type Output = PointOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PointOutput> {
        &bus.point
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.point.space;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), PassSize::new(2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let out = <PointS as Step<Run>>::mem_budget(s, budget)?;
        let (base, _, whole) = laid(s)?;
        budget.scratch(0, Kind::Device, whole.0 - base.0);
        budget.scratch(0, Kind::Pinned, whole.1 - base.1);
        Ok(out)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the harness's point, then the solves"
    )]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        // The harness's `PointS::compute`, to H̃.
        let s = view.shared();
        let p = &s.point;
        let (tables, response, _) = out.layouts.take().expect("laid out once");
        let mut t = tables.carve(lease, s);
        let (n, (m, nc, a)) = (s.dims.n_ao, p.space);
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let rows = dim * R;
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &p.c, &mut out.c, staging)?;
        staging = upload(held, &p.ci, &mut out.roots, staging)?;

        // H₀ at the point's orbitals.
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let (h_eff, back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = download(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;

        // This module's tenants, and the configurations.
        let (_, spans, _) = laid(s)?;
        let dev = |span| lease.device(0, span);
        let mut library = spans.library.carve(lease);
        let mut kept = spans.singlets.carve(lease, 0);
        kept.upload(&*held.gpu(0))?;
        let [mut rows_c, mut answer] = spans.full.map(dev);
        let [mut x_o, mut y_o] = spans.orbital.map(dev);
        let mut u = Tenants {
            eigensolver: spans.davidson.carve(lease),
            solver: spans.pcg.carve(lease),
            blocks: spans.blocks.map(dev),
            pairs: spans.pairs.map(dev),
            deflation: spans.deflation.map(dev),
            projection: dev(spans.projection),
            sigma_scratch: dev(spans.sigma_scratch),
            h_io: Some(lease.pinned(0, spans.h_io)),
        };
        let l = t.sigma.dim(CiLayout::Symmetric);
        let of = Configurations::new(&s.alpha);
        let mut result = Averaged {
            length: l,
            configurations: of.count(),
            ..Averaged::default()
        };

        // The warm start's roots: those of h_eff scaled by 1 + WARM, by
        // today's Davidson.
        let near: Vec<f64> = h_eff.iter().map(|v| v * (1.0 + WARM)).collect();
        let mut warm = Vec::new();
        let mut diagonal = Vec::new();
        let mut penalized = [Vec::new(), Vec::new()];
        for (what, h) in [&near, &h_eff].into_iter().enumerate() {
            staging = t
                .sigma
                .set_integrals(held.gpu(0).stream(), e_core, h, &eri, staging)?
                .sync()?;
            t.sigma.diagonal(
                held.gpu(0),
                &t.sets.0,
                &t.sets.1,
                &mut part_mut(&mut rows_c, 0, dim),
            )?;
            let full = down(held, &mut u.h_io, &rows_c, dim)?;
            let ns = s.alpha.count();
            diagonal = (0..ns)
                .flat_map(|ia| (0..=ia).map(move |ib| (ia, ib)))
                .map(|(ia, ib)| full[ia * ns + ib])
                .collect::<Vec<f64>>();
            // S²'s diagonal at N_α = N_β, half the open orbitals.
            let strings = s.alpha.strings();
            let own: Vec<f64> = (0..ns)
                .flat_map(|ia| (0..=ia).map(move |ib| (ia, ib)))
                .zip(&diagonal)
                .map(|((ia, ib), d)| {
                    d + PENALTY * 0.5 * f64::from((strings[ia] ^ strings[ib]).count_ones())
                })
                .collect();
            result.bar = DAVIDSON_TOLERANCE * own.iter().fold(0.0, |m: f64, d| m.max(d.abs()));
            if what == 0 {
                let h0: H0<'_> = (&t.sigma, &t.sets.0, &t.sets.1, CiLayout::Symmetric);
                let (units, scale, column) = dense(&own);
                let from = From::Dense(&units, scale, &column);
                warm = davidson(&mut u, held, h0, (&own, LOOSE, R), &from, None)?.x;
            }
            let mean = of.averaged(&own);
            penalized = [own, mean];
        }
        let h0: H0<'_> = (&t.sigma, &t.sets.0, &t.sets.1, CiLayout::Symmetric);

        // One division of a seeded singlet by each shifted diagonal.
        let mut amplitudes = vec![0.0; of.count()];
        random(7430, &mut amplitudes);
        let seeded = of.singlet(Pairing::Neighbours, |id| amplitudes[id]);
        for (into, d) in result.divided.iter_mut().zip(&penalized) {
            let divided: Vec<f64> = (seeded.iter().zip(d))
                .map(|(x, d)| x / (d - p.energies[0]).abs().max(FLOOR))
                .collect();
            *into = of.spin_square(&divided);
        }
        println!("{}: H0 and the diagonals", p.name);

        // The Davidson: a third root for the gaps, then the starts by the
        // diagonals and the crate's solves, alternated.
        let (units, scale, column) = dense(&penalized[0]);
        let crates = From::Dense(&units, scale, &column);
        let third = davidson(&mut u, held, h0, (&penalized[0], LOOSE, 3), &crates, None)?;
        result.gaps = [
            third.values[1] - third.values[0],
            third.values[2] - third.values[1],
        ];
        let start = singlets(&of, &penalized[1]);
        let starts = [crates, From::Vectors(&start), From::Vectors(&warm)];
        up(held, &mut u.h_io, &warm, &mut u.pairs[0])?;
        let ns = s.alpha.count();
        unpack(
            held.gpu(0),
            ns,
            R,
            &part(&u.pairs[0], 0, l * R),
            &mut rows_c,
        )?;
        // The kept Davidson's diagonals, and its cold start by each.
        let strings = s.alpha.strings();
        let mean = of.averaged(&diagonal);
        let over_singlets: Vec<f64> = (0..ns)
            .flat_map(|ia| (0..=ia).map(move |ib| strings[ia] ^ strings[ib]))
            .zip(&mean)
            .map(|(open, d)| {
                let on: Vec<usize> = (0..a).filter(|p| open >> p & 1 == 1).collect();
                let pairs = on.iter().flat_map(|&p| on.iter().map(move |&q| (p, q)));
                let k: f64 = pairs
                    .filter(|(p, q)| p < q)
                    .map(|(p, q)| eri[((p * a + q) * a + p) * a + q])
                    .sum();
                d + k / (on.len().max(2) - 1) as f64
            })
            .collect();
        let kept_diagonals = [penalized[1].clone(), mean, over_singlets];
        let kept_starts = kept_diagonals.each_ref().map(|h| kept_start(strings, h));
        for _ in 0..ROUNDS {
            let warm_at = &starts[2];
            for which in 0..KEPT.len() {
                let h = (&kept_diagonals[which][..], result.bar, R);
                let cold = From::Vectors(&kept_starts[which]);
                for (solves, from) in result.within.iter_mut().zip([&cold, warm_at]) {
                    solves[which].round(davidson(&mut u, held, h0, h, from, Some(&kept))?);
                }
            }
            let warm = part(&rows_c, 0, rows);
            for (solve, start) in result.kept.iter_mut().zip([None, Some(warm)]) {
                let clock = Instant::now();
                let found = library.solve(
                    held,
                    &t.sigma,
                    (&t.sets.0, &t.sets.1),
                    (DAVIDSON_TOLERANCE, MAX_ITERATIONS),
                    start,
                    &mut part_mut(&mut answer, 0, rows),
                )?;
                held.gpu(0).stream().sync()?;
                solve.round(Solve {
                    sweeps: found.iterations,
                    seconds: vec![clock.elapsed().as_secs_f64()],
                    values: found.energies,
                    spin: found.spin_squares.iter().map(|s2| s2.abs()).collect(),
                    ..Solve::default()
                });
            }
            for (solves, from) in result.davidson.iter_mut().zip(&starts) {
                for (solve, h) in solves.iter_mut().zip(&penalized) {
                    solve.round(davidson(&mut u, held, h0, (h, result.bar, R), from, None)?);
                }
            }
        }
        println!("{}: the Davidsons", p.name);
        let mut times: Vec<f64> = Vec::new();
        let [y, x] = &mut u.blocks;
        for _ in 0..21 {
            let clock = Instant::now();
            let gpu = held.gpu(0);
            t.sigma.apply(
                gpu,
                &t.sets.0,
                &t.sets.1,
                CiLayout::Symmetric,
                &part(&*x, 0, l),
                &mut part_mut(y, 0, l),
                &mut u.sigma_scratch,
            )?;
            gpu.stream().sync()?;
            times.push(clock.elapsed().as_secs_f64());
        }
        times.sort_by(f64::total_cmp);
        result.sigma = times[times.len() / 2];
        times.clear();
        for _ in 0..21 {
            let clock = Instant::now();
            kept.put_back(&*held.gpu(0), &mut part_mut(&mut u.blocks[0], 0, l * BLOCK))?;
            held.gpu(0).stream().sync()?;
            times.push(clock.elapsed().as_secs_f64());
        }
        times.sort_by(f64::total_cmp);
        result.put_back = times[times.len() / 2];

        // g_1 at root 1's RDMs, g^(01) at the pair's symmetrized transition
        // RDMs, then the Fock at the weighted RDMs, H's.
        let mut one_hot = vec![0.0; R];
        one_hot[1] = 1.0;
        let len = out.rdm_scratch.len();
        for what in 0..3 {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let scratch = &mut part_mut(&mut out.rdm_scratch, 0, len);
            let vectors = part(&out.roots, 0, rows);
            match what {
                0 => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &one_hot,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
                1 => rdm::trans_rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &part(&out.roots, 0, dim),
                    &part(&out.roots, dim, dim),
                    gamma,
                    gamma2,
                    scratch,
                ),
                _ => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &p.weights,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
            }?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                (e_core, &into),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            let gpu = held.gpu(0);
            match what {
                0 => gpu.stream().copy_device(
                    &mut part_mut(&mut out.gradients, 0, count),
                    &matrices.gradient,
                )?,
                1 => nac::transition_gradient(
                    gpu,
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut out.gradients, count, count),
                )?,
                _ => (),
            }
        }
        let (gradients, back) = download(held, &out.gradients, 2 * count, staging)?;
        staging = back;

        let (g1, g01) = gradients.split_at(count);

        // H, H̃ and H's diagonal.
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let inverse: Vec<f64> = host[..count]
            .iter()
            .map(|d| if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 })
            .collect();
        staging = host;
        let mut responding = response.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&p.energies, &p.weights, part(&out.roots, 0, rows)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(CG_TOLERANCE);

        // The CG's roots and preconditioners.
        pack(
            held.gpu(0),
            s.alpha.count(),
            R,
            &part(&out.roots, 0, rows),
            &mut u.pairs[0],
        )?;
        for (at, d) in [(1, &diagonal), (2, &of.averaged(&diagonal))] {
            let inverse: Vec<f64> = (p.energies.iter())
                .flat_map(|e| d.iter().map(move |v| 1.0 / (v - e).abs().max(FLOOR)))
                .collect();
            up(held, &mut u.h_io, &inverse, &mut u.pairs[at])?;
        }
        // Each direction's right-hand sides, P H'(x_o) c_r: the coupled
        // product's CI rows at (x_o, 0), each root's unit.
        for (which, g) in [g1, g01].into_iter().enumerate() {
            let direction: Vec<f64> = g.iter().zip(&inverse).map(|(g, m)| -g * m).collect();
            up(held, &mut u.h_io, &direction, &mut x_o)?;
            held.gpu(0).stream().zero(&mut answer)?;
            relaxed.apply_coupled(
                held,
                1,
                (&part(&x_o, 0, count), &part(&answer, 0, rows), &[]),
                (
                    &mut part_mut(&mut y_o, 0, count),
                    &mut part_mut(&mut rows_c, 0, rows),
                    &mut [],
                ),
            )?;
            let mut b = down(held, &mut u.h_io, &rows_c, rows)?;
            for root in b.chunks_mut(dim) {
                let size = norm(root);
                root.iter_mut().for_each(|v| *v /= size);
            }
            up(held, &mut u.h_io, &b, &mut rows_c)?;
            pack(
                held.gpu(0),
                s.alpha.count(),
                R,
                &part(&rows_c, 0, rows),
                &mut u.pairs[3 + which],
            )?;
            let [c, _, _, b0, b1, ..] = &mut u.pairs;
            let b = &mut part_mut(if which == 0 { b0 } else { b1 }, 0, l * R);
            off_roots(held.gpu(0), (&*c, &mut u.projection), (l, R, R), b)?;
        }
        let b = down(held, &mut u.h_io, &u.pairs[4], l * R)?;
        result.rhs_spin = b.chunks(l).map(|b| of.spin_square(b)).collect();

        // The crate's own solve at the coupling's, its stop a root's
        // CG_TOLERANCE, then this module's.
        let before = relaxed.counts();
        relaxed.respond(
            held,
            1,
            &part(&rows_c, 0, rows),
            &mut part_mut(&mut answer, 0, rows),
            CG_TOLERANCE * (R as f64).sqrt(),
        )?;
        let now = relaxed.counts();
        result.library.0 = now.sweeps - before.sweeps;
        result.library.1 = now.solve_sigmas - before.solve_sigmas;
        let solves = [(0, Space::Harvest), (1, Space::Plain), (1, Space::Deflated)];
        let today = Cg {
            rhs: 0,
            averaged: false,
            space: Space::Plain,
            put: Put::No,
            blind: false,
            singlets: &kept,
            e_core,
            follow: None,
        };
        let given = [
            down(held, &mut u.h_io, &u.pairs[3], l * R)?,
            down(held, &mut u.h_io, &u.pairs[4], l * R)?,
        ];
        for (blind, ran) in [false, true].into_iter().zip(&mut result.put_backs) {
            for (put, ran) in PUTS.into_iter().zip(ran) {
                for (at, b) in given.iter().enumerate() {
                    up(held, &mut u.h_io, b, &mut u.pairs[3 + at])?;
                }
                for (rhs, space) in solves {
                    let which = Cg {
                        rhs,
                        averaged: true,
                        space,
                        put,
                        blind,
                        follow: Some(&of),
                        ..today
                    };
                    let solve = cg(&mut u, held, h0, (l, &p.energies), which);
                    ran.push(solve.map_err(|e| e.to_string()));
                }
            }
        }
        for (at, b) in given.iter().enumerate() {
            up(held, &mut u.h_io, b, &mut u.pairs[3 + at])?;
        }
        for _ in 0..ROUNDS {
            for averaged in [false, true] {
                for (into, (rhs, space)) in result.cg.iter_mut().zip(solves) {
                    let which = Cg {
                        rhs,
                        averaged,
                        space,
                        ..today
                    };
                    into[usize::from(averaged)].round(cg(
                        &mut u,
                        held,
                        h0,
                        (l, &p.energies),
                        which,
                    )?);
                }
            }
        }
        // A right-hand side outside the singlets, off the roots.
        let mut b = down(held, &mut u.h_io, &u.pairs[4], l * R)?;
        let mut seeded = vec![0.0; l * R];
        random(7755, &mut seeded);
        let size = norm(&seeded[..l]);
        (b.iter_mut().zip(&seeded)).for_each(|(b, v)| *b += 0.1 * v / size);
        up(held, &mut u.h_io, &b, &mut u.pairs[4])?;
        let [c, _, _, _, b1, ..] = &mut u.pairs;
        let b1 = &mut part_mut(b1, 0, l * R);
        off_roots(held.gpu(0), (&*c, &mut u.projection), (l, R, R), b1)?;
        let b = down(held, &mut u.h_io, &u.pairs[4], l * R)?;
        result.outside.0 = most_spin(&of, &b, l);
        for averaged in [false, true] {
            let which = Cg {
                rhs: 1,
                averaged,
                space: Space::Plain,
                ..today
            };
            let solve = cg(&mut u, held, h0, (l, &p.energies), which);
            result.outside.1.push(solve.map_err(|e| e.to_string()));
        }
        println!("{}: the CGs", p.name);
        let solves = result.davidson.iter_mut().chain(&mut result.cg).flatten();
        for solve in solves.chain(result.within.iter_mut().flatten()) {
            solve.spin = solve.x.chunks(l).map(|x| of.spin_square(x)).collect();
        }
        *RESULTS.lock().unwrap() = Some(result);
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `point`'s H₀ and H̃ built on gpu0, then this module's solves, in one
/// plan.
///
/// # Errors
/// The bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(point: &Point) -> Result<Averaged> {
    // The harness's `run`, with this module's step in `PointS`'s place.
    fb_core_gpu::check_library().map_err(Error::config)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&point.molecule);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&point.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&point.molecule);
    let alpha = StringSet::new(point.space.2, point.electrons.0)?;
    let beta = StringSet::new(point.space.2, point.electrons.1)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            point: point.clone(),
            alpha,
            beta,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(AveragedS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    RESULTS
        .lock()
        .unwrap()
        .take()
        .ok_or_else(|| Error::numerical("averaged: the step left no results"))
}
