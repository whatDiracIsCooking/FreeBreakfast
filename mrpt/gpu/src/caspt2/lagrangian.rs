//! Builds the CASPT2 gradient's Lagrangian over a CASSCF
//! (`docs/caspt2_gradient.md`, "The Lagrangians"): the functional's adjoint,
//! then NEVPT2's downstream at the seed f̄.
//!
//! ```text
//! L = E_cas + E2 + Z·g_orb + z·g_ci + ⟨z^c, f⟩
//! ```
//!
//! [`Tenants::lagrangian`], over a one-root CASSCF, runs on gpu0 in order:
//!
//! 1. **The state** ([`energy`], [`energy_adjoint`]): E2 at the point, then
//!    h̄, Λ, f̄ and ȳ, each solve stopped at the caller's options,
//!    [`RESPONSE`] a response's.
//! 2. **z^c and Φ** ([`Downstream::inactive`]), over the built f and its
//!    diagonal ε: A with f̄'s own share, z^c, and Φ = ⟨z, f⟩ backwards once
//!    at z = f̄ + z^c.
//! 3. **The multipliers** ([`Downstream::respond`]) at V = \[1\]: the
//!    right-hand sides, the Z-vector and the symmetry gate.
//!
//! Steps 1 and 2 are one state's, in the frame its own f is canonical in,
//! onto one root's ȳ of the tenants; step 3 is the CASSCF's. Over one root
//! the CASSCF's canonical orbitals are that frame.
//!
//! [`Tenants::root_lagrangian`] is root r's of a state average, E_r + E2_r
//! over its own Fock f(γ_r), at fixed and at dynamic weights. Its frame is
//! `C R_r` ([`Tenants::root_frame`]), a constant of the functional:
//!
//! - Steps 1 and 2 at (R_rᵀ h R_r, R_rᵀ B_L R_r) and c_r alone at weight 1,
//!   onto ȳ_r, the other roots' ȳ zero; then h̄ to R_r h̄ R_rᵀ, Λ_L alike.
//! - Step 3 in the CASSCF's frame at the one-hot V: a pair of equal weights
//!   takes ζ_sr, [`PairRule::Divided`], and one of unequal weights rotates.
//!   The functional reads no weight, so at dynamic weights q = 0 and the
//!   mix is one-hot + u.
//!
//! The multistate functional's, over a state average, are the children
//! `xms`'s, [`Tenants::xms_lagrangian`], and `xdw`'s,
//! [`Tenants::xdw_lagrangian`], XDW's and RMS's.
//!
//! The arrays, f̄ and the eigensolves' flags are this module's tenants, and
//! with [`Shape::turned`] a frame's C, h and B; the rest
//! [`Spans::downstream`](nevpt2::lagrangian::Spans::downstream)'s, whose
//! scratch and host end step 1 borrows.

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, OP_N, Part, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriDims;
use fb_recipes::Parity::Symmetric;

use super::adjoint::{
    self, Ends, EnergyBars, Forward, Functional, Reversed, Seed, energy, energy_adjoint, own_frame,
    turn,
};
use super::state::Turn;
use super::{Canonical, Options, Solution};
use crate::integrals::{BMo, BRead, TILE_BYTES};
use crate::nevpt2;
use crate::nevpt2::adjoint::symmetrize as symmetrize_pairs;
use crate::nevpt2::lagrangian::{
    Adjoints, CasPart, FockSeed, FockTerms, Inactive, PairRule, Point, Responded, Response, Solved,
    Tenants as Downstream,
};

mod xdw;
mod xms;

pub use xdw::{FramedInactive, FramedLagrangian, FramedMultistate};
pub use xms::{Multistate, MultistateLagrangian, TransitionDensity, state};

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

/// The panic of a root's frame asked of tenants laid out without one.
const TURNED: &str = "the tenants are laid out with a frame, Shape::turned";

/// Where a response stops the state's solve and its multipliers'.
///
/// A bar is first order in either residual, the energy, whose stop is
/// [`Options::default`], quadratic (`docs/caspt2_gradient.md`, "The
/// amplitudes' multiplier").
///
/// ```
/// use fb_mrpt::caspt2::{Options, lagrangian};
///
/// assert_eq!(lagrangian::RESPONSE.tolerance, 1e-10);
/// assert!(lagrangian::RESPONSE.tolerance < Options::default().tolerance);
/// ```
pub const RESPONSE: Options = Options {
    tolerance: 1e-10,
    max_iterations: 200,
    floor: 0.0,
};

/// What [`Spans::new`] is laid out for.
#[derive(Clone, Copy)]
pub struct Shape<'s> {
    /// The active space's α strings.
    pub alpha: &'s StringSet,
    /// Its β strings.
    pub beta: &'s StringSet,
    /// The manager's dimensions.
    pub dims: &'s EriDims,
    /// The CASSCF's roots.
    pub roots: usize,
    /// The determinants an RDM's tile is wide, clamped to the CI
    /// dimension: more is faster and takes more scratch.
    pub width: usize,
    /// Whether a state's own frame is taken, [`Tenants::root_lagrangian`]'s:
    /// C, h and B again.
    pub turned: bool,
    /// Whether the symmetry gate runs.
    pub gate: bool,
}

/// The Lagrangian's tenants, laid out from the counts.
pub struct Spans {
    f: Functional,
    downstream: nevpt2::lagrangian::Spans,
    arrays: Span<f64>,
    fock: Span<f64>,
    /// A frame's C, h and B.
    frame: Option<[Span<f64>; 3]>,
    info: Span<i32>,
    host_info: Span<i32>,
}

impl Spans {
    /// The tenants of `f`'s Lagrangian after what `device` and `pinned`
    /// already hold: the functional's arrays, f̄ and the downstream's, whose
    /// scratch and host end are the most either half takes. `lwork` is
    /// `syevd`'s work at an order.
    ///
    /// # Errors
    /// `lwork`'s; `InvalidConfig` for counts past the BLAS's 32-bit dispatch
    /// or orbitals the pairs refuse.
    #[debug_requires(
        eq!(shape.alpha.n_orbitals(), f.space.counts.act)
            && eq!(shape.beta.n_orbitals(), f.space.counts.act),
        "the strings are over the active orbitals"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        shape: &Shape<'_>,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let dim = shape.alpha.count() * shape.beta.count();
        let forward = f.energy_scratch(dim, shape.width, &mut lwork)?;
        let frame = match shape.turned {
            true => f.frame_scratch(lwork)?,
            false => (0, 0),
        };
        let back = f.energy_adjoint_scratch(dim, shape.width)?;
        let adjoint = [
            forward.0.max(back.0).max(frame.0),
            forward.1.max(back.1).max(frame.1),
        ];
        Self::laid(device, pinned, f, shape, f.arrays_len(), adjoint)
    }

    /// `f`'s orbitals as the downstream counts them.
    fn orbitals(f: &Functional, shape: &Shape<'_>) -> nevpt2::adjoint::Functional {
        nevpt2::adjoint::Functional {
            counts: f.space.counts,
            frozen: f.space.frozen,
            electrons: shape.alpha.n_electrons() + shape.beta.n_electrons(),
            tile_bytes: TILE_BYTES,
        }
    }

    /// The tenants over `arrays` doubles of the functional's and the
    /// device and pinned scratch `adjoint` of its two passes.
    fn laid(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        shape: &Shape<'_>,
        arrays: usize,
        adjoint: [usize; 2],
    ) -> Result<Self> {
        let orbitals = Self::orbitals(f, shape);
        let downstream = nevpt2::lagrangian::Shape {
            method: "caspt2",
            alpha: shape.alpha,
            beta: shape.beta,
            dims: shape.dims,
            roots: shape.roots,
            adjoint: adjoint.into(),
            gate: shape.gate,
        };
        let mm = f.space.n_mo().pow(2);
        let own = [
            shape.dims.n_ao * f.space.n_mo(),
            mm,
            mm * f.space.counts.aux,
        ];
        Ok(Self {
            f: *f,
            downstream: nevpt2::lagrangian::Spans::downstream(
                device,
                pinned,
                &orbitals,
                &downstream,
            )?,
            arrays: device.span(arrays),
            fock: device.span(mm),
            frame: shape.turned.then(|| own.map(|len| device.span(len))),
            info: device.span(2),
            host_info: pinned.span(2),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If the layout is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            f: self.f,
            downstream: self.downstream.carve(scratch),
            arrays: scratch.device(GPU0, self.arrays),
            fock: scratch.device(GPU0, self.fock),
            frame: (self.frame).map(|spans| {
                let [c, h, b] = spans.map(|span| scratch.device(GPU0, span));
                Frame { c, h, b }
            }),
            info: scratch.device(GPU0, self.info),
            host_info: Some(scratch.pinned(GPU0, self.host_info)),
        }
    }
}

/// The Lagrangian's tenants carved from a lease for one body
/// ([`Spans::carve`]).
pub struct Tenants<'a> {
    f: Functional,
    downstream: Downstream<'a>,
    /// The functional's arrays.
    arrays: DeviceScratch<'a, f64>,
    /// f̄.
    fock: DeviceScratch<'a, f64>,
    /// [`Shape::turned`]'s, out only while a root's Lagrangian runs.
    frame: Option<Frame<'a>>,
    info: DeviceScratch<'a, i32>,
    host_info: Option<PinnedScratch<'a, i32>>,
}

/// The orbitals of a state's own frame, C R, with h and B there.
struct Frame<'a> {
    c: DeviceScratch<'a, f64>,
    h: DeviceScratch<'a, f64>,
    b: DeviceScratch<'a, f64>,
}

/// What the functional reads beside a [`Point`], and where its solves stop.
#[derive(Clone, Copy)]
pub struct Given<'g> {
    /// B over every orbital at the point's, `[p][q][Q]`, on gpu0.
    pub b: Part<'g, f64>,
    /// The roots' swap parity as the caller vouches for it, or
    /// [`Parity::None`].
    pub parity: Parity,
    /// The state's solve's and its multipliers', [`RESPONSE`] a response's.
    pub options: &'g Options,
}

/// A root of the state average, for [`Tenants::root_lagrangian`].
#[derive(Clone, Copy)]
pub struct Root<'g> {
    /// B in the CASSCF's orbitals, the roots' parity and the options.
    pub given: Given<'g>,
    /// r, among the average's roots.
    pub root: usize,
    /// R_r, `n_mo²` column-major on gpu0, orbital p of the root's frame in
    /// column p: a rotation of the core and one of the virtuals that make
    /// f(γ_r) canonical, the identity over the active.
    pub frame: Part<'g, f64>,
}

/// What a Lagrangian returns beside the sums and the multipliers it leaves.
#[derive(Clone, Debug)]
pub struct Lagrangian {
    /// The state's solve: E2, each class's share and the amplitudes.
    pub solution: Solution,
    /// The amplitudes' multiplier, and what the classes' cuts dropped.
    pub reversed: Reversed,
    /// ε over every orbital, the functional's f's diagonal; the active
    /// ones 0.
    pub epsilon: Vec<f64>,
    /// max |z^c|, the smallest inactive gap, and Φ.
    pub inactive: Inactive,
    /// The mix the derivative pass takes, the Z-vector's products and
    /// residual, and the gate's blocks.
    pub responded: Responded,
}

/// One state's half of a Lagrangian ([`Tenants::state`]).
struct State {
    solution: Solution,
    reversed: Reversed,
    epsilon: Vec<f64>,
    inactive: Inactive,
}

impl State {
    fn with(self, responded: Responded) -> Lagrangian {
        Lagrangian {
            solution: self.solution,
            reversed: self.reversed,
            epsilon: self.epsilon,
            inactive: self.inactive,
            responded,
        }
    }
}

impl<'a> Tenants<'a> {
    /// E2's Lagrangian at the one-root CASSCF `point`, in its canonical
    /// orbitals (the module's steps).
    ///
    /// `sums`' h̄, Λ and X are overwritten with the derivative pass's extra
    /// MO adjoint, Λ whole on gpu0 in B's layout, and `solved` with z^c, Z
    /// and z: with [`Responded::mix`], what
    /// [`gradient::Tenants::with_adjoint`](fb_mcscf::gradient::Tenants::with_adjoint)
    /// takes. The manager is the one B was transformed by, holding at least
    /// `EriManager::lambda_least(dims, (n_mo, n_mo))`.
    ///
    /// # Errors
    /// [`energy`]'s, a class's, a pole's and an unconverged solve's refusals
    /// among them, and [`energy_adjoint`]'s; [`Downstream::inactive`]'s,
    /// `Numerical` for a near-degenerate inactive pair A resolves; and
    /// [`Downstream::respond`]'s, `Numerical` for a Z-vector past
    /// `response`'s tolerance and for a block of the gate past 1e-8.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host end
    /// with it.
    #[debug_requires(eq!(point.weights, [1.0]), "one root, at weight 1")]
    #[debug_requires(
        eq!(given.b.len(), self.f.space.counts.aux * self.f.space.n_mo().pow(2)),
        "B is n_mo² n_aux"
    )]
    #[debug_requires(
        eq!(sums.h_bar.len(), self.f.space.n_mo().pow(2))
            && eq!(DeviceSlice::len(&*sums.lambda), given.b.len())
            && eq!(sums.x.len(), self.f.space.n_mo().pow(2)),
        "h̄ and X are n_mo², Λ B's length"
    )]
    #[track_caller]
    pub fn lagrangian<H: DeviceSliceMut<f64>, L: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        given: &Given<'_>,
        response: Response<'_, '_, '_, '_>,
        sums: &mut Adjoints<'_, H, &mut L, X>,
        solved: &mut Solved<'_>,
    ) -> Result<Lagrangian> {
        self.zero(held, sums)?;
        let state = self.state(held, point, given, 0, sums, solved.inactive)?;
        let cas = CasPart {
            v: &[1.0],
            omega: 1.0,
            pairs: PairRule::Divided,
            p: &state.inactive.p,
            column: 0,
        };
        let responded = (self.downstream).respond(held, point, &cas, response, sums, solved)?;
        Ok(state.with(responded))
    }

    /// R_r of root `root` of the CASSCF `point`, into `r` as
    /// [`Root::frame`] has it, from f(γ_r) over `given`'s B.
    ///
    /// # Errors
    /// `Numerical` for a failed eigensolve; an enqueue's or a read's
    /// failure.
    ///
    /// # Panics
    /// If the tenants are not [`Shape::turned`]'s; if an earlier read
    /// through them failed, which took a host end with it.
    #[debug_requires(lt!(root, point.weights.len()), "a root of the average")]
    #[debug_requires(eq!(r.len(), self.f.space.n_mo().pow(2)), "R is n_mo²")]
    #[track_caller]
    pub fn root_frame(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        given: &Given<'_>,
        root: usize,
        r: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let lent = self.downstream.lend();
        let ends = Ends {
            host: &mut *lent.host,
            host_info: &mut self.host_info,
            scratch: &mut *lent.scratch,
            info: &mut self.info,
        };
        let at = functionals(&of_root(point, root), given);
        let fock = &mut self.frame.as_mut().expect(TURNED).h;
        own_frame(
            held.gpu(GPU0),
            &self.f,
            &at,
            &mut self.arrays,
            fock,
            r,
            ends,
        )
    }

    /// Root r's Lagrangian, E_r + E2_r's, at the state average `point` in
    /// its canonical orbitals (the module's steps in the root's frame).
    ///
    /// [`Tenants::lagrangian`]'s outputs, in the CASSCF's frame but for
    /// z^c, whose is `C R_r`: `solved` holds every root's z, Θ a rotating
    /// pair and ζ a pair. `response`'s `dynamic` is dynamic weights'.
    ///
    /// # Errors
    /// [`Tenants::lagrangian`]'s, and `Numerical` naming two roots of equal
    /// weight within 1e-8 hartree of each other.
    ///
    /// # Panics
    /// If the tenants are not [`Shape::turned`]'s; if an earlier read
    /// through them failed, which took a host end with it.
    #[debug_requires(lt!(of.root, point.weights.len()), "a root of the average")]
    #[debug_requires(
        eq!(of.given.b.len(), self.f.space.counts.aux * self.f.space.n_mo().pow(2))
            && eq!(of.frame.len(), self.f.space.n_mo().pow(2)),
        "B is n_mo² n_aux and R n_mo²"
    )]
    #[debug_requires(
        eq!(sums.h_bar.len(), self.f.space.n_mo().pow(2))
            && eq!(DeviceSlice::len(&*sums.lambda), of.given.b.len())
            && eq!(sums.x.len(), self.f.space.n_mo().pow(2)),
        "h̄ and X are n_mo², Λ B's length"
    )]
    #[track_caller]
    pub fn root_lagrangian<
        H: DeviceSliceMut<f64>,
        L: DeviceSliceMut<f64>,
        X: DeviceSliceMut<f64>,
    >(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        of: &Root<'_>,
        response: Response<'_, '_, '_, '_>,
        sums: &mut Adjoints<'_, H, &mut L, X>,
        solved: &mut Solved<'_>,
    ) -> Result<Lagrangian> {
        self.zero(held, sums)?;
        let mut frame = self.frame.take().expect(TURNED);
        let state = self.turned_state(held, point, of, &mut frame, sums, solved.inactive);
        self.frame = Some(frame);
        let state = state?;

        let n = point.weights.len();
        let one_hot: Vec<f64> = (0..n * n)
            .map(|k| f64::from(u8::from(k == of.root * (n + 1))))
            .collect();
        // The functional's explicit derivative in each weight.
        let p: Vec<f64> = std::iter::repeat_n(0.0, n).collect();
        let cas = CasPart {
            v: &one_hot,
            omega: 1.0,
            pairs: PairRule::Divided,
            p: &p,
            column: 0,
        };
        let responded = (self.downstream).respond(held, point, &cas, response, sums, solved)?;
        Ok(state.with(responded))
    }

    /// [`Self::state`] of `of`'s root in its frame, through `frame`, and h̄
    /// and Λ, zero before, back to the CASSCF's.
    #[track_caller]
    fn turned_state<H: DeviceSliceMut<f64>, L: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        of: &Root<'_>,
        frame: &mut Frame<'a>,
        sums: &mut Adjoints<'_, H, &mut L, X>,
        inactive: &mut [f64],
    ) -> Result<State> {
        let space = self.f.space;
        let (mm, all) = (space.n_mo().pow(2), of.given.b.len());
        {
            let gpu = held.gpu(GPU0);
            let n_ao = blas_extent("caspt2 Lagrangian: n_ao", point.dims.n_ao)?;
            let m = blas_extent("caspt2 Lagrangian: n_mo", space.n_mo())?;
            gpu.gemm(
                OP_N,
                OP_N,
                n_ao,
                m,
                m,
                1.0,
                &point.c,
                n_ao,
                &of.frame,
                m,
                0.0,
                &mut frame.c,
                n_ao,
            )?;
            let from = [&point.h_mo, &of.given.b];
            let onto = [
                &mut part_mut(&mut frame.h, 0, mm),
                &mut part_mut(&mut frame.b, 0, all),
            ];
            let half = self.downstream.lend().scratch;
            turn(gpu, &space, &of.frame, Turn::Into, from, half, onto)?;
        }
        let own = Point {
            c: part(&frame.c, 0, frame.c.len()),
            h_mo: part(&frame.h, 0, mm),
            ..of_root(point, of.root)
        };
        let given = Given {
            b: part(&frame.b, 0, all),
            ..of.given
        };
        let state = self.state(held, &own, &given, of.root, sums, inactive)?;

        // The frame's h and B are read: their tenants take the turned bars.
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut frame.h)?;
        gpu.stream().zero(&mut frame.b)?;
        let from = [&part(sums.h_bar, 0, mm), &part(&*sums.lambda, 0, all)];
        let onto = [
            &mut part_mut(&mut frame.h, 0, mm),
            &mut part_mut(&mut frame.b, 0, all),
        ];
        let half = self.downstream.lend().scratch;
        turn(gpu, &space, &of.frame, Turn::Back, from, half, onto)?;
        // A congruence rounds the two triangles apart: the derivative pass
        // takes both sums exactly symmetric.
        let (m, half) = (space.n_mo(), self.downstream.lend().scratch);
        fb_recipes::symmetrize(gpu, m, (0.5, Symmetric), &frame.h, sums.h_bar)?;
        gpu.stream().copy_device(sums.lambda, &frame.b)?;
        symmetrize_pairs(gpu, sums.lambda, (m, space.counts.aux), half, TILE_BYTES)?;
        Ok(state)
    }

    /// A of E2 + Φ, `n_mo²` column-major on gpu0, A_pq at `p + n_mo q`,
    /// after a Lagrangian.
    #[must_use]
    pub fn a(&self) -> Part<'_, f64> {
        self.downstream.a()
    }

    /// ȳ, every root's in the full layout side by side on gpu0, y^c in it,
    /// after a Lagrangian.
    #[must_use]
    pub fn y(&self) -> Part<'_, f64> {
        self.downstream.y()
    }

    /// Zeroes what a state's half adds onto: h̄, Λ and every root's ȳ.
    fn zero<H: DeviceSliceMut<f64>, L: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        sums: &mut Adjoints<'_, H, &mut L, X>,
    ) -> Status {
        let stream = held.gpu(GPU0).stream();
        stream.zero(sums.h_bar)?;
        stream.zero(sums.lambda)?;
        stream.zero(&mut self.downstream.lend().y)
    }

    /// One state's E2 at `point`, backwards, with z^c and Φ (the module's
    /// steps 1 and 2): h̄ and Λ gain in `sums`, and root `column`'s ȳ in the
    /// tenants, which the caller zeroes; z^c goes into `inactive`.
    ///
    /// `point` is the state's own: its one CI vector at weight 1, in the
    /// orbitals its f is canonical in, `given`'s B there.
    #[debug_requires(eq!(point.weights, [1.0]), "the state's own density")]
    #[track_caller]
    fn state<H: DeviceSliceMut<f64>, L: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        given: &Given<'_>,
        column: usize,
        sums: &mut Adjoints<'_, H, &mut L, X>,
        inactive: &mut [f64],
    ) -> Result<State> {
        let gpu = held.gpu(GPU0);
        let at = functionals(point, given);
        let (mm, all, dim) = (at.h.len(), at.b.len(), at.vectors.len());
        gpu.stream().zero(&mut self.fock)?;
        let mut lent = self.downstream.lend();

        let stage = scope!(info, "state");
        let ends = Ends {
            host: &mut *lent.host,
            host_info: &mut self.host_info,
            scratch: &mut *lent.scratch,
            info: &mut self.info,
        };
        let (solution, built) = energy(gpu, &self.f, &at, given.options, &mut self.arrays, ends)?;
        drop(stage);

        let stage = scope!(info, "state adjoint");
        let forward = Forward {
            at: &at,
            built: &built,
            solution: &solution,
        };
        let mut bars = EnergyBars {
            h: part_mut(sums.h_bar, 0, mm),
            lambda: part_mut(sums.lambda, 0, all),
            fock: part_mut(&mut self.fock, 0, mm),
            vector: part_mut(&mut lent.y, column * dim, dim),
        };
        let reversed = energy_adjoint(
            gpu,
            &forward,
            &Seed::default(),
            given.options,
            &mut bars,
            lent.host,
            lent.scratch,
        )?;
        drop(stage);

        let _stage = scope!(info, "inactive multipliers");
        let inputs = built.inputs();
        let epsilon = diagonal(inputs.canonical, self.f.space.counts.act);
        let terms = FockTerms {
            epsilon: &epsilon,
            seed: Some(FockSeed {
                fock: inputs.fock,
                bar: part(&self.fock, 0, mm),
            }),
            column,
            weighted: false,
        };
        let b = BRead::Lent(BMo::Device(given.b));
        let inactive = (self.downstream).inactive(held, point, b, &terms, sums, inactive)?;
        Ok(State {
            solution,
            reversed,
            epsilon,
            inactive,
        })
    }
}

/// `point` at root `root` of it alone, at weight 1.
fn of_root<'p>(point: &'p Point<'_>, root: usize) -> Point<'p> {
    let dim = point.roots.len() / point.weights.len();
    Point {
        roots: part(&point.roots, root * dim, dim),
        weights: &[1.0],
        energies: &point.energies[root..=root],
        ..*point
    }
}

/// `point` as the functional takes it, over `given`'s B.
fn functionals<'p>(point: &Point<'p>, given: &Given<'p>) -> adjoint::Point<'p> {
    adjoint::Point {
        h: point.h_mo,
        b: given.b,
        vectors: point.roots,
        parity: given.parity,
        alpha: point.strings.0,
        beta: point.strings.1,
    }
}

/// ε over every orbital, `canonical`'s, 0 over the `act` active ones.
fn diagonal(canonical: &Canonical, act: usize) -> Vec<f64> {
    (canonical.e_core.iter().copied())
        .chain(std::iter::repeat_n(0.0, act))
        .chain(canonical.e_virt.iter().copied())
        .collect()
}
