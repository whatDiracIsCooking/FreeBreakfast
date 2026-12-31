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
//! onto one root's ȳ of the tenants; step 3 is the CASSCF's. The point is
//! the CASSCF's in its canonical orbitals, where the two frames are one.
//!
//! The arrays, f̄ and the eigensolves' flags are this module's tenants, the
//! rest [`Spans::downstream`](nevpt2::lagrangian::Spans::downstream)'s, whose
//! scratch and host end step 1 borrows.

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::strings::StringSet;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriDims;

use super::adjoint::{
    self, Ends, EnergyBars, Forward, Functional, Reversed, Seed, energy, energy_adjoint,
};
use super::{Options, Solution};
use crate::nevpt2;
use crate::nevpt2::adjoint::{BMo, BRead, TILE_BYTES};
use crate::nevpt2::lagrangian::{
    Adjoints, CasPart, FockSeed, FockTerms, Inactive, PairRule, Point, Responded, Response, Solved,
    Tenants as Downstream,
};

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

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
    /// Whether the symmetry gate runs.
    pub gate: bool,
}

/// The Lagrangian's tenants, laid out from the counts.
pub struct Spans {
    f: Functional,
    downstream: nevpt2::lagrangian::Spans,
    arrays: Span<f64>,
    fock: Span<f64>,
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
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let dim = shape.alpha.count() * shape.beta.count();
        let forward = f.energy_scratch(dim, shape.width, lwork)?;
        let back = f.energy_adjoint_scratch(dim, shape.width)?;
        let orbitals = nevpt2::adjoint::Functional {
            counts: f.space.counts,
            frozen: f.space.frozen,
            electrons: shape.alpha.n_electrons() + shape.beta.n_electrons(),
            tile_bytes: TILE_BYTES,
        };
        let downstream = nevpt2::lagrangian::Shape {
            method: "caspt2",
            alpha: shape.alpha,
            beta: shape.beta,
            dims: shape.dims,
            roots: shape.roots,
            adjoint: (forward.0.max(back.0), forward.1.max(back.1)),
            gate: shape.gate,
        };
        Ok(Self {
            f: *f,
            downstream: nevpt2::lagrangian::Spans::downstream(
                device,
                pinned,
                &orbitals,
                &downstream,
            )?,
            arrays: device.span(f.arrays_len()),
            fock: device.span(f.space.n_mo().pow(2)),
            info: device.span(1),
            host_info: pinned.span(1),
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
    info: DeviceScratch<'a, i32>,
    host_info: Option<PinnedScratch<'a, i32>>,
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

/// What [`Tenants::lagrangian`] returns beside the sums and the
/// multipliers it leaves.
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

impl Tenants<'_> {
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
        {
            let stream = held.gpu(GPU0).stream();
            stream.zero(sums.h_bar)?;
            stream.zero(sums.lambda)?;
            stream.zero(&mut self.downstream.lend().y)?;
        }
        let state = self.state(held, point, given, 0, sums, solved.inactive)?;
        let cas = CasPart {
            v: &[1.0],
            omega: 1.0,
            pairs: PairRule::Divided,
            p: &state.inactive.p,
            column: 0,
        };
        let responded = (self.downstream).respond(held, point, &cas, response, sums, solved)?;
        Ok(Lagrangian {
            solution: state.solution,
            reversed: state.reversed,
            epsilon: state.epsilon,
            inactive: state.inactive,
            responded,
        })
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
        let at = adjoint::Point {
            h: point.h_mo,
            b: given.b,
            vectors: point.roots,
            parity: given.parity,
            alpha: point.strings.0,
            beta: point.strings.1,
        };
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
        let canonical = inputs.canonical;
        let active = std::iter::repeat_n(0.0, self.f.space.counts.act);
        let epsilon: Vec<f64> = (canonical.e_core.iter().copied())
            .chain(active)
            .chain(canonical.e_virt.iter().copied())
            .collect();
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
