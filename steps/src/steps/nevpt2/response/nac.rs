//! `nevpt2_response`'s QD coupling (`docs/nevpt2_gradient.md`, "The
//! coupling"): [`solve`], the Z-vectors of a pair of QD states, h_PQ's
//! (the QD Lagrangian at W^PQ, with dynamic weights its q and u) and
//! d^CAS's and d^PT2's ([`fb_mcscf::nac::Tenants::combination`], D^PT2 the
//! latter's density, with dynamic weights each moved by its own u), or with
//! `[nac] pieces = false` one, h_PQ's folded with their sum's right-hand
//! side, under either perturber space; and its scratch ([`Spans`]). Its
//! part of the `Output` and its record are `coupling`'s.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::lagrangian::Tenants;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;

use super::dynamic::{Active, Weighted};
use super::output::Nevpt2ResponseOutput;
use super::qd::{Reported, set};
use super::walks::Elements;
use crate::bus::Config;
use crate::steps::GPU0;
use crate::steps::densities::{Nevpt2, Scf};
use crate::steps::gradient::sum::Gradient;
use crate::steps::nac::Nac;
use crate::steps::nevpt2::Nevpt2Step;

mod combinations;
mod numerator;
mod stages;

pub(in crate::steps) use combinations::Combinations;
pub(in crate::steps::nevpt2) use numerator::{LambdaEnd, Numerator, Pq, numerator};
use stages::{Coupled, Solved};

pub(in crate::steps::nevpt2) use super::qd::roles::{Ci, Ends, Reference, Solve, Walk};

/// QD states `[nac] states`, bra and ket, where the config asks for the
/// QD-NEVPT2 coupling: `[nac]` beside `[nevpt2] quasi_degenerate`.
pub(crate) fn states(config: &Config) -> Option<(usize, usize)> {
    let qd = config.written::<Nevpt2Step>() && config.options::<Nevpt2Step>().quasi_degenerate;
    let states = config.options::<Nac<Nevpt2>>().states;
    (states.filter(|_| qd && config.written::<Nac<Nevpt2>>())).map(|[p, q]| (p, q))
}

/// Whether `nevpt2_response` solves a state's Lagrangian, the one root's
/// or QD state K's: with no coupling, or with `[gradient]` beside one, the
/// one step then solving both, the state's first
/// (`docs/nevpt2_gradient.md`, "Steps").
pub(crate) fn solves_state(config: &Config) -> bool {
    states(config).is_none() || config.written::<Gradient<Scf>>()
}

/// The seeds E\[W\] is walked backwards over at once over `roots` roots: two
/// beside a state's solve, the state's and h_PQ's (`qd::solve`), else (and
/// under the uniform space, whose walk takes one) one.
pub(super) fn seeds(config: &Config, roots: usize) -> usize {
    let uniform = !config
        .options::<Nevpt2Step>()
        .perturbers
        .is_state_specific();
    1 + usize::from(roots > 1 && !uniform && states(config).is_some() && solves_state(config))
}

/// The coupling's tenants of the step's scratch on gpu0: the combination's,
/// each piece's basis-motion matrix, D^PT2 and a host end, which the step
/// takes and carves itself (beside a state's solve the state's adjoint
/// comes down through it first).
pub(in crate::steps) struct Spans {
    combination: fb_mcscf::nac::Spans,
    motion: [Span<f64>; 2],
    d_pt2: Span<f64>,
    pub(in crate::steps) end: Option<Span<f64>>,
}

impl Spans {
    /// At `n` orbitals and AOs, `n_core` and `n_act`, `roots` roots of CI
    /// vectors `dim` long and `count` packed pairs.
    ///
    /// # Errors
    /// [`fb_mcscf::nac::Spans::new`]'s.
    pub(in crate::steps) fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (n, nc, a): (usize, usize, usize),
        (roots, dim, count): (usize, usize, usize),
    ) -> Result<Self> {
        let combination = fb_mcscf::nac::Spans::new(device, pinned, (n, n, nc, a), (roots, dim))?;
        Ok(Self {
            combination,
            motion: [(); 2].map(|()| device.span(n * n)),
            d_pt2: device.span(n * n),
            end: Some(pinned.span((n * n).max(count).max(roots * dim))),
        })
    }

    /// The combinations' tenants carved from `scratch`, D^PT2's unwritten,
    /// over the point's active `space`, `count` packed pairs, CI multipliers
    /// `rows` long and `m` orbitals.
    pub(in crate::steps) fn carve<'t, 'o>(
        self,
        scratch: &'t Lease<'_>,
        space: Active<'o>,
        count: usize,
        rows: usize,
        m: usize,
    ) -> Combinations<'t, 'o> {
        Combinations {
            tenants: self.combination.carve(scratch),
            motion: self.motion.map(|span| scratch.device(GPU0, span)),
            d_pt2: scratch.device(GPU0, self.d_pt2),
            space: (space.n_core, space.n_act),
            e_core: space.integrals,
            count,
            rows,
            m,
        }
    }
}

/// A coupling's solves among the step's: the coupling's tenants, the QD
/// point they are taken at, and the step's ends they write.
pub(super) struct Pairing<'s, 'p, 'l> {
    /// The coupling's tenants of the step's scratch, and the lease.
    pub(super) spans: Spans,
    pub(super) scratch: &'s Lease<'s>,
    /// The core and active counts.
    pub(super) space: (usize, usize),
    /// E_core and the manager's active-space integrals.
    pub(super) e_core: (f64, &'s ActiveSpaceInto<'s>),
    /// The functional, the uniform perturber space's walk's.
    pub(super) f: &'s Functional,
    /// `[nac] mult_ediff`.
    pub(super) mult_ediff: bool,
    /// With dynamic weights, the roots and the point's space.
    pub(super) dynamic: &'s mut Option<Weighted<'l, 'p>>,
    /// E\[W\]'s elements and H_eff's eigenpairs (`qd::spectrum`'s).
    pub(super) spectrum: &'s (Elements, Vec<f64>, Vec<f64>),
    /// Whether a state's solve came first, and took the roots' solve.
    pub(super) solves_state: bool,
    /// h_PQ's answer of E\[W\] backwards over both seeds (`qd::solve`'s).
    pub(super) walked: Option<QdAdjoint<()>>,
    /// h_PQ's h̄ and X, on gpu0, for the caller to keep.
    pub(super) h_bar: &'s mut DeviceScratch<'l, f64>,
    pub(super) x: &'s mut DeviceScratch<'l, f64>,
    /// h_PQ's multipliers' host ends.
    pub(super) z_o: &'s mut [f64],
    pub(super) z_c: &'s mut [f64],
    /// The host end the pieces' basis-motion matrices come down through.
    pub(super) end: PinnedScratch<'s, f64>,
}

/// QD states P and Q's Z-vectors into `out` (`docs/nevpt2_gradient.md`,
/// "The coupling", "Steps") at the `reference` and the QD point's spectrum
/// (`qd::spectrum`'s, which the caller runs once and a state's solve
/// shares), the roots' solve here and each stage after it
/// [`stages::solves`]'. First the pair ([`pair`](fb_mrpt::nevpt2::nac::pair))
/// and D^PT2 at T^PQ ([`super::uniform::density`] over `own`'s functional).
/// Then h_PQ's Z-vector by [`numerator()`] at the coupling's pair (each in
/// `out`'s perturber space), its Z and z into `own`'s host ends, its z^c, Λ,
/// mix, ζ's pair matrix and Θ into the coupling's
/// [`HPq`](super::coupling::HPq) (h̄ and X into `own`'s, for the caller to
/// keep there), its Φ, z^c's largest, the smallest inactive gap and the
/// gate's blocks into the coupling's report, and of a coupling alone (no
/// state's solve first) the step's report and the QD state's spectrum by
/// [`set`].
///
/// With `[nac] pieces`, d^CAS's combination at T^PQ and d^PT2's at T = 0
/// and D^X = D^PT2 are then solved, each at `fb_mcscf::nac::tolerance` of
/// the root gap, into the coupling's own, with dynamic weights each
/// moved by its own u ([`Roots::correct`](super::dynamic::Roots::correct)).
/// Without, their sum's right-hand side, the one combination at T^PQ and
/// D^X = D^PT2 ([`fb_mcscf::nac::Tenants::combination_rhs`]), comes first
/// and joins h_PQ's at E_Q − E_P, one solve at the tighter of the two
/// tolerances (the fold): its multipliers, Θ and u are h_PQ's, the pieces'
/// zeros, h_PQ's gate is skipped, and the sum's P joins ζ's pair matrix at
/// E_Q − E_P (`Nac<Nevpt2>`'s combine divides the pass by it), P and the
/// basis motion d^CAS's place's. With dynamic weights the roots' G and
/// Z-vectors come first, unless a state's solve took them
/// ([`Roots::solve`](super::dynamic::Roots::solve)), and h_PQ's q and u
/// are its Lagrangian's. With a walked answer, h_PQ's of E\[W\] backwards
/// over both seeds, h_PQ's Lagrangian is its rest alone
/// ([`numerator::seeded`]), its h̄ in the Lagrangian's tenants; h_PQ's
/// solve is `to`'s, from its start.
///
/// # Errors
/// [`numerator()`]'s, the walk's, the root gap's, the
/// combinations' and the dynamic weights'; a copy's or a read's failure.
pub(super) fn solve<'a: 'r, 'r, 'l>(
    out: &mut Nevpt2ResponseOutput,
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    reference: Reference<'_, 'r, 'r, 'a>,
    walk: Walk<'_, 'l>,
    mut to: Solve<'_, '_, '_>,
    own: Pairing<'_, '_, 'l>,
) -> Status {
    let (solves_state, dynamic) = (own.solves_state, own.dynamic);
    let Nevpt2ResponseOutput {
        qd: Some(_),
        coupling: Some(k),
        residuals,
        ..
    } = out
    else {
        return Err(Error::config(
            "nevpt2_response: a coupling's solve without the QD state's or the coupling's part",
        ));
    };
    let (weights, energies) = (reference.weights, reference.energies);
    if let Some((roots, space)) = dynamic.as_mut().filter(|_| !solves_state) {
        roots.solve(held, &reference, *space, to.reborrow(), residuals)?;
    }
    let (elements, eigenvalues, eigenvectors) = own.spectrum;
    let coupled = Coupled {
        spans: own.spans,
        scratch: own.scratch,
        space: own.space,
        e_core: own.e_core,
        uniform: walk.uniform.then_some(own.f),
        roots: dynamic.as_mut().map(|(roots, _)| roots),
        eigenvalues,
        eigenvectors,
        mult_ediff: own.mult_ediff,
        walked: own.walked,
        h_bar: own.h_bar,
        x: own.x,
        z_o: own.z_o,
        z_c: own.z_c,
        end: own.end,
    };
    let solved = stages::solves(k, lagrange, held, reference, walk, to, coupled)?;
    let Solved { got, zeta, pq } = solved;
    // Beside a state's solve the step's report is the state's.
    if !solves_state {
        let of = Reported {
            w: &pq.w,
            weights,
            energies,
            zeta: &zeta,
            eigenvalues,
            eigenvectors,
            heff_gap: pq.heff_gap,
            elements,
        };
        set(out, 0, &got, &of);
    }
    Ok(())
}
