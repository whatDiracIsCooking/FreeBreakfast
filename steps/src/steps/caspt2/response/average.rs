//! What a state average of two roots or more adds to `caspt2_response`:
//! of one root (`docs/caspt2_gradient.md`, "One root of a state average")
//! its frame R_r, and at dynamic weights, of a root or a multistate state,
//! every root's Z-vector (`nevpt2_response`'s `dynamic` module), on tenants
//! of their own ([`Spans`]); and the root's part of the `Output`, or each multistate
//! functional's ([`Average`]).

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapBuf, Layout, Lease, Span};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_mrpt::caspt2::adjoint::XmsEnergy;
use fb_mrpt::nevpt2::adjoint::{BMo, BRead};
use fb_mrpt::nevpt2::lagrangian::Point as At;

use super::files::RECORD;
use super::{Caspt2ResponseReport, Caspt2ResponseStep, coupling};
use crate::bus::{Config, Shared};
use crate::registry::Entry;
use crate::steps::GPU0;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::options::Multistate;
use crate::steps::caspt2::record::rows;
use crate::steps::caspt2::tenants::Over;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::root;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;
use crate::steps::nevpt2::response::dynamic::{self, Active, Ci, Reference, Solve, Weighted};
use crate::steps::nevpt2::response::multipliers;
use crate::steps::nevpt2::response::prelude::Point;

/// The average's tenants of the step's scratch on gpu0.
pub(super) struct Spans {
    /// Of one root R_r, `n_mo²`; a multistate state runs in the average's
    /// own frame.
    frame: Option<Span<f64>>,
    /// At dynamic weights, G's and the roots' Z-vectors'.
    dynamic: Option<dynamic::Spans>,
    /// The core and the active orbitals' counts.
    space: (usize, usize),
}

impl Spans {
    /// After what `device` and `pinned` hold, over the reference `over` and
    /// `count` packed pairs; none at one root.
    ///
    /// # Errors
    /// [`dynamic::Spans::new`]'s.
    pub(super) fn new(
        shared: &Shared,
        device: &mut Layout,
        pinned: &mut Layout,
        over: &Over,
        count: usize,
    ) -> Result<Option<Self>> {
        let (m, roots) = (shared.dims.n_ao, over.roots);
        let space = (over.space.n_core, over.space.n_act);
        if roots < 2 {
            return Ok(None);
        }
        let single = shared.options::<Caspt2Step>().multistate == Multistate::None;
        let frame = single.then(|| device.span(m * m));
        let extents = (roots, over.dim(), count);
        let dynamic = dynamic::Spans::new(shared, (device, pinned), (m, space.1), extents)?;
        Ok(Some(Self {
            frame,
            dynamic,
            space,
        }))
    }

    /// The tenants carved from `scratch`, once for the body, at the
    /// `point`'s active-space integrals.
    pub(super) fn carve<'l, 'i>(
        self,
        scratch: &'l Lease<'_>,
        point: &Point<'i, '_>,
    ) -> Tenants<'l, 'i> {
        let space = Active {
            n_core: self.space.0,
            n_act: self.space.1,
            integrals: (point.e_core, point.into),
        };
        Tenants {
            frame: self.frame.map(|span| scratch.device(GPU0, span)),
            weighted: self.dynamic.map(|spans| (spans.carve(scratch), space)),
        }
    }
}

/// [`Spans`], carved.
pub(super) struct Tenants<'l, 'i> {
    /// Of one root, R_r.
    pub(super) frame: Option<DeviceScratch<'l, f64>>,
    /// At dynamic weights, the roots' solves.
    pub(super) weighted: Option<Weighted<'l, 'i>>,
}

impl Tenants<'_, '_> {
    /// At dynamic weights, every root's orbital gradient and Z-vector at
    /// `at`, `point`'s, to `tolerance`, the solves' true residuals into
    /// `residuals` ([`dynamic::Roots::solve`]).
    ///
    /// # Errors
    /// [`dynamic::Roots::solve`]'s.
    pub(super) fn solve(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        point: &mut Point<'_, '_>,
        tolerance: f64,
        residuals: &mut [f64],
    ) -> Status {
        let Some((roots, space)) = &mut self.weighted else {
            return Ok(());
        };
        let reference = reference(at, point.integrals.1, point.roots.1.1);
        let to = Solve {
            relaxed: &mut point.relaxed,
            diagonal: point.diagonal,
            tolerance,
            start: None,
            dynamic: None,
        };
        roots.solve(held, &reference, *space, to, residuals)
    }
}

/// `at` as `nevpt2_response`'s solves take it, at B over every orbital `b`
/// and the roots' `parity`.
pub(super) fn reference<'p>(
    at: &At<'p>,
    b: Part<'p, f64>,
    parity: Parity,
) -> Reference<'p, 'p, 'p, 'p> {
    Reference {
        manager: at.manager,
        dims: at.dims,
        basis: at.basis,
        c: at.c,
        h: at.h_ao,
        h_mo: at.h_mo,
        b: BRead::Lent(BMo::Device(b)),
        ci: Ci {
            strings: at.strings,
            vectors: at.roots,
            parity,
        },
        weights: at.weights,
        energies: at.energies,
    }
}

/// The `Output`'s part over an average of n roots, as the derivative pass
/// takes it: one root's, or each multistate functional's side by side, the
/// states' and then a coupling's.
pub(super) struct Average {
    /// `[caspt2] multistate`.
    pub(super) form: Multistate,
    /// `[gradient] root`, or `roots`: under a multistate form the states;
    /// empty of a coupling alone.
    pub(super) states: Vec<usize>,
    /// The states and the coupling's functionals with an extra MO adjoint
    /// ([`coupling::functionals`]).
    pub(super) functionals: usize,
    /// The mix over the roots, n a functional: one-hot at the root, at
    /// dynamic weights u with it; of a multistate functional diag V.
    pub(super) mix: HeapBuf<f64>,
    /// ζ's pair matrix, `n²` a functional, ζ_sr at `r + n s` for r < s, 0
    /// elsewhere.
    pub(super) pairs: HeapBuf<f64>,
    /// Θ every pair r < s in lexicographic order, 0 at a pair of equal
    /// weights.
    pub(super) theta: HeapBuf<f64>,
    /// At dynamic weights, each root's Z-vector's true residual; else
    /// empty.
    pub(super) residuals: HeapBuf<f64>,
    /// Of a multistate form H_eff's n eigenvalues, hartree, ascending,
    /// the nuclear repulsion in them; else empty.
    pub(super) eigenvalues: HeapBuf<f64>,
    /// XDW's ζ; none of another form, RMS's among them, whose ζ is ∞.
    pub(super) zeta: Option<f64>,
    /// Of XDW and RMS ω, `n²`, state I's weights in row I; else empty.
    pub(super) omega: HeapBuf<f64>,
}

/// What a record holds of an [`Average`], or the config asks of it.
#[derive(Default, PartialEq)]
pub(super) struct Shape {
    pub(super) form: Multistate,
    pub(super) zeta: Option<f64>,
    pub(super) states: Vec<usize>,
    /// Of one functional the mix's, the pairs' and Θ's lengths, then the
    /// residuals', the eigenvalues' and ω's.
    pub(super) lens: [usize; 6],
}

impl Average {
    /// Of `[casscf] nroots` past one; none at one root.
    pub(super) fn budget(shared: &Shared, budget: &Budget<'_>) -> Option<Self> {
        let casscf = shared.options::<CasscfStep>();
        let n = casscf.nroots;
        let dynamic = casscf.dynamic_weights_beta.map_or(0, |_| n);
        let caspt2 = shared.options::<Caspt2Step>();
        let form = caspt2.multistate;
        let states = gradient_states(&shared.config);
        let k = states.len() + coupling::functionals(&shared.config);
        (n > 1).then(|| Self {
            form,
            states,
            functionals: k,
            mix: budget.heap(k * n),
            pairs: budget.heap(k * n * n),
            theta: budget.heap(k * n * (n - 1) / 2),
            residuals: budget.heap(dynamic),
            eigenvalues: budget.heap(if form == Multistate::None { 0 } else { n }),
            zeta: caspt2.zeta().filter(|zeta| zeta.is_finite()),
            omega: budget.heap(caspt2.zeta().map_or(0, |_| n * n)),
        })
    }

    /// Functional `k`'s elements of `buf`, one entry a functional side by
    /// side.
    pub(super) fn at(&self, buf: &[f64], k: usize) -> std::ops::Range<usize> {
        let one = buf.len() / self.functionals;
        k * one..(k + 1) * one
    }

    /// Functional `k`'s Lagrangian's `mix`, ζ (every pair) and Θ (the rotating
    /// pairs') at the roots' `weights`; the largest |ζ| back.
    pub(super) fn set(
        &mut self,
        k: usize,
        mix: &[f64],
        weights: &[f64],
        zeta: &[f64],
        theta: &[f64],
    ) -> f64 {
        let (at, pairs, rotated) = (
            self.at(&self.mix, k),
            self.at(&self.pairs, k),
            self.at(&self.theta, k),
        );
        self.mix[at].copy_from_slice(mix);
        multipliers(
            weights,
            zeta,
            theta,
            (&mut self.pairs[pairs], &mut self.theta[rotated]),
        );
        max_abs(zeta)
    }

    /// `energy`'s eigenvalues over the nuclear repulsion `e_nuc`, and the
    /// forward's `omega`, XMS's empty.
    pub(super) fn set_forward(&mut self, energy: &XmsEnergy, omega: &[f64], e_nuc: f64) {
        self.omega.copy_from_slice(omega);
        for (to, e) in self.eigenvalues.iter_mut().zip(&energy.heff.energies) {
            *to = e + e_nuc;
        }
    }

    /// Refuses a record of `got` where the config asks for `want`'s part.
    ///
    /// # Errors
    /// `InvalidConfig` naming the step's table and the file where they are
    /// of another form or ζ, of other states, of another count of roots or
    /// at the other kind of weights.
    pub(super) fn check(got: &Shape, want: Option<&Self>) -> Status {
        let alone = || Shape {
            states: Vec::from([0]),
            ..Shape::default()
        };
        let want = want.map_or_else(alone, |a| {
            let one = |buf: &[f64]| buf.len() / a.functionals;
            Shape {
                form: a.form,
                zeta: a.zeta,
                states: a.states.clone(),
                lens: [
                    one(&a.mix),
                    one(&a.pairs),
                    one(&a.theta),
                    a.residuals.len(),
                    a.eigenvalues.len(),
                    a.omega.len(),
                ],
            }
        });
        if *got == want {
            return Ok(());
        }
        let of = |s: &Shape| {
            let form = serde_json::to_value(s.form).unwrap_or_default();
            let zeta = (s.zeta).map_or(String::new(), |zeta| format!(", zeta = {zeta}"));
            match s.lens[0] {
                0 => "the one root".to_owned(),
                n => format!(
                    "root {:?} of {n} at multistate = {form}{zeta}, {} of them with a Z-vector of \
                     its own",
                    s.states, s.lens[3]
                ),
            }
        };
        Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is of {}, not the config's {} ([gradient] root, roots, \
             [caspt2] multistate, zeta, [casscf] nroots, dynamic_weights_beta)",
            Caspt2ResponseStep::TABLE,
            of(got),
            of(&want)
        )))
    }

    /// Functional `k`'s mix, pairs and Θ, and the average's residuals,
    /// eigenvalues and ω, `slabs`, read back at the lengths
    /// [`Self::check`] holds.
    pub(super) fn read_back(&mut self, k: usize, slabs: [&[f64]; 6]) {
        let whole = |buf: &[f64]| 0..buf.len();
        let ranges = [
            self.at(&self.mix, k),
            self.at(&self.pairs, k),
            self.at(&self.theta, k),
            whole(&self.residuals),
            whole(&self.eigenvalues),
            whole(&self.omega),
        ];
        let bufs = [
            &mut self.mix,
            &mut self.pairs,
            &mut self.theta,
            &mut self.residuals,
            &mut self.eigenvalues,
            &mut self.omega,
        ];
        for ((to, at), from) in bufs.into_iter().zip(ranges).zip(slabs) {
            to[at].copy_from_slice(from);
        }
    }

    /// State `k`'s line of it, beside its `report`.
    pub(super) fn line(&self, k: usize, report: &Caspt2ResponseReport) -> String {
        let state = self.states[k];
        let what = match self.form {
            Multistate::None => format!("root {state} of {}", self.mix.len()),
            _ => format!(
                "state {state} of {:?}, their least gap {:.3e}, max |τ| {:.1e}",
                &self.eigenvalues[..],
                report.heff_gap.unwrap_or(f64::INFINITY),
                report.tau.unwrap_or(0.0)
            ),
        };
        format!(
            "caspt2_response: {what}: max |ζ| {:.3e}, the least root gap {:.3e}, the mix {:?}{}{}",
            report.max_zeta.unwrap_or(0.0),
            report.root_gap.unwrap_or(f64::INFINITY),
            &self.mix[self.at(&self.mix, k)],
            match self.residuals.is_empty() {
                true => String::new(),
                false => format!(", the roots' Z-vectors at {:?}", &self.residuals[..]),
            },
            match self.omega.is_empty() {
                true => String::new(),
                false => format!(", ω {:?}", rows(&self.omega)),
            }
        )
    }
}

/// The states whose Lagrangians the step solves, in order: `[gradient]
/// roots`, or the one `root`; none of a coupling alone.
pub(super) fn gradient_states(config: &Config) -> Vec<usize> {
    let roots = &config.options::<Gradient<Scf>>().roots;
    match coupling::pair_states(config).is_some() && !config.written::<Gradient<Scf>>() {
        true => Vec::new(),
        false => (roots.clone()).unwrap_or_else(|| Vec::from([root(config)])),
    }
}

/// The smallest gap between two roots of `energies`, hartree.
pub(super) fn root_gap(energies: &[f64]) -> f64 {
    (energies.iter().enumerate())
        .flat_map(|(r, a)| energies[..r].iter().map(move |b| (a - b).abs()))
        .fold(f64::INFINITY, f64::min)
}
