//! What a state average of two roots or more adds to `caspt2_response`
//! (`docs/caspt2_gradient.md`, "One root of a state average"): the root's
//! frame R_r and, at dynamic weights, every root's Z-vector
//! (`nevpt2_response`'s `dynamic` module) on tenants of their own
//! ([`Spans`]), and the root's part of the `Output` ([`Average`]).

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapBuf, Layout, Lease, Span};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_mrpt::nevpt2::adjoint::{BMo, BRead};
use fb_mrpt::nevpt2::lagrangian::Point as At;

use super::files::RECORD;
use super::{Caspt2ResponseReport, Caspt2ResponseStep};
use crate::bus::Shared;
use crate::registry::Entry;
use crate::steps::GPU0;
use crate::steps::caspt2::tenants::Over;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::root;
use crate::steps::nevpt2::response::dynamic::{self, Active, Ci, Reference, Solve, Weighted};
use crate::steps::nevpt2::response::multipliers;
use crate::steps::nevpt2::response::prelude::Point;

/// The average's tenants of the step's scratch on gpu0.
pub(super) struct Spans {
    /// R_r, `n_mo²`.
    frame: Span<f64>,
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
        let frame = device.span(m * m);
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
            frame: scratch.device(GPU0, self.frame),
            weighted: self.dynamic.map(|spans| (spans.carve(scratch), space)),
        }
    }
}

/// [`Spans`], carved.
pub(super) struct Tenants<'l, 'i> {
    pub(super) frame: DeviceScratch<'l, f64>,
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
        let b: Part<'_, f64> = point.integrals.1;
        let reference = Reference {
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
                parity: point.roots.1.1,
            },
            weights: at.weights,
            energies: at.energies,
        };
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

/// The `Output`'s part of a root of an average of n, as the derivative
/// pass takes it.
pub(super) struct Average {
    /// `[gradient] root`.
    pub(super) root: usize,
    /// The mix over the roots: one-hot at the root, at dynamic weights u
    /// with it.
    pub(super) mix: HeapBuf<f64>,
    /// ζ's pair matrix, `n²`, ζ_sr at `r + n s` for r < s, 0 elsewhere.
    pub(super) pairs: HeapBuf<f64>,
    /// Θ every pair r < s in lexicographic order, 0 at a pair of equal
    /// weights.
    pub(super) theta: HeapBuf<f64>,
    /// At dynamic weights, each root's Z-vector's true residual; else
    /// empty.
    pub(super) residuals: HeapBuf<f64>,
}

impl Average {
    /// Of `[casscf] nroots` past one; none at one root.
    pub(super) fn budget(shared: &Shared, budget: &Budget<'_>) -> Option<Self> {
        let casscf = shared.options::<CasscfStep>();
        let n = casscf.nroots;
        let dynamic = casscf.dynamic_weights_beta.map_or(0, |_| n);
        (n > 1).then(|| Self {
            root: root(&shared.config),
            mix: budget.heap(n),
            pairs: budget.heap(n * n),
            theta: budget.heap(n * (n - 1) / 2),
            residuals: budget.heap(dynamic),
        })
    }

    /// The Lagrangian's `mix`, ζ (every pair) and Θ (the rotating pairs')
    /// at the roots' `weights`; the largest |ζ| back.
    pub(super) fn set(&mut self, mix: &[f64], weights: &[f64], zeta: &[f64], theta: &[f64]) -> f64 {
        self.mix.copy_from_slice(mix);
        multipliers(
            weights,
            zeta,
            theta,
            (&mut self.pairs[..], &mut self.theta[..]),
        );
        max_abs(zeta)
    }

    /// `caspt2_response.json`'s `root` and its mix, pairs, Θ and residuals,
    /// `slabs`, read back `into` the `Output`'s part.
    ///
    /// # Errors
    /// `InvalidConfig` naming the step's table and the file where they are
    /// another root's, of another count of roots or at the other kind of
    /// weights.
    pub(super) fn read_back(
        into: Option<&mut Self>,
        root: Option<usize>,
        slabs: [&Vec<f64>; 4],
    ) -> Status {
        let got = (root, slabs.map(Vec::len));
        let want = into.as_ref().map_or((None, [0; 4]), |a| {
            let lens = [&a.mix, &a.pairs, &a.theta, &a.residuals].map(|buf| buf.len());
            (Some(a.root), lens)
        });
        if got != want {
            let of = |(root, lens): (Option<usize>, [usize; 4])| match root {
                Some(root) => format!(
                    "root {root} of {}, {} of them with a Z-vector of its own",
                    lens[0], lens[3]
                ),
                None => "the one root".to_owned(),
            };
            return Err(Error::config(format!(
                "[{}] load = true: '{RECORD}' is of {}, not the config's {} ([gradient] root, \
                 [casscf] nroots, dynamic_weights_beta)",
                Caspt2ResponseStep::TABLE,
                of(got),
                of(want)
            )));
        }
        if let Some(a) = into {
            let bufs = [&mut a.mix, &mut a.pairs, &mut a.theta, &mut a.residuals];
            for (to, from) in bufs.into_iter().zip(slabs) {
                to.copy_from_slice(from);
            }
        }
        Ok(())
    }

    /// The step's line of it, beside its `report`.
    pub(super) fn line(&self, report: &Caspt2ResponseReport) -> String {
        let (zeta, gap) = (report.max_zeta, report.root_gap);
        format!(
            "caspt2_response: root {} of {}: max |ζ| {:.3e}, the least root gap {:.3e}, the mix \
             {:?}{}",
            self.root,
            self.mix.len(),
            zeta.unwrap_or(0.0),
            gap.unwrap_or(f64::INFINITY),
            &self.mix[..],
            match self.residuals.is_empty() {
                true => String::new(),
                false => format!(", the roots' Z-vectors at {:?}", &self.residuals[..]),
            }
        )
    }
}

/// The smallest gap between two roots of `energies`, hartree.
pub(super) fn root_gap(energies: &[f64]) -> f64 {
    (energies.iter().enumerate())
        .flat_map(|(r, a)| energies[..r].iter().map(move |b| (a - b).abs()))
        .fold(f64::INFINITY, f64::min)
}
