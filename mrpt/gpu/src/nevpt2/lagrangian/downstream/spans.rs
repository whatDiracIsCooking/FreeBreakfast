//! Lays out the downstream's tenants in the caller's step scratch and
//! carves them for one body.
//!
//! [`Spans::downstream`] is the whole layout of a functional whose adjoint
//! is the caller's own; NEVPT2's layouts lay the same tenants with their
//! builders' among them, by [`Spans::laid`]. It holds y, A, z^c, 𝒲, the
//! packed A, one scratch the caller's adjoint, the orbital source, Φ's
//! adjoint and the gate's Fock builds reuse in turn, Φ's own sigma tables
//! (H̃ holds the caller's two), the block solve's tenants at one column,
//! and a host end. H̃ and its tenants are the caller's, built at the roots'
//! RDMs as `casscf_response` builds them.
//!
//! **The gate is off** in a layout laid without it ([`Shape::gate`],
//! `[<method>_response] symmetry_gate`): no block is checked, each
//! Lagrangian reports six zeros, [`Tenants::gate`] returns them at once,
//! and the carve warns once. The layout then plans none of the gate's own
//! tenants: of the QD layout it keeps those ρ's orbital gradient shares,
//! the RDM sums and a Fock build.

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_integrals::df_eri::ActiveSpaceScratch;
use fb_mcscf::coupled;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::BlockSpans;

use super::super::gate::{GateKind, GateSpans, fock_at_len};
use super::super::{GPU0, Shape};
use super::Tenants;
use crate::functional::Functional;
use crate::zc;

/// The downstream's tenants of the caller's scratch: the layout
/// `mem_budget` declares and the body carves ([`Spans::carve`]).
pub struct Spans {
    /// The method its messages name ([`Shape::method`]).
    method: &'static str,
    f: Functional,
    roots: usize,
    seeds: usize,
    dim: usize,
    count: usize,
    /// The roots' overlaps M = Cᵀ ȳ, the QD layout's alone.
    overlaps: Option<Span<f64>>,
    y: Span<f64>,
    a: Span<f64>,
    z: Span<f64>,
    w_act: Span<f64>,
    packed: Span<f64>,
    scratch: Span<f64>,
    /// What `scratch` is the most of beside the caller's adjoint: the
    /// orbital source's, z^c's and the gate's Fock builds'.
    pub(in super::super) users: [usize; 3],
    sigma: SigmaSpans,
    block: BlockSpans,
    /// The coupled solve's tenants at one column and diag(H₀)'s on gpu0,
    /// [`Switches::coupled`]'s.
    coupled: Option<(coupled::Spans, Span<f64>)>,
    host: Span<f64>,
    work: Span<f64>,
    /// Whether the gate is checked ([`Shape::gate`]).
    gated: bool,
    /// The gate's tenants; none of a single state's layout without it.
    gate: Option<GateSpans>,
}

/// What [`Spans::laid`] lays past a [`Shape`]: a layout's switches.
pub(in super::super) struct Switches {
    /// The QD tenants.
    pub(in super::super) qd: bool,
    /// The seeds, a ȳ each.
    pub(in super::super) seeds: usize,
    /// The coupled solve's, with `qd`.
    pub(in super::super) coupled: bool,
    /// Whether the gate's active-space scratch is the caller's, lent at the
    /// carve, and none laid here.
    pub(in super::super) lent: bool,
}

impl Spans {
    /// The tenants of the downstream alone ([`Tenants::inactive`],
    /// [`Tenants::respond`]) after what `device` and `pinned` already hold:
    /// the QD layout's at `shape`'s roots. The one scratch and the host end
    /// hold at least `shape`'s adjoint's doubles ([`Tenants::lend`]).
    /// Of `f` the orbitals' counts and the tile cap are read.
    ///
    /// # Errors
    /// `InvalidConfig` for orbitals the pairs refuse; the sigma's layout's.
    pub fn downstream(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        shape: &Shape<'_>,
    ) -> Result<Self> {
        let switches = Switches {
            qd: true,
            seeds: 1,
            coupled: false,
            lent: false,
        };
        let (spans, (), ()) = Self::laid(device, pinned, f, shape, &switches, |_| (), |_| ())?;
        Ok(spans)
    }

    /// The downstream's tenants at `shape` and `switches`, with the caller's own
    /// device spans among them: `first`'s before ȳ and `second`'s before
    /// the one scratch, each answer handed back.
    ///
    /// # Errors
    /// [`Self::downstream`]'s.
    pub(in super::super) fn laid<B, H>(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        shape: &Shape<'_>,
        switches: &Switches,
        first: impl FnOnce(&mut Layout) -> B,
        second: impl FnOnce(&mut Layout) -> H,
    ) -> Result<(Self, B, H)> {
        let Shape {
            method,
            alpha,
            beta,
            dims,
            roots,
            adjoint,
            gate,
        } = *shape;
        let Switches {
            qd,
            seeds,
            coupled,
            lent,
        } = *switches;
        let n_ao = dims.n_ao;
        let (m, act) = (f.n_mo(), f.counts.act);
        let dim = alpha.count() * beta.count();
        let count = Pairs::new(m, f.frozen + f.counts.core, act)?.count();
        let sigma = SigmaSpans::new(device, alpha, beta)?;
        let (sd, sp) = f.source_scratch(n_ao);
        let (zd, zp, zw) = zc::adjoint_batched_scratch(f, roots, &sigma);
        // Φ's host work, then the right-hand sides b_o and b_c, and of the
        // QD layout b_Θ and τ.
        let pairs = usize::from(qd) * (roots * roots.saturating_sub(1) / 2);
        let work = zw.max(count + roots * dim + 2 * pairs);
        let gd = usize::from(gate || qd) * fock_at_len(f, n_ao);
        let scratch = adjoint.0.max(sd).max(zd).max(gd);
        let host = [adjoint.1, sp, zp, m * m, roots * dim, count, roots * roots]
            .into_iter()
            .max()
            .unwrap_or(1);
        let before = first(device);
        let y = device.span(seeds * roots * dim);
        let a = device.span(m * m);
        let z = device.span(m * m);
        let w_act = device.span(act * act);
        let packed = device.span(count);
        let between = second(device);
        let spans = Self {
            method,
            f: *f,
            roots,
            seeds,
            dim,
            count,
            y,
            a,
            z,
            w_act,
            packed,
            scratch: device.span(scratch),
            users: [sd, zd, gd],
            sigma,
            block: BlockSpans::new(device, pinned, (count, roots, dim), 1),
            coupled: (coupled && qd).then(|| {
                (
                    coupled::Spans::new(device, pinned, (count, roots, dim), 1),
                    device.span(dim),
                )
            }),
            host: pinned.span(host),
            work: pinned.span(work),
            gated: gate,
            gate: (gate || qd).then(|| {
                GateSpans::new(
                    device,
                    pinned,
                    f,
                    dims,
                    dim,
                    count,
                    &GateKind {
                        qd: qd.then_some(roots),
                        gate,
                        lent,
                    },
                )
            }),
            overlaps: qd.then(|| device.span(roots * roots)),
        };
        Ok((spans, before, between))
    }

    /// The tenants carved from `scratch` on gpu0, once for the body; with
    /// the gate off, one `warn` line saying so.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        self.carved(scratch, None)
    }

    /// [`Self::carve`]'s, the gate's active-space scratch `lent` where the
    /// layout lays none ([`Switches::lent`]).
    pub(in super::super) fn carved<'a>(
        self,
        scratch: &'a Lease<'_>,
        lent: Option<ActiveSpaceScratch<DeviceScratch<'a, f64>>>,
    ) -> Tenants<'a> {
        if !self.gated {
            log::warn!(
                "{0} Lagrangian: the symmetry gate is off ([{0}_response] symmetry_gate = false): \
                 X^L's symmetry is not checked",
                self.method
            );
        }
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            method: self.method,
            f: self.f,
            roots: self.roots,
            seeds: self.seeds,
            dim: self.dim,
            count: self.count,
            overlaps: self.overlaps.map(dev),
            y: dev(self.y),
            a: dev(self.a),
            z: dev(self.z),
            w_act: dev(self.w_act),
            packed: dev(self.packed),
            scratch: dev(self.scratch),
            sigma: self.sigma.carve(scratch, GPU0),
            block: self.block.carve(scratch),
            coupled: (self.coupled).map(|(spans, d)| (spans.carve(scratch), dev(d))),
            host: Some(scratch.pinned(GPU0, self.host)),
            work: scratch.pinned(GPU0, self.work),
            gated: self.gated,
            folded: false,
            gate: self.gate.map(|g| g.carve(scratch, lent)),
            without_q_and_u: false,
        }
    }
}
