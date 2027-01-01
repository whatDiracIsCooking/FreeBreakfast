//! Lays out the Lagrangian's tenants in the caller's step scratch, resident,
//! QD or streamed, and carves them for one body.
//!
//! **Its scratch is the caller's step scratch**: laid out by [`Spans::new`]
//! (B whole on gpu0 or on its host end) or [`Spans::streamed`] (B on its
//! host end, B_cv, B_vc and B_cc never on gpu0, the rows forms') in
//! `mem_budget` and carved once a body ([`Spans::carve`]). It holds the
//! builders' arrays and their bars, y, A, z^c, 𝒲, the packed A, one
//! scratch the walk, the orbital source, Φ's adjoint and the gate's Fock
//! builds reuse in turn, Φ's
//! own sigma tables (H̃ holds the caller's two), the block solve's tenants
//! at one column, and a host end. H̃ and its tenants are the caller's, built
//! at the root's RDMs as `casscf_response` builds them.
//!
//! **The gate is off** in a layout laid without it ([`Spans::streamed`]'s
//! `gate`, `[nevpt2_response] symmetry_gate`): no block is checked, each
//! Lagrangian reports six zeros, [`Tenants::gate`] returns them at once,
//! and [`Spans::carve`] warns once. The layout then plans none of the
//! gate's own tenants: of the QD layout it keeps those ρ's orbital
//! gradient shares, the RDM sums and a Fock build.

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims};
use fb_mcscf::coupled;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::BlockSpans;

use super::gate::{GateSpans, fock_at_len};
use super::{GPU0, Shape, Stage, Tenants};
use crate::functional::Functional;
use crate::nevpt2::qd_adjoint;
use crate::zc;

/// The Lagrangian's tenants of the caller's scratch: the one layout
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
    arrays: Span<f64>,
    bars: Span<f64>,
    y: Span<f64>,
    a: Span<f64>,
    z: Span<f64>,
    w_act: Span<f64>,
    packed: Span<f64>,
    /// The second seed's h̄ until its rest, [`Spans::streamed`]' at two.
    h_held: Option<Span<f64>>,
    scratch: Span<f64>,
    /// What `scratch` is the most of, [`Spans::parts`]' last five.
    users: [usize; 5],
    sigma: SigmaSpans,
    block: BlockSpans,
    /// The coupled solve's tenants at one column and diag(H₀)'s on gpu0,
    /// [`Spans::qd`]'s and [`Spans::streamed`]'s with `coupled`.
    coupled: Option<(coupled::Spans, Span<f64>)>,
    host: Span<f64>,
    work: Span<f64>,
    /// Whether the gate is checked ([`Spans::streamed`]'s `gate`).
    gated: bool,
    /// The gate's tenants; none of a single state's layout without it.
    gate: Option<GateSpans>,
    /// The streamed walk's four stage slots on gpu0 and their two pinned
    /// ends, [`Spans::streamed`]' alone.
    stage: Option<(Span<f64>, [Span<f64>; 2])>,
}

/// Which tenants [`Spans::layout`] lays: the string sets and the parity
/// the roots declare, the manager's dimensions, the roots, the walk's
/// `(device, pinned)` doubles, the seeds, and the layout's switches.
struct Kind<'s> {
    method: &'static str,
    /// NEVPT2's builders' arrays, bars and scratch.
    builders: bool,
    strings: (&'s StringSet, &'s StringSet),
    parity: Parity,
    dims: &'s EriDims,
    roots: usize,
    walk: (usize, usize),
    /// The QD tenants.
    qd: bool,
    /// The streamed builders' arrays and the walk's stage.
    streamed: bool,
    seeds: usize,
    /// The gate's own tenants.
    gate: bool,
    /// The coupled solve's, with `qd`.
    coupled: bool,
}

impl Spans {
    /// The single-state Lagrangian's tenants after what `device` and
    /// `pinned` already hold, for the functional `f` over the strings
    /// `alpha` and `beta`, the manager's `dims`, and a class walk taking
    /// `walk`'s `(device, pinned)` doubles; at `roots` past 1 the QD
    /// layout, [`Self::qd`]'s. On gpu0: the builders' arrays and their bars
    /// ([`Functional::arrays_len`] each), y (the CI dimension), A, z^c
    /// (`n_mo²` each), 𝒲 (`n_act²`), the packed pairs, one scratch the most
    /// of [`Functional::adjoint_scratch`]'s, unfolded as the Hessian's builders over it
    /// declare no parity, beside the walk's,
    /// [`Functional::source_scratch`]'s, [`zc::adjoint_batched_scratch`]'s and,
    /// where the gate's tenants are laid, its Fock builds' (the active-space
    /// integrals at the moved C and [`fock::build`](fb_mcscf::fock::build)'s scratch), Φ's
    /// sigma tables, and [`BlockSpans::new`]'s at one root and one column.
    /// Pinned: a host end the most of theirs and of A's and y's reads, and
    /// a host work the more of Φ's and the right-hand sides'. Then the
    /// gate's: on gpu0 Z, z and the shifted root, κ (`n_mo²`), the moved C
    /// (`n_ao n_mo`), three pairs of RDMs (`n_act²` and `n_act⁴`),
    /// `rdm12`'s scratch, [`fock::build`](fb_mcscf::fock::build)'s matrices and
    /// `EriManager::active_space_scratch`'s;
    /// pinned the active space's slab (`n_aux n_act n_mo`), a host end and
    /// four `n_mo²` host arrays.
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum or its adjoint the lowering refuses,
    /// or orbitals the pairs refuse; the sigma's layout's.
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        strings: (&StringSet, &StringSet),
        (dims, roots): (&EriDims, usize),
        walk: (usize, usize),
    ) -> Result<Self> {
        let kind = Kind {
            method: "nevpt2",
            builders: true,
            strings,
            parity: Parity::None,
            dims,
            roots,
            walk,
            qd: roots > 1,
            streamed: false,
            seeds: 1,
            gate: true,
            coupled: false,
        };
        Self::layout(device, pinned, f, kind)
    }

    /// The QD Lagrangian's tenants ([`Tenants::qd_lagrangian`]) over
    /// `roots`, one included, `walk` the most of the walks they will be
    /// handed, a QD walk's at `roots` or one root's: [`Self::new`]'s, the
    /// builders' arrays and bars and the scratch holding one root's layout
    /// and the QD one's ([`qd_adjoint::arrays_len`],
    /// [`qd_adjoint::adjoint_scratch`]), ȳ, Φ's scratch and the block solve
    /// over `roots`, the right-hand sides' host work every root's CI rows
    /// and two doubles a pair, and the roots' overlaps, `roots²`, last.
    /// With `coupled`, the Z-vector is the coupled solve's (the module's
    /// step 6): [`coupled::Spans::new`]'s at one column and diag(H₀) (the
    /// CI dimension) beside the block solve's.
    ///
    /// # Errors
    /// [`Self::new`]'s.
    pub fn qd(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        strings: (&StringSet, &StringSet),
        (dims, roots): (&EriDims, usize),
        walk: (usize, usize),
        coupled: bool,
    ) -> Result<Self> {
        let kind = Kind {
            method: "nevpt2",
            builders: true,
            strings,
            parity: Parity::None,
            dims,
            roots,
            walk,
            qd: true,
            streamed: false,
            seeds: 1,
            gate: true,
            coupled,
        };
        Self::layout(device, pinned, f, kind)
    }

    /// The tenants of the streamed forms, [`Tenants::lagrangian_rows`]',
    /// [`Tenants::qd_lagrangian_rows`]' and [`Tenants::qd_forward_rows`]'
    /// (`docs/nevpt2_gradient.md`, "What it holds"): [`Self::new`]'s, at
    /// `roots` past 1 [`Self::qd`]'s, with B_cv, B_vc and B_cc never on
    /// gpu0. The builders' arrays and bars are the streamed layout's
    /// ([`Functional::streamed_lens`], with QD
    /// [`qd_adjoint::streamed_lens`]), the adjoint's share of the scratch
    /// [`Functional::streamed_scratch`]'s (with QD
    /// [`qd_adjoint::streamed_scratch`]'s) at the `parity` the roots will
    /// declare to the builders, without Λ's device
    /// symmetrization copy, and the walk's stage is laid beside them: four
    /// slots of `fb_mrpt::integrals::streamed_scratch`'s doubles
    /// on gpu0 and two pinned, the walk's B_cv and B_vc coming up through
    /// the first two and the first end from B's host end, and its bars on
    /// them going down through the last two and the second onto Λ's host
    /// rows ([`StreamedBars`]). Over two `seeds`, the QD layout at once
    /// over both ([`Tenants::qd_backwards_rows`]): a set of bars
    /// and a ȳ a seed, the second's h̄ (`n_mo²`), slots of at least a row
    /// of B_cv's and B_vc's a seed, and the adjoint's share of the scratch
    /// [`qd_adjoint::streamed_scratch`]'s at `seeds`; `walk` is then the
    /// walk's at `seeds`. Without `gate` the symmetry gate is off (the
    /// module's "The symmetry gate") and its own tenants are not laid. The
    /// gate's active-space scratch is not laid either: the caller lends
    /// its own at the same shape, dead by then, at [`Self::carve_lent`].
    /// `coupled` at `roots` past 1 is [`Self::qd`]'s.
    ///
    /// # Errors
    /// [`Self::new`]'s.
    #[debug_requires(seeds == 1 || seeds == 2, "one seed or two, a state's and a coupling's")]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn streamed(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        (strings, parity): ((&StringSet, &StringSet), Parity),
        (dims, roots): (&EriDims, usize),
        walk: (usize, usize),
        (seeds, gate): (usize, bool),
        coupled: bool,
    ) -> Result<Self> {
        let kind = Kind {
            method: "nevpt2",
            builders: true,
            strings,
            parity,
            dims,
            roots,
            walk,
            qd: roots > 1,
            streamed: true,
            seeds,
            gate,
            coupled,
        };
        Self::layout(device, pinned, f, kind)
    }

    /// The tenants of the downstream alone ([`Tenants::inactive`],
    /// [`Tenants::respond`]) after what `device` and `pinned` already hold:
    /// [`Self::qd`]'s at `shape`'s roots without NEVPT2's builders' arrays,
    /// their bars and their scratch. The one scratch and the host end hold
    /// `shape`'s adjoint's doubles in the walk's place ([`Tenants::lend`]).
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
        let kind = Kind {
            method: shape.method,
            builders: false,
            strings: (shape.alpha, shape.beta),
            parity: Parity::None,
            dims: shape.dims,
            roots: shape.roots,
            walk: shape.adjoint,
            qd: true,
            streamed: false,
            seeds: 1,
            gate: shape.gate,
            coupled: false,
        };
        Self::layout(device, pinned, f, kind)
    }

    /// [`Self::new`]'s, [`Self::qd`]'s, [`Self::streamed`]'s and
    /// [`Self::downstream`]'s layout, the
    /// QD tenants with `qd`, the streamed builders' with `streamed` at the
    /// roots' declared `parity`, a set of bars and a ȳ a seed of `seeds`,
    /// the gate's with `gate`, the coupled solve's with `coupled` and `qd`.
    fn layout(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        kind: Kind<'_>,
    ) -> Result<Self> {
        let Kind {
            method,
            builders,
            strings: (alpha, beta),
            dims,
            roots,
            walk,
            qd,
            streamed,
            seeds,
            gate,
            ..
        } = kind;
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
        let [ad, ap, len, bars_len] = match builders {
            true => Self::builders(f, &kind, dim)?,
            false => [0; 4],
        };
        let gd = usize::from(gate || qd) * fock_at_len(f, n_ao);
        let scratch = ad.max(walk.0).max(sd).max(zd).max(gd);
        let host = [ap, walk.1, sp, zp, m * m, roots * dim, count, roots * roots]
            .into_iter()
            .max()
            .unwrap_or(1);
        Ok(Self {
            method,
            f: *f,
            roots,
            seeds,
            dim,
            count,
            arrays: device.span(len),
            bars: device.span(seeds * bars_len),
            y: device.span(seeds * roots * dim),
            a: device.span(m * m),
            z: device.span(m * m),
            w_act: device.span(act * act),
            packed: device.span(count),
            h_held: (seeds > 1).then(|| device.span(m * m)),
            scratch: device.span(scratch),
            users: [ad, walk.0, sd, zd, gd],
            sigma,
            block: BlockSpans::new(device, pinned, (count, roots, dim), 1),
            coupled: (kind.coupled && qd).then(|| {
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
                    &super::gate::GateKind {
                        qd: qd.then_some(roots),
                        gate,
                        lent: streamed,
                    },
                )
            }),
            overlaps: qd.then(|| device.span(roots * roots)),
            stage: streamed.then(|| {
                // Each seed's bar sub-slot holds a row of B_cv's and B_vc's.
                let c = &f.counts;
                let row = seeds * c.aux * c.core.max(c.virt);
                let slot = crate::integrals::streamed_scratch(c, f.tile_bytes).max(row);
                (
                    device.span(4 * slot),
                    [pinned.span(slot), pinned.span(slot)],
                )
            }),
        })
    }

    /// The doubles NEVPT2's builders take in `kind`'s layout over a CI
    /// vector of `dim`: the adjoint's share of the scratch and of the host
    /// end, the arrays, and a seed's bars. The QD layout holds one root's
    /// too, which at one root is the smaller.
    fn builders(f: &Functional, kind: &Kind<'_>, dim: usize) -> Result<[usize; 4]> {
        let (roots, walk) = (kind.roots, kind.walk);
        let ((mut ad, mut ap), (mut len, mut bars_len)) = match kind.streamed {
            true => (f.streamed_scratch(dim, kind.parity)?, f.streamed_lens()),
            false => (f.adjoint_scratch(dim)?, (f.arrays_len(), f.arrays_len())),
        };
        if kind.qd {
            let ((qa, qb), (qd_d, qd_p)) = match kind.streamed {
                true => (
                    qd_adjoint::streamed_lens(f, roots),
                    qd_adjoint::streamed_scratch(f, roots, kind.seeds, (dim, kind.parity), walk)?,
                ),
                false => (
                    qd_adjoint::arrays_len(f, roots),
                    qd_adjoint::adjoint_scratch(f, dim, walk)?,
                ),
            };
            (len, bars_len) = (len.max(qa), bars_len.max(qb));
            (ad, ap) = (ad.max(qd_d), ap.max(qd_p));
        }
        // The builders' batch of B's orbital rows from B's host end, in the
        // adjoint's share (the builders run inside it); its host end is
        // the source's batch's size, in the source's.
        Ok([ad.max(f.b_rows()), ap, len, bars_len])
    }

    /// The device doubles of the layout's largest tenants, each named, for
    /// a breakdown of the caller's scratch: the builders' arrays and their
    /// bars (dm3's, f3ca's and f3ac's, `n_act⁶` each, among them), the
    /// streamed walk's stage slots ([`Self::streamed`]'s, else 0), then the
    /// five users of the one scratch, which is the most of them: the
    /// adjoint's ([`Functional::adjoint_scratch`]'s, with QD
    /// [`qd_adjoint::adjoint_scratch`]'s; streamed, their
    /// `streamed_scratch` twins'), the class walk's, the orbital source's,
    /// z^c's ([`zc::adjoint_batched_scratch`]'s) and the gate's Fock
    /// builds' (0 where its tenants are not laid).
    #[must_use]
    pub fn parts(&self) -> [(&'static str, usize); 8] {
        let [adjoint, walk, source, zc, gate] = self.users;
        [
            ("the builders' arrays", self.arrays.len()),
            ("their bars", self.bars.len()),
            (
                "the walk's stage",
                self.stage.as_ref().map_or(0, |s| s.0.len()),
            ),
            ("the adjoint's", adjoint),
            ("the walk's", walk),
            ("the source's", source),
            ("z^c's", zc),
            ("the gate's", gate),
        ]
    }

    /// The tenants carved from `scratch` on gpu0, once for the body; with
    /// the gate off, one `warn` line saying so.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run. If the layout is [`Self::streamed`]'s
    /// with the gate's tenants, whose active-space scratch is the caller's
    /// to lend ([`Self::carve_lent`]).
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        self.carved(scratch, None)
    }

    /// [`Self::carve`]'s, the gate's active-space scratch `active`, the
    /// caller's at the layout's `(n_ao, n_aux, n_mo, n_act)` and idle while
    /// a Lagrangian runs, in place of one of its own: [`Self::streamed`]'s,
    /// which lays none. A layout that lays its own keeps it.
    ///
    /// # Panics
    /// [`Self::carve`]'s, but for the lent scratch.
    #[must_use]
    pub fn carve_lent<'a>(
        self,
        scratch: &'a Lease<'_>,
        active: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    ) -> Tenants<'a> {
        self.carved(scratch, Some(active))
    }

    /// [`Self::carve`]'s and [`Self::carve_lent`]'s.
    fn carved<'a>(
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
            arrays: dev(self.arrays),
            bars: dev(self.bars),
            y: dev(self.y),
            a: dev(self.a),
            z: dev(self.z),
            w_act: dev(self.w_act),
            packed: dev(self.packed),
            h_held: self.h_held.map(dev),
            scratch: dev(self.scratch),
            sigma: self.sigma.carve(scratch, GPU0),
            block: self.block.carve(scratch),
            coupled: (self.coupled).map(|(spans, d)| (spans.carve(scratch), dev(d))),
            host: Some(scratch.pinned(GPU0, self.host)),
            work: scratch.pinned(GPU0, self.work),
            gated: self.gated,
            folded: false,
            gate: self.gate.map(|g| g.carve(scratch, lent)),
            stage: self.stage.map(|(slots, ends)| Stage {
                slots: dev(slots),
                ends: ends.map(|end| Some(scratch.pinned(GPU0, end))),
                beside: None,
            }),
            without_q_and_u: false,
            forward: None,
        }
    }
}
