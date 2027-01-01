//! Lays out NEVPT2's Lagrangians' tenants in the caller's step scratch,
//! resident, QD or streamed, and carves them for one body.
//!
//! **Its scratch is the caller's step scratch**: laid out by [`Spans::new`]
//! (B whole on gpu0 or on its host end) or [`Spans::streamed`] (B on its
//! host end, B_cv, B_vc and B_cc never on gpu0, the rows forms') in
//! `mem_budget` and carved once a body ([`Spans::carve`]). It holds the
//! downstream's tenants ([`downstream::Spans`]), whose one scratch and host
//! end the builders and the walk take too, and the builders' arrays, their
//! bars, the second seed's h̄ and the walk's stage, each at its place among
//! them. [`Spans::streamed`]'s `gate`, `[nevpt2_response] symmetry_gate`,
//! is [`Shape::gate`].

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims};
#[cfg(doc)]
use fb_mcscf::{coupled, zvector::BlockSpans};

use super::downstream::{self, Switches};
use super::{GPU0, Shape, Stage, Tenants};
use crate::functional::Functional;
use crate::nevpt2::qd_adjoint;
#[cfg(doc)]
use crate::zc;

/// NEVPT2's tenants of the caller's scratch: the one layout `mem_budget`
/// declares and the body carves ([`Spans::carve`]).
pub struct Spans {
    downstream: downstream::Spans,
    arrays: Span<f64>,
    bars: Span<f64>,
    /// The second seed's h̄ until its rest, [`Spans::streamed`]' at two.
    h_held: Option<Span<f64>>,
    /// What the adjoint and the class walk take of the downstream's one
    /// scratch, [`Spans::parts`]'.
    users: [usize; 2],
    /// The streamed walk's four stage slots on gpu0 and their two pinned
    /// ends, [`Spans::streamed`]' alone.
    stage: Option<(Span<f64>, [Span<f64>; 2])>,
}

/// Which tenants [`Spans::layout`] lays: the string sets and the parity
/// the roots declare, the manager's dimensions, the roots, the walk's
/// `(device, pinned)` doubles, the seeds, and the layout's switches.
struct Kind<'s> {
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

    /// [`Self::new`]'s, [`Self::qd`]'s and [`Self::streamed`]'s layout, the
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
            strings: (alpha, beta),
            dims,
            roots,
            walk,
            qd,
            streamed,
            seeds,
            gate,
            coupled,
            ..
        } = kind;
        let dim = alpha.count() * beta.count();
        let [ad, ap, len, bars_len] = Self::builders(f, &kind, dim)?;
        let shape = Shape {
            method: "nevpt2",
            alpha,
            beta,
            dims,
            roots,
            adjoint: (ad.max(walk.0), ap.max(walk.1)),
            gate,
        };
        let laid = Switches {
            qd,
            seeds,
            coupled,
            lent: streamed,
        };
        let (downstream, (arrays, bars), h_held) = downstream::Spans::laid(
            device,
            pinned,
            f,
            &shape,
            &laid,
            |device| (device.span(len), device.span(seeds * bars_len)),
            |device| (seeds > 1).then(|| device.span(f.n_mo().pow(2))),
        )?;
        Ok(Self {
            downstream,
            arrays,
            bars,
            h_held,
            users: [ad, walk.0],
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
        let ([adjoint, walk], [source, zc, gate]) = (self.users, self.downstream.users);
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
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            downstream: self.downstream.carved(scratch, lent),
            arrays: dev(self.arrays),
            bars: dev(self.bars),
            h_held: self.h_held.map(dev),
            stage: self.stage.map(|(slots, ends)| Stage {
                slots: dev(slots),
                ends: ends.map(|end| Some(scratch.pinned(GPU0, end))),
                beside: None,
            }),
            forward: None,
        }
    }
}
