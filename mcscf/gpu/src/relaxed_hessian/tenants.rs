//! Lays out the CI response's tenants in a step's scratch and carves them for a body.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Response::new`] in `mem_budget` and carved once a body
//! ([`Response::carve`]), with [`fb_recipes::pcg::Pcg`]'s among it.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::singlets::SingletSpans;
use fb_ci::strings::{Space, StringSet};
use fb_core::{eq, le};
use fb_core_gpu::budget::{Layout, Lease};
use fb_recipes::pcg::Pcg;

use super::{DEFLATION, GPU0, Responding, Response, Shape};
use crate::orbital_pairs::Pairs;

/// The host work's pieces: κ and the adjoint (`n_mo²` each), h_eff′
/// (`n_act²`), (tu|vw)′, X and the symmetrized Γ_T (`n_act⁴` each), then
/// the columns' norms (`k`), the solve's residuals (`R k`) and the dots
/// (`R² k + 2 R k`).
pub(super) fn work_len(s: &Shape) -> usize {
    let (m, a, r, k) = (s.n_mo, s.n_act, s.roots, s.k);
    2 * m * m + a * a + 3 * a.pow(4) + k + r * k + dots_len(r, k) + k
}

/// The dots of a block: `c_s · b_(j, r)`, then `‖b‖²` and `‖P b‖²` for
/// each of its `R k` vectors.
fn dots_len(roots: usize, k: usize) -> usize {
    roots * roots * k + 2 * roots * k
}

/// The orbitals, the roots and the block [`Response::over`] lays its tenants out for.
struct Sizes {
    n_mo: usize,
    n_core: usize,
    /// The active subspaces' sizes in order, trailing ones 0.
    active: [usize; 3],
    /// Whether the pairs leave RAS1's out.
    holds_ras1: bool,
    roots: usize,
    /// The most columns a product takes.
    k: usize,
}

impl Response {
    /// The response's tenants for the roots `n_roots` of the sector over
    /// `alpha` and `beta` that `sigma` is over, at `n_mo` orbitals of which
    /// `n_core` core and `n_act` active, for products of at most `k`
    /// columns, after what `device` and `pinned` already hold. On gpu0,
    /// with L a CI vector's length in the layout and R the roots: the roots,
    /// b and δ (`L R` and `L R k` each), the solve's right-hand sides and
    /// solutions (`L R k` each), `c ± δ` (`L R`), two γ and Γ, the
    /// projections and dots, the packed responses, a vector of ones, the
    /// solves' preconditioners (`L R`, at least the full layout's length,
    /// which diag(H₀) passes through), the roots' residuals (`L R`), the
    /// sigma's scratch ([`SigmaSpans::scratch_len`], or where the set has
    /// singlets [`SigmaSpans::singlets_scratch_len`], in which a vector that
    /// is none takes its G a block of strings at a time) and `rdm12`'s, a
    /// singlet's pivot tables ([`SingletSpans::new`]'s, pinned too),
    /// then [`Pcg::new`]'s at order L and `R k` columns. Pinned: F^I, ppaa
    /// and papa (`n_mo² (1 + 2 n_act²)`), the reads' host end, the block's
    /// columns, the host's work and diag(H₀) (the full layout's length).
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(1, n_roots) && le!(1, k),
        "an active orbital, the spaces within n_mo, a root and a column"
    )]
    #[debug_requires(
        eq!(alpha.n_orbitals(), n_act) && eq!(beta.n_orbitals(), n_act),
        "the strings span the active orbitals"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        sigma: &SigmaSpans,
        (alpha, beta): (&StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        (n_roots, k): (usize, usize),
    ) -> Self {
        let sizes = Sizes {
            n_mo,
            n_core,
            active: [n_act, 0, 0],
            holds_ras1: false,
            roots: n_roots,
            k,
        };
        Self::over(device, pinned, sigma, alpha, beta, None, sizes)
    }

    /// [`Response::new`]'s tenants over a restricted space
    /// (`docs/rasscf.md`, "The space"): the roots of `sigma`, a
    /// [`SigmaSpans::restricted`] over `alpha` and `beta` at `space` and
    /// its `extended` space, and the products over `pairs`, the
    /// active–active ones across two subspaces among them and a held
    /// RAS1's left out. The CI runs in the full layout whenever the space
    /// is more than one block, and `rdm12`'s scratch takes D over the
    /// extended space's rows. A space of one block over two one-class sets
    /// and [`Pairs::new`]'s pairs are `new`'s, its layout and its sizes.
    #[debug_requires(
        le!(1, pairs.nact()) && le!(1, n_roots) && le!(1, k),
        "an active orbital, a root and a column"
    )]
    #[debug_requires(
        eq!(alpha.n_orbitals(), pairs.nact()) && eq!(beta.n_orbitals(), pairs.nact()),
        "the strings span the active orbitals"
    )]
    #[debug_requires(
        le!(space.dimension(), extended.dimension()),
        "the extended space holds the space"
    )]
    pub fn restricted(
        device: &mut Layout,
        pinned: &mut Layout,
        sigma: &SigmaSpans,
        (alpha, beta): (&StringSet, &StringSet),
        (space, extended): (&Space, &Space),
        pairs: &Pairs,
        (n_roots, k): (usize, usize),
    ) -> Self {
        // SigmaSpans::restricted's test: a sigma over a space unless the
        // space is a CAS's one block.
        let cas = alpha.classes().len() == 1 && beta.classes().len() == 1;
        let rows = (!(cas && space.blocks().len() == 1)).then(|| extended.dimension());
        let sizes = Sizes {
            n_mo: pairs.nmo(),
            n_core: pairs.ncore(),
            active: pairs.active(),
            holds_ras1: pairs.holds_ras1(),
            roots: n_roots,
            k,
        };
        Self::over(device, pinned, sigma, alpha, beta, rows, sizes)
    }

    /// The tenants of [`Response::new`] and [`Response::restricted`]:
    /// `extended`, D's rows over a restricted space, `None` for a CAS's
    /// plain sigma.
    fn over(
        device: &mut Layout,
        pinned: &mut Layout,
        sigma: &SigmaSpans,
        alpha: &StringSet,
        beta: &StringSet,
        extended: Option<usize>,
        sizes: Sizes,
    ) -> Self {
        let Sizes {
            n_mo,
            n_core,
            active,
            holds_ras1,
            roots: n_roots,
            k,
        } = sizes;
        let n_act = active.iter().sum();
        let layout = match extended.is_none() && alpha.n_electrons() == beta.n_electrons() {
            true => CiLayout::Symmetric,
            false => CiLayout::Full,
        };
        let length = sigma.dim(layout);
        let shape = Shape {
            n_mo,
            n_core,
            n_act,
            active,
            holds_ras1,
            layout,
            penalized: extended.is_some(),
            length,
            strings: alpha.count(),
            roots: n_roots,
            k,
        };
        let tables = match layout {
            CiLayout::Symmetric => alpha.singlets(),
            CiLayout::Full => None,
        };
        // Whether a point's roots and right-hand sides are singlets is known
        // at the solve alone, so the pivots' scratch holds the whole G's
        // product too, by blocks.
        let sigma_scratch = match tables {
            Some(of) => (sigma.singlets_scratch_len(of)).max(sigma.block_scratch_len(layout, 1)),
            None => sigma.scratch_len(layout),
        };
        let singlets = tables.map(|of| SingletSpans::new(device, pinned, of));
        let (m, a, r) = (n_mo, n_act, n_roots);
        let (a2, a4) = (a * a, a.pow(4));
        let count = shape.count();
        let io = [
            count * k,
            dots_len(r, k),
            2 * (a2 + a4),
            sigma.staging_len(),
            length,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        Self {
            shape,
            c: device.span(length * r),
            b: device.span(length * r * k),
            delta: device.span(length * r * k),
            rhs: device.span(length * r * k),
            x: device.span(length * r * k),
            plus_minus: device.span(length * r),
            rdms: device.span(2 * (a2 + a4)),
            projection: device.span(r * r * k),
            dots: device.span(dots_len(r, k)),
            added: device.span(count * k),
            ones: device.span(length),
            precondition: device.span((length * r).max(shape.full())),
            drift: device.span(length * r),
            sigma_scratch: device.span(sigma_scratch),
            rdm_scratch: device.span(rdm::scratch_len(a, extended.unwrap_or(length))),
            pcg: Pcg::new(device, pinned, length, r * k),
            deflation: None,
            singlets,
            h_integrals: [m * m, m * m * a2, m * m * a2].map(|len| pinned.span(len)),
            h_io: pinned.span(io),
            h_columns: pinned.span(count * k),
            h_work: pinned.span(work_len(&shape)),
            h_diagonal: pinned.span(shape.full()),
        }
    }

    /// These tenants and a deflated response's, after what `device` and
    /// `pinned` already hold, for a Z-vector's products (`crate::zvector`,
    /// "Deflation"): m = 4 vectors a root, at most a third of `L − R`
    /// (none when that is zero, and then the response as it was), W and
    /// AW (`L m R` each) and [`Pcg::deflating`]'s at m and R groups.
    #[must_use]
    pub fn deflating(mut self, device: &mut Layout, pinned: &mut Layout) -> Self {
        let s = self.shape;
        let m = DEFLATION.min(s.length.saturating_sub(s.roots) / 3);
        if m == 0 {
            return self;
        }
        self.pcg = self.pcg.deflating(device, pinned, m, s.roots);
        let w = device.span(s.length * m * s.roots);
        let aw = device.span(s.length * m * s.roots);
        self.deflation = Some((m, w, aw));
        self
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Responding<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let roots = self.shape.roots;
        Responding {
            shape: self.shape,
            c: dev(self.c),
            b: dev(self.b),
            delta: dev(self.delta),
            rhs: dev(self.rhs),
            x: dev(self.x),
            plus_minus: dev(self.plus_minus),
            rdms: dev(self.rdms),
            projection: dev(self.projection),
            dots: dev(self.dots),
            added: dev(self.added),
            ones: dev(self.ones),
            precondition: dev(self.precondition),
            drift: dev(self.drift),
            sigma_scratch: dev(self.sigma_scratch),
            rdm_scratch: dev(self.rdm_scratch),
            solver: self.pcg.carve(scratch),
            singlets: self.singlets.map(|s| s.carve(scratch, GPU0)),
            singlet_roots: false,
            #[expect(
                clippy::disallowed_macros,
                reason = "the harvest's counts, a root each"
            )]
            deflation: self
                .deflation
                .map(|(m, w, aw)| (m, dev(w), dev(aw), vec![0; roots])),
            h_integrals: Some(self.h_integrals.map(|span| scratch.pinned(GPU0, span))),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_columns: Some(scratch.pinned(GPU0, self.h_columns)),
            h_work: scratch.pinned(GPU0, self.h_work),
            h_diagonal: Some(scratch.pinned(GPU0, self.h_diagonal)),
        }
    }
}
