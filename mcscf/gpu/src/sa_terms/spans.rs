//! Lays out the tenants of L_xλ and L_xy's z part in a step's scratch and carves them for a body.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): on gpu0 a run's h^x and τ^x (`3 s n_mo²` each), its
//! B^x (`3 s n_aux n_mo²`) and its covectors (`3 s` columns); pinned,
//! their read; with [`Spans::with_z`], L_xy's z part's own; with
//! [`Spans::with_lxy`], those and [`Tenants::lxy`]'s host ends; and with
//! [`Spans::with_orbitals`], the active space at a caller's orbitals and
//! its vectors, which [`Tenants::transition`] takes beside `with_z`'s. The
//! walk's, the operator's, `exy`'s and `hessian_explicit`'s tenants are
//! their own modules'. [`least`] and [`fits`] are the ERI buffer's
//! question for L_xλ's two manager calls, the operator's transform and the
//! walk's derivative transform, both over `(n_mo, n_mo)`. L_xy's z part
//! adds none of its own: its calls are its parts', at `derivative`'s,
//! `exy`'s and [`hessian_explicit::rotated_least`] (the rotated explicit
//! pass's shapes, the Lagrangian gradient's, and its base's second pair of
//! sides), which a plan that holds the step declares for them;
//! [`Tenants::transition`] at the caller's orbitals adds
//! [`EriManager::active_space_least`]'s.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::budget::{Layout, Lease};
use fb_integrals::df_eri::{EriDims, EriManager};

use super::{
    GPU0, Lxy, LxySpans, OrbitalSpans, Orbitals, Shape, Spans, Tenants, Terms, TermsSpans, Z,
    ZSpans,
};
use crate::fock;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::Rotations;
#[cfg(doc)]
use crate::third_derivative::ThirdDerivative;

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `n_roots = weights.len()` roots of `dim` determinants
    /// each in the full layout at the average's `weights`, and runs of at
    /// most `atoms` atoms, L_xλ's of `own`, after what `device` and
    /// `pinned` already hold. On gpu0 L_xλ's run's h^x and τ^x (`3 own
    /// n_mo²` each), B^x (`3 own n_aux n_mo²`) and covectors (`3 own`
    /// columns of [`ThirdDerivative::size`]); pinned, the covectors' read.
    /// [`Tenants::z_o`] and [`Tenants::z_c`] walk runs of `atoms`, holding
    /// none of these: `own` is 0, and the four are empty, for a caller
    /// that takes neither [`Tenants::lxl`] nor [`Tenants::lxf`].
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(
        le!(1, atoms) && le!(own, atoms) && le!(1, weights.len()),
        "a run's atom, L_xλ's run within it, and a root"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        (atoms, own): (usize, usize),
    ) -> Result<Self> {
        Self::with_rotations(
            (device, pinned),
            dims,
            (n_mo, n_core, n_act),
            (dim, weights),
            (atoms, own),
            Rotations::Unequal,
        )
    }

    /// [`Self::new`] with Θ at `rotations`' pairs ([`Rotations`]): the
    /// operator's layout at [`ThirdDerivative::with_rotations`]'s same choice,
    /// which [`Tenants::lxl`]'s and [`Tenants::lxf`]'s operator, [`Tenants::z_c`]'s
    /// dc_r and [`Tenants::lxy`] then take. The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `n_roots = weights.len()` roots of `dim` determinants
    /// each in the full layout at the average's `weights`, and runs of at
    /// most `atoms` atoms, L_xλ's of `own`, after what `device` and
    /// `pinned` already hold. On gpu0 L_xλ's run's h^x and τ^x (`3 own
    /// n_mo²` each), B^x (`3 own n_aux n_mo²`) and covectors (`3 own`
    /// columns of [`ThirdDerivative::size`]); pinned, the covectors' read.
    /// [`Tenants::z_o`] and [`Tenants::z_c`] walk runs of `atoms`, holding
    /// none of these: `own` is 0, and the four are empty, for a caller
    /// that takes neither [`Tenants::lxl`] nor [`Tenants::lxf`].
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(
        le!(1, atoms) && le!(own, atoms) && le!(1, weights.len()),
        "a run's atom, L_xλ's run within it, and a root"
    )]
    pub fn with_rotations(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        (atoms, own): (usize, usize),
        rotations: Rotations,
    ) -> Result<Self> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let roots = weights.len();
        let theta = rotations.slots(weights);
        let size = count + dim * roots + theta;
        let (m, q, s) = (n_mo, dims.n_aux, 3 * own);
        Ok(Self {
            shape: Shape {
                n: dims.n_ao,
                m,
                nc: n_core,
                a: n_act,
                q,
                count,
                dim,
                roots,
                theta,
                size,
                atoms,
                own,
                rotations,
            },
            h: device.span(s * m * m),
            tau: device.span(s * m * m),
            w: device.span(s * q * m * m),
            y: device.span(s * size),
            h_io: pinned.span(s * size),
            z: None,
            lxy: None,
            orbitals: None,
            terms: None,
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            shape: self.shape,
            h: scratch.device(GPU0, self.h),
            tau: scratch.device(GPU0, self.tau),
            w: scratch.device(GPU0, self.w),
            y: scratch.device(GPU0, self.y),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            z: self.z.map(|z| Z {
                pairs: scratch.device(GPU0, z.pairs),
                kappa: scratch.device(GPU0, z.kappa),
                roots: scratch.device(GPU0, z.roots),
                rdms: scratch.device(GPU0, z.rdms),
                matrices: z.matrices.map(|span| scratch.device(GPU0, span)),
                fock_scratch: scratch.device(GPU0, z.fock_scratch),
                rdm_scratch: scratch.device(GPU0, z.rdm_scratch),
                h_io: Some(scratch.pinned(GPU0, z.h_io)),
                h_vectors: Some((
                    scratch.pinned(GPU0, z.h_roots),
                    scratch.pinned(GPU0, z.h_dc),
                )),
                h_rdms: scratch.pinned(GPU0, z.h_rdms),
                h_fock: scratch.pinned(GPU0, z.h_fock),
                h_stacks: scratch.pinned(GPU0, z.h_stacks),
                h_store: scratch.pinned(GPU0, z.h_store),
                h_partner: scratch.pinned(GPU0, z.h_partner),
            }),
            lxy: self.lxy.map(|l| Lxy {
                n_atom: l.n_atom,
                host: scratch.pinned(GPU0, l.host),
            }),
            orbitals: self.orbitals.map(|o| Orbitals {
                work: o.work.carve(scratch),
                integrals: o.integrals.map(|span| scratch.device(GPU0, span)),
                vectors: scratch.device(GPU0, o.vectors),
                h_slab: scratch.pinned(GPU0, o.h_slab),
            }),
            terms: self.terms.map(|t| Terms {
                v: scratch.device(GPU0, t.v),
                y: scratch.device(GPU0, t.y),
                h_io: Some(scratch.pinned(GPU0, t.h_io)),
                h_lxl: Some(scratch.pinned(GPU0, t.h_lxl)),
            }),
        }
    }

    /// These spans with [`Tenants::z_o`]'s and [`Tenants::z_c`]'s own laid
    /// out past them, the next tenants of `device` and `pinned`, for
    /// `n_atom` atoms. On gpu0, with L R the roots' doubles: z's pairs, K
    /// (`n_mo²`), the roots at `c ± dc` (`L R`), their γ and Γ, F^I, F^A, F
    /// and g, [`fock::scratch_len`]'s and [`rdm::scratch_len`]'s. Pinned:
    /// the reads' end, the roots and dc (`L R` each), two pairs of RDMs, a
    /// F^\[x\] stack (`3 n_atom n_mo²`), the stacks a `derivative` run
    /// writes beside it, and the explicit pass's store and partner (`n_aux
    /// n_occ n_mo` each).
    #[must_use]
    pub fn with_z(mut self, (device, pinned): (&mut Layout, &mut Layout), n_atom: usize) -> Self {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            count,
            dim,
            roots,
            theta,
            ..
        } = self.shape;
        let (lr, a2, a4, n3, o) = (dim * roots, a * a, a.pow(4), 3 * n_atom, nc + a);
        self.z = Some(ZSpans {
            pairs: device.span(count),
            kappa: device.span(m * m),
            roots: device.span(lr),
            rdms: device.span(a2 + a4),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock_scratch: device.span(fock::scratch_len(n, m, a)),
            rdm_scratch: device.span(rdm::scratch_len(a, dim)),
            h_io: pinned.span([lr, count, a2 + a4, 2].into_iter().max().unwrap_or(2)),
            h_roots: pinned.span(lr),
            h_dc: pinned.span(lr),
            h_rdms: pinned.span(2 * (a2 + a4)),
            h_fock: pinned.span(n3 * m * m),
            h_stacks: pinned.span(n3 * (count + lr + theta + roots * roots)),
            h_store: pinned.span(q * o * m),
            h_partner: pinned.span(q * o * m),
        });
        self
    }

    /// These spans with [`Self::with_z`]'s laid out past them, then
    /// [`Tenants::lxy`]'s own, for `n_atom` atoms: pinned, z_c's γ_T
    /// (`n_act²`), Γ_T (`n_act⁴`) and F^\[x\]_T (`3 n_atom n_mo²`), and two
    /// sets each of `exy`'s connection pieces (three `(3 n_atom)²` and two
    /// `n_ao²`) and of `hessian_explicit`'s (four `(3 n_atom)²` and
    /// `n_aux²`), z_o's and z_c's.
    #[must_use]
    pub fn with_lxy(self, (device, pinned): (&mut Layout, &mut Layout), n_atom: usize) -> Self {
        let mut spans = self.with_z((device, &mut *pinned), n_atom);
        let Shape { n, m, a, q, .. } = spans.shape;
        let n3 = 3 * n_atom;
        let len = a * a
            + a.pow(4)
            + n3 * m * m
            + 2 * (3 * n3 * n3 + 2 * n * n)
            + 2 * (4 * n3 * n3 + q * q);
        spans.lxy = Some(LxySpans {
            n_atom,
            host: pinned.span(len),
        });
        spans
    }

    /// These spans with [`Self::with_lxy`]'s laid out past them, then
    /// [`Tenants::z_terms`]' own, for `n_atom` atoms: on gpu0 the caller's
    /// columns packed and their covectors (`3 n_atom` columns of
    /// [`ThirdDerivative::size`] each); pinned, their end and I^x z, as
    /// many.
    #[must_use]
    pub fn with_terms(self, (device, pinned): (&mut Layout, &mut Layout), n_atom: usize) -> Self {
        let mut spans = self.with_lxy((&mut *device, &mut *pinned), n_atom);
        let len = 3 * n_atom * spans.shape.size;
        spans.terms = Some(TermsSpans {
            v: device.span(len),
            y: device.span(len),
            h_io: pinned.span(len),
            h_lxl: pinned.span(len),
        });
        spans
    }

    /// These spans with [`Tenants::transition`]'s own at a caller's
    /// orbitals laid out past them, the next tenants of `device` and
    /// `pinned`, for `vectors` vectors a sign: on gpu0
    /// [`EriManager::active_space_scratch`]'s of the manager of `dims`, the
    /// active space's h_eff (`n_act²`), (tu|vw) (`n_act⁴`), ppaa and papa
    /// (`n_mo² n_act²` each), and the vectors (`vectors` CI vectors, which
    /// [`Tenants::z_c`]'s roots then take too, so at least the roots);
    /// pinned, the active space's slab (`n_aux n_act n_mo`).
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[must_use]
    pub fn with_orbitals(
        mut self,
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        vectors: usize,
    ) -> Self {
        let Shape { m, a, q, dim, .. } = self.shape;
        let work = EriManager::active_space_scratch(device, dims, (m, a));
        self.orbitals = Some(OrbitalSpans {
            work,
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(|len| device.span(len)),
            vectors: device.span(dim * vectors),
            h_slab: pinned.span(q * a * m),
        });
        self
    }
}
