//! What dynamic weights add to `casscf_hessian_response`'s terms
//! (`docs/casscf_hessian.md`, "Dynamic weights", its second derivative of
//! zᵀ F): every fixed-weight term runs at the mix v = e_I + u and the
//! dynamic weights' z, and the W′ and W″ corrections join them.
//!
//! - **Root I's parameter Hessian at the mix**, Σ_s v_s ∇²E_s, by its
//!   linearity in the roots: one one-hot unreduced product a root over Λ
//!   and z together (z the column past Λ's), Λᵀ ∇²E_s Λ weighted by v_s
//!   into the term, and z·H_s·λ^x, the row of z, kept. A product at v
//!   itself is no average's (v has negative entries), which the CI's RDMs
//!   and the response refuse.
//! - **The per-root scalars** ([`crate::dynamic_hessian::Roots`]):
//!   a_r = z·g_r over the orbital rows, z·g_r^(x) over each root's one-hot
//!   right-hand sides and E_s^(x) + V_nn^x (the CASSCF's `df_hessian`'s, which
//!   folds the first as each root's run ends), g_s·λ^x (the `woodbury` module's) and
//!   z·H_r·λ^x; then H′ and H″, the terms [`DYNAMIC_TERMS`], by
//!   [`crate::dynamic_hessian::corrections`] at the converged energies.
//!
//! z on the host is the Lagrangian's, read down from gpu0:
//! `casscf_response`'s, Σ_s v_s of its roots' z_s, or beside a QD
//! `[nevpt2]` `nevpt2_response`'s, which no sum of the roots' forms. Beside
//! a QD `[nevpt2]` the columns alone keep each root's D_x a_r = z·g_r^(x) +
//! z·H_r·λ^x ([`Mix::moved`]), the corrections' being NEVPT2's (`docs/nevpt2_hessian.md`,
//! "Dynamic weights"). The step lays out [`MixSpans`] in its `mem_budget`, carves
//! them, and hands [`Mix`] the response's mix and roots, the stacks'
//! scalars and the terms it writes.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};

use super::GPU0;
use crate::dynamic_hessian::{self, Roots};
use crate::dynamic_weights::DynamicWeights;
use crate::hessian_response::{Columns, DIPOLE};

/// The terms dynamic weights add past a state average's four, in the
/// order `casscf_hessian_response`'s terms hold them: H′, the W′ cross
/// terms, and H″, the W″ term.
pub const DYNAMIC_TERMS: [&str; 2] = ["dynamic_first", "dynamic_second"];

/// Holds the layout of the mix's tenants of the step's pinned scratch.
///
/// In order: Λ, z and `pairs` further multipliers, `n_x + 1 + pairs` columns
/// in Λ's layout ([`Columns`]), `n_x` the coordinates' and the field's; one
/// root's product over them, `(n_x + 1 + pairs)²`; the roots' one-hot
/// weights, `nroots²`; the per-root scalars, a_r, `nroots`, then z·H_r·λ^x,
/// `nroots × n_x`, then each further column's, `nroots × n_x` a column; and
/// z_o's and z_c's host ends.
pub struct MixSpans {
    columns: Span<f64>,
    product: Span<f64>,
    one_hot: Span<f64>,
    scalars: Span<f64>,
    z: [Span<f64>; 2],
    /// What they were laid for: the parts, `(n_x, nroots)` and the further
    /// columns.
    shape: ((usize, usize, usize), (usize, usize), usize),
}

/// [`MixSpans`] carved but the one-hot weights, then filled
/// ([`Mix::fill`]).
pub struct Mix<'a> {
    columns: PinnedScratch<'a, f64>,
    /// One root's Λ and z against Λ and z, `(n_x + 1)²`.
    product: PinnedScratch<'a, f64>,
    scalars: PinnedScratch<'a, f64>,
    /// z_o's and z_c's host ends, home between reads.
    z: [Option<PinnedScratch<'a, f64>>; 2],
    roots: usize,
    /// The further columns past z.
    extra: usize,
    /// A column's parts: the packed pairs, the CI rows (`nroots · dim`)
    /// and every pair's rotation.
    parts: (usize, usize, usize),
    nx: usize,
}

impl MixSpans {
    /// The tenants after what `pinned` holds, for `nx` CP columns (the coordinates', then the field's) of
    /// `parts` (the packed pairs, the CI rows and the pairs) and `roots`
    /// roots.
    pub fn new(
        pinned: &mut Layout,
        (count, rows, pairs): (usize, usize, usize),
        (nx, roots): (usize, usize),
    ) -> Self {
        Self::with_extra(pinned, ((count, rows, pairs), (nx, roots), 0))
    }

    /// [`Self::new`]'s, laid again past what `pinned` holds with `extra`
    /// further columns past z.
    #[must_use]
    pub fn wider(&self, pinned: &mut Layout, extra: usize) -> Self {
        let (parts, shape, _) = self.shape;
        Self::with_extra(pinned, (parts, shape, extra))
    }

    /// The tenants over `extra` further columns.
    fn with_extra(
        pinned: &mut Layout,
        ((count, rows, pairs), (nx, roots), extra): ((usize, usize, usize), (usize, usize), usize),
    ) -> Self {
        let (size, n) = (count + rows + pairs, nx + 1 + extra);
        Self {
            columns: pinned.span(n * size),
            product: pinned.span(n * n),
            one_hot: pinned.span(roots * roots),
            scalars: pinned.span(roots * (1 + nx) + extra * roots * nx),
            z: [count, rows].map(|len| pinned.span(len)),
            shape: ((count, rows, pairs), (nx, roots), extra),
        }
    }

    /// The tenants carved from `scratch` on gpu0, and apart from them the
    /// roots' one-hot weights, root s's at `s nroots`, written in.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> (Mix<'a>, PinnedScratch<'a, f64>) {
        let mut one_hot = scratch.pinned(GPU0, self.one_hot);
        let r = one_hot.len().isqrt();
        for (at, e) in one_hot.iter_mut().enumerate() {
            *e = if at % r == at / r { 1.0 } else { 0.0 };
        }
        let mix = Mix {
            columns: scratch.pinned(GPU0, self.columns),
            product: scratch.pinned(GPU0, self.product),
            scalars: scratch.pinned(GPU0, self.scalars),
            z: self.z.map(|span| Some(scratch.pinned(GPU0, span))),
            parts: (0, 0, 0),
            nx: 0,
            roots: r,
            extra: self.shape.2,
        };
        (mix, one_hot)
    }
}

impl Mix<'_> {
    /// Λ's columns `lambda` and the Lagrangian's z, its orbital and CI
    /// parts `(z_o, z_c)` read down from gpu0 and every pair's Θ `theta`,
    /// the column past Λ's, written in, and past it the further columns:
    /// `extra`'s, each's orbital, CI and Θ parts on the host, then z again,
    /// which checks their path.
    ///
    /// # Errors
    /// `InvalidConfig` for further columns other than the spans were laid
    /// for ([`MixSpans::wider`]); a read's.
    ///
    /// # Panics
    /// If a host end is not home: an earlier call's read failed.
    pub fn fill(
        &mut self,
        held: &mut Held<'_>,
        lambda: &Columns<'_>,
        ((z_o, z_c), theta): ((&Part<'_, f64>, &Part<'_, f64>), &[f64]),
        extra: &[[&[f64]; 3]],
    ) -> Status {
        let further = if extra.is_empty() { 0 } else { extra.len() + 1 };
        if further != self.extra {
            return Err(Error::config(format!(
                "the dynamic weights' mix: {further} further columns, laid for {}",
                self.extra
            )));
        }
        let (o, c, p) = (lambda.count, lambda.rows, lambda.pairs);
        let nx = lambda.orbital.len() / o;
        (self.parts, self.nx) = ((o, c, p), nx);
        let n = nx + 1 + self.extra;
        let [h_o, h_c] = &mut self.z;
        let homes = h_o.take().zip(h_c.take()).expect("z's host ends are home");
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(homes.0, &part(z_o, 0, o))?
            .join(on.download(homes.1, &part(z_c, 0, c))?)?;
        let (got_o, got_c) = turn_read!(reads)?;
        let (orbital, rest) = self.columns.split_at_mut(n * o);
        let (ci, rotations) = rest.split_at_mut(n * c);
        for (k, (to, from, z, len)) in [
            (orbital, lambda.orbital, &got_o[..o], o),
            (ci, lambda.ci, &got_c[..c], c),
            (rotations, lambda.theta, &theta[..p], p),
        ]
        .into_iter()
        .enumerate()
        {
            to[..nx * len].copy_from_slice(from);
            to[nx * len..(nx + 1) * len].copy_from_slice(z);
            for e in 0..further {
                let from = extra.get(e).map_or(z, |column| &column[k][..len]);
                to[(nx + 1 + e) * len..(nx + 2 + e) * len].copy_from_slice(from);
            }
        }
        (*h_o, *h_c) = (Some(got_o), Some(got_c));
        Ok(())
    }

    /// Each root's D_x a_r = z·g_r^(x) + z·H_r·λ^x into `into`, `nroots ×
    /// n_x` at `r + nroots x` (`docs/nevpt2_hessian.md`, "Dynamic
    /// weights"), from the CASSCF's `df_hessian`'s z·g_r^(x) `z_g_x` and the kept
    /// z·H_r·λ^x of every root's product ([`Self::add`]).
    pub fn moved(&self, z_g_x: &[f64], into: &mut [f64]) {
        let r = self.roots;
        let z_h_lambda = &self.scalars[r..r * (1 + self.nx)];
        for ((to, g), h) in into.iter_mut().zip(z_g_x).zip(z_h_lambda) {
            *to = g + h;
        }
    }

    /// Each further column's z·H_r·λ^x into `into`, `nroots × n_x` a
    /// column at `r + nroots x` (as [`Self::moved`]'s), the columns in
    /// [`Self::fill`]'s order.
    ///
    /// # Errors
    /// `InvalidConfig` for an `into` of another length.
    pub fn extra_moved(&self, into: &mut [f64]) -> Status {
        let r = self.roots;
        let from = &self.scalars[r * (1 + self.nx)..][..self.extra * r * self.nx];
        if into.len() != from.len() {
            return Err(Error::config(format!(
                "the dynamic weights' mix: {} further products' slab for {}",
                into.len(),
                from.len()
            )));
        }
        into.copy_from_slice(from);
        Ok(())
    }

    /// Λ with z the column past its own and the further columns past z, in
    /// Λ's layout, and a root's product over them to be written.
    pub fn split(&mut self) -> (Columns<'_>, &mut [f64]) {
        let ((o, c, p), n) = (self.parts, self.nx + 1 + self.extra);
        let (orbital, rest) = self.columns.split_at(n * o);
        let (ci, theta) = rest.split_at(n * c);
        let columns = Columns {
            orbital,
            ci,
            theta: &theta[..n * p],
            count: o,
            rows: c,
            pairs: p,
        };
        (columns, &mut self.product[..n * n])
    }

    /// Root `s`'s product, [`Self::split`]'s, into the root Hessian's term
    /// `into`, weighted by `v_s` (none for the columns alone), and its
    /// z·H_s·λ^x kept, each further column's too.
    pub fn add(&mut self, s: usize, v_s: f64, mut into: Option<&mut [f64]>) {
        let (nx, r) = (self.nx, self.roots);
        let n = nx + 1 + self.extra;
        for x in 0..nx {
            if let Some(into) = &mut into {
                for y in 0..nx {
                    into[x * nx + y] += v_s * self.product[x * n + y];
                }
            }
            self.scalars[r + s + r * x] = self.product[nx * n + x];
            for e in 0..self.extra {
                self.scalars[r * (1 + nx) + e * r * nx + s + r * x] =
                    self.product[(nx + 1 + e) * n + x];
            }
        }
    }

    /// H′ and H″ into `terms`, the coordinates' block of the dynamic terms
    /// ([`DYNAMIC_TERMS`], `n_c²` each), and the field's block of them
    /// into `field_terms` (`n_c × 3` each): a_r from z and the roots' g_r
    /// `g` (`casscf_response`'s), with the CASSCF's `df_hessian`'s stacks'
    /// E_s^(x) + V_nn^x and z·g_r^(x) `(energy_x, z_g_x)`, the response's
    /// g_s·λ^x `g_lambda` and the kept z·H_r·λ^x, by
    /// [`dynamic_hessian::corrections`] at `weights` and the roots'
    /// `energies`; with no `weights`, the control with the corrections off
    /// (W′ = W″ = 0), both blocks zero.
    pub fn corrections(
        &mut self,
        (weights, energies): (Option<DynamicWeights>, &[f64]),
        g: &[f64],
        (energy_x, z_g_x): (&[f64], &[f64]),
        g_lambda: &[f64],
        (terms, field_terms): (&mut [f64], &mut [f64]),
    ) {
        let Some(weights) = weights else {
            terms.fill(0.0);
            field_terms.fill(0.0);
            return;
        };
        let _corrections = scope!(info, "corrections");
        let (o, nx, r) = (self.parts.0, self.nx, energies.len());
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
        let z_o = &self.columns[nx * o..][..o];
        let (z_g, z_h_lambda) = self.scalars.split_at_mut(r);
        for (s, a) in z_g.iter_mut().enumerate() {
            *a = dot(z_o, &g[s * o..][..o]);
        }
        let h = dynamic_hessian::corrections(
            weights,
            &Roots {
                energies,
                energy_x,
                z_g,
                z_g_x,
                g_lambda,
                z_h_lambda,
            },
        );
        // The coordinates' block into the terms, the field's columns past
        // them into the field's terms; H′ and H″ at `x + n_x y`.
        let nc = (terms.len() / DYNAMIC_TERMS.len()).isqrt();
        let (x2, f2) = (nc * nc, nc * DIPOLE);
        let terms = terms.chunks_exact_mut(x2);
        let fields = field_terms.chunks_exact_mut(f2);
        for ((term, field), h) in terms.zip(fields).zip([&h.w_prime, &h.w_double_prime]) {
            for (at, e) in term.iter_mut().enumerate() {
                *e = h[at / nc + nx * (at % nc)];
            }
            for (at, e) in field.iter_mut().enumerate() {
                *e = h[at / DIPOLE + nx * (nc + at % DIPOLE)];
            }
        }
    }
}
