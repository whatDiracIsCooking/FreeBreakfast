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
//! - **The per-root scalars** ([`fb_mcscf::dynamic_hessian::Roots`]):
//!   a_r = z·g_r over the orbital rows, z·g_r^(x) over each root's one-hot
//!   right-hand sides and E_s^(x) + V_nn^x (`casscf_df_hessian`'s, which
//!   folds the first as each root's run ends), g_s·λ^x (the `woodbury` module's) and
//!   z·H_r·λ^x; then H′ and H″, the terms [`DYNAMIC_TERMS`], by
//!   [`fb_mcscf::dynamic_hessian::corrections`] at the converged energies.
//!
//! z on the host is Σ_s v_s of `casscf_response`'s roots' z_s, as the
//! response mixes it. In a module of its own beside the step, which would
//! pass its length's cap with it.

use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::scope;
use fb_mcscf::dynamic_hessian::{self, Roots};
use fb_mcscf::dynamic_weights::DynamicWeights;

use super::CasscfDfHessianOutput;
use super::files::{CasscfHessianResponseOutput, FIELD_TERMS};
use super::sa_field::Columns;
use super::sa_response::RESPONSE_TERMS;
use crate::steps::GPU0;
use crate::steps::casscf::gradient::response::CasscfResponseOutput;
use crate::steps::hessian_response::DIPOLE;

/// The terms dynamic weights add past a state average's four, in the
/// order [`CasscfHessianResponseOutput::terms`] holds them: H′, the W′
/// cross terms, and H″, the W″ term.
///
/// [`CasscfHessianResponseOutput::terms`]: super::files::CasscfHessianResponseOutput::terms
pub(super) const DYNAMIC_TERMS: [&str; 2] = ["dynamic_first", "dynamic_second"];

/// The mix's tenants of the step's pinned scratch: Λ and z, `n_x + 1`
/// columns in Λ's layout ([`Columns`]), `n_x` the coordinates' and the
/// field's; one root's product over them, `(n_x + 1)²`; the roots' one-hot
/// weights, `nroots²`; and the per-root scalars, a_r, `nroots`, then
/// z·H_r·λ^x, `nroots × n_x`.
pub(super) struct Spans {
    columns: Span<f64>,
    product: Span<f64>,
    one_hot: Span<f64>,
    scalars: Span<f64>,
}

/// [`Spans`] carved but the one-hot weights, then filled
/// ([`Mix::fill`]).
pub(super) struct Mix<'a> {
    columns: PinnedScratch<'a, f64>,
    /// One root's Λ and z against Λ and z, `(n_x + 1)²`.
    product: PinnedScratch<'a, f64>,
    scalars: PinnedScratch<'a, f64>,
    roots: usize,
    /// A column's parts: the packed pairs, the CI rows (`nroots · dim`)
    /// and every pair's rotation.
    parts: (usize, usize, usize),
    nx: usize,
}

impl Spans {
    /// The tenants after what `pinned` holds, for `nx` CP columns (the coordinates', then the field's) of
    /// `parts` (the packed pairs, the CI rows and the pairs) and `roots`
    /// roots.
    pub(super) fn new(
        pinned: &mut Layout,
        (count, rows, pairs): (usize, usize, usize),
        (nx, roots): (usize, usize),
    ) -> Spans {
        let size = count + rows + pairs;
        Spans {
            columns: pinned.span((nx + 1) * size),
            product: pinned.span((nx + 1) * (nx + 1)),
            one_hot: pinned.span(roots * roots),
            scalars: pinned.span(roots * (1 + nx)),
        }
    }

    /// The tenants carved from `scratch` on gpu0, and apart from them the
    /// roots' one-hot weights, root s's at `s nroots`, written in.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub(super) fn carve<'a>(self, scratch: &'a Lease<'_>) -> (Mix<'a>, PinnedScratch<'a, f64>) {
        let mut one_hot = scratch.pinned(GPU0, self.one_hot);
        let r = one_hot.len().isqrt();
        for (at, e) in one_hot.iter_mut().enumerate() {
            *e = if at % r == at / r { 1.0 } else { 0.0 };
        }
        let mix = Mix {
            columns: scratch.pinned(GPU0, self.columns),
            product: scratch.pinned(GPU0, self.product),
            scalars: scratch.pinned(GPU0, self.scalars),
            parts: (0, 0, 0),
            nx: 0,
            roots: r,
        };
        (mix, one_hot)
    }
}

impl Mix<'_> {
    /// Λ's columns `lambda` and the mix's z, Σ_s v_s of `response`'s roots'
    /// z_s at its v, the column past Λ's, written in.
    pub(super) fn fill(&mut self, lambda: &Columns<'_>, response: &CasscfResponseOutput) {
        let (o, c, p) = (lambda.count, lambda.rows, lambda.pairs);
        let nx = lambda.orbital.len() / o;
        (self.parts, self.nx) = ((o, c, p), nx);
        let (v, r) = (response.mix(), self.roots);
        let (orbital, rest) = self.columns.split_at_mut((nx + 1) * o);
        let (ci, theta) = rest.split_at_mut((nx + 1) * c);
        let [z_o, z_c, z_theta, _] = response.roots();
        for (to, from, part, len) in [
            (orbital, lambda.orbital, z_o, o),
            (ci, lambda.ci, z_c, c),
            (theta, lambda.theta, z_theta, p),
        ] {
            to[..nx * len].copy_from_slice(from);
            let z = &mut to[nx * len..(nx + 1) * len];
            for (k, e) in z.iter_mut().enumerate() {
                *e = (0..r).map(|s| v[s] * part[s * len + k]).sum();
            }
        }
    }

    /// Λ with z the column past its own, in Λ's layout, and a root's
    /// product over them to be written.
    pub(super) fn split(&mut self) -> (Columns<'_>, &mut [f64]) {
        let ((o, c, p), n) = (self.parts, self.nx + 1);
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
    /// `into`, weighted by `v_s`, and its z·H_s·λ^x kept.
    pub(super) fn add(&mut self, s: usize, v_s: f64, into: &mut [f64]) {
        let (nx, r) = (self.nx, self.roots);
        let n = nx + 1;
        for x in 0..nx {
            for y in 0..nx {
                into[x * nx + y] += v_s * self.product[x * n + y];
            }
            self.scalars[r + s + r * x] = self.product[nx * n + x];
        }
    }

    /// H′ and H″ into `out`'s last two terms and the field's block of them
    /// into its last two field terms: a_r from z and `response`'s
    /// g_r, with `stacks`' z·g_r^(x) and E_s^(x) + V_nn^x, `out`'s g_s·λ^x
    /// and the kept z·H_r·λ^x, by [`dynamic_hessian::corrections`] at
    /// `weights` and the roots' `energies`.
    pub(super) fn corrections(
        &mut self,
        (weights, energies): (DynamicWeights, &[f64]),
        response: &CasscfResponseOutput,
        stacks: &CasscfDfHessianOutput,
        out: &mut CasscfHessianResponseOutput,
    ) {
        let _corrections = scope!(info, "corrections");
        let (o, nx, r) = (self.parts.0, self.nx, energies.len());
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
        let z_o = &self.columns[nx * o..][..o];
        let g = response.roots()[3];
        let (z_g, z_h_lambda) = self.scalars.split_at_mut(r);
        for (s, a) in z_g.iter_mut().enumerate() {
            *a = dot(z_o, &g[s * o..][..o]);
        }
        let h = dynamic_hessian::corrections(
            weights,
            &Roots {
                energies,
                energy_x: stacks.energy_x(),
                z_g,
                z_g_x: stacks.z_g_x(),
                g_lambda: &out.g_lambda,
                z_h_lambda,
            },
        );
        // The coordinates' block into the terms, the field's columns past
        // them into the field's terms; H′ and H″ at `x + n_x y`.
        let nc = out.response.len().isqrt();
        let (x2, f2) = (nc * nc, nc * DIPOLE);
        let terms = out.terms[RESPONSE_TERMS.len() * x2..].chunks_exact_mut(x2);
        let fields = out.field_terms[FIELD_TERMS.len() * f2..].chunks_exact_mut(f2);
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
