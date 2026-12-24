//! The exchange-correlation response matrices of a pair of trial densities:
//! at a fixed ground state `(D_a, D_b)`, the linear change of
//! [`uks::vxc`](crate::uks::vxc)'s two matrices along symmetric
//! `(δD_a, δD_b)`, PySCF's `numint.nr_uks_fxc`: [`crate::ks_kernel`] for two
//! spins. With `V_s = Σ_g w_g [ vrho_s φ_μ φ_ν + u_s · ∇(φ_μ φ_ν) ]`,
//! `u_s = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s'` ([`crate::uks`]), and `ρ_s` and
//! `∇ρ_s` linear in `D_s`,
//!
//! ```text
//! f_s[δD_a, δD_b]_μν = Σ_g w_g [ δvrho_s φ_μ φ_ν + δu_s · ∇(φ_μ φ_ν) ],
//! δσ_ss  = 2 ∇ρ_s · δ∇ρ_s,      δσ_ab = ∇ρ_a · δ∇ρ_b + ∇ρ_b · δ∇ρ_a,
//! δvrho_s = Σ_t v2rho2_st δρ_t + Σ_x v2rhosigma_s,x δσ_x,
//! δvsigma_x = Σ_t v2rhosigma_t,x δρ_t + Σ_y v2sigma2_xy δσ_y,
//! δu_s = 2 δvsigma_ss ∇ρ_s + δvsigma_ab ∇ρ_s'
//!      + 2 vsigma_ss δ∇ρ_s + vsigma_ab δ∇ρ_s',      s' the other spin,
//! ```
//!
//! t over the two spins and x, y over `aa, ab, bb`, the second partials
//! [`XcSpin2`](crate::xc::XcSpin2)'s; an LDA's is `v2rho2`'s two terms alone.
//! Each `f_s` is contracted as [`crate::ks_kernel`] contracts its own. A
//! hybrid's is its semilocal part's; its exact exchange is the caller's.
//!
//! The grid and the AOs are fixed. It is the second derivative of the
//! quadrature's `E_xc`, so `Σ_s ⟨A_s, f_s[B]⟩ = Σ_s ⟨B_s, f_s[A]⟩` to
//! rounding.
//!
//! **A closed shell**, `D_a = D_b = D/2`: at `(δD/2, δD/2)` both matrices are
//! [`KsKernel::apply`](crate::ks_kernel::KsKernel::apply)'s at δD, the singlet
//! response. At `(δD/2, −δD/2)` they are one matrix and its negative, the
//! triplet response, which no closed-shell partial holds.
//!
//! **What is held and what is evaluated again** is
//! [`crate::ks_kernel`]'s:
//! [`UksKernel::new`](crate::uks_kernel::UksKernel::new) walks the grid once
//! and keeps 3 second partials a point for an LDA, and for a GGA 15, its 3
//! vsigmas and each spin's ∇ρ, 24 values;
//! [`UksKernel::apply`](crate::uks_kernel::UksKernel::apply) evaluates each
//! chunk's AO block anew, one for both spins. The order, the independence of
//! the thread count and the exact symmetry are [`crate::ks`]'s.
//!
//! **As a spin kernel**, `(δD_a, δD_b) -> (δF_a, δF_b)` of
//! [`fb_host_scf::ucphf::SpinKernel`]:
//!
//! ```ignore
//! let kernel = UksKernel::new(&grid, &ao, [&scf.alpha.density, &scf.beta.density], functional);
//! let mut apply = |a: &[f64], b: &[f64]| kernel.apply([a, b]).into();
//! polarizability(&scf, &basis, Some(&mut apply), &options)?;
//! ```

use std::ops::Range;

use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::ks::{mirror, order};
use crate::ks_density::{CHUNK, Density};
use crate::ks_kernel::add_potential;
use crate::molecule::MolecularGrid;
use crate::uks::{densities, gradient_partials, point};
use crate::xc::{Functional, XcSpin, XcSpin2};

/// The chunks [`UksKernel::apply`] runs in parallel before adding their
/// sums, so that it holds at most this many partial pairs of matrices.
const GROUP: usize = 64;

/// The exchange-correlation kernel of one functional at one pair of
/// ground-state spin densities, on one grid (module doc).
pub struct UksKernel<'a> {
    grid: &'a MolecularGrid,
    ao: &'a Ao<'a>,
    order: usize,
    /// Each chunk of [`CHUNK`] points' ground state, in point order.
    chunks: Vec<Partials>,
}

/// What the response takes of the ground state at a run of points.
pub(crate) struct Partials {
    /// `v2rho2` at each point: `a a`, `a b`, `b b`.
    rho2: Vec<[f64; 3]>,
    /// What a GGA takes beside it at each point; empty for an LDA.
    gga: Vec<Gga>,
}

/// One point's ground state, as a GGA's response takes it beside `v2rho2`:
/// [`XcSpin`]'s and [`XcSpin2`]'s partials, and `[∇ρ_a, ∇ρ_b]`.
struct Gga {
    vsigma: [f64; 3],
    v2rhosigma: [f64; 6],
    v2sigma2: [f64; 6],
    grad: [[f64; 3]; 2],
}

impl Gga {
    /// The changes of `[vrho_a, vrho_b]` and `[u_a, u_b]` that those of the
    /// two ρ and ∇ρ make (module doc), `rho2` the point's `v2rho2`.
    fn change(
        &self,
        rho2: [f64; 3],
        d_rho: [f64; 2],
        d_grad: [[f64; 3]; 2],
    ) -> ([f64; 2], [[f64; 3]; 2]) {
        let dot = |s: usize, t: usize| -> f64 {
            (0..3).map(|k| self.grad[s][k] * d_grad[t][k]).sum::<f64>()
        };
        let d_sigma = [2.0 * dot(0, 0), dot(0, 1) + dot(1, 0), 2.0 * dot(1, 1)];
        let over_sigma = |c: [f64; 3]| -> f64 { (0..3).map(|x| c[x] * d_sigma[x]).sum() };
        let [a_aa, a_ab, a_bb, b_aa, b_ab, b_bb] = self.v2rhosigma;
        let [aa_aa, aa_ab, aa_bb, ab_ab, ab_bb, bb_bb] = self.v2sigma2;
        let own = lda_change(rho2, d_rho);
        let d_vrho = [
            own[0] + over_sigma([a_aa, a_ab, a_bb]),
            own[1] + over_sigma([b_aa, b_ab, b_bb]),
        ];
        let d_vsigma = [
            a_aa * d_rho[0] + b_aa * d_rho[1] + over_sigma([aa_aa, aa_ab, aa_bb]),
            a_ab * d_rho[0] + b_ab * d_rho[1] + over_sigma([aa_ab, ab_ab, ab_bb]),
            a_bb * d_rho[0] + b_bb * d_rho[1] + over_sigma([aa_bb, ab_bb, bb_bb]),
        ];
        let partials = gradient_partials(d_vsigma, self.grad);
        let gradients = gradient_partials(self.vsigma, d_grad);
        let d_u = [0, 1].map(|s| [0, 1, 2].map(|k| partials[s][k] + gradients[s][k]));
        (d_vrho, d_u)
    }
}

/// `Σ_t v2rho2_st δρ_t` of each spin s, the whole of an LDA's `δvrho_s`.
fn lda_change([aa, ab, bb]: [f64; 3], [a, b]: [f64; 2]) -> [f64; 2] {
    [aa * a + ab * b, ab * a + bb * b]
}

impl Partials {
    /// The functional's value at each of `density`'s points, and what the
    /// response keeps of them; `density` through [`order`]`(functional)`.
    pub(crate) fn new(density: &[Density; 2], functional: Functional) -> (Vec<XcSpin>, Self) {
        let n = density[0].rho.len();
        let mut out = Self {
            rho2: Vec::with_capacity(n),
            gga: Vec::new(),
        };
        let xc = (0..n)
            .map(|p| {
                let (rho, sigma) = point(density, p);
                let (xc, second) = functional.eval_spin2(rho, sigma);
                let XcSpin2 {
                    v2rho2,
                    v2rhosigma,
                    v2sigma2,
                } = second;
                out.rho2.push(v2rho2);
                if order(functional) > 0 {
                    out.gga.push(Gga {
                        vsigma: xc.vsigma,
                        v2rhosigma,
                        v2sigma2,
                        grad: [density[0].grad[p], density[1].grad[p]],
                    });
                }
                xc
            })
            .collect();
        (xc, out)
    }

    /// Per spin, each point's `w δvrho_s` and `w δu_s`, the latter empty for
    /// an LDA, as [`crate::uks::potential`] gives V's own: the first-order
    /// change along `d_rho = [δρ_a, δρ_b]` and `d_grad = [δ∇ρ_a, δ∇ρ_b]`,
    /// each over the points (an LDA reads no `d_grad`). The weight multiplies
    /// last: far out a second partial near the largest f64 meets a change as
    /// small.
    pub(crate) fn change(
        &self,
        weights: &[f64],
        d_rho: [&[f64]; 2],
        d_grad: [&[[f64; 3]]; 2],
    ) -> [(Vec<f64>, Vec<[f64; 3]>); 2] {
        let mut out = [0, 1].map(|_| (Vec::with_capacity(weights.len()), Vec::new()));
        for (p, (&w, &rho2)) in weights.iter().zip(&self.rho2).enumerate() {
            let d_rho = d_rho.map(|d| d[p]);
            let (d_vrho, d_u) = match self.gga.get(p) {
                None => (lda_change(rho2, d_rho), None),
                Some(gga) => {
                    let (d_vrho, d_u) = gga.change(rho2, d_rho, d_grad.map(|d| d[p]));
                    (d_vrho, Some(d_u))
                }
            };
            for (s, (wv, wu)) in out.iter_mut().enumerate() {
                wv.push(w * d_vrho[s]);
                wu.extend(d_u.map(|u| u[s].map(|u| w * u)));
            }
        }
        out
    }
}

/// A worker's buffers: a chunk's AO block and each spin's `φD_s`.
type Buffers = (Vec<f64>, [Vec<f64>; 2]);

impl<'a> UksKernel<'a> {
    /// The kernel of `functional` at `dms = [D_a, D_b]` (each `nao × nao`,
    /// symmetric, either index order) on `grid`, `ao` the AOs of the basis
    /// they are in.
    ///
    /// # Panics
    ///
    /// If either of `dms` is not `nao × nao`.
    pub fn new(
        grid: &'a MolecularGrid,
        ao: &'a Ao<'a>,
        dms: [&[f64]; 2],
        functional: Functional,
    ) -> Self {
        let mut kernel = Self {
            grid,
            ao,
            order: order(functional),
            chunks: Vec::new(),
        };
        kernel.check(dms);
        kernel.chunks = (0..grid.points.len().div_ceil(CHUNK))
            .into_par_iter()
            .map_init(Buffers::default, |buffers, c| {
                Partials::new(&kernel.densities(c, dms, buffers), functional).1
            })
            .collect();
        kernel
    }

    /// `[f_a, f_b]` at `dds = [δD_a, δD_b]` (each `nao × nao`, symmetric,
    /// either index order), each `nao × nao`, symmetric exactly.
    ///
    /// # Panics
    ///
    /// If either of `dds` is not `nao × nao`.
    #[must_use]
    pub fn apply(&self, dds: [&[f64]; 2]) -> [Vec<f64>; 2] {
        self.check(dds);
        let nao = self.ao.nao();
        let mut out = [0, 1].map(|_| vec![0.0; nao * nao]);
        let chunks: Vec<usize> = (0..self.chunks.len()).collect();
        for group in chunks.chunks(GROUP) {
            let parts: Vec<[Vec<f64>; 2]> = group
                .par_iter()
                .map_init(Buffers::default, |buffers, &c| self.chunk(c, dds, buffers))
                .collect();
            for part in &parts {
                for (out, part) in out.iter_mut().zip(part) {
                    out.iter_mut().zip(part).for_each(|(s, p)| *s += p);
                }
            }
        }
        for f in &mut out {
            mirror(f, nao);
        }
        out
    }

    fn check(&self, matrices: [&[f64]; 2]) {
        let nao = self.ao.nao();
        for m in matrices {
            assert_eq!(m.len(), nao * nao, "each density matrix is nao × nao");
        }
    }

    /// Chunk `c`'s points.
    fn range(&self, c: usize) -> Range<usize> {
        c * CHUNK..((c + 1) * CHUNK).min(self.grid.points.len())
    }

    /// Each spin's density of `matrices` over chunk `c`, whose AO block is
    /// left in the worker's buffers.
    fn densities(
        &self,
        c: usize,
        matrices: [&[f64]; 2],
        (values, phi_d): &mut Buffers,
    ) -> [Density; 2] {
        let (range, nao) = (self.range(c), self.ao.nao());
        let n = range.len();
        values.resize(n * nao * components(self.order), 0.0);
        self.ao
            .eval_chunk(&self.grid.points[range], self.order, values);
        densities(values, n, nao, self.order, matrices, phi_d)
    }

    /// Chunk `c`'s contribution to the lower triangles at `dds`.
    fn chunk(&self, c: usize, dds: [&[f64]; 2], buffers: &mut Buffers) -> [Vec<f64>; 2] {
        let [a, b] = self.densities(c, dds, buffers);
        let (range, nao) = (self.range(c), self.ao.nao());
        let n = range.len();
        let weights = &self.grid.weights[range];
        let change = self.chunks[c].change(weights, [&a.rho, &b.rho], [&a.grad, &b.grad]);
        let (values, phi_d) = buffers;
        [0, 1].map(|s| {
            let (wv, wu) = &change[s];
            let mut f = vec![0.0; nao * nao];
            // φ δD_s's buffer, which δρ_s no longer needs, takes B_s.
            add_potential(values, n, nao, wv, wu, &mut phi_d[s], &mut f);
            f
        })
    }
}
