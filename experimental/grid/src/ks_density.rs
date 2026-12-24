//! A closed-shell Kohn-Sham density at points from a symmetric AO density
//! matrix D and the AOs of [`crate::ao`]: per point
//!
//! ```text
//! ρ   = Σ_μν D_μν φ_μ φ_ν,
//! ∇ρ  = Σ_μν D_μν (∇φ_μ φ_ν + φ_μ ∇φ_ν) = 2 Σ_μν D_μν ∇φ_μ φ_ν,
//! σ   = |∇ρ|²,
//! τ   = ½ Σ_μν D_μν ∇φ_μ · ∇φ_ν,
//! ```
//!
//! the second form of ∇ρ by D's symmetry, and τ with the ½ (libxc's and
//! PySCF's), so that `∫τ` is the kinetic energy `trace(D T)`. D is the total density matrix,
//! both spins (its `trace(D S)` is N), and is taken as given: no SCF.
//!
//! **One product serves both.** With `(φD)_ν = Σ_μ φ_μ D_μν` at a point,
//! `ρ = Σ_ν φ_ν (φD)_ν` and `∇ρ = 2 Σ_ν ∇φ_ν (φD)_ν`: one `n × nao` by
//! `nao × nao` product per chunk of `n` points, then a dot product per
//! point and component, so the `n nao²` work is done once whatever the
//! order. [`chunk`](crate::ks_density::chunk) leaves `φD` in the caller's
//! buffer for a consumer to reuse beside the chunk's AOs; a second
//! derivative order (`∇∇ρ = 2 Σ_ν (∇∇φ_ν (φD)_ν + ∇φ_ν ⊗ (∇φD)_ν)`) adds
//! its own `∇φ D` product beside this one.
//!
//! **τ when asked.** A meta-GGA's τ takes that second product, axis by
//! axis: `τ = ½ Σ_ν ∇φ_ν · (∇φD)_ν`, three more `n nao²` beside `φD`'s
//! one. [`density_with_tau`](crate::ks_density::density_with_tau) and
//! [`chunk_with_tau`](crate::ks_density::chunk_with_tau) return it with
//! order 1's three; the AO block they take is a GGA's, first derivatives.
//!
//! **Chunking.** [`density`](crate::ks_density::density) walks the points
//! in chunks of [`CHUNK`](crate::ks_density::CHUNK) on the caller's rayon
//! pool, each its AO block by [`Ao::eval_chunk`](crate::ao::Ao::eval_chunk) and then [`chunk`](crate::ks_density::chunk); no
//! array but the result grows with the points, and none with
//! `points × AOs` beyond one chunk's. Each entry is one point's
//! arithmetic in a fixed order, so the result does not depend on the
//! thread count or on the chunking.
//!
//! **The surviving AOs.** Every AO enters at every point, unless a caller
//! gives a cutoff ([`density_masked`](crate::ks_density::density_masked)
//! here, `ks::vxc_masked` and the rest by the same blocks): then each
//! chunk's AO block is over its [`Mask`](crate::ao::Mask)'s `n_kept` AOs
//! alone, and D's submatrix over them is copied out, so that `φD` costs
//! `n n_kept²`; [`chunk`](crate::ks_density::chunk) takes the two as it
//! takes the whole block and D. The terms left out are those of the pairs
//! with an AO, and each of its derivatives, below the cutoff at every point
//! of the chunk.

use std::borrow::Cow;

use rayon::prelude::*;

use crate::ao::{Ao, Mask, Screen, components};

/// The points one parallel task of [`density`] evaluates.
pub const CHUNK: usize = 128;

/// The highest derivative order of the density evaluated.
pub const MAX_ORDER: usize = 1;

/// The density, its gradient and its kinetic-energy density at a list of
/// points, in their order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Density {
    /// ρ at each point.
    pub rho: Vec<f64>,
    /// ∇ρ at each point; empty at order 0.
    pub grad: Vec<[f64; 3]>,
    /// σ = |∇ρ|² at each point; empty at order 0.
    pub sigma: Vec<f64>,
    /// τ = ½ Σ_μν D_μν ∇φ_μ · ∇φ_ν at each point; empty unless asked
    /// ([`density_with_tau`], [`chunk_with_tau`]).
    pub tau: Vec<f64>,
}

/// The density of `dm` (`nao × nao`, symmetric, either index order) through
/// derivative `order` (0: ρ; 1: ρ, ∇ρ and σ) at every one of `points`
/// (bohr), chunk by chunk on the caller's rayon pool (the module doc).
///
/// # Panics
///
/// If `order` is past [`MAX_ORDER`], or `dm` is not `nao × nao`.
#[must_use]
pub fn density(ao: &Ao<'_>, dm: &[f64], points: &[[f64; 3]], order: usize) -> Density {
    density_masked(ao, dm, points, order, None)
}

/// [`density`] with each chunk's work over the AOs whose values or
/// derivatives through `order` can exceed `cutoff` in it
/// ([`Ao::screen`]); at `None` over every AO, [`density`] itself.
///
/// # Panics
///
/// As [`density`], or if `cutoff` is not positive.
#[must_use]
pub fn density_masked(
    ao: &Ao<'_>,
    dm: &[f64],
    points: &[[f64; 3]],
    order: usize,
    cutoff: Option<f64>,
) -> Density {
    assert!(
        order <= MAX_ORDER,
        "the density's derivative order is 0 or 1"
    );
    walk(
        ao,
        dm,
        points,
        (order, 1),
        cutoff,
        |values, n, nao, dm, phi_d| chunk(values, n, nao, order, dm, phi_d),
    )
}

/// [`density`] at order 1 with τ beside it.
///
/// # Panics
///
/// If `dm` is not `nao × nao`.
#[must_use]
pub fn density_with_tau(ao: &Ao<'_>, dm: &[f64], points: &[[f64; 3]]) -> Density {
    walk(ao, dm, points, (1, components(1)), None, chunk_with_tau)
}

/// `chunk(values, n, nao, dm, products)` over the chunks of `points`,
/// `values` their AO block through `order` over the `nao` AOs `cutoff`
/// keeps, `dm` D over those and `products` a buffer of `n × nao × blocks`,
/// joined in their order.
fn walk(
    ao: &Ao<'_>,
    dm: &[f64],
    points: &[[f64; 3]],
    (order, blocks): (usize, usize),
    cutoff: Option<f64>,
    chunk: impl Fn(&[f64], usize, usize, &[f64], &mut [f64]) -> Density + Sync,
) -> Density {
    let nao = ao.nao();
    assert_eq!(dm.len(), nao * nao, "dm is nao × nao");
    let screened = Blocks::new(ao, order, cutoff);
    let parts: Vec<Density> = points
        .par_chunks(CHUNK)
        .map_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(values, products, sub), points| {
                let n = points.len();
                let kept = screened.eval(points, values);
                products.resize(n * kept.len() * blocks, 0.0);
                chunk(values, n, kept.len(), kept.restrict(dm, sub), products)
            },
        )
        .collect();
    let mut out = Density::default();
    for part in parts {
        out.rho.extend(part.rho);
        out.grad.extend(part.grad);
        out.sigma.extend(part.sigma);
        out.tau.extend(part.tau);
    }
    out
}

/// A grid's AO blocks chunk by chunk, every AO or each chunk's surviving
/// ones (module doc, "The surviving AOs").
pub(crate) struct Blocks<'a> {
    ao: &'a Ao<'a>,
    order: usize,
    screen: Option<Screen>,
}

impl<'a> Blocks<'a> {
    /// `ao`'s blocks through derivative `order`, each chunk's over the AOs
    /// that exceed `cutoff` in it, or over every AO at `None`.
    pub(crate) fn new(ao: &'a Ao<'a>, order: usize, cutoff: Option<f64>) -> Self {
        Self {
            ao,
            order,
            screen: cutoff.map(|cutoff| ao.screen(order, cutoff)),
        }
    }

    /// The block of one chunk of `points` into `values`, resized to it, and
    /// the AOs it is over.
    pub(crate) fn eval(&self, points: &[[f64; 3]], values: &mut Vec<f64>) -> Kept {
        let mask = self.screen.as_ref().map(|screen| screen.mask(points));
        let kept = Kept {
            nao: self.ao.nao(),
            mask,
        };
        values.resize(points.len() * kept.len() * components(self.order), 0.0);
        match &kept.mask {
            None => self.ao.eval_chunk(points, self.order, values),
            Some(mask) => self.ao.eval_chunk_masked(points, self.order, mask, values),
        }
        kept
    }
}

/// The AOs one chunk's block is over.
pub(crate) struct Kept {
    /// The basis's count.
    nao: usize,
    /// The surviving ones; every AO at `None`.
    mask: Option<Mask>,
}

impl Kept {
    /// How many there are.
    pub(crate) fn len(&self) -> usize {
        self.mask.as_ref().map_or(self.nao, |m| m.aos().len())
    }

    /// `m` (`nao × nao`) over these AOs, in `sub` where that is a
    /// submatrix.
    pub(crate) fn restrict<'m>(&self, m: &'m [f64], sub: &'m mut Vec<f64>) -> &'m [f64] {
        let Some(mask) = &self.mask else {
            return m;
        };
        sub.clear();
        for &nu in mask.aos() {
            let column = &m[self.nao * nu..][..self.nao];
            sub.extend(mask.aos().iter().map(|&mu| column[mu]));
        }
        sub
    }

    /// `values`, one per AO of the basis, at these AOs.
    pub(crate) fn of<'v, T: Copy>(&self, values: &'v [T]) -> Cow<'v, [T]> {
        match &self.mask {
            None => Cow::Borrowed(values),
            Some(mask) => mask.aos().iter().map(|&mu| values[mu]).collect(),
        }
    }

    /// Adds `part`'s lower triangle, over these AOs, to `v`'s (`nao ×
    /// nao`): the AOs ascend, so a lower entry lands on a lower one.
    pub(crate) fn scatter_lower(&self, part: &[f64], v: &mut [f64]) {
        let Some(mask) = &self.mask else {
            v.iter_mut().zip(part).for_each(|(s, p)| *s += p);
            return;
        };
        let kept = mask.aos();
        for (j, &nu) in kept.iter().enumerate() {
            let column = &mut v[self.nao * nu..][..self.nao];
            for (&mu, p) in kept.iter().zip(&part[kept.len() * j..]).skip(j) {
                column[mu] += p;
            }
        }
    }
}

/// The density of `dm` through `order` at one chunk of `n` points, from
/// their AOs already evaluated: `ao_chunk` in [`crate::ao`]'s layout for
/// these `n` points, of any AO order whose [`components`] reach
/// `components(order)` (an order-2 block serves order 1). `phi_d` (`n ×
/// nao`) is left holding `φD`, `phi_d[p + n ν] = Σ_μ φ_μ(r_p) D_μν`, every
/// entry written, so it can be reused from chunk to chunk without
/// clearing. Serial.
///
/// # Panics
///
/// If `order` is past [`MAX_ORDER`], `dm` is not `nao × nao`, `phi_d` is
/// not `n × nao`, or `ao_chunk` is not `n × nao` times a component count of
/// at least `components(order)`.
#[must_use]
pub fn chunk(
    ao_chunk: &[f64],
    n: usize,
    nao: usize,
    order: usize,
    dm: &[f64],
    phi_d: &mut [f64],
) -> Density {
    assert!(
        order <= MAX_ORDER,
        "the density's derivative order is 0 or 1"
    );
    assert_eq!(dm.len(), nao * nao, "dm is nao × nao");
    assert_eq!(phi_d.len(), n * nao, "phi_d is n × nao");
    let block = n * nao;
    assert!(
        ao_chunk.len() >= block * components(order) && ao_chunk.len().is_multiple_of(block),
        "ao_chunk is n × nao × at least components(order)"
    );
    let phi = &ao_chunk[..block];

    times_dm(phi, n, nao, dm, phi_d);
    let contract = |k: usize| contract(&ao_chunk[block * k..][..block], phi_d, n);
    let rho = contract(0);
    if order == 0 {
        return Density {
            rho,
            ..Density::default()
        };
    }
    let [gx, gy, gz] = [1, 2, 3].map(contract);
    let grad: Vec<[f64; 3]> = (0..n)
        .map(|p| [2.0 * gx[p], 2.0 * gy[p], 2.0 * gz[p]])
        .collect();
    let sigma = grad
        .iter()
        .map(|g| g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
        .collect();
    Density {
        rho,
        grad,
        sigma,
        tau: Vec::new(),
    }
}

/// [`chunk`] at order 1 with τ beside it: `phi_d` (`n × nao × 4`) is left
/// holding φD and then ∇φD, component k's `Σ_μ ∂_k φ_μ(r_p) D_μν` at
/// `p + n (ν + nao k)` as [`crate::ao`] lays ∇φ out, every entry written.
///
/// # Panics
///
/// As [`chunk`] at order 1, but `phi_d` is `n × nao × components(1)`.
#[must_use]
pub fn chunk_with_tau(
    ao_chunk: &[f64],
    n: usize,
    nao: usize,
    dm: &[f64],
    phi_d: &mut [f64],
) -> Density {
    let block = n * nao;
    assert_eq!(
        phi_d.len(),
        block * components(1),
        "phi_d is n × nao × components(1)"
    );
    let (phi_d, grad_phi_d) = phi_d.split_at_mut(block);
    let mut density = chunk(ao_chunk, n, nao, 1, dm, phi_d);
    let mut tau = vec![0.0; n];
    for k in 0..3 {
        let grad = &ao_chunk[block * (k + 1)..][..block];
        let grad_d = &mut grad_phi_d[block * k..][..block];
        times_dm(grad, n, nao, dm, grad_d);
        for (t, v) in tau.iter_mut().zip(contract(grad, grad_d, n)) {
            *t += 0.5 * v;
        }
    }
    density.tau = tau;
    density
}

/// `out = values D` (`values` and `out` each `n × nao`), column by column:
/// column ν is `Σ_μ D_μν` (column μ of `values`).
fn times_dm(values: &[f64], n: usize, nao: usize, dm: &[f64], out: &mut [f64]) {
    for (nu, out) in out.chunks_exact_mut(n.max(1)).take(nao).enumerate() {
        out.fill(0.0);
        for mu in 0..nao {
            let d = dm[mu + nao * nu];
            if d == 0.0 {
                continue;
            }
            for (o, &v) in out.iter_mut().zip(&values[n * mu..][..n]) {
                *o += d * v;
            }
        }
    }
}

/// `Σ_ν a_ν b_ν` at every one of `n` points, over the columns of `a` and
/// `b` in their order.
fn contract(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut sum = vec![0.0; n];
    let width = n.max(1);
    for (a, b) in a.chunks_exact(width).zip(b.chunks_exact(width)) {
        for ((s, &v), &w) in sum.iter_mut().zip(a).zip(b) {
            *s += v * w;
        }
    }
    sum
}
