//! Solves for what dynamic weights add to a state average's Z-vector, on
//! gpu0 (`docs/casscf_gradient.md`, "Dynamic weights").
//!
//! With the weights w_r(E) of [`crate::dynamic_weights`] the orbitals'
//! stationarity `Σ_r w_r g_r = 0` moves with the energies too, and a
//! functional with orbital gradient b (root I's g_I) takes the multipliers
//! `z = −(H̃ + G W′ᵀ Gᵀ)⁻¹ b`, `G = [g_r]` the roots' orbital gradients as
//! columns, H̃ the CI-relaxed Hessian at the converged weights. By Woodbury,
//! with Y_r = H̃⁻¹ g_r and the `R × R` M = GᵀY,
//!
//! ```text
//! (1 + M W′ᵀ) a = −Yᵀ b        u = W′ᵀ a        v = e_I + u
//! ```
//!
//! and the result is the fixed-weight Lagrangian at the converged weights
//! for the functional plus Σ_s u_s E_s: for root I's gradient, the mix v,
//! whose multipliers are Σ_s v_s z_s of the roots' own.
//!
//! 1. **The roots' solves** ([`Tenants::solve`]): one
//!    [`zvector::Tenants::solve`] a root, at right-hand side g_r, so that
//!    z_o,r = −Y_r and z_c,r, Θ_r are root r's multipliers.
//! 2. **The correction** ([`Tenants::correction`]): `−M = Z_oᵀ G` and
//!    `−Yᵀb = Z_oᵀ b` by one GEMM and one GEMV on gpu0 and one read, then
//!    W′ ([`DynamicWeights::jacobian`]), a by an LU with partial pivoting
//!    of the small system on the host, and u. u sums to 0, since W′'s rows
//!    do, so v sums to 1.
//! 3. **The mix** ([`Tenants::mix`]; for a functional's multipliers
//!    moved by its own u, [`Tenants::correct`]): `Σ_s v_s (z_o,s, z_c,s, Θ_s)` by two
//!    GEMVs and on the host, with no further solve (the equations are
//!    linear), what `crate::gradient`'s Lagrangian takes as its multipliers.
//!
//! A singular `1 + M W′ᵀ`, a pivot of its LU at or under 1e-12 of its
//! largest element, is refused, naming β: the fixed point of the weights
//! is then not isolated.
//!
//! **Its scratch is the caller's step scratch**: [`Spans::new`] lays out
//! the Z-vector's and, past them, `R (R + 1)` on gpu0 and pinned for the
//! dots and v; z_o, z_c and Θ are the caller's.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::dynamic_weights::DynamicWeights;
use crate::relaxed_hessian::RelaxedHessian;
use crate::zvector::{self, Solved};
use crate::{OP_N, OP_T, as_i32, home};

/// The GPU the solves and the dots run on: the privileged one.
const GPU0: usize = 0;

/// A pivot of `1 + M W′ᵀ` at or under this share of its largest element
/// is singular: M's dots are of solves held to about 1e-10, so a smaller
/// pivot is under what they resolve.
const SINGULAR: f64 = 1e-12;

/// The tenants of the caller's scratch: the Z-vector's, and the dots'.
pub struct Spans {
    zvector: zvector::Spans,
    count: usize,
    roots: usize,
    dots: Span<f64>,
    h_dots: Span<f64>,
}

/// The tenants carved from a lease for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    zvector: zvector::Tenants<'a>,
    count: usize,
    roots: usize,
    /// −M, R × R, then −Yᵀb; or v.
    dots: DeviceScratch<'a, f64>,
    h_dots: Option<PinnedScratch<'a, f64>>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for
    /// `count` packed pairs and `n_roots` roots: [`zvector::Spans::new`]'s,
    /// then `n_roots (n_roots + 1)` on gpu0 and pinned.
    #[debug_requires(le!(1, count) && le!(1, n_roots), "a pair and a root")]
    #[debug_requires(
        fits_i32!(count.checked_mul(n_roots + 1)),
        "the roots' gradients and z_o fit a 32-bit index"
    )]
    pub fn new(device: &mut Layout, pinned: &mut Layout, count: usize, n_roots: usize) -> Self {
        let dots = n_roots * (n_roots + 1);
        Self {
            zvector: zvector::Spans::new(device, pinned, count, n_roots),
            count,
            roots: n_roots,
            dots: device.span(dots),
            h_dots: pinned.span(dots),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            zvector: self.zvector.carve(scratch),
            count: self.count,
            roots: self.roots,
            dots: scratch.device(GPU0, self.dots),
            h_dots: Some(scratch.pinned(GPU0, self.h_dots)),
        }
    }
}

impl Tenants<'_> {
    /// H̃'s probe column ([`zvector::Tenants::probe`]), once, then every
    /// root's multipliers at its own right-hand side: root r's z_o,
    /// z_c and Θ ([`zvector::Tenants::solve`]'s) at g_r, the `count` from
    /// `r count` of `gradients`, into `z_o` from `r count`, `z_c` from
    /// `r B` (B = `z_c.len() / R`, a root's full layout over every root)
    /// and `theta` from `r P` (P = R (R − 1) / 2), on `relaxed` with
    /// `diagonal` H's diagonal over the pairs, each to `tolerance`; each
    /// solve's report, in the roots' order.
    ///
    /// # Errors
    /// The probe's `Divergence` for a singular or saddle H̃, and the first
    /// solve's error, as [`zvector::Tenants::solve`]'s.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(
        le!(self.count * self.roots, gradients.len())
            && le!(self.count * self.roots, z_o.len())
            && eq!(z_c.len() % self.roots, 0)
            && eq!(theta.len(), self.roots * self.roots * (self.roots - 1) / 2),
        "the gradients and z_o hold the pairs a root, z_c a block a root and theta a \
         rotation a pair of roots a root"
    )]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        (gradients, diagonal): (&impl DeviceSlice<f64>, &[f64]),
        tolerance: f64,
        (z_o, z_c): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        theta: &mut [f64],
    ) -> Result<Vec<Solved>> {
        let (n, r) = (self.count, self.roots);
        let block = z_c.len() / r;
        let pairs = r * (r - 1) / 2;
        self.zvector.probe(held, relaxed, diagonal, tolerance)?;
        (0..r)
            .map(|root| {
                self.zvector.solve(
                    held,
                    relaxed,
                    (&part(gradients, root * n, n), diagonal),
                    tolerance,
                    (
                        &mut part_mut(z_o, root * n, n),
                        &mut part_mut(z_c, root * block, block),
                    ),
                    &mut theta[root * pairs..][..pairs],
                )
            })
            .collect()
    }

    /// u, the correction to a functional's mix (the module's), for the
    /// functional's orbital gradient `b` over the packed pairs: `gradients`
    /// G and `z_o` the roots' z_o,r = −Y_r, side by side as
    /// [`Tenants::solve`] leaves them, the roots at `energies` and the
    /// weights `weights`' at them. M_rs = −g_r · z_o,s; for root I's
    /// gradient b is g_I and v = e_I + u.
    ///
    /// # Errors
    /// `Numerical` naming β for a singular `1 + M W′ᵀ`; an enqueue's or
    /// the read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(
        le!(self.count * self.roots, gradients.len())
            && le!(self.count * self.roots, z_o.len())
            && le!(self.count, b.len())
            && eq!(energies.len(), self.roots),
        "the gradients and z_o hold the pairs a root, b the pairs, and an energy a root"
    )]
    pub fn correction(
        &mut self,
        held: &mut Held<'_>,
        (weights, energies): (DynamicWeights, &[f64]),
        (gradients, z_o): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        b: &impl DeviceSlice<f64>,
    ) -> Result<Vec<f64>> {
        let (n, r) = (self.count, self.roots);
        // `Spans::new`'s contract held count (R + 1) within an i32.
        let (ni, ri) = (as_i32(n)?, as_i32(r)?);
        let gpu = held.gpu(GPU0);
        let z = part(z_o, 0, n * r);
        let mut minus_m = part_mut(&mut self.dots, 0, r * r);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ri,
            ni,
            1.0,
            &z,
            ni,
            &part(gradients, 0, n * r),
            ni,
            0.0,
            &mut minus_m,
            ri,
        )?;
        let mut minus_yb = part_mut(&mut self.dots, r * r, r);
        gpu.gemv(
            OP_T,
            ni,
            ri,
            1.0,
            &z,
            ni,
            &part(b, 0, n),
            0.0,
            &mut minus_yb,
        )?;
        let host = home(&mut self.h_dots, "dots");
        let host = turn_read!(
            gpu.stream()
                .download(host, &part(&self.dots, 0, r * (r + 1)))?
        )?;
        let u = correct(&host[..r * (r + 1)], weights, energies);
        self.h_dots = Some(host);
        u
    }

    /// The mix `v`'s multipliers, Σ_s v_s of the roots' as
    /// [`Tenants::solve`] leaves them in `roots`' z_o, z_c and Θ, into
    /// `into`'s: z_o over the pairs, z_c a root's block (B, as there) and Θ
    /// a rotation a pair of roots.
    ///
    /// # Errors
    /// An enqueue's or the upload's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(
        eq!(v.len(), self.roots)
            && le!(self.count * self.roots, roots.0.len())
            && le!(self.count, into.0.len())
            && eq!(roots.1.len() % self.roots, 0)
            && le!(roots.1.len() / self.roots, into.1.len())
            && fits_i32!(Some(roots.1.len()))
            && eq!(roots.2.len(), self.roots * into.2.len())
            && eq!(into.2.len(), self.roots * (self.roots - 1) / 2),
        "a weight a root, z_o's and z_c's blocks a root, and Θ a rotation a pair of roots a root"
    )]
    pub fn mix(
        &mut self,
        held: &mut Held<'_>,
        v: &[f64],
        roots: (Part<'_, f64>, Part<'_, f64>, &[f64]),
        into: (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut [f64],
        ),
    ) -> Status {
        self.combine(
            held,
            v,
            Multipliers {
                z_o: roots.0,
                z_c: roots.1,
                theta: roots.2,
            },
            Mixed {
                z_o: into.0,
                z_c: into.1,
                theta: into.2,
            },
            0.0,
        )
    }

    /// A functional's multipliers at dynamic weights from its fixed-weight
    /// ones (`docs/casscf_gradient.md`, "Dynamic weights"): u for its
    /// orbital right-hand side `b` over the packed pairs, as
    /// [`Tenants::correction`] takes `weights` at `energies`, G `gradients`
    /// and the roots' multipliers `roots` (z_o, z_c and Θ as
    /// [`Tenants::solve`] leaves them); then `Σ_s u_s` of the roots'
    /// added into `into`'s z_o, z_c and Θ, the functional's solve at b,
    /// which by linearity makes them the solve at `b + G u` without one.
    /// u back, summing to 0, which the functional takes as `Σ_s u_s E_s`.
    ///
    /// # Errors
    /// [`Tenants::correction`]'s (`Numerical` naming β for a singular
    /// system), an enqueue's or the upload's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(
        le!(self.count * self.roots, gradients.len())
            && le!(self.count * self.roots, roots.0.len())
            && le!(self.count, b.len())
            && eq!(energies.len(), self.roots)
            && le!(self.count, into.0.len())
            && eq!(roots.1.len() % self.roots, 0)
            && le!(roots.1.len() / self.roots, into.1.len())
            && fits_i32!(Some(roots.1.len()))
            && eq!(roots.2.len(), self.roots * into.2.len())
            && eq!(into.2.len(), self.roots * (self.roots - 1) / 2),
        "the gradients and z_o hold the pairs a root, b the pairs, an energy a root, z_c's \
         blocks a root, and Θ a rotation a pair of roots a root"
    )]
    pub fn correct(
        &mut self,
        held: &mut Held<'_>,
        (weights, energies): (DynamicWeights, &[f64]),
        (gradients, b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        roots: (Part<'_, f64>, Part<'_, f64>, &[f64]),
        into: (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut [f64],
        ),
    ) -> Result<Vec<f64>> {
        let u = self.correction(held, (weights, energies), (gradients, &roots.0), b)?;
        self.combine(
            held,
            &u,
            Multipliers {
                z_o: roots.0,
                z_c: roots.1,
                theta: roots.2,
            },
            Mixed {
                z_o: into.0,
                z_c: into.1,
                theta: into.2,
            },
            1.0,
        )?;
        Ok(u)
    }

    /// `into` = `Σ_s v_s` of `roots`' plus `beta` times `into` (at 0
    /// overwritten), as [`Tenants::mix`] lays them out; its contract and
    /// [`Tenants::correct`]'s hold the lengths.
    fn combine(
        &mut self,
        held: &mut Held<'_>,
        v: &[f64],
        roots: Multipliers<'_>,
        into: Mixed<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
        beta: f64,
    ) -> Status {
        let (n, r) = (self.count, self.roots);
        let block = roots.z_c.len() / r;
        // `Spans::new`'s contract held count (R + 1), and this one B R,
        // within an i32.
        let (ni, ri, bi) = (as_i32(n)?, as_i32(r)?, as_i32(block)?);
        let gpu = held.gpu(GPU0);
        let mut host = home(&mut self.h_dots, "dots");
        host[..r].copy_from_slice(v);
        let mut at = part_mut(&mut self.dots, 0, r);
        host = turn_read!(gpu.stream().upload(&mut at, host)?)?;
        self.h_dots = Some(host);
        let v_device = part(&self.dots, 0, r);
        gpu.gemv(
            OP_N,
            ni,
            ri,
            1.0,
            &part(&roots.z_o, 0, n * r),
            ni,
            &v_device,
            beta,
            &mut part_mut(into.z_o, 0, n),
        )?;
        gpu.gemv(
            OP_N,
            bi,
            ri,
            1.0,
            &roots.z_c,
            bi,
            &v_device,
            beta,
            &mut part_mut(into.z_c, 0, block),
        )?;
        let pairs = into.theta.len();
        for (k, theta) in into.theta.iter_mut().enumerate() {
            // At beta 0 Θ is overwritten, as BLAS overwrites C, never read.
            let kept = if beta == 0.0 { 0.0 } else { beta * *theta };
            *theta = kept
                + (0..r)
                    .map(|s| v[s] * roots.theta[s * pairs + k])
                    .sum::<f64>();
        }
        Ok(())
    }
}

/// The roots' multipliers as [`Tenants::solve`] leaves them: z_o and z_c side by side on gpu0,
/// and Θ on the host.
struct Multipliers<'s> {
    z_o: Part<'s, f64>,
    z_c: Part<'s, f64>,
    theta: &'s [f64],
}

/// Where a mix of the roots' multipliers goes: z_o over the pairs, z_c a root's block and Θ a
/// rotation a pair of roots.
struct Mixed<'m, O, C> {
    z_o: &'m mut O,
    z_c: &'m mut C,
    theta: &'m mut [f64],
}

/// u from the dots `dots` read back ([`Tenants::correction`]'s:
/// `dots[s + R t] = z_o,s · g_t = −M_ts`, then `−Yᵀb`), at `weights`' W′
/// at `energies`: A = 1 + M W′ᵀ, `A_rt = δ_rt + Σ_s M_rs W′_ts`, a from
/// `A a = −Yᵀb`, and `u = W′ᵀ a`.
fn correct(dots: &[f64], weights: DynamicWeights, energies: &[f64]) -> Result<Vec<f64>> {
    let r = energies.len();
    let w = weights.jacobian(energies);
    let mut a: Vec<f64> = (0..r * r)
        .map(|at| {
            let (row, t) = (at % r, at / r);
            let m_w: f64 = (0..r).map(|s| -dots[s + r * row] * w[t + r * s]).sum();
            f64::from(u8::from(row == t)) + m_w
        })
        .collect();
    let mut x = dots[r * r..r * (r + 1)].to_vec();
    if !lu_solve(&mut a, &mut x, r) {
        return Err(Error::numerical(format!(
            "mcscf: the dynamic weights' 1 + M W′ᵀ is singular at dynamic_weights_beta = {:e}: \
             the weights' fixed point is not isolated",
            weights.beta()
        )));
    }
    Ok((0..r)
        .map(|s| (0..r).map(|row| w[row + r * s] * x[row]).sum())
        .collect())
}

/// The CP-CASSCF block solve's Woodbury step
/// (`docs/casscf_hessian.md`, "Dynamic weights"), on the host: for each
/// R-row column g of `rhs` (Gᵀ λ₀'s), b from `(1 + M W′) b = g`,
/// `(M W′)_rt = Σ_q M_rq W′_qt` over the column-major R × R `m` and
/// `w_prime`, and `W′ b` into the same column of `into`; `lu` and `x` its
/// R × R and R of work. `beta` is the weights' β, which a refusal names.
///
/// # Errors
/// `Numerical` naming β for a singular `1 + M W′` (a pivot of its LU at or
/// under 1e-12 of its largest element): the weights' fixed point is not
/// isolated.
#[debug_requires(
    eq!(m.len(), x.len() * x.len())
        && eq!(w_prime.len(), m.len())
        && eq!(lu.len(), m.len())
        && eq!(rhs.len() % x.len(), 0)
        && eq!(into.len(), rhs.len()),
    "M, W′ and the LU are R × R, and rhs and into R-row columns"
)]
pub(crate) fn woodbury(
    (m, w_prime): (&[f64], &[f64]),
    beta: f64,
    rhs: &[f64],
    (lu, x): (&mut [f64], &mut [f64]),
    into: &mut [f64],
) -> Result<()> {
    let r = x.len();
    for (g, c) in rhs.chunks_exact(r).zip(into.chunks_exact_mut(r)) {
        for (at, a) in lu.iter_mut().enumerate() {
            let (row, col) = (at % r, at / r);
            let mw: f64 = (0..r).map(|q| m[row + r * q] * w_prime[q + r * col]).sum();
            *a = f64::from(u8::from(row == col)) + mw;
        }
        x.copy_from_slice(g);
        if !lu_solve(lu, x, r) {
            return Err(Error::numerical(format!(
                "mcscf: the CP-CASSCF's 1 + M W′ is singular at \
                 dynamic_weights_beta = {beta:e}: the weights' fixed point is not \
                 isolated"
            )));
        }
        for (row, c) in c.iter_mut().enumerate() {
            *c = (0..r).map(|q| w_prime[row + r * q] * x[q]).sum();
        }
    }
    Ok(())
}

/// x ← A⁻¹ x for the `n × n` column-major `a`, by Gaussian elimination
/// with partial pivoting, `a` overwritten; false when a pivot is at or
/// under 1e-12 of A's largest element.
// Not `fb_core::dense::solve`: its singular floor is n ε of A's largest, this
// one SINGULAR of it.
#[debug_requires(
    eq!(a.len(), n * n) && eq!(x.len(), n),
    "A is n × n and x one column of it"
)]
pub fn lu_solve(a: &mut [f64], x: &mut [f64], n: usize) -> bool {
    let floor = SINGULAR * max_abs(a);
    for k in 0..n {
        let pivot = (k..n).fold(k, |p, i| {
            if a[i + n * k].abs() > a[p + n * k].abs() {
                i
            } else {
                p
            }
        });
        if a[pivot + n * k].abs() <= floor {
            return false;
        }
        if pivot != k {
            for j in 0..n {
                a.swap(k + n * j, pivot + n * j);
            }
            x.swap(k, pivot);
        }
        for i in k + 1..n {
            let f = a[i + n * k] / a[k + n * k];
            for j in k..n {
                a[i + n * j] -= f * a[k + n * j];
            }
            x[i] -= f * x[k];
        }
    }
    for k in (0..n).rev() {
        let tail: f64 = (k + 1..n).map(|j| a[k + n * j] * x[j]).sum();
        x[k] = (x[k] - tail) / a[k + n * k];
    }
    true
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{correct, lu_solve, woodbury};
    use crate::dynamic_weights::DynamicWeights;

    /// The LU against a known solution with a pivot swap, and a singular
    /// system refused.
    #[test]
    fn lu_solves_and_refuses_a_singular_system() {
        // A = [[0, 2], [1, 1]] column-major, x = (1, 2): A x = (4, 3).
        let mut a = [0.0, 1.0, 2.0, 1.0];
        let mut x = [4.0, 3.0];
        assert!(lu_solve(&mut a, &mut x, 2));
        assert!(
            (x[0] - 1.0).abs() <= 1e-15 && (x[1] - 2.0).abs() <= 1e-15,
            "{x:?}"
        );
        let mut a = [1.0, 2.0, 2.0, 4.0];
        let mut x = [1.0, 1.0];
        assert!(!lu_solve(&mut a, &mut x, 2));
    }

    /// A singular 1 + M W′ᵀ is refused as `Numerical`, naming β: at two
    /// roots W′ = c K, K = [[1, −1], [−1, 1]], and M = −1 / (2c) makes
    /// it 1 − K / 2, of rank one. And a regular one's u sums to 0.
    #[test]
    fn a_singular_system_is_refused_naming_beta() {
        let weights = DynamicWeights::new(3.0).unwrap();
        let energies = [-1.2, -1.0];
        let c = weights.jacobian(&energies)[0];
        // dots hold −M, then −Yᵀb.
        let half = 1.0 / (2.0 * c);
        let e =
            correct(&[half, 0.0, 0.0, half, 1.0, 0.0], weights, &energies).expect_err("refused");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.message.contains("dynamic_weights_beta = 3e0"), "{e}");
        let u = correct(&[0.3, 0.1, 0.1, 0.2, 1.0, -0.5], weights, &energies).unwrap();
        assert!(u.iter().sum::<f64>().abs() <= 1e-15, "{u:?}");
    }

    /// The CP solve's singular 1 + M W′ is refused as `Numerical`, naming
    /// β, by the rank-one construction above (M = −1 / (2c)); a regular
    /// one's W′ b meets the system, column by column, and sums to 0.
    #[test]
    fn the_cp_solves_singular_system_is_refused_naming_beta() {
        let weights = DynamicWeights::new(3.0).unwrap();
        let w = weights.jacobian(&[-1.2, -1.0]);
        let half = 1.0 / (2.0 * w[0]);
        let (mut lu, mut x, mut into) = ([0.0; 4], [0.0; 2], [0.0; 4]);
        let rhs = [1.0, 0.0, 0.3, -0.7];
        let e = woodbury(
            (&[-half, 0.0, 0.0, -half], &w),
            weights.beta(),
            &rhs,
            (&mut lu, &mut x),
            &mut into,
        )
        .expect_err("refused");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.message.contains("1 + M W′ is singular"), "{e}");
        assert!(e.message.contains("dynamic_weights_beta = 3e0"), "{e}");

        let m = [0.4, -0.1, 0.2, 0.3];
        woodbury((&m, &w), weights.beta(), &rhs, (&mut lu, &mut x), &mut into).unwrap();
        // c = W′ b with b = g − M c from the system, so c + W′ M c = W′ g.
        for (g, c) in rhs.as_chunks::<2>().0.iter().zip(into.as_chunks::<2>().0) {
            assert!((c[0] + c[1]).abs() <= 1e-15, "{c:?}");
            let m_c: Vec<f64> = (0..2)
                .map(|row| (0..2).map(|q| m[row + 2 * q] * c[q]).sum())
                .collect();
            for row in 0..2 {
                let w_g: f64 = (0..2).map(|q| w[row + 2 * q] * g[q]).sum();
                let w_mc: f64 = (0..2).map(|q| w[row + 2 * q] * m_c[q]).sum();
                assert!((c[row] + w_mc - w_g).abs() <= 1e-13, "{c:?}");
            }
        }
    }
}
