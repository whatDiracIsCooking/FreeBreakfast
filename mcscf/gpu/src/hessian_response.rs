//! The CP-CASSCF response's pieces both the Hessian's stacks and its
//! response read (`docs/casscf_hessian.md`, "The dipole derivative",
//! "Steps"): a state average's root's response terms by name
//! ([`RESPONSE_TERMS`]), Λ's columns on the host ([`Columns`]), and the
//! field's products on gpu0, h^F = Cᵀ r_c C ([`integrals`]) and the
//! connection −Σ W^F S^x ([`connection`]). Written from the safe wrappers
//! alone; its tenants are the caller's carve.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::r_moment::moment_into;

use crate::{OP_N, OP_T};

const GPU0: usize = 0;
/// The dipole's components, the field's three.
pub(crate) const DIPOLE: usize = 3;

/// The response terms of a state average's root, in the order the
/// response's terms hold them.
pub const RESPONSE_TERMS: [&str; 4] = ["lxlambda_lambda", "root_hessian", "third", "rotation"];

/// Λ on the host: λ_o (`count` a column), λ_c (`R L` a column) and Θ (a
/// rotating pair a column), and their parts' lengths a column.
pub struct Columns<'s> {
    /// λ_o, `count` a column.
    pub orbital: &'s [f64],
    /// λ_c, `rows` a column.
    pub ci: &'s [f64],
    /// Θ, `pairs` a column.
    pub theta: &'s [f64],
    /// The orbital part's length a column, the packed pairs'.
    pub count: usize,
    /// The CI part's length a column, `R L`.
    pub rows: usize,
    /// The rotating pairs, Θ's length a column.
    pub pairs: usize,
}

impl<'s> Columns<'s> {
    /// Λ's `(λ_o, λ_c, Θ)` over `nx` columns, `(count, R L)` its orbital
    /// and CI parts' lengths a column.
    pub fn new(
        (orbital, ci, theta): (&'s [f64], &'s [f64], &'s [f64]),
        (count, rows): (usize, usize),
        nx: usize,
    ) -> Columns<'s> {
        Columns {
            orbital,
            ci,
            theta,
            count,
            rows,
            pairs: theta.len() / nx,
        }
    }
}

impl Columns<'_> {
    /// A column's doubles in the operator's layout.
    pub fn size(&self) -> usize {
        self.count + self.rows + self.pairs
    }

    /// Column `x` into `to` in the operator's layout.
    pub fn pack(&self, x: usize, to: &mut [f64]) {
        let (o, c) = (self.count, self.rows);
        to[..o].copy_from_slice(&self.orbital[x * o..][..o]);
        to[o..o + c].copy_from_slice(&self.ci[x * c..][..c]);
        to[o + c..self.size()].copy_from_slice(&self.theta[x * self.pairs..][..self.pairs]);
    }

    /// Column `x` against the covector `y` in the operator's layout.
    pub fn dot(&self, x: usize, y: &[f64]) -> f64 {
        let (o, c, p) = (self.count, self.rows, self.pairs);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
        dot(&self.orbital[x * o..][..o], &y[..o])
            + dot(&self.ci[x * c..][..c], &y[o..o + c])
            + dot(&self.theta[x * p..][..p], &y[o + c..o + c + p])
    }
}

/// gpu0's tenants of the field's products, the caller's carve: r_c then
/// W^F, `3 n_ao²`; a product's, `n_ao × n_mo`; h^F then sym(F^\[F\]),
/// `3 n_mo²`.
pub type Device<'l> = [DeviceScratch<'l, f64>; 3];

/// h^F = Cᵀ r_c C of the three components, `n_mo²` each in C's columns,
/// read to the host through `h_h`: the dipole integrals of `basis` about
/// `origin` on `pool` into `h_r`, then two products a component on gpu0 at
/// the orbitals `c`, `n_ao × n_mo`. Each host end is handed back home, so
/// a later call reuses it.
///
/// # Errors
/// An enqueue's, a product's or the read's failure.
///
/// # Panics
/// If a host end is not home: an earlier call failed partway.
pub fn integrals<'l>(
    (basis, pool, origin): (&BasisSet, &HostPool, [f64; 3]),
    held: &mut Held<'_>,
    [r, product, h]: &mut Device<'_>,
    (home_r, home_h): (
        &mut Option<PinnedScratch<'l, f64>>,
        &mut Option<PinnedScratch<'l, f64>>,
    ),
    (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
) -> Status {
    let (n2, m2) = (n * n, m * m);
    let mut h_r = home_r.take().expect("r_c's host end is home");
    let h_h = home_h.take().expect("h^F's host end is home");
    pool.install(|| moment_into(basis, origin, 1, &mut h_r[..DIPOLE * n2]));
    let gpu = held.gpu(GPU0);
    *home_r = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(r, 0, DIPOLE * n2), h_r)?
    )?);
    // In range: the derivative's stacks hold 3 n_mo² in an i32
    // (the step's budget), and n_ao is n_mo.
    let (ni, mi) = (n as i32, m as i32);
    for k in 0..DIPOLE {
        let mut t = part_mut(product, 0, n * m);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &part(r, k * n2, n2),
            ni,
            c,
            ni,
            0.0,
            &mut t,
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ni,
            1.0,
            c,
            ni,
            &part(product, 0, n * m),
            ni,
            0.0,
            &mut part_mut(h, k * m2, m2),
            mi,
        )?;
    }
    let read = gpu.stream().download(h_h, &part(h, 0, DIPOLE * m2))?;
    *home_h = Some(turn_read!(read)?);
    Ok(())
}

/// The field's connection `−Σ_μν W^F_μν S^x_μν` into `into`, element
/// `(x, c)` at `3 x + c`: W^F = C sym(F^\[F\]) Cᵀ of the field's stacks
/// `fock` (`n_mo²` a component) on gpu0 at the orbitals `c`, then each
/// coordinate's S^x of `s_x` (`n_ao²` a coordinate) against it on the host,
/// through the host ends `h_f` and `h_w`, each handed back home.
///
/// # Errors
/// An enqueue's, a product's or the read's failure.
///
/// # Panics
/// If a host end is not home: an earlier call failed partway.
pub fn connection<'l>(
    held: &mut Held<'_>,
    [w, product, sym]: &mut Device<'_>,
    (home_f, home_w): (
        &mut Option<PinnedScratch<'l, f64>>,
        &mut Option<PinnedScratch<'l, f64>>,
    ),
    (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
    (fock, s_x): (&[f64], &[f64]),
    into: &mut [f64],
) -> Status {
    let (n2, m2) = (n * n, m * m);
    let mut h_f = home_f.take().expect("sym(F^[F])'s host end is home");
    let h_w = home_w.take().expect("W^F's host end is home");
    for k in 0..DIPOLE {
        let (from, to) = (&fock[k * m2..][..m2], &mut h_f[k * m2..][..m2]);
        for q in 0..m {
            for p in 0..m {
                to[p + m * q] = 0.5 * (from[p + m * q] + from[q + m * p]);
            }
        }
    }
    let gpu = held.gpu(GPU0);
    *home_f = Some(turn_read!(
        gpu.stream()
            .upload(&mut part_mut(sym, 0, DIPOLE * m2), h_f)?
    )?);
    // In range: as `integrals`'.
    let (ni, mi) = (n as i32, m as i32);
    for k in 0..DIPOLE {
        let mut t = part_mut(product, 0, n * m);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            mi,
            1.0,
            c,
            ni,
            &part(sym, k * m2, m2),
            mi,
            0.0,
            &mut t,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            mi,
            1.0,
            &part(product, 0, n * m),
            ni,
            c,
            ni,
            0.0,
            &mut part_mut(w, k * n2, n2),
            ni,
        )?;
    }
    let read = gpu.stream().download(h_w, &part(w, 0, DIPOLE * n2))?;
    let h_w = turn_read!(read)?;
    for (at, e) in into.iter_mut().enumerate() {
        let (x, k) = (at / DIPOLE, at % DIPOLE);
        let (s, w) = (&s_x[x * n2..][..n2], &h_w[k * n2..][..n2]);
        *e = -s.iter().zip(w).map(|(s, w)| s * w).sum::<f64>();
    }
    *home_w = Some(h_w);
    Ok(())
}
