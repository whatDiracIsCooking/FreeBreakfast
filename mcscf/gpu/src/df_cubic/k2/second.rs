//! The second-order values' arrays of [`k2_z`](super::k2_z) at one
//! coordinate, and the CI directions they read.

use std::borrow::Cow;

use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::spans::{AverageTenants, Shape};
use super::{GPU0, K2Average, K2Inputs};
use crate::cubic::densities::{self, STENCIL};
use crate::derivative::{self, Point};
use crate::sa_terms::{self, Transition};
use crate::third_derivative::Rotations;
use crate::zvector::rotating_pairs;
use crate::{OP_N, as_i32, home};

/// What every manager's pass of the group takes: the manager and its
/// guards, the walk's tenants and the CI tables, and every coordinate's AO
/// S^x and h^x on the host with M¹ on gpu0.
pub(super) struct Passes<'p, 'h, 'w, 's, 'd> {
    pub(super) manager: &'p EriManager,
    pub(super) dims: &'p EriDims,
    pub(super) bases: (&'p BasisSet, &'p BasisSet),
    pub(super) held: &'p mut Held<'h>,
    pub(super) walk: &'p mut derivative::Tenants<'w>,
    pub(super) sigma: &'p mut Sigma<'s>,
    pub(super) sets: (&'p DeviceStringSet<'d>, &'p DeviceStringSet<'d>),
    pub(super) s_x: &'p [f64],
    pub(super) h_x: &'p [f64],
    pub(super) m1: Part<'p, f64>,
}

/// One coordinate of [`second_order`]: λ^z's `column`, its pairs unpacked
/// K_λ and τ^z on gpu0 (`n_mo²` each), and the stencil's step `h`.
#[derive(Clone, Copy)]
pub(super) struct Coordinate<'a> {
    pub(super) column: &'a [f64],
    pub(super) kappa_lambda: Part<'a, f64>,
    pub(super) tau: Part<'a, f64>,
    pub(super) h: f64,
}

/// One coordinate's second-order arrays, [`AverageTenants`]' carved.
struct Carved<'a, 't> {
    terms: &'a mut sa_terms::Tenants<'t>,
    /// K_z, `n_mo²`.
    k_z: Part<'a, f64>,
    product: &'a mut DeviceScratch<'t, f64>,
    moved: &'a mut DeviceScratch<'t, f64>,
    rdms: &'a mut DeviceScratch<'t, f64>,
    h_base: &'a mut Option<PinnedScratch<'t, f64>>,
    halves: &'a [f64],
    /// `c ± ½ A_z c`.
    plus_z: &'a [f64],
    minus_z: &'a [f64],
    /// [`densities::ci_rows`]' two `2 R` vectors.
    up: &'a [f64],
    down: &'a [f64],
    /// T̄_z, T̄_λ and ½ g_st, each γ then Γ.
    t_z: &'a mut [f64],
    t_z2: &'a mut [f64],
    t_lambda: &'a mut [f64],
    t_lambda2: &'a mut [f64],
    half: &'a mut [f64],
    half2: &'a mut [f64],
    /// The F^\[x\] stacks: the CI side's along K_z, the product's along
    /// it, g_st's, then each point's along K_z and at T̄_z.
    side: &'a mut [f64],
    along_product: &'a mut [f64],
    half_fock: &'a mut [f64],
    along: &'a mut [f64],
    at_t: &'a mut [f64],
}

/// F^\[x\] along `kappa` at `point`'s RDMs into `fock` (`3 n_atom n_mo²`),
/// [`derivative::Tenants::fock_rotated`] over runs of at most `most` of
/// the `atoms` atoms.
///
/// # Errors
/// `fock_rotated`'s.
#[track_caller]
pub(super) fn fock_along(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    atoms: usize,
    most: usize,
    point: &Point<'_>,
    kappa: Part<'_, f64>,
    fock: &mut [f64],
) -> Status {
    let (n2, m2) = (passes.dims.n_ao * passes.dims.n_ao, kappa.len());
    for start in (0..atoms).step_by(most) {
        let end = (start + most).min(atoms);
        passes.walk.fock_rotated(
            passes.manager,
            (passes.dims, passes.bases),
            &mut *passes.held,
            start..end,
            &passes.h_x[3 * start * n2..3 * end * n2],
            passes.m1,
            point,
            kappa,
            &mut fock[3 * start * m2..3 * end * m2],
        )?;
    }
    Ok(())
}

/// The second-order values' arrays at one coordinate (the module's),
/// into `at`.
///
/// T̄_λ by z_c along λ^z's column at the average, ḡ + T̄_λ up and F^\[x\]
/// along K_z there, the product's generator and F^\[x\] along it, ½ g_st
/// and its F^\[x\] at C; then, at a nonzero step, each [`STENCIL`]
/// point's orbitals C (1 + s_k K_λ), its F^\[x\] along K_z and T̄_z with
/// its F^\[x\] there, and the explicit side's orbitals C (1 + s_k (K_λ +
/// τ^z)). `at` holds the roots, z's direction, `c ± ½ A_z c` and K_z
/// already.
///
/// # Errors
/// The passes', an enqueue's and a read's.
#[track_caller]
pub(super) fn second_order(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    shape: Shape,
    at: &mut AverageTenants<'_>,
    input: &K2Inputs<'_>,
    average: &K2Average<'_>,
    coordinate: &Coordinate<'_>,
) -> Status {
    let Shape {
        n,
        m,
        a,
        count,
        dim,
        roots,
        atoms,
        rotations,
        ..
    } = shape;
    let (m2, a2, lr, r2) = (m * m, a * a, dim * roots, roots * roots);
    let (ga, stride) = (a2 + a.pow(4), 3 * atoms * m2);
    let (ni, mi) = (as_i32(n)?, as_i32(m)?);
    let point = average.point;
    let AverageTenants {
        terms,
        kappa_z,
        product,
        moved,
        rdms,
        h_ci,
        h_base,
        h_rdms,
        h_stacks,
        halves,
        ..
    } = at;
    let ci = h_ci.as_mut().expect("the roots' host end is home");
    let (c, rest) = ci.split_at_mut(lr);
    let (d_lambda, rest) = rest.split_at_mut(lr);
    let (theta_lambda, rest) = rest.split_at_mut(r2);
    let (d_z, rest) = rest.split_at_mut(lr);
    let (theta_z, rest) = rest.split_at_mut(r2);
    let (plus_z, rest) = rest.split_at_mut(lr);
    let (minus_z, rest) = rest.split_at_mut(lr);
    let (up, rest) = rest.split_at_mut(2 * lr);
    let down = &mut rest[..2 * lr];
    direction(
        &coordinate.column[count..],
        c,
        point.weights,
        rotations,
        d_lambda,
        theta_lambda,
    );
    densities::ci_rows(c, (d_lambda, theta_lambda), (d_z, theta_z), (up, down));
    let (t_z, rest) = h_rdms.split_at_mut(a2);
    let (t_z2, rest) = rest.split_at_mut(ga - a2);
    let (t_lambda, rest) = rest.split_at_mut(a2);
    let (t_lambda2, rest) = rest.split_at_mut(ga - a2);
    let (half, rest) = rest.split_at_mut(a2);
    let half2 = &mut rest[..ga - a2];
    let (side, rest) = h_stacks.split_at_mut(stride);
    let (along_product, rest) = rest.split_at_mut(stride);
    let (half_fock, rest) = rest.split_at_mut(stride);
    let (along, at_t) = rest.split_at_mut(STENCIL.len() * stride);
    let mut carved = Carved {
        terms,
        k_z: part(&*kappa_z, 0, m2),
        product,
        moved,
        rdms,
        h_base,
        halves: &halves[..],
        plus_z,
        minus_z,
        up,
        down,
        t_z,
        t_z2,
        t_lambda,
        t_lambda2,
        half,
        half2,
        side,
        along_product,
        half_fock,
        along,
        at_t,
    };
    transition_lambda(
        passes,
        shape,
        input,
        average,
        coordinate.column,
        &mut carved,
    )?;
    ci_side(passes, shape, average, &mut carved)?;
    product_side(passes, shape, average, coordinate.kappa_lambda, &mut carved)?;
    half_transition(passes, input, average, &mut carved)?;
    if coordinate.h == 0.0 {
        return Ok(());
    }
    stencil_points(passes, shape, average, coordinate, &mut carved)?;
    explicit_side(passes.held, shape, ni, mi, average, coordinate, &mut carved)
}

/// T̄_λ by z_c along λ^z's `column` at the average, its F^\[x\] dropped
/// into the CI side's stack.
#[track_caller]
fn transition_lambda(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    shape: Shape,
    input: &K2Inputs<'_>,
    average: &K2Average<'_>,
    column: &[f64],
    carved: &mut Carved<'_, '_>,
) -> Status {
    let point = average.point;
    let head = shape.count + shape.dim * shape.roots;
    // T̄_λ, its F^[x] dropped into the CI side's stack.
    carved.terms.z_c(
        passes.manager,
        (passes.dims, passes.bases),
        &mut *passes.held,
        (&mut *passes.walk, &mut *passes.sigma, passes.sets),
        (passes.s_x, passes.h_x),
        passes.m1,
        point,
        input.active,
        &at_weights(column, head, point.weights, shape.rotations),
        Transition {
            gamma: &mut *carved.t_lambda,
            gamma2: &mut *carved.t_lambda2,
            fock: &mut *carved.side,
        },
    )
}

/// The CI side: ḡ + T̄_λ up and F^\[x\] along K_z there.
#[track_caller]
fn ci_side(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    shape: Shape,
    average: &K2Average<'_>,
    carved: &mut Carved<'_, '_>,
) -> Status {
    let a2 = shape.a * shape.a;
    let ga = a2 + shape.a.pow(4);
    let point = average.point;
    // The CI side: F^[x] along K_z at ḡ + T̄_λ.
    let mut base = home(&mut *carved.h_base, "CI side's upload");
    for (i, to) in base[..ga].iter_mut().enumerate() {
        let bar = if i < a2 {
            average.rdms.0[i]
        } else {
            average.rdms.1[i - a2]
        };
        *to = bar
            + if i < a2 {
                carved.t_lambda[i]
            } else {
                carved.t_lambda2[i - a2]
            };
    }
    base = turn_read!(
        passes
            .held
            .gpu(GPU0)
            .stream()
            .upload(&mut part_mut(&mut *carved.rdms, 0, ga), base)?
    )?;
    *carved.h_base = Some(base);
    let at_side = Point {
        rdms: (part(&*carved.rdms, 0, a2), part(&*carved.rdms, a2, ga - a2)),
        ..*point
    };
    fock_along(
        passes,
        shape.atoms,
        shape.most,
        &at_side,
        carved.k_z,
        &mut *carved.side,
    )
}

/// The product's generator −K_z − ½ \[K_λ, K_z\] and F^\[x\] along it at
/// ḡ.
#[track_caller]
fn product_side(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    shape: Shape,
    average: &K2Average<'_>,
    kappa_lambda: Part<'_, f64>,
    carved: &mut Carved<'_, '_>,
) -> Status {
    // The product: −K_z − ½ [K_λ, K_z], F^[x] along it at ḡ.
    densities::product(
        passes.held.gpu(GPU0),
        (kappa_lambda, carved.k_z),
        &mut *carved.product,
    )?;
    fock_along(
        passes,
        shape.atoms,
        shape.most,
        average.point,
        part(&*carved.product, 0, shape.m * shape.m),
        &mut *carved.along_product,
    )
}

/// g_st and F^\[x\] there at C, halved.
#[track_caller]
fn half_transition(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    input: &K2Inputs<'_>,
    average: &K2Average<'_>,
    carved: &mut Carved<'_, '_>,
) -> Status {
    let point = average.point;
    // g_st and F^[x] there at C, halved.
    carved.terms.transition(
        passes.manager,
        (passes.dims, passes.bases),
        &mut *passes.held,
        (&mut *passes.walk, &mut *passes.sigma, passes.sets),
        (passes.s_x, passes.h_x),
        passes.m1,
        point,
        (point.c, Some(input.active)),
        (carved.halves, carved.up, carved.down),
        Transition {
            gamma: &mut *carved.half,
            gamma2: &mut *carved.half2,
            fock: &mut *carved.half_fock,
        },
    )?;
    for x in (carved.half.iter_mut())
        .chain(carved.half2.iter_mut())
        .chain(carved.half_fock.iter_mut())
    {
        *x *= 0.5;
    }
    Ok(())
}

/// Each [`STENCIL`] point: C (1 + s_k K_λ), T̄_z and F^\[x\] there, and
/// F^\[x\] along K_z.
#[track_caller]
fn stencil_points(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    shape: Shape,
    average: &K2Average<'_>,
    coordinate: &Coordinate<'_>,
    carved: &mut Carved<'_, '_>,
) -> Status {
    let (nm, stride) = (shape.n * shape.m, 3 * shape.atoms * shape.m * shape.m);
    let point = average.point;
    // Each point: C (1 + s_k K_λ), T̄_z and F^[x] there, F^[x] along K_z.
    for (k, &(offset, _, _)) in STENCIL.iter().enumerate() {
        densities::displace(
            passes.held.gpu(GPU0),
            (point.c, coordinate.kappa_lambda),
            offset * coordinate.h,
            &mut part_mut(&mut *carved.moved, k * nm, nm),
        )?;
        let orbitals = part(&*carved.moved, k * nm, nm);
        carved.terms.transition(
            passes.manager,
            (passes.dims, passes.bases),
            &mut *passes.held,
            (&mut *passes.walk, &mut *passes.sigma, passes.sets),
            (passes.s_x, passes.h_x),
            passes.m1,
            point,
            (orbitals, None),
            (point.weights, carved.plus_z, carved.minus_z),
            Transition {
                gamma: &mut *carved.t_z,
                gamma2: &mut *carved.t_z2,
                fock: &mut carved.at_t[k * stride..][..stride],
            },
        )?;
        let displaced = Point {
            c: orbitals,
            ..*point
        };
        fock_along(
            passes,
            shape.atoms,
            shape.most,
            &displaced,
            carved.k_z,
            &mut carved.along[k * stride..][..stride],
        )?;
    }
    Ok(())
}

/// The explicit side's orbitals C (1 + s_k (K_λ + τ^z)) at the points of
/// nonzero explicit weight, `ni` and `mi` `n_ao` and `n_mo`.
#[track_caller]
fn explicit_side(
    held: &mut Held<'_>,
    shape: Shape,
    ni: i32,
    mi: i32,
    average: &K2Average<'_>,
    coordinate: &Coordinate<'_>,
    carved: &mut Carved<'_, '_>,
) -> Status {
    let nm = shape.n * shape.m;
    let point = average.point;
    // The explicit side: C (1 + s_k (K_λ + τ^z)).
    let gpu = held.gpu(GPU0);
    let explicit = STENCIL.iter().filter(|&&(_, we, _)| we != 0.0);
    for (j, &(offset, _, _)) in explicit.enumerate() {
        let s = offset * coordinate.h;
        let mut to = part_mut(&mut *carved.moved, (STENCIL.len() + j) * nm, nm);
        densities::displace(gpu, (point.c, coordinate.kappa_lambda), s, &mut to)?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            mi,
            s,
            &point.c,
            ni,
            &coordinate.tau,
            mi,
            1.0,
            &mut to,
            ni,
        )?;
    }
    Ok(())
}

/// `column` in the layout `sa_terms::Tenants::z_c` takes, Θ at the rotating
/// pairs alone past `head`: an equal pair's transition Σ_r w_r is
/// antisymmetric in it, zero.
pub(super) fn at_weights<'a>(
    column: &'a [f64],
    head: usize,
    weights: &[f64],
    rotations: Rotations,
) -> Cow<'a, [f64]> {
    if rotations == Rotations::Unequal || rotating_pairs(weights).all(|rotates| rotates) {
        return Cow::Borrowed(column);
    }
    let theta = (column[head..].iter().zip(rotating_pairs(weights)))
        .filter_map(|(&value, rotates)| rotates.then_some(value));
    Cow::Owned(column[..head].iter().copied().chain(theta).collect())
}

/// A column's CI rows and Θ (`column`, past its pairs) at `weights` as
/// [`densities::ci_rows`]' direction over the roots `roots`: `d` the rows
/// taken off every root, `theta` Θ R × R, Θ_sr at `s + R r`, from the
/// slots at the pairs `rotations` keeps (`sa_terms::Tenants::z_c`'s dc).
pub(super) fn direction(
    column: &[f64],
    roots: &[f64],
    weights: &[f64],
    rotations: Rotations,
    d: &mut [f64],
    theta: &mut [f64],
) {
    let nr = weights.len();
    let (lr, dim) = (roots.len(), roots.len() / nr);
    d.copy_from_slice(&column[..lr]);
    for r in 0..nr {
        for s in 0..nr {
            let c_s = &roots[s * dim..][..dim];
            let d_r = &mut d[r * dim..][..dim];
            let overlap: f64 = c_s.iter().zip(&*d_r).map(|(x, y)| x * y).sum();
            for (to, x) in d_r.iter_mut().zip(c_s) {
                *to -= overlap * x;
            }
        }
    }
    theta.fill(0.0);
    let mut slots = column[lr..].iter();
    let pairs = (0..nr).flat_map(|low| (low + 1..nr).map(move |high| (low, high)));
    for ((low, high), rotates) in pairs.zip(rotations.pairs(weights)) {
        if rotates && let Some(&value) = slots.next() {
            theta[high + nr * low] = value;
            theta[low + nr * high] = -value;
        }
    }
}

/// `Σ_s Θ_sr c_s` added to each root r's block of `into`, the roots `roots`
/// and Θ [`direction`]'s.
pub(super) fn rotate(roots: &[f64], theta: &[f64], into: &mut [f64]) {
    let nr = theta.len().isqrt();
    let dim = roots.len() / nr;
    for r in 0..nr {
        for s in 0..nr {
            let weight = theta[s + nr * r];
            for (to, c_s) in into[r * dim..][..dim]
                .iter_mut()
                .zip(&roots[s * dim..][..dim])
            {
                *to += weight * c_s;
            }
        }
    }
}
