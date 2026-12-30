//! The stages of [`k2`](super::k2())'s body at one coordinate, each
//! filling the tenants the next reads, and the run of values the group's
//! pass takes.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::congruence;

use super::second::{Coordinate, Passes, at_weights, direction, fock_along, rotate, second_order};
use super::spans::{AverageTenants, Shape};
use super::{GPU0, K2Average, K2Inputs, MOVED, STEP};
use crate::cubic::densities::{FirstOrder, STENCIL};
use crate::cubic::k2::Weighted;
use crate::cubic::{self};
use crate::orbital_pairs::Pairs;
use crate::sa_terms::{self, Transition};
use crate::third_derivative::Rotations;
use crate::{OP_N, OP_T, exy, hessian_explicit, home};

/// What every coordinate of a run reads: the layout's shape and pairs, the
/// weights `layout` the columns are laid out at, the inputs, the average's,
/// whether root I's own values run (`own`) and whether the stencil's
/// magnitudes alone are asked.
pub(super) struct Fixed<'a> {
    pub(super) shape: Shape,
    pub(super) pairs: Pairs,
    pub(super) layout: &'a [f64],
    pub(super) input: &'a K2Inputs<'a>,
    pub(super) average: Option<K2Average<'a>>,
    pub(super) own: bool,
    pub(super) magnitude: bool,
}

/// The tenants the stages fill and [`values`] reads, the walk's and the
/// group's pass's apart.
pub(super) struct Filled<'a, 't> {
    pub(super) terms: &'a mut sa_terms::Tenants<'t>,
    pub(super) packed: &'a mut DeviceScratch<'t, f64>,
    /// K, λ^z's pairs unpacked, `n_mo²`.
    pub(super) kappa: &'a mut DeviceScratch<'t, f64>,
    pub(super) overlap: &'a mut DeviceScratch<'t, f64>,
    pub(super) half: &'a mut DeviceScratch<'t, f64>,
    pub(super) tau: &'a mut DeviceScratch<'t, f64>,
    pub(super) h_io: &'a mut Option<PinnedScratch<'t, f64>>,
    pub(super) h_gamma: &'a mut PinnedScratch<'t, f64>,
    pub(super) h_gamma2: &'a mut PinnedScratch<'t, f64>,
    pub(super) h_fock_t: &'a mut PinnedScratch<'t, f64>,
    pub(super) h_fock_k: &'a mut PinnedScratch<'t, f64>,
    pub(super) h_column: &'a mut PinnedScratch<'t, f64>,
    pub(super) averaged: Option<&'a mut AverageTenants<'t>>,
}

/// The tenants of the group's pass: [`cubic::k2::Tenants`], the explicit
/// pass's and the connection's, the store and partner and e^xy.
pub(super) struct GroupPass<'a, 't> {
    pub(super) group: &'a mut cubic::k2::Tenants<'t>,
    pub(super) explicit: &'a mut hessian_explicit::Tenants<'t>,
    pub(super) connection: &'a mut exy::Tenants<'t>,
    pub(super) h_store: &'a mut PinnedScratch<'t, f64>,
    pub(super) h_partner: &'a mut PinnedScratch<'t, f64>,
    pub(super) h_exy: &'a mut PinnedScratch<'t, f64>,
}

/// Which values a coordinate's run holds past root I's own: 𝔡_{z^z}
/// (`first`), the second-order ones (`second`) and their stencil at a
/// nonzero step `h`.
pub(super) struct Parts {
    pub(super) first: bool,
    pub(super) second: bool,
    pub(super) h: f64,
}

/// A coordinate's values, the first `len` of `values`, the stencil's from
/// `stencil` on where the second-order values run.
pub(super) struct Values<'v> {
    pub(super) values: [Weighted<'v>; 5 + MOVED],
    pub(super) len: usize,
    pub(super) stencil: Option<usize>,
}

/// z's part of the second-order values, the same at every coordinate: the
/// roots, z's direction, `c ± ½ A_z c`, and K_z; whether z is nonzero at a
/// state average, so that they run.
#[track_caller]
pub(super) fn z_part(
    held: &mut Held<'_>,
    fixed: &Fixed<'_>,
    filled: &mut Filled<'_, '_>,
) -> Result<bool> {
    let Shape {
        count,
        dim,
        roots,
        rotations,
        ..
    } = fixed.shape;
    let (lr, r2) = (dim * roots, roots * roots);
    Ok(match (fixed.average, filled.averaged.as_deref_mut()) {
        (Some(average), Some(at)) if average.z.iter().any(|&v| v != 0.0) => {
            let gpu = held.gpu(GPU0);
            let ci = home(&mut at.h_ci, "roots' read");
            let mut ci = turn_read!(gpu.stream().download(ci, &average.point.roots)?)?;
            {
                let (c, rest) = ci.split_at_mut(lr);
                let (_, rest) = rest.split_at_mut(lr + r2);
                let (d_z, rest) = rest.split_at_mut(lr);
                let (theta_z, rest) = rest.split_at_mut(r2);
                let (plus, rest) = rest.split_at_mut(lr);
                direction(
                    &average.z[count..],
                    c,
                    fixed.layout,
                    rotations,
                    d_z,
                    theta_z,
                );
                plus.copy_from_slice(d_z);
                rotate(c, theta_z, plus);
                let minus = &mut rest[..lr];
                for ((p, q), c) in plus.iter_mut().zip(minus.iter_mut()).zip(&*c) {
                    (*p, *q) = (c + 0.5 * *p, c - 0.5 * *p);
                }
            }
            let mut io = home(filled.h_io, "copies'");
            io[..count].copy_from_slice(&average.z[..count]);
            io = turn_read!(
                gpu.stream()
                    .upload(&mut part_mut(&mut *filled.packed, 0, count), io)?
            )?;
            *filled.h_io = Some(io);
            fixed.pairs.unpack(gpu, &*filled.packed, &mut at.kappa_z)?;
            at.h_ci = Some(ci);
            true
        }
        _ => false,
    })
}

/// λ^z's `column` at root I's one-hot layout, then its transition at root
/// I and F^\[x\]_T at it.
#[track_caller]
pub(super) fn own_transition(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    fixed: &Fixed<'_>,
    filled: &mut Filled<'_, '_>,
    column: &[f64],
) -> Status {
    let point = fixed.input.point;
    let head = fixed.shape.count + fixed.shape.dim * fixed.shape.roots;
    // λ^z at root I's one-hot layout: Θ at the pairs holding I, zero
    // where the average's layout has none, and the rest dropped.
    filled.h_column[..head].copy_from_slice(&column[..head]);
    let mut from = column[head..].iter();
    let mut to = filled.h_column[head..].iter_mut();
    for (kept, one_hot) in (fixed.shape.rotations)
        .pairs(fixed.layout)
        .zip(Rotations::Unequal.pairs(point.weights))
    {
        let theta = if kept { from.next().copied() } else { None };
        if one_hot && let Some(slot) = to.next() {
            *slot = theta.unwrap_or(0.0);
        }
    }
    // λ^z's transition at root I and F^[x]_T at it.
    filled.terms.z_c(
        passes.manager,
        (passes.dims, passes.bases),
        &mut *passes.held,
        (&mut *passes.walk, &mut *passes.sigma, passes.sets),
        (passes.s_x, passes.h_x),
        passes.m1,
        point,
        fixed.input.active,
        &filled.h_column[..],
        Transition {
            gamma: &mut filled.h_gamma[..],
            gamma2: &mut filled.h_gamma2[..],
            fock: &mut filled.h_fock_t[..],
        },
    )
}

/// K = λ^z's pairs of `column` unpacked, and coordinate `z`'s S^z up.
#[track_caller]
pub(super) fn generator(
    held: &mut Held<'_>,
    fixed: &Fixed<'_>,
    filled: &mut Filled<'_, '_>,
    z: usize,
    column: &[f64],
) -> Status {
    let (count, n2) = (fixed.shape.count, fixed.shape.n * fixed.shape.n);
    let s_x = fixed.input.first.0;
    // K = λ^z's pairs unpacked, and S^z up.
    let mut io = home(filled.h_io, "copies'");
    io[..count].copy_from_slice(&column[..count]);
    io = turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut part_mut(&mut *filled.packed, 0, count), io)?
    )?;
    (fixed.pairs).unpack(held.gpu(GPU0), &*filled.packed, &mut *filled.kappa)?;
    io[..n2].copy_from_slice(&s_x[z * n2..(z + 1) * n2]);
    io = turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut part_mut(&mut *filled.overlap, 0, n2), io)?
    )?;
    *filled.h_io = Some(io);
    Ok(())
}

/// τ^z = −½ Cᵀ S^z C at root I's orbitals.
#[track_caller]
pub(super) fn connection_generator(
    held: &mut Held<'_>,
    fixed: &Fixed<'_>,
    filled: &mut Filled<'_, '_>,
) -> Status {
    let (n, m) = (fixed.shape.n, fixed.shape.m);
    let point = fixed.input.point;
    // τ^z = −½ Cᵀ S^z C.
    congruence(
        held.gpu(GPU0),
        (m, n, n, m),
        (OP_T, &point.c),
        &part(&*filled.overlap, 0, n * n),
        (OP_N, &point.c),
        (-0.5, 0.0),
        &mut part_mut(&mut *filled.half, 0, n * m),
        &mut part_mut(&mut *filled.tau, 0, m * m),
    )
}

/// 𝔡_{z^z}'s arrays: z^z's transition at the average and F^\[x\] at it
/// and along z^z's K, at the average's point, `column` z^z's.
#[track_caller]
pub(super) fn average_transition(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    fixed: &Fixed<'_>,
    filled: &mut Filled<'_, '_>,
    average: &K2Average<'_>,
    column: &[f64],
) -> Status {
    let Shape {
        m,
        count,
        dim,
        roots,
        atoms,
        most,
        rotations,
        ..
    } = fixed.shape;
    let Some(at) = filled.averaged.as_deref_mut() else {
        return Ok(());
    };
    at.terms.z_c(
        passes.manager,
        (passes.dims, passes.bases),
        &mut *passes.held,
        (&mut *passes.walk, &mut *passes.sigma, passes.sets),
        (passes.s_x, passes.h_x),
        passes.m1,
        average.point,
        fixed.input.active,
        &at_weights(column, count + dim * roots, fixed.layout, rotations),
        Transition {
            gamma: &mut at.h_gamma[..],
            gamma2: &mut at.h_gamma2[..],
            fock: &mut at.h_fock_t[..],
        },
    )?;
    let mut io = home(filled.h_io, "copies'");
    io[..count].copy_from_slice(&column[..count]);
    io = turn_read!(
        (passes.held.gpu(GPU0).stream())
            .upload(&mut part_mut(&mut *filled.packed, 0, count), io)?
    )?;
    *filled.h_io = Some(io);
    (fixed.pairs).unpack(passes.held.gpu(GPU0), &*filled.packed, &mut at.kappa)?;
    fock_along(
        passes,
        atoms,
        most,
        average.point,
        part(&at.kappa, 0, m * m),
        &mut at.h_fock_k[..],
    )
}

/// The second-order values' F^\[x\] stacks, RDMs and orbitals at λ^z's
/// `column`; the stencil's step h.
#[track_caller]
pub(super) fn second_arrays(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    fixed: &Fixed<'_>,
    filled: &mut Filled<'_, '_>,
    column: &[f64],
) -> Result<f64> {
    let (count, m2) = (fixed.shape.count, fixed.shape.m * fixed.shape.m);
    let (Some(average), Some(at)) = (fixed.average, filled.averaged.as_deref_mut()) else {
        return Ok(0.0);
    };
    let mut io = home(filled.h_io, "τ's read");
    io = turn_read!((passes.held.gpu(GPU0).stream()).download(io, &part(&*filled.tau, 0, m2))?)?;
    let norm = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scale = std::f64::consts::SQRT_2 * norm(&column[..count]) + norm(&io[..m2]);
    *filled.h_io = Some(io);
    let h = if scale > 0.0 { STEP / scale } else { 0.0 };
    second_order(
        passes,
        fixed.shape,
        at,
        fixed.input,
        &average,
        &Coordinate {
            column,
            kappa_lambda: part(&*filled.kappa, 0, m2),
            tau: part(&*filled.tau, 0, m2),
            h,
        },
    )?;
    Ok(h)
}

/// A coordinate's run of values (the module's tables) over what the
/// stages filled.
pub(super) fn values<'v>(
    fixed: &Fixed<'v>,
    filled: &'v Filled<'_, '_>,
    parts: &Parts,
) -> Values<'v> {
    let Shape { n, m, a, atoms, .. } = fixed.shape;
    let (nm, m2) = (n * m, m * m);
    let (point, rdms) = (fixed.input.point, fixed.input.rdms);
    let kappa_z = part(&*filled.kappa, 0, m2);
    let rotation = Weighted {
        density: FirstOrder::rotation(
            point.c,
            kappa_z,
            rdms,
            (&filled.h_gamma[..], &filled.h_gamma2[..]),
        ),
        fock: (&filled.h_fock_k[..], &filled.h_fock_t[..]),
        weights: (1.0, 1.0),
    };
    let moved = Weighted {
        density: FirstOrder::transformed(point.c, part(&*filled.tau, 0, m2), rdms),
        fock: (&[], &[]),
        weights: (1.0, 0.0),
    };
    let mut values = [moved; 5 + MOVED];
    values[0] = rotation;
    let mut len = if fixed.own { 2 } else { 0 };
    let mut stencil = None;
    if let (Some(average), Some(at)) = (fixed.average, filled.averaged.as_deref()) {
        if parts.first {
            values[len] = Weighted {
                density: FirstOrder::rotation(
                    average.point.c,
                    part(&at.kappa, 0, m2),
                    average.rdms,
                    (&at.h_gamma[..], &at.h_gamma2[..]),
                ),
                fock: (&at.h_fock_k[..], &at.h_fock_t[..]),
                weights: (1.0, 1.0),
            };
            len += 1;
        }
        if parts.second {
            let ga = a * a + a.pow(4);
            let rdm = |k: usize| {
                (
                    &at.h_rdms[k * ga..][..a * a],
                    &at.h_rdms[k * ga + a * a..][..ga - a * a],
                )
            };
            let stack = |k: usize| &at.h_stacks[k * 3 * atoms * m2..][..3 * atoms * m2];
            let base = at.h_base.as_ref().expect("the CI side's base is home");
            let (t_z, half) = (rdm(0), rdm(2));
            let c = average.point.c;
            let k_z = part(&at.kappa_z, 0, m2);
            values[len] = Weighted {
                density: FirstOrder::rotation(c, k_z, (&base[..a * a], &base[a * a..ga]), half),
                fock: (stack(0), stack(2)),
                weights: (1.0, 1.0),
            };
            values[len + 1] = Weighted {
                density: FirstOrder::rotation(c, part(&at.product, 0, m2), average.rdms, half),
                fock: (stack(1), stack(2)),
                weights: (1.0, 1.0),
            };
            len += 2;
            stencil = Some(len);
            if parts.h > 0.0 {
                let mut side = STENCIL.len();
                for (k, &(_, we, wc)) in STENCIL.iter().enumerate() {
                    let (we, wc) = match fixed.magnitude {
                        true => (we.abs(), wc.abs()),
                        false => (we, wc),
                    };
                    let at_k = |j: usize| part(&at.moved, j * nm, nm);
                    values[len] = Weighted {
                        density: FirstOrder::rotation(at_k(k), k_z, average.rdms, t_z),
                        fock: (stack(3 + k), stack(3 + STENCIL.len() + k)),
                        weights: (0.0, wc / parts.h),
                    };
                    len += 1;
                    if we != 0.0 {
                        values[len] = Weighted {
                            density: FirstOrder::rotation(at_k(side), k_z, average.rdms, t_z),
                            fock: (&[], &[]),
                            weights: (we / parts.h, 0.0),
                        };
                        side += 1;
                        len += 1;
                    }
                }
            }
        }
    }
    Values {
        values,
        len,
        stencil,
    }
}

/// The group's pass over coordinate `z`'s `run` of values, split into
/// `into`: in magnitude where the stencil's magnitudes are asked.
#[track_caller]
pub(super) fn group_pass(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    fixed: &Fixed<'_>,
    pass: &mut GroupPass<'_, '_>,
    run: &[Weighted<'_>],
    z: usize,
    into: &mut [f64],
) -> Status {
    let input = fixed.input;
    pass.group.build(
        passes.manager,
        (passes.dims, passes.bases),
        &mut *passes.held,
        (&mut *pass.explicit, &mut *pass.connection),
        (input.point.h, passes.s_x, input.charges),
        input.fit,
        (&mut pass.h_store[..], &mut pass.h_partner[..]),
        run,
        &mut pass.h_exy[..],
    )?;
    if fixed.magnitude {
        pass.h_exy.iter_mut().for_each(|v| *v = v.abs());
    }
    cubic::k2::split(z, pass.h_exy, into);
    Ok(())
}
