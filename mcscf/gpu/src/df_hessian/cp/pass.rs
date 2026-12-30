//! Runs the response's pass ([`cp_pass`]): the point's pieces, the solve,
//! then a root's terms in the mode asked for.

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;

use super::super::sa::{FIELD_TERMS, OperatorAt, OperatorTerms, RootColumns, RotationAt};
use super::super::{GPU0, Sa, g_lambda};
use super::{CpInputs, CpOutput, CpTenants, Mode};
#[cfg(doc)]
use super::{cp_columns, cp_pair_columns, cp_response_with};
use crate::derivative::Point;
use crate::dynamic_hessian::{moved_weights, right_hand_side};
use crate::fock::{self, Matrices};
use crate::hessian::Hessian;
use crate::hessian_response::{Columns, DIPOLE, RESPONSE_TERMS};
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::RelaxedHessian;
use crate::root_rotation;
use crate::sa_terms::Rhs;
use crate::third_derivative::Rotations;
use crate::zvector::{Lambda, response_tolerance_for, rotating_pairs};

/// [`cp_response_with`]'s body, or with `columns_only` [`cp_columns`]' or [`cp_pair_columns`]':
/// the solve's pass, then of a state average its root's pass and terms
/// unless the columns alone are asked for. In [`Mode::Cubic`], a state
/// average's root at fixed weights: its pass first, b^x's covectors
/// there with an equal pair's eq. bphi source and block
/// ([`root_rotation::Tenants::block`]), then the average's pass and z^x's
/// solve on b^x. With dynamic weights (eq. bdw) one pass a root at its
/// one-hot weights, A_s over Λ and z (z·H_s·λ^x kept) and then over
/// v_s λ^x + w_s^x z, which sums the mix's A_v λ^x and Σ_s w_s^x h_s;
/// the operator's terms at the mix's right-hand sides on the first, and
/// u_s^x g_s on the host after the last ([`moved_weights`]); then the
/// average's pass and z^x by the gradient's Woodbury step on Jᵀ
/// ([`BlockTenants::solve_transposed`]), or with the corrections off
/// (the control, W′ = W″ = 0) by the fixed-weight solve.
///
/// [`BlockTenants::solve_transposed`]: crate::zvector::BlockTenants::solve_transposed
#[expect(
    clippy::too_many_lines,
    reason = "the point's pieces, the solve, then a state average's root's terms"
)]
#[expect(clippy::float_cmp, reason = "a one-hot weight is the literal 1.0")]
pub(crate) fn cp_pass(
    x: CpInputs<'_>,
    held: &mut Held<'_>,
    (mut t, scratch): (CpTenants, &Lease<'_>),
    first: impl FnOnce((&mut [f64], &mut [f64], &mut [f64], &mut [f64])),
    out: &mut CpOutput<'_>,
    mode: Mode<'_, '_>,
) -> Status {
    let (mut share, mut columns_only, mut cubic, mut path) = match mode {
        Mode::Hessian(share, columns_only) => (share, columns_only, None, None),
        Mode::Cubic(cubic) => (None, None, Some(cubic), None),
        Mode::Path(path) => (None, None, None, Some(path)),
    };
    let further = columns_only.as_ref().map_or(&[][..], |(pairs, _)| *pairs);
    let mut first = Some(first);
    let CpInputs {
        basis,
        aux,
        dims,
        manager,
        e_nuc,
        pool,
        origin,
        n_atom,
        orbitals: (n, nc, a),
        sets,
        h,
        c,
        vectors,
        energies,
        weights,
        one_hot,
        tolerance,
        dynamic,
        corrections,
        stacks,
        z,
    } = x;
    let r = one_hot.len();
    let averaged = r > 1;
    let dynamic = dynamic.filter(|_| averaged);
    let m = n;
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (h, c) = (part(&h, 0, n * n), part(&c, 0, n * m));
    let vectors = part(&vectors, 0, dim * r);
    // The stacks' columns, the field's three past the 3 n_atom.
    let (n3, nx) = (3 * n_atom, out.products.len());
    // The cubic at dynamic weights: a pass a root, then the solve.
    let swept = cubic.is_some() && dynamic.is_some();
    if swept && t.mix.is_none() {
        return Err(Error::config(
            "the casscf_cubic_response step: dynamic weights read the mix's \
             tenants, which its layout did not lay out",
        ));
    }
    let point = scope!(info, "hessian");
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), sets, scratch)?;
    let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let (mut sigma, mut response) = (
        t.sigmas.0.carve(scratch, GPU0),
        t.sigmas.1.carve(scratch, GPU0),
    );
    let (mut h_eff, mut eri_act) = (scratch.device(GPU0, t.h_eff), scratch.device(GPU0, t.eri));
    let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri_act, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
        papa: part_mut(&mut papa, 0, m * m * a * a),
    };
    let mut slab = scratch.pinned(GPU0, t.h_slab);
    let e_core = manager.active_space(
        dims,
        basis,
        held,
        (h, c, m),
        (nc, a),
        e_nuc,
        (&mut t.active_space.carve(scratch), &mut slab),
        &mut into,
    )?;
    // H₀ into the sigma: (tu|vw) column-major is its row-major order,
    // by its 8-fold symmetry, and h_eff is symmetric.
    let on = held.gpu(GPU0).stream();
    let reads = on
        .download(scratch.pinned(GPU0, t.h_h_eff), &into.h_eff)?
        .join(on.download(scratch.pinned(GPU0, t.h_eri), &into.eri)?)?;
    let (h_h_eff, h_eri) = turn_read!(reads)?;
    let staging = scratch.pinned(GPU0, t.h_sigma);
    drop(sigma.set_integrals(on, e_core, &h_h_eff[..a * a], &h_eri[..a.pow(4)], staging)?);

    let (mut gamma, mut gamma2) = (
        scratch.device(GPU0, t.gamma),
        scratch.device(GPU0, t.gamma2),
    );
    let [inactive, active, generalized, g_packed] =
        t.matrices.map(|span| scratch.device(GPU0, span));
    let (mut inactive, mut active, mut generalized, mut g_packed) =
        (inactive, active, generalized, g_packed);
    let mut rdm_scratch = scratch.device(GPU0, t.rdm);
    let mut fock_scratch = scratch.device(GPU0, t.fock);
    let mut h_energy = scratch.pinned(GPU0, t.h_energy);
    let mut h_hessian = scratch.pinned(GPU0, t.h_hessian);
    let (mut store, mut blocking) = (scratch.device(GPU0, t.store), t.hessian.carve(scratch));
    let mut responding = t.response.carve(scratch);
    let mut sa = t.root.take().map(|spans| spans.carve(scratch));
    // The terms over every column of Λ, the field's last (`sa_field`).
    let mut squares = sa.as_mut().and_then(|sa| sa.h_squares.take());
    let mut block = t.block.carve(scratch);
    // With dynamic weights the roots' g_r and z_r up for Woodbury's term.
    let woodbury = match (t.dynamic.take(), dynamic, &z) {
        (Some(spans), Some(weights), Some(z)) => {
            Some(spans.carve(scratch, held, z.roots, weights)?)
        }
        _ => None,
    };
    let woodbury = woodbury
        .as_ref()
        .zip(z.as_ref())
        .map(|(tenants, z)| tenants.dynamic(energies, z.roots[2]));
    let [rhs_orbital, rhs_ci, rhs_theta] = stacks.rhs;
    drop(point);

    // The average's point and the solve; at a state average's root then
    // root I's RDMs and Fock, and its own parameter Hessian over Λ; with
    // dynamic weights each root's in turn, over Λ and z, at the mix.
    let x2 = out.response.len();
    let (mut mix, hots) = t.mix.take().map(|spans| spans.carve(scratch)).unzip();
    let passes = match (&mix, averaged) {
        _ if path.is_some() => 1,
        (None, _) if columns_only.is_some() => 1,
        _ if swept => 1 + r,
        _ if cubic.is_some() => 2,
        (Some(_), _) => 1 + r,
        (None, true) => 2,
        (None, false) => 1,
    };
    // With dynamic weights the cubic's dE_s/dx and w^x, once.
    let mut along: Option<(Vec<f64>, Vec<f64>)> = None;
    for pass in 0..passes {
        // The cubic's root passes are first, its solve last.
        let solving = match (&cubic, &path) {
            (Some(_), _) => pass + 1 == passes,
            (None, Some(_)) => false,
            (None, None) => pass == 0,
        };
        let at: &[f64] = match (&hots, pass) {
            _ if solving => weights,
            (Some(hots), s) if swept => &hots[s * r..(s + 1) * r],
            (Some(hots), s) => &hots[(s - 1) * r..s * r],
            (None, _) => one_hot,
        };
        let pass_scope = if solving {
            scope!(info, "solve")
        } else {
            scope!(info, "root_hessian")
        };
        rdm::rdm12(
            held.gpu(GPU0),
            strings,
            CiLayout::Full,
            at,
            &vectors,
            &mut gamma,
            &mut gamma2,
            &mut rdm_scratch,
        )?;
        let mut matrices = Matrices {
            inactive: part_mut(&mut inactive, 0, m * m),
            active: part_mut(&mut active, 0, m * m),
            generalized: part_mut(&mut generalized, 0, m * m),
            gradient: part_mut(&mut g_packed, 0, count),
        };
        (_, h_energy) = fock::build(
            manager,
            (dims, basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            (&mut fock_scratch, h_energy),
            &mut matrices,
        )?;
        let (hessian, host) = Hessian::new(
            manager,
            (dims, basis),
            held,
            (h, c, m),
            (nc, a),
            &into,
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            &matrices,
            (&mut store, h_hessian),
        )?;
        let mut relaxed = RelaxedHessian::new(
            hessian.block(&mut blocking),
            held,
            (&sigma, &mut response),
            strings,
            (energies, weights, part(&vectors, 0, dim * r)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tolerance));
        if let Some(path) = path.as_mut() {
            let (Some(sa), Some(z)) = (sa.as_mut(), z.as_ref()) else {
                return Err(Error::config(
                    "a root's path terms are a state average's, at casscf_response's z",
                ));
            };
            // Yᵀ ∇²E Y at the one-hot weights, H at its RDMs and Fock.
            let [y_o, y_c, y_t] = path.columns;
            let n_y = y_o.len() / count;
            let every = Columns::new((y_o, y_c, y_t), (count, dim * r), n_y);
            let [lxl, third, square] = &mut path.into;
            let mut relaxed = relaxed.at_weights(one_hot);
            let named = RootColumns {
                lambda: &every,
                k: out.columns,
                weights,
                one_hot,
            };
            sa.root_hessian(held, &mut relaxed, &named, square, None)?;
            drop(relaxed);
            // L_xλ Λ and Λᵀ T(·, Λ, z), the operator at the one-hot weights.
            let pairs = y_t.len() / n_y;
            let lambda = (&y_o[..n3 * count], &y_c[..n3 * dim * r], &y_t[..n3 * pairs]);
            let lambda = Columns::new(lambda, (count, dim * r), n3);
            // Root s's stacks at e_s over the average's pairs, every pair
            // (`root_path`'s), and the operator at e_s with Θ at every pair.
            let [orbital, ci, theta] = stacks.root_rhs;
            let rhs = Rhs {
                orbital: &orbital[..n3 * count],
                ci: &ci[..n3 * dim * r],
                theta: &theta[..n3 * pairs],
                weights,
            };
            if let Some(first) = first.take() {
                first(sa.first_derivatives());
            }
            sa.operator_terms(
                &OperatorAt {
                    manager,
                    dims,
                    basis,
                    aux,
                    pool,
                    origin,
                    n_atom,
                    z_o: z.z_o,
                    z_c: z.z_c,
                    theta: z.theta,
                    c,
                    h,
                    sets: strings,
                    roots: part(&vectors, 0, dim * r),
                    weights: one_hot,
                    rotations: Rotations::Every,
                    lambda: &lambda,
                    k: out.columns,
                    rhs: &rhs,
                },
                held,
                OperatorTerms {
                    lxl,
                    third,
                    lxf: &mut [],
                },
                None,
            )?;
        } else if let (Some(cubic), Some(sa), false) = (cubic.as_mut(), sa.as_mut(), solving) {
            // b^x = (G_I^x + I^x z) + (∇²E_I λ^x + T(z, λ^x, ·)), as covectors.
            let [l_o, l_c, l_t] = cubic.lambda;
            let lambda = Columns::new((l_o, l_c, l_t), (count, dim * r), nx);
            let z = z.as_ref().ok_or_else(|| {
                Error::config(
                    "the casscf_cubic_response step: a state average's root reads \
                     casscf_response's z, which the plan does not hold",
                )
            })?;
            if pass == 0 {
                cubic.b.iter_mut().for_each(|stack| stack.fill(0.0));
            }
            let mut relaxed = relaxed.at_weights(at);
            match (&mut mix, dynamic) {
                (Some(mix), Some(beta)) if swept => {
                    let [g_x, moved] = &mut cubic.scalars;
                    let g = z.roots[3];
                    if pass == 0 {
                        // dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x, and w^x.
                        mix.fill(held, &lambda, ((&z.z_o, &z.z_c), z.theta), &[])?;
                        g_lambda(g, l_o, count, g_x);
                        let total: Vec<f64> = (g_x.iter())
                            .zip(stacks.energy_x)
                            .map(|(l, e)| l + e)
                            .collect();
                        // R × 3 n_atom each, as the Hessian's corrections hold theirs.
                        let mut w_x = right_hand_side(beta, &energies[..r], &total);
                        if !corrections {
                            w_x.fill(0.0);
                        }
                        along = Some((total, w_x));
                    }
                    let (total, w_x) = along.as_ref().expect("the first pass's");
                    let s = pass;
                    // A_s over Λ and z: z·H_s·λ^x, the row of z, into D_x a_s.
                    let (both, product) = mix.split();
                    sa.root_hessian(
                        held,
                        &mut relaxed,
                        &RootColumns {
                            lambda: &both,
                            k: out.columns,
                            weights,
                            one_hot: at,
                        },
                        product,
                        None,
                    )?;
                    for x in 0..nx {
                        moved[s + r * x] = stacks.z_g_x[s + r * x] + product[nx * (nx + 1) + x];
                    }
                    // v_s λ^x + w_s^x z in z^x's slabs, which the solve writes last.
                    let v_s = if corrections { z.mix[s] } else { one_hot[s] };
                    let parts = [
                        (&mut *out.lambda_orbital, l_o, both.orbital, count),
                        (&mut *out.lambda_ci, l_c, both.ci, dim * r),
                        (&mut *out.lambda_theta, l_t, both.theta, both.pairs),
                    ];
                    for (to, from, with, len) in parts {
                        let z_part = &with[nx * len..(nx + 1) * len];
                        for x in 0..nx {
                            let w = w_x[s + r * x];
                            for (i, e) in to[x * len..(x + 1) * len].iter_mut().enumerate() {
                                *e = v_s * from[x * len + i] + w * z_part[i];
                            }
                        }
                    }
                    let y = Columns::new(
                        (&*out.lambda_orbital, &*out.lambda_ci, &*out.lambda_theta),
                        (count, dim * r),
                        nx,
                    );
                    sa.root_hessian(
                        held,
                        &mut relaxed,
                        &RootColumns {
                            lambda: &y,
                            k: out.columns,
                            weights,
                            one_hot: at,
                        },
                        &mut [],
                        Some(&mut cubic.b),
                    )?;
                    if s + 1 == r && corrections {
                        // u_s^x g_s over the pairs, a_r = z·g_r.
                        let (both, _) = mix.split();
                        let z_o = &both.orbital[nx * count..(nx + 1) * count];
                        let dot = |a: &[f64], b: &[f64]| -> f64 {
                            a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>()
                        };
                        let a_r: Vec<f64> =
                            (0..r).map(|t| dot(z_o, &g[t * count..][..count])).collect();
                        let u_x = moved_weights(beta, &energies[..r], (total, &a_r, moved)).u_x;
                        for x in 0..nx {
                            let column = &mut cubic.b[0][x * count..(x + 1) * count];
                            for t in 0..r {
                                let u = u_x[t + r * x];
                                let g_t = &g[t * count..][..count];
                                for (e, v) in column.iter_mut().zip(g_t) {
                                    *e += u * v;
                                }
                            }
                        }
                    }
                }
                _ => sa.root_hessian(
                    held,
                    &mut relaxed,
                    &RootColumns {
                        lambda: &lambda,
                        k: out.columns,
                        weights,
                        one_hot: at,
                    },
                    &mut [],
                    Some(&mut cubic.b),
                )?,
            }
            drop(relaxed);
            // The operator's terms once, on the first pass.
            if pass == 0 {
                let [orbital, ci, theta] = stacks.root_rhs;
                // Root I's own stacks, its Θ over the one-hot's rotating pairs;
                // with dynamic weights the mix v's over every pair.
                let named = if swept { weights } else { one_hot };
                let rhs = Rhs {
                    orbital: &orbital[..n3 * count],
                    ci: &ci[..n3 * dim * r],
                    theta: &theta[..n3 * rotating_pairs(named).filter(|&p| p).count()],
                    weights: named,
                };
                if let Some(first) = first.take() {
                    first(sa.first_derivatives());
                }
                sa.operator_terms(
                    &OperatorAt {
                        manager,
                        dims,
                        basis,
                        aux,
                        pool,
                        origin,
                        n_atom,
                        z_o: z.z_o,
                        z_c: z.z_c,
                        theta: z.theta,
                        c,
                        h,
                        sets: strings,
                        roots: part(&vectors, 0, dim * r),
                        weights,
                        rotations: Rotations::Unequal,
                        lambda: &lambda,
                        k: out.columns,
                        rhs: &rhs,
                    },
                    held,
                    OperatorTerms {
                        lxl: &mut [],
                        third: &mut [],
                        lxf: &mut [],
                    },
                    Some(&mut cubic.b),
                )?;
            }
            // Eq. bphi at an equal pair holding root I, from F^I, ppaa, papa
            // and the roots at the average's weights, which name the pairs.
            let point = Point {
                c,
                h,
                fock: &matrices,
                integrals: (
                    part(&into.ppaa, 0, m * m * a * a),
                    part(&into.papa, 0, m * m * a * a),
                ),
                rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
                roots: part(&vectors, 0, dim * r),
                weights,
            };
            let root = one_hot.iter().position(|w| *w == 1.0).unwrap_or(0);
            let [coupling, phi] = &mut cubic.block;
            // No pair is eliminated at dynamic weights.
            if !swept {
                sa.rotation.block(
                    held,
                    strings,
                    &point,
                    (&energies[..r], root),
                    (&stacks.hamiltonian[..n3 * r * r], l_o),
                    &mut root_rotation::Block {
                        coupling,
                        phi,
                        source: &mut cubic.b[0][..],
                    },
                )?;
            }
        } else if let (Some(cubic), true) = (cubic.as_ref(), solving) {
            let [orbital, ci, theta] = &cubic.b;
            let rhs = (&orbital[..], &ci[..], &theta[..]);
            let mut into = Lambda {
                orbital: out.lambda_orbital,
                ci: out.lambda_ci,
                theta: out.lambda_theta,
                products: out.products,
                residuals: out.residuals,
            };
            // Jᵀ z^x = −b^x, by Woodbury on z^x_0 = −A⁻¹ b^x.
            *out.rho = match woodbury.as_ref().filter(|_| swept && corrections) {
                Some(d) => block.solve_transposed(
                    held,
                    &mut relaxed,
                    rhs,
                    &host[..count],
                    tolerance,
                    d,
                    None,
                    &mut into,
                )?,
                None => block.solve(
                    held,
                    &mut relaxed,
                    rhs,
                    &host[..count],
                    tolerance,
                    None,
                    None,
                    &mut into,
                )?,
            };
        } else if solving {
            *out.rho = block.solve(
                held,
                &mut relaxed,
                (rhs_orbital, rhs_ci, rhs_theta),
                &host[..count],
                tolerance,
                woodbury.as_ref().filter(|_| corrections),
                None,
                &mut Lambda {
                    orbital: out.lambda_orbital,
                    ci: out.lambda_ci,
                    theta: out.lambda_theta,
                    products: out.products,
                    residuals: out.residuals,
                },
            )?;
            // The coordinates' Θ; the field's mix by the field, not by a bohr.
            let pairs = out.lambda_theta.len() / nx;
            root_rotation::mixing(weights, &out.lambda_theta[..n3 * pairs])?;
            if let Some(z) = &z {
                let g = z.roots[3];
                g_lambda(g, out.lambda_orbital, count, out.g_lambda);
            }
        } else if let Some(sa) = &mut sa {
            let mut relaxed = relaxed.at_weights(at);
            let lambda = (
                &out.lambda_orbital[..],
                &out.lambda_ci[..],
                &out.lambda_theta[..],
            );
            let columns = Columns::new(lambda, (count, dim * r), nx);
            let into = match &mut squares {
                Some(squares) => &mut squares[..nx * nx],
                None => &mut out.terms[x2..2 * x2],
            };
            if let (Some(mix), Some(z)) = (&mut mix, &z) {
                // Root s's ∇²E_s over Λ and z, weighted into the mix's.
                if pass == 1 {
                    into.fill(0.0);
                    mix.fill(held, &columns, ((&z.z_o, &z.z_c), z.theta), further)?;
                }
                let (both, product) = mix.split();
                sa.root_hessian(
                    held,
                    &mut relaxed,
                    &RootColumns {
                        lambda: &both,
                        k: out.columns,
                        weights,
                        one_hot: at,
                    },
                    product,
                    None,
                )?;
                mix.add(pass - 1, z.mix[pass - 1], into);
            } else {
                sa.root_hessian(
                    held,
                    &mut relaxed,
                    &RootColumns {
                        lambda: &columns,
                        k: out.columns,
                        weights,
                        one_hot: at,
                    },
                    into,
                    None,
                )?;
                if let Some(share) = share.as_mut() {
                    share(held, &mut relaxed, lambda)?;
                }
            }
        }
        h_hessian = host;
        drop(pass_scope);
    }
    if cubic.is_some() || path.is_some() {
        return Ok(());
    }
    if let Some((_, into)) = &mut columns_only {
        match &mix {
            Some(mix) => {
                mix.moved(stacks.z_g_x, out.d_a);
                if !into.is_empty() {
                    mix.extra_moved(into)?;
                }
            }
            None if !into.is_empty() => {
                return Err(Error::config(
                    "the casscf_hessian_response step: further multipliers' z·H_r·λ^x \
                     are a dynamic weights' mix's, and the weights are fixed",
                ));
            }
            None => {}
        }
        return Ok(());
    }

    let Some(sa) = &mut sa else {
        let _response = scope!("response");
        one_root(out, rhs_orbital, rhs_ci, count, dim, n3);
        return Ok(());
    };

    // A state average's root: L_xλ Λ and Λᵀ T(·, Λ, z) over the operator
    // at casscf_response's z.
    let z = z.ok_or_else(|| {
        Error::config(
            "the casscf_hessian_response step: a state average's root reads \
             casscf_response's z, which the plan does not hold",
        )
    })?;
    // The root's own right-hand sides, with dynamic weights the mix v's
    // over every pair, which the converged weights name as they do Λ's.
    let [orbital, ci, theta] = stacks.root_rhs;
    let rhs = Rhs {
        orbital,
        ci,
        theta,
        weights: if mix.is_some() { weights } else { one_hot },
    };
    let lambda = (
        &out.lambda_orbital[..],
        &out.lambda_ci[..],
        &out.lambda_theta[..],
    );
    let columns = Columns::new(lambda, (count, dim * r), nx);
    let (lxl, rest) = out.terms.split_at_mut(x2);
    let (rest, rotation) = rest.split_at_mut(2 * x2);
    let rotation = &mut rotation[..x2];
    let (f2, xn) = (n3 * DIPOLE, n3 * nx);
    let (lxl, third, lxf): (&mut [f64], &mut [f64], &mut [f64]) = match &mut squares {
        Some(squares) => {
            let (lxl, third) = squares[nx * nx..].split_at_mut(xn);
            (lxl, &mut third[..xn], &mut out.field_terms[f2..2 * f2])
        }
        None => (lxl, &mut rest[x2..], &mut []),
    };
    if let Some(first) = first.take() {
        first(sa.first_derivatives());
    }
    sa.operator_terms(
        &OperatorAt {
            manager,
            dims,
            basis,
            aux,
            pool,
            origin,
            n_atom,
            z_o: z.z_o,
            z_c: z.z_c,
            theta: z.theta,
            c,
            h,
            sets: strings,
            roots: part(&vectors, 0, dim * r),
            weights,
            rotations: Rotations::Unequal,
            lambda: &columns,
            k: out.columns,
            rhs: &rhs,
        },
        held,
        OperatorTerms { lxl, third, lxf },
        None,
    )?;
    // The eliminated pairs' term ("Root rotations"), root I's read out,
    // from F^I, ppaa, papa and the roots at the average's weights, which
    // name the pairs; zero when none holding I is equal; the field's too.
    let _rotation = scope!(info, "rotation");
    let matrices = Matrices {
        inactive: part_mut(&mut inactive, 0, m * m),
        active: part_mut(&mut active, 0, m * m),
        generalized: part_mut(&mut generalized, 0, m * m),
        gradient: part_mut(&mut g_packed, 0, count),
    };
    let point = Point {
        c,
        h,
        fock: &matrices,
        integrals: (
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        roots: part(&vectors, 0, dim * r),
        weights,
    };
    let root = one_hot.iter().position(|w| *w == 1.0).unwrap_or(0);
    let at = RotationAt {
        sets: strings,
        point: &point,
        energies,
        root,
        n3,
        hamiltonian: stacks.hamiltonian,
        lambda_orbital: &out.lambda_orbital[..],
    };
    sa.rotation_term(held, &at, rotation)?;
    // With dynamic weights H′ and H″ (`mix`'s), the field's before its block
    // sums its terms; none in the control with the corrections off.
    if let (Some(mix), Some(beta)) = (&mut mix, dynamic) {
        let terms = &mut out.terms[RESPONSE_TERMS.len() * x2..];
        let fields = &mut out.field_terms[FIELD_TERMS.len() * f2..];
        let on = corrections.then_some(beta);
        let (energies, g) = ((on, energies), z.roots[3]);
        let stacks = (stacks.energy_x, stacks.z_g_x);
        mix.corrections(energies, g, stacks, out.g_lambda, (terms, fields));
    }
    if let Some(squares) = &squares {
        let at = RotationAt {
            sets: strings,
            point: &point,
            energies,
            root,
            n3,
            hamiltonian: stacks.hamiltonian,
            lambda_orbital: &out.lambda_orbital[..],
        };
        sa.rotation_field(held, &at, &mut out.field_terms[..])?;
        Sa::split(
            squares,
            n3,
            nx,
            &mut out.terms[..],
            &mut out.field_terms[..],
            &mut out.field[..],
        );
    }
    // The response: L_xλ Λ, its transpose, and every other term.
    for (at, e) in out.response.iter_mut().enumerate() {
        let (x, y) = (at / n3, at % n3);
        *e = out.terms[y * n3 + x]
            + (out.terms.chunks_exact(x2))
                .map(|term| term[at])
                .sum::<f64>();
    }
    Ok(())
}

/// One root's response into `out` (`docs/casscf_hessian.md`, "The
/// state-specific Hessian", "The dipole derivative"): `E_xλ λ^y = G^x_o ·
/// λ^y_o + G^x_c · λ^y_c` of the right-hand sides `(G_o, G_c)`, `count`
/// and `dim` a column, over the `n3` coordinates, and the field's E_xλ
/// λ^F, the same at y = F_c, the stacks' last three columns.
fn one_root(
    out: &mut CpOutput<'_>,
    rhs_orbital: &[f64],
    rhs_ci: &[f64],
    count: usize,
    dim: usize,
    n3: usize,
) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
    let (lambda_o, lambda_c) = (&*out.lambda_orbital, &*out.lambda_ci);
    let product = |x: usize, y: usize| {
        dot(
            &rhs_orbital[x * count..][..count],
            &lambda_o[y * count..][..count],
        ) + dot(&rhs_ci[x * dim..][..dim], &lambda_c[y * dim..][..dim])
    };
    for (at, e) in out.response.iter_mut().enumerate() {
        *e = product(at / n3, at % n3);
    }
    for (at, e) in out.field.iter_mut().enumerate() {
        *e = product(at / DIPOLE, n3 + at % DIPOLE);
    }
}
