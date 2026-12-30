//! Computes Z's share of b^A at a QD state (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx, "A QD state").
//!
//! It is D_A of Z·g's part of L[W^P]_x, Z·g_SA + Σ_r 2 w_r z_r·(H − E_r)
//! c_r at the held λ = (Z, {z_r}), over a run of coordinates, in the
//! fixture's own frame (L_x's rows along C′ e^δ and the roots' exponential
//! over the moved roots c′), its two parts apart: [`super::z_share`] at
//! the state average. Θ's term is the pairs' share.
//!
//! **The joint part** is I^A λ + 𝒯(·, x^A, λ) from the state average's
//! [`ThirdDerivative`], its columns (κ_nr^A, ċ^A_r, Θ^A_sr), Θ^A_sr =
//! ½ (c_s·ċ_r − c_r·ċ_s), and λ's Θ zero.
//!
//! **The frame part.** With E_SA's gradient zero at the point along every
//! orbital and CI generator, and x^A solving the CP equations along every
//! one, the right-frame Baker–Campbell–Hausdorff terms of C e^{κ^A} e^δ
//! e^{εK(Z)} and e^{𝒦^A} e^{𝒦(δ)} e^{ε𝒦(z)} past the joint form leave, for
//! a row's generator D,
//!
//! ```text
//! Ĝ([M_A, D]) + E″_SA(D, [M_A, Λ] + Λ_c),    M_A = κ_oo^A + ½ κ_nr^A ⊕ ½ 𝒦^A
//! ```
//!
//! Λ = K(Z) ⊕ 𝒦(z), Ĝ = E″_SA(Λ, ·) on every generator, an orbital one's
//! active–active block through the roots' motion Σ W_tu E_tu c_r. The
//! orbital rows' first term is [Ĝ, M_A]'s entries, Ĝ's active–active
//! block γ_tu − γ_ut, γ_tu = Σ_r ⟨v_r|E_tu|c_r⟩, v_r = ĝ_r + Σ_{s>r}
//! ĝ_Θ,sr c_s from Ĝ's CI and Θ rows; a root's row is ½ (Σ_r Ĝ_Θ,sr ξ_r
//! − Σ_r Θ^A_sr ĝ_r), a pair's ½ (ĝ_r·ξ_s − ĝ_s·ξ_r) + ¼ ⟨Ĝ_Θ,
//! [Θ^A, Θ_B]⟩, Θ_B the pair's rotation, ξ_r = Q ċ_r. One coupled product
//! ([`RelaxedHessian::apply_coupled`]) at [M_A, Λ] + Λ_c gives the second:
//! [M_A, K(Z)]'s nr entries, its active–active block W through w_r =
//! [D̂, B̂] c_r (D = diag(0, 1, …), B_tu = W_tu / (t − u)) and its Θ_sr =
//! c_s·w_r; ½ [𝒦^A, 𝒦(z)]'s CI part −½ Σ_s Θ^A_sr z_s; and Λ_c, a rotation of
//! the roots, Θ_sr
//! ½ (ξ_s·z_r − ξ_r·z_s) + (w_r z_s·ξ_r + w_s z_r·ξ_s) / (w_r − w_s), z
//! turned with the roots and the Rayleigh quotients' coupling terms Σ 2
//! w_r (z_s·c_r) ⟨c_s|H − E_r|c_r⟩, whose path derivative the rotating
//! pairs' CP rows make zero. Last, root r's row gains −Σ_q (ξ_q·ĝ_r) c_q
//! along the roots, the moving projector's.
//!
//! **At equal weights** every pair is an equal one, its row the rotation
//! θ_sr (`docs/nevpt2_cubic.md`, "A QD state", term (i)'s Lagrangian), and
//! λ has no Θ. The joint part is the same, the operator's rotations
//! [`Rotations::Every`]; in the frame part E_SA is invariant under θ, so
//! Ĝ_Θ is zero and Λ_c's rotation is taken as the limit of (w_r − w_s)
//! Θ_sr, X_sr = w_r z_s·ξ_r + w_s z_r·ξ_s: 2 X_sr ⟨c_s|H′|c_r⟩ on the
//! orbital rows and 2 (E_s − E_r) X_sr on the pair's row, one more
//! coupled product with no orbital part.
//!
//! Both parts' κ_oo rows are zero, as at one root.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, HostSlice, HostSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::third_derivative::{Rotations, ThirdDerivative};
use fb_mcscf::zvector::rotating_pairs;

use super::super::adjoint::{put, read};
use super::z_share::ZShare;

/// Returns the `(device, host)` doubles [`qd_z_share`] takes over `k`
/// coordinates at `(n_mo, n_core, n_act)` orbitals and `n_roots` roots
/// over the strings `sizing` was laid out for.
///
/// They are the columns and two covectors a coordinate, a product's two
/// columns and two covectors, eight blocks of the roots, γ and the larger
/// of a sigma's and the transition RDM's scratch; on the host, a sigma's
/// table or a column, whichever is larger.
///
/// # Errors
/// [`Pairs::new`]'s.
pub fn qd_z_share_scratch(
    sizing: &SigmaSpans,
    (n_mo, n_core, n_act): (usize, usize, usize),
    n_roots: usize,
    k: usize,
) -> Result<(usize, usize)> {
    let count = Pairs::new(n_mo, n_core, n_act)?.count();
    let l = sizing.dim(CiLayout::Full);
    let size = count + n_roots * l + n_roots * n_roots.saturating_sub(1) / 2;
    let work = sizing
        .scratch_len(CiLayout::Full)
        .max(rdm::scratch_len(n_act, l));
    Ok((
        3 * k * size + 2 * count + 8 * n_roots * l + n_act * n_act + work,
        sizing.staging_len().max(size),
    ))
}

/// b^A's Z share at a QD state (the module's doc) over the k coordinates
/// of `kappa` and `c_dot`: each x^A's total κ (`n_mo²` column-major, κ_nr
/// + κ_oo) and ċ^A every root's (the full layout, root r's at `r L`), on
/// the host, with the coordinates' `(h, tau, w)` on gpu0 as
/// [`ThirdDerivative::apply_integrals`] takes them. `third` is the state
/// average's at the `roots` and their weights, a rotation every pair
/// ([`Rotations::Every`]), built along λ = (`z_o`, `z_c`, Θ = 0), `z_c`
/// off every root, and `relaxed` at
/// the same point and weights; `sigma` is a spare sigma over `sets`, whose
/// integrals this rewrites. `scratch` and the host end hold
/// [`qd_z_share_scratch`]'s. Each part's column is the packed pairs, the
/// roots' full layouts and a Θ_sr or θ_sr each pair r < s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`qd_z_share_scratch`]'s; [`Pairs::new`]'s; an operator's, a sigma's,
/// an RDM's, a copy's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    le!(2, third.weights().len())
        && (rotating_pairs(third.weights()).all(|p| p)
            || rotating_pairs(third.weights()).all(|p| !p)),
    "a state average, every pair rotating or every pair equal"
)]
#[debug_requires(
    eq!(roots.len(), z_c.len()) && eq!(z_c.len() % third.weights().len(), 0),
    "z is every root's full layout"
)]
#[debug_requires(
    eq!(
        z_o.len() + z_c.len() + third.weights().len() * (third.weights().len() - 1) / 2,
        third.size()
    ),
    "λ is one column of the operator over the roots' layouts"
)]
#[debug_requires(
    eq!(kappa.len() % (n_mo * n_mo), 0)
        && eq!(c_dot.len() * n_mo * n_mo, kappa.len() * roots.len()),
    "κ and ċ^A are whole coordinates"
)]
#[debug_requires(
    le!(n_core + n_act, n_mo) && eq!(n_act, sets.0.n_orbitals()),
    "the spaces within n_mo, the strings over the active ones"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the operators, the spare sigma, the point's λ, the coordinates and the scratch"
)]
#[expect(clippy::too_many_lines, reason = "the two parts, step by step")]
#[expect(
    clippy::disallowed_macros,
    reason = "b^A, Ĝ and a one-body table are held on the host, O(n_mo² + L R) a coordinate"
)]
#[track_caller]
pub fn qd_z_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    held: &mut Held<'_>,
    (third, relaxed): (&mut ThirdDerivative<'_, '_>, &mut RelaxedHessian<'_, '_>),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    (n_mo, n_core, n_act): (usize, usize, usize),
    (roots, (z_o, z_c)): (Part<'_, f64>, (&[f64], &[f64])),
    (h, tau, w): (&Part<'_, f64>, &Part<'_, f64>, &Part<'_, f64>),
    (kappa, c_dot): (&[f64], &[f64]),
    scratch: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<ZShare> {
    let (m, nc, a) = (n_mo, n_core, n_act);
    let m2 = m * m;
    let weights = third.weights().to_vec();
    let nr = weights.len();
    let pairs = Pairs::new(m, nc, a)?;
    let rl = roots.len();
    let l = rl / nr;
    let count = pairs.count();
    let rotations: Vec<(usize, usize)> = (0..nr)
        .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
        .collect();
    let n_theta = rotations.len();
    // Whether each pair is a parameter of the relaxed Hessian's columns.
    let rotates: Vec<bool> = rotating_pairs(&weights).collect();
    let size = count + rl + n_theta;
    let k = kappa.len() / m2;
    let work = sigma
        .scratch_len(CiLayout::Full)
        .max(rdm::scratch_len(a, l));
    let need = 3 * k * size + 2 * count + 8 * rl + a * a + work;
    let room = host.as_ref().map_or(0, HostSlice::len);
    let host_need = sigma.staging_len().max(size);
    if scratch.len() < need || room < host_need {
        return Err(Error::config(format!(
            "nevpt2 cubic QD Z share: the scratch holds {} doubles and the host end {room}, \
             under the {need} and {host_need} of {k} coordinates",
            scratch.len()
        )));
    }
    let (columns, rest) = split_at_mut(scratch, k * size);
    let (mut columns, mut rest) = (columns, rest);
    let (mut y_i, mut rest) = split_at_mut(&mut rest, k * size);
    let (mut y_t, mut rest) = split_at_mut(&mut rest, k * size);
    let (mut x_o, mut rest) = split_at_mut(&mut rest, count);
    let (mut y_o, mut rest) = split_at_mut(&mut rest, count);
    let (mut x_c, mut rest) = split_at_mut(&mut rest, rl);
    let (mut y_c, mut rest) = split_at_mut(&mut rest, rl);
    let (mut v_d, mut rest) = split_at_mut(&mut rest, rl);
    let (mut v_b, mut rest) = split_at_mut(&mut rest, 2 * rl);
    let (mut v_bo, mut rest) = split_at_mut(&mut rest, 2 * rl);
    let (mut v_db, mut rest) = split_at_mut(&mut rest, rl);
    let (mut gamma, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut work, _) = split_at_mut(&mut rest, work);

    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
    let packed = |x: &[f64]| {
        let mut out = vec![0.0; count];
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    out[at] = x[p + m * q];
                }
            }
        }
        out
    };
    let unpacked = |x: &[f64]| {
        let mut out = vec![0.0; m2];
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    out[p + m * q] = x[at];
                    out[q + m * p] = -x[at];
                }
            }
        }
        out
    };
    let product = |x: &[f64], y: &[f64]| {
        let mut out = vec![0.0; m2];
        for j in 0..m {
            for r in 0..m {
                let yrj = y[r + m * j];
                if yrj != 0.0 {
                    for i in 0..m {
                        out[i + m * j] += x[i + m * r] * yrj;
                    }
                }
            }
        }
        out
    };
    let commutator = |x: &[f64], y: &[f64]| {
        let (xy, yx) = (product(x, y), product(y, x));
        xy.iter().zip(&yx).map(|(u, v)| u - v).collect::<Vec<f64>>()
    };
    let k_z = unpacked(z_o);
    let c = read(held.gpu(0), host, &roots)?;
    let root = |v: &[f64], r: usize| v[r * l..(r + 1) * l].to_vec();
    // Off every root.
    let off = |v: &mut [f64]| {
        for q in 0..nr {
            let cq = &c[q * l..(q + 1) * l];
            let along = dot(cq, v);
            v.iter_mut().zip(cq).for_each(|(x, c)| *x -= along * c);
        }
    };

    // The joint part: I^A λ and 𝒯(·, x^A, λ).
    for x in 0..k {
        let cd = &c_dot[x * rl..(x + 1) * rl];
        let theta = rotations.iter().map(|&(r, s)| {
            0.5 * (dot(&root(&c, s), &root(cd, r)) - dot(&root(&c, r), &root(cd, s)))
        });
        let column = packed(&kappa[x * m2..(x + 1) * m2])
            .into_iter()
            .chain(cd.iter().copied())
            .chain(theta);
        put(
            held.gpu(0),
            host,
            &mut part_mut(&mut columns, x * size, size),
            column,
        )?;
    }
    third.apply_integrals(held, k, (h, tau, w), &mut y_i)?;
    third.apply(held, k, &part(&columns, 0, k * size), &mut y_t)?;
    let mut joint = vec![0.0; k * size];
    for x in 0..k {
        let i = read(held.gpu(0), host, &part(&y_i, x * size, size))?;
        let t = read(held.gpu(0), host, &part(&y_t, x * size, size))?;
        for (o, (i, t)) in joint[x * size..(x + 1) * size]
            .iter_mut()
            .zip(i.iter().zip(&t))
        {
            *o = i + t;
        }
    }

    // E″_SA(Λ, ·) on the parameter rows, as covectors: the coupled
    // product's CI rows times 2 w_r and its Θ_sr rows times 2 (w_r − w_s),
    // an equal pair's, a slot at `Rotations::Every` alone, times 2. Θ is
    // every pair's, a pair `slots` makes no parameter dropped, and so are
    // the rows.
    let coupled = |held: &mut Held<'_>,
                   relaxed: &mut RelaxedHessian<'_, '_>,
                   host: &mut Option<H>,
                   (x_o, x_c, y_o, y_c): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
                   slots: Rotations,
                   (orbital, ci, theta): (&[f64], &[f64], &[f64])|
     -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        put(held.gpu(0), host, x_o, orbital.iter().copied())?;
        put(held.gpu(0), host, x_c, ci.iter().copied())?;
        let kept: Vec<bool> = (rotates.iter())
            .map(|&p| p || slots == Rotations::Every)
            .collect();
        let theta: Vec<f64> = (theta.iter().zip(&kept))
            .filter_map(|(t, &p)| p.then_some(*t))
            .collect();
        let mut y_kept = vec![0.0; theta.len()];
        relaxed.apply_coupled_with(
            held,
            1,
            slots,
            (&part(x_o, 0, count), &part(x_c, 0, rl), &theta),
            (y_o, y_c, &mut y_kept),
        )?;
        let mut y_kept = y_kept.into_iter();
        let mut y_theta: Vec<f64> = (kept.iter())
            .map(|&p| match p {
                true => y_kept.next().unwrap_or(0.0),
                false => 0.0,
            })
            .collect();
        let o = read(held.gpu(0), host, &part(y_o, 0, count))?;
        let mut ci = read(held.gpu(0), host, &part(y_c, 0, rl))?;
        for (j, y) in ci.iter_mut().enumerate() {
            *y *= 2.0 * weights[j / l];
        }
        for ((y, &(r, s)), &p) in y_theta.iter_mut().zip(&rotations).zip(&rotates) {
            *y *= match p {
                true => 2.0 * (weights[r] - weights[s]),
                false => 2.0,
            };
        }
        Ok((o, ci, y_theta))
    };
    let (g_o, g_c, g_theta) = coupled(
        held,
        relaxed,
        host,
        (&mut x_o, &mut x_c, &mut y_o, &mut y_c),
        Rotations::Unequal,
        (z_o, z_c, &vec![0.0; n_theta]),
    )?;
    // Ĝ_Θ as an antisymmetric R × R, [s][r] at `s + nr r`.
    let mut g_rot = vec![0.0; nr * nr];
    for (g, &(r, s)) in g_theta.iter().zip(&rotations) {
        g_rot[s + nr * r] = *g;
        g_rot[r + nr * s] = -g;
    }
    // Ĝ's active–active block from the v_r.
    let mut v = g_c.clone();
    for (g, &(r, s)) in g_theta.iter().zip(&rotations) {
        for (o, cs) in v[r * l..(r + 1) * l].iter_mut().zip(&c[s * l..(s + 1) * l]) {
            *o += g * cs;
        }
    }
    put(held.gpu(0), host, &mut x_c, v.iter().copied())?;
    let mut gamma_sum = vec![0.0; a * a];
    for r in 0..nr {
        rdm::trans_rdm1(
            held.gpu(0),
            sets,
            CiLayout::Full,
            &part(&x_c, r * l, l),
            &part(&roots, r * l, l),
            &mut gamma,
            &mut work,
        )?;
        let g = read(held.gpu(0), host, &part(&gamma, 0, a * a))?;
        gamma_sum.iter_mut().zip(&g).for_each(|(o, g)| *o += g);
    }
    let mut g_full = unpacked(&g_o);
    for t in 0..a {
        for u in 0..a {
            g_full[nc + t + m * (nc + u)] = gamma_sum[t * a + u] - gamma_sum[u * a + t];
        }
    }

    // D̂ c_r, over the spare sigma, its integrals one-body alone.
    let (zero, mut one) = (vec![0.0; a.pow(4)], vec![0.0; a * a]);
    let one_body = |held: &mut Held<'_>,
                    sigma: &mut Sigma<'_>,
                    host: &mut Option<H>,
                    h_eff: &[f64]|
     -> Result<()> {
        let end = fb_mcscf::home(host, "nevpt2 cubic QD Z share's");
        *host = Some(turn_read!(sigma.set_integrals(
            held.gpu(0).stream(),
            0.0,
            h_eff,
            &zero,
            end
        )?)?);
        Ok(())
    };
    for t in 0..a {
        one[t * a + t] = t as f64;
    }
    let diagonal = one.clone();
    one_body(held, sigma, host, &diagonal)?;
    sigma.apply(
        held.gpu(0),
        sets.0,
        sets.1,
        CiLayout::Full,
        &roots,
        &mut v_d,
        &mut work,
    )?;

    // The frame part, a coordinate at a time.
    let mut frame = vec![0.0; k * size];
    for x in 0..k {
        let kx = &kappa[x * m2..(x + 1) * m2];
        let cd = &c_dot[x * rl..(x + 1) * rl];
        let mut half = kx.to_vec();
        for q in 0..m {
            for p in q + 1..m {
                if pairs.position(p, q).is_some() {
                    half[p + m * q] *= 0.5;
                    half[q + m * p] *= 0.5;
                }
            }
        }
        // Θ^A[s][r] at `s + nr r` and ξ_r.
        let mut theta = vec![0.0; nr * nr];
        for r in 0..nr {
            for s in 0..nr {
                theta[s + nr * r] =
                    0.5 * (dot(&root(&c, s), &root(cd, r)) - dot(&root(&c, r), &root(cd, s)));
            }
        }
        let xi: Vec<Vec<f64>> = (0..nr)
            .map(|r| {
                let mut v = root(cd, r);
                off(&mut v);
                v
            })
            .collect();
        let z: Vec<Vec<f64>> = (0..nr).map(|r| root(z_c, r)).collect();
        let g: Vec<Vec<f64>> = (0..nr).map(|r| root(&g_c, r)).collect();

        let rows = packed(&commutator(&g_full, &half));
        let turned = commutator(&half, &k_z);
        // w_r = [D̂, B̂] c_r over X's active–active block.
        for t in 0..a {
            for u in 0..a {
                one[t * a + u] = match t == u {
                    true => 0.0,
                    false => turned[nc + t + m * (nc + u)] / (t as f64 - u as f64),
                };
            }
        }
        let stream = held.gpu(0).stream();
        stream.copy_device(&mut part_mut(&mut v_b, 0, rl), &roots)?;
        stream.copy_device(&mut part_mut(&mut v_b, rl, rl), &part(&v_d, 0, rl))?;
        one_body(held, sigma, host, &one)?;
        sigma.apply(
            held.gpu(0),
            sets.0,
            sets.1,
            CiLayout::Full,
            &part(&v_b, 0, 2 * rl),
            &mut v_bo,
            &mut work,
        )?;
        one_body(held, sigma, host, &diagonal)?;
        sigma.apply(
            held.gpu(0),
            sets.0,
            sets.1,
            CiLayout::Full,
            &part(&v_bo, 0, rl),
            &mut v_db,
            &mut work,
        )?;
        let db = read(held.gpu(0), host, &part(&v_db, 0, rl))?;
        let bd = read(held.gpu(0), host, &part(&v_bo, rl, rl))?;
        let moved: Vec<f64> = db.iter().zip(&bd).map(|(u, v)| u - v).collect();
        // [M_A, Λ] + Λ_c's CI and Θ parts.
        let mut direction = vec![0.0; rl];
        for r in 0..nr {
            let mut d = root(&moved, r);
            off(&mut d);
            for s in 0..nr {
                let t = theta[s + nr * r];
                d.iter_mut().zip(&z[s]).for_each(|(o, z)| *o -= 0.5 * t * z);
            }
            direction[r * l..(r + 1) * l].copy_from_slice(&d);
        }
        let rotation: Vec<f64> = (rotations.iter().zip(&rotates))
            .map(|(&(r, s), &p)| {
                let (wr, ws) = (weights[r], weights[s]);
                let (a_sr, b_rs) = (dot(&xi[s], &z[r]), dot(&xi[r], &z[s]));
                match p {
                    // An equal pair's rotation is no column of the Hessian.
                    false => 0.0,
                    true => {
                        dot(&root(&c, s), &root(&moved, r))
                            + 0.5 * (a_sr - b_rs)
                            + (wr * b_rs + ws * a_sr) / (wr - ws)
                    }
                }
            })
            .collect();
        let (mut p_o, mut p_c, mut p_theta) = coupled(
            held,
            relaxed,
            host,
            (&mut x_o, &mut x_c, &mut y_o, &mut y_c),
            Rotations::Unequal,
            (&packed(&turned), &direction, &rotation),
        )?;
        // An equal pair's part of Λ_c, X_sr = w_r z_s·ξ_r + w_s z_r·ξ_s,
        // the limit of (w_r − w_s) Θ_sr: on the orbital rows 2 X_sr
        // ⟨c_s|H′|c_r⟩, through root r's part along c_s and root s's along
        // c_r, X_sr / 2w each, and on its rotation row 2 (E_s − E_r) X_sr.
        if rotates.iter().any(|&p| !p) {
            let mut along = vec![0.0; rl];
            let mut equal = vec![0.0; n_theta];
            for ((&(r, s), &p), e) in rotations.iter().zip(&rotates).zip(&mut equal) {
                if p {
                    continue;
                }
                let (wr, ws) = (weights[r], weights[s]);
                *e = wr * dot(&xi[r], &z[s]) + ws * dot(&xi[s], &z[r]);
                for (to, from, w) in [(r, s, wr), (s, r, ws)] {
                    for (o, cv) in along[to * l..(to + 1) * l]
                        .iter_mut()
                        .zip(&c[from * l..(from + 1) * l])
                    {
                        *o += *e / (2.0 * w) * cv;
                    }
                }
            }
            let (e_o, e_c, e_theta) = coupled(
                held,
                relaxed,
                host,
                (&mut x_o, &mut x_c, &mut y_o, &mut y_c),
                Rotations::Every,
                (&vec![0.0; count], &along, &equal),
            )?;
            p_o.iter_mut().zip(&e_o).for_each(|(o, e)| *o += e);
            p_c.iter_mut().zip(&e_c).for_each(|(o, e)| *o += e);
            p_theta.iter_mut().zip(&e_theta).for_each(|(o, e)| *o += e);
        }
        let out = &mut frame[x * size..(x + 1) * size];
        for (o, (r, p)) in out[..count].iter_mut().zip(rows.iter().zip(&p_o)) {
            *o = r + p;
        }
        for s in 0..nr {
            let block = &mut out[count + s * l..count + (s + 1) * l];
            block.copy_from_slice(&p_c[s * l..(s + 1) * l]);
            for r in 0..nr {
                let (gr, ta) = (g_rot[s + nr * r], theta[s + nr * r]);
                for ((o, xr), gv) in block.iter_mut().zip(&xi[r]).zip(&g[r]) {
                    *o += 0.5 * (gr * xr - ta * gv);
                }
            }
            for q in 0..nr {
                let along = dot(&xi[q], &g[s]);
                for (o, cq) in block.iter_mut().zip(&c[q * l..(q + 1) * l]) {
                    *o -= along * cq;
                }
            }
        }
        for (j, &(r, s)) in rotations.iter().enumerate() {
            // [Θ^A, Θ_B], Θ_B = e_s e_rᵀ − e_r e_sᵀ.
            let mut bracket = 0.0;
            for p in 0..nr {
                for q in 0..nr {
                    let b = |u: usize, v: usize| match (u, v) {
                        (u, v) if u == s && v == r => 1.0,
                        (u, v) if u == r && v == s => -1.0,
                        _ => 0.0,
                    };
                    let ab: f64 = (0..nr).map(|t| theta[p + nr * t] * b(t, q)).sum();
                    let ba: f64 = (0..nr).map(|t| b(p, t) * theta[t + nr * q]).sum();
                    bracket += g_rot[p + nr * q] * (ab - ba);
                }
            }
            out[count + rl + j] =
                p_theta[j] + 0.5 * (dot(&g[r], &xi[s]) - dot(&g[s], &xi[r])) + 0.25 * bracket;
        }
    }
    Ok(ZShare { joint, frame })
}
