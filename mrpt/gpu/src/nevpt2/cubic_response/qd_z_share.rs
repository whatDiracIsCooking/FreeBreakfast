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
    DeviceSlice, HostSlice, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::third_derivative::{Rotations, ThirdDerivative};
use fb_mcscf::zvector::rotating_pairs;

use super::super::adjoint::{put, read};
use super::z_share::{Coordinates, Orbitals, Run, Tables, Tenants, ZShare};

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
    reason = "its callers are outside this file group"
)]
#[expect(clippy::disallowed_macros, reason = "b^A is held on the host")]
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
    let size = count + rl + n_theta;
    let k = kappa.len() / m2;
    let lens = Lens {
        count,
        rl,
        l,
        size,
        k,
    };
    let work = work_len(&lens, sigma, a, scratch.len(), host)?;
    let (columns, mut rest) = split_at_mut(scratch, k * size);
    let (y_i, mut rest) = split_at_mut(&mut rest, k * size);
    let (y_t, mut rest) = split_at_mut(&mut rest, k * size);
    let (x_o, mut rest) = split_at_mut(&mut rest, count);
    let (y_o, mut rest) = split_at_mut(&mut rest, count);
    let (x_c, mut rest) = split_at_mut(&mut rest, rl);
    let (y_c, mut rest) = split_at_mut(&mut rest, rl);
    let (v_d, mut rest) = split_at_mut(&mut rest, rl);
    let (v_b, mut rest) = split_at_mut(&mut rest, 2 * rl);
    let (v_bo, mut rest) = split_at_mut(&mut rest, 2 * rl);
    let (v_db, mut rest) = split_at_mut(&mut rest, rl);
    let (gamma, mut rest) = split_at_mut(&mut rest, a * a);
    let (work, _) = split_at_mut(&mut rest, work);
    let tenants = Tenants {
        columns,
        y_i,
        y_t,
        x_o,
        y_o,
        x_c,
        y_c,
        v_d,
        v_b,
        v_bo,
        v_db,
        gamma,
        work,
    };
    let orbitals = Orbitals {
        m,
        nc,
        a,
        pairs: &pairs,
    };
    let coordinates = Coordinates {
        h,
        tau,
        w,
        kappa,
        c_dot,
    };
    let mut run = Run {
        held,
        relaxed,
        sigma,
        alpha: sets.0,
        beta: sets.1,
        roots,
        tenants,
        host,
        who: "nevpt2 cubic QD Z share's",
    };
    let k_z = orbitals.unpacked(z_o);
    let c = read(run.held.gpu(0), run.host, &run.roots)?;
    let states = &Roots::new(weights, rotations, l, c);

    // The joint part: I^A λ and 𝒯(·, x^A, λ).
    let joint = run.joint(third, &coordinates, size, |x| {
        let cd = &c_dot[x * rl..(x + 1) * rl];
        let theta = (states.rotations.iter()).map(move |&(r, s)| states.theta(cd, r, s));
        (orbitals.packed(&kappa[x * m2..(x + 1) * m2]).into_iter())
            .chain(cd.iter().copied())
            .chain(theta)
    })?;
    let point = qd_point(&mut run, &orbitals, states, k_z, z_o, z_c)?;
    let mut tables = run.diagonal(a)?;

    // The frame part, a coordinate at a time.
    let fixed = Fixed {
        orbitals: &orbitals,
        roots: states,
        point: &point,
    };
    let mut frame = vec![0.0; k * size];
    for x in 0..k {
        let out = &mut frame[x * size..(x + 1) * size];
        frame_column(&mut run, &fixed, &coordinates, x, &mut tables, out)?;
    }
    Ok(ZShare { joint, frame })
}

/// The lengths the scratch is carved by: the packed pairs, the roots, a
/// root, a column and the coordinates.
struct Lens {
    count: usize,
    rl: usize,
    l: usize,
    size: usize,
    k: usize,
}

/// The sigma's and the RDM's work at `a` active orbitals, past the check
/// of the scratch's `len` and the host end against
/// [`qd_z_share_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under it.
fn work_len<H: HostSliceMut<f64>>(
    lens: &Lens,
    sigma: &Sigma<'_>,
    a: usize,
    len: usize,
    host: &Option<H>,
) -> Result<usize> {
    let Lens {
        count,
        rl,
        l,
        size,
        k,
    } = *lens;
    let work = sigma
        .scratch_len(CiLayout::Full)
        .max(rdm::scratch_len(a, l));
    let need = 3 * k * size + 2 * count + 8 * rl + a * a + work;
    let room = host.as_ref().map_or(0, HostSlice::len);
    let host_need = sigma.staging_len().max(size);
    if len < need || room < host_need {
        return Err(Error::config(format!(
            "nevpt2 cubic QD Z share: the scratch holds {len} doubles and the host end {room}, \
             under the {need} and {host_need} of {k} coordinates"
        )));
    }
    Ok(work)
}

/// The inner product of two host vectors.
fn dot(u: &[f64], v: &[f64]) -> f64 {
    u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>()
}

/// The roots on the host and their pairs.
struct Roots {
    weights: Vec<f64>,
    /// Every pair r < s, s inner.
    rotations: Vec<(usize, usize)>,
    /// Whether each pair is a parameter of the relaxed Hessian's columns.
    rotates: Vec<bool>,
    /// A root's length.
    l: usize,
    /// The roots, side by side.
    c: Vec<f64>,
}

impl Roots {
    /// The roots `c` of `l` at their `weights` and pairs.
    fn new(weights: Vec<f64>, rotations: Vec<(usize, usize)>, l: usize, c: Vec<f64>) -> Self {
        let rotates = rotating_pairs(&weights).collect();
        Self {
            weights,
            rotations,
            rotates,
            l,
            c,
        }
    }

    /// Root `r`'s block of `v`.
    fn root(&self, v: &[f64], r: usize) -> Vec<f64> {
        v[r * self.l..(r + 1) * self.l].to_vec()
    }

    /// Takes `v` off every root.
    fn off(&self, v: &mut [f64]) {
        let l = self.l;
        for q in 0..self.weights.len() {
            let cq = &self.c[q * l..(q + 1) * l];
            let along = dot(cq, v);
            v.iter_mut().zip(cq).for_each(|(x, c)| *x -= along * c);
        }
    }

    /// Θ^A's entry of the pair `(r, s)` at the CI tangents `cd`.
    fn theta(&self, cd: &[f64], r: usize, s: usize) -> f64 {
        let c = &self.c;
        0.5 * (dot(&self.root(c, s), &self.root(cd, r)) - dot(&self.root(c, r), &self.root(cd, s)))
    }
}

/// A coupled product's covectors on the host: its orbital rows, its CI
/// rows and a row a pair.
struct Covector {
    o: Vec<f64>,
    ci: Vec<f64>,
    theta: Vec<f64>,
}

/// The point's λ side on the host.
struct Point {
    /// K(Z), `n_mo²`.
    k_z: Vec<f64>,
    /// Ĝ_Θ as an antisymmetric R × R, [s][r] at `s + nr r`.
    g_rot: Vec<f64>,
    /// Ĝ, `n_mo²`.
    g_full: Vec<f64>,
    /// z and Ĝ's CI rows, a root each.
    z: Vec<Vec<f64>>,
    g: Vec<Vec<f64>>,
}

/// What every coordinate of the frame part reads.
struct Fixed<'a> {
    orbitals: &'a Orbitals<'a>,
    roots: &'a Roots,
    point: &'a Point,
}

/// A coordinate's host side.
struct Coordinate {
    /// κ, its pairs' entries halved.
    half: Vec<f64>,
    /// Θ^A[s][r] at `s + nr r`.
    theta: Vec<f64>,
    /// ξ_r, a root each.
    xi: Vec<Vec<f64>>,
}

/// E″_SA(Λ, ·) on the parameter rows, as covectors.
///
/// They are the coupled product's CI rows times 2 w_r and its Θ_sr rows
/// times 2 (w_r − w_s), an equal pair's, a slot at `Rotations::Every`
/// alone, times 2. Θ is every pair's, a pair `slots` makes no parameter
/// dropped, and so are the rows.
///
/// # Errors
/// The operator's, a copy's or a read's failure.
#[expect(clippy::disallowed_macros, reason = "a row a pair on the host")]
#[track_caller]
fn coupled_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    run: &mut Run<'_, '_, '_, '_, '_, H>,
    roots: &Roots,
    slots: Rotations,
    orbital: &[f64],
    ci: &[f64],
    theta: &[f64],
) -> Result<Covector> {
    let (weights, rotations, rotates, l) =
        (&roots.weights, &roots.rotations, &roots.rotates, roots.l);
    let tenants = &mut run.tenants;
    let (count, rl) = (tenants.x_o.len(), tenants.x_c.len());
    put(
        run.held.gpu(0),
        run.host,
        &mut tenants.x_o,
        orbital.iter().copied(),
    )?;
    put(
        run.held.gpu(0),
        run.host,
        &mut tenants.x_c,
        ci.iter().copied(),
    )?;
    let kept: Vec<bool> = (rotates.iter())
        .map(|&p| p || slots == Rotations::Every)
        .collect();
    let theta: Vec<f64> = (theta.iter().zip(&kept))
        .filter_map(|(t, &p)| p.then_some(*t))
        .collect();
    let mut y_kept = vec![0.0; theta.len()];
    run.relaxed.apply_coupled_with(
        run.held,
        1,
        slots,
        (
            &part(&tenants.x_o, 0, count),
            &part(&tenants.x_c, 0, rl),
            &theta,
        ),
        (&mut tenants.y_o, &mut tenants.y_c, &mut y_kept),
    )?;
    let mut y_kept = y_kept.into_iter();
    let mut y_theta: Vec<f64> = (kept.iter())
        .map(|&p| match p {
            true => y_kept.next().unwrap_or(0.0),
            false => 0.0,
        })
        .collect();
    let o = read(run.held.gpu(0), run.host, &part(&tenants.y_o, 0, count))?;
    let mut ci = read(run.held.gpu(0), run.host, &part(&tenants.y_c, 0, rl))?;
    for (j, y) in ci.iter_mut().enumerate() {
        *y *= 2.0 * weights[j / l];
    }
    for ((y, &(r, s)), &p) in y_theta.iter_mut().zip(rotations).zip(rotates) {
        *y *= match p {
            true => 2.0 * (weights[r] - weights[s]),
            false => 2.0,
        };
    }
    Ok(Covector {
        o,
        ci,
        theta: y_theta,
    })
}

/// Ĝ at λ = (`z_o`, `z_c`, Θ = 0): its rotation rows, and its
/// active–active block from the v_r, beside `k_z` and z a root.
///
/// # Errors
/// The operator's, an RDM's, a copy's or a read's failure.
#[expect(clippy::disallowed_macros, reason = "Ĝ is held on the host")]
#[track_caller]
fn qd_point<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    run: &mut Run<'_, '_, '_, '_, '_, H>,
    orbitals: &Orbitals<'_>,
    roots: &Roots,
    k_z: Vec<f64>,
    z_o: &[f64],
    z_c: &[f64],
) -> Result<Point> {
    let (m, nc, a) = (orbitals.m, orbitals.nc, orbitals.a);
    let (rotations, l, c) = (&roots.rotations, roots.l, &roots.c);
    let nr = roots.weights.len();
    let at = coupled_rows(
        run,
        roots,
        Rotations::Unequal,
        z_o,
        z_c,
        &vec![0.0; rotations.len()],
    )?;
    let (g_o, g_c, g_theta) = (at.o, at.ci, at.theta);
    // Ĝ_Θ as an antisymmetric R × R, [s][r] at `s + nr r`.
    let mut g_rot = vec![0.0; nr * nr];
    for (g, &(r, s)) in g_theta.iter().zip(rotations) {
        g_rot[s + nr * r] = *g;
        g_rot[r + nr * s] = -g;
    }
    // Ĝ's active–active block from the v_r.
    let mut v = g_c.clone();
    for (g, &(r, s)) in g_theta.iter().zip(rotations) {
        for (o, cs) in v[r * l..(r + 1) * l].iter_mut().zip(&c[s * l..(s + 1) * l]) {
            *o += g * cs;
        }
    }
    put(
        run.held.gpu(0),
        run.host,
        &mut run.tenants.x_c,
        v.iter().copied(),
    )?;
    let mut gamma_sum = vec![0.0; a * a];
    for r in 0..nr {
        rdm::trans_rdm1(
            run.held.gpu(0),
            (run.alpha, run.beta),
            CiLayout::Full,
            &part(&run.tenants.x_c, r * l, l),
            &part(&run.roots, r * l, l),
            &mut run.tenants.gamma,
            &mut run.tenants.work,
        )?;
        let g = read(
            run.held.gpu(0),
            run.host,
            &part(&run.tenants.gamma, 0, a * a),
        )?;
        gamma_sum.iter_mut().zip(&g).for_each(|(o, g)| *o += g);
    }
    let mut g_full = orbitals.unpacked(&g_o);
    for t in 0..a {
        for u in 0..a {
            g_full[nc + t + m * (nc + u)] = gamma_sum[t * a + u] - gamma_sum[u * a + t];
        }
    }
    Ok(Point {
        k_z,
        g_rot,
        g_full,
        z: (0..nr).map(|r| roots.root(z_c, r)).collect(),
        g: (0..nr).map(|r| roots.root(&g_c, r)).collect(),
    })
}

/// Coordinate `x`'s column of the frame part into `out`.
///
/// # Errors
/// An operator's, a sigma's, a copy's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[track_caller]
fn frame_column<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    run: &mut Run<'_, '_, '_, '_, '_, H>,
    fixed: &Fixed<'_>,
    coordinates: &Coordinates<'_>,
    x: usize,
    tables: &mut Tables,
    out: &mut [f64],
) -> Result<()> {
    let (orbitals, point) = (fixed.orbitals, fixed.point);
    let (m2, rl) = (orbitals.m * orbitals.m, run.roots.len());
    let kx = &coordinates.kappa[x * m2..(x + 1) * m2];
    let cd = &coordinates.c_dot[x * rl..(x + 1) * rl];
    let at = coordinate(fixed, kx, cd);
    let rows = orbitals.packed(&orbitals.commutator(&point.g_full, &at.half));
    let turned = orbitals.commutator(&at.half, &point.k_z);
    // w_r = [D̂, B̂] c_r over X's active–active block.
    let moved = run.moved(orbitals, &turned, tables)?;
    let mut p = lambda_rows(run, fixed, &at, &moved, &orbitals.packed(&turned))?;
    equal_rows(run, fixed, &at, &mut p)?;
    assemble(fixed, &at, &rows, &p, out);
    Ok(())
}

/// A coordinate's halved κ, Θ^A and ξ_r from its κ `kx` and CI tangents
/// `cd`.
#[expect(clippy::disallowed_macros, reason = "Θ^A is R × R on the host")]
fn coordinate(fixed: &Fixed<'_>, kx: &[f64], cd: &[f64]) -> Coordinate {
    let roots = fixed.roots;
    let nr = roots.weights.len();
    let half = fixed.orbitals.halved(kx);
    // Θ^A[s][r] at `s + nr r` and ξ_r.
    let mut theta = vec![0.0; nr * nr];
    for r in 0..nr {
        for s in 0..nr {
            theta[s + nr * r] = roots.theta(cd, r, s);
        }
    }
    let xi: Vec<Vec<f64>> = (0..nr)
        .map(|r| {
            let mut v = roots.root(cd, r);
            roots.off(&mut v);
            v
        })
        .collect();
    Coordinate { half, theta, xi }
}

/// [M_A, Λ] + Λ_c's CI and Θ parts through the coupled product, at the
/// roots' `moved` and the packed `turned` κ.
///
/// # Errors
/// The operator's, a copy's or a read's failure.
#[expect(clippy::disallowed_macros, reason = "a direction on the host")]
#[track_caller]
fn lambda_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    run: &mut Run<'_, '_, '_, '_, '_, H>,
    fixed: &Fixed<'_>,
    at: &Coordinate,
    moved: &[f64],
    turned: &[f64],
) -> Result<Covector> {
    let (roots, z) = (fixed.roots, &fixed.point.z);
    let (weights, rotations, rotates, l) =
        (&roots.weights, &roots.rotations, &roots.rotates, roots.l);
    let (nr, c) = (weights.len(), &roots.c);
    let (theta, xi) = (&at.theta, &at.xi);
    // [M_A, Λ] + Λ_c's CI and Θ parts.
    let mut direction = vec![0.0; nr * l];
    for r in 0..nr {
        let mut d = roots.root(moved, r);
        roots.off(&mut d);
        for s in 0..nr {
            let t = theta[s + nr * r];
            d.iter_mut().zip(&z[s]).for_each(|(o, z)| *o -= 0.5 * t * z);
        }
        direction[r * l..(r + 1) * l].copy_from_slice(&d);
    }
    let rotation: Vec<f64> = (rotations.iter().zip(rotates))
        .map(|(&(r, s), &p)| {
            let (wr, ws) = (weights[r], weights[s]);
            let (a_sr, b_rs) = (dot(&xi[s], &z[r]), dot(&xi[r], &z[s]));
            match p {
                // An equal pair's rotation is no column of the Hessian.
                false => 0.0,
                true => {
                    dot(&roots.root(c, s), &roots.root(moved, r))
                        + 0.5 * (a_sr - b_rs)
                        + (wr * b_rs + ws * a_sr) / (wr - ws)
                }
            }
        })
        .collect();
    coupled_rows(
        run,
        roots,
        Rotations::Unequal,
        turned,
        &direction,
        &rotation,
    )
}

/// Adds an equal pair's part of Λ_c to `p`.
///
/// It is X_sr = w_r z_s·ξ_r + w_s z_r·ξ_s, the limit of (w_r − w_s) Θ_sr:
/// on the orbital rows 2 X_sr ⟨c_s|H′|c_r⟩, through root r's part along
/// c_s and root s's along c_r, X_sr / 2w each, and on its rotation row
/// 2 (E_s − E_r) X_sr.
///
/// # Errors
/// The operator's, a copy's or a read's failure.
#[expect(clippy::disallowed_macros, reason = "a direction on the host")]
#[track_caller]
fn equal_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    run: &mut Run<'_, '_, '_, '_, '_, H>,
    fixed: &Fixed<'_>,
    at: &Coordinate,
    p: &mut Covector,
) -> Result<()> {
    let (roots, z, xi) = (fixed.roots, &fixed.point.z, &at.xi);
    let (weights, rotations, rotates, l) =
        (&roots.weights, &roots.rotations, &roots.rotates, roots.l);
    let (count, c) = (fixed.orbitals.pairs.count(), &roots.c);
    if rotates.iter().any(|&p| !p) {
        let mut along = vec![0.0; weights.len() * l];
        let mut equal = vec![0.0; rotations.len()];
        for ((&(r, s), &p), e) in rotations.iter().zip(rotates).zip(&mut equal) {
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
        let e = coupled_rows(
            run,
            roots,
            Rotations::Every,
            &vec![0.0; count],
            &along,
            &equal,
        )?;
        p.o.iter_mut().zip(&e.o).for_each(|(o, e)| *o += e);
        p.ci.iter_mut().zip(&e.ci).for_each(|(o, e)| *o += e);
        p.theta.iter_mut().zip(&e.theta).for_each(|(o, e)| *o += e);
    }
    Ok(())
}

/// A coordinate's column of the frame part from Ĝ's commutator `rows` and
/// the coupled product's `p`: the orbital rows, a root's CI rows, then a
/// row a pair.
fn assemble(fixed: &Fixed<'_>, at: &Coordinate, rows: &[f64], p: &Covector, out: &mut [f64]) {
    let (roots, point) = (fixed.roots, fixed.point);
    let (rotations, l, c) = (&roots.rotations, roots.l, &roots.c);
    let (nr, count) = (roots.weights.len(), fixed.orbitals.pairs.count());
    let rl = nr * l;
    let (g_rot, g, theta, xi) = (&point.g_rot, &point.g, &at.theta, &at.xi);
    for (o, (r, p)) in out[..count].iter_mut().zip(rows.iter().zip(&p.o)) {
        *o = r + p;
    }
    for s in 0..nr {
        let block = &mut out[count + s * l..count + (s + 1) * l];
        block.copy_from_slice(&p.ci[s * l..(s + 1) * l]);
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
            p.theta[j] + 0.5 * (dot(&g[r], &xi[s]) - dot(&g[s], &xi[r])) + 0.25 * bracket;
    }
}
