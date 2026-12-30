//! Computes Z's share of b^A at one root (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx).
//!
//! It is D_A of Z·g's part of L_x at the gradient's multipliers λ = (Z,
//! z), over a run of coordinates, in the fixture's own frame (L_x's rows
//! along C′ e^δ and e^𝒦 c′ at the moved point), its two parts apart.
//!
//! **The joint part** is the derivative of λ·∇E_cas over one exponential
//! C e^K, K and the CI generator together: I^A λ from
//! [`ThirdDerivative::apply_integrals`] at the coordinates' integral
//! derivatives, and 𝒯(·, x^A, λ) from [`ThirdDerivative::apply`] at the
//! columns (κ_nr^A, c^A).
//!
//! **The frame part** is what the own frame adds. With F(K) = E_cas(C e^K)
//! and its gradient zero at the point in every block, the
//! Baker–Campbell–Hausdorff terms of C e^{κ^A} e^δ e^{εK(Z)} past the joint
//! form, κ_oo^A's own third derivative turned into commutators by
//! F's invariance under an inactive rotation, leave, for a parameter row δ,
//!
//! ```text
//! ⟨Ĝ_Z, [M_A, δ]⟩ + E″_cas(δ, [M_A, K(Z)]),    M_A = κ_oo^A + ½ κ_nr^A
//! ```
//!
//! Ĝ_Z = E″_cas(λ, ·) as an antisymmetric matrix of packed derivatives:
//! its (κ_nr) entries the CASSCF operator's orbital rows at λ, its
//! active–active block 2 (γ_tu − γ_ut), γ_tu = ⟨y|E_tu|c⟩ the transition
//! 1-RDM of the operator's CI rows y with the root, its core–core and
//! virtual–virtual blocks zero. On the nr rows the first term is
//! [Ĝ_Z, M_A]'s entries; on the CI rows it is the moving projector's
//! −(c^A · ĝ_c) c, ĝ_c = E″_cas(λ, ·)'s CI rows, b^A's row along the
//! root (Q′ ĝ_c with Q′ = 1 − c′ c′ᵀ, c · ĝ_c being zero at the point). The second is one
//! coupled product ([`RelaxedHessian::apply_coupled`]) at X = [M_A, K(Z)],
//! its nr entries the orbital column and its active–active block W the CI
//! direction w = Σ_tu W_tu E_tu c = [D̂, B̂] c, D = diag(0, 1, …) and
//! B_tu = W_tu / (t − u), four one-body sigmas over the caller's spare
//! [`Sigma`].
//!
//! Both parts' κ_oo rows are zero: F's invariance under an inactive
//! rotation makes them the path derivative of the CASSCF gradient, zero
//! along x^A. E_cas's own share of b^A is its CP residual, stated zero.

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
use fb_mcscf::third_derivative::ThirdDerivative;

use super::super::adjoint::{put, read};

/// What [`z_share`] returns, each a coordinate's column after another over
/// [`Pairs`]' packed order then the root's determinants.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ZShare {
    /// I^A λ + 𝒯(·, x^A, λ).
    pub joint: Vec<f64>,
    /// ⟨Ĝ_Z, [M_A, ·]⟩ + E″_cas(·, [M_A, K(Z)]).
    pub frame: Vec<f64>,
}

/// Returns the `(device, host)` doubles [`z_share`] takes over `k`
/// coordinates at `(n_mo, n_core, n_act)` orbitals over the strings
/// `sizing` was laid out for.
///
/// They are the columns and two covectors a coordinate, a product's two
/// columns and two covectors, six CI vectors, γ and the larger of a
/// sigma's and the transition RDM's scratch; on the host, a sigma's table
/// or a column, whichever is larger.
///
/// # Errors
/// [`Pairs::new`]'s.
pub fn z_share_scratch(
    sizing: &SigmaSpans,
    (n_mo, n_core, n_act): (usize, usize, usize),
    k: usize,
) -> Result<(usize, usize)> {
    let count = Pairs::new(n_mo, n_core, n_act)?.count();
    let l = sizing.dim(CiLayout::Full);
    let size = count + l;
    let work = sizing
        .scratch_len(CiLayout::Full)
        .max(rdm::scratch_len(n_act, l));
    Ok((
        3 * k * size + 2 * count + 8 * l + n_act * n_act + work,
        sizing.staging_len().max(size),
    ))
}

/// Returns b^A's Z share (the module's doc) over the k coordinates of
/// `kappa` and `c_dot`.
///
/// They are each x^A's total κ (`n_mo²` column-major, κ_nr + κ_oo) and c^A
/// (the root's full layout, off the root), on the host, with the
/// coordinates' `(h, tau, w)` on gpu0 as
/// [`ThirdDerivative::apply_integrals`] takes them. `third` is built along
/// λ = (`z_o`, `z_c`) at the root `c` of weight 1 and `relaxed` at the
/// same point and root; `sigma` is a spare sigma over `sets`, whose
/// integrals this rewrites. `scratch` and the host end hold
/// [`z_share_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`z_share_scratch`]'s; [`Pairs::new`]'s; an operator's, a sigma's, an
/// RDM's, a copy's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(third.weights().len(), 1), "one root, of weight 1")]
#[debug_requires(
    eq!(z_o.len() + z_c.len(), third.size()) && eq!(c.len(), z_c.len()),
    "λ is one column of the operator over the root's layout"
)]
#[debug_requires(
    eq!(kappa.len() % (n_mo * n_mo), 0)
        && eq!(c_dot.len() * n_mo * n_mo, kappa.len() * c.len()),
    "κ and c^A are whole coordinates"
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
pub fn z_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    held: &mut Held<'_>,
    (third, relaxed): (&mut ThirdDerivative<'_, '_>, &mut RelaxedHessian<'_, '_>),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    (n_mo, n_core, n_act): (usize, usize, usize),
    (c, (z_o, z_c)): (Part<'_, f64>, (&[f64], &[f64])),
    (h, tau, w): (&Part<'_, f64>, &Part<'_, f64>, &Part<'_, f64>),
    (kappa, c_dot): (&[f64], &[f64]),
    scratch: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<ZShare> {
    let (m, nc, a) = (n_mo, n_core, n_act);
    let m2 = m * m;
    let pairs = Pairs::new(m, nc, a)?;
    let (count, l) = (pairs.count(), c.len());
    let size = count + l;
    let k = kappa.len() / m2;
    let work = sigma
        .scratch_len(CiLayout::Full)
        .max(rdm::scratch_len(a, l));
    let need = 3 * k * size + 2 * count + 8 * l + a * a + work;
    let room = host.as_ref().map_or(0, HostSlice::len);
    let host_need = sigma.staging_len().max(size);
    if scratch.len() < need || room < host_need {
        return Err(Error::config(format!(
            "nevpt2 cubic Z share: the scratch holds {} doubles and the host end {room}, under \
             the {need} and {host_need} of {k} coordinates",
            scratch.len()
        )));
    }
    let (columns, mut rest) = split_at_mut(scratch, k * size);
    let (y_i, mut rest) = split_at_mut(&mut rest, k * size);
    let (y_t, mut rest) = split_at_mut(&mut rest, k * size);
    let (x_o, mut rest) = split_at_mut(&mut rest, count);
    let (y_o, mut rest) = split_at_mut(&mut rest, count);
    let (x_c, mut rest) = split_at_mut(&mut rest, l);
    let (y_c, mut rest) = split_at_mut(&mut rest, l);
    let (v_d, mut rest) = split_at_mut(&mut rest, l);
    let (v_b, mut rest) = split_at_mut(&mut rest, 2 * l);
    let (v_bo, mut rest) = split_at_mut(&mut rest, 2 * l);
    let (v_db, mut rest) = split_at_mut(&mut rest, l);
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
        roots: c,
        tenants,
        host,
        who: "nevpt2 cubic Z share's",
    };
    let k_z = orbitals.unpacked(z_o);

    // The joint part: I^A λ and 𝒯(·, x^A, λ).
    let joint = run.joint(third, &coordinates, size, |x| {
        orbitals
            .packed(&kappa[x * m2..(x + 1) * m2])
            .into_iter()
            .chain(c_dot[x * l..(x + 1) * l].iter().copied())
    })?;
    let point = point(&mut run, &orbitals, k_z, z_o, z_c)?;
    let mut tables = run.diagonal(a)?;

    // The frame part, a coordinate at a time.
    let mut frame = vec![0.0; k * size];
    for x in 0..k {
        let out = &mut frame[x * size..(x + 1) * size];
        frame_column(
            &mut run,
            &orbitals,
            &coordinates,
            x,
            &point,
            &mut tables,
            out,
        )?;
    }
    Ok(ZShare { joint, frame })
}

/// The orbital spaces and their packed pairs.
pub(super) struct Orbitals<'a> {
    pub(super) m: usize,
    pub(super) nc: usize,
    pub(super) a: usize,
    pub(super) pairs: &'a Pairs,
}

#[expect(
    clippy::disallowed_macros,
    reason = "n_mo² matrices are held on the host"
)]
impl Orbitals<'_> {
    /// The packed parameters of an antisymmetric `n_mo²` matrix.
    pub(super) fn packed(&self, x: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; self.pairs.count()];
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = self.pairs.position(p, q) {
                    out[at] = x[p + m * q];
                }
            }
        }
        out
    }

    /// The antisymmetric `n_mo²` matrix of packed parameters.
    pub(super) fn unpacked(&self, x: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; m * m];
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = self.pairs.position(p, q) {
                    out[p + m * q] = x[at];
                    out[q + m * p] = -x[at];
                }
            }
        }
        out
    }

    /// The matrix product x y, `n_mo²` column-major.
    fn product(&self, x: &[f64], y: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; m * m];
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
    }

    /// The commutator [x, y].
    pub(super) fn commutator(&self, x: &[f64], y: &[f64]) -> Vec<f64> {
        let (xy, yx) = (self.product(x, y), self.product(y, x));
        xy.iter().zip(&yx).map(|(u, v)| u - v).collect::<Vec<f64>>()
    }

    /// A coordinate's κ, its pairs' entries halved.
    pub(super) fn halved(&self, kx: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut half = kx.to_vec();
        for q in 0..m {
            for p in q + 1..m {
                if self.pairs.position(p, q).is_some() {
                    half[p + m * q] *= 0.5;
                    half[q + m * p] *= 0.5;
                }
            }
        }
        half
    }
}

/// The coordinates a share runs over: their integrals on gpu0, their κ
/// and CI tangents on the host.
pub(super) struct Coordinates<'a> {
    pub(super) h: &'a Part<'a, f64>,
    pub(super) tau: &'a Part<'a, f64>,
    pub(super) w: &'a Part<'a, f64>,
    pub(super) kappa: &'a [f64],
    pub(super) c_dot: &'a [f64],
}

/// A share's tenants of its scratch, in order.
pub(super) struct Tenants<'r> {
    /// The coordinates' columns, then I^A λ and 𝒯(·, x^A, λ).
    pub(super) columns: PartMut<'r, f64>,
    pub(super) y_i: PartMut<'r, f64>,
    pub(super) y_t: PartMut<'r, f64>,
    /// A coupled product's columns and covectors.
    pub(super) x_o: PartMut<'r, f64>,
    pub(super) y_o: PartMut<'r, f64>,
    pub(super) x_c: PartMut<'r, f64>,
    pub(super) y_c: PartMut<'r, f64>,
    /// D̂ c, (c, D̂ c), B̂ of both, and D̂ B̂ c.
    pub(super) v_d: PartMut<'r, f64>,
    pub(super) v_b: PartMut<'r, f64>,
    pub(super) v_bo: PartMut<'r, f64>,
    pub(super) v_db: PartMut<'r, f64>,
    /// A transition γ, and the sigma's and the RDM's work.
    pub(super) gamma: PartMut<'r, f64>,
    pub(super) work: PartMut<'r, f64>,
}

/// The one-body tables the frame part sets the spare sigma to.
pub(super) struct Tables {
    /// The zero two-body integrals.
    zero: Vec<f64>,
    /// B̂'s table, a coordinate's.
    one: Vec<f64>,
    /// D̂'s table.
    diagonal: Vec<f64>,
}

/// The device side of a share: the operators, the roots, the scratch and
/// the host end.
pub(super) struct Run<'a, 'h, 'p, 'q, 'l, H> {
    pub(super) held: &'a mut Held<'h>,
    pub(super) relaxed: &'a mut RelaxedHessian<'p, 'q>,
    /// The spare sigma, whose integrals a share rewrites, and its strings.
    pub(super) sigma: &'a mut Sigma<'l>,
    pub(super) alpha: &'a DeviceStringSet<'a>,
    pub(super) beta: &'a DeviceStringSet<'a>,
    /// The roots on gpu0, side by side.
    pub(super) roots: Part<'a, f64>,
    pub(super) tenants: Tenants<'a>,
    pub(super) host: &'a mut Option<H>,
    /// Whose host end a refusal names.
    pub(super) who: &'static str,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Run<'_, '_, '_, '_, '_, H> {
    /// I^A λ + 𝒯(·, x^A, λ) over the coordinates, each one's `column` of
    /// `size` put first.
    ///
    /// # Errors
    /// An operator's, a copy's or a read's failure.
    #[expect(clippy::disallowed_macros, reason = "b^A is held on the host")]
    #[track_caller]
    pub(super) fn joint<I: Iterator<Item = f64>>(
        &mut self,
        third: &mut ThirdDerivative<'_, '_>,
        coordinates: &Coordinates<'_>,
        size: usize,
        column: impl Fn(usize) -> I,
    ) -> Result<Vec<f64>> {
        let tenants = &mut self.tenants;
        let k = tenants.columns.len() / size;
        for x in 0..k {
            put(
                self.held.gpu(0),
                self.host,
                &mut part_mut(&mut tenants.columns, x * size, size),
                column(x),
            )?;
        }
        let integrals = (coordinates.h, coordinates.tau, coordinates.w);
        third.apply_integrals(self.held, k, integrals, &mut tenants.y_i)?;
        third.apply(
            self.held,
            k,
            &part(&tenants.columns, 0, k * size),
            &mut tenants.y_t,
        )?;
        let mut joint = vec![0.0; k * size];
        for x in 0..k {
            let i = read(
                self.held.gpu(0),
                self.host,
                &part(&tenants.y_i, x * size, size),
            )?;
            let t = read(
                self.held.gpu(0),
                self.host,
                &part(&tenants.y_t, x * size, size),
            )?;
            for (o, (i, t)) in joint[x * size..(x + 1) * size]
                .iter_mut()
                .zip(i.iter().zip(&t))
            {
                *o = i + t;
            }
        }
        Ok(joint)
    }

    /// Sets the spare sigma's integrals to the one-body `h_eff` alone.
    ///
    /// # Errors
    /// The copy's failure.
    ///
    /// # Panics
    /// If the host end is not home: an earlier read failed and took it.
    #[track_caller]
    fn one_body(&mut self, h_eff: &[f64], zero: &[f64]) -> Result<()> {
        let end = fb_mcscf::home(self.host, self.who);
        *self.host = Some(turn_read!(self.sigma.set_integrals(
            self.held.gpu(0).stream(),
            0.0,
            h_eff,
            zero,
            end
        )?)?);
        Ok(())
    }

    /// D̂ c over the spare sigma, its integrals one-body alone, and the
    /// tables at `a` active orbitals.
    ///
    /// # Errors
    /// A sigma's or a copy's failure.
    ///
    /// # Panics
    /// If the host end is not home: an earlier read failed and took it.
    #[expect(clippy::disallowed_macros, reason = "a one-body table on the host")]
    #[track_caller]
    pub(super) fn diagonal(&mut self, a: usize) -> Result<Tables> {
        let (zero, mut one) = (vec![0.0; a.pow(4)], vec![0.0; a * a]);
        for t in 0..a {
            one[t * a + t] = t as f64;
        }
        let diagonal = one.clone();
        self.one_body(&diagonal, &zero)?;
        self.sigma.apply(
            self.held.gpu(0),
            self.alpha,
            self.beta,
            CiLayout::Full,
            &self.roots,
            &mut self.tenants.v_d,
            &mut self.tenants.work,
        )?;
        Ok(Tables {
            zero,
            one,
            diagonal,
        })
    }

    /// [D̂, B̂] c on the host, B̂ over the active–active block of `turned`.
    ///
    /// # Errors
    /// A sigma's, a copy's or a read's failure.
    ///
    /// # Panics
    /// If the host end is not home: an earlier read failed and took it.
    #[track_caller]
    pub(super) fn moved(
        &mut self,
        orbitals: &Orbitals<'_>,
        turned: &[f64],
        tables: &mut Tables,
    ) -> Result<Vec<f64>> {
        let (m, nc, a) = (orbitals.m, orbitals.nc, orbitals.a);
        let l = self.roots.len();
        for t in 0..a {
            for u in 0..a {
                tables.one[t * a + u] = match t == u {
                    true => 0.0,
                    false => turned[nc + t + m * (nc + u)] / (t as f64 - u as f64),
                };
            }
        }
        let stream = self.held.gpu(0).stream();
        stream.copy_device(&mut part_mut(&mut self.tenants.v_b, 0, l), &self.roots)?;
        stream.copy_device(
            &mut part_mut(&mut self.tenants.v_b, l, l),
            &part(&self.tenants.v_d, 0, l),
        )?;
        self.one_body(&tables.one, &tables.zero)?;
        self.sigma.apply(
            self.held.gpu(0),
            self.alpha,
            self.beta,
            CiLayout::Full,
            &part(&self.tenants.v_b, 0, 2 * l),
            &mut self.tenants.v_bo,
            &mut self.tenants.work,
        )?;
        self.one_body(&tables.diagonal, &tables.zero)?;
        self.sigma.apply(
            self.held.gpu(0),
            self.alpha,
            self.beta,
            CiLayout::Full,
            &part(&self.tenants.v_bo, 0, l),
            &mut self.tenants.v_db,
            &mut self.tenants.work,
        )?;
        let db = read(self.held.gpu(0), self.host, &part(&self.tenants.v_db, 0, l))?;
        let bd = read(self.held.gpu(0), self.host, &part(&self.tenants.v_bo, l, l))?;
        Ok(db.iter().zip(&bd).map(|(u, v)| u - v).collect())
    }
}

/// The point's λ side on the host.
struct Point {
    /// K(Z), `n_mo²`.
    k_z: Vec<f64>,
    /// Ĝ_Z, `n_mo²`, and its CI rows.
    g_z: Vec<f64>,
    g_c: Vec<f64>,
    /// The root.
    root: Vec<f64>,
}

/// E″_cas(·, (`orbital`, `ci`)) as its orbital and CI covectors on the
/// host.
///
/// # Errors
/// The operator's, a copy's or a read's failure.
#[track_caller]
fn coupled<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    run: &mut Run<'_, '_, '_, '_, '_, H>,
    orbital: &[f64],
    ci: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let tenants = &mut run.tenants;
    let (count, l) = (tenants.x_o.len(), tenants.x_c.len());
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
    run.relaxed.apply_coupled(
        run.held,
        1,
        (
            &part(&tenants.x_o, 0, count),
            &part(&tenants.x_c, 0, l),
            &[],
        ),
        (&mut tenants.y_o, &mut tenants.y_c, &mut []),
    )?;
    Ok((
        read(run.held.gpu(0), run.host, &part(&tenants.y_o, 0, count))?,
        read(run.held.gpu(0), run.host, &part(&tenants.y_c, 0, l))?,
    ))
}

/// Ĝ_Z: the operator at λ = (`z_o`, `z_c`), its active–active block from
/// its CI rows, beside `k_z` and the root.
///
/// # Errors
/// The operator's, an RDM's, a copy's or a read's failure.
#[track_caller]
fn point<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    run: &mut Run<'_, '_, '_, '_, '_, H>,
    orbitals: &Orbitals<'_>,
    k_z: Vec<f64>,
    z_o: &[f64],
    z_c: &[f64],
) -> Result<Point> {
    let (m, nc, a) = (orbitals.m, orbitals.nc, orbitals.a);
    let l = run.roots.len();
    let (g_o, g_c) = coupled(run, z_o, z_c)?;
    rdm::trans_rdm1(
        run.held.gpu(0),
        (run.alpha, run.beta),
        CiLayout::Full,
        &part(&run.tenants.y_c, 0, l),
        &run.roots,
        &mut run.tenants.gamma,
        &mut run.tenants.work,
    )?;
    let gamma = read(
        run.held.gpu(0),
        run.host,
        &part(&run.tenants.gamma, 0, a * a),
    )?;
    let root = read(run.held.gpu(0), run.host, &run.roots)?;
    let mut g_z = orbitals.unpacked(&g_o);
    for t in 0..a {
        for u in 0..a {
            g_z[nc + t + m * (nc + u)] = 2.0 * (gamma[t * a + u] - gamma[u * a + t]);
        }
    }
    Ok(Point {
        k_z,
        g_z,
        g_c,
        root,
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
    orbitals: &Orbitals<'_>,
    coordinates: &Coordinates<'_>,
    x: usize,
    point: &Point,
    tables: &mut Tables,
    out: &mut [f64],
) -> Result<()> {
    let (m2, l) = (orbitals.m * orbitals.m, run.roots.len());
    let count = orbitals.pairs.count();
    let half = orbitals.halved(&coordinates.kappa[x * m2..(x + 1) * m2]);
    let rows = orbitals.packed(&orbitals.commutator(&point.g_z, &half));
    let turned = orbitals.commutator(&half, &point.k_z);
    // w = [D̂, B̂] c over X's active–active block.
    let direction = run.moved(orbitals, &turned, tables)?;
    let (p_o, p_c) = coupled(run, &orbitals.packed(&turned), &direction)?;
    for (o, (r, p)) in out[..count].iter_mut().zip(rows.iter().zip(&p_o)) {
        *o = r + p;
    }
    let turn: f64 = (coordinates.c_dot[x * l..(x + 1) * l].iter().zip(&point.g_c))
        .map(|(u, g)| 2.0 * u * g)
        .sum();
    for (o, (p, r)) in out[count..].iter_mut().zip(p_c.iter().zip(&point.root)) {
        *o = 2.0 * p - turn * r;
    }
    Ok(())
}
