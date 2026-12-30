//! Assembles L_xy's whole z part and the Z terms over a caller's columns.
//!
//! The host's one-electron, overlap and metric terms are the caller's,
//! but for **the whole z part** ([`Tenants::lxy`]), the block a caller
//! that folds nothing takes: z_c's densities first, E_xy at them with no
//! core weight (`exy`'s and `hessian_explicit`'s `build` at ω = 0, which is
//! E_xy(γ + γ_T, F + F_T) − E_xy(γ, F) exactly), then z_o's pieces with no
//! base, so its explicit pass is the multipliers' own, then the host's
//! terms at the two's summed D^AO, W and W_PQ.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::PointCharge;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use super::{GPU0, Shape, Tenants, Transition};
use crate::derivative::{self, Point};
use crate::exy::{self, Connection};
use crate::hessian_explicit::{self, Pieces};
use crate::hessian_response::Columns;
use crate::home;
use crate::third_derivative::ThirdDerivative;

impl Tenants<'_> {
    /// L_xy's whole z part into `out`, `3 n_atom × 3 n_atom` at `x · 3
    /// n_atom + y`, hartree/bohr²: Z·∂²g/∂R∂R at the caller's multipliers z
    /// (one column in the operator's layout, on the host), the module's
    /// "L_xy's z part" taken with no base, so no right-hand side's
    /// densities. [`Self::z_c`]'s transition densities first, E_xy at them
    /// with no core weight (`exy`'s and `hessian_explicit`'s `build` at ω =
    /// 0, E_xy being affine in the densities at a fixed core, so E_xy(γ +
    /// γ_T, F + F_T) − E_xy(γ, F) exactly); then [`Self::z_o`] without a
    /// base, its one explicit pass the multipliers' own; then the host's
    /// one-electron, overlap and metric terms at the two's summed D^AO, W
    /// and W_PQ (`kinetic_hessian` and `potential_en_hessian` at the
    /// nuclei `charges`, `−overlap_hessian`, `metric_hessian`), and their
    /// pieces. At one root of weight 1 it is a one-root Lagrangian's L_AB
    /// (`docs/nevpt2_hessian.md`, "The Z terms"); at a state average's
    /// weights, (Z, {z_r}, Θ) with Θ at the pairs that rotate, as the
    /// operator lays them out. `point`, `active`, `(walk, sigma, sets)`,
    /// `(s_x, h_x)` and `(metric, m1)` are [`Self::z_c`]'s and
    /// [`Self::z_o`]'s; `connection` and `explicit` are laid out with their
    /// rotation for these orbitals and every atom. Its host ends are the
    /// [`Spans::with_lxy`]'s.
    ///
    /// # Errors
    /// The parts' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_lxy`]. If the
    /// manager's state is held elsewhere: the caller did not declare the
    /// manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(z.len(), self.shape.size) && eq!(point.weights.len(), self.shape.roots),
        "z is one column of the spans' layout, at the spans' roots"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(h_x.len(), s_x.len())
            && eq!(charges.len(), bases.0.natoms() as usize),
        "S^x and h^x are every coordinate's AO blocks, a charge an atom"
    )]
    #[debug_requires(
        eq!(out.len(), 9 * bases.0.natoms() as usize * bases.0.natoms() as usize),
        "out is 3 n_atom × 3 n_atom"
    )]
    #[debug_requires(
        self.lxy
            .as_ref()
            .is_none_or(|l| l.n_atom == bases.0.natoms() as usize),
        "the spans' L_xy host ends are for every atom"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the CI, the two parts, the integrals, the fit, the point, the active space, z and out"
    )]
    #[track_caller]
    pub fn lxy(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (connection, explicit): (&mut exy::Tenants<'_>, &mut hessian_explicit::Tenants<'_>),
        (s_x, h_x, charges): (&[f64], &[f64], &[PointCharge]),
        fit: (Part<'_, f64>, Part<'_, f64>),
        point: &Point<'_>,
        active: (f64, &ActiveSpaceInto<'_>),
        z: &[f64],
        out: &mut [f64],
    ) -> Status {
        let Shape { n, m, nc, a, q, .. } = self.shape;
        let mut lxy = self
            .lxy
            .take()
            .expect("the spans were laid out with Spans::with_lxy");
        let n_atom = bases.0.natoms() as usize;
        let (n3, o) = (3 * n_atom, nc + a);
        let (nn, n2) = (n3 * n3, n * n);
        let HostEnds {
            gamma,
            gamma2,
            fock,
            pieces_c,
            pieces_o,
            explicit_c,
            explicit_o,
        } = HostEnds::carve(&mut lxy.host, self.shape, n_atom);
        let done = (|| -> Status {
            self.z_c(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *sigma, sets),
                (s_x, h_x),
                fit.1,
                point,
                active,
                z,
                Transition {
                    gamma: &mut *gamma,
                    gamma2: &mut *gamma2,
                    fock: &mut *fock,
                },
            )?;
            // E_xy at the transition densities, no core weight.
            connection.build(
                manager,
                (dims, bases.0),
                held,
                (point.c, m),
                (nc, a),
                (&*gamma, &*gamma2, 0.0),
                point.h,
                (s_x, &*fock),
                connection_into(pieces_c, nn, n2),
            )?;
            {
                let side = q * o * o;
                let zs = self
                    .z
                    .as_mut()
                    .expect("the spans were laid out with Spans::with_z");
                explicit.build(
                    manager,
                    (dims, bases),
                    held,
                    (point.c, m),
                    (nc, a),
                    (&*gamma, &*gamma2, 0.0),
                    fit,
                    (&mut zs.h_store[..side], &mut zs.h_partner[..side]),
                    explicit_into(explicit_c, nn, q * q),
                )?;
            }
            // z_o's pieces, its explicit pass the multipliers' own.
            self.z_o(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *connection, &mut *explicit),
                (s_x, h_x),
                fit,
                point,
                z,
                None,
                (
                    connection_into(pieces_o, nn, n2),
                    explicit_into(explicit_o, nn, q * q),
                ),
            )
        })();
        if done.is_ok() {
            let pieces = Summed {
                nn,
                n2,
                pieces_c,
                pieces_o,
                explicit_c,
                explicit_o,
            };
            pieces.total(bases.0, bases.1, charges, out);
        }
        self.lxy = Some(lxy);
        done
    }
}

impl Tenants<'_> {
    /// The Z terms at the caller's multipliers z (one column in the
    /// operator's layout, on the host) over the caller's `columns` x^A
    /// into `out`, `3 n_atom × 3 n_atom` at `x · 3 n_atom + y`,
    /// hartree/bohr² (`docs/nevpt2_hessian.md`, "The Z terms"): L_AB by
    /// [`Self::lxy`], then I^x z by [`Self::lxl`] against x^y and x^x, and
    /// x^xᵀ T(·, ·, z) x^y by `op`'s [`ThirdDerivative::apply`], `op` the
    /// operator built at z. At a NEVPT2 cubic's first-order multipliers
    /// (Z, z)^C it is λ^C·D_AB g_cas along (κ_nr, c)
    /// (the NEVPT2 cubic's `multiplier_z`). The rest of
    /// the arguments are [`Self::lxy`]'s and [`Self::lxl`]'s.
    ///
    /// # Errors
    /// [`Self::lxy`]'s and [`Self::lxl`]'s, the operator's, an upload's and
    /// a read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_terms`]. If an
    /// earlier read through the tenants failed, which took its host end
    /// with it. [`Self::lxy`]'s.
    #[debug_requires(
        eq!(columns.size(), self.shape.size) && eq!(op.size(), self.shape.size),
        "the columns and the operator are in the spans' layout"
    )]
    #[debug_requires(
        eq!(columns.orbital.len(), 3 * bases.0.natoms() as usize * columns.count),
        "a column a coordinate"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "lxy's and lxl's: the manager's passes, the walk and the CI, the parts, the operator, the integrals, the fit, the point, the active space, the columns, z and out"
    )]
    #[track_caller]
    pub fn z_terms(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (connection, explicit): (&mut exy::Tenants<'_>, &mut hessian_explicit::Tenants<'_>),
        op: &mut ThirdDerivative<'_, '_>,
        (s_x, h_x, charges): (&[f64], &[f64], &[PointCharge]),
        fit: (Part<'_, f64>, Part<'_, f64>),
        point: &Point<'_>,
        active: (f64, &ActiveSpaceInto<'_>),
        (columns, z): (&Columns<'_>, &[f64]),
        out: &mut [f64],
    ) -> Status {
        let size = self.shape.size;
        let x = 3 * bases.0.natoms() as usize;
        let len = x * size;
        let terms = self
            .terms
            .as_mut()
            .expect("the spans were laid out with Spans::with_terms");
        let mut io = home(&mut terms.h_io, "the columns'");
        for i in 0..x {
            columns.pack(i, &mut io[i * size..(i + 1) * size]);
        }
        let stream = held.gpu(GPU0).stream();
        let io = turn_read!(stream.upload(&mut part_mut(&mut terms.v, 0, len), io)?)?;
        op.apply(
            held,
            x,
            &part(&terms.v, 0, len),
            &mut part_mut(&mut terms.y, 0, len),
        )?;
        let y = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(io, &part(&terms.y, 0, len))?
        )?;
        let mut lxl = home(&mut terms.h_lxl, "I^x z's");
        let done = self
            .lxl(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *op),
                (s_x, h_x),
                fit.1,
                point.c,
                None,
                &mut lxl[..len],
            )
            .and_then(|()| {
                self.lxy(
                    manager,
                    (dims, bases),
                    held,
                    (walk, sigma, sets),
                    (connection, explicit),
                    (s_x, h_x, charges),
                    fit,
                    point,
                    active,
                    z,
                    out,
                )
            });
        if done.is_ok() {
            for i in 0..x {
                for j in 0..x {
                    let (lxl_i, lxl_j) = (&lxl[i * size..][..size], &lxl[j * size..][..size]);
                    out[i * x + j] += columns.dot(j, lxl_i)
                        + columns.dot(i, lxl_j)
                        + columns.dot(i, &y[j * size..][..size]);
                }
            }
        }
        if let Some(terms) = self.terms.as_mut() {
            terms.h_lxl = Some(lxl);
            terms.h_io = Some(y);
        }
        done
    }
}

/// [`Tenants::lxy`]'s host ends carved: z_c's γ_T, Γ_T and F^\[x\]_T, then
/// z_c's and z_o's pieces of `exy` and of `hessian_explicit`.
struct HostEnds<'h> {
    gamma: &'h mut [f64],
    gamma2: &'h mut [f64],
    fock: &'h mut [f64],
    pieces_c: &'h mut [f64],
    pieces_o: &'h mut [f64],
    explicit_c: &'h mut [f64],
    explicit_o: &'h mut [f64],
}

impl<'h> HostEnds<'h> {
    /// The ends over `host`, [`Spans::with_lxy`](super::Spans::with_lxy)'s
    /// span for `n_atom` atoms, in its order.
    fn carve(host: &'h mut [f64], shape: Shape, n_atom: usize) -> Self {
        let Shape { n, m, a, q, .. } = shape;
        let (n3, a2, a4) = (3 * n_atom, a * a, a.pow(4));
        let (nn, n2) = (n3 * n3, n * n);
        let (gamma, rest) = host.split_at_mut(a2);
        let (gamma2, rest) = rest.split_at_mut(a4);
        let (fock, rest) = rest.split_at_mut(n3 * m * m);
        let (pieces_c, rest) = rest.split_at_mut(2 * (3 * nn + 2 * n2));
        let (explicit_c, _) = rest.split_at_mut(2 * (4 * nn + q * q));
        let (pieces_c, pieces_o) = pieces_c.split_at_mut(3 * nn + 2 * n2);
        let (explicit_c, explicit_o) = explicit_c.split_at_mut(4 * nn + q * q);
        Self {
            gamma,
            gamma2,
            fock,
            pieces_c,
            pieces_o,
            explicit_c,
            explicit_o,
        }
    }
}

/// z_c's and z_o's pieces of `exy` and of `hessian_explicit` once their
/// passes are done, which [`Tenants::lxy`] sums: `nn` a block of `(3
/// n_atom)²`, `n2` one of `n_ao²`.
struct Summed<'h> {
    nn: usize,
    n2: usize,
    pieces_c: &'h mut [f64],
    pieces_o: &'h mut [f64],
    explicit_c: &'h mut [f64],
    explicit_o: &'h mut [f64],
}

impl Summed<'_> {
    /// L_xy's z part into `out`: z_o's pieces added onto z_c's, then the
    /// connection's three blocks, the explicit pass's four and the host's
    /// kinetic, nuclear-attraction, overlap and metric terms at the summed
    /// D^AO, W and W_PQ, over the orbital basis `basis`, the fitting basis
    /// `aux` and the nuclei `charges`.
    fn total(self, basis: &BasisSet, aux: &BasisSet, charges: &[PointCharge], out: &mut [f64]) {
        let (nn, n2) = (self.nn, self.n2);
        for (to, from) in self
            .pieces_c
            .iter_mut()
            .zip(&*self.pieces_o)
            .chain(self.explicit_c.iter_mut().zip(&*self.explicit_o))
        {
            *to += from;
        }
        let (terms, ao) = self.pieces_c.split_at(3 * nn);
        let (density, weight) = ao.split_at(n2);
        let (blocks, w) = self.explicit_c.split_at(4 * nn);
        let host = [
            kinetic_hessian(basis, density),
            potential_en_hessian(basis, charges, density),
            overlap_hessian(basis, weight)
                .into_iter()
                .map(|x| -x)
                .collect(),
            metric_hessian(aux, w),
        ];
        for (i, to) in out.iter_mut().enumerate() {
            *to = (0..3).map(|k| terms[k * nn + i]).sum::<f64>()
                + (0..4).map(|k| blocks[k * nn + i]).sum::<f64>()
                + host.iter().map(|h| h[i]).sum::<f64>();
        }
    }
}

/// `exy`'s five pieces over `buf`: three `nn` blocks, then two of `n2`.
fn connection_into(buf: &mut [f64], nn: usize, n2: usize) -> Connection<'_> {
    let (second, rest) = buf.split_at_mut(nn);
    let (fock, rest) = rest.split_at_mut(nn);
    let (twice, rest) = rest.split_at_mut(nn);
    let (density, weight) = rest.split_at_mut(n2);
    Connection {
        second,
        fock,
        twice,
        density,
        weight,
    }
}

/// `hessian_explicit`'s five pieces over `buf`: four `nn` blocks, then W's
/// `q2`.
fn explicit_into(buf: &mut [f64], nn: usize, q2: usize) -> Pieces<'_> {
    let (three_center, rest) = buf.split_at_mut(nn);
    let (cross_coulomb, rest) = rest.split_at_mut(nn);
    let (cross_exchange, rest) = rest.split_at_mut(nn);
    let (cross_active, w) = rest.split_at_mut(nn);
    Pieces {
        three_center,
        cross_coulomb,
        cross_exchange,
        cross_active,
        w: &mut w[..q2],
    }
}
