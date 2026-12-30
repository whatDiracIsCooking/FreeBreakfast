//! Forms L_xy's z_o pieces along z's orbital rotation and z_c's transition densities.
//!
//! **L_xy's z part** is E_xy at the derivative of the averaged densities
//! along z, E_xy being affine in them at a fixed core:
//!
//! - **z_o's** ([`Tenants::z_o`]) is E_xy's pieces along C → C (1 + ε K),
//!   K z's orbital part, at the average's RDMs: `derivative`'s
//!   [`fock_rotated`](derivative::Tenants::fock_rotated), then `exy`'s and
//!   `hessian_explicit`'s `rotated`, handed out as their
//!   [`Connection`] and [`Pieces`]. With a base, root I's and z_c's
//!   `(γ_I + γ_T, Γ_I + Γ_T)`, the explicit pieces are the root's one
//!   explicit pass: `rotated`'s two passes with root I's and z's densities
//!   folded in, no `hessian_explicit::Tenants::build` beside them.
//! - **z_c's** ([`Tenants::z_c`]) is E_xy at the transition RDMs
//!   `Σ_r w_r (⟨dc_r|E|c_r⟩ + ⟨c_r|E|dc_r⟩)`, `dc_r = d_r + Σ_s Θ_sr c_s`
//!   with no core weight, and at F^\[x\] there. Both are formed by exact
//!   polarization ([`Tenants::transition`]), the difference of `rdm12` and
//!   of `derivative`'s F^\[x\] at `c_r + ½ dc_r` and `c_r − ½ dc_r`, and
//!   handed out as densities
//!   ([`Transition`]): the step's one explicit pass, [`Tenants::z_o`]'s
//!   with its base, takes them beside root I's at `(γ_I + γ_T, Γ_I +
//!   Γ_T)`, and its connection `F^[x]_I + F^[x]_T`, the core once. So the
//!   step calls `z_c` first.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};

use super::{GPU0, Shape, Tenants, Transition, Z};
use crate::derivative::{self, Point};
use crate::exy::{self, Connection};
use crate::hessian_explicit::{self, Pieces};
use crate::home;
use crate::orbital_pairs::Pairs;

impl Tenants<'_> {
    /// L_xy's z_o part (the module's "L_xy's z part") into `into`: E_xy's
    /// pieces along C → C (1 + ε K), K z's orbital part unpacked, at the
    /// average's RDMs and functional ω = 1. `point` is the average's
    /// ([`derivative::Point`] at its weights), `z` one column in the
    /// operator's layout ([`Spans::new`]'s), on the host. The rotated
    /// F^\[x\] is `walk`'s [`derivative::Tenants::fock_rotated`] a run of the
    /// [`Spans`]' `atoms` at a time, then `connection`'s
    /// [`exy::Tenants::rotated`] and `explicit`'s
    /// [`hessian_explicit::Tenants::rotated`] take it, each laid out with
    /// its rotation for these orbitals and every atom; `(s_x, h_x)` are
    /// every coordinate's first derivatives of S and h, `(metric, m1)` the
    /// fit's metric and its derivative on gpu0. `base` is
    /// [`hessian_explicit::Tenants::rotated`]'s, on the host: at a state
    /// average's root I, `(γ_I + γ_T, Γ_I + Γ_T)` with [`Self::z_c`]'s
    /// transition RDMs, and the explicit pieces are then the root's whole
    /// explicit pass at those densities and along K. The manager is made
    /// at a least holding the three calls'; its passes are over every GPU
    /// with the GPU guards and the manager's in `held`, the rest on gpu0's
    /// stream and the host. The host's one-electron, overlap and metric
    /// terms at the pieces' D^AO, W and W_PQ are the caller's. Its scopes,
    /// under the caller's: `kappa`, `rotated fock` holding the runs', then
    /// `rotated connection` and `rotated explicit`.
    ///
    /// # Errors
    /// The parts' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_z`]. If the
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
            && eq!(h_x.len(), s_x.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the three parts, the integrals, the fit, the point, z, the base and where the pieces go"
    )]
    #[track_caller]
    pub fn z_o(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, connection, explicit): (
            &mut derivative::Tenants<'_>,
            &mut exy::Tenants<'_>,
            &mut hessian_explicit::Tenants<'_>,
        ),
        (s_x, h_x): (&[f64], &[f64]),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        point: &Point<'_>,
        z: &[f64],
        base: Option<(&[f64], &[f64])>,
        (into_connection, into_explicit): (Connection<'_>, Pieces<'_>),
    ) -> Status {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            count,
            atoms,
            ..
        } = self.shape;
        let (n2, m2, a2, a4, o) = (n * n, m * m, a * a, a.pow(4), nc + a);
        let n_atom = bases.0.natoms() as usize;
        let Z {
            pairs: packed,
            kappa,
            h_io,
            h_rdms,
            h_fock,
            h_store,
            h_partner,
            ..
        } = self
            .z
            .as_mut()
            .expect("the spans were laid out with Spans::with_z");
        let kappa_scope = scope!("kappa");
        {
            // K from z's pairs; γ̄ and Γ̄ read back.
            let gpu = held.gpu(GPU0);
            let mut io = home(h_io, "uploads'");
            io[..count].copy_from_slice(&z[..count]);
            let io = turn_read!(gpu.stream().upload(&mut part_mut(packed, 0, count), io)?)?;
            Pairs::new(m, nc, a)?.unpack(gpu, &*packed, kappa)?;
            let io = turn_read!(gpu.stream().download(io, &point.rdms.0)?)?;
            h_rdms[..a2].copy_from_slice(&io[..a2]);
            let io = turn_read!(gpu.stream().download(io, &point.rdms.1)?)?;
            h_rdms[a2..a2 + a4].copy_from_slice(&io[..a4]);
            *h_io = Some(io);
        }
        drop(kappa_scope);
        let k = part(&*kappa, 0, m2);
        let rotated = scope!("rotated fock");
        let mut start = 0;
        while start < n_atom {
            let run = start..(start + atoms).min(n_atom);
            walk.fock_rotated(
                manager,
                (dims, bases),
                held,
                run.clone(),
                &h_x[3 * start * n2..3 * run.end * n2],
                m1,
                point,
                k,
                &mut h_fock[3 * start * m2..3 * run.end * m2],
            )?;
            start = run.end;
        }
        drop(rotated);
        let (gamma, gamma2) = h_rdms[..a2 + a4].split_at(a2);
        let stage = scope!("rotated connection");
        connection.rotated(
            manager,
            (dims, bases.0),
            held,
            (point.c, m),
            (nc, a),
            (gamma, gamma2, 1.0),
            point.h,
            (s_x, &h_fock[..3 * n_atom * m2]),
            k,
            into_connection,
        )?;
        drop(stage);
        let _stage = scope!("rotated explicit");
        explicit.rotated(
            manager,
            (dims, bases),
            held,
            (point.c, m),
            (nc, a),
            (gamma, gamma2),
            base,
            (metric, m1),
            k,
            (&mut h_store[..q * o * m], &mut h_partner[..q * o * m]),
            into_explicit,
        )
    }

    /// L_xy's z_c part's densities (the module's "L_xy's z part") into
    /// `into`: the roots' change `dc_r = d_r + Σ_s Θ_sr c_s`, d_r z's CI
    /// rows taken off every root and Θ its rotating pairs', then
    /// [`Self::transition`] at the point's C and the average's weights over
    /// `c_r + ½ dc_r` less `c_r − ½ dc_r`, which is
    /// `Σ_r w_r (⟨dc_r|E|c_r⟩ + ⟨c_r|E|dc_r⟩)` and F^\[x\] there. `point` is
    /// the average's, `active` the `(e_core, integrals)`
    /// [`EriManager::active_space`] gave at its C, `sigma` and `sets` the
    /// CI's for `walk`'s run, `z` one column in the operator's layout on the
    /// host, and `(s_x, h_x)` and `m1` as [`Self::z_o`]'s. The step folds
    /// them into its one explicit pass beside root I's densities
    /// (`docs/casscf_hessian.md`, "The state-averaged Hessian").
    ///
    /// # Errors
    /// [`Self::transition`]'s, and the roots' read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_z`]. If the
    /// manager's state is held elsewhere: the caller did not declare the
    /// manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(z.len(), self.shape.size)
            && eq!(point.weights.len(), self.shape.roots)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots),
        "z is one column of the spans' layout, at the spans' roots"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(h_x.len(), s_x.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(into.gamma.len(), self.shape.a * self.shape.a)
            && eq!(into.gamma2.len(), self.shape.a.pow(4))
            && eq!(
                into.fock.len(),
                3 * bases.0.natoms() as usize * self.shape.m * self.shape.m
            ),
        "γ_T is n_act², Γ_T n_act⁴ and F^[x]_T 3 n_atom n_mo²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the CI, the integrals, the point, the active space, z and where the densities go"
    )]
    #[track_caller]
    pub fn z_c(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (s_x, h_x): (&[f64], &[f64]),
        m1: Part<'_, f64>,
        point: &Point<'_>,
        active: (f64, &ActiveSpaceInto<'_>),
        z: &[f64],
        into: Transition<'_>,
    ) -> Status {
        let Shape {
            count,
            dim,
            roots: nr,
            theta,
            ..
        } = self.shape;
        let lr = dim * nr;
        let rotations = self.shape.rotations;
        let zs = self
            .z
            .as_mut()
            .expect("the spans were laid out with Spans::with_z");
        let (mut plus, mut minus) = zs
            .h_vectors
            .take()
            .expect("the vectors' host ends are home: no earlier call failed");
        {
            let gpu = held.gpu(GPU0);
            let io = home(&mut zs.h_io, "roots' read");
            let io = turn_read!(gpu.stream().download(io, &point.roots)?)?;
            plus[..lr].copy_from_slice(&io[..lr]);
            zs.h_io = Some(io);
        }
        // dc_r = d_r − Σ_s c_s (c_s · d_r) + Σ_s Θ_sr c_s.
        let c = &plus[..lr];
        let dc = &mut minus[..lr];
        dc.copy_from_slice(&z[count..count + lr]);
        for r in 0..nr {
            for s in 0..nr {
                let cs = &c[s * dim..][..dim];
                let overlap: f64 = cs
                    .iter()
                    .zip(&dc[r * dim..][..dim])
                    .map(|(x, y)| x * y)
                    .sum();
                for (d, x) in dc[r * dim..][..dim].iter_mut().zip(cs) {
                    *d -= overlap * x;
                }
            }
        }
        let rotating = (0..nr)
            .flat_map(|low| (low + 1..nr).map(move |high| (low, high)))
            .zip(rotations.pairs(point.weights))
            .filter_map(|(pair, rotates)| rotates.then_some(pair));
        for ((low, high), value) in rotating.zip(&z[count + lr..count + lr + theta]) {
            for i in 0..dim {
                dc[low * dim + i] += value * c[high * dim + i];
                dc[high * dim + i] -= value * c[low * dim + i];
            }
        }
        // c ± ½ dc, whose RDMs' difference is Σ_r w_r {c_r, dc_r}.
        for (p, m) in plus[..lr].iter_mut().zip(minus[..lr].iter_mut()) {
            (*p, *m) = (*p + 0.5 * *m, *p - 0.5 * *m);
        }
        let done = self.transition(
            manager,
            (dims, bases),
            held,
            (walk, sigma, sets),
            (s_x, h_x),
            m1,
            point,
            (point.c, Some(active)),
            (point.weights, &plus[..lr], &minus[..lr]),
            into,
        );
        if let Some(zs) = self.z.as_mut() {
            zs.h_vectors = Some((plus, minus));
        }
        done
    }
}
