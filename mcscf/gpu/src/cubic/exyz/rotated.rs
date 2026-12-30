//! Differentiates eq. exyz's pieces along an orbital rotation.
//!
//! **The rotation**, [`Tenants::rotated`]: the pieces' derivative along C
//! → C (1 + ε K) at fixed MO-basis RDMs, k = 3's share of z's orbital part
//! at a state average's root (`docs/casscf_cubic.md`, "A state average's
//! root"), as [`crate::cubic::explicit::Tenants::rotated`] is the explicit pass's.
//! Every input but F and F\[I^(z)\] moves with the orbitals alone: S^x
//! and h through C, and L, h^(z) and W^z as `Xᵀ · X` on each `n_mo²`
//! block, X = 1 + tK, their AO objects being fixed; F and F\[I^(z)\]
//! move by the caller's derivatives F′ and F\[I^(z)\]′, as `F + t F′`.
//! The pieces are then a polynomial of degree at most 10 in t (`thrice`'s
//! τ^x, L and τ^y of degree two each and Z^z of four), and the derivative
//! is the central stencil over t = ±h, …, ±5h, exact through degree 10,
//! of [`Tenants::build`] at inputs moved on gpu0: no integral is formed
//! again. h = 0.2 / ‖K‖_F keeps ‖5 h K‖ ≤ 1, so the stencil's rounding is
//! about ten times a build's, relative to the derivative.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

#[cfg(doc)]
use super::Spans;
use super::{Blocks, Connection, GPU0, Rotation, STENCIL, Shape, Tenants, congruence};
use crate::gradient::whole;
use crate::{OP_N, as_i32, home};

impl Tenants<'_> {
    /// The pieces' derivative along C → C (1 + ε K) into `into` (the
    /// module's "The rotation"), every argument [`Self::build`]'s at the
    /// point but `kappa`, K, `n_mo²` on gpu0 (column-major, C's columns),
    /// `fock_k` F′, `n_mo²` on gpu0, and `fock_x_k` F\[I^(z)\]′ of every
    /// coordinate, `3 n_atom n_mo²` on the host: the derivatives along K of
    /// F and F\[I^(z)\] at the same RDMs. L, h^(z) and W^z are moved here.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. If an
    /// earlier call failed partway, which took a host end of the tenants
    /// with it.
    #[debug_requires(
        eq!(self.shape.n, basis.nao_sphe() as usize)
            && eq!(self.shape.atoms, basis.natoms() as usize),
        "the tenants were laid out for this basis"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * self.shape.q * self.shape.m).checked_mul(self.shape.m)),
        "3 n_atom n_aux n_mo² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c.len(), self.shape.n * self.shape.m)
            && eq!(kappa.len(), self.shape.m * self.shape.m)
            && eq!(fock.len(), self.shape.m * self.shape.m)
            && eq!(fock_k.len(), fock.len()),
        "C is n_ao × n_mo, and K, F and F′ n_mo²"
    )]
    #[debug_requires(
        eq!(fock_x.len(), 3 * self.shape.atoms * self.shape.m * self.shape.m)
            && eq!(fock_x_k.len(), fock_x.len()),
        "F[I^(z)] and its derivative are 3 n_atom n_mo²"
    )]
    #[debug_requires(
        eq!(factor.len(), self.shape.q * self.shape.m * self.shape.m)
            && eq!(h_x.len(), 3 * self.shape.atoms * self.shape.m * self.shape.m)
            && eq!(w_x.len(), self.shape.q * h_x.len()),
        "L is n_aux n_mo², h^(z) 3 n_atom n_mo² and W 3 n_atom n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(into.third.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.fock_first.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.twice_first.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.twice_second.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.thrice.len(), (3 * self.shape.atoms).pow(3)),
        "each piece is (3 n_atom)³"
    )]
    #[debug_requires(
        coordinates.clone().is_sorted_by(|a, b| a < b)
            && coordinates.clone().all(|x| x < 3 * self.shape.atoms),
        "the coordinates are increasing and the molecule's"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn rotated(
        &mut self,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (c, kappa): (Part<'_, f64>, Part<'_, f64>),
        (fock, fock_k): (Part<'_, f64>, Part<'_, f64>),
        rdms: (&[f64], &[f64], f64),
        (s_x, fock_x, fock_x_k): (&[f64], &[f64], &[f64]),
        (factor, h, h_x, w_x): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        coordinates: impl Iterator<Item = usize> + Clone,
        into: Connection<'_>,
    ) -> Status {
        let Shape { n, m, q, atoms, .. } = self.shape;
        let (n3, mm) = (3 * atoms, m * m);
        let n33 = n3.pow(3);
        let moved = Moved {
            ni: as_i32(n)?,
            mi: as_i32(m)?,
            c,
            kappa,
            fock,
            fock_k,
            factor,
            h_x,
            w_x,
        };
        let mut rotation = self
            .rotation
            .take()
            .expect("the spans were laid out with the rotation");
        let Connection {
            third,
            fock_first,
            twice_first,
            twice_second,
            thrice,
        } = into;
        let mut outs = [third, fock_first, twice_first, twice_second, thrice];
        for out in &mut outs {
            out.fill(0.0);
        }

        // 1. The identity up, K down, and the step h.
        let step = rotation.step(held.gpu(GPU0), kappa, m)?;

        // 2. At each t, X = 1 + tK, the inputs moved there, and the build.
        for (k, weight) in (1..).zip(STENCIL) {
            for sign in [1.0, -1.0] {
                let t = sign * f64::from(k) * step;
                rotation.moved(held.gpu(GPU0), self.shape, t, &moved)?;
                let Rotation {
                    c: c_t,
                    fock: fock_t,
                    factor: factor_t,
                    h_x: h_x_t,
                    w_x: w_x_t,
                    h_fock_x,
                    h_pieces,
                    ..
                } = &mut rotation;
                for ((f, f0), fk) in h_fock_x.iter_mut().zip(fock_x).zip(fock_x_k) {
                    *f = f0 + t * fk;
                }
                let mut parts = h_pieces.chunks_exact_mut(n33);
                let mut piece = || parts.next().unwrap_or_default();
                let (p0, p1, p2, p3, p4) = (piece(), piece(), piece(), piece(), piece());
                self.build(
                    basis,
                    held,
                    (part(&*c_t, 0, n * m), part(&*fock_t, 0, mm)),
                    rdms,
                    (s_x, &h_fock_x[..n3 * mm]),
                    (
                        part(&*factor_t, 0, q * mm),
                        h,
                        part(&*h_x_t, 0, n3 * mm),
                        part(&*w_x_t, 0, n3 * q * mm),
                    ),
                    coordinates.clone(),
                    Connection {
                        third: p0,
                        fock_first: p1,
                        twice_first: p2,
                        twice_second: p3,
                        thrice: p4,
                    },
                )?;
                let scale = sign * weight / step;
                for (out, piece) in outs.iter_mut().zip(h_pieces.chunks_exact(n33)) {
                    for (o, p) in out.iter_mut().zip(piece) {
                        *o += scale * p;
                    }
                }
            }
        }
        self.rotation = Some(rotation);
        Ok(())
    }
}

/// The point's objects [`Tenants::rotated`] moves along K, on gpu0, with
/// `n_ao` and `n_mo` as BLAS extents.
struct Moved<'a> {
    ni: i32,
    mi: i32,
    c: Part<'a, f64>,
    kappa: Part<'a, f64>,
    fock: Part<'a, f64>,
    fock_k: Part<'a, f64>,
    factor: Part<'a, f64>,
    h_x: Part<'a, f64>,
    w_x: Part<'a, f64>,
}

impl Rotation<'_> {
    /// Uploads the identity, downloads K and returns the stencil's step,
    /// `0.2 / ‖K‖_F`, 1 at a zero K.
    fn step(&mut self, gpu: &GpuResources, kappa: Part<'_, f64>, m: usize) -> Result<f64> {
        fb_recipes::identity(gpu, m, &mut whole(&mut self.eye))?;
        let k = turn_read!(
            gpu.stream()
                .download(home(&mut self.h_kappa, "K's"), &kappa)?
        )?;
        let norm = k[..m * m].iter().map(|v| v * v).sum::<f64>().sqrt();
        self.h_kappa = Some(k);
        Ok(if norm > 0.0 { 0.2 / norm } else { 1.0 })
    }

    /// Moves the inputs to X = 1 + tK on gpu0: C X, F + t F′, and L,
    /// h^(z) and W^z as `Xᵀ · X` on each block.
    fn moved(&mut self, gpu: &GpuResources, shape: Shape, t: f64, at: &Moved<'_>) -> Status {
        let Shape { m, q, atoms, .. } = shape;
        let (n3, mm) = (3 * atoms, m * m);
        let Moved {
            ni,
            mi,
            c,
            kappa,
            fock,
            fock_k,
            factor,
            h_x,
            w_x,
        } = *at;
        let (eye, mut x) = (whole(&mut self.eye), whole(&mut self.x));
        let (mut c_t, mut fock_t) = (whole(&mut self.c), whole(&mut self.fock));
        let (mut factor_t, mut work) = (whole(&mut self.factor), whole(&mut self.work));
        let (mut h_x_t, mut w_x_t) = (whole(&mut self.h_x), whole(&mut self.w_x));
        gpu.geam(OP_N, OP_N, mi, mi, t, &kappa, mi, 1.0, &eye, mi, &mut x, mi)?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &x, mi, 0.0, &mut c_t, ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &fock,
            mi,
            t,
            &fock_k,
            mi,
            &mut fock_t,
            mi,
        )?;
        let xp = part(&x, 0, mm);
        congruence(
            gpu,
            Blocks { q, m, count: 1 },
            &xp,
            &factor,
            &mut work,
            &mut factor_t,
        )?;
        congruence(
            gpu,
            Blocks { q: 1, m, count: n3 },
            &xp,
            &h_x,
            &mut work,
            &mut h_x_t,
        )?;
        congruence(
            gpu,
            Blocks { q, m, count: n3 },
            &xp,
            &w_x,
            &mut work,
            &mut w_x_t,
        )
    }
}
