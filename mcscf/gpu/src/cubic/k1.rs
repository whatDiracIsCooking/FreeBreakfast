//! The cubic's group k = 1 (`docs/casscf_cubic.md`, "A state average's
//! root"): the products of the Hessian's operator at the integrals Ĩ^z,
//!
//! ```text
//! P[z, i, j] = a_i · 𝒜_w^z b_j,   𝒜_w^z = Σ_r w_r ∇²_λ E_r[Ĩ^z]
//! ```
//!
//! for every coordinate z and two sets of parameter columns a and b, at
//! the caller's weights w: one-hot on root I for `λ^x·𝒜_I^z λ^y`, the
//! average's for `z^x·A^z λ^y`. Ĩ^z are the derivative integrals with the
//! connection folded in, so `𝒜_w^z b` is
//! [`ThirdDerivative::apply_integrals`] of the operator made at b: E″ at
//! the integrals Ĩ^z along b, whose CI rows keep the projection terms
//! that an eigenvector of H[Ĩ^z] would drop (c_r is none). At a column
//! ζ the products are instead the third derivative's at Ĩ^z,
//!
//! ```text
//! P[z, i, j] = a_i · 𝒯_w^z(ζ, ·, b_j),   𝒯_w^z = Σ_r w_r ∇³_λ E_r[Ĩ^z]
//! ```
//!
//! the term `λ^x·𝒯^z(z, ·, ·) λ^y` at the multiplier ζ = z and the
//! average's weights, [`ThirdDerivative::apply_integrals_along`] of the
//! operator made at ζ.
//!
//! **A run of coordinates against every b.** The atoms are walked a run at
//! a time ([`derivative::Tenants::integrals`]): each run's h^z, τ^z and
//! B^z stay on gpu0 while, for each b_j, the operator is made at b_j (one
//! transform of C by C, [`ThirdDerivative::new`]), applied to the run's
//! coordinates, its covectors read back and dotted with every a_i on the
//! host. No product `𝒜^z b_j` is held past its run. A run of every atom
//! makes one walk and one transform a column of b; at ζ, one transform a
//! run, the operator made at ζ and applied to every b_j.
//!
//! A coordinate's `n_a × n_b` block is the matrix [`super::k2::split`]
//! adds into the group's tensor at its three splits: at a = b = λ^x it is
//! `Σ_(xy|z) λ^x·𝒜_I^z λ^y`; the pair `z^x·A^z λ^y + z^y·A^z λ^x` is the
//! block at (z^x, λ^x) plus its transpose.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::derivative;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::{self, Rotations, ThirdDerivative};

/// The GPU the operator and the walk's outputs live on.
const GPU0: usize = 0;

/// What a layout is for: `n_ao`, `n_mo`, `n_aux`, the roots, the pairs
/// that rotate and their Θ slots at the weights, a column's doubles, and
/// the atoms of a run.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    q: usize,
    roots: usize,
    rotations: Rotations,
    theta: usize,
    size: usize,
    own: usize,
}

/// Holds the layout of the tenants [`Tenants::products`] lays in the
/// caller's step scratch on gpu0.
///
/// On the device: a run's h^z and τ^z (`3 own n_mo²` each), its B^z (`3 own
/// n_aux n_mo²`), its covectors (`3 own` columns) and one column b; pinned,
/// the covectors' read and b's upload.
pub struct Spans {
    shape: Shape,
    h: Span<f64>,
    tau: Span<f64>,
    w: Span<f64>,
    y: Span<f64>,
    b: Span<f64>,
    h_io: Span<f64>,
}

/// [`Spans`] carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    h: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    w: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    b: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
}

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `weights.len()` roots of `dim` determinants each in the
    /// full layout, a column in the operator's layout at `weights`
    /// ([`ThirdDerivative::new`]'s, Θ at the pairs whose weights differ),
    /// and runs of `own` atoms: the next tenants of `device` and `pinned`,
    /// the step's gpu0 layouts.
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        own: usize,
    ) -> Result<Spans> {
        Spans::with_rotations(
            (device, pinned),
            dims,
            (n_mo, n_core, n_act),
            (dim, weights),
            own,
            Rotations::Unequal,
        )
    }

    /// [`Self::new`] with Θ at `rotations`' pairs ([`Rotations`]): the
    /// operator's layout at [`ThirdDerivative::with_rotations`]'s same
    /// choice, which [`Tenants::products`]' columns then take.
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(
        le!(1, own) && le!(1, weights.len()),
        "a run's atom and a root"
    )]
    pub fn with_rotations(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        own: usize,
        rotations: Rotations,
    ) -> Result<Spans> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let theta = rotations.slots(weights);
        let size = count + dim * weights.len() + theta;
        let (m, q, s) = (n_mo, dims.n_aux, 3 * own);
        Ok(Spans {
            shape: Shape {
                n: dims.n_ao,
                m,
                q,
                roots: weights.len(),
                rotations,
                theta,
                size,
                own,
            },
            h: device.span(s * m * m),
            tau: device.span(s * m * m),
            w: device.span(s * q * m * m),
            y: device.span(s * size),
            b: device.span(size),
            h_io: pinned.span(s * size),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            shape: self.shape,
            h: dev(self.h),
            tau: dev(self.tau),
            w: dev(self.w),
            y: dev(self.y),
            b: dev(self.b),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
        }
    }
}

impl Tenants<'_> {
    /// P (the module's) into `into`, `3 n_atom × n_a × n_b` at
    /// `(z n_a + i) n_b + j`, for the columns `a` and `b` on the host,
    /// [`Self::size`] doubles each in the operator's layout (the energy's
    /// convention). The operator is made at the orbitals `c` and the core
    /// Hamiltonian `h` on gpu0, the roots `roots` over `sets` and
    /// `weights`, in `operator`, [`third_derivative::Spans::carve`]'s for
    /// them; the walk's tenants `walk`, for runs of at least the spans'
    /// atoms, take `ao`, every coordinate's AO S^z
    /// and h^z on the host, and `m1`, the metric's derivative on gpu0
    /// ([`derivative::Tenants::integrals`]). The manager is made at a
    /// least holding [`EriManager::transform_least`] and
    /// [`EriManager::transform_derivative_least`] at `(n_mo, n_mo)`; its
    /// passes are over every GPU with the GPU guards and the manager's in
    /// `held`, the rest on gpu0's stream. With `zeta`, one column in that
    /// layout, P is the module's at ζ, `a_i · 𝒯_w^z(ζ, ·, b_j)`.
    ///
    /// # Errors
    /// The walk's (`Unsupported` for a basis past the derivative kernels),
    /// the operator's, an enqueue's and a read's failure.
    ///
    /// # Panics
    /// As [`ThirdDerivative::new`]'s. If an earlier read through the
    /// tenants failed, which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(weights.len(), self.shape.roots)
            && eq!(self.shape.rotations.slots(weights), self.shape.theta),
        "the weights have the spans' roots and rotating pairs"
    )]
    #[debug_requires(
        eq!(a.len() % self.shape.size, 0) && eq!(b.len() % self.shape.size, 0),
        "a and b are whole columns"
    )]
    #[debug_requires(
        zeta.is_none_or(|z| z.len() == self.shape.size),
        "ζ is one column"
    )]
    #[debug_requires(
        eq!(
            into.len(),
            3 * bases.0.natoms() as usize * (a.len() / self.shape.size) * (b.len() / self.shape.size)
        ),
        "into is every coordinate's n_a × n_b"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the operator, the point, the integrals, the columns and out"
    )]
    #[track_caller]
    pub fn products(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, operator): (
            &mut derivative::Tenants<'_>,
            &mut third_derivative::Tenants<'_>,
        ),
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        (sets, roots, weights): (
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
            Part<'_, f64>,
            &[f64],
        ),
        (ao, m1): ((&[f64], &[f64]), Part<'_, f64>),
        (a, b, zeta): (&[f64], &[f64], Option<&[f64]>),
        into: &mut [f64],
    ) -> Status {
        let Shape {
            n,
            m,
            q,
            rotations,
            size,
            own,
            ..
        } = self.shape;
        let n_atom = bases.0.natoms() as usize;
        let (n2, m2) = (n * n, m * m);
        let n_b = b.len() / size;
        let mut start = 0;
        while start < n_atom {
            let run = start..(start + own).min(n_atom);
            let s = 3 * run.len();
            let block = 3 * start * n2..3 * run.end * n2;
            walk.integrals(
                manager,
                (dims, bases),
                held,
                run.clone(),
                (&ao.0[block.clone()], &ao.1[block]),
                m1,
                c,
                (
                    &mut part_mut(&mut self.h, 0, s * m2),
                    &mut part_mut(&mut self.tau, 0, s * m2),
                    &mut part_mut(&mut self.w, 0, s * q * m2),
                ),
            )?;
            let ints = (s * m2, s * q * m2);
            if let Some(zeta) = zeta {
                self.upload(held, zeta)?;
                let mut op = ThirdDerivative::with_rotations(
                    manager,
                    (dims, bases.0),
                    held,
                    (c, h),
                    sets,
                    (roots, weights),
                    part(&self.b, 0, size),
                    &mut *operator,
                    rotations,
                )?;
                for (j, column) in b.chunks_exact(size).enumerate() {
                    self.upload(held, column)?;
                    op.apply_integrals_along(
                        held,
                        s,
                        (
                            &part(&self.h, 0, ints.0),
                            &part(&self.tau, 0, ints.0),
                            &part(&self.w, 0, ints.1),
                        ),
                        &part(&self.b, 0, size),
                        &mut part_mut(&mut self.y, 0, s * size),
                    )?;
                    self.dot(held, (start, s), (j, n_b), a, into)?;
                }
            } else {
                for (j, column) in b.chunks_exact(size).enumerate() {
                    self.upload(held, column)?;
                    let mut op = ThirdDerivative::with_rotations(
                        manager,
                        (dims, bases.0),
                        held,
                        (c, h),
                        sets,
                        (roots, weights),
                        part(&self.b, 0, size),
                        &mut *operator,
                        rotations,
                    )?;
                    op.apply_integrals(
                        held,
                        s,
                        (
                            &part(&self.h, 0, ints.0),
                            &part(&self.tau, 0, ints.0),
                            &part(&self.w, 0, ints.1),
                        ),
                        &mut part_mut(&mut self.y, 0, s * size),
                    )?;
                    self.dot(held, (start, s), (j, n_b), a, into)?;
                }
            }
            start = run.end;
        }
        Ok(())
    }

    /// `column` up to the tenants' b.
    fn upload(&mut self, held: &mut Held<'_>, column: &[f64]) -> Status {
        let size = self.shape.size;
        let mut io = home(&mut self.h_io, "column's upload");
        io[..size].copy_from_slice(column);
        io = turn_read!(held.gpu(GPU0).stream().upload(&mut self.b, io)?)?;
        self.h_io = Some(io);
        Ok(())
    }

    /// The covectors of the `s` coordinates from `first` read back and
    /// dotted with every column of `a`, into column `j` of `n_b` of the
    /// products.
    fn dot(
        &mut self,
        held: &mut Held<'_>,
        (first, s): (usize, usize),
        (j, n_b): (usize, usize),
        a: &[f64],
        into: &mut [f64],
    ) -> Status {
        let size = self.shape.size;
        let n_a = a.len() / size;
        let io = home(&mut self.h_io, "covectors' read");
        let io = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(io, &part(&self.y, 0, s * size))?
        )?;
        for (k, covector) in io[..s * size].chunks_exact(size).enumerate() {
            let z = 3 * first + k;
            for (i, left) in a.chunks_exact(size).enumerate() {
                into[(z * n_a + i) * n_b + j] = left.iter().zip(covector).map(|(x, y)| x * y).sum();
            }
        }
        self.h_io = Some(io);
        Ok(())
    }

    /// A column's doubles: the operator's [`ThirdDerivative::size`] at the
    /// spans' weights.
    #[must_use]
    pub fn size(&self) -> usize {
        self.shape.size
    }
}
