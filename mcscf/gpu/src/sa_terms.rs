//! A state-averaged root's Hessian term that carries the gradient's
//! multipliers z on the λ side, L_xλ, on gpu0: the L_xλ half of
//! `cpp-final:src/hessian/df_sacasscf_z.cpp` (`docs/casscf_hessian.md`,
//! "The state-averaged Hessian"), assembled from its parts' results and
//! solving nothing:
//!
//! ```text
//! L_xλ = ∂_x ∂_λ E_v + Σ_r w_r ∂_x (∇²E_r) z = G_v^x + I^x z
//! ```
//!
//! **The right-hand side G_v^x** is the caller's: [`derivative`]'s
//! [`Stacks`](crate::derivative::Stacks) at the weights v, one-hot on a
//! root I for E_I, a mix for dynamic weights, the step's `derivative` run
//! at those weights. Nothing here runs it again. It is linear in v, and
//! none at all leaves the multipliers' term I^x z alone. **The layout is
//! the operator's** ([`ThirdDerivative::size`]): the packed pairs, each
//! root's CI rows as they are (the energy's convention), then a Θ for
//! each pair that rotates at the average's weights w ([`rotating_pairs`]).
//! Such a pair takes v's Θ row where v rotates it too, and 0 where v's
//! weights on it are equal; a pair that rotates under v alone (equal
//! average weights) has no slot and is dropped, the eliminated pairs'
//! term ([`root_rotation`](crate::root_rotation)) carrying it.
//!
//! **I^x z** is [`ThirdDerivative::apply_integrals`] (the caller's
//! operator, built at z) over the derivative integrals of
//! [`derivative::Tenants::integrals`], the atoms walked a run at a time,
//! each run's h^x, τ^x and B^x handed to the operator and its covectors
//! read back before the next.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): on gpu0 a run's h^x and τ^x (`3 s n_mo²` each), its
//! B^x (`3 s n_aux n_mo²`) and its covectors (`3 s` columns); pinned,
//! their read. The walk's and the operator's tenants are their own
//! modules'. [`least`] and [`fits`] are the ERI buffer's question for the
//! two manager calls, the operator's transform and the walk's derivative
//! transform, both over `(n_mo, n_mo)`.
//!
//! | C++ (`cpp-final:src/hessian/df_sacasscf_z.cpp`) | Rust |
//! |---|---|
//! | `casscf_z_terms`' `lxlambda`: `df_derivatives` at `rhs_weights`, packed, plus `df_integral_derivatives` over the operator | [`Tenants::lxl`]: the caller's stacks at v ([`Rhs`]), packed, plus I^x z |
//! | `rhs_weights` empty | `rhs` `None`: I^x z alone |
//! | Θ packed for every pair when any rotates | Θ for the pairs that rotate at w, [`rotating_pairs`]' rule, as the operator holds them |
//! | `casscf_z_terms_footprint`'s L_xλ part | [`Spans::new`]'s layout, [`least`] |
//! | L_xy's z part, `third` | not here: #3302 and [`ThirdDerivative::apply`] |

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::derivative;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::ThirdDerivative;
use crate::zvector::rotating_pairs;

/// The GPU the operator and the walk's outputs live on.
const GPU0: usize = 0;

/// The `(device, pinned)` bytes of the ERI buffer [`Tenants::lxl`]'s
/// manager calls take at their least at `n_mo` orbitals: the larger of
/// the operator's transform of C by C (its [`ThirdDerivative::new`], which
/// the caller makes) and the walk's derivative transform, both over
/// `(n_mo, n_mo)`.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager};
/// use fb_mcscf::sa_terms::least;
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let walk = EriManager::transform_derivative_least(&dims, &aux, (14, 14));
/// assert!(least(&dims, &aux, 14).0 >= walk.0);
/// ```
#[must_use]
pub fn least(dims: &EriDims, aux: &BasisSet, n_mo: usize) -> (usize, usize) {
    let operator = EriManager::transform_least(dims, (n_mo, n_mo));
    let walk = EriManager::transform_derivative_least(dims, aux, (n_mo, n_mo));
    (operator.0.max(walk.0), operator.1.max(walk.1))
}

/// Refuse a plan [`Tenants::lxl`] cannot run: a basis past the derivative
/// kernels, or a set `[eri] mem_per_gpu` under either of [`least`]'s
/// calls, the step's `mem_budget` question before any device work.
///
/// # Errors
/// `Unsupported`: [`EriManager::derivatives_reach`]'s, and
/// [`EriManager::transform_fits`]' and
/// [`EriManager::transform_derivative_fits`]', each naming `[eri]
/// mem_per_gpu`.
pub fn fits(dims: &EriDims, aux: &BasisSet, n_mo: usize, mem_per_gpu: Option<u64>) -> Status {
    EriManager::derivatives_reach(dims)?;
    EriManager::transform_fits(dims, (n_mo, n_mo), mem_per_gpu)?;
    EriManager::transform_derivative_fits(dims, aux, (n_mo, n_mo), mem_per_gpu)
}

/// What a layout is for: `(n_ao, n_mo, n_aux)`, the packed pairs, a CI
/// vector's length in the full layout, the roots, a column's doubles and
/// a run's atoms at most.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    q: usize,
    count: usize,
    dim: usize,
    roots: usize,
    size: usize,
    atoms: usize,
}

/// [`Tenants::lxl`]'s tenants of the caller's step scratch on gpu0: the
/// one layout `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    h: Span<f64>,
    tau: Span<f64>,
    w: Span<f64>,
    y: Span<f64>,
    h_io: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    h: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    w: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
}

/// The caller's right-hand side at the weights v: [`derivative`]'s
/// [`Stacks`](crate::derivative::Stacks) `rhs_orbital`, `rhs_ci` and
/// `rhs_theta` over every coordinate, in order, from a run at the point's
/// weights `weights`, one-hot on a root or a mix.
pub struct Rhs<'s> {
    /// The orbital right-hand side, the packed pairs a coordinate.
    pub orbital: &'s [f64],
    /// The CI right-hand side, `dim × n_roots` a coordinate.
    pub ci: &'s [f64],
    /// The Θ right-hand side, one a pair that rotates at `weights` a
    /// coordinate.
    pub theta: &'s [f64],
    /// v, a weight a root.
    pub weights: &'s [f64],
}

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `n_roots = weights.len()` roots of `dim` determinants
    /// each in the full layout at the average's `weights`, and runs of at
    /// most `atoms` atoms, after what `device` and `pinned` already hold.
    /// On gpu0 a run's h^x and τ^x (`3 atoms n_mo²` each), B^x (`3 atoms
    /// n_aux n_mo²`) and covectors (`3 atoms` columns of
    /// [`ThirdDerivative::size`]); pinned, the covectors' read.
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(le!(1, atoms) && le!(1, weights.len()), "a run's atom, and a root")]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        atoms: usize,
    ) -> Result<Spans> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let roots = weights.len();
        let size = count + dim * roots + rotating_pairs(weights).filter(|&p| p).count();
        let (m, q, s) = (n_mo, dims.n_aux, 3 * atoms);
        Ok(Spans {
            shape: Shape {
                n: dims.n_ao,
                m,
                q,
                count,
                dim,
                roots,
                size,
                atoms,
            },
            h: device.span(s * m * m),
            tau: device.span(s * m * m),
            w: device.span(s * q * m * m),
            y: device.span(s * size),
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
        Tenants {
            shape: self.shape,
            h: scratch.device(GPU0, self.h),
            tau: scratch.device(GPU0, self.tau),
            w: scratch.device(GPU0, self.w),
            y: scratch.device(GPU0, self.y),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
        }
    }
}

impl Tenants<'_> {
    /// L_xλ (the module's equation) into `out`, a column of
    /// [`ThirdDerivative::size`] a coordinate over every coordinate of the
    /// molecule, `3 A + k` at that column: I^x z by `op`, the operator at
    /// the average and z, over `walk`'s derivative integrals at C (`c`,
    /// `n_ao × n_mo` on gpu0), the atoms a run of the [`Spans`]' `atoms`
    /// at a time; then `rhs`, the caller's right-hand side at v, added in
    /// the operator's layout (the module's "The layout"), or nothing with
    /// `None`. `ao` are S^x and h^x over every coordinate (`3 n_atom
    /// n_ao²` each, `hessian_shell`'s first derivatives) and `m1` the
    /// metric's derivative, as [`derivative::Tenants::integrals`] takes
    /// them; `walk` is laid out for runs of at least the [`Spans`]'
    /// `atoms`. The manager is made at a least holding [`least`]'s; the
    /// walk's pass is over every GPU with the GPU guards and the manager's
    /// in `held`, the rest on gpu0's stream with a read a run.
    ///
    /// # Errors
    /// The walk's and the operator's (`Unsupported` for a basis past the
    /// derivative kernels, before anything is launched), and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(walk_op.1.size(), self.shape.size)
            && eq!(walk_op.1.weights().len(), self.shape.roots),
        "the operator is at the spans' roots and layout"
    )]
    #[debug_requires(
        eq!(ao.0.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(ao.1.len(), ao.0.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.shape.m),
        "C is n_ao × n_mo"
    )]
    #[debug_requires(
        eq!(out.len(), 3 * bases.0.natoms() as usize * self.shape.size),
        "out is a column a coordinate"
    )]
    #[debug_requires(
        rhs.as_ref().is_none_or(|v| {
            let n3 = 3 * bases.0.natoms() as usize;
            let roots = v.weights.len();
            roots == self.shape.roots
                && v.orbital.len() == n3 * self.shape.count
                && v.ci.len() == n3 * self.shape.dim * roots
                && v.theta.len() == n3 * rotating_pairs(v.weights).filter(|&p| p).count()
        }),
        "the right-hand side is every coordinate's stacks at v, a weight a root"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's walk, the operator, the integrals, C, the right-hand side and out"
    )]
    #[track_caller]
    pub fn lxl(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        walk_op: (&mut derivative::Tenants<'_>, &mut ThirdDerivative<'_, '_>),
        ao: (&[f64], &[f64]),
        m1: Part<'_, f64>,
        c: Part<'_, f64>,
        rhs: Option<&Rhs<'_>>,
        out: &mut [f64],
    ) -> Status {
        let (walk, op) = walk_op;
        let Shape {
            n,
            m,
            q,
            size,
            atoms,
            ..
        } = self.shape;
        let n_atom = bases.0.natoms() as usize;
        let (n2, m2) = (n * n, m * m);
        let mut start = 0;
        while start < n_atom {
            let run: Range<usize> = start..(start + atoms).min(n_atom);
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
            op.apply_integrals(
                held,
                s,
                (
                    &part(&self.h, 0, s * m2),
                    &part(&self.tau, 0, s * m2),
                    &part(&self.w, 0, s * q * m2),
                ),
                &mut part_mut(&mut self.y, 0, s * size),
            )?;
            let io = home(&mut self.h_io, "covectors' read");
            let io = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .download(io, &part(&self.y, 0, s * size))?
            )?;
            out[3 * start * size..3 * run.end * size].copy_from_slice(&io[..s * size]);
            self.h_io = Some(io);
            start = run.end;
        }
        if let Some(rhs) = rhs {
            self.add(rhs, op.weights(), out);
        }
        Ok(())
    }

    /// `rhs` added to every coordinate's column of `out` in the operator's
    /// layout at the average's `weights`, the module's Θ rule.
    fn add(&self, rhs: &Rhs<'_>, weights: &[f64], out: &mut [f64]) {
        let Shape {
            count,
            dim,
            roots,
            size,
            ..
        } = self.shape;
        let ci = dim * roots;
        let own = rotating_pairs(rhs.weights).filter(|&p| p).count();
        for (x, column) in out.chunks_exact_mut(size).enumerate() {
            let (orbital, rest) = column.split_at_mut(count);
            let (ci_rows, theta_rows) = rest.split_at_mut(ci);
            for (to, from) in orbital.iter_mut().zip(&rhs.orbital[x * count..][..count]) {
                *to += from;
            }
            for (to, from) in ci_rows.iter_mut().zip(&rhs.ci[x * ci..][..ci]) {
                *to += from;
            }
            let from = &rhs.theta[x * own..][..own];
            let (mut slot, mut at) = (0, 0);
            for (average, mix) in rotating_pairs(weights).zip(rotating_pairs(rhs.weights)) {
                if average && mix {
                    theta_rows[slot] += from[at];
                }
                slot += usize::from(average);
                at += usize::from(mix);
            }
        }
    }
}
