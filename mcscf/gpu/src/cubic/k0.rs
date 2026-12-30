//! The cubic's group k = 0's third-derivative terms
//! (`docs/casscf_cubic.md`, "A state average's root"): 𝒯 = ∇³_λ E at a
//! weight set, contracted with three columns of the parameters,
//!
//! ```text
//! triple:    𝒯(λ^x, λ^y, λ^z)                 one-hot weights: 𝒯_I
//! slotted:   Σ_(xy|z) 𝒯(s^z, λ^x, λ^y)         the average's, s = z^·
//! ```
//!
//! each by [`ThirdDerivative`] with its z slot at a column, applied to the
//! λ columns and dotted with them, `Λᵀ T(·, Λ, s)`, one gemm. A column
//! is in the operator's layout at the weights and [`Rotations`] the caller
//! passes, the energy's convention; at a root's one-hot weights in an
//! average of three or more roots that is [`Rotations::Every`] with a zero
//! Θ at each pair the average's layout leaves out, the two roots of weight
//! 0 being an equal pair.
//!
//! Each fills the entries whose three indices are all in a set of the
//! columns, the whole `n³` at every column's.
//!
//! **What it costs**: one operator a slot column of the set, each its
//! [`EriManager::transform`] of C by C and the point's sigmas. The triple
//! is symmetric, so it builds at λ^x and applies to λ^y, y ≥ x, only: at
//! every column, `n (n + 1) / 2` columns of [`ThirdDerivative::apply`]
//! over its n builds. The slotted applies all n λ a build, n² columns at
//! every column, and adds each slot's `n × n` matrix at its three splits
//! ([`crate::cubic::k2::split`]).
//! Its scratch is the operator's and, on gpu0, a block of n covectors, the
//! `n × n` of dots and its host end.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::orbital_pairs::Pairs;
use crate::third_derivative::{self, Rotations, ThirdDerivative};
use crate::{OP_N, OP_T, as_i32, home};

/// The GPU the operator runs on.
const GPU0: usize = 0;

/// [`Tenants`]' layout in the caller's step scratch on gpu0: the
/// operator's ([`third_derivative::Spans`]), then the covectors, the dots
/// and their host end.
pub struct Spans {
    third: third_derivative::Spans,
    /// The columns, n.
    n: usize,
    /// A column's doubles.
    size: usize,
    /// Θ's slots of a column.
    slots: usize,
    y: Span<f64>,
    dots: Span<f64>,
    h_dots: Span<f64>,
}

/// [`Spans`] carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    third: third_derivative::Tenants<'a>,
    n: usize,
    size: usize,
    slots: usize,
    y: DeviceScratch<'a, f64>,
    dots: DeviceScratch<'a, f64>,
    h_dots: Option<PinnedScratch<'a, f64>>,
}

impl Spans {
    /// The layout for `n` columns of `n_roots` roots with `slots` Θ each
    /// ([`Rotations::slots`] at the weights the calls take), over the
    /// strings `alpha` and `beta` at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`: the next tenants of `device` and `pinned`,
    /// the step's gpu0 layouts. Past the operator's
    /// ([`third_derivative::Spans::new`]), `n` columns and `n²` on the
    /// device, `n²` pinned.
    ///
    /// # Errors
    /// The operator's and [`Pairs::new`]'s.
    #[debug_requires(
        fits_i32!(n.checked_mul(n)),
        "n² is a 32-bit extent"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (alpha, beta): (&StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        (n_roots, slots): (usize, usize),
        n: usize,
    ) -> Result<Self> {
        let third = third_derivative::Spans::new(
            (device, pinned),
            dims,
            (alpha, beta),
            (n_mo, n_core, n_act),
            n_roots,
        )?;
        let size = Pairs::new(n_mo, n_core, n_act)?.count()
            + alpha.count() * beta.count() * n_roots
            + slots;
        Ok(Self {
            third,
            n,
            size,
            slots,
            y: device.span(n * size),
            dots: device.span(n * n),
            h_dots: pinned.span(n * n),
        })
    }

    /// The tenants carved from `scratch`, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            third: self.third.carve(scratch),
            n: self.n,
            size: self.size,
            slots: self.slots,
            y: scratch.device(GPU0, self.y),
            dots: scratch.device(GPU0, self.dots),
            h_dots: Some(scratch.pinned(GPU0, self.h_dots)),
        }
    }
}

impl Tenants<'_> {
    /// 𝒯(λ^x, λ^y, λ^z) added into `into`, `n³` at `(x n + y) n + z`, at
    /// the entries whose indices are all in `coordinates` and the others
    /// left as they are, at the orbitals `c` and the roots `roots` at
    /// `weights`, as [`ThirdDerivative::with_rotations`] takes them;
    /// `lambda` the n columns on gpu0, side by side.
    ///
    /// # Errors
    /// The operator's, a gemm's or a read's failure.
    ///
    /// # Panics
    /// As [`ThirdDerivative::new`]'s. If an earlier read through the
    /// tenants failed, which took its host end with it.
    #[debug_requires(
        eq!(rotations.slots(weights), self.slots) && eq!(lambda.len(), self.n * self.size),
        "the columns are the layout's, n of them"
    )]
    #[debug_requires(eq!(into.len(), self.n.pow(3)), "into is n³")]
    #[debug_requires(
        coordinates.clone().is_sorted_by(|a, b| a < b) && coordinates.clone().all(|x| x < self.n),
        "the coordinates are increasing columns"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn triple(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        (alpha, beta): (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        (roots, weights, rotations): (Part<'_, f64>, &[f64], Rotations),
        lambda: Part<'_, f64>,
        coordinates: impl Iterator<Item = usize> + Clone,
        into: &mut [f64],
    ) -> Status {
        let n = self.n;
        let at = |x: usize, y: usize, z: usize| (x * n + y) * n + z;
        let set = coordinates.clone();
        self.pencils(
            held,
            Pencils {
                manager,
                dims,
                basis,
                c,
                h,
                alpha,
                beta,
                roots,
                weights,
                rotations,
                slot: lambda,
                columns: coordinates,
                lambda,
                upper: true,
            },
            |x, dots| {
                // dots[w + n (y − x)] = 𝒯(λ^x, λ^y, λ^w), y ≥ x, at w ≥ y.
                for y in set.clone().filter(|&y| y >= x) {
                    for w in set.clone().filter(|&w| w >= y) {
                        let t = dots[w + n * (y - x)];
                        let mut orderings = [
                            at(x, y, w),
                            at(x, w, y),
                            at(y, x, w),
                            at(y, w, x),
                            at(w, x, y),
                            at(w, y, x),
                        ];
                        // A repeated index's orderings coincide: each
                        // element once.
                        orderings.sort_unstable();
                        for (j, &i) in orderings.iter().enumerate() {
                            if j == 0 || orderings[j - 1] != i {
                                into[i] += t;
                            }
                        }
                    }
                }
            },
        )
    }

    /// Σ_(xy|z) 𝒯(s^z, λ^x, λ^y) added into `into`, `n³` at
    /// `(x n + y) n + z`, at the entries whose indices are all in
    /// `coordinates`: [`Self::triple`]'s, the z slot at each of the set's
    /// columns of `slot` in turn.
    ///
    /// # Errors
    /// The operator's, a gemm's or a read's failure.
    ///
    /// # Panics
    /// As [`Self::triple`]'s.
    #[debug_requires(
        eq!(rotations.slots(weights), self.slots)
            && eq!(lambda.len(), self.n * self.size)
            && eq!(slot.len(), self.n * self.size),
        "the columns are the layout's, n of each"
    )]
    #[debug_requires(eq!(into.len(), self.n.pow(3)), "into is n³")]
    #[debug_requires(
        coordinates.clone().is_sorted_by(|a, b| a < b) && coordinates.clone().all(|x| x < self.n),
        "the coordinates are increasing columns"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn slotted(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        (alpha, beta): (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        (roots, weights, rotations): (Part<'_, f64>, &[f64], Rotations),
        (slot, lambda): (Part<'_, f64>, Part<'_, f64>),
        coordinates: impl Iterator<Item = usize> + Clone,
        into: &mut [f64],
    ) -> Status {
        let n = self.n;
        let at = |x: usize, y: usize, w: usize| (x * n + y) * n + w;
        let set = coordinates.clone();
        // dots[x + n y] = 𝒯(s^z, λ^y, λ^x), symmetric in (x, y), at
        // `cubic::k2::split`'s three splits.
        self.pencils(
            held,
            Pencils {
                manager,
                dims,
                basis,
                c,
                h,
                alpha,
                beta,
                roots,
                weights,
                rotations,
                slot,
                columns: coordinates,
                lambda,
                upper: false,
            },
            |z, dots| {
                for x in set.clone() {
                    for y in set.clone() {
                        let e = dots[x * n + y];
                        into[at(z, x, y)] += e;
                        into[at(x, z, y)] += e;
                        into[at(x, y, z)] += e;
                    }
                }
            },
        )
    }

    /// For each column k of `at.slot` that `at.columns` names, in turn,
    /// `Λᵀ T(·, Λ_(first..), s_k)` handed to `take` with k,
    /// `n × (n − first)`, `first` k when `at.upper` and 0 otherwise: a set
    /// of the n slot columns for [`Self::slotted`] and [`Self::triple`],
    /// the one for `cubic::rotation`'s ℍ^xy_Is.
    #[debug_requires(
        eq!(at.slot.len() % self.size, 0) && le!(at.slot.len(), self.n * self.size),
        "the slot is whole columns, at most n"
    )]
    #[debug_requires(
        at.columns.clone().all(|k| k < at.slot.len() / self.size),
        "the columns are the slot's"
    )]
    #[track_caller]
    pub(crate) fn pencils(
        &mut self,
        held: &mut Held<'_>,
        at: Pencils<'_, '_, impl Iterator<Item = usize> + Clone>,
        mut take: impl FnMut(usize, &[f64]),
    ) -> Status {
        let Pencils {
            manager,
            dims,
            basis,
            c,
            h,
            alpha,
            beta,
            roots,
            weights,
            rotations,
            slot,
            columns,
            lambda,
            upper,
        } = at;
        let (n, size) = (self.n, self.size);
        let Tenants {
            third,
            y,
            dots,
            h_dots,
            ..
        } = self;
        // Within the operator's and `Spans::new`'s contracts' i32.
        let (ni, si) = (as_i32(n)?, as_i32(size)?);
        let mut io = home(h_dots, "dots'");
        for k in columns {
            let first = if upper { k } else { 0 };
            let count = n - first;
            let mut op = ThirdDerivative::with_rotations(
                manager,
                (dims, basis),
                held,
                (c, h),
                (alpha, beta),
                (roots, weights),
                part(&slot, k * size, size),
                third,
                rotations,
            )?;
            op.apply(
                held,
                count,
                &part(&lambda, first * size, count * size),
                &mut part_mut(y, 0, count * size),
            )?;
            let gpu = held.gpu(GPU0);
            gpu.gemm(
                OP_T,
                OP_N,
                ni,
                as_i32(count)?,
                si,
                1.0,
                &lambda,
                si,
                &part(y, 0, count * size),
                si,
                0.0,
                &mut part_mut(dots, 0, n * count),
                ni,
            )?;
            io = turn_read!(gpu.stream().download(io, &part(dots, 0, n * count))?)?;
            take(k, &io[..n * count]);
        }
        *h_dots = Some(io);
        Ok(())
    }
}

/// What [`Tenants::pencils`] runs at: the operator's point, as
/// [`ThirdDerivative::with_rotations`] takes it, and the columns.
pub(crate) struct Pencils<'a, 'd, C> {
    pub(crate) manager: &'a EriManager,
    pub(crate) dims: &'a EriDims,
    pub(crate) basis: &'a BasisSet,
    /// The orbitals, on gpu0.
    pub(crate) c: Part<'a, f64>,
    pub(crate) h: Part<'a, f64>,
    pub(crate) alpha: &'a DeviceStringSet<'d>,
    pub(crate) beta: &'a DeviceStringSet<'d>,
    pub(crate) roots: Part<'a, f64>,
    pub(crate) weights: &'a [f64],
    pub(crate) rotations: Rotations,
    /// The operator's slot columns on gpu0, side by side.
    pub(crate) slot: Part<'a, f64>,
    /// The slot's columns taken, in turn.
    pub(crate) columns: C,
    /// The n columns Λ on gpu0, side by side.
    pub(crate) lambda: Part<'a, f64>,
    /// Whether a column k is applied to Λ's columns from k alone.
    pub(crate) upper: bool,
}
