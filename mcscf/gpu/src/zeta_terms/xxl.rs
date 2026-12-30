//! Computes ζ's mixed third share ∂³T/∂R∂R∂λ along a caller's columns, the
//! group k = 2 of T's third path derivative (`docs/nevpt2_cubic.md`, "A QD
//! state": ζ's term T is its full third path derivative).
//!
//! It runs on gpu0 and is `Σ_(xy|z) e^xy[𝔡^z]`, [`k2::Tenants::build`]'s
//! E_xy at the first-order density of T along each coordinate z's column
//! x^z, then [`k2::split`]. x^z is in
//! [`Tenants::lxl`](super::Tenants::lxl)'s layout, every pair's rotation a
//! parameter: K_z its packed pairs unpacked, and each root's change `dc_r =
//! Q ξ_r + Σ_s Θ_sr c_s`, ξ its CI rows taken off every root and Θ every
//! pair's, c_r gaining Θ_sr c_s.
//!
//! **T's first-order density.** T is half the difference of the two signs'
//! energies at the polarized roots v± = c ± C S, weights 1/n (the module's
//! "The polarized roots"), each at ω = 1 with the same core, so along x^z
//! it is two [`FirstOrder::rotation`] values at weights ±½ whose core
//! parts cancel:
//!
//! | Value | Base | Transition | F^\[x\] stacks | Weights |
//! |---|---|---|---|---|
//! | plus | the plus sign's RDMs | 𝔡_T | along K_z at the plus sign's RDMs by [`derivative::Tenants::fock_rotated`]; at 𝔡_T | (½, ½) |
//! | minus | the minus sign's RDMs | −𝔡_T | along K_z at the minus sign's; at −𝔡_T | (−½, −½) |
//!
//! 𝔡_T is the transition of the roots' change, `½ Σ_rs 𝒵_rs {c_r, dc_s}`
//! with `{u, v} = ⟨u|E|v⟩ + ⟨v|E|u⟩`, which is `(2/n) Σ_s {(C S)_s, dc_s}`:
//! [`sa_terms::Tenants::transition`] at weights 1/n over `C S + dc` less
//! `C S − dc`, F^\[x\] there with it. The roots' change enters the
//! polarized vectors as `dc ± dc S`, whose two signs' transitions differ by
//! 2 𝔡_T, so the pair carries it once. An all-zero column adds nothing and
//! runs no pass.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): [`k2::Spans`] and the transition's
//! [`sa_terms::Spans::with_z`] at the point's weights; on gpu0 the packed
//! pairs and K_z; pinned the copies' host end, the two vectors, 𝔡_T and
//! −𝔡_T, four F^\[x\] stacks (`3 n_atom n_mo²` each), the explicit pass's
//! store and partner (`n_aux n_occ n_mo` each) and a coordinate's e^xy.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

use super::{GPU0, Tenants as Share};
use crate::cubic::densities::FirstOrder;
use crate::cubic::k2::{self, Weighted};
use crate::derivative::{self, Point};
use crate::orbital_pairs::Pairs;
use crate::sa_terms::{self, Transition};
use crate::{exy, hessian_explicit, home};

/// What a layout is for: `n_ao`, `n_mo`, the packed pairs and the atoms.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    count: usize,
    atoms: usize,
}

/// The share's tenants of the caller's step scratch on gpu0 (the
/// module's "Its scratch").
pub struct Spans {
    shape: Shape,
    run: k2::Spans,
    terms: sa_terms::Spans,
    packed: Span<f64>,
    kappa: Span<f64>,
    h_io: Span<f64>,
    h_vectors: Span<f64>,
    h_transition: Span<f64>,
    h_fock: Span<f64>,
    h_store: Span<f64>,
    h_partner: Span<f64>,
    h_exy: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    run: k2::Tenants<'a>,
    terms: sa_terms::Tenants<'a>,
    packed: DeviceScratch<'a, f64>,
    kappa: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_vectors: PinnedScratch<'a, f64>,
    h_transition: PinnedScratch<'a, f64>,
    h_fock: PinnedScratch<'a, f64>,
    h_store: PinnedScratch<'a, f64>,
    h_partner: PinnedScratch<'a, f64>,
    h_exy: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`, for roots of `dim` determinants each in the
    /// full layout at the point's `weights` and the transition's walks in
    /// runs of at most `atoms` atoms, the next tenants of `device` and
    /// `pinned`.
    ///
    /// # Errors
    /// [`sa_terms::Spans::new`]'s, for spaces past `n_mo` or pairs past a
    /// 32-bit index.
    #[debug_requires(
        le!(1, atoms) && le!(atoms, n_atom) && le!(2, weights.len()),
        "a run's atom within the molecule's, and two roots"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        (atoms, n_atom): (usize, usize),
    ) -> Result<Self> {
        let orbitals = (n_mo, n_core, n_act);
        let terms = sa_terms::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, weights),
            (atoms, 0),
        )?
        .with_z((&mut *device, &mut *pinned), n_atom);
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let (n, m, q) = (dims.n_ao, n_mo, dims.n_aux);
        let (o, n3, ga) = (n_core + n_act, 3 * n_atom, n_act.pow(2) + n_act.pow(4));
        Ok(Self {
            shape: Shape { n, m, count, atoms },
            run: k2::Spans::new((&mut *device, &mut *pinned), dims, n_atom, orbitals),
            terms,
            packed: device.span(count),
            kappa: device.span(m * m),
            h_io: pinned.span(count.max(ga)),
            h_vectors: pinned.span(2 * dim * weights.len()),
            h_transition: pinned.span(2 * ga),
            h_fock: pinned.span(4 * n3 * m * m),
            h_store: pinned.span(q * o * m),
            h_partner: pinned.span(q * o * m),
            h_exy: pinned.span(n3 * n3),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let pin = |span| scratch.pinned(GPU0, span);
        Tenants {
            shape: self.shape,
            run: self.run.carve(scratch),
            terms: self.terms.carve(scratch),
            packed: scratch.device(GPU0, self.packed),
            kappa: scratch.device(GPU0, self.kappa),
            h_io: Some(pin(self.h_io)),
            h_vectors: pin(self.h_vectors),
            h_transition: pin(self.h_transition),
            h_fock: pin(self.h_fock),
            h_store: pin(self.h_store),
            h_partner: pin(self.h_partner),
            h_exy: pin(self.h_exy),
        }
    }
}

impl Share<'_> {
    /// ∂³T/∂R∂R∂λ along `columns` (the module's) for the coordinates
    /// `run`, added into `into`, the `(3 n_atom)³` accumulator at
    /// `(x 3 n_atom + y) 3 n_atom + z`: runs that cover every coordinate
    /// once give the group. `columns` holds a column a coordinate in
    /// [`Self::lxl`]'s layout on the host. It reads what
    /// [`Self::polarized`] leaves at the same ζ and point: the roots, C S
    /// and both signs' RDMs. `walk` is laid out with its rotation,
    /// `explicit` and `connection` with theirs for these orbitals and every
    /// atom; `(walk, sigma, sets)`, `(s_x, h_x)`, `point` and `active` are
    /// [`Self::polarized`]'s, `fit` the metric and M¹ on gpu0 and `charges`
    /// the nuclei's. The manager is made at a least holding
    /// [`derivative::least`]'s, [`sa_terms::least`]'s, [`exy::least`]'s and
    /// [`hessian_explicit::rotated_least`]'s; its passes are over every GPU
    /// with the GPU guards and the manager's in `held`.
    ///
    /// # Errors
    /// The passes' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.n_atom, bases.0.natoms() as usize)
            && eq!(along.shape.n, dims.n_ao) && eq!(along.shape.m, self.shape.m)
            && eq!(along.shape.count, self.shape.count)
            && le!(along.shape.atoms, self.shape.n_atom),
        "the spans were laid out for this manager, these orbitals and this molecule"
    )]
    #[debug_requires(
        eq!(point.roots.len(), self.shape.dim * self.shape.roots)
            && eq!(point.weights.len(), self.shape.roots),
        "the point is at the spans' roots"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * self.shape.n_atom * dims.n_ao * dims.n_ao) && eq!(h_x.len(), s_x.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(
            columns.len(),
            3 * self.shape.n_atom
                * (self.shape.count
                    + self.shape.dim * self.shape.roots
                    + self.shape.roots * (self.shape.roots - 1) / 2)
        ) && le!(run.end, 3 * self.shape.n_atom)
            && eq!(into.len(), (3 * self.shape.n_atom).pow(3)),
        "a column a coordinate at every pair's rotation, the run within them and into (3 n_atom)³"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)) && fits_i32!(dims.n_ao.checked_mul(self.shape.m)),
        "n_ao² and n_ao n_mo are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the CI, the three parts' tenants, the \
                  integrals, the fit, the point, the active space, the columns and the accumulator"
    )]
    #[track_caller]
    pub fn lxxl(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (explicit, connection, along): (
            &mut hessian_explicit::Tenants<'_>,
            &mut exy::Tenants<'_>,
            &mut Tenants<'_>,
        ),
        (s_x, h_x, charges): (&[f64], &[f64], &[PointCharge]),
        fit: (Part<'_, f64>, Part<'_, f64>),
        point: &Point<'_>,
        active: (f64, &ActiveSpaceInto<'_>),
        (columns, run): (&[f64], Range<usize>),
        into: &mut [f64],
    ) -> Status {
        let super::Shape {
            m,
            nc,
            a,
            count,
            dim,
            roots: nr,
            ..
        } = self.shape;
        let lr = dim * nr;
        let size = count + lr + nr * (nr - 1) / 2;
        let pairs = Pairs::new(m, nc, a)?;
        let from = Operands {
            manager,
            dims,
            bases,
            sets,
            s_x,
            h_x,
            charges,
            fit,
            point,
            active,
        };
        for z in run {
            let column = &columns[z * size..][..size];
            if column.iter().all(|&v| v == 0.0) {
                continue;
            }
            self.directions(column, &mut along.h_vectors[..2 * lr]);
            self.transitions(along, &from, held, walk, sigma)?;
            self.rotated_focks(along, &from, held, walk, &pairs, column)?;
            self.pass(along, &from, held, explicit, connection)?;
            k2::split(z, &along.h_exy[..], into);
        }
        Ok(())
    }

    /// C S ± dc into `vectors`' two halves, dc the direction `column`'s CI
    /// rows and Θ give.
    fn directions(&self, column: &[f64], vectors: &mut [f64]) {
        let super::Shape {
            count,
            dim,
            roots: nr,
            ..
        } = self.shape;
        let lr = dim * nr;
        let (c, cs) = (&self.h_roots[..lr], &self.h_dc[..lr]);
        // dc_r = ξ_r − Σ_s c_s (c_s · ξ_r) + Σ_s Θ_sr c_s, then C S ± dc.
        let (plus, minus) = vectors.split_at_mut(lr);
        plus.copy_from_slice(&column[count..count + lr]);
        for r in 0..nr {
            for s in 0..nr {
                let c_s = &c[s * dim..][..dim];
                let d_r = &mut plus[r * dim..][..dim];
                let dot: f64 = c_s.iter().zip(&*d_r).map(|(x, y)| x * y).sum();
                for (to, x) in d_r.iter_mut().zip(c_s) {
                    *to -= dot * x;
                }
            }
        }
        let every = (0..nr).flat_map(|low| (low + 1..nr).map(move |high| (low, high)));
        for ((low, high), value) in every.zip(&column[count + lr..]) {
            for i in 0..dim {
                plus[low * dim + i] += value * c[high * dim + i];
                plus[high * dim + i] -= value * c[low * dim + i];
            }
        }
        for ((p, q), x) in plus.iter_mut().zip(minus.iter_mut()).zip(cs) {
            (*p, *q) = (x + *p, x - *p);
        }
    }

    /// The transition RDMs between the two directions and their F^\[x\],
    /// and both negated beside them.
    fn transitions(
        &self,
        along: &mut Tenants<'_>,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        walk: &mut derivative::Tenants<'_>,
        sigma: &mut Sigma<'_>,
    ) -> Status {
        let super::Shape {
            m,
            a,
            dim,
            roots: nr,
            n_atom,
            ..
        } = self.shape;
        let (a2, lr) = (a * a, dim * nr);
        let (ga, stride) = (a2 + a.pow(4), 3 * n_atom * m * m);
        let Tenants {
            terms,
            h_vectors,
            h_transition,
            h_fock,
            ..
        } = along;
        let (plus, minus) = h_vectors[..2 * lr].split_at(lr);
        let Focks {
            transition: f_t,
            negated: f_neg,
            ..
        } = focks(&mut h_fock[..4 * stride], stride);
        let (t, t_neg) = h_transition[..2 * ga].split_at_mut(ga);
        let (gamma, gamma2) = t.split_at_mut(a2);
        terms.transition(
            from.manager,
            (from.dims, from.bases),
            held,
            (&mut *walk, &mut *sigma, from.sets),
            (from.s_x, from.h_x),
            from.fit.1,
            from.point,
            (from.point.c, Some(from.active)),
            (&self.weights[..], plus, minus),
            Transition {
                gamma,
                gamma2,
                fock: &mut *f_t,
            },
        )?;
        for (to, from) in t_neg.iter_mut().zip(&*t) {
            *to = -from;
        }
        for (to, from) in f_neg.iter_mut().zip(&*f_t) {
            *to = -from;
        }
        Ok(())
    }

    /// K_z from `column`'s pairs on gpu0, then F^\[x\] along it at each
    /// sign's RDMs.
    fn rotated_focks(
        &mut self,
        along: &mut Tenants<'_>,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        walk: &mut derivative::Tenants<'_>,
        pairs: &Pairs,
        column: &[f64],
    ) -> Status {
        let super::Shape {
            m,
            a,
            count,
            n_atom,
            ..
        } = self.shape;
        let (m2, a2) = (m * m, a * a);
        let (ga, stride) = (a2 + a.pow(4), 3 * n_atom * m2);
        let most = along.shape.atoms;
        let Tenants {
            packed,
            kappa,
            h_io,
            h_fock,
            ..
        } = along;
        let Operands {
            manager,
            dims,
            bases,
            h_x,
            fit,
            point,
            ..
        } = *from;
        let Focks {
            plus: f_plus,
            minus: f_minus,
            ..
        } = focks(&mut h_fock[..4 * stride], stride);
        // K_z, then F^[x] along it at each sign's RDMs.
        let mut io = home(h_io, "copies'");
        io[..count].copy_from_slice(&column[..count]);
        io = turn_read!(
            held.gpu(GPU0)
                .stream()
                .upload(&mut part_mut(&mut *packed, 0, count), io)?
        )?;
        *h_io = Some(io);
        pairs.unpack(held.gpu(GPU0), &*packed, &mut *kappa)?;
        let k_z = part(&*kappa, 0, m2);
        for (k, fock) in [&mut *f_plus, &mut *f_minus].into_iter().enumerate() {
            let mut io = home(h_io, "RDMs' upload");
            io[..ga].copy_from_slice(&self.h_rdms[k * ga..][..ga]);
            io = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut part_mut(&mut self.rdms, 0, ga), io)?
            )?;
            *h_io = Some(io);
            let at = Point {
                rdms: (part(&self.rdms, 0, a2), part(&self.rdms, a2, ga - a2)),
                ..*point
            };
            for start in (0..n_atom).step_by(most) {
                let end = (start + most).min(n_atom);
                let n2 = dims.n_ao * dims.n_ao;
                walk.fock_rotated(
                    manager,
                    (dims, bases),
                    held,
                    start..end,
                    &h_x[3 * start * n2..3 * end * n2],
                    fit.1,
                    &at,
                    k_z,
                    &mut fock[3 * start * m2..3 * end * m2],
                )?;
            }
        }
        Ok(())
    }

    /// The group's pass at the two signs' densities and stacks, into the
    /// host's `3 n_atom × 3 n_atom`.
    fn pass(
        &self,
        along: &mut Tenants<'_>,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        explicit: &mut hessian_explicit::Tenants<'_>,
        connection: &mut exy::Tenants<'_>,
    ) -> Status {
        let super::Shape { m, a, n_atom, .. } = self.shape;
        let (m2, a2) = (m * m, a * a);
        let (ga, stride) = (a2 + a.pow(4), 3 * n_atom * m2);
        let Tenants {
            run: group,
            kappa,
            h_transition,
            h_fock,
            h_store,
            h_partner,
            h_exy,
            ..
        } = along;
        let Operands {
            manager,
            dims,
            bases,
            s_x,
            charges,
            fit,
            point,
            ..
        } = *from;
        let Focks {
            plus: f_plus,
            minus: f_minus,
            transition: f_t,
            negated: f_neg,
        } = focks(&mut h_fock[..4 * stride], stride);
        let k_z = part(&*kappa, 0, m2);
        let sign = |k: usize| {
            (
                &self.h_rdms[k * ga..][..a2],
                &self.h_rdms[k * ga + a2..][..ga - a2],
            )
        };
        let (t, t_neg) = h_transition[..2 * ga].split_at(ga);
        let values = [
            Weighted {
                density: FirstOrder::rotation(point.c, k_z, sign(0), t.split_at(a2)),
                fock: (&*f_plus, &*f_t),
                weights: (0.5, 0.5),
            },
            Weighted {
                density: FirstOrder::rotation(point.c, k_z, sign(1), t_neg.split_at(a2)),
                fock: (&*f_minus, &*f_neg),
                weights: (-0.5, -0.5),
            },
        ];
        let exy = &mut h_exy[..];
        group.build(
            manager,
            (dims, bases),
            held,
            (&mut *explicit, &mut *connection),
            (point.h, s_x, charges),
            fit,
            (&mut h_store[..], &mut h_partner[..]),
            &values,
            exy,
        )
    }
}

/// What [`Share::lxxl`]'s stages read of its caller, as it names them.
#[derive(Clone, Copy)]
struct Operands<'a> {
    manager: &'a EriManager,
    dims: &'a EriDims,
    /// The orbital basis and the fit's, as the passes take them.
    bases: (&'a BasisSet, &'a BasisSet),
    /// The CI's two string sets, as the walk takes them.
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    s_x: &'a [f64],
    h_x: &'a [f64],
    charges: &'a [PointCharge],
    /// The fit's metric and M¹ on gpu0.
    fit: (Part<'a, f64>, Part<'a, f64>),
    point: &'a Point<'a>,
    /// `(e_core, integrals)` at C.
    active: (f64, &'a ActiveSpaceInto<'a>),
}

/// A coordinate's four F^\[x\] stacks on the host: at the plus and the
/// minus sign's RDMs, at the transition's and that one negated.
struct Focks<'a> {
    plus: &'a mut [f64],
    minus: &'a mut [f64],
    transition: &'a mut [f64],
    negated: &'a mut [f64],
}

/// `h_fock` cut into its four stacks of `stride` doubles.
fn focks(h_fock: &mut [f64], stride: usize) -> Focks<'_> {
    let (plus, rest) = h_fock.split_at_mut(stride);
    let (minus, rest) = rest.split_at_mut(stride);
    let (transition, negated) = rest.split_at_mut(stride);
    Focks {
        plus,
        minus,
        transition,
        negated,
    }
}
