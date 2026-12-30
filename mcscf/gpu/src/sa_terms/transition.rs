//! Forms a transition's RDMs and F^\[x\] by exact polarization over a caller's vectors and
//! orbitals.
//!
//! - **At a caller's orbitals and vectors** ([`Tenants::transition`]), the
//!   same polarization: `rdm12` at a caller's average v over its vectors
//!   `p_i` less over `m_i`, `Σ_i v_i (⟨p_i|E|p_i⟩ − ⟨m_i|E|m_i⟩)`, and
//!   F^\[x\] there at a caller's C′, the active-space integrals and the Fock
//!   matrices formed at C′. z_c is it at the point's C with `c_r ± ½ dc_r`;
//!   `cubic::densities`' second-order parts take it at C (1 + s K_λ) and at
//!   [`ci_rows`](crate::cubic::densities::ci_rows)' `2 R` vectors.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};

use super::{GPU0, Shape, Tenants, Transition, Z};
use crate::derivative::{self, Point, Stacks};
use crate::fock::{self, Matrices};
use crate::home;
use crate::zvector::rotating_pairs;

impl Tenants<'_> {
    /// A transition's densities by exact polarization into `into`: `rdm12`
    /// at the average `weights` over `plus`, less over `minus`, each `R`
    /// vectors of the full layout side by side, `R = weights.len()`, and
    /// F^\[x\] there, the difference of `walk`'s [`derivative::Tenants::run`]
    /// at the two, each over [`fock::build`] at its RDMs, at the orbitals
    /// C′ = `orbitals` (`n_ao × n_mo` on gpu0), a run of the [`Spans`]'
    /// `atoms` at a time. Both are exact: the RDMs are quadratic in the
    /// vectors and F^\[x\] affine in the RDMs at a fixed core, so the core's
    /// part cancels. `active` is the `(e_core, integrals)`
    /// [`EriManager::active_space`] gave at C′, or `None` to form them
    /// there in [`Spans::with_orbitals`]' tenants. `point` gives h and the
    /// walk's roots and weights, whose CI stacks the walk writes and this
    /// drops; its C, Fock matrices, integrals and RDMs are not read.
    /// `sigma`, `sets`, `(s_x, h_x)` and `m1` are [`Self::z_c`]'s. The
    /// vectors go up through [`Spans::with_orbitals`]' device span when it
    /// is laid out, else [`Spans::with_z`]'s roots. Its scopes, under the
    /// caller's: `active space` when it forms them, then each sign's `rdms`
    /// and `fock` and its runs' own.
    ///
    /// # Errors
    /// The parts' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_z`], or `active`
    /// is `None` and without [`Spans::with_orbitals`]. If the manager's
    /// state is held elsewhere: the caller did not declare the manager's
    /// lock. If an earlier read through the tenants failed, which took its
    /// host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(point.weights.len(), self.shape.roots)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots)
            && eq!(orbitals.0.len(), dims.n_ao * self.shape.m),
        "the point is at the spans' roots and C′ n_ao × n_mo"
    )]
    #[debug_requires(
        le!(1, vectors.0.len())
            && eq!(vectors.1.len(), self.shape.dim * vectors.0.len())
            && eq!(vectors.2.len(), vectors.1.len())
            && le!(vectors.1.len(), self.vectors_len()),
        "plus and minus are a vector a weight, within the spans' vectors"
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
        reason = "the manager's passes, the walk and the CI, the integrals, the point, the orbitals, the vectors and where the densities go"
    )]
    #[track_caller]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "spans laid out without the orbitals are a caller's bug, and no outcome of the pass"
    )]
    pub fn transition(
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
        orbitals: (Part<'_, f64>, Option<(f64, &ActiveSpaceInto<'_>)>),
        vectors: (&[f64], &[f64], &[f64]),
        into: Transition<'_>,
    ) -> Status {
        let shape = self.shape;
        let (m2, a2, a4) = (shape.m * shape.m, shape.a * shape.a, shape.a.pow(4));
        let (c, given) = orbitals;
        let (weights, plus, minus) = vectors;
        let at = At {
            manager,
            dims,
            bases,
            shape,
            h: point.h,
            c,
            sets,
            weights,
        };
        let mut runs = Runs {
            walk,
            sigma,
            s_x,
            h_x,
            m1,
        };
        let (mut signs, mut formed) = self.signs();
        let formed_core;
        let active: (f64, &ActiveSpaceInto<'_>) = match (given, formed.as_mut()) {
            (Some(active), _) => active,
            (None, Some(formed)) => {
                formed_core = formed.build(&at, held)?;
                (formed_core, &formed.into)
            }
            (None, None) => panic!("the spans were laid out with Spans::with_orbitals"),
        };
        for (k, from) in [plus, minus].into_iter().enumerate() {
            signs.rdms(&at, held, from, k)?;
            let fock_at =
                signs
                    .fock
                    .build(&at, held, active.0, active.1, &*signs.rdms, signs.h_io)?;
            let here = Point {
                c,
                h: point.h,
                fock: &fock_at,
                integrals: (
                    part(&active.1.ppaa, 0, m2 * a2),
                    part(&active.1.papa, 0, m2 * a2),
                ),
                rdms: (part(&*signs.rdms, 0, a2), part(&*signs.rdms, a2, a4)),
                roots: part(&point.roots, 0, shape.dim * shape.roots),
                weights: point.weights,
            };
            let target: &mut [f64] = if k == 0 {
                &mut *into.fock
            } else {
                &mut signs.h_fock[..]
            };
            runs.over(&at, held, &here, &mut signs.h_stacks[..], target)?;
        }
        for (f, minus) in into.fock.iter_mut().zip(signs.h_fock.iter()) {
            *f -= minus;
        }
        let (plus, minus) = signs.h_rdms[..2 * (a2 + a4)].split_at(a2 + a4);
        for (i, to) in into
            .gamma
            .iter_mut()
            .chain(into.gamma2.iter_mut())
            .enumerate()
        {
            *to = plus[i] - minus[i];
        }
        Ok(())
    }

    /// The doubles [`Self::transition`]'s vectors may take a sign:
    /// [`Spans::with_orbitals`]' when laid out, else [`Spans::with_z`]'s
    /// roots, else none.
    fn vectors_len(&self) -> usize {
        match (&self.orbitals, &self.z) {
            (Some(o), _) => o.vectors.len(),
            (None, Some(z)) => z.roots.len(),
            (None, None) => 0,
        }
    }
}

impl<'a> Tenants<'a> {
    /// [`Self::transition`]'s tenants: [`Spans::with_z`]'s, the vectors
    /// through [`Spans::with_orbitals`]' span when it is laid out, and then
    /// that layout's active space.
    fn signs(&mut self) -> (Signs<'_, 'a>, Option<Formed<'_, 'a>>) {
        let Shape { m, a, .. } = self.shape;
        let (m2, a2, a4) = (m * m, a * a, a.pow(4));
        let Tenants {
            z, orbitals: at, ..
        } = self;
        let Z {
            roots,
            rdms,
            matrices,
            fock_scratch,
            rdm_scratch,
            h_io,
            h_rdms,
            h_fock,
            h_stacks,
            ..
        } = z
            .as_mut()
            .expect("the spans were laid out with Spans::with_z");
        let (vectors, formed) = match at.as_mut() {
            Some(o) => {
                let [h_eff, eri, ppaa, papa] = &mut o.integrals;
                let into = ActiveSpaceInto {
                    h_eff: part_mut(h_eff, 0, a2),
                    eri: part_mut(eri, 0, a4),
                    ppaa: part_mut(ppaa, 0, m2 * a2),
                    papa: part_mut(papa, 0, m2 * a2),
                };
                let formed = Formed {
                    work: &mut o.work,
                    slab: &mut o.h_slab[..],
                    into,
                };
                (&mut o.vectors, Some(formed))
            }
            None => (roots, None),
        };
        let signs = Signs {
            vectors,
            rdms,
            rdm_scratch,
            fock: FockTenants {
                matrices,
                scratch: fock_scratch,
            },
            h_io,
            h_rdms,
            h_fock,
            h_stacks,
        };
        (signs, formed)
    }
}

/// What [`Tenants::transition`]'s passes run at: the manager and its bases,
/// the spans' shape, h and the orbitals C′, the CI's sets and the average's
/// weights.
struct At<'f> {
    manager: &'f EriManager,
    dims: &'f EriDims,
    bases: (&'f BasisSet, &'f BasisSet),
    shape: Shape,
    h: Part<'f, f64>,
    c: Part<'f, f64>,
    sets: (&'f DeviceStringSet<'f>, &'f DeviceStringSet<'f>),
    weights: &'f [f64],
}

/// The active space [`Tenants::transition`] forms at C′:
/// [`Spans::with_orbitals`]' scratch, slab and outputs.
struct Formed<'t, 'a> {
    work: &'t mut ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    slab: &'t mut [f64],
    into: ActiveSpaceInto<'t>,
}

impl Formed<'_, '_> {
    /// The active space at C′ into its outputs by
    /// [`EriManager::active_space`] with no nuclear energy, returning its
    /// core energy. Its scope `active space`.
    fn build(&mut self, at: &At<'_>, held: &mut Held<'_>) -> Result<f64> {
        let Shape { m, nc, a, .. } = at.shape;
        let _stage = scope!("active space");
        at.manager.active_space(
            at.dims,
            at.bases.0,
            held,
            (at.h, at.c, m),
            (nc, a),
            0.0,
            (&mut *self.work, &mut *self.slab),
            &mut self.into,
        )
    }
}

/// The Fock matrices' tenants of [`Tenants::transition`]: F^I, F^A, F and
/// g, and [`fock::build`]'s scratch.
struct FockTenants<'t, 'a> {
    matrices: &'t mut [DeviceScratch<'a, f64>; 4],
    scratch: &'t mut DeviceScratch<'a, f64>,
}

impl FockTenants<'_, '_> {
    /// The Fock matrices at C′ and the RDMs in `rdms`, γ then Γ, by
    /// [`fock::build`] over the active space `(e_core, integrals)`, its
    /// read through `h_io`. Its scope `fock`.
    fn build(
        &mut self,
        at: &At<'_>,
        held: &mut Held<'_>,
        e_core: f64,
        integrals: &ActiveSpaceInto<'_>,
        rdms: &DeviceScratch<'_, f64>,
        h_io: &mut Option<PinnedScratch<'_, f64>>,
    ) -> Result<Matrices<'_>> {
        let Shape {
            m, nc, a, count, ..
        } = at.shape;
        let (m2, a2, a4) = (m * m, a * a, a.pow(4));
        let [inactive, active_fock, generalized, gradient] = &mut *self.matrices;
        let mut fock_at = Matrices {
            inactive: part_mut(inactive, 0, m2),
            active: part_mut(active_fock, 0, m2),
            generalized: part_mut(generalized, 0, m2),
            gradient: part_mut(gradient, 0, count),
        };
        let _stage = scope!("fock");
        let io = home(h_io, "Fock's read");
        let (_, io) = fock::build(
            at.manager,
            (at.dims, at.bases.0),
            held,
            (at.h, at.c, m),
            (nc, a),
            (e_core, integrals),
            (part(rdms, 0, a2), part(rdms, a2, a4)),
            (&mut *self.scratch, io),
            &mut fock_at,
        )?;
        *h_io = Some(io);
        Ok(fock_at)
    }
}

/// [`Tenants::transition`]'s tenants of [`Spans::with_z`], the vectors'
/// span chosen.
struct Signs<'t, 'a> {
    vectors: &'t mut DeviceScratch<'a, f64>,
    rdms: &'t mut DeviceScratch<'a, f64>,
    rdm_scratch: &'t mut DeviceScratch<'a, f64>,
    fock: FockTenants<'t, 'a>,
    h_io: &'t mut Option<PinnedScratch<'a, f64>>,
    h_rdms: &'t mut PinnedScratch<'a, f64>,
    h_fock: &'t mut PinnedScratch<'a, f64>,
    h_stacks: &'t mut PinnedScratch<'a, f64>,
}

impl Signs<'_, '_> {
    /// The RDMs at the average's weights over `from`'s vectors, sign `k`'s:
    /// the vectors' upload a piece of the pinned end at a time, `rdm12`, and
    /// γ and Γ read into the host RDMs' `k`th pair. Its scope `rdms`.
    fn rdms(&mut self, at: &At<'_>, held: &mut Held<'_>, from: &[f64], k: usize) -> Status {
        let (a2, a4, len) = (at.shape.a * at.shape.a, at.shape.a.pow(4), from.len());
        let _stage = scope!("rdms");
        let gpu = held.gpu(GPU0);
        let mut io = home(self.h_io, "uploads'");
        let mut start = 0;
        while start < len {
            let piece = io.len().min(len - start);
            io[..piece].copy_from_slice(&from[start..start + piece]);
            io = turn_read!(
                gpu.stream()
                    .upload(&mut part_mut(self.vectors, start, piece), io)?
            )?;
            start += piece;
        }
        {
            let (mut g1, mut g2) = split_at_mut(self.rdms, a2);
            rdm::rdm12(
                gpu,
                at.sets,
                CiLayout::Full,
                at.weights,
                &part(&*self.vectors, 0, len),
                &mut g1,
                &mut part_mut(&mut g2, 0, a4),
                self.rdm_scratch,
            )?;
        }
        let io = turn_read!(gpu.stream().download(io, &part(&*self.rdms, 0, a2 + a4))?)?;
        self.h_rdms[k * (a2 + a4)..][..a2 + a4].copy_from_slice(&io[..a2 + a4]);
        *self.h_io = Some(io);
        Ok(())
    }
}

/// [`Tenants::transition`]'s walk and what each of its runs reads: the
/// CI's σ, S^x and h^x over every coordinate, and the metric's derivative.
struct Runs<'w, 'd, 's> {
    walk: &'w mut derivative::Tenants<'d>,
    sigma: &'w mut Sigma<'s>,
    s_x: &'w [f64],
    h_x: &'w [f64],
    m1: Part<'w, f64>,
}

impl Runs<'_, '_, '_> {
    /// The walk's [`derivative::Tenants::run`] at `here` over every atom, a
    /// run of the spans' `atoms` at a time: F^\[x\] into `target`, and the
    /// run's other stacks into `stacks`, each run's over the last's.
    fn over(
        &mut self,
        at: &At<'_>,
        held: &mut Held<'_>,
        here: &Point<'_>,
        stacks: &mut [f64],
        target: &mut [f64],
    ) -> Status {
        let Shape {
            n,
            m,
            count,
            dim,
            roots: nr,
            atoms,
            ..
        } = at.shape;
        let (n2, m2, lr) = (n * n, m * m, dim * nr);
        let n_atom = at.bases.0.natoms() as usize;
        // The walk's Θ rows are the pairs that rotate at the point's
        // weights, which the layout's slots hold and may exceed (Every).
        let rows = rotating_pairs(here.weights).filter(|&p| p).count();
        let mut start = 0;
        while start < n_atom {
            let run = start..(start + atoms).min(n_atom);
            let w = 3 * run.len();
            let (orbital, rest) = stacks.split_at_mut(w * count);
            let (ci, rest) = rest.split_at_mut(w * lr);
            let (theta_rows, rest) = rest.split_at_mut(w * rows);
            let mut stacks = Stacks {
                fock: &mut target[3 * start * m2..3 * run.end * m2],
                rhs_orbital: orbital,
                rhs_ci: ci,
                rhs_theta: theta_rows,
                hamiltonian: &mut rest[..w * nr * nr],
            };
            self.walk.run(
                at.manager,
                (at.dims, at.bases),
                held,
                (&mut *self.sigma, at.sets),
                run.clone(),
                (
                    &self.s_x[3 * start * n2..3 * run.end * n2],
                    &self.h_x[3 * start * n2..3 * run.end * n2],
                ),
                self.m1,
                here,
                &mut stacks,
            )?;
            start = run.end;
        }
        Ok(())
    }
}
