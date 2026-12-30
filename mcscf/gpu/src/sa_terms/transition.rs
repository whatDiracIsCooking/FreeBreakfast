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
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};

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
    #[expect(
        clippy::too_many_lines,
        reason = "the active space, then each sign's RDMs, Fock and walk"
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
        let Shape {
            n,
            m,
            nc,
            a,
            count,
            dim,
            roots: nr,
            atoms,
            ..
        } = self.shape;
        let (n2, m2, a2, a4, lr) = (n * n, m * m, a * a, a.pow(4), dim * nr);
        let n_atom = bases.0.natoms() as usize;
        let (c, given) = orbitals;
        let (weights, plus, minus) = vectors;
        let len = plus.len();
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
        let (vectors, mut formed) = match at.as_mut() {
            Some(o) => {
                let [h_eff, eri, ppaa, papa] = &mut o.integrals;
                let into = ActiveSpaceInto {
                    h_eff: part_mut(h_eff, 0, a2),
                    eri: part_mut(eri, 0, a4),
                    ppaa: part_mut(ppaa, 0, m2 * a2),
                    papa: part_mut(papa, 0, m2 * a2),
                };
                (&mut o.vectors, Some((&mut o.work, &mut o.h_slab[..], into)))
            }
            None => (roots, None),
        };
        let formed_core;
        let active: (f64, &ActiveSpaceInto<'_>) = match (given, formed.as_mut()) {
            (Some(active), _) => active,
            (None, Some((work, slab, into))) => {
                let _stage = scope!("active space");
                formed_core = manager.active_space(
                    dims,
                    bases.0,
                    held,
                    (point.h, c, m),
                    (nc, a),
                    0.0,
                    (work, slab),
                    into,
                )?;
                (formed_core, &*into)
            }
            (None, None) => panic!("the spans were laid out with Spans::with_orbitals"),
        };
        for (k, from) in [plus, minus].into_iter().enumerate() {
            {
                let _stage = scope!("rdms");
                let gpu = held.gpu(GPU0);
                let mut io = home(h_io, "uploads'");
                let mut start = 0;
                while start < len {
                    let piece = io.len().min(len - start);
                    io[..piece].copy_from_slice(&from[start..start + piece]);
                    io = turn_read!(
                        gpu.stream()
                            .upload(&mut part_mut(vectors, start, piece), io)?
                    )?;
                    start += piece;
                }
                {
                    let (mut g1, mut g2) = split_at_mut(rdms, a2);
                    rdm::rdm12(
                        gpu,
                        sets,
                        CiLayout::Full,
                        weights,
                        &part(&*vectors, 0, len),
                        &mut g1,
                        &mut part_mut(&mut g2, 0, a4),
                        rdm_scratch,
                    )?;
                }
                let io = turn_read!(gpu.stream().download(io, &part(&*rdms, 0, a2 + a4))?)?;
                h_rdms[k * (a2 + a4)..][..a2 + a4].copy_from_slice(&io[..a2 + a4]);
                *h_io = Some(io);
            }
            let [inactive, active_fock, generalized, gradient] = &mut *matrices;
            let mut fock_at = Matrices {
                inactive: part_mut(inactive, 0, m2),
                active: part_mut(active_fock, 0, m2),
                generalized: part_mut(generalized, 0, m2),
                gradient: part_mut(gradient, 0, count),
            };
            let stage = scope!("fock");
            let io = home(h_io, "Fock's read");
            let (_, io) = fock::build(
                manager,
                (dims, bases.0),
                held,
                (point.h, c, m),
                (nc, a),
                active,
                (part(&*rdms, 0, a2), part(&*rdms, a2, a4)),
                (fock_scratch, io),
                &mut fock_at,
            )?;
            *h_io = Some(io);
            drop(stage);
            let at = Point {
                c,
                h: point.h,
                fock: &fock_at,
                integrals: (
                    part(&active.1.ppaa, 0, m2 * a2),
                    part(&active.1.papa, 0, m2 * a2),
                ),
                rdms: (part(&*rdms, 0, a2), part(&*rdms, a2, a4)),
                roots: part(&point.roots, 0, lr),
                weights: point.weights,
            };
            let target: &mut [f64] = if k == 0 {
                &mut *into.fock
            } else {
                &mut h_fock[..]
            };
            // The walk's Θ rows are the pairs that rotate at the point's
            // weights, which the layout's slots hold and may exceed (Every).
            let rows = rotating_pairs(point.weights).filter(|&p| p).count();
            let mut start = 0;
            while start < n_atom {
                let run = start..(start + atoms).min(n_atom);
                let w = 3 * run.len();
                let (orbital, rest) = h_stacks.split_at_mut(w * count);
                let (ci, rest) = rest.split_at_mut(w * lr);
                let (theta_rows, rest) = rest.split_at_mut(w * rows);
                let mut stacks = Stacks {
                    fock: &mut target[3 * start * m2..3 * run.end * m2],
                    rhs_orbital: orbital,
                    rhs_ci: ci,
                    rhs_theta: theta_rows,
                    hamiltonian: &mut rest[..w * nr * nr],
                };
                walk.run(
                    manager,
                    (dims, bases),
                    held,
                    (&mut *sigma, sets),
                    run.clone(),
                    (
                        &s_x[3 * start * n2..3 * run.end * n2],
                        &h_x[3 * start * n2..3 * run.end * n2],
                    ),
                    m1,
                    &at,
                    &mut stacks,
                )?;
                start = run.end;
            }
        }
        for (f, minus) in into.fock.iter_mut().zip(h_fock.iter()) {
            *f -= minus;
        }
        let (plus, minus) = h_rdms[..2 * (a2 + a4)].split_at(a2 + a4);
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
