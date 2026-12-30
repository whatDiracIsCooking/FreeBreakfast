//! Computes ζ's term of a QD-NEVPT2 Lagrangian's Hessian on gpu0, the port
//! of `cpp-final:src/hessian/df_qd_zeta.cpp` (its README, "The zeta term";
//! `docs/nevpt2_hessian.md`, "The Z terms").
//!
//! The Lagrangian holds its equal-weight roots apart with the multipliers ζ,
//! so it carries
//!
//! ```text
//! T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ = ½ Σ_{r≠s} 𝒵_rs ⟨c_s|H|c_r⟩
//! ```
//!
//! 𝒵 the symmetric `n_roots × n_roots` of the ζ with a zero diagonal. T is
//! energy-like and **not stationary** (its orbital gradient is the
//! gradient's ζ·g, its CI gradient along an equal-weight rotation ζ_sr (E_s
//! − E_r)), so each of its three shares is T's full second derivative:
//!
//! | Share | Convention | Built |
//! |---|---|---|
//! | ∂²T/∂R∂R at fixed parameters | `3 n_atom × 3 n_atom` on the host, as [`sa_terms::Tenants::lxy`](crate::sa_terms::Tenants::lxy) returns L_xy's z part: [`Tenants::lxy`] | here |
//! | ∂²T/∂R∂λ at fixed parameters | a column a coordinate in the operator's layout on the host, as [`sa_terms::Tenants::lxl`](crate::sa_terms::Tenants::lxl) writes L_xλ: [`Tenants::lxl`] | here |
//! | Λᵀ (∂²T/∂λ∂λ) Λ | `k × k` on the host over the caller's columns, as the z terms' Λᵀ Y; its orbital, CI and orbital–CI blocks and their sum: [`xx::Tenants::blocks`] | in `zeta_terms/xx.rs` |
//!
//! **ζ's layout** is [`gradient::Tenants::root_pairs`](crate::gradient::Tenants::root_pairs)'
//! own: a value a pair r < s in [`rotating_pairs`]'
//! order, `n(n−1)/2` of them. T is defined at any ζ, so no value is
//! refused, and the average's weights enter no share. **The parameters**
//! are [`ThirdDerivative::with_rotations`](crate::third_derivative::ThirdDerivative::with_rotations)'
//! at [`Rotations::Every`](crate::third_derivative::Rotations::Every): the
//! packed pairs, each root's CI rows, then Θ_sr for every r < s, c_r
//! gaining Θ_sr c_s; T moves along an equal-weight rotation where the
//! average does not.
//!
//! **The core energy and V_nn are dropped** from every share: they
//! multiply ⟨c_s|c_r⟩, whose derivatives vanish along C e^κ and e^A c. So
//! E_xy is taken at ω = 0, the host's terms at the transition densities
//! alone, and nothing here assumes the roots are eigenvectors of H.
//!
//! **The polarized roots** ([`Tenants::polarized`]). With S = (n/4) 𝒵, the
//! roots c ± C S at weights 1/n give
//!
//! ```text
//! ½ (RDM(+) − RDM(−)) = Σ_{r<s} ζ_sr T^(sr)
//! ```
//!
//! T^(sr) the pair's symmetrized transition RDMs: the folded transition
//! RDMs, which [`gradient::Tenants::pair_rdms`](crate::gradient::Tenants::pair_rdms)
//! gives at the pair matrix ½ 𝒵. Anything affine in the RDMs at a fixed
//! core is then its value there, F^\[x\] among them, and anything
//! bilinear in the roots its transition value. Half the difference of
//! [`derivative::Tenants::run`] at the two signs is held for every one of
//! its [`Stacks`] (F^\[x\], the right-hand sides and H̃^x), for the
//! shares that read their rows; the CI rows' projection off the roots is
//! neither, and what they mean at ζ is the mixed share's.
//!
//! **∂²T/∂R∂R** ([`Tenants::lxy`]) is E_xy at those densities: `exy`'s
//! and `hessian_explicit`'s `build` at ω = 0 over the polarized F^\[x\],
//! then the host's one-electron, overlap and metric terms at their D^AO,
//! W and W_PQ (`kinetic_hessian`, `potential_en_hessian` at the nuclei,
//! `−overlap_hessian`, `metric_hessian`), V_nn not at all; its pieces are
//! handed out as [`Connection`] and [`Pieces`], with their sum.
//!
//! **∂²T/∂R∂λ** ([`Tenants::lxl`]) is a column a coordinate x over the
//! operator's layout at [`Rotations::Every`](crate::third_derivative::Rotations::Every),
//! from the polarized halves and one more [`derivative::Tenants::run`]
//! at the roots themselves:
//!
//! | Rows | Value at x |
//! |---|---|
//! | the packed pairs | the polarized orbital right-hand side, half the difference at c ± C S, whose core part cancels |
//! | root r's CI rows | `Q H̃^x (C 𝒵)_r`, twice the polarized CI right-hand side `(1/n) (Q_+ H̃^x (c_r + dc_r) − Q_− H̃^x (c_r − dc_r))` taken off every root (`Q Q_± = Q`, the vectors lying in the roots' span), in the energy's convention as `sa_terms` holds CI rows |
//! | Θ_sr, every r < s | `(𝒵 M^x)_rs − (𝒵 M^x)_sr`, rotating the roots moving M = Cᵀ H C by Aᵀ M + M A, at M^x = ⟨c_r\|H̃^x\|c_s⟩ the run's [`Stacks::hamiltonian`] at the roots; its core energy, on M^x's diagonal, drops from the difference |
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): on gpu0 the polarized roots, their RDMs, their Fock
//! matrices and the scratch of [`fock::build`] and [`rdm::rdm12`]; pinned
//! their weights 1/n, the reads' end, the roots and C S, both signs' RDMs,
//! the minus sign's stacks (a run at the roots' for [`Tenants::lxl`], Θ
//! rows over every pair included) and the explicit pass's store and
//! partner. The
//! walk's, `exy`'s and `hessian_explicit`'s tenants are their own
//! modules'. It adds no manager call of its own, so no `least` or `fits`:
//! its calls are [`derivative`]'s, [`fock::build`]'s, `exy`'s and
//! `hessian_explicit`'s `build`, whose least a plan that holds the share
//! declares.

use std::cmp::Ordering;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::strict_index;
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::PointCharge;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::derivative::{self, Point, Stacks};
use crate::exy::{self, Connection};
use crate::fock::{self, Matrices};
use crate::hessian_explicit::{self, Pieces};
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;

pub mod k0;
pub mod third;
pub mod xx;
pub mod xx_r;
pub mod xxl;
pub mod xyz;

/// The GPU the share runs on past the manager's passes.
const GPU0: usize = 0;

/// What a layout is for: `(n_ao, n_mo, n_core, n_act, n_aux)`, the packed
/// pairs, a CI vector's length in the full layout, the roots, the atoms of
/// the derivative's run at most and the molecule's.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    count: usize,
    dim: usize,
    roots: usize,
    atoms: usize,
    n_atom: usize,
}

/// The share's tenants of the caller's step scratch on gpu0: the one
/// layout `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    roots: Span<f64>,
    rdms: Span<f64>,
    matrices: [Span<f64>; 4],
    fock_scratch: Span<f64>,
    rdm_scratch: Span<f64>,
    h_weights: Span<f64>,
    h_io: Span<f64>,
    h_roots: Span<f64>,
    h_dc: Span<f64>,
    h_rdms: Span<f64>,
    h_minus: Span<f64>,
    h_store: Span<f64>,
    h_partner: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    /// 1/n a root, the polarized roots' weights.
    weights: PinnedScratch<'a, f64>,
    roots: DeviceScratch<'a, f64>,
    rdms: DeviceScratch<'a, f64>,
    matrices: [DeviceScratch<'a, f64>; 4],
    fock_scratch: DeviceScratch<'a, f64>,
    rdm_scratch: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_roots: PinnedScratch<'a, f64>,
    h_dc: PinnedScratch<'a, f64>,
    h_rdms: PinnedScratch<'a, f64>,
    h_minus: PinnedScratch<'a, f64>,
    h_store: PinnedScratch<'a, f64>,
    h_partner: PinnedScratch<'a, f64>,
}

/// Holds where [`Tenants::polarized`] leaves the polarized roots' halves, on
/// the host.
///
/// They are the folded transition RDMs Σ_{r<s} ζ_sr T^(sr), γ^ζ (`n_act²`)
/// and Γ^ζ (`n_act⁴`), and every coordinate's [`Stacks`] at them, each half
/// the difference of [`derivative::Tenants::run`] at c ± C S: F^\[x\] (`3
/// n_atom n_mo²`), the orbital and CI right-hand sides (`3 n_atom` columns
/// of the packed pairs and of `dim × n_roots`), no Θ rows (the polarized
/// roots' weights are equal) and H̃^x (`3 n_atom n_roots²`).
pub struct Polarized<'a> {
    /// γ^ζ, `γ_tu` at `t + n_act u`.
    pub gamma: &'a mut [f64],
    /// Γ^ζ, `Γ_tuvw` at `t + n_act (u + n_act (v + n_act w))`.
    pub gamma2: &'a mut [f64],
    /// The halved stacks over every coordinate.
    pub stacks: Stacks<'a>,
}

/// What each sign's Fock build and walk read of [`Tenants::polarized`]'s
/// caller, as it names them.
struct Sources<'a> {
    manager: &'a EriManager,
    dims: &'a EriDims,
    /// The orbital basis and the fit's, as the walk takes them.
    bases: (&'a BasisSet, &'a BasisSet),
    /// The CI's two string sets, as the walk takes them.
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    s_x: &'a [f64],
    h_x: &'a [f64],
    m1: Part<'a, f64>,
    point: &'a Point<'a>,
    /// `(e_core, integrals)` at C.
    active: (f64, &'a ActiveSpaceInto<'a>),
}

/// The minus sign's stacks over every coordinate, `h_minus` cut in their
/// order, with no Θ rows.
fn minus_stacks(h_minus: &mut [f64], shape: Shape) -> Stacks<'_> {
    let Shape {
        m,
        count,
        dim,
        roots,
        n_atom,
        ..
    } = shape;
    let (h_fock, rest) = h_minus.split_at_mut(3 * n_atom * m * m);
    let (h_orbital, rest) = rest.split_at_mut(3 * n_atom * count);
    let (h_ci, h_hamiltonian) = rest.split_at_mut(3 * n_atom * dim * roots);
    Stacks {
        fock: h_fock,
        rhs_orbital: h_orbital,
        rhs_ci: h_ci,
        rhs_theta: &mut [],
        hamiltonian: h_hamiltonian,
    }
}

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `n_roots` roots of `dim` determinants each in the full
    /// layout and the derivative's runs of at most `atoms` of `n_atom`
    /// atoms, the next tenants of `device` and `pinned`. On gpu0, L R the
    /// roots' doubles: the polarized roots (`L R`), their γ and Γ, F^I, F^A,
    /// F and g, [`fock::scratch_len`]'s and [`rdm::scratch_len`]'s. Pinned:
    /// their weights 1/n, the reads' end, the roots and C S (`L R` each), both signs' RDMs,
    /// the minus sign's stacks over every coordinate, with a Θ row a pair
    /// for [`Tenants::lxl`]'s run at the roots, and the explicit pass's
    /// store and partner (`n_aux n_occ²` each).
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(
        le!(1, atoms) && le!(atoms, n_atom) && le!(2, n_roots),
        "a run's atom within the molecule's, and two roots"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, n_roots): (usize, usize),
        (atoms, n_atom): (usize, usize),
    ) -> Result<Self> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let (n, m, a, q) = (dims.n_ao, n_mo, n_act, dims.n_aux);
        let (lr, a2, a4, n3, o) = (dim * n_roots, a * a, a.pow(4), 3 * n_atom, n_core + a);
        Ok(Self {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a,
                q,
                count,
                dim,
                roots: n_roots,
                atoms,
                n_atom,
            },
            roots: device.span(lr),
            rdms: device.span(a2 + a4),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock_scratch: device.span(fock::scratch_len(n, m, a)),
            rdm_scratch: device.span(rdm::scratch_len(a, dim)),
            h_weights: pinned.span(n_roots),
            h_io: pinned.span([lr, count, a2 + a4, 2].into_iter().max().unwrap_or(2)),
            h_roots: pinned.span(lr),
            h_dc: pinned.span(lr),
            h_rdms: pinned.span(2 * (a2 + a4)),
            h_minus: pinned
                .span(n3 * (m * m + count + lr + n_roots * n_roots + n_roots * (n_roots - 1) / 2)),
            h_store: pinned.span(q * o * o),
            h_partner: pinned.span(q * o * o),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let roots = self.shape.roots;
        Tenants {
            shape: self.shape,
            weights: {
                let mut w = scratch.pinned(GPU0, self.h_weights);
                w.fill(1.0 / roots as f64);
                w
            },
            roots: scratch.device(GPU0, self.roots),
            rdms: scratch.device(GPU0, self.rdms),
            matrices: self.matrices.map(|span| scratch.device(GPU0, span)),
            fock_scratch: scratch.device(GPU0, self.fock_scratch),
            rdm_scratch: scratch.device(GPU0, self.rdm_scratch),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_roots: scratch.pinned(GPU0, self.h_roots),
            h_dc: scratch.pinned(GPU0, self.h_dc),
            h_rdms: scratch.pinned(GPU0, self.h_rdms),
            h_minus: scratch.pinned(GPU0, self.h_minus),
            h_store: scratch.pinned(GPU0, self.h_store),
            h_partner: scratch.pinned(GPU0, self.h_partner),
        }
    }
}

impl Tenants<'_> {
    /// The polarized roots' halves (the module's "The polarized roots")
    /// into `into`: C S, S = (n/4) 𝒵 from `zeta` (a value a pair r < s, the
    /// module's "ζ's layout"), then at c ± C S and weights 1/n each sign's
    /// [`rdm::rdm12`], [`fock::build`] at those RDMs and `walk`'s
    /// [`derivative::Tenants::run`] a run of the [`Spans`]' `atoms` at a
    /// time, and every output halved, plus less minus. Each is exact for
    /// what is affine in the RDMs at a fixed core, F^\[x\] among them,
    /// whose core part cancels. `point` gives C, h, the active-space
    /// integrals and the roots; its weights, RDMs and Fock matrices are not
    /// read. `active` is the `(e_core, integrals)` [`EriManager::active_space`]
    /// gave at C, `sigma` and `sets` the CI's for the walk, laid out for
    /// the spans' roots, and `(s_x, h_x)` and `m1` every coordinate's first
    /// derivatives of S and h and the metric's, as the walk takes them.
    ///
    /// # Errors
    /// The parts' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.n_atom, bases.0.natoms() as usize),
        "the spans were laid out for this manager and molecule"
    )]
    #[debug_requires(
        eq!(zeta.len(), self.shape.roots * (self.shape.roots - 1) / 2)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots),
        "ζ is a value a pair of the spans' roots"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * self.shape.n_atom * dims.n_ao * dims.n_ao) && eq!(h_x.len(), s_x.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(into.gamma.len(), self.shape.a * self.shape.a)
            && eq!(into.gamma2.len(), self.shape.a.pow(4))
            && eq!(into.stacks.fock.len(), 3 * self.shape.n_atom * self.shape.m * self.shape.m)
            && eq!(into.stacks.rhs_orbital.len(), 3 * self.shape.n_atom * self.shape.count)
            && eq!(
                into.stacks.rhs_ci.len(),
                3 * self.shape.n_atom * self.shape.dim * self.shape.roots
            )
            && eq!(into.stacks.rhs_theta.len(), 0)
            && eq!(
                into.stacks.hamiltonian.len(),
                3 * self.shape.n_atom * self.shape.roots * self.shape.roots
            ),
        "γ^ζ is n_act², Γ^ζ n_act⁴ and the stacks every coordinate's, with no Θ rows"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the CI, the integrals, the point, the active space, ζ and where the halves go"
    )]
    #[track_caller]
    pub fn polarized(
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
        zeta: &[f64],
        into: &mut Polarized<'_>,
    ) -> Status {
        let from = Sources {
            manager,
            dims,
            bases,
            sets,
            s_x,
            h_x,
            m1,
            point,
            active,
        };
        self.mixed_roots(held, point, zeta)?;
        for (k, sign) in [1.0, -1.0].into_iter().enumerate() {
            self.sign_rdms(&from, held, k, sign)?;
            self.sign_stacks(&from, held, walk, sigma, k, into)?;
        }
        self.halved(into);
        Ok(())
    }

    /// Reads the roots to the host and forms C S beside them, S = (n/4) 𝒵
    /// from `zeta`.
    fn mixed_roots(&mut self, held: &mut Held<'_>, point: &Point<'_>, zeta: &[f64]) -> Status {
        let Shape { dim, roots: nr, .. } = self.shape;
        let lr = dim * nr;
        let Tenants {
            h_io,
            h_roots,
            h_dc,
            ..
        } = self;
        {
            let gpu = held.gpu(GPU0);
            let io = home(h_io, "roots' read");
            let io = turn_read!(gpu.stream().download(io, &point.roots)?)?;
            h_roots[..lr].copy_from_slice(&io[..lr]);
            *h_io = Some(io);
        }
        // (C S)_r = Σ_s S_sr c_s, S = (n/4) 𝒵 with 𝒵 symmetric and no
        // diagonal.
        let c = &h_roots[..lr];
        let dc = &mut h_dc[..lr];
        dc.fill(0.0);
        let scale = nr as f64 / 4.0;
        let pairs = (0..nr).flat_map(|low| (low + 1..nr).map(move |high| (low, high)));
        for ((low, high), value) in pairs.zip(zeta) {
            for i in 0..dim {
                dc[low * dim + i] += scale * value * c[high * dim + i];
                dc[high * dim + i] += scale * value * c[low * dim + i];
            }
        }
        Ok(())
    }

    /// The RDMs of the roots c + `sign` C S at weights 1/n, on gpu0 and
    /// into the host's slot `k`.
    fn sign_rdms(
        &mut self,
        from: &Sources<'_>,
        held: &mut Held<'_>,
        k: usize,
        sign: f64,
    ) -> Status {
        let Shape {
            a, dim, roots: nr, ..
        } = self.shape;
        let (a2, a4, lr) = (a * a, a.pow(4), dim * nr);
        let Tenants {
            weights,
            roots,
            rdms,
            rdm_scratch,
            h_io,
            h_roots,
            h_dc,
            h_rdms,
            ..
        } = self;
        let weights = &weights[..];
        let (c, dc) = (&h_roots[..lr], &h_dc[..lr]);
        let gpu = held.gpu(GPU0);
        let mut io = home(h_io, "uploads'");
        for ((to, x), d) in io[..lr].iter_mut().zip(c).zip(dc.iter()) {
            *to = x + sign * d;
        }
        let io = turn_read!(gpu.stream().upload(&mut part_mut(roots, 0, lr), io)?)?;
        {
            let (mut g1, mut g2) = split_at_mut(rdms, a2);
            rdm::rdm12(
                gpu,
                from.sets,
                CiLayout::Full,
                weights,
                &part(&*roots, 0, lr),
                &mut g1,
                &mut part_mut(&mut g2, 0, a4),
                rdm_scratch,
            )?;
        }
        let io = turn_read!(gpu.stream().download(io, &part(&*rdms, 0, a2 + a4))?)?;
        h_rdms[k * (a2 + a4)..][..a2 + a4].copy_from_slice(&io[..a2 + a4]);
        *h_io = Some(io);
        Ok(())
    }

    /// Sign `k`'s Fock matrices at its RDMs, then `walk`'s runs there, a
    /// run of the spans' `atoms` at a time: the plus sign's stacks into
    /// `into`, the minus sign's into the pinned tenant.
    fn sign_stacks(
        &mut self,
        from: &Sources<'_>,
        held: &mut Held<'_>,
        walk: &mut derivative::Tenants<'_>,
        sigma: &mut Sigma<'_>,
        k: usize,
        into: &mut Polarized<'_>,
    ) -> Status {
        let shape = self.shape;
        let Shape {
            n,
            m,
            nc,
            a,
            count,
            dim,
            roots: nr,
            atoms,
            n_atom,
            ..
        } = shape;
        let (n2, m2, a2, a4, lr, r2) = (n * n, m * m, a * a, a.pow(4), dim * nr, nr * nr);
        let Tenants {
            weights,
            roots,
            rdms,
            matrices,
            fock_scratch,
            h_io,
            h_minus,
            ..
        } = self;
        let weights = &weights[..];
        let point = from.point;
        let [inactive, active_fock, generalized, gradient] = &mut *matrices;
        let mut fock_at = Matrices {
            inactive: part_mut(inactive, 0, m2),
            active: part_mut(active_fock, 0, m2),
            generalized: part_mut(generalized, 0, m2),
            gradient: part_mut(gradient, 0, count),
        };
        let io = home(h_io, "Fock's read");
        let (_, io) = fock::build(
            from.manager,
            (from.dims, from.bases.0),
            held,
            (point.h, point.c, m),
            (nc, a),
            from.active,
            (part(&*rdms, 0, a2), part(&*rdms, a2, a4)),
            (&mut *fock_scratch, io),
            &mut fock_at,
        )?;
        *h_io = Some(io);
        let at = Point {
            c: point.c,
            h: point.h,
            fock: &fock_at,
            integrals: point.integrals,
            rdms: (part(&*rdms, 0, a2), part(&*rdms, a2, a4)),
            roots: part(&*roots, 0, lr),
            weights,
        };
        let whole = if k == 0 {
            Stacks {
                fock: &mut *into.stacks.fock,
                rhs_orbital: &mut *into.stacks.rhs_orbital,
                rhs_ci: &mut *into.stacks.rhs_ci,
                rhs_theta: &mut [],
                hamiltonian: &mut *into.stacks.hamiltonian,
            }
        } else {
            minus_stacks(h_minus, shape)
        };
        let mut start = 0;
        while start < n_atom {
            let run = start..(start + atoms).min(n_atom);
            let (x0, x1) = (3 * start, 3 * run.end);
            let mut stacks = Stacks {
                fock: &mut whole.fock[x0 * m2..x1 * m2],
                rhs_orbital: &mut whole.rhs_orbital[x0 * count..x1 * count],
                rhs_ci: &mut whole.rhs_ci[x0 * lr..x1 * lr],
                rhs_theta: &mut [],
                hamiltonian: &mut whole.hamiltonian[x0 * r2..x1 * r2],
            };
            walk.run(
                from.manager,
                (from.dims, from.bases),
                held,
                (&mut *sigma, from.sets),
                run.clone(),
                (&from.s_x[x0 * n2..x1 * n2], &from.h_x[x0 * n2..x1 * n2]),
                from.m1,
                &at,
                &mut stacks,
            )?;
            start = run.end;
        }
        Ok(())
    }

    /// Halves plus less minus into `into`: every stack against the minus
    /// sign's, and γ^ζ and Γ^ζ from the two signs' RDMs.
    fn halved(&mut self, into: &mut Polarized<'_>) {
        let a = self.shape.a;
        let (a2, a4) = (a * a, a.pow(4));
        let minus = minus_stacks(&mut self.h_minus, self.shape);
        let halves = [
            (&mut *into.stacks.fock, &*minus.fock),
            (&mut *into.stacks.rhs_orbital, &*minus.rhs_orbital),
            (&mut *into.stacks.rhs_ci, &*minus.rhs_ci),
            (&mut *into.stacks.hamiltonian, &*minus.hamiltonian),
        ];
        for (plus, minus) in halves {
            for (p, x) in plus.iter_mut().zip(minus) {
                *p = 0.5 * (*p - x);
            }
        }
        let (plus, minus) = self.h_rdms[..2 * (a2 + a4)].split_at(a2 + a4);
        for (i, to) in into
            .gamma
            .iter_mut()
            .chain(into.gamma2.iter_mut())
            .enumerate()
        {
            *to = 0.5 * (plus[i] - minus[i]);
        }
    }

    /// ∂²T/∂R∂R at fixed parameters into `out`, `3 n_atom × 3 n_atom` at `x
    /// · 3 n_atom + y`, hartree/bohr², in [`sa_terms::Tenants::lxy`](crate::sa_terms::Tenants::lxy)'s
    /// convention: [`Self::polarized`] into `polarized` first, then E_xy at
    /// its densities with no core weight, `connection`'s [`exy::Tenants::build`]
    /// over the polarized F^\[x\] and `explicit`'s
    /// [`hessian_explicit::Tenants::build`], both at ω = 0 and laid out for
    /// these orbitals and every atom, their pieces into `pieces`; then the
    /// host's one-electron, overlap and metric terms at those pieces' D^AO,
    /// W and W_PQ (`kinetic_hessian` and `potential_en_hessian` at the
    /// nuclei `charges`, `−overlap_hessian`, `metric_hessian`), and the
    /// sum. V_nn is not in it. `point`, `active`, `(walk, sigma, sets)`,
    /// `(s_x, h_x)` and `zeta` are [`Self::polarized`]'s, `fit` the fit's
    /// metric and its derivative M¹ on gpu0. `polarized` is left holding the
    /// polarized halves, every stack's rows for the shares that read them.
    ///
    /// # Errors
    /// The parts' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(charges.len(), self.shape.n_atom)
            && eq!(out.len(), 9 * self.shape.n_atom * self.shape.n_atom),
        "a charge an atom, and out 3 n_atom × 3 n_atom"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the CI, the two parts, the integrals, the fit, the point, the active space, ζ, where the pieces go and out"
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
        zeta: &[f64],
        (polarized, pieces): (&mut Polarized<'_>, (Connection<'_>, Pieces<'_>)),
        out: &mut [f64],
    ) -> Status {
        let Shape { m, nc, a, q, .. } = self.shape;
        let o = nc + a;
        self.polarized(
            manager,
            (dims, bases),
            held,
            (walk, sigma, sets),
            (s_x, h_x),
            fit.1,
            point,
            active,
            zeta,
            polarized,
        )?;
        let (terms, blocks) = pieces;
        connection.build(
            manager,
            (dims, bases.0),
            held,
            (point.c, m),
            (nc, a),
            (&*polarized.gamma, &*polarized.gamma2, 0.0),
            point.h,
            (s_x, &*polarized.stacks.fock),
            Connection {
                second: &mut *terms.second,
                fock: &mut *terms.fock,
                twice: &mut *terms.twice,
                density: &mut *terms.density,
                weight: &mut *terms.weight,
            },
        )?;
        let side = q * o * o;
        explicit.build(
            manager,
            (dims, bases),
            held,
            (point.c, m),
            (nc, a),
            (&*polarized.gamma, &*polarized.gamma2, 0.0),
            fit,
            (&mut self.h_store[..side], &mut self.h_partner[..side]),
            Pieces {
                three_center: &mut *blocks.three_center,
                cross_coulomb: &mut *blocks.cross_coulomb,
                cross_exchange: &mut *blocks.cross_exchange,
                cross_active: &mut *blocks.cross_active,
                w: &mut *blocks.w,
            },
        )?;
        let host = [
            kinetic_hessian(bases.0, terms.density),
            potential_en_hessian(bases.0, charges, terms.density),
            overlap_hessian(bases.0, terms.weight)
                .into_iter()
                .map(|x| -x)
                .collect(),
            metric_hessian(bases.1, blocks.w),
        ];
        let parts = [
            &*terms.second,
            &*terms.fock,
            &*terms.twice,
            &*blocks.three_center,
            &*blocks.cross_coulomb,
            &*blocks.cross_exchange,
            &*blocks.cross_active,
        ];
        for (i, to) in out.iter_mut().enumerate() {
            *to = parts.iter().map(|p| p[i]).sum::<f64>() + host.iter().map(|h| h[i]).sum::<f64>();
        }
        Ok(())
    }

    /// ∂²T/∂R∂λ at fixed parameters (the module's "∂²T/∂R∂λ") into
    /// `out`, a column of `count + dim n_roots + n_roots (n_roots − 1) / 2`
    /// doubles a coordinate over every coordinate of the molecule, `3 A +
    /// k` at that column: the layout [`ThirdDerivative::with_rotations`](crate::third_derivative::ThirdDerivative::with_rotations)
    /// sizes at [`Rotations::Every`](crate::third_derivative::Rotations::Every),
    /// in [`sa_terms::Tenants::lxl`](crate::sa_terms::Tenants::lxl)'s
    /// convention, so a caller adds it to the z terms' L_xλ as it is.
    /// `polarized` is [`Self::polarized`]'s halves at `zeta` and `point`
    /// (what [`Self::lxy`] leaves there): its orbital rows are taken as
    /// they are and its CI rows doubled and taken off `point`'s roots. The
    /// Θ rows are from `walk`'s [`derivative::Tenants::run`] at `point`
    /// itself, a run of the [`Spans`]' `atoms` at a time, its H̃^x;
    /// `(walk, sigma, sets)`, `(s_x, h_x)` and `m1` are as
    /// [`Self::polarized`] takes them.
    ///
    /// # Errors
    /// The walk's (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.n_atom, bases.0.natoms() as usize),
        "the spans were laid out for this manager and molecule"
    )]
    #[debug_requires(
        eq!(zeta.len(), self.shape.roots * (self.shape.roots - 1) / 2)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots)
            && eq!(point.weights.len(), self.shape.roots),
        "ζ is a value a pair of the spans' roots, and the point a weight a root"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * self.shape.n_atom * dims.n_ao * dims.n_ao) && eq!(h_x.len(), s_x.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(polarized.stacks.rhs_orbital.len(), 3 * self.shape.n_atom * self.shape.count)
            && eq!(
                polarized.stacks.rhs_ci.len(),
                3 * self.shape.n_atom * self.shape.dim * self.shape.roots
            ),
        "the polarized stacks are every coordinate's"
    )]
    #[debug_requires(
        eq!(
            out.len(),
            3 * self.shape.n_atom
                * (self.shape.count
                    + self.shape.dim * self.shape.roots
                    + self.shape.roots * (self.shape.roots - 1) / 2)
        ),
        "out is a column a coordinate in the layout at every pair's rotation"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's walk and the CI, the integrals, the point, ζ, the polarized halves and out"
    )]
    #[track_caller]
    pub fn lxl(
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
        zeta: &[f64],
        polarized: &Polarized<'_>,
        out: &mut [f64],
    ) -> Status {
        let Shape {
            n,
            m,
            count,
            dim,
            roots: nr,
            atoms,
            n_atom,
            ..
        } = self.shape;
        let (n2, m2, lr, r2) = (n * n, m * m, dim * nr, nr * nr);
        let n_pairs = nr * (nr - 1) / 2;
        let size = count + lr + n_pairs;
        let n_theta = rotating_pairs(point.weights).filter(|&p| p).count();
        {
            let gpu = held.gpu(GPU0);
            let io = home(&mut self.h_io, "roots' read");
            let io = turn_read!(gpu.stream().download(io, &point.roots)?)?;
            self.h_roots[..lr].copy_from_slice(&io[..lr]);
            self.h_io = Some(io);
        }
        // 𝒵_pq, symmetric with a zero diagonal: ζ at the pair's index.
        let z = |p: usize, q: usize| match p.cmp(&q) {
            Ordering::Equal => 0.0,
            Ordering::Less => zeta[strict_index(nr, p, q)],
            Ordering::Greater => zeta[strict_index(nr, q, p)],
        };
        let pairs = || (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
        let c = &self.h_roots[..lr];
        let mut start = 0;
        while start < n_atom {
            let run = start..(start + atoms).min(n_atom);
            let (x0, x1) = (3 * start, 3 * run.end);
            let w = x1 - x0;
            let (h_fock, rest) = self.h_minus.split_at_mut(w * m2);
            let (h_orbital, rest) = rest.split_at_mut(w * count);
            let (h_ci, rest) = rest.split_at_mut(w * lr);
            let (h_theta, rest) = rest.split_at_mut(w * n_theta);
            let h_hamiltonian = &mut rest[..w * r2];
            walk.run(
                manager,
                (dims, bases),
                held,
                (&mut *sigma, sets),
                run.clone(),
                (&s_x[x0 * n2..x1 * n2], &h_x[x0 * n2..x1 * n2]),
                m1,
                point,
                &mut Stacks {
                    fock: h_fock,
                    rhs_orbital: h_orbital,
                    rhs_ci: h_ci,
                    rhs_theta: h_theta,
                    hamiltonian: &mut *h_hamiltonian,
                },
            )?;
            for x in x0..x1 {
                let column = &mut out[x * size..][..size];
                let (orbital, rest) = column.split_at_mut(count);
                let (ci, theta) = rest.split_at_mut(lr);
                orbital.copy_from_slice(&polarized.stacks.rhs_orbital[x * count..][..count]);
                // Q (2 · the polarized CI rows): y_r − Σ_s c_s (c_s · y_r).
                for (to, from) in ci.iter_mut().zip(&polarized.stacks.rhs_ci[x * lr..][..lr]) {
                    *to = 2.0 * from;
                }
                for r in 0..nr {
                    for s in 0..nr {
                        let cs = &c[s * dim..][..dim];
                        let y = &mut ci[r * dim..][..dim];
                        let dot: f64 = cs.iter().zip(y.iter()).map(|(u, v)| u * v).sum();
                        for (to, u) in y.iter_mut().zip(cs) {
                            *to -= dot * u;
                        }
                    }
                }
                let mx = &h_hamiltonian[(x - x0) * r2..][..r2];
                let zm =
                    |p: usize, q: usize| (0..nr).map(|t| z(p, t) * mx[t + nr * q]).sum::<f64>();
                for ((r, s), to) in pairs().zip(theta.iter_mut()) {
                    *to = zm(r, s) - zm(s, r);
                }
            }
            start = run.end;
        }
        Ok(())
    }
}
