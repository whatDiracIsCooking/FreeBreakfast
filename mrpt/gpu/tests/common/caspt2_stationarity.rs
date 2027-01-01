//! What the stationarity of a multistate CASPT2 Lagrangian over a state
//! average is held to (`docs/caspt2_gradient.md`, "The bars"), at
//! [`caspt2_point`](super::caspt2_point)'s references:
//!
//! ```text
//! L = E[W] + Z · g_SA(w) + Σ_s 2 w_s z_s · (H − E_s) c_s
//!     + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr − 2 V_rs) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA(w)⟩
//! ```
//!
//! at the point's weights or, where the reference is of dynamic ones, at
//! w(E) of the roots' energies there.
//!
//! **The pairs' coefficient.** The library's ζ_sr is all that multiplies
//! ⟨c_s|H|c_r⟩: E\[W\]'s own Σ_{r<s} 2 V_rs ⟨c_s|H|c_r⟩, the off-diagonal
//! of its reference block tr(V R), and the condition's multiplier
//! (`docs/nevpt2_gradient.md`, "The uniform perturber space"). The E\[W\] of
//! this L is H_eff's, R whole in it, so the condition's is what is left,
//! ζ_sr − 2 V_rs.
//!
//! **The reference holds no multiplier.** [`generated`] differences what L
//! is made of by the forwards alone, along a random rotation of every
//! orbital pair, each root's singlet CI direction and each pair of roots'
//! rotation ([`Along`]): H_eff turned back to the input roots by the base's
//! U, M = U H_eff Uᵀ, so that E\[W\] is tr(V M) at V = U W Uᵀ held for any
//! W; g_SA, the CI's and the pairs' terms and f^SA; and whatever else the
//! method's own L reads. [`contracted`] pairs them with a run's
//! multipliers, whatever sign its roots have.
//!
//! **Every direction keeps a molecule's plane** ([`Mirror`]), as the water
//! cation's: across it H_eff's difference is no derivative. A turn by t that
//! mixes the two reflections gives a rotated state a part ∝ t of the other,
//! and a null mode of its metric an eigenvalue ∝ t²: the cut drops the mode
//! at the point and keeps it beside. **So L's derivative across a plane is
//! not tested**: κ between the reflections, a root's CI towards the other
//! one, and the pairs of roots across. At a W within the reflections, a
//! state's or a coupling's of one, it is zero by symmetry. A point with no
//! plane, the skew H₂CO's, holds every direction.
//!
//! The method is a [`Forward`], XMS's here ([`XmsForward`]). The couplings
//! are of first order in what an amplitude solve leaves, so each stops at a
//! residual of 1e-13: over the step of 2⁻¹² under 1e-9.

use fb_ci::rdm::Parity;
use fb_ci::strings::StringSet;
use fb_core::dense::{jacobi, matmul};
use fb_core::error_handling::Result;
use fb_core::primitives::permuted;
use fb_core::stencil::{FIRST_5, Stencil};
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_core_gpu::flow::Held;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::caspt2::adjoint::{Ends, Functional, Point, XmsEnergy, xms_energy};
use fb_mrpt::caspt2::{Options, Shift, Solution, Solved, Space};
use fb_mrpt::class::Class;

use super::caspt2_point::{Adjoint, Ask, Method, On, Reference, run};
use super::nevpt2_water::{
    Bus, CasTerms, MovedTo, QdMoved, SA_PC_FLOOR, SaPoint, Shape as _, Shared,
};
use super::pass::download_part;
use super::{fd, rotated, singlet};

/// The amplitudes' residual under the generator (the module's doc).
pub(crate) const RESIDUAL: f64 = 1e-13;

/// κ: `seed`'s antisymmetric `m × m`, column-major, of unit Frobenius norm.
pub(crate) fn kappa(seed: u64, m: usize) -> Vec<f64> {
    let v = fd::direction(seed, m * m);
    let mut k = vec![0.0; m * m];
    for q in 0..m {
        for p in q + 1..m {
            k[p + m * q] = v[p + m * q];
            k[q + m * p] = -v[p + m * q];
        }
    }
    let norm = k.iter().map(|x| x * x).sum::<f64>().sqrt();
    k.into_iter().map(|x| x / norm).collect()
}

/// d: `seed`'s singlet direction orthogonal to every root of `roots`
/// (side by side, `dim` each), unit.
pub(crate) fn ci_direction<E>(s: &Shared<E>, seed: u64, roots: &[f64], dim: usize) -> Vec<f64> {
    let mut d = singlet(&s.alpha, &s.beta, &fd::direction(seed, dim));
    for c in roots.chunks(dim) {
        let along: f64 = d.iter().zip(c).map(|(d, c)| d * c).sum();
        for (d, c) in d.iter_mut().zip(c) {
            *d -= along * c;
        }
    }
    let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
    d.into_iter().map(|x| x / norm).collect()
}

/// The reflection in a planar molecule's plane, of a point none keeps the
/// identity: which active orbitals, and so which determinants, are odd.
pub(crate) struct Mirror {
    orbitals: Vec<bool>,
    determinants: Vec<bool>,
}

impl Mirror {
    /// The odd orbitals are those `h` couples to no other: `n_mo²` over
    /// `space`, whose active electrons' strings are `sets`.
    ///
    /// # Panics
    /// If such an orbital is not active.
    pub(crate) fn of(h: &[f64], space: &Space, sets: [&StringSet; 2]) -> Self {
        let (m, first) = (space.n_mo(), space.n_core());
        let alone = |p: usize| (0..m).all(|q| q == p || h[p + m * q].abs() < 1e-10);
        let orbitals: Vec<bool> = (0..m).map(alone).collect();
        let mut mask = 0;
        for p in (0..m).filter(|&p| orbitals[p]) {
            assert!(
                (first..first + space.counts.act).contains(&p),
                "the odd orbital {p} is active"
            );
            mask |= 1_u64 << (p - first);
        }
        let [alpha, beta] = sets.map(StringSet::strings);
        let odd = |a: &u64, b: &u64| ((a ^ b) & mask).count_ones() % 2 == 1;
        let determinants = (alpha.iter())
            .flat_map(|a| beta.iter().map(move |b| odd(a, b)))
            .collect();
        Self {
            orbitals,
            determinants,
        }
    }

    /// κ within the reflections, unit.
    fn turn(&self, mut kappa: Vec<f64>) -> Vec<f64> {
        let m = self.orbitals.len();
        for (at, k) in kappa.iter_mut().enumerate() {
            if self.orbitals[at / m] != self.orbitals[at % m] {
                *k = 0.0;
            }
        }
        unit(kappa)
    }

    /// Whether `root` is odd, by its largest component.
    fn is_odd(&self, root: &[f64]) -> bool {
        let parts = root.iter().zip(&self.determinants);
        let largest = parts.max_by(|(a, _), (b, _)| a.abs().total_cmp(&b.abs()));
        *largest.expect("a determinant").1
    }

    /// `d`'s part of `root`'s reflection, unit.
    fn beside(&self, root: &[f64], mut d: Vec<f64>) -> Vec<f64> {
        let odd = self.is_odd(root);
        for (d, own) in d.iter_mut().zip(&self.determinants) {
            if *own != odd {
                *d = 0.0;
            }
        }
        unit(d)
    }

    /// The pairs of `roots`, side by side, of one reflection.
    fn pairs(&self, roots: &[f64]) -> impl Iterator<Item = (usize, usize)> {
        let odd: Vec<bool> = (roots.chunks(self.determinants.len()))
            .map(|root| self.is_odd(root))
            .collect();
        pairs(odd.len()).filter(move |&(r, s)| odd[r] == odd[s])
    }

    /// The names of [`generated`]'s directions at `roots`, in their order.
    pub(crate) fn names(&self, roots: &[f64]) -> Vec<String> {
        let n = roots.len() / self.determinants.len();
        std::iter::once("the orbitals".to_owned())
            .chain((0..n).map(|r| format!("root {r}'s CI")))
            .chain((self.pairs(roots)).map(|(r, s)| format!("the pair ({r}, {s})")))
            .collect()
    }
}

/// `x` over its norm.
fn unit(x: Vec<f64>) -> Vec<f64> {
    let norm = inner(&x, &x).sqrt();
    x.into_iter().map(|x| x / norm).collect()
}

/// One moved point: the orbitals and the roots.
pub(crate) enum Along {
    Orbitals(Vec<f64>),
    Ci(usize, Vec<f64>),
    Pair(usize, usize),
}

impl Along {
    /// The orbitals and the roots at `t` along the direction from `(c0,
    /// roots)`.
    pub(crate) fn at<E>(
        &self,
        s: &Shared<E>,
        (c0, roots): (&[f64], &[f64]),
        t: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let (n, m, dim) = (s.dims.n_ao, s.water.n_mo, s.dim());
        match self {
            Self::Orbitals(k) => (rotated(c0, n, m, k, t), roots.to_vec()),
            Self::Ci(r, d) => {
                let mut moved = roots.to_vec();
                let v = &mut moved[r * dim..(r + 1) * dim];
                for (v, d) in v.iter_mut().zip(d) {
                    *v += t * d;
                }
                let size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                for v in v.iter_mut() {
                    *v /= size;
                }
                (c0.to_vec(), moved)
            }
            Self::Pair(r, s_) => {
                let mut moved = roots.to_vec();
                let (cos, sin) = (t.cos(), t.sin());
                for k in 0..dim {
                    let (cr, cs) = (roots[r * dim + k], roots[s_ * dim + k]);
                    moved[r * dim + k] = cos * cr + sin * cs;
                    moved[s_ * dim + k] = cos * cs - sin * cr;
                }
                (c0.to_vec(), moved)
            }
        }
    }

    pub(crate) fn name(&self) -> String {
        match self {
            Self::Orbitals(_) => "the orbitals".to_owned(),
            Self::Ci(r, _) => format!("root {r}'s CI"),
            Self::Pair(r, s) => format!("the pair ({r}, {s})"),
        }
    }
}

/// 1 where `c`'s largest component is positive, else −1: g_ci, z and the
/// path along d are odd in c, whose sign is the solve's.
pub(crate) fn orientation(c: &[f64]) -> f64 {
    let largest = c.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()));
    largest.expect("a determinant").signum()
}

/// The most d ε / σ_k of `solution`'s classes over `n` active orbitals:
/// what 1 / σ_k of a metric's eigensolve, and with it a bar that reads the
/// amplitudes' bases, is known to relatively.
pub(crate) fn conditioning(solution: &Solution, n: usize) -> f64 {
    let of = |c: &Solved| match c.class {
        Class::Sijrs => 0.0,
        Class::Sijr | Class::Srsi => basis_conditioning(&c.u, n),
        Class::Srs | Class::Sij => basis_conditioning(&c.u, n * n),
        Class::Sir => basis_conditioning(&c.u, 2 * n * n),
        Class::Sr | Class::Si => basis_conditioning(&c.u, n * n * n),
    };
    solution.classes.iter().map(of).fold(0.0, f64::max)
}

/// d ε / σ_k of a class's U = V σ^−½ W, `d × kept` column-major: σ_k its
/// metric's least kept eigenvalue over the largest, the eigenvalues of
/// UᵀU = Wᵀ σ⁻¹ W inverted.
///
/// # Panics
/// If UᵀU is not positive, or `u` is not of `d` rows.
pub(crate) fn basis_conditioning(u: &[f64], d: usize) -> f64 {
    let kept = u.len() / d;
    assert_eq!(u.len(), d * kept, "U is d rows");
    let mut gram = matmul(&permuted(u, &[kept, d], &[1, 0]), u, kept, d, kept);
    jacobi(&mut gram, &mut vec![0.0; kept * kept], kept);
    let inverse: Vec<f64> = gram.iter().step_by(kept + 1).copied().collect();
    assert!(
        inverse.iter().all(|x| *x > 0.0),
        "UᵀU is not positive: {inverse:?}"
    );
    let (least, most) =
        (inverse.iter()).fold((f64::INFINITY, 0.0_f64), |(l, u), &x| (l.min(x), u.max(x)));
    d as f64 * f64::EPSILON * most / least
}

/// x · y.
pub(crate) fn inner(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

/// f's lower triangle, by columns.
pub(crate) fn lower(f: &[f64], m: usize) -> impl Iterator<Item = f64> + '_ {
    (0..m).flat_map(move |q| (q..m).map(move |p| f[p + m * q]))
}

/// `u x uᵀ`.
pub(crate) fn conjugated(u: &[f64], x: &[f64]) -> Vec<f64> {
    let n = u.len().isqrt();
    (0..n * n)
        .map(|kl| {
            (0..n * n)
                .map(|ij| u[kl / n * n + ij / n] * x[ij] * u[kl % n * n + ij % n])
                .sum()
        })
        .collect()
}

/// The pairs r < s of `n` roots, in ζ's order.
pub(crate) fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |r| (r + 1..n).map(move |s| (r, s)))
}

/// Where a [`Forward`] is evaluated: a moved point, on gpu0.
pub(crate) struct Evaluated<'p> {
    pub gpu: &'p GpuResources,
    pub functional: &'p Functional,
    pub point: Point<'p>,
    /// The weights there.
    pub weights: &'p [f64],
}

/// The arrays and the ends of a [`Forward`], of its [`Forward::lens`].
pub(crate) struct Room {
    pub arrays: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

/// [`Room`]'s ends.
type RoomEnds<'r> = Ends<'r, PinnedBuf<f64>, PinnedBuf<i32>, DeviceBuf<f64>, DeviceBuf<i32>>;

impl Room {
    /// The arrays, and the ends beside them.
    pub(crate) fn split(&mut self) -> (&mut DeviceBuf<f64>, RoomEnds<'_>) {
        let ends = Ends {
            host: &mut self.host,
            host_info: &mut self.host_info,
            scratch: &mut self.scratch,
            info: &mut self.info,
        };
        (&mut self.arrays, ends)
    }
}

/// A multistate method's energy at a moved point.
pub(crate) trait Forward: Clone + Send + Sync + 'static {
    /// What the base's evaluation, the first, leaves for the moved ones,
    /// XDW's frames for one.
    type Kept: Send + Sync + 'static;

    /// The functional over every orbital's `space`.
    fn functional(&self, space: Space) -> Functional;

    /// The doubles of [`Room`]'s arrays and of its device and pinned ends
    /// over `roots` roots of `dim` determinants.
    ///
    /// # Errors
    /// The library's sizing's.
    fn lens(
        &self,
        f: &Functional,
        roots: usize,
        dim: usize,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<[usize; 3]>;

    /// [`Self::Kept`] before the base, its buffers from `budget`.
    fn kept(&self, f: &Functional, roots: usize, budget: &Budget<'_>) -> Self::Kept;

    /// H_eff `at` a point, and the elements of L's parts that are the
    /// method's own, beyond the module's.
    ///
    /// # Errors
    /// The library's.
    fn energy(
        &self,
        at: &Evaluated<'_>,
        kept: &mut Self::Kept,
        room: &mut Room,
    ) -> Result<(XmsEnergy, Vec<f64>)>;
}

/// XMS's at a shift; its L has no part of its own.
#[derive(Clone, Copy)]
pub(crate) struct XmsForward(pub Shift);

impl Forward for XmsForward {
    type Kept = ();

    fn functional(&self, space: Space) -> Functional {
        Functional {
            space,
            shift: self.0,
        }
    }

    fn lens(
        &self,
        f: &Functional,
        roots: usize,
        dim: usize,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<[usize; 3]> {
        let (device, pinned) = f.xms_scratch(roots, dim, dim, lwork)?;
        Ok([f.xms_arrays_len(roots, dim), device, pinned])
    }

    fn kept(&self, _: &Functional, _: usize, _: &Budget<'_>) {}

    fn energy(
        &self,
        at: &Evaluated<'_>,
        (): &mut (),
        room: &mut Room,
    ) -> Result<(XmsEnergy, Vec<f64>)> {
        let options = Options {
            tolerance: RESIDUAL,
            ..Options::default()
        };
        let (arrays, ends) = room.split();
        let (f, w) = (at.functional, at.weights);
        let energy = xms_energy(at.gpu, f, &at.point, w, &options, arrays, ends)?;
        Ok((energy, Vec::new()))
    }
}

/// What L is made of at a point.
#[derive(Clone, Default)]
pub(crate) struct Parts {
    /// The roots' energies, V_nn included, then H_eff's eigenvalues.
    pub guard: Vec<f64>,
    /// M's, g_SA's, the CI's, the pairs', f^SA's and the method's own
    /// elements, end to end, as [`contracted`] splits them.
    pub all: Vec<f64>,
    /// Each rotated state's amplitudes' length.
    pub modes: Vec<usize>,
}

/// The generator's method: L's parts at the point, and at each of the
/// stencil's offsets of `taken`'s h along each direction, κ's seed and root
/// 0's CI direction's `taken`'s and root s's `s` past it.
pub(crate) struct Differences<F> {
    pub forward: F,
    pub taken: fd::Taken,
    pub stencil: Stencil,
}

/// The [`Forward`]'s room, and the CASSCF's at a moved point.
pub(crate) struct Forwards<F: Forward> {
    functional: Functional,
    moved: QdMoved,
    kept: F::Kept,
    room: Room,
}

impl<F: Forward> Forwards<F> {
    /// L's parts at `at`, U's columns signed as `u`'s, the base's, and U
    /// there.
    fn parts(
        &mut self,
        on: &On<'_, Differences<F>>,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        at: &MovedTo<'_>,
        u: Option<&[f64]>,
    ) -> Result<(Parts, Vec<f64>)> {
        let s = on.shared;
        let bus = Bus {
            shared: s,
            manager: on.manager,
        };
        let (n, dim) = (p.weights.len(), s.dim());
        let dynamic = s
            .extra
            .reference
            .beta
            .map(DynamicWeights::new)
            .transpose()?;
        let of = (self.moved).cas_terms(&bus, held, p, at, dynamic)?;
        let CasTerms {
            energies,
            weights,
            gradient,
            fock,
            sigma,
        } = of;
        let [h, b, vectors] = self.moved.uploaded();
        let there = Evaluated {
            gpu: held.gpu(0),
            functional: &self.functional,
            point: Point {
                h: part(h, 0, h.len()),
                b: part(b, 0, b.len()),
                vectors: part(vectors, 0, vectors.len()),
                parity: Parity::None,
                alpha: p.sets.0,
                beta: p.sets.1,
            },
            weights: &weights,
        };
        let forward = &s.extra.method.forward;
        let (energy, own) = forward.energy(&there, &mut self.kept, &mut self.room)?;

        let u = u.unwrap_or(&energy.rotation);
        let sign = |i: usize| -> f64 {
            let along: f64 = (0..n)
                .map(|j| u[j * n + i] * energy.rotation[j * n + i])
                .sum();
            assert!(along.abs() > 0.9, "U's column {i} moved by a step");
            along.signum()
        };
        let h_eff: Vec<f64> = (0..n * n)
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                let twice = energy.unsymmetrized[ij] + energy.unsymmetrized[j * n + i];
                0.5 * sign(i) * sign(j) * twice
            })
            .collect();
        let m = conjugated(u, &h_eff);
        let (root, h_c) = (
            |r: usize| &at.roots[r * dim..][..dim],
            |r: usize| &sigma[r * dim..][..dim],
        );
        let ci = (0..n).flat_map(|r| {
            let (w, e) = (weights[r], energies[r]);
            (h_c(r).iter().zip(root(r))).map(move |(h, c)| 2.0 * w * (h - e * c))
        });
        let between = pairs(n).flat_map(|(r, s)| {
            let h = inner(root(s), h_c(r));
            [h, 2.0 * (weights[r] - weights[s]) * h]
        });
        let all = (lower(&m, n).chain(gradient).chain(ci).chain(between))
            .chain(lower(&fock, s.water.n_mo))
            .chain(own)
            .collect();
        let parts = Parts {
            guard: [&energies[..], &energy.heff.energies].concat(),
            all,
            modes: energy.states.iter().map(|s| s.amplitudes.len()).collect(),
        };
        Ok((parts, energy.rotation))
    }
}

impl<F: Forward> Method for Differences<F> {
    type Tenants = Forwards<F>;
    /// The parts at the point, then each direction's, by name, in the
    /// stencil's order.
    type Report = (Parts, Vec<(String, Vec<Parts>)>);

    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        _: &mut Layout,
        _: &mut Layout,
    ) -> Result<Forwards<F>> {
        let forward = &s.extra.method.forward;
        let functional = forward.functional(Space {
            counts: s.functional().counts,
            frozen: 0,
        });
        let n = s.extra.reference.weights.len();
        let [arrays, device, pinned] = forward.lens(&functional, n, s.dim(), |k| s.lwork(k))?;
        Ok(Forwards {
            moved: QdMoved::new(s, budget, n, SA_PC_FLOOR)?,
            kept: forward.kept(&functional, n, budget),
            room: Room {
                arrays: budget.device(0, arrays),
                scratch: budget.device(0, device),
                info: budget.device(0, 2),
                host: Some(budget.pinned(0, pinned)),
                host_info: Some(budget.pinned(0, 2)),
            },
            functional,
        })
    }

    fn body(
        forwards: &mut Forwards<F>,
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        _: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Self::Report)> {
        let s = on.shared;
        let (n, dim) = (p.weights.len(), s.dim());
        let (b_rows, _) = on.manager.b_whole()?;
        let c0 = p.host_c.to_vec();
        let mut roots = download_part(held, p.staging, &p.roots, n * dim)?;
        for root in roots.chunks_mut(dim) {
            let sign = orientation(root);
            root.iter_mut().for_each(|c| *c *= sign);
        }
        let space = &forwards.functional.space;
        let mirror = Mirror::of(p.host_h, space, [&s.alpha, &s.beta]);
        let mut at = |held: &mut Held<'_>, c: &[f64], roots: &[f64], u: Option<&[f64]>| {
            let b_rows = &b_rows;
            forwards.parts(on, held, p, &MovedTo { c, roots, b_rows }, u)
        };
        let (base, u) = at(held, &c0, &roots, None)?;
        let [orbitals, ci] = s.extra.method.taken.directions;
        let turn = mirror.turn(kappa(orbitals, s.water.n_mo));
        let mut directions = vec![Along::Orbitals(turn)];
        directions.extend((0..n).map(|r| {
            let d = ci_direction(s, ci + r as u64, &roots, dim);
            Along::Ci(r, mirror.beside(&roots[r * dim..(r + 1) * dim], d))
        }));
        directions.extend(mirror.pairs(&roots).map(|(r, s)| Along::Pair(r, s)));
        let Self { taken, stencil, .. } = &s.extra.method;
        let mut displaced = Vec::new();
        for along in directions {
            let mut moved = Vec::new();
            for &(k, _) in stencil.points() {
                let (c, roots) = along.at(s, (&c0, &roots), f64::from(k) * taken.h);
                moved.push(at(held, &c, &roots, Some(&u))?.0);
            }
            displaced.push((along.name(), moved));
        }
        Ok((Vec::new(), (base, displaced)))
    }
}

/// [`generated_by`] at five points.
///
/// # Panics
/// [`generated_by`]'s.
pub(crate) fn generated<F: Forward>(
    reference: &'static Reference,
    forward: F,
    taken: fd::Taken,
) -> fd::Case {
    generated_by(reference, forward, taken, FIRST_5)
}

/// `forward`'s case at `reference` under the generator: the guard's values
/// and the first difference, by `stencil`, of L's parts along the orbitals,
/// each root's CI and each pair in turn ([`Mirror::names`]).
///
/// # Panics
/// If a stencil gains or loses a mode.
pub(crate) fn generated_by<F: Forward>(
    reference: &'static Reference,
    forward: F,
    taken: fd::Taken,
    stencil: Stencil,
) -> fd::Case {
    let h = taken.h;
    let started = std::time::Instant::now();
    let method = Differences {
        forward,
        taken,
        stencil,
    };
    let (_, (base, displaced)) = run(reference, method);
    let took = started.elapsed().as_secs_f64();
    println!("{}: {took:.1} s", reference.name);
    let along = |(name, e): &(String, Vec<Parts>)| {
        for parts in e {
            assert_eq!(parts.modes, base.modes, "{name} gains or loses a mode");
        }
        let mut at = e.iter();
        stencil.accumulate(h, |_| &at.next().expect("a point each").all)
    };
    fd::Case {
        value: base.guard.clone(),
        difference: displaced.iter().map(along).collect(),
    }
}

/// A run's multipliers at its point, as the library leaves them.
pub(crate) struct Multipliers<'m> {
    /// The run's roots side by side, and their weights.
    pub roots: &'m [f64],
    pub weights: &'m [f64],
    /// V over the input roots, `n²`.
    pub v: &'m [f64],
    /// z^c, `n_mo²`.
    pub inactive: &'m [f64],
    pub z_o: &'m [f64],
    pub z_c: &'m [f64],
    pub theta: &'m [f64],
    pub zeta: &'m [f64],
    /// What the method's own elements ([`Forward::energy`]) are paired
    /// with, an element each.
    pub own: &'m [f64],
}

/// L's terms (E\[W\], Z · g_SA, the CI's, the pairs', ⟨z^c, f^SA⟩ and the
/// method's own) from its `parts`, or a difference of them, at `of`.
///
/// # Panics
/// If `parts` has not an element a multiplier.
pub(crate) fn contracted(parts: &[f64], of: &Multipliers<'_>) -> [f64; 6] {
    let n = of.weights.len();
    let dim = of.roots.len() / n;
    let signs: Vec<f64> = of.roots.chunks(dim).map(orientation).collect();
    // A symmetric pairing over a lower triangle.
    let folded = |x: &[f64]| -> Vec<f64> {
        let n = x.len().isqrt();
        (0..n)
            .flat_map(|q| (q..n).map(move |p| (p, q)))
            .map(|(p, q)| match p == q {
                true => x[p + n * p],
                false => x[p + n * q] + x[q + n * p],
            })
            .collect()
    };
    let v: Vec<f64> = (of.v.iter().enumerate())
        .map(|(at, v)| signs[at / n] * v * signs[at % n])
        .collect();
    let z_c: Vec<f64> = (of.z_c.chunks(dim).zip(&signs))
        .flat_map(|(z, sign)| z.iter().map(move |z| sign * z))
        .collect();
    let mut rotating = of.theta.iter();
    let between: Vec<f64> = (pairs(n).zip(of.zeta))
        .zip(rotating_pairs(of.weights))
        .flat_map(|(((r, s), &zeta), rotates)| {
            let theta = match rotates {
                true => *rotating.next().expect("a Θ a rotating pair"),
                false => 0.0,
            };
            // The condition's own multiplier (the module's doc).
            let beyond = zeta - 2.0 * of.v[r + n * s];
            [beyond, theta].map(|x| signs[r] * signs[s] * x)
        })
        .collect();
    let (v, z_f) = (folded(&v), folded(of.inactive));
    let mut rest = parts;
    let terms = [&v[..], of.z_o, &z_c, &between, &z_f, of.own].map(|of| {
        let (own, after) = rest.split_at(of.len());
        rest = after;
        inner(own, of)
    });
    assert!(rest.is_empty(), "a multiplier an element");
    terms
}
