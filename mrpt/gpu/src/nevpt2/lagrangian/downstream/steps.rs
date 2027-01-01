//! Runs what a Lagrangian takes after its functional's adjoint, for any
//! functional of (h, B, c) and the generalized Fock f
//! (`docs/caspt2_gradient.md`, "f̄, z^c and Φ", "The Lagrangians").
//!
//! # The downstream
//!
//! The caller's adjoint leaves h̄ and Λ (its integrals' alone), a raw ȳ_r a
//! root in the tenants ([`Tenants::lend`]) and, where the functional reads
//! f, f̄ over every orbital, symmetric and paired with df by the full
//! Frobenius sum. Two calls follow, on the tenants of [`Spans::downstream`]
//! or of NEVPT2's own layouts:
//!
//! 1. [`Tenants::inactive`], in the frame f is canonical in: A of h̄ and Λ,
//!    f̄'s own share `2 (f f̄ − f̄ f)` added, z^c from it and ε, then Φ =
//!    ⟨z, f⟩ backwards once, at z = f̄ + z^c.
//! 2. [`Tenants::respond`], in the CASSCF's frame: X and A of the sums, τ
//!    and ζ, q, the right-hand sides, the Z-vector, u and the mix, and the
//!    gate.
//!
//! | The functional | [`Tenants::inactive`] | [`Tenants::respond`] |
//! |---|---|---|
//! | One root | at weight 1 | V = \[1\] |
//! | The W form over an average | at the average's roots and weights | V, every pair [`PairRule::Whole`] |
//! | Each state over a Fock of its own | in the caller's adjoint, by [`Lent::own`]; f^SA's bar by [`Tenants::phi`], with no z^c | V, every pair [`PairRule::Whole`] |
//! | Root r of an average | at C R_r, h and B there, root r alone at weight 1, `column` r | V one-hot at r, [`PairRule::Divided`] |
//!
//! In the last the caller turns h̄ and Λ back between the two. NEVPT2's
//! Lagrangians in the W form are the same two calls with no f̄.

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::StringSet;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, PartMut, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriDims;
use fb_mcscf::gradient::split_pairs;
use fb_mcscf::zvector::rotating_pairs;

use super::super::w_checks::uniform_pairs;
use super::super::{Adjoints, GPU0, Point, Response, Solved};
#[cfg(doc)]
use super::Spans;
use super::Tenants;
use super::own_fock::OwnFocks;
use super::stages::{Rows, WeightTerms};
use crate::functional::{LambdaAt, LambdaMo};
use crate::integrals::BRead;
use crate::zc;

/// A functional's bar on the Fock it reads, and that Fock, each `n_mo²` on
/// gpu0 and symmetric, in the frame [`Tenants::inactive`] runs in.
#[derive(Clone, Copy)]
pub struct FockSeed<'f> {
    /// f over every orbital, its core–core and virtual–virtual blocks
    /// diagonal.
    pub fock: Part<'f, f64>,
    /// f̄ = ∂E/∂f: dE = Σ_pq f̄_pq df_pq over every ordered pair.
    pub bar: Part<'f, f64>,
}

/// What [`Tenants::inactive`] forms z^c and Φ from.
#[derive(Clone, Copy)]
pub struct FockTerms<'f> {
    /// ε over every orbital, f's diagonal; the active ones unread.
    pub epsilon: &'f [f64],
    /// f̄ and f; `None` for a functional whose adjoint leaves no bar on f.
    pub seed: Option<FockSeed<'f>>,
    /// The root of the tenants' ȳ the point's first root is: y^c joins ȳ
    /// from there, a root each.
    pub column: usize,
    /// Whether [`Inactive::p`] is wanted, at dynamic weights.
    pub weighted: bool,
}

/// What [`Tenants::inactive`] returns beside the sums it adds onto.
#[derive(Clone, Debug)]
pub struct Inactive {
    /// max |z^c| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ = ⟨f̄ + z^c, f⟩ at the point.
    pub phi: f64,
    /// ⟨𝒲, γ_r⟩ a root of the point, ∂Φ/∂w_r; empty unless asked for.
    pub p: Vec<f64>,
}

/// How a pair of roots r < s takes its multiplier ζ_sr from τ_sr, the
/// functional's derivative along the pair's rotation, and V; a pair of
/// unequal weights is a rotation row b_Θ,sr = τ_sr under each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairRule {
    /// V's off-diagonal unread: `τ_sr = c_s · ȳ_r − c_r · ȳ_s`, and at equal
    /// weights `ζ_sr = −τ_sr / (E_s − E_r)`, two such roots under 1e-8
    /// hartree refused; 0 at a rotating pair.
    Divided,
    /// The reference block tr(V R) whole: `ζ_sr = 2 V_rs` at every pair and
    /// `τ_sr = c_s · ȳ_r − c_r · ȳ_s + 2 V_rs (E_s − E_r)`. An equal-weight
    /// pair takes nothing more: V turns with the roots, so their rotation
    /// leaves the functional as it was and τ_sr is zero, and the largest is
    /// [`Responded::tau`]; no gap divides.
    Whole,
    /// [`Self::Whole`]'s τ_sr, an equal-weight pair's ζ_sr then
    /// `2 V_rs − τ_sr / (E_s − E_r)` with [`Self::Divided`]'s refusal: a
    /// coupling whose H_eff is over the input roots themselves.
    WholeDivided,
}

/// A functional's CAS part, tr(V R) over R_rs = ⟨r|H|s⟩, and what else
/// [`Tenants::respond`] reads of the functional over the roots.
#[derive(Clone, Copy)]
pub struct CasPart<'v> {
    /// V over the average's roots, symmetric, `V_rs` at `r + n s`: its
    /// diagonal is the mix.
    pub v: &'v [f64],
    /// tr V, 1.0 or 0.0 itself: the core's weight.
    pub omega: f64,
    /// The pairs' rule.
    pub pairs: PairRule,
    /// The functional's explicit derivative in each root's weight, Φ's
    /// among it, read at dynamic weights alone and there a root's each.
    pub p: &'v [f64],
    /// The root of the tenants' ȳ the average's first is: 0, but for the
    /// second of two seeds.
    pub column: usize,
}

/// What [`Tenants::respond`] returns beside the multipliers it writes.
#[derive(Clone, Debug)]
pub struct Responded {
    /// diag V + q + u, the mix the derivative pass takes, at ω.
    pub mix: Vec<f64>,
    /// a = Gᵀ Z; empty at fixed weights.
    pub a: Vec<f64>,
    /// q = W′ᵀ p; zero at fixed weights.
    pub q: Vec<f64>,
    /// u = W′ᵀ a; zero at fixed weights.
    pub u: Vec<f64>,
    /// The products of H̃ the solve took.
    pub products: usize,
    /// Its unreduced residual, at or under the tolerance.
    pub residual: f64,
    /// The gate's largest |A^L_pq| a block, in
    /// [`Lagrangian::asymmetry`](super::super::Lagrangian::asymmetry)'s order.
    pub asymmetry: [f64; 6],
    /// Under [`PairRule::Whole`], max |τ_sr| over the equal-weight pairs, of
    /// the largest |ȳ| element; 0 otherwise.
    pub tau: f64,
}

/// What the tenants lend the caller's own adjoint before the downstream,
/// which reads ȳ and holds nothing in the scratch or the host end.
pub struct Lent<'t, 'a> {
    /// ȳ, a root's CI vector each side by side, the first seed's.
    pub y: PartMut<'t, f64>,
    /// The device scratch, at least [`Shape::adjoint`]'s doubles.
    pub scratch: &'t mut DeviceScratch<'a, f64>,
    /// The host end, at least [`Shape::adjoint`]'s, home again after.
    pub host: &'t mut Option<PinnedScratch<'a, f64>>,
    /// The sigma over the roots' strings; the downstream sets its operator.
    pub sigma: &'t mut Sigma<'a>,
    /// What a Fock beside the point's takes for its z^c and Φ inside the
    /// caller's adjoint; the downstream writes over it.
    pub own: OwnFocks<'t, 'a>,
}

/// What [`Spans::downstream`] is laid out for.
#[derive(Clone, Copy)]
pub struct Shape<'s> {
    /// The method, as its messages and `[<method>_response]` name it.
    pub method: &'static str,
    /// The α strings.
    pub alpha: &'s StringSet,
    /// The β strings.
    pub beta: &'s StringSet,
    /// The manager's dimensions.
    pub dims: &'s EriDims,
    /// The average's roots, one included.
    pub roots: usize,
    /// The `(device, pinned)` doubles the caller's adjoint takes of
    /// [`Lent`]'s scratch and host end.
    pub adjoint: (usize, usize),
    /// Whether the symmetry gate runs.
    pub gate: bool,
}

impl<'a> Tenants<'a> {
    /// ȳ, the device scratch and the host end, for the caller's own adjoint
    /// (the module's "The downstream").
    #[must_use]
    pub fn lend(&mut self) -> Lent<'_, 'a> {
        let len = self.roots * self.dim;
        Lent {
            y: part_mut(&mut self.y, 0, len),
            scratch: &mut self.scratch,
            host: &mut self.host,
            sigma: &mut self.sigma,
            own: OwnFocks {
                method: self.method,
                f: self.f,
                a: part_mut(&mut self.a, 0, self.f.n_mo().pow(2)),
                z: part_mut(&mut self.z, 0, self.f.n_mo().pow(2)),
                w_act: part_mut(&mut self.w_act, 0, self.f.counts.act.pow(2)),
                work: &mut self.work,
            },
        }
    }

    /// z^c, and Φ = ⟨f̄ + z^c, f⟩ backwards (the module's "The downstream",
    /// step 1), over a functional's h̄ and Λ in `sums` and its ȳ in the
    /// tenants.
    ///
    /// `point` is where f is taken: the orbitals its core and virtual
    /// blocks are diagonal in, h there, and the roots and weights its
    /// density averages, which need not be the tenants' every root. `b` is
    /// B there. h̄ gains z = f̄ + z^c, Λ gains Λ^Φ and ȳ gains y^c, raw; X
    /// and the tenants' A are left over; `inactive` is z^c, `n_mo²`,
    /// without f̄.
    ///
    /// # Errors
    /// [`orbital_source`](crate::functional::orbital_source)'s,
    /// [`zc::multipliers`]' (`Numerical` for a near-degenerate inactive
    /// pair A resolves), [`zc::add_seed_source`]'s and
    /// [`zc::adjoint_batched`]'s; a read's or an enqueue's failure.
    ///
    /// # Panics
    /// If the tenants are not a QD or a downstream layout and
    /// [`FockTerms::weighted`] is asked for; if an earlier read through
    /// them failed, which took the host end with it.
    #[debug_requires(
        eq!(point.c.len(), point.dims.n_ao * self.f.n_mo())
            && eq!(point.h_mo.len(), self.f.n_mo().pow(2))
            && eq!(point.roots.len(), point.weights.len() * self.dim),
        "C is n_ao × n_mo, h n_mo² and the roots a CI vector a weight"
    )]
    #[debug_requires(eq!(terms.epsilon.len(), self.f.n_mo()), "an energy an orbital")]
    #[debug_requires(
        terms.seed.is_none_or(|s| s.fock.len() == self.f.n_mo().pow(2)
            && s.bar.len() == self.f.n_mo().pow(2)),
        "f and f̄ are n_mo²"
    )]
    #[debug_requires(
        terms.column + point.weights.len() <= self.seeds * self.roots,
        "the point's roots are among the tenants' ȳ"
    )]
    #[debug_requires(
        !terms.weighted || point.weights.iter().all(|&w| w > 0.0),
        "p divides by each weight"
    )]
    #[debug_requires(eq!(inactive.len(), self.f.n_mo().pow(2)), "z^c is n_mo²")]
    #[track_caller]
    pub fn inactive<H: DeviceSliceMut<f64>, L: LambdaMo, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        b: BRead<'_, '_, PinnedScratch<'a, f64>>,
        terms: &FockTerms<'_>,
        sums: &mut Adjoints<'_, H, L, X>,
        inactive: &mut [f64],
    ) -> Result<Inactive> {
        let mut sums = Adjoints {
            h_bar: &mut *sums.h_bar,
            lambda: sums.lambda.at(),
            x: &mut *sums.x,
        };
        self.source(point, held, &mut sums)?;
        let multipliers = self.qd_inactive(held, terms, inactive)?;
        let (phi, p) = self.phi_and_p(held, point, b, terms.column, terms.weighted, &mut sums)?;
        Ok(Inactive {
            multipliers,
            phi,
            p,
        })
    }

    /// Φ = ⟨f̄, f⟩ alone backwards, over a functional that owes f no
    /// inactive condition: [`Tenants::inactive`] without its z^c, at any
    /// `point` whose h and B are given, and so at no A and no ε.
    ///
    /// `bar` is f̄, `n_mo²` symmetric on gpu0. h̄ gains it, Λ gains Λ^Φ and ȳ
    /// from root 0 y^c, raw. Φ is returned, and with `weighted` ⟨𝒲, γ_r⟩ a
    /// root, else none.
    ///
    /// # Errors
    /// [`zc::adjoint_batched`]'s; a read's or an enqueue's failure.
    ///
    /// # Panics
    /// [`Tenants::inactive`]'s.
    #[debug_requires(
        eq!(bar.len(), self.f.n_mo().pow(2)) && eq!(point.h_mo.len(), self.f.n_mo().pow(2)),
        "f̄ and h are n_mo²"
    )]
    #[debug_requires(
        eq!(point.roots.len(), point.weights.len() * self.dim)
            && point.weights.len() <= self.seeds * self.roots,
        "a CI vector a weight, among the tenants' ȳ"
    )]
    #[debug_requires(
        !weighted || point.weights.iter().all(|&w| w > 0.0),
        "p divides by each weight"
    )]
    #[track_caller]
    pub fn phi<H: DeviceSliceMut<f64>, L: LambdaMo, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        b: BRead<'_, '_, PinnedScratch<'a, f64>>,
        bar: &Part<'_, f64>,
        weighted: bool,
        sums: &mut Adjoints<'_, H, L, X>,
    ) -> Result<(f64, Vec<f64>)> {
        let mut sums = Adjoints {
            h_bar: &mut *sums.h_bar,
            lambda: sums.lambda.at(),
            x: &mut *sums.x,
        };
        let mut z = part_mut(&mut self.z, 0, bar.len());
        held.gpu(GPU0).stream().copy_device(&mut z, bar)?;
        self.phi_and_p(held, point, b, 0, weighted, &mut sums)
    }

    /// Φ backwards at the tenants' z onto `sums` and ȳ from root `column`,
    /// and with `weighted` ⟨𝒲, γ_r⟩ a root.
    #[track_caller]
    fn phi_and_p<H: DeviceSliceMut<f64>, X>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        b: BRead<'_, '_, PinnedScratch<'a, f64>>,
        column: usize,
        weighted: bool,
        sums: &mut Adjoints<'_, H, LambdaAt<'_>, X>,
    ) -> Result<(f64, Vec<f64>)> {
        // ⟨𝒲, γ_r⟩ off ⟨c_r, y^c_r⟩ = 2 w_r ⟨𝒲, γ_r⟩, c_r · ȳ_r taken before
        // y^c joins ȳ and after.
        let n = point.weights.len();
        let along = |tenants: &mut Self, held: &mut Held<'_>| match weighted {
            true => tenants.overlaps(held, &point.roots, column),
            false => Ok(Vec::new()),
        };
        let before = along(self, held)?;
        let phi = self.qd_phi(held.gpu(GPU0), point, b, column, sums)?;
        let after = along(self, held)?;
        let p = (before.iter().zip(&after).step_by(n + 1))
            .zip(point.weights)
            .map(|((before, after), w)| 0.5 * (after - before) / w)
            .collect();
        Ok((phi, p))
    }

    /// The multipliers of the Lagrangian of a functional whose h̄, Λ and ȳ
    /// are whole, Φ's in them (the module's "The downstream", step 2), at
    /// the CASSCF's `point`.
    ///
    /// `sums`' X is left the functional's, the derivative pass's extra MO
    /// adjoint with h̄ and Λ; Z, z, Θ and ζ go into `solved`, its z^c
    /// untouched. The solve is `response`'s, with its `extra` the folded one
    /// and no gate, as
    /// [`nevpt2::lagrangian::Tenants::qd_lagrangian`](super::super::Tenants::qd_lagrangian)
    /// takes it.
    ///
    /// # Errors
    /// `InvalidConfig` naming the coupled solve, before anything is
    /// enqueued, on tenants laid out with it for what it does not take;
    /// `Numerical` for two equal-weight roots [`PairRule`] refuses, for a
    /// Z-vector whose unreduced residual is past the tolerance, and for a
    /// block of the gate past 1e-8, naming it;
    /// [`orbital_source`](crate::functional::orbital_source)'s, the
    /// Fock build's and
    /// [`BlockTenants::solve`](fb_mcscf::zvector::BlockTenants::solve)'s; a
    /// read's or an enqueue's failure.
    ///
    /// # Panics
    /// If the tenants are not a QD or a downstream layout; if an earlier
    /// read through them failed, which took a host end with it.
    #[debug_requires(
        eq!(point.weights.len(), self.roots) && eq!(point.energies.len(), self.roots)
            && eq!(point.roots.len(), self.roots * self.dim),
        "the tenants are laid out for the average's roots, a weight and an energy a root"
    )]
    #[debug_requires(
        eq!(cas.v.len(), self.roots.pow(2)) && (cas.omega == 0.0 || cas.omega - 1.0 == 0.0),
        "V is n², and ω 1 or 0"
    )]
    #[debug_requires(
        response.dynamic.is_none() || cas.p.len() == self.roots,
        "at dynamic weights p is a root's each"
    )]
    #[debug_requires(eq!(response.relaxed.weights, point.weights), "H̃ is at the weights")]
    #[debug_requires(eq!(response.diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(response.tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(solved.z_o.len(), self.count)
            && eq!(solved.z_c.len(), self.roots * self.dim)
            && eq!(solved.theta.len(), rotating_pairs(point.weights).filter(|&r| r).count())
            && eq!(solved.zeta.len(), self.roots * (self.roots - 1) / 2),
        "Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[track_caller]
    pub fn respond<H: DeviceSliceMut<f64>, L: LambdaMo, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        cas: &CasPart<'_>,
        response: Response<'_, '_, '_, '_>,
        sums: &mut Adjoints<'_, H, L, X>,
        solved: &mut Solved<'_>,
    ) -> Result<Responded> {
        let (weights, energies, roots) = (point.weights, point.energies, point.roots);
        let (dynamic, extra) = (response.dynamic, response.extra);
        self.refuse_coupled(weights, dynamic.is_some(), response.start.is_some())?;
        let mut sums = Adjoints {
            h_bar: &mut *sums.h_bar,
            lambda: sums.lambda.at(),
            x: &mut *sums.x,
        };
        let n = weights.len();
        let (len, pairs, count) = (n * self.dim, n * (n - 1) / 2, self.count);
        let mix: Vec<f64> = (0..n).map(|r| cas.v[r + n * r]).collect();

        // X and A of the sums.
        self.source(point, held, &mut sums)?;

        // 4. τ and ζ from M_ij = c_i · ȳ_j.
        let b_scope = scope!("right-hand side");
        let along = self.overlaps(held, &roots, cas.column)?;
        let without = self.without_q_and_u;
        let (mut beside, work) = self.beside();
        let (b_o, rest) = work.split_at_mut(count);
        let (b_c, rest) = rest.split_at_mut(len);
        let (b_theta, rest) = rest.split_at_mut(pairs);
        let tau = &mut rest[..pairs];
        let zeta = &mut *solved.zeta;
        let dropped = match cas.pairs {
            PairRule::Divided => {
                split_pairs(&along, (weights, energies), (tau, zeta))?;
                0.0
            }
            rule => {
                let divided = rule == PairRule::WholeDivided;
                uniform_pairs(&along, weights, energies, cas.v, divided, tau, zeta)?
            }
        };

        // With dynamic weights, q = W′ᵀ p; b_o's CAS part at ρ + q.
        let terms = WeightTerms::taken(dynamic, energies, cas.p, &mix, without);

        // 5. b_c,r = ȳ_r − Σ_s (c_s · ȳ_r) c_s, then b_Θ, then b_o.
        let mut rotations = 0;
        for (at, rotates) in rotating_pairs(weights).enumerate() {
            if rotates {
                b_theta[rotations] = tau[at];
                rotations += 1;
            }
        }
        let scale = beside.ci_rows(held.gpu(GPU0), &roots, cas.column, &along, b_c)?;
        let tau = if dropped > 0.0 { dropped / scale } else { 0.0 };
        beside.fock_rows(point, held, &terms.explicit, cas.omega, solved.zeta, b_o)?;
        beside.packed_rows(held.gpu(GPU0), b_o, extra)?;

        drop(b_scope);
        // 6. The Z-vector, one column, its unreduced residual held; with
        // dynamic weights in the gradient's orientation.
        let rows = Rows {
            orbital: &b_o[..],
            ci: &b_c[..],
            theta: &b_theta[..rotations],
        };
        let (products, residual) = beside.zvector(held, response, &rows, point, solved)?;

        // u = W′ᵀ a, a = Gᵀ Z (the solve's), and the mix ρ + q + u.
        let a = match dynamic {
            Some(d) => self.along_gradients(held, d, solved.z_o)?,
            None => Vec::new(),
        };
        let (u, mix) = terms.mixed(&a, &mix, without);

        // 7. The gate, on the summed A, at the mix's and ζ's RDMs; not of
        // a folded solve's multipliers.
        let folded = extra.is_some();
        let asymmetry = self.qd_gate(point, held, &mix, cas.omega, solved, folded)?;
        Ok(Responded {
            mix,
            a,
            q: terms.q,
            u,
            products,
            residual,
            asymmetry,
            tau,
        })
    }
}
