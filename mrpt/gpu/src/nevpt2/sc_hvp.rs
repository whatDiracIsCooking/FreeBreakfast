//! Computes strongly contracted NEVPT2's second order, class by class: the
//! Hessian-vector product of a class energy.
//!
//! It is the tangent of [`super::sc_adjoint`]'s bars along a direction of
//! the class walk's inputs, forward over the reverse pass. The port of
//! `class_energies_hvp`'s slab half
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "The SC
//! Hessian-vector product"), for the Hessian (`docs/nevpt2_hessian.md`,
//! "The Hessian-vector product"). One class's product is
//! [`class_energy_hvp`], over the scratch [`hvp_scratch`] sizes, and the
//! whole walk's, every class in [`Class::ALL`]'s order, is
//! [`class_energies_hvp`], over [`class_energies_hvp_scratch`]'s.
//!
//! # The two terms
//!
//! A class's bars are Σ_t P_t ∂N_t + Q_t ∂H_t + R_t ∂Δ_t, (P, Q, R) the
//! finish's derivatives at the perturber's norm N_t, its H_t and its
//! denominator's Δ_t, so their tangent along ẋ is
//!
//! - **the multipliers' tangent**: in the (N, d) form, d = N Δ + H and E =
//!   −N² / d (no removable 1/N), the finish's 3 × 3 Hessian
//!
//!   ```text
//!   E_NN = −2/d + 4NΔ/d² − 2N²Δ²/d³    E_NH = 2N/d² − 2N²Δ/d³    E_NΔ = 3N²/d² − 2N³Δ/d³
//!   E_HH = −2N²/d³                     E_HΔ = −2N³/d³            E_ΔΔ = −2N⁴/d³
//!   ```
//!
//!   times (Ṅ, Ḣ, Δ̇) gives (Ṗ, Q̇, Ṙ) per perturber, written analytically,
//!   and one reverse pass at those multipliers
//!   ([`Seed::Fixed`](super::sc_adjoint)) takes them onto every bar;
//! - **the bars at fixed multipliers, differentiated**: the reverse at the
//!   base point's (P, Q) held, along ẋ.
//!
//! A perturber the energy's guard drops (|N| ≤ 1e-14) takes neither, as the
//! energy leaves it; one that the direction populates takes the ray's
//! limit (below, "Empty perturbers").
//!
//! **A one-function class** (Srs at two active electrons, Sij at two active
//! holes; [`super::sc`], "The walk") has E = Σ_t N_t c_t, c_t = −1 / (Δ_t +
//! η), η = ⟨X, Y⟩ / S and S = ⟨Y, Y⟩: P_t = c_t, Q_t = 0, R_t = N_t c_t²,
//! and η̄ = Σ R_t on its blocks as `a (Y ∂X + X ∂Y) + b Y ∂Y`, a = η̄ / S and
//! b = −2η a. Its tangent: ċ_t = c_t² (Δ̇_t + η̇), Ṗ_t = ċ_t, Ṙ_t = Ṅ_t c_t²
//! + 2 N_t c_t ċ_t, and (ȧ, ḃ) from η̄̇ = Σ Ṙ_t, η̇ = (⟨X, Y⟩˙ − η Ṡ) / S and
//!   Ṡ; the blocks' own tangent is the fixed-multiplier term's, at (a, b) held.
//!
//! # Exact by degree, not a difference
//!
//! Along a line of the walk's inputs ([`EnergyInputs`] and the five B
//! blocks) with the multipliers held, every N and H table is a polynomial
//! of degree at most six (two slabs, each quadratic in B, around a block of
//! degree at most two), Δ is linear, ⟨X, Y⟩ and S are polynomials, and the
//! bars are of degree at most five. Sr's, Si's and Sir's n⁶ intermediates
//! are such blocks: each Dyall block and metric is linear in the RDMs and
//! in `f3ca` and `f3ac` (each an input, never rebuilt from h2e) times at
//! most one of `h1e` and `h2e`, so its tangent, and the tangent of the
//! Dyall sweep that takes its bar back onto the inputs, is in the same
//! shifted passes: each pass builds the intermediates from its own shifted
//! inputs and sweeps them back at the rung's multipliers. Their Δ is the
//! orbital energies' alone (ε_r, −ε_i, ε_r − ε_i), as every finished
//! class's. So the derivative along ẋ of each of them is
//!
//! ```text
//! Σ_k w_k (A(x + k s ẋ) − A(x − k s ẋ)) / 2ks,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//! ```
//!
//! **exactly**: the weights cancel the s² and s⁴ terms of the odd part, and
//! nothing past s⁴ is there. It is a derivative, not a finite-difference
//! approximation, so it has no truncation and no generated reference; `s`
//! is chosen for rounding alone, the power of two nearest an eighth of the
//! smallest ‖x‖ / ‖ẋ‖ over the groups ẋ moves (B; `h1e`, `h2e` and the
//! `h1e_v`; the RDMs; the orbital energies). At ρ = s ‖ẋ‖ / ‖x‖ a value at
//! the rung k is at most (1 + kρ)⁶ of the point's, so the derivative's
//! rounding is under
//!
//! ```text
//! ε Σ_k |w_k| (1 + kρ)⁶ / kρ,    the second's ε Σ_k 2 |w_k| (1 + kρ)⁶ / (kρ)²,
//! ```
//!
//! least at ρ near 0.15 and near 0.45: an eighth is within a tenth of the
//! first's least and about seven times the second's, and is the largest
//! power of two whose widest rung, 3 √2 / 8 of a group's size at the most,
//! takes no group through zero, where a metric's ⟨Y, Y⟩ would fall under
//! its guard. The six reverse passes at the shifted
//! inputs, each at its rung's share of the base multipliers (the bars are
//! linear in them), give the bars' term and, from what each finish read,
//! Ṅ, Ḣ, Δ̇, ⟨X, Y⟩˙ and Ṡ. The orbital energies are read by R alone, a
//! constant ∂Δ/∂ε, so the shifted passes leave R out. It does **not** hold
//! for anything that recomputes the multipliers, which is why the
//! multipliers' tangent is written analytically.
//!
//! Eight reverse passes a direction: the base point's (its finish's reads,
//! at zero multipliers), the six shifted, and the multipliers' tangent's.
//!
//! # Sijrs
//!
//! Sijrs has no finish to differentiate: E = Σ g θ / D, g = (ia|jb) from
//! B and D = ε_i + ε_j − ε_a − ε_b, and its bars are 2 θ / D on the slab,
//! hence Λ, and −g θ / D² on the orbital energies. Its tangent along (Ḃ,
//! ε̇) is the sum of the two parts, the tangent being linear in the
//! direction:
//!
//! - **along Ḃ at fixed ε**, the six shifted passes of its reverse at
//!   B ± k s Ḃ by the same weights, each at its rung's coefficient: Λ's
//!   bar is cubic in B and the orbital energies' quartic, so the stencil is
//!   **exact** here too, `s` the power of two nearest an eighth of ‖B‖ / ‖Ḃ‖;
//! - **along ε̇ at fixed B**, analytically, since the bars are rational in
//!   D: one walk of the reverse's own permutes, gemms and `divide_t1`
//!   with each 1/D's tangent −Ḋ / D², Ḋ applied by a scale per j and one
//!   per (i, a, b) (`sijrs_along` in [`super::sc_adjoint`]). No difference
//!   is taken, and no kernel of its own.
//!
//! Seven reverse walks a direction, the analytic one giving the class's
//! norm and energy.
//!
//! # Empty perturbers
//!
//! **Empty** is the energy's guard, |N| ≤ 1e-14 at the point
//! (`docs/nevpt2_gradient.md`, "Perturbers empty by symmetry"): a null-norm
//! perturber the guard keeps is not empty, and its conditioning is the
//! Hessian's refusal, not this rule's. A one-function class has no guard.
//! At a symmetric point a perturber can be empty by symmetry, N, H and
//! their gradients zero, and a direction that breaks the symmetry
//! populates it at second order, where its energy is homogeneous of degree
//! two (`docs/nevpt2_hessian.md`, "SC"). The rule is in the finish every
//! finished class shares, so it holds for each but Sijrs, which has none.
//!
//! - **The second tables**, N^uu and H^uu along the direction u, are the
//!   seven-point second difference of what the base point's and the six
//!   shifted passes' finishes read, `(Σ_k w_k (A(k s) + A(−k s)) − 490
//!   A(0)) / 180 s²`, `w = (270, −27, 2)`: exact, since N and H are
//!   polynomials of degree at most six along a line (above), and the
//!   stencil is exact through degree seven; so, as the first derivative's,
//!   no generated reference holds them. Across a pair (u, v), N^vv and
//!   H^vv come from six passes along v at its own step, and N^uv = (N^ww −
//!   N^uu − N^vv) / 2 by polarization over w = u + v, six passes at
//!   min(s_u, s_v) / 2, which keeps the widest rung's reach that of u's
//!   and v's; H^uv likewise. Those passes are at zero multipliers.
//! - **Populated**: N^uu above [`POPULATED`] of the direction's population
//!   scale, the larger of its largest |N^uu| and the largest |N| over
//!   s² over every finished perturber ([`EmptyReport::scale`]; one class's
//!   alone in [`class_energy_hvp`]). A perturber empty by spin stays empty
//!   along every direction of that spin, its N^uu round-off under the
//!   floor: it is never populated, takes no partner and is not refused.
//! - **The ray's limit** along u: the finish's multipliers at their limit,
//!   P̄ = 2T̄ + ΔT̄² and Q̄ = T̄², T̄ = −1 / (Δ + η) at η = H^uu / N^uu
//!   (`cpp-final`'s K6), in six more shifted passes along u at those
//!   multipliers alone; the bars are linear in them, so this is the
//!   fixed-multiplier term's share at the combined multipliers. Its share
//!   of ½ ⟨u, HVP u⟩ is ½ N^uu T̄, the quadratic form there: E along the
//!   ray is −(s² N^uu / 2) / (Δ + η) to second order. No multipliers'
//!   tangent is taken on it, its N, Ṅ and Ḣ zero.
//! - **Partners** ([`class_energies_hvp_partnered`]): along a pair (u, v)
//!   both populating a perturber, it takes the mean η (over u and every
//!   partner populating it), and is scored, at unit populations c = N^uv /
//!   √(N^uu N^vv), κ = H^uv / √(N^uu N^vv), η_w = H^ww / N^ww and η their
//!   mean, by ρ_τ = max(|η_u − η_v|, 2 |κ − c η|) / |Δ + η|, zero exactly
//!   when H is proportional to N on the pair, weighted by its share of the
//!   pair's Hessian, √(N^uu N^vv) / |Δ + η| over S, the largest such share
//!   over every finished perturber (a kept one's η its own). Past 1e-6 the
//!   pair is refused, every refused perturber of the call named in one
//!   error. Sijrs is in neither scale: it has no finish to read.
//!
//! Deciding which coordinates break the symmetry, against the largest
//! scale over the coordinates, and taking breaking pairs again as each
//! other's partners, is the assembly's.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut};

use super::qd::eight;
use super::sc::{ClassEnergies, ClassEnergy};
use super::sc_adjoint::{adjoint_scratch, sijrs_along_scratch};
use super::sc_second::{Along, Pass};
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};

mod empty;
mod shift;
mod walk;

use empty::empties;
pub(super) use empty::{DEFECT, Line, partner_scores_into};
pub use empty::{EmptyReport, POPULATED, Rounding};
#[cfg(test)]
pub(super) use empty::{Pair, Seconds, partner_scores};
pub(super) use shift::{line_step, metric_step, moved, shift};
#[cfg(test)]
use walk::Multipliers;
use walk::class_hvp;
pub(super) use walk::{rungs, rungs_into};

/// The rungs k and their weights w_k: Σ_k w_k (A(k s) − A(−k s)) / 2ks is
/// A's derivative, exact for A a polynomial of degree at most six.
pub(super) const LINE: [(f64, f64); 3] = [(1.0, 1.5), (2.0, -0.6), (3.0, 0.1)];

/// The rungs' step is the smallest ‖x‖ / ‖ẋ‖ over this, from the stencils'
/// rounding bound (the module's "Exact by degree").
pub(super) const STEP_DIVISOR: f64 = 8.0;

/// The classes [`class_energy_hvp`] takes through a finish at fixed
/// multipliers; Sijrs's is its own (the module's "Sijrs").
/// The device lengths of the shifted inputs over `counts`: the fields of
/// [`EnergyInputs`] on the device but δ at their whole lengths, then the
/// five B blocks.
pub(super) fn shifted_lens(c: &Counts) -> [usize; 15] {
    let (n, nc, nv, q) = (c.act, c.core, c.virt, c.aux);
    let (n2, n4, n6) = (n * n, n.pow(4), n.pow(6));
    [
        n2,
        n4,
        nv * n,
        n * nc,
        nv * nc,
        n2,
        n4,
        n6,
        n6,
        n6,
        n * n * q,
        nc * n * q,
        nv * n * q,
        nc * nv * q,
        nv * nc * q,
    ]
}

/// Returns the `(device, pinned)` doubles of scratch [`class_energy_hvp`]
/// takes for `class` over `counts` at `batch`.
///
/// They are the shifted inputs (every device field of [`EnergyInputs`] but
/// δ at its whole length, and the five B blocks) beside
/// [`adjoint_scratch`]'s (Sijrs's with its orbital energies' direction
/// beside it), and a host end of the reverse's, or the eight doubles the
/// step's sizes are read through.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_adjoint::adjoint_scratch;
/// use fb_mrpt::nevpt2::sc_hvp::hvp_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (reverse, _) = adjoint_scratch(Class::Sijr, &counts, Batch::Budget).unwrap();
/// let (hvp, pinned) = hvp_scratch(Class::Sijr, &counts, Batch::Budget).unwrap();
/// assert!(hvp > reverse && pinned >= 8);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn hvp_scratch(class: Class, counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    let (device, pinned) = if class == Class::Sijrs {
        sijrs_along_scratch(counts, batch)?
    } else {
        adjoint_scratch(class, counts, batch)?
    };
    let shifted: usize = shifted_lens(counts).iter().sum();
    Ok((shifted + device.max(8), pinned.max(8)))
}

/// Builds the tangent of the bars of `class` at the state `inputs` over
/// the MO blocks `blocks` on gpu0 along `direction`, the module's two
/// terms.
///
/// `direction` is its blocks' and its inputs' tangents (δ's unread). The
/// terms are the tangent of every bar
/// [`class_energy_adjoint`](super::sc_adjoint::class_energy_adjoint)
/// gives, added onto `bars`, and of Λ's, added onto `lambda` (Λ's layout,
/// the frozen orbitals before the correlated frame). An empty perturber
/// the direction populates takes the ray's limit (the module's "Empty
/// perturbers"), against the class's own population scale. Its slabs are
/// walked `batch` of the batch axis at a time; `scratch` and `host` hold
/// [`hvp_scratch`]'s doubles. It returns the class's norm, energy and
/// amplitudes at `inputs`, as the forward's, from the base point's reads.
/// It synchronizes a few times a slab, eight walks a call (Sijrs's seven),
/// and six more when an empty perturber is populated.
///
/// # Errors
/// `InvalidConfig` for `scratch`
/// or `host` under [`hvp_scratch`]'s; `Numerical` when a one-function class
/// is one at some rung and not at another (the step moved dm1's trace past
/// its rounding); the reverse's errors.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    direction.1.e_core.len() == counts.core && direction.1.e_virt.len() == counts.virt,
    "the direction's orbital energies are n_core and n_virt long"
)]
#[debug_requires(
    direction.1.h1e.len() == inputs.h1e.len()
        && direction.1.h2e.len() == inputs.h2e.len()
        && direction.1.h1e_v_sr.len() == inputs.h1e_v_sr.len()
        && direction.1.h1e_v_si.len() == inputs.h1e_v_si.len()
        && direction.1.h1e_v_sir.len() == inputs.h1e_v_sir.len()
        && direction.1.dm1.len() == inputs.dm1.len()
        && direction.1.dm2.len() == inputs.dm2.len()
        && direction.1.dm3.len() == inputs.dm3.len()
        && direction.1.f3ca.len() == inputs.f3ca.len()
        && direction.1.f3ac.len() == inputs.f3ac.len(),
    "each of the direction's fields is its input's length"
)]
#[debug_requires(
    direction.0.aa.len() == blocks.aa.len()
        && direction.0.ca.len() == blocks.ca.len()
        && direction.0.va.len() == blocks.va.len()
        && direction.0.cv.len() == blocks.cv.len()
        && direction.0.vc.len() == blocks.vc.len(),
    "each of the direction's blocks is its block's length"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the direction"
)]
#[track_caller]
pub fn class_energy_hvp<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let mut pass = Pass {
        gpu,
        class,
        counts,
        blocks,
        inputs,
        batch,
        bars,
        lambda,
        frozen,
        host,
    };
    let along = Along {
        blocks: direction.0,
        inputs: direction.1,
    };
    let (energy, line, _) = class_hvp(&mut pass, &along, scratch)?;
    let lines: Vec<(Class, Line)> = line.map(|l| (class, l)).into_iter().collect();
    empties(&mut pass, &along, &[], &lines, scratch)?;
    Ok(energy)
}

/// Runs the whole walk's product with its partners.
///
/// It runs [`class_energy_hvp`] of each of the eight classes in
/// [`Class::ALL`]'s order along `direction`, over the one `scratch` and
/// `host`, which hold [`class_energies_hvp_scratch`]'s doubles, the
/// tangent of the SC correlation energy's bars added onto `bars` and onto
/// Λ, the empty perturbers read against the walk's one population scale,
/// and each of `partners` scored against `direction` on the empty
/// perturbers both populate (the module's "Empty perturbers"). It returns
/// the forward's [`class_energies`](super::sc::class_energies) at `inputs`
/// and the direction's [`EmptyReport`]. Each partner costs twelve walks of
/// each finished class when an empty perturber is populated, none
/// otherwise.
///
/// # Errors
/// [`class_energy_hvp`]'s, the first class's to fail; `Numerical` naming
/// every partner, class, perturber and ρ_τ whose weighted defect is past
/// 1e-6, in one error, with no ray's limit taken.
///
/// # Panics
/// [`class_energy_hvp`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energies_hvp's and the partners"
)]
#[expect(
    clippy::disallowed_methods,
    reason = "eight class energies and their lines' reads, a double a perturber"
)]
#[track_caller]
pub fn class_energies_hvp_partnered<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<D>, &EnergyInputs<'_>),
    partners: &[(&MoBlocks<D>, &EnergyInputs<'_>)],
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, EmptyReport)> {
    let mut classes = Vec::with_capacity(Class::ALL.len());
    let (mut lines, mut rounding) = (Vec::new(), None);
    let along = Along {
        blocks: direction.0,
        inputs: direction.1,
    };
    let mut pass = Pass {
        gpu,
        class: Class::ALL[0],
        counts,
        blocks,
        inputs,
        batch,
        bars,
        lambda,
        frozen,
        host,
    };
    for &class in &Class::ALL {
        pass.class = class;
        let (energy, line, largest) = class_hvp(&mut pass, &along, scratch)?;
        classes.push(energy);
        lines.extend(line.map(|l| (class, l)));
        rounding = Rounding::larger(rounding, largest);
    }
    let report = empties(&mut pass, &along, partners, &lines, scratch)?;
    Ok((eight(classes)?, EmptyReport { rounding, ..report }))
}

/// The `(device, pinned)` doubles of scratch [`class_energies_hvp`] takes
/// over `counts` at `batch`: the most of the eight classes'
/// [`hvp_scratch`], since each class takes the one scratch in turn.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_hvp::{class_energies_hvp_scratch, hvp_scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_hvp_scratch(&counts, Batch::Budget).unwrap();
/// let sir = hvp_scratch(Class::Sir, &counts, Batch::Budget).unwrap();
/// assert!(sir.0 <= all.0 && sir.1 <= all.1);
/// ```
///
/// # Errors
/// [`hvp_scratch`]'s.
pub fn class_energies_hvp_scratch(counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = hvp_scratch(class, counts, batch)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

/// Runs the whole walk's product: [`class_energies_hvp_partnered`] along
/// `direction` with no partner.
///
/// It runs over the one `scratch` and `host`, which hold
/// [`class_energies_hvp_scratch`]'s doubles, the tangent of the SC
/// correlation energy's bars added onto `bars` and onto Λ; it returns the
/// forward's [`class_energies`](super::sc::class_energies) at `inputs`.
///
/// # Errors
/// [`class_energy_hvp`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy_hvp`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_hvp's but the class"
)]
#[track_caller]
pub fn class_energies_hvp<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    class_energies_hvp_partnered(
        gpu,
        counts,
        blocks,
        inputs,
        direction,
        &[],
        batch,
        bars,
        (lambda, frozen),
        host,
        scratch,
    )
    .map(|(energies, _)| energies)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::disallowed_macros,
        reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
    )]

    use std::ops::DerefMut;

    use fb_core::testing::{Seeded, bits};
    use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
    use fb_core_gpu::device::{DeviceSliceMut, GpuResources, HostSliceMut, Part};

    use super::{
        LINE, Line, Multipliers, Pair, STEP_DIVISOR, Seconds, class_energies_hvp_scratch,
        partner_scores, partner_scores_into, rungs, rungs_into,
    };
    use crate::class::{Batch, Class};
    use crate::inputs::EnergyInputs;
    use crate::integrals::MoBlocks;
    use crate::nevpt2::sc::{perturbers, walked};
    use crate::nevpt2::sc_adjoint::tests::{COUNTS, Point, with_bars};
    use crate::nevpt2::sc_adjoint::{Report, Seed, fixed};
    use crate::nevpt2::sc_second::{Along, Pass, Stencil};

    /// The rounding of the first derivative (`order` 1) or the second (2)
    /// at the step `rho` of the group's size, in units of ε |A(0)|: the
    /// module's bound for A(t) = (1 + t)^`degree`.
    fn rounding(order: i32, rho: f64, degree: i32) -> f64 {
        LINE.iter()
            .map(|(k, w)| {
                let t = k * rho;
                f64::from(order) * w.abs() * (1.0 + t).powi(degree) / t.powi(order)
            })
            .sum()
    }

    /// The derivative of (1 + t)^`degree` at 0 by the products' own
    /// coefficients ([`Stencil`]) on the rungs at `rho`.
    fn derivative(order: i32, rho: f64, degree: i32) -> f64 {
        let (stencil, centre) = match order {
            1 => (Stencil::Odd, 0.0),
            _ => (Stencil::Even, Stencil::centre(rho)),
        };
        LINE.iter()
            .flat_map(|&(k, w)| [1.0, -1.0].map(|sign| (sign, k, w)))
            .map(|(sign, k, w)| {
                stencil.coefficient(sign, k, w, rho) * (1.0 + sign * k * rho).powi(degree)
            })
            .fold(centre, |sum, x| sum + x)
    }

    /// The step's divisor is the bound's: the first derivative's rounding
    /// at 1 / `STEP_DIVISOR` within a quarter of the least any step gives,
    /// and no larger power of two keeps the widest rung, at a step rounded
    /// up by √2, from taking a group through zero.
    #[test]
    fn the_steps_divisor_is_the_rounding_bounds() {
        let at = rounding(1, 1.0 / STEP_DIVISOR, 6);
        let least = (1..=1000)
            .map(|k| rounding(1, f64::from(k) * 1e-3, 6))
            .fold(f64::INFINITY, f64::min);
        assert!(at <= 1.25 * least, "{at} against the least {least}");
        let reach = |divisor: f64| 3.0 * 2.0_f64.sqrt() / divisor;
        assert!(reach(STEP_DIVISOR) < 1.0 && reach(STEP_DIVISOR / 2.0) > 1.0);
    }

    /// At the step and at half of it the derivatives agree within the two
    /// steps' rounding for a polynomial of the stencil's degree, six for
    /// the first and seven for the second, and do not one degree past it.
    #[test]
    fn the_stencils_agree_at_half_the_step_only_through_their_degree() {
        let (s, half) = (1.0 / STEP_DIVISOR, 0.5 / STEP_DIVISOR);
        for (order, exact) in [(1, 6), (2, 7)] {
            for degree in 0..=exact + 1 {
                let off = (derivative(order, s, degree) - derivative(order, half, degree)).abs();
                let bound = 4.0
                    * f64::EPSILON
                    * (rounding(order, s, degree) + rounding(order, half, degree));
                assert_eq!(
                    off <= bound,
                    degree <= exact,
                    "order {order}, degree {degree}: {off:e} against {bound:e}"
                );
            }
        }
    }

    /// The rungs' step in [`the_rows_forms_are_the_vec_forms_to_the_bit`].
    const STEP: f64 = 1e-2;

    /// A row of `n` NaN, so a row form that skips a perturber shows.
    fn nan_row(n: usize) -> Vec<f64> {
        vec![f64::NAN; n]
    }

    /// Asserts the reads `a` and `b` of `what` are the same to the bit.
    fn same_reads(a: &Report, b: &Report, what: &str) {
        assert_eq!(bits(&a.norm), bits(&b.norm), "{what}'s N");
        assert_eq!(bits(&a.h), bits(&b.h), "{what}'s H");
        assert_eq!(bits(&a.delta), bits(&b.delta), "{what}'s Δ");
        assert_eq!(
            a.eta.map(|(x, y)| (x.to_bits(), y.to_bits())),
            b.eta.map(|(x, y)| (x.to_bits(), y.to_bits())),
            "{what}'s ⟨X, Y⟩ and ⟨Y, Y⟩"
        );
    }

    /// The card's handles, the seeded point every stage of
    /// [`the_rows_forms_are_the_vec_forms_to_the_bit`] walks from, and the
    /// walk's scratch.
    struct Bench<'a, 'b, H, W> {
        budget: &'a Budget<'b>,
        gpu: &'a GpuResources,
        blocks: &'a MoBlocks<Part<'a, f64>>,
        inputs: &'a EnergyInputs<'a>,
        host: Option<H>,
        work: W,
    }

    impl<H, W> Bench<'_, '_, H, W>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        W: DeviceSliceMut<f64>,
    {
        /// Zeroed bars and Λ as a pass of `class` at the point, `run`
        /// handed it and the scratch.
        fn with_pass<R>(
            &mut self,
            class: Class,
            run: impl FnOnce(&mut Pass<'_, '_, '_, Part<'_, f64>, DeviceBuf<f64>, H>, &mut W) -> R,
        ) -> R {
            let (gpu, blocks, inputs) = (self.gpu, self.blocks, self.inputs);
            let (host, work) = (&mut self.host, &mut self.work);
            with_bars(self.budget, gpu.stream(), |bars, lambda| {
                let mut pass = Pass {
                    gpu,
                    class,
                    counts: &COUNTS,
                    blocks,
                    inputs,
                    batch: Batch::Budget,
                    bars,
                    lambda,
                    frozen: 0,
                    host,
                };
                run(&mut pass, work)
            })
        }

        /// The rungs of `class` along `direction` at the multipliers `p`,
        /// `q` and (0.4, −0.3): [`rungs_into`]'s rows against [`rungs`]',
        /// which it returns.
        fn rungs_both(
            &mut self,
            class: Class,
            direction: &Along<'_, '_, Part<'_, f64>>,
            p: &[f64],
            q: &[f64],
        ) -> Vec<Report> {
            let count = perturbers(class, &COUNTS);
            let multipliers = Some((p, q, (0.4, -0.3)));
            let reads = self.with_pass(class, |pass, work| {
                rungs(pass, direction, STEP, multipliers, work).unwrap()
            });
            let mut rows: Vec<Report> = (0..2 * LINE.len())
                .map(|_| Report {
                    norm: nan_row(count),
                    h: nan_row(count),
                    delta: nan_row(count),
                    eta: None,
                })
                .collect();
            let (mut p_row, mut q_row) = (nan_row(count), nan_row(count));
            let along = [((direction.blocks, direction.inputs), 1.0)];
            self.with_pass(class, |pass, work| {
                rungs_into(
                    pass.gpu,
                    class,
                    pass.counts,
                    (pass.blocks, pass.inputs),
                    &along,
                    (Batch::Budget, STEP),
                    multipliers,
                    (&mut rows, (&mut p_row, &mut q_row)),
                    pass.bars,
                    (&mut *pass.lambda, 0),
                    pass.host,
                    work,
                )
                .unwrap();
            });
            for (rung, (a, b)) in rows.iter().zip(&reads).enumerate() {
                same_reads(a, b, &format!("{class:?}'s rung {rung}"));
            }
            reads
        }

        /// The line of `class` over the rungs' `reads` and the base
        /// point's, its second tables' rows against [`Line::second`]'s.
        fn line_both(&mut self, class: Class, reads: Vec<Report>) -> Line {
            let count = perturbers(class, &COUNTS);
            let none = Seed::Fixed {
                p: &[],
                q: &[],
                r: &[],
                eta: (0.0, 0.0),
                one: None,
            };
            let base = self.with_pass(class, |pass, work| {
                fixed(
                    pass.gpu,
                    class,
                    pass.counts,
                    pass.blocks,
                    pass.inputs,
                    Batch::Budget,
                    none,
                    pass.bars,
                    (&mut *pass.lambda, 0),
                    pass.host,
                    work,
                )
                .unwrap()
            });
            let line = Line {
                base,
                rungs: reads,
                step: STEP,
            };
            let (n, h) = line.second();
            let (mut n_row, mut h_row) = (nan_row(count), nan_row(count));
            line.second_into((&mut n_row, &mut h_row));
            assert_eq!(bits(&n_row), bits(&n), "{class:?}'s N second");
            assert_eq!(bits(&h_row), bits(&h), "{class:?}'s H second");
            line
        }

        /// The partner's scores against `direction` over `lines`, every
        /// other perturber of a class but a one-function one guarded:
        /// [`partner_scores_into`]'s rows against [`partner_scores`]'.
        fn partner_both(
            &mut self,
            direction: &Along<'_, '_, Part<'_, f64>>,
            partner: &Along<'_, '_, Part<'_, f64>>,
            lines: &mut [(Class, Line)],
        ) {
            for (_, l) in lines.iter_mut() {
                if l.base.eta.is_none() {
                    l.base.norm.iter_mut().step_by(2).for_each(|n| *n = 0.0);
                }
            }
            let lines = &*lines;
            let n_u: Vec<Vec<f64>> = lines
                .iter()
                .map(|(_, l)| vec![1.0; l.base.norm.len()])
                .collect();
            let h_u: Vec<Vec<f64>> = (lines.iter().zip(0_u64..))
                .map(|((_, l), k)| Seeded::splitmix64(7863 + k).uniform(l.base.norm.len()))
                .collect();
            let scale = 1e-6;
            let pair = (
                (direction.blocks, direction.inputs),
                (partner.blocks, partner.inputs),
            );
            let scores = self.with_pass(Class::ALL[0], |pass, work| {
                let of = Seconds {
                    lines,
                    n: &n_u,
                    h: &h_u,
                    scale,
                };
                partner_scores(pass, direction, partner, &of, work)
                    .unwrap()
                    .expect("the partner moves the point")
            });
            let lens: Vec<usize> = lines.iter().map(|(_, l)| l.base.norm.len()).collect();
            let most = lens.iter().copied().max().unwrap_or(0);
            let mut tables: Vec<[Vec<f64>; 4]> = lens
                .iter()
                .map(|&n| std::array::from_fn(|_| nan_row(n)))
                .collect();
            let mut score_rows: Vec<[Vec<f64>; 5]> = lens
                .iter()
                .map(|&n| std::array::from_fn(|_| nan_row(n)))
                .collect();
            let mut rung: Vec<Report> = (0..2 * LINE.len())
                .map(|_| Report {
                    norm: nan_row(most),
                    h: nan_row(most),
                    delta: nan_row(most),
                    eta: None,
                })
                .collect();
            let n_u_rows: Vec<&[f64]> = n_u.iter().map(Vec::as_slice).collect();
            let h_u_rows: Vec<&[f64]> = h_u.iter().map(Vec::as_slice).collect();
            let moved = self.with_pass(Class::ALL[0], |pass, work| {
                partner_scores_into(
                    pass.gpu,
                    pass.counts,
                    (pass.blocks, pass.inputs),
                    pair,
                    Batch::Budget,
                    (lines, &n_u_rows, &h_u_rows, scale),
                    (&mut tables, &mut score_rows, &mut rung),
                    pass.bars,
                    (&mut *pass.lambda, 0),
                    pass.host,
                    work,
                )
                .unwrap()
            });
            assert!(moved, "the partner moves the point");
            let mut scored = 0;
            for (((class, _), got), [flag, rho, weighted, _, eta_v]) in
                lines.iter().zip(&scores).zip(&score_rows)
            {
                for (t, score) in got.iter().enumerate() {
                    match score {
                        Some(sc) => {
                            scored += 1;
                            assert_eq!(flag[t], 1.0, "{class:?} perturber {t} is scored");
                            assert_eq!(
                                [rho[t], weighted[t], eta_v[t]].map(f64::to_bits),
                                [sc.rho, sc.weighted, sc.eta_v].map(f64::to_bits),
                                "{class:?} perturber {t}'s score"
                            );
                        }
                        None => assert_eq!(flag[t], 0.0, "{class:?} perturber {t} is not scored"),
                    }
                }
            }
            assert!(scored > 0, "some perturber both populate is scored");
        }
    }

    /// [`Multipliers`]' rows and their tangent's along the first rung's
    /// reads of `class`'s `line`, against the `Vec` forms.
    fn multipliers_both(class: Class, line: &Line) {
        let count = perturbers(class, &COUNTS);
        let m = Multipliers::at(&line.base, std::array::from_fn(|_| vec![0.0; count]));
        let mut m_rows: [Vec<f64>; 4] = std::array::from_fn(|_| nan_row(count));
        let [mp, mq, mr, ma] = &mut m_rows;
        let into = Multipliers::at(&line.base, [&mut mp[..], mq, mr, ma]);
        for (what, a, b) in [
            ("P", &into.p[..], &m.p[..]),
            ("Q", &into.q[..], &m.q[..]),
            ("R", &into.r[..], &m.r[..]),
            ("the amplitudes", &into.amplitudes[..], &m.amplitudes[..]),
        ] {
            assert_eq!(bits(a), bits(b), "{class:?}'s multipliers' {what}");
        }
        assert_eq!(
            [into.eta.0, into.eta.1, into.norm, into.energy].map(f64::to_bits),
            [m.eta.0, m.eta.1, m.norm, m.energy].map(f64::to_bits),
            "{class:?}'s (a, b), norm and energy"
        );
        let t = m.tangent(
            &line.base,
            &line.rungs[0],
            std::array::from_fn(|_| vec![0.0; count]),
        );
        let mut t_rows: [Vec<f64>; 3] = std::array::from_fn(|_| nan_row(count));
        let [tp, tq, tr] = &mut t_rows;
        let t_into = m.tangent(&line.base, &line.rungs[0], [&mut tp[..], tq, tr]);
        for (what, a, b) in [
            ("P", &t_into.p[..], &t.p[..]),
            ("Q", &t_into.q[..], &t.q[..]),
            ("R", &t_into.r[..], &t.r[..]),
        ] {
            assert_eq!(bits(a), bits(b), "{class:?}'s tangent's {what}");
        }
        assert_eq!(
            [t_into.eta.0, t_into.eta.1].map(f64::to_bits),
            [t.eta.0, t.eta.1].map(f64::to_bits),
            "{class:?}'s tangent's (a, b)"
        );
    }

    /// The rows forms against the `Vec` forms at one seeded random point
    /// over every class but Sijrs: [`rungs_into`] along a direction at
    /// random multipliers, [`Line::second_into`], [`Multipliers`]' rows,
    /// and [`partner_scores_into`] with every other perturber of a class
    /// but a one-function one guarded, to the bit. The rows start as NaN,
    /// so every perturber's is written. The forms are the one arithmetic
    /// in the one order: any difference is a bug, not rounding.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn the_rows_forms_are_the_vec_forms_to_the_bit() {
        fb_core_gpu::check_library().unwrap();
        fb_recipes::check_library().unwrap();
        let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
        let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
        let budget = ledger.budget("test");
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        let stream = gpu.stream();
        let c = &COUNTS;
        let (point, dot, partner) = (
            Point::new(&budget, stream, 4863),
            Point::new(&budget, stream, 5863),
            Point::new(&budget, stream, 6863),
        );
        let (blocks, inputs) = (point.blocks(), point.inputs());
        let (dot_blocks, dot_inputs) = (dot.blocks(), dot.inputs());
        let (v_blocks, v_inputs) = (partner.blocks(), partner.inputs());
        let (dev, pinned) = class_energies_hvp_scratch(c, Batch::Budget).unwrap();
        let mut bench = Bench {
            budget: &budget,
            gpu: &gpu,
            blocks: &blocks,
            inputs: &inputs,
            host: Some(budget.pinned::<f64>(0, pinned.max(1))),
            work: budget.device::<f64>(0, dev.max(1)),
        };
        let direction = Along {
            blocks: &dot_blocks,
            inputs: &dot_inputs,
        };
        let partner = Along {
            blocks: &v_blocks,
            inputs: &v_inputs,
        };

        let classes = Class::ALL
            .into_iter()
            .filter(|&class| class != Class::Sijrs && walked(class, c));
        let mut lines = Vec::new();
        for (class, k) in classes.zip(0_u64..) {
            let count = perturbers(class, c);
            let at = |j: u64| Seeded::splitmix64(4863 + 100 * (k + 1) + j).uniform(count);
            let (p, q) = (at(0), at(1));
            let reads = bench.rungs_both(class, &direction, &p, &q);
            let line = bench.line_both(class, reads);
            multipliers_both(class, &line);
            lines.push((class, line));
        }
        assert_eq!(lines.len(), 7, "every class but Sijrs is checked");
        bench.partner_both(&direction, &partner, &mut lines);
    }

    /// The tables of (u, k u): N and H scale by k² along k u and by k
    /// across the pair.
    fn proportional(nuu: f64, huu: f64, k: f64) -> Pair {
        Pair {
            nuu,
            huu,
            nvv: k * k * nuu,
            hvv: k * k * huu,
            nuv: k * nuu,
            huv: k * huu,
        }
    }

    /// ρ_τ is zero on a proportional pair (u, 2u) and positive on a
    /// generic one (the module's "Empty perturbers", Partners).
    #[test]
    fn the_partner_score_is_zero_on_a_proportional_pair_and_positive_on_a_generic_one() {
        let delta = 0.75;
        assert_eq!(proportional(0.5, -0.125, 2.0).defect(delta), 0.0);
        let rounded = proportional(0.37, 0.051, 2.0).defect(delta);
        assert!(rounded <= 4.0 * f64::EPSILON, "{rounded:e}");
        let generic = Pair {
            nuu: 0.5,
            huu: -0.125,
            nvv: 0.3,
            hvv: 0.2,
            nuv: 0.1,
            huv: 0.05,
        };
        let rho = generic.defect(delta);
        assert!(rho > 0.1, "{rho:e}");
    }
}
