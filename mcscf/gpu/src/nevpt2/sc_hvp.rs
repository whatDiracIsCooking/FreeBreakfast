//! Strongly contracted NEVPT2's second order, class by class: the
//! Hessian-vector product of a class energy, the tangent of
//! [`super::sc_adjoint`]'s bars along a direction of the class walk's
//! inputs, forward over the reverse pass. The port of `class_energies_hvp`'s
//! slab half (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's
//! "The SC Hessian-vector product"), for the Hessian
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"). One class's
//! product is [`class_energy_hvp`], over the scratch [`hvp_scratch`] sizes,
//! and the whole walk's, every class in [`Class::ALL`]'s order, is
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
//! energy leaves it; one that a direction populates is a later piece's (the
//! empty perturbers, `docs/nevpt2_hessian.md`, "SC").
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
//! is chosen for rounding alone, the power of two nearest a 64th of the
//! smallest ‖x‖ / ‖ẋ‖ over the groups ẋ moves (B; `h1e`, `h2e` and the
//! `h1e_v`; the RDMs; the orbital energies), so the widest rung moves no
//! group past a twentieth of its size. The six reverse passes at the shifted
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
//!   **exact** here too, `s` the power of two nearest a 64th of ‖B‖ / ‖Ḃ‖;
//! - **along ε̇ at fixed B**, analytically, since the bars are rational in
//!   D: one walk of the reverse's own permutes, gemms and `divide_t1`
//!   with each 1/D's tangent −Ḋ / D², Ḋ applied by a scale per j and one
//!   per (i, a, b) (`sijrs_along` in [`super::sc_adjoint`]). No difference
//!   is taken, and no kernel of its own.
//!
//! Seven reverse walks a direction, the analytic one giving the class's
//! norm and energy.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `class_energies_hvp` along one direction, one class | [`class_energy_hvp`] |
//! | `class_energies_hvp` along one direction, the eight classes | [`class_energies_hvp`] |
//! | its Sr, Si and Sir tangent kernels over the n⁶ intermediates, the Dyall sweep's tangent | the shifted passes, each building the intermediates at its rung and sweeping them back |
//! | `sijrs_tangent_kernel`, `sijrs_adjoint_tangent_kernel` | Sijrs's shifted reverse passes along Ḃ and its analytic walk along ε̇ |
//! | its footprint | [`hvp_scratch`]: the shifted inputs beside [`adjoint_scratch`] |
//! | `ScMultipliers`, `fixed_adjoint` | `Seed::Fixed` through the reverse's own walk |
//! | `class_energies_tangent`'s (Ṅ, Ḣ, Δ̇) | the shifted passes' reads, by the exact weights |
//! | `fixed_adjoint_tangent`, `line_derivative`, `line_step`, `kLineWeights` | the shifted passes at the rungs' multipliers |
//! | `single_function_ratio_dot`, the block bars' tangent | the one-function class's (a, b) and (ȧ, ḃ) |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::integrals::{Counts, MoBlocks};
use super::qd::eight;
use super::sc::{Batch, Class, ClassEnergies, ClassEnergy, EnergyInputs, NUMERICAL_ZERO, walked};
use super::sc_adjoint::{
    EnergyBars, Report, Seed, adjoint_scratch, fixed, reverse, sijrs_along, sijrs_along_scratch,
};
use crate::OP_N;

/// The rungs k and their weights w_k: Σ_k w_k (A(k s) − A(−k s)) / 2ks is
/// A's derivative, exact for A a polynomial of degree at most six.
const LINE: [(f64, f64); 3] = [(1.0, 1.5), (2.0, -0.6), (3.0, 0.1)];

/// The classes [`class_energy_hvp`] takes through a finish at fixed
/// multipliers; Sijrs's is its own (the module's "Sijrs").
/// The device lengths of the shifted inputs over `counts`: the fields of
/// [`EnergyInputs`] on the device but δ at their whole lengths, then the
/// five B blocks.
fn shifted_lens(c: &Counts) -> [usize; 15] {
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

/// The `(device, pinned)` doubles of scratch [`class_energy_hvp`] takes for
/// `class` over `counts` at `batch`: the shifted inputs (every device field
/// of [`EnergyInputs`] but δ at its whole length, and the five B blocks)
/// beside [`adjoint_scratch`]'s (Sijrs's with its orbital energies'
/// direction beside it), and a host end of the reverse's, or the eight
/// doubles the step's sizes are read through.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
/// use fb_mcscf::nevpt2::sc_adjoint::adjoint_scratch;
/// use fb_mcscf::nevpt2::sc_hvp::hvp_scratch;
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

/// The tangent of `class`'s bars at the state `inputs` over the MO blocks
/// `blocks` on gpu0 along `direction`, its blocks' and its inputs' tangents
/// (δ's unread), [`class_energy_hvp`] the module's two terms: the tangent of
/// every bar [`class_energy_adjoint`](super::sc_adjoint::class_energy_adjoint)
/// gives, added onto `bars`, and of Λ's, added onto `lambda` (Λ's layout,
/// the frozen orbitals before the correlated frame). Its slabs are walked
/// `batch` of the batch axis at a time; `scratch` and `host` hold
/// [`hvp_scratch`]'s doubles. It returns the class's norm, energy and
/// amplitudes at `inputs`, as the forward's, from the base point's reads.
/// It synchronizes a few times a slab, eight walks a call (Sijrs's
/// seven).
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
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the direction"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the multipliers and the reads' tangents, a double a perturber, as the reverse's own finish"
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
    if !walked(class, counts) {
        return Ok(ClassEnergy::none());
    }
    let lens = shifted_lens(counts);
    let shifted_len: usize = lens.iter().sum();
    let host_len = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < shifted_len + 8 || host_len < 8 {
        return Err(Error::config(format!(
            "nevpt2 {class:?} Hessian-vector product: its scratch is {} doubles and its host end \
             {host_len}, under the {} and 8 it takes before the reverse's",
            scratch.len(),
            shifted_len + 8
        )));
    }
    let (dot_inputs, dot_blocks) = (direction.1, direction.0);
    let (mut held, mut work) = split_at_mut(scratch, shifted_len);
    let sijrs = class == Class::Sijrs;
    let step = line_step(
        gpu,
        (blocks, inputs),
        (dot_blocks, dot_inputs),
        sijrs,
        host,
        &mut work,
    )?;
    if sijrs {
        return sijrs_hvp(
            gpu,
            counts,
            (blocks, inputs),
            (dot_blocks, dot_inputs),
            (batch, step),
            bars,
            (lambda, frozen),
            host,
            (&mut held, &mut work),
        );
    }

    // The base point's reads, at zero multipliers.
    let none = Seed::Fixed {
        p: &[],
        q: &[],
        r: &[],
        eta: (0.0, 0.0),
    };
    let base = fixed(
        gpu,
        class,
        counts,
        blocks,
        inputs,
        batch,
        none,
        bars,
        (&mut *lambda, frozen),
        host,
        &mut work,
    )?;
    let m = Multipliers::at(&base);

    // The shifted passes: the bars at fixed (P, Q, a, b), and the reads'
    // derivatives, both by the exact weights.
    let count = base.norm.len();
    let mut dot = Report {
        norm: vec![0.0; count],
        h: vec![0.0; count],
        delta: vec![0.0; count],
        eta: base.eta.map(|_| (0.0, 0.0)),
    };
    if let Some(s) = step {
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let c = sign * w / (2.0 * k * s);
                let p: Vec<f64> = m.p.iter().map(|x| c * x).collect();
                let q: Vec<f64> = m.q.iter().map(|x| c * x).collect();
                let seed = Seed::Fixed {
                    p: &p,
                    q: &q,
                    r: &[],
                    eta: (c * m.eta.0, c * m.eta.1),
                };
                let e_core = moved(inputs.e_core, dot_inputs.e_core, t);
                let e_virt = moved(inputs.e_virt, dot_inputs.e_virt, t);
                let read = {
                    let (at_inputs, at_blocks) = shift(
                        gpu,
                        &lens,
                        (blocks, inputs),
                        (dot_blocks, dot_inputs),
                        t,
                        &mut held,
                        (&e_core, &e_virt),
                    )?;
                    fixed(
                        gpu,
                        class,
                        counts,
                        &at_blocks,
                        &at_inputs,
                        batch,
                        seed,
                        bars,
                        (&mut *lambda, frozen),
                        host,
                        &mut work,
                    )?
                };
                if read.norm.len() != count || read.eta.is_some() != base.eta.is_some() {
                    return Err(Error::numerical(format!(
                        "nevpt2 {class:?} Hessian-vector product: the walk at the rung {t:e} \
                         read {} perturbers{} where the base point read {count}{}",
                        read.norm.len(),
                        if read.eta.is_some() {
                            " as one function"
                        } else {
                            ""
                        },
                        if base.eta.is_some() {
                            " as one function"
                        } else {
                            ""
                        },
                    )));
                }
                for (to, from) in [
                    (&mut dot.norm, &read.norm),
                    (&mut dot.h, &read.h),
                    (&mut dot.delta, &read.delta),
                ] {
                    for (d, x) in to.iter_mut().zip(from) {
                        *d += c * x;
                    }
                }
                if let (Some(d), Some(x)) = (dot.eta.as_mut(), read.eta) {
                    d.0 += c * x.0;
                    d.1 += c * x.1;
                }
            }
        }
    }

    // The multipliers' tangent at the base point, R's included.
    let tangent = m.tangent(&base, &dot);
    let seed = Seed::Fixed {
        p: &tangent.p,
        q: &tangent.q,
        r: &tangent.r,
        eta: tangent.eta,
    };
    fixed(
        gpu,
        class,
        counts,
        blocks,
        inputs,
        batch,
        seed,
        bars,
        (&mut *lambda, frozen),
        host,
        &mut work,
    )?;
    Ok(m.energy)
}

/// The `(device, pinned)` doubles of scratch [`class_energies_hvp`] takes
/// over `counts` at `batch`: the most of the eight classes'
/// [`hvp_scratch`], since each class takes the one scratch in turn.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
/// use fb_mcscf::nevpt2::sc_hvp::{class_energies_hvp_scratch, hvp_scratch};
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

/// The whole walk's product: [`class_energy_hvp`] of each of the eight
/// classes in [`Class::ALL`]'s order along `direction`, over the one
/// `scratch` and `host`, which hold [`class_energies_hvp_scratch`]'s
/// doubles, the tangent of the SC correlation energy's bars added onto
/// `bars` and onto Λ; it returns the forward's
/// [`class_energies`](super::sc::class_energies) at `inputs`.
///
/// # Errors
/// [`class_energy_hvp`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy_hvp`]'s.
#[allow(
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
    let classes: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| {
            let lambda = (&mut *lambda, frozen);
            class_energy_hvp(
                gpu, class, counts, blocks, inputs, direction, batch, bars, lambda, host, scratch,
            )
        })
        .collect::<Result<_>>()?;
    eight(classes)
}

/// [`class_energy_hvp`] of Sijrs (the module's "Sijrs"): the six shifted
/// passes of its reverse along Ḃ at fixed ε at the step `step`, none when
/// the direction moves no B, then its bars' tangent along ε̇, analytic,
/// which gives its norm and energy. The shifted inputs go into `held`.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_hvp's, the step and the shifted inputs"
)]
#[track_caller]
fn sijrs_hvp<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (dot_blocks, dot_inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (batch, step): (Batch, Option<f64>),
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    (held, work): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
) -> Result<ClassEnergy> {
    let lens = shifted_lens(counts);
    if let Some(s) = step {
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let (at_inputs, at_blocks) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    (dot_blocks, dot_inputs),
                    t,
                    held,
                    (inputs.e_core, inputs.e_virt),
                )?;
                let seed = Seed::Own {
                    weight: sign * w / (2.0 * k * s),
                    a: &[],
                };
                reverse(
                    gpu,
                    Class::Sijrs,
                    counts,
                    &at_blocks,
                    &at_inputs,
                    batch,
                    seed,
                    bars,
                    (&mut *lambda, frozen),
                    host,
                    work,
                )?;
            }
        }
    }
    sijrs_along(
        gpu,
        counts,
        blocks,
        inputs,
        batch,
        (dot_inputs.e_core, dot_inputs.e_virt),
        bars,
        (lambda, frozen),
        host,
        work,
    )
}

/// The finish's multipliers at one point, in the amplitudes' order, a
/// one-function class's block coefficients (a, b), and the class's energy
/// there.
struct Multipliers {
    p: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    eta: (f64, f64),
    energy: ClassEnergy,
}

impl Multipliers {
    /// The finish's at what `base` read (the module's "The two terms"):
    /// zero on a guarded perturber.
    #[allow(
        clippy::disallowed_macros,
        reason = "the multipliers and the reads' tangents, a double a perturber, as the reverse's own finish"
    )]
    fn at(base: &Report) -> Multipliers {
        let count = base.norm.len();
        let mut m = Multipliers {
            p: vec![0.0; count],
            q: vec![0.0; count],
            r: vec![0.0; count],
            eta: (0.0, 0.0),
            energy: ClassEnergy {
                norm: base.norm.iter().sum(),
                energy: 0.0,
                amplitudes: vec![0.0; count],
            },
        };
        if let Some((xy, s)) = base.eta {
            let eta = xy / s;
            let mut eta_bar = 0.0;
            for t in 0..count {
                let (n, c) = (base.norm[t], -1.0 / (base.delta[t] + eta));
                m.p[t] = c;
                m.r[t] = n * c * c;
                eta_bar += m.r[t];
                m.energy.energy += n * c;
                m.energy.amplitudes[t] = c;
            }
            let a = eta_bar / s;
            m.eta = (a, -2.0 * eta * a);
            return m;
        }
        for t in 0..count {
            let (n, h, delta) = (base.norm[t], base.h[t], base.delta[t]);
            if n.abs() <= NUMERICAL_ZERO {
                continue;
            }
            let d = n * delta + h;
            m.p[t] = -2.0 * n / d + n * n * delta / (d * d);
            m.q[t] = n * n / (d * d);
            m.r[t] = n * n * n / (d * d);
            m.energy.energy -= n * n / d;
            m.energy.amplitudes[t] = -n / d;
        }
        m
    }

    /// The multipliers' tangent at the reads `base` along the reads'
    /// derivatives `dot`: the finish's 3 × 3 Hessian times (Ṅ, Ḣ, Δ̇), or
    /// a one-function class's through η (the module's "The two terms").
    #[allow(
        clippy::disallowed_macros,
        reason = "the multipliers and the reads' tangents, a double a perturber, as the reverse's own finish"
    )]
    fn tangent(&self, base: &Report, dot: &Report) -> Tangent {
        let count = base.norm.len();
        let mut out = Tangent {
            p: vec![0.0; count],
            q: vec![0.0; count],
            r: vec![0.0; count],
            eta: (0.0, 0.0),
        };
        if let (Some((xy, s)), Some((xy_dot, s_dot))) = (base.eta, dot.eta) {
            let eta = xy / s;
            let eta_dot = (xy_dot - eta * s_dot) / s;
            let mut eta_bar_dot = 0.0;
            for t in 0..count {
                let (n, c) = (base.norm[t], self.p[t]);
                let c_dot = c * c * (dot.delta[t] + eta_dot);
                out.p[t] = c_dot;
                out.r[t] = dot.norm[t] * c * c + 2.0 * n * c * c_dot;
                eta_bar_dot += out.r[t];
            }
            let eta_bar = self.eta.0 * s;
            let a_dot = eta_bar_dot / s - eta_bar * s_dot / (s * s);
            out.eta = (a_dot, -2.0 * (eta_dot * self.eta.0 + eta * a_dot));
            return out;
        }
        for t in 0..count {
            let (n, h, delta) = (base.norm[t], base.h[t], base.delta[t]);
            if n.abs() <= NUMERICAL_ZERO {
                continue;
            }
            let d = n * delta + h;
            let (d2, d3) = (d * d, d * d * d);
            let e_nn = -2.0 / d + 4.0 * n * delta / d2 - 2.0 * n * n * delta * delta / d3;
            let e_nh = 2.0 * n / d2 - 2.0 * n * n * delta / d3;
            let e_nd = 3.0 * n * n / d2 - 2.0 * n * n * n * delta / d3;
            let e_hh = -2.0 * n * n / d3;
            let e_hd = -2.0 * n * n * n / d3;
            let e_dd = -2.0 * n * n * n * n / d3;
            let (n_dot, h_dot, d_dot) = (dot.norm[t], dot.h[t], dot.delta[t]);
            out.p[t] = e_nn * n_dot + e_nh * h_dot + e_nd * d_dot;
            out.q[t] = e_nh * n_dot + e_hh * h_dot + e_hd * d_dot;
            out.r[t] = e_nd * n_dot + e_hd * h_dot + e_dd * d_dot;
        }
        out
    }
}

/// The multipliers' tangent, as [`Multipliers`]' fields.
struct Tangent {
    p: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    eta: (f64, f64),
}

/// B_aa, B_ca, B_va and B_cv whole (B_vc is B_cv's swap).
fn whole_blocks(b: &MoBlocks<impl DeviceSlice<f64>>) -> [Part<'_, f64>; 4] {
    [&b.aa, &b.ca, &b.va, &b.cv].map(|x| part(x, 0, x.len()))
}

/// `x + t ẋ` on the host.
fn moved(x: &[f64], dot: &[f64], t: f64) -> Vec<f64> {
    x.iter().zip(dot).map(|(a, b)| a + t * b).collect()
}

/// The inputs and blocks moved by `t` along the direction, into `held`
/// (laid as `lens`, each field at its whole length, the input's own
/// length used), with the moved orbital energies `e`; δ is the inputs'.
#[allow(
    clippy::type_complexity,
    reason = "the moved inputs and the moved blocks, as the reverse takes them"
)]
#[track_caller]
fn shift<'h, 'i>(
    gpu: &GpuResources,
    lens: &[usize; 15],
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'i>),
    (dot_blocks, dot_inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    t: f64,
    held: &'h mut PartMut<'_, f64>,
    (e_core, e_virt): (&'h [f64], &'h [f64]),
) -> Result<(EnergyInputs<'h>, MoBlocks<Part<'h, f64>>)>
where
    'i: 'h,
{
    let from: [(Part<'_, f64>, Part<'_, f64>); 15] = [
        (inputs.h1e, dot_inputs.h1e),
        (inputs.h2e, dot_inputs.h2e),
        (inputs.h1e_v_sr, dot_inputs.h1e_v_sr),
        (inputs.h1e_v_si, dot_inputs.h1e_v_si),
        (inputs.h1e_v_sir, dot_inputs.h1e_v_sir),
        (inputs.dm1, dot_inputs.dm1),
        (inputs.dm2, dot_inputs.dm2),
        (inputs.dm3, dot_inputs.dm3),
        (inputs.f3ca, dot_inputs.f3ca),
        (inputs.f3ac, dot_inputs.f3ac),
        (
            part(&blocks.aa, 0, blocks.aa.len()),
            part(&dot_blocks.aa, 0, dot_blocks.aa.len()),
        ),
        (
            part(&blocks.ca, 0, blocks.ca.len()),
            part(&dot_blocks.ca, 0, dot_blocks.ca.len()),
        ),
        (
            part(&blocks.va, 0, blocks.va.len()),
            part(&dot_blocks.va, 0, dot_blocks.va.len()),
        ),
        (
            part(&blocks.cv, 0, blocks.cv.len()),
            part(&dot_blocks.cv, 0, dot_blocks.cv.len()),
        ),
        (
            part(&blocks.vc, 0, blocks.vc.len()),
            part(&dot_blocks.vc, 0, dot_blocks.vc.len()),
        ),
    ];
    let mut at = 0;
    let mut runs = [(0, 0); 15];
    for (k, (x, d)) in from.iter().enumerate() {
        let len = x.len().min(lens[k]);
        runs[k] = (at, len);
        if len > 0 {
            let mut to = part_mut(held, at, len);
            let whole = Block::whole(&[len]);
            permute(gpu, 1.0, (x, &whole), 0.0, (&mut to, &whole))?;
            permute(gpu, t, (d, &whole), 1.0, (&mut to, &whole))?;
        }
        at += lens[k];
    }
    let held: &'h PartMut<'_, f64> = held;
    let get = |k: usize| part(held, runs[k].0, runs[k].1);
    Ok((
        EnergyInputs {
            h1e: get(0),
            h2e: get(1),
            h1e_v_sr: get(2),
            h1e_v_si: get(3),
            h1e_v_sir: get(4),
            dm1: get(5),
            dm2: get(6),
            dm3: get(7),
            f3ca: get(8),
            f3ac: get(9),
            delta: inputs.delta,
            e_core,
            e_virt,
        },
        MoBlocks {
            aa: get(10),
            ca: get(11),
            va: get(12),
            cv: get(13),
            vc: get(14),
        },
    ))
}

/// The step the line is taken at (the module's "Exact by degree"): the
/// power of two nearest a 64th of the smallest ‖x‖ / ‖ẋ‖ over the groups
/// the direction moves, B's alone when `b_only`, or none when it moves
/// none of them. Its squares are summed on the device into `work`'s head
/// and read through the host end.
#[track_caller]
fn line_step<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (dot_blocks, dot_inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    b_only: bool,
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<Option<f64>> {
    let (mut acc, _) = split_at_mut(work, 6);
    gpu.stream().zero(&mut acc)?;
    // [v][g]: v = 0 the point, 1 the direction; g = 0 B, 1 the integrals,
    // 2 the RDMs.
    let (bx, bd) = (whole_blocks(blocks), whole_blocks(dot_blocks));
    let (i, d) = (inputs, dot_inputs);
    let groups: [[&[Part<'_, f64>]; 3]; 2] = [
        [
            &bx,
            &[i.h1e, i.h2e, i.h1e_v_sr, i.h1e_v_si, i.h1e_v_sir],
            &[i.dm1, i.dm2, i.dm3, i.f3ca, i.f3ac],
        ],
        [
            &bd,
            &[d.h1e, d.h2e, d.h1e_v_sr, d.h1e_v_si, d.h1e_v_sir],
            &[d.dm1, d.dm2, d.dm3, d.f3ca, d.f3ac],
        ],
    ];
    for (v, gs) in groups.iter().enumerate() {
        for (g, xs) in gs.iter().enumerate() {
            for x in xs.iter().filter(|x| x.len() > 0) {
                let k = i32::try_from(x.len()).map_err(|_| {
                    Error::config(format!(
                        "nevpt2 SC Hessian-vector product: an input of {} is past the BLAS's \
                         32-bit dispatch",
                        x.len()
                    ))
                })?;
                let mut to = part_mut(&mut acc, 3 * v + g, 1);
                gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, x, 1, x, k, 1.0, &mut to, 1)?;
            }
        }
    }
    let end = crate::home(host, "nevpt2 SC Hessian-vector product's");
    let end = turn_read!(gpu.stream().download(end, &part(&acc, 0, 6))?)?;
    let mut sq = [0.0; 8];
    sq[..6].copy_from_slice(&end[..6]);
    *host = Some(end);
    let host_sq = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    sq[6] = host_sq(inputs.e_core) + host_sq(inputs.e_virt);
    sq[7] = host_sq(dot_inputs.e_core) + host_sq(dot_inputs.e_virt);
    let pairs = [
        (sq[0], sq[3]),
        (sq[1], sq[4]),
        (sq[2], sq[5]),
        (sq[6], sq[7]),
    ];
    let ratio = pairs[..if b_only { 1 } else { pairs.len() }]
        .iter()
        .filter(|(_, d)| *d > 0.0)
        .map(|&(x, d)| {
            let x = if x > 0.0 { x } else { 1.0 };
            (x / d).sqrt()
        })
        .fold(f64::INFINITY, f64::min);
    Ok(ratio
        .is_finite()
        .then(|| (ratio / 64.0).log2().round().exp2()))
}
