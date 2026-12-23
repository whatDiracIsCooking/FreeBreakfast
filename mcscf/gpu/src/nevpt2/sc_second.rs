//! Strongly contracted NEVPT2's third order, class by class: the second
//! derivative Ë of a class's bars along a line of the class walk's inputs,
//! x(s) with x′(0) = ẋ and x″(0) = ẍ, forward over forward over the reverse
//! pass of [`super::sc_adjoint`], one order past [`super::sc_hvp`], for the
//! cubic (`docs/nevpt2_cubic.md`, "The second line tangent"). One class's is
//! [`class_energy_second`], over [`second_scratch`]'s scratch, for Sijrs,
//! Sijr, Srsi, Srs and Sij.
//!
//! # The three terms
//!
//! A class's bars are B(x; m) = Σ_t P_t ∂N_t + Q_t ∂H_t + R_t ∂Δ_t, linear
//! in the finish's multipliers m = (P, Q, R) at the perturbers' reads F =
//! (N, H, Δ) ([`super::sc_hvp`], "The two terms"), so along the line
//!
//! ```text
//! Ë = B(x; m̈) + 2 ∂_ẋ B(x; ṁ) + ∂²_ẋẋ B(x; m) + ∂_ẍ B(x; m)
//! ```
//!
//! - **The multipliers' second tangent** m̈, analytic: the finish in its
//!   (N, d) form, d = N Δ + H, E = −N² / d, with no removable 1/N
//!   (`nevpt2.tex` eq. `finish`), its gradient P = −2N/d + N²Δ/d², Q =
//!   N²/d² and R = N³/d² carried as truncated Taylor series in s through
//!   products and 1/d, the reads' at (F, Ḟ, F̈); a one-function class's c_t
//!   = −1 / (Δ_t + η), η = ⟨X, Y⟩ / S, P_t = c_t, R_t = N_t c_t², a = Σ R_t
//!   / S and b = −2η a the same way. F̈ = ∂²_ẋẋ F + ∂_ẍ F, the reads'
//!   second tangent along the curve. One reverse pass at the base point
//!   takes m̈ onto every bar.
//! - **The bars at the multipliers' tangent**, 2 ∂_ẋ B(x; ṁ): the six
//!   shifted passes along ẋ at 2ṁ, by [`super::sc_hvp`]'s first-derivative
//!   weights.
//! - **The bars at fixed multipliers**, ∂²_ẋẋ B(x; m) + ∂_ẍ B(x; m): six
//!   shifted passes along ẋ at m by the even stencil
//!
//!   ```text
//!   Σ_k w_k [A(k s) + A(−k s) − 2 A(0)] / (k s)²,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//!   ```
//!
//!   its −2 A(0) folded into the base pass's seed, and six along ẍ at m by
//!   the first-derivative weights.
//!
//! # Exact by degree, not a difference
//!
//! At fixed multipliers the bars, N and H are polynomials of degree at most
//! six along a straight line, Δ linear ([`super::sc_hvp`], "Exact by
//! degree"), and the even stencil is exact through degree seven, the odd
//! one through six: each derivative is the derivative, not an
//! approximation, so it has no truncation and no generated reference. The
//! curve is never walked: its second tangent enters as the straight line
//! along ẍ, so nothing of degree past six is differenced. Each line's step
//! is [`super::sc_hvp`]'s, for rounding alone, ẋ's and ẍ's each its own.
//! The orbital energies are read by R alone, a constant ∂Δ/∂ε, so the
//! shifted passes leave R out, as [`super::sc_hvp`]'s do; m̈'s R is the base
//! pass's. The passes' reads give Ḟ (the odd stencil along ẋ), ∂²_ẋẋ F (the
//! even one, the same passes) and ∂_ẍ F (the odd one along ẍ).
//!
//! Twenty reverse passes a line: the base point's (its finish's reads, at
//! zero multipliers), six along ẋ at m, six along ẍ at m, six along ẋ at
//! 2ṁ and the base point's at m̈. A line with ẍ zero takes fourteen.
//!
//! # Empty perturbers
//!
//! A perturber the energy's guard drops (|N| ≤ 1e-14 at the point; a
//! one-function class has none) takes no multiplier, as the energy leaves
//! it: there is no ray's limit at third order, and a coordinate that
//! populates one is refused by the cubic (`docs/nevpt2_cubic.md`, "Where
//! there is no cubic"). [`class_energy_second`] reports each one's N̈ along
//! the line, its population, for its caller to read against
//! [`POPULATED`](super::sc_hvp::POPULATED) of a scale, as the Hessian's
//! does.
//!
//! # Sijrs
//!
//! Sijrs has no finish ([`super::sc_hvp`], "Sijrs"): its bars are 2 θ / D
//! on the slab and −g θ / D² on the orbital energies, polynomial in B at
//! fixed ε (degree at most four) and rational in D = ε_i + ε_j − ε_a − ε_b.
//! Along the line x = (B, ε) its Ë is the sum of
//!
//! - **along B at fixed ε**, ∂²_ḂḂ + ∂_B̈: six shifted reverse walks along
//!   Ḃ by the even stencil, its centre one walk at the base point, and six
//!   along B̈ by the odd one, exact by degree as above;
//! - **the mixed part**, 2 ∂_Ḃ ∂_ε̇: the first tangent along ε̇ at fixed B,
//!   analytic ([`super::sc_hvp`], "Sijrs"), at each of the six rungs along
//!   Ḃ at the odd stencil's coefficient twice, exact by degree in B;
//! - **along ε at fixed B**, ∂²_ε̇ε̇ + ∂_ε̈, analytic: one walk of the
//!   reverse's own permutes, gemms and `divide_t1` at the second tangents
//!   (1/D)″ = 2 Ḋ² / D³ − D̈ / D² and (1/D²)″ = 6 Ḋ² / D⁴ − 2 D̈ / D³, Ḋ and
//!   D̈ each applied by a scale per (i, a, b) and one per j. It gives the
//!   class's norm and energy.
//!
//! Twenty walks a line, fourteen when ẍ moves no B; the curve's walk holds
//! four slabs and both tangents' orbital energies, past the first
//! tangent's scratch, so [`second_scratch`] is its own for Sijrs.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use fb_core::error_handling::{Error, Result, Status};

use super::adjoint::{put, read};
use super::integrals::{Counts, ExtBlock, MoBlocks, slab, slab_adjoint};
use super::sc::{
    Batch, Class, ClassEnergy, EnergyInputs, NUMERICAL_ZERO, Plan, extent, fit, perturbers,
    slab_dims, walked,
};
use super::sc_adjoint::{EnergyBars, Report, Seed, fixed, fixed_into, reverse, sijrs_along};
use super::sc_hvp::{LINE, hvp_scratch, line_step, moved, shift, shifted_lens};
use crate::{OP_N, OP_T};

/// The second derivative of `class`'s bars at the state `inputs` over the MO
/// blocks `blocks` on gpu0 along the line whose first and second tangents
/// are `line`'s (each its blocks' and its inputs' tangents, δ's unread), the
/// module's three terms: Ë of every bar
/// [`class_energy_adjoint`](super::sc_adjoint::class_energy_adjoint) gives,
/// added onto `bars`, and of Λ's, added onto `lambda` (Λ's layout, the
/// frozen orbitals before the correlated frame). Its slabs are walked
/// `batch` of the batch axis at a time; `scratch` and `host` hold
/// [`second_scratch`]'s doubles for `class`. It returns the class's norm,
/// energy and amplitudes at `inputs`, as the forward's, and each empty
/// perturber's index in the amplitudes' order with its N̈ along the line
/// (the module's "Empty perturbers"; Sijrs's amplitudes and empty
/// perturbers are none). It synchronizes a few times a slab, twenty walks
/// a call, fourteen when ẍ is zero (for Sijrs, when ẍ moves no B).
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`second_scratch`]'s;
/// `Numerical` when a one-function class is one at some rung and not at
/// another (the step moved dm1's trace past its rounding); the reverse's
/// errors.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    matches!(class, Class::Sijrs | Class::Sijr | Class::Srsi | Class::Srs | Class::Sij),
    "the class is one of Sijrs, Sijr, Srsi, Srs and Sij"
)]
#[debug_requires(
    shaped(blocks, inputs, line.0) && shaped(blocks, inputs, line.1),
    "each tangent's fields and blocks are their inputs' lengths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_hvp's, the line in the direction's place"
)]
#[allow(
    clippy::type_complexity,
    reason = "the line's two tangents, each as class_energy_hvp's direction"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the reads and the multipliers, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
pub fn class_energy_second<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    line: (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        (&MoBlocks<D>, &EnergyInputs<'_>),
    ),
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergy, Vec<(usize, f64)>)> {
    if !walked(class, counts) {
        return Ok((ClassEnergy::none(), Vec::new()));
    }
    let shifted_len: usize = shifted_lens(counts).iter().sum();
    let host_len = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < shifted_len + 8 || host_len < 8 {
        return Err(Error::config(format!(
            "nevpt2 {class:?} second line tangent: its scratch is {} doubles and its host end \
             {host_len}, under the {} and 8 it takes before the reverse's",
            scratch.len(),
            shifted_len + 8
        )));
    }
    let (first, second) = line;
    let sijrs = class == Class::Sijrs;
    let (s1, s2) = {
        let (_, mut work) = split_at_mut(scratch, shifted_len);
        (
            line_step(gpu, (blocks, inputs), first, sijrs, host, &mut work)?,
            line_step(gpu, (blocks, inputs), second, sijrs, host, &mut work)?,
        )
    };
    if sijrs {
        let energy = sijrs_second(
            gpu,
            counts,
            (blocks, inputs),
            line,
            (batch, s1, s2),
            bars,
            (lambda, frozen),
            host,
            scratch,
        )?;
        return Ok((energy, Vec::new()));
    }

    // The base point's reads, at zero multipliers.
    let none = Seed::Fixed {
        p: &[],
        q: &[],
        r: &[],
        eta: (0.0, 0.0),
    };
    let base = {
        let (_, mut work) = split_at_mut(scratch, shifted_len);
        fixed(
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
        )?
    };
    let count = base.norm.len();
    let zero = || Report {
        norm: vec![0.0; count],
        h: vec![0.0; count],
        delta: vec![0.0; count],
        eta: base.eta.map(|_| (0.0, 0.0)),
    };
    let at = multipliers(&base, &zero(), &zero());

    // Along ẋ at m by the even stencil, which gives Ḟ and ∂²F too; along ẍ
    // at m by the odd one, which gives ∂_ẍ F.
    let (mut dot, mut ddot) = (zero(), zero());
    let mut centre = 0.0;
    if let Some(s) = s1 {
        let reads = walk(
            gpu,
            class,
            counts,
            (blocks, inputs),
            first,
            (batch, s, Stencil::Even),
            &at[0],
            bars,
            (&mut *lambda, frozen),
            host,
            scratch,
        )?;
        combine(class, &base, &reads, s, Stencil::Odd, &mut dot)?;
        combine(class, &base, &reads, s, Stencil::Even, &mut ddot)?;
        centre = Stencil::centre(s);
    }
    if let Some(s) = s2 {
        let reads = walk(
            gpu,
            class,
            counts,
            (blocks, inputs),
            second,
            (batch, s, Stencil::Odd),
            &at[0],
            bars,
            (&mut *lambda, frozen),
            host,
            scratch,
        )?;
        combine(class, &base, &reads, s, Stencil::Odd, &mut ddot)?;
    }

    // The multipliers' tangent and second tangent along the curve.
    let jet = multipliers(&base, &dot, &ddot);
    if let Some(s) = s1 {
        let twice = jet[1].scaled(2.0);
        walk(
            gpu,
            class,
            counts,
            (blocks, inputs),
            first,
            (batch, s, Stencil::Odd),
            &twice,
            bars,
            (&mut *lambda, frozen),
            host,
            scratch,
        )?;
    }
    let mut seed = jet[2].clone();
    seed.add(&at[0], centre);
    {
        let (_, mut work) = split_at_mut(scratch, shifted_len);
        fixed(
            gpu,
            class,
            counts,
            blocks,
            inputs,
            batch,
            Seed::Fixed {
                p: &seed.p,
                q: &seed.q,
                r: &seed.r,
                eta: seed.eta,
            },
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?;
    }
    let empty = (0..count)
        .filter(|&t| guarded(&base, t))
        .map(|t| (t, ddot.norm[t]))
        .collect();
    Ok((energy(&base), empty))
}

/// Whether `along`'s fields and blocks are each `inputs`' and `blocks'`
/// length.
fn shaped(
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    (dot_blocks, dot): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
) -> bool {
    dot.e_core.len() == inputs.e_core.len()
        && dot.e_virt.len() == inputs.e_virt.len()
        && dot.h1e.len() == inputs.h1e.len()
        && dot.h2e.len() == inputs.h2e.len()
        && dot.h1e_v_sr.len() == inputs.h1e_v_sr.len()
        && dot.h1e_v_si.len() == inputs.h1e_v_si.len()
        && dot.h1e_v_sir.len() == inputs.h1e_v_sir.len()
        && dot.dm1.len() == inputs.dm1.len()
        && dot.dm2.len() == inputs.dm2.len()
        && dot.dm3.len() == inputs.dm3.len()
        && dot.f3ca.len() == inputs.f3ca.len()
        && dot.f3ac.len() == inputs.f3ac.len()
        && dot_blocks.aa.len() == blocks.aa.len()
        && dot_blocks.ca.len() == blocks.ca.len()
        && dot_blocks.va.len() == blocks.va.len()
        && dot_blocks.cv.len() == blocks.cv.len()
        && dot_blocks.vc.len() == blocks.vc.len()
}

/// Whether perturber `t` is one the energy's guard drops: |N| ≤ 1e-14,
/// never a one-function class's.
fn guarded(base: &Report, t: usize) -> bool {
    base.eta.is_none() && base.norm[t].abs() <= NUMERICAL_ZERO
}

/// Which of [`LINE`]'s stencils a walk's coefficients are: the first
/// derivative's, `±w_k / 2ks`, or the second's, `w_k / (ks)²` on both
/// signs, its centre −2 Σ_k w_k / (ks)² the caller's.
#[derive(Clone, Copy)]
enum Stencil {
    Odd,
    Even,
}

impl Stencil {
    fn coefficient(self, sign: f64, k: f64, w: f64, s: f64) -> f64 {
        match self {
            Stencil::Odd => sign * w / (2.0 * k * s),
            Stencil::Even => w / (k * s).powi(2),
        }
    }

    /// The even stencil's coefficient on A(0) at the step `s`.
    fn centre(s: f64) -> f64 {
        LINE.iter().map(|(k, w)| -2.0 * w / (k * s).powi(2)).sum()
    }
}

/// The finish's multipliers or a derivative of them, in the amplitudes'
/// order, and a one-function class's block coefficients (a, b).
#[derive(Clone)]
struct Multipliers {
    p: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    eta: (f64, f64),
}

impl Multipliers {
    /// `self` times `c`.
    fn scaled(&self, c: f64) -> Multipliers {
        let mut out = self.clone();
        out.p
            .iter_mut()
            .chain(&mut out.q)
            .chain(&mut out.r)
            .for_each(|x| *x *= c);
        out.eta = (c * self.eta.0, c * self.eta.1);
        out
    }

    /// `self += c other`, R left as it is: the shifted passes' constant.
    fn add(&mut self, other: &Multipliers, c: f64) {
        for (to, from) in [(&mut self.p, &other.p), (&mut self.q, &other.q)] {
            for (x, y) in to.iter_mut().zip(from) {
                *x += c * y;
            }
        }
        self.eta.0 += c * other.eta.0;
        self.eta.1 += c * other.eta.1;
    }
}

/// A truncated Taylor series in s, (f, f′, f″) at s = 0.
type Jet = [f64; 3];

fn mul(a: Jet, b: Jet) -> Jet {
    [
        a[0] * b[0],
        a[1] * b[0] + a[0] * b[1],
        a[2] * b[0] + 2.0 * a[1] * b[1] + a[0] * b[2],
    ]
}

fn inv(a: Jet) -> Jet {
    let u = 1.0 / a[0];
    [
        u,
        -a[1] * u * u,
        2.0 * a[1] * a[1] * u * u * u - a[2] * u * u,
    ]
}

fn lin(a: Jet, ca: f64, b: Jet, cb: f64) -> Jet {
    [0, 1, 2].map(|k| ca * a[k] + cb * b[k])
}

/// The reads' row `k`: N's, H's or Δ's.
fn row(r: &Report, k: usize) -> &[f64] {
    match k {
        0 => &r.norm,
        1 => &r.h,
        _ => &r.delta,
    }
}

/// The finish's multipliers at the reads `base` and their first and second
/// tangents, the reads' being `dot` and `ddot` (the module's "The three
/// terms"): zero on a guarded perturber.
#[allow(
    clippy::disallowed_macros,
    reason = "the multipliers, a double a perturber, as the reverse's own finish"
)]
fn multipliers(base: &Report, dot: &Report, ddot: &Report) -> [Multipliers; 3] {
    let count = base.norm.len();
    let mut out: [Multipliers; 3] = std::array::from_fn(|_| Multipliers {
        p: vec![0.0; count],
        q: vec![0.0; count],
        r: vec![0.0; count],
        eta: (0.0, 0.0),
    });
    let jet = |k: usize, t: usize| -> Jet { [base, dot, ddot].map(|r| row(r, k)[t]) };
    let (norm, h, delta) = (0, 1, 2);
    let put = |out: &mut [Multipliers; 3], t: usize, p: Jet, q: Jet, r: Jet| {
        for (k, m) in out.iter_mut().enumerate() {
            m.p[t] = p[k];
            m.q[t] = q[k];
            m.r[t] = r[k];
        }
    };
    if let (Some(xy), Some(xy1), Some(xy2)) = (base.eta, dot.eta, ddot.eta) {
        let s = [xy.1, xy1.1, xy2.1];
        let eta = mul([xy.0, xy1.0, xy2.0], inv(s));
        let mut eta_bar = [0.0; 3];
        for t in 0..count {
            let c = inv(lin(jet(delta, t), 1.0, eta, 1.0)).map(|x| -x);
            let r = mul(jet(norm, t), mul(c, c));
            eta_bar = lin(eta_bar, 1.0, r, 1.0);
            put(&mut out, t, c, [0.0; 3], r);
        }
        let a = mul(eta_bar, inv(s));
        let b = mul(eta, a).map(|x| -2.0 * x);
        for (k, m) in out.iter_mut().enumerate() {
            m.eta = (a[k], b[k]);
        }
        return out;
    }
    for t in (0..count).filter(|&t| !guarded(base, t)) {
        let (n, d) = (jet(norm, t), jet(delta, t));
        let u = inv(lin(mul(n, d), 1.0, jet(h, t), 1.0));
        let (n2, u2) = (mul(n, n), mul(u, u));
        let p = lin(mul(n, u), -2.0, mul(mul(n2, d), u2), 1.0);
        put(&mut out, t, p, mul(n2, u2), mul(mul(n2, n), u2));
    }
    out
}

/// The class's norm, energy and amplitudes at the reads `base`, as the
/// forward's finish.
#[allow(
    clippy::disallowed_macros,
    reason = "the amplitudes, a double a perturber, as the forward's"
)]
fn energy(base: &Report) -> ClassEnergy {
    let count = base.norm.len();
    let mut out = ClassEnergy {
        norm: base.norm.iter().sum(),
        energy: 0.0,
        amplitudes: vec![0.0; count],
    };
    if let Some((xy, s)) = base.eta {
        let eta = xy / s;
        for t in 0..count {
            let c = -1.0 / (base.delta[t] + eta);
            out.energy += base.norm[t] * c;
            out.amplitudes[t] = c;
        }
        return out;
    }
    for t in (0..count).filter(|&t| !guarded(base, t)) {
        let (n, d) = (base.norm[t], base.norm[t] * base.delta[t] + base.h[t]);
        out.energy -= n * n / d;
        out.amplitudes[t] = -n / d;
    }
    out
}

/// The six shifted passes along `along` at the step `s`, each at its
/// rung's `stencil` coefficient times `m`'s P, Q and (a, b), R left out
/// (the module's "Exact by degree"); each rung's reads, in [`LINE`]'s order,
/// + then −.
#[allow(
    clippy::too_many_arguments,
    reason = "the reverse's, the line and the multipliers"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "six reads and the rung's multipliers, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
fn walk<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: (&MoBlocks<D>, &EnergyInputs<'_>),
    (batch, s, stencil): (Batch, f64, Stencil),
    m: &Multipliers,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<Report>> {
    let count = perturbers(class, counts);
    let lens = shifted_lens(counts);
    let shifted_len: usize = lens.iter().sum();
    let (mut held, mut work) = split_at_mut(scratch, shifted_len);
    let along = [(along, 1.0)];
    let mut reads = Vec::with_capacity(2 * LINE.len());
    for (k, w) in LINE {
        for sign in [1.0, -1.0] {
            let t = sign * k * s;
            let c = stencil.coefficient(sign, k, w, s);
            let p: Vec<f64> = m.p.iter().map(|x| c * x).collect();
            let q: Vec<f64> = m.q.iter().map(|x| c * x).collect();
            let seed = Seed::Fixed {
                p: &p,
                q: &q,
                r: &[],
                eta: (c * m.eta.0, c * m.eta.1),
            };
            let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
            let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
            let shifted = scope!(trace, "rung shift");
            let (at_inputs, at_blocks) = shift(
                gpu,
                &lens,
                (blocks, inputs),
                &along,
                t,
                &mut held,
                (&e_core, &e_virt),
            )?;
            drop(shifted);
            let _walk = scope!(trace, "rung walk");
            let mut read = Report {
                norm: vec![0.0; count],
                h: vec![0.0; count],
                delta: vec![0.0; count],
                eta: None,
            };
            read.eta = fixed_into(
                gpu,
                class,
                counts,
                &at_blocks,
                (
                    &at_inputs,
                    [&mut read.norm[..], &mut read.h[..], &mut read.delta[..]],
                ),
                batch,
                seed,
                bars,
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?;
            reads.push(read);
        }
    }
    Ok(reads)
}

/// `out += ` the derivative `stencil` takes of the reads over the rungs
/// `reads` at the step `s`, the even one with its centre at `base`.
///
/// # Errors
/// `Numerical` when a rung read another count of perturbers than `base`,
/// or as one function where `base` did not, or the other way.
fn combine(
    class: Class,
    base: &Report,
    reads: &[Report],
    s: f64,
    stencil: Stencil,
    out: &mut Report,
) -> Result<()> {
    let centre: f64 = match stencil {
        Stencil::Odd => 0.0,
        Stencil::Even => Stencil::centre(s),
    };
    let mut add = |c: f64, from: &Report| {
        let (n, h, d) = (row(from, 0), row(from, 1), row(from, 2));
        for (to, x) in [(&mut out.norm, n), (&mut out.h, h), (&mut out.delta, d)] {
            for (a, b) in to.iter_mut().zip(x) {
                *a += c * b;
            }
        }
        if let (Some(o), Some(x)) = (out.eta.as_mut(), from.eta) {
            o.0 += c * x.0;
            o.1 += c * x.1;
        }
    };
    add(centre, base);
    for ((k, w), pair) in LINE.iter().zip(reads.chunks(2)) {
        for (sign, read) in [1.0, -1.0].into_iter().zip(pair) {
            if read.norm.len() != base.norm.len() || read.eta.is_some() != base.eta.is_some() {
                return Err(Error::numerical(format!(
                    "nevpt2 {class:?} second line tangent: the walk at the rung {:e} read {} \
                     perturbers{} where the base point read {}{}",
                    sign * k * s,
                    read.norm.len(),
                    if read.eta.is_some() {
                        " as one function"
                    } else {
                        ""
                    },
                    base.norm.len(),
                    if base.eta.is_some() {
                        " as one function"
                    } else {
                        ""
                    },
                )));
            }
            add(stencil.coefficient(sign, *k, *w, s), read);
        }
    }
    Ok(())
}

/// The `(device, pinned)` doubles of scratch [`class_energy_second`]
/// takes for `class` over `counts` at `batch`: [`hvp_scratch`]'s, but for
/// Sijrs the shifted inputs beside the largest of its reverse's, its
/// tangent along the orbital energies' and its curve's along them (the
/// module's "Sijrs"), the last with both tangents' orbital energies beside
/// the walk.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
/// use fb_mcscf::nevpt2::sc_hvp::hvp_scratch;
/// use fb_mcscf::nevpt2::sc_second::second_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (hvp, _) = hvp_scratch(Class::Sijrs, &counts, Batch::Budget).unwrap();
/// let (second, pinned) = second_scratch(Class::Sijrs, &counts, Batch::Budget).unwrap();
/// assert!(second > hvp && pinned >= 8);
/// assert_eq!(
///     second_scratch(Class::Sijr, &counts, Batch::Budget).unwrap(),
///     hvp_scratch(Class::Sijr, &counts, Batch::Budget).unwrap(),
/// );
/// ```
///
/// # Errors
/// [`hvp_scratch`]'s.
pub fn second_scratch(class: Class, counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    let (device, pinned) = hvp_scratch(class, counts, batch)?;
    if class != Class::Sijrs {
        return Ok((device, pinned));
    }
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    let curve = sijrs_plan(counts, width)?;
    let shifted: usize = shifted_lens(counts).iter().sum();
    Ok((device.max(shifted + curve.device), pinned.max(curve.pinned)))
}

/// [`class_energy_second`] of Sijrs (the module's "Sijrs"), the steps
/// along ẋ's and ẍ's B `s1` and `s2`, none for a tangent that moves no B:
/// along ẋ six shifted reverse walks by the even stencil, its centre a
/// walk at the base point, and at each the tangent along ε̇ at the odd
/// stencil's twice; along ẍ six by the odd stencil; then the curve along
/// the orbital energies, analytic, which gives the class's norm and
/// energy.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_second's, the two steps in the scratch's place"
)]
#[allow(
    clippy::type_complexity,
    reason = "the line's two tangents, as class_energy_second's"
)]
#[track_caller]
fn sijrs_second<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (first, second): (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        (&MoBlocks<D>, &EnergyInputs<'_>),
    ),
    (batch, s1, s2): (Batch, Option<f64>, Option<f64>),
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let lens = shifted_lens(counts);
    let shifted_len: usize = lens.iter().sum();
    let (mut held, mut work) = split_at_mut(scratch, shifted_len);
    let (e_core, e_virt) = (inputs.e_core, inputs.e_virt);
    let rungs = |s: Option<f64>| {
        s.into_iter().flat_map(|s| {
            LINE.into_iter()
                .flat_map(move |(k, w)| [1.0, -1.0].map(|sign| (s, sign, k, w)))
        })
    };
    for (s, sign, k, w) in rungs(s1) {
        let (at_inputs, at_blocks) = shift(
            gpu,
            &lens,
            (blocks, inputs),
            &[(first, 1.0)],
            sign * k * s,
            &mut held,
            (e_core, e_virt),
        )?;
        let seed = Seed::Own {
            weight: Stencil::Even.coefficient(sign, k, w, s),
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
            &mut work,
        )?;
        let c = 2.0 * Stencil::Odd.coefficient(sign, k, w, s);
        let scaled = |e: &[f64]| -> Vec<f64> { e.iter().map(|x| c * x).collect() };
        let (core_dot, virt_dot) = (scaled(first.1.e_core), scaled(first.1.e_virt));
        sijrs_along(
            gpu,
            counts,
            &at_blocks,
            &at_inputs,
            batch,
            (&core_dot, &virt_dot),
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?;
    }
    if let Some(s) = s1 {
        reverse(
            gpu,
            Class::Sijrs,
            counts,
            blocks,
            inputs,
            batch,
            Seed::Own {
                weight: Stencil::centre(s),
                a: &[],
            },
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?;
    }
    for (s, sign, k, w) in rungs(s2) {
        let (at_inputs, at_blocks) = shift(
            gpu,
            &lens,
            (blocks, inputs),
            &[(second, 1.0)],
            sign * k * s,
            &mut held,
            (e_core, e_virt),
        )?;
        let seed = Seed::Own {
            weight: Stencil::Odd.coefficient(sign, k, w, s),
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
            &mut work,
        )?;
    }
    sijrs_curve(
        gpu,
        counts,
        (blocks, inputs),
        (
            (first.1.e_core, first.1.e_virt),
            (second.1.e_core, second.1.e_virt),
        ),
        batch,
        bars,
        (lambda, frozen),
        host,
        &mut work,
    )
}

/// Sijrs's walk at a batch of `width` for [`sijrs_curve`]: four slabs, D's
/// rows w = ε_a + ε_b − ε_i and each tangent's ẇ, ε, ε̇ and ε̈ of the
/// core, the norm and energy, ones and the orbital energies' partial sums
/// and bars on the device; the host end the largest upload or read.
fn sijrs_plan(counts: &Counts, width: usize) -> Result<Plan> {
    let (nc, nv) = (counts.core, counts.virt);
    let extent = extent(Class::Sijrs, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if !walked(Class::Sijrs, counts) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let len: usize = slab_dims(ExtBlock::Sijrs, counts, step).iter().product();
    let run = nc * step * nv;
    let rows = nc * nv * nv;
    Ok(Plan {
        step,
        device: 4 * len + 3 * (rows + nc) + 2 + 2 * run + nc * step + nc + nv,
        pinned: rows.max(run).max(nc + nv).max(2),
    })
}

/// The second derivative of Sijrs's bars at the state `inputs` along the
/// curve of the orbital energies ε + s ε̇ + s²/2 ε̈ at fixed B, `along`'s
/// ((ε̇_core, ε̇_virt), (ε̈_core, ε̈_virt)), added onto `bars` and Λ, and
/// Sijrs's norm and energy at `inputs`. Analytic, the bars being rational
/// in D (the module's "Sijrs"): with T = θ / D, A = Ḋ² T / D and C = D̈ T,
/// the slab's bar 2 θ (1/D)″ is −2 (C − 2A) / D onto Λ and the orbital
/// energies' g θ (1/D²)″ is −2 g ⊙ (C − 3A) / D², each Ḋ and D̈ by a scale
/// per (i, a, b) and one per j and each 1/D by `divide_t1`. `scratch` and
/// `host` hold [`sijrs_plan`]'s doubles at the batch.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under the walk's, or an extent
/// past the BLAS's 32-bit dispatch; a slab's, a contraction's, a copy's or
/// a divide's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[allow(
    clippy::too_many_arguments,
    reason = "sijrs_along's, both tangents in the direction's place"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one slab's forward, its two tangents, its bar and the orbital energies' sums, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the curve's two tangents of the core and the virtual orbital energies"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the orbital energies' rows and bars on the host, as the reverse's own Sijrs"
)]
#[track_caller]
fn sijrs_curve<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: ((&[f64], &[f64]), (&[f64], &[f64])),
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let class = Class::Sijrs;
    if !walked(class, counts) {
        return Ok(ClassEnergy::none());
    }
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            sijrs_plan(counts, w)
        })?,
    };
    let plan = sijrs_plan(counts, width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 Sijrs second tangent along the orbital energies: its scratch is {} doubles \
             and its host end {host_len}, under the {} and {} it takes",
            scratch.len(),
            plan.device,
            plan.pinned
        )));
    }
    let int = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 Sijrs second tangent: {what} of {extent} is past the BLAS's 32-bit \
                 dispatch"
            ))
        })
    };
    let (step, (nc, nv)) = (plan.step, (counts.core, counts.virt));
    let (len, run, rows) = (step * nv * nc * nv, nc * step * nv, nc * nv * nv);
    let (mut g, mut rest) = split_at_mut(scratch, len);
    let (mut gl, mut rest) = split_at_mut(&mut rest, len);
    let (mut bar, mut rest) = split_at_mut(&mut rest, len);
    let (mut x, mut rest) = split_at_mut(&mut rest, len);
    let (mut w, mut rest) = split_at_mut(&mut rest, rows);
    let (mut w1, mut rest) = split_at_mut(&mut rest, rows);
    let (mut w2, mut rest) = split_at_mut(&mut rest, rows);
    let (mut eps, mut rest) = split_at_mut(&mut rest, nc);
    let (mut e1, mut rest) = split_at_mut(&mut rest, nc);
    let (mut e2, mut rest) = split_at_mut(&mut rest, nc);
    let (mut acc, mut rest) = split_at_mut(&mut rest, 2);
    let (mut ones, mut rest) = split_at_mut(&mut rest, run);
    let (mut sum_b, mut rest) = split_at_mut(&mut rest, run);
    let (mut sum_ab, mut e_bar) = split_at_mut(&mut rest, nc * step);
    let mut e_bar = part_mut(&mut e_bar, 0, nc + nv);
    // w = ε_a + ε_b − ε_i, laid [i][a][b], and its tangents the same way.
    let rows_of = |core: &[f64], virt: &[f64]| -> Vec<f64> {
        core.iter()
            .flat_map(|&ei| {
                virt.iter()
                    .flat_map(move |&ea| virt.iter().map(move |&eb| ea + eb - ei))
            })
            .collect()
    };
    let ((core1, virt1), (core2, virt2)) = along;
    for (dst, values) in [
        (&mut w, rows_of(inputs.e_core, inputs.e_virt)),
        (&mut w1, rows_of(core1, virt1)),
        (&mut w2, rows_of(core2, virt2)),
        (&mut eps, inputs.e_core.to_vec()),
        (&mut e1, core1.to_vec()),
        (&mut e2, core2.to_vec()),
        (&mut ones, vec![1.0; run]),
    ] {
        put(gpu, host, dst, values.into_iter())?;
    }
    gpu.stream().zero(&mut acc)?;
    gpu.stream().zero(&mut e_bar)?;
    let nc32 = int("n_core", nc)?;
    let mut b0 = 0;
    while b0 < nc {
        let b1 = (b0 + step).min(nc);
        let nb = b1 - b0;
        let len = nb * nv * nc * nv;
        let (k, r) = (int("a slab", len)?, nb * nv * nv);
        let r32 = int("a slab's row", r)?;
        let (mut g, mut gl, mut bar, mut x) = (
            part_mut(&mut g, 0, len),
            part_mut(&mut gl, 0, len),
            part_mut(&mut bar, 0, len),
            part_mut(&mut x, 0, len),
        );
        let laid = Block::whole(&[nc, nb, nv, nv]);
        let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
        let back = laid.permuted(&[1, 2, 0, 3]);
        let raw = Block::whole(&[nb, nv, nc, nv]);
        let eps_vir = part(&w, b0 * nv * nv, r);
        let eps_occ = part(&eps, 0, nc);
        // The forward's θ and T = θ / D, the reverse's Sijrs.
        slab(
            gpu,
            counts,
            blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &mut g,
            &mut part_mut(&mut x, 0, 0),
        )?;
        permute(gpu, 1.0, (&g, &from), 0.0, (&mut gl, &laid))?;
        permute(gpu, 2.0, (&gl, &laid), 0.0, (&mut g, &laid))?;
        permute(
            gpu,
            -1.0,
            (&gl, &laid.permuted(&[0, 1, 3, 2])),
            1.0,
            (&mut g, &laid),
        )?;
        let mut norm = part_mut(&mut acc, 0, 1);
        gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gl, 1, &g, k, 1.0, &mut norm, 1)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        let mut energy = part_mut(&mut acc, 1, 1);
        gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gl, 1, &g, k, 1.0, &mut energy, 1)?;
        // `out = Ḋ ⊙ src`, Ḋ = ε̇_j − ẇ[i, a, b] laid [j][i][a][b] from the
        // tangent's rows `wd` and core `ed`: ẇ's slab over every j into
        // `bar`, then the two scales.
        let tangent = |src: &PartMut<'_, f64>,
                       (wd, ed): (&PartMut<'_, f64>, &PartMut<'_, f64>),
                       bar: &mut PartMut<'_, f64>,
                       out: &mut PartMut<'_, f64>|
         -> Status {
            let row = part(wd, b0 * nv * nv, r);
            gpu.gemm(
                OP_N,
                OP_N,
                r32,
                nc32,
                1,
                1.0,
                &row,
                r32,
                &part(&ones, 0, nc),
                1,
                0.0,
                bar,
                r32,
            )?;
            gpu.gemm_strided_batched(
                OP_N, OP_N, 1, 1, 1, -1.0, src, 1, 1, &*bar, 1, 1, 0.0, out, 1, 1, k,
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                r32,
                1,
                1,
                1.0,
                src,
                r32,
                i64::from(r32),
                &part(ed, 0, nc),
                1,
                1,
                1.0,
                out,
                r32,
                i64::from(r32),
                nc32,
            )
        };
        // Ḋ T into gl, C = D̈ T into x, Ḋ² T into g and A = Ḋ² T / D.
        tangent(&g, (&w1, &e1), &mut bar, &mut gl)?;
        tangent(&g, (&w2, &e2), &mut bar, &mut x)?;
        tangent(&gl, (&w1, &e1), &mut bar, &mut g)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        // The slab's bar −2 (C − 2A) / D, onto Λ.
        permute(gpu, -2.0, (&g, &laid), 1.0, (&mut x, &laid))?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut x)?;
        permute(gpu, -2.0, (&x, &back), 0.0, (&mut bar, &raw))?;
        slab_adjoint(
            gpu,
            counts,
            blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &bar,
            (&mut *lambda, frozen),
            &mut part_mut(&mut sum_ab, 0, 0),
        )?;
        // The orbital energies' −2 g ⊙ (C − 3A) / D², g built again and
        // laid.
        divide_t1(gpu, &eps_occ, &eps_vir, &mut x)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
        permute(gpu, -1.0, (&g, &laid), 1.0, (&mut x, &laid))?;
        slab(
            gpu,
            counts,
            blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &mut g,
            &mut part_mut(&mut bar, 0, 0),
        )?;
        permute(gpu, 1.0, (&g, &from), 0.0, (&mut bar, &laid))?;
        gpu.gemm_strided_batched(
            OP_N, OP_N, 1, 1, 1, -2.0, &bar, 1, 1, &x, 1, 1, 0.0, &mut gl, 1, 1, k,
        )?;
        onto_energies(
            gpu,
            (nc, nv),
            (b0, nb),
            &gl,
            &part(&ones, 0, run),
            (&mut sum_b, &mut sum_ab),
            &mut e_bar,
        )?;
        b0 = b1;
    }
    let sums = read(gpu, host, &part(&acc, 0, 2))?;
    let e = read(gpu, host, &e_bar)?;
    for (to, v) in bars.e_core.iter_mut().zip(&e[..nc]) {
        *to += v;
    }
    for (to, v) in bars.e_virt.iter_mut().zip(&e[nc..]) {
        *to += v;
    }
    Ok(ClassEnergy {
        norm: sums[0],
        energy: sums[1],
        amplitudes: Vec::new(),
    })
}

/// `p`, one slab's share of a ∂E/∂D laid `[j][i][a][b]` over the core
/// batch `b0..b0 + nb`, summed onto the orbital energies' bars `e_bar`
/// (core, then virtual) through the partial sums `sums` by gemms against
/// `one`, at least `n_core × nb × n_virt` ones: `+` onto ε_a and ε_b, `−`
/// onto ε_i and ε_j, as the reverse's own Sijrs.
#[track_caller]
fn onto_energies(
    gpu: &GpuResources,
    (nc, nv): (usize, usize),
    (b0, nb): (usize, usize),
    p: &impl DeviceSlice<f64>,
    one: &impl DeviceSlice<f64>,
    (sum_b, sum_ab): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    e_bar: &mut PartMut<'_, f64>,
) -> Status {
    let int = |extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 Sijrs second tangent: a sum of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (nc32, nb32, nv32) = (int(nc)?, int(nb)?, int(nv)?);
    let (cbv, cb) = (int(nc * nb * nv)?, int(nc * nb)?);
    let (mut core_bar, mut virt_bar) = split_at_mut(e_bar, nc);
    // ε_b += Σ_{j,i,a} P; S[j, i, a] = Σ_b P; ε_a += Σ_{j,i} S.
    gpu.gemm(
        OP_N,
        OP_N,
        nv32,
        1,
        cbv,
        1.0,
        p,
        nv32,
        one,
        cbv,
        1.0,
        &mut virt_bar,
        nv32,
    )?;
    let mut sb = part_mut(sum_b, 0, nc * nb * nv);
    gpu.gemm(
        OP_T, OP_N, cbv, 1, nv32, 1.0, p, nv32, one, nv32, 0.0, &mut sb, cbv,
    )?;
    let sb = part(&sb, 0, nc * nb * nv);
    gpu.gemm(
        OP_N,
        OP_N,
        nv32,
        1,
        cb,
        1.0,
        &sb,
        nv32,
        one,
        cb,
        1.0,
        &mut virt_bar,
        nv32,
    )?;
    // U[j, i] = Σ_a S; ε_i −= Σ_j U, ε_j −= Σ_i U.
    let mut u = part_mut(sum_ab, 0, nc * nb);
    gpu.gemm(
        OP_T, OP_N, cb, 1, nv32, 1.0, &sb, nv32, one, nv32, 0.0, &mut u, cb,
    )?;
    let u = part(&u, 0, nc * nb);
    let mut ci = part_mut(&mut core_bar, b0, nb);
    gpu.gemm(
        OP_N, OP_N, nb32, 1, nc32, -1.0, &u, nb32, one, nc32, 1.0, &mut ci, nb32,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        nc32,
        1,
        nb32,
        -1.0,
        &u,
        nb32,
        one,
        nb32,
        1.0,
        &mut core_bar,
        nc32,
    )?;
    Ok(())
}
