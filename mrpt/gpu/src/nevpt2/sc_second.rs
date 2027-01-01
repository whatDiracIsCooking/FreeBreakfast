//! Computes strongly contracted NEVPT2's third order, class by class, for
//! the cubic (`docs/nevpt2_cubic.md`, "The second line tangent").
//!
//! It is the second derivative Ë of a class's bars along a line of the
//! class walk's inputs, x(s) with x′(0) = ẋ and x″(0) = ẍ, forward over
//! forward over the reverse pass of [`super::sc_adjoint`], one order past
//! [`super::sc_hvp`], for the cubic (`docs/nevpt2_cubic.md`, "The second
//! line tangent"). One class's is [`class_energy_second`], over
//! [`second_scratch`]'s scratch, for every class.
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
//! approximation, so it has no truncation and no generated reference. Sr's,
//! Si's and Sir's n⁶ intermediates are such blocks, each Dyall block and
//! metric linear in the RDMs and in `f3ca` and `f3ac` times at most one of
//! `h1e` and `h2e`: each shifted pass builds them from its own inputs and
//! sweeps their bars back at its rung's multipliers, so the Dyall sweep's
//! second tangent, along ẋ twice and along ẍ, is in the same passes. The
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

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, split_at_mut,
};
use fb_core_gpu::scope;

use super::sc::{ClassEnergy, NUMERICAL_ZERO, perturbers, walked};
use super::sc_adjoint::{Report, Seed, fixed, fixed_into, takes_one_function};
use super::sc_hvp::{LINE, hvp_scratch, line_step, moved, shift, shifted_lens};
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};

mod sijrs;

use sijrs::{sijrs_plan, sijrs_second};

/// Builds the second derivative of the bars of `class` at the state
/// `inputs` over the MO blocks `blocks` on gpu0, along the line whose
/// first and second tangents are `line`'s.
///
/// Each tangent is its blocks' and its inputs' (δ's unread). They are the
/// module's three terms: Ë of every bar
/// [`class_energy_adjoint`](super::sc_adjoint::class_energy_adjoint)
/// gives, added onto `bars`, and of Λ's, added onto `lambda` (Λ's layout,
/// the frozen orbitals before the correlated frame). Its slabs are walked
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
    shaped(blocks, inputs, line.0.0, line.0.1) && shaped(blocks, inputs, line.1.0, line.1.1),
    "each tangent's fields and blocks are their inputs' lengths"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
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
    let host_len = host.as_ref().map_or(0, HostSlice::len);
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
    let curve = Curve {
        first: Along {
            blocks: first.0,
            inputs: first.1,
        },
        second: Along {
            blocks: second.0,
            inputs: second.1,
        },
        s1,
        s2,
    };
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
    if sijrs {
        let energy = sijrs_second(&mut pass, &curve, scratch)?;
        return Ok((energy, Vec::new()));
    }

    // The base point's reads, at zero multipliers.
    let none = Seed::Fixed {
        p: &[],
        q: &[],
        r: &[],
        eta: (0.0, 0.0),
        one: None,
    };
    let base = pass.fixed(none, scratch)?;
    let at = multipliers(&base, &unread(&base), &unread(&base));
    let tangents = pass.reads(&curve, &base, &at[0], scratch)?;
    pass.at_tangents(&curve, &base, &at[0], &tangents, scratch)?;
    let empty = (0..base.norm.len())
        .filter(|&t| guarded(&base, t))
        .map(|t| (t, tangents.ddot.norm[t]))
        .collect();
    Ok((energy(&base), empty))
}

/// A tangent of the line: its MO blocks and its inputs.
pub(super) struct Along<'r, 'a, D> {
    pub(super) blocks: &'r MoBlocks<D>,
    pub(super) inputs: &'r EnergyInputs<'a>,
}

/// The line's first and second tangents, ẋ and ẍ, and each one's step,
/// none for a tangent that moves nothing the class reads.
struct Curve<'r, 'a, D> {
    first: Along<'r, 'a, D>,
    second: Along<'r, 'a, D>,
    s1: Option<f64>,
    s2: Option<f64>,
}

/// What every reverse pass of one line shares: the class and the point it
/// is taken at, the batch, and the bars, Λ and host end it adds onto and
/// reads through.
pub(super) struct Pass<'r, 'a, 'b, B, L, H> {
    pub(super) gpu: &'r GpuResources,
    pub(super) class: Class,
    pub(super) counts: &'r Counts,
    pub(super) blocks: &'r MoBlocks<B>,
    pub(super) inputs: &'r EnergyInputs<'a>,
    pub(super) batch: Batch,
    pub(super) bars: &'r mut EnergyBars<'b>,
    pub(super) lambda: &'r mut L,
    pub(super) frozen: usize,
    pub(super) host: &'r mut Option<H>,
}

/// The reads' first and second tangents along the curve, Ḟ and F̈, and the
/// even stencil's coefficient on the base pass (zero with no step along
/// ẋ).
struct Tangents {
    dot: Report,
    ddot: Report,
    centre: f64,
}

impl<B, L, H> Pass<'_, '_, '_, B, L, H>
where
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    /// One reverse pass at the point under `seed`, in `scratch` past the
    /// shifted inputs' room; its finish's reads.
    #[track_caller]
    pub(super) fn fixed(
        &mut self,
        seed: Seed<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Report> {
        let shifted_len: usize = shifted_lens(self.counts).iter().sum();
        let (_, mut work) = split_at_mut(scratch, shifted_len);
        fixed(
            self.gpu,
            self.class,
            self.counts,
            self.blocks,
            self.inputs,
            self.batch,
            seed,
            self.bars,
            (&mut *self.lambda, self.frozen),
            self.host,
            &mut work,
        )
    }

    /// [`walk`] along `along` at the step `s` under `stencil` times `m`.
    #[track_caller]
    fn walk<D: DeviceSlice<f64>>(
        &mut self,
        along: &Along<'_, '_, D>,
        s: f64,
        stencil: Stencil,
        m: &Multipliers,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Vec<Report>> {
        walk(
            self.gpu,
            self.class,
            self.counts,
            (self.blocks, self.inputs),
            (along.blocks, along.inputs),
            (self.batch, s, stencil),
            m,
            self.bars,
            (&mut *self.lambda, self.frozen),
            self.host,
            scratch,
        )
    }

    /// The passes at the multipliers `m` of the base point's reads `base`:
    /// along ẋ by the even stencil, which gives Ḟ and ∂²F too; along ẍ by
    /// the odd one, which gives ∂_ẍ F.
    #[track_caller]
    fn reads<D: DeviceSlice<f64>>(
        &mut self,
        curve: &Curve<'_, '_, D>,
        base: &Report,
        m: &Multipliers,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Tangents> {
        let class = self.class;
        let (mut dot, mut ddot) = (unread(base), unread(base));
        let mut centre = 0.0;
        if let Some(s) = curve.s1 {
            let reads = self.walk(&curve.first, s, Stencil::Even, m, scratch)?;
            combine(class, base, &reads, s, Stencil::Odd, &mut dot)?;
            combine(class, base, &reads, s, Stencil::Even, &mut ddot)?;
            centre = Stencil::centre(s);
        }
        if let Some(s) = curve.s2 {
            let reads = self.walk(&curve.second, s, Stencil::Odd, m, scratch)?;
            combine(class, base, &reads, s, Stencil::Odd, &mut ddot)?;
        }
        Ok(Tangents { dot, ddot, centre })
    }

    /// The passes at the multipliers' tangent and second tangent along the
    /// curve: along ẋ at 2ṁ by the odd stencil, then the base point's at
    /// m̈ with the even stencil's centre of `m` folded in.
    #[track_caller]
    fn at_tangents<D: DeviceSlice<f64>>(
        &mut self,
        curve: &Curve<'_, '_, D>,
        base: &Report,
        m: &Multipliers,
        tangents: &Tangents,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let jet = multipliers(base, &tangents.dot, &tangents.ddot);
        if let Some(s) = curve.s1 {
            let twice = jet[1].scaled(2.0);
            self.walk(&curve.first, s, Stencil::Odd, &twice, scratch)?;
        }
        let mut seed = jet[2].clone();
        seed.add(m, tangents.centre);
        self.fixed(
            Seed::Fixed {
                p: &seed.p,
                q: &seed.q,
                r: &seed.r,
                eta: seed.eta,
                one: None,
            },
            scratch,
        )?;
        Ok(())
    }
}

/// Reads of zero at `base`'s count of perturbers, as one function where
/// `base` is.
#[expect(
    clippy::disallowed_macros,
    reason = "the reads, three doubles a perturber, as the reverse's own finish"
)]
fn unread(base: &Report) -> Report {
    let count = base.norm.len();
    Report {
        norm: vec![0.0; count],
        h: vec![0.0; count],
        delta: vec![0.0; count],
        eta: base.eta.map(|_| (0.0, 0.0)),
    }
}

/// Whether the tangent's fields and blocks are each `inputs`' and
/// `blocks'` length.
fn shaped(
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    dot_blocks: &MoBlocks<impl DeviceSlice<f64>>,
    dot: &EnergyInputs<'_>,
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
pub(super) fn guarded(base: &Report, t: usize) -> bool {
    base.eta.is_none() && base.norm[t].abs() <= NUMERICAL_ZERO
}

/// Which of [`LINE`]'s stencils a walk's coefficients are: the first
/// derivative's, `±w_k / 2ks`, or the second's, `w_k / (ks)²` on both
/// signs, its centre −2 Σ_k w_k / (ks)² the caller's.
#[derive(Clone, Copy)]
pub(super) enum Stencil {
    Odd,
    Even,
}

impl Stencil {
    pub(super) fn coefficient(self, sign: f64, k: f64, w: f64, s: f64) -> f64 {
        match self {
            Self::Odd => sign * w / (2.0 * k * s),
            Self::Even => w / (k * s).powi(2),
        }
    }

    /// The even stencil's coefficient on A(0) at the step `s`.
    pub(super) fn centre(s: f64) -> f64 {
        LINE.iter().map(|(k, w)| -2.0 * w / (k * s).powi(2)).sum()
    }
}

/// The finish's multipliers or a derivative of them, in the amplitudes'
/// order, and a one-function class's block coefficients (a, b).
#[derive(Clone)]
pub(super) struct Multipliers {
    pub(super) p: Vec<f64>,
    pub(super) q: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub(super) eta: (f64, f64),
}

impl Multipliers {
    /// `self` times `c`.
    pub(super) fn scaled(&self, c: f64) -> Self {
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
    pub(super) fn add(&mut self, other: &Self, c: f64) {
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
pub(super) type Jet = [f64; 3];

pub(super) fn mul(a: Jet, b: Jet) -> Jet {
    [
        a[0] * b[0],
        a[1] * b[0] + a[0] * b[1],
        a[2] * b[0] + 2.0 * a[1] * b[1] + a[0] * b[2],
    ]
}

pub(super) fn inv(a: Jet) -> Jet {
    let u = 1.0 / a[0];
    [
        u,
        -a[1] * u * u,
        2.0 * a[1] * a[1] * u * u * u - a[2] * u * u,
    ]
}

pub(super) fn lin(a: Jet, ca: f64, b: Jet, cb: f64) -> Jet {
    [0, 1, 2].map(|k| ca * a[k] + cb * b[k])
}

/// The reads' row `k`: N's, H's or Δ's.
pub(super) fn row(r: &Report, k: usize) -> &[f64] {
    match k {
        0 => &r.norm,
        1 => &r.h,
        _ => &r.delta,
    }
}

/// The finish's multipliers at the reads `base` and their first and second
/// tangents, the reads' being `dot` and `ddot` (the module's "The three
/// terms"): zero on a guarded perturber.
#[expect(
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
#[expect(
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
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "six reads and the rung's multipliers, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
pub(super) fn walk<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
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
    let one = takes_one_function(gpu, class, counts, inputs, host)?;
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
                one: Some(one),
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
pub(super) fn combine(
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

/// Returns the `(device, pinned)` doubles of scratch
/// [`class_energy_second`] takes for `class` over `counts` at `batch`.
///
/// They are [`hvp_scratch`]'s, but for Sijrs the shifted inputs beside the
/// largest of its reverse's, its tangent along the orbital energies' and
/// its curve's along them (the module's "Sijrs"), the last with both
/// tangents' orbital energies beside the walk.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_hvp::hvp_scratch;
/// use fb_mrpt::nevpt2::sc_second::second_scratch;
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
