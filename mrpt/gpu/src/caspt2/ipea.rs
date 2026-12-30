//! Holds the IPEA terms of each class's A (`docs/caspt2.md`, "IPEA";
//! `docs/caspt2/caspt2.tex`, "IPEA").
//!
//! Each is ½ ε s_P S_PP on the diagonal of each ± block, S_±'s, before the
//! class solve, with s_P summed over Ω_P's active labels, γ_tt for each it
//! creates into and 2 − γ_tt for each it annihilates from, γ the state's
//! own over the active orbitals as given.
//!
//! **Over PC's per-tuple basis** ([`super::classes`]) that is the
//! oracle's raw term at one tuple of distinct externals, `w_P S_PQ`,
//! `w_P = ½ ε s_P`, for Q every function of P's ± tuple there: Q = P alone
//! for Sr, Si, Sir, Sijr and Srsi, whose like-swapped partner lies at
//! another tuple (Sr's, Si's and Sir's basis the oracle's own, Sijr's and
//! Srsi's ± blocks S and 3 S); and for Srs and Sij also Q = P̃, P's two
//! active labels swapped, the function the partner tuple's P is (Srs's
//! `E_rt E_su` at (s, r, u, t) is `E_su E_rt`). So A gains `w_P S_PP` on
//! its diagonal, and Srs and Sij `w_P S_PP̃` at (P, P̃) beside, once where
//! P = P̃. PC's walk solves every tuple, coincident externals among them,
//! in that one block, and [`super::classes::paired`]'s ± blocks, built
//! from that A, carry the term on each ± function's own diagonal.
//! Sijrs has no active label and no term. At ε = 0 there
//! is no term at all: nothing is read or written, and the run is the
//! unshifted one, bitwise.
//!
//! **The cut** at ε ≠ 0 is OpenMolcas's, not PC's ([`super::classes`],
//! `docs/caspt2.md`, "IPEA"): the term is diagonal in a non-orthogonal
//! basis, so the energy moves at first order with the near-null directions
//! the metric's cut keeps.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, part, part_mut,
};
use fb_core_gpu::turn_read;

use super::Inputs;
use super::classes::labels;

use crate::class::{self, Class};

/// The IPEA term of `class`'s A over `n` active orbitals at `eps`, as
/// `(P, Q, value)` over its basis, `dm1` the state's (`n²`, row-major) and
/// `s` S (`d²`, row-major): empty at ε = 0 and for a class with no active
/// label; Sir's on the diagonal alone.
#[must_use]
fn terms(class: Class, n: usize, eps: f64, dm1: &[f64], s: &[f64]) -> Vec<(usize, usize, f64)> {
    let signs = labels(class);
    let d = s.len().isqrt();
    if eps == 0.0 || signs.is_empty() || n == 0 {
        return Vec::new();
    }
    let k = signs.len();
    let power = |e: usize| (0..e).map(|_| n).product::<usize>();
    let weight = |p: usize| {
        let at = p % power(k);
        let s_p: f64 = signs
            .iter()
            .enumerate()
            .map(|(j, &sign)| {
                let t = (at / power(k - 1 - j)) % n;
                let gamma = dm1[t * n + t];
                if sign > 0.0 { gamma } else { 2.0 - gamma }
            })
            .sum();
        0.5 * eps * s_p
    };
    let swaps = matches!(class, Class::Srs | Class::Sij);
    (0..d)
        .flat_map(|p| {
            let w = weight(p);
            let swapped = (p % n) * n + p / n;
            let (own, other) = if !swaps || swapped == p {
                ((p, p, w * s[p * d + p]), None)
            } else {
                (
                    (p, p, w * s[p * d + p]),
                    Some((p, swapped, w * s[p * d + swapped])),
                )
            };
            std::iter::once(own).chain(other)
        })
        .collect()
}

/// The IPEA term of `class`'s A at `eps` for the state `inputs`
/// ([`terms`]), S (`d²`, row-major) and dm1 read back through `host`,
/// which holds `d²` doubles; empty, reading nothing, where [`terms`] is.
///
/// # Errors
/// A copy's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[track_caller]
pub(super) fn term_of<H>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    eps: f64,
    host: &mut Option<H>,
    s: &impl DeviceSlice<f64>,
) -> Result<Vec<(usize, usize, f64)>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let c = inputs.space.counts;
    let d = class::sizes(class, &c).0;
    if eps == 0.0 || labels(class).is_empty() || c.act == 0 || d == 0 {
        return Ok(Vec::new());
    }
    let dm1 = read(gpu, host, &inputs.dm1)?;
    let s = read(gpu, host, &part(s, 0, d * d))?;
    Ok(terms(class, c.act, eps, &dm1, &s))
}

/// `a += terms`, A row-major `d × d`, read and written back through
/// `host`, which holds `d²` doubles; nothing for no term.
///
/// # Errors
/// A copy's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[track_caller]
pub(super) fn apply<H>(
    gpu: &GpuResources,
    terms: &[(usize, usize, f64)],
    host: &mut Option<H>,
    a: &mut impl DeviceSliceMut<f64>,
) -> Result<()>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    if terms.is_empty() {
        return Ok(());
    }
    let on = gpu.stream();
    let len = a.len();
    let d = len.isqrt();
    let end = fb_mcscf::home(host, "caspt2 IPEA's");
    let mut end = turn_read!(on.download(end, &part(&*a, 0, len))?)?;
    for &(p, q, v) in terms {
        end[p * d + q] += v;
    }
    *host = Some(turn_read!(on.upload(a, end)?)?);
    Ok(())
}

/// `src` read back through `host`.
#[track_caller]
fn read<H>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    src: &impl DeviceSlice<f64>,
) -> Result<Vec<f64>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let end = fb_mcscf::home(host, "caspt2 IPEA's");
    let end = turn_read!(gpu.stream().download(end, src)?)?;
    let out = end[..src.len()].to_vec();
    *host = Some(end);
    Ok(out)
}

/// Adds the IPEA term of `class` at `eps` (the module's) onto `a`.
///
/// A and S are [`super::classes::class_block`]'s, row-major `d × d`, for
/// the state `inputs`, read and written back through `host`, which holds
/// `d²` doubles: the A [`super::classes::shifted_class_energy`] solves at
/// that IPEA. Nothing at ε = 0, for Sijrs or at no active orbital.
///
/// # Errors
/// A copy's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2),
    "dm1 is n_act²"
)]
#[debug_requires(
    le!(class::sizes(class, &inputs.space.counts).0.pow(2), s.len())
        && le!(class::sizes(class, &inputs.space.counts).0.pow(2), a.len())
        && le!(class::sizes(class, &inputs.space.counts).0.pow(2), host.as_ref().map_or(0, HostSlice::len)),
    "S, A and the host end hold d²"
)]
#[track_caller]
pub fn add<H>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    eps: f64,
    host: &mut Option<H>,
    s: &impl DeviceSlice<f64>,
    a: &mut impl DeviceSliceMut<f64>,
) -> Result<()>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let d = class::sizes(class, &inputs.space.counts).0;
    let terms = term_of(gpu, class, inputs, eps, host, s)?;
    apply(gpu, &terms, host, &mut part_mut(a, 0, d * d))
}
