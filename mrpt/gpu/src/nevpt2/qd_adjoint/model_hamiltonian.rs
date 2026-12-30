//! Gives the model-space Hamiltonian the uniform solve reads, and carries
//! PC's uniform couplings back onto the pairs' bars.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut};
use fb_recipes::einsum::{Block, permute};

use super::super::pc;
use super::super::pc_adjoint::uniform_class_adjoint;
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::adjoint::{put, read};
use crate::class::{Batch, Class};
use crate::integrals::{BlockSource, LambdaTarget};

/// Returns the model-space Hamiltonian over the n × n `pairs`, n × n
/// row-major.
///
/// It is `h_rs = ½ (a_rs + a_sr)`, `a_rs = ⟨h1eff − ½ K, dm1⟩ + ½
/// ⟨(tu|vw), dm2⟩` over pair (r, s)'s entry, `K_ps = Σ_k (pk|ks)` and dm2
/// `make_dm123`'s ⟨E_pq E_rs⟩, on the host through the host end:
/// ⟨c_r|H|c_s⟩ less the core energy every root shares, which the uniform
/// solve's h less its mean diagonal drops (`pc`'s "The uniform solve"),
/// symmetric to the bit. It waits on the stream.
///
/// # Errors
/// `InvalidConfig` for `pairs` not n × n for any n ≥ 1, or a host end
/// under `n_act⁴`; a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[track_caller]
pub fn active_hamiltonian<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    pairs: &[EnergyInputs<'_>],
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    let n = pairs.len().isqrt();
    let a4 = pairs.first().map_or(0, |p| p.h2e.len());
    let room = host.as_ref().map_or(0, HostSlice::len);
    if n == 0 || n * n != pairs.len() || room < a4 {
        return Err(Error::config(format!(
            "nevpt2 uniform model space: {} pair inputs and a host end of {room} doubles, for n \
             × n and the {a4} of h2e",
            pairs.len()
        )));
    }
    let a = pairs[0].h1e.len().isqrt();
    let h1e = read(gpu, host, &pairs[0].h1e)?;
    let h2e = read(gpu, host, &pairs[0].h2e)?;
    let k = exchange(&h2e, a);
    let each: Vec<f64> = pairs
        .iter()
        .map(|pair| {
            let dm1 = read(gpu, host, &pair.dm1)?;
            let dm2 = read(gpu, host, &pair.dm2)?;
            let one: f64 = (h1e.iter().zip(&k))
                .zip(&dm1)
                .map(|((h, k), d)| (h - 0.5 * k) * d)
                .sum();
            // (tu|vw) = h2e[t, v, u, w].
            let two: f64 = (0..a.pow(4))
                .map(|k| {
                    let (t, u, v, w) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
                    h2e[((t * a + v) * a + u) * a + w] * dm2[k]
                })
                .sum();
            Ok(one + 0.5 * two)
        })
        .collect::<Result<_>>()?;
    Ok((0..n * n)
        .map(|at| 0.5 * (each[at] + each[(at % n) * n + at / n]))
        .collect())
}

/// `K_ps = Σ_k (pk|ks) = Σ_k h2e[p, k, k, s]`, `a × a` row-major.
fn exchange(h2e: &[f64], a: usize) -> Vec<f64> {
    (0..a * a)
        .map(|ps| {
            let (p, s) = (ps / a, ps % a);
            (0..a).map(|k| h2e[((p * a + k) * a + k) * a + s]).sum()
        })
        .collect()
}

/// Runs PC's uniform couplings backwards at H̄ = W (`docs/nevpt2.md`, "The
/// uniform perturber space").
///
/// They are the raw partial derivatives of `Σ_MN W̄_MN C_MN`, C the
/// couplings
/// [`pc_effective_hamiltonian_uniform`](super::qd::pc_effective_hamiltonian_uniform)
/// gives for `pairs` (n × n row-major over `blocks` on gpu0, every entry
/// given, a transition entry's f3ca and f3ac its pair's) at h
/// [`active_hamiltonian`]'s over the same `pairs`, and `w_bar` n × n
/// symmetric: each class by `pc_adjoint::uniform_class_adjoint`, its bars
/// onto every pair's `bars` (n², the shared fields' and the orbital
/// energies' onto the first's) and onto Λ (`lambda`), then h̄ whole
/// through each h_rs onto the first's h1e and h2e bars and pair (r, s)'s
/// dm1 and dm2 bars. Every bar is added onto. It returns the forward's n²
/// elements. `scratch` and `host` hold
/// `pc_adjoint::uniform_adjoint_scratch`'s doubles, and `host` `n_act⁴`
/// besides; `info` and `host_info` one `i32` each.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n,
/// `w_bar` not n² long or `bars` not one a pair; [`active_hamiltonian`]'s,
/// `uniform_class_adjoint`'s, the first class's to fail, and a permute's
/// failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "pc_effective_hamiltonian_adjoint's but the hand-off"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_uniform_adjoint<H, I>(
    gpu: &GpuResources,
    counts: &crate::integrals::Counts,
    blocks: &impl BlockSource,
    pairs: &[EnergyInputs<'_>],
    w_bar: &[f64],
    batch: Batch,
    floor: f64,
    bars: &mut [EnergyBars<'_>],
    mut lambda: impl LambdaTarget,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<pc::ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = pairs.len().isqrt();
    if n == 0 || n * n != pairs.len() || w_bar.len() != pairs.len() || bars.len() != pairs.len() {
        return Err(Error::config(format!(
            "nevpt2 PC uniform reverse: {} pairs, {} of W̄ and {} bar sets, for n × n each",
            pairs.len(),
            w_bar.len(),
            bars.len()
        )));
    }
    let h = active_hamiltonian(gpu, pairs, host)?;
    let given: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    #[expect(clippy::disallowed_macros, reason = "h̄, n² doubles on the host")]
    let mut h_bar = vec![0.0; n * n];
    let mut columns: Vec<Vec<pc::ClassEnergy>> = Vec::new();
    for &class in &Class::ALL {
        columns.push(uniform_class_adjoint(
            gpu,
            class,
            counts,
            blocks,
            &given,
            (&h, w_bar),
            batch,
            floor,
            bars,
            &mut h_bar,
            &mut lambda,
            host,
            host_info,
            scratch,
            info,
        )?);
    }
    // h̄ through h_rs = ½ (a_rs + a_sr), a_rs = ⟨h1e − ½ K, dm1_rs⟩ + ½ Σ
    // h2e[t, v, u, w] dm2_rs[t, u, v, w]: pair (r, s)'s weight ½ (h̄_rs +
    // h̄_sr).
    let a = counts.act;
    let k = exchange(&read(gpu, host, &pairs[0].h2e)?, a);
    let square = Block::whole(&[a, a]);
    let four = Block::whole(&[a; 4]);
    let swapped = four.permuted(&[0, 2, 1, 3]);
    // Σ_rs weight_rs dm1_rs, the K term's onto h2e's bar.
    #[expect(clippy::disallowed_macros, reason = "n_act² doubles on the host")]
    let mut dm1_sum = vec![0.0; a * a];
    for (at, pair) in pairs.iter().enumerate() {
        let e_bar = 0.5 * (h_bar[at] + h_bar[(at % n) * n + at / n]);
        let first = &mut bars[0];
        permute(
            gpu,
            e_bar,
            (&pair.dm1, &square),
            1.0,
            (&mut first.h1e, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&pair.dm2, &swapped),
            1.0,
            (&mut first.h2e, &four),
        )?;
        let mine = &mut bars[at];
        permute(
            gpu,
            e_bar,
            (&pair.h1e, &square),
            1.0,
            (&mut mine.dm1, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&pair.h2e, &swapped),
            1.0,
            (&mut mine.dm2, &four),
        )?;
        // −½ ⟨K, dm1_rs⟩: onto dm1_rs's bar, on the host.
        let dm1 = read(gpu, host, &pair.dm1)?;
        for (sum, d) in dm1_sum.iter_mut().zip(&dm1) {
            *sum += e_bar * d;
        }
        let mut bar = read(gpu, host, &mine.dm1)?;
        for (b, k) in bar.iter_mut().zip(&k) {
            *b -= 0.5 * e_bar * k;
        }
        put(gpu, host, &mut mine.dm1, bar.into_iter())?;
    }
    // and onto h2e's: −½ Σ_rs weight_rs dm1_rs[p, s] δ_qr.
    let first = &mut bars[0];
    let mut bar = read(gpu, host, &first.h2e)?;
    for (at, b) in bar.iter_mut().enumerate() {
        let (p, q, r, s) = (at / a.pow(3), (at / (a * a)) % a, (at / a) % a, at % a);
        if q == r {
            *b -= 0.5 * dm1_sum[p * a + s];
        }
    }
    put(gpu, host, &mut first.h2e, bar.into_iter())?;
    (0..n * n)
        .map(|at| {
            let classes: Vec<pc::ClassEnergy> = columns.iter().map(|of| of[at].clone()).collect();
            let total = classes.iter().map(|c| c.energy).sum();
            let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                .map_err(|_| Error::config("nevpt2 PC uniform reverse: not eight classes"))?;
            Ok(pc::ClassEnergies { classes, total })
        })
        .collect()
}
