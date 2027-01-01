//! Contracts one pair's coupling against a held ket, a state's own solve.
//!
//! # A transition entry
//!
//! QD-NEVPT2's coupling `C_IJ = ⟨I|V|Ψ_J⁽¹⁾⟩` of a class reads ket J's
//! own solve, U_J and its amplitudes `g_J`, and the pair (J, I)'s
//! transition RDMs (bra J, ket I): `b_{I←J,t} = S^(J,I) x_t + S₁^(J,I) h1_t`,
//! S and S₁ the class's over those RDMs, **unsymmetrized**, hdm1's `2 δ`
//! and hdm2's two `δ δ` rows dropped (their factor ⟨I|J⟩ = 0), and no K.
//! So `y_{I←J,t} = T_{I←J}ᵀ x_t + t1_{I←J}ᵀ h1_t` with `T = Sᵀ U_J` and
//! `t1 = S₁ᵀ U_J`, the walk's einsums unchanged, and
//!
//! ```text
//! C_IJ = −c Σ_tk y_{I←J,tk} g_{J,tk}
//! ```
//!
//! Sijr's and Srsi's `2 direct − exchange` the bilinear
//! `−Σ_tk y_{I←J,tk} (2 g_{J,tk} − g_{J,t′k})`, t′ the tuple's exchange
//! partner, so the walk reads no exchange slab. Nothing is averaged, so C
//! is not symmetric. Sijrs's is ⟨I|J⟩ = 0 times its energy. The coupling's
//! cut is the ket's, and its poles were the ket's walk's to refuse. The
//! QD walk over pairs of states is the theory's.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, split_at_mut};
use fb_core_gpu::scope;

use super::entry::{make_all, transition_matrices};
use super::pass::{Amplitudes, Pass, Spans, Totals, answer};
use super::plan::step;
use super::{ClassEnergy, Poles, Walk};
use crate::class::{Batch, Class, n1, sizes, tuples};
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts};

/// The coupling of `class`, `C_IJ`, of the transition entry `inputs`, the
/// pair (J, I)'s (bra J, ket I: `⟨J|E_pq|I⟩`), against the ket `ket`,
/// state J's own solve (the module's "A transition entry"): its `energy`
/// the coupling, its cut the ket's, its `u` and `g` empty.
///
/// `scratch` and `host` hold [`plan`](super::plan)'s doubles with no bra at
/// `batch` ([`walks_scratch`](super::walks_scratch) at the least), `info`
/// and `host_info` one `i32` each; it reads no eigensolve's flag and
/// refuses no pole, the ket's walk having checked them. Sijrs's is zero:
/// ⟨I|J⟩ = 0.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, naming the class when
/// the ket's U or amplitudes are not the class's basis by its perturbers
/// over some kept modes, for `scratch` or `host` under its doubles, or a
/// contraction past the BLAS's 32-bit dispatch; an intermediate's, a
/// slab's, a contraction's, a copy's or a gemm's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    {
        let n = counts.act;
        inputs.e_core.len() == counts.core
            && inputs.e_virt.len() == counts.virt
            && inputs.dm1.len() == n.pow(2)
            && inputs.dm2.len() == n.pow(4)
            && inputs.dm3.len() == n.pow(6)
            && inputs.f3ca.len() == n.pow(6)
            && inputs.f3ac.len() == n.pow(6)
    },
    "the entry's orbital energies are n_core and n_virt long and its RDMs n_act², n_act⁴, n_act⁶"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the blocks, the entry, the ket and the four tenants"
)]
#[track_caller]
pub(crate) fn coupling<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    ket: &ClassEnergy,
    batch: Batch,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (d, extent) = sizes(class, counts);
    let perturbers = tuples(class, counts, extent);
    if class == Class::Sijrs || perturbers == 0 {
        return Ok(ClassEnergy {
            energy: 0.0,
            u: Vec::new(),
            g: Vec::new(),
            ..*ket
        });
    }
    let m = ket.u.len() / d.max(1);
    if m == 0 || m > d || ket.u.len() != d * m || ket.g.len() != perturbers * m {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?}: the ket's U holds {} doubles and its amplitudes {}, not a \
             basis of {d} by some kept modes and {perturbers} perturbers by them",
            ket.u.len(),
            ket.g.len()
        )));
    }
    let step = step(gpu, class, counts, batch, host, scratch, 0)?;
    let n = counts.act;
    let n1 = n1(class, n);
    let built = transition_matrices(class);
    let made_len: usize = built.iter().map(|b| b.len(n)).sum();
    let (made, mut rest) = split_at_mut(scratch, made_len);
    let (t, mut rest) = split_at_mut(&mut rest, d * d);
    let (t1, mut rest) = split_at_mut(&mut rest, d * n1);
    // No bra beside the ket's sides.
    let (bt, mut rest) = split_at_mut(&mut rest, 0);
    let (bt1, region) = split_at_mut(&mut rest, 0);
    let mut spans = Spans {
        made,
        t,
        t1,
        bt,
        bt1,
        region,
    };
    make_all(
        gpu,
        n,
        built,
        inputs,
        true,
        &mut spans.made,
        &mut spans.region,
    )?;
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let solve = scope!(info, "solve");
    let ket = walk.ket(class, 0.0, Some(ket), false, &mut spans, info)?;
    solve.end([gpu.stream()])?;
    let mut totals = Totals {
        energy: 0.0,
        poles: Poles::new(),
        g: Vec::new(),
    };
    let of = Pass {
        class,
        ket: &ket,
        m,
        u: &[],
        bra: false,
        first: true,
    };
    let mut amplitudes = Amplitudes::Dropped;
    walk.pass(&of, blocks, step, &mut totals, &mut amplitudes, &mut spans)?;
    answer(class, d, ket, totals, Vec::new()).map(|(energy, ..)| energy)
}
