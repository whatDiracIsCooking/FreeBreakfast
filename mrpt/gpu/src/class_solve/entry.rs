//! Builds an entry's intermediates: a state's own, or a transition entry's less its overlap terms.

use Intermediate as I;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, Part, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use crate::class::Class;
use crate::inputs::EnergyInputs;
use crate::intermediates::{Intermediate, make};

/// The intermediates a transition entry's S and S₁ are built from, in
/// order: [`matrices`](super::matrices)' less K's.
pub(crate) fn transition_matrices(class: Class) -> &'static [Intermediate] {
    use Intermediate as I;
    match class {
        Class::Si => &[I::Dm3H, I::Dm2H],
        Class::Sijr => &[I::Hdm1],
        Class::Srs => &[I::Rm2],
        Class::Sij => &[I::Dm2b, I::Hdm2],
        Class::Sr | Class::Srsi | Class::Sir | Class::Sijrs => &[],
    }
}

/// `built`'s intermediates of `inputs` into the head of `made`, each
/// after those it reads, a transition entry's (`transition`) without the
/// terms that read no RDM; `region` their scratch.
#[track_caller]
pub(crate) fn make_all(
    gpu: &GpuResources,
    n: usize,
    built: &[Intermediate],
    inputs: &EnergyInputs<'_>,
    transition: bool,
    made: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut at = 0;
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(made, at);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
            .iter()
            .scan(0, |offset, &b| {
                *offset += b.len(n);
                Some((b, part(&done, *offset - b.len(n), b.len(n))))
            })
            .collect();
        let mut out = part_mut(&mut tail, 0, which.len(n));
        make(gpu, which, n, inputs, &earlier, &mut out, region)?;
        if transition {
            without_overlap(gpu, which, n, inputs.delta, &mut out, region)?;
        }
        at += which.len(n);
    }
    Ok(())
}

/// `which` of `built`'s intermediates, laid in order at the head of
/// `made` ([`make_all`]'s).
pub(crate) fn intermediate<'m>(
    built: &[Intermediate],
    n: usize,
    made: &'m impl DeviceSlice<f64>,
    which: Intermediate,
) -> Part<'m, f64> {
    let at: usize = built
        .iter()
        .take_while(|b| **b != which)
        .map(|b| b.len(n))
        .sum();
    part(made, at, which.len(n))
}

/// A transition entry's `which`, built whole into `out`, less its rows
/// that read δ alone, whose factor is ⟨I|J⟩ = 0: hdm1's `2δ`, and hdm2's
/// `−2 δ_il δ_jk + 4 δ_ik δ_jl` from δ ⊗ δ, a rank-one gemm into
/// `scratch`'s first `n_act⁴`, permuted twice. Any other intermediate has
/// none. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `n_act²` past the BLAS's 32-bit dispatch; a
/// permute's or the gemm's failure.
#[track_caller]
pub(crate) fn without_overlap(
    gpu: &GpuResources,
    which: Intermediate,
    n: usize,
    delta: Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    match which {
        I::Hdm1 => {
            let two = Block::whole(&[n, n]);
            permute(gpu, -2.0, (&delta, &two), 1.0, (out, &two))
        }
        I::Hdm2 => {
            // Not `blas_extent`, whose refusal is `Unsupported`.
            let n2 = i32::try_from(n * n).map_err(|_| {
                Error::config("nevpt2 Hdm2: n_act² is past the BLAS's 32-bit dispatch")
            })?;
            let n4 = n.pow(4);
            let mut outer = part_mut(scratch, 0, n4);
            // outer[i, j, k, l] = δ_ij δ_kl.
            gpu.gemm(
                OP_N, OP_N, n2, n2, 1, 1.0, &delta, n2, &delta, 1, 0.0, &mut outer, n2,
            )?;
            let outer = part(&outer, 0, n4);
            let four = Block::whole(&[n; 4]);
            // δ_il δ_jk = outer[i, l, j, k]; δ_ik δ_jl = outer[i, k, j, l].
            permute(
                gpu,
                2.0,
                (&outer, &four.permuted(&[0, 2, 3, 1])),
                1.0,
                (out, &four),
            )?;
            permute(
                gpu,
                -4.0,
                (&outer, &four.permuted(&[0, 2, 1, 3])),
                1.0,
                (out, &four),
            )
        }
        _ => Ok(()),
    }
}
