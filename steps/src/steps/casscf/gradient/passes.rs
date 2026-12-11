//! `casscf_df_gradient`'s passes past its first (`docs/nevpt2_gradient.md`,
//! "The coupling", "Steps"): of the QD-NEVPT2 coupling with `[nac] pieces`,
//! d^CAS's and d^PT2's own derivative passes beside h_PQ's ([`pieces`]),
//! D and W read down into the `Output` ([`download`]), and of the CASSCF's
//! coupling the CSF term's matrix ([`csf`]), in a module of their own
//! beside the step, which would pass its length's cap with them.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager, GradientInto};
use fb_mcscf::gradient;

use crate::bus::Config;
use crate::steps::GPU0;
use crate::steps::casscf::gradient::nac::CasscfNacStep;
use crate::steps::nevpt2::response::Coupling;
use crate::steps::nevpt2::response::coupling_states;

/// The derivative passes `casscf_df_gradient` runs: three for the QD-NEVPT2
/// coupling with `[nac] pieces` (h_PQ's, d^CAS's and d^PT2's), one
/// otherwise.
pub(super) fn passes(config: &Config) -> usize {
    match coupling_states(config).is_some() && config.options::<CasscfNacStep>().pieces {
        true => 3,
        false => 1,
    }
}

/// D and W, `n_ao²` each on gpu0, down through the host ends `ends` into
/// `into`, D then W, which it hands back.
///
/// # Errors
/// A copy's or a read's failure.
pub(super) fn download<'s>(
    held: &mut Held<'_>,
    (d, w): (&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>),
    (h_d, h_w): (PinnedScratch<'s, f64>, PinnedScratch<'s, f64>),
    into: &mut [f64],
) -> Result<(PinnedScratch<'s, f64>, PinnedScratch<'s, f64>)> {
    let on = held.gpu(GPU0).stream();
    let reads = on.download(h_d, d)?.join(on.download(h_w, w)?)?;
    let (h_d, h_w) = turn_read!(reads)?;
    let (to_d, to_w) = into.split_at_mut(into.len() / 2);
    to_d.copy_from_slice(&h_d[..to_d.len()]);
    to_w.copy_from_slice(&h_w[..to_w.len()]);
    Ok((h_d, h_w))
}

/// d^CAS's and d^PT2's derivative passes, each
/// [`gradient::Tenants::combination`] at its pair coefficients P, u = 0 and
/// its multipliers from `nevpt2_response` (`coupling`), its three-center
/// term, W_PQ and D then W into the next blocks of `three_center`, `w_pq`
/// and `densities`, the passes past h_PQ's; the store and its partner the
/// occupied rows of the `n_aux × n_mo × n_mo` ones h_PQ's pass takes. Every
/// other argument is the step's first pass's.
///
/// # Errors
/// The combination's, [`download`]'s.
#[allow(
    clippy::type_complexity,
    reason = "the solution and the Fock's, as the step's first pass takes them"
)]
pub(super) fn pieces<'s>(
    (body, manager, at, held): (
        &mut gradient::Tenants<'_>,
        &EriManager,
        (&EriDims, (&BasisSet, &BasisSet)),
        &mut Held<'_>,
    ),
    (((c, m), (nc, a)), solution, fock, coupling): (
        ((Part<'_, f64>, usize), (usize, usize)),
        ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        &Coupling,
    ),
    ((store, partner), (d, w)): (
        (&mut [f64], &mut [f64]),
        (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    ),
    (mut ends, (three_center, w_pq, densities)): (
        (PinnedScratch<'s, f64>, PinnedScratch<'s, f64>),
        (&mut [f64], &mut [f64], &mut [f64]),
    ),
) -> Result<(PinnedScratch<'s, f64>, PinnedScratch<'s, f64>)> {
    let occupied = at.0.n_aux * (nc + a) * m;
    let u: Vec<f64> = solution.2.iter().map(|_| 0.0).collect();
    let blocks = (three_center.len() / 2, w_pq.len() / 2, densities.len() / 2);
    let mut each = three_center
        .chunks_mut(blocks.0)
        .zip(w_pq.chunks_mut(blocks.1))
        .zip(densities.chunks_mut(blocks.2));
    for k in 0..2 {
        let ((three_center, w_pq), densities) = each.next().expect("two passes past the first");
        let (z_o, z_c) = (&coupling.z_o[k], &coupling.z_c[k]);
        body.combination(
            manager,
            at,
            held,
            (c, m),
            (nc, a),
            solution,
            (&coupling.pairs[k], &u),
            (
                part(z_o, 0, z_o.len()),
                part(z_c, 0, z_c.len()),
                &coupling.theta[k],
            ),
            fock,
            (&mut store[..occupied], &mut partner[..occupied]),
            (&mut *d, &mut *w),
            GradientInto {
                three_center,
                w: w_pq,
                exchange: None,
            },
        )?;
        ends = download(held, (d, w), ends, densities)?;
    }
    Ok(ends)
}

/// The CASSCF coupling's CSF term's matrix Dᵀ − D at `trans_rdm1(I, J)`
/// ([`fb_mcscf::nac::csf_matrix`]) of the pair (I, J) over `vectors`, the
/// roots side by side `dim` long, and the active columns of `c`, `n × n`,
/// on gpu0 through its scratch and `d`, down through `end` into `into`.
///
/// # Errors
/// The matrix's, a copy's or a read's failure.
#[allow(
    clippy::type_complexity,
    reason = "the roots and the orbitals with their counts, spelled out once"
)]
pub(super) fn csf(
    held: &mut Held<'_>,
    sets: (&DeviceStringSet, &DeviceStringSet),
    ((vectors, c, (n, nc, a, dim)), (bra, ket)): (
        (
            &fb_core_gpu::budget::DeviceBuf<f64>,
            &fb_core_gpu::budget::DeviceBuf<f64>,
            (usize, usize, usize, usize),
        ),
        (usize, usize),
    ),
    (scratch, d): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    end: PinnedScratch<'_, f64>,
    into: &mut [f64],
) -> fb_core::error_handling::Status {
    let gpu = held.gpu(GPU0);
    fb_mcscf::nac::csf_matrix(
        gpu,
        sets,
        (
            &part(vectors, bra * dim, dim),
            &part(vectors, ket * dim, dim),
        ),
        (&part(c, n * nc, n * a), n, a),
        scratch,
        d,
    )?;
    let h_csf = turn_read!(gpu.stream().download(end, &*d)?)?;
    into.copy_from_slice(&h_csf);
    Ok(())
}
