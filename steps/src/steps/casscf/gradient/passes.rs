//! `DfGradient<Casscf>`'s passes past its first (`docs/nevpt2_gradient.md`,
//! "The coupling", "Steps"): of the QD-NEVPT2 coupling with `[nac] pieces`,
//! d^CAS's and d^PT2's own derivative passes beside h_PQ's ([`pieces`]),
//! D and W read down into the `Output` ([`download`]), and of the CASSCF's
//! coupling the CSF term's matrix ([`csf`]), in a module of their own
//! beside the step, which would pass its length's cap with them.

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, GradientInto};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use crate::bus::Config;
use crate::steps::GPU0;
use crate::steps::densities::{Nevpt2, Scf};
use crate::steps::gradient::sum::Gradient;
use crate::steps::nac::Nac;
use crate::steps::nevpt2::response::{Coupling, Nevpt2ResponseOutput};
use crate::steps::nevpt2::response::{coupling_states, solves_state};

use super::tenants::PreludeSpans;

/// The QD states `DfGradient<Casscf>` makes a pass of each (beside a
/// coupling, where [`solves_state`]): `[gradient] roots`' count, else one.
pub(in crate::steps) fn states(config: &Config) -> usize {
    let roots = &config.options::<Gradient<Scf>>().roots;
    roots.as_ref().map_or(1, Vec::len)
}

/// The derivative passes `DfGradient<Casscf>` runs: one a state
/// ([`states`], in `[gradient] roots`' order), then of the QD-NEVPT2
/// coupling three with `[nac] pieces` (h_PQ's, d^CAS's and d^PT2's), else
/// one; of a coupling alone its own alone.
pub(super) fn passes(config: &Config) -> usize {
    let coupling = match config.options::<Nac<Nevpt2>>().pieces {
        true => 3,
        false => 1,
    };
    match coupling_states(config) {
        Some(_) => usize::from(solves_state(config)) * states(config) + coupling,
        None => states(config),
    }
}

/// The coupling's passes after the states', the QD-NEVPT2 coupling's
/// where `[gradient]` is beside it ([`passes`] past the states'), whose D
/// and W `densities` carries for `one_electron_gradient`'s one sweep; none
/// in every other plan.
pub(in crate::steps) fn after_state(config: &Config) -> usize {
    match coupling_states(config) {
        Some(_) if solves_state(config) => passes(config) - states(config),
        _ => 0,
    }
}

/// What [`prelude`] leaves on gpu0 for a pass: the inactive and
/// generalized Fock matrices, ppaa and papa, and the root's γ and Γ.
pub(in crate::steps) struct Prelude<'l> {
    pub(in crate::steps) inactive: DeviceScratch<'l, f64>,
    pub(in crate::steps) generalized: DeviceScratch<'l, f64>,
    pub(in crate::steps) ppaa: DeviceScratch<'l, f64>,
    pub(in crate::steps) papa: DeviceScratch<'l, f64>,
    pub(in crate::steps) gamma: DeviceScratch<'l, f64>,
    pub(in crate::steps) gamma2: DeviceScratch<'l, f64>,
}

/// `df_gradient`'s first part, before any multiplier: the active space's
/// integrals at the orbitals `c` and the core Hamiltonian `h`, `m` orbitals
/// with `nc` core and `a` active, the 1- and 2-RDM of `vector` over the
/// strings `sets`, and the Fock matrices, each on gpu0 in `t`'s tenants of
/// the caller's `scratch`. Another step runs it once and then a pass
/// ([`gradient::Tenants::with_adjoint`] over the layout's `body`) at each set of
/// multipliers, D and W read down by [`download`].
///
/// # Errors
/// [`Pairs::new`]'s, the active space's, the RDMs' and the Fock's.
#[allow(
    clippy::type_complexity,
    reason = "the orbitals and their counts, as the step's first pass takes them"
)]
pub(in crate::steps) fn prelude<'l>(
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    (t, scratch): (PreludeSpans, &'l Lease<'_>),
    ((h, c, m), (nc, a), e_nuc): ((Part<'_, f64>, Part<'_, f64>, usize), (usize, usize), f64),
    (sets, vector): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
) -> Result<Prelude<'l>> {
    let count = Pairs::new(m, nc, a)?.count();
    let (mut h_eff, mut eri_act) = (scratch.device(GPU0, t.h_eff), scratch.device(GPU0, t.eri));
    let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri_act, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
        papa: part_mut(&mut papa, 0, m * m * a * a),
    };
    let mut slab = scratch.pinned(GPU0, t.h_slab);
    let e_core = manager.active_space(
        at.0,
        at.1,
        held,
        (h, c, m),
        (nc, a),
        e_nuc,
        (&mut t.active_space.carve(scratch), &mut slab),
        &mut into,
    )?;
    let (mut gamma, mut gamma2) = (
        scratch.device(GPU0, t.gamma),
        scratch.device(GPU0, t.gamma2),
    );
    rdm::rdm12(
        held.gpu(GPU0),
        sets,
        CiLayout::Full,
        &[1.0],
        &vector,
        &mut gamma,
        &mut gamma2,
        &mut scratch.device(GPU0, t.rdm),
    )?;
    let [inactive, active, generalized, g_packed] = t.matrices;
    let (mut inactive, mut generalized) = (
        scratch.device(GPU0, inactive),
        scratch.device(GPU0, generalized),
    );
    {
        let mut active = scratch.device(GPU0, active);
        let mut g_packed = scratch.device(GPU0, g_packed);
        let mut matrices = Matrices {
            inactive: part_mut(&mut inactive, 0, m * m),
            active: part_mut(&mut active, 0, m * m),
            generalized: part_mut(&mut generalized, 0, m * m),
            gradient: part_mut(&mut g_packed, 0, count),
        };
        fock::build(
            manager,
            at,
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            (
                &mut scratch.device(GPU0, t.fock),
                scratch.pinned(GPU0, t.h_energy),
            ),
            &mut matrices,
        )?;
    }
    Ok(Prelude {
        inactive,
        generalized,
        ppaa,
        papa,
        gamma,
        gamma2,
    })
}

/// D and W, `n_ao²` each on gpu0, down through the host ends `ends` into
/// `into`, D then W, which it hands back.
///
/// # Errors
/// A copy's or a read's failure.
pub(in crate::steps) fn download<'s>(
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

/// The passes past the first beside `nevpt2_response` (`response`): the
/// `rest` other states' of `[gradient] roots` in order, each
/// [`gradient::Tenants::with_adjoint`] at the state's multipliers, mix,
/// pairs, Θ and adjoint, then beside a `state` h_PQ's and the [`pieces`],
/// into the next blocks of `three_center`, `w_pq` and `densities`. Every
/// other argument is the step's first pass's.
///
/// # Errors
/// A pass's, [`download`]'s.
#[allow(
    clippy::type_complexity,
    reason = "the solution and the Fock's, as the step's first pass takes them"
)]
pub(super) fn rest<'s>(
    (body, manager, at, held): (
        &mut gradient::Tenants<'_>,
        &EriManager,
        (&EriDims, (&BasisSet, &BasisSet)),
        &mut Held<'_>,
    ),
    (((c, m), (nc, a)), solution, fock, (response, (rest, state))): (
        ((Part<'_, f64>, usize), (usize, usize)),
        ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&Nevpt2ResponseOutput, (usize, bool)),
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
    if densities.is_empty() {
        return Ok(ends);
    }
    let (count, full) = (Pairs::new(m, nc, a)?.count(), solution.1.len());
    let (z_o, z_c) = response.multipliers();
    let coupling = response.coupling();
    // A block each: the other states', then h_PQ's beside a state.
    let ones = rest + usize::from(state && coupling.is_some());
    let blocks = densities.len() / (2 * m * m);
    let size = (three_center.len() / blocks, w_pq.len() / blocks, 2 * m * m);
    let (t_ones, t_pieces) = three_center.split_at_mut(ones * size.0);
    let (w_ones, w_pieces) = w_pq.split_at_mut(ones * size.1);
    let (d_ones, d_pieces) = densities.split_at_mut(ones * size.2);
    let each = (t_ones.chunks_exact_mut(size.0))
        .zip(w_ones.chunks_exact_mut(size.1))
        .zip(d_ones.chunks_exact_mut(size.2));
    for (k, ((three_center, w_pq), densities)) in (1..).zip(each) {
        let pass = match coupling.filter(|_| k > rest) {
            Some(q) => {
                let h = &q.h_pq;
                let z = (part(&h.z_o, 0, count), part(&h.z_c, 0, full), &h.theta[..]);
                ((&h.mix[..], Some(&h.pairs[..])), z, h.adjoint())
            }
            None => {
                let z = (part(z_o, k * count, count), part(z_c, k * full, full));
                let mix = (response.mix(k), response.pairs(k));
                (mix, (z.0, z.1, response.theta(k)), response.adjoint(k))
            }
        };
        body.with_adjoint(
            manager,
            at,
            held,
            (c, m),
            (nc, a),
            solution,
            pass.0,
            pass.1,
            fock,
            &pass.2,
            (&mut *store, &mut *partner),
            (&mut *d, &mut *w),
            GradientInto {
                three_center,
                w: w_pq,
                exchange: None,
            },
        )?;
        ends = download(held, (d, w), ends, densities)?;
    }
    match coupling.filter(|q| q.pieces) {
        Some(q) => pieces(
            (body, manager, at, held),
            (((c, m), (nc, a)), solution, fock, q),
            ((store, partner), (d, w)),
            (ends, (t_pieces, w_pieces, d_pieces)),
        ),
        None => Ok(ends),
    }
}

/// d^CAS's and d^PT2's derivative passes, each
/// [`gradient::Tenants::combination`] at its pair coefficients P, its u
/// (zero at fixed weights) and its multipliers from `nevpt2_response`
/// (`coupling`), its three-center term, W_PQ and D then W into the next
/// blocks of `three_center`, `w_pq` and `densities`, two each, the passes past h_PQ's; the store and its partner the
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
            (&coupling.pairs[k], &coupling.u[k]),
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
