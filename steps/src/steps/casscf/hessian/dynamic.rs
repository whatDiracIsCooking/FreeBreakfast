//! What dynamic weights add to `casscf_df_hessian` (`docs/casscf_hessian.md`,
//! "Dynamic weights"): after every root's one-hot derivative run, the
//! average's stacks and the mix v's from them, on the host. F^\[x\] and the
//! right-hand sides are linear in the weights, so the average's are Σ_s
//! w_s of the roots' and the orbital rows gain
//! [`right_hand_side`]'s Σ_rs W′_rs E_s^(x) g_r at the converged energies;
//! F^\[x\] and root I's own right-hand sides are the mix's, Σ_s v_s of the
//! roots'. E_s^(x) is H̃^x's diagonal, which no weight moves, plus V_nn^x.
//! In a module of its own beside the step, which would pass its length's
//! cap with it.

use fb_basis::molecule::nuclear_repulsion_gradient;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_mcscf::dynamic_hessian::right_hand_side;
use fb_mcscf::zvector::rotating_pairs;

use super::CasscfDfHessianOutput;
use super::df::CasscfDfHessianStep;
use super::root::PointRdms;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use fb_core_gpu::flow::Step;

/// `into = Σ_s c_s` of the `c.len()` stacks of `stacks`, each
/// `into.len()` long.
fn weighted(into: &mut [f64], stacks: &[f64], c: &[f64]) {
    let len = into.len();
    into.fill(0.0);
    for (s, w) in c.iter().enumerate() {
        let stack = &stacks[s * len..(s + 1) * len];
        into.iter_mut().zip(stack).for_each(|(to, x)| *to += w * x);
    }
}

/// The Θ rows of every pair r < s, `n3` coordinates, into `into`: Σ_s c_s of
/// the roots' one-hot rows `stacks`, root s's over the `nroots − 1` pairs
/// holding it in their order, which are 2 (c_r − c_s) H̃^x_rs.
fn weighted_theta(into: &mut [f64], stacks: &[f64], c: &[f64], n3: usize) {
    let r = c.len();
    let (pairs, held) = (r * (r - 1) / 2, r - 1);
    for x in 0..n3 {
        let mut k = 0;
        for p in 0..r {
            for q in p + 1..r {
                // Pair (p, q) is root p's (q − 1)th and root q's pth.
                let of = |s: usize, at: usize| stacks[s * n3 * held + x * held + at];
                into[x * pairs + k] = c[p] * of(p, q - 1) + c[q] * of(q, p);
                k += 1;
            }
        }
    }
}

/// The average's right-hand sides at `weights` with the W′ term, from
/// every root's one-hot stacks and orbital gradients `g` (`count` a root);
/// F^\[x\] and root I's own at the mix `v`; and E_s^(x) + V_nn^x, at the
/// roots' `energies`, into `out`.
///
/// # Errors
/// `Unsupported` where two converged weights agree, by design: every pair
/// rotates at dynamic weights, and the fixed weights' eliminated term
/// (#3299) is root I's at e_I, not the mix v's with the W′ and W″
/// corrections, for which no derivation exists.
pub(super) fn combine(
    out: &mut CasscfDfHessianOutput,
    shared: &Shared,
    (weights, v, energies): (&[f64], &[f64], &[f64]),
    g: &[f64],
) -> Status {
    if let Some(((p, q), _)) = (0..weights.len())
        .flat_map(|p| (p + 1..weights.len()).map(move |q| (p, q)))
        .zip(rotating_pairs(weights))
        .find(|(_, rotates)| !rotates)
    {
        return Err(Error::unsupported(format!(
            "the {} step: the converged dynamic weights {weights:?} weigh roots {p} and {q} \
             alike: an eliminated pair at dynamic weights has no derived Hessian term, \
             and is refused by design",
            CasscfDfHessianStep::NAME
        )));
    }
    let Some(dw) = shared.options::<CasscfStep>().dynamic_weights()? else {
        return Ok(());
    };
    let (r, n3) = (weights.len(), 3 * shared.dims.n_atom);
    let count = out.rhs_orbital.len() / n3;
    let vnn = nuclear_repulsion_gradient(&shared.molecule);
    for (x, vnn) in vnn.iter().enumerate() {
        for s in 0..r {
            out.energy_x[s + r * x] = out.hamiltonian[x * r * r + s + r * s] + vnn;
        }
    }
    let [fock, orbital, ci, theta] = &out.roots;
    weighted(&mut out.rhs_orbital, orbital, weights);
    weighted(&mut out.rhs_ci, ci, weights);
    weighted_theta(&mut out.rhs_theta, theta, weights, n3);
    weighted(&mut out.fock, fock, v);
    let [root_orbital, root_ci, root_theta] = &mut out.root_rhs;
    weighted(root_orbital, orbital, v);
    weighted(root_ci, ci, v);
    weighted_theta(root_theta, theta, v, n3);
    // Σ_rs W′_rs E_s^(x) g_r on the average's orbital rows; none in the
    // control with the corrections off.
    if super::corrections_off() {
        return Ok(());
    }
    let coefficients = right_hand_side(dw, energies, &out.energy_x);
    for x in 0..n3 {
        let rows = &mut out.rhs_orbital[x * count..(x + 1) * count];
        for (s, g_s) in g.chunks_exact(count).enumerate() {
            let c = coefficients[s + r * x];
            rows.iter_mut().zip(g_s).for_each(|(to, g)| *to += c * g);
        }
    }
    Ok(())
}

/// With dynamic weights the mix's γ and Γ into `into`, through the
/// staging `h_rdms`, Σ_s v_s of the
/// roots' in `points` at the mix `v`, read root by root: [`fb_ci::rdm::rdm12`]
/// takes an average's weights alone, and v's may be negative.
///
/// # Errors
/// A read's.
pub(super) fn mix_rdms(
    h_rdms: &mut [Option<PinnedScratch<'_, f64>>; 2],
    held: &mut Held<'_>,
    points: &[PointRdms<'_>],
    v: &[f64],
    into: (&mut [f64], &mut [f64]),
) -> Status {
    let [h_rdm, h_rdm2] = h_rdms;
    let (a2, a4) = (into.0.len(), into.1.len());
    into.0.fill(0.0);
    into.1.fill(0.0);
    for (point, v_s) in points.iter().zip(v) {
        let on = held.gpu(GPU0).stream();
        let homes = (h_rdm.take(), h_rdm2.take());
        let (home, home2) = homes.0.zip(homes.1).expect("the RDMs' reads are home");
        let reads = on
            .download(home, &part(&point.gamma, 0, a2))?
            .join(on.download(home2, &part(&point.gamma2, 0, a4))?)?;
        let (g, g2) = turn_read!(reads)?;
        into.0
            .iter_mut()
            .zip(g.iter())
            .for_each(|(to, x)| *to += v_s * x);
        into.1
            .iter_mut()
            .zip(g2.iter())
            .for_each(|(to, x)| *to += v_s * x);
        (*h_rdm, *h_rdm2) = (Some(g), Some(g2));
    }
    Ok(())
}
