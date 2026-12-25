//! `DfHessian<Casscf>`'s pass at each coupling's W^PQ under
//! [`CouplingPairs`] (`docs/nevpt2_hessian.md`, "The QD Hessian"): the
//! body ([`super::body::pass`]) as a function of its inputs, at each
//! pair's kept (Z, z, Θ) and ζ (`nevpt2_eigenvector_response`'s
//! [`CouplingPair`](crate::steps::nevpt2::hessian::eigenvector::CouplingPair)).
//!
//! The pass is affine in its weights ω, its pieces X(ω) = Σ_s ω_s X(e_s)
//! at Σ ω = 1, and linear in the multipliers, so at a pair's trace-0 ρ =
//! diag W^PQ
//!
//! ```text
//! X(ρ; z, ζ) = Σ_s ρ_s X(e_s) + X(w; z, ζ) − Σ_s w_s X(e_s)
//! ```
//!
//! w the average's weights, at which every pair of unequal weights
//! rotates and so keeps its Θ: Σ_s ρ_s X(e_s) through
//! [`hessian_share::coupling`]'s one-hot pieces (the core at weight 0),
//! the one-hot passes the pairs share run once without multipliers. The
//! pieces so are E_xy's, W_PQ and D and W; ζ's shares are the pass at w's
//! alone. The CP right-hand side at ρ is linear in ρ and free of the
//! multipliers, Σ_s ρ_s RHS(e_s) from the same one-hot passes, which
//! E_ρ's L_Ax at the pair reads. The pairs' passes run before the state's own, into the same
//! targets, each pair's parts copied out; the state's own pieces are
//! rebuilt the same way at its ρ, (Z, z, Θ) and ζ
//! ([`DfHessianOutput::coupling_state`]), which its own pass gives
//! directly.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part_mut};
use fb_core_gpu::flow::{Held, Request, Step, View};
use fb_core_gpu::turn_read;
use fb_mcscf::df_hessian::{BodyTenants, ResponseZ};
use fb_mcscf::nevpt2::hessian_share;

use super::body::{pass, zeta_of};
use crate::bus::MainBus;
use crate::files::{File, HostArray};
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::{DfHessian, DfHessianOutput};
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;

/// What a reader asks of `df_hessian` beside a QD `[nevpt2]`: with
/// `true` its parts at every pair's W^PQ beside the state's, which
/// h^AB_PQ reads (`docs/nevpt2_hessian.md`, "The QD Hessian"). Folded by
/// union; absent, the step is as without a reader.
///
/// ```
/// use fb_core_gpu::flow::Request;
/// use fb_steps::CouplingPairs;
///
/// let mut folded = CouplingPairs::default();
/// folded.fold(CouplingPairs(true));
/// folded.fold(CouplingPairs(false));
/// assert_eq!(folded, CouplingPairs(true));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CouplingPairs(pub bool);

impl Request for CouplingPairs {
    fn fold(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// The files of each pair's parts, [`Coupling::pairs`]' order, each
/// `pairs ×` a pair's length in C order.
pub(super) const FILES: [&str; 8] = [
    "casscf_pair_explicit_hessian.npy",
    "casscf_pair_hessian_metric_weight.npy",
    "casscf_pair_hessian_densities.npy",
    "casscf_pair_zeta_skeleton.npy",
    "casscf_pair_zeta_mixed.npy",
    "casscf_pair_root_rhs_orbital.npy",
    "casscf_pair_root_rhs_ci.npy",
    "casscf_pair_root_rhs_theta.npy",
];

/// The parts a pair's own pass gives, [`FILES`]' first; the rest are the
/// root right-hand side's, rebuilt.
const PASSED: usize = 5;

/// The pairs' state under [`CouplingPairs`]: every pair's parts, a pair
/// after another in row order; the one-hot passes' pieces, a root after
/// another; gpu0's z and its pinned end.
pub(crate) struct Coupling {
    /// E_xy's pieces, W_PQ, D then W, ζ's ∂²T/∂R∂R and ∂²T/∂R∂λ, the
    /// root right-hand side's orbital, CI and Θ stacks.
    pub(crate) pairs: [HeapBuf<f64>; FILES.len()],
    /// The state's own E_xy pieces, W_PQ, D then W and root right-hand
    /// side rebuilt the pairs' way at its ρ, (Z, z, Θ) and ζ, which its
    /// own pass checks.
    state: [HeapBuf<f64>; 6],
    hot: [HeapBuf<f64>; 6],
    z: [DeviceBuf<f64>; 2],
    /// Θ at the one-hot passes, zero every pair.
    theta: HeapBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

/// The [`Coupling`] of `pairs` pairs beside `out`, whose shapes it
/// takes, `(count, ci)` Z's and z's lengths.
pub(super) fn new(
    budget: &Budget<'_>,
    out: &DfHessianOutput,
    pairs: usize,
    (count, ci): (usize, usize),
) -> Coupling {
    let r = out.one_hot.len();
    let [o, c, t] = out.root_rhs.each_ref().map(|b| b.len());
    let (terms, w_pq, densities) = (out.terms.len(), out.w_pq.len(), out.densities.len());
    let lens = [
        terms,
        w_pq,
        densities,
        out.zeta[0].len(),
        out.zeta[1].len(),
        o,
        c,
        t,
    ];
    let hot = [terms, w_pq, densities, o, c, t];
    Coupling {
        pairs: lens.map(|len| budget.heap(pairs * len)),
        state: hot.map(|len| budget.heap(len)),
        hot: hot.map(|len| budget.heap(r * len)),
        z: [count, ci].map(|len| budget.device(GPU0, len)),
        theta: budget.heap(pairs),
        staging: Some(budget.pinned(GPU0, count.max(ci))),
    }
}

/// The refusal of [`CouplingPairs`] where it has no pairs.
///
/// # Errors
/// `Unsupported` beside no QD `[nevpt2]` and with dynamic weights.
pub(super) fn refused(qd: bool, dynamic: bool) -> Status {
    if !qd || dynamic {
        return Err(Error::unsupported(format!(
            "the {} step: the coupling pairs' parts are a QD [nevpt2] state's at fixed weights",
            DfHessian::<Casscf>::NAME
        )));
    }
    Ok(())
}

/// Every pair's parts into `out`'s [`Coupling`] (the module's doc),
/// nothing without one.
///
/// # Errors
/// `InvalidConfig` with no `nevpt2_eigenvector_response` keeping the
/// pairs, and [`hessian_share::coupling`]'s refusal of a ρ; [`pass`]'s,
/// an upload's failure.
pub(super) fn run(
    out: &mut DfHessianOutput,
    view: &View<'_, MainBus, DfHessian<Casscf>>,
    held: &mut Held<'_>,
    tenants: &mut BodyTenants<'_>,
) -> Status {
    let Some(mut c) = out.coupling.take() else {
        return Ok(());
    };
    let got = pairs(&mut c, out, view, held, tenants);
    out.coupling = Some(c);
    got
}

/// [`run`]'s body over `c`.
fn pairs(
    c: &mut Coupling,
    out: &mut DfHessianOutput,
    view: &View<'_, MainBus, DfHessian<Casscf>>,
    held: &mut Held<'_>,
    tenants: &mut BodyTenants<'_>,
) -> Status {
    let Some(ev) = view.read_optional(Nevpt2EigenvectorResponseStep) else {
        return Err(Error::config(format!(
            "the {} step: the coupling pairs' multipliers are nevpt2_eigenvector_response's, \
             which the plan does not hold",
            DfHessian::<Casscf>::NAME
        )));
    };
    let casscf = view.read(CasscfStep);
    let w = casscf.weights();
    let r = out.one_hot.len();
    c.theta.fill(0.0);

    // X(e_s) a root, without multipliers.
    for s in 0..r {
        upload(c, held, [&[], &[]])?;
        out.one_hot.fill(0.0);
        out.one_hot[s] = 1.0;
        let z = ResponseZ {
            device: (&c.z[0], &c.z[1]),
            theta: &c.theta,
        };
        pass(out, view, held, tenants, (Some(z), None, None))?;
        for (hot, part) in c.hot.iter_mut().zip(pieces(out)) {
            hot[s * part.len()..(s + 1) * part.len()].copy_from_slice(part);
        }
    }

    // A pair's X(w; z, ζ), then Σ_s (ρ_s − w_s) X(e_s) onto it.
    let (_, vectors) = ev.spectrum();
    let pairs = r * (r - 1) / 2;
    let at_pairs = (0..r).flat_map(|p| (p + 1..r).map(move |q| (p, q)));
    for (at, (p, q)) in at_pairs.enumerate() {
        let pair = ev.pair(at).ok_or_else(|| {
            Error::config(format!(
                "the {} step: nevpt2_eigenvector_response keeps no pair {at}",
                DfHessian::<Casscf>::NAME
            ))
        })?;
        let rho: Vec<f64> = (0..r)
            .map(|s| vectors[s + r * p] * vectors[s + r * q])
            .collect();
        upload(c, held, [pair.z, pair.z_ci])?;
        out.one_hot.copy_from_slice(w);
        let zeta = zeta_of(pair.zeta, r);
        let z = ResponseZ {
            device: (&c.z[0], &c.z[1]),
            theta: pair.theta,
        };
        pass(out, view, held, tenants, (Some(z), Some(&zeta), None))?;
        for (k, part) in parts_of(out).into_iter().enumerate() {
            let len = part.len();
            c.pairs[k][at * len..(at + 1) * len].copy_from_slice(part);
        }
        let [terms, w_pq, densities, _, _, o, ci, t] = &mut c.pairs;
        let [terms, w_pq, densities, o, ci, t] = [terms, w_pq, densities, o, ci, t].map(|p| {
            let len = p.len() / pairs;
            &mut p[at * len..(at + 1) * len]
        });
        rebuild(&c.hot, (&rho, w), sides(out), [terms, w_pq, densities])?;
        rhs_at(&c.hot[3..], &rho, [o, ci, t]);
    }

    // The state's own: at w with its (Z, z, Θ) and ζ, rebuilt at its ρ.
    let Some(l) = view.read_optional(Nevpt2ResponseStep) else {
        return Ok(());
    };
    out.one_hot.copy_from_slice(w);
    let zeta = zeta_of(l.pairs(0).unwrap_or_default(), r);
    let z = ResponseZ {
        device: l.multipliers(),
        theta: l.theta(0),
    };
    pass(out, view, held, tenants, (Some(z), Some(&zeta), None))?;
    for (into, part) in c.state.iter_mut().zip(pieces(out)) {
        into.copy_from_slice(part);
    }
    // Σ ρ = 1 = Σ w, so the one-hot share is at ρ − w, of trace 0, with
    // nothing more to take off; the right-hand side is Σ_s ρ_s RHS(e_s).
    let off: Vec<f64> = l.mix(0).iter().zip(w).map(|(p, w)| p - w).collect();
    let [terms, w_pq, densities, o, ci, t] = c.state.each_mut().map(|p| &mut p[..]);
    rebuild(&c.hot, (&off, &[]), sides(out), [terms, w_pq, densities])?;
    rhs_at(&c.hot[3..], l.mix(0), [o, ci, t]);
    Ok(())
}

/// The root right-hand side's stacks at ρ into `into`, `Σ_s ρ_s
/// RHS(e_s)`, RHS(e_s) `hot`'s a root after another.
fn rhs_at(hot: &[HeapBuf<f64>], rho: &[f64], into: [&mut [f64]; 3]) {
    for (hot, into) in hot.iter().zip(into) {
        let len = into.len();
        into.fill(0.0);
        for (s, &p) in rho.iter().enumerate() {
            let of = &hot[s * len..(s + 1) * len];
            into.iter_mut().zip(of).for_each(|(v, h)| *v += p * h);
        }
    }
}

/// Every part a pass gives, [`FILES`]' order.
fn parts_of(out: &DfHessianOutput) -> [&[f64]; PASSED] {
    [
        &out.terms,
        &out.w_pq,
        &out.densities,
        &out.zeta[0],
        &out.zeta[1],
    ]
}

/// `Σ_s ρ_s X(e_s) − Σ_s w_s X(e_s)` onto each of `into`'s pieces at w,
/// ρ of trace 0 and the second sum over `w`'s roots alone (none for an
/// empty `w`), X(e_s) `hot`'s, a piece's square blocks of `sides`' sides:
/// an E_xy piece, W_PQ, D, W.
///
/// # Errors
/// [`hessian_share::coupling`]'s refusal of ρ.
fn rebuild(
    hot: &[HeapBuf<f64>],
    (rho, w): (&[f64], &[f64]),
    sides: [usize; 3],
    into: [&mut [f64]; 3],
) -> Status {
    for ((hot, n), into) in hot.iter().zip(sides).zip(into) {
        let len = into.len();
        for (b, block) in into.chunks_exact_mut(n * n).enumerate() {
            let of = |s: usize| &hot[s * len + b * n * n..s * len + (b + 1) * n * n];
            let one = |e: &[f64]| {
                let s = e.iter().position(|&x| x == 1.0).unwrap_or_default();
                Ok(of(s).to_vec())
            };
            let share = hessian_share::coupling(rho, n, one)?;
            block.iter_mut().zip(&share).for_each(|(v, x)| *v += x);
            for (s, &ws) in w.iter().enumerate() {
                block.iter_mut().zip(of(s)).for_each(|(v, h)| *v -= ws * h);
            }
        }
    }
    Ok(())
}

/// The pieces the one-hot passes give, E_xy's, W_PQ and D then W, and
/// the root right-hand side's stacks.
fn pieces(out: &DfHessianOutput) -> [&[f64]; 6] {
    let [o, c, t] = &out.root_rhs;
    [&out.terms, &out.w_pq, &out.densities, o, c, t]
}

/// The sides of [`pieces`]' square blocks: 3 n_atom, n_aux, n_ao.
fn sides(out: &DfHessianOutput) -> [usize; 3] {
    let side = |len: usize, blocks: usize| (len / blocks).isqrt();
    [
        side(out.terms.len(), super::TERMS.len()),
        side(out.w_pq.len(), 1),
        side(out.densities.len(), 2),
    ]
}

/// `from` onto gpu0's z, zero past each, through the pinned end.
fn upload(c: &mut Coupling, held: &mut Held<'_>, from: [&[f64]; 2]) -> Status {
    for (buf, from) in c.z.iter_mut().zip(from) {
        let len = buf.len();
        // Each upload's wait hands the end back before the next takes it.
        let mut end = c.staging.take().expect("the pinned end is home");
        let head = from.len().min(len);
        end[..head].copy_from_slice(&from[..head]);
        end[head..len].fill(0.0);
        let on = held.gpu(GPU0).stream();
        c.staging = Some(turn_read!(on.upload(&mut part_mut(buf, 0, len), end)?)?);
    }
    Ok(())
}

/// Each pair's parts' files, kept at the request ([`File::kept`]), at
/// `pairs` pairs of `lens`' lengths.
pub(super) fn files(lens: [usize; FILES.len()], pairs: usize) -> Vec<File<DfHessianOutput>> {
    let arrays: [HostArray<DfHessianOutput>; FILES.len()] = [
        (|o| part(o, 0), |o| part_mut_of(o, 0)),
        (|o| part(o, 1), |o| part_mut_of(o, 1)),
        (|o| part(o, 2), |o| part_mut_of(o, 2)),
        (|o| part(o, 3), |o| part_mut_of(o, 3)),
        (|o| part(o, 4), |o| part_mut_of(o, 4)),
        (|o| part(o, 5), |o| part_mut_of(o, 5)),
        (|o| part(o, 6), |o| part_mut_of(o, 6)),
        (|o| part(o, 7), |o| part_mut_of(o, 7)),
    ];
    (FILES.into_iter().zip(lens).zip(arrays))
        .map(|((name, len), array)| {
            File::host(name, Vec::from([pairs, len]), true, array).kept(|o| o.coupling.is_some())
        })
        .collect()
}

/// Every pair's part `k`, empty without [`CouplingPairs`].
fn part(o: &DfHessianOutput, k: usize) -> &[f64] {
    o.coupling.as_ref().map_or(&[], |c| &c.pairs[k])
}

/// [`part`] to load into.
fn part_mut_of(o: &mut DfHessianOutput, k: usize) -> &mut [f64] {
    o.coupling.as_mut().map_or(&mut [], |c| &mut c.pairs[k])
}

impl DfHessianOutput {
    /// At [`CouplingPairs`] every pair's parts, a pair
    /// after another in row order: E_xy's pieces, W_PQ, D then W, ζ's
    /// ∂²T/∂R∂R and ∂²T/∂R∂λ, and the root right-hand side's orbital, CI
    /// and Θ stacks at the pair's ρ, [`Self::root_rhs`]' layout; none
    /// without it.
    #[must_use]
    pub fn coupling_pairs(&self) -> Option<[&[f64]; FILES.len()]> {
        (self.coupling.as_ref()).map(|c| c.pairs.each_ref().map(|p| &p[..]))
    }

    /// At [`CouplingPairs`] the state's own E_xy pieces, W_PQ, D then W
    /// and root right-hand side's three stacks rebuilt the pairs' way (the
    /// module's doc), which the state's own pass gives directly; none
    /// without it.
    #[must_use]
    pub fn coupling_state(&self) -> Option<[&[f64]; 6]> {
        (self.coupling.as_ref()).map(|c| c.state.each_ref().map(|p| &p[..]))
    }
}
