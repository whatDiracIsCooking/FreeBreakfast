//! `nevpt2_hessian_response`'s QD state's own (the step's doc;
//! `docs/nevpt2_hessian.md`, "The QD Hessian"), in a module of its own
//! beside the step's body, which would pass its length's cap with them:
//! W = R_P R_Pᵀ from the state's H_eff eigenvector, and ζ's xx share over
//! the Cartesians' columns at ζ's folded transition RDMs.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::third_derivative::Rotations;
use fb_mcscf::zeta_terms::xx::{self, Blocks};

use super::e_rho::{self, ERhoTenants};
use super::tenants::{Tenants, copy_up, down, up};
use crate::bus::Shared;
use crate::steps::GPU0;

/// A QD state's own tenants (`docs/nevpt2_hessian.md`, "The QD
/// Hessian"): the two directions and two partners of a partnered pair,
/// ζ's xx share's, and the polarized roots ζ's folded RDMs are taken at.
pub(super) struct QdTenants {
    /// The roots' weights, `[casscf] weights` resolved.
    pub(super) weights: Vec<f64>,
    /// A partnered pair's two directions, then their two partners, ḣ, Ḃ
    /// and every ċ_r each.
    pub(super) pair: [Span<f64>; 2],
    /// ζ's xx share's.
    pub(super) zeta: ZetaTenants,
    /// E_ρ's L_Ax and L_xx places'.
    pub(super) e_rho: ERhoTenants,
}

/// ζ's xx share's tenants, a QD state's.
pub(super) struct ZetaTenants {
    /// The share's own ([`xx::Spans`]).
    pub(super) xx: xx::Spans,
    /// The polarized roots c ± C S, their γ and Γ, and the RDMs' scratch,
    /// on gpu0.
    pub(super) roots: [Span<f64>; 4],
    /// Their host ends: the roots, then γ's and Γ's reads in turn.
    pub(super) h_roots: [Span<f64>; 2],
    /// The share's four blocks, `k²` each, on the host.
    pub(super) h_xx: Span<f64>,
}

/// The sizes a QD state's own tenants are laid out at.
pub(super) struct Shape<'a> {
    pub(super) dims: &'a EriDims,
    pub(super) sigma: &'a SigmaSpans,
    /// The strings.
    pub(super) sets: &'a (StringSet, StringSet),
    /// `(n_mo, n_core, n_act)`.
    pub(super) orbitals: (usize, usize, usize),
    /// The determinants a root.
    pub(super) dim: usize,
    /// The packed pairs.
    pub(super) count: usize,
    /// The coordinates.
    pub(super) k: usize,
}

/// [`QdTenants`] after what `device` and `pinned` already hold, at
/// `shape` and the roots at `weights`.
///
/// # Errors
/// [`xx::Spans::new`]'s and [`e_rho::layout`]'s.
pub(super) fn layout(
    device: &mut Layout,
    pinned: &mut Layout,
    shape: &Shape<'_>,
    weights: Vec<f64>,
) -> Result<QdTenants> {
    let Shape {
        dims,
        sigma,
        sets,
        orbitals,
        dim,
        count,
        k,
    } = *shape;
    let (m, a, q, r) = (orbitals.0, orbitals.2, dims.n_aux, weights.len());
    let rd = r * dim;
    let set = m * m + q * m * m + rd;
    let e_rho = e_rho::layout((device, pinned), sigma, sets, orbitals, (count, r, dim))?;
    Ok(QdTenants {
        e_rho,
        weights,
        pair: [2 * set, 2 * set].map(|l| device.span(l)),
        zeta: ZetaTenants {
            xx: xx::Spans::new((device, pinned), dims, sigma, orbitals, (r, k))?,
            roots: [rd, a * a, a.pow(4), rdm::scratch_len(a, dim)].map(|l| device.span(l)),
            h_roots: [rd, a.pow(4).max(a * a)].map(|l| pinned.span(l)),
            h_xx: pinned.span(4 * k * k),
        },
    })
}

/// The roots a body takes, a QD state's own tenants taken out of the
/// layout.
pub(super) struct Roots {
    /// `casscf`'s converged weights (the dynamic ones with
    /// `dynamic_weights_beta`); one root of weight 1 at one root.
    pub(super) weights: Vec<f64>,
    /// A partnered pair's spans, a QD state's.
    pub(super) pair: Option<[Span<f64>; 2]>,
    /// ζ's xx share's and E_ρ's places', a QD state's.
    pub(super) own: Option<(ZetaTenants, ERhoTenants)>,
    /// The root count.
    pub(super) n: usize,
    /// The rotations the operator makes parameters: every pair's of a QD
    /// state, the unequal ones' otherwise.
    pub(super) rotations: Rotations,
}

/// The [`Roots`] of `casscf`, a QD state's own tenants taken from `t`.
pub(super) fn roots(t: &mut Tenants, casscf: &crate::steps::casscf::CasscfOutput) -> Roots {
    if let Some(q) = t.qd.take() {
        Roots {
            n: q.weights.len(),
            own: Some((q.zeta, q.e_rho)),
            weights: casscf.weights().to_vec(),
            pair: Some(q.pair),
            rotations: Rotations::Every,
        }
    } else {
        Roots {
            weights: super::tenants::WEIGHTS.to_vec(),
            pair: None,
            own: None,
            n: 1,
            rotations: Rotations::Unequal,
        }
    }
}

/// What ζ's xx share is taken at, the same at the state's ζ and each
/// pair's.
pub(super) struct ZetaAt<'a> {
    pub(super) manager: &'a EriManager,
    pub(super) shared: &'a Shared,
    /// h and C on gpu0, the active space and its integrals at C, the
    /// strings and the roots.
    pub(super) point: &'a e_rho::Point<'a>,
    /// The `k` Cartesians' columns, the operator's layout at `Every`, on
    /// gpu0.
    pub(super) columns: &'a Part<'a, f64>,
}

/// ζ's xx share's tenants carved once ([`ZetaTenants`]), each host end
/// in its home between runs.
pub(super) struct Zeta<'l> {
    roots: [DeviceScratch<'l, f64>; 4],
    h_roots: Option<PinnedScratch<'l, f64>>,
    h_rdms: Option<PinnedScratch<'l, f64>>,
    xx: xx::Tenants<'l>,
    h_xx: PinnedScratch<'l, f64>,
}

impl<'l> Zeta<'l> {
    /// `q` carved from `scratch`.
    pub(super) fn carve(q: ZetaTenants, scratch: &'l Lease<'_>) -> Self {
        let [h_roots, h_rdms] = q.h_roots.map(|span| Some(scratch.pinned(GPU0, span)));
        Self {
            roots: q.roots.map(|span| scratch.device(GPU0, span)),
            h_roots,
            h_rdms,
            xx: q.xx.carve(scratch),
            h_xx: scratch.pinned(GPU0, q.h_xx),
        }
    }

    /// ζ's xx share over `at`'s `k` Cartesians' columns, `k × k`
    /// row-major at `x k + y`, hartree/bohr².
    ///
    /// [`Tenants::blocks`](fb_mcscf::zeta_terms::xx::Tenants::blocks)'
    /// total at ζ's folded transition RDMs Σ_{r<s} ζ_sr T^(sr), taken here
    /// as half the difference of the average RDMs (weights 1/n) of the
    /// polarized roots c ± C S, S = (n/4) 𝒵, 𝒵 the symmetric matrix of the
    /// ζ with a zero diagonal (`fb_mcscf::zeta_terms`, "The polarized
    /// roots"). `pairs` is a ζ pair matrix, ζ_sr at `r + n s` for r < s,
    /// `nevpt2_response`'s or a coupling pair's. Hands back the share
    /// beside the largest of the products its blocks subtract.
    ///
    /// # Errors
    /// An enqueue's, a copy's, a read's or the share's failure.
    pub(super) fn xx(
        &mut self,
        held: &mut Held<'_>,
        sigma: &mut Sigma<'_>,
        at: &ZetaAt<'_>,
        pairs: &[f64],
    ) -> Result<(Vec<f64>, f64)> {
        let (manager, shared, columns) = (at.manager, at.shared, at.columns);
        let ((h, c), roots) = (at.point.h_c, at.point.roots);
        let (strings, active) = (at.point.strings, at.point.active);
        let (n, n_act) = (at.point.weights.len(), at.point.space.1);
        let rd = roots.len();
        let dim = rd / n.max(1);
        let k = 3 * shared.dims.n_atom;
        let (a2, a4) = (n_act * n_act, n_act.pow(4));
        // ζ a pair r < s in row order, and S = (n/4) 𝒵.
        let zeta: Vec<f64> = (0..n)
            .flat_map(|r| (r + 1..n).map(move |s| (r, s)))
            .map(|(r, s)| pairs[r + n * s])
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "a root count")]
        let scale = n as f64 / 4.0;
        let s_of = |r: usize, s: usize| match r.cmp(&s) {
            std::cmp::Ordering::Less => scale * pairs[r + n * s],
            std::cmp::Ordering::Greater => scale * pairs[s + n * r],
            std::cmp::Ordering::Equal => 0.0,
        };
        let [polarized, gamma, gamma2, rdm_scratch] = &mut self.roots;
        let h_roots = self.h_roots.take().expect("the roots' host end is home");
        let h_roots = down(held, h_roots, &roots, rd)?;
        let c0: Vec<f64> = h_roots[..rd].to_vec();
        #[expect(clippy::cast_precision_loss, reason = "a root count")]
        #[expect(clippy::disallowed_macros, reason = "the n roots' weights on the host")]
        let average = vec![1.0 / n as f64; n];
        let mut end = Some(h_roots);
        let mut halves: Vec<Vec<f64>> = Vec::new();
        for sign in [1.0, -1.0] {
            // Root r of c ± C S: c_r ± Σ_s c_s S_sr.
            let mut plus = end.take().expect("the roots' host end is home");
            for r in 0..n {
                for i in 0..dim {
                    let turned: f64 = (0..n).map(|s| c0[s * dim + i] * s_of(s, r)).sum();
                    plus[r * dim + i] = c0[r * dim + i] + sign * turned;
                }
            }
            end = Some(up(held, plus, rd, &mut *polarized)?);
            rdm::rdm12(
                held.gpu(GPU0),
                strings,
                CiLayout::Full,
                &average,
                &part(&*polarized, 0, rd),
                &mut *gamma,
                &mut *gamma2,
                &mut *rdm_scratch,
            )?;
            let read = self.h_rdms.take().expect("the RDMs' host end is home");
            let read = down(held, read, &*gamma, a2)?;
            let first = read[..a2].to_vec();
            let read = down(held, read, &*gamma2, a4)?;
            let half: Vec<f64> = (first.into_iter())
                .chain(read[..a4].iter().copied())
                .collect();
            self.h_rdms = Some(read);
            halves.push(half);
        }
        self.h_roots = end;
        let folded: Vec<f64> = (halves[0].iter().zip(&halves[1]))
            .map(|(p, m)| 0.5 * (p - m))
            .collect();
        let read = self.h_rdms.take().expect("the RDMs' host end is home");
        let read = copy_up(held, read, &folded[..a2], &mut *gamma)?;
        self.h_rdms = Some(copy_up(held, read, &folded[a2..], &mut *gamma2)?);
        let (orbital, rest) = self.h_xx.split_at_mut(k * k);
        let (ci, rest) = rest.split_at_mut(k * k);
        let (orbital_ci, total) = rest.split_at_mut(k * k);
        let pieces = self.xx.blocks(
            manager,
            (&shared.dims.eri, &shared.basis),
            held,
            (sigma, strings),
            (h, c, roots),
            active,
            (&zeta, (part(&*gamma, 0, a2), part(&*gamma2, 0, a4))),
            columns,
            &mut Blocks {
                orbital,
                ci,
                orbital_ci,
                total: &mut total[..k * k],
            },
        )?;
        let xx = (0..k * k).map(|xy| total[xy / k + k * (xy % k)]).collect();
        Ok((xx, pieces))
    }
}
