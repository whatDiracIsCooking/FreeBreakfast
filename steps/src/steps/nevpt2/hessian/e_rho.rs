//! E_ρ's two response places of a QD state (`docs/nevpt2_hessian.md`,
//! "The QD Hessian"), `nevpt2_hessian_response`'s, in a module of their
//! own beside the step's body, which would pass its length's cap with
//! them: the CP right-hand side at ρ against x in both orders (L_Ax) and
//! x_Aᵀ H̃_ρ x_B (L_xx), by
//! [`share`](fb_mrpt::nevpt2::hessian_share::share) over the CASSCF's
//! relaxed operator at ρ's RDMs and Fock moved to ρ
//! ([`RelaxedHessian::at_weights`]). Its third place, E_xy at ρ, is
//! `DfHessian<Casscf>`'s explicit pass.

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::fock;
use fb_mcscf::hessian::{self, Blocking};
use fb_mcscf::relaxed_hessian::{Responding, Response};
use fb_mcscf::sa_terms::Rhs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::hessian_share::coupling;

use crate::bus::Shared;
use crate::steps::GPU0;

mod piece;

/// The columns of x the operator's coupled product takes at a time: one,
/// whose block's J/K call is the least the step already demands
/// (`EriManager::jk_least` at two densities).
const COLUMNS: usize = 1;

/// E_ρ's places' own tenants on gpu0 and their host ends: H's store and
/// block, a second sigma the response sets to H′, the response's, the
/// Fock's scratch, the product's columns and rows; pinned, H's diagonal,
/// the Fock's energies, h_eff and (tu|vw) for the sigma's H₀ and its
/// staging, and the product's host end.
pub(super) struct ERhoTenants {
    store: Span<f64>,
    block: hessian::Block,
    response_sigma: SigmaSpans,
    response: Response,
    fock: Span<f64>,
    columns: [Span<f64>; 2],
    h_hessian: Span<f64>,
    h_energy: Span<f64>,
    h_integrals: [Span<f64>; 2],
    h_staging: Span<f64>,
    h_io: Span<f64>,
}

/// [`ERhoTenants`] after what `device` and `pinned` already hold, at
/// `(n_ao, n_core, n_act)` orbitals (`n_mo = n_ao`), the strings `sets`
/// the sigma `sigma` is laid out over, `count` packed pairs and `r` roots
/// of `dim` determinants.
///
/// # Errors
/// [`SigmaSpans::new`]'s.
pub(super) fn layout(
    (device, pinned): (&mut Layout, &mut Layout),
    sigma: &SigmaSpans,
    sets: &(StringSet, StringSet),
    (n, nc, a): (usize, usize, usize),
    (count, r, dim): (usize, usize, usize),
) -> Result<ERhoTenants> {
    let m = n;
    let store = device.span(hessian::store_len(n, m, nc, a));
    let block = hessian::Block::new(device, (n, m, nc, a), COLUMNS);
    let response_sigma = SigmaSpans::new(device, &sets.0, &sets.1)?;
    let response = Response::new(
        device,
        pinned,
        sigma,
        (&sets.0, &sets.1),
        (m, nc, a),
        (r, COLUMNS),
    )
    .deflating(device, pinned);
    let fock = device.span(fock::scratch_len(n, m, a));
    let column = COLUMNS * (count + r * dim);
    Ok(ERhoTenants {
        store,
        block,
        response_sigma,
        response,
        fock,
        columns: [column, column].map(|l| device.span(l)),
        h_hessian: pinned.span(hessian::host_len(m, nc, a)),
        h_energy: pinned.span(2),
        h_integrals: [a * a, a.pow(4)].map(|l| pinned.span(l)),
        h_staging: pinned.span(sigma.staging_len()),
        h_io: pinned.span(column),
    })
}

/// The point E_ρ's places are taken at: h and C on gpu0, the core and
/// active orbitals' counts, the active-space integrals and the core
/// energy at C, the strings and the roots, their averaged weights and
/// energies.
pub(super) struct Point<'a> {
    pub(super) h_c: (Part<'a, f64>, Part<'a, f64>),
    pub(super) space: (usize, usize),
    pub(super) active: (f64, &'a ActiveSpaceInto<'a>),
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) roots: Part<'a, f64>,
    pub(super) weights: &'a [f64],
    pub(super) energies: &'a [f64],
}

/// The scratch E_ρ's places share with the step's point, theirs once the
/// point's are read: γ, Γ, the RDMs' scratch and the four Fock tenants.
pub(super) struct Reused<'s, 'l> {
    pub(super) rdms: [&'s mut DeviceScratch<'l, f64>; 3],
    pub(super) matrices: [&'s mut DeviceScratch<'l, f64>; 4],
}

/// Where E_ρ's places are taken: at a mixture ρ through its own operator
/// and right-hand side; at dynamic weights' mix v, whose entries may be
/// negative, Σ_s v_s of each root's one-hot piece with none
/// (`docs/nevpt2_hessian.md`, "Dynamic weights"); at a coupling's
/// trace-0 ρ = diag W^PQ through
/// [`coupling`](fb_mrpt::nevpt2::hessian_share::coupling) over the
/// one-hot pieces [`ERho::hot`] gave, a root's after another; and at a
/// state's mix v over those pieces, Σ_s v_s of each, the coupling pairs'
/// path at (P, P).
pub(super) enum Rho<'a> {
    /// A mixture's.
    Mixture(&'a [f64]),
    /// Dynamic weights' mix.
    Mix(&'a [f64]),
    /// A coupling's, beside the one-hot pieces.
    Coupling(&'a [f64], &'a [Vec<f64>]),
    /// Dynamic weights' mix, beside the one-hot pieces.
    Pieces(&'a [f64], &'a [Vec<f64>]),
}

/// E_ρ's places' tenants carved once ([`ERhoTenants`]), each host end in
/// its home between runs, beside the scratch they share with the step's
/// point.
pub(super) struct ERho<'s, 'l> {
    store: DeviceScratch<'l, f64>,
    blocking: Blocking<'l>,
    response_sigma: Sigma<'l>,
    responding: Responding<'l>,
    fock: DeviceScratch<'l, f64>,
    columns: [DeviceScratch<'l, f64>; 2],
    h_hessian: Option<PinnedScratch<'l, f64>>,
    h_energy: Option<PinnedScratch<'l, f64>>,
    h_integrals: Option<[PinnedScratch<'l, f64>; 2]>,
    h_staging: Option<PinnedScratch<'l, f64>>,
    io: Option<PinnedScratch<'l, f64>>,
    reuse: Reused<'s, 'l>,
}

/// x, `(x_o, x_c, x_t)`, the CP columns' orbital and CI parts and every
/// pair's θ over the Cartesians (`third_derivative`'s layout at every
/// pair), beside `count` pairs and `rows` CI rows a column.
pub(super) type X<'a> = ((&'a [f64], &'a [f64], &'a [f64]), (usize, usize));

impl<'s, 'l> ERho<'s, 'l> {
    /// `t` carved from `scratch`, beside the point's `reuse`.
    pub(super) fn carve(t: ERhoTenants, scratch: &'l Lease<'_>, reuse: Reused<'s, 'l>) -> Self {
        let pinned = |s| Some(scratch.pinned(GPU0, s));
        Self {
            store: scratch.device(GPU0, t.store),
            blocking: t.block.carve(scratch),
            response_sigma: t.response_sigma.carve(scratch, GPU0),
            responding: t.response.carve(scratch),
            fock: scratch.device(GPU0, t.fock),
            columns: t.columns.map(|s| scratch.device(GPU0, s)),
            h_hessian: pinned(t.h_hessian),
            h_energy: pinned(t.h_energy),
            h_integrals: Some(t.h_integrals.map(|s| scratch.pinned(GPU0, s))),
            h_staging: pinned(t.h_staging),
            io: pinned(t.h_io),
            reuse,
        }
    }

    /// E_ρ's L_Ax and L_xx (the module's doc) at `rho`, each `k × k`
    /// row-major at `a k + b` over x's `k` Cartesian columns,
    /// hartree/bohr²; `rhs` the CP right-hand side at ρ, `[orbital, ci,
    /// theta]` a column a coordinate (Θ every pair r < s, zero where ρ's
    /// two weights are equal), of which the first `k` columns are read:
    /// `DfHessian<Casscf>`'s root stacks, or at a coupling its pair's.
    ///
    /// # Errors
    /// `InvalidConfig` for a ρ that is not a mixture
    /// ([`mixture`](fb_mrpt::nevpt2::hessian_share::mixture)) or, at a
    /// coupling, of trace other than 0 ([`coupling`]); an enqueue's, a
    /// copy's, a read's, the Fock's, H's or the product's failure.
    #[expect(clippy::float_cmp, reason = "a one-hot weight is the literal 1.0")]
    pub(super) fn places(
        &mut self,
        (manager, shared): (&EriManager, &Shared),
        held: &mut Held<'_>,
        (point, sigma): (&Point<'_>, &mut Sigma<'_>),
        rho: &Rho<'_>,
        ((x_o, x_c, x_t), (count, rows)): X<'_>,
        rhs: [&[f64]; 3],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let k = x_o.len() / count.max(1);
        let x = ((x_o, x_c, x_t), (count, rows));
        let [rhs_o, rhs_c, rhs_t] = rhs;
        let at = match rho {
            Rho::Mixture(rho) | Rho::Mix(rho) | Rho::Coupling(rho, _) | Rho::Pieces(rho, _) => *rho,
        };
        let r = at.len();
        let every = r * r.saturating_sub(1) / 2;
        // The right-hand side's Θ every pair's: a mixture's zero where ρ's
        // pair is equal, a coupling's Σ_s ρ_s of the one-hot ones, as kept.
        let rotates: Vec<bool> = match rho {
            Rho::Coupling(..) | Rho::Pieces(..) => (0..every).map(|_| true).collect(),
            _ => rotating_pairs(at).collect(),
        };
        let rhs_theta: Vec<f64> = (rhs_t[..k * every].iter().enumerate())
            .map(|(i, v)| if rotates[i % every.max(1)] { *v } else { 0.0 })
            .collect();
        let both = match rho {
            // ρ itself with its right-hand side, Θ cut to the pairs that
            // rotate at ρ, as `share` reads it.
            Rho::Mixture(rho) => {
                let theta: Vec<f64> = (rhs_theta.iter().enumerate())
                    .filter_map(|(i, v)| rotates[i % every.max(1)].then_some(*v))
                    .collect();
                let rhs = Rhs {
                    orbital: &rhs_o[..k * count],
                    ci: &rhs_c[..k * rows],
                    theta: &theta,
                    weights: rho,
                };
                self.piece((manager, shared), held, (point, sigma), rho, x, Some(&rhs))?
            }
            Rho::Mix(v) => {
                let hot = self.hot((manager, shared), held, (point, sigma), r, x)?;
                mixed(v, &hot, k)
            }
            Rho::Pieces(v, hot) => mixed(v, hot, k),
            Rho::Coupling(rho, hot) => coupling(rho, k, |e| {
                let s = e.iter().position(|&w| w == 1.0).unwrap_or_default();
                Ok(hot[s].clone())
            })?,
        };

        // L_Ax alone, G_ρ^a · x^b + G_ρ^b · x^a; L_xx the rest.
        let dot = |u: &[f64], w: &[f64]| u.iter().zip(w).map(|(p, q)| p * q).sum::<f64>();
        let g = |a: usize, b: usize| {
            dot(&rhs_o[a * count..][..count], &x_o[b * count..][..count])
                + dot(&rhs_c[a * rows..][..rows], &x_c[b * rows..][..rows])
                + dot(&rhs_theta[a * every..][..every], &x_t[b * every..][..every])
        };
        let cp: Vec<f64> = (0..k * k)
            .map(|ab| g(ab / k, ab % k) + g(ab % k, ab / k))
            .collect();
        // At a mixture `share` added L_Ax to L_xx; the one-hot pieces had
        // none.
        let root_hessian = match rho {
            Rho::Mixture(_) => both.iter().zip(&cp).map(|(s, p)| s - p).collect(),
            Rho::Mix(_) | Rho::Coupling(..) | Rho::Pieces(..) => both,
        };
        Ok((cp, root_hessian))
    }

    /// Each of `r` roots' one-hot piece of L_xx, the share at e_s with no
    /// right-hand side, `k × k` each ([`Self::places`]' layout).
    ///
    /// # Errors
    /// [`Self::places`]'.
    pub(super) fn hot(
        &mut self,
        (manager, shared): (&EriManager, &Shared),
        held: &mut Held<'_>,
        (point, sigma): (&Point<'_>, &mut Sigma<'_>),
        r: usize,
        x: X<'_>,
    ) -> Result<Vec<Vec<f64>>> {
        (0..r)
            .map(|s| {
                let e: Vec<f64> = (0..r).map(|q| f64::from(u8::from(q == s))).collect();
                self.piece((manager, shared), held, (point, sigma), &e, x, None)
            })
            .collect()
    }
}

/// Σ_s v_s `hot[s]`, each `k × k`.
fn mixed(v: &[f64], hot: &[Vec<f64>], k: usize) -> Vec<f64> {
    let mut sum: Vec<f64> = (0..k * k).map(|_| 0.0).collect();
    for (piece, w) in hot.iter().zip(v) {
        sum.iter_mut().zip(piece).for_each(|(s, p)| *s += w * p);
    }
    sum
}
