//! Computes what a nonadiabatic coupling between roots I and J of a state
//! average adds to the Lagrangian's densities, on gpu0.
//!
//! It is the port of `cpp-final:src/mcscf/transition` and of the pair's part
//! of `cpp-final:src/mcscf/nac` (`docs/casscf_gradient.md`, "The coupling").
//!
//! ```text
//! d_IJ = ⟨I|∂J/∂R⟩ = h_IJ / (E_J − E_I) + d^CSF_IJ
//! ```
//!
//! (bra, ket) = (I, J) is PySCF's `kernel(state=(I, J))`, so d_IJ = −d_JI,
//! h_IJ = h_JI, d^CSF_IJ = −d^CSF_JI; d_IJ changes sign with either root's
//! CI phase, and nothing here fixes a phase.
//!
//! | Piece | Where |
//! |---|---|
//! | The numerator h_IJ: the core-off functional at the symmetrized transition RDMs `(γ^IJ, Γ^IJ)` (`fb_ci::rdm::trans_rdm12`), plus z_c's transition RDMs and the orbital response at the state average, core included | [`crate::gradient::Tenants::coupling`] at the pair (I, J) and a u summing to 0 (zero, or the dynamic weights' correction) |
//! | Its Z-vector's right-hand side g^(IJ) = g(γ^IJ, Γ^IJ) − g(0, 0), no CI and no rotation part, at any weights | [`transition_gradient`] |
//! | The Z-vector's tolerance, the caller's times the gap in [1e-2, 1] hartree | [`tolerance`] |
//! | The CSF term's matrix `C_a (γᵀ − γ) C_aᵀ` at `fb_ci::rdm::trans_rdm1(I, J)`, contracted by the host's overlap half derivative | [`csf_matrix`] |
//! | The numerator on the host: the DF gradient's one-electron and two-electron terms at the pass's D, W, W_PQ and three-center term, no nuclear repulsion; several passes' in one sweep of the one-electron derivatives | [`numerator`], [`numerators`] |
//! | The CSF term on the host, `½ G[·]` of the CSF matrix, and d_IJ by `[nac] mult_ediff` and `use_etfs` | [`csf_term`], [`combine`] |
//!
//! **A combination of couplings** (`docs/nevpt2_gradient.md`, "The
//! coupling": d^CAS and d^PT2), for T an antisymmetric matrix over the
//! roots and D^X a caller's MO density, both with the averaged orbitals
//! and, for the pairs, the CI relaxed:
//!
//! ```text
//! d^T = Σ_MN T_MN d_MN + d[D^X],      d[D^X] = Σ_xy D^X_xy ⟨φ_x|∂φ_y⟩
//! ```
//!
//! | Piece | Where |
//! |---|---|
//! | The pairs' numerators as one functional: the symmetric combination at P, P_MN = P_NM = T_MN / (E_N − E_M), so Σ_rs P_rs (γ^(rs), Γ^(rs)) = Σ_{M<N} 2 T_MN / (E_N − E_M) (γ^(MN), Γ^(MN)); T antisymmetric to 1e-12 of its largest element, a pair T couples under 1e-8 hartree apart refused | [`pair_coefficients`] |
//! | Its Z-vector's right-hand side Σ P_rs g^(rs): the pairs' symmetrized transition RDMs folded at P on gpu0, then [`crate::fock::build`] and [`transition_gradient`] there, already over the gaps; with D^X's response and the basis-motion matrix, unsolved, for a caller that adds it to another right-hand side | [`Tenants::combination_rhs`] |
//! | D^X's orbital response: along the packed x_pq, Σ D^X_xy κ_xy moves by `D^X_pq − D^X_qp`, added to the orbital right-hand side as A is (`docs/nevpt2_gradient.md`, "The Z-vector's right-hand sides"); no CI or rotation rows | [`density_gradient`] |
//! | The functional at P, ω = 0, plus `Σ_s u_s (γ_s, Γ_s)` at dynamic weights, at the one solve's multipliers | [`crate::gradient::Tenants::combination`] |
//! | The basis motion, `½ G[C (Mᵀ − M) Cᵀ]` at M = D^X + γ^T in the active block, γ^T = Σ_MN T_MN γ^MN (`trans_rdm1`): the pairs' CSF term and D^X's alike | [`motion_matrix`] |
//! | The right-hand side, then its one Z-vector by `crate::zvector::BlockTenants::solve` on the caller's H̃ at the caller's tolerance, no CI and no rotation rows, in one call over its own scratch ([`Spans`]) | [`Tenants::combination`] |
//!
//! D^X may have any block. Its core–core, active–active and
//! virtual–virtual blocks are no rotation the Z-vector holds, so they carry
//! their basis motion alone: at D^X = γ^MN, the active block, d[D^X] is
//! d^CSF_MN. A caller whose density needs those blocks' response carries
//! their gauge itself (the NEVPT2 gradient's z^c). With T one pair,
//! `½ (e_I e_Jᵀ − e_J e_Iᵀ)`, the combination is d_IJ.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_core::error_handling::Result;
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};

use crate::fock;
use crate::orbital_pairs::Pairs;
use crate::zvector::{BlockSpans, BlockTenants};

mod combination;
mod motion;
mod numerator;

pub use motion::{density_gradient, motion_matrix, motion_scratch_len, pair_coefficients};
pub use numerator::{
    combine, csf_matrix, csf_term, numerator, numerators, scratch_len, transition_gradient,
};

/// The combination's tenants live on gpu0.
const GPU0: usize = 0;

/// How far from antisymmetric a combination's T may be, of its largest
/// element.
const ANTISYMMETRY: f64 = 1e-12;

/// The gap the coupling's Z-vector tolerance is scaled by is taken in
/// `[GAP_FLOOR, GAP_CEILING]` hartree.
const GAP_FLOOR: f64 = 1e-2;
const GAP_CEILING: f64 = 1.0;

/// Returns the Z-vector's tolerance for the coupling of two roots `gap` =
/// E_J − E_I apart.
///
/// It is `response_tolerance` times |gap| taken in [1e-2, 1] hartree, since
/// h_IJ is divided by the gap after the solve (`docs/casscf_gradient.md`,
/// "The coupling").
///
/// ```
/// use fb_mcscf::nac::tolerance;
///
/// assert_eq!(tolerance(1e-10, 0.25), 0.25e-10);
/// assert_eq!(tolerance(1e-10, -0.25), 0.25e-10); // the gap's sign is the pair's order
/// assert_eq!(tolerance(1e-10, 1e-4), 1e-12); // a near-degenerate pair at the floor
/// assert_eq!(tolerance(1e-10, 3.0), 1e-10); // a wide one at the caller's
/// ```
#[must_use]
pub fn tolerance(response_tolerance: f64, gap: f64) -> f64 {
    response_tolerance * gap.abs().clamp(GAP_FLOOR, GAP_CEILING)
}

/// What [`Tenants::combination`] returns beside the multipliers, the
/// basis-motion matrix and the right-hand side it leaves.
#[derive(Clone, Debug, PartialEq)]
pub struct Combination {
    /// The pair coefficients P ([`pair_coefficients`]), T's layout:
    /// [`crate::gradient::Tenants::combination`]'s functional at the
    /// multipliers.
    pub pairs: Vec<f64>,
    /// The Z-vector's unreduced residual.
    pub residual: f64,
    /// The products of H̃ the solve took.
    pub products: usize,
}

/// [`Tenants::combination_rhs`]'s and [`Tenants::combination`]'s tenants
/// of the caller's scratch: the one layout `mem_budget` declares and the
/// body carves ([`Spans::carve`]).
pub struct Spans {
    shape: (usize, usize, usize, usize),
    roots: (usize, usize),
    count: usize,
    /// γ and Γ of the fold, one pair's γ^(MN) and Γ^(MN).
    rdms: [Span<f64>; 4],
    rdm_scratch: Span<f64>,
    /// F^I, F^A, F and g at the fold.
    matrices: [Span<f64>; 4],
    fock_scratch: Span<f64>,
    /// Σ P_rs g^(rs), the right-hand side and D^X's difference.
    packed: [Span<f64>; 3],
    motion_scratch: Span<f64>,
    block: BlockSpans,
    end: Span<f64>,
    work: Span<f64>,
}

/// [`Spans`] carved from a lease for one body.
pub struct Tenants<'a> {
    shape: (usize, usize, usize, usize),
    roots: (usize, usize),
    count: usize,
    rdms: [DeviceScratch<'a, f64>; 4],
    rdm_scratch: DeviceScratch<'a, f64>,
    matrices: [DeviceScratch<'a, f64>; 4],
    fock_scratch: DeviceScratch<'a, f64>,
    packed: [DeviceScratch<'a, f64>; 3],
    motion_scratch: DeviceScratch<'a, f64>,
    block: BlockTenants<'a>,
    end: Option<PinnedScratch<'a, f64>>,
    work: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The combination's tenants after what `device` and `pinned` already
    /// hold, at `n_ao` AOs, `n_mo` orbitals, `n_core` core and `n_act`
    /// active ones, and `n_roots` roots of CI vectors `dim` long in the
    /// full layout. On gpu0: the fold's γ and Γ and one pair's (`n_act²`
    /// and `n_act⁴` each), `fb_ci::rdm::scratch_len`'s, [`fock::build`]'s
    /// matrices (`n_mo²` three times and the pairs) and its
    /// [`fock::scratch_len`], three vectors over the packed pairs,
    /// [`motion_scratch_len`]'s, and the block solve's at one column
    /// ([`BlockSpans::new`]). Pinned: a host end of the pairs or every
    /// root's CI rows, the larger, and the solve's right-hand side and
    /// results (`2 (count + R L + R (R − 1) / 2)`).
    ///
    /// # Errors
    /// `InvalidConfig` or `Unsupported` from [`Pairs::new`] for orbitals
    /// with no pair.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, n_ao),
        "an active orbital, the core and the active space within the orbitals, at most n_ao"
    )]
    #[debug_requires(le!(1, n_roots) && le!(1, dim), "a root and a determinant")]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (n_ao, n_mo, n_core, n_act): (usize, usize, usize, usize),
        (n_roots, dim): (usize, usize),
    ) -> Result<Self> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let (m, a) = (n_mo, n_act);
        let rows = n_roots * dim;
        let pairs = n_roots * (n_roots - 1) / 2;
        Ok(Self {
            shape: (n_ao, n_mo, n_core, n_act),
            roots: (n_roots, dim),
            count,
            rdms: [a * a, a.pow(4), a * a, a.pow(4)].map(|len| device.span(len)),
            rdm_scratch: device.span(rdm::scratch_len(a, dim)),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock_scratch: device.span(fock::scratch_len(n_ao, m, a)),
            packed: [(); 3].map(|()| device.span(count)),
            motion_scratch: device.span(motion_scratch_len(n_ao, m, a, dim)),
            block: BlockSpans::new(device, pinned, (count, n_roots, dim), 1),
            end: pinned.span(count.max(rows).max(2)),
            work: pinned.span(2 * (count + rows + pairs)),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            shape: self.shape,
            roots: self.roots,
            count: self.count,
            rdms: self.rdms.map(dev),
            rdm_scratch: dev(self.rdm_scratch),
            matrices: self.matrices.map(dev),
            fock_scratch: dev(self.fock_scratch),
            packed: self.packed.map(dev),
            motion_scratch: dev(self.motion_scratch),
            block: self.block.carve(scratch),
            end: Some(scratch.pinned(GPU0, self.end)),
            work: scratch.pinned(GPU0, self.work),
        }
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{combine, pair_coefficients, tolerance};

    /// P is T's antisymmetric part over each pair's gap, symmetric, its
    /// diagonal zero; a T off antisymmetry by more than 1e-12 of its largest
    /// element is refused `InvalidConfig`, and a pair T couples under 1e-8
    /// hartree apart `Numerical` naming both roots, while an uncoupled one
    /// that close is taken.
    #[test]
    fn a_combination_takes_an_antisymmetric_t_over_separated_roots() {
        // T_MN at M + 3 N: T_01 = 0.3, T_02 = −0.6, T_12 = 0.9.
        let t = [0.0, -0.3, 0.6, 0.3, 0.0, -0.9, -0.6, 0.9, 0.0];
        let energies = [-1.0, -0.5, -0.25];
        let mut p = [f64::NAN; 9];
        pair_coefficients(&t, &energies, &mut p).unwrap();
        let (p01, p02, p12) = (0.3 / 0.5, -0.6 / 0.75, 0.9 / 0.25);
        assert_eq!(p, [0.0, p01, p02, p01, 0.0, p12, p02, p12, 0.0]);

        let mut skewed = t;
        skewed[1] += 1e-11;
        let err = pair_coefficients(&skewed, &energies, &mut p).unwrap_err();
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "{}", err.message);
        skewed[1] = t[1] + 1e-13;
        pair_coefficients(&skewed, &energies, &mut p).unwrap();
        assert!(pair_coefficients(&t[..4], &energies, &mut p[..4]).is_err());

        let close = [-1.0, -0.5, -0.5 + 5e-9];
        let err = pair_coefficients(&t, &close, &mut p).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Numerical);
        assert!(err.message.contains("roots 1 and 2"), "{}", err.message);
        let uncoupled = [0.0, -0.3, 0.6, 0.3, 0.0, 0.0, -0.6, 0.0, 0.0];
        pair_coefficients(&uncoupled, &close, &mut p).unwrap();
        assert_eq!((p[5], p[7]), (0.0, 0.0));
    }

    /// The coupling's Z-vector tolerance is the caller's times the gap's
    /// magnitude, the gap taken in [1e-2, 1] hartree.
    #[test]
    fn the_tolerance_scales_by_the_gap_in_its_range() {
        assert_eq!(tolerance(1e-8, 0.5), 0.5e-8);
        assert_eq!(tolerance(1e-8, -0.5), 0.5e-8);
        assert_eq!(tolerance(1e-8, 0.0), 1e-10);
        assert_eq!(tolerance(1e-8, 1e-2), 1e-10);
        assert_eq!(tolerance(1e-8, 1.0), 1e-8);
        assert_eq!(tolerance(1e-8, 20.0), 1e-8);
    }

    /// The four combinations of `mult_ediff` and `use_etfs` at the skew
    /// H₂CO SA-3's (0, 1) against `casscf_nac.json`, PySCF's
    /// `nac.sacasscf` (`docs/casscf_gradient.md`, "The coupling"): its
    /// `total` and `etf` from the file's `h` and `csf` at its gap, and each
    /// times the gap under `mult_ediff`, to 1e-12 of the total's largest:
    /// the same doubles, one division apart.
    #[test]
    fn the_options_combine_as_pyscfs() {
        let path = crate::testing::data_dir().join("casscf_nac.json");
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let case = (doc["cases"].as_array().unwrap().iter())
            .find(|c| c["name"] == "h2co_skew_ccpvdz_sa3")
            .unwrap();
        let pair = (case["couplings"].as_array().unwrap().iter())
            .find(|c| c["bra"] == 0 && c["ket"] == 1)
            .unwrap();
        let rows = |key: &str| -> Vec<f64> {
            (pair[key].as_array().unwrap().iter())
                .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
                .collect()
        };
        let (h, csf, total, etf) = (rows("h"), rows("csf"), rows("total"), rows("etf"));
        let gap = pair["energy_gap"].as_f64().unwrap();
        let largest = total.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for (options, scale, want) in [
            ((false, false), 1.0, &total),
            ((false, true), 1.0, &etf),
            ((true, false), gap, &total),
            ((true, true), gap, &etf),
        ] {
            let mut got: Vec<f64> = h.iter().map(|_| f64::NAN).collect();
            combine(&mut got, (&h, &csf), gap, options);
            let off = (got.iter().zip(want.iter()))
                .fold(0.0_f64, |m, (g, w)| m.max((g - scale * w).abs()));
            assert!(
                off <= 1e-12 * largest * scale,
                "{options:?}: off by {off:e}"
            );
        }
    }
}
