//! The NEVPT2 Hessian's three `Output`s and their files (the parent
//! module's "Its files"), in a module of their own beside the steps,
//! which would pass their length's cap with them.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::HeapSlab;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::response::Nevpt2HessianResponseStep;
use super::sum::Nevpt2HessianStep;
use crate::bus::{Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::steps::hessian::rows;
use crate::steps::hessian::sum::Hessian;
use crate::steps::nevpt2::options::Contraction;

/// `nevpt2_hessian_response`'s parts by name, in the order
/// [`Nevpt2HessianResponseOutput::parts`] holds them: the Z terms' three
/// places (L_AB, I^x Z against λ in both orders, the third derivative
/// along Z), Σ ⟨t_A, HVP t_B⟩, τκ, κκ, the κ_oo rows and PC's degenerate
/// pairs' terms (zero under SC); then a QD state's own, zero at one root:
/// E_ρ's L_Ax (the CP right-hand side at ρ against x in both orders) and
/// L_xx (x_Aᵀ H̃_ρ x_B), and ζ's three shares.
pub(crate) const PARTS: [&str; 11] = [
    "z_lxy",
    "z_lx",
    "z_third",
    "hvp",
    "rotation_tau",
    "rotation_kappa",
    "koo_rows",
    "degenerate",
    "cp",
    "root_hessian",
    "zeta",
];

/// What `nevpt2_hessian_response` found beside its parts: SC's defect,
/// pairs, t_mix and rounding bounds (0, 0 and null under PC), PC's kept
/// eigenvalues, lift steps, degenerate pairs and their clusters and
/// rotation shift (absent under SC), and max |κ_oo|.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct Report {
    /// The largest accepted pair's weighted defect, 0 when none.
    pub defect: f64,
    /// The pairs of coordinates taken again as each other's partners.
    pub pairs: usize,
    /// The smallest t_mix over every coordinate and inactive pair, bohr;
    /// infinite where nothing mixes (written as null).
    pub mix_step: Option<f64>,
    /// The largest |κ_oo|.
    pub max_kappa_oo: f64,
    /// Under SC, each root W weighs its largest ρ_t (`docs/nevpt2_hessian.md`, "SC").
    pub rounding: Option<Vec<super::refusals::Rounding>>,
    /// Under PC, each class's smallest kept metric eigenvalue over its
    /// largest at the point, in PySCF's class order (`Sr`, `Si`, `Sijrs`,
    /// `Sijr`, `Srsi`, `Srs`, `Sij`, `Sir`), Sijrs's, with no metric, 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept: Option<[f64; 8]>,
    /// Under PC, each class's smallest Schur-lift step t* over the
    /// coordinates, bohr, in the same order: where a lifted null mode
    /// crosses the cut (`docs/nevpt2_hessian.md`, "PC"); null where
    /// nothing lifts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lift_step: Option<[Option<f64>; 8]>,
    /// Under PC at a QD state, `kept` of each ket in turn (`kept` the least).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ket_kept: Option<Vec<[f64; 8]>>,
    /// Under PC at a QD state, `lift_step` of each ket's own lift in turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ket_lift_step: Option<Vec<[Option<f64>; 8]>>,
    /// Under PC, the inactive pairs `[p, q]` (q < p) its degenerate-pair
    /// rule took, unrotated, every pair under its 1e-4 Eh reach and every
    /// pair of a cluster they chain together, their terms the `degenerate`
    /// part (`docs/nevpt2_hessian.md`, "A degenerate inactive pair").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degenerate_pairs: Option<Vec<[usize; 2]>>,
    /// Under PC, the orbitals each cluster of those pairs joins, each
    /// ascending, a lone pair a cluster of two.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degenerate_clusters: Option<Vec<Vec<usize>>>,
    /// Under PC, the largest |E_corr| shift of a basis turned within the
    /// pairs against the canonical one, hartree: round-off, PC being
    /// invariant to the turns; 0 with no pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_shift: Option<f64>,
    /// Of a QD state, the largest |θ^x_sr| over every Cartesian and pair
    /// of roots, per bohr (`docs/nevpt2_hessian.md`, "The parameter
    /// response and the tangent").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_theta: Option<f64>,
    /// Of a QD state, the largest |element| of ζ's four shares before the
    /// `zeta` part sums them (∂²T/∂R∂R, ∂²T/∂R∂λ against x in both orders
    /// and the xx share) and of the products the xx share's blocks
    /// subtract (κᵀ H κ at ζ's RDMs and at zero ones, κᵀ g at R and at
    /// zero), hartree/bohr²: the scale of the part's
    /// round-off, which a part that is the residue of a cancellation is
    /// far under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zeta_shares: Option<f64>,
}

/// Every NEVPT2 part of the Hessian but the skeleton, `3 n_atom × 3
/// n_atom` each at `x 3 n_atom + y`, hartree/bohr², by name (`PARTS`'),
/// each as summed, not symmetrized; and the run's report.
pub struct Nevpt2HessianResponseOutput {
    pub(super) parts: HeapSlab<f64>,
    pub(super) report: Report,
    /// The directions a chunk of the product takes, the budget's.
    pub(super) directions: usize,
    /// Under PC, the heap slabs its product's base walks report U, V, M
    /// and M_Δ on (`pc_hessian_product_pool`'s at its roots); none under
    /// SC.
    pub(super) pool: HeldPool,
}

impl Nevpt2HessianResponseOutput {
    /// Each part by its name, the struct doc's order.
    pub fn parts(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = (self.parts.len() / PARTS.len()).max(1);
        PARTS.into_iter().zip(self.parts.chunks_exact(len))
    }

    /// The defect, the partnered pairs, t_mix, max |κ_oo| and PC's kept
    /// eigenvalues, lift steps, degenerate pairs and rotation shift.
    #[must_use]
    pub fn report(&self) -> Report {
        self.report.clone()
    }

    /// The directions a chunk of the SC product takes: the widest whose
    /// scratch is within `[eri] mem_per_gpu` (unset,
    /// [`DEFAULT_MEM_PER_GPU`](crate::DEFAULT_MEM_PER_GPU)), from one
    /// direction and its partner to every coordinate's
    /// (`docs/nevpt2_hessian.md`, "What it holds").
    #[must_use]
    pub fn directions(&self) -> usize {
        self.directions
    }
}

/// The skeleton Σ h̄ h^xy + Σ Λ B^xy at `nevpt2_response`'s adjoint,
/// `3 n_atom × 3 n_atom` at `x 3 n_atom + y`, hartree/bohr².
pub struct Nevpt2HessianSkeletonOutput {
    pub(super) skeleton: HeapSlab<f64>,
}

impl Nevpt2HessianSkeletonOutput {
    /// The skeleton, the device's part and the host's four integrals
    /// summed.
    #[must_use]
    pub fn skeleton(&self) -> &[f64] {
        &self.skeleton
    }
}

/// The SC- or PC-NEVPT2 Hessian of one root on the host and what the run found
/// of it: its parts under `[hessian] terms`, its checks, the energies and
/// the frequencies.
pub struct Nevpt2HessianOutput {
    pub(super) total: HeapSlab<f64>,
    /// Every part past E_xy summed, the response [`total`] adds.
    ///
    /// [`total`]: fb_mcscf::df_hessian::total
    pub(super) response: HeapSlab<f64>,
    pub(super) terms: Option<HeapSlab<f64>>,
    pub(super) contraction: Contraction,
    pub(super) frequencies: HeapSlab<f64>,
    pub(super) modes: usize,
    pub(super) projected: f64,
    pub(super) asymmetry: f64,
    pub(super) sum_rule: f64,
    /// E_CASSCF and E_corr.
    pub(super) energies: (f64, f64),
    /// max |z^c|, the smallest inactive gap and the Z-vector's residual.
    pub(super) multipliers: (f64, f64, f64),
    pub(super) report: Report,
    /// `[hessian] pc_floor` under PC.
    pub(super) pc_floor: Option<f64>,
    /// Of a QD state, what `hessian.json` records of it; none at one root.
    pub(super) qd: Option<QdRecord>,
}

/// A QD state's fields of `hessian.json` (`docs/nevpt2_hessian.md`,
/// "Config"): the state, W = R_P R_Pᵀ (`n × n` row-major), ρ = diag W,
/// H_eff's eigenvalues ascending, max |ζ_sr|, term (ii)'s share, max
/// |term (ii)| over max |H|, and the table of divisions' `gaps`.
#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct QdRecord {
    pub(super) state: usize,
    pub(super) w: Vec<f64>,
    pub(super) rho: Vec<f64>,
    pub(super) eigenvalues: Vec<f64>,
    pub(super) max_zeta: f64,
    pub(super) term_ii_share: f64,
    pub(super) gaps: crate::steps::nevpt2::response::Gaps,
}

/// `hessian.json`'s `terms` keys, in the order [`Nevpt2HessianOutput`]'s
/// table holds them (`docs/nevpt2_hessian.md`, "Steps"): E_xy, at one
/// root E_cas's response E_xλ λ^y and at a QD state E_ρ's L_Ax, then every
/// NEVPT2 part ([`PARTS`]'s, the skeleton among them) and a QD state's
/// term (ii).
pub(super) const TERMS: [&str; 14] = [
    "exy", PARTS[8], PARTS[0], PARTS[9], PARTS[1], PARTS[2], PARTS[10], "skeleton", PARTS[3],
    PARTS[4], PARTS[5], PARTS[6], PARTS[7], "term_ii",
];

/// [`TERMS`]' a QD state's alone: `hessian.json` holds them there.
const QD_TERMS: [&str; 3] = [PARTS[9], PARTS[10], "term_ii"];

impl Nevpt2HessianOutput {
    /// `d²E/dx dy`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)`
    /// at `x 3 n_atom + y`: the parts' sum symmetrized, exactly symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[hessian] terms`, each part by its name (`exy`, `cp`, then
    /// the NEVPT2 parts, the skeleton among them, as `hessian.json`'s
    /// `terms`), as summed, before symmetrizing; none without.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        (self.terms.iter()).flat_map(move |t| TERMS.into_iter().zip(t.chunks_exact(len)))
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.modes]
    }

    /// The largest `|H − Hᵀ|` of the parts' sum, which symmetrizing
    /// discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A H[3 A + k][y]|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }

    /// E_CASSCF and E_corr, hartree.
    #[must_use]
    pub fn energies(&self) -> (f64, f64) {
        self.energies
    }
}

/// `nevpt2_hessian_response.json`'s name.
const RESPONSE_RECORD: &str = "nevpt2_hessian_response.json";

/// `nevpt2_hessian_response.json` and `nevpt2_hessian_parts.npy`, the
/// parts `11 × 3 n_atom × 3 n_atom` in C order.
pub(super) fn response_files(dims: &Dims) -> Vec<File<Nevpt2HessianResponseOutput>> {
    let x = 3 * dims.n_atom;
    let parts: HostArray<Nevpt2HessianResponseOutput> = (|o| &o.parts, |o| &mut o.parts);
    Vec::from([
        File::record(
            RESPONSE_RECORD,
            |out: &Nevpt2HessianResponseOutput, _| json!(out.report),
            |out: &mut Nevpt2HessianResponseOutput, _, record| {
                out.report = read_back::<Nevpt2HessianResponseStep, _>(RESPONSE_RECORD, record)?;
                Ok(())
            },
        ),
        File::host(
            "nevpt2_hessian_parts.npy",
            Vec::from([PARTS.len(), x, x]),
            true,
            parts,
        ),
    ])
}

/// `nevpt2_hessian_skeleton.npy`, `3 n_atom × 3 n_atom`, symmetric to
/// rounding, in C order.
pub(super) fn skeleton_files(dims: &Dims) -> Vec<File<Nevpt2HessianSkeletonOutput>> {
    let x = 3 * dims.n_atom;
    let skeleton: HostArray<Nevpt2HessianSkeletonOutput> = (|o| &o.skeleton, |o| &mut o.skeleton);
    Vec::from([File::host(
        "nevpt2_hessian_skeleton.npy",
        Vec::from([x, x]),
        true,
        skeleton,
    )])
}

/// `hessian.json`'s name.
const TOTAL_RECORD: &str = "hessian.json";

/// The fields of `hessian.json` a load reads.
#[derive(Deserialize)]
struct TotalRecord {
    contraction: Contraction,
    asymmetry: f64,
    sum_rule: f64,
    e_casscf: f64,
    e_corr: f64,
}

/// `hessian.json` and `hessian.npy` (`nevpt2_hessian`'s doc).
pub(super) fn total_files(dims: &Dims) -> Vec<File<Nevpt2HessianOutput>> {
    let x = 3 * dims.n_atom;
    let total: HostArray<Nevpt2HessianOutput> = (|o| &o.total, |o| &mut o.total);
    Vec::from([
        File::record(TOTAL_RECORD, record, set_record),
        File::host("hessian.npy", Vec::from([x, x]), false, total),
    ])
}

/// `hessian.json` from the `Output`.
fn record(out: &Nevpt2HessianOutput, shared: &Shared) -> Value {
    let x = 3 * shared.dims.n_atom;
    let (max_zc, gap, residual) = out.multipliers;
    let mut record = json!({
        "contraction": out.contraction,
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "energy": out.energies.0 + out.energies.1,
        "e_casscf": out.energies.0,
        "e_corr": out.energies.1,
        "max_zc": max_zc,
        "min_inactive_gap": gap,
        "residual": residual,
        "frequencies": out.frequencies(),
    });
    let r = &out.report;
    match out.contraction {
        Contraction::Sc => {
            record["defect"] = json!(r.defect);
            record["pairs"] = json!(r.pairs);
            record["mix_step"] = json!(r.mix_step);
            record["rounding"] = json!(r.rounding);
        }
        Contraction::Pc => {
            record["pc_floor"] = json!(out.pc_floor);
            record["kept"] = json!(r.kept);
            record["lift_step"] = json!(r.lift_step);
            if r.ket_kept.is_some() {
                record["ket_kept"] = json!(r.ket_kept);
                record["ket_lift_step"] = json!(r.ket_lift_step);
            }
            record["degenerate_pairs"] = json!(r.degenerate_pairs);
            record["degenerate_clusters"] = json!(r.degenerate_clusters);
            record["rotation_shift"] = json!(r.rotation_shift);
        }
    }
    if let Some(q) = &shared.options::<Hessian<crate::Scf>>().coordinates {
        record["coordinates"] = json!(q);
    }
    if let Some(qd) = &out.qd {
        for (key, value) in [
            ("state", json!(qd.state)),
            ("w", json!(qd.w)),
            ("rho", json!(qd.rho)),
            ("eigenvalues", json!(qd.eigenvalues)),
            ("max_theta", json!(r.max_theta)),
            ("max_kappa_oo", json!(r.max_kappa_oo)),
            ("max_zeta", json!(qd.max_zeta)),
            ("term_ii_share", json!(qd.term_ii_share)),
            ("gaps", json!(qd.gaps)),
        ] {
            record[key] = value;
        }
    }
    if out.terms.is_some() {
        // `degenerate` is PC's alone, and the QD terms a QD state's.
        let (pc, qd) = (out.contraction == Contraction::Pc, out.qd.is_some());
        record["terms"] = (out.terms())
            .filter(|(name, _)| pc || *name != PARTS[7])
            .filter(|(name, _)| qd || !QD_TERMS.contains(name))
            .map(|(name, t)| (name.to_owned(), rows(t, x)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    record
}

/// `hessian.json` back into the `Output`, refusing another contraction.
fn set_record(out: &mut Nevpt2HessianOutput, _: &Shared, record: Value) -> Status {
    let r: TotalRecord = read_back::<Nevpt2HessianStep, _>(TOTAL_RECORD, record)?;
    if r.contraction != out.contraction {
        return Err(Error::config(format!(
            "[nevpt2_hessian] load = true: '{TOTAL_RECORD}' is contraction {:?}, not \
             [nevpt2]'s {:?}",
            r.contraction, out.contraction
        )));
    }
    (out.asymmetry, out.sum_rule) = (r.asymmetry, r.sum_rule);
    out.energies = (r.e_casscf, r.e_corr);
    Ok(())
}
