//! The NEVPT2 Hessian's two `Output`s, its part of `Hessian<Casscf>`'s
//! record and their files (the parent module's "Its files"), in a module of their own beside the steps,
//! which would pass their length's cap with them.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::HeapBuf;
use fb_mrpt::nevpt2::hessian_tangents::Degenerate;
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bus::{Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::steps::densities::Casscf;
use crate::steps::hessian::rows;
use crate::steps::hessian::sum::{FILE, Hessian, HessianOutput, RECORD};
use crate::steps::nevpt2::options::Contraction;

/// `nevpt2_hessian_response`'s parts by name, in the order
/// [`Nevpt2HessianResponseOutput::parts`] holds them: the Z terms' three
/// places (L_AB, I^x Z against λ in both orders, the third derivative
/// along Z), Σ ⟨t_A, HVP t_B⟩, τκ, κκ, the κ_oo rows and PC's degenerate
/// pairs' terms (zero under SC); then a QD state's own, zero at one root:
/// E_ρ's L_Ax (the CP right-hand side at ρ against x in both orders) and
/// L_xx (x_Aᵀ H̃_ρ x_B), and ζ's three shares; then a dynamically
/// weighted QD state's two corrections, zero at fixed weights: H′
/// (`dynamic_first`) and H″ (`dynamic_second`).
pub(crate) const PARTS: [&str; 13] = [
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
    "dynamic_first",
    "dynamic_second",
];

/// Holds what `nevpt2_hessian_response` found beside its parts.
///
/// It is SC's defect, pairs, t_mix and rounding bounds (0, 0 and null under
/// PC), PC's kept eigenvalues, lift steps, degenerate pairs and their
/// clusters and rotation shift (absent under SC), and max |κ_oo|.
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
    /// Under the coupling pairs, each pair's h^AB_PQ's asymmetry `max |H −
    /// Hᵀ|` before it is symmetrized, row order, hartree/bohr².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling_asymmetry: Option<Vec<f64>>,
}

/// Every NEVPT2 part of the Hessian but the skeleton, `3 n_atom × 3
/// n_atom` each at `x 3 n_atom + y`, hartree/bohr², by name (`PARTS`'),
/// each as summed, not symmetrized; and the run's report.
pub struct Nevpt2HessianResponseOutput {
    pub(super) parts: HeapBuf<f64>,
    pub(super) report: Report,
    /// The directions a chunk of the product takes, the budget's.
    pub(super) directions: usize,
    /// Under PC, the heap slabs its product's base walks report U, V, M
    /// and M_Δ on (`pc_hessian_product_pool`'s at its roots, under the
    /// uniform perturber space `qd_pc_uniform_hessian_product_pool`'s); under SC-QD,
    /// the slabs its pair walks lend their rows from
    /// (`qd_sc_hessian_product_pool`'s at its roots); none under
    /// one-state SC.
    pub(super) pool: HeldPool,
    /// Under [`Nevpt2HessianRequest::kept_tangents`](super::request::Nevpt2HessianRequest::kept_tangents), the coordinates' tangent stacks and Q's
    /// rows ([`Nevpt2HessianResponseOutput::kept`]); none otherwise.
    pub(super) kept: Option<([HeapBuf<f64>; 5], HeapBuf<f64>)>,
    /// [`Nevpt2HessianResponseOutput::degenerate`].
    pub(super) degenerate: Vec<Degenerate>,
    /// [`Nevpt2HessianResponseOutput::z_pairs`].
    pub(super) z_pairs: Option<HeapBuf<f64>>,
    /// [`Nevpt2HessianResponseOutput::rho_pairs`].
    pub(super) rho_pairs: Option<HeapBuf<f64>>,
    /// [`Nevpt2HessianResponseOutput::product_pairs`].
    pub(super) product_pairs: Option<HeapBuf<f64>>,
    /// [`Nevpt2HessianResponseOutput::couplings`].
    pub(super) couplings: Option<HeapBuf<f64>>,
    /// [`Nevpt2HessianResponseOutput::dynamic_pairs`] and its state's.
    pub(super) dynamic: Option<super::pairs_dw::Dynamic>,
}

impl Nevpt2HessianResponseOutput {
    /// Under [`Nevpt2HessianRequest::kept_tangents`](super::request::Nevpt2HessianRequest::kept_tangents) and PC, the inactive pairs the tangents left
    /// unrotated, each along its Cartesian `3 A + k`; empty otherwise.
    #[must_use]
    pub fn degenerate(&self) -> &[Degenerate] {
        &self.degenerate
    }

    /// `records` kept under [`Nevpt2HessianRequest::kept_tangents`](super::request::Nevpt2HessianRequest::kept_tangents), dropped otherwise.
    pub(super) fn keep_records(&mut self, records: Vec<Degenerate>) {
        self.degenerate = self.kept.as_ref().map_or_else(Vec::new, |_| records);
    }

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

    /// The directions a batch of the product takes: the widest whose
    /// scratch is within `[eri] mem_per_gpu` (unset,
    /// [`DEFAULT_MEM_PER_GPU`](crate::DEFAULT_MEM_PER_GPU)), from one
    /// direction (SC's and its partner) to every coordinate's
    /// (`docs/nevpt2_hessian.md`, "What it holds").
    #[must_use]
    pub fn directions(&self) -> usize {
        self.directions
    }

    /// Under [`Nevpt2HessianRequest::kept_tangents`](super::request::Nevpt2HessianRequest::kept_tangents), the k coordinates' tangent stacks t_A and
    /// x^A as the tangents' stage builds them, a coordinate's column after
    /// another: ḣ (`n_mo²`), Ḃ (`n_aux n_mo²`), ċ off the roots (the
    /// roots' CI space), κ the total and κ_nr (`n_mo²` each); and Q's
    /// rows, `k × 3 n_atom` (`docs/nevpt2_cubic.md`, "Steps"). None
    /// without the request.
    #[must_use]
    pub fn kept(&self) -> Option<([&[f64]; 5], &[f64])> {
        let (stacks, q) = self.kept.as_ref()?;
        Some((stacks.each_ref().map(|s| &s[..]), &q[..]))
    }
}

/// The skeleton Σ h̄ h^xy + Σ Λ B^xy at `nevpt2_response`'s adjoint,
/// `3 n_atom × 3 n_atom` at `x 3 n_atom + y`, hartree/bohr².
pub struct Nevpt2HessianSkeletonOutput {
    pub(super) skeleton: HeapBuf<f64>,
    /// [`Self::pairs`]'.
    pub(super) pairs: Option<HeapBuf<f64>>,
}

impl Nevpt2HessianSkeletonOutput {
    /// The skeleton, the device's part and the host's four integrals
    /// summed.
    #[must_use]
    pub fn skeleton(&self) -> &[f64] {
        &self.skeleton
    }
}

/// Holds the NEVPT2's part of `Hessian<Casscf>`'s record beside `[nevpt2]`.
///
/// It is [`CasscfHessianRecord::nevpt2`](crate::CasscfHessianRecord::nevpt2):
/// the SC- or PC-NEVPT2 Hessian's contraction, energies, multipliers and the
/// response's report, with PC's floor and a QD state's record, which
/// `hessian.json` holds beside the total in place of the CASSCF's; the total,
/// its parts under `[hessian] terms`, its checks and the frequencies are
/// [`HessianOutput`]'s.
pub struct Nevpt2HessianRecord {
    /// Every part past E_xy summed, the response [`total`] adds.
    ///
    /// [`total`]: fb_mcscf::df_hessian::total
    pub(crate) response: HeapBuf<f64>,
    pub(crate) contraction: Contraction,
    /// E_CASSCF and E_corr.
    pub(crate) energies: (f64, f64),
    /// max |z^c|, the smallest inactive gap, the Z-vector's residual and H̃'s ρ.
    pub(crate) multipliers: (f64, f64, f64, Option<f64>),
    /// The largest Cartesian CP column's norm max_y ‖λ^y‖, the size the
    /// response tolerance's bound takes for ‖z^y‖
    /// (`docs/casscf_hessian.md`, "The bound on the response tolerance").
    pub(crate) max_lambda: f64,
    pub(crate) report: Report,
    /// `[hessian] pc_floor` under PC.
    pub(crate) pc_floor: Option<f64>,
    /// Of a QD state, what `hessian.json` records of it; none at one root.
    pub(crate) qd: Option<QdRecord>,
}

impl Nevpt2HessianRecord {
    /// E_CASSCF and E_corr, hartree.
    #[must_use]
    pub fn energies(&self) -> (f64, f64) {
        self.energies
    }
}

/// A QD state's fields of `hessian.json` (`docs/nevpt2_hessian.md`,
/// "Config"): the state, W = R_P R_Pᵀ (`n × n` row-major), ρ = diag W,
/// H_eff's eigenvalues ascending, max |ζ_sr|, term (ii)'s share, max
/// |term (ii)| over max |H|, and the table of divisions' `gaps`.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct QdRecord {
    pub(in crate::steps::nevpt2) state: usize,
    pub(in crate::steps::nevpt2) w: Vec<f64>,
    pub(in crate::steps::nevpt2) rho: Vec<f64>,
    pub(in crate::steps::nevpt2) eigenvalues: Vec<f64>,
    pub(in crate::steps::nevpt2) max_zeta: f64,
    pub(in crate::steps::nevpt2) term_ii_share: f64,
    pub(in crate::steps::nevpt2) gaps: crate::steps::nevpt2::response::Gaps,
    /// With dynamic weights `[casscf] dynamic_weights_beta`, the converged
    /// weights and the mix v = ρ + q + u.
    pub(in crate::steps::nevpt2) dynamic: Option<(f64, Vec<f64>, Vec<f64>)>,
}

/// `hessian.json`'s `terms` keys, in the order [`HessianOutput::terms`]
/// holds them (`docs/nevpt2_hessian.md`, "Steps"): E_xy, at one
/// root E_cas's response E_xλ λ^y and at a QD state E_ρ's L_Ax, then every
/// NEVPT2 part ([`PARTS`]'s, the skeleton among them), the dynamic
/// weights' two corrections and a QD state's term (ii).
pub(crate) const TERMS: [&str; 16] = [
    "exy", PARTS[8], PARTS[0], PARTS[9], PARTS[1], PARTS[2], PARTS[10], "skeleton", PARTS[3],
    PARTS[4], PARTS[5], PARTS[6], PARTS[7], PARTS[11], PARTS[12], "term_ii",
];

/// [`TERMS`]' the dynamic weights' alone: `hessian.json` holds them there.
const DW_TERMS: [&str; 2] = [PARTS[11], PARTS[12]];

/// [`TERMS`]' a QD state's alone: `hessian.json` holds them there.
const QD_TERMS: [&str; 3] = [PARTS[9], PARTS[10], "term_ii"];

/// The fields of `hessian.json` a load reads.
#[derive(Deserialize)]
struct TotalRecord {
    contraction: Contraction,
    asymmetry: f64,
    sum_rule: f64,
    e_casscf: f64,
    e_corr: f64,
}

/// `hessian.json` and `hessian.npy` beside `[nevpt2]` (`Hessian<Casscf>`'s
/// doc).
pub(crate) fn nevpt2_files(dims: &Dims) -> Vec<File<HessianOutput>> {
    let x = 3 * dims.n_atom;
    let total: HostArray<HessianOutput> = (|o| &o.total, |o| &mut o.total);
    Vec::from([
        File::record(RECORD, nevpt2_record, set_record),
        File::host(FILE, Vec::from([x, x]), false, total),
    ])
}

/// `hessian.json` from the `Output`.
fn nevpt2_record(out: &HessianOutput, shared: &Shared) -> Value {
    let x = 3 * shared.dims.n_atom;
    let mut record = json!({
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "frequencies": out.frequencies(),
    });
    let Some(n) = out.casscf().and_then(|c| c.nevpt2.as_ref()) else {
        return record;
    };
    let (max_zc, gap, residual, _) = n.multipliers;
    for (key, value) in [
        ("contraction", json!(n.contraction)),
        ("energy", json!(n.energies.0 + n.energies.1)),
        ("e_casscf", json!(n.energies.0)),
        ("e_corr", json!(n.energies.1)),
        ("max_zc", json!(max_zc)),
        ("max_lambda", json!(n.max_lambda)),
        ("min_inactive_gap", json!(gap)),
        ("residual", json!(residual)),
    ] {
        record[key] = value;
    }
    let r = &n.report;
    match n.contraction {
        Contraction::Sc => {
            record["defect"] = json!(r.defect);
            record["pairs"] = json!(r.pairs);
            record["mix_step"] = json!(r.mix_step);
            record["rounding"] = json!(r.rounding);
        }
        Contraction::Pc => {
            record["pc_floor"] = json!(n.pc_floor);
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
    if let Some(q) = &shared.options::<Hessian<Casscf>>().coordinates {
        record["coordinates"] = json!(q);
    }
    if let Some(qd) = &n.qd {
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
        if let Some((beta, weights, mix)) = &qd.dynamic {
            record["dynamic_weights_beta"] = json!(beta);
            record["weights"] = json!(weights);
            record["mix"] = json!(mix);
        }
    }
    if out.terms.is_some() {
        // `degenerate` is PC's alone, and the QD terms a QD state's.
        let (pc, qd) = (n.contraction == Contraction::Pc, n.qd.is_some());
        let dw = n.qd.as_ref().is_some_and(|q| q.dynamic.is_some());
        record["terms"] = (out.terms())
            .filter(|(name, _)| pc || *name != PARTS[7])
            .filter(|(name, _)| qd || !QD_TERMS.contains(name))
            .filter(|(name, _)| dw || !DW_TERMS.contains(name))
            .map(|(name, t)| (name.to_owned(), rows(t, x)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    record
}

/// `hessian.json` back into the `Output`, refusing another contraction.
fn set_record(out: &mut HessianOutput, _: &Shared, record: Value) -> Status {
    let r: TotalRecord = read_back::<Hessian<Casscf>, _>(RECORD, record)?;
    let Some(n) = out.casscf.as_mut().and_then(|c| c.nevpt2.as_mut()) else {
        return Ok(());
    };
    if r.contraction != n.contraction {
        return Err(Error::config(format!(
            "[hessian] load = true: '{RECORD}' is contraction {:?}, not [nevpt2]'s {:?}",
            r.contraction, n.contraction
        )));
    }
    n.energies = (r.e_casscf, r.e_corr);
    (out.asymmetry, out.sum_rule) = (r.asymmetry, r.sum_rule);
    Ok(())
}
