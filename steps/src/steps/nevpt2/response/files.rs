//! `nevpt2_response`'s `Output` ([`Nevpt2ResponseOutput`]) and its files
//! (`docs/step_files.md`, "Files"): `nevpt2_response.json`, the
//! diagnostics and the class energies, which a load reads, and of a QD
//! state its `quasi_degenerate` record (the state, H_eff's eigenvalues, the
//! mix ρ, with dynamic weights ρ + q + u, ζ's pair matrix, Θ and the
//! gaps, [`super::qd_record`]'s), and with dynamic weights
//! `response_residuals`, each root's Z-vector's true residual; the
//! multipliers Z (`nevpt2_z_orbital.npy`, over the packed pairs), z
//! (`nevpt2_z_ci.npy`, every root's full layout, root r's from `r dim`)
//! and z^c (`nevpt2_inactive.npy`, `n_mo × n_mo`); and the extra MO adjoint #3530's
//! derivative pass reads, h̄ (`nevpt2_adjoint_h.npy`, `n_mo × n_mo`), Λ
//! (`nevpt2_adjoint_lambda.npy`, `n_aux × n_mo × n_mo` in Fortran order,
//! the aux index fastest) and X (`nevpt2_adjoint_x.npy`, `n_mo × n_mo`).
//! Of a coupling, the `coupling` module's (h_PQ's own, beside d^CAS's and
//! d^PT2's), alone in the state's place, the mix, ζ and Θ empty, beside
//! `[gradient]` after QD state K's; with dynamic weights, `kept`'s.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{DeviceBuf, HeapSlab};
use fb_mcscf::nevpt2::sc::Class;
use fb_mcscf::orbital_pairs::Pairs;
use serde::{Deserialize, Serialize};

use super::Nevpt2ResponseStep;
use super::coupling::{self, Coupling, CouplingRecord};
use super::dynamic::kept::{self, Kept, WeightTerms};
use super::nac;
use super::qd::{self, Qd};
use super::qd_record::{self, QdRecord};
use crate::bus::{Config, Dims, Shared};
use crate::files::File;
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::nevpt2::options::{Contraction, name};

/// `nevpt2_response.json`'s name.
pub(super) const RECORD: &str = "nevpt2_response.json";

/// The NEVPT2 Lagrangian's answer, of a one-root CASSCF's state or of one
/// QD state of a state average: the multipliers and z^c, the extra MO
/// adjoint (h̄, Λ, X) for the derivative pass, the diagnostics, and of a
/// QD state the mix, ζ's pairs and Θ the pass takes beside them.
pub struct Nevpt2ResponseOutput {
    pub(super) contraction: Contraction,
    /// The frozen core orbitals, `[nevpt2] frozen_core`'s count.
    pub(super) frozen: usize,
    /// Z over the packed pairs, unweighted in `gen_g_hop`'s coordinates,
    /// on gpu0, as the derivative pass reads it.
    pub(super) z_o: DeviceBuf<f64>,
    /// z in every root's full layout, side by side, on gpu0.
    pub(super) z_c: DeviceBuf<f64>,
    /// z^c, `n_mo × n_mo` column-major, symmetric.
    pub(in crate::steps::nevpt2) zc: HeapSlab<f64>,
    /// h̄, `n_mo²`; Λ, `n_aux n_mo²` in B's `[p][q][Q]`; X, `n_mo²`
    /// column-major: E_corr + Φ's, on the host, the derivative pass's
    /// extra MO adjoint.
    pub(super) h_bar: HeapSlab<f64>,
    pub(super) lambda: HeapSlab<f64>,
    pub(super) x: HeapSlab<f64>,
    /// Each class's energy, [`Class::ALL`]'s order.
    pub(super) classes: HeapSlab<f64>,
    /// PC's dropped counts, 0 under SC.
    pub(super) dropped: HeapSlab<u64>,
    pub(super) report: Report,
    /// Each root's Z-vector's residual with dynamic weights, else empty.
    pub(super) residuals: HeapSlab<f64>,
    /// Of a QD state, what the pass takes beside the one root's; none at
    /// one root.
    pub(super) qd: Option<Qd>,
    /// Of a QD coupling, h_PQ's, d^CAS's and d^PT2's ([`nac::solves_state`]).
    pub(super) coupling: Option<Coupling>,
    /// Of a QD state with dynamic weights, [`Kept`]; none otherwise.
    pub(super) kept: Option<Kept>,
}

/// The run's scalars.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(super) struct Report {
    /// The CASSCF root's energy, hartree.
    pub(super) e_casscf: f64,
    /// The correlation energy, the classes' sum, hartree.
    pub(super) e_corr: f64,
    /// Φ = ⟨z^c, f⟩.
    pub(super) phi: f64,
    /// The largest |z^c_pq|.
    pub(super) max_zc: f64,
    /// The smallest inactive |ε_p − ε_q|.
    pub(super) min_inactive_gap: f64,
    /// The Z-vector's true residual and H̃'s products.
    pub(super) residual: f64,
    pub(super) products: usize,
    /// The gate's six blocks: core–core, active–active, virtual–virtual,
    /// active–core, virtual–core, virtual–active.
    pub(super) asymmetry: [f64; 6],
}

impl Nevpt2ResponseOutput {
    /// The contraction differentiated.
    #[must_use]
    pub fn contraction(&self) -> Contraction {
        self.contraction
    }

    /// The correlation energy, hartree, the eight classes' sum.
    #[must_use]
    pub fn correlation_energy(&self) -> f64 {
        self.report.e_corr
    }

    /// The eight class energies, hartree, [`Class::ALL`]'s order.
    #[must_use]
    pub fn class_energies(&self) -> &[f64] {
        &self.classes
    }

    /// The Z-vector's true residual and H̃'s products.
    #[must_use]
    pub fn residual(&self) -> (f64, usize) {
        (self.report.residual, self.report.products)
    }

    /// The gate's six blocks' largest |A^L_pq|: core–core, active–active,
    /// virtual–virtual, active–core, virtual–core, virtual–active.
    #[must_use]
    pub fn asymmetry(&self) -> [f64; 6] {
        self.report.asymmetry
    }

    /// z^c's largest element and the smallest inactive gap it divides by.
    #[must_use]
    pub fn inactive(&self) -> (f64, f64) {
        (self.report.max_zc, self.report.min_inactive_gap)
    }

    /// Z over the packed pairs, and z in every root's full layout, side
    /// by side, on gpu0.
    #[must_use]
    pub fn multipliers(&self) -> (&DeviceBuf<f64>, &DeviceBuf<f64>) {
        (&self.z_o, &self.z_c)
    }

    /// The mix the derivative pass takes, ρ = diag W over the roots of a
    /// QD state, `[1]` at one root.
    pub(crate) fn mix(&self) -> &[f64] {
        self.qd.as_ref().map_or(&[1.0], |q| &q.mix)
    }

    /// Of a QD state, ζ's pair matrix ([`Qd`]'s layout); none at one root.
    pub(crate) fn pairs(&self) -> Option<&[f64]> {
        self.qd.as_ref().map(|q| &q.pairs[..])
    }

    /// Of a QD coupling, its part, h_PQ's, d^CAS's and d^PT2's; none
    /// otherwise.
    pub(crate) fn coupling(&self) -> Option<&Coupling> {
        self.coupling.as_ref()
    }

    /// Of a QD state, Θ every pair r < s; empty at one root.
    pub(crate) fn theta(&self) -> &[f64] {
        self.qd.as_ref().map_or(&[], |q| &q.theta)
    }

    /// Of a QD state, what `gradient.json` records of it: the state,
    /// H_eff's eigenvalues, `max_zeta`, `root_gap` and `heff_gap`.
    pub(crate) fn state(&self) -> Option<(usize, &[f64], [f64; 3])> {
        self.qd.as_ref().map(|q| {
            let r = q.report;
            (
                q.state,
                &q.eigenvalues[..],
                [r.max_zeta, r.root_gap, r.heff_gap],
            )
        })
    }

    /// The extra MO adjoint (h̄, Λ, X) the derivative pass reads
    /// (`fb_mcscf::gradient::MoAdjoint`'s layouts).
    #[must_use]
    pub fn adjoint(&self) -> fb_mcscf::gradient::MoAdjoint<'_> {
        fb_mcscf::gradient::MoAdjoint {
            h_bar: &self.h_bar,
            lambda: &self.lambda,
            x: &self.x,
        }
    }

    /// The contraction's and the run's scalars `gradient.json` records:
    /// `e_casscf`, `e_corr`, `max_zc`, `min_inactive_gap` and the gate's
    /// six blocks, and PC's dropped counts (empty under SC).
    pub(crate) fn report(&self) -> (f64, f64, f64, f64, [f64; 6], Vec<u64>) {
        let r = &self.report;
        let dropped = match self.contraction {
            Contraction::Pc => self.dropped.to_vec(),
            Contraction::Sc => Vec::new(),
        };
        (
            r.e_casscf,
            r.e_corr,
            r.max_zc,
            r.min_inactive_gap,
            r.asymmetry,
            dropped,
        )
    }
}

/// One class in the record.
#[derive(Serialize, Deserialize)]
struct ClassRecord {
    name: String,
    energy: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dropped: Option<u64>,
}

/// `nevpt2_response.json`.
#[derive(Serialize, Deserialize)]
struct Record {
    contraction: Contraction,
    #[serde(default)]
    frozen_core: usize,
    #[serde(flatten)]
    report: Report,
    classes: Vec<ClassRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    quasi_degenerate: Option<QdRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    response_residuals: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    coupling: Option<CouplingRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dynamic: Option<WeightTerms>,
}

/// `nevpt2_response.json` from `out`.
fn record(out: &Nevpt2ResponseOutput, _: &Shared) -> serde_json::Value {
    let pc = out.contraction == Contraction::Pc;
    let classes = (Class::ALL.iter().enumerate())
        .map(|(k, &class)| ClassRecord {
            name: name(class),
            energy: out.classes[k],
            dropped: pc.then(|| out.dropped[k]),
        })
        .collect();
    let record = Record {
        contraction: out.contraction,
        frozen_core: out.frozen,
        report: out.report,
        classes,
        quasi_degenerate: out.qd.as_ref().map(qd_record::record),
        response_residuals: out.residuals.to_vec(),
        coupling: out.coupling.as_ref().map(coupling::record),
        dynamic: out.kept.as_ref().map(kept::record),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nevpt2_response.json` read back into `out`: refused, `InvalidConfig`
/// naming the step's table and the file, where its contraction or its
/// frozen count is not the config's or its classes are not eight, or its
/// QD state, root residuals or weight terms are not the config's.
fn set_record(out: &mut Nevpt2ResponseOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = crate::files::read_back::<Nevpt2ResponseStep, _>(RECORD, value)?;
    let config = (out.contraction, out.frozen);
    if (r.contraction, r.frozen_core) != config || r.classes.len() != 8 {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is the {:?} record of {} classes at {} frozen, not the \
             config's {:?} of eight at {}",
            Nevpt2ResponseStep::TABLE,
            r.contraction,
            r.classes.len(),
            r.frozen_core,
            config.0,
            config.1
        )));
    }
    qd_record::read_back(r.quasi_degenerate, out.qd.as_mut())?;
    kept::read_back((r.response_residuals, r.dynamic), out)?;
    coupling::read_back(r.coupling, out.coupling.as_mut())?;
    out.report = r.report;
    for (k, class) in r.classes.iter().enumerate() {
        out.classes[k] = class.energy;
        out.dropped[k] = class.dropped.unwrap_or(0);
    }
    Ok(())
}

/// The record, the multipliers and the extra adjoint (the module doc).
pub(super) fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2ResponseOutput>> {
    let space = config.options::<CasscfStep>().space(config, dims).ok();
    let (m, q) = (dims.n_ao, dims.eri.n_aux);
    let count = space
        .as_ref()
        .and_then(|s| Pairs::new(m, s.n_core, s.n_act).ok())
        .map_or(0, |p| p.count());
    let roots = config.options::<CasscfStep>().nroots;
    let dim = space.as_ref().map_or(0, |s| {
        let set = |k: usize| StringSet::new(s.n_act, k).map_or(0, |set| set.count());
        set(s.electrons.0) * set(s.electrons.1) * roots
    });
    let mut files = Vec::from([File::record(RECORD, record, set_record)]);
    // h_PQ's own, and the state's beside them where it solves one.
    let coupling = nac::states(config).map(|_| coupling::files((count, dim, m, q)));
    files.extend(coupling.into_iter().flatten());
    if !nac::solves_state(config) {
        return files;
    }
    files.extend::<[File<Nevpt2ResponseOutput>; 6]>([
        File::device(
            "nevpt2_z_orbital.npy",
            Vec::from([count]),
            |out| std::slice::from_ref(&out.z_o),
            |out| std::slice::from_mut(&mut out.z_o),
        ),
        File::device(
            "nevpt2_z_ci.npy",
            Vec::from([dim]),
            |out| std::slice::from_ref(&out.z_c),
            |out| std::slice::from_mut(&mut out.z_c),
        ),
        File::host(
            "nevpt2_inactive.npy",
            Vec::from([m, m]),
            false,
            (|out| &out.zc, |out| &mut out.zc),
        ),
        File::host(
            "nevpt2_adjoint_h.npy",
            Vec::from([m, m]),
            false,
            (|out| &out.h_bar, |out| &mut out.h_bar),
        ),
        File::host(
            "nevpt2_adjoint_lambda.npy",
            Vec::from([q, m, m]),
            false,
            (|out| &out.lambda, |out| &mut out.lambda),
        ),
        File::host(
            "nevpt2_adjoint_x.npy",
            Vec::from([m, m]),
            false,
            (|out| &out.x, |out| &mut out.x),
        ),
    ]);
    files.extend(kept::files(config, (count, dim / roots.max(1), roots)));
    files
}

/// `got`, the Lagrangian's answer, into `out`'s class energies and
/// report, beside the CASSCF's root energy `e_casscf` and PC's `dropped`.
pub(super) fn set(
    out: &mut Nevpt2ResponseOutput,
    got: &fb_mcscf::nevpt2::lagrangian::Lagrangian,
    e_casscf: f64,
    dropped: [u64; 8],
) {
    for (k, class) in got.energies.classes.iter().enumerate() {
        out.classes[k] = class.energy;
    }
    out.dropped.copy_from_slice(&dropped);
    out.report = Report {
        e_casscf,
        e_corr: got.energies.total,
        phi: got.phi,
        max_zc: got.multipliers.max_z,
        min_inactive_gap: got.multipliers.min_gap,
        residual: got.residual,
        products: got.products,
        asymmetry: got.asymmetry,
    };
}

/// The step's lines.
pub(super) fn report(out: &Nevpt2ResponseOutput) -> Vec<String> {
    let r = &out.report;
    let qd = (out.qd.as_ref().map(qd::line)).into_iter();
    let qd = qd.chain(out.coupling.as_ref().map(coupling::line));
    let lines = [
        format!(
            "nevpt2_response: {:?} E_corr = {:.10} Eh over the CASSCF's {:.10}; the Z-vector at \
             {:.3e} in {} products",
            out.contraction, r.e_corr, r.e_casscf, r.residual, r.products
        ),
        format!(
            "nevpt2_response: max |z^c| {:.3e}, min inactive gap {:.3e}, Φ {:.3e}; the gate's \
             blocks {:?}",
            r.max_zc, r.min_inactive_gap, r.phi, r.asymmetry
        ),
    ];
    let roots = (!out.residuals.is_empty()).then(|| {
        format!(
            "nevpt2_response: with dynamic weights, the roots' Z-vectors at {:?}",
            &out.residuals[..]
        )
    });
    lines.into_iter().chain(qd).chain(roots).collect()
}
