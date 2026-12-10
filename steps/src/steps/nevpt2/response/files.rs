//! `nevpt2_response`'s `Output` ([`Nevpt2ResponseOutput`]) and its files
//! (`docs/step_files.md`, "Files"): `nevpt2_response.json`, the
//! diagnostics and the class energies, which a load reads; the multipliers
//! Z (`nevpt2_z_orbital.npy`, over the packed pairs), z
//! (`nevpt2_z_ci.npy`, the root's full layout) and z^c
//! (`nevpt2_inactive.npy`, `n_mo × n_mo`); and the extra MO adjoint #3530's
//! derivative pass reads, h̄ (`nevpt2_adjoint_h.npy`, `n_mo × n_mo`), Λ
//! (`nevpt2_adjoint_lambda.npy`, `n_aux × n_mo × n_mo` in Fortran order,
//! the aux index fastest) and X (`nevpt2_adjoint_x.npy`, `n_mo × n_mo`).

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{DeviceBuf, HeapSlab};
use fb_mcscf::nevpt2::sc::Class;
use fb_mcscf::orbital_pairs::Pairs;
use serde::{Deserialize, Serialize};

use super::Nevpt2ResponseStep;
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray};
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::nevpt2::options::{Contraction, name};

/// `nevpt2_response.json`'s name.
pub(super) const RECORD: &str = "nevpt2_response.json";

/// The single-state NEVPT2 Lagrangian's answer over a one-root CASSCF:
/// the multipliers and z^c on the host, the extra MO adjoint (h̄, Λ, X) on
/// gpu0 for the derivative pass, and the diagnostics.
pub struct Nevpt2ResponseOutput {
    pub(super) contraction: Contraction,
    /// Z over the packed pairs, unweighted in `gen_g_hop`'s coordinates.
    pub(super) z_o: HeapSlab<f64>,
    /// z in the root's full layout.
    pub(super) z_c: HeapSlab<f64>,
    /// z^c, `n_mo × n_mo` column-major, symmetric.
    pub(super) zc: HeapSlab<f64>,
    /// h̄, `n_mo²`; Λ, `n_aux n_mo²` in B's `[p][q][Q]`; X, `n_mo²`
    /// column-major: E_corr + Φ's.
    pub(super) h_bar: DeviceBuf<f64>,
    pub(super) lambda: DeviceBuf<f64>,
    pub(super) x: DeviceBuf<f64>,
    /// Each class's energy, [`Class::ALL`]'s order.
    pub(super) classes: HeapSlab<f64>,
    /// PC's dropped counts, 0 under SC.
    pub(super) dropped: HeapSlab<u64>,
    pub(super) report: Report,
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

    /// Z over the packed pairs, and z in the root's full layout.
    #[must_use]
    pub fn multipliers(&self) -> (&[f64], &[f64]) {
        (&self.z_o, &self.z_c)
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
    #[serde(flatten)]
    report: Report,
    classes: Vec<ClassRecord>,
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
        report: out.report,
        classes,
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nevpt2_response.json` read back into `out`: refused, `InvalidConfig`
/// naming the step's table and the file, where its contraction is not the
/// config's or its classes are not eight.
fn set_record(out: &mut Nevpt2ResponseOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = crate::files::read_back::<Nevpt2ResponseStep, _>(RECORD, value)?;
    if r.contraction != out.contraction || r.classes.len() != 8 {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is the {:?} record of {} classes, not the config's {:?} \
             of eight",
            Nevpt2ResponseStep::TABLE,
            r.contraction,
            r.classes.len(),
            out.contraction
        )));
    }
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
    let dim = space.as_ref().map_or(0, |s| {
        let set = |k: usize| StringSet::new(s.n_act, k).map_or(0, |set| set.count());
        set(s.electrons.0) * set(s.electrons.1)
    });
    let z_o: HostArray<Nevpt2ResponseOutput> = (|out| &out.z_o, |out| &mut out.z_o);
    let z_c: HostArray<Nevpt2ResponseOutput> = (|out| &out.z_c, |out| &mut out.z_c);
    let zc: HostArray<Nevpt2ResponseOutput> = (|out| &out.zc, |out| &mut out.zc);
    Vec::from([
        File::record(RECORD, record, set_record),
        File::host("nevpt2_z_orbital.npy", Vec::from([count]), false, z_o),
        File::host("nevpt2_z_ci.npy", Vec::from([dim]), false, z_c),
        File::host("nevpt2_inactive.npy", Vec::from([m, m]), false, zc),
        File::device(
            "nevpt2_adjoint_h.npy",
            Vec::from([m, m]),
            |out| std::slice::from_ref(&out.h_bar),
            |out| std::slice::from_mut(&mut out.h_bar),
        ),
        File::device(
            "nevpt2_adjoint_lambda.npy",
            Vec::from([q, m, m]),
            |out| std::slice::from_ref(&out.lambda),
            |out| std::slice::from_mut(&mut out.lambda),
        ),
        File::device(
            "nevpt2_adjoint_x.npy",
            Vec::from([m, m]),
            |out| std::slice::from_ref(&out.x),
            |out| std::slice::from_mut(&mut out.x),
        ),
    ])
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
    Vec::from([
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
    ])
}
