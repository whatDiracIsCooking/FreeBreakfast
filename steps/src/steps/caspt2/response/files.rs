//! `caspt2_response`'s files (`docs/step_files.md`, "Files"), of its
//! `Output`: `caspt2_response.json` ([`Record`]), the energies, the
//! diagnostics and the arrays' names; the multipliers Z
//! (`caspt2_z_orbital.npy`, over the packed pairs), z (`caspt2_z_ci.npy`,
//! the root's full layout) and z^c (`caspt2_inactive.npy`, `n_mo × n_mo`);
//! and the extra MO adjoint, h̄ (`caspt2_adjoint_h.npy`, `n_mo × n_mo`), Λ
//! (`caspt2_adjoint_lambda.npy`, `n_aux × n_mo × n_mo` in Fortran order,
//! the aux index fastest) and X (`caspt2_adjoint_x.npy`, `n_mo × n_mo`).

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Status};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::caspt2::CLASSES;
use serde::{Deserialize, Serialize};

use super::{Caspt2ResponseOutput, Caspt2ResponseReport, Caspt2ResponseStep};
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;

/// The record's name.
const RECORD: &str = "caspt2_response.json";
/// The arrays' names: Z's, z's, z^c's, h̄'s, Λ's and X's.
const ARRAYS: [&str; 6] = [
    "caspt2_z_orbital.npy",
    "caspt2_z_ci.npy",
    "caspt2_inactive.npy",
    "caspt2_adjoint_h.npy",
    "caspt2_adjoint_lambda.npy",
    "caspt2_adjoint_x.npy",
];

/// One class: its share of E_shift, and what its cut dropped.
#[derive(Serialize, Deserialize)]
struct ClassRecord {
    name: String,
    energy: f64,
    dropped: usize,
}

/// `caspt2_response.json`.
#[derive(Serialize, Deserialize)]
struct Record {
    frozen_core: usize,
    shift: f64,
    imaginary_shift: f64,
    e_casscf: f64,
    e_shift: f64,
    e2: f64,
    classes: Vec<ClassRecord>,
    amplitude_residual: f64,
    multiplier_residual: f64,
    least_denominator: f64,
    phi: f64,
    max_zc: f64,
    min_inactive_gap: f64,
    residual: f64,
    products: usize,
    asymmetry: [f64; 6],
    #[serde(default)]
    arrays: Vec<String>,
}

/// `caspt2_response.json` from `out`.
fn record(out: &Caspt2ResponseOutput, _: &Shared) -> serde_json::Value {
    let r = &out.report;
    let (frozen_core, shift, imaginary_shift) = out.settings;
    let classes = (CLASSES.iter().zip(r.classes))
        .zip(r.dropped)
        .map(|((class, energy), dropped)| ClassRecord {
            name: format!("{class:?}"),
            energy,
            dropped,
        })
        .collect();
    let record = Record {
        frozen_core,
        shift,
        imaginary_shift,
        e_casscf: r.e_casscf,
        e_shift: r.e_shift,
        e2: r.e2,
        classes,
        amplitude_residual: r.solves[0],
        multiplier_residual: r.solves[1],
        least_denominator: r.least_denominator,
        phi: r.phi,
        max_zc: r.max_zc,
        min_inactive_gap: r.min_inactive_gap,
        residual: r.residual,
        products: r.products,
        asymmetry: r.asymmetry,
        arrays: ARRAYS.map(str::to_owned).to_vec(),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `caspt2_response.json` read back into `out`: refused, `InvalidConfig`
/// naming the step's table and the file, where its frozen core or shifts
/// are not the config's or its classes are not eight.
fn set_record(out: &mut Caspt2ResponseOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = read_back::<Caspt2ResponseStep, _>(RECORD, value)?;
    let settings = (r.frozen_core, r.shift, r.imaginary_shift);
    if settings != out.settings || r.classes.len() != CLASSES.len() {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is the record of {} classes at (frozen_core, shift, \
             imaginary_shift) = {settings:?}, not of eight at [caspt2]'s {:?}",
            Caspt2ResponseStep::TABLE,
            r.classes.len(),
            out.settings
        )));
    }
    out.report = Caspt2ResponseReport {
        e_casscf: r.e_casscf,
        e_shift: r.e_shift,
        e2: r.e2,
        classes: std::array::from_fn(|k| r.classes[k].energy),
        dropped: std::array::from_fn(|k| r.classes[k].dropped),
        solves: [r.amplitude_residual, r.multiplier_residual],
        least_denominator: r.least_denominator,
        phi: r.phi,
        max_zc: r.max_zc,
        min_inactive_gap: r.min_inactive_gap,
        residual: r.residual,
        products: r.products,
        asymmetry: r.asymmetry,
    };
    Ok(())
}

/// The record, the multipliers and the extra adjoint (the module doc).
pub(super) fn files(config: &Config, dims: &Dims) -> Vec<File<Caspt2ResponseOutput>> {
    let space = config.options::<CasscfStep>().space(config, dims).ok();
    let (m, q) = (dims.n_ao, dims.eri.n_aux);
    let count = (space.as_ref())
        .and_then(|s| Pairs::new(m, s.n_core, s.n_act).ok())
        .map_or(0, |p| p.count());
    let dim = space.as_ref().map_or(0, |s| {
        let set = |k: usize| StringSet::new(s.n_act, k).map_or(0, |set| set.count());
        set(s.electrons.0) * set(s.electrons.1)
    });
    let [z_o, z_c, zc, h_bar, lambda, x] = ARRAYS;
    let host = |name, shape: &[usize], array: HostArray<Caspt2ResponseOutput>| {
        File::host(name, shape.to_vec(), false, array)
    };
    Vec::from([
        File::record(RECORD, record, set_record),
        File::device(
            z_o,
            Vec::from([count]),
            |out| std::slice::from_ref(&out.z_o),
            |out| std::slice::from_mut(&mut out.z_o),
        ),
        File::device(
            z_c,
            Vec::from([dim]),
            |out| std::slice::from_ref(&out.z_c),
            |out| std::slice::from_mut(&mut out.z_c),
        ),
        host(zc, &[m, m], (|out| &out.zc, |out| &mut out.zc)),
        host(h_bar, &[m, m], (|out| &out.h_bar, |out| &mut out.h_bar)),
        host(
            lambda,
            &[q, m, m],
            (|out| &out.lambda, |out| &mut out.lambda),
        ),
        host(x, &[m, m], (|out| &out.x, |out| &mut out.x)),
    ])
}

/// The step's lines: the energies and the solves, then the diagnostics.
pub(super) fn report(out: &Caspt2ResponseOutput) -> Vec<String> {
    let r = &out.report;
    Vec::from([
        format!(
            "caspt2_response: E2 = {:.10} Eh over the CASSCF's {:.10}; the amplitudes at {:.1e}, \
             their multiplier at {:.1e}, the Z-vector at {:.3e} in {} products",
            r.e2, r.e_casscf, r.solves[0], r.solves[1], r.residual, r.products
        ),
        format!(
            "caspt2_response: max |z^c| {:.3e}, min inactive gap {:.3e}, Φ {:.3e}; the gate's \
             blocks {:?}",
            r.max_zc, r.min_inactive_gap, r.phi, r.asymmetry
        ),
    ])
}
