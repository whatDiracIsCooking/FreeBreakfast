//! `casscf.json` and `rasscf.json`, the CASSCF steps' record, its reads
//! and the steps' report lines, in a module of their own beside the
//! steps' options.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::flow::Step;
use fb_mcscf::ras;
use serde::{Deserialize, Serialize};

use super::CasscfOutput;
use crate::bus::Shared;
use crate::registry::Entry;
use crate::steps::casci::options::spelled;
use crate::steps::selection::Space;
use crate::steps::{input, read_json};

/// `casscf.json`: the space, the weighted energy, each root's energy and
/// ⟨S²⟩, the weights, ‖g‖ at the end and at the start, and the loop's
/// counts; a load reads all but
/// the space, which it checks against `[casscf]`. `rasscf.json` is the
/// same record with the spec beside the space, `ras`, `max_holes` and
/// `max_electrons`, which a load and a start check against `[rasscf]`.
#[derive(Serialize, Deserialize)]
struct Record {
    ncas: usize,
    nelecas: usize,
    n_core: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ras: Option<[usize; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_holes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_electrons: Option<usize>,
    energy: f64,
    energies: Vec<f64>,
    spin_squares: Vec<f64>,
    weights: Vec<f64>,
    gradient_norm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    start_gradient_norm: Option<f64>,
    macro_iterations: usize,
    hessian_products: usize,
    jk_passes: usize,
}

/// `casscf.json` or `rasscf.json` built from `out`.
pub(super) fn record(out: &CasscfOutput, _: &Shared) -> serde_json::Value {
    let (na, nb) = out.space.electrons;
    let spec = out.ras();
    let record = Record {
        ncas: out.space.n_act,
        nelecas: na + nb,
        n_core: out.space.n_core,
        ras: spec.map(ras::Spec::ras),
        max_holes: spec.map(ras::Spec::max_holes),
        max_electrons: spec.map(ras::Spec::max_electrons),
        energy: out.energy,
        energies: out.energies.to_vec(),
        spin_squares: out.spin_squares.to_vec(),
        weights: out.weights.to_vec(),
        gradient_norm: out.gradient_norm,
        start_gradient_norm: out.start_gradient_norm,
        macro_iterations: out.counts.0,
        hessian_products: out.counts.1,
        jk_passes: out.counts.2,
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// The start from `input`'s files held to their space: where `input` holds
/// step `S`'s record, `casscf.json` or `rasscf.json` (a start made
/// elsewhere need not), its `ncas`, `nelecas`, `n_core` and spec are
/// `out`'s, which the CI's shape alone need not show (CAS(6, 4) and
/// CAS(2, 4) of a singlet: 16 determinants each).
///
/// # Errors
/// `InvalidConfig` naming `start = "input"` and the file for another
/// space; [`read_record`]'s for a record that cannot be read or parsed.
pub(super) fn carried<S: Entry>(shared: &Shared, out: &CasscfOutput) -> Status {
    let file = format!("{}.json", <S as Step<_>>::NAME);
    let path = input::<S>(shared)?.join(file);
    held(S::TABLE, &path, &out.space, out.ras())
}

/// The record at `path`, where there is one, held to `space` and `spec`
/// for the table `table`'s `start = "input"`: [`carried`]'s check, which
/// `[rasscf]`'s setup makes too. The file beside a record is in its
/// space's order, so `space` must select its core and active columns as
/// they are: an `active` naming others puts a virtual in the active space
/// and an active orbital among the virtuals, under a CI of the file's.
///
/// # Errors
/// `InvalidConfig` naming `start = "input"` and the file for another
/// space, for `active` naming other columns than the file's own, or for
/// one that does not parse; `Io` for one that cannot be read.
pub(super) fn held(
    table: &str,
    path: &std::path::Path,
    space: &Space,
    spec: Option<&ras::Spec>,
) -> Status {
    if !path.is_file() {
        return Ok(());
    }
    let refused = |why: String| {
        Error::config(format!(
            "[{table}] start = \"input\": '{}' {why}",
            path.display()
        ))
    };
    let r: Record = read_json(path, |why| {
        Error::config(format!("[{table}] start = \"input\": {why}"))
    })?;
    same_space(&r, space, spec).map_err(|why| {
        refused(format!(
            "is the record of {why}: the carried columns and CI are another space's"
        ))
    })?;
    own_columns(space).map_err(refused)
}

/// Whether `space` selects the columns of a file in its own order as they
/// are: its core `[0, n_core)` and its active orbitals the next `n_act`.
fn own_columns(space: &Space) -> std::result::Result<(), String> {
    let (core, act) = (space.n_core, space.n_act);
    let selected = &space.columns[..core + act];
    match selected.iter().enumerate().all(|(k, &column)| k == column) {
        true => Ok(()),
        false => Err(format!(
            "is a CASSCF's own record, its file's active orbitals its columns {core} to {}, \
             and active = {:?} selects others: leave active out to start from them",
            core + act - 1,
            &selected[core..]
        )),
    }
}

/// `r`'s space against `space` restricted by `spec`: where they differ,
/// both, the record's first.
fn same_space(
    r: &Record,
    space: &Space,
    spec: Option<&ras::Spec>,
) -> std::result::Result<(), String> {
    let (na, nb) = space.electrons;
    let limits = spec.map(|s| (s.ras(), (s.max_holes(), s.max_electrons())));
    let recorded = r.ras.map(|ras| {
        (
            ras,
            (r.max_holes.unwrap_or(0), r.max_electrons.unwrap_or(0)),
        )
    });
    match (r.ncas, r.nelecas, r.n_core) == (space.n_act, na + nb, space.n_core)
        && recorded == limits
    {
        true => Ok(()),
        false => Err(format!(
            "CAS({}, {}){} over a core of {}, not the config's CAS({}, {}){} over {}",
            r.nelecas,
            r.ncas,
            spelled(recorded),
            r.n_core,
            na + nb,
            space.n_act,
            spelled(limits),
            space.n_core
        )),
    }
}

/// Step `S`'s record, `casscf.json` or `rasscf.json`, read back into
/// `out`: refused, `InvalidConfig` naming the table and the file, where
/// its space, its spec or its roots are not the config's.
pub(super) fn set_record<S: Entry>(
    out: &mut CasscfOutput,
    _: &Shared,
    value: serde_json::Value,
) -> Status {
    let file = format!("{}.json", <S as Step<_>>::NAME);
    let r: Record = crate::files::read_back::<S, _>(&file, value)?;
    let (got, roots) = (r.energies.len(), out.energies.len());
    same_space(&r, &out.space, out.ras())
        .and_then(
            |()| match [got, r.spin_squares.len(), r.weights.len()] == [roots; 3] {
                true => Ok(()),
                false => Err(format!("{got} roots, not the config's {roots}")),
            },
        )
        .map_err(|why| {
            Error::config(format!(
                "[{}] load = true: '{file}' is the record of {why}",
                S::TABLE
            ))
        })?;
    out.energies.copy_from_slice(&r.energies);
    out.spin_squares.copy_from_slice(&r.spin_squares);
    out.weights.copy_from_slice(&r.weights);
    (out.energy, out.gradient_norm) = (r.energy, r.gradient_norm);
    out.start_gradient_norm = r.start_gradient_norm;
    out.counts = (r.macro_iterations, r.hessian_products, r.jk_passes);
    Ok(())
}

/// The step's lines: the space and the solution, then one a root;
/// `[rasscf]`'s named `rasscf`, with its spec.
pub(super) fn report(out: &CasscfOutput) -> Vec<String> {
    let (na, nb) = out.space.electrons;
    let (macro_iterations, products, passes) = out.counts;
    let name = if out.ras.is_some() {
        "rasscf"
    } else {
        "casscf"
    };
    let limits = out
        .ras()
        .map(|s| (s.ras(), (s.max_holes(), s.max_electrons())));
    let start = out
        .start_gradient_norm
        .map_or_else(String::new, |g| format!(" from {g:.3e}"));
    let head = format!(
        "{name}: CAS({}, {}){} over a core of {}, {na} alpha and {nb} beta active electrons; \
         E = {:.10} Eh, |g| = {:.3e}{start}; {macro_iterations} macro iterations, {products} \
         Hessian products, {passes} J/K calls",
        na + nb,
        out.space.n_act,
        spelled(limits),
        out.space.n_core,
        out.energy,
        out.gradient_norm
    );
    std::iter::once(head)
        .chain((0..out.energies.len()).map(|k| {
            format!(
                "{name}: root {k}: weight {:.6}, E = {:.10} Eh, <S^2> = {:.6}",
                out.weights[k], out.energies[k], out.spin_squares[k]
            )
        }))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Record, held, own_columns, same_space};
    use crate::steps::selection::Space;

    /// A record of `(ncas, nelecas, n_core)`, its other fields one root's.
    fn record((ncas, nelecas, n_core): (usize, usize, usize)) -> Record {
        Record {
            ncas,
            nelecas,
            n_core,
            ras: None,
            max_holes: None,
            max_electrons: None,
            energy: 0.0,
            energies: Vec::from([0.0]),
            spin_squares: Vec::from([0.0]),
            weights: Vec::from([1.0]),
            gradient_norm: 0.0,
            start_gradient_norm: None,
            macro_iterations: 2,
            hessian_products: 0,
            jk_passes: 0,
        }
    }

    /// A carried record of another space is refused, naming both, though
    /// the CI's shape is the config's: water's CAS(6, 4) and CAS(2, 4) both
    /// have 16 determinants. Its own space's passes.
    #[test]
    fn a_start_refuses_another_spaces_record() {
        let space = Space::new("casscf", (Some(4), Some(2), &[]), (5, 5, 24)).unwrap();
        assert_eq!((space.n_act, space.n_core), (4, 4));
        let other = Space::new("casscf", (Some(4), Some(6), &[]), (5, 5, 24)).unwrap();
        assert_eq!(
            crate::steps::casscf::options::dim(&space, None).unwrap(),
            crate::steps::casscf::options::dim(&other, None).unwrap(),
            "the two spaces' CI has one shape"
        );
        let why = same_space(&record((4, 6, 2)), &space, None).unwrap_err();
        assert_eq!(
            why,
            "CAS(6, 4) over a core of 2, not the config's CAS(2, 4) over 4"
        );
        // The core apart: the same CAS over another core, another charge's.
        assert!(same_space(&record((4, 2, 3)), &space, None).is_err());
        same_space(&record((4, 2, 4)), &space, None).unwrap();
    }

    /// A carried record's file is in its space's order, so an `active`
    /// naming other columns of it is refused, naming the file's active
    /// columns and the key, where the frontier, or `active` spelling it,
    /// passes. Decapentaene's SCF-order list over its CASSCF's own file
    /// puts three of the file's virtuals in the active space.
    #[test]
    fn a_start_refuses_an_active_list_over_its_own_files() {
        let occ = (36, 36, 200);
        let scf_order = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47];
        let reselected = Space::new("casscf", (Some(10), Some(10), &scf_order), occ).unwrap();
        let why = own_columns(&reselected).unwrap_err();
        assert!(why.contains("columns 31 to 40"), "{why}");
        assert!(
            why.contains("[31, 32, 33, 34, 35, 36, 37, 42, 46, 47]"),
            "{why}"
        );
        let frontier = Space::new("casscf", (Some(10), Some(10), &[]), occ).unwrap();
        own_columns(&frontier).unwrap();
        let spelled: Vec<usize> = (31..41).collect();
        own_columns(&Space::new("casscf", (Some(10), Some(10), &spelled), occ).unwrap()).unwrap();

        let dir =
            std::env::temp_dir().join(format!("fb_casscf_own_columns_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("casscf.json");
        let written = serde_json::to_string(&record((10, 10, 31))).unwrap();
        std::fs::write(&path, written).unwrap();
        let e = held("casscf", &path, &reselected, None).unwrap_err();
        assert!(
            e.message.contains("[casscf] start = \"input\""),
            "{}",
            e.message
        );
        assert!(e.message.contains("leave active out"), "{}", e.message);
        held("casscf", &path, &frontier, None).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
