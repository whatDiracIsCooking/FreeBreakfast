//! `[nevpt2_response] start = "input"` (`docs/nevpt2_gradient.md`,
//! "Config"): the last MD step's QD columns, read from `input`, carried to
//! this geometry as each one's solve's start, and its ρ handed to H̃
//! ([`fb_mcscf::relaxed_hessian::RelaxedHessian::probed`]), so the step
//! runs no probe column. The setup's refusals ([`check`]), the host
//! scratch ([`Spans`]) and the carry ([`carry`]).
//!
//! The columns are those [`Nevpt2ResponseOutput::carried`] gives back of
//! a run, read from its files rather than its whole load (Λ alone is
//! `n_aux n_mo²` a state): each state's Z and z its slab of
//! `nevpt2_z_*`, its Θ the record's `quasi_degenerate.theta`, then of a
//! coupling h_PQ's `nevpt2_hpq_z_*` and the record's `numerator` Θ, every
//! one at the rotating pairs of this run's weights. Each is carried by
//! [`transport`] from `input`'s CASSCF frame (`casscf_orbitals.npy`,
//! `casscf_ci.npy`) into this one's, S this geometry's: the roots' signs
//! aligned by their CI overlaps. h_PQ's column is bilinear in R_P and R_Q,
//! H_eff's eigenvectors, whose own signs follow the roots': it is then
//! times σ_P σ_Q, σ_X the sign of R_Xᵀ diag(s) R_X′, R the record's and R′
//! this run's. A state's W = R_K R_Kᵀ takes no sign.
//!
//! [`Nevpt2ResponseOutput::carried`]: super::Nevpt2ResponseOutput::carried

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::turn_read;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::transport::{transport, work_len};
use fb_mcscf::zvector::rotating_pairs;
use serde_json::Value;

use super::Nevpt2ResponseStep;
use super::coupling::{HPQ_Z_CI, HPQ_Z_ORBITAL};
use super::files::{RECORD, Z_CI, Z_ORBITAL};
use super::nac;
use super::options::Nevpt2ResponseStart;
use super::qd::states;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::options::ORBITALS;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::overlap::OverlapStep;
use crate::steps::{GPU0, check_file, read_file_in, read_json};

/// The CASSCF's CI file in `input`, `dim × nroots`, the roots' frame.
const CI: &str = "casscf_ci.npy";

/// The columns the step solves and carries: each state's, then a
/// coupling's h_PQ.
fn columns(config: &Config) -> usize {
    let solved = usize::from(nac::solves_state(config)) * states(config).len();
    solved + usize::from(nac::states(config).is_some())
}

/// `n_ao`, the packed pairs and one root's CI length over `config`'s
/// `[casscf]` space; none where it does not fit (the CASSCF's refusal).
fn shape(config: &Config, dims: &Dims) -> Option<(usize, usize, usize)> {
    let space = config.options::<CasscfStep>().space(config, dims).ok()?;
    let count = Pairs::new(dims.n_ao, space.n_core, space.n_act)
        .ok()?
        .count();
    let set = |k: usize| StringSet::new(space.n_act, k).map_or(0, |s| s.count());
    let dim = set(space.electrons.0) * set(space.electrons.1);
    Some((dims.n_ao, count, dim))
}

/// The refusals of `start = "input"`, each `InvalidConfig` naming the key
/// and, of a file, its path: beside `load`, with no `input`, outside
/// `[nevpt2] quasi_degenerate` (the start is a QD column's), and with a
/// file missing or of another frame: the CASSCF's orbitals and CI, each
/// column's Z and z of another basis, space or roots, a record without
/// `rho`, or of other `[gradient] roots` or states, or another coupling
/// (`[nac] states`, `pieces`, or none where the config has one).
pub(super) fn check(config: &Config, dims: &Dims) -> Result<()> {
    let options = config.options::<Nevpt2ResponseStep>();
    if options.start != Nevpt2ResponseStart::Input {
        return Ok(());
    }
    let at = (config.tables.at(Nevpt2ResponseStep::TABLE)).unwrap_or_default();
    let refused =
        |why: String| Error::config(format!("{at}: [nevpt2_response] start = \"input\": {why}"));
    if options.load {
        return Err(refused("refused beside load = true".to_owned()));
    }
    let Some(input) = &config.input else {
        return Err(refused(
            "no input is set, the directory the last step's files are read from".to_owned(),
        ));
    };
    let roots = config.options::<CasscfStep>().nroots;
    if !(config.written::<Nevpt2Step>() && config.options::<Nevpt2Step>().quasi_degenerate)
        || roots < 2
    {
        return Err(refused(
            "the start is a QD column's: [nevpt2] quasi_degenerate over two or more roots"
                .to_owned(),
        ));
    }
    let Some((n, count, dim)) = shape(config, dims) else {
        return Ok(());
    };
    let states = states(config);
    let each = |len: usize| match states.len() {
        1 => Vec::from([len]),
        k => Vec::from([len, k]),
    };
    check_file(input, ORBITALS, &[n, n], refused)?;
    check_file(input, CI, &[dim, roots], refused)?;
    if nac::solves_state(config) {
        check_file(input, Z_ORBITAL, &each(count), refused)?;
        check_file(input, Z_CI, &each(roots * dim), refused)?;
    }
    if nac::states(config).is_some() {
        check_file(input, HPQ_Z_ORBITAL, &[count], refused)?;
        check_file(input, HPQ_Z_CI, &[roots * dim], refused)?;
    }
    let path = input.join(RECORD);
    check_file(input, RECORD, &[], refused)?;
    let record: Value = read_json(&path, refused)?;
    let frame = |why: String| Err(refused(format!("'{}' {why}", path.display())));
    if !record["rho"].is_f64() {
        return frame("holds no rho, H̃'s, which the start hands it".to_owned());
    }
    let (got, want) = (frame_of(&record), wanted(config));
    if got != want {
        return frame(format!("is of {got}, not the config's {want}"));
    }
    Ok(())
}

/// The columns a record holds, as [`wanted`] spells the config's.
fn frame_of(record: &Value) -> String {
    let qd = &record["quasi_degenerate"];
    let states = match &record["states"] {
        Value::Null => qd["state"].as_u64().map(|k| Vec::from([k])),
        s => s
            .as_array()
            .map(|s| s.iter().filter_map(Value::as_u64).collect()),
    };
    // A coupling alone's QD part holds no state's mix.
    let mix = |m: &Value| m.as_array().is_some_and(|m| !m.is_empty());
    let solved = states.filter(|_| mix(&qd["mix"]));
    let coupling = &record["coupling"];
    let coupling =
        (!coupling.is_null()).then(|| (coupling["states"].clone(), coupling["pieces"].clone()));
    spelled(solved, coupling.map(|(s, p)| (s.to_string(), p.as_bool())))
}

/// The columns `config` solves.
fn wanted(config: &Config) -> String {
    let solved =
        nac::solves_state(config).then(|| states(config).iter().map(|&k| k as u64).collect());
    let pieces = config
        .options::<crate::steps::nac::Nac<crate::steps::densities::Nevpt2>>()
        .pieces;
    let coupling = nac::states(config).map(|(p, q)| (format!("[{p},{q}]"), Some(pieces)));
    spelled(solved, coupling)
}

/// The QD states `solved` and the coupling, its pair and `pieces`.
fn spelled(solved: Option<Vec<u64>>, coupling: Option<(String, Option<bool>)>) -> String {
    let states = solved.map_or("no state's column".to_owned(), |s| format!("states {s:?}"));
    let coupling = coupling.map_or("no coupling".to_owned(), |(s, p)| {
        format!("the coupling {s} at pieces = {p:?}")
    });
    format!("{states} and {coupling}")
}

/// The carry's host scratch, pinned: S, C and the roots at this geometry
/// (their downloads), `input`'s C and roots, the columns' stacks as
/// [`transport`] takes them, its work and the roots' overlaps.
pub(super) struct Spans {
    s: Span<f64>,
    c: Span<f64>,
    roots: Span<f64>,
    from: (Span<f64>, Span<f64>),
    stacks: (Span<f64>, Span<f64>, Span<f64>),
    work: Span<f64>,
    overlaps: Span<f64>,
}

impl Spans {
    /// Laid past `pinned`'s tenants under `start = "input"`; none
    /// otherwise.
    pub(super) fn new(shared: &Shared, pinned: &mut Layout) -> Option<Spans> {
        let config = &shared.config;
        if config.options::<Nevpt2ResponseStep>().start != Nevpt2ResponseStart::Input {
            return None;
        }
        let (n, count, dim) = shape(config, &shared.dims)?;
        let (r, k) = (config.options::<CasscfStep>().nroots, columns(config));
        Some(Spans {
            s: pinned.span(n * n),
            c: pinned.span(n * n),
            roots: pinned.span(r * dim),
            from: (pinned.span(n * n), pinned.span(r * dim)),
            stacks: (
                pinned.span(k * count),
                pinned.span(k * r * dim),
                pinned.span(k * r * (r - 1) / 2),
            ),
            work: pinned.span(work_len(n, n)),
            overlaps: pinned.span(r),
        })
    }
}

/// The carried start: H̃'s ρ, and each column's (Z, z, Θ) as its entry
/// takes it, in [`columns`]' order.
pub(super) struct Start<'s> {
    pub(super) rho: f64,
    stacks: (
        PinnedScratch<'s, f64>,
        PinnedScratch<'s, f64>,
        PinnedScratch<'s, f64>,
    ),
    lens: (usize, usize, usize),
    coupling: usize,
}

impl Start<'_> {
    /// A coupling's h_PQ column's (Z, z, Θ), the last.
    pub(super) fn coupling(&self) -> (&[f64], &[f64], &[f64]) {
        self.column(self.coupling)
    }

    /// Column `j`'s (Z, z, Θ).
    pub(super) fn column(&self, j: usize) -> (&[f64], &[f64], &[f64]) {
        let (o, c, t) = self.lens;
        (
            &self.stacks.0[j * o..][..o],
            &self.stacks.1[j * c..][..c],
            &self.stacks.2[j * t..][..t],
        )
    }
}

/// The start of the module doc where `spans` are laid, from `input`
/// into their scratch on `scratch`: S at this geometry (the overlap step's), the
/// CASSCF's C `c` (`n_ao × n_ao`) and roots `vectors` at `weights`, and
/// H_eff's `eigenvectors` here (column k at `k n`), of a coupling its
/// pair; one line of the roots' overlaps and σ_P σ_Q. None without.
///
/// # Errors
/// A download's or a read's failure; `InvalidConfig` for a record setup
/// refuses first, and the space's.
#[allow(
    clippy::type_complexity,
    reason = "this geometry's frame, as the transport takes it"
)]
pub(super) fn carry<'s>(
    view: &View<'_, MainBus, Nevpt2ResponseStep>,
    held: &mut Held<'_>,
    (spans, scratch): (Option<Spans>, &'s Lease<'_>),
    (c, vectors, weights): (Part<'_, f64>, Part<'_, f64>, &[f64]),
    eigenvectors: &[f64],
) -> Result<Option<Start<'s>>> {
    let Some(spans) = spans else {
        return Ok(None);
    };
    let shared = view.shared();
    let space = shared
        .options::<CasscfStep>()
        .space(&shared.config, &shared.dims)?;
    let pairs = &Pairs::new(shared.dims.n_ao, space.n_core, space.n_act)?;
    let overlap = view.read(OverlapStep);
    let s = part(overlap.s(), 0, shared.dims.n_ao.pow(2));
    let config = &shared.config;
    let input = crate::steps::input::<Nevpt2ResponseStep>(shared)?;
    let refused = |why: String| {
        Error::config(format!(
            "[{}] start = \"input\": {why}",
            Nevpt2ResponseStep::TABLE
        ))
    };
    let record: Value = read_json(&input.join(RECORD), refused)?;
    let rho = record["rho"]
        .as_f64()
        .ok_or_else(|| refused(format!("'{RECORD}' holds no rho")))?;
    let (n, r) = (shared.dims.n_ao, weights.len());
    let (count, rows) = (pairs.count(), vectors.len());
    let dim = rows / r;
    let k = columns(config);
    let rotating = rotating_pairs(weights).filter(|&p| p).count();
    let pin = |span| scratch.pinned(GPU0, span);
    let (mut from_c, mut from_ci) = (pin(spans.from.0), pin(spans.from.1));
    read_file_in(input, ORBITALS, &[n, n], &mut from_c)?;
    read_file_in(input, CI, &[dim, r], &mut from_ci)?;
    let (mut orbital, mut ci, mut theta) = (
        pin(spans.stacks.0),
        pin(spans.stacks.1),
        pin(spans.stacks.2),
    );
    // Θ every pair r < s in the record, at this run's rotating pairs.
    let states = states(config);
    let solved = usize::from(nac::solves_state(config)) * states.len();
    let theta_of = &record["quasi_degenerate"]["theta"];
    if solved > 0 {
        let each = |len: usize| match solved {
            1 => Vec::from([len]),
            k => Vec::from([len, k]),
        };
        read_file_in(
            input,
            Z_ORBITAL,
            &each(count),
            &mut orbital[..solved * count],
        )?;
        read_file_in(input, Z_CI, &each(rows), &mut ci[..solved * rows])?;
    }
    let pq = nac::states(config);
    if pq.is_some() {
        let (o, c) = (
            &mut orbital[solved * count..k * count],
            &mut ci[solved * rows..k * rows],
        );
        read_file_in(input, HPQ_Z_ORBITAL, &[count], o)?;
        read_file_in(input, HPQ_Z_CI, &[rows], c)?;
    }
    let thetas = (0..solved)
        .map(|j| if solved > 1 { &theta_of[j] } else { theta_of })
        .chain(pq.map(|_| &record["coupling"]["numerator"][2]));
    for (j, every) in thetas.enumerate() {
        let every: Vec<f64> = serde_json::from_value(every.clone())
            .map_err(|e| refused(format!("'{RECORD}': column {j}'s Θ: {e}")))?;
        let at = (rotating_pairs(weights).zip(every)).filter_map(|(p, t)| p.then_some(t));
        for (to, t) in theta[j * rotating..(j + 1) * rotating].iter_mut().zip(at) {
            *to = t;
        }
    }
    let on = held.gpu(GPU0).stream();
    let h_s = turn_read!(on.download(pin(spans.s), &s)?)?;
    let h_c = turn_read!(on.download(pin(spans.c), &c)?)?;
    let h_roots = turn_read!(on.download(pin(spans.roots), &vectors)?)?;
    let (mut work, mut overlaps) = (pin(spans.work), pin(spans.overlaps));
    let none: Vec<Option<(usize, usize)>> = (0..k).map(|_| None).collect();
    transport(
        (&from_c[..n * n], &h_c[..n * n]),
        &h_s[..n * n],
        (&from_ci[..rows], &h_roots[..rows]),
        (pairs, weights),
        &none,
        (
            &mut orbital[..k * count],
            &mut ci[..k * rows],
            &mut theta[..k * rotating],
        ),
        (&mut work[..], &mut overlaps[..r]),
    );
    // h_PQ's σ_P σ_Q: each eigenvector's sign against the record's.
    let mut parity = 1.0;
    if let Some((p, q)) = pq {
        let before: Vec<f64> =
            serde_json::from_value(record["coupling"]["eigenvectors"].clone())
                .map_err(|e| refused(format!("'{RECORD}': the coupling's eigenvectors: {e}")))?;
        let sigma = |x: usize| -> f64 {
            (0..r)
                .map(|m| before[m + r * x] * overlaps[m].signum() * eigenvectors[m + r * x])
                .sum::<f64>()
                .signum()
        };
        parity = sigma(p) * sigma(q);
        let j = k - 1;
        let column = (orbital[j * count..(j + 1) * count].iter_mut())
            .chain(&mut ci[j * rows..(j + 1) * rows])
            .chain(&mut theta[j * rotating..(j + 1) * rotating]);
        for x in column {
            *x *= parity;
        }
    }
    log::info!(
        "nevpt2_response: the start carried from '{}': ρ {rho:.6e}, the roots' CI overlaps {:?}, \
         h_PQ's σ_P σ_Q {parity}",
        input.display(),
        &overlaps[..r]
    );
    Ok(Some(Start {
        rho,
        stacks: (orbital, ci, theta),
        lens: (count, rows, rotating),
        coupling: k - 1,
    }))
}

#[cfg(test)]
mod tests {
    //! `start = "input"`'s refusals (tier 3): with no `input`, outside
    //! `quasi_degenerate`, with a CI of another active space, a record
    //! without `rho` and one of another state, each `InvalidConfig` naming
    //! the key and, of a file, its path.

    use fb_core::error_handling::{Error, ErrorKind};
    use fb_core_gpu::budget::Backing;
    use fb_mcscf::orbital_pairs::Pairs;

    use crate::bus::Config;

    /// Water's SA2-CAS(4,4) in cc-pVDZ, QD state 1's gradient, started
    /// from `input`, with `extra` after it.
    const WATER: &str = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[casscf]\nncas = 4\n\
                         nelecas = 4\nnroots = 2\n[gradient]\nroot = 1\n\
                         [nevpt2_response]\nstart = \"input\"\n";

    /// The dry run's refusal of `WATER` with `nevpt2` its `[nevpt2]`
    /// table, over `input`.
    fn refused(nevpt2: &str, input: Option<&std::path::Path>) -> Error {
        let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(&format!("{WATER}{nevpt2}"), &data).unwrap();
        (config.output, config.input) = (None, input.map(std::path::Path::to_path_buf));
        let Err(error) = crate::run(config, Backing::Dry) else {
            panic!("refused");
        };
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error
                .message
                .contains("[nevpt2_response] start = \"input\""),
            "{error}"
        );
        error
    }

    #[test]
    fn a_carried_start_of_another_frame_is_refused() {
        let qd = "[nevpt2]\nquasi_degenerate = true\n";
        assert!(refused(qd, None).message.contains("no input is set"));
        let dir = std::env::temp_dir().join(format!("fb_nevpt2_start_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(
            (refused("[nevpt2]\n", Some(&dir)).message).contains("quasi_degenerate"),
            "outside QD"
        );
        // 24 AOs, CAS(4,4)'s 36 determinants a root, over 3 core orbitals.
        let count = Pairs::new(24, 3, 4).unwrap().count();
        let write = |file: &str, shape: &[usize]| {
            let zeros: Vec<f64> = std::iter::repeat_n(0.0, shape.iter().product()).collect();
            fb_io::npy::write_npy(&dir.join(file), shape, &zeros).unwrap();
        };
        write("casscf_orbitals.npy", &[24, 24]);
        // CAS(4,3)'s CI: another active space.
        write("casscf_ci.npy", &[9, 2]);
        let error = refused(qd, Some(&dir));
        assert!(
            error.message.contains("casscf_ci.npy") && error.message.contains("[9, 2]"),
            "{error}"
        );
        write("casscf_ci.npy", &[36, 2]);
        write("nevpt2_z_orbital.npy", &[count]);
        write("nevpt2_z_ci.npy", &[72]);
        let record = |text: &str| std::fs::write(dir.join("nevpt2_response.json"), text).unwrap();
        record("{\"quasi_degenerate\": {\"state\": 1, \"mix\": [0.5, 0.5]}}");
        let error = refused(qd, Some(&dir));
        assert!(
            error.message.contains("nevpt2_response.json") && error.message.contains("no rho"),
            "{error}"
        );
        record("{\"rho\": 1e-3, \"quasi_degenerate\": {\"state\": 0, \"mix\": [0.5, 0.5]}}");
        let error = refused(qd, Some(&dir));
        assert!(
            error.message.contains("states [0]") && error.message.contains("states [1]"),
            "{error}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
