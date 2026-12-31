//! `[nevpt2_response] start = "input"` (`docs/nevpt2_gradient.md`,
//! "Config"): the last MD step's QD columns, read from `input`, carried to
//! this geometry as each one's solve's start, and its ρ handed to H̃
//! ([`fb_mcscf::relaxed_hessian::RelaxedHessian::probed`]), so the step
//! runs no probe column. With earlier points ([`earlier`]) each start is
//! extrapolated over every one, Σ_j w_j T(λ_j) at [`fit::weights`]' w,
//! 2 T(λ₁) − T(λ₀) over two. The setup's refusals
//! ([`check`]), the host scratch ([`Spans`]) and the carry ([`carry`]).
//!
//! The columns are those [`Nevpt2ResponseOutput::carried`] gives back of
//! a run, read from its files rather than its whole load (Λ alone is
//! `n_aux n_mo²` a state): each state's Z and z its slab of
//! `nevpt2_z_*`, its Θ the record's `quasi_degenerate.theta`, then of a
//! coupling h_PQ's `nevpt2_hpq_z_*` and the record's `numerator` Θ, every
//! one at the rotating pairs of this run's weights. Each point's are
//! carried by [`transport`] from its CASSCF frame (`casscf_orbitals.npy`,
//! `casscf_ci.npy`) straight into this one's, S this geometry's: the
//! roots' signs aligned by their CI overlaps. h_PQ's column is bilinear in
//! R_P and R_Q, H_eff's eigenvectors, whose own signs follow the roots':
//! it is then times σ_P σ_Q, σ_X the sign of R_Xᵀ diag(s) R_X′, R the
//! point's record's and R′ this run's. A state's W = R_K R_Kᵀ takes no
//! sign.
//!
//! [`Nevpt2ResponseOutput::carried`]: super::Nevpt2ResponseOutput::carried
//! [`earlier`]: frame::earlier

use std::path::Path;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::turn_read;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::transport::{transport, work_len};
use fb_mcscf::zvector::rotating_pairs;
use frame::{earlier, held, shape};
use serde_json::Value;

use super::coupling::{HPQ_Z_CI, HPQ_Z_ORBITAL};
use super::files::{RECORD, Z_CI, Z_ORBITAL};
use super::options::Nevpt2ResponseStart;
use super::qd::states;
use super::{Nevpt2ResponseStep, nac};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::registry::Entry;
use crate::steps::carry::fit;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::options::ORBITALS;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::overlap::OverlapStep;
use crate::steps::{GPU0, read_file_in, read_json};

mod frame;

/// The CASSCF's CI file in `input`, `dim × nroots`, the roots' frame.
pub(super) const CI: &str = "casscf_ci.npy";

/// The columns the step solves and carries: each state's, then a
/// coupling's h_PQ.
fn columns(config: &Config) -> usize {
    let solved = usize::from(nac::solves_state(config)) * states(config).len();
    solved + usize::from(nac::states(config).is_some())
}

/// The refusals of `start = "input"`, each `InvalidConfig` naming the key
/// and, of a file, its path: beside `load`, with no `input`, outside
/// `[nevpt2] quasi_degenerate` (the start is a QD column's), and with a
/// file missing or of another frame: the CASSCF's orbitals and CI, each
/// column's Z and z of another basis, space or roots, a record without
/// `rho`, or of other `[gradient] roots` or states, or another coupling
/// (`[nac] states`, `pieces`, or none where the config has one); the
/// earlier points' alike, `[casscf] earlier_input` named, but `rho`.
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
    let Some(frame) = shape(config, dims) else {
        return Ok(());
    };
    let record = held(config, frame, input, refused)?;
    if !record["rho"].is_f64() {
        return Err(refused(format!(
            "'{}' holds no rho, H̃'s, which the start hands it",
            input.join(RECORD).display()
        )));
    }
    for dir in earlier(config) {
        held(config, frame, dir, |why| {
            refused(format!("[casscf] earlier_input: {why}"))
        })?;
    }
    Ok(())
}

/// The carry's host scratch, pinned: S, C and the roots at this geometry
/// (their downloads), a point's C and roots, the columns' stacks as
/// [`transport`] takes them, an earlier point's beside them where there
/// is one, its work and the roots' overlaps.
pub(super) struct Spans {
    s: Span<f64>,
    c: Span<f64>,
    roots: Span<f64>,
    from: (Span<f64>, Span<f64>),
    stacks: (Span<f64>, Span<f64>, Span<f64>),
    earlier: Option<(Span<f64>, Span<f64>, Span<f64>)>,
    work: Span<f64>,
    overlaps: Span<f64>,
}

impl Spans {
    /// Laid past `pinned`'s tenants under `start = "input"`; none
    /// otherwise.
    pub(super) fn new(shared: &Shared, pinned: &mut Layout) -> Option<Self> {
        let config = &shared.config;
        if config.options::<Nevpt2ResponseStep>().start != Nevpt2ResponseStart::Input {
            return None;
        }
        let (n, count, dim) = shape(config, &shared.dims)?;
        let (r, k) = (config.options::<CasscfStep>().nroots, columns(config));
        let mut stacks = || {
            (
                pinned.span(k * count),
                pinned.span(k * r * dim),
                pinned.span(k * r * (r - 1) / 2),
            )
        };
        let (stacks, earlier) = (stacks(), earlier(config).first().map(|_| stacks()));
        Some(Self {
            s: pinned.span(n * n),
            c: pinned.span(n * n),
            roots: pinned.span(r * dim),
            from: (pinned.span(n * n), pinned.span(r * dim)),
            stacks,
            earlier,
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

/// `[nevpt2_response] start`'s refusal `why`.
fn refused(why: String) -> Error {
    Error::config(format!(
        "[{}] start = \"input\": {why}",
        Nevpt2ResponseStep::TABLE
    ))
}

/// The start of the module doc where `spans` are laid, from `input`, and
/// from each earlier point, into their scratch on
/// `scratch`: S at this geometry (the overlap step's), the CASSCF's C `c`
/// (`n_ao × n_ao`) and roots `vectors` at `weights`, and H_eff's
/// `eigenvectors` here (column k at `k n`), of a coupling its pair; one
/// line a point of the roots' overlaps and σ_P σ_Q. None without.
///
/// # Errors
/// A download's or a read's failure; `InvalidConfig` for a record setup
/// refuses first, and the space's.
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
    let record: Value = read_json(&input.join(RECORD), refused)?;
    let rho = record["rho"]
        .as_f64()
        .ok_or_else(|| refused(format!("'{RECORD}' holds no rho")))?;
    let (n, rows) = (shared.dims.n_ao, vectors.len());
    let k = columns(config);
    let lens = (
        pairs.count(),
        rows,
        rotating_pairs(weights).filter(|&p| p).count(),
    );
    let pin = |span| scratch.pinned(GPU0, span);
    let on = held.gpu(GPU0).stream();
    let h_s = turn_read!(on.download(pin(spans.s), &s)?)?;
    let h_c = turn_read!(on.download(pin(spans.c), &c)?)?;
    let h_roots = turn_read!(on.download(pin(spans.roots), &vectors)?)?;
    let here = [&h_s[..n * n], &h_c[..n * n], &h_roots[..rows], eigenvectors];
    let (mut from_c, mut from_ci) = (pin(spans.from.0), pin(spans.from.1));
    let (mut work, mut overlaps) = (pin(spans.work), pin(spans.overlaps));
    let mut stacks = (
        pin(spans.stacks.0),
        pin(spans.stacks.1),
        pin(spans.stacks.2),
    );
    let frame = (config, pairs, weights);
    let from = (&mut from_c[..n * n], &mut from_ci[..rows]);
    let work = (&mut work[..], &mut overlaps[..weights.len()]);
    let (o, c, t) = (k * lens.0, k * lens.1, k * lens.2);
    let at = (&mut stacks.0[..o], &mut stacks.1[..c], &mut stacks.2[..t]);
    carried(
        (input, &record),
        frame,
        here,
        (&mut *from.0, &mut *from.1),
        at,
        (&mut *work.0, &mut *work.1),
    )?;
    if let Some(spans) = spans.earlier {
        // Σ_j w_j T(λ_j), each point carried straight here.
        let points = earlier(config);
        let mut weights = fit::weights(1 + points.len());
        let last = weights.next().unwrap_or(1.0);
        let every = (stacks.0[..o].iter_mut())
            .chain(&mut stacks.1[..c])
            .chain(&mut stacks.2[..t]);
        every.for_each(|x| *x *= last);
        let mut point = (pin(spans.0), pin(spans.1), pin(spans.2));
        for (dir, w) in points.iter().zip(weights) {
            let record: Value = read_json(&dir.join(RECORD), refused)?;
            carried(
                (dir, &record),
                frame,
                here,
                (&mut *from.0, &mut *from.1),
                (&mut point.0[..o], &mut point.1[..c], &mut point.2[..t]),
                (&mut *work.0, &mut *work.1),
            )?;
            fit::add(&mut stacks.0[..o], w, &point.0[..o]);
            fit::add(&mut stacks.1[..c], w, &point.1[..c]);
            fit::add(&mut stacks.2[..t], w, &point.2[..t]);
        }
    }
    log::info!(
        "nevpt2_response: the start carried from '{}'{}: ρ {rho:.6e}",
        input.display(),
        (earlier(config).iter())
            .map(|d| format!(", extrapolated over '{}'", d.display()))
            .collect::<String>()
    );
    Ok(Some(Start {
        rho,
        stacks,
        lens,
        coupling: k - 1,
    }))
}

/// One point's columns, `dir`'s files and its `record`'s Θ, carried by
/// [`transport`] from its CASSCF frame (read into `from`) into `here`'s,
/// S, C, the roots and H_eff's eigenvectors, h_PQ's column times
/// σ_P σ_Q; one line of the roots' overlaps and that sign.
///
/// # Errors
/// A read's failure; `InvalidConfig` for a record's Θ or eigenvectors
/// that do not parse.
fn carried(
    (dir, record): (&Path, &Value),
    (config, pairs, weights): (&Config, &Pairs, &[f64]),
    [s, c, roots, eigenvectors]: [&[f64]; 4],
    (from_c, from_ci): (&mut [f64], &mut [f64]),
    (orbital, ci, theta): (&mut [f64], &mut [f64], &mut [f64]),
    (work, overlaps): (&mut [f64], &mut [f64]),
) -> Result<()> {
    let (n, r, rows) = (s.len().isqrt(), weights.len(), roots.len());
    let (count, k) = (pairs.count(), columns(config));
    let rotating = theta.len() / k;
    read_file_in(dir, ORBITALS, &[n, n], from_c)?;
    read_file_in(dir, CI, &[rows / r, r], from_ci)?;
    // Θ every pair r < s in the record, at this run's rotating pairs.
    let states = states(config);
    let solved = usize::from(nac::solves_state(config)) * states.len();
    let theta_of = &record["quasi_degenerate"]["theta"];
    if solved > 0 {
        let each = |len: usize| match solved {
            1 => Vec::from([len]),
            k => Vec::from([len, k]),
        };
        read_file_in(dir, Z_ORBITAL, &each(count), &mut orbital[..solved * count])?;
        read_file_in(dir, Z_CI, &each(rows), &mut ci[..solved * rows])?;
    }
    let pq = nac::states(config);
    if pq.is_some() {
        read_file_in(dir, HPQ_Z_ORBITAL, &[count], &mut orbital[solved * count..])?;
        read_file_in(dir, HPQ_Z_CI, &[rows], &mut ci[solved * rows..])?;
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
    let none: Vec<Option<(usize, usize)>> = (0..k).map(|_| None).collect();
    transport(
        (&*from_c, c),
        s,
        (&*from_ci, roots),
        (pairs, weights),
        &none,
        (&mut *orbital, &mut *ci, &mut *theta),
        (work, &mut *overlaps),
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
        let column = (orbital[j * count..].iter_mut())
            .chain(&mut ci[j * rows..])
            .chain(&mut theta[j * rotating..]);
        for x in column {
            *x *= parity;
        }
    }
    log::info!(
        "nevpt2_response: the columns of '{}' carried: the roots' CI overlaps {:?}, h_PQ's \
         σ_P σ_Q {parity}",
        dir.display(),
        &overlaps[..]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    //! `start = "input"`'s refusals (tier 3): with no `input`, outside
    //! `quasi_degenerate`, with a CI of another active space, a record
    //! without `rho` and one of another state, and an earlier point's of
    //! another state at each place, each `InvalidConfig` naming the key and, of a file,
    //! its path.

    use fb_core::error_handling::{Error, ErrorKind};
    use fb_core_gpu::budget::Backing;
    use fb_mcscf::orbital_pairs::Pairs;

    use super::RECORD;
    use crate::bus::Config;
    use crate::steps::casscf::CasscfStep;
    use crate::steps::casscf::options::CasscfStart;

    /// Water's SA2-CAS(4,4) in cc-pVDZ, QD state 1's gradient, started
    /// from `input`, with `extra` after it.
    const WATER: &str = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[casscf]\nncas = 4\n\
                         nelecas = 4\nnroots = 2\n[gradient]\nroot = 1\n\
                         [nevpt2_response]\nstart = \"input\"\n";

    /// The dry run's refusal of `WATER` with `nevpt2` its `[nevpt2]`
    /// table, over `input`.
    fn refused(nevpt2: &str, input: Option<&std::path::Path>) -> Error {
        refused_over(nevpt2, input, &[])
    }

    /// [`refused`] with the CASSCF too started from `input`, and
    /// `earlier` its `earlier_input`.
    fn refused_over(
        nevpt2: &str,
        input: Option<&std::path::Path>,
        earlier: &[&std::path::Path],
    ) -> Error {
        let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(&format!("{WATER}{nevpt2}"), &data).unwrap();
        (config.output, config.input) = (None, input.map(std::path::Path::to_path_buf));
        if !earlier.is_empty() {
            let casscf = config.options_mut::<CasscfStep>();
            casscf.start = CasscfStart::Input;
            casscf.earlier_input = earlier.iter().map(|&dir| dir.into()).collect();
        }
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
        // The earlier point: `input`'s files, its record of state 0.
        let earlier = dir.join("earlier");
        std::fs::create_dir_all(&earlier).unwrap();
        for file in [
            "casscf_orbitals.npy",
            "casscf_ci.npy",
            "nevpt2_z_orbital.npy",
        ] {
            std::fs::copy(dir.join(file), earlier.join(file)).unwrap();
        }
        std::fs::copy(dir.join("nevpt2_z_ci.npy"), earlier.join("nevpt2_z_ci.npy")).unwrap();
        std::fs::copy(dir.join(RECORD), earlier.join(RECORD)).unwrap();
        record("{\"rho\": 1e-3, \"quasi_degenerate\": {\"state\": 1, \"mix\": [0.5, 0.5]}}");
        // At each of the three places, the others `input` itself.
        let names_it = |points: &[&std::path::Path]| {
            let error = refused_over(qd, Some(&dir), points);
            assert!(
                error.message.contains("[casscf] earlier_input")
                    && (error.message).contains(&earlier.join(RECORD).display().to_string())
                    && error.message.contains("states [0]"),
                "{error}"
            );
        };
        names_it(&[&earlier]);
        for at in 0..3 {
            let mut points = [dir.as_path(); 3];
            points[at] = &earlier;
            names_it(&points);
        }
        // A point past one with no record is not read: the weights are of
        // consecutive points.
        let none = dir.join("none");
        let mut config = Config::parse(&format!("{WATER}{qd}"), &dir).unwrap();
        config.options_mut::<CasscfStep>().earlier_input =
            Vec::from([dir.clone(), none, earlier.clone()]);
        assert_eq!(super::earlier(&config), std::slice::from_ref(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
