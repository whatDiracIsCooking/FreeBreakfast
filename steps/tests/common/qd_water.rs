//! The water runs the QD-NEVPT2 dynamics step's resident-store and
//! carried-start representatives share, each made once a process: a
//! dynamics step's gradients and coupling beside `[nac] states = [0, 1]`,
//! in two shapes.
//!
//! - [`resident`]: C1 water's SA(3)-CAS(4,4) at unequal weights,
//!   `experimental/step_redundancy/step.toml`'s shape (PC, `[gradient]
//!   roots = [0, 1]`, the gate off at `response_tolerance = 1e-6`), at one
//!   cold point. A CASSCF run alone (`prep`) writes its SCF and CASSCF,
//!   and every compared run loads both, so all are at the same orbitals,
//!   whose phases two CASSCFs of one process may pick apart: the step with
//!   the Γ stores, B in the MO basis and Λ all on the host, then all
//!   resident on gpu0, then each cut short (`STORE_ROWS` at 12 of the 24
//!   rows, `B_MO_PIECES = 1`), the first two writing their
//!   `nevpt2_response` files.
//! - [`carried`]: Cs water's SA(3)-CAS(4,4) at unequal weights in SC,
//!   `[gradient] root = 1`, its first H moved +0.02 bohr along x from x₀
//!   to x₁. x₀'s chain from its SCF writes its `nevpt2_response` files but
//!   Λ's two (`write_lambda = false`), and x₁, whose CASSCF starts from x₀'s
//!   files (`[casscf] start = "input"`), runs cold and with its
//!   `nevpt2_response` started from them.
//!
//! The bars are the representatives' own.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::DeviceSlice;
use fb_steps::{
    B_MO_PIECES, Casscf, CasscfStep, Config, Gradient, LAMBDA_ROWS, Nac, Nevpt2,
    Nevpt2ResponseStep, STORE_ROWS, ScfStep, run,
};

/// What a run of the step says: the gradients, the coupling, H_eff's gap,
/// the budget table, `nevpt2_response`'s ρ and products, and its first
/// column's and the coupling's first column's residual beside its
/// tolerance.
#[derive(Debug)]
pub(crate) struct Said {
    pub gradient: Vec<f64>,
    pub coupling: Vec<f64>,
    pub gap: f64,
    pub table: String,
    pub rho: Option<f64>,
    pub products: usize,
    pub residuals: [(f64, f64); 2],
}

/// [`resident`]'s runs and directories.
pub(crate) struct Resident {
    /// The prep's SCF and CASSCF, the files every compared run loads.
    pub prep: PathBuf,
    /// Every claim at none.
    pub host: Said,
    /// Every claim whole.
    pub whole: Said,
    /// The stores cut at [`STORE_CUT`] rows and B's corners alone.
    pub cut: Said,
    /// The host run's files.
    pub host_dir: PathBuf,
    /// The whole run's files.
    pub whole_dir: PathBuf,
}

/// The rows of the Γ stores [`resident`]'s cut run claims: past water's 7
/// occupied and short of its 24.
pub(crate) const STORE_CUT: usize = 12;

/// [`carried`]'s runs and x₀'s directory.
pub(crate) struct Carried {
    /// The runs' directory, x₁'s geometry in it.
    pub dir: PathBuf,
    /// x₀'s files, Λ's two left out.
    pub lean: PathBuf,
    /// x₀'s ρ.
    pub rho: f64,
    /// The doubles of x₀'s Λ, its device rows' and its host rows'.
    pub lambda: usize,
    /// x₁ cold.
    pub cold: Said,
    /// x₁ started from [`Carried::lean`].
    pub carried: Said,
}

/// The largest |a − b| of the gradients, and of the couplings, `a`'s sign
/// aligned to `b`'s first (each run's CASSCF picks its roots' gauge).
pub(crate) fn apart(a: &Said, b: &Said) -> (f64, f64) {
    let worst =
        |a: &[f64], b: &[f64]| (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    let dot: f64 = (a.coupling.iter().zip(&b.coupling))
        .map(|(x, y)| x * y)
        .sum();
    let aligned: Vec<f64> = (a.coupling.iter()).map(|x| x * dot.signum()).collect();
    (
        worst(&a.gradient, &b.gradient),
        worst(&aligned, &b.coupling),
    )
}

/// The granted units and the units of the claim `rank` of `step` in
/// `table`; a claim of none has no line, (0, 0).
pub(crate) fn granted(table: &str, rank: &str, step: &str) -> (usize, usize) {
    let Some(line) = (table.lines()).find(|l| l.contains(&format!("{rank}, {step} takes"))) else {
        return (0, 0);
    };
    let units: Vec<usize> = (line.split_whitespace())
        .filter_map(|w| w.parse().ok())
        .collect();
    (units[0], units[1])
}

/// A run of `config` labelled `label` (its case's name first), written
/// where it names an output: what it says.
pub(crate) fn said(label: &str, config: Config) -> Said {
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    let (started, writes) = (std::time::Instant::now(), config.output.is_some());
    let ran = run(config, Backing::Real).unwrap_or_else(|e| panic!("{label}: {e}"));
    if writes {
        ran.write().unwrap();
    }
    println!("{label}: ran in {:.2} s", started.elapsed().as_secs_f64());
    let nac = ran.plan.output(Nac::<Nevpt2>(PhantomData));
    let response = ran.plan.output(Nevpt2ResponseStep);
    let (gap, _, _, _, [residuals, tolerances]) = response.coupling_report().expect("the coupling");
    let (residual, _) = response.residual(0);
    Said {
        gradient: (ran.plan.output(Gradient::<Casscf>(PhantomData)).total()).to_vec(),
        coupling: nac.total().to_vec(),
        gap: gap.abs(),
        table: ran.table.clone(),
        rho: response.rho(),
        products: response.products(),
        residuals: [(residual, tolerance), (residuals[0], tolerances[0])],
    }
}

/// `into` made of each of `dirs`' files, in order, each `(dir, every)`'s
/// every file, else its files but `nevpt2_*`; a directory not made is
/// passed over.
pub(crate) fn gather(into: &Path, dirs: &[(&Path, bool)]) {
    std::fs::create_dir_all(into).unwrap();
    for (from, every) in dirs.iter().filter(|(d, _)| d.is_dir()) {
        for entry in std::fs::read_dir(from).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if *every || !name.starts_with("nevpt2_") {
                std::fs::copy(&path, into.join(&name)).unwrap();
            }
        }
    }
}

/// [`resident`]'s `[casscf]` lines.
// FULL CHAIN: the prep's CASSCF, run once a process, which every compared
// run loads.
const RESIDENT_CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 3\n\
                               weights = [0.5, 0.3, 0.2]\nresponse_tolerance = 1e-6\n";

/// [`resident`]'s step at its point, the SCF and CASSCF loaded from
/// `input`, `[nevpt2_response]` the gate off and `response` after it.
// FULL CHAIN: the SCF and CASSCF are loaded from the prep [`resident`]
// writes once a process; the steps past them run, the subject.
pub(crate) fn resident_step(input: &Path, response: &str) -> Config {
    let xyz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz");
    let mut config = crate::common::chain_with(
        &xyz.display().to_string(),
        &format!(
            "{RESIDENT_CASSCF}[nevpt2]\ncontraction = \"pc\"\nquasi_degenerate = true\n\
             frozen_core = false\n[gradient]\nroots = [0, 1]\n[nac]\nstates = [0, 1]\n"
        ),
    );
    config.input = Some(input.to_path_buf());
    config.options_mut::<ScfStep>().load = true;
    config.options_mut::<CasscfStep>().load = true;
    config
        .set_table(
            "nevpt2_response",
            &format!("symmetry_gate = false\n{response}"),
        )
        .unwrap();
    config
}

/// The resident-store representatives' runs, made by the first caller of
/// the process.
// FULL CHAIN: the prep's SCF and CASSCF, which every compared run loads.
pub(crate) fn resident() -> &'static Resident {
    static RUNS: OnceLock<Resident> = OnceLock::new();
    RUNS.get_or_init(|| {
        let dir = crate::common::fresh_output("qd_water_resident");
        let xyz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz");
        let prep = dir.join("prep");
        let mut config = crate::common::chain_with(
            &xyz.display().to_string(),
            &format!("{RESIDENT_CASSCF}write = true\n"),
        );
        config.output = Some(prep.clone());
        let started = std::time::Instant::now();
        let ran = run(config, Backing::Real).unwrap_or_else(|e| panic!("water prep: {e}"));
        ran.write().unwrap();
        println!(
            "water prep: ran in {:.2} s",
            started.elapsed().as_secs_f64()
        );
        drop(ran);
        let claims = |rows: usize, pieces: usize, lambda: usize| {
            STORE_ROWS.store(rows, Ordering::Relaxed);
            B_MO_PIECES.store(pieces, Ordering::Relaxed);
            LAMBDA_ROWS.store(lambda, Ordering::Relaxed);
        };
        let (host_dir, whole_dir) = (dir.join("host"), dir.join("whole"));
        let written = |out: &Path| {
            let mut config = resident_step(&prep, "write = true\n");
            config.output = Some(out.to_path_buf());
            config.options_mut::<CasscfStep>().write = Some(false);
            config
        };
        claims(0, 0, 0);
        let host = said("water host", written(&host_dir));
        claims(usize::MAX, 2, usize::MAX);
        let whole = said("water whole", written(&whole_dir));
        claims(STORE_CUT, 1, usize::MAX);
        let cut = said("water cut", resident_step(&prep, ""));
        claims(usize::MAX, 2, usize::MAX);
        Resident {
            prep,
            host,
            whole,
            cut,
            host_dir,
            whole_dir,
        }
    })
}

/// The carried-start representatives' runs, made by the first caller of
/// the process.
// FULL CHAIN: x₀ runs from its SCF; x₁'s CASSCF starts from x₀'s files.
pub(crate) fn carried() -> &'static Carried {
    static RUNS: OnceLock<Carried> = OnceLock::new();
    RUNS.get_or_init(|| {
        let dir = crate::common::fresh_output("qd_water_carried");
        std::fs::create_dir_all(&dir).unwrap();
        let lean = dir.join("x0");
        let mut first = carried_point(&dir, 0);
        first.output = Some(lean.clone());
        first
            .set_table("nevpt2_response", "write = true\nwrite_lambda = false\n")
            .unwrap();
        let started = std::time::Instant::now();
        let ran = run(first, Backing::Real).unwrap_or_else(|e| panic!("water x0: {e}"));
        ran.write().unwrap();
        println!("water x0: ran in {:.2} s", started.elapsed().as_secs_f64());
        let (rho, lambda) = {
            let response = ran.plan.output(Nevpt2ResponseStep);
            let (device, host) = response.adjoint(0).lambda;
            let doubles = host.len() + device.iter().flatten().map(DeviceSlice::len).sum::<usize>();
            (response.rho().expect("x0's ρ"), doubles)
        };
        drop(ran);
        let cold = said("water x1 cold", carried_step(&dir, &lean, false));
        let carried = said("water x1 carried", carried_step(&dir, &lean, true));
        Carried {
            dir,
            lean,
            rho,
            lambda,
            cold,
            carried,
        }
    })
}

/// [`carried`]'s chain at x_k, its geometry written into `dir`.
// FULL CHAIN: x₀ runs from its SCF; x₁'s CASSCF starts from x₀'s files.
fn carried_point(dir: &Path, k: usize) -> Config {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz");
    let text = std::fs::read_to_string(from).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let fields: Vec<&str> = lines[3].split_whitespace().collect();
    let x: f64 = fields[1].parse().unwrap();
    let moved = x + k as f64 * 0.02 / fb_core::constants::BOHR_PER_ANGSTROM;
    lines[3] = format!("{} {moved:.12} {} {}", fields[0], fields[2], fields[3]);
    let at = dir.join(format!("x{k}.xyz"));
    std::fs::write(&at, lines.join("\n") + "\n").unwrap();
    let start = if k > 0 { "start = \"input\"\n" } else { "" };
    crate::common::chain_with(
        &at.display().to_string(),
        &format!(
            "[casscf]\nncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n{start}\
             [nevpt2]\nquasi_degenerate = true\ncontraction = \"sc\"\n\
             [gradient]\nroot = 1\n[nac]\nstates = [0, 1]\n"
        ),
    )
}

/// [`carried`]'s step at x₁ from `input`, its `nevpt2_response` started
/// from there where `carry`, else cold.
// FULL CHAIN: x₁'s CASSCF starts from x₀'s files.
pub(crate) fn carried_step(dir: &Path, input: &Path, carry: bool) -> Config {
    let mut config = carried_point(dir, 1);
    config.options_mut::<CasscfStep>().active.clear();
    config.input = Some(input.to_path_buf());
    if carry {
        config
            .set_table("nevpt2_response", "start = \"input\"\n")
            .unwrap();
    }
    config
}
