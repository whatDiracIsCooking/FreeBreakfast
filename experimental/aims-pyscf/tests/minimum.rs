//! `aims minimum` and `aims hessian` (README, "A minimum and its Hessian for
//! any `[system]`"), each run as the binary it is.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use fb_aims::hessian::Hessian;
use fb_aims::initial::NormalModes;
use fb_aims_pyscf::config::Config;
use fb_aims_pyscf::hessian::mass_weighted_eigenvalues;
use fb_aims_pyscf::minimum::{Tolerance, largest};
use fb_aims_pyscf::{Pyscf, Settings, Want};

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fb-aims-pyscf-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// As the unit tests' `backend`: `None` for a run told to skip.
fn pyscf(test: &str) -> Option<Pyscf> {
    match Pyscf::new() {
        Ok(pyscf) => Some(pyscf),
        Err(err) if std::env::var_os("FB_AIMS_PYSCF_SKIP").is_some() => {
            eprintln!("SKIP {test}: PySCF is not importable: {err}");
            None
        }
        Err(err) => panic!("{test} needs PySCF: {err}"),
    }
}

fn aims(args: &[&str], config: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_aims"));
    command.arg(args[0]).arg(config).args(&args[1..]);
    command
}

/// What the command printed, if it ended well, or its error.
fn ran(mut command: Command) -> Result<String, String> {
    let out = command.output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    if out.status.success() {
        print!("{}", text(&out.stdout));
        Ok(text(&out.stdout))
    } else {
        Err(text(&out.stderr))
    }
}

/// A config of `system`'s keys that reads and writes `at.geometry` and
/// `at.hessian` in `dir`, starting from `start`.
fn config(dir: &Path, system: &str, start: &str) -> PathBuf {
    fs::write(dir.join("start.geometry"), start).unwrap();
    let path = dir.join("molecule.toml");
    let text = format!(
        "[system]\n{system}\ngeometry = \"at.geometry\"\n\
         [minimum]\nstart = \"start.geometry\"\n\
         [dynamics]\ninitial_state = 1\ndt = 10.0\ntime = 100.0\nwidths = {{ He = 10.0 }}\n\
         [sampling]\nhessian = \"at.hessian\"\nseed = 1\n\
         [output]\ndir = \"runs\"\n"
    );
    fs::write(&path, text).unwrap();
    path
}

const HEH: &str = "atoms = [\"He\", \"H\"]\nbasis = \"6-31g\"\ncharge = 1\n\
                   ncas = 2\nnelecas = 2\nstates = 2";

/// Where there is no PySCF, a fault of the file is what each command
/// reports, by its key, and the missing PySCF only once there is none.
#[test]
fn the_file_is_refused_before_pyscf_is_missed() {
    let dir = scratch("minimum-refusals");
    let path = config(&dir, HEH, "He 0 0 0\nH 0 0 1.4\n");
    let good = fs::read_to_string(&path).unwrap();
    let refused = |args: &[&str], text: &str| {
        fs::write(&path, text).unwrap();
        let mut command = aims(args, &path);
        command.env("VIRTUAL_ENV", dir.join("no-venv"));
        ran(command).unwrap_err()
    };
    let has = |e: String, what: &str| assert!(e.contains(what), "{what:?} is not in {e}");
    for command in ["minimum", "hessian"] {
        let ask = |old: &str, new: &str| refused(&[command], &good.replace(old, new));
        has(ask("charge = 1", "charge = 0.5"), "charge");
        has(ask("[minimum]", "[minimum]\nstates = 0"), "field `states`");
        has(
            ask("[minimum]", "[minimum]\nstate = 2"),
            "minimum.state = 2",
        );
        has(refused(&[command, "--threads", "0"], &good), "--threads 0");
        let out = dir.join("absent/at");
        has(
            refused(&[command, "--out", out.to_str().unwrap()], &good),
            if command == "minimum" {
                "no file can be written there"
            } else {
                "system.geometry"
            },
        );
    }
    let start = "start = \"start.geometry\"";
    let ask = |command: &str, old: &str, new: &str| refused(&[command], &good.replace(old, new));
    has(ask("minimum", start, ""), "minimum.start is needed");
    has(ask("minimum", "start.g", "absent.g"), "minimum.start = ");
    let other = ask("minimum", "\"He\", \"H\"", "\"H\", \"He\"");
    has(other, "are not system.atoms");
    let nowhere = ask("minimum", "geometry = \"at.geometry\"", "");
    has(nowhere, "system.geometry is needed");
    has(refused(&["minimum"], &good), "PySCF: ");

    has(refused(&["hessian"], &good), "system.geometry = ");
    let nowhere = ask("hessian", "geometry = \"at.geometry\"", "");
    has(nowhere, "system.geometry is needed");
    fs::copy(dir.join("start.geometry"), dir.join("at.geometry")).unwrap();
    let away = ask("hessian", "\"at.hessian\"", "\"absent/at.hessian\"");
    has(away, "no file can be written there");
    has(refused(&["hessian"], &good), "PySCF: ");
    assert!(!dir.join("at.hessian").exists());
}

/// A cation, HeH⁺ in SA-2-CASSCF(2,2)/6-31G, with no core orbital and one
/// vibration: from 1.0 bohr too long, its S0 gradient is under the
/// optimiser's tolerance at the geometry the file holds, and its one `ω²` is
/// `k/μ` with `k` the second difference of its S0 energy along the bond.
///
/// The bar: both differences take h = 5e-3 bohr, the gradient's off by
/// `h²/6 ∂⁴E` and the energy's by `h²/12 ∂⁴E`. A Morse curve has
/// `∂⁴E = 7a²k`, a between 1 and 2 bohr⁻¹ here, so they part by at most
/// 6e-5 of k; the energies' rounding, 1e-12 hartree over h², adds 2e-7 of it.
#[test]
fn a_cation_s_minimum_and_its_one_mode() {
    let Some(pyscf) = pyscf("a_cation_s_minimum_and_its_one_mode") else {
        return;
    };
    let dir = scratch("heh");
    let path = config(&dir, HEH, "He 0 0 0\nH 0.3 0 2.4\n");
    ran(aims(&["minimum"], &path)).unwrap();
    ran(aims(&["hessian"], &path)).unwrap();

    let config = Config::load(&path).unwrap();
    let (problem, x) = (config.problem(), config.geometry().unwrap());
    assert_eq!(problem.charge, 1);
    let want = Want {
        gradients: vec![0],
        ..Want::default()
    };
    let at = |x: &[f64]| {
        let settings = Settings::default();
        pyscf.evaluate(&problem, &settings, x, &want, None).unwrap()
    };
    let centre = at(&x);
    let gradient = largest(&centre.gradients[0].1);
    assert!(gradient <= Tolerance::default().gmax, "{gradient:e}");

    let bond: Vec<f64> = (0..3).map(|k| x[3 + k] - x[k]).collect();
    let length = bond.iter().map(|b| b * b).sum::<f64>().sqrt();
    let h = 5e-3;
    let moved = |s: f64| {
        let mut x = x.clone();
        (0..3).for_each(|k| x[3 + k] += s * h * bond[k] / length);
        at(&x).energies[0]
    };
    let k = (moved(1.0) + moved(-1.0) - 2.0 * centre.energies[0]) / (h * h);
    let hessian = Hessian::load(&config.sampling.hessian).unwrap();
    let modes = NormalModes::new(&hessian).unwrap();
    let [w] = modes.frequencies() else {
        panic!("{:?}", modes.frequencies());
    };
    let per_mass = 1.0 / hessian.masses[0] + 1.0 / hessian.masses[1];
    let off = (w * w / (k * per_mass) - 1.0).abs();
    eprintln!("HeH+: bond {length:.6}, k {k:.6}, ω² off by {off:.1e} of it");
    assert!(off <= 1e-4, "ω² = {:e}, k/μ = {:e}", w * w, k * per_mass);
    config.start(0).unwrap();
}

/// H₃⁺ held on a line by its own symmetry, a saddle its bends lead down
/// from: the optimiser takes it, `aims hessian` writes it and fails naming
/// the mode, and the sampler refuses the file by the same name.
#[test]
fn a_saddle_s_imaginary_mode_is_named() {
    if pyscf("a_saddle_s_imaginary_mode_is_named").is_none() {
        return;
    }
    let dir = scratch("h3");
    let system = "atoms = [\"H\", \"H\", \"H\"]\nbasis = \"sto-3g\"\ncharge = 1\n\
                  ncas = 2\nnelecas = 2\nstates = 2";
    let path = config(&dir, system, "H 0 0 -1.7\nH 0 0 0.1\nH 0 0 1.5\n");
    ran(aims(&["minimum"], &path)).unwrap();
    let e = ran(aims(&["hessian"], &path)).unwrap_err();
    let named = "normal mode 0 has an imaginary frequency";
    assert!(e.contains(named) && e.contains("no minimum"), "{e}");
    let refused = Config::load(&path).unwrap().start(0).unwrap_err();
    assert!(refused.to_string().contains(named), "{refused}");
}

/// Ethylene from the example's displaced start: the gradient under the
/// optimiser's tolerance, and the Hessian there the committed one's, each of
/// the 18 `ω²` within what 1e-5 hartree/bohr² on every entry can move it.
/// That is the bar `ethylene_s0_hessian` holds the differences to, and by
/// Weyl's inequality it moves an eigenvalue of the mass-weighted matrix by no
/// more than the largest row sum of `1e-5 / √(m_i m_j)`: 7.5e-8 hartree²,
/// 3 cm⁻¹ of the softest mode's 887. The eigenvalues do not see that the two
/// geometries lie differently in space.
#[test]
#[ignore = "about 60 SA-CASSCF gradient calls: cargo test --release --locked -- --ignored"]
fn ethylene_from_a_displaced_start() {
    let Some(pyscf) = pyscf("ethylene_from_a_displaced_start") else {
        return;
    };
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let dir = scratch("ethylene");
    let text = fs::read_to_string(examples.join("ethylene.toml")).unwrap();
    fs::copy(
        examples.join("ethylene-start.geometry"),
        dir.join("ethylene-start.geometry"),
    )
    .unwrap();
    let path = dir.join("ethylene.toml");
    fs::write(&path, text).unwrap();
    ran(aims(&["minimum"], &path)).unwrap();
    ran(aims(&["hessian"], &path)).unwrap();

    let config = Config::load(&path).unwrap();
    let want = Want {
        gradients: vec![0],
        ..Want::default()
    };
    let x = config.geometry().unwrap();
    let settings = Settings {
        threads: 2,
        ..Settings::default()
    };
    let point = pyscf.evaluate(&config.problem(), &settings, &x, &want, None);
    let gradient = largest(&point.unwrap().gradients[0].1);
    assert!(gradient <= Tolerance::default().gmax, "{gradient:e}");

    let committed = Hessian::load(examples.join("ethylene-s0.hessian")).unwrap();
    let made = Hessian::load(&config.sampling.hessian).unwrap();
    let weight: f64 = committed.masses.iter().map(|m| 3.0 / m.sqrt()).sum();
    let lightest = committed.masses.iter().copied().fold(f64::MAX, f64::min);
    let bar = 1e-5 * weight / lightest.sqrt();
    let (got, wanted) = (
        mass_weighted_eigenvalues(&made),
        mass_weighted_eigenvalues(&committed),
    );
    let mut worst = 0.0_f64;
    for (a, b) in got.iter().zip(&wanted) {
        worst = worst.max((a - b).abs());
        assert!((a - b).abs() <= bar, "ω² {a:e} against {b:e}");
    }
    let frequencies = |h: &Hessian| NormalModes::new(h).unwrap().frequencies().to_vec();
    let (a, b) = (frequencies(&made), frequencies(&committed));
    assert_eq!((a.len(), b.len()), (12, 12));
    let apart = |(a, b): (&f64, &f64)| (a - b).abs() * 219_474.63;
    let most = a.iter().zip(&b).map(apart).fold(0.0, f64::max);
    eprintln!("ethylene: worst ω² off {worst:.1e} hartree² (bar {bar:.1e}), {most:.3} cm⁻¹");
}
