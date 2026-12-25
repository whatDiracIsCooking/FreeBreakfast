//! The pool of worker processes (README, "Worker processes"). A worker is a
//! copy of the `aims` binary, which cargo builds for an integration test and
//! names in `CARGO_BIN_EXE_aims`; the unit tests' own binary is none.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use fb_aims::basis::Coupling;
use fb_aims::electronic::{Electronic, Error, Overlaps, Persist, Request, Want};
use fb_aims::gaussian::Gaussian;
use fb_aims::initial::Widths;
use fb_aims::run::{self, Counted, Ended, Files, POPULATIONS, TBFS};
use fb_aims::spawn::Direction;
use fb_aims_pyscf::electronic::SaCasscf;
use fb_aims_pyscf::pool::{Backend, Pool};
use fb_aims_pyscf::spawning::{self, STATES};
use fb_aims_pyscf::trajectory::per_coordinate;
use fb_aims_pyscf::{Frame, Pyscf, Settings, ethylene, hessian};

const AIMS: &str = env!("CARGO_BIN_EXE_aims");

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

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fb-aims-pyscf-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// `settings`' `threads` in this process, and in each of `workers`.
fn pool(settings: &Settings, workers: usize) -> Backend {
    let exe = Path::new(AIMS);
    let made = Pool::start(exe, &ethylene::problem(), settings.clone(), workers);
    Backend::Pool(made.unwrap())
}

fn here(pyscf: Pyscf, settings: &Settings) -> Backend {
    let sa = SaCasscf::new(pyscf, ethylene::problem(), settings.clone());
    Backend::Here(Box::new(sa))
}

/// The example's file with `workers`, writing into `dir`.
fn config(dir: &Path, workers: usize) -> PathBuf {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let hessian = examples.join("ethylene-s0.hessian");
    let text = fs::read_to_string(examples.join("ethylene.toml"))
        .unwrap()
        .replace(
            "states = 2\n",
            &format!("states = 2\nworkers = {workers}\n"),
        )
        .replace("\"ethylene-s0.hessian\"", &format!("{hessian:?}"))
        .replace("\"ethylene-runs\"", "\"runs\"");
    let path = dir.join("ethylene.toml");
    fs::write(&path, text).unwrap();
    path
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Five requests to two workers: every answer at its request's place, its
/// energies the serial backend's within 1e-9 hartree, and one refused in the
/// middle the last. A checkpoint's frame, given by `state_in` after the
/// workers started, is the one they answer in: `between` is refused before
/// it and the serial backend's after, within 1e-9.
#[test]
fn a_batch_s_answers_are_in_their_requests_places() {
    let Some(pyscf) = pyscf("a_batch_s_answers_are_in_their_requests_places") else {
        return;
    };
    let settings = Settings::default();
    let (mut one, mut two) = (here(pyscf, &settings), pool(&settings, 2));
    let at: Vec<_> = (0..5)
        .map(|k| ethylene::twisted(10.0 * f64::from(k), 6838, 0.0))
        .collect();
    let want = Want::default();
    let ask = |k: usize| Request {
        geometry: &at[k],
        want: &want,
        carried: None,
    };
    let requests: Vec<_> = (0..5).map(ask).collect();
    let read = |made: Vec<Result<_, Error>>| made.into_iter().map(Result::unwrap).collect();
    let (a, b): (Vec<_>, Vec<_>) = (
        read(one.evaluate_batch(&requests)),
        read(two.evaluate_batch(&requests)),
    );
    assert_eq!((a.len(), b.len()), (5, 5));
    for (k, ((p, _), (q, c))) in a.iter().zip(&b).enumerate() {
        assert_eq!(c.geometry, at[k], "answer {k}");
        for (x, y) in p.energies.iter().zip(&q.energies) {
            assert!((x - y).abs() <= 1e-9, "answer {k}: {x} against {y}");
        }
    }
    assert!((a[0].0.energies[0] - a[4].0.energies[0]).abs() > 1e-3);

    let third = Want {
        gradients: vec![2],
        ..Want::default()
    };
    let mut refused = requests.clone();
    refused[2].want = &third;
    let made = two.evaluate_batch(&refused);
    assert_eq!(made.len(), 3);
    assert!(made[0].is_ok() && made[1].is_ok());
    let state = Error::State {
        state: 2,
        states: 2,
    };
    assert_eq!(made[2].as_ref().unwrap_err(), &state);

    let (x, y) = (&a[0].1, &a[1].1);
    let message = two.between(x, y).unwrap_err().to_string();
    assert!(message.contains("Settings::frame"), "{message}");
    let followed = Settings {
        frame: Frame::Follow,
        ..settings
    };
    one = here(Pyscf::new().unwrap(), &followed);
    two.state_in(&one.state_out()).unwrap();
    assert_eq!(two.state_out(), one.state_out());
    let (o, p) = (one.between(x, y).unwrap(), two.between(x, y).unwrap());
    for (o, p) in o.iter().flatten().zip(p.iter().flatten()) {
        assert!((o - p).abs() <= 1e-9, "{o} against {p}");
    }
}

/// `spawning::beside_seam`'s run in mode `Crude`, dt = 10 to t = 50 (its gated
/// test's), on two workers beside this process, one PySCF thread each: the
/// same evaluations, overlaps, retries and spawns, every TBF's classical
/// and adiabatic energies at every point within 1e-9 hartree (the CASSCF's
/// `conv_tol` is 1e-10 and the polish leaves its square), and the
/// populations within 1e-6.
///
/// A warm start can fail to converge by its last bits, so the retries are
/// equal only where those are. At two threads PySCF adds its threads' parts
/// in no fixed order, and one call has many answers: hence one thread. And
/// `Settings::threads` does not reach numpy's and scipy's BLAS, which take
/// `OMP_NUM_THREADS` when they are loaded and round otherwise at two than at
/// a worker's one: hence a process of the test's own, where it is 1.
#[test]
fn two_workers_make_the_run_of_one() {
    const THREADS: &str = "OMP_NUM_THREADS";
    if std::env::var(THREADS).as_deref() != Ok("1") {
        let made = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "two_workers_make_the_run_of_one", "--nocapture"])
            .env(THREADS, "1")
            .output()
            .unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        println!("{}{}", text(&made.stdout), text(&made.stderr));
        assert!(made.status.success(), "{}", made.status);
        return;
    }
    let Some(py) = pyscf("two_workers_make_the_run_of_one") else {
        return;
    };
    let root = scratch("two-workers");
    let mode = Coupling::Crude;
    let symbols = ethylene::problem().symbols;
    let masses = per_coordinate(&hessian::masses(&py, &symbols).unwrap());
    let widths = Widths::default().per_coordinate(&symbols).unwrap();
    let (x, p) = spawning::beside_seam(&masses);
    let start = Gaussian::new(x, p, 0.0, widths);
    let run_settings = run::Settings {
        propagator: spawning::propagator(None, None, mode).unwrap(),
        ..spawning::settings(10.0, 50.0, mode, Direction::Coupling)
    };
    let settings = Settings {
        threads: 1,
        frame: Frame::Follow,
        ..Settings::default()
    };
    let go = |backend: Backend, name: &str| {
        let files = Files {
            dir: root.join(name),
            every: 0,
            stop: None,
            ..Default::default()
        };
        let mut counted = Counted::new(backend);
        let began = Instant::now();
        let s = &run_settings;
        let basis = spawning::basis(&mut counted, start.clone(), 1, &masses, s).unwrap();
        let ended = run::start_overlapping(&mut counted, basis, STATES, s, &files).unwrap();
        let Ended::Done(o) = ended else {
            panic!("no stop was set");
        };
        let wall = began.elapsed().as_secs_f64();
        println!(
            "{name}: {} TBFs, {:?}, {wall:.1} s",
            o.basis.tbfs().len(),
            counted.count
        );
        let spawns: Vec<_> = (o.spawns.iter())
            .map(|s| (s.time, s.joined, s.parent, s.child, s.state))
            .collect();
        (
            spawns,
            o.refusals.len(),
            counted.count,
            counted.inner.retries(),
        )
    };
    let one = go(here(py, &settings), "one");
    let two = go(pool(&settings, 2), "two");
    assert_eq!(one, two);
    assert!(!one.0.is_empty(), "nothing spawned");

    let lines = |run: &str, name: &str| -> Vec<Vec<f64>> {
        fs::read_to_string(root.join(run).join(name))
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
            .collect()
    };
    let worst = |name: &str, columns: &dyn Fn(usize) -> bool| {
        let (a, b) = (lines("one", name), lines("two", name));
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0_f64;
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(a.len(), b.len());
            for k in (0..a.len()).filter(|&k| columns(k)) {
                worst = worst.max((a[k] - b[k]).abs());
            }
        }
        worst
    };
    // `t`, the TBF, its state, its classical energy, the centre and momentum,
    // the adiabatic energies.
    let d = masses.len();
    let energy = worst(TBFS, &|k| k == 3 || k >= 4 + 2 * d);
    let population = worst(POPULATIONS, &|_| true);
    println!("worst energy difference {energy:.3e} hartree, population or norm {population:.3e}");
    assert!(energy <= 1e-9, "{energy:e}");
    assert!(population <= 1e-6, "{population:e}");
}

/// `aims run` with two workers, either of them killed once the run is past its
/// first points: the first is the one a lone TBF's calls go to, the second is
/// idle. The run ends in failure within the timeout, its last word the worker,
/// its process and the signal.
#[test]
fn a_worker_killed_mid_run_ends_it_by_name() {
    if pyscf("a_worker_killed_mid_run_ends_it_by_name").is_none() {
        return;
    }
    const TIMEOUT: Duration = Duration::from_secs(120);
    for killed in [0, 1] {
        let dir = scratch(&format!("killed-{killed}"));
        let mut run = Command::new(AIMS)
            .args(["run", config(&dir, 2).to_str().unwrap(), "--threads", "2"])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let populations = dir.join("runs/sample-0").join(POPULATIONS);
        let points = || fs::read_to_string(&populations).map_or(0, |t| t.lines().count());
        let began = Instant::now();
        while points() < 3 {
            assert!(run.try_wait().unwrap().is_none(), "ended by itself");
            if began.elapsed() > TIMEOUT {
                run.kill().unwrap();
                panic!("no point in {TIMEOUT:?}");
            }
            sleep(Duration::from_millis(50));
        }
        let id = run.id();
        let children = fs::read_to_string(format!("/proc/{id}/task/{id}/children")).unwrap();
        let workers: Vec<&str> = children.split_whitespace().collect();
        assert_eq!(workers.len(), 2, "{children}");
        let pid = workers[killed];
        let done = Command::new("kill").args(["-9", pid]).status().unwrap();
        assert!(done.success());
        let began = Instant::now();
        while run.try_wait().unwrap().is_none() {
            if began.elapsed() > TIMEOUT {
                run.kill().unwrap();
                panic!("still running {TIMEOUT:?} after worker {killed} was killed");
            }
            sleep(Duration::from_millis(50));
        }
        let out = run.wait_with_output().unwrap();
        println!(
            "worker {killed}: ended {:?} after; {}",
            began.elapsed(),
            stderr(&out)
        );
        assert!(!out.status.success());
        let named = format!("worker {killed} (pid {pid}) died: signal: 9");
        assert!(stderr(&out).contains(&named), "{}", stderr(&out));
        // No worker outlives the run.
        for pid in workers {
            assert!(!Path::new("/proc").join(pid).exists(), "{pid} is left");
        }
    }
}

/// A program that is no worker is refused naming it, and waited for no
/// longer: one that prints without end, one that ends at once, and none.
#[test]
fn a_program_that_is_no_worker_is_refused_by_name() {
    let refused = |exe: &str| {
        let made = Pool::start(Path::new(exe), &ethylene::problem(), Settings::default(), 2);
        made.err().expect("no worker").to_string()
    };
    let m = refused("yes");
    assert!(m.starts_with("worker 0 (pid "), "{m}");
    assert!(m.contains("answered out of protocol: \"worker"), "{m}");
    let m = refused("false");
    assert!(m.starts_with("worker 0 (pid "), "{m}");
    assert!(m.ends_with("died: exit status: 1"), "{m}");
    let m = refused("/no/such/aims");
    assert!(
        m.starts_with("worker 0 was not started: /no/such/aims"),
        "{m}"
    );
}

/// More threads over the workers and the jobs than cores, fewer threads than
/// workers, and no worker: `aims run` and `aims ensemble` refuse each naming
/// the key, before anything is written.
#[test]
fn an_oversubscribed_setting_is_refused_by_name() {
    let dir = scratch("oversubscribed");
    let cores = std::thread::available_parallelism().unwrap().get();
    let refused = |workers: usize, args: &[&str]| {
        let path = config(&dir, workers);
        let mut command = Command::new(AIMS);
        command.args([args[0], path.to_str().unwrap()]);
        let out = command.args(&args[1..]).output().unwrap();
        assert!(!out.status.success());
        assert!(!dir.join("runs").exists());
        stderr(&out)
    };
    let threads = (4 * cores).to_string();
    let m = refused(2, &["run", "--threads", &threads]);
    let whole = format!(
        "system.workers = 2: oversubscribed, 1 jobs × 2 workers × {} PySCF threads = {threads} \
         over {cores} cores",
        2 * cores
    );
    assert!(m.contains(&whole), "{m}");
    let m = refused(3, &["run", "--threads", "2"]);
    assert!(m.contains("system.workers = 3: 2 PySCF threads"), "{m}");
    let m = refused(0, &["run"]);
    assert!(m.contains("system.workers = 0"), "{m}");
    // `--cores` says how many to share out, not how many there are.
    let shared = (8 * cores).to_string();
    let ensemble = ["ensemble", "--samples", "2", "--jobs", "2", "--cores"];
    let m = refused(2, &[&ensemble[..], &[&shared]].concat());
    assert!(m.contains("oversubscribed, 2 jobs × 2 workers"), "{m}");
}
