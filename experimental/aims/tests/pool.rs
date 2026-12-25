//! The pool of worker processes (README, "A batch over worker processes"),
//! each worker a surrogate of the cone with its signs off. A worker is this
//! test binary again, told by [`WORKER`] to run [`a_worker`] alone.

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use fb_aims::basis::{Coupling, Elements};
use fb_aims::electronic::{
    Eigenvectors, Electronic, Error, Overlaps, Persist, Point, Request, Signs, Surrogate, Want,
};
use fb_aims::grid::Packet;
use fb_aims::model::{Cone, Diabatic};
use fb_aims::pool::{self, Message, Pool, Words};
use fb_aims::run::{Counted, Outcome, Settings, alone, run_overlapping, wigner};
use fb_aims::spawn::{Direction, Spawning};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const WORKER: &str = "FB_AIMS_POOL_WORKER";
/// What nothing here comes near unless it hangs.
const TIMEOUT: Duration = Duration::from_secs(60);

fn surrogate() -> Surrogate<Cone> {
    Surrogate::new(Cone::STANDARD, Signs::Off)
}

/// The surrogate in a worker. It returns the tag its request told it, its
/// process and the evaluations of the call. With a directory, an evaluation
/// at x = k writes `in-k` there, holding its process, before it, and `out-k`
/// after; one that `waits` names waits in between for a file.
struct Watched {
    inner: Surrogate<Cone>,
    dir: Option<PathBuf>,
    waits: Vec<(usize, String)>,
    tag: u64,
    calls: usize,
}

fn mark(dir: &Path, name: &str) {
    let partial = dir.join(format!("{name}.partial"));
    fs::write(&partial, std::process::id().to_string()).unwrap();
    fs::rename(partial, dir.join(name)).unwrap();
}

fn await_file(path: &Path) -> String {
    let began = Instant::now();
    loop {
        if let Ok(text) = fs::read_to_string(path) {
            return text;
        }
        assert!(began.elapsed() < TIMEOUT, "no {} yet", path.display());
        thread::sleep(Duration::from_millis(2));
    }
}

impl Electronic for Watched {
    type Carried = Eigenvectors;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Eigenvectors>,
    ) -> Result<(Point, Eigenvectors), Error> {
        self.calls += 1;
        let Some(dir) = &self.dir else {
            return self.inner.evaluate(geometry, want, carried);
        };
        let k = geometry[0] as usize;
        mark(dir, &format!("in-{k}"));
        for (_, file) in self.waits.iter().filter(|(at, _)| *at == k) {
            await_file(&dir.join(file));
        }
        let made = self.inner.evaluate(geometry, want, carried);
        mark(dir, &format!("out-{k}"));
        made
    }
}

impl Overlaps for Watched {
    fn between(&mut self, a: &Eigenvectors, b: &Eigenvectors) -> Result<Vec<Vec<f64>>, Error> {
        self.inner.between(a, b)
    }
}

impl Persist for Watched {
    fn carried_out(&self, carried: &Eigenvectors) -> Vec<u8> {
        self.inner.carried_out(carried)
    }

    fn carried_in(&self, bytes: &[u8]) -> Result<Eigenvectors, String> {
        self.inner.carried_in(bytes)
    }

    fn state_out(&self) -> Vec<u8> {
        let mut out = Message::default();
        out.word(self.tag);
        out.word(u64::from(std::process::id()));
        out.count(self.calls);
        out.into_bytes()
    }

    fn state_in(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.tag = Words::whole(bytes, Words::word)?;
        self.calls = 0;
        Ok(())
    }
}

/// The run's side of [`Watched`]: the tag it tells, and which processes
/// answered how often.
struct Desk {
    inner: Surrogate<Cone>,
    tag: u64,
    answered: BTreeSet<u64>,
    calls: usize,
}

impl pool::Desk for Desk {
    type Carried = Eigenvectors;
    type Told = (u64, usize);

    fn carried_out(&self, carried: &Eigenvectors) -> Vec<u8> {
        self.inner.carried_out(carried)
    }

    fn carried_in(&self, bytes: &[u8]) -> Result<Eigenvectors, String> {
        self.inner.carried_in(bytes)
    }

    fn state(&self) -> Vec<u8> {
        let mut out = Message::default();
        out.word(self.tag);
        out.into_bytes()
    }

    fn told(&self, state: &[u8]) -> Result<(u64, usize), String> {
        Words::whole(state, |w| match w.word()? {
            tag if tag == self.tag => Ok((w.word()?, w.index()?)),
            tag => Err(format!("the tag {tag}")),
        })
    }

    fn keep(&mut self, (pid, calls): (u64, usize)) {
        self.answered.insert(pid);
        self.calls += calls;
    }
}

/// No test but the worker's side of the others: at once done unless a pool
/// started it. libtest prints to stdout, so the replies go out by the third
/// descriptor, which [`start`] made the pool's pipe.
#[test]
fn a_worker() {
    if std::env::var_os(WORKER).is_none() {
        return;
    }
    let mut replies = fs::File::options().write(true).open("/dev/fd/3").unwrap();
    let begin = |hello: &[u8]| {
        let (dir, waits) = Words::whole(hello, |w| {
            Ok((w.string()?, w.list(|w| Ok((w.index()?, w.string()?)))?))
        })?;
        if dir == "refuse" {
            return Err("no such surrogate".to_owned());
        }
        Ok(Watched {
            inner: surrogate(),
            dir: Some(PathBuf::from(dir)).filter(|d| !d.as_os_str().is_empty()),
            waits,
            tag: 0,
            calls: 0,
        })
    };
    pool::serve(&mut io::stdin().lock(), &mut replies, begin).unwrap();
}

fn desk() -> Desk {
    Desk {
        inner: surrogate(),
        tag: 6981,
        answered: BTreeSet::new(),
        calls: 0,
    }
}

/// Two workers told `dir` and `waits` ([`Watched`]).
fn start(dir: &str, waits: &[(usize, &str)]) -> Result<Pool<Desk>, String> {
    let command = |_| {
        let mut command = Command::new("sh");
        command
            .args(["-c", "exec \"$0\" \"$@\" 3>&1 >/dev/null"])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "a_worker", "--nocapture"])
            .env(WORKER, "1");
        command
    };
    let mut hello = Message::default();
    hello.bytes(dir.as_bytes());
    hello.count(waits.len());
    for (k, file) in waits {
        hello.count(*k);
        hello.bytes(file.as_bytes());
    }
    Pool::start(desk(), 2, command, &hello.into_bytes())
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fb-aims-pool-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Every part of an outcome, its floats as the shortest text that reads back
/// to the same bits (`-0.0` apart from `0.0`).
fn parts(o: &Outcome<Eigenvectors>) -> Vec<String> {
    let Outcome {
        basis,
        spawns,
        refusals,
        overlapped,
        norm_drift,
        norm_bound,
        rejections,
        selections,
        projected,
        pruned,
        removals,
    } = o;
    let mut all = vec![
        format!("{:?}", basis.amplitudes()),
        format!("{spawns:?}"),
        format!("{refusals:?}"),
        format!("{overlapped} {norm_drift:?} {norm_bound:?} {pruned:?}"),
        format!("{rejections:?}"),
        format!("{selections:?}"),
        format!("{projected:?}"),
        format!("{removals:?}"),
    ];
    for t in basis.tbfs() {
        all.push(format!("{:?} {:?}", t.gaussian(), t.state()));
        all.push(format!("{:?} {:?}", t.point(), t.signs()));
        all.push(format!("{:?}", t.carried()));
    }
    all
}

/// The cone in each mode, dt = 2 to t = 600 from a Wigner draw at an offset
/// of one width: over two workers the outcome of the run in this process, to
/// the bit, and its evaluations and overlaps. Both workers answered.
#[test]
fn two_workers_make_the_run_of_none() {
    let packet = Packet {
        state: 1,
        centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
        momentum: vec![20.0, 0.0],
        alpha: vec![0.5, 0.5],
    };
    let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &packet);
    let masses = [Cone::STANDARD.mass(); 2];
    for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
        let settings = Settings {
            mode,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 600.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Default::default(),
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let mut here = Counted::new(surrogate());
        let b = alone(&mut here, g.clone(), 1, &masses, 2, &settings).unwrap();
        let one = run_overlapping(&mut here, b, 2, &settings).unwrap();
        let mut there = Counted::new(start("", &[]).unwrap());
        let b = alone(&mut there, g.clone(), 1, &masses, 2, &settings).unwrap();
        let two = run_overlapping(&mut there, b, 2, &settings).unwrap();

        assert!(!one.spawns.is_empty(), "{mode:?}: nothing spawned");
        assert_eq!(parts(&one), parts(&two), "{mode:?}");
        assert_eq!(here.count, there.count, "{mode:?}");
        let pool = &there.inner;
        assert_eq!(pool.desk.calls, there.count.total, "{mode:?}");
        let pids: BTreeSet<_> = pool.pids().into_iter().map(u64::from).collect();
        assert_eq!(pool.desk.answered, pids, "{mode:?}");
    }
}

/// x = 1 to 5, which name the requests to [`Watched`], off the intersection.
fn line() -> Vec<[f64; 2]> {
    (1..=5).map(|k| [f64::from(k), 1.0]).collect()
}

fn ask<'a>(at: &'a [[f64; 2]], want: &'a Want) -> Vec<Request<'a, Eigenvectors>> {
    at.iter()
        .map(|geometry| Request {
            geometry,
            want,
            carried: None,
        })
        .collect()
}

/// Five requests, the third refused: three answers, the refusal last, when
/// its worker is done before the second request's, and when a later request
/// is answered before it, whose evaluation is then not counted. The pool
/// goes on.
#[test]
fn a_batch_ends_at_its_refusal_whichever_was_first() {
    let at = line();
    let (plain, third) = (
        Want::default(),
        Want {
            gradients: vec![2],
            ..Want::default()
        },
    );
    for (name, wait) in [
        ("refusal-first", (2, "out-3")),
        ("later-first", (3, "out-4")),
    ] {
        let dir = scratch(name);
        let mut pool = start(dir.to_str().unwrap(), &[wait]).unwrap();
        let mut requests = ask(&at, &plain);
        requests[2].want = &third;
        let made = pool.evaluate_batch(&requests);
        let state = Error::State {
            state: 2,
            states: 2,
        };
        assert_eq!(made.len(), 3, "{name}");
        assert_eq!(made, surrogate().evaluate_batch(&requests), "{name}");
        assert_eq!(made[2], Err(state), "{name}");
        assert_eq!(pool.desk.calls, 3, "{name}");
        let requests = ask(&at, &plain);
        let made = pool.evaluate_batch(&requests);
        assert_eq!(made.len(), 5, "{name}");
        assert_eq!(made, surrogate().evaluate_batch(&requests), "{name}");
        assert_eq!(pool.desk.calls, 8, "{name}");
        let _ = fs::remove_dir_all(dir);
    }
}

fn kill(pid: &str) {
    let done = Command::new("kill").args(["-9", pid]).status().unwrap();
    assert!(done.success());
}

/// Either worker killed while both are idle: the next call, which the first
/// would take, is an error naming the killed one, and so is every later one.
#[test]
fn a_worker_killed_between_two_calls_is_named() {
    let (at, want) = (line(), Want::default());
    for killed in [0, 1] {
        let mut pool = start("", &[]).unwrap();
        let (_, a) = pool.evaluate(&at[0], &want, None).unwrap();
        let pid = pool.pids()[killed].to_string();
        kill(&pid);
        // Dead to its parent once it is a zombie of one thread: the signal
        // need not have arrived yet, and the main thread is a zombie while
        // another is still dying.
        let began = Instant::now();
        let proc = Path::new("/proc").join(&pid);
        let dead = || {
            let stat = fs::read_to_string(proc.join("stat")).unwrap();
            stat.contains(") Z ") && fs::read_dir(proc.join("task")).unwrap().count() == 1
        };
        while !dead() {
            assert!(began.elapsed() < TIMEOUT, "worker {killed} lives");
            thread::sleep(Duration::from_millis(2));
        }
        let named = format!("worker {killed} (pid {pid}) died: signal: 9 (SIGKILL)");
        let error = Error::Backend(named);
        assert_eq!(pool.evaluate(&at[1], &want, None), Err(error.clone()));
        let made = pool.evaluate_batch(&ask(&at, &want));
        assert_eq!(made, [Err(error.clone())]);
        assert_eq!(pool.between(&a, &a), Err(error));
    }
}

/// The worker of a batch's second request killed while it answers: the first
/// answer stands, the second is an error naming it, and so is every later
/// call's.
#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "the thread kills a worker while this one waits for it; the root clippy.toml's rule is a step's"
)]
fn a_worker_killed_in_a_call_is_named() {
    let (at, want) = (line(), Want::default());
    let dir = scratch("in-a-call");
    let mut pool = start(dir.to_str().unwrap(), &[(2, "never")]).unwrap();
    let requests = ask(&at[..2], &want);
    let (made, pid) = thread::scope(|scope| {
        let killer = scope.spawn(|| {
            let pid = await_file(&dir.join("in-2"));
            kill(&pid);
            pid
        });
        (pool.evaluate_batch(&requests), killer.join().unwrap())
    });
    let killed = pool.pids().iter().position(|p| p.to_string() == pid);
    let named = format!(
        "worker {} (pid {pid}) died: signal: 9 (SIGKILL)",
        killed.unwrap()
    );
    assert_eq!(made.len(), 2);
    assert_eq!(made[0], surrogate().evaluate(&at[0], &want, None));
    assert_eq!(made[1], Err(Error::Backend(named.clone())));
    let later = pool.evaluate(&at[2], &want, None);
    assert_eq!(later, Err(Error::Backend(named)));
    let _ = fs::remove_dir_all(dir);
}

/// A worker that cannot build its backend is refused by its own words, and a
/// program that is no worker by what it printed, each naming it.
#[test]
fn a_worker_that_refuses_or_babbles_is_named() {
    let refused = start("refuse", &[]).err().unwrap();
    assert!(refused.starts_with("worker 0 (pid "), "{refused}");
    assert!(refused.ends_with(": no such surrogate"), "{refused}");

    let babbling = Pool::start(desk(), 2, |_| Command::new("yes"), b"").err();
    let babbling = babbling.unwrap();
    assert!(babbling.starts_with("worker 0 (pid "), "{babbling}");
    let printed = "answered out of protocol: \"y\\ny\\ny\\ny\\n\" where a message starts";
    assert!(babbling.ends_with(printed), "{babbling}");
}
