//! A pool of worker processes for the backend, `[system] workers` (README,
//! "Worker processes").
//!
//! PySCF calls are made one at a time in a process, so evaluations that do
//! not wait for each other need processes of their own. [`Pool`] starts `k`
//! copies of the binary as `aims worker` ([`serve`]), each with its own
//! interpreter and [`SaCasscf`], and speaks to them over their stdin and
//! stdout. A worker keeps nothing between calls that a later one reads:
//! a request holds all an evaluation depends on, the carried point as
//! [`Persist`]'s bytes among it, so any worker may answer any request.
//!
//! [`Electronic::evaluate_batch`] hands the requests out in order, the next
//! one to whichever worker is done, and gives each answer its request's
//! place. A worker that dies or answers out of protocol breaks the pool:
//! that call and every later one is an error naming it.
//!
//! [`Backend`] is what a run holds: [`SaCasscf`] in this process for one
//! worker, the pool for more.
//!
//! A message is [`MAGIC`], the length of what follows and that many bytes:
//! words, floats by their bits and byte strings after their length, all
//! little-endian. Both ends are one binary, so there is no version.

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::AsFd;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use fb_aims::electronic::{self, Electronic, Overlaps, Persist, Point, Request, Want};
use pyo3::prelude::*;

use crate::electronic::{SaCasscf, Words, read_state, state_bytes};
use crate::{Carry, Converged, Error, Frame, Problem, Pyscf, Settings};

/// What every message starts with, so that a stray print into the pipe is
/// refused at its first bytes.
const MAGIC: [u8; 8] = *b"fbaims\r\n";
/// How long a worker whose pipe closed is given to be gone, so that its own
/// exit status is the one reported.
const GONE: Duration = Duration::from_secs(2);

const EVALUATE: u64 = 0;
const BETWEEN: u64 = 1;

type Answer = Result<(Point, Converged), electronic::Error>;

/// The PySCF threads of each of `workers` workers, `threads / workers`, with
/// `jobs` such runs at once on `cores` cores. One worker is the backend in
/// this process, as before there was a pool: it has all of `threads`, and
/// nothing is refused.
///
/// # Errors
///
/// No worker at all, fewer threads than workers, or more threads over the
/// jobs than cores; the message starts at the key, `workers = k: …`.
pub fn share(threads: usize, workers: usize, jobs: usize, cores: usize) -> Result<usize, String> {
    match workers {
        0 => return Err("workers = 0: not at least 1".into()),
        1 => return Ok(threads),
        _ => {}
    }
    let each = threads / workers;
    if each == 0 {
        return Err(format!(
            "workers = {workers}: {threads} PySCF threads are not one for each"
        ));
    }
    let total = jobs.saturating_mul(workers).saturating_mul(each);
    if total > cores {
        return Err(format!(
            "workers = {workers}: oversubscribed, {jobs} jobs × {workers} workers × {each} \
             PySCF threads = {total} over {cores} cores"
        ));
    }
    Ok(each)
}

/// The machine's cores, as [`share`] is held against.
pub fn cores() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

/// The backend of a run: one [`SaCasscf`] here, or a [`Pool`] of them. A
/// checkpoint of either is resumed by the other.
pub enum Backend {
    /// In this process.
    Here(Box<SaCasscf>),
    /// In worker processes.
    Pool(Pool),
}

impl Backend {
    /// The backend of `problem` at `settings`: in this process for one
    /// worker, else `workers` copies of the running binary, which must answer
    /// to `worker` by [`serve`]. `settings.threads` is each worker's
    /// ([`share`]).
    ///
    /// # Errors
    ///
    /// PySCF not importable, here or in a worker, or a worker not started.
    pub fn start(problem: Problem, settings: Settings, workers: usize) -> Result<Self, Error> {
        if workers <= 1 {
            let here = SaCasscf::new(Pyscf::new()?, problem, settings);
            return Ok(Self::Here(Box::new(here)));
        }
        let exe = std::env::current_exe()
            .map_err(|e| Error::Worker(format!("this binary's path: {e}")))?;
        Pool::start(&exe, &problem, settings, workers).map(Self::Pool)
    }

    /// The warm starts retried cold so far ([`SaCasscf::retries`]).
    pub fn retries(&self) -> usize {
        match self {
            Self::Here(s) => s.retries(),
            Self::Pool(p) => p.retries,
        }
    }

    /// The frame of its couplings and overlaps ([`SaCasscf::frame`]).
    pub fn frame(&self) -> Frame {
        match self {
            Self::Here(s) => s.frame(),
            Self::Pool(p) => p.frame,
        }
    }
}

impl Electronic for Backend {
    type Carried = Converged;

    fn evaluate(&mut self, geometry: &[f64], want: &Want, carried: Option<&Converged>) -> Answer {
        match self {
            Self::Here(s) => s.evaluate(geometry, want, carried),
            Self::Pool(p) => p.evaluate(geometry, want, carried),
        }
    }

    fn evaluate_batch(&mut self, requests: &[Request<'_, Converged>]) -> Vec<Answer> {
        match self {
            Self::Here(s) => s.evaluate_batch(requests),
            Self::Pool(p) => p.evaluate_batch(requests),
        }
    }
}

impl Overlaps for Backend {
    fn between(
        &mut self,
        a: &Converged,
        b: &Converged,
    ) -> Result<Vec<Vec<f64>>, electronic::Error> {
        match self {
            Self::Here(s) => s.between(a, b),
            Self::Pool(p) => p.between(a, b),
        }
    }
}

/// The same bytes from both.
impl Persist for Backend {
    fn carried_out(&self, carried: &Converged) -> Vec<u8> {
        carried.bytes()
    }

    fn carried_in(&self, bytes: &[u8]) -> Result<Converged, String> {
        Converged::read(bytes)
    }

    fn state_out(&self) -> Vec<u8> {
        state_bytes(self.retries(), self.frame())
    }

    fn state_in(&mut self, bytes: &[u8]) -> Result<(), String> {
        match self {
            Self::Here(s) => s.state_in(bytes),
            Self::Pool(p) => p.state_in(bytes),
        }
    }
}

/// `k` worker processes, each with its own PySCF.
pub struct Pool {
    workers: Vec<Worker>,
    frame: Frame,
    retries: usize,
    /// The first worker's failure: what every call since answers.
    broken: Option<String>,
}

impl Pool {
    /// `workers` processes of `exe worker`, each told `problem` and
    /// `settings` and waited for until its PySCF is imported.
    ///
    /// # Errors
    ///
    /// [`Error::Worker`], naming the worker: it could not be started, died,
    /// could not import PySCF, or answered out of protocol.
    pub fn start(
        exe: &Path,
        problem: &Problem,
        settings: Settings,
        workers: usize,
    ) -> Result<Self, Error> {
        let hello = hello_out(problem, &settings);
        let mut all = (0..workers)
            .map(|k| Worker::start(exe, k, settings.threads))
            .collect::<Result<Vec<_>, _>>()
            .map_err(Error::Worker)?;
        // Every worker imports PySCF at once: told first, waited for after. A
        // worker already gone is reported by its reply.
        for w in &mut all {
            let _ = send(&mut w.requests, &hello);
        }
        for w in &mut all {
            w.reply(|words| match words.word()? {
                0 => Ok(()),
                _ => Err(string(words)?),
            })
            .map_err(Error::Worker)?;
        }
        Ok(Self {
            workers: all,
            frame: settings.frame,
            retries: 0,
            broken: None,
        })
    }

    /// The error every call answers once a worker has failed. A worker that
    /// died idle is found here, before anything is asked.
    fn broken(&mut self) -> Option<electronic::Error> {
        if self.broken.is_none() {
            self.broken = self.workers.iter_mut().find_map(Worker::gone);
        }
        self.broken.clone().map(electronic::Error::Backend)
    }

    fn state_in(&mut self, bytes: &[u8]) -> Result<(), String> {
        (self.retries, self.frame) = read_state(bytes)?;
        Ok(())
    }
}

impl Electronic for Pool {
    type Carried = Converged;

    fn evaluate(&mut self, geometry: &[f64], want: &Want, carried: Option<&Converged>) -> Answer {
        let request = Request {
            geometry,
            want,
            carried,
        };
        self.evaluate_batch(&[request])
            .pop()
            .expect("one answer to one request")
    }

    /// Requests are taken in order, so when one fails every one before it is
    /// taken and will be answered: no worker takes another, and what was
    /// answered past the first error is dropped, its retries uncounted.
    #[allow(
        clippy::disallowed_methods,
        reason = "the thread only waits on its worker's pipe; the root clippy.toml's rule is a step's"
    )]
    fn evaluate_batch(&mut self, requests: &[Request<'_, Converged>]) -> Vec<Answer> {
        if requests.is_empty() {
            return vec![];
        }
        if let Some(e) = self.broken() {
            return vec![Err(e)];
        }
        let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
        let frame = self.frame;
        let mut made: Vec<_> = thread::scope(|scope| {
            let running: Vec<_> = self
                .workers
                .iter_mut()
                .take(requests.len())
                .map(|w| {
                    let (next, failed) = (&next, &failed);
                    scope.spawn(move || {
                        let mut own = vec![];
                        while !failed.load(Ordering::SeqCst) {
                            let k = next.fetch_add(1, Ordering::SeqCst);
                            let Some(r) = requests.get(k) else { break };
                            let answer = w.evaluate(r, frame);
                            if !matches!(answer, Ok((_, Ok(_)))) {
                                failed.store(true, Ordering::SeqCst);
                            }
                            own.push((k, answer));
                        }
                        own
                    })
                })
                .collect();
            running
                .into_iter()
                .flat_map(|t| t.join().expect("a worker's thread does not panic"))
                .collect()
        });
        made.sort_by_key(|(k, _)| *k);
        // A worker lost past another request's error is not in the answers,
        // but the next call says so.
        self.broken = made.iter().find_map(|(_, a)| a.as_ref().err().cloned());
        let mut out = Vec::with_capacity(made.len());
        for (_, answer) in made {
            let answer = match answer {
                Ok((retries, answer)) => {
                    self.retries += retries;
                    answer
                }
                Err(lost) => Err(electronic::Error::Backend(lost)),
            };
            let last = answer.is_err();
            out.push(answer);
            if last {
                break;
            }
        }
        out
    }
}

/// All workers are idle between two calls: the first takes it.
impl Overlaps for Pool {
    fn between(
        &mut self,
        a: &Converged,
        b: &Converged,
    ) -> Result<Vec<Vec<f64>>, electronic::Error> {
        if let Some(e) = self.broken() {
            return Err(e);
        }
        let mut out = Out::default();
        out.word(BETWEEN);
        out.bytes(&state_bytes(0, self.frame));
        out.bytes(&a.bytes());
        out.bytes(&b.bytes());
        let made = self.workers[0].ask(&out.0, |words| result_in(words, rows_in));
        made.unwrap_or_else(|lost| {
            self.broken = Some(lost.clone());
            Err(electronic::Error::Backend(lost))
        })
    }
}

/// One worker process and its two pipes; killed when dropped.
struct Worker {
    index: usize,
    child: Child,
    requests: ChildStdin,
    replies: ChildStdout,
}

impl Worker {
    fn start(exe: &Path, index: usize, threads: usize) -> Result<Self, String> {
        let mut child = Command::new(exe)
            .arg("worker")
            .env("OMP_NUM_THREADS", threads.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("worker {index} was not started: {}: {e}", exe.display()))?;
        Ok(Self {
            index,
            requests: child.stdin.take().expect("a piped stdin"),
            replies: child.stdout.take().expect("a piped stdout"),
            child,
        })
    }

    fn name(&self) -> String {
        format!("worker {} (pid {})", self.index, self.child.id())
    }

    /// Its death, if it is dead.
    fn gone(&mut self) -> Option<String> {
        let status = self.child.try_wait().ok()??;
        Some(format!("{} died: {status}", self.name()))
    }

    /// Sends `request` and reads the reply by `read`; an error names the
    /// worker, which is not to be asked again.
    fn ask<T>(
        &mut self,
        request: &[u8],
        read: impl FnOnce(&mut Words<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        // A worker that is gone refuses the request; its reply says why.
        let _ = send(&mut self.requests, request);
        self.reply(read)
    }

    fn reply<T>(
        &mut self,
        read: impl FnOnce(&mut Words<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        let why = match receive(&mut self.replies) {
            Ok(Some(bytes)) => match whole(&bytes, read) {
                Ok(made) => return Ok(made),
                Err(why) => why,
            },
            Ok(None) => return Err(self.died("its reply")),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                return Err(self.died("the rest of its reply"));
            }
            Err(e) => e.to_string(),
        };
        let _ = self.child.kill();
        Err(format!("{} answered out of protocol: {why}", self.name()))
    }

    /// Why its pipe closed before `what`.
    fn died(&mut self, what: &str) -> String {
        let since = Instant::now();
        while since.elapsed() < GONE {
            if let Some(why) = self.gone() {
                return why;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let _ = self.child.kill();
        format!("{} closed its pipe before {what}", self.name())
    }

    /// The cold retries the request took, and its answer.
    fn evaluate(
        &mut self,
        request: &Request<'_, Converged>,
        frame: Frame,
    ) -> Result<(usize, Answer), String> {
        let mut out = Out::default();
        out.word(EVALUATE);
        out.bytes(&state_bytes(0, frame));
        out.floats(request.geometry);
        out.want(request.want);
        out.bytes(&request.carried.map(Converged::bytes).unwrap_or_default());
        self.ask(&out.0, |words| {
            let (retries, _) = read_state(bytes(words)?)?;
            let answer = result_in(words, |words| {
                Ok((point_in(words)?, Converged::read(bytes(words)?)?))
            })?;
            Ok((retries, answer))
        })
    }
}

/// It holds nothing to save, and may be in the middle of a call.
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The worker's side, `aims worker`: reads the problem and the settings from
/// stdin, then answers requests on stdout until stdin closes. Whatever PySCF
/// prints goes to stderr.
///
/// # Errors
///
/// A message out of protocol, or a pipe that failed; a call PySCF refuses is
/// an answer.
pub fn serve() -> Result<(), String> {
    let failed = |e: io::Error| format!("the pool's pipe: {e}");
    let stdout = io::stdout()
        .as_fd()
        .try_clone_to_owned()
        .map_err(|e| format!("stdout: {e}"))?;
    let mut replies = File::from(stdout);
    let mut requests = io::stdin().lock();
    let Some(hello) = receive(&mut requests).map_err(failed)? else {
        return Ok(());
    };
    let (problem, settings) = whole(&hello, hello_in)?;
    let begun = Python::attach(|py| py.import("os")?.call_method1("dup2", (2, 1)).map(drop))
        .map_err(|e| Error::Python(format!("stdout: {e}")))
        .and_then(|()| Pyscf::new());
    let mut out = Out::default();
    let mut backend = match begun {
        Ok(pyscf) => {
            out.word(0);
            send(&mut replies, &out.0).map_err(failed)?;
            SaCasscf::new(pyscf, problem, settings)
        }
        Err(e) => {
            out.word(1);
            out.bytes(e.to_string().as_bytes());
            return send(&mut replies, &out.0).map_err(failed);
        }
    };
    while let Some(request) = receive(&mut requests).map_err(failed)? {
        let reply = whole(&request, |words| answer(&mut backend, words))?;
        send(&mut replies, &reply).map_err(failed)?;
    }
    Ok(())
}

/// The reply to one request.
fn answer(backend: &mut SaCasscf, words: &mut Words<'_>) -> Result<Vec<u8>, String> {
    let kind = words.word()?;
    backend.state_in(bytes(words)?)?;
    let mut out = Out::default();
    match kind {
        EVALUATE => {
            let geometry = floats(words)?;
            let want = want_in(words)?;
            let carried = match bytes(words)? {
                [] => None,
                b => Some(Converged::read(b)?),
            };
            let made = backend.evaluate(&geometry, &want, carried.as_ref());
            out.bytes(&backend.state_out());
            out.result(made, |out, (point, carried)| {
                out.point(&point);
                out.bytes(&carried.bytes());
            });
        }
        BETWEEN => {
            let a = Converged::read(bytes(words)?)?;
            let b = Converged::read(bytes(words)?)?;
            out.result(backend.between(&a, &b), |out, o| out.rows(&o));
        }
        other => return Err(format!("a request of kind {other}")),
    }
    Ok(out.0)
}

fn send(pipe: &mut impl Write, message: &[u8]) -> io::Result<()> {
    let mut all = MAGIC.to_vec();
    all.extend((message.len() as u64).to_le_bytes());
    all.extend(message);
    pipe.write_all(&all)?;
    pipe.flush()
}

/// The next message, `None` if the pipe closed before its first byte.
fn receive(pipe: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut magic = [0; MAGIC.len()];
    let mut got = 0;
    while got < magic.len() {
        match pipe.read(&mut magic[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
        if !MAGIC.starts_with(&magic[..got]) {
            let text = String::from_utf8_lossy(&magic[..got]);
            return Err(io::Error::other(format!("{text:?} where a message starts")));
        }
    }
    let mut length = [0; 8];
    pipe.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let mut message = vec![];
    pipe.take(length).read_to_end(&mut message)?;
    if (message.len() as u64) < length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(message))
}

/// `bytes` read by `read` to their end.
fn whole<T>(
    bytes: &[u8],
    read: impl FnOnce(&mut Words<'_>) -> Result<T, String>,
) -> Result<T, String> {
    let mut words = Words(bytes);
    let made = read(&mut words)?;
    match words.0.len() {
        0 => Ok(made),
        n => Err(format!("{n} bytes past the message")),
    }
}

/// A message being written; each writer's reader is beside it by name.
#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn word(&mut self, x: u64) {
        self.0.extend(x.to_le_bytes());
    }

    fn count(&mut self, n: usize) {
        self.word(n as u64);
    }

    fn bytes(&mut self, b: &[u8]) {
        self.count(b.len());
        self.0.extend(b);
    }

    fn floats(&mut self, x: &[f64]) {
        self.count(x.len());
        x.iter().for_each(|x| self.word(x.to_bits()));
    }

    fn rows(&mut self, m: &[Vec<f64>]) {
        self.count(m.len());
        m.iter().for_each(|row| self.floats(row));
    }

    /// Nothing as no row: a matrix of the states has one at least.
    fn matrix(&mut self, m: Option<&Vec<Vec<f64>>>) {
        self.rows(m.map_or(&[], Vec::as_slice));
    }

    fn want(&mut self, want: &Want) {
        let Want {
            gradients,
            couplings,
            overlap,
            potential,
            dipoles,
        } = want;
        self.count(gradients.len());
        gradients.iter().for_each(|&s| self.count(s));
        self.count(couplings.len());
        for &(i, j) in couplings {
            self.count(i);
            self.count(j);
        }
        self.word(u64::from(*overlap));
        self.word(u64::from(*potential));
        self.word(u64::from(*dipoles));
    }

    fn point(&mut self, point: &Point) {
        let Point {
            energies,
            gradients,
            couplings,
            overlap,
            potential,
            dipoles,
        } = point;
        self.floats(energies);
        self.count(gradients.len());
        for g in gradients {
            self.word(u64::from(g.is_some()));
            if let Some(g) = g {
                self.floats(g);
            }
        }
        self.count(couplings.len());
        for (i, j, d) in couplings {
            self.count(*i);
            self.count(*j);
            self.floats(d);
        }
        self.matrix(overlap.as_ref());
        self.matrix(potential.as_ref());
        // Nothing as no component.
        let components = dipoles.as_deref().unwrap_or_default();
        self.count(components.len());
        components.iter().for_each(|m| self.rows(m));
    }

    fn result<T>(&mut self, made: Result<T, electronic::Error>, write: impl FnOnce(&mut Self, T)) {
        use electronic::Error as E;
        let mut words = |all: &[usize]| all.iter().for_each(|&x| self.count(x));
        match made {
            Ok(made) => {
                words(&[0]);
                write(self, made);
            }
            Err(E::Geometry { expected, got }) => words(&[1, expected, got]),
            Err(E::State { state, states }) => words(&[2, state, states]),
            Err(E::Pair { state }) => words(&[3, state]),
            Err(E::NoCarried) => words(&[4]),
            Err(E::NotConverged { iterations }) => words(&[5, iterations]),
            Err(E::Backend(what)) => {
                words(&[6]);
                self.bytes(what.as_bytes());
            }
            // The surrogates' alone.
            Err(e @ (E::AcrossBlocks { .. } | E::Degenerate { .. })) => {
                words(&[6]);
                self.bytes(e.to_string().as_bytes());
            }
        }
    }
}

fn bytes<'a>(words: &mut Words<'a>) -> Result<&'a [u8], String> {
    let n = words.word()?;
    let split = usize::try_from(n)
        .ok()
        .and_then(|n| words.0.split_at_checked(n));
    let Some((head, rest)) = split else {
        return Err(format!("{n} bytes wanted with {} left", words.0.len()));
    };
    words.0 = rest;
    Ok(head)
}

fn string(words: &mut Words<'_>) -> Result<String, String> {
    Ok(String::from_utf8_lossy(bytes(words)?).into_owned())
}

fn index(words: &mut Words<'_>) -> Result<usize, String> {
    let n = words.word()?;
    usize::try_from(n).map_err(|_| format!("an index of {n}"))
}

fn flag(words: &mut Words<'_>) -> Result<bool, String> {
    match words.word()? {
        0 => Ok(false),
        1 => Ok(true),
        n => Err(format!("a flag of {n}")),
    }
}

fn floats(words: &mut Words<'_>) -> Result<Vec<f64>, String> {
    let n = words.count()?;
    words.floats(n)
}

fn list<T>(
    words: &mut Words<'_>,
    mut each: impl FnMut(&mut Words<'_>) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    (0..words.count()?).map(|_| each(words)).collect()
}

fn rows_in(words: &mut Words<'_>) -> Result<Vec<Vec<f64>>, String> {
    list(words, floats)
}

fn matrix_in(words: &mut Words<'_>) -> Result<Option<Vec<Vec<f64>>>, String> {
    Ok(Some(rows_in(words)?).filter(|m| !m.is_empty()))
}

fn want_in(words: &mut Words<'_>) -> Result<Want, String> {
    Ok(Want {
        gradients: list(words, index)?,
        couplings: list(words, |w| Ok((index(w)?, index(w)?)))?,
        overlap: flag(words)?,
        potential: flag(words)?,
        dipoles: flag(words)?,
    })
}

fn point_in(words: &mut Words<'_>) -> Result<Point, String> {
    Ok(Point {
        energies: floats(words)?,
        gradients: list(words, |w| flag(w)?.then(|| floats(w)).transpose())?,
        couplings: list(words, |w| Ok((index(w)?, index(w)?, floats(w)?)))?,
        overlap: matrix_in(words)?,
        potential: matrix_in(words)?,
        dipoles: Some(list(words, rows_in)?).filter(|m| !m.is_empty()),
    })
}

fn result_in<T>(
    words: &mut Words<'_>,
    read: impl FnOnce(&mut Words<'_>) -> Result<T, String>,
) -> Result<Result<T, electronic::Error>, String> {
    use electronic::Error as E;
    Ok(Err(match words.word()? {
        0 => return Ok(Ok(read(words)?)),
        1 => E::Geometry {
            expected: index(words)?,
            got: index(words)?,
        },
        2 => E::State {
            state: index(words)?,
            states: index(words)?,
        },
        3 => E::Pair {
            state: index(words)?,
        },
        4 => E::NoCarried,
        5 => E::NotConverged {
            iterations: index(words)?,
        },
        6 => E::Backend(string(words)?),
        other => return Err(format!("an answer of kind {other}")),
    }))
}

/// A worker's first message.
fn hello_out(problem: &Problem, settings: &Settings) -> Vec<u8> {
    let Problem {
        symbols,
        basis,
        ncas,
        nelecas,
        two_s,
        nstates,
    } = problem;
    let Settings {
        carry,
        frame,
        threads,
        scf_conv_tol,
        conv_tol,
        conv_tol_grad,
        ci_conv_tol,
        ah_conv_tol,
        ah_start_tol,
        ah_max_cycle,
        max_cycle_macro,
        polish_tol,
        polish_max_cycle,
    } = settings;
    let mut out = Out::default();
    out.count(symbols.len());
    symbols.iter().for_each(|s| out.bytes(s.as_bytes()));
    out.bytes(basis.as_bytes());
    for n in [ncas, nelecas, two_s, nstates] {
        out.count(*n);
    }
    out.word(u64::from(*carry == Carry::Overlap));
    out.word(u64::from(*frame == Frame::Follow));
    for n in [threads, ah_max_cycle, max_cycle_macro, polish_max_cycle] {
        out.count(*n);
    }
    for x in [
        scf_conv_tol,
        conv_tol,
        conv_tol_grad,
        ci_conv_tol,
        ah_conv_tol,
        ah_start_tol,
        polish_tol,
    ] {
        out.word(x.to_bits());
    }
    out.0
}

fn hello_in(words: &mut Words<'_>) -> Result<(Problem, Settings), String> {
    let problem = Problem {
        symbols: list(words, string)?,
        basis: string(words)?,
        ncas: index(words)?,
        nelecas: index(words)?,
        two_s: index(words)?,
        nstates: index(words)?,
    };
    let float = |words: &mut Words<'_>| words.word().map(f64::from_bits);
    let settings = Settings {
        carry: if flag(words)? {
            Carry::Overlap
        } else {
            Carry::Follow
        },
        frame: if flag(words)? {
            Frame::Follow
        } else {
            Frame::Space
        },
        threads: index(words)?,
        ah_max_cycle: index(words)?,
        max_cycle_macro: index(words)?,
        polish_max_cycle: index(words)?,
        scf_conv_tol: float(words)?,
        conv_tol: float(words)?,
        conv_tol_grad: float(words)?,
        ci_conv_tol: float(words)?,
        ah_conv_tol: float(words)?,
        ah_start_tol: float(words)?,
        polish_tol: float(words)?,
    };
    Ok((problem, settings))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every field of a problem and its settings, none at its default,
    /// crosses to the worker as it is.
    #[test]
    fn a_problem_and_its_settings_reach_the_worker() {
        let problem = Problem {
            symbols: vec!["C".into(), "Cl".into()],
            basis: "cc-pvdz".into(),
            ncas: 3,
            nelecas: 4,
            two_s: 2,
            nstates: 5,
        };
        let settings = Settings {
            carry: Carry::Overlap,
            frame: Frame::Follow,
            threads: 7,
            scf_conv_tol: 1.5e-1,
            conv_tol: 2.5e-2,
            conv_tol_grad: 3.5e-3,
            ci_conv_tol: 4.5e-4,
            ah_conv_tol: 5.5e-5,
            ah_start_tol: 6.5e-6,
            ah_max_cycle: 11,
            max_cycle_macro: 12,
            polish_tol: 7.5e-7,
            polish_max_cycle: 13,
        };
        let sent = hello_out(&problem, &settings);
        let (p, s) = whole(&sent, hello_in).unwrap();
        assert_eq!(format!("{p:?}"), format!("{problem:?}"));
        assert_eq!(format!("{s:?}"), format!("{settings:?}"));
        assert!(whole(&sent[..sent.len() - 1], hello_in).is_err());
    }

    /// A request's want and an answer, a point with some of its parts absent
    /// or each refusal, read back as they were written; one more byte or one
    /// fewer is refused.
    #[test]
    fn a_want_and_an_answer_cross_as_they_are() {
        use electronic::Error as E;
        let want = Want {
            gradients: vec![2, 0],
            couplings: vec![(1, 0), (0, 2)],
            overlap: true,
            potential: false,
            dipoles: true,
        };
        let mut out = Out::default();
        out.want(&want);
        assert_eq!(whole(&out.0, want_in).unwrap(), want);

        let point = Point {
            energies: vec![-78.25, -77.5],
            gradients: vec![None, Some(vec![0.5, -0.0, f64::MIN_POSITIVE])],
            couplings: vec![(1, 0, vec![1.0, 2.0, 3.0])],
            overlap: Some(vec![vec![1.0, 0.25], vec![-0.25, 1.0]]),
            potential: None,
            dipoles: Some(vec![vec![vec![0.5, 0.1], vec![0.1, -0.5]]; 3]),
        };
        let answers = [
            Ok(point),
            Err(E::Geometry {
                expected: 18,
                got: 17,
            }),
            Err(E::State {
                state: 3,
                states: 2,
            }),
            Err(E::Pair { state: 1 }),
            Err(E::NoCarried),
            Err(E::NotConverged { iterations: 101 }),
            Err(E::Backend("python: a traceback".into())),
        ];
        for made in answers {
            let mut out = Out::default();
            out.result(made.clone(), |out, p| out.point(&p));
            let read = |b: &[u8]| whole(b, |w| result_in(w, point_in));
            assert_eq!(read(&out.0).unwrap(), made);
            assert!(read(&out.0[..out.0.len() - 1]).is_err());
            out.0.push(0);
            assert!(read(&out.0).is_err());
        }
    }

    /// Two messages in a row, the pipe's end between messages, and a message
    /// cut short or with something printed before it.
    #[test]
    fn a_message_is_whole_or_refused() {
        let mut pipe = vec![];
        send(&mut pipe, b"one").unwrap();
        send(&mut pipe, b"").unwrap();
        let mut from = pipe.as_slice();
        assert_eq!(receive(&mut from).unwrap().unwrap(), b"one");
        assert_eq!(receive(&mut from).unwrap().unwrap(), b"");
        assert!(receive(&mut from).unwrap().is_none());
        for cut in [1, 10, 18] {
            let e = receive(&mut &pipe[..cut]).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{cut}");
        }
        let printed = [b"SCF\n", pipe.as_slice()].concat();
        let e = receive(&mut printed.as_slice()).unwrap_err();
        assert!(e.to_string().contains("where a message starts"), "{e}");
    }

    /// `share`: the threads divided among the workers; none, too few threads
    /// and more than the cores refused by name; one worker as it was.
    #[test]
    fn a_share_over_the_cores_is_refused_by_name() {
        assert_eq!(share(4, 2, 1, 4), Ok(2));
        assert_eq!(share(5, 2, 1, 4), Ok(2));
        assert_eq!(share(4, 2, 2, 8), Ok(2));
        assert_eq!(share(16, 1, 9, 4), Ok(16));
        let refused = |t, w, j, c| share(t, w, j, c).unwrap_err();
        assert!(refused(2, 0, 1, 4).starts_with("workers = 0"));
        assert!(refused(2, 3, 1, 4).starts_with("workers = 3: 2 PySCF threads"));
        let m = refused(6, 2, 1, 4);
        assert!(m.starts_with("workers = 2: oversubscribed"), "{m}");
        let m = refused(4, 2, 2, 4);
        assert!(
            m.contains("2 jobs × 2 workers × 2 PySCF threads = 8"),
            "{m}"
        );
    }
}
