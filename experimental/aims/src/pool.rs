//! A pool of worker processes that answers a batch of evaluations
//! ([`Electronic::evaluate_batch`]) over any backend (README, "A batch over
//! worker processes"). Processes, not the threads of [`crate::run::pool`].
//!
//! A backend may allow one call at a time in a process, so evaluations that
//! do not wait for each other need processes of their own. [`Pool`] starts
//! `k` of them and speaks to them over their stdin and stdout; each is told
//! once what to evaluate, by a start message of the backend's own, builds the
//! backend and answers requests by [`serve`]. A worker keeps nothing between
//! calls that a later one reads: a request holds all an evaluation depends
//! on, the carried point as [`Persist`]'s bytes among it, so any worker may
//! answer any request.
//!
//! A batch's requests are handed out in order, the next one to whichever
//! worker is done, and each answer takes its request's place. A worker that
//! dies or answers out of protocol breaks the pool: that call and every
//! later one is an error naming it.
//!
//! In the run's process there is no backend, only its [`Desk`]: how a carried
//! point is written and read, and the state each request tells and each reply
//! returns.
//!
//! A message is [`MAGIC`], the length of what follows and that many bytes
//! ([`Message`], read by [`Words`]): words, floats by their bits and byte
//! strings after their length, all little-endian. Both ends are one build, so
//! there is no version.

use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::electronic::{Electronic, Error, Overlaps, Persist, Point, Request, Want};

/// What every message starts with, so that a stray print into the pipe is
/// refused at its first bytes.
const MAGIC: [u8; 8] = *b"fbaims\r\n";
/// How long a worker whose pipe closed is given to be gone, so that its own
/// exit status is the one reported.
const GONE: Duration = Duration::from_secs(2);

const EVALUATE: u64 = 0;
const BETWEEN: u64 = 1;

type Answer<C> = Result<(Point, C), Error>;

/// What the run's process holds of a backend whose calls its workers make.
/// The bytes are those of the backend's [`Persist`] in the worker.
pub trait Desk: Sync {
    /// The backend's [`Electronic::Carried`].
    type Carried: Send + Sync;
    /// What a reply's state tells: a count of the backend's, or nothing.
    type Told: Send;

    /// [`Persist::carried_out`].
    fn carried_out(&self, carried: &Self::Carried) -> Vec<u8>;

    /// [`Persist::carried_in`].
    fn carried_in(&self, bytes: &[u8]) -> Result<Self::Carried, String>;

    /// The state every request carries, which the worker gives to
    /// [`Persist::state_in`] before the call: all that a call depends on
    /// beside its arguments.
    fn state(&self) -> Vec<u8>;

    /// What a reply's state, the worker's [`Persist::state_out`] after an
    /// evaluation, tells, or why it is none.
    fn told(&self, state: &[u8]) -> Result<Self::Told, String>;

    /// Takes what one evaluation told. Called in the requests' order, for the
    /// answers a batch returns: the refusal it ends at is one, and what was
    /// answered past that is none.
    fn keep(&mut self, told: Self::Told);

    /// [`Electronic::derivative_coupled`].
    fn derivative_coupled(&self, _i: usize, _j: usize) -> bool {
        true
    }
}

/// `k` worker processes, each with its own backend; killed when dropped.
pub struct Pool<D> {
    /// The run's side of the backend.
    pub desk: D,
    workers: Vec<Worker>,
    /// The first worker's failure: what every call since answers.
    broken: Option<String>,
}

impl<D: Desk> Pool<D> {
    /// `workers` processes, worker k by `command(k)`, each told `hello`, the
    /// start message its [`serve`] reads, and waited for until its backend is
    /// built. The pool takes the stdin and stdout of each.
    ///
    /// # Errors
    ///
    /// The worker by name and why: it could not be started, died, could not
    /// build its backend, or answered out of protocol.
    ///
    /// # Panics
    ///
    /// With no worker.
    pub fn start(
        desk: D,
        workers: usize,
        command: impl FnMut(usize) -> Command,
        hello: &[u8],
    ) -> Result<Self, String> {
        assert!(workers > 0, "a pool of no worker");
        let mut all = (0..workers)
            .map(command)
            .enumerate()
            .map(|(k, command)| Worker::start(k, command))
            .collect::<Result<Vec<_>, _>>()?;
        // Every worker builds its backend at once: told first, waited for
        // after. A worker already gone is reported by its reply.
        for w in &mut all {
            let _ = send(&mut w.requests, hello);
        }
        for w in &mut all {
            w.reply(|words| match words.word()? {
                0 => Ok(()),
                _ => Err(words.string()?),
            })?;
        }
        Ok(Self {
            desk,
            workers: all,
            broken: None,
        })
    }

    /// The workers' process ids, worker k's at k.
    pub fn pids(&self) -> Vec<u32> {
        self.workers.iter().map(|w| w.child.id()).collect()
    }

    /// The error every call answers once a worker has failed. A worker that
    /// died idle is found here, before anything is asked.
    fn broken(&mut self) -> Option<Error> {
        if self.broken.is_none() {
            self.broken = self.workers.iter_mut().find_map(Worker::gone);
        }
        self.broken.clone().map(Error::Backend)
    }
}

impl<D: Desk> Electronic for Pool<D> {
    type Carried = D::Carried;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&D::Carried>,
    ) -> Answer<D::Carried> {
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
    /// answered past the first error is dropped, what it told not kept.
    #[allow(
        clippy::disallowed_methods,
        reason = "the thread only waits on its worker's pipe; the root clippy.toml's rule is a step's"
    )]
    fn evaluate_batch(&mut self, requests: &[Request<'_, D::Carried>]) -> Vec<Answer<D::Carried>> {
        if requests.is_empty() {
            return vec![];
        }
        if let Some(e) = self.broken() {
            return vec![Err(e)];
        }
        let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
        let desk = &self.desk;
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
                            let answer = w.evaluate(r, desk);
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
                Ok((told, answer)) => {
                    self.desk.keep(told);
                    answer
                }
                Err(lost) => Err(Error::Backend(lost)),
            };
            let last = answer.is_err();
            out.push(answer);
            if last {
                break;
            }
        }
        out
    }

    fn derivative_coupled(&self, i: usize, j: usize) -> bool {
        self.desk.derivative_coupled(i, j)
    }
}

/// All workers are idle between two calls: the first takes it.
impl<D: Desk> Overlaps for Pool<D> {
    fn between(&mut self, a: &D::Carried, b: &D::Carried) -> Result<Vec<Vec<f64>>, Error> {
        if let Some(e) = self.broken() {
            return Err(e);
        }
        let mut out = Message::default();
        out.word(BETWEEN);
        out.bytes(&self.desk.state());
        out.bytes(&self.desk.carried_out(a));
        out.bytes(&self.desk.carried_out(b));
        let made = self.workers[0].ask(&out.0, |words| words.result(Words::rows));
        made.unwrap_or_else(|lost| {
            self.broken = Some(lost.clone());
            Err(Error::Backend(lost))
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
    fn start(index: usize, mut command: Command) -> Result<Self, String> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| {
                let exe = Path::new(command.get_program()).display();
                format!("worker {index} was not started: {exe}: {e}")
            })?;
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
            Ok(Some(bytes)) => match Words::whole(&bytes, read) {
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

    /// What the request's reply told, and its answer.
    fn evaluate<D: Desk>(
        &mut self,
        request: &Request<'_, D::Carried>,
        desk: &D,
    ) -> Result<(D::Told, Answer<D::Carried>), String> {
        let mut out = Message::default();
        out.word(EVALUATE);
        out.bytes(&desk.state());
        out.floats(request.geometry);
        out.want(request.want);
        out.flag(request.carried.is_some());
        if let Some(carried) = request.carried {
            out.bytes(&desk.carried_out(carried));
        }
        self.ask(&out.0, |words| {
            let told = desk.told(words.bytes()?)?;
            let answer =
                words.result(|words| Ok((words.point()?, desk.carried_in(words.bytes()?)?)))?;
            Ok((told, answer))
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

/// The worker's side: reads the start message from `requests`, builds the
/// backend from it by `begin`, then answers each request on `replies` until
/// `requests` closes. Nothing else may be written where `replies` goes, so a
/// backend that prints to stdout needs it elsewhere first.
///
/// # Errors
///
/// A message out of protocol, or a pipe that failed. A backend that `begin`
/// refuses is a reply, which ends the worker, and a call it refuses an answer.
pub fn serve<B: Persist + Overlaps>(
    requests: &mut impl Read,
    replies: &mut impl Write,
    begin: impl FnOnce(&[u8]) -> Result<B, String>,
) -> Result<(), String> {
    let failed = |e: io::Error| format!("the pool's pipe: {e}");
    let Some(hello) = receive(requests).map_err(failed)? else {
        return Ok(());
    };
    let mut out = Message::default();
    let mut backend = match begin(&hello) {
        Ok(backend) => {
            out.word(0);
            send(replies, &out.0).map_err(failed)?;
            backend
        }
        Err(why) => {
            out.word(1);
            out.bytes(why.as_bytes());
            return send(replies, &out.0).map_err(failed);
        }
    };
    while let Some(request) = receive(requests).map_err(failed)? {
        let reply = Words::whole(&request, |words| answer(&mut backend, words))?;
        send(replies, &reply).map_err(failed)?;
    }
    Ok(())
}

/// The reply to one request.
fn answer<B: Persist + Overlaps>(
    backend: &mut B,
    words: &mut Words<'_>,
) -> Result<Vec<u8>, String> {
    let kind = words.word()?;
    backend.state_in(words.bytes()?)?;
    let mut out = Message::default();
    match kind {
        EVALUATE => {
            let geometry = words.floats()?;
            let want = words.want()?;
            let carried = match words.flag()? {
                true => Some(backend.carried_in(words.bytes()?)?),
                false => None,
            };
            let made = backend.evaluate(&geometry, &want, carried.as_ref());
            out.bytes(&backend.state_out());
            out.result(made, |out, (point, carried)| {
                out.point(&point);
                out.bytes(&backend.carried_out(&carried));
            });
        }
        BETWEEN => {
            let a = backend.carried_in(words.bytes()?)?;
            let b = backend.carried_in(words.bytes()?)?;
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

/// A message being written; each of its writers is read by the method of
/// [`Words`] of the same name.
#[derive(Debug, Default)]
pub struct Message(Vec<u8>);

impl Message {
    /// What was written, a [`Pool::start`]'s `hello`.
    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }

    /// A word.
    pub fn word(&mut self, x: u64) {
        self.0.extend(x.to_le_bytes());
    }

    /// A length or an index.
    pub fn count(&mut self, n: usize) {
        self.word(n as u64);
    }

    /// A byte string, after its length.
    pub fn bytes(&mut self, b: &[u8]) {
        self.count(b.len());
        self.0.extend(b);
    }

    /// A yes or no.
    pub fn flag(&mut self, x: bool) {
        self.word(u64::from(x));
    }

    /// Floats, after their count.
    pub fn floats(&mut self, x: &[f64]) {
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
        self.flag(*overlap);
        self.flag(*potential);
        self.flag(*dipoles);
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
            self.flag(g.is_some());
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

    fn result<T>(&mut self, made: Result<T, Error>, write: impl FnOnce(&mut Self, T)) {
        use Error as E;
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
            Err(E::AcrossBlocks { i, j }) => words(&[7, i, j]),
            Err(E::Degenerate { i, j, gap }) => {
                words(&[8, i, j]);
                self.word(gap.to_bits());
            }
        }
    }
}

/// A message being read: the bytes not yet read. Every error says what is
/// wrong with them.
#[derive(Debug)]
pub struct Words<'a>(pub &'a [u8]);

impl<'a> Words<'a> {
    /// `bytes` read by `read` to their end.
    pub fn whole<T>(
        bytes: &'a [u8],
        read: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut words = Self(bytes);
        let made = read(&mut words)?;
        match words.0.len() {
            0 => Ok(made),
            n => Err(format!("{n} bytes past the message")),
        }
    }

    /// The next word.
    pub fn word(&mut self) -> Result<u64, String> {
        let Some((head, rest)) = self.0.split_first_chunk::<8>() else {
            return Err("the bytes end inside a word".to_owned());
        };
        self.0 = rest;
        Ok(u64::from_le_bytes(*head))
    }

    /// A length, no longer than the words left.
    pub fn count(&mut self) -> Result<usize, String> {
        let n = self.word()?;
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= self.0.len() / 8)
            .ok_or_else(|| format!("a length of {n} with {} bytes left", self.0.len()))
    }

    /// Any number that is no length: [`Message::count`]'s, unbounded.
    pub fn index(&mut self) -> Result<usize, String> {
        let n = self.word()?;
        usize::try_from(n).map_err(|_| format!("an index of {n}"))
    }

    /// A yes or no.
    pub fn flag(&mut self) -> Result<bool, String> {
        match self.word()? {
            0 => Ok(false),
            1 => Ok(true),
            n => Err(format!("a flag of {n}")),
        }
    }

    /// A byte string.
    pub fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.word()?;
        let split = usize::try_from(n)
            .ok()
            .and_then(|n| self.0.split_at_checked(n));
        let Some((head, rest)) = split else {
            return Err(format!("{n} bytes wanted with {} left", self.0.len()));
        };
        self.0 = rest;
        Ok(head)
    }

    /// A byte string that is text.
    pub fn string(&mut self) -> Result<String, String> {
        Ok(String::from_utf8_lossy(self.bytes()?).into_owned())
    }

    /// Floats after their count.
    pub fn floats(&mut self) -> Result<Vec<f64>, String> {
        let n = self.count()?;
        self.n_floats(n)
    }

    /// `n` floats, their count known.
    pub fn n_floats(&mut self, n: usize) -> Result<Vec<f64>, String> {
        (0..n).map(|_| self.word().map(f64::from_bits)).collect()
    }

    /// As many of `each` as the count before them says.
    pub fn list<T>(
        &mut self,
        mut each: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        (0..self.count()?).map(|_| each(self)).collect()
    }

    fn rows(&mut self) -> Result<Vec<Vec<f64>>, String> {
        self.list(Self::floats)
    }

    fn matrix(&mut self) -> Result<Option<Vec<Vec<f64>>>, String> {
        Ok(Some(self.rows()?).filter(|m| !m.is_empty()))
    }

    fn want(&mut self) -> Result<Want, String> {
        Ok(Want {
            gradients: self.list(Self::index)?,
            couplings: self.list(|w| Ok((w.index()?, w.index()?)))?,
            overlap: self.flag()?,
            potential: self.flag()?,
            dipoles: self.flag()?,
        })
    }

    fn point(&mut self) -> Result<Point, String> {
        Ok(Point {
            energies: self.floats()?,
            gradients: self.list(|w| w.flag()?.then(|| w.floats()).transpose())?,
            couplings: self.list(|w| Ok((w.index()?, w.index()?, w.floats()?)))?,
            overlap: self.matrix()?,
            potential: self.matrix()?,
            dipoles: Some(self.list(Self::rows)?).filter(|m| !m.is_empty()),
        })
    }

    fn result<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<Result<T, Error>, String> {
        use Error as E;
        Ok(Err(match self.word()? {
            0 => return Ok(Ok(read(self)?)),
            1 => E::Geometry {
                expected: self.index()?,
                got: self.index()?,
            },
            2 => E::State {
                state: self.index()?,
                states: self.index()?,
            },
            3 => E::Pair {
                state: self.index()?,
            },
            4 => E::NoCarried,
            5 => E::NotConverged {
                iterations: self.index()?,
            },
            6 => E::Backend(self.string()?),
            7 => E::AcrossBlocks {
                i: self.index()?,
                j: self.index()?,
            },
            8 => E::Degenerate {
                i: self.index()?,
                j: self.index()?,
                gap: f64::from_bits(self.word()?),
            },
            other => return Err(format!("an answer of kind {other}")),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request's want and an answer, a point with some of its parts absent
    /// or each refusal, read back as they were written; one more byte or one
    /// fewer is refused.
    #[test]
    fn a_want_and_an_answer_cross_as_they_are() {
        use Error as E;
        let want = Want {
            gradients: vec![2, 0],
            couplings: vec![(1, 0), (0, 2)],
            overlap: true,
            potential: false,
            dipoles: true,
        };
        let mut out = Message::default();
        out.want(&want);
        assert_eq!(Words::whole(&out.0, Words::want).unwrap(), want);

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
            Err(E::AcrossBlocks { i: 2, j: 0 }),
            Err(E::Degenerate {
                i: 1,
                j: 0,
                gap: -0.0,
            }),
        ];
        for made in answers {
            let mut out = Message::default();
            out.result(made.clone(), |out, p| out.point(&p));
            let read = |b: &[u8]| Words::whole(b, |w| w.result(Words::point));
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
}
