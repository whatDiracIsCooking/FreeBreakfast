//! The backend over worker processes, `[system] workers` (README, "Worker
//! processes").
//!
//! PySCF calls are made one at a time in a process, so evaluations that do
//! not wait for each other need processes of their own. The processes, the
//! hand-out of a batch and the messages are [`fb_aims::pool`]'s; here is what
//! PySCF adds. [`Pool`] starts copies of the binary as `aims worker`
//! ([`serve`]), each with its own interpreter and [`SaCasscf`], and tells
//! each the [`Problem`] and the [`Settings`]. A request carries the frame, a
//! reply the cold retries its call took.
//!
//! [`Backend`] is what a run holds: [`SaCasscf`] in this process for one
//! worker, the pool for more.

use std::fs::File;
use std::io;
use std::os::fd::AsFd;
use std::path::Path;
use std::process::Command;
use std::thread;

use fb_aims::electronic::{self, Electronic, Overlaps, Persist, Point, Request, Want};
use fb_aims::pool::{self, Message, Words};
use pyo3::prelude::*;

use crate::electronic::{SaCasscf, read_state, state_bytes};
use crate::{Carry, Converged, Error, Frame, Problem, Pyscf, Settings};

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
            Self::Pool(p) => p.0.desk.retries,
        }
    }

    /// The frame of its couplings and overlaps ([`SaCasscf::frame`]).
    pub fn frame(&self) -> Frame {
        match self {
            Self::Here(s) => s.frame(),
            Self::Pool(p) => p.0.desk.frame,
        }
    }
}

impl Electronic for Backend {
    type Carried = Converged;

    fn evaluate(&mut self, geometry: &[f64], want: &Want, carried: Option<&Converged>) -> Answer {
        match self {
            Self::Here(s) => s.evaluate(geometry, want, carried),
            Self::Pool(p) => p.0.evaluate(geometry, want, carried),
        }
    }

    fn evaluate_batch(&mut self, requests: &[Request<'_, Converged>]) -> Vec<Answer> {
        match self {
            Self::Here(s) => s.evaluate_batch(requests),
            Self::Pool(p) => p.0.evaluate_batch(requests),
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
            Self::Pool(p) => p.0.between(a, b),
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
            Self::Pool(p) => {
                let desk = &mut p.0.desk;
                (desk.retries, desk.frame) = read_state(bytes)?;
                Ok(())
            }
        }
    }
}

/// `k` worker processes, each with its own PySCF.
pub struct Pool(pool::Pool<Desk>);

/// The run's side of [`SaCasscf`]: the frame every request is answered in,
/// and the cold retries so far.
struct Desk {
    frame: Frame,
    retries: usize,
}

/// A reply tells the cold retries its call took.
impl pool::Desk for Desk {
    type Carried = Converged;
    type Told = usize;

    fn carried_out(&self, carried: &Converged) -> Vec<u8> {
        carried.bytes()
    }

    fn carried_in(&self, bytes: &[u8]) -> Result<Converged, String> {
        Converged::read(bytes)
    }

    fn state(&self) -> Vec<u8> {
        state_bytes(0, self.frame)
    }

    fn told(&self, state: &[u8]) -> Result<usize, String> {
        read_state(state).map(|(retries, _)| retries)
    }

    fn keep(&mut self, retries: usize) {
        self.retries += retries;
    }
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
        let desk = Desk {
            frame: settings.frame,
            retries: 0,
        };
        let command = |_| {
            let mut command = Command::new(exe);
            command
                .arg("worker")
                .env("OMP_NUM_THREADS", settings.threads.to_string());
            command
        };
        let hello = hello_out(problem, &settings);
        pool::Pool::start(desk, workers, command, &hello)
            .map(Self)
            .map_err(Error::Worker)
    }
}

/// The worker's side, `aims worker`: [`fb_aims::pool::serve`] over stdin and
/// stdout, with the problem and the settings the pool sent. Whatever PySCF
/// prints goes to stderr.
///
/// # Errors
///
/// A message out of protocol, or a pipe that failed; a call PySCF refuses is
/// an answer.
pub fn serve() -> Result<(), String> {
    let stdout = io::stdout()
        .as_fd()
        .try_clone_to_owned()
        .map_err(|e| format!("stdout: {e}"))?;
    pool::serve(&mut io::stdin().lock(), &mut File::from(stdout), |hello| {
        let (problem, settings) = Words::whole(hello, hello_in)?;
        Python::attach(|py| py.import("os")?.call_method1("dup2", (2, 1)).map(drop))
            .map_err(|e| Error::Python(format!("stdout: {e}")))
            .and_then(|()| Pyscf::new())
            .map(|pyscf| SaCasscf::new(pyscf, problem, settings))
            .map_err(|e| e.to_string())
    })
}

/// A worker's first message.
fn hello_out(problem: &Problem, settings: &Settings) -> Vec<u8> {
    let Problem {
        symbols,
        basis,
        charge,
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
    let mut out = Message::default();
    out.count(symbols.len());
    symbols.iter().for_each(|s| out.bytes(s.as_bytes()));
    out.bytes(basis.as_bytes());
    out.word(i64::from(*charge) as u64);
    for n in [ncas, nelecas, two_s, nstates] {
        out.count(*n);
    }
    out.flag(*carry == Carry::Overlap);
    out.flag(*frame == Frame::Follow);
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
    out.into_bytes()
}

fn hello_in(words: &mut Words<'_>) -> Result<(Problem, Settings), String> {
    let problem = Problem {
        symbols: words.list(Words::string)?,
        basis: words.string()?,
        charge: i32::try_from(words.word()? as i64).map_err(|e| format!("a charge: {e}"))?,
        ncas: words.index()?,
        nelecas: words.index()?,
        two_s: words.index()?,
        nstates: words.index()?,
    };
    let float = |words: &mut Words<'_>| words.word().map(f64::from_bits);
    let settings = Settings {
        carry: if words.flag()? {
            Carry::Overlap
        } else {
            Carry::Follow
        },
        frame: if words.flag()? {
            Frame::Follow
        } else {
            Frame::Space
        },
        threads: words.index()?,
        ah_max_cycle: words.index()?,
        max_cycle_macro: words.index()?,
        polish_max_cycle: words.index()?,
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
            charge: -2,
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
        let (p, s) = Words::whole(&sent, hello_in).unwrap();
        assert_eq!(format!("{p:?}"), format!("{problem:?}"));
        assert_eq!(format!("{s:?}"), format!("{settings:?}"));
        assert!(Words::whole(&sent[..sent.len() - 1], hello_in).is_err());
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
