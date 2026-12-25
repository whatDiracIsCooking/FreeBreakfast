//! `fb_aims`' [`Electronic`] over the SA-CASSCF of [`Pyscf::evaluate`]
//! (README, "The backend").
//!
//! A [`Want`] maps onto one call: the energies always, the asked states'
//! gradients, the asked pairs' couplings and, if asked, the state overlap
//! with the carried point, and the dipoles; nothing unasked is computed. The carried state
//! is [`Converged`], the point's geometry, orbitals and CI vectors as owned
//! arrays, which is also the next call's start. States come back with the
//! signs PySCF gives them: `fb_aims`' `Tbf` aligns them by the overlap.
//! A warm start that stalls at the macro-iteration cap is retried once
//! cold, from the RHF, the overlap still taken against the carried point
//! ([`SaCasscf::retries`], README, "Spawning on ethylene").
//!
//! [`Overlaps::between`] is the overlap of orbitals that follow the nuclei,
//! and needs [`Settings::frame`] set to [`Frame::Follow`], so that the
//! couplings the TBFs store are its derivative (README, "Orbitals that
//! follow the nuclei").

use fb_aims::electronic::{self, Electronic, Overlaps, Persist, Point, Want};

use crate::{Converged, Error, Frame, Matrix, Overlap, Problem, Pyscf, Settings};

/// The system and every setting, the trait's backend: one SA-CASSCF call
/// per [`Electronic::evaluate`].
pub struct SaCasscf {
    pyscf: Pyscf,
    problem: Problem,
    settings: Settings,
    iterations: Option<usize>,
    retries: usize,
    between: Option<Overlap>,
}

impl SaCasscf {
    /// The backend of `problem` (atoms, basis, active space, states) at
    /// `settings` (the solvers' tolerances and PySCF's threads), through
    /// `pyscf`.
    pub fn new(pyscf: Pyscf, problem: Problem, settings: Settings) -> Self {
        Self {
            pyscf,
            problem,
            settings,
            iterations: None,
            retries: 0,
            between: None,
        }
    }

    /// The warm starts that stalled at the macro-iteration cap and were
    /// retried cold, so far (a retry that fails too is the call's
    /// `NotConverged`).
    pub fn retries(&self) -> usize {
        self.retries
    }

    /// The frame of its couplings and overlaps: the settings', or a restored
    /// checkpoint's ([`Persist::state_in`]).
    pub fn frame(&self) -> Frame {
        self.settings.frame
    }

    /// The interpreter it calls, and so its [`Pyscf::calls`].
    pub fn pyscf(&self) -> &Pyscf {
        &self.pyscf
    }

    /// The system it evaluates.
    pub fn problem(&self) -> &Problem {
        &self.problem
    }

    /// The CASSCF macro iterations of the last [`Electronic::evaluate`] that
    /// reached PySCF and returned a point (`None` before the first): the
    /// trait's [`Point`] does not carry them.
    pub fn iterations(&self) -> Option<usize> {
        self.iterations
    }

    /// The last [`Overlaps::between`] with its singular values, which the
    /// trait's matrix does not carry (`None` before the first).
    pub fn last_between(&self) -> Option<&Overlap> {
        self.between.as_ref()
    }
}

impl From<Error> for electronic::Error {
    fn from(e: Error) -> Self {
        match e {
            Error::NotConverged { iterations } => electronic::Error::NotConverged { iterations },
            Error::Python(what) | Error::Input(what) | Error::Worker(what) => {
                electronic::Error::Backend(what)
            }
        }
    }
}

/// With `carried`, the CASSCF starts from its orbitals and CI vectors
/// ([`Pyscf::evaluate`]'s `start`), whether or not the overlap is wanted;
/// without it, from the RHF. A warm start that stops at the cap
/// (`NotConverged`) is made again from the RHF, counted in
/// [`SaCasscf::retries`].
impl Electronic for SaCasscf {
    type Carried = Converged;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Converged>,
    ) -> Result<(Point, Converged), electronic::Error> {
        let states = self.problem.nstates;
        let expected = 3 * self.problem.symbols.len();
        if geometry.len() != expected {
            return Err(electronic::Error::Geometry {
                expected,
                got: geometry.len(),
            });
        }
        let pairs = want.couplings.iter().flat_map(|&(i, j)| [i, j]);
        if let Some(state) = want
            .gradients
            .iter()
            .copied()
            .chain(pairs)
            .find(|&s| s >= states)
        {
            return Err(electronic::Error::State { state, states });
        }
        if let Some(&(state, _)) = want.couplings.iter().find(|(i, j)| i == j) {
            return Err(electronic::Error::Pair { state });
        }
        if want.overlap && carried.is_none() {
            return Err(electronic::Error::NoCarried);
        }
        let call = crate::Want {
            gradients: want.gradients.clone(),
            couplings: want.couplings.clone(),
            overlap: carried.filter(|_| want.overlap),
        };
        let (problem, settings) = (&self.problem, &self.settings);
        let made = match self
            .pyscf
            .evaluate(problem, settings, geometry, &call, carried)
        {
            Err(Error::NotConverged { .. }) if carried.is_some() => {
                self.retries += 1;
                self.pyscf
                    .evaluate(problem, settings, geometry, &call, None)?
            }
            made => made?,
        };
        self.iterations = Some(made.iterations);
        let mut gradients = vec![None; states];
        for (state, gradient) in made.gradients {
            gradients[state] = Some(gradient);
        }
        let overlap = made.overlap.map(|o| rows(&o.states));
        // In the signs of this point's own CI vectors, as the couplings and the
        // overlap are: `fb_aims` aligns all three by that overlap, once.
        let dipoles = if want.dipoles {
            let stack = self.pyscf.dipoles(problem, &made.converged)?;
            Some(stack.iter().map(rows).collect())
        } else {
            None
        };
        let point = Point {
            energies: made.energies,
            gradients,
            couplings: made.couplings,
            overlap,
            potential: None,
            dipoles,
        };
        Ok((point, made.converged))
    }
}

pub(crate) fn rows(m: &Matrix) -> Vec<Vec<f64>> {
    m.data.chunks_exact(m.cols).map(<[f64]>::to_vec).collect()
}

/// The overlap as it is: not orthogonal, by what each point's N states have
/// outside the other's ([`Overlap::singular`]). In any frame but
/// [`Frame::Follow`] it is refused, since the couplings of that frame's
/// points are another overlap's derivative.
impl Overlaps for SaCasscf {
    fn between(
        &mut self,
        a: &Converged,
        b: &Converged,
    ) -> Result<Vec<Vec<f64>>, electronic::Error> {
        if self.settings.frame != Frame::Follow {
            return Err(electronic::Error::Backend(
                "the overlap of two points needs Settings::frame = Frame::Follow, \
                 the frame whose couplings are its derivative"
                    .to_owned(),
            ));
        }
        let made = self.pyscf.between(&self.problem, Frame::Follow, a, b)?;
        let states = rows(&made.states);
        self.between = Some(made);
        Ok(states)
    }
}

/// [`Converged`] as little-endian words: the geometry's length and values,
/// the MO matrix's rows, columns and values, the CI vectors' count, and
/// each one's rows, columns and values; every float as its bits. The
/// backend's own state is [`SaCasscf::retries`], one word, so that a
/// resumed run's count continues ([`Pyscf::calls`] is a diagnostic no call
/// reads), and a byte for [`Settings::frame`], so that a resumed run's
/// couplings and overlaps are the stopped one's whatever its settings say;
/// a state of the word alone was written before the frame, in
/// [`Frame::Space`]. A byte of 1 is [`Frame::Follow`] with the orbitals' axes
/// left in the laboratory (before #6836), which no longer exists: refused.
/// `crate::pool` writes and reads the same bytes.
impl Persist for SaCasscf {
    fn state_out(&self) -> Vec<u8> {
        state_bytes(self.retries, self.settings.frame)
    }

    fn state_in(&mut self, bytes: &[u8]) -> Result<(), String> {
        (self.retries, self.settings.frame) = read_state(bytes)?;
        Ok(())
    }

    fn carried_out(&self, carried: &Converged) -> Vec<u8> {
        carried.bytes()
    }

    fn carried_in(&self, bytes: &[u8]) -> Result<Converged, String> {
        Converged::read(bytes)
    }
}

/// [`Persist::state_out`]'s bytes.
pub(crate) fn state_bytes(retries: usize, frame: Frame) -> Vec<u8> {
    let mut out = (retries as u64).to_le_bytes().to_vec();
    out.push(match frame {
        Frame::Space => 0,
        Frame::Follow => 2,
    });
    out
}

/// The retries and the frame [`state_bytes`] wrote.
pub(crate) fn read_state(bytes: &[u8]) -> Result<(usize, Frame), String> {
    let refused = || format!("{} bytes of state, not 8 or 9", bytes.len());
    let (&word, rest) = bytes.split_first_chunk::<8>().ok_or_else(refused)?;
    let frame = match rest {
        [] | [0] => Frame::Space,
        [2] => Frame::Follow,
        [1] => {
            return Err("a run whose followed orbitals kept the laboratory's axes \
                        (before #6836), not this frame's"
                .to_owned());
        }
        [other] => return Err(format!("a frame of {other}, not 0 or 2")),
        _ => return Err(refused()),
    };
    Ok((u64::from_le_bytes(word) as usize, frame))
}

impl Converged {
    /// [`Persist::carried_out`]'s bytes.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        fn matrix(words: &mut Vec<u64>, m: &Matrix) {
            words.extend([m.rows as u64, m.cols as u64]);
            words.extend(m.data.iter().map(|x| x.to_bits()));
        }
        let mut words = vec![self.geometry.len() as u64];
        words.extend(self.geometry.iter().map(|x| x.to_bits()));
        matrix(&mut words, &self.mo);
        words.push(self.ci.len() as u64);
        for c in &self.ci {
            matrix(&mut words, c);
        }
        words.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    /// The point [`Converged::bytes`] wrote.
    pub(crate) fn read(bytes: &[u8]) -> Result<Self, String> {
        let mut words = Words(bytes);
        let n = words.count()?;
        let geometry = words.floats(n)?;
        let mo = words.matrix()?;
        let count = words.count()?;
        let ci = (0..count)
            .map(|_| words.matrix())
            .collect::<Result<Vec<_>, _>>()?;
        if !words.0.is_empty() {
            return Err(format!("{} bytes past the carried point", words.0.len()));
        }
        Ok(Converged { geometry, mo, ci })
    }
}

/// [`Converged::read`]'s reader, and `crate::pool`'s: the bytes not yet read.
pub(crate) struct Words<'a>(pub(crate) &'a [u8]);

impl Words<'_> {
    pub(crate) fn word(&mut self) -> Result<u64, String> {
        let Some((head, rest)) = self.0.split_first_chunk::<8>() else {
            return Err("the bytes end inside a word".to_owned());
        };
        self.0 = rest;
        Ok(u64::from_le_bytes(*head))
    }

    /// A length, no longer than the words left.
    pub(crate) fn count(&mut self) -> Result<usize, String> {
        let n = self.word()?;
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= self.0.len() / 8)
            .ok_or_else(|| format!("a length of {n} with {} bytes left", self.0.len()))
    }

    pub(crate) fn floats(&mut self, n: usize) -> Result<Vec<f64>, String> {
        (0..n).map(|_| self.word().map(f64::from_bits)).collect()
    }

    fn matrix(&mut self) -> Result<Matrix, String> {
        let rows = self.count()?;
        let cols = self.count()?;
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| format!("a {rows} × {cols} matrix"))?;
        Ok(Matrix {
            rows,
            cols,
            data: self.floats(n)?,
        })
    }
}
