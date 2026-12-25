//! A run's checkpoint (#5188): the file format and its two generations.
//!
//! The format is plain text, self-describing and hand-written (no
//! dependency): a header line `fb-aims-checkpoint 1`, then the body, a
//! sequence of whitespace-separated tokens in which every field is preceded
//! by its name, and a trailer line `end <bytes>` giving the body's length.
//! A list is its length then its items, an option `-` or `+` and the item, a
//! map its length then its pairs sorted by key, a float Rust's `{:e}` (the
//! shortest text that reads back to the same bits, `inf` included), and the
//! backend's bytes ([`crate::electronic::Persist`]) a token `x` followed by
//! their hex. A file whose trailer is missing or whose length disagrees is
//! refused as truncated before any field is read; a field out of place is
//! refused naming the field.
//!
//! A checkpoint is written to `checkpoint.tmp`, synced, and renamed over
//! `checkpoint`, the one it replaces renamed to `checkpoint.previous` first:
//! the latest and the previous generation are kept, and a reader that
//! refuses the latest falls back to the previous ([`crate::run::resume`]).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::hash::Hash;
use std::io::Write;
use std::path::{Path, PathBuf};

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::basis::{
    self, Basis, Coupling, Elements, Matrix, Pieces, Projection, Propagator, Quad, Record,
};
use crate::electronic::Point;
use crate::field::{Envelope, Light, Pulse};
use crate::gaussian::Gaussian;
use crate::refine::{Refine, Rejections, Trigger};
use crate::run::{Prune, Removed};
use crate::selection::{Selected, Selection};
use crate::spawn::{Back, Beside, Direction, Refusal, Spawn, Spawning, Tested};
use crate::trajectory::{Flip, Tbf};

/// The latest generation's file name in a run's directory.
pub const LATEST: &str = "checkpoint";
/// The previous generation's.
pub const PREVIOUS: &str = "checkpoint.previous";
const TEMPORARY: &str = "checkpoint.tmp";
const HEADER: &str = "fb-aims-checkpoint 1\n";

/// A checkpoint or an output file that could not be written or was refused.
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    /// The file.
    pub path: PathBuf,
    /// Why.
    pub reason: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path.display(), self.reason)
    }
}

impl std::error::Error for Error {}

impl Error {
    pub(crate) fn at(path: &Path, reason: impl fmt::Display) -> Self {
        Error {
            path: path.to_path_buf(),
            reason: reason.to_string(),
        }
    }
}

/// Writes `body` as the latest generation in `dir`, keeping the one it replaces.
pub(crate) fn save(dir: &Path, body: &str) -> Result<(), Error> {
    let tmp = dir.join(TEMPORARY);
    let latest = dir.join(LATEST);
    let text = format!("{HEADER}{body}\nend {}\n", body.len() + 1);
    let mut f = fs::File::create(&tmp).map_err(|e| Error::at(&tmp, e))?;
    f.write_all(text.as_bytes())
        .and_then(|()| f.sync_all())
        .map_err(|e| Error::at(&tmp, e))?;
    if latest.exists() {
        let previous = dir.join(PREVIOUS);
        fs::rename(&latest, &previous).map_err(|e| Error::at(&previous, e))?;
    }
    fs::rename(&tmp, &latest).map_err(|e| Error::at(&latest, e))
}

/// The body of the checkpoint at `path`, refused if it is not one or is truncated.
pub(crate) fn body(path: &Path) -> Result<String, Error> {
    let text = fs::read_to_string(path).map_err(|e| Error::at(path, e))?;
    let rest = text
        .strip_prefix(HEADER)
        .ok_or_else(|| Error::at(path, "not an fb-aims checkpoint (no header)"))?;
    let truncated = || Error::at(path, "truncated: no trailer giving the body's length");
    let body_end = rest
        .strip_suffix('\n')
        .and_then(|r| r.rfind("\nend ").map(|i| (r, i)))
        .ok_or_else(truncated)?;
    let (r, i) = body_end;
    let length: usize = r[i + 5..].parse().map_err(|_| truncated())?;
    if length != i + 1 {
        return Err(Error::at(
            path,
            format!(
                "truncated: the trailer gives {length} bytes, the body has {}",
                i + 1
            ),
        ));
    }
    Ok(r[..i].to_string())
}

/// The token stream a checkpoint's body is written to; `C` the backend's
/// carried state, written by `carried`.
pub(crate) struct Writer<'a, C> {
    text: String,
    carried: &'a dyn Fn(&C) -> Vec<u8>,
}

impl<'a, C> Writer<'a, C> {
    pub(crate) fn new(carried: &'a dyn Fn(&C) -> Vec<u8>) -> Self {
        Writer {
            text: String::new(),
            carried,
        }
    }

    /// The body written so far.
    pub(crate) fn finish(self) -> String {
        self.text
    }

    pub(crate) fn token(&mut self, t: &str) {
        if !self.text.is_empty() && !self.text.ends_with('\n') {
            self.text.push(' ');
        }
        self.text.push_str(t);
    }

    /// `name` on a new line.
    pub(crate) fn name(&mut self, name: &str) {
        if !self.text.is_empty() {
            self.text.push('\n');
        }
        self.text.push_str(name);
    }

    /// `name` on a new line, then `value`.
    pub(crate) fn field<T: Field<C>>(&mut self, name: &str, value: &T) {
        self.name(name);
        value.put(self);
    }

    pub(crate) fn bytes(&mut self, b: &[u8]) {
        let mut t = String::with_capacity(1 + 2 * b.len());
        t.push('x');
        for x in b {
            t.push_str(&format!("{x:02x}"));
        }
        self.token(&t);
    }

    pub(crate) fn carried(&mut self, c: &C) {
        let b = (self.carried)(c);
        self.bytes(&b);
    }
}

/// The token stream a checkpoint's body is read from.
pub(crate) struct Reader<'a, C> {
    tokens: std::str::SplitWhitespace<'a>,
    carried: &'a dyn Fn(&[u8]) -> Result<C, String>,
    /// The field being read, for the refusal.
    at: &'static str,
}

impl<'a, C> Reader<'a, C> {
    pub(crate) fn new(body: &'a str, carried: &'a dyn Fn(&[u8]) -> Result<C, String>) -> Self {
        Reader {
            tokens: body.split_whitespace(),
            carried,
            at: "the header",
        }
    }

    pub(crate) fn token(&mut self) -> Result<&'a str, String> {
        self.tokens
            .next()
            .ok_or_else(|| format!("ends inside {}", self.at))
    }

    /// The field `name`'s value.
    pub(crate) fn field<T: Field<C>>(&mut self, name: &'static str) -> Result<T, String> {
        self.name(name)?;
        T::get(self).map_err(|e| format!("in {name}: {e}"))
    }

    /// The label `name`, alone.
    pub(crate) fn name(&mut self, name: &'static str) -> Result<(), String> {
        let t = self.token()?;
        if t != name {
            return Err(format!(
                "expected the field {name} after {}, found {t:?}",
                self.at
            ));
        }
        self.at = name;
        Ok(())
    }

    /// The field `name`'s value if it is the next one: `None` for a
    /// checkpoint written before the field was.
    pub(crate) fn optional<T: Field<C>>(
        &mut self,
        name: &'static str,
    ) -> Result<Option<T>, String> {
        if self.tokens.clone().next() == Some(name) {
            self.field(name).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Refuses anything after the last field.
    pub(crate) fn end(&mut self) -> Result<(), String> {
        match self.tokens.next() {
            None => Ok(()),
            Some(t) => Err(format!("text after the last field: {t:?}")),
        }
    }

    pub(crate) fn parse<T: std::str::FromStr>(&mut self) -> Result<T, String> {
        let t = self.token()?;
        t.parse().map_err(|_| format!("bad value {t:?}"))
    }

    pub(crate) fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let t = self.token()?;
        let hex = t
            .strip_prefix('x')
            .filter(|h| h.len() % 2 == 0 && h.is_ascii())
            .ok_or_else(|| format!("bad bytes {t:?}"))?;
        (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16))
            .collect::<Result<_, _>>()
            .map_err(|_| format!("bad bytes {t:?}"))
    }

    pub(crate) fn carried(&mut self) -> Result<C, String> {
        let b = self.bytes()?;
        (self.carried)(&b)
    }
}

/// A value a checkpoint holds.
pub(crate) trait Field<C>: Sized {
    fn put(&self, w: &mut Writer<'_, C>);
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String>;
}

impl<C> Field<C> for f64 {
    fn put(&self, w: &mut Writer<'_, C>) {
        w.token(&format!("{self:e}"));
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        r.parse()
    }
}

macro_rules! parsed {
    ($($t:ty),*) => {$(
        impl<C> Field<C> for $t {
            fn put(&self, w: &mut Writer<'_, C>) {
                w.token(&self.to_string());
            }
            fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
                r.parse()
            }
        }
    )*};
}
parsed!(usize, u64, bool);

impl<C> Field<C> for Complex64 {
    fn put(&self, w: &mut Writer<'_, C>) {
        self.re.put(w);
        self.im.put(w);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok(Complex64::new(f64::get(r)?, f64::get(r)?))
    }
}

impl<C, T: Field<C>> Field<C> for Vec<T> {
    fn put(&self, w: &mut Writer<'_, C>) {
        self.len().put(w);
        for x in self {
            x.put(w);
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        let n: usize = r.parse()?;
        (0..n).map(|_| T::get(r)).collect()
    }
}

impl<C, T: Field<C>> Field<C> for Option<T> {
    fn put(&self, w: &mut Writer<'_, C>) {
        match self {
            None => w.token("-"),
            Some(x) => {
                w.token("+");
                x.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        match r.token()? {
            "-" => Ok(None),
            "+" => Ok(Some(T::get(r)?)),
            t => Err(format!("expected - or +, found {t:?}")),
        }
    }
}

impl<C, A: Field<C>, B: Field<C>> Field<C> for (A, B) {
    fn put(&self, w: &mut Writer<'_, C>) {
        self.0.put(w);
        self.1.put(w);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok((A::get(r)?, B::get(r)?))
    }
}

impl<C, A: Field<C>, B: Field<C>, D: Field<C>> Field<C> for (A, B, D) {
    fn put(&self, w: &mut Writer<'_, C>) {
        self.0.put(w);
        self.1.put(w);
        self.2.put(w);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok((A::get(r)?, B::get(r)?, D::get(r)?))
    }
}

impl<C, A: Field<C>, B: Field<C>, D: Field<C>, E: Field<C>> Field<C> for (A, B, D, E) {
    fn put(&self, w: &mut Writer<'_, C>) {
        self.0.put(w);
        self.1.put(w);
        self.2.put(w);
        self.3.put(w);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok((A::get(r)?, B::get(r)?, D::get(r)?, E::get(r)?))
    }
}

impl<C, K: Field<C> + Ord + Hash, V: Field<C>> Field<C> for HashMap<K, V> {
    fn put(&self, w: &mut Writer<'_, C>) {
        let mut entries: Vec<_> = self.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        entries.len().put(w);
        for (k, v) in entries {
            k.put(w);
            v.put(w);
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        let n: usize = r.parse()?;
        (0..n).map(|_| Ok((K::get(r)?, V::get(r)?))).collect()
    }
}

impl<C, K: Field<C> + Ord + Hash> Field<C> for HashSet<K> {
    fn put(&self, w: &mut Writer<'_, C>) {
        let mut keys: Vec<_> = self.iter().collect();
        keys.sort();
        keys.len().put(w);
        for k in keys {
            k.put(w);
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        let n: usize = r.parse()?;
        (0..n).map(|_| K::get(r)).collect()
    }
}

/// An enum without data written as its variant's name.
macro_rules! named {
    ($t:ty { $($v:ident),* }) => {
        impl<C> Field<C> for $t {
            fn put(&self, w: &mut Writer<'_, C>) {
                w.token(match self { $(<$t>::$v => stringify!($v)),* });
            }
            fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
                match r.token()? {
                    $(stringify!($v) => Ok(<$t>::$v),)*
                    t => Err(format!("unknown {} {t:?}", stringify!($t))),
                }
            }
        }
    };
}
named!(Coupling {
    Vector,
    Overlap,
    Crude
});
named!(Trigger {
    NotConverged,
    Overlap,
    Energy,
    Coupling,
    Norm
});
named!(Tested { Spawn, Entry, Path });
named!(Flip { Refuse, Follow });
named!(Direction {
    Coupling,
    GradientDifference,
    Momentum
});

impl<C> Field<C> for Elements {
    fn put(&self, w: &mut Writer<'_, C>) {
        match self {
            Elements::Centroid => w.token("Centroid"),
            Elements::Centres => w.token("Centres"),
            Elements::Quadrature(n) => {
                w.token("Quadrature");
                n.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        match r.token()? {
            "Centroid" => Ok(Elements::Centroid),
            "Centres" => Ok(Elements::Centres),
            "Quadrature" => Ok(Elements::Quadrature(r.parse()?)),
            t => Err(format!("unknown Elements {t:?}")),
        }
    }
}

impl<C> Field<C> for Propagator {
    fn put(&self, w: &mut Writer<'_, C>) {
        match self {
            Propagator::Midpoint => w.token("Midpoint"),
            Propagator::Orthonormal { cut } => {
                w.token("Orthonormal");
                cut.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        match r.token()? {
            "Midpoint" => Ok(Propagator::Midpoint),
            "Orthonormal" => Ok(Propagator::Orthonormal { cut: r.parse()? }),
            t => Err(format!("unknown Propagator {t:?}")),
        }
    }
}

impl<C> Field<C> for Refusal {
    fn put(&self, w: &mut Writer<'_, C>) {
        match self {
            Refusal::Frustrated => w.token("Frustrated"),
            Refusal::Overlapped(s) => {
                w.token("Overlapped");
                s.put(w);
            }
            Refusal::Capped(n) => {
                w.token("Capped");
                n.put(w);
            }
            Refusal::AtEntry(s) => {
                w.token("AtEntry");
                s.put(w);
            }
            Refusal::OnPath(s) => {
                w.token("OnPath");
                s.put(w);
            }
            Refusal::Apart(s) => {
                w.token("Apart");
                s.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        match r.token()? {
            "Frustrated" => Ok(Refusal::Frustrated),
            "Overlapped" => Ok(Refusal::Overlapped(f64::get(r)?)),
            "Capped" => Ok(Refusal::Capped(usize::get(r)?)),
            "AtEntry" => Ok(Refusal::AtEntry(f64::get(r)?)),
            "OnPath" => Ok(Refusal::OnPath(f64::get(r)?)),
            "Apart" => Ok(Refusal::Apart(f64::get(r)?)),
            t => Err(format!("unknown Refusal {t:?}")),
        }
    }
}

impl<C> Field<C> for Envelope {
    fn put(&self, w: &mut Writer<'_, C>) {
        match self {
            Envelope::Constant => w.token("Constant"),
            Envelope::SinSquared { duration } => {
                w.token("SinSquared");
                duration.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        match r.token()? {
            "Constant" => Ok(Envelope::Constant),
            "SinSquared" => Ok(Envelope::SinSquared {
                duration: r.parse()?,
            }),
            t => Err(format!("unknown Envelope {t:?}")),
        }
    }
}

/// The three components of a vector.
impl<C> Field<C> for [f64; 3] {
    fn put(&self, w: &mut Writer<'_, C>) {
        self.iter().for_each(|x| x.put(w));
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok([r.parse()?, r.parse()?, r.parse()?])
    }
}

/// A struct written as its fields, each by name; those after a `;` are
/// options a checkpoint written before them does not have.
macro_rules! fields {
    ($t:ty { $($f:ident),* $(; $($o:ident),*)? }) => {
        impl<C> Field<C> for $t {
            fn put(&self, w: &mut Writer<'_, C>) {
                $(w.field(stringify!($f), &self.$f);)*
                $($(w.field(stringify!($o), &self.$o);)*)?
            }
            fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
                Ok(Self {
                    $($f: r.field(stringify!($f))?,)*
                    $($($o: r.optional(stringify!($o))?.flatten(),)*)?
                })
            }
        }
    };
}
fields!(Gaussian {
    centre,
    momentum,
    phase,
    width
});
fields!(Point {
    energies,
    gradients,
    couplings,
    overlap;
    potential,
    dipoles
});
fields!(Spawning {
    threshold,
    direction,
    back_propagation,
    repeated,
    cap,
    span,
    tested,
    parent_floor;
    potential_threshold,
    beside,
    overlap_cap,
    repeats
});
fields!(Beside { each_side, overlap });
fields!(Back {
    steps,
    energy_excursion,
    verlet_bar
});
fields!(Spawn {
    time,
    joined,
    parent,
    child,
    state,
    energy_error,
    back,
    decoherence;
    beside
});
fields!(Record {
    largest_coupling,
    smallest_eigenvalue,
    fallbacks,
    unsigned,
    screened
});
fields!(Matrix { n, data });
fields!(Projection { directions, norm });
fields!(Refine {
    levels,
    energy,
    least,
    coupling
});
fields!(Prune { population, time });
fields!(Removed {
    time,
    kept,
    dropped,
    norm
});

fields!(Pulse {
    amplitude,
    envelope,
    omega,
    centre,
    phase
});
fields!(Light {
    pulse,
    polarisation,
    time
});
fields!(Selected {
    time,
    kept,
    dropped,
    probability,
    separated
});

impl<C> Field<C> for Selection {
    fn put(&self, w: &mut Writer<'_, C>) {
        let (tag, epsilon, seed, stream) = match self {
            Selection::Energy {
                epsilon,
                seed,
                stream,
            } => ("Energy", epsilon, seed, stream),
            Selection::Decoherence {
                epsilon,
                seed,
                stream,
            } => ("Decoherence", epsilon, seed, stream),
        };
        w.token(tag);
        w.field("epsilon", epsilon);
        w.field("seed", seed);
        w.field("stream", stream);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        match r.token()? {
            "Energy" => Ok(Selection::Energy {
                epsilon: r.field("epsilon")?,
                seed: r.field("seed")?,
                stream: r.field("stream")?,
            }),
            "Decoherence" => Ok(Selection::Decoherence {
                epsilon: r.field("epsilon")?,
                seed: r.field("seed")?,
                stream: r.field("stream")?,
            }),
            t => Err(format!("unknown Selection {t:?}")),
        }
    }
}

/// The generator as its 32-byte seed (four little-endian words), its stream
/// and its word position (high and low words).
impl<C> Field<C> for ChaCha8Rng {
    fn put(&self, w: &mut Writer<'_, C>) {
        let seed: Vec<u64> = self
            .get_seed()
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let word = self.get_word_pos();
        w.field("seed", &seed);
        w.field("stream", &self.get_stream());
        w.field("word", &((word >> 64) as u64, word as u64));
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        let words: Vec<u64> = r.field("seed")?;
        if words.len() != 4 {
            return Err(format!("a seed of {} words, not 4", words.len()));
        }
        let mut seed = [0u8; 32];
        for (b, x) in seed.chunks_exact_mut(8).zip(&words) {
            b.copy_from_slice(&x.to_le_bytes());
        }
        let mut rng = ChaCha8Rng::from_seed(seed);
        rng.set_stream(r.field("stream")?);
        let (high, low): (u64, u64) = r.field("word")?;
        rng.set_word_pos((u128::from(high) << 64) | u128::from(low));
        Ok(rng)
    }
}

/// [`fields`] of a struct some of whose fields are the backend's `C`. Those
/// after a `;` are their defaults where a checkpoint has none, those after a `|`
/// always: what is made again from the rest.
macro_rules! carrying {
    ($t:ident { $($f:ident),* $(; $($o:ident),*)? $(| $($k:ident),*)? }) => {
        impl<C> Field<C> for $t<C> {
            fn put(&self, w: &mut Writer<'_, C>) {
                $(w.field(stringify!($f), &self.$f);)*
                $($(w.field(stringify!($o), &self.$o);)*)?
            }
            fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
                Ok($t {
                    $($f: r.field(stringify!($f))?,)*
                    $($($o: r.optional(stringify!($o))?.unwrap_or_default(),)*)?
                    $($($k: Default::default(),)*)?
                })
            }
        }
    };
}

/// One value of the backend's carried state.
pub(crate) struct Carried<C>(pub(crate) C);

impl<C> Field<C> for Carried<C> {
    fn put(&self, w: &mut Writer<'_, C>) {
        w.carried(&self.0);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        r.carried().map(Carried)
    }
}

/// `Vec<C>` through [`Carried`].
fn put_all<C>(w: &mut Writer<'_, C>, name: &str, all: &[C]) {
    w.field(name, &all.len());
    for c in all {
        w.carried(c);
    }
}

fn get_all<C>(r: &mut Reader<'_, C>, name: &'static str) -> Result<Vec<C>, String> {
    let n: usize = r.field(name)?;
    (0..n).map(|_| r.carried()).collect()
}

impl<C> Field<C> for basis::Path<C> {
    fn put(&self, w: &mut Writer<'_, C>) {
        w.field("counts", &self.counts);
        put_all(w, "carried", &self.carried);
        w.field("signs", &self.signs);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok(basis::Path {
            counts: r.field("counts")?,
            carried: get_all(r, "carried")?,
            signs: r.field("signs")?,
        })
    }
}

carrying!(Quad {
    paths,
    weights,
    tau,
    averaged,
    fallbacks,
    unsigned
});
carrying!(Pieces {
    s,
    same,
    sdot,
    cross,
    smallest,
    largest_coupling,
    quad,
    centroids,
    screened;
    potential,
    dipole
});

impl<C> Field<C> for basis::Centroid<C> {
    fn put(&self, w: &mut Writer<'_, C>) {
        w.field("geometry", &self.geometry);
        w.name("carried");
        w.carried(&self.carried);
        w.field("signs", &self.signs);
        w.field("value", &self.value);
        w.field("potential", &self.potential);
        w.field("dipole", &self.dipole);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        let geometry = r.field("geometry")?;
        let Carried(carried) = r.field("carried")?;
        Ok(basis::Centroid {
            geometry,
            carried,
            signs: r.field("signs")?,
            value: r.field("value")?,
            potential: r.optional("potential")?.flatten(),
            dipole: r.optional("dipole")?.flatten(),
        })
    }
}

impl<C> Field<C> for Rejections {
    fn put(&self, w: &mut Writer<'_, C>) {
        w.field("not_converged", &self.not_converged);
        w.field("overlap", &self.overlap);
        w.field("energy", &self.energy);
        w.field("coupling", &self.coupling);
        w.field("norm", &self.norm);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        Ok(Rejections {
            not_converged: r.field("not_converged")?,
            overlap: r.field("overlap")?,
            energy: r.field("energy")?,
            coupling: r.field("coupling")?,
            norm: r.optional("norm")?.unwrap_or_default(),
        })
    }
}

impl<C> Field<C> for Tbf<C> {
    fn put(&self, w: &mut Writer<'_, C>) {
        w.field("gaussian", &self.gaussian);
        w.field("state", &self.state);
        w.field("masses", &self.masses);
        w.field("couplings", &self.couplings);
        w.name("carried");
        w.carried(&self.carried);
        w.field("signs", &self.signs);
        w.field("point", &self.point);
    }
    fn get(r: &mut Reader<'_, C>) -> Result<Self, String> {
        let gaussian = r.field("gaussian")?;
        let state = r.field("state")?;
        let masses = r.field("masses")?;
        let couplings = r.field("couplings")?;
        let Carried(carried) = r.field("carried")?;
        Ok(Tbf {
            gaussian,
            state,
            masses,
            couplings,
            carried,
            signs: r.field("signs")?,
            point: r.field("point")?,
        })
    }
}

carrying!(Basis {
    tbfs,
    amplitudes,
    mode,
    elements,
    screen,
    centroids,
    cache,
    record,
    substeps,
    propagator,
    coupled,
    curvature;
    flip,
    light
    | spectrum
});

#[cfg(test)]
mod tests {
    use super::*;

    fn trip<T: Field<()> + PartialEq + fmt::Debug>(value: T) {
        let none = |_: &()| vec![];
        let mut w = Writer::new(&none);
        w.field("value", &value);
        let body = w.finish();
        let unit = |_: &[u8]| Ok(());
        let mut r = Reader::new(&body, &unit);
        let back: T = r.field("value").unwrap();
        r.end().unwrap();
        assert_eq!(back, value, "{body}");
    }

    /// Floats read back to their bits: signed zeros, subnormals, the
    /// extremes, the infinities and values with 17 significant digits.
    #[test]
    fn floats_round_trip_to_the_bit() {
        let mut values = vec![
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE / 3.0,
            5e-324,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.1 + 0.2,
            1.0 / 3.0,
            std::f64::consts::PI,
        ];
        let mut x = 0.123_456_789_f64;
        for _ in 0..1000 {
            x = (x * 7919.0 + 0.618_033_988_749_895).fract() * 10f64.powi((x * 600.0) as i32 - 300);
            values.push(x);
            values.push(-x);
            x = x.abs().fract().max(1e-3);
        }
        let none = |_: &()| vec![];
        let mut w = Writer::new(&none);
        w.field("values", &values);
        let body = w.finish();
        let unit = |_: &[u8]| Ok(());
        let back: Vec<f64> = Reader::new(&body, &unit).field("values").unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&back), bits(&values));
    }

    #[test]
    fn fields_round_trip() {
        trip(Some(vec![(1usize, 2usize, vec![1.5, -2.0])]));
        trip(None::<f64>);
        trip(Complex64::new(-0.0, 1e-300));
        trip(Elements::Quadrature(7));
        trip(Elements::Centres);
        trip(Coupling::Crude);
        trip(Propagator::Midpoint);
        trip(Propagator::Orthonormal { cut: 1e-7 });
        trip(Refusal::Overlapped(0.75));
        trip(Refusal::Capped(20));
        trip(Refusal::AtEntry(0.75));
        trip(Refusal::OnPath(0.75));
        trip(Refusal::Apart(0.25));
        trip(Spawning {
            potential_threshold: Some(0.1),
            beside: Some(Beside {
                each_side: 3,
                overlap: 0.85,
            }),
            overlap_cap: Some(0.9),
            repeats: Some(1),
            ..Spawning::new(Direction::Momentum)
        });
        for envelope in [Envelope::Constant, Envelope::SinSquared { duration: 50.0 }] {
            let pulse = Pulse {
                amplitude: 0.01,
                envelope,
                omega: 0.1,
                centre: 25.0,
                phase: -0.5,
            };
            trip(Some((pulse, [0.0, -0.6, 0.8])));
        }
        trip(HashMap::from([
            ((3usize, 1usize), vec![1.0]),
            ((0, 2), vec![]),
        ]));
    }

    /// A point with a potential and dipoles reads back, and one written before
    /// points had any reads as one without.
    #[test]
    fn a_points_potential_and_dipoles_are_options_to_the_reader() {
        let mut point = Point {
            energies: vec![0.5, -0.25],
            gradients: vec![Some(vec![1.0]), None],
            couplings: vec![],
            overlap: None,
            potential: Some(vec![vec![0.0, 0.1], vec![0.1, 0.0]]),
            dipoles: Some(vec![vec![vec![0.5, 0.1], vec![0.1, -0.5]]; 2]),
        };
        trip(point.clone());
        (point.potential, point.dipoles) = (None, None);
        let none = |_: &()| vec![];
        let mut w = Writer::new(&none);
        w.field("value", &point);
        let body = w.finish();
        let before = body.strip_suffix("\npotential -\ndipoles -").unwrap();
        let unit = |_: &[u8]| Ok(());
        let back: Point = Reader::new(before, &unit).field("value").unwrap();
        assert_eq!(back, point);
    }

    /// A field out of place is refused by its name.
    #[test]
    fn a_field_out_of_place_is_named() {
        let unit = |_: &[u8]| Ok(());
        let mut r = Reader::<()>::new("centre 1 0e0 momentum 1 0e0 width 1 1e0", &unit);
        let e = Gaussian::get(&mut r).unwrap_err();
        assert!(e.contains("expected the field phase"), "{e}");
    }
}
