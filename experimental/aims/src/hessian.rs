//! The Hessian file: a molecule's geometry, masses and Cartesian Hessian.
//!
//! Plain text, atomic units throughout (bohr, electron masses,
//! hartree/bohr²), every float written by Rust's shortest round-trip `{:e}`
//! so that a write then a read gives the same bits back:
//!
//! ```text
//! # anything after a '#' is a comment; blank lines are skipped
//! atoms 3
//! O 2.9156946e4 0e0 0e0 -1.2e-1
//! H 1.8371527e3 0e0 1.43e0 9.6e-1
//! H 1.8371527e3 0e0 -1.43e0 9.6e-1
//! hessian
//! <3N lines of 3N floats>
//! ```
//!
//! An atom line is its element symbol, its mass and its x, y, z. Row and
//! column `3a + c` of the Hessian are atom `a`'s coordinate `c` (x, y, z),
//! in the atoms' order. The reader takes the matrix as written; the normal
//! modes ([`crate::initial`]) use its symmetric part.

use std::fmt;
use std::fmt::Write as _;
use std::path::Path;

/// One molecule's geometry, masses and Cartesian Hessian.
#[derive(Clone, Debug, PartialEq)]
pub struct Hessian {
    /// Each atom's element symbol, `H`, `C`, …
    pub symbols: Vec<String>,
    /// Each atom's mass, in electron masses.
    pub masses: Vec<f64>,
    /// The geometry, 3N coordinates in bohr, atom by atom.
    pub geometry: Vec<f64>,
    /// The 3N × 3N Hessian in hartree/bohr², row-major.
    pub matrix: Vec<f64>,
}

/// Why a Hessian file was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The file could not be read or written.
    Io(String),
    /// Line `line` (1-based; 0 for the end of the file) is malformed.
    Parse { line: usize, message: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "Hessian file: {e}"),
            Error::Parse { line: 0, message } => {
                write!(f, "Hessian file, at its end: {message}")
            }
            Error::Parse { line, message } => write!(f, "Hessian file, line {line}: {message}"),
        }
    }
}

impl std::error::Error for Error {}

impl Hessian {
    /// The file's text.
    ///
    /// # Panics
    ///
    /// If the four vectors' lengths are not N, N, 3N and 9N², or a symbol is
    /// empty or holds whitespace.
    pub fn write(&self) -> String {
        let n = self.symbols.len();
        assert_eq!(self.masses.len(), n, "one mass per atom");
        assert_eq!(self.geometry.len(), 3 * n, "three coordinates per atom");
        assert_eq!(self.matrix.len(), 9 * n * n, "a 3N × 3N Hessian");
        let mut out =
            String::from("# fb-aims Hessian file: bohr, electron masses, hartree/bohr^2\n");
        let _ = writeln!(out, "atoms {n}");
        for (a, symbol) in self.symbols.iter().enumerate() {
            assert!(
                !symbol.is_empty() && !symbol.contains(char::is_whitespace),
                "symbol {symbol:?}"
            );
            let r = &self.geometry[3 * a..3 * a + 3];
            let _ = writeln!(
                out,
                "{symbol} {:e} {:e} {:e} {:e}",
                self.masses[a], r[0], r[1], r[2]
            );
        }
        out.push_str("hessian\n");
        for row in self.matrix.chunks(3 * n) {
            let line: Vec<String> = row.iter().map(|x| format!("{x:e}")).collect();
            out.push_str(&line.join(" "));
            out.push('\n');
        }
        out
    }

    /// The molecule `text` describes, in the format of this module's
    /// documentation.
    pub fn read(text: &str) -> Result<Self, Error> {
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(i, l)| (i + 1, l.split('#').next().unwrap_or("").trim()))
            .filter(|(_, l)| !l.is_empty());
        let mut next = |what: &str| {
            lines.next().ok_or_else(|| Error::Parse {
                line: 0,
                message: format!("ended before {what}"),
            })
        };
        let bad = |line, message: String| Error::Parse { line, message };
        let number = |line, s: &str| {
            s.parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| bad(line, format!("{s:?} is not a finite number")))
        };

        let (line, head) = next("the atom count")?;
        let n = match head.split_whitespace().collect::<Vec<_>>()[..] {
            ["atoms", count] => count
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| bad(line, format!("{count:?} is not a positive atom count")))?,
            _ => return Err(bad(line, "expected `atoms <N>`".into())),
        };
        let mut out = Hessian {
            symbols: Vec::with_capacity(n),
            masses: Vec::with_capacity(n),
            geometry: Vec::with_capacity(3 * n),
            matrix: Vec::with_capacity(9 * n * n),
        };
        for _ in 0..n {
            let (line, atom) = next("an atom line")?;
            let fields: Vec<&str> = atom.split_whitespace().collect();
            if fields.len() != 5 {
                return Err(bad(line, "expected `<symbol> <mass> <x> <y> <z>`".into()));
            }
            let mass = number(line, fields[1])?;
            if mass <= 0.0 {
                return Err(bad(line, format!("mass {mass:e} is not positive")));
            }
            out.symbols.push(fields[0].to_string());
            out.masses.push(mass);
            for s in &fields[2..] {
                out.geometry.push(number(line, s)?);
            }
        }
        let (line, word) = next("`hessian`")?;
        if word != "hessian" {
            return Err(bad(line, "expected `hessian`".into()));
        }
        for _ in 0..3 * n {
            let (line, row) = next("a Hessian row")?;
            let before = out.matrix.len();
            for s in row.split_whitespace() {
                out.matrix.push(number(line, s)?);
            }
            if out.matrix.len() - before != 3 * n {
                return Err(bad(line, format!("a Hessian row of {} values", 3 * n)));
            }
        }
        if let Some((line, _)) = lines.next() {
            return Err(bad(line, "text after the Hessian".into()));
        }
        Ok(out)
    }

    /// [`Hessian::read`] of the file at `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::read(&text)
    }

    /// [`Hessian::write`] to the file at `path`.
    ///
    /// # Panics
    ///
    /// As [`Hessian::write`].
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = path.as_ref();
        std::fs::write(path, self.write())
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water() -> Hessian {
        let n = 3;
        Hessian {
            symbols: vec!["O".into(), "H".into(), "H".into()],
            masses: vec![29156.945697766, 1837.152646, 1837.152646],
            geometry: vec![0.0, 0.0, -0.124, 0.0, 1.43, 0.98, 0.0, -1.43, 0.98],
            matrix: (0..9 * n * n)
                .map(|k| ((k * 7919 % 97) as f64 - 48.0) * 1.0e-3 / 3.0)
                .collect(),
        }
    }

    /// A write then a read gives back every bit, through a file too.
    #[test]
    fn write_then_read_round_trips() {
        let h = water();
        assert_eq!(Hessian::read(&h.write()).unwrap(), h);
        let path = std::env::temp_dir().join(format!("fb-aims-hessian-{}.txt", std::process::id()));
        h.save(&path).unwrap();
        let back = Hessian::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(back, h);
    }

    /// A short row, a missing row, a bad count and trailing text are refused,
    /// each naming its line.
    #[test]
    fn malformed_files_are_refused() {
        let text = water().write();
        let lines: Vec<&str> = text.lines().collect();
        // Line 7 is the first Hessian row: drop its last value.
        let mut short = lines.clone();
        let row = lines[6].rsplit_once(' ').unwrap().0.to_string();
        short[6] = &row;
        assert!(matches!(
            Hessian::read(&short.join("\n")),
            Err(Error::Parse { line: 7, .. })
        ));
        let missing = lines[..lines.len() - 1].join("\n");
        assert!(matches!(
            Hessian::read(&missing),
            Err(Error::Parse { line: 0, .. })
        ));
        let count = text.replace("atoms 3", "atoms x");
        assert!(matches!(
            Hessian::read(&count),
            Err(Error::Parse { line: 2, .. })
        ));
        let trailing = format!("{text}1.0\n");
        assert!(matches!(
            Hessian::read(&trailing),
            Err(Error::Parse { line: 16, .. })
        ));
        let negative = text.replace("O 2.9156945697766e4", "O -1e0");
        assert!(matches!(
            Hessian::read(&negative),
            Err(Error::Parse { line: 3, .. })
        ));
    }
}
