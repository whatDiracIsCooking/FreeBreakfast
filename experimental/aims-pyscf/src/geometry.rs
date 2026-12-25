//! The geometry file of `[system] geometry` and `[minimum] start`: one
//! `<symbol> <x> <y> <z>` line per atom, bohr, a `#` starting a comment and
//! blank lines skipped. Floats are written `{:e}`, which reads back to the
//! same bits.

use std::fmt::Write as _;
use std::path::Path;

/// The file's text, `comment` at its head.
///
/// # Panics
///
/// If `geometry` is not three values per symbol.
pub fn write(symbols: &[String], geometry: &[f64], comment: &str) -> String {
    assert_eq!(geometry.len(), 3 * symbols.len(), "three coordinates each");
    let mut out = String::new();
    for line in comment.lines() {
        let _ = writeln!(out, "# {line}");
    }
    for (s, r) in symbols.iter().zip(geometry.chunks_exact(3)) {
        let _ = writeln!(out, "{s} {:e} {:e} {:e}", r[0], r[1], r[2]);
    }
    out
}

/// The 3N coordinates in `text`, whose atoms must be `symbols` in order; or
/// what is wrong and at which line.
pub fn read(text: &str, symbols: &[String]) -> Result<Vec<f64>, String> {
    let mut atoms: Vec<&str> = vec![];
    let mut out = vec![];
    for (n, line) in text.lines().enumerate() {
        let fields: Vec<&str> = line
            .split('#')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .collect();
        let [symbol, xyz @ ..] = fields.as_slice() else {
            continue;
        };
        if xyz.len() != 3 {
            return Err(format!("line {}: expected `<symbol> <x> <y> <z>`", n + 1));
        }
        for x in xyz {
            let x = x.parse::<f64>().ok().filter(|x| x.is_finite());
            out.push(x.ok_or_else(|| format!("line {}: not three finite numbers", n + 1))?);
        }
        atoms.push(symbol);
    }
    if atoms != symbols {
        return Err(format!(
            "its atoms {atoms:?} are not system.atoms {symbols:?}"
        ));
    }
    Ok(out)
}

/// [`read`] of the file at `path`.
pub fn load(path: &Path, symbols: &[String]) -> Result<Vec<f64>, String> {
    read(
        &std::fs::read_to_string(path).map_err(|e| e.to_string())?,
        symbols,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A write then a read gives back every bit; another atom list, a short
    /// line and a value that is no number are refused by name.
    #[test]
    fn a_geometry_reads_back_or_is_refused() {
        let symbols = ["N", "H"].map(str::to_owned);
        let x = [0.1, -1.0 / 3.0, 0.0, 1e-17, 2.5, -0.7];
        let text = write(&symbols, &x, "two\nlines");
        assert_eq!(read(&text, &symbols).unwrap(), x);
        let refused = |text: &str, symbols: &[String]| read(text, symbols).unwrap_err();
        assert!(refused(&text, &symbols[..1]).contains("are not system.atoms"));
        assert!(refused("N 0 0 0\nH 0 0", &symbols).starts_with("line 2: expected"));
        assert!(refused("N 0 0 inf\n", &symbols).starts_with("line 1: not three"));
    }
}
