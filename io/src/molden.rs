//! `cpp-final:src/io/molden` (module `free_breakfast.io.molden`): a
//! molecule's atoms, its spherical basis and a set of orbitals as the
//! [Molden format](https://www.theochem.ru.nl/molden/molden_format.html),
//! the text Molden, Jmol, IboView, Multiwfn and PySCF's
//! `pyscf.tools.molden.load` read. Write-only.
//!
//! | C++ (`free_breakfast`) | Here |
//! |---|---|
//! | `molden_to_string(atoms, basis, c, energies, occupations)` and `write_molden(path, ...)` | [`write()`]`(out, atoms, basis, c, energies, occupations)`, into any [`Write`]: a caller's file, which it names, or a `Vec<u8>` |
//! | sizes that disagree, or a basis whose per-atom grouping does not cover the atoms: `InvalidConfig` | the contracts of [`write()`]: the caller's to keep |
//! | a shell above g: `Unsupported` | the same, before anything is written |
//!
//! **What the writer converts.** The orbitals come in this tree's
//! spherical AO layout, and three things differ from what a Molden reader
//! expects:
//!
//! - **Component order.** A shell's spherical components are `m = -l..+l`
//!   here (PySCF's and libcint's); Molden's are `m = 0, +1, -1, +2, -2, …`.
//!   Each shell is permuted; p is `(x, y, z)` on both sides, so s and p
//!   are unchanged. There are no sign flips: the real solid harmonics of
//!   `fb_basis` are PySCF's, and PySCF's own Molden writer only permutes.
//! - **The coefficients in `[GTO]`.** A placed shell has the primitive
//!   normalization `N(α, l)` folded into its coefficients
//!   (`ShellStamp::primitive_normalized`); `[GTO]` carries coefficients
//!   over normalized primitives, so `N` is divided back out, which gives
//!   the basis-set file's own coefficients.
//! - **The AO normalization.** Nothing in this tree renormalizes a
//!   contraction, so an AO's norm is what its basis-set coefficients give:
//!   close to 1, not 1. Every Molden reader renormalizes the contractions
//!   it reads, so each row of `C` is multiplied by its AO's norm,
//!
//! ```text
//! sqrt( Σ_ij c_i c_j (2 sqrt(α_i α_j) / (α_i + α_j))^(l + 3/2) )
//! ```
//!
//!   over the shell's coefficients `c_i` on normalized primitives. Without
//!   it each orbital would be off by a per-shell factor near 1, invisible
//!   in a plot.
//!
//! The file always declares `[5D7F]` and `[9G]`; the format has no flag
//! above g, so a shell above it is refused rather than written as
//! something no reader would take for what it is. Every orbital is
//! written `Spin= Alpha`, `Sym= A`. The numbers are written as the C++
//! wrote them, `std::format`'s `{:.15e}`, an exponent of a sign and at
//! least two digits.

use std::fmt;
use std::io::Write;

use contracts::debug_requires;
use fb_basis::molecule::atom::Atom;
use fb_basis::{BasisSet, Shell};
use fb_core::error_handling::{Error, Status};
use fb_core::primitives::double_factorial_odd;

/// The highest l Molden has a spherical flag for: `[9G]`.
const MAX_L: i32 = 4;

/// Write `atoms`, `basis` and the orbitals `c` to `out` as a Molden file:
/// `c` is `n_ao × n_mo`, column-major, one column an orbital, its rows in
/// `basis`'s spherical layout; `energies` (hartree) and `occupations` hold
/// one value a column. `atoms` are the nuclei in the order `basis` was
/// placed over them, and `basis` is placed
/// (`BasisStamp::place`): it carries the per-atom shell grouping `[GTO]`
/// is written by, and its coefficients have the primitive normalization
/// folded in.
///
/// # Errors
/// `Unsupported` for a shell above g, before anything is written; `Io`
/// for a write to `out` that fails.
///
/// # Examples
/// ```
/// use fb_basis::molecule::atom::{Atom, Element};
/// use fb_basis::{BasisSet, ShellStamp};
/// use fb_core::types::Double3;
///
/// let at = Double3 { x: 0.0, y: 0.0, z: 0.0 };
/// let s = ShellStamp::zipped(0, &[1.0], &[1.0]).primitive_normalized();
/// let basis = BasisSet::with_atoms(Vec::from([s.place(at)]), Vec::from([0, 1]), "");
/// let atoms = [Atom { position: at, element: Element::H }];
/// let mut text = Vec::new();
/// fb_io::molden::write(&mut text, &atoms, &basis, &[1.0], &[-0.5], &[1.0]).unwrap();
/// let text = String::from_utf8(text).unwrap();
/// assert!(text.starts_with("[Molden Format]\n[Atoms] AU\nH      1   1"));
/// assert!(text.ends_with("     1  1.000000000000000e+00\n"));
/// ```
#[debug_requires(
    !atoms.is_empty() && basis.natoms() as usize == atoms.len(),
    "basis groups its shells over atoms"
)]
#[debug_requires(
    occupations.len() == energies.len(),
    "an occupation for each energy"
)]
#[debug_requires(
    c.len() == basis.nao_sphe() as usize * energies.len(),
    "c is n_ao × n_mo"
)]
pub fn write<W: Write + ?Sized>(
    out: &mut W,
    atoms: &[Atom],
    basis: &BasisSet,
    c: &[f64],
    energies: &[f64],
    occupations: &[f64],
) -> Status {
    if let Some(shell) = (basis.shells().iter()).find(|s| s.angular_momentum() > MAX_L) {
        return Err(Error::unsupported(format!(
            "Molden: a shell of l = {} has no spherical flag in the format",
            shell.angular_momentum()
        )));
    }
    let io = |e: std::io::Error| Error::io(format!("cannot write the Molden text: {e}"));
    out.write_all(b"[Molden Format]\n[Atoms] AU\n")
        .map_err(io)?;
    for (a, atom) in atoms.iter().enumerate() {
        let p = atom.position;
        writeln!(
            out,
            "{:<2} {:>5} {:>3} {:>22} {:>22} {:>22}",
            atom.element.symbol(),
            a + 1,
            atom.element.z(),
            Sci(p.x),
            Sci(p.y),
            Sci(p.z)
        )
        .map_err(io)?;
    }

    out.write_all(b"[GTO]\n").map_err(io)?;
    for a in 0..basis.natoms() {
        writeln!(out, "{} 0", a + 1).map_err(io)?;
        let first = basis.atom_shell_offset(a) as usize;
        for shell in &basis.shells()[first..first + basis.atom_shell_count(a) as usize] {
            let l = shell.angular_momentum();
            let letter = char::from(b"spdfg"[l as usize]);
            writeln!(out, " {letter} {} 1.00", shell.nprimitives()).map_err(io)?;
            for p in shell.primitives() {
                let c = p.coefficient / primitive_norm(p.exponent, l);
                writeln!(out, "{:>22} {:>22}", Sci(p.exponent), Sci(c)).map_err(io)?;
            }
        }
        out.write_all(b"\n").map_err(io)?;
    }
    out.write_all(b"[5D7F]\n[9G]\n[MO]\n").map_err(io)?;

    let n = basis.nao_sphe() as usize;
    for (j, (energy, occupation)) in energies.iter().zip(occupations).enumerate() {
        writeln!(
            out,
            " Sym= A\n Ene= {}\n Spin= Alpha\n Occup= {occupation:.6}",
            Sci(*energy)
        )
        .map_err(io)?;
        let column = &c[j * n..(j + 1) * n];
        let mut i = 0;
        for (s, shell) in (0u32..).zip(basis.shells()) {
            let offset = basis.ao_offset_sphe(s) as usize;
            let norm = contraction_norm(shell);
            for k in 0..shell.function_count_sphe() as usize {
                let value = column[offset + component(shell.angular_momentum(), k)] * norm;
                i += 1;
                writeln!(out, "{i:>6} {:>22}", Sci(value)).map_err(io)?;
            }
        }
    }
    Ok(())
}

/// `N(α, l)`, the factor `primitive_normalized` folds into a coefficient;
/// dividing it back out gives the coefficient over a normalized primitive
/// that `[GTO]` carries.
fn primitive_norm(alpha: f64, l: i32) -> f64 {
    (2.0 * alpha / std::f64::consts::PI).powf(0.75) * (4.0 * alpha).powf(f64::from(l) / 2.0)
        / double_factorial_odd(2 * l - 1).sqrt()
}

/// The norm of each of `shell`'s spherical AOs: its contraction over
/// normalized primitives, whose pair overlap is
/// `(2 sqrt(α_i α_j) / (α_i + α_j))^(l + 3/2)`. A Molden reader
/// renormalizes every contraction it reads, so a coefficient over this
/// tree's AO is this many times one over the reader's.
fn contraction_norm(shell: &Shell) -> f64 {
    let l = shell.angular_momentum();
    let mut norm2 = 0.0;
    for pi in shell.primitives() {
        let ci = pi.coefficient / primitive_norm(pi.exponent, l);
        for pj in shell.primitives() {
            let cj = pj.coefficient / primitive_norm(pj.exponent, l);
            let ratio = 2.0 * (pi.exponent * pj.exponent).sqrt() / (pi.exponent + pj.exponent);
            norm2 += ci * cj * ratio.powf(f64::from(l) + 1.5);
        }
    }
    norm2.sqrt()
}

/// The spherical column, `m + l`, that Molden's `k`-th component of an
/// `l` shell reads: `m = 0, +1, -1, +2, -2, …`; the identity for s and p.
fn component(l: i32, k: usize) -> usize {
    if l <= 1 {
        return k;
    }
    let l = l as usize;
    let q = k.div_ceil(2);
    if k % 2 == 1 { l + q } else { l - q }
}

/// A double as `std::format`'s `{:.15e}` writes it, `1.307000000000000e+02`:
/// Rust's own `{:e}` writes `1.307000000000000e2`. Padded as a string.
struct Sci(f64);

impl fmt::Display for Sci {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = format!("{:.15e}", self.0);
        let Some((mantissa, exponent)) = text.split_once('e') else {
            return f.pad(&text);
        };
        let (sign, digits) = match exponent.strip_prefix('-') {
            Some(digits) => ('-', digits),
            None => ('+', exponent),
        };
        f.pad(&format!("{mantissa}e{sign}{digits:0>2}"))
    }
}
