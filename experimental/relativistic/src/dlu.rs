//! The molecule's spin-free X2C with the decoupling built atom by atom
//! (#5455; `notes/dlu.md` is the account).
//!
//! The molecular X2C ([`crate::x2c`]) decouples the whole molecule's
//! modified Dirac problem. Here `X` is block-diagonal by atom instead, each
//! block the X2C of the atom alone (its own nucleus, its own uncontracted
//! shells: [`crate::atomic::atomic_x2c`], expanded to its AO block), and
//!
//! ```text
//! h_AB = R_A† [ V_AB + T_AB X_B + X_A† T_AB + X_A† ( W_AB/4c² − T_AB ) X_B ] R_B
//! ```
//!
//! with the molecule's `V`, `T` and `W = p·Vp` over the uncontracted
//! primitives, then contracted as [`crate::x2c::Uncontraction::contract`]
//! does. Two variants differ in `R` ([`Decoupling`]):
//!
//! - [`Decoupling::AtomicX`]: `R` from the molecule's
//!   `S̃ = S + X† T X / 2c²` built with that `X`, PySCF's
//!   `with_x2c.approx = 'atom1e'`;
//! - [`Decoupling::Dlu`]: `R` block-diagonal too, each block the atom's own
//!   (the diagonal local unitary approximation): `X` and `R` depend on no
//!   geometry, which is what the response-free gradient (#5458) rests on.
//!
//! **The nucleus.** [`dlu_parts`] takes point nuclei; [`dlu_parts_gaussian`]
//! makes every nucleus a Gaussian charge (#5646), in the atoms' blocks
//! ([`Nucleus::Gaussian`]) and in the molecule's V and W
//! ([`crate::gaussian_nucleus`]) alike, and [`DluParts::nuclei`] says
//! which, for the derivatives; [`dlu_parts_charges`] takes the charges.
//!
//! **For the gradient.** [`dlu_parts`] keeps each atom's `X` and `R`
//! ([`AtomBlock`]), the molecule's `S`, `T`, `V`, `W`, the assembled
//! block-diagonal `X` and the `R` used, and the [`Uncontraction`].
//!
//! Matrices are column-major `Vec<f64>`, as [`crate::linalg`]'s: `N × N`
//! over the uncontracted set, `n × n` over the contracted one.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::BasisStamp;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};

use crate::atomic::{AtomicX2c, Nucleus, atomic_x2c};
use crate::gaussian_nucleus::{self, GaussianCharge};
use crate::linalg::{inverse_sqrt, sqrt, unpack_lower};
use crate::molecules::uncontracted;
use crate::pvp::{components, pvp};
use crate::x2c::{Uncontraction, uncontraction};

/// Where the renormalization `R` comes from; `X` is the atoms' in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decoupling {
    /// `R` of the molecule's `S̃` built with the atom-diagonal `X`: PySCF's
    /// `approx = 'atom1e'`.
    AtomicX,
    /// `R` atom-diagonal too, each block the atom's own: the DLU.
    Dlu,
}

/// One atom's decoupling, over its own AOs of the uncontracted set.
#[derive(Clone, Debug)]
pub struct AtomBlock {
    /// The atom's first AO in the uncontracted set.
    pub offset: usize,
    /// The atom's AO count, `n_A`.
    pub len: usize,
    /// The atom's `X`, column-major `n_A × n_A`.
    pub x: Vec<f64>,
    /// The atom's own `R` (of its own `S` and `S̃`), column-major
    /// `n_A × n_A`. [`Decoupling::Dlu`] uses it; [`Decoupling::AtomicX`]
    /// keeps it but uses the molecule's.
    pub r: Vec<f64>,
}

/// A molecule's atom-diagonal X2C over its uncontracted set of `N`
/// functions.
#[derive(Clone, Debug)]
pub struct DluParts {
    /// Which `R`.
    pub decoupling: Decoupling,
    /// The nuclei as Gaussian charges, in the molecule's order, or `None`
    /// for point ones: what `v`, `w` and each atom's block were built with.
    pub nuclei: Option<Vec<GaussianCharge>>,
    /// The uncontracted set and the contraction `P` back to the stamp.
    pub uncontraction: Uncontraction,
    /// Each atom's block, in the molecule's order.
    pub atoms: Vec<AtomBlock>,
    /// `N`.
    pub n: usize,
    /// The molecule's overlap.
    pub s: Vec<f64>,
    /// The molecule's kinetic energy, `−½ ∇²`.
    pub t: Vec<f64>,
    /// The attraction to all the molecule's nuclei.
    pub v: Vec<f64>,
    /// `W = p·Vp` of all the molecule's nuclei.
    pub w: Vec<f64>,
    /// The atoms' `X` blocks on the diagonal, zero between atoms.
    pub x: Vec<f64>,
    /// The `R` used: the molecule's for [`Decoupling::AtomicX`], the atoms'
    /// blocks for [`Decoupling::Dlu`].
    pub r: Vec<f64>,
    /// `h = Rᵀ [V + T X + Xᵀ T + Xᵀ (W/4c² − T) X] R`, over the
    /// uncontracted set.
    pub h: Vec<f64>,
}

impl DluParts {
    /// `Pᵀ h P`: the core Hamiltonian in the stamp's contracted functions.
    #[must_use]
    pub fn core_hamiltonian(&self) -> Vec<f64> {
        self.uncontraction.contract(&self.h)
    }
}

/// `stamp`'s atom-diagonal X2C on `molecule` at speed of light `c`, `R` as
/// `decoupling` says ([`DluParts`]). Each element's atomic X2C is solved
/// once, over [`uncontracted`]'s shells of that element.
///
/// # Errors
///
/// [`uncontraction`]'s, [`atomic_x2c`]'s for any element, or
/// [`Error::numerical`] if the molecule's S or S̃ is not positive definite.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn dlu_parts(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    decoupling: Decoupling,
) -> Result<DluParts> {
    parts(stamp, molecule, c, decoupling, None)
}

/// [`dlu_parts`] with every nucleus a Gaussian charge,
/// [`gaussian_nucleus::nuclei`]'s: each element's atomic X2C solved with
/// its [`Nucleus::Gaussian`], and the molecule's V and `W = p·Vp` those of
/// [`gaussian_nucleus::potential`] and [`gaussian_nucleus::components`].
///
/// # Errors
///
/// [`dlu_parts`]', or [`gaussian_nucleus::nuclei`]'s.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn dlu_parts_gaussian(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    decoupling: Decoupling,
) -> Result<DluParts> {
    let nuclei = gaussian_nucleus::nuclei(molecule)?;
    dlu_parts_charges(stamp, molecule, c, decoupling, &nuclei)
}

/// [`dlu_parts_gaussian`] with the nuclei given: `nuclei` are `molecule`'s
/// charges, one per atom in its order, at widths of the caller's.
///
/// # Errors
///
/// [`dlu_parts`]'.
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(
    eq!(nuclei.len(), molecule.atoms().len()),
    "one charge per atom of molecule"
)]
#[debug_requires(
    molecule.atoms().iter().zip(nuclei).all(|(atom, nucleus)| {
        molecule.atoms().iter().zip(nuclei).all(|(b, other)| {
            nuclear_charge(atom) != nuclear_charge(b) || nucleus.zeta == other.zeta
        })
    }),
    "the atoms of an element share one width"
)]
pub fn dlu_parts_charges(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    decoupling: Decoupling,
    nuclei: &[GaussianCharge],
) -> Result<DluParts> {
    parts(stamp, molecule, c, decoupling, Some(nuclei))
}

/// [`dlu_parts`] over point nuclei (`gaussian` `None`) or the Gaussian
/// charges `gaussian`, one per atom in the molecule's order.
fn parts(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    decoupling: Decoupling,
    gaussian: Option<&[GaussianCharge]>,
) -> Result<DluParts> {
    let uncontraction = uncontraction(stamp, molecule)?;
    let loose = uncontracted(stamp);
    let mut elements: HashMap<i32, AtomicX2c> = HashMap::new();
    let mut atoms = Vec::with_capacity(molecule.atoms().len());
    let mut offset = 0;
    for (k, atom) in molecule.atoms().iter().enumerate() {
        let z = nuclear_charge(atom);
        if let Entry::Vacant(entry) = elements.entry(z) {
            let shells = loose
                .shells_for(z)
                .ok_or_else(|| Error::config(format!("basis has no shells for Z={z}")))?;
            // ζ is the element's, so the first atom of it speaks for all.
            let nucleus =
                gaussian.map_or(Nucleus::Point, |g| Nucleus::Gaussian { zeta: g[k].zeta });
            entry.insert(atomic_x2c(z, shells, c, nucleus)?);
        }
        let x2c = &elements[&z];
        let len = x2c.nao();
        atoms.push(AtomBlock {
            offset,
            len,
            x: x2c.expand(|b| &b.x),
            r: x2c.expand(|b| &b.r),
        });
        offset += len;
    }
    let n = uncontraction.n_uncontracted;
    if offset != n {
        return Err(Error::numerical(format!(
            "the atoms' blocks cover {offset} of {n} AOs"
        )));
    }
    let basis = &uncontraction.basis;
    let s = unpack_lower(n, &overlap(basis));
    let t = unpack_lower(n, &kinetic(basis));
    let (v, w) = match gaussian {
        None => {
            let charges = point_charges(molecule);
            (
                unpack_lower(n, &potential_en(basis, &charges)),
                pvp(&components(basis, &charges)),
            )
        }
        Some(nuclei) => (
            gaussian_nucleus::potential(basis, nuclei),
            pvp(&gaussian_nucleus::components(basis, nuclei)),
        ),
    };
    let x = block_diagonal(&atoms, n, |a| &a.x);
    let r = match decoupling {
        Decoupling::Dlu => block_diagonal(&atoms, n, |a| &a.r),
        Decoupling::AtomicX => renormalization(&s, &t, &x, n, c)?,
    };
    let h = hamiltonian(&t, &v, &w, &x, &r, n, c);
    Ok(DluParts {
        decoupling,
        nuclei: gaussian.map(<[GaussianCharge]>::to_vec),
        uncontraction,
        atoms,
        n,
        s,
        t,
        v,
        w,
        x,
        r,
        h,
    })
}

/// `stamp`'s atom-diagonal X2C core Hamiltonian on `molecule` at `c`,
/// column-major `n × n` over the contracted functions: [`dlu_parts`]'
/// [`DluParts::core_hamiltonian`].
///
/// # Errors
///
/// [`dlu_parts`]'.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn dlu_core_hamiltonian(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    decoupling: Decoupling,
) -> Result<Vec<f64>> {
    Ok(dlu_parts(stamp, molecule, c, decoupling)?.core_hamiltonian())
}

/// The `N × N` matrix with each atom's `pick` on its diagonal block.
fn block_diagonal(atoms: &[AtomBlock], n: usize, pick: impl Fn(&AtomBlock) -> &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for atom in atoms {
        let block = pick(atom);
        for j in 0..atom.len {
            for i in 0..atom.len {
                out[(atom.offset + i) + (atom.offset + j) * n] = block[i + j * atom.len];
            }
        }
    }
    out
}

/// `R = S^{−1/2} (S^{−1/2} S̃ S^{−1/2})^{−1/2} S^{1/2}`,
/// `S̃ = S + Xᵀ T X / 2c²`.
fn renormalization(s: &[f64], t: &[f64], x: &[f64], n: usize, c: f64) -> Result<Vec<f64>> {
    let m = |a: &[f64]| MatRef::from_column_major_slice(a, n, n).to_owned();
    let (sm, tm, xm) = (m(s), m(t), m(x));
    let modified = &sm + xm.transpose() * &tm * &xm * faer::Scale(0.5 / (c * c));
    let s_inverse_half = m(&inverse_sqrt(s, n)?);
    let s_half = m(&sqrt(s, n)?);
    let middle = &s_inverse_half * &modified * &s_inverse_half;
    let middle_inverse_half = m(&inverse_sqrt(&to_vec(&middle), n)?);
    Ok(to_vec(&(&s_inverse_half * &middle_inverse_half * &s_half)))
}

/// `Rᵀ [V + T X + Xᵀ T + Xᵀ (W/4c² − T) X] R`.
fn hamiltonian(
    t: &[f64],
    v: &[f64],
    w: &[f64],
    x: &[f64],
    r: &[f64],
    n: usize,
    c: f64,
) -> Vec<f64> {
    fn m(a: &[f64], n: usize) -> MatRef<'_, f64> {
        MatRef::from_column_major_slice(a, n, n)
    }
    let (tm, xm, rm) = (m(t, n), m(x, n), m(r, n));
    let lower = m(w, n) * faer::Scale(0.25 / (c * c)) - tm;
    let tx = tm * xm;
    let h_fw = m(v, n) + &tx + tx.transpose() + xm.transpose() * &lower * xm;
    to_vec(&(rm.transpose() * &h_fw * rm))
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
