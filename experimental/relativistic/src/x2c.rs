//! The molecule's spin-free one-electron X2C Hamiltonian, the matrix that
//! replaces `T + V` (#5452; `notes/x2c.md` is the account).
//!
//! Three steps, the atomic ones of [`crate::atomic`] over the whole
//! molecule:
//!
//! - [`uncontraction`]: the molecule's uncontracted set (every distinct
//!   `(l, exponent)` of each element its own primitive,
//!   [`crate::molecules::uncontracted`]), placed, and the `N × n`
//!   contraction matrix `P` that writes each of the `n` contracted
//!   functions over the `N` uncontracted ones
//!   ([`Uncontraction::p`]).
//! - [`x2c_parts`]: over an uncontracted basis, `S`, `T`, `V`
//!   (`fb-integrals-host`) and `W = p·Vp` ([`crate::pvp`]), the modified
//!   Dirac problem of dimension `2N` and its decoupling, `X`, `R` and
//!   `h_X2C` ([`X2cParts`]).
//! - [`x2c_parts_gaussian`]: the same with every nucleus a Gaussian charge
//!   (#5646), V and W from [`crate::gaussian_nucleus`].
//! - [`x2c_core_hamiltonian`]: the two, and `h = Pᵀ h_X2C P`
//!   ([`Uncontraction::contract`]), what PySCF's `sfx2c1e` with its default
//!   `xuncontract` returns.
//!
//! **For the later modules.** The X2C gradient (#5456) differentiates
//! [`X2cParts`]' `X` and `R` through the same four equations; the DLU
//! approximation (#5455) replaces `X` and `R` by atomic blocks and keeps the
//! rest; the picture-changed spin-orbit operator (#5460) is
//! `Pᵀ Rᵀ (…) R P` over the same `X`, `R` and `P`. Each takes the
//! [`Uncontraction`] and the [`X2cParts`] built here.
//!
//! **Numerics.** The problem is solved in the variables `(C_L, D)`,
//! `D = C_S − C_L`: `Uᵀ H U` and `Uᵀ M U` with `U = [[1, 0], [1, 1]]`,
//! that is `[[V + T + W/4c², W/4c²], [W/4c², W/4c² − T]]` over the metric
//! `[[S + T/2c², T/2c²], [T/2c², T/2c²]]`, and `X = 1 + D C_L⁻¹` (the
//! transform PySCF's `_x2c1e_get_hcore` notes). The spectrum and `X` are
//! the same; what changes is rounding: `X − 1` is `O(1/c²)`, and read off
//! `C_S C_L⁻¹` it carries an absolute error that grows with c (HBr's `h`
//! was 1.0e-7 off `T + V` at `c × 1e4` that way, against a 1.5e-10
//! physical term), while solved for directly it does not
//! (`notes/x2c.md`, "The nonrelativistic limit").
//!
//! Matrices are column-major `Vec<f64>`, as [`crate::linalg`]'s: `N × N`
//! over the uncontracted set, `n × n` over the contracted one, `P` `N × n`.

use contracts::debug_requires;
use faer::linalg::solvers::Solve;
use faer::{Mat, MatRef};
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_basis::{BasisSet, BasisStamp};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges, potential_en};

use crate::gaussian_nucleus::{self, GaussianCharge};
use crate::linalg::{eigh_generalized, inverse_sqrt, sqrt, unpack_lower};
use crate::molecules::uncontracted;
use crate::pvp::{components, pvp};

/// A molecule's uncontracted set and the contraction back to its working
/// basis.
#[derive(Clone, Debug)]
pub struct Uncontraction {
    /// The uncontracted set on the molecule, primitive-normalized (as
    /// `fb-integrals-host` takes it), [`crate::molecules::uncontracted`]'s
    /// shells atom by atom.
    pub basis: BasisSet,
    /// `N`, the uncontracted set's spherical AOs.
    pub n_uncontracted: usize,
    /// `n`, the contracted set's spherical AOs.
    pub n_contracted: usize,
    /// `P`, column-major `N × n`: contracted function `ν` is
    /// `Σ_μ P(μ, ν) μ` over the uncontracted functions, `P(μ, ν)` the
    /// basis document's coefficient of `μ`'s exponent in `ν`'s shell where
    /// `μ` is the same atom, l and m as `ν`, zero otherwise. Both sets'
    /// functions carry the same primitive normalization, so the document's
    /// coefficients are `P` as they stand.
    pub p: Vec<f64>,
}

impl Uncontraction {
    /// `Pᵀ M P`, column-major `n × n`, of the column-major `N × N` `m`:
    /// an uncontracted-set operator in the contracted basis.
    #[must_use]
    #[debug_requires(eq!(m.len(), self.n_uncontracted * self.n_uncontracted), "m is N × N")]
    pub fn contract(&self, m: &[f64]) -> Vec<f64> {
        let (big, small) = (self.n_uncontracted, self.n_contracted);
        let p = MatRef::from_column_major_slice(&self.p, big, small);
        let m = MatRef::from_column_major_slice(m, big, big);
        to_vec(&(p.transpose() * m * p))
    }
}

/// `stamp`'s uncontracted set on `molecule` and the contraction matrix
/// back to `stamp` itself ([`Uncontraction`]).
///
/// # Errors
///
/// The stamp lacks one of the molecule's elements, or a contracted shell
/// has a primitive the uncontracted set does not (it cannot: the set is
/// made from the same shells).
pub fn uncontraction(stamp: &BasisStamp, molecule: &Molecule) -> Result<Uncontraction> {
    let loose = uncontracted(stamp);
    let basis = loose.primitive_normalized().place(molecule)?;
    let contracted = stamp.primitive_normalized().place(molecule)?;
    let n_uncontracted = basis.nao_sphe() as usize;
    let n_contracted = contracted.nao_sphe() as usize;
    let mut p = vec![0.0; n_uncontracted * n_contracted];
    let (mut row0, mut col0) = (0, 0);
    for atom in molecule.atoms() {
        let z = nuclear_charge(atom);
        let missing = || Error::config(format!("basis has no shells for element Z={z}"));
        let shells = stamp.shells_for(z).ok_or_else(missing)?;
        let primitives = loose.shells_for(z).ok_or_else(missing)?;
        // Each uncontracted shell's first AO, relative to the atom's.
        let mut offsets = Vec::with_capacity(primitives.len());
        let mut offset = 0;
        for shell in primitives {
            offsets.push(offset);
            offset += shell.function_count_sphe() as usize;
        }
        for shell in shells {
            let l = shell.angular_momentum();
            let width = shell.function_count_sphe() as usize;
            for primitive in shell.primitives() {
                let k = primitives
                    .iter()
                    .position(|u| {
                        u.angular_momentum() == l
                            && u.primitives()[0].exponent == primitive.exponent
                    })
                    .ok_or_else(|| {
                        Error::config(format!(
                            "Z={z}: l = {l} exponent {} is not in the uncontracted set",
                            primitive.exponent
                        ))
                    })?;
                for m in 0..width {
                    let (row, col) = (row0 + offsets[k] + m, col0 + m);
                    p[row + col * n_uncontracted] += primitive.coefficient;
                }
            }
            col0 += width;
        }
        row0 += offset;
    }
    Ok(Uncontraction {
        basis,
        n_uncontracted,
        n_contracted,
        p,
    })
}

/// A molecule's spin-free X2C over an uncontracted set of `N` functions,
/// each matrix column-major `N × N`.
#[derive(Clone, Debug)]
pub struct X2cParts {
    /// `N`.
    pub n: usize,
    /// The overlap.
    pub s: Vec<f64>,
    /// The kinetic energy, `−½ ∇²`.
    pub t: Vec<f64>,
    /// The attraction to the nuclei: point ones from [`x2c_parts`],
    /// Gaussian ones from [`x2c_parts_gaussian`].
    pub v: Vec<f64>,
    /// `W = p·Vp`.
    pub w: Vec<f64>,
    /// The decoupling `X = C_S C_L⁻¹` of the positive-energy solutions.
    pub x: Vec<f64>,
    /// The renormalization `R = S^{−1/2} (S^{−1/2} S̃ S^{−1/2})^{−1/2}
    /// S^{1/2}`, `S̃ = S + Xᵀ T X / 2c²`.
    pub r: Vec<f64>,
    /// `h_X2C = Rᵀ [V + T X + Xᵀ T + Xᵀ (W/4c² − T) X] R`, over the
    /// uncontracted set.
    pub h: Vec<f64>,
    /// The `N` positive-energy eigenvalues of the `2N` problem, ascending:
    /// the spectrum of `(h, S)`.
    pub energies: Vec<f64>,
}

/// The spin-free X2C of `basis`, an uncontracted (or any linearly
/// independent) primitive-normalized set, in the field of `charges`, at
/// speed of light `c`: S, T, V, `W = p·Vp`, the modified Dirac problem
/// `[[V, T], [T, W/4c² − T]] C = [[S, 0], [0, T/2c²]] C ε` of dimension
/// `2N`, its upper `N` (positive-energy) solutions `[C_L; C_S]`, and from
/// them `X`, `R` and `h_X2C` ([`X2cParts`]).
///
/// # Errors
///
/// [`Error::numerical`] if the metric or S is not positive definite, an
/// eigendecomposition does not converge, or `C_L` is singular.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn x2c_parts(basis: &BasisSet, charges: &[PointCharge], c: f64) -> Result<X2cParts> {
    let n = basis.nao_sphe() as usize;
    let s = unpack_lower(n, &overlap(basis));
    let t = unpack_lower(n, &kinetic(basis));
    let v = unpack_lower(n, &potential_en(basis, charges));
    let w = pvp(&components(basis, charges));
    decouple(s, t, v, w, n, c)
}

/// [`x2c_parts`] with each nucleus the Gaussian charge of `charges`
/// ([`crate::gaussian_nucleus`]): V of [`gaussian_nucleus::potential`] and
/// `W = p·Vp` folded from [`gaussian_nucleus::components`], S, T and the
/// decoupling as there. PySCF's `sfx2c1e` under `mol.nucmod = 'G'`.
///
/// # Errors
///
/// [`x2c_parts`]'.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn x2c_parts_gaussian(
    basis: &BasisSet,
    charges: &[GaussianCharge],
    c: f64,
) -> Result<X2cParts> {
    let n = basis.nao_sphe() as usize;
    let s = unpack_lower(n, &overlap(basis));
    let t = unpack_lower(n, &kinetic(basis));
    let v = gaussian_nucleus::potential(basis, charges);
    let w = pvp(&gaussian_nucleus::components(basis, charges));
    decouple(s, t, v, w, n, c)
}

/// `stamp`'s spin-free X2C core Hamiltonian on `molecule` at speed of
/// light `c`, column-major `n × n` over `stamp`'s contracted functions:
/// `Pᵀ h_X2C P`, `h_X2C` of [`x2c_parts`] over the [`uncontraction`].
///
/// # Errors
///
/// [`uncontraction`]'s and [`x2c_parts`]'.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn x2c_core_hamiltonian(stamp: &BasisStamp, molecule: &Molecule, c: f64) -> Result<Vec<f64>> {
    let uncontraction = uncontraction(stamp, molecule)?;
    let parts = x2c_parts(&uncontraction.basis, &point_charges(molecule), c)?;
    Ok(uncontraction.contract(&parts.h))
}

/// The decoupling of `(s, t, v, w)`, each column-major `n × n`, at `c`,
/// in the module's "Numerics" variables.
fn decouple(
    s: Vec<f64>,
    t: Vec<f64>,
    v: Vec<f64>,
    w: Vec<f64>,
    n: usize,
    c: f64,
) -> Result<X2cParts> {
    let m = |a: &[f64]| MatRef::from_column_major_slice(a, n, n).to_owned();
    let (sm, tm, vm, wm) = (m(&s), m(&t), m(&v), m(&w));
    let c2 = c * c;
    let n2 = 2 * n;
    let w4 = &wm * faer::Scale(0.25 / c2);
    let lower = &w4 - &tm;
    let small_metric = &tm * faer::Scale(0.5 / c2);
    // The problem in the variables (C_L, D = C_S − C_L): Uᵀ H U and Uᵀ M U,
    // U = [[1, 0], [1, 1]], so X − 1 = D C_L⁻¹ is solved for directly
    // rather than read off X ≈ 1 (the module's "Numerics").
    let upper = &vm + &tm + &w4;
    let large_metric = &sm + &small_metric;
    let hamiltonian = Mat::from_fn(n2, n2, |i, j| match (i < n, j < n) {
        (true, true) => upper[(i, j)],
        (true, false) => w4[(i, j - n)],
        (false, true) => w4[(i - n, j)],
        (false, false) => lower[(i - n, j - n)],
    });
    let metric = Mat::from_fn(n2, n2, |i, j| match (i < n, j < n) {
        (true, true) => large_metric[(i, j)],
        (true, false) => small_metric[(i, j - n)],
        (false, true) => small_metric[(i - n, j)],
        (false, false) => small_metric[(i - n, j - n)],
    });
    let (values, vectors) = eigh_generalized(&to_vec(&hamiltonian), &to_vec(&metric), n2)?;
    let vectors = MatRef::from_column_major_slice(&vectors, n2, n2);
    let large = vectors.submatrix(0, n, n, n);
    let difference = vectors.submatrix(n, n, n, n);
    // (X − 1) C_L = D, as C_Lᵀ (X − 1)ᵀ = Dᵀ.
    let x = large
        .transpose()
        .partial_piv_lu()
        .solve(difference.transpose())
        .transpose()
        + Mat::<f64>::identity(n, n);
    if !x.as_ref().is_all_finite() {
        return Err(Error::numerical("the positive-energy C_L is singular"));
    }
    let tx = &tm * &x;
    let modified = &sm + x.transpose() * &tx * faer::Scale(0.5 / c2);
    let s_inverse_half = m(&inverse_sqrt(&s, n)?);
    let s_half = m(&sqrt(&s, n)?);
    let middle = &s_inverse_half * &modified * &s_inverse_half;
    let middle_inverse_half = m(&inverse_sqrt(&to_vec(&middle), n)?);
    let r = &s_inverse_half * &middle_inverse_half * &s_half;
    let h_fw = &vm + &tx + tx.transpose() + x.transpose() * &lower * &x;
    let h = r.transpose() * &h_fw * &r;
    Ok(X2cParts {
        n,
        s,
        t,
        v,
        w,
        x: to_vec(&x),
        r: to_vec(&r),
        h: to_vec(&h),
        energies: values[n..].to_vec(),
    })
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
