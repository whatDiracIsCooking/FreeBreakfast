//! Intrinsic-atomic-orbital population projectors (`note.md` §9): one
//! orthogonal projector `P_K` per atom, in the AO basis, built from an
//! orbital span `C` and the carried minimal basis `minao` by Knizia's
//! construction, for the fragment-charge (Pipek-Mezey) stacks of §2.
//!
//! - [`Iao::new`]: the IAOs of the span `C` (`n×k` row-major, orthonormal
//!   in `S`) against `minao` placed on the same molecule, symmetrically
//!   orthogonalized, and each atom's projector `P_K = A_K A_Kᵀ`, assembled
//!   in parallel over the atoms on the caller's pool.
//! - [`Iao::fragment`]: a fragment's projector, the sum of its atoms'.
//! - [`Iao::operator`]: a projector as the AO operator matrix `S P S`,
//!   packed, so [`crate::molecule::contract`] gives `Tr(D S P S)`, the
//!   population of a (transition) density.
//! - [`population_stack`]: the stack of a list of fragments' populations.
//!
//! Every AO matrix here is row-major `n×n` (`n×k`, `n×m` for orbitals)
//! except the packed operator triangles, which are [`crate::molecule`]'s
//! layout. faer is called with `Par::Seq` throughout, so the only
//! parallelism is the caller's pool.

use std::fmt;
use std::ops::Range;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self, ComputeEigenvectors};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par, diag::Diag};
use fb_basis::BasisSet;
use fb_core::primitives::lower_index;
use fb_integrals_host::s_overlap::overlap;
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::functional::Stack;
use crate::molecule::{self, AoBasis, Densities};

/// The minimal basis the IAOs are built against, carried by name.
pub const MINAO: &str = "minao";

/// Why a span was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// `minao` did not resolve, or does not cover an element of the
    /// molecule.
    Minao(molecule::Error),
    /// `C` is not `nao × span` long, or the span is empty.
    Shape { len: usize, nao: usize, span: usize },
    /// `Cᵀ S C` differs from the identity by `deviation`, over 1e-8.
    NotOrthonormal { deviation: f64 },
    /// The span is wider than `minao`: it cannot fit a minimal basis.
    Dimension { span: usize, minao: usize },
    /// The smallest singular value of the span's projection onto `minao`
    /// is under the threshold: some direction of the span is (nearly)
    /// outside the minimal basis.
    Projection { smallest: f64, threshold: f64 },
    /// A metric that must be positive definite was not, or faer's
    /// eigendecomposition failed.
    Singular { what: &'static str },
    /// A fragment names an atom past the molecule's.
    Atom { index: usize, atoms: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Minao(e) => write!(f, "the minimal basis: {e}"),
            Error::Shape { len, nao, span } => write!(
                f,
                "C has {len} entries, not nao·span = {nao}·{span} with span ≥ 1"
            ),
            Error::NotOrthonormal { deviation } => {
                write!(
                    f,
                    "C is not orthonormal in S (|CᵀSC − 1| up to {deviation:e})"
                )
            }
            Error::Dimension { span, minao } => write!(
                f,
                "a span of {span} orbitals is wider than the minimal basis ({minao})"
            ),
            Error::Projection {
                smallest,
                threshold,
            } => write!(
                f,
                "the span's projection onto the minimal basis has a singular value \
                 {smallest:e}, under the threshold {threshold:e}"
            ),
            Error::Singular { what } => write!(f, "{what} is not positive definite"),
            Error::Atom { index, atoms } => {
                write!(f, "atom {index} chosen from a molecule of {atoms} atoms")
            }
        }
    }
}

impl std::error::Error for Error {}

/// The construction's one knob.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// The smallest singular value of the span's projection onto `minao`
    /// that is accepted (default 1e-6).
    pub threshold: f64,
}

impl Default for Options {
    fn default() -> Options {
        Options { threshold: 1e-6 }
    }
}

/// A span's intrinsic atomic orbitals and its per-atom projectors.
#[derive(Clone, Debug, PartialEq)]
pub struct Iao {
    nao: usize,
    span: usize,
    /// The working basis's overlap, row-major `n×n`.
    s: Vec<f64>,
    /// The orthonormal IAOs, row-major `n×m`, column `i` the IAO of `minao`
    /// function `i`.
    orbitals: Vec<f64>,
    /// Atom `K`'s `minao` functions, a range of IAO columns.
    atoms: Vec<Range<usize>>,
    /// `P_K = A_K A_Kᵀ`, row-major `n×n`, one per atom.
    projectors: Vec<Vec<f64>>,
}

impl Iao {
    /// The IAOs of the span of `c` (row-major `nao × span`, orthonormal in
    /// the overlap of `ao`) against [`MINAO`] on `ao`'s molecule, and each
    /// atom's projector, computed on `pool` (the overlap's own tasks, and
    /// one task per atom for the projectors, collected by index).
    pub fn new(
        pool: &ThreadPool,
        ao: &AoBasis,
        c: &[f64],
        span: usize,
        options: Options,
    ) -> Result<Iao, Error> {
        let n = ao.nao();
        if span == 0 || c.len() != n * span {
            return Err(Error::Shape {
                len: c.len(),
                nao: n,
                span,
            });
        }
        let minao = AoBasis::new(ao.molecule().clone(), MINAO).map_err(Error::Minao)?;
        let m = minao.nao();
        if span > m {
            return Err(Error::Dimension { span, minao: m });
        }
        let atoms = atom_ranges(minao.basis());

        // The overlap over the two bases concatenated on the same centres:
        // S1 = ⟨B1|B1⟩, S2 = ⟨B2|B2⟩, S12 = ⟨B1|B2⟩, its off-diagonal block.
        let joint = concatenated(ao.basis(), minao.basis());
        let packed = pool.install(|| overlap(&joint));
        let at = |r: usize, c: usize| packed[lower_index(r.max(c), r.min(c))];
        let s1 = Mat::<f64>::from_fn(n, n, &at);
        let s2 = Mat::<f64>::from_fn(m, m, |r, c| at(n + r, n + c));
        let s12 = Mat::<f64>::from_fn(n, m, |r, c| at(r, n + c));
        let c = Mat::<f64>::from_fn(n, span, |r, j| c[r * span + j]);

        let metric = mul(c.transpose(), mul(s1.as_ref(), c.as_ref()).as_ref());
        let deviation = max_from_identity(metric.as_ref());
        if deviation.is_nan() || deviation > 1e-8 {
            return Err(Error::NotOrthonormal { deviation });
        }

        let s1_inv = sym_function(s1.as_ref(), "the working basis's overlap", |x| 1.0 / x)?;
        let s2_inv = sym_function(s2.as_ref(), "the minimal basis's overlap", |x| 1.0 / x)?;
        // P12 = S1⁻¹ S12: the minao functions projected into the working
        // basis, as working-basis coefficients.
        let p12 = mul(s1_inv.as_ref(), s12.as_ref());
        // Y = S2⁻¹ S21 C: the span projected onto minao. Its metric
        // Yᵀ S2 Y = Cᵀ S12 S2⁻¹ S21 C has the squared singular values of
        // that projection, each in [0, 1].
        let s21_c = mul(s12.transpose(), c.as_ref());
        let y = mul(s2_inv.as_ref(), s21_c.as_ref());
        let projected = mul(s21_c.transpose(), y.as_ref());
        let (values, _) = eigh(projected.as_ref(), "the span's projection onto minao")?;
        let smallest = values[0].max(0.0).sqrt();
        if smallest.is_nan() || smallest < options.threshold {
            return Err(Error::Projection {
                smallest,
                threshold: options.threshold,
            });
        }

        // C̃ = orth(P12 P21 C) = orth(S1⁻¹ S12 Y), symmetric in S1.
        let x = mul(s1_inv.as_ref(), mul(s12.as_ref(), y.as_ref()).as_ref());
        let c_tilde = lowdin(s1.as_ref(), x, "the depolarized span's metric")?;

        // A = O Õ P12 + (1 − O)(1 − Õ) P12, with O = C Cᵀ S1 and
        // Õ = C̃ C̃ᵀ S1 as projectors on coefficient vectors:
        // A = P12 − O P12 − Õ P12 + 2 O Õ P12.
        let project = |v: MatRef<'_, f64>, w: MatRef<'_, f64>| {
            mul(v, mul(v.transpose(), mul(s1.as_ref(), w).as_ref()).as_ref())
        };
        let o_p = project(c.as_ref(), p12.as_ref());
        let ot_p = project(c_tilde.as_ref(), p12.as_ref());
        let o_ot_p = project(c.as_ref(), ot_p.as_ref());
        let a = Mat::<f64>::from_fn(n, m, |r, j| {
            p12[(r, j)] - o_p[(r, j)] - ot_p[(r, j)] + 2.0 * o_ot_p[(r, j)]
        });
        let a = lowdin(s1.as_ref(), a, "the IAOs' metric")?;

        let projectors = pool.install(|| {
            atoms
                .par_iter()
                .map(|cols| {
                    let ak = a.as_ref().subcols(cols.start, cols.len());
                    to_rows(mul(ak, ak.transpose()).as_ref())
                })
                .collect()
        });
        Ok(Iao {
            nao: n,
            span,
            s: to_rows(s1.as_ref()),
            orbitals: to_rows(a.as_ref()),
            atoms,
            projectors,
        })
    }

    /// The number of working-basis AOs, `n`.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// The span's dimension, `k`.
    pub fn span(&self) -> usize {
        self.span
    }

    /// The number of IAOs, `m`: `minao`'s functions on the molecule.
    pub fn minao(&self) -> usize {
        self.orbitals.len() / self.nao
    }

    /// The working basis's overlap `S`, row-major `n×n`.
    pub fn overlap(&self) -> &[f64] {
        &self.s
    }

    /// The orthonormal IAOs, row-major `n×m`.
    pub fn orbitals(&self) -> &[f64] {
        &self.orbitals
    }

    /// Each atom's IAO columns, in atom order.
    pub fn atom_orbitals(&self) -> &[Range<usize>] {
        &self.atoms
    }

    /// Every atom's `P_K`, row-major `n×n`, in atom order.
    pub fn projectors(&self) -> &[Vec<f64>] {
        &self.projectors
    }

    /// A fragment's projector, `Σ_{K ∈ atoms} P_K`, row-major `n×n`.
    pub fn fragment(&self, atoms: &[usize]) -> Result<Vec<f64>, Error> {
        let mut sum = vec![0.0; self.nao * self.nao];
        for &k in atoms {
            let p = self.projectors.get(k).ok_or(Error::Atom {
                index: k,
                atoms: self.projectors.len(),
            })?;
            for (x, y) in sum.iter_mut().zip(p) {
                *x += y;
            }
        }
        Ok(sum)
    }

    /// A projector `P` (row-major `n×n`) as the AO operator matrix
    /// `⟨χ_μ|P̂|χ_ν⟩ = (S P S)_μν`, packed: [`crate::molecule::contract`]
    /// then gives the population `Tr(D S P S)`.
    ///
    /// # Panics
    ///
    /// If `p` is not `n²` long.
    pub fn operator(&self, p: &[f64]) -> Vec<f64> {
        let n = self.nao;
        assert_eq!(p.len(), n * n, "a projector is n×n");
        let s = Mat::<f64>::from_fn(n, n, |r, c| self.s[r * n + c]);
        let p = Mat::<f64>::from_fn(n, n, |r, c| p[r * n + c]);
        let o = mul(s.as_ref(), mul(p.as_ref(), s.as_ref()).as_ref());
        let mut packed = vec![0.0; lower_index(n, 0)];
        for mu in 0..n {
            for nu in 0..=mu {
                packed[lower_index(mu, nu)] = 0.5 * (o[(mu, nu)] + o[(nu, mu)]);
            }
        }
        packed
    }
}

/// The populations of `fragments` (each a list of atoms) as a stack, one
/// operator `S P_F S` per fragment with `weights`, contracted on `pool`.
pub fn population_stack(
    pool: &ThreadPool,
    iao: &Iao,
    densities: &Densities,
    fragments: &[Vec<usize>],
    weights: Vec<f64>,
) -> Result<Stack, molecule::Error> {
    if densities.nao() != iao.nao {
        return Err(molecule::Error::Nao {
            densities: densities.nao(),
            basis: iao.nao,
        });
    }
    let atoms = iao.projectors.len();
    let mut operators = Vec::with_capacity(fragments.len());
    for f in fragments {
        if let Some(&index) = f.iter().find(|&&k| k >= atoms) {
            return Err(molecule::Error::Atom { index, atoms });
        }
        operators.push(iao.operator(&iao.fragment(f).expect("atoms checked")));
    }
    let matrices = molecule::contract(pool, densities, &operators);
    Stack::new(densities.states(), matrices, weights).map_err(molecule::Error::Stack)
}

/// `first`'s shells then `second`'s, with no atom map: the AOs of `first`
/// come first.
fn concatenated(first: &BasisSet, second: &BasisSet) -> BasisSet {
    BasisSet::new(
        first
            .shells()
            .iter()
            .chain(second.shells())
            .cloned()
            .collect(),
    )
}

/// Each atom's spherical AOs in a placed basis, a range per atom.
fn atom_ranges(basis: &BasisSet) -> Vec<Range<usize>> {
    let mut start = 0;
    (0..basis.natoms())
        .map(|a| {
            let first = basis.atom_shell_offset(a) as usize;
            let count = basis.atom_shell_count(a) as usize;
            let len: usize = basis.shells()[first..first + count]
                .iter()
                .map(|s| s.function_count_sphe() as usize)
                .sum();
            let range = start..start + len;
            start += len;
            range
        })
        .collect()
}

/// `a b`, sequential.
fn mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
    out
}

fn to_rows(a: MatRef<'_, f64>) -> Vec<f64> {
    (0..a.nrows())
        .flat_map(|r| (0..a.ncols()).map(move |c| a[(r, c)]))
        .collect()
}

fn max_from_identity(a: MatRef<'_, f64>) -> f64 {
    let mut worst = 0.0_f64;
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            let target = if r == c { 1.0 } else { 0.0 };
            worst = worst.max((a[(r, c)] - target).abs());
        }
    }
    worst
}

/// The eigenvalues (ascending) and eigenvectors of a symmetric `a`,
/// symmetrized first, sequential.
fn eigh(a: MatRef<'_, f64>, what: &'static str) -> Result<(Vec<f64>, Mat<f64>), Error> {
    let n = a.nrows();
    let a = Mat::<f64>::from_fn(n, n, |r, c| 0.5 * (a[(r, c)] + a[(c, r)]));
    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let par = Par::Seq;
    let mut buffer = MemBuffer::new(evd::self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        par,
        Default::default(),
    ));
    evd::self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    )
    .map_err(|_| Error::Singular { what })?;
    Ok(((0..n).map(|i| s[i]).collect(), u))
}

/// `V f(Λ) Vᵀ` of a symmetric positive definite `a`; refused unless every
/// eigenvalue is above `1e-14` of the largest.
fn sym_function(
    a: MatRef<'_, f64>,
    what: &'static str,
    f: impl Fn(f64) -> f64,
) -> Result<Mat<f64>, Error> {
    let (values, v) = eigh(a, what)?;
    let largest = values.last().copied().unwrap_or(0.0);
    if values.is_empty() || values[0].is_nan() || values[0] <= 1e-14 * largest {
        return Err(Error::Singular { what });
    }
    let n = a.nrows();
    let scaled = Mat::<f64>::from_fn(n, n, |r, c| v[(r, c)] * f(values[c]));
    Ok(mul(scaled.as_ref(), v.transpose()))
}

/// The columns of `x` orthonormalized symmetrically in the metric `s`:
/// `x (xᵀ s x)^{-1/2}`.
fn lowdin(s: MatRef<'_, f64>, x: Mat<f64>, what: &'static str) -> Result<Mat<f64>, Error> {
    let metric = mul(x.transpose(), mul(s, x.as_ref()).as_ref());
    let root = sym_function(metric.as_ref(), what, |v| 1.0 / v.sqrt())?;
    Ok(mul(x.as_ref(), root.as_ref()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fb_basis::molecule::Molecule;
    use fb_basis::molecule::atom::{Atom, Element};
    use fb_core::types::Double3;
    use fb_integrals_host::t_kinetic::kinetic;
    use fb_integrals_host::v_potential_en::{PointCharge, potential_en};
    use molecule::Operator;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn pool(threads: usize) -> ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    type Nucleus = (Element, [f64; 3]);

    /// Water and ethylene near equilibrium, in bohr, with the span sizes
    /// that stand for the occupied orbitals and for inactive plus active.
    fn systems() -> [(Vec<Nucleus>, [usize; 2]); 2] {
        [
            (
                vec![
                    (Element::O, [0.0, 0.0, -0.1294]),
                    (Element::H, [0.0, 1.4305, 1.0273]),
                    (Element::H, [0.0, -1.4305, 1.0273]),
                ],
                [5, 7],
            ),
            (
                vec![
                    (Element::C, [0.0, 0.0, 1.2645]),
                    (Element::C, [0.0, 0.0, -1.2645]),
                    (Element::H, [0.0, 1.7456, 2.3375]),
                    (Element::H, [0.0, -1.7456, 2.3375]),
                    (Element::H, [0.0, 1.7456, -2.3375]),
                    (Element::H, [0.0, -1.7456, -2.3375]),
                ],
                [8, 12],
            ),
        ]
    }

    fn distorted(atoms: &[Nucleus], rng: &mut ChaCha8Rng) -> Vec<Nucleus> {
        atoms
            .iter()
            .map(|&(e, p)| (e, p.map(|x| x + rng.random_range(-0.05..0.05))))
            .collect()
    }

    fn charge(e: Element) -> f64 {
        match e {
            Element::H => 1.0,
            Element::C => 6.0,
            Element::O => 8.0,
            _ => unreachable!("the tests' molecules are H, C and O"),
        }
    }

    fn ao(atoms: &[Nucleus]) -> AoBasis {
        let atoms = atoms
            .iter()
            .map(|&(element, [x, y, z])| Atom {
                position: Double3 { x, y, z },
                element,
            })
            .collect();
        AoBasis::new(Molecule::new(atoms, 0, 1), "cc-pVDZ").unwrap()
    }

    fn unpack(o: &[f64], n: usize) -> Mat<f64> {
        Mat::<f64>::from_fn(n, n, |r, c| o[lower_index(r.max(c), r.min(c))])
    }

    fn from_rows(v: &[f64], rows: usize, cols: usize) -> Mat<f64> {
        Mat::<f64>::from_fn(rows, cols, |r, c| v[r * cols + c])
    }

    /// A seeded orthogonal `k×k`: the symmetric orthogonalization of a
    /// seeded matrix.
    fn rotation(k: usize, rng: &mut ChaCha8Rng) -> Mat<f64> {
        let g = Mat::<f64>::from_fn(k, k, |_, _| rng.random_range(-1.0..1.0));
        let id = Mat::<f64>::identity(k, k);
        lowdin(id.as_ref(), g, "a seeded matrix").unwrap()
    }

    /// The `k` lowest eigenvectors of the core Hamiltonian `T + V` in the
    /// `S` metric, turned by a seeded rotation within their span; row-major.
    fn span(ao: &AoBasis, atoms: &[Nucleus], k: usize, rng: &mut ChaCha8Rng) -> Vec<f64> {
        let n = ao.nao();
        let s = unpack(&overlap(ao.basis()), n);
        let charges: Vec<PointCharge> = atoms
            .iter()
            .enumerate()
            .map(|(i, &(e, _))| PointCharge {
                position: ao.nucleus(i).unwrap(),
                charge: charge(e),
            })
            .collect();
        let t = kinetic(ao.basis());
        let v = potential_en(ao.basis(), &charges);
        let h: Vec<f64> = t.iter().zip(&v).map(|(a, b)| a + b).collect();
        let h = unpack(&h, n);
        let x = sym_function(s.as_ref(), "S", |v| 1.0 / v.sqrt()).unwrap();
        let ht = mul(x.as_ref(), mul(h.as_ref(), x.as_ref()).as_ref());
        let (_, u) = eigh(ht.as_ref(), "H").unwrap();
        let c = mul(x.as_ref(), u.as_ref().subcols(0, k));
        let c = mul(c.as_ref(), rotation(k, rng).as_ref());
        to_rows(c.as_ref())
    }

    fn trace(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let n = a.nrows();
        (0..n)
            .flat_map(|r| (0..n).map(move |c| (r, c)))
            .map(|(r, c)| a[(r, c)] * b[(c, r)])
            .sum()
    }

    /// Seeded symmetric densities in the span `O = C Cᵀ`, from the
    /// molecule's own matrices so that they turn with it and do not depend
    /// on the basis of the span: `O V_K O` and `O (V_K O V_L + V_L O V_K) O`
    /// with seeded coefficients, then `+ α O` so that `Tr(D^{AA} S) = 10`
    /// and `Tr(D^{AB} S) = 0` (`Tr(O S) = k`).
    fn densities(ao: &AoBasis, c: &[f64], k: usize, states: usize, seed: u64) -> Densities {
        let n = ao.nao();
        let cm = from_rows(c, n, k);
        let o = mul(cm.as_ref(), cm.transpose());
        let natoms = ao.molecule().atoms().len();
        let vs: Vec<Mat<f64>> = (0..natoms)
            .map(|i| {
                let op = Operator::InverseDistance {
                    center: ao.nucleus(i).unwrap(),
                };
                unpack(&ao.operator(&op), n)
            })
            .collect();
        let sandwich = |m: &Mat<f64>| mul(o.as_ref(), mul(m.as_ref(), o.as_ref()).as_ref());
        let mut family = Vec::new();
        for (i, vk) in vs.iter().enumerate() {
            family.push(sandwich(vk));
            for vl in &vs[i + 1..] {
                let a = mul(vk.as_ref(), mul(o.as_ref(), vl.as_ref()).as_ref());
                let sum = Mat::<f64>::from_fn(n, n, |r, c| a[(r, c)] + a[(c, r)]);
                family.push(sandwich(&sum));
            }
        }
        // Each member at unit `Tr(M S M S)^½`, a scale the turn keeps.
        let s = unpack(&overlap(ao.basis()), n);
        for m in &mut family {
            let ms = mul(m.as_ref(), s.as_ref());
            let scale = trace(&ms, &ms).sqrt();
            *m = Mat::<f64>::from_fn(n, n, |r, c| m[(r, c)] / scale);
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut matrices = Vec::new();
        for a in 0..states {
            for b in a..states {
                let mut d = Mat::<f64>::zeros(n, n);
                for m in &family {
                    let x: f64 = rng.random_range(-1.0..1.0);
                    d = Mat::<f64>::from_fn(n, n, |r, c| d[(r, c)] + x * m[(r, c)]);
                }
                let target = if a == b { 10.0 } else { 0.0 };
                let alpha = (target - trace(&d, &s)) / k as f64;
                let d = Mat::<f64>::from_fn(n, n, |r, c| {
                    0.5 * (d[(r, c)] + d[(c, r)]) + alpha * 0.5 * (o[(r, c)] + o[(c, r)])
                });
                matrices.push(to_rows(d.as_ref()));
            }
        }
        Densities::new(states, n, matrices).unwrap()
    }

    fn max_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    }

    /// Every state pair's population on every atom, `Tr(D S P_K S)`, atom
    /// by atom, each an `N×N` row-major block.
    fn populations(iao: &Iao, d: &Densities) -> Vec<f64> {
        let ops: Vec<Vec<f64>> = iao.projectors().iter().map(|p| iao.operator(p)).collect();
        molecule::contract(&pool(1), d, &ops).concat()
    }

    /// `P_K S P_L = δ_KL P_K`; `Σ_K P_K` the projector onto the IAOs'
    /// span, which holds the orbital span and is its projector when
    /// `k = m`; and the populations of densities in the span sum to
    /// `Tr(D S)`.
    #[test]
    fn projectors_partition_the_span() {
        let mut rng = ChaCha8Rng::seed_from_u64(5002);
        for (atoms, sizes) in systems() {
            let atoms = distorted(&atoms, &mut rng);
            let ao = ao(&atoms);
            let n = ao.nao();
            for k in sizes {
                let c = span(&ao, &atoms, k, &mut rng);
                let iao = Iao::new(&pool(4), &ao, &c, k, Options::default()).unwrap();
                let s = from_rows(iao.overlap(), n, n);
                let ps: Vec<Mat<f64>> = iao
                    .projectors()
                    .iter()
                    .map(|p| from_rows(p, n, n))
                    .collect();
                let mut worst = 0.0_f64;
                for (kk, pk) in ps.iter().enumerate() {
                    for (l, pl) in ps.iter().enumerate() {
                        let psp = mul(pk.as_ref(), mul(s.as_ref(), pl.as_ref()).as_ref());
                        let want = if kk == l {
                            to_rows(pk.as_ref())
                        } else {
                            vec![0.0; n * n]
                        };
                        worst = worst.max(max_diff(&to_rows(psp.as_ref()), &want));
                    }
                }
                assert!(worst < 1e-10, "P_K S P_L − δ P_K up to {worst:e}");

                let all: Vec<usize> = (0..atoms.len()).collect();
                let q = from_rows(&iao.fragment(&all).unwrap(), n, n);
                let qsq = mul(q.as_ref(), mul(s.as_ref(), q.as_ref()).as_ref());
                let idem = max_diff(&to_rows(qsq.as_ref()), &to_rows(q.as_ref()));
                assert!(idem < 1e-10, "Σ P_K S Σ P_K − Σ P_K up to {idem:e}");
                let cm = from_rows(&c, n, k);
                let qsc = mul(q.as_ref(), mul(s.as_ref(), cm.as_ref()).as_ref());
                let holds = max_diff(&to_rows(qsc.as_ref()), &c);
                assert!(holds < 1e-10, "Σ P_K S C − C up to {holds:e}");
                let qs = mul(q.as_ref(), s.as_ref());
                let rank: f64 = (0..n).map(|i| qs[(i, i)]).sum();
                assert!((rank - iao.minao() as f64).abs() < 1e-10, "rank {rank}");
                if k == iao.minao() {
                    let o = mul(cm.as_ref(), cm.transpose());
                    let same = max_diff(&to_rows(q.as_ref()), &to_rows(o.as_ref()));
                    assert!(same < 1e-10, "k = m: Σ P_K − C Cᵀ up to {same:e}");
                }

                let d = densities(&ao, &c, k, 3, 50 + k as u64);
                let pops = populations(&iao, &d);
                let mut worst = 0.0_f64;
                for a in 0..3 {
                    for b in a..3 {
                        let sum: f64 = (0..atoms.len()).map(|kk| pops[kk * 9 + a * 3 + b]).sum();
                        let want = trace(&from_rows(d.get(a, b), n, n), &s);
                        let target = if a == b { 10.0 } else { 0.0 };
                        assert!((want - target).abs() < 1e-9, "Tr(D S) = {want}");
                        worst = worst.max((sum - want).abs());
                    }
                }
                assert!(worst < 1e-10, "Σ_K Tr(D P_K) − Tr(D S) up to {worst:e}");
            }
        }
    }

    /// The populations do not move under a seeded rotation of `C` within
    /// its span, nor under a seeded rigid rotation of the molecule (with
    /// its span and densities); and the IAOs are identical on a 1-thread
    /// and a 4-thread pool.
    #[test]
    fn populations_are_invariant_and_pool_independent() {
        let mut rng = ChaCha8Rng::seed_from_u64(50020);
        for (atoms, sizes) in systems() {
            let atoms = distorted(&atoms, &mut rng);
            let ao0 = ao(&atoms);
            let n = ao0.nao();
            for k in sizes {
                let mut fixed = ChaCha8Rng::seed_from_u64(7 + k as u64);
                let c = span(&ao0, &atoms, k, &mut fixed);
                let one = Iao::new(&pool(1), &ao0, &c, k, Options::default()).unwrap();
                let four = Iao::new(&pool(4), &ao0, &c, k, Options::default()).unwrap();
                assert_eq!(one, four);
                let d = densities(&ao0, &c, k, 3, 60 + k as u64);
                let base = populations(&one, &d);

                // C R within the span: the same densities.
                let r = rotation(k, &mut rng);
                let cr = to_rows(mul(from_rows(&c, n, k).as_ref(), r.as_ref()).as_ref());
                let turned = Iao::new(&pool(4), &ao0, &cr, k, Options::default()).unwrap();
                let dc = max_diff(&base, &populations(&turned, &d));
                assert!(dc < 1e-10, "populations under C → C R: {dc:e}");

                // The molecule turned rigidly about the origin; its span and
                // densities are rebuilt from its own matrices.
                let q: [f64; 4] = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
                let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
                let [w, x, y, z] = q.map(|c| c / norm);
                let rot = [
                    [
                        1.0 - 2.0 * (y * y + z * z),
                        2.0 * (x * y - w * z),
                        2.0 * (x * z + w * y),
                    ],
                    [
                        2.0 * (x * y + w * z),
                        1.0 - 2.0 * (x * x + z * z),
                        2.0 * (y * z - w * x),
                    ],
                    [
                        2.0 * (x * z - w * y),
                        2.0 * (y * z + w * x),
                        1.0 - 2.0 * (x * x + y * y),
                    ],
                ];
                let moved: Vec<Nucleus> = atoms
                    .iter()
                    .map(|&(e, v)| {
                        (
                            e,
                            std::array::from_fn(|i| (0..3).map(|j| rot[i][j] * v[j]).sum()),
                        )
                    })
                    .collect();
                let ao1 = ao(&moved);
                let mut fixed = ChaCha8Rng::seed_from_u64(7 + k as u64);
                let c1 = span(&ao1, &moved, k, &mut fixed);
                let iao1 = Iao::new(&pool(4), &ao1, &c1, k, Options::default()).unwrap();
                let d1 = densities(&ao1, &c1, k, 3, 60 + k as u64);
                let dm = max_diff(&base, &populations(&iao1, &d1));
                assert!(dm < 1e-10, "populations under a rigid rotation: {dm:e}");
            }
        }
    }

    #[test]
    fn refusals_and_the_stack() {
        let mut rng = ChaCha8Rng::seed_from_u64(50021);
        let (atoms, _) = systems()[0].clone();
        let ao = ao(&atoms);
        let n = ao.nao();
        let p = pool(2);

        // Wider than minao's 7 functions on water.
        let c = span(&ao, &atoms, 8, &mut rng);
        assert_eq!(
            Iao::new(&p, &ao, &c, 8, Options::default()),
            Err(Error::Dimension { span: 8, minao: 7 })
        );
        assert!(matches!(
            Iao::new(&p, &ao, &c[..n], 2, Options::default()),
            Err(Error::Shape { .. })
        ));
        let c5 = span(&ao, &atoms, 5, &mut rng);
        let doubled: Vec<f64> = c5.iter().map(|x| 2.0 * x).collect();
        assert!(matches!(
            Iao::new(&p, &ao, &doubled, 5, Options::default()),
            Err(Error::NotOrthonormal { .. })
        ));

        // A direction with no overlap with minao: S21 v = 0, normalized.
        let minao = AoBasis::new(ao.molecule().clone(), MINAO).unwrap();
        let m = minao.nao();
        let full = unpack(&overlap(&concatenated(ao.basis(), minao.basis())), n + m);
        let s12 = Mat::<f64>::from_fn(n, m, |r, c| full[(r, n + c)]);
        let s1 = Mat::<f64>::from_fn(n, n, |r, c| full[(r, c)]);
        let g = mul(s12.transpose(), s12.as_ref());
        let g_inv = sym_function(g.as_ref(), "S21 S12", |x| 1.0 / x).unwrap();
        let u = Mat::<f64>::from_fn(n, 1, |_, _| rng.random_range(-1.0..1.0));
        let back = mul(
            s12.as_ref(),
            mul(g_inv.as_ref(), mul(s12.transpose(), u.as_ref()).as_ref()).as_ref(),
        );
        let v = Mat::<f64>::from_fn(n, 1, |r, _| u[(r, 0)] - back[(r, 0)]);
        let v = lowdin(s1.as_ref(), v, "v").unwrap();
        match Iao::new(&p, &ao, &to_rows(v.as_ref()), 1, Options::default()) {
            Err(Error::Projection {
                smallest,
                threshold,
            }) => {
                assert!(smallest < 1e-6, "smallest {smallest:e}");
                assert_eq!(threshold, 1e-6);
            }
            other => panic!("expected a refused projection, got {other:?}"),
        }

        // The fragment stack: O against the two H, on water's occupied span.
        let iao = Iao::new(&p, &ao, &c5, 5, Options::default()).unwrap();
        assert_eq!(iao.span(), 5);
        assert_eq!(iao.atom_orbitals(), &[0..5, 5..6, 6..7]);
        assert_eq!(iao.fragment(&[3]), Err(Error::Atom { index: 3, atoms: 3 }));
        let d = densities(&ao, &c5, 5, 2, 70);
        assert_eq!(
            population_stack(&p, &iao, &d, &[vec![0, 4]], vec![1.0]),
            Err(molecule::Error::Atom { index: 4, atoms: 3 })
        );
        let stack = population_stack(&p, &iao, &d, &[vec![0], vec![1, 2]], vec![1.0, 1.0]).unwrap();
        for a in 0..2 {
            for b in 0..2 {
                let total = stack.matrices()[0][a * 2 + b] + stack.matrices()[1][a * 2 + b];
                let want = if a == b { 10.0 } else { 0.0 };
                assert!((total - want).abs() < 1e-10, "({a}, {b}): {total}");
            }
        }
    }
}
