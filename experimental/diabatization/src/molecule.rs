//! The one-electron operator stacks of a real molecule (`note.md` §6): the
//! Boys dipoles `x, y, z` about an origin and the atom-centred
//! `1/|r − R_K|`, each contracted with the states' one-particle (transition)
//! densities into the state-space matrices [`Stack`] maximizes.
//!
//! Three pieces, each usable alone:
//!
//! - [`AoBasis`]: a molecule and a carried basis resolved by name and placed
//!   on it, through the tree's device-free `fb-basis` and `fb-io`.
//! - [`AoBasis::operators`]: the AO matrices of a list of [`Operator`]s from
//!   `fb-integrals-host`, each a packed lower triangle, computed in parallel
//!   over the list on the caller's pool.
//! - [`contract`]: `O^k_AB = Tr(D^{AB} o^k)` for every operator k and pair
//!   `A ≤ B` of [`Densities`], in parallel over k.
//!
//! [`boys_stack`] and [`phi_stack`] are the two schemes put together.
//!
//! Every AO operator is a packed lower triangle, `(μ, ν)`, `ν ≤ μ`, at
//! [`lower_index`]`(μ, ν)` = `μ(μ + 1)/2 + ν`, `n(n + 1)/2` values for
//! `n = nao`, the layout `fb-integrals-host` returns. Every AO density is a
//! full row-major `n×n` matrix; every state-space matrix a row-major `N×N`.
//! Positions are in bohr.

use std::fmt;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::primitives::lower_index;
use fb_integrals_host::r_moment::moment_into;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::v_potential_en::{PointCharge, potential_en};
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::functional::{self, Stack};

/// Why a basis, a density set or a stack was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The basis did not resolve by name, or does not cover the molecule.
    Basis(fb_core::error_handling::Error),
    /// `N` is zero, or the number of densities is not `N(N + 1)/2`.
    Count { states: usize, densities: usize },
    /// Density `p` (in [`Densities::pair_index`] order) is not `nao²` long.
    Shape { p: usize, len: usize, nao: usize },
    /// Density `p` is not symmetric to 1e-12 relative to its largest entry.
    Asymmetric { p: usize, deviation: f64 },
    /// The densities are over `densities` AOs and the basis has `basis`.
    Nao { densities: usize, basis: usize },
    /// A chosen nucleus is not an atom of the molecule.
    Atom { index: usize, atoms: usize },
    /// The state-space stack was refused.
    Stack(functional::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Basis(e) => write!(f, "the basis: {e}"),
            Error::Count { states, densities } => write!(
                f,
                "{densities} densities for {states} states (need N(N + 1)/2, N ≥ 1)"
            ),
            Error::Shape { p, len, nao } => {
                write!(f, "density {p} has {len} entries, not {nao}²")
            }
            Error::Asymmetric { p, deviation } => write!(
                f,
                "density {p} is not symmetric (|D − Dᵀ| up to {deviation:e})"
            ),
            Error::Nao { densities, basis } => write!(
                f,
                "the densities are over {densities} AOs, the basis has {basis}"
            ),
            Error::Atom { index, atoms } => {
                write!(f, "nucleus {index} chosen from a molecule of {atoms} atoms")
            }
            Error::Stack(e) => write!(f, "the stack: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// A molecule and a carried basis placed on it, primitive-normalized as the
/// host integrals take it.
#[derive(Clone, Debug)]
pub struct AoBasis {
    molecule: Molecule,
    basis: BasisSet,
}

impl AoBasis {
    /// Resolve `basis` by name (or path, as `fb_io::basis::resolve_basis`
    /// takes it) and place it on `molecule`.
    pub fn new(molecule: Molecule, basis: &str) -> Result<AoBasis, Error> {
        let basis = fb_io::basis::resolve_basis(basis)
            .map_err(Error::Basis)?
            .primitive_normalized()
            .place(&molecule)
            .map_err(Error::Basis)?;
        Ok(AoBasis { molecule, basis })
    }

    /// The molecule.
    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }

    /// The placed basis.
    pub fn basis(&self) -> &BasisSet {
        &self.basis
    }

    /// The number of (spherical) AOs, `n`.
    pub fn nao(&self) -> usize {
        self.basis.nao_sphe() as usize
    }

    /// Nucleus `index`'s position, in bohr.
    pub fn nucleus(&self, index: usize) -> Result<[f64; 3], Error> {
        let atoms = self.molecule.atoms();
        let atom = atoms.get(index).ok_or(Error::Atom {
            index,
            atoms: atoms.len(),
        })?;
        Ok([atom.position.x, atom.position.y, atom.position.z])
    }

    /// One operator's AO matrix, a packed lower triangle.
    pub fn operator(&self, op: &Operator) -> Vec<f64> {
        let n = self.nao();
        match *op {
            Operator::Overlap => overlap(&self.basis),
            Operator::Dipole { origin, axis } => {
                assert!(axis < 3, "a dipole axis is 0, 1 or 2");
                let mut full = vec![0.0; 3 * n * n];
                moment_into(&self.basis, origin, 1, &mut full);
                // Component `axis` is the n×n matrix at axis·n², symmetric.
                let m = &full[axis * n * n..(axis + 1) * n * n];
                let mut packed = vec![0.0; lower_index(n, 0)];
                for mu in 0..n {
                    for nu in 0..=mu {
                        packed[lower_index(mu, nu)] = m[mu + n * nu];
                    }
                }
                packed
            }
            Operator::InverseDistance { center } => {
                // potential_en is −Σ_C Z_C <μ|1/|r − C||ν>: one unit charge,
                // and the sign undone.
                let unit = [PointCharge {
                    position: center,
                    charge: 1.0,
                }];
                let mut v = potential_en(&self.basis, &unit);
                for x in &mut v {
                    *x = -*x;
                }
                v
            }
        }
    }

    /// The AO matrices of `ops`, in their order, each a packed lower
    /// triangle; one task per operator on `pool`, collected by index (each
    /// integral's own tasks run on `pool` too).
    ///
    /// # Panics
    ///
    /// If an [`Operator::Dipole`]'s axis is past 2.
    pub fn operators(&self, pool: &ThreadPool, ops: &[Operator]) -> Vec<Vec<f64>> {
        pool.install(|| ops.par_iter().map(|op| self.operator(op)).collect())
    }
}

/// A one-electron operator whose AO matrix [`AoBasis::operator`] computes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Operator {
    /// The overlap, `1`.
    Overlap,
    /// The position `(r − O)_axis`, `axis` 0, 1, 2 for x, y, z, about
    /// `origin`.
    Dipole { origin: [f64; 3], axis: usize },
    /// `1/|r − center|`, positive.
    InverseDistance { center: [f64; 3] },
}

/// The states' one-particle (transition) densities in the AO basis,
/// `D^{AB}` for `A ≤ B`, each symmetric in the AO indices.
#[derive(Clone, Debug, PartialEq)]
pub struct Densities {
    states: usize,
    nao: usize,
    matrices: Vec<Vec<f64>>,
}

impl Densities {
    /// `N` states' densities over `nao` AOs: `matrices[pair_index(N, A, B)]`
    /// is `D^{AB}`, `A ≤ B`, row-major `nao×nao`, symmetric to 1e-12
    /// relative to its largest entry.
    pub fn new(states: usize, nao: usize, matrices: Vec<Vec<f64>>) -> Result<Densities, Error> {
        if states == 0 || matrices.len() != states * (states + 1) / 2 {
            return Err(Error::Count {
                states,
                densities: matrices.len(),
            });
        }
        for (p, d) in matrices.iter().enumerate() {
            if d.len() != nao * nao {
                return Err(Error::Shape {
                    p,
                    len: d.len(),
                    nao,
                });
            }
            let scale = d.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
            let mut deviation = 0.0_f64;
            for r in 0..nao {
                for c in 0..r {
                    deviation = deviation.max((d[r * nao + c] - d[c * nao + r]).abs());
                }
            }
            if deviation.is_nan() || deviation > 1e-12 * scale {
                return Err(Error::Asymmetric { p, deviation });
            }
        }
        Ok(Densities {
            states,
            nao,
            matrices,
        })
    }

    /// Where `D^{AB}`, `A ≤ B < N`, sits: the pairs `(0,0), (0,1), …,
    /// (0,N−1), (1,1), …`, row by row of the upper triangle.
    ///
    /// # Panics
    ///
    /// If `a > b` or `b ≥ states`.
    pub fn pair_index(states: usize, a: usize, b: usize) -> usize {
        assert!(a <= b && b < states, "a pair A ≤ B < N");
        a * states - a * (a + 1) / 2 + b
    }

    /// `N`.
    pub fn states(&self) -> usize {
        self.states
    }

    /// The number of AOs.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// `D^{AB}` (`A ≤ B`), row-major.
    ///
    /// # Panics
    ///
    /// If `a > b` or `b ≥ N`.
    pub fn get(&self, a: usize, b: usize) -> &[f64] {
        &self.matrices[Densities::pair_index(self.states, a, b)]
    }

    /// Every `D^{AB}` in [`Densities::pair_index`] order.
    pub fn matrices(&self) -> &[Vec<f64>] {
        &self.matrices
    }
}

/// `Tr(D o)` for a full row-major `D` and a symmetric `o` given as its
/// packed lower triangle: `Σ_μ D_μμ o_μμ + Σ_{ν<μ} (D_μν + D_νμ) o_μν`,
/// row by row.
fn trace(d: &[f64], o: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for mu in 0..n {
        let row = &o[lower_index(mu, 0)..=lower_index(mu, mu)];
        let mut part = d[mu * n + mu] * row[mu];
        for (nu, &x) in row[..mu].iter().enumerate() {
            part += (d[mu * n + nu] + d[nu * n + mu]) * x;
        }
        sum += part;
    }
    sum
}

/// `O^k_AB = Tr(D^{AB} o^k)` for each packed AO operator `o^k`: one
/// symmetric row-major `N×N` matrix per operator, in their order, one task
/// per operator on `pool`, collected by index.
///
/// # Panics
///
/// If an operator is not `nao(nao + 1)/2` long.
pub fn contract(pool: &ThreadPool, densities: &Densities, operators: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (states, n) = (densities.states, densities.nao);
    assert!(
        operators.iter().all(|o| o.len() == lower_index(n, 0)),
        "every operator is a packed nao(nao + 1)/2 triangle"
    );
    pool.install(|| {
        operators
            .par_iter()
            .map(|o| {
                let mut m = vec![0.0; states * states];
                for a in 0..states {
                    for b in a..states {
                        let x = trace(densities.get(a, b), o, n);
                        m[a * states + b] = x;
                        m[b * states + a] = x;
                    }
                }
                m
            })
            .collect()
    })
}

/// The stack of `ops`, with `weights`: the operators computed and
/// contracted on `pool`.
pub fn stack(
    pool: &ThreadPool,
    ao: &AoBasis,
    densities: &Densities,
    ops: &[Operator],
    weights: Vec<f64>,
) -> Result<Stack, Error> {
    if densities.nao != ao.nao() {
        return Err(Error::Nao {
            densities: densities.nao,
            basis: ao.nao(),
        });
    }
    let operators = ao.operators(pool, ops);
    let matrices = contract(pool, densities, &operators);
    Stack::new(densities.states, matrices, weights).map_err(Error::Stack)
}

/// Boys: the dipoles `x, y, z` about `origin`, weight 1 each.
pub fn boys_stack(
    pool: &ThreadPool,
    ao: &AoBasis,
    densities: &Densities,
    origin: [f64; 3],
) -> Result<Stack, Error> {
    let ops: Vec<Operator> = (0..3)
        .map(|axis| Operator::Dipole { origin, axis })
        .collect();
    stack(pool, ao, densities, &ops, vec![1.0; 3])
}

/// Atom-centred Φ: `1/|r − R_K|` at each nucleus of `nuclei` (atom indices,
/// in their order), every one with weight `beta`.
pub fn phi_stack(
    pool: &ThreadPool,
    ao: &AoBasis,
    densities: &Densities,
    nuclei: &[usize],
    beta: f64,
) -> Result<Stack, Error> {
    let ops = nuclei
        .iter()
        .map(|&k| {
            ao.nucleus(k)
                .map(|center| Operator::InverseDistance { center })
        })
        .collect::<Result<Vec<_>, _>>()?;
    stack(pool, ao, densities, &ops, vec![beta; ops.len()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::Options;
    use fb_basis::molecule::atom::{Atom, Element};
    use fb_core::types::Double3;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn pool(threads: usize) -> ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    /// An element at a position, in bohr.
    type Nucleus = (Element, [f64; 3]);

    /// Water and ethylene near equilibrium, in bohr, and the electron count
    /// each state's density carries.
    fn systems() -> [(Vec<Nucleus>, f64); 2] {
        [
            (
                vec![
                    (Element::O, [0.0, 0.0, -0.1294]),
                    (Element::H, [0.0, 1.4305, 1.0273]),
                    (Element::H, [0.0, -1.4305, 1.0273]),
                ],
                10.0,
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
                16.0,
            ),
        ]
    }

    /// The atoms moved by up to 0.05 bohr per coordinate, seeded.
    fn distorted(atoms: &[Nucleus], rng: &mut ChaCha8Rng) -> Vec<Nucleus> {
        atoms
            .iter()
            .map(|&(e, p)| (e, p.map(|x| x + rng.random_range(-0.05..0.05))))
            .collect()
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

    fn unpack(o: &[f64], n: usize) -> Vec<f64> {
        let mut m = vec![0.0; n * n];
        for mu in 0..n {
            for nu in 0..=mu {
                m[mu * n + nu] = o[lower_index(mu, nu)];
                m[nu * n + mu] = o[lower_index(mu, nu)];
            }
        }
        m
    }

    fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut c = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..n {
                let x = a[i * n + k];
                for j in 0..n {
                    c[i * n + j] += x * b[k * n + j];
                }
            }
        }
        c
    }

    /// The inverse of a symmetric positive definite matrix, by Gauss-Jordan.
    fn inverse(a: &[f64], n: usize) -> Vec<f64> {
        let mut m = a.to_vec();
        let mut inv = vec![0.0; n * n];
        for i in 0..n {
            inv[i * n + i] = 1.0;
        }
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&i, &j| m[i * n + col].abs().total_cmp(&m[j * n + col].abs()))
                .unwrap();
            for c in 0..n {
                m.swap(col * n + c, pivot * n + c);
                inv.swap(col * n + c, pivot * n + c);
            }
            let p = m[col * n + col];
            for c in 0..n {
                m[col * n + c] /= p;
                inv[col * n + c] /= p;
            }
            for r in 0..n {
                if r != col {
                    let f = m[r * n + col];
                    if f != 0.0 {
                        for c in 0..n {
                            m[r * n + c] -= f * m[col * n + c];
                            inv[r * n + c] -= f * inv[col * n + c];
                        }
                    }
                }
            }
        }
        // Symmetrize away the rounding.
        let mut sym = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                sym[i * n + j] = 0.5 * (inv[i * n + j] + inv[j * n + i]);
            }
        }
        sym
    }

    /// `Tr(A B)` by a plain double loop over the AO indices.
    fn plain_trace(a: &[f64], b: &[f64], n: usize) -> f64 {
        let mut sum = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                sum += a[mu * n + nu] * b[nu * n + mu];
            }
        }
        sum
    }

    /// Seeded symmetric densities for N states, built from the molecule's
    /// own matrices so that a rigid rotation carries them along
    /// (`note.md` §6): `D = Σ_j c_j M_j` over `M = S⁻¹ V_K S⁻¹` and
    /// `S⁻¹ (V_K S⁻¹ V_L + V_L S⁻¹ V_K) S⁻¹`, `V_K` the unit `1/|r − R_K|`,
    /// with seeded `c_j ∈ [−1, 1]`; then `D^{AB} += α S⁻¹` so that
    /// `Tr(D^{AA} S) = electrons` and `Tr(D^{AB} S) = 0`.
    fn densities(ao: &AoBasis, states: usize, electrons: f64, seed: u64) -> Densities {
        let p = pool(4);
        let n = ao.nao();
        let natoms = ao.molecule().atoms().len();
        let mut ops = vec![Operator::Overlap];
        for k in 0..natoms {
            ops.push(Operator::InverseDistance {
                center: ao.nucleus(k).unwrap(),
            });
        }
        let full: Vec<Vec<f64>> = ao
            .operators(&p, &ops)
            .iter()
            .map(|o| unpack(o, n))
            .collect();
        let s = &full[0];
        let sinv = inverse(s, n);
        let vs: Vec<Vec<f64>> = full[1..].iter().map(|v| matmul(v, &sinv, n)).collect();
        let mut family = Vec::new();
        for (k, vk) in vs.iter().enumerate() {
            family.push(matmul(&sinv, vk, n));
            for vl in &vs[k + 1..] {
                let mut sum = matmul(vk, vl, n);
                let other = matmul(vl, vk, n);
                for (x, y) in sum.iter_mut().zip(&other) {
                    *x += y;
                }
                family.push(matmul(&sinv, &sum, n));
            }
        }
        // Each member at unit largest entry, so the seeds weigh them alike.
        for m in &mut family {
            let scale = m.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
            for x in m.iter_mut() {
                *x /= scale;
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut matrices = Vec::new();
        for a in 0..states {
            for b in a..states {
                let mut d = vec![0.0; n * n];
                for m in &family {
                    let c: f64 = rng.random_range(-1.0..1.0);
                    for (x, y) in d.iter_mut().zip(m) {
                        *x += c * y;
                    }
                }
                let target = if a == b { electrons } else { 0.0 };
                let alpha = (target - plain_trace(&d, s, n)) / n as f64;
                for (x, y) in d.iter_mut().zip(&sinv) {
                    *x += alpha * y;
                }
                // Exactly symmetric: the products above are to rounding.
                for i in 0..n {
                    for j in 0..i {
                        let mean = 0.5 * (d[i * n + j] + d[j * n + i]);
                        d[i * n + j] = mean;
                        d[j * n + i] = mean;
                    }
                }
                matrices.push(d);
            }
        }
        Densities::new(states, n, matrices).unwrap()
    }

    fn max_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    }

    /// The traces hold the projection the tests rely on.
    fn check_traces(ao: &AoBasis, d: &Densities, electrons: f64) {
        let n = ao.nao();
        let s = unpack(&ao.operator(&Operator::Overlap), n);
        for a in 0..d.states() {
            for b in a..d.states() {
                let t = plain_trace(d.get(a, b), &s, n);
                let target = if a == b { electrons } else { 0.0 };
                assert!((t - target).abs() < 1e-9, "Tr(D^{a}{b} S) = {t}");
            }
        }
    }

    /// (a) Each Φ entry is minus the derivative in the point charge `q` of
    /// `Tr(D^{AB} V(q at R_K))`, by a central difference: V is linear in q,
    /// so the stencil is exact and the bar is rounding.
    #[test]
    fn phi_is_the_charge_derivative_of_the_attraction() {
        let mut rng = ChaCha8Rng::seed_from_u64(4999);
        for (seed, (atoms, electrons)) in systems().into_iter().enumerate() {
            let ao = ao(&distorted(&atoms, &mut rng));
            let n = ao.nao();
            let d = densities(&ao, 3, electrons, 100 + seed as u64);
            check_traces(&ao, &d, electrons);
            let natoms = atoms.len();
            let nuclei: Vec<usize> = (0..natoms).collect();
            let phi = phi_stack(&pool(4), &ao, &d, &nuclei, 0.7).unwrap();
            assert!(phi.weights().iter().all(|&w| w == 0.7));
            let h = 0.5;
            let mut worst = 0.0_f64;
            for k in 0..natoms {
                let at = |q: f64| {
                    let charge = [PointCharge {
                        position: ao.nucleus(k).unwrap(),
                        charge: q,
                    }];
                    unpack(&potential_en(ao.basis(), &charge), n)
                };
                let (plus, minus) = (at(h), at(-h));
                for a in 0..3 {
                    for b in a..3 {
                        let dab = d.get(a, b);
                        let fd =
                            -(plain_trace(dab, &plus, n) - plain_trace(dab, &minus, n)) / (2.0 * h);
                        let entry = phi.matrices()[k][a * 3 + b];
                        worst = worst.max((entry - fd).abs());
                    }
                }
            }
            assert!(worst < 1e-10, "Φ against the charge derivative: {worst:e}");
        }
    }

    /// The stack against a plain double loop over the AO indices, and
    /// identical on a 1-thread and a 4-thread pool.
    #[test]
    fn stack_matches_a_plain_loop_on_any_pool() {
        let mut rng = ChaCha8Rng::seed_from_u64(49990);
        for (seed, (atoms, electrons)) in systems().into_iter().enumerate() {
            let ao = ao(&distorted(&atoms, &mut rng));
            let n = ao.nao();
            let d = densities(&ao, 3, electrons, 200 + seed as u64);
            let origin = [0.3, -0.2, 0.1];
            let nuclei: Vec<usize> = (0..atoms.len()).collect();
            for threads in [1, 4] {
                let boys = boys_stack(&pool(threads), &ao, &d, origin).unwrap();
                let phi = phi_stack(&pool(threads), &ao, &d, &nuclei, 1.0).unwrap();
                let mut ops: Vec<Operator> = (0..3)
                    .map(|axis| Operator::Dipole { origin, axis })
                    .collect();
                ops.extend(nuclei.iter().map(|&k| Operator::InverseDistance {
                    center: ao.nucleus(k).unwrap(),
                }));
                let got: Vec<&Vec<f64>> = boys.matrices().iter().chain(phi.matrices()).collect();
                for (op, m) in ops.iter().zip(&got) {
                    let o = unpack(&ao.operator(op), n);
                    for a in 0..3 {
                        for b in 0..3 {
                            let dab = d.get(a.min(b), a.max(b));
                            let want = plain_trace(dab, &o, n);
                            let x = m[a * 3 + b];
                            assert!(
                                (x - want).abs() <= 1e-12 * want.abs().max(1.0),
                                "{op:?} ({a}, {b}): {x} against {want}"
                            );
                        }
                    }
                }
            }
            let one = (
                boys_stack(&pool(1), &ao, &d, origin).unwrap(),
                phi_stack(&pool(1), &ao, &d, &nuclei, 1.0).unwrap(),
            );
            let four = (
                boys_stack(&pool(4), &ao, &d, origin).unwrap(),
                phi_stack(&pool(4), &ao, &d, &nuclei, 1.0).unwrap(),
            );
            assert_eq!(one, four);
        }
    }

    /// Boys' `U` moves by under 1e-10 when the origin shifts by a seeded
    /// vector, and when the molecule turns rigidly with its densities.
    #[test]
    fn boys_u_is_origin_and_rotation_independent() {
        let mut rng = ChaCha8Rng::seed_from_u64(49991);
        let p = pool(4);
        for (seed, (atoms, electrons)) in systems().into_iter().enumerate() {
            let atoms = distorted(&atoms, &mut rng);
            let ao0 = ao(&atoms);
            let d0 = densities(&ao0, 3, electrons, 300 + seed as u64);
            check_traces(&ao0, &d0, electrons);
            let base = boys_stack(&p, &ao0, &d0, [0.0; 3])
                .unwrap()
                .maximize(None, Options::default())
                .unwrap();

            // The origin moved: each dipole matrix moves by −c_k Tr(D S)·1.
            let shift: [f64; 3] = std::array::from_fn(|_| rng.random_range(-2.0..2.0));
            let shifted = boys_stack(&p, &ao0, &d0, shift)
                .unwrap()
                .maximize(None, Options::default())
                .unwrap();
            let du = max_diff(&base.u, &shifted.u);
            assert!(du < 1e-10, "U under an origin shift: {du:e}");

            // A seeded rotation, from a normalized random quaternion, about
            // the origin; the densities are rebuilt from the turned
            // molecule's own matrices with the same seeds.
            let q: [f64; 4] = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
            let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let [w, x, y, z] = q.map(|c| c / norm);
            let r = [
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
            let turned: Vec<Nucleus> = atoms
                .iter()
                .map(|&(e, v)| {
                    (
                        e,
                        std::array::from_fn(|i| (0..3).map(|j| r[i][j] * v[j]).sum()),
                    )
                })
                .collect();
            let ao1 = ao(&turned);
            let d1 = densities(&ao1, 3, electrons, 300 + seed as u64);
            let rotated = boys_stack(&p, &ao1, &d1, [0.0; 3])
                .unwrap()
                .maximize(None, Options::default())
                .unwrap();
            let du = max_diff(&base.u, &rotated.u);
            assert!(du < 1e-10, "U under a rotation: {du:e}");
            assert!((base.f - rotated.f).abs() < 1e-10 * base.f.abs().max(1.0));
        }
    }

    #[test]
    fn refusals() {
        let ao = ao(&systems()[0].0);
        let n = ao.nao();
        assert!(matches!(
            AoBasis::new(ao.molecule().clone(), "no-such-basis"),
            Err(Error::Basis(_))
        ));
        assert_eq!(
            Densities::new(2, n, vec![vec![0.0; n * n]; 2]),
            Err(Error::Count {
                states: 2,
                densities: 2
            })
        );
        assert!(matches!(
            Densities::new(1, n, vec![vec![0.0; n]]),
            Err(Error::Shape { p: 0, .. })
        ));
        let mut d = vec![0.0; n * n];
        d[1] = 1.0;
        assert!(matches!(
            Densities::new(1, n, vec![d]),
            Err(Error::Asymmetric { p: 0, .. })
        ));
        let small = Densities::new(1, 2, vec![vec![0.0; 4]]).unwrap();
        assert_eq!(
            boys_stack(&pool(1), &ao, &small, [0.0; 3]),
            Err(Error::Nao {
                densities: 2,
                basis: n
            })
        );
        let d = Densities::new(1, n, vec![vec![0.0; n * n]]).unwrap();
        assert_eq!(
            phi_stack(&pool(1), &ao, &d, &[3], 1.0),
            Err(Error::Atom { index: 3, atoms: 3 })
        );
        assert_eq!(Densities::pair_index(3, 0, 0), 0);
        assert_eq!(Densities::pair_index(3, 0, 2), 2);
        assert_eq!(Densities::pair_index(3, 1, 1), 3);
        assert_eq!(Densities::pair_index(3, 2, 2), 5);
    }
}
