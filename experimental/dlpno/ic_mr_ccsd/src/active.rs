//! The active reduced density matrices to rank 5 and an operator on the CI
//! vector (#6315), dense, for at most [`MAX_ORBITALS`] active orbitals.
//!
//! - [`ActiveSpace`]: the determinants of `(N_α, N_β)` electrons in `n`
//!   orbitals, in PySCF's order and signs, and `E_tu` on a vector of them;
//! - [`ActiveSpace::rdms`]: Γ1 to Γ5, normal-ordered and spin-summed;
//! - [`ActiveSpace::operator`]: `Σ_n Σ W_n e_n` as a matrix;
//! - [`right_root`]: the root of a nonsymmetric matrix nearest a vector.
//!
//! Both of the middle two are products over one intermediate, the states
//! with k electrons taken out. `notes/active.md` is the account.
//!
//! **Layouts**, column-major throughout. A CI vector is `c[a + n_a b]` over
//! the α and β strings, each spin's ascending as bitmasks: PySCF's
//! `(α, β)` array as `read_npy` gives it. A rank-k tensor is
//! `[p1, q1, …, pk, qk]`, the first label fastest; Γ, but not W, is the same
//! read either way round.

use contracts::debug_requires;
use faer::MatRef;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};

use fb_dlpno_ccsd::linalg::{add, matmul};

/// The most active orbitals: Γ5 is 8 MB at four and 484 MB at six.
pub const MAX_ORBITALS: usize = 4;

/// The highest rank of [`ActiveSpace::rdms`].
pub const MAX_RANK: usize = 5;

/// The largest imaginary part, hartree, of a root taken as real.
const IMAGINARY: f64 = 1e-10;

/// One spin's strings of `n` electrons, bit p orbital p, ascending.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Strings {
    masks: Vec<usize>,
    /// The position of a mask in `masks`; meaningless for one not there.
    index: [usize; 1 << MAX_ORBITALS],
}

impl Strings {
    fn new(n_orb: usize, n: usize) -> Strings {
        let masks: Vec<usize> = (0..1usize << n_orb)
            .filter(|mask| mask.count_ones() as usize == n)
            .collect();
        let mut index = [0; 1 << MAX_ORBITALS];
        for (k, &mask) in masks.iter().enumerate() {
            index[mask] = k;
        }
        Strings { masks, index }
    }
}

/// The parity of the electrons of `mask` below orbital `q`, as a sign.
fn sign(mask: usize, q: usize) -> f64 {
    if (mask & ((1 << q) - 1)).count_ones() % 2 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// `mask` without its electron in orbital `q`; `None` if q is empty.
fn removed(mask: usize, q: usize) -> Option<usize> {
    (mask & (1 << q) != 0).then_some(mask ^ (1 << q))
}

/// States with k electrons taken out, one sequence of k spins:
/// `q_k … q_1|c⟩` at `[determinant, q_1, …, q_k, c]`, several c at once.
struct Annihilated {
    /// The electrons left, α and β.
    nelec: [usize; 2],
    data: Vec<f64>,
}

/// The determinants of the CAS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveSpace {
    n_orb: usize,
    nelec: [usize; 2],
    /// The strings of 0 to `n_orb` electrons.
    strings: Vec<Strings>,
}

impl ActiveSpace {
    /// `nelec` = (N_α, N_β) electrons in `n_orb` active orbitals. None at all
    /// is a space of one determinant.
    ///
    /// # Errors
    ///
    /// [`Error::config`] for more than [`MAX_ORBITALS`] orbitals, or more
    /// electrons of one spin than orbitals.
    pub fn new(n_orb: usize, nelec: (usize, usize)) -> Result<ActiveSpace> {
        if n_orb > MAX_ORBITALS {
            return Err(Error::config(format!(
                "{n_orb} active orbitals: the limit is {MAX_ORBITALS}, whose fifth-rank \
                 density matrix is held whole"
            )));
        }
        if nelec.0.max(nelec.1) > n_orb {
            return Err(Error::config(format!(
                "{nelec:?} active electrons do not fit {n_orb} orbitals"
            )));
        }
        Ok(ActiveSpace {
            n_orb,
            nelec: [nelec.0, nelec.1],
            strings: (0..=n_orb).map(|n| Strings::new(n_orb, n)).collect(),
        })
    }

    /// Active orbitals.
    #[must_use]
    pub fn n_orb(&self) -> usize {
        self.n_orb
    }

    /// Active electrons, both spins.
    #[must_use]
    pub fn n_elec(&self) -> usize {
        self.nelec[0] + self.nelec[1]
    }

    /// The α strings and the β strings: a CI vector's shape.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        let [a, b] = self.shape_of(self.nelec);
        (a, b)
    }

    /// Determinants, a CI vector's length.
    #[must_use]
    #[expect(clippy::len_without_is_empty, reason = "it holds at least one")]
    pub fn len(&self) -> usize {
        let (a, b) = self.shape();
        a * b
    }

    fn shape_of(&self, nelec: [usize; 2]) -> [usize; 2] {
        nelec.map(|n| self.strings[n].masks.len())
    }

    /// `E_tu|c⟩ = Σ_σ t†_σ u_σ|c⟩`.
    #[debug_requires(eq!(ci.len(), self.len()), "ci is over the determinants")]
    #[debug_requires(lt!(t, self.n_orb()) && lt!(u, self.n_orb()), "t and u are active")]
    #[must_use]
    pub fn excite(&self, t: usize, u: usize, ci: &[f64]) -> Vec<f64> {
        let (n_a, n_b) = self.shape();
        let mut out = vec![0.0; ci.len()];
        // A string's place is stride × its index, the other spin's running
        // over `others` places.
        for (n, stride, others) in [
            (self.nelec[0], 1, (n_b, n_a)),
            (self.nelec[1], n_a, (n_a, 1)),
        ] {
            let strings = &self.strings[n];
            for (from, &mask) in strings.masks.iter().enumerate() {
                let Some(rest) = removed(mask, u) else {
                    continue;
                };
                if rest & (1 << t) != 0 {
                    continue;
                }
                let sign = sign(rest, u) * sign(rest, t);
                let to = strings.index[rest | (1 << t)];
                for other in (0..others.0).map(|k| k * others.1) {
                    out[to * stride + other] += sign * ci[from * stride + other];
                }
            }
        }
        out
    }

    /// Γ1 to Γ5 of `ci`, Γk at place k − 1:
    ///
    /// `Γk[p1, q1, …, pk, qk] = Σ_σ…ω ⟨c|p1†_σ … pk†_ω qk_ω … q1_σ|c⟩`,
    ///
    /// each `n^2k` long, zero past the electron count.
    #[debug_requires(eq!(ci.len(), self.len()), "ci is over the determinants")]
    #[must_use]
    pub fn rdms(&self, ci: &[f64]) -> [Vec<f64>; MAX_RANK] {
        let mut states = self.whole(ci.to_vec());
        std::array::from_fn(|at| {
            let rank = at + 1;
            states = self.lowered(&states);
            let labels = self.n_orb.pow(rank as u32);
            // [p1, …, pk; q1, …, qk], the sum over spins of ⟨p's|q's⟩.
            let mut paired = vec![0.0; labels * labels];
            for state in &states {
                let dims = (state.data.len() / labels.max(1), labels);
                let part = matmul(&state.data, dims, true, &state.data, dims, false);
                add(&mut paired, 1.0, &part);
            }
            let at = self.interleaved(rank);
            let mut gamma = vec![0.0; paired.len()];
            for (column, q) in paired.chunks_exact(labels.max(1)).zip(&at) {
                for (x, p) in column.iter().zip(&at) {
                    gamma[p + self.n_orb * q] = *x;
                }
            }
            gamma
        })
    }

    /// The matrix `⟨D'| W_0 + Σ_k Σ W_k[p1, q1, …] e^{p1…pk}_{q1…qk} |D⟩` at
    /// `D' + len D`, `e` the operator [`ActiveSpace::rdms`] is the mean of.
    /// `w[k]` is `W_k`, `n^2k` long, `w[0]` one number; ranks left out are
    /// zero, and one past the electron count acts as zero.
    #[debug_requires(!w.is_empty(), "W_0 is given")]
    #[debug_requires(
        w.iter().enumerate().all(|(k, w)| w.len() == self.n_orb().pow(2 * k as u32)),
        "each W_k has n^2k elements"
    )]
    #[must_use]
    pub fn operator(&self, w: &[&[f64]]) -> Vec<f64> {
        let size = self.len();
        let mut one = vec![0.0; size * size];
        (0..size).for_each(|d| one[d * (size + 1)] = 1.0);
        let mut out: Vec<f64> = one.iter().map(|x| w[0][0] * x).collect();
        let mut states = self.whole(one);
        for (rank, w) in w.iter().enumerate().skip(1) {
            states = self.lowered(&states);
            let labels = self.n_orb.pow(rank as u32);
            let at = self.interleaved(rank);
            // W at [q1, …, qk; p1, …, pk].
            let paired: Vec<f64> = at
                .iter()
                .flat_map(|p| at.iter().map(move |q| w[p + self.n_orb * q]))
                .collect();
            for state in &states {
                let ket = state.data.len() / size;
                let dims = (ket / labels, labels);
                let applied: Vec<f64> = state
                    .data
                    .chunks_exact(ket)
                    .flat_map(|q| matmul(q, dims, false, &paired, (labels, labels), false))
                    .collect();
                let dims = (ket, size);
                add(
                    &mut out,
                    1.0,
                    &matmul(&state.data, dims, true, &applied, dims, false),
                );
            }
        }
        out
    }

    /// Vectors of the CAS, one after another, no electron taken out.
    fn whole(&self, data: Vec<f64>) -> Vec<Annihilated> {
        let nelec = self.nelec;
        vec![Annihilated { nelec, data }]
    }

    /// One more electron out of each of `states`, of either spin. A β
    /// operator's sign (−1)^(α electrons) is left out: bra and ket share it.
    fn lowered(&self, states: &[Annihilated]) -> Vec<Annihilated> {
        let mut out = Vec::with_capacity(2 * states.len());
        for state in states {
            for spin in 0..2 {
                if state.nelec[spin] == 0 {
                    continue;
                }
                let mut nelec = state.nelec;
                nelec[spin] -= 1;
                let data = self.lower(state, spin, nelec);
                out.push(Annihilated { nelec, data });
            }
        }
        out
    }

    /// `q_σ` on `state`, σ = `spin`, `nelec` the electrons it leaves.
    fn lower(&self, state: &Annihilated, spin: usize, nelec: [usize; 2]) -> Vec<f64> {
        let (old, new) = (self.shape_of(state.nelec), self.shape_of(nelec));
        let (from, to) = (&self.strings[state.nelec[spin]], &self.strings[nelec[spin]]);
        let (old_size, new_size) = (old[0] * old[1], new[0] * new[1]);
        // The labels already there: n^k, of the k electrons taken out.
        let taken = self.n_elec() - state.nelec[0] - state.nelec[1];
        let labels = self.n_orb.pow(taken as u32);
        let vectors = state.data.len() / (old_size * labels);
        let mut out = vec![0.0; new_size * labels * self.n_orb * vectors];
        let mut blocks = out.chunks_exact_mut(new_size);
        for vector in state.data.chunks_exact(old_size * labels) {
            for q in 0..self.n_orb {
                let kept: Vec<(usize, usize, f64)> = from
                    .masks
                    .iter()
                    .enumerate()
                    .filter_map(|(k, &mask)| {
                        removed(mask, q).map(|rest| (k, to.index[rest], sign(rest, q)))
                    })
                    .collect();
                for (source, target) in vector.chunks_exact(old_size).zip(&mut blocks) {
                    for &(k, l, sign) in &kept {
                        for other in 0..old[1 - spin] {
                            let (s, t) = if spin == 0 {
                                (k + old[0] * other, l + new[0] * other)
                            } else {
                                (other + old[0] * k, other + new[0] * l)
                            };
                            target[t] = sign * source[s];
                        }
                    }
                }
            }
        }
        out
    }

    /// Where the labels `(p1, …, pk)`, the first fastest, stand among the
    /// interleaved ones: `Σ_j p_j n^2j`. The q's are at n times theirs.
    fn interleaved(&self, rank: usize) -> Vec<usize> {
        let n = self.n_orb;
        (0..rank).fold(vec![0], |at, j| {
            let stride = n.pow(2 * j as u32);
            (0..n)
                .flat_map(|p| at.iter().map(move |low| low + p * stride))
                .collect()
        })
    }
}

/// The eigenvalue of the square column-major `matrix`, not symmetric, whose
/// right eigenvector overlaps the most with `c`, and that vector,
/// normalised, its overlap with `c` positive.
///
/// # Errors
///
/// [`Error::numerical`] when that root is complex, `|Im| > 1e-10`, the
/// matrix is not finite, or the decomposition does not converge.
#[debug_requires(!c.is_empty(), "there is a determinant")]
#[debug_requires(eq!(matrix.len(), c.len() * c.len()), "matrix is over c's determinants")]
pub fn right_root(matrix: &[f64], c: &[f64]) -> Result<(f64, Vec<f64>)> {
    let n = c.len();
    if !matrix.iter().all(|x| x.is_finite()) {
        return Err(Error::numerical("the matrix to diagonalise is not finite"));
    }
    let eigen = MatRef::from_column_major_slice(matrix, n, n)
        .eigen()
        .map_err(|e| Error::numerical(format!("the eigensolver did not converge: {e:?}")))?;
    let (values, vectors) = (eigen.S().column_vector(), eigen.U());
    // ⟨c|u⟩ and its square over ⟨u|u⟩.
    let overlap = |k: usize| {
        let u = vectors.col(k);
        let (re, im, norm) = c.iter().zip(u.iter()).fold((0.0, 0.0, 0.0), |sum, (c, u)| {
            (
                sum.0 + c * u.re,
                sum.1 + c * u.im,
                sum.2 + u.re * u.re + u.im * u.im,
            )
        });
        (re, im, (re * re + im * im) / norm)
    };
    let best = (0..n)
        .max_by(|&j, &k| overlap(j).2.total_cmp(&overlap(k).2))
        .unwrap_or(0);
    let value = values[best];
    if value.im.abs() > IMAGINARY {
        return Err(Error::numerical(format!(
            "the root nearest the CI vector is complex: {:.12} {:+.3e} i",
            value.re, value.im
        )));
    }
    // u at the phase that makes the overlap positive.
    let (re, im, _) = overlap(best);
    let root: Vec<f64> = vectors
        .col(best)
        .iter()
        .map(|u| re * u.re + im * u.im)
        .collect();
    let norm = root.iter().map(|x| x * x).sum::<f64>().sqrt();
    Ok((value.re, root.iter().map(|x| x / norm).collect()))
}
