//! A pair's elements from each TBF's own linear expansion of the electronic
//! Hamiltonian (`experimental/aims/note.md` §1 and §5, the only note this module cites).
//!
//! TBF i's electronic function is its adiabatic state frozen at its own
//! centre, `φ_{I_i}(R_i)`, so no derivative coupling comes from the kinetic
//! operator and `S` couples the states. What it holds at `R_i`, its state's
//! energy and gradient and its couplings to every other state, is one row of
//! the electronic Hamiltonian to first order about `R_i` ([`Expansion`]). A
//! pair needs one thing more, the state overlap `O_KL = ⟨φ_K(R_i)|φ_L(R_j)⟩`
//! between the two centres, and of it only row `I_i` and column `I_j`.
//! [`elements`] then has `S`, `H` and `Ṡ` in closed form: nothing is
//! evaluated at a centroid. What couples the states beside `Ĥ_el`'s own
//! diagonal, as a potential between blocks of them or a field's dipole, is one
//! element more ([`operator`], §8 and §9).

use num_complex::Complex64;

use crate::gaussian::{Gaussian, Motion, Pair};
use crate::trajectory::Tbf;

/// What one TBF knows of the electronic Hamiltonian at its centre, borrowed
/// from the TBF: all in its own sign convention.
#[derive(Clone, Copy, Debug)]
pub struct Expansion<'a> {
    /// The nuclear part, its centre the point expanded about.
    pub gaussian: &'a Gaussian,
    /// The TBF's state I.
    pub state: usize,
    /// The energies `E_K` of all N states.
    pub energies: &'a [f64],
    /// `∇E_I`.
    pub gradient: &'a [f64],
    /// `(I, K, d_IK)` for every other state K, in any order, as
    /// [`crate::electronic::Point::couplings`] holds them. A K left out has
    /// none with I: a state of another block, where the backend leaves states
    /// undiagonalised ([`crate::electronic::Electronic::derivative_coupled`]).
    pub couplings: &'a [(usize, usize, Vec<f64>)],
    /// `K`, row-major D × D: the curvature every state is taken to have,
    /// `½ (r − R)ᵀ K (r − R)` beside the expansion on the row's own state
    /// (§5), its symmetric part alone counting. `None`: the first order alone.
    pub curvature: Option<&'a [f64]>,
}

/// One pair's elements, bra i and ket j (`note.md` §1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Elements {
    /// `S_ij = O_{I_i I_j} S^χ_ij`.
    pub s: Complex64,
    /// `H_ij = O_{I_i I_j} T_ij + V_ij`, `V` averaged over the bra's and the ket's expansion.
    pub h: Complex64,
    /// `Ṡ_ij`, the derivative acting on the ket.
    pub sdot: Complex64,
}

impl<'a> Expansion<'a> {
    /// What `tbf` holds at its current point.
    ///
    /// # Panics
    ///
    /// If it does not hold its own state's gradient.
    pub(crate) fn of<C>(tbf: &'a Tbf<C>) -> Self {
        let point = tbf.point();
        Expansion {
            gaussian: tbf.gaussian(),
            state: tbf.state(),
            energies: &point.energies,
            gradient: point
                .gradient(tbf.state())
                .expect("a TBF holds its own gradient"),
            couplings: &point.couplings,
            curvature: None,
        }
    }

    /// `(K, d_IK)` of the states K ≠ I that have one, ascending.
    fn couplings(&self) -> impl Iterator<Item = (usize, &'a [f64])> + '_ {
        let others = (0..self.energies.len()).filter(|&k| k != self.state);
        others.filter_map(|k| {
            let mut held = self.couplings.iter();
            let (.., d) = held.find(|(a, b, _)| (*a, *b) == (self.state, k))?;
            Some((k, d.as_slice()))
        })
    }

    /// `Σ_K ⟨χ_i|row_K|χ_j⟩ o_K`, `row_K(r)` this TBF's first-order
    /// `⟨φ_I|Ĥ_el(r)|φ_K⟩` with the common curvature, `pair` the two
    /// Gaussians', `o` the other TBF's state on this one's states.
    /// The energy comes in through I alone: the row is diagonal at the centre.
    fn potential(&self, pair: &Pair, position: &[Complex64], o: &[f64]) -> Complex64 {
        let overlap = pair.overlap();
        let mut v = overlap * (self.energies[self.state] * o[self.state]);
        for (k, (x, r)) in position.iter().zip(&self.gaussian.centre).enumerate() {
            let mut slope = self.gradient[k] * o[self.state];
            for (other, d) in self.couplings() {
                let gap = self.energies[other] - self.energies[self.state];
                slope += gap * d[k] * o[other];
            }
            v += (x - overlap * r) * slope;
        }
        if let Some(k) = self.curvature {
            v += 0.5 * o[self.state] * pair.quadratic(&self.gaussian.centre, k);
        }
        v
    }

    fn check(&self, o: &[f64]) {
        assert_eq!(o.len(), self.energies.len(), "one overlap per state");
        assert_eq!(
            self.gradient.len(),
            self.gaussian.dim(),
            "gradient dimension"
        );
    }
}

/// The elements of `bra` and `ket`, the ket moving by `motion`.
///
/// `row[K] = O_{I_i K}` and `column[K] = O_{K I_j}` over all N states, `O`
/// signed into the two TBFs' conventions, the bra's on its rows and the ket's
/// on its columns. The pair's other triangle takes `bra` and `ket` swapped,
/// and `row` and `column` swapped with them. On the diagonal `O` is the
/// identity. `masses[k]` is the mass of coordinate k.
///
/// # Panics
///
/// If a length is not that of the coordinates or the states (a curvature's,
/// the coordinates' squared).
pub fn elements(
    bra: Expansion<'_>,
    ket: Expansion<'_>,
    row: &[f64],
    column: &[f64],
    masses: &[f64],
    motion: &Motion,
) -> Elements {
    bra.check(column);
    ket.check(row);
    let pair = Pair::new(bra.gaussian, ket.gaussian);
    let (overlap, position) = (pair.overlap(), pair.position());
    let o = row[ket.state];
    let potential =
        0.5 * (bra.potential(&pair, &position, column) + ket.potential(&pair, &position, row));
    // ⟨φ_I(R_i)|∂_t φ_J(R_j)⟩ = Σ_K O_IK d_KJ·Ṙ_j, and the ket holds d_JK = −d_KJ.
    let turning: f64 = ket
        .couplings()
        .map(|(k, d)| {
            let tau: f64 = d.iter().zip(&motion.velocity).map(|(d, v)| d * v).sum();
            -row[k] * tau
        })
        .sum();
    Elements {
        s: o * overlap,
        h: o * pair.kinetic(masses) + potential,
        sdot: o * pair.time_derivative(motion) + overlap * turning,
    }
}

/// `⟨χ_i φ_I(R_i)|Â(r)|χ_j φ_J(R_j)⟩` of a Hermitian operator of the electrons,
/// real on the states, at zeroth order about each centre and averaged over the
/// two (§8): `S^χ ½ [Σ_K A_IK(R_i) O_KJ + Σ_K O_IK A_KJ(R_j)]`.
///
/// `bra[K] = A_IK(R_i)` and `ket[K] = A_JK(R_j)` are the two TBFs' own rows,
/// K = I and J included, each in its TBF's convention; `row` and `column` are
/// [`elements`]', `overlap` the Gaussians' `S^χ_ij`. The pair's other triangle
/// takes all four swapped and is this one's conjugate. A TBF with itself has
/// `A_II(R_i)`.
///
/// # Panics
///
/// If the four are not of one length.
pub fn operator(
    bra: &[f64],
    ket: &[f64],
    row: &[f64],
    column: &[f64],
    overlap: Complex64,
) -> Complex64 {
    let through = |own: &[f64], o: &[f64]| -> f64 {
        assert_eq!(own.len(), o.len(), "one element per state");
        own.iter().zip(o).map(|(a, o)| a * o).sum()
    };
    0.5 * (through(bra, column) + through(ket, row)) * overlap
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    const N: usize = 3;
    const D: usize = 4;
    const MASSES: [f64; D] = [1.7, 40.0, 3.0, 12.0];
    type Mat = [[f64; N]; N];

    /// `W(r) = W_0 + Σ_k r_k W_k`, each a random symmetric matrix, and
    /// `½ rᵀ K_a r` on diabatic state a's diagonal, 0 as drawn.
    struct Linear {
        constant: Mat,
        slopes: [Mat; D],
        curved: [Vec<f64>; N],
        /// A constant `Ŵ` between two blocks of states, in none of the above, for
        /// [`Held::potential`].
        across: Option<Mat>,
    }

    /// `K r`.
    fn times(k: &[f64], r: &[f64]) -> Vec<f64> {
        k.chunks(D)
            .map(|row| row.iter().zip(r).map(|(k, x)| k * x).sum())
            .collect()
    }

    /// A symmetric D × D matrix, its entries in ±1.
    fn curvature(rng: &mut ChaCha8Rng) -> Vec<f64> {
        let mut k = vec![0.0; D * D];
        for (a, b) in (0..D).flat_map(|a| (0..=a).map(move |b| (a, b))) {
            k[a * D + b] = rng.random_range(-1.0..1.0);
            k[b * D + a] = k[a * D + b];
        }
        k
    }

    fn symmetric(rng: &mut ChaCha8Rng) -> Mat {
        let mut m = [[0.0; N]; N];
        for (a, b) in (0..N).flat_map(|a| (0..=a).map(move |b| (a, b))) {
            m[a][b] = rng.random_range(-1.0..1.0);
            m[b][a] = m[a][b];
        }
        m
    }

    /// `aᵀ m b`.
    fn bilinear(a: &[f64; N], m: &Mat, b: &[f64; N]) -> f64 {
        (0..N)
            .map(|x| a[x] * (0..N).map(|y| m[x][y] * b[y]).sum::<f64>())
            .sum()
    }

    /// The eigenvalues, ascending, and `v[state][component]`, by cyclic Jacobi.
    fn eigen(mut m: Mat) -> ([f64; N], Mat) {
        let mut v = [[0.0; N]; N];
        (0..N).for_each(|i| v[i][i] = 1.0);
        for _ in 0..20 {
            for (p, q) in [(0, 1), (0, 2), (1, 2)] {
                let (s, c) = (0.5 * (2.0 * m[p][q]).atan2(m[q][q] - m[p][p])).sin_cos();
                let turn = |x: f64, y: f64| (c * x - s * y, s * x + c * y);
                for row in &mut m {
                    (row[p], row[q]) = turn(row[p], row[q]);
                }
                for k in 0..N {
                    (m[p][k], m[q][k]) = turn(m[p][k], m[q][k]);
                    (v[p][k], v[q][k]) = turn(v[p][k], v[q][k]);
                }
            }
        }
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| m[a][a].total_cmp(&m[b][b]));
        (order.map(|a| m[a][a]), order.map(|a| v[a]))
    }

    /// One TBF's data at its centre, owned.
    #[derive(Clone)]
    struct Held {
        gaussian: Gaussian,
        state: usize,
        energies: Vec<f64>,
        gradient: Vec<f64>,
        couplings: Vec<(usize, usize, Vec<f64>)>,
        /// The states, `[state][component]`, with their signs.
        states: Mat,
        motion: Motion,
        /// The `K` its expansion is given.
        curvature: Option<Vec<f64>>,
        /// `W_IK` over K, if the model has an [`Linear::across`].
        potential: Option<Vec<f64>>,
    }

    impl Linear {
        fn draw(rng: &mut ChaCha8Rng) -> Self {
            Linear {
                constant: symmetric(rng),
                slopes: std::array::from_fn(|_| symmetric(rng)),
                curved: std::array::from_fn(|_| vec![0.0; D * D]),
                across: None,
            }
        }

        /// The same model with diabatic state 2 a block apart from 0 and 1, what
        /// was between the two blocks taken out of `W` and a constant put in.
        fn in_blocks(mut self, rng: &mut ChaCha8Rng) -> Self {
            let mut across = [[0.0; N]; N];
            for a in 0..2 {
                for m in self.slopes.iter_mut().chain([&mut self.constant]) {
                    (m[a][2], m[2][a]) = (0.0, 0.0);
                }
                across[a][2] = rng.random_range(-1.0..1.0);
                across[2][a] = across[a][2];
            }
            self.across = Some(across);
            self
        }

        /// The TBF at `gaussian`, each state's sign the one that overlaps
        /// `like`'s positively.
        fn held(&self, gaussian: Gaussian, state: usize, like: &Mat, motion: Motion) -> Held {
            let mut w = self.constant;
            let mut slopes = self.slopes;
            for (a, k) in self.curved.iter().enumerate() {
                for (i, g) in times(k, &gaussian.centre).into_iter().enumerate() {
                    slopes[i][a][a] += g;
                    w[a][a] += 0.5 * gaussian.centre[i] * g;
                }
            }
            for (r, slope) in gaussian.centre.iter().zip(&self.slopes) {
                for a in 0..N {
                    (0..N).for_each(|b| w[a][b] += r * slope[a][b]);
                }
            }
            let (energies, mut states) = eigen(w);
            for (v, u) in states.iter_mut().zip(like) {
                if dot(v, u) < 0.0 {
                    v.iter_mut().for_each(|x| *x = -*x);
                }
            }
            let element = |a: usize, b: usize| {
                slopes
                    .iter()
                    .map(move |m| bilinear(&states[a], m, &states[b]))
            };
            // A TBF asks for no coupling across the blocks.
            let block = |k: usize| self.across.is_some() && states[k][2].abs() > 0.5;
            Held {
                gaussian,
                state,
                energies: energies.to_vec(),
                gradient: element(state, state).collect(),
                potential: (self.across.as_ref())
                    .map(|w| states.map(|v| bilinear(&states[state], w, &v)).to_vec()),
                couplings: (0..N)
                    .filter(|&k| k != state && block(k) == block(state))
                    .map(|k| {
                        let gap = energies[k] - energies[state];
                        (state, k, element(state, k).map(|x| x / gap).collect())
                    })
                    .collect(),
                states,
                motion,
                curvature: None,
            }
        }

        /// A seeded TBF: a centre in ±1 bohr, a momentum in ±4, widths in
        /// [0.5, 4] bohr⁻², a drawn state and drawn state signs, and a motion
        /// that is no trajectory's.
        fn tbf(&self, rng: &mut ChaCha8Rng) -> Held {
            let phase = rng.random_range(-3.0..3.0);
            let mut vector = |a: f64, b: f64| (0..D).map(|_| rng.random_range(a..b)).collect();
            let gaussian = Gaussian::new(
                vector(-1.0, 1.0),
                vector(-4.0, 4.0),
                phase,
                vector(0.5, 4.0),
            );
            let motion = Motion {
                velocity: vector(-2.0, 2.0),
                force: vector(-2.0, 2.0),
                phase_rate: rng.random_range(-2.0..2.0),
            };
            let like = symmetric(rng);
            self.held(gaussian, rng.random_range(0..N), &like, motion)
        }

        /// `t` after a time `tau` along its motion, its states continued.
        fn moved(&self, t: &Held, tau: f64) -> Held {
            let mut g = t.gaussian.clone();
            for k in 0..D {
                g.centre[k] += tau * t.motion.velocity[k];
                g.momentum[k] += tau * t.motion.force[k];
            }
            g.phase += tau * t.motion.phase_rate;
            Held {
                curvature: t.curvature.clone(),
                ..self.held(g, t.state, &t.states, t.motion.clone())
            }
        }

        /// `S_ij` and `H_ij` integrated in the model's own basis, where the
        /// state's components are constants and a linear `W`'s integral is
        /// its value at the complex centre: `Σ_ab u_a [T δ_ab + ⟨W_ab⟩] v_b`,
        /// a curved one's by [`Pair::quadratic`] about the origin;
        /// and the largest `|term|` of the sum for `H`.
        fn closed(&self, i: &Held, j: &Held) -> (Complex64, Complex64, f64) {
            let pair = Pair::new(&i.gaussian, &j.gaussian);
            let (u, v) = (&i.states[i.state], &j.states[j.state]);
            let (mut s, mut h) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
            let mut largest = 0.0_f64;
            let mut add = |x: Complex64| {
                h += x;
                largest = largest.max(x.norm());
            };
            for a in 0..N {
                s += u[a] * v[a] * pair.overlap();
                add(u[a] * v[a] * pair.kinetic(&MASSES));
                add(0.5 * u[a] * v[a] * pair.quadratic(&[0.0; D], &self.curved[a]));
                for b in 0..N {
                    let across = self.across.map_or(0.0, |w| w[a][b]);
                    add(u[a] * v[b] * (self.constant[a][b] + across) * pair.overlap());
                    for (x, m) in pair.position().iter().zip(&self.slopes) {
                        add(u[a] * v[b] * m[a][b] * x);
                    }
                }
            }
            (s, h, largest)
        }
    }

    /// Seeded pairs, each on a model of its own whose states are in two blocks.
    fn pairs_in_blocks(seed: u64, count: usize) -> impl Iterator<Item = (Linear, Held, Held)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..count).map(move |_| {
            let model = Linear::draw(&mut rng).in_blocks(&mut rng);
            let (i, j) = (model.tbf(&mut rng), model.tbf(&mut rng));
            (model, i, j)
        })
    }

    fn dot(a: &[f64; N], b: &[f64; N]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    impl Held {
        fn expansion(&self) -> Expansion<'_> {
            Expansion {
                gaussian: &self.gaussian,
                state: self.state,
                energies: &self.energies,
                gradient: &self.gradient,
                couplings: &self.couplings,
                curvature: self.curvature.as_deref(),
            }
        }

        /// [`elements`] of this bra and `ket`, `H` with the potential's [`operator`].
        fn with(&self, ket: &Held) -> Elements {
            let row: Vec<f64> = (0..N)
                .map(|k| dot(&self.states[self.state], &ket.states[k]))
                .collect();
            let column: Vec<f64> = (0..N)
                .map(|k| dot(&self.states[k], &ket.states[ket.state]))
                .collect();
            let mut e = elements(
                self.expansion(),
                ket.expansion(),
                &row,
                &column,
                &MASSES,
                &ket.motion,
            );
            if let (Some(bra), Some(own)) = (&self.potential, &ket.potential) {
                let chi = Pair::new(&self.gaussian, &ket.gaussian).overlap();
                e.h += operator(bra, own, &row, &column, chi);
            }
            e
        }

        /// The same TBF with state K multiplied by `signs[K]`.
        fn flipped(&self, signs: [f64; N]) -> Held {
            let mut t = self.clone();
            for (v, s) in t.states.iter_mut().zip(signs) {
                v.iter_mut().for_each(|x| *x *= s);
            }
            for (a, b, d) in &mut t.couplings {
                d.iter_mut().for_each(|x| *x *= signs[*a] * signs[*b]);
            }
            for (w, s) in t.potential.iter_mut().flatten().zip(signs) {
                *w *= signs[t.state] * s;
            }
            t
        }
    }

    /// Seeded pairs, each on a model of its own.
    fn pairs(seed: u64, count: usize) -> impl Iterator<Item = (Linear, Held, Held)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..count).map(move |_| {
            let model = Linear::draw(&mut rng);
            let (i, j) = (model.tbf(&mut rng), model.tbf(&mut rng));
            (model, i, j)
        })
    }

    /// On a linear `W` the first-order rows are the whole of it, so `S` and
    /// `H` are the closed-form integrals within 1e-12 of the largest term
    /// (#6206; rounding). Without the `d` terms, the zeroth-order hybrid
    /// form's omission, the bar is missed by far: the check sees them.
    #[test]
    fn exact_on_a_linear_model() {
        let (mut worst, mut worst_s, mut without) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (model, i, j) in pairs(6206, 200) {
            let e = i.with(&j);
            let (s, h, largest) = model.closed(&i, &j);
            let chi = Pair::new(&i.gaussian, &j.gaussian).overlap().norm();
            worst_s = worst_s.max((e.s - s).norm() / chi);
            worst = worst.max((e.h - h).norm() / largest);
            let bare = |t: &Held| {
                let mut t = t.clone();
                for (_, _, d) in &mut t.couplings {
                    d.fill(0.0);
                }
                t
            };
            without = without.max((bare(&i).with(&bare(&j)).h - h).norm() / largest);
        }
        println!("S {worst_s:e}, H {worst:e}, H without d {without:e}");
        assert!(worst_s < 1e-12, "S off by {worst_s:e}");
        assert!(worst < 1e-12, "H off by {worst:e}");
        assert!(without > 0.1, "H without d is off by only {without:e}");
    }

    /// Seeded pairs on models curved by `K_a = K + spread ΔK_a`, `K` and each
    /// `ΔK_a` full matrices, with `K`.
    fn curved(seed: u64, spread: f64) -> impl Iterator<Item = (Linear, Held, Held, Vec<f64>)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..200).map(move |_| {
            let mut model = Linear::draw(&mut rng);
            let k = curvature(&mut rng);
            for own in &mut model.curved {
                let delta = curvature(&mut rng);
                *own = k.iter().zip(&delta).map(|(k, d)| k + spread * d).collect();
            }
            let (i, j) = (model.tbf(&mut rng), model.tbf(&mut rng));
            (model, i, j, k)
        })
    }

    /// The pair with the curvature `k` given to both expansions.
    fn given(i: &Held, j: &Held, k: &[f64]) -> Elements {
        let [i, j] = [i, j].map(|t| Held {
            curvature: Some(k.to_vec()),
            ..t.clone()
        });
        i.with(&j)
    }

    /// Where every state has the curvature `K`, a full matrix, the elements
    /// are the closed-form integrals within 1e-12 of the largest term
    /// (#6235), whichever centre the row is about; without it they are not.
    /// On the diagonal `H_ii` gains `½ Σ_k K_kk/4α_k`.
    #[test]
    fn exact_with_a_common_curvature() {
        let (mut worst, mut without, mut diagonal) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (model, i, j, k) in curved(6235, 0.0) {
            let (_, h, largest) = model.closed(&i, &j);
            let e = given(&i, &j, &k);
            assert_eq!((e.s, e.sdot), (i.with(&j).s, i.with(&j).sdot));
            worst = worst.max((e.h - h).norm() / largest);
            without = without.max((i.with(&j).h - h).norm() / largest);
            let own: f64 = (0..D)
                .map(|x| k[x * D + x] / (8.0 * i.gaussian.width[x]))
                .sum();
            let gain = given(&i, &i, &k).h - i.with(&i).h;
            diagonal = diagonal.max((gain - own).norm());
        }
        println!("H {worst:e}, without K {without:e}, diagonal {diagonal:e}");
        assert!(worst < 1e-12, "H off by {worst:e}");
        assert!(without > 0.1, "H without K is off by only {without:e}");
        // An energy of up to 30 is taken away.
        assert!(
            diagonal < 1e-14 * 30.0,
            "the diagonal is off by {diagonal:e}"
        );
    }

    /// `K = 0` is no `K`, to the bit (#6235).
    #[test]
    fn no_curvature_is_none_to_the_bit() {
        for (_, i, j) in pairs(6235, 200) {
            let bits = |e: Elements| [e.s, e.h, e.sdot].map(|x| [x.re.to_bits(), x.im.to_bits()]);
            for ket in [&i, &j] {
                let zero = given(&i, ket, &[0.0; D * D]);
                assert_eq!(bits(zero), bits(i.with(ket)));
            }
        }
    }

    /// Not gated but for the first row: the error of `H_ij` where the states'
    /// curvatures differ from the common one by `spread` times a matrix as
    /// large, with that common part and without, over `|S^χ_ij|`.
    #[test]
    fn a_common_curvature_beside_the_states_own() {
        println!("spread | median, max with K | median, max without");
        for spread in [0.0, 0.1, 0.3, 1.0] {
            let mut off = [vec![], vec![]];
            for (model, i, j, k) in curved(6236, spread) {
                let h = model.closed(&i, &j).1;
                let chi = Pair::new(&i.gaussian, &j.gaussian).overlap().norm();
                off[0].push((given(&i, &j, &k).h - h).norm() / chi);
                off[1].push((i.with(&j).h - h).norm() / chi);
            }
            let [with, without] = off.map(|mut x| {
                x.sort_by(f64::total_cmp);
                (x[x.len() / 2], x[x.len() - 1])
            });
            println!(
                "{spread} | {:.2e}, {:.2e} | {:.2e}, {:.2e}",
                with.0, with.1, without.0, without.1
            );
            assert!(spread > 0.0 || with.0 < 1e-13, "{with:?}");
        }
    }

    /// `H_ij = H_ji*` within 1e-14 of its largest term, and on the diagonal
    /// `S_ii = 1`, `H_ii = T_ii + E_I(R_i)` within 1e-14 relative (#6206).
    #[test]
    fn hermitian_with_the_tbfs_own_energy_on_the_diagonal() {
        let (mut herm, mut diagonal) = (0.0_f64, 0.0_f64);
        for (model, i, j) in pairs(1, 200) {
            let largest = model.closed(&i, &j).2;
            let (ij, ji) = (i.with(&j), j.with(&i));
            herm = herm.max((ij.h - ji.h.conj()).norm() / largest);
            herm = herm.max((ij.s - ji.s.conj()).norm());
            let ii = i.with(&i);
            let t = Pair::new(&i.gaussian, &i.gaussian).kinetic(&MASSES);
            let energy = i.energies[i.state];
            diagonal = diagonal.max((ii.s - 1.0).norm());
            let scale = t.norm().max(energy.abs());
            diagonal = diagonal.max((ii.h - t - energy).norm() / scale);
        }
        println!("hermiticity {herm:e}, diagonal {diagonal:e}");
        assert!(herm < 1e-14, "H_ij and H_ji* differ by {herm:e}");
        assert!(diagonal < 1e-14, "the diagonal is off by {diagonal:e}");
    }

    /// Three states in two blocks with a constant `Ŵ` between them (#7070): `H` is
    /// the exact integral within 1e-12 of its largest term, as without one, though
    /// the states of the block of two turn between the centres, by the overlaps the
    /// potential goes through. `S^χ` times the mean of the two centres' `W_IJ`,
    /// which leaves the turn out, is not. `H_ij = H_ji*` within 1e-14 of the largest
    /// term, the diagonal and `S` and `Ṡ` are the pair's without the potential, and
    /// the states' signs enter as the two TBFs' own alone, to the bit.
    #[test]
    fn a_constant_potential_is_exact_where_the_states_turn() {
        let signs = [[1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]];
        let (mut worst, mut herm, mut mean, mut without) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (model, i, j) in pairs_in_blocks(7070, 400) {
            let (_, h, largest) = model.closed(&i, &j);
            let (ij, ji) = (i.with(&j), j.with(&i));
            worst = worst.max((ij.h - h).norm() / largest);
            herm = herm.max((ij.h - ji.h.conj()).norm() / largest);
            let [a, b] = [&i, &j].map(|t| Held {
                potential: None,
                ..t.clone()
            });
            let bare = a.with(&b);
            assert_eq!((ij.s, ij.sdot), (bare.s, bare.sdot));
            assert!((i.with(&i).h - a.with(&a).h).norm() <= 1e-14);
            without = without.max((bare.h - h).norm() / largest);
            // Both `W_IJ` in the bra's convention, for the pairs across the blocks.
            let s = |k: usize| dot(&i.states[k], &j.states[k]).signum();
            let own = i.potential.as_ref().unwrap()[j.state];
            let other = j.potential.as_ref().unwrap()[i.state] * s(i.state) * s(j.state);
            let chi = Pair::new(&i.gaussian, &j.gaussian).overlap();
            let centres = bare.h + 0.5 * s(j.state) * (own + other) * chi;
            mean = mean.max((centres - h).norm() / largest);
            for (a, b) in signs.iter().flat_map(|a| signs.map(|b| (*a, b))) {
                let want = a[i.state] * b[j.state] * ij.h;
                assert_eq!(i.flipped(a).with(&j.flipped(b)).h, want);
            }
        }
        println!("H {worst:e}, hermiticity {herm:e}; by the mean {mean:e}, without {without:e}");
        assert!(worst < 1e-12, "H off by {worst:e}");
        assert!(herm < 1e-14, "H_ij and H_ji* differ by {herm:e}");
        assert!(mean > 0.1, "the states turn: {mean:e}");
        assert!(without > 0.1, "the potential is there: {without:e}");
    }

    /// Each of the 8 × 8 choices of the two TBFs' state signs multiplies
    /// every element by the two TBFs' own states' signs, to the bit.
    #[test]
    fn only_the_two_states_own_signs_enter() {
        let choice = |bits: usize| -> [f64; N] {
            std::array::from_fn(|k| if bits >> k & 1 == 1 { -1.0 } else { 1.0 })
        };
        for (_, i, j) in pairs(2, 20) {
            let e = i.with(&j);
            for (a, b) in (0..8).flat_map(|a| (0..8).map(move |b| (a, b))) {
                let (a, b) = (choice(a), choice(b));
                let sign = a[i.state] * b[j.state];
                let want = Elements {
                    s: sign * e.s,
                    h: sign * e.h,
                    sdot: sign * e.sdot,
                };
                assert_eq!(i.flipped(a).with(&j.flipped(b)), want, "{a:?} {b:?}");
            }
        }
    }

    /// `x`'s derivative at 0 by a central difference, and that difference's
    /// own error. `x` carries `ε` of rounding: the Gaussians' exponent sums
    /// four coordinates of magnitude up to ~20 (`gaussian.rs`'s 5e-14 is for
    /// two), and the eigenvectors `ε_mach/gap`; 2e-13 covers both. The
    /// truncation is `h²/6 |x'''|`, `x'''` a third difference at 1e-3, taken
    /// twice over; `h` balances the two.
    fn derivative(x: impl Fn(f64) -> Complex64) -> (Complex64, f64) {
        const ROUNDING: f64 = 2e-13;
        let big = 1e-3;
        let third = ((x(2.0 * big) - 2.0 * x(big) + 2.0 * x(-big) - x(-2.0 * big))
            / (2.0 * big.powi(3)))
        .norm()
        .max(1e-2);
        let h = (3.0 * ROUNDING / third).cbrt();
        let bar = h * h / 3.0 * third + ROUNDING / h;
        ((x(h) - x(-h)) / (2.0 * h), bar)
    }

    /// `Ṡ_ij` is `S_ij`'s derivative with the ket alone moving, and
    /// `Ṡ_ij + Ṡ_ji*` its derivative with both, each at the difference's own
    /// error ([`derivative`]). Three states are the whole space, so the
    /// expansion of `∂_t φ_J` in them is exact.
    #[test]
    fn time_derivative_matches_differences() {
        let (mut largest, mut worst) = (0.0_f64, 0.0_f64);
        for (model, i, j) in pairs(3, 100) {
            let (ij, ji) = (i.with(&j), j.with(&i));
            let ket = derivative(|tau| i.with(&model.moved(&j, tau)).s);
            let both = derivative(|tau| model.moved(&i, tau).with(&model.moved(&j, tau)).s);
            for ((numeric, bar), closed) in [(ket, ij.sdot), (both, ij.sdot + ji.sdot.conj())] {
                let off = (numeric - closed).norm();
                assert!(off < bar, "{closed} against {numeric}, bar {bar:e}");
                largest = largest.max(closed.norm());
                worst = worst.max(off);
            }
        }
        println!("largest derivative {largest:e}, worst difference {worst:e}");
        assert!(largest > 0.1, "the derivatives are not all small");
    }
}
