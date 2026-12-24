//! [`LvcSurrogate`]: the N-state linear-vibronic model [`Lvc`] behind
//! [`Electronic`], as [`crate::electronic::Surrogate`] is for two states.
//!
//! The adiabatic states are a cyclic Jacobi's eigenvectors of `W(r)`; the
//! derivatives are Hellmann–Feynman's, `∇_k E_I = (K r)_k + c_Iᵀ W1_k c_I` and
//! `d_IJ,k = c_Iᵀ W1_k c_J / (E_J − E_I)`: the harmonic part is common to every
//! state, so it couples none.
//!
//! [`LvcSurrogate::with_blocks`] diagonalises `W` inside blocks of the
//! diabatic states alone. What `W` has between two blocks, in their
//! eigenstates, is [`Point::potential`].

use rand::RngExt;
use rand_chacha::ChaCha8Rng;

use crate::electronic::{
    self, DEGENERATE_GAP, Electronic, Error, Overlaps, Persist, Point, Signs, Want,
};
use crate::initial::jacobi;
use crate::model::{Lvc, symmetric};

/// The surrogate's carried state: the N × N eigenvectors, row-major with
/// states as columns, `0[component * N + state]`, with the signs that call drew.
#[derive(Clone, Debug, PartialEq)]
pub struct Vectors(pub Vec<f64>);

/// The N-state model behind [`Electronic`], with a real code's arbitrary
/// state signs. With [`Signs::Off`] each eigenvector's largest component is
/// positive, which is repeatable but not continuous along a path.
#[derive(Clone, Debug)]
pub struct LvcSurrogate {
    model: Lvc,
    /// The blocks' diabatic states, each block ascending; one block of all by default.
    blocks: Vec<Vec<usize>>,
    /// Row-major N × N in the diabatic basis, one per field component.
    dipole: Option<Vec<Vec<f64>>>,
    rng: Option<ChaCha8Rng>,
}

impl LvcSurrogate {
    /// The surrogate of `model`, its signs as `signs` says.
    pub fn new(model: Lvc, signs: Signs) -> Self {
        LvcSurrogate {
            blocks: vec![(0..model.states()).collect()],
            model,
            dipole: None,
            rng: signs.generator(),
        }
    }

    /// The surrogate with `W` diagonalised only inside each of `blocks`, a
    /// partition of the diabatic states. A block's eigenstates take its
    /// diabatic states' numbers, ascending in energy among them, so a state
    /// keeps its number where the blocks' energies cross; a block of one state
    /// is that diabatic state. Refused if the blocks are no partition.
    pub fn with_blocks(mut self, blocks: &[Vec<usize>]) -> Result<Self, String> {
        let mut all = blocks.concat();
        all.sort_unstable();
        if !all.iter().copied().eq(0..self.model.states()) || blocks.iter().any(Vec::is_empty) {
            return Err(format!(
                "blocks {blocks:?} are no partition of {} states",
                self.model.states()
            ));
        }
        self.blocks = blocks.to_vec();
        self.blocks.iter_mut().for_each(|b| b.sort_unstable());
        Ok(self)
    }

    /// The surrogate with these dipoles, one symmetric N × N matrix per
    /// component of the field, given as rows in the diabatic basis: the same
    /// at every r. Refused if there are none, more than three, or one is not
    /// N × N, symmetric and finite.
    pub fn with_dipole(mut self, dipole: &[Vec<Vec<f64>>]) -> Result<Self, String> {
        if !(1..=3).contains(&dipole.len()) {
            return Err(format!("{} dipole components, not 1 to 3", dipole.len()));
        }
        let n = self.model.states();
        let rows = dipole.iter().enumerate();
        let matrices = rows.map(|(c, m)| symmetric(&format!("dipole[{c}]"), m, n));
        self.dipole = Some(matrices.collect::<Result<_, _>>()?);
        Ok(self)
    }

    /// The model it evaluates.
    pub fn model(&self) -> &Lvc {
        &self.model
    }

    /// `xᵀ m y` of column i of `x` and column j of `y`.
    fn bilinear(&self, x: &[f64], i: usize, m: &[f64], y: &[f64], j: usize) -> f64 {
        let n = self.model.states();
        (0..n)
            .map(|p| {
                let my: f64 = (0..n).map(|q| m[p * n + q] * y[q * n + j]).sum();
                x[p * n + i] * my
            })
            .sum()
    }

    /// The energies and the eigenvectors of the blocks of `w`, N × N each.
    fn diagonalize(&self, w: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
        let n = self.model.states();
        if self.blocks.len() == 1 {
            return jacobi(w, n);
        }
        let (mut energies, mut v) = (vec![0.0; n], vec![0.0; n * n]);
        for block in &self.blocks {
            let m = block.len();
            let inside = (block.iter())
                .flat_map(|p| block.iter().map(move |q| p * n + q))
                .map(|pq| w[pq])
                .collect();
            let (e, u) = jacobi(inside, m);
            for (a, &p) in block.iter().enumerate() {
                energies[p] = e[a];
                for (b, &q) in block.iter().enumerate() {
                    v[p * n + q] = u[a * m + b];
                }
            }
        }
        (energies, v)
    }

    /// `O_IJ = ⟨a_I|b_J⟩`, or a refusal if either is another model's.
    fn overlap(&self, a: &Vectors, b: &Vectors) -> Result<Vec<Vec<f64>>, Error> {
        let n = self.model.states();
        for v in [a, b] {
            if v.0.len() != n * n {
                return Err(Error::Backend(format!(
                    "a carried point of {} numbers, not {n} by {n}",
                    v.0.len()
                )));
            }
        }
        let element = |i: usize, j: usize| (0..n).map(|p| a.0[p * n + i] * b.0[p * n + j]).sum();
        Ok((0..n)
            .map(|i| (0..n).map(|j| element(i, j)).collect())
            .collect())
    }
}

impl Electronic for LvcSurrogate {
    type Carried = Vectors;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Vectors>,
    ) -> Result<(Point, Vectors), Error> {
        let n = self.model.states();
        want.check(geometry, self.model.dim(), n, carried.is_some())?;

        let w = self.model.w(geometry);
        let (energies, mut v) = self.diagonalize(w.clone());
        if let Some(rng) = &mut self.rng {
            let flips: Vec<bool> = (0..n).map(|_| rng.random()).collect();
            for row in v.chunks_mut(n) {
                for (x, &flip) in row.iter_mut().zip(&flips) {
                    if flip {
                        *x = -*x;
                    }
                }
            }
        }
        let element = |i: usize, j: usize| -> Vec<f64> {
            let w1 = self.model.w1().iter();
            w1.map(|m| self.bilinear(&v, i, m, &v, j)).collect()
        };

        let harmonic = self.model.harmonic_gradient(geometry);
        let mut gradients = vec![None; n];
        for &s in &want.gradients {
            let own = element(s, s);
            gradients[s] = Some(harmonic.iter().zip(own).map(|(h, x)| h + x).collect());
        }
        let mut couplings = Vec::with_capacity(want.couplings.len());
        for &(i, j) in &want.couplings {
            if !self.derivative_coupled(i, j) {
                return Err(Error::AcrossBlocks { i, j });
            }
            let gap = energies[j] - energies[i];
            if gap.abs() < DEGENERATE_GAP {
                return Err(Error::Degenerate { i, j, gap });
            }
            couplings.push((i, j, element(i, j).into_iter().map(|x| x / gap).collect()));
        }
        // Of (i, j) and (j, i) one is computed, so that the matrix is symmetric.
        let between = |m: &[f64], i: usize, j: usize| self.bilinear(&v, i.min(j), m, &v, i.max(j));
        let square = |element: &dyn Fn(usize, usize) -> f64| -> Vec<Vec<f64>> {
            (0..n)
                .map(|i| (0..n).map(|j| element(i, j)).collect())
                .collect()
        };
        let potential = (want.potential && self.blocks.len() > 1).then(|| {
            square(&|i, j| match self.derivative_coupled(i, j) {
                true => 0.0,
                false => between(&w, i, j),
            })
        });
        let dipoles = match &self.dipole {
            Some(all) if want.dipoles => {
                let of = all.iter().map(|m| square(&|i, j| between(m, i, j)));
                Some(of.collect())
            }
            _ => None,
        };
        let v = Vectors(v);
        let overlap = match (want.overlap, carried) {
            (true, Some(c)) => Some(self.overlap(c, &v)?),
            _ => None,
        };
        let point = Point {
            energies,
            gradients,
            couplings,
            overlap,
            potential,
            dipoles,
        };
        Ok((point, v))
    }

    fn derivative_coupled(&self, i: usize, j: usize) -> bool {
        self.blocks.iter().any(|b| b.contains(&i) && b.contains(&j))
    }
}

impl Overlaps for LvcSurrogate {
    fn between(&mut self, a: &Vectors, b: &Vectors) -> Result<Vec<Vec<f64>>, Error> {
        self.overlap(a, b)
    }
}

/// The eigenvectors as their N² floats' bits, row major, little endian; the
/// state as [`crate::electronic::Surrogate`]'s, the sign generator's.
impl Persist for LvcSurrogate {
    fn carried_out(&self, Vectors(v): &Vectors) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn carried_in(&self, bytes: &[u8]) -> Result<Vectors, String> {
        let want = 8 * self.model.states().pow(2);
        if bytes.len() != want {
            return Err(format!("{} bytes of eigenvectors, not {want}", bytes.len()));
        }
        let floats = bytes.chunks_exact(8);
        Ok(Vectors(
            floats
                .map(|x| f64::from_le_bytes(x.try_into().unwrap()))
                .collect(),
        ))
    }

    fn state_out(&self) -> Vec<u8> {
        electronic::signs_out(&self.rng)
    }

    fn state_in(&mut self, bytes: &[u8]) -> Result<(), String> {
        electronic::signs_in(&mut self.rng, bytes)
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;
    use crate::electronic::Surrogate;
    use crate::gaussian::Gaussian;
    use crate::model::{Cone, Diabatic};
    use crate::trajectory::Tbf;
    use crate::trajectory::tests::check_energy;

    const N: usize = 3;
    const D: usize = 4;

    /// A seeded symmetric n × n matrix, its entries uniform in (−scale, scale).
    fn random(rng: &mut ChaCha8Rng, n: usize, scale: f64) -> Vec<Vec<f64>> {
        let low: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..=i).map(|_| rng.random_range(-scale..scale)).collect())
            .collect();
        (0..n)
            .map(|i| (0..n).map(|j| low[i.max(j)][i.min(j)]).collect())
            .collect()
    }

    /// Three states about 0.05 hartree apart in four coordinates of unequal
    /// masses: `K` non-diagonal with 0.004 on its diagonal and at most 0.001
    /// off it (diagonally dominant, so bound), every entry of `W1_k` within 0.01.
    fn model(seed: u64) -> Lvc {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut k = random(&mut rng, D, 0.001);
        for (i, row) in k.iter_mut().enumerate() {
            row[i] = 0.004;
        }
        let mut w0 = random(&mut rng, N, 0.01);
        for (i, row) in w0.iter_mut().enumerate() {
            row[i] += 0.05 * i as f64;
        }
        let w1: Vec<_> = (0..D).map(|_| random(&mut rng, N, 0.01)).collect();
        Lvc::new(vec![2000.0, 500.0, 1000.0, 4000.0], &k, &w0, &w1).unwrap()
    }

    fn point(rng: &mut ChaCha8Rng, dim: usize, half: f64) -> Vec<f64> {
        (0..dim).map(|_| rng.random_range(-half..half)).collect()
    }

    fn everything(overlap: bool) -> Want {
        Want {
            gradients: (0..N).collect(),
            couplings: (0..N)
                .flat_map(|i| (0..N).filter(move |&j| j != i).map(move |j| (i, j)))
                .collect(),
            overlap,
            ..Want::default()
        }
    }

    /// On the cone, at 200 seeded pairs of points in [-3, 3]² at least 0.5
    /// bohr from the intersection: every energy, gradient, coupling and overlap
    /// is `Surrogate<Cone>`'s within the issue's 1e-13, up to the sign each
    /// backend gave each state, read off the two eigenvectors.
    #[test]
    fn the_cone_is_the_two_state_surrogate() {
        let want = |overlap| Want {
            gradients: vec![0, 1],
            couplings: vec![(0, 1), (1, 0)],
            overlap,
            ..Want::default()
        };
        let mut worst = [0.0_f64; 4];
        for k in [Cone::STANDARD.k, 0.002] {
            let cone = Cone {
                k,
                ..Cone::STANDARD
            };
            let mut old = Surrogate::new(cone, Signs::Seeded(1));
            let mut new = LvcSurrogate::new(cone.into(), Signs::Seeded(2));
            assert_eq!(new.model().masses(), [cone.mass(); 2]);
            let mut rng = ChaCha8Rng::seed_from_u64(6212);
            let mut draw = || loop {
                let r = point(&mut rng, 2, 3.0);
                if r[0].hypot(r[1]) >= 0.5 {
                    return r;
                }
            };
            for _ in 0..200 {
                let (ra, rb) = (draw(), draw());
                let (_, a) = old.evaluate(&ra, &want(false), None).unwrap();
                let (p, b) = old.evaluate(&rb, &want(true), Some(&a)).unwrap();
                let (_, c) = new.evaluate(&ra, &want(false), None).unwrap();
                let (q, d) = new.evaluate(&rb, &want(true), Some(&c)).unwrap();
                let signs = |old: &crate::electronic::Eigenvectors, new: &Vectors| {
                    [0, 1].map(|j| (old.0[0][j] * new.0[j] + old.0[1][j] * new.0[2 + j]).signum())
                };
                let (sa, sb) = (signs(&a, &c), signs(&b, &d));
                let mut see = |what: usize, x: f64, y: f64| {
                    worst[what] = worst[what].max((x - y).abs());
                };
                let (o, u) = (p.overlap.as_ref().unwrap(), q.overlap.as_ref().unwrap());
                for i in 0..2 {
                    see(0, p.energies[i], q.energies[i]);
                    let j = 1 - i;
                    let (f, g) = (p.coupling(i, j).unwrap(), q.coupling(i, j).unwrap());
                    for x in 0..2 {
                        see(1, p.gradient(i).unwrap()[x], q.gradient(i).unwrap()[x]);
                        see(2, f[x], sb[i] * sb[j] * g[x]);
                        see(3, o[i][x], sa[i] * sb[x] * u[i][x]);
                    }
                }
            }
        }
        println!("energies, gradients, couplings, overlaps: {worst:?}");
        assert!(worst.iter().all(|&x| x <= 1e-13), "{worst:?}");
    }

    /// (a) At N = 3, D = 4, at 100 seeded points with every gap at least 0.02:
    /// `∇E_I` against a central difference of the energies, and every `d_IJ`
    /// against one of the overlap from the point to its two neighbours, each
    /// neighbour's drawn signs undone by the overlap's diagonal; h = 1e-4.
    ///
    /// Bars: along coordinate k the state's projector is a power series in the
    /// displacement whose n-th coefficient is at most `(2x)ⁿ`, `x = ‖W1_k‖/gap`
    /// (Kato's resolvent on a circle of radius gap/2 about the energy), and the
    /// energy's is at most `‖W1_k‖ (2x)ⁿ⁻¹`. So the differences' truncation is
    /// `4 h² ‖W1_k‖ x²` and, with the state's normalization, `12 h² x³`; the
    /// harmonic part has none. 1e-11 holds the rounding, `ε/h = 2e-12`.
    #[test]
    fn derivatives_match_central_differences() {
        let h = 1e-4;
        let mut s = LvcSurrogate::new(model(1), Signs::Seeded(3));
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let (mut worst, mut largest, mut points) = ([0.0_f64; 2], 0.0_f64, 0);
        while points < 100 {
            let r = point(&mut rng, D, 2.0);
            let (p, carried) = s.evaluate(&r, &everything(false), None).unwrap();
            let gap = f64::min(p.energies[1] - p.energies[0], p.energies[2] - p.energies[1]);
            if gap < 0.02 {
                continue;
            }
            points += 1;
            for k in 0..D {
                let mut end = |sign: f64| {
                    let mut q = r.clone();
                    q[k] += sign * h;
                    let (p, _) = s.evaluate(&q, &everything(true), Some(&carried)).unwrap();
                    (p.energies, p.overlap.unwrap())
                };
                let ((ea, oa), (eb, ob)) = (end(1.0), end(-1.0));
                let w1 = &s.model().w1()[k];
                let slope = w1.iter().map(|x| x * x).sum::<f64>().sqrt();
                let x = slope / gap;
                let energy_bar = 4.0 * h * h * slope * x * x + 1e-11;
                let coupling_bar = 12.0 * h * h * x.powi(3) + 1e-11;
                for j in 0..N {
                    let fd = (ea[j] - eb[j]) / (2.0 * h);
                    let error = (p.gradient(j).unwrap()[k] - fd).abs();
                    assert!(
                        error <= energy_bar,
                        "E_{j}, k {k}: {error:e} of {energy_bar:e}"
                    );
                    worst[0] = worst[0].max(error / energy_bar);
                    for i in (0..N).filter(|&i| i != j) {
                        let ends = oa[i][j] * oa[j][j].signum() - ob[i][j] * ob[j][j].signum();
                        let d = p.coupling(i, j).unwrap()[k];
                        let error = (d - ends / (2.0 * h)).abs();
                        assert!(
                            error <= coupling_bar,
                            "d_{i}{j}, k {k}: {error:e} of {coupling_bar:e}"
                        );
                        worst[1] = worst[1].max(error / coupling_bar);
                        largest = largest.max(d.abs());
                    }
                }
            }
        }
        println!("largest fraction of each bar {worst:?}, |d| up to {largest:e}");
        assert!(largest > 0.1, "the couplings are not zero: {largest:e}");
    }

    /// The blocks {0, 2} and {1} at 100 seeded points, random signs: the energies,
    /// gradients and couplings of states 0 and 2 are the two-state model's of
    /// those diabats and state 1's the one-state model's, to the bit; with `V`
    /// the eigenvectors, `V (E + potential) Vᵀ` is `W` within 1e-15 (rounding
    /// of numbers under 0.2), and the potential is exactly symmetric, zero on the
    /// diagonal and inside the block, and not zero between them.
    #[test]
    fn blocks_leave_the_rest_of_w_as_the_potential() {
        let whole = model(1);
        let part = |states: &[usize]| {
            let rows = |m: &[f64]| -> Vec<Vec<f64>> {
                let row = |&p: &usize| states.iter().map(|&q| m[p * N + q]).collect();
                states.iter().map(row).collect()
            };
            let k: Vec<_> = whole.k().chunks(D).map(<[f64]>::to_vec).collect();
            let w1: Vec<_> = whole.w1().iter().map(|m| rows(m)).collect();
            let model = Lvc::new(whole.masses().to_vec(), &k, &rows(whole.w0()), &w1);
            LvcSurrogate::new(model.unwrap(), Signs::Off)
        };
        let (mut two, mut one) = (part(&[0, 2]), part(&[1]));
        let blocks = [vec![2, 0], vec![1]];
        let mut off = LvcSurrogate::new(whole.clone(), Signs::Off)
            .with_blocks(&blocks)
            .unwrap();
        let mut s = LvcSurrogate::new(whole.clone(), Signs::Seeded(8))
            .with_blocks(&blocks)
            .unwrap();
        let want = |gradients: &[usize], couplings: &[(usize, usize)]| Want {
            gradients: gradients.to_vec(),
            couplings: couplings.to_vec(),
            overlap: false,
            potential: true,
            dipoles: false,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(6828);
        let (mut worst, mut largest) = (0.0_f64, 0.0_f64);
        for _ in 0..100 {
            let r = point(&mut rng, D, 2.0);
            let (p, _) = off
                .evaluate(&r, &want(&[0, 1, 2], &[(0, 2)]), None)
                .unwrap();
            let (a, _) = two.evaluate(&r, &want(&[0, 1], &[(0, 1)]), None).unwrap();
            let (b, _) = one.evaluate(&r, &want(&[0], &[]), None).unwrap();
            assert!(a.potential.is_none() && b.potential.is_none(), "one block");
            assert_eq!(p.energies, [a.energies[0], b.energies[0], a.energies[1]]);
            assert_eq!(p.gradient(0), a.gradient(0));
            assert_eq!(p.gradient(1), b.gradient(0));
            assert_eq!(p.gradient(2), a.gradient(1));
            assert_eq!(p.coupling(0, 2), a.coupling(0, 1));

            let (p, Vectors(v)) = s.evaluate(&r, &want(&[], &[]), None).unwrap();
            let w = whole.w(&r);
            let potential = p.potential.unwrap();
            assert_eq!((potential[0][2], potential[1][1]), (0.0, 0.0));
            for i in 0..N {
                for j in 0..N {
                    assert_eq!(potential[i][j].to_bits(), potential[j][i].to_bits());
                    let back: f64 = (0..N * N)
                        .map(|kl| (kl / N, kl % N))
                        .map(|(k, l)| {
                            let e = if k == l {
                                p.energies[k]
                            } else {
                                potential[k][l]
                            };
                            v[i * N + k] * e * v[j * N + l]
                        })
                        .sum();
                    worst = worst.max((back - w[i * N + j]).abs());
                }
            }
            largest = largest.max(potential[0][1].abs().max(potential[1][2].abs()));
        }
        println!("W back within {worst:e}, |W_IJ| up to {largest:e}");
        assert!(worst <= 1e-15, "{worst:e}");
        assert!(largest > 1e-3, "{largest:e}");
    }

    /// A `d_IJ` across two blocks is refused by name, one inside a block is
    /// not; a potential not wanted is not returned; one block of every state is
    /// the default to the bit; blocks that are no partition are refused.
    #[test]
    fn a_coupling_across_blocks_is_refused() {
        let make = |blocks: &[Vec<usize>]| {
            LvcSurrogate::new(model(1), Signs::Seeded(9)).with_blocks(blocks)
        };
        let mut s = make(&[vec![0, 2], vec![1]]).unwrap();
        let want = |pair| Want {
            couplings: vec![pair],
            ..Want::default()
        };
        for (i, j) in [(0, 1), (1, 0), (2, 1)] {
            assert!(!s.derivative_coupled(i, j));
            let e = s.evaluate(&[0.0; D], &want((i, j)), None).unwrap_err();
            assert_eq!(e, Error::AcrossBlocks { i, j });
            let text =
                format!("derivative coupling of states {i} and {j} wanted across two blocks");
            assert!(e.to_string().contains(&text), "{e}");
        }
        assert!(s.derivative_coupled(0, 2));
        let (p, _) = s.evaluate(&[0.0; D], &want((0, 2)), None).unwrap();
        assert_eq!(p.potential, None);

        let all = Want {
            potential: true,
            ..everything(false)
        };
        let mut plain = LvcSurrogate::new(model(1), Signs::Seeded(9));
        let mut whole = make(&[vec![0, 1, 2]]).unwrap();
        let at = [0.3, -0.2, 0.1, 0.4];
        let (p, v) = whole.evaluate(&at, &all, None).unwrap();
        assert_eq!(p.potential, None);
        assert_eq!(plain.evaluate(&at, &all, None).unwrap(), (p, v));

        for bad in [
            vec![vec![0, 1]],
            vec![vec![0, 1], vec![1, 2]],
            vec![vec![0, 1, 2, 3]],
            vec![vec![0, 1, 2], vec![]],
        ] {
            let e = make(&bad).unwrap_err();
            assert!(e.contains("no partition of 3 states"), "{e}");
        }
    }

    /// One TBF on the middle state of the four-coordinate model, 400 steps of 2
    /// a.u. at unequal masses and a non-diagonal `K` with random signs, conserves
    /// its energy within velocity Verlet's own estimate (`check_energy`).
    #[test]
    fn a_tbf_conserves_energy_at_unequal_masses() {
        let model = model(1);
        let mut s = LvcSurrogate::new(model.clone(), Signs::Seeded(5));
        let centre = vec![1.0, -1.0, 0.5, 0.5];
        let momentum = vec![10.0, 5.0, -10.0, 20.0];
        let g = Gaussian::new(centre, momentum, 0.0, vec![0.5; D]);
        let mut t = Tbf::new(&mut s, g, 1, model.masses(), vec![(0, 1), (1, 2)]).unwrap();
        let mut points = vec![t.clone()];
        for _ in 0..400 {
            t.step(&mut s, 2.0).unwrap();
            points.push(t.clone());
        }
        check_energy(LvcSurrogate::new(model, Signs::Off), 2.0, &points);
    }

    /// `between(b, a)` is `between(a, b)`'s transpose to the bit and the overlap
    /// `evaluate` returns at `b` against `a`; a surrogate restored from
    /// another's state draws the same signs, and its carried state reads back to
    /// the bit; another model's carried point is refused.
    #[test]
    fn overlaps_and_persisted_state() {
        let overlap = Want {
            overlap: true,
            ..Want::default()
        };
        let mut s = LvcSurrogate::new(model(1), Signs::Seeded(6));
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let (_, mut a) = s.evaluate(&[0.0; D], &Want::default(), None).unwrap();
        let mut resumed = LvcSurrogate::new(model(1), Signs::Seeded(99));
        resumed.state_in(&s.state_out()).unwrap();
        for _ in 0..50 {
            let r = point(&mut rng, D, 2.0);
            let (p, b) = s.evaluate(&r, &overlap, Some(&a)).unwrap();
            let (ab, ba) = (s.between(&a, &b).unwrap(), s.between(&b, &a).unwrap());
            for i in 0..N {
                for j in 0..N {
                    assert_eq!(ab[i][j].to_bits(), ba[j][i].to_bits());
                }
            }
            assert_eq!(p.overlap.as_ref(), Some(&ab));
            let back = resumed.carried_in(&s.carried_out(&a)).unwrap();
            assert_eq!(back, a);
            assert_eq!(
                resumed.evaluate(&r, &overlap, Some(&back)).unwrap(),
                (p, b.clone())
            );
            a = b;
        }
        assert!(s.carried_in(&[0; 32]).is_err());
        let other = Vectors(vec![1.0, 0.0, 0.0, 1.0]);
        assert!(matches!(s.between(&a, &other), Err(Error::Backend(_))));
        assert!(matches!(
            s.evaluate(&[0.0; D], &overlap, Some(&other)),
            Err(Error::Backend(_))
        ));
    }

    /// Constant dipoles of three states in two components, at 200 seeded points:
    /// turned back by the eigenvectors `V M Vᵀ` is the diabatic matrix within
    /// 1e-14 (rounding of numbers under 1), and `M` exactly symmetric, in one
    /// block of states and in two. Not wanted, or with none given, none is
    /// returned. No component, four, a shape and an asymmetry are refused.
    #[test]
    fn the_dipoles_are_in_the_eigenstates() {
        let mu = [
            vec![
                vec![0.5, 0.1, -0.7],
                vec![0.1, -0.2, 0.3],
                vec![-0.7, 0.3, 0.9],
            ],
            vec![
                vec![0.0, 0.4, 0.0],
                vec![0.4, 0.0, 0.0],
                vec![0.0, 0.0, 0.6],
            ],
        ];
        let want = Want {
            dipoles: true,
            ..Want::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(6840);
        for blocks in [vec![vec![0, 1, 2]], vec![vec![0, 2], vec![1]]] {
            let bare = LvcSurrogate::new(model(3), Signs::Seeded(6841))
                .with_blocks(&blocks)
                .unwrap();
            let mut s = bare.clone().with_dipole(&mu).unwrap();
            let mut turned = 0.0_f64;
            for _ in 0..100 {
                let r: Vec<f64> = (0..s.model().dim())
                    .map(|_| rng.random_range(-2.0..2.0))
                    .collect();
                let (p, Vectors(v)) = s.evaluate(&r, &want, None).unwrap();
                let all = p.dipoles.unwrap();
                assert_eq!(all.len(), 2);
                for (m, mu) in all.iter().zip(&mu) {
                    for a in 0..3 {
                        for b in 0..3 {
                            assert_eq!(m[a][b].to_bits(), m[b][a].to_bits());
                            let back: f64 = (0..9)
                                .map(|k| v[3 * a + k / 3] * m[k / 3][k % 3] * v[3 * b + k % 3])
                                .sum();
                            assert!((back - mu[a][b]).abs() <= 1e-14, "{back}");
                            turned = turned.max((m[a][b] - mu[a][b]).abs());
                        }
                    }
                }
                let (p, _) = s.evaluate(&r, &Want::default(), None).unwrap();
                assert_eq!(p.dipoles, None);
                let (p, _) = bare.clone().evaluate(&r, &want, None).unwrap();
                assert_eq!(p.dipoles, None);
            }
            assert!(turned > 0.1, "{turned}");
        }
        let refused = |mu: &[Vec<Vec<f64>>]| {
            let s = LvcSurrogate::new(model(3), Signs::Off);
            s.with_dipole(mu).unwrap_err()
        };
        assert!(refused(&[]).contains("0 dipole components"));
        assert!(refused(&vec![mu[0].clone(); 4]).contains("4 dipole components"));
        assert!(refused(&[vec![vec![1.0]]]).contains("dipole[0] is not 3 by 3"));
        let mut skew = mu[1].clone();
        skew[0][1] = 0.5;
        assert!(refused(&[mu[0].clone(), skew]).contains("dipole[1] is not symmetric"));
    }
}
