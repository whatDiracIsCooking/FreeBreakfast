//! [`LvcSurrogate`]: the N-state linear-vibronic model [`Lvc`] behind
//! [`Electronic`], as [`crate::electronic::Surrogate`] is for two states.
//!
//! The adiabatic states are a cyclic Jacobi's eigenvectors of `W(r)`; the
//! derivatives are Hellmann–Feynman's, `∇_k E_I = (K r)_k + c_Iᵀ W1_k c_I` and
//! `d_IJ,k = c_Iᵀ W1_k c_J / (E_J − E_I)`: the harmonic part is common to every
//! state, so it couples none.

use rand::RngExt;
use rand_chacha::ChaCha8Rng;

use crate::electronic::{
    self, DEGENERATE_GAP, Electronic, Error, Overlaps, Persist, Point, Signs, Want,
};
use crate::initial::jacobi;
use crate::model::Lvc;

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
    rng: Option<ChaCha8Rng>,
}

impl LvcSurrogate {
    /// The surrogate of `model`, its signs as `signs` says.
    pub fn new(model: Lvc, signs: Signs) -> Self {
        LvcSurrogate {
            model,
            rng: signs.generator(),
        }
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

        let (energies, mut v) = jacobi(self.model.w(geometry), n);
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
            let gap = energies[j] - energies[i];
            if gap.abs() < DEGENERATE_GAP {
                return Err(Error::Degenerate { i, j, gap });
            }
            couplings.push((i, j, element(i, j).into_iter().map(|x| x / gap).collect()));
        }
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
        };
        Ok((point, v))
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
}
