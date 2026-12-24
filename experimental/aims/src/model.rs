//! The two-state linear-vibronic cone and its 1D cut, in atomic units.
//!
//! In the diabatic basis the potential is
//!
//! `W(x, y) = ½ k (x² + y²)·1 + κ x·σz + λ y·σx`
//!
//! in two coordinates of one mass `m`; the intersection is at the origin. The
//! cut fixes `y = b`, so x is the only coordinate and the adiabatic gap at
//! x = 0 is `2 λ b`.
//!
//! [`Lvc`] is the same kind of model with any number of states and
//! coordinates and a mass per coordinate.

use std::path::Path;

use serde::Deserialize;

/// A real symmetric 2×2 matrix, `m[row][column]`, in the diabatic basis.
pub type Mat2 = [[f64; 2]; 2];

/// A two-state diabatic model: the potential matrix and its gradient in closed form.
pub trait Diabatic {
    /// The number of nuclear coordinates.
    fn dim(&self) -> usize;
    /// The nuclear mass, the same on every coordinate.
    fn mass(&self) -> f64;
    /// `W(r)`. `r` has [`Diabatic::dim`] entries.
    fn w(&self, r: &[f64]) -> Mat2;
    /// `∂W/∂r_k` at `r`, one matrix per coordinate.
    fn grad_w(&self, r: &[f64]) -> Vec<Mat2>;
}

/// The cone's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cone {
    /// The nuclear mass `m`.
    pub mass: f64,
    /// The common harmonic force constant `k`.
    pub k: f64,
    /// The tuning slope `κ` (of `x σz`).
    pub kappa: f64,
    /// The coupling slope `λ` (of `y σx`).
    pub lambda: f64,
}

impl Cone {
    /// The milestone's starting parameters: `m = 2000`, `κ = λ = 0.01`, `k = 0`.
    pub const STANDARD: Cone = Cone {
        mass: 2000.0,
        k: 0.0,
        kappa: 0.01,
        lambda: 0.01,
    };

    fn w_at(&self, x: f64, y: f64) -> Mat2 {
        let h = 0.5 * self.k * (x * x + y * y);
        let z = self.kappa * x;
        let c = self.lambda * y;
        [[h + z, c], [c, h - z]]
    }
}

impl Diabatic for Cone {
    fn dim(&self) -> usize {
        2
    }

    fn mass(&self) -> f64 {
        self.mass
    }

    fn w(&self, r: &[f64]) -> Mat2 {
        self.w_at(r[0], r[1])
    }

    fn grad_w(&self, r: &[f64]) -> Vec<Mat2> {
        let (kx, ky) = (self.k * r[0], self.k * r[1]);
        vec![
            [[kx + self.kappa, 0.0], [0.0, kx - self.kappa]],
            [[ky, self.lambda], [self.lambda, ky]],
        ]
    }
}

/// The cone at fixed `y = b`: one coordinate, x.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    /// The cone the cut is taken through.
    pub cone: Cone,
    /// The fixed `y`; the gap at x = 0 is `2 λ b`.
    pub b: f64,
}

impl Cut {
    /// The standard cone cut with a gap of 0.01 hartree at x = 0 (`b = 0.5`).
    pub const WIDE: Cut = Cut {
        cone: Cone::STANDARD,
        b: 0.5,
    };

    /// The standard cone cut with a gap of 0.002 hartree at x = 0 (`b = 0.1`).
    pub const NARROW: Cut = Cut {
        cone: Cone::STANDARD,
        b: 0.1,
    };

    /// The adiabatic gap at x = 0, `2 λ b` (taking `b ≥ 0`).
    pub fn gap(&self) -> f64 {
        2.0 * self.cone.lambda * self.b
    }
}

impl Diabatic for Cut {
    fn dim(&self) -> usize {
        1
    }

    fn mass(&self) -> f64 {
        self.cone.mass
    }

    fn w(&self, r: &[f64]) -> Mat2 {
        self.cone.w_at(r[0], self.b)
    }

    fn grad_w(&self, r: &[f64]) -> Vec<Mat2> {
        let kx = self.cone.k * r[0];
        vec![[[kx + self.cone.kappa, 0.0], [0.0, kx - self.cone.kappa]]]
    }
}

/// The adiabatic states of a real symmetric 2×2 matrix, in closed form.
///
/// Returns the energies ascending and the eigenvectors as columns,
/// `v[component][state]`. The sign convention is that of the mixing angle
/// `θ = ½ atan2(W₁₂, (W₁₁ − W₂₂)/2)`, upper state `(cos θ, sin θ)`, lower
/// `(−sin θ, cos θ)`; it is continuous except where `W₁₂ = 0` and
/// `W₁₁ < W₂₂`, across which both states flip.
pub fn diagonalize(w: &Mat2) -> ([f64; 2], Mat2) {
    let mean = 0.5 * (w[0][0] + w[1][1]);
    let half = 0.5 * (w[0][0] - w[1][1]);
    let c = w[0][1];
    let r = half.hypot(c);
    let theta = 0.5 * c.atan2(half);
    let (s, co) = theta.sin_cos();
    ([mean - r, mean + r], [[-s, co], [co, s]])
}

/// A linear-vibronic model of N diabatic states in D coordinates,
///
/// `W(r) = ½ rᵀ K r · 1 + W0 + Σ_k r_k W1_k`,
///
/// in atomic units, with a mass per coordinate. Built in code by
/// [`Lvc::new`] or read from a TOML file by [`Lvc::read`]:
///
/// ```toml
/// masses = [2000, 500]                          # D
/// k  = [[2e-3, 1e-3], [1e-3, 4e-3]]             # D × D, symmetric
/// w0 = [[0.0, 1e-3], [1e-3, 5e-2]]              # N × N, symmetric
/// w1 = [                                        # D of N × N, symmetric
///     [[1e-2, 0.0], [0.0, -1e-2]],
///     [[0.0, 1e-2], [1e-2, 0.0]],
/// ]
/// ```
///
/// A published model in dimensionless coordinates `q_k` of frequency `ω_k`
/// (`½ Σ_k ω_k (p_k² + q_k²)`) is one with `r = q`, `masses[k] = 1/ω_k` and
/// `K = diag(ω_k)`. The file takes it as printed: `omega` in place of `masses`
/// and `k`, and with `unit = "eV"` every energy (`omega`, `w0`, `w1`) in eV.
#[derive(Clone, Debug, PartialEq)]
pub struct Lvc {
    states: usize,
    masses: Vec<f64>,
    k: Vec<f64>,
    w0: Vec<f64>,
    w1: Vec<Vec<f64>>,
}

/// One hartree in electronvolts (CODATA 2018).
pub const HARTREE_IN_EV: f64 = 27.211386245988;

/// The file's tables, as written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LvcFile {
    unit: Option<String>,
    omega: Option<Vec<f64>>,
    masses: Option<Vec<f64>>,
    k: Option<Vec<Vec<f64>>>,
    w0: Vec<Vec<f64>>,
    w1: Vec<Vec<Vec<f64>>>,
}

/// `rows` row-major, if they are a finite, exactly symmetric n × n matrix.
pub(crate) fn symmetric(name: &str, rows: &[Vec<f64>], n: usize) -> Result<Vec<f64>, String> {
    if rows.len() != n || rows.iter().any(|row| row.len() != n) {
        return Err(format!("{name} is not {n} by {n}"));
    }
    for (i, row) in rows.iter().enumerate() {
        for (j, x) in row.iter().enumerate() {
            if !x.is_finite() {
                return Err(format!("{name}[{i}][{j}] is {x}"));
            }
            if *x != rows[j][i] {
                return Err(format!(
                    "{name} is not symmetric: [{i}][{j}] is {x:e}, [{j}][{i}] {:e}",
                    rows[j][i]
                ));
            }
        }
    }
    Ok(rows.concat())
}

impl Lvc {
    /// The model of these matrices, given as rows: D masses, `k` D × D, `w0`
    /// N × N and `w1` D matrices N × N. Refused, saying why, if D or N is 0, a
    /// shape disagrees, a matrix is not exactly symmetric, a number is not
    /// finite or a mass is not positive.
    pub fn new(
        masses: Vec<f64>,
        k: &[Vec<f64>],
        w0: &[Vec<f64>],
        w1: &[Vec<Vec<f64>>],
    ) -> Result<Self, String> {
        let (dim, states) = (masses.len(), w0.len());
        if dim == 0 || states == 0 {
            return Err(format!("{states} states in {dim} coordinates"));
        }
        if let Some(i) = masses.iter().position(|m| !(m.is_finite() && *m > 0.0)) {
            return Err(format!("masses[{i}] is {}, not positive", masses[i]));
        }
        if w1.len() != dim {
            return Err(format!("w1 has {} matrices, not {dim}", w1.len()));
        }
        Ok(Lvc {
            states,
            k: symmetric("k", k, dim)?,
            w0: symmetric("w0", w0, states)?,
            w1: w1
                .iter()
                .enumerate()
                .map(|(i, m)| symmetric(&format!("w1[{i}]"), m, states))
                .collect::<Result<_, _>>()?,
            masses,
        })
    }

    /// The model `text` describes, in the TOML format above; an unknown key is refused.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut file: LvcFile = toml::from_str(text).map_err(|e| e.to_string())?;
        match (file.unit.as_deref(), &mut file.omega) {
            (None, _) => {}
            (Some("eV"), Some(omega)) => {
                let w1 = file.w1.iter_mut().flatten();
                let rows = file.w0.iter_mut().chain(w1);
                for x in rows.chain([omega]).flatten() {
                    *x /= HARTREE_IN_EV;
                }
            }
            (Some("eV"), None) => return Err("unit = \"eV\" goes with omega".into()),
            (Some(unit), _) => return Err(format!("unit {unit:?} is not \"eV\"")),
        }
        let (masses, k) = match (file.omega, file.masses, file.k) {
            (Some(omega), None, None) => {
                let row = |i: usize| {
                    let mut row = vec![0.0; omega.len()];
                    row[i] = omega[i];
                    row
                };
                let k = (0..omega.len()).map(row).collect();
                (omega.iter().map(|w| 1.0 / w).collect(), k)
            }
            (None, Some(masses), Some(k)) => (masses, k),
            _ => return Err("either omega, or masses and k".into()),
        };
        Lvc::new(masses, &k, &file.w0, &file.w1)
    }

    /// The model in the file at `path` ([`Lvc::parse`]).
    pub fn read(path: &Path) -> Result<Self, String> {
        std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|text| Lvc::parse(&text))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// N, the number of states.
    pub fn states(&self) -> usize {
        self.states
    }

    /// D, the number of coordinates.
    pub fn dim(&self) -> usize {
        self.masses.len()
    }

    /// The mass of each coordinate.
    pub fn masses(&self) -> &[f64] {
        &self.masses
    }

    /// `K`, row-major D × D.
    pub fn k(&self) -> &[f64] {
        &self.k
    }

    /// `W0`, row-major N × N.
    pub fn w0(&self) -> &[f64] {
        &self.w0
    }

    /// `W1_k`, row-major N × N, one per coordinate.
    pub fn w1(&self) -> &[Vec<f64>] {
        &self.w1
    }

    /// `K r`, the gradient of the part common to every state.
    pub fn harmonic_gradient(&self, r: &[f64]) -> Vec<f64> {
        self.k
            .chunks(self.dim())
            .map(|row| row.iter().zip(r).map(|(k, x)| k * x).sum())
            .collect()
    }

    /// `W(r)`, row-major N × N. `r` has [`Lvc::dim`] entries.
    pub fn w(&self, r: &[f64]) -> Vec<f64> {
        let harmonic: f64 = self
            .harmonic_gradient(r)
            .iter()
            .zip(r)
            .map(|(g, x)| 0.5 * g * x)
            .sum();
        let mut w = self.w0.clone();
        for (x, w1) in r.iter().zip(&self.w1) {
            for (w, w1) in w.iter_mut().zip(w1) {
                *w += x * w1;
            }
        }
        for i in 0..self.states {
            w[i * self.states + i] += harmonic;
        }
        w
    }
}

/// The cone as a linear-vibronic model: the same `W` in the same two coordinates.
impl From<Cone> for Lvc {
    fn from(cone: Cone) -> Self {
        let (kappa, lambda) = (cone.kappa, cone.lambda);
        Lvc {
            states: 2,
            masses: vec![cone.mass; 2],
            k: vec![cone.k, 0.0, 0.0, cone.k],
            w0: vec![0.0; 4],
            w1: vec![
                vec![kappa, 0.0, 0.0, -kappa],
                vec![0.0, lambda, lambda, 0.0],
            ],
        }
    }
}

/// The cut as a linear-vibronic model in x alone: `W0 = ½ k b² · 1 + λ b σx`.
impl From<Cut> for Lvc {
    fn from(cut: Cut) -> Self {
        let Cone {
            mass,
            k,
            kappa,
            lambda,
        } = cut.cone;
        let (h, c) = (0.5 * k * cut.b * cut.b, lambda * cut.b);
        Lvc {
            states: 2,
            masses: vec![mass],
            k: vec![k],
            w0: vec![h, c, c, h],
            w1: vec![vec![kappa, 0.0, 0.0, -kappa]],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "
        masses = [2000, 500]
        k = [[2e-3, 1e-3], [1e-3, 4e-3]]
        w0 = [[0, 1e-3], [1e-3, 5e-2]]
        w1 = [[[1e-2, 0], [0, -1e-2]], [[0, 2e-2], [2e-2, 0]]]
    ";

    /// The text form reads to the model built in code, whose `W` at (2, −1) is
    /// the definition's by hand: `½ rᵀKr = ½(0.008 − 0.004 + 0.004) = 0.004`.
    #[test]
    fn lvc_reads_its_file() {
        let model = Lvc::parse(TEXT).unwrap();
        let built = Lvc::new(
            vec![2000.0, 500.0],
            &[vec![2e-3, 1e-3], vec![1e-3, 4e-3]],
            &[vec![0.0, 1e-3], vec![1e-3, 5e-2]],
            &[
                vec![vec![1e-2, 0.0], vec![0.0, -1e-2]],
                vec![vec![0.0, 2e-2], vec![2e-2, 0.0]],
            ],
        );
        assert_eq!(built.as_ref(), Ok(&model));
        assert_eq!((model.states(), model.dim()), (2, 2));
        let w = model.w(&[2.0, -1.0]);
        for (x, want) in w.iter().zip([0.024, -0.019, -0.019, 0.034]) {
            assert!((x - want).abs() <= 1e-15, "{w:?}");
        }
    }

    /// A cut's `W` as an `Lvc` is the cut's own, `k b²` included (1e-15, rounding).
    #[test]
    fn a_cut_is_an_lvc() {
        let cut = Cut {
            cone: Cone {
                k: 0.002,
                ..Cone::STANDARD
            },
            b: 0.5,
        };
        let model = Lvc::from(cut);
        assert_eq!(model.masses(), [cut.mass()]);
        for x in [-3.0, 0.0, 1.7] {
            for (a, b) in model.w(&[x]).iter().zip(cut.w(&[x]).concat()) {
                assert!((a - b).abs() <= 1e-15, "at {x}: {a} against {b}");
            }
        }
    }

    /// `omega` in eV is masses `1/ω`, `K = diag(ω)` and every energy in hartree:
    /// `W` at (2, −1) in eV by hand, `½ (0.2·4 + 0.1·1) = 0.45` on the diagonal.
    #[test]
    fn lvc_reads_frequencies_in_ev() {
        let model = Lvc::parse(
            "unit = 'eV'
            omega = [0.2, 0.1]
            w0 = [[-0.5, 0], [0, 0.5]]
            w1 = [[[0.1, 0], [0, -0.1]], [[0, 0.3], [0.3, 0]]]",
        )
        .unwrap();
        let ev = HARTREE_IN_EV;
        assert_eq!(model.masses(), [1.0 / (0.2 / ev), 1.0 / (0.1 / ev)]);
        for (x, want) in model.w(&[2.0, -1.0]).iter().zip([0.15, -0.3, -0.3, 0.75]) {
            assert!((x * ev - want).abs() <= 1e-15, "{x} against {want} eV");
        }
    }

    /// Each malformed model is refused, naming what is wrong.
    #[test]
    fn lvc_refusals() {
        for (from, to, says) in [
            ("[2000, 500]", "[2000, 0]", "masses[1]"),
            ("[2000, 500]", "[2000]", "w1 has 2 matrices, not 1"),
            ("[1e-3, 4e-3]", "[2e-3, 4e-3]", "k is not symmetric"),
            ("[1e-3, 5e-2]", "[1e-3, inf]", "w0[1][1]"),
            ("[0, -1e-2]", "[0]", "w1[0] is not 2 by 2"),
            ("w0 =", "w2 = 1\n w0 =", "unknown field"),
            ("masses = [2000, 500]", "", "either omega, or masses and k"),
            ("masses = [2000, 500]", "omega = [1, 1]", "either omega"),
            ("masses =", "unit = 'eV'\n masses =", "goes with omega"),
            ("masses =", "unit = 'cm-1'\n masses =", "not \"eV\""),
        ] {
            assert!(TEXT.contains(from));
            let e = Lvc::parse(&TEXT.replace(from, to)).unwrap_err();
            assert!(e.contains(says), "{e}");
        }
        let e = Lvc::read(Path::new("/nonexistent/lvc.toml")).unwrap_err();
        assert!(e.starts_with("/nonexistent/lvc.toml: "), "{e}");
    }
}
