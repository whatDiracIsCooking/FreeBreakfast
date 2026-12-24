//! The surface matrices S, D and A, and each method's K and R (#5667), the
//! README's "The matrices" and "The methods":
//! `pyscf.solvent.pcm.get_D_S` and `PCM.build`.
//!
//! Every matrix is column-major `n × n`, `n` the surface's point count.
//! [`Solver`] factors `K` once; [`Solver::solve`] is `K⁻¹ R v` and
//! [`Solver::solve_transpose`] its transpose `Rᵀ K⁻ᵀ v`, which the energy's
//! derivatives need where `K⁻¹ R` is not symmetric.

use std::f64::consts::{FRAC_2_PI, FRAC_2_SQRT_PI, PI};

use contracts::debug_requires;
use faer::linalg::solvers::{PartialPivLu, Solve};
use faer::{Mat, MatRef};
use fb_core::{eq, lt};
use libm::erf;

use crate::surface::{Surface, distance};

/// A member of the PCM family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// The conductor-like PCM, `f = (ε − 1)/ε`.
    CPcm,
    /// COSMO: C-PCM under `f = (ε − 1)/(ε + 1/2)`.
    Cosmo,
    /// The integral-equation-formalism PCM.
    IefPcm,
    /// The surface and simulation of volume polarization, `K` symmetrized.
    SsVPe,
}

impl Method {
    /// The dielectric scaling `f(ε)`, 1 at an infinite `ε`.
    #[must_use]
    pub fn scaling(self, epsilon: f64) -> f64 {
        if epsilon.is_infinite() {
            return 1.0;
        }
        let shift = match self {
            Method::CPcm => 0.0,
            Method::Cosmo => 0.5,
            Method::IefPcm | Method::SsVPe => 1.0,
        };
        (epsilon - 1.0) / (epsilon + shift)
    }

    /// Whether `K` and `R` hold the double layer `D`.
    #[must_use]
    pub fn has_double_layer(self) -> bool {
        matches!(self, Method::IefPcm | Method::SsVPe)
    }
}

/// S, D and A of a surface.
#[derive(Clone, Debug)]
pub struct Matrices {
    /// The Coulomb matrix of the smeared unit charges.
    pub s: Mat<f64>,
    /// The double layer: row `P` the field point, column `Q` the source
    /// whose normal enters.
    pub d: Mat<f64>,
    /// The areas, A's diagonal.
    pub a: Vec<f64>,
}

impl Matrices {
    /// The matrices of `surface`.
    #[must_use]
    pub fn new(surface: &Surface) -> Matrices {
        let n = surface.len();
        let s = Mat::from_fn(n, n, |p, q| {
            if p == q {
                return surface.self_interaction(p);
            }
            let pair = Pair::new(surface, p, q);
            erf(pair.x) / pair.r
        });
        let d = Mat::from_fn(n, n, |p, q| {
            if p == q {
                return -surface.zetas[p] * FRAC_2_PI.sqrt() / (2.0 * surface.radii[p]);
            }
            let pair = Pair::new(surface, p, q);
            pair.field() * pair.along(surface.normals[q])
        });
        Matrices {
            s,
            d,
            a: surface.areas.clone(),
        }
    }

    /// `D A`.
    fn da(&self) -> Mat<f64> {
        Mat::from_fn(self.a.len(), self.a.len(), |p, q| {
            self.d[(p, q)] * self.a[q]
        })
    }

    /// `K` and `R` of `method` at the dielectric constant `epsilon`.
    #[debug_requires(lt!(0.0, epsilon), "the dielectric constant is positive")]
    #[must_use]
    pub fn k_and_r(&self, method: Method, epsilon: f64) -> (Mat<f64>, Mat<f64>) {
        let n = self.a.len();
        let f = method.scaling(epsilon);
        if !method.has_double_layer() {
            let r = Mat::from_fn(n, n, |p, q| if p == q { -f } else { 0.0 });
            return (self.s.clone(), r);
        }
        let da = self.da();
        let das = &da * &self.s;
        let k = match method {
            Method::SsVPe => &self.s - (&das + das.transpose()) * (f / (4.0 * PI)),
            _ => &self.s - &das * (f / (2.0 * PI)),
        };
        let r = Mat::from_fn(n, n, |p, q| {
            f / (2.0 * PI) * da[(p, q)] - if p == q { f } else { 0.0 }
        });
        (k, r)
    }
}

/// One off-diagonal pair of smeared charges.
pub(crate) struct Pair {
    /// `r_P − r_Q`.
    pub(crate) d: [f64; 3],
    /// `|r_P − r_Q|`.
    pub(crate) r: f64,
    /// `ζ_PQ r`, `ζ_PQ = ζ_P ζ_Q / √(ζ_P² + ζ_Q²)`.
    pub(crate) x: f64,
}

impl Pair {
    pub(crate) fn new(surface: &Surface, p: usize, q: usize) -> Pair {
        let (a, b) = (surface.points[p], surface.points[q]);
        let (zp, zq) = (surface.zetas[p], surface.zetas[q]);
        let r = distance(a, b);
        let zeta = zp * zq / (zp * zp + zq * zq).sqrt();
        Pair {
            d: [0, 1, 2].map(|k| a[k] - b[k]),
            r,
            x: zeta * r,
        }
    }

    /// `g(r) = −(dS/dr)/r = erf(ζr)/r³ − 2ζ exp(−ζ²r²)/(√π r²)`: `D` is
    /// `g (r_P − r_Q)·n_Q`, and `∂S/∂r_P` is `−g (r_P − r_Q)`.
    pub(crate) fn field(&self) -> f64 {
        let gauss = FRAC_2_SQRT_PI * self.x * (-self.x * self.x).exp();
        (erf(self.x) - gauss) / (self.r * self.r * self.r)
    }

    /// `(r_P − r_Q)·n`.
    pub(crate) fn along(&self, n: [f64; 3]) -> f64 {
        self.d[0] * n[0] + self.d[1] * n[1] + self.d[2] * n[2]
    }
}

/// `K q = R v` of one surface, method and dielectric constant, `K` factored.
#[derive(Clone, Debug)]
pub struct Solver {
    k: PartialPivLu<f64>,
    r: Mat<f64>,
}

impl Solver {
    /// Factors `K` of `matrices`.
    #[must_use]
    pub fn new(matrices: &Matrices, method: Method, epsilon: f64) -> Solver {
        let (k, r) = matrices.k_and_r(method, epsilon);
        Solver {
            k: k.partial_piv_lu(),
            r,
        }
    }

    /// The charges `q = K⁻¹ R v`.
    #[debug_requires(eq!(v.len(), self.r.nrows()), "one value per surface point")]
    #[must_use]
    pub fn solve(&self, v: &[f64]) -> Vec<f64> {
        let b = &self.r * column(v);
        to_vec(self.k.solve(&b).as_ref())
    }

    /// `K⁻¹ b`, `b` not under `R`.
    #[debug_requires(eq!(b.len(), self.r.nrows()), "one value per surface point")]
    #[must_use]
    pub fn inverse(&self, b: &[f64]) -> Vec<f64> {
        to_vec(self.k.solve(column(b)).as_ref())
    }

    /// `p = K⁻ᵀ v`.
    #[debug_requires(eq!(v.len(), self.r.nrows()), "one value per surface point")]
    #[must_use]
    pub fn adjoint(&self, v: &[f64]) -> Vec<f64> {
        to_vec(self.k.solve_transpose(column(v)).as_ref())
    }

    /// The transpose solve's charges `Rᵀ K⁻ᵀ v`.
    #[debug_requires(eq!(v.len(), self.r.nrows()), "one value per surface point")]
    #[must_use]
    pub fn solve_transpose(&self, v: &[f64]) -> Vec<f64> {
        let p = self.k.solve_transpose(column(v));
        to_vec((self.r.transpose() * &p).as_ref())
    }
}

/// `x` as an `n × 1` matrix.
fn column(x: &[f64]) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(x, x.len(), 1)
}

/// The one column of `m`.
fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    m.col(0).iter().copied().collect()
}
