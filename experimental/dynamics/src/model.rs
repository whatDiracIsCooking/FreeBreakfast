//! The two-state linear-vibronic cone and its 1D cut, in atomic units.
//!
//! In the diabatic basis the potential is
//!
//! `W(x, y) = ½ k (x² + y²)·1 + κ x·σz + λ y·σx`
//!
//! in two coordinates of one mass `m`; the intersection is at the origin. The
//! cut fixes `y = b`, so x is the only coordinate and the adiabatic gap at
//! x = 0 is `2 λ b`.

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
