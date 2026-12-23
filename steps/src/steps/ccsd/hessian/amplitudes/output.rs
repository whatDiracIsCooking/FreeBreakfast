//! `ccsd_hessian_amplitudes`' output's accessors (the step's
//! [`CcsdHessianAmplitudesStep`](super::CcsdHessianAmplitudesStep)).

use super::CcsdHessianAmplitudesOutput;

impl CcsdHessianAmplitudesOutput {
    /// t^x and t^F, `(o² v² + o v) × (3 n_atom + 3)` column-major, the
    /// field's components last: column x `[t2^x, t1^x]` in the amplitudes'
    /// layout, `t2^x[i, j, a, b]` then
    /// `t1^x[i, a]`, each row-major over the active occupied orbitals and
    /// the virtuals, in the SCF's orbitals' gauge.
    #[must_use]
    pub fn t_x(&self) -> &[f64] {
        &self.t_x
    }

    /// The amplitudes' part `Kᵃ + Kᵃᵀ + Q`, `3 n_atom × 3 n_atom`
    /// hartree/bohr², element `(x, y)` at `x 3 n_atom + y`, symmetric but
    /// for Q's rounding (`docs/ccsd_hessian.md`, "The Hessian").
    #[must_use]
    pub fn rows(&self) -> &[f64] {
        &self.rows
    }

    /// The quadratic term `Q_xy = t^x·ζ^y`, as [`rows`](Self::rows) lays
    /// the part: its row x is t^x against every ζ^y.
    #[must_use]
    pub fn quadratic(&self) -> &[f64] {
        &self.quadratic
    }

    /// The field's block of the amplitudes' part, `H_(x, F_c)`, `3 n_atom ×
    /// 3` hartree/(bohr · field) at `3 x + c`, Q's `t^F·ζ^x` in it.
    #[must_use]
    pub fn field(&self) -> &[f64] {
        &self.field[0]
    }

    /// The stacks `[Y^(x), K^x]`, `Y^(x) = h D^(x) + Σ_Q B_Q S^(x)_Q` and
    /// `K^x = Σ_Q B_Q U^x Γ3_rel,Q`, each `n_mo² × (3 n_atom + 3)`
    /// column-major, the field's components last, column x `n_mo × n_mo`
    /// row-major in the SCF's orbitals.
    #[must_use]
    pub fn stacks(&self) -> [&[f64]; 2] {
        [&self.stacks[0], &self.stacks[1]]
    }

    /// The atoms a batch.
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.sizing.atoms
    }

    /// The most iterations a coordinate's solve took and the largest of
    /// their last updates' largest elements.
    #[must_use]
    pub fn convergence(&self) -> (usize, f64) {
        (self.iterations, self.update)
    }
}
