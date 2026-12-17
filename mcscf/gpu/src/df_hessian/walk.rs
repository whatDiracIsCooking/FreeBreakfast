//! Where the CASSCF's `df_hessian`'s derivative runs write
//! (`docs/casscf_hessian.md`, "Steps"), moved from `fb-steps`'
//! `casscf/hessian/walk.rs` (#3791): one root's run into the step's
//! stacks ([`HessianStacks`]); a state average's at fixed weights the
//! average's run into its right-hand sides and root I's one-hot run into
//! F^\[x\] and the root's own; with dynamic weights each root's one-hot
//! run into its own stacks ([`HessianStacks::roots`]), or walked into one
//! root's, which the step's fold folds as each run ends.

use std::ops::Range;

use crate::derivative::Stacks;

/// The step's stacks, the CASSCF's `df_hessian`'s `Output`'s, as the runs
/// write and the fold reads them: each `3 n_atom + 3` columns
/// ([`stack_columns`](super::stack_columns)), the field's three last.
pub struct HessianStacks<'s> {
    /// F^\[x\], `n_mo²` a column.
    pub fock: &'s mut [f64],
    /// The right-hand sides' orbital, CI and Θ rows, a column each.
    pub rhs_orbital: &'s mut [f64],
    /// The CI rows, `dim × nroots` a column.
    pub rhs_ci: &'s mut [f64],
    /// The rotating pairs' rows.
    pub rhs_theta: &'s mut [f64],
    /// H̃^x, `nroots²` a column.
    pub hamiltonian: &'s mut [f64],
    /// A state average's root's own right-hand sides, orbital, CI and Θ.
    pub root_rhs: [&'s mut [f64]; 3],
    /// With dynamic weights every root's one-hot F^\[x\], orbital, CI and
    /// Θ rows, a root a stack (one root's when walked).
    pub roots: [&'s mut [f64]; 4],
    /// The roots.
    pub n_roots: usize,
    /// Whether the roots' stacks hold one root's at a time.
    pub walked: bool,
    /// With dynamic weights z·G_s^x, `nroots` a column.
    pub z_g_x: &'s mut [f64],
    /// With dynamic weights E_s^(x) + V_nn^x, `nroots` a column.
    pub energy_x: &'s mut [f64],
    /// The field's connection, `3 n_atom × 3`.
    pub field_connection: &'s mut [f64],
}

impl HessianStacks<'_> {
    /// The same stacks, borrowed for a shorter while: a [`Targets`] over
    /// them for the walk, the stacks whole again after it.
    pub fn reborrow(&mut self) -> HessianStacks<'_> {
        let [orbital, ci, theta] = &mut self.root_rhs;
        let [f, o, c, t] = &mut self.roots;
        HessianStacks {
            fock: self.fock,
            rhs_orbital: self.rhs_orbital,
            rhs_ci: self.rhs_ci,
            rhs_theta: self.rhs_theta,
            hamiltonian: self.hamiltonian,
            root_rhs: [orbital, ci, theta],
            roots: [f, o, c, t],
            n_roots: self.n_roots,
            walked: self.walked,
            z_g_x: self.z_g_x,
            energy_x: self.energy_x,
            field_connection: self.field_connection,
        }
    }
}

/// Which run of a run of atoms writes.
#[derive(Clone, Copy)]
pub enum Which {
    /// One root's, into the step's stacks.
    Single,
    /// A state average's at its weights: the right-hand sides and H̃^x,
    /// F^\[x\] into the run's scratch.
    Average,
    /// Root I's one-hot run: F^\[x\] and the root's right-hand sides, H̃^x
    /// into the run's scratch.
    Root,
    /// With dynamic weights root s's one-hot run into its own stacks (or
    /// walked into the one root's the step holds), H̃^x
    /// (which no weight moves) root 0's into the step's and the others'
    /// into the run's scratch.
    OneHot(usize),
}

/// The step's stacks and a run's scratch, the runs' targets.
pub struct Targets<'s> {
    out: HessianStacks<'s>,
    /// The average's F^\[x\] and the other runs' H̃^x of a run, a state
    /// average's; empty for one root.
    scratch: (&'s mut [f64], &'s mut [f64]),
    /// The stacks' columns, `3 n_atom` and the field's three.
    n3: usize,
}

/// The coordinates `x` of `slab`, a stack of `n3` blocks.
fn rows<'a>(slab: &'a mut [f64], n3: usize, x: &Range<usize>) -> &'a mut [f64] {
    let len = slab.len() / n3;
    &mut slab[len * x.start..len * x.end]
}

/// The coordinates `x` of root `s`'s stack in `slab`, `roots` stacks of
/// `n3` blocks each.
fn root_rows<'a>(
    slab: &'a mut [f64],
    (s, roots, n3): (usize, usize, usize),
    x: &Range<usize>,
) -> &'a mut [f64] {
    let len = slab.len() / roots;
    rows(&mut slab[s * len..(s + 1) * len], n3, x)
}

/// The head of a run's scratch `slab` the `w` coordinates of a run take,
/// `per` a coordinate.
fn head(slab: &mut [f64], (w, per): (usize, usize)) -> &mut [f64] {
    &mut slab[..w * per]
}

impl<'s> Targets<'s> {
    /// The targets in `out` of `n3` columns, the coordinates' and of one
    /// root the field's, and a run's
    /// scratch `scratch`, `(fock, hamiltonian)`, empty for one root.
    #[must_use]
    pub fn new(
        out: HessianStacks<'s>,
        scratch: (&'s mut [f64], &'s mut [f64]),
        n3: usize,
    ) -> Targets<'s> {
        Targets { out, scratch, n3 }
    }

    /// The step's stacks, which a run has written.
    pub fn out(&mut self) -> &mut HessianStacks<'s> {
        &mut self.out
    }

    /// `which` run's stacks over the columns `x`, of a run `3 first` to `3
    /// last` and of the field `3 n_atom` on, F^\[x\] `m2` and H̃^x `r2` a
    /// column.
    pub fn stacks(
        &mut self,
        which: Which,
        x: &Range<usize>,
        (m2, r2): (usize, usize),
    ) -> Stacks<'_> {
        let (n3, w, o) = (self.n3, x.len(), &mut self.out);
        let roots = o.n_roots;
        let (fock, hamiltonian) = (&mut *self.scratch.0, &mut *self.scratch.1);
        match which {
            Which::Single => Stacks {
                fock: rows(o.fock, n3, x),
                rhs_orbital: rows(o.rhs_orbital, n3, x),
                rhs_ci: rows(o.rhs_ci, n3, x),
                rhs_theta: rows(o.rhs_theta, n3, x),
                hamiltonian: rows(o.hamiltonian, n3, x),
            },
            Which::Average => Stacks {
                fock: head(fock, (w, m2)),
                rhs_orbital: rows(o.rhs_orbital, n3, x),
                rhs_ci: rows(o.rhs_ci, n3, x),
                rhs_theta: rows(o.rhs_theta, n3, x),
                hamiltonian: rows(o.hamiltonian, n3, x),
            },
            Which::Root => {
                let [orbital, ci, theta] = &mut o.root_rhs;
                Stacks {
                    fock: rows(o.fock, n3, x),
                    rhs_orbital: rows(orbital, n3, x),
                    rhs_ci: rows(ci, n3, x),
                    rhs_theta: rows(theta, n3, x),
                    hamiltonian: head(hamiltonian, (w, r2)),
                }
            }
            Which::OneHot(s) => {
                // Walked, one root's stacks hold each root's in turn.
                let at = if o.walked { (0, 1, n3) } else { (s, roots, n3) };
                let [f, orbital, ci, theta] = &mut o.roots;
                Stacks {
                    fock: root_rows(f, at, x),
                    rhs_orbital: root_rows(orbital, at, x),
                    rhs_ci: root_rows(ci, at, x),
                    rhs_theta: root_rows(theta, at, x),
                    hamiltonian: if s == 0 {
                        rows(o.hamiltonian, n3, x)
                    } else {
                        head(hamiltonian, (w, r2))
                    },
                }
            }
        }
    }
}
