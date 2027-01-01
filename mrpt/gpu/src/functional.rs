//! Holds the shape of an energy as a function E(h, B, c), [`Functional`],
//! and what its adjoints share whatever the energy is
//! (`docs/nevpt2_gradient.md`, "The functional E(h, B, c)").
//!
//! | module | holds |
//! |---|---|
//! | `lambda` | where Λ is written and read, [`LambdaMo`] and [`LambdaRead`] |
//! | `orbital` | the orbital source term, [`orbital_source`], and the symmetrization it asks of h̄ and Λ |
//! | `traces` | dm1 and dm2, dm3's traces, backwards |

use crate::integrals::{Counts, rows};

mod lambda;
mod orbital;
mod traces;

pub(crate) use lambda::LambdaAt;
pub use lambda::{LambdaMo, LambdaRead};
pub use orbital::orbital_source;
pub(crate) use orbital::symmetrize;
pub(crate) use traces::{DM1_TRACE, DM2_TRACE, trace_scratch, traces_adjoint};

/// The functional's shape: the class walk's counts, the frozen core in
/// front of them, and the active electrons.
///
/// ```
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// assert_eq!(f.n_mo(), 12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Functional {
    /// The class walk's frame: the correlated core, the active and the
    /// virtual orbitals, and the aux functions.
    pub counts: Counts,
    /// The frozen core orbitals, the lowest, before the correlated core.
    pub frozen: usize,
    /// The active electrons N, `N_α + N_β`: the traces' divisor.
    pub electrons: usize,
    /// The tile cap in bytes ([`TILE_BYTES`] by default, `[nevpt2]
    /// tile_mib` set): every scratch the functional's tables declare and
    /// every build over that scratch tiles under it, so the plan and the
    /// build read one value.
    ///
    /// [`TILE_BYTES`]: crate::integrals::TILE_BYTES
    pub tile_bytes: usize,
}

impl Functional {
    /// Every orbital, `n_f + n_core + n_act + n_virt`.
    #[must_use]
    pub fn n_mo(&self) -> usize {
        let c = &self.counts;
        self.frozen + c.core + c.act + c.virt
    }

    /// The `(device, pinned)` doubles of scratch [`orbital_source`] takes
    /// over `n_ao` AO functions: D on gpu0, `n_ao n_mo`; and its host end,
    /// a batch of Λ's orbital columns on its way down, `n_aux n_mo` a
    /// column, capped as the tile, beside D on its way up, `n_ao n_mo`.
    /// The manager's pass takes its own, made at
    /// `EriManager::lambda_least(dims, (n_mo, n_mo))`.
    ///
    /// ```
    /// use fb_mrpt::functional::Functional;
    /// use fb_mrpt::integrals::{Counts, TILE_BYTES};
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// assert_eq!(f.source_scratch(14), (14 * 12, 10 * 12 * 12 + 14 * 12));
    /// ```
    ///
    /// [`orbital_source`]: crate::functional::orbital_source
    #[must_use]
    pub fn source_scratch(&self, n_ao: usize) -> (usize, usize) {
        let (m, q) = (self.n_mo(), self.counts.aux);
        (n_ao * m, rows(self.tile_bytes, q * m, m) * q * m + n_ao * m)
    }
}
