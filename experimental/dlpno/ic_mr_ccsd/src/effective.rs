//! The energy and the effective Hamiltonian of the CAS (#6323).
//!
//! With `W_n(t)` the coefficients of the plan's `heff` block
//! (`crate::plan`) on the region, c⁰ the reference's CI vector and
//! `⟨·⟩_c` the mean over the active determinants,
//!
//! ```text
//! E(t, c) = ⟨0|H|0⟩ + E_CCSD(t) + [⟨Σ_n W_n(t) e_n⟩_c − ⟨Σ_n W_n(0) e_n⟩_c⁰]
//! ```
//!
//! the first the whole molecule's, the second `fb_dlpno_ccsd`'s strong pairs
//! at F⁰, over every LMO, and the bracket the region's. `W_0` has the
//! closed-shell scalar taken out, so no term is in two of the three, and what
//! the LMOs outside the region add is in the first two alone.
//!
//! [`Effective`] is made once a molecule and region, a [`Hamiltonian`] once a
//! set of amplitudes; the CI vector may then change freely. Energies are in
//! hartree. `notes/effective.md` derives the split.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ccsd::pairs::Pairs;

use crate::active::{ActiveSpace, right_root};
use crate::execute::{Amplitudes, Fixed, Integrals, Operators, Program, Sizes};
use crate::plan::{Class, Plan, Space};
use crate::reference::Casscf;
use crate::region::Region;

/// The highest rank of the effective Hamiltonian's active operators.
const MAX_RANK: usize = 4;

/// The effective Hamiltonian's equations on one region: all that has no
/// amplitude in it. No density matrix is, so it holds at any CI vector.
#[derive(Debug)]
pub struct Effective {
    space: ActiveSpace,
    program: Program,
    fixed: Fixed,
    /// `⟨0|H|0⟩` of the whole molecule.
    e_ref: f64,
    /// `⟨Σ_n W_n(0) e_n⟩_c⁰`.
    origin: f64,
    /// F⁰ between the region's LMOs and virtual orbitals, as `ia`'s axes:
    /// zero but for the CASSCF's convergence, and zero in `E_CCSD`.
    brillouin: Vec<f64>,
}

/// `P_CAS H̄ P_CAS` at one set of amplitudes.
#[derive(Clone, Debug, PartialEq)]
pub struct Hamiltonian {
    /// `⟨0|H|0⟩`, the nuclear repulsion in it.
    pub e_ref: f64,
    /// The strong pairs' closed-shell CCSD energy.
    pub e_ccsd: f64,
    /// The rest, over the determinants as [`ActiveSpace::operator`] has them,
    /// not symmetric: every term with an active label, less its mean over the
    /// reference's CI vector at no amplitudes, and the region's
    /// `2 Σ F⁰_ia t_ia`, which `e_ccsd` is without.
    pub active: Vec<f64>,
}

/// What is added for the local cuts. None depends on the CI vector, and
/// [`Hamiltonian`] has none of them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Corrections {
    /// `E_weak`, the weak pairs' SC-LMP2 energies: they are not in
    /// [`Hamiltonian::e_ccsd`].
    pub e_weak: f64,
    /// `ΔE_PNO`, of the cut natural-orbital spaces.
    pub delta_e_pno: f64,
    /// `ΔE_crude`, the pairs the crude pass dropped.
    pub delta_e_crude: f64,
    /// `ΔE_DIP`, the prescreened pairs.
    pub delta_e_dip: f64,
    /// `ΔE_active`, the first-order energies with the active space of what
    /// is outside the region.
    pub delta_e_active: f64,
}

/// The energy and its parts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Energy {
    /// `⟨0|H|0⟩`.
    pub e_ref: f64,
    /// `E_CCSD`.
    pub e_ccsd: f64,
    /// The bracket: every term with an active label, and what relaxing the
    /// CI vector does.
    pub e_active: f64,
    /// What is added for the cuts.
    pub corrections: Corrections,
}

impl Effective {
    /// The equations of `plan`'s `heff` on `region`, which is `casscf`'s.
    ///
    /// # Errors
    ///
    /// The executor's: the plan reads integrals with more than two virtual
    /// labels, which the committed one does not.
    #[debug_requires(
        eq!(region.n_active, casscf.space.n_orb()),
        "the region has the reference's active orbitals"
    )]
    pub fn new(plan: &Plan, casscf: &Casscf, region: &Region) -> Result<Effective> {
        let sizes = Sizes {
            core: region.members.len(),
            active: region.n_active,
            virtuals: region.virtuals.len(),
        };
        // Every amplitude's virtual labels end on the integrals, which take
        // two at most.
        let mut g = Integrals::default();
        let virtuals = |x: &[Space; 4]| x.iter().filter(|&&x| x == Space::Virtual).count();
        for spaces in Integrals::BLOCKS.into_iter().filter(|x| virtuals(x) <= 2) {
            g.insert(spaces, region.g(spaces));
        }
        let space = casscf.space.clone();
        let program = Program::new(&plan.heff, sizes, space.n_elec());
        let fixed = program.fix(&Operators {
            h: &region.h,
            f_active: &region.f_active,
            g: &g,
            gamma: &[],
        })?;
        let n = region.n();
        let brillouin = region
            .range(Space::Virtual)
            .flat_map(|a| &region.fock[n * a..][..sizes.core])
            .copied()
            .collect();
        let mut made = Effective {
            space,
            program,
            fixed,
            e_ref: casscf.energy,
            origin: 0.0,
            brillouin,
        };
        let none = Class::ALL.map(|class| (class, vec![0.0; sizes.elements(class)]));
        made.origin = mean(&made.at(&none.into(), 0.0)?.active, &casscf.ci);
        Ok(made)
    }

    /// The effective Hamiltonian at `amplitudes`, the region's raw ones of
    /// every class, weak pairs' doubles in them. `e_ccsd` is
    /// `fb_dlpno_ccsd::energy::Equations::energy` at the closed-shell
    /// amplitudes of the whole molecule.
    ///
    /// # Errors
    ///
    /// A class's amplitudes are missing or not of their size.
    pub fn at(&self, amplitudes: &Amplitudes, e_ccsd: f64) -> Result<Hamiltonian> {
        let made = self.program.evaluate(&self.fixed, amplitudes)?;
        let w: Vec<&[f64]> = (0..=MAX_RANK)
            .map(|rank| &made[&format!("W{rank}")][..])
            .collect();
        let mut active = self.space.operator(&w);
        let singles: f64 = self
            .brillouin
            .iter()
            .zip(&amplitudes[&Class::Ia])
            .map(|(f, t)| 2.0 * f * t)
            .sum();
        for x in active.iter_mut().step_by(self.space.len() + 1) {
            *x += singles - self.origin;
        }
        Ok(Hamiltonian {
            e_ref: self.e_ref,
            e_ccsd,
            active,
        })
    }
}

impl Hamiltonian {
    /// The energy of the normalised CI vector `ci`, its expectation value,
    /// and the parts of it.
    #[debug_requires(eq!(self.active.len(), ci.len().pow(2)), "ci is over the determinants")]
    #[must_use]
    pub fn energy(&self, ci: &[f64], corrections: Corrections) -> Energy {
        Energy {
            e_ref: self.e_ref,
            e_ccsd: self.e_ccsd,
            e_active: mean(&self.active, ci),
            corrections,
        }
    }

    /// The eigenvalue whose right eigenvector overlaps the most with `ci`,
    /// and that vector: [`right_root`]. The eigenvalue is the vector's
    /// [`Energy::uncorrected`].
    ///
    /// # Errors
    ///
    /// [`right_root`]'s.
    pub fn root(&self, ci: &[f64]) -> Result<(f64, Vec<f64>)> {
        let (value, vector) = right_root(&self.active, ci)?;
        Ok((self.e_ref + self.e_ccsd + value, vector))
    }
}

impl Corrections {
    /// The closed-shell part's, of the classified `pairs`.
    #[must_use]
    pub fn of_pairs(pairs: &Pairs) -> Corrections {
        Corrections {
            e_weak: pairs.e_weak(),
            delta_e_pno: pairs.delta_e_pno(),
            delta_e_crude: pairs.delta_e_crude(),
            delta_e_dip: pairs.delta_e_dip,
            delta_e_active: 0.0,
        }
    }

    /// All five.
    #[must_use]
    pub fn sum(&self) -> f64 {
        self.e_weak + self.delta_e_pno + self.delta_e_crude + self.delta_e_dip + self.delta_e_active
    }
}

impl Energy {
    /// `⟨0|H|0⟩ + E_CCSD` and the bracket, which the CI vector is relaxed on.
    #[must_use]
    pub fn uncorrected(&self) -> f64 {
        self.e_ref + self.e_ccsd + self.e_active
    }

    /// The total energy, every correction in it.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.uncorrected() + self.corrections.sum()
    }

    /// The total less `⟨0|H|0⟩`.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        self.e_ccsd + self.e_active + self.corrections.sum()
    }
}

/// `cᵀ M c`.
fn mean(matrix: &[f64], c: &[f64]) -> f64 {
    let n = c.len();
    let applied = matmul(matrix, (n, n), false, c, (n, 1), false);
    c.iter().zip(&applied).map(|(x, y)| x * y).sum()
}
