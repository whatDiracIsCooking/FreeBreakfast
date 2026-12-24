//! The first-order amplitudes with an active label, each LMO's pair energy
//! with the active space, and the region it chooses (#6322).
//!
//! `t̃ = −R̃⁰ / D`, R̃⁰ the orthogonal residual at no amplitudes and D
//! [`Basis::denominators`] at F⁰'s diagonal, for one [`Key`] at a time. R⁰
//! is the plan's `first_order` block on the [`Region`] of the key's own LMOs:
//! none, one or a pair. A key's energy is `Σ t̃ R̃⁰`, zero or negative.
//!
//! - `ε_iA` is LMO i's over the classes that have i alone;
//! - the region is `{ i : |ε_iA| ≥ t_cut_active }`;
//! - `ΔE_active` is the energy of every key with an LMO outside the region.
//!
//! An LMO far from the active space has the dipole estimate of its ε_iA in
//! place of all this, so what is computed does not grow with
//! the molecule. `notes/first_order.md` is the account.

use std::collections::{BTreeMap, BTreeSet};

use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::linalg::{add, eigh, matmul};
use fb_dlpno_ccsd::pno_integrals::Space as Virtuals;
use fb_dlpno_mp2::prescreen::{self, Lmos, Orbital, dipole_energy};
use fb_dlpno_mp2::thresholds::Thresholds;
use rayon::prelude::*;

use crate::active::MAX_RANK;
use crate::basis::{Basis, Family, Key};
use crate::execute::{Amplitudes, Arrays, Integrals, Operators, Program, Sizes};
use crate::plan::{Block, Class, Label, Plan, Space, Tensor};
use crate::region::{Region, Regions};
use crate::thresholds::MrThresholds;

/// The least a residual is divided by, hartree.
pub const FLOOR: f64 = 0.1;

/// An LMO whose dipole estimate is below this times `t_cut_active` is not
/// computed.
pub const PRESCREEN: f64 = 0.01;

/// One LMO's first-order energy with the active space, `ε_iA`, hartree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PairEnergy {
    /// Over the classes that have the LMO alone.
    Computed(f64),
    /// The dipole estimate, of an LMO that was not computed.
    Estimated(f64),
}

impl PairEnergy {
    /// Either's energy.
    #[must_use]
    pub fn energy(self) -> f64 {
        match self {
            Self::Computed(e) | Self::Estimated(e) => e,
        }
    }
}

/// One key at first order. Its arrays are [`Key`]'s, over `virtuals`.
#[derive(Clone, Debug)]
pub struct Part {
    /// The operators.
    pub key: Key,
    /// Its LMOs: none, one, or two, the lower first.
    pub lmos: Vec<usize>,
    /// The quasi-canonical orbitals of its LMOs' region, or of the space
    /// `crate::spaces` cut from them; their Fock matrix is diagonal.
    pub virtuals: Virtuals,
    /// R⁰, raw.
    pub residual: Vec<Vec<f64>>,
    /// `X t̃`, raw.
    pub amplitudes: Vec<Vec<f64>>,
    /// `Σ t̃ R̃⁰` over the kept functions of each class of the family,
    /// hartree.
    pub energies: Vec<f64>,
}

/// The first-order wave function's active classes and the region.
#[derive(Clone, Debug)]
pub struct FirstOrder {
    /// `ε_iA`, one an LMO.
    pub pair_energies: Vec<PairEnergy>,
    /// The LMOs of the region, sorted.
    pub region: Vec<usize>,
    /// `ΔE_active`, hartree.
    pub delta_e_active: f64,
    /// Every key whose LMOs are all in the region: the active space's own,
    /// then each LMO's and then each pair's.
    pub parts: Vec<Part>,
}

impl FirstOrder {
    /// The first order of the reference `regions` are of, `basis` its own:
    /// at its CI vector and [`crate::reference::Casscf::active_fock`].
    ///
    /// Without active orbitals there is nothing: no part and no region.
    ///
    /// # Errors
    ///
    /// No LMO reaches `t_cut_active`, or an eigendecomposition or a fit of a
    /// region fails.
    pub fn new(
        plan: &Plan,
        regions: &Regions<'_>,
        basis: &Basis,
        thresholds: &MrThresholds,
    ) -> Result<FirstOrder> {
        let casscf = regions.casscf;
        let n = casscf.orbitals.n_lmo();
        let cut = thresholds.t_cut_active;
        let mut out = FirstOrder {
            pair_energies: vec![PairEnergy::Computed(0.0); n],
            region: Vec::new(),
            delta_e_active: 0.0,
            parts: Vec::new(),
        };
        if casscf.space.n_orb() == 0 {
            return Ok(out);
        }

        let far = far_estimates(regions, &thresholds.ccsd.mp2, PRESCREEN * cut)?;
        let near: Vec<usize> = (0..n).filter(|&i| far[i].is_none()).collect();
        let run = Run {
            block: &plan.first_order,
            reads: reads(&plan.first_order),
            regions: &regions.holding(&near),
            basis,
            gamma: casscf.space.rdms(&casscf.ci),
        };
        out.parts = run.parts(&[], &[Family::Sr, Family::Srs])?;
        let families = [
            Family::Sir,
            Family::Si,
            Family::Srsi,
            Family::Sijr,
            Family::Sij,
        ];
        let alone: Vec<Vec<Part>> = near
            .par_iter()
            .map(|&i| run.parts(&[i], &families))
            .collect::<Result<_>>()?;
        for (i, estimate) in far.into_iter().enumerate() {
            if let Some(energy) = estimate {
                out.pair_energies[i] = PairEnergy::Estimated(energy);
                out.delta_e_active += energy;
            }
        }
        for (&i, parts) in near.iter().zip(&alone) {
            let single = parts.iter().filter(|x| x.key.family().cores() == 1);
            let energy = single.map(Part::energy).sum();
            out.pair_energies[i] = PairEnergy::Computed(energy);
            if energy.abs() >= cut {
                out.region.push(i);
            }
        }
        if out.region.is_empty() {
            return Err(Error::config(format!(
                "no LMO has a first-order pair energy of t_cut_active = {cut:e} hartree with the \
                 active space"
            )));
        }

        let pairs: Vec<[usize; 2]> = near
            .iter()
            .enumerate()
            .flat_map(|(at, &j)| near[..at].iter().map(move |&i| [i, j]))
            .collect();
        let inside = |lmos: &[usize]| lmos.iter().all(|i| out.region.binary_search(i).is_ok());
        // Only the energy is kept of a pair with an end outside.
        let of_pairs = pairs
            .par_iter()
            .map(|pair| {
                let parts = run.parts(pair, &[Family::Sijr, Family::Sij])?;
                let energy: f64 = parts.iter().map(Part::energy).sum();
                Ok((energy, if inside(pair) { parts } else { Vec::new() }))
            })
            .collect::<Result<Vec<_>>>()?;
        let of_pairs = pairs.iter().map(<[usize; 2]>::as_slice).zip(of_pairs);
        let of_lmos = near.iter().map(std::slice::from_ref).zip(
            alone
                .into_iter()
                .map(|parts| (parts.iter().map(Part::energy).sum(), parts)),
        );
        for (lmos, (energy, parts)) in of_lmos.chain(of_pairs) {
            if inside(lmos) {
                out.parts.extend(parts);
            } else {
                out.delta_e_active += energy;
            }
        }
        Ok(out)
    }

    /// The energy of [`FirstOrder::parts`] by class, hartree.
    #[must_use]
    pub fn energies(&self) -> BTreeMap<Class, f64> {
        by_class(&self.parts)
    }
}

/// The energy of `parts` by class, hartree.
pub(crate) fn by_class(parts: &[Part]) -> BTreeMap<Class, f64> {
    let mut out = BTreeMap::new();
    for part in parts {
        for (&class, energy) in part.key.family().classes().iter().zip(&part.energies) {
            *out.entry(class).or_default() += energy;
        }
    }
    out
}

impl Part {
    /// `family` at the LMOs `lmos`, over orbitals whose Fock matrix is
    /// diagonal: the amplitudes and the energies of the raw `residual` there.
    /// `core` are every LMO's `F_ii`.
    pub(crate) fn new(
        basis: &Basis,
        core: &[f64],
        family: Family,
        lmos: &[usize],
        virtuals: Virtuals,
        residual: Vec<Vec<f64>>,
    ) -> Part {
        // One LMO is both labels of a family that has two.
        let lmo = |k: usize| lmos[k % lmos.len()];
        let core_labels: Vec<usize> = (0..family.cores()).map(lmo).collect();
        let n = if family.virtuals() > 0 {
            virtuals.len()
        } else {
            0
        };
        let key = Key::new(family, &core_labels, n);
        let r = basis.to_orthogonal(&key, &residual);
        let mut part = Part {
            key,
            lmos: lmos.to_vec(),
            virtuals,
            residual,
            amplitudes: Vec::new(),
            energies: Vec::new(),
        };
        let d = part.denominators(basis, core);
        let t: Vec<f64> = r.iter().zip(d).map(|(r, d)| -r / d).collect();
        let products: Vec<f64> = t.iter().zip(&r).map(|(t, r)| t * r).collect();
        part.amplitudes = basis.to_raw(&key, &t);
        part.energies = basis.sums(&key, &products);
        part
    }

    /// What a step divides its orthogonal residual by: [`Basis::denominators`],
    /// none below [`FLOOR`]. `core` are every LMO's `F_ii`.
    pub(crate) fn denominators(&self, basis: &Basis, core: &[f64]) -> Vec<f64> {
        let lmo = |k: usize| core[self.lmos[k % self.lmos.len()]];
        let of_core: Vec<f64> = (0..self.key.family().cores()).map(lmo).collect();
        let diagonal = self.virtuals.fock.iter().step_by(self.virtuals.len() + 1);
        let of_virtuals: Vec<f64> = diagonal.copied().take(self.key.virtuals()).collect();
        let mut d = basis.denominators(&self.key, &of_core, &of_virtuals);
        d.iter_mut().for_each(|d| *d = d.max(FLOOR));
        d
    }

    /// Its energy, hartree.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energies.iter().sum()
    }
}

/// The blocks of g in the equations.
fn reads(block: &Block) -> BTreeSet<[Space; 4]> {
    let leaves = (block.nodes.iter()).flat_map(|x| x.leaves.iter().map(|x| (x.tensor, &x.labels)));
    let products =
        (block.nodes.iter()).flat_map(|x| x.products.iter().map(|x| (x.tensor, &x.labels)));
    leaves
        .chain(products)
        .filter(|(tensor, _)| *tensor == Tensor::G)
        .map(|(_, labels)| {
            [0, 1, 2, 3].map(|axis| match labels[axis] {
                Label::Orbital(space, _) => space,
                Label::Operator(_) => unreachable!("the reader takes no operator on g"),
            })
        })
        .collect()
}

/// What every key's amplitudes are made with.
struct Run<'a> {
    block: &'a Block,
    /// The blocks of g in it.
    reads: BTreeSet<[Space; 4]>,
    regions: &'a Regions<'a>,
    basis: &'a Basis,
    gamma: [Vec<f64>; MAX_RANK],
}

impl Run<'_> {
    /// The keys of `families` that have exactly the LMOs `lmos`, one or two
    /// of them or none, on their own region. A family with two core labels
    /// is the pair (i, i)'s at one LMO.
    fn parts(&self, lmos: &[usize], families: &[Family]) -> Result<Vec<Part>> {
        let region = self.regions.region(lmos)?;
        let sizes = Sizes {
            core: lmos.len(),
            active: region.n_active,
            virtuals: region.virtuals.len(),
        };
        let residual = self.residual(&region, sizes)?;
        let energies = &self.regions.casscf.orbitals.fock_diagonal;
        let part = |&family: &Family| {
            let core: Vec<usize> = (0..family.cores()).map(|k| k % lmos.len()).collect();
            let cut = |class: &Class| {
                let whole = &residual[class.name()];
                let places = Key::places(*class, &core, sizes);
                places.into_iter().map(|at| whole[at]).collect()
            };
            Part::new(
                self.basis,
                energies,
                family,
                lmos,
                region.virtuals.clone(),
                family.classes().iter().map(cut).collect(),
            )
        };
        Ok(families.iter().map(part).collect())
    }

    /// R⁰ of every class over the region.
    fn residual(&self, region: &Region, sizes: Sizes) -> Result<Arrays> {
        let mut g = Integrals::default();
        for &spaces in &self.reads {
            g.insert(spaces, region.g(spaces));
        }
        let program = Program::new(self.block, sizes, self.regions.casscf.space.n_elec());
        let fixed = program.fix(&Operators {
            h: &region.h,
            f_active: &region.f_active,
            g: &g,
            gamma: &self.gamma,
        })?;
        program.evaluate(&fixed, &Amplitudes::new())
    }
}

/// The dipole estimate of ε_iA, as `fb_dlpno_mp2::prescreen` makes a distant
/// pair's, for each LMO where it is below `cut`; `None` is one to compute.
///
/// The active space is a few orbitals of that estimate: each natural orbital
/// with its transition dipoles to the PAOs, times √(n/2) for its occupation
/// n, and one more with the dipoles from |0⟩ to the rest of the CAS, at no
/// excitation energy.
fn far_estimates(
    regions: &Regions<'_>,
    thresholds: &Thresholds,
    cut: f64,
) -> Result<Vec<Option<f64>>> {
    let orbitals = &regions.casscf.orbitals;
    let of_lmos = prescreen::orbitals(
        &Lmos {
            coefficients: &orbitals.lmos.coefficients,
            centroids: &orbitals.lmos.centroids,
            fock: &orbitals.fock_diagonal,
        },
        &orbitals.dipoles,
        &orbitals.paos,
        &orbitals.doi_pao,
        orbitals.n_atoms(),
        thresholds,
    )?;
    let of_active = active_orbitals(regions, thresholds)?;
    let estimate = |i: &Orbital| {
        let apart = of_active.iter().all(|a| a.centroid != i.centroid);
        apart
            .then(|| of_active.iter().map(|a| dipole_energy(i, a)).sum::<f64>())
            .filter(|energy| energy.abs() < cut)
    };
    Ok(of_lmos.iter().map(estimate).collect())
}

/// The active space as the orbitals of the dipole estimate.
fn active_orbitals(regions: &Regions<'_>, thresholds: &Thresholds) -> Result<Vec<Orbital>> {
    let casscf = regions.casscf;
    let orbitals = &casscf.orbitals;
    let (nao, na) = (orbitals.nao(), casscf.space.n_orb());
    let square = (na, na);
    let (occupations, u) = eigh(&casscf.gamma, na)?;
    let natural = matmul(&casscf.active, (nao, na), false, &u, square, false);
    let turned = |x: &[f64]| {
        let half = matmul(x, square, false, &u, square, false);
        matmul(&u, square, true, &half, square, false)
    };
    let diagonal = |x: &[f64]| x.iter().step_by(na + 1).copied().collect::<Vec<f64>>();
    // ⟨t|(r − O)|u⟩, an axis each.
    let dipoles: Vec<Vec<f64>> = (orbitals.dipoles.chunks_exact(nao * nao))
        .map(|r| {
            let half = matmul(r, (nao, nao), false, &casscf.active, (nao, na), false);
            matmul(&casscf.active, (nao, na), true, &half, (nao, na), false)
        })
        .collect();
    let along: Vec<Vec<f64>> = dipoles.iter().map(|r| diagonal(&turned(r))).collect();
    let centroids: Vec<[f64; 3]> = (0..na)
        .map(|t| std::array::from_fn(|x| orbitals.lmos.origin[x] + along[x][t]))
        .collect();
    // One domain for all: that of any active orbital.
    let largest: Vec<f64> = (0..nao)
        .map(|mu| (0..na).fold(0.0, |m: f64, t| m.max(regions.doi_pao[mu + nao * t])))
        .collect();
    let mut out = prescreen::orbitals(
        &Lmos {
            coefficients: &natural,
            centroids: &centroids,
            fock: &diagonal(&turned(&casscf.active_fock())),
        },
        &orbitals.dipoles,
        &orbitals.paos,
        &largest.repeat(na),
        orbitals.n_atoms(),
        thresholds,
    )?;
    for (orbital, n) in out.iter_mut().zip(&occupations) {
        let scale = (0.5 * n.max(0.0)).sqrt();
        (orbital.dipoles.iter_mut().flatten()).for_each(|x| *x *= scale);
    }

    // (D − ⟨D⟩)|0⟩, D the active electrons' dipole, an axis each.
    let ci = &casscf.ci;
    let moved = dipoles.iter().flat_map(|r| {
        let mut x = vec![0.0; ci.len()];
        for (at, d) in r.iter().enumerate() {
            add(&mut x, *d, &casscf.space.excite(at % na, at / na, ci));
        }
        let mean: f64 = x.iter().zip(ci).map(|(x, c)| x * c).sum();
        add(&mut x, -mean, ci);
        x
    });
    let moved: Vec<f64> = moved.collect();
    let dims = (ci.len(), 3);
    let (strengths, axes) = eigh(&matmul(&moved, dims, true, &moved, dims, false), 3)?;
    let electrons: f64 = occupations.iter().sum();
    let weighted = |x: usize| {
        let sum: f64 = (centroids.iter().zip(&occupations))
            .map(|(c, n)| n * c[x])
            .sum();
        sum / electrons
    };
    out.push(Orbital {
        centroid: std::array::from_fn(weighted),
        fock: 0.0,
        dipoles: (axes.chunks_exact(3).zip(&strengths))
            .map(|(axis, s)| {
                let scale = (0.5 * s.max(0.0)).sqrt();
                std::array::from_fn(|x| scale * axis[x])
            })
            .collect(),
        energies: vec![0.0; 3],
    });
    Ok(out)
}
