//! The spherically averaged SAD density of an atom, ρ_Z(r), and its
//! superposition over a molecule, Σ_B ρ_{Z_B}(|r − R_B|), which is the
//! molecular SAD density exactly: the guess is zero between atoms.
//!
//! An element's stamp D (`fb_stamps::sad_density` over that one atom) is
//! over its spherical AOs `R_s(r) Y_lm`, `Y_lm` a unit real harmonic and
//! `R_s = Σ_k c_k n_l(α_k) r^l e^{−α_k r²}` over unit primitives, the
//! contraction not renormalised: fb-basis' `primitive_normalized`, so the
//! density is the one the tree's overlap S is of, and `∫ ρ_Z = trace(D S) = Z`.
//! The stamp is spherical, so its m-average is the density itself, and no
//! harmonic is evaluated:
//!
//! ```text
//! ρ_Z(r) = (1/4π) Σ_l Σ_{s,t of momentum l} T_st R_s(r) R_t(r),
//! T_st = Σ_m D[(s,m), (t,m)].
//! ```
//!
//! fb-basis folds the Cartesian `(l,0,0)` scale `N_l(α)` into a coefficient,
//! and `n_l(α) = N_l(α) √(4π / (2l+1))`, so with `c'` the folded coefficients
//! the 4π cancels: `ρ_Z(r) = Σ_l r^{2l} / (2l+1) · eᵀ Q_l e`, `e_k = e^{−α_k r²}`
//! over the element's distinct exponents and `Q_l = C_lᵀ T_l C_l`. An
//! [`AtomicDensity`](crate::density::AtomicDensity) holds that once per
//! element; a point then costs one exponential per distinct exponent. `tools/grid/reference.py`'s
//! `StampDensity` is the same density in Python.

use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::{BasisSet, BasisStamp};
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_stamps::SadStampLookup;
use rayon::prelude::*;

/// One momentum's part of an element's density: `r^{2l} eᵀ Q e` over the
/// exponents it reaches.
#[derive(Clone, Debug)]
struct Momentum {
    /// `2l`, the power of r.
    two_l: i32,
    /// Indices into the element's distinct exponents.
    exponents: Vec<usize>,
    /// `Q_l / (2l+1)`, square over `exponents`, column-major.
    q: Vec<f64>,
}

/// One element's ρ_Z(r), precomputed from its stamp and shells.
#[derive(Clone, Debug)]
pub struct AtomicDensity {
    z: i32,
    /// The element's distinct exponents, over every momentum.
    exponents: Vec<f64>,
    momenta: Vec<Momentum>,
}

impl AtomicDensity {
    /// Element `z`'s density in `basis`, a primitive-normalized stamp
    /// ([`BasisStamp::primitive_normalized`], as the tree places one), its
    /// density matrix `fb_stamps::sad_density` over that one atom with
    /// `baked` (`fb_io::sad::builtin_sad_density` for a compiled-in set).
    ///
    /// # Errors
    /// `InvalidConfig` if `basis` carries no shells for `z` or `z` is no
    /// element; otherwise `fb_stamps::sad_density`'s.
    pub fn new(basis: &BasisStamp, z: i32, baked: Option<SadStampLookup>) -> Result<Self> {
        let element = u8::try_from(z)
            .ok()
            .and_then(Element::from_z)
            .ok_or_else(|| Error::config(format!("density: Z={z} is no element")))?;
        let stamps = basis.shells_for(z).ok_or_else(|| {
            Error::config(format!(
                "density: basis '{}' carries no shells for Z={z}",
                basis.name()
            ))
        })?;
        let origin = Double3::default();
        let shells: Vec<_> = stamps.iter().map(|s| s.place(origin)).collect();
        let count = u32::try_from(shells.len())
            .map_err(|_| Error::config(format!("density: Z={z} has too many shells")))?;
        let one = BasisSet::with_atoms(shells, vec![0, count], basis.name());
        let atom = Atom {
            position: origin,
            element,
        };
        let d = fb_stamps::sad_density(&one, &[atom], baked)?;
        let n = one.nao_sphe() as usize;

        // Each shell's first spherical AO.
        let mut offsets = Vec::with_capacity(stamps.len());
        let mut next = 0;
        for s in stamps {
            offsets.push(next);
            next += s.function_count_sphe() as usize;
        }

        let mut exponents: Vec<f64> = Vec::new();
        let mut index_of = |a: f64| match exponents.iter().position(|&x| x == a) {
            Some(i) => i,
            None => {
                exponents.push(a);
                exponents.len() - 1
            }
        };
        let mut ls: Vec<i32> = stamps.iter().map(|s| s.angular_momentum()).collect();
        ls.sort_unstable();
        ls.dedup();
        let mut momenta = Vec::with_capacity(ls.len());
        for l in ls {
            let of_l: Vec<usize> = (0..stamps.len())
                .filter(|&i| stamps[i].angular_momentum() == l)
                .collect();
            let width = 2 * l as usize + 1;
            // C_l: shell s's coefficient on local exponent k, shells fastest.
            let mut local: Vec<usize> = Vec::new();
            let mut c: Vec<(usize, usize, f64)> = Vec::new();
            for (s, &i) in of_l.iter().enumerate() {
                for p in stamps[i].primitives() {
                    let g = index_of(p.exponent);
                    let k = local.iter().position(|&x| x == g).unwrap_or_else(|| {
                        local.push(g);
                        local.len() - 1
                    });
                    c.push((s, k, p.coefficient));
                }
            }
            let ns = of_l.len();
            let mut t = vec![0.0; ns * ns];
            for (s, &i) in of_l.iter().enumerate() {
                for (u, &j) in of_l.iter().enumerate() {
                    t[s + ns * u] = (0..width)
                        .map(|m| d[offsets[i] + m + n * (offsets[j] + m)])
                        .sum();
                }
            }
            let m = local.len();
            let scale = 1.0 / width as f64;
            let mut q = vec![0.0; m * m];
            for &(s, k, cs) in &c {
                for &(u, k2, cu) in &c {
                    q[k + m * k2] += scale * cs * t[s + ns * u] * cu;
                }
            }
            momenta.push(Momentum {
                two_l: 2 * l,
                exponents: local,
                q,
            });
        }
        Ok(Self {
            z,
            exponents,
            momenta,
        })
    }

    /// The atomic number.
    pub fn z(&self) -> i32 {
        self.z
    }

    /// ρ_Z at distance `r` (bohr) from the nucleus, in electrons per bohr³.
    pub fn at(&self, r: f64) -> f64 {
        self.at_with(r, &mut Vec::new())
    }

    /// ρ_Z at each of `r`.
    pub fn evaluate(&self, r: &[f64]) -> Vec<f64> {
        let mut e = Vec::with_capacity(self.exponents.len());
        r.iter().map(|&x| self.at_with(x, &mut e)).collect()
    }

    /// [`AtomicDensity::at`], with `e` the exponentials' scratch.
    fn at_with(&self, r: f64, e: &mut Vec<f64>) -> f64 {
        let r2 = r * r;
        e.clear();
        e.extend(self.exponents.iter().map(|&a| (-a * r2).exp()));
        self.momenta
            .iter()
            .map(|block| {
                let m = block.exponents.len();
                let mut sum = 0.0;
                for (j, &gj) in block.exponents.iter().enumerate() {
                    let column = &block.q[m * j..m * (j + 1)];
                    let row: f64 = column
                        .iter()
                        .zip(&block.exponents)
                        .map(|(q, &gi)| q * e[gi])
                        .sum();
                    sum += row * e[gj];
                }
                r.powi(block.two_l) * sum
            })
            .sum()
    }
}

/// A molecule's SAD density, Σ_B ρ_{Z_B}(|r − R_B|): one [`AtomicDensity`]
/// per distinct element, placed on each of its atoms.
#[derive(Clone, Debug)]
pub struct MolecularDensity {
    elements: Vec<AtomicDensity>,
    /// Each atom's position and its element's index in `elements`.
    sites: Vec<(Double3, usize)>,
}

impl MolecularDensity {
    /// The density of `atoms` in `basis`, each element's as
    /// [`AtomicDensity::new`] builds it.
    ///
    /// # Errors
    /// [`AtomicDensity::new`]'s, for the first element that fails.
    pub fn new(basis: &BasisStamp, atoms: &[Atom], baked: Option<SadStampLookup>) -> Result<Self> {
        let mut elements: Vec<AtomicDensity> = Vec::new();
        let mut sites = Vec::with_capacity(atoms.len());
        for atom in atoms {
            let z = i32::from(atom.element.z());
            let e = match elements.iter().position(|e| e.z == z) {
                Some(e) => e,
                None => {
                    elements.push(AtomicDensity::new(basis, z, baked)?);
                    elements.len() - 1
                }
            };
            sites.push((atom.position, e));
        }
        Ok(Self { elements, sites })
    }

    /// The density at each of `points` (bohr), on the caller's rayon pool.
    pub fn evaluate(&self, points: &[[f64; 3]]) -> Vec<f64> {
        points
            .par_iter()
            .map_init(Vec::new, |scratch, p| {
                self.sites
                    .iter()
                    .map(|&(c, e)| {
                        let (x, y, z) = (p[0] - c.x, p[1] - c.y, p[2] - c.z);
                        self.elements[e].at_with((x * x + y * y + z * z).sqrt(), scratch)
                    })
                    .sum()
            })
            .collect()
    }
}
