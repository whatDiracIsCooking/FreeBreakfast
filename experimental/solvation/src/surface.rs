//! The cavity surface: Lebedev spheres under a switching function (#5666),
//! the README's "The cavity", "The switching function" and "What a point
//! carries", `pyscf.solvent.pcm.gen_surface`'s `SWIG` scheme.

use std::f64::consts::{FRAC_2_PI, PI};

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Error, Result};
use fb_core::lt;
use fb_grid::lebedev;

/// PySCF's Bohr radius in angstrom (`pyscf/data/nist.py`), which its radii
/// table is divided by; the tree's differs in the eleventh digit.
const PYSCF_BOHR: f64 = 0.529_177_210_92;

/// The van der Waals radius of each element through xenon, angstrom, by
/// atomic number: `pyscf/data/radii.py`'s `VDW` with hydrogen's 1.10
/// (`modified_Bondi`). Zero marks an element without one.
#[rustfmt::skip]
const VDW: [f64; 55] = [
    0.0, 1.10, 1.40, // H, He
    1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54, // Li to Ne
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88, // Na to Ar
    2.75, 2.31, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.63, 1.40, 1.39, // K to Zn
    1.87, 2.11, 1.85, 1.90, 1.85, 2.02, // Ga to Kr
    3.03, 2.49, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.63, 1.72, 1.58, // Rb to Cd
    1.93, 2.17, 2.06, 2.06, 1.98, 2.16, // In to Xe
];

/// The charge-width parameter ξ of each Lebedev rule by its point count,
/// `pyscf.solvent.pcm.XI`.
const XI: [(usize, f64); 29] = [
    (6, 4.84566077868),
    (14, 4.86458714334),
    (26, 4.85478226219),
    (38, 4.90105812685),
    (50, 4.89250673295),
    (86, 4.89741372580),
    (110, 4.90101060987),
    (146, 4.89825187392),
    (170, 4.90685517725),
    (194, 4.90337644248),
    (302, 4.90498088169),
    (350, 4.86879474832),
    (434, 4.90567349080),
    (590, 4.90624071359),
    (770, 4.90656435779),
    (974, 4.90685167998),
    (1202, 4.90704098216),
    (1454, 4.90721023869),
    (1730, 4.90733270691),
    (2030, 4.90744499142),
    (2354, 4.90753082825),
    (2702, 4.90760972766),
    (3074, 4.90767282394),
    (3470, 4.90773141371),
    (3890, 4.90777965981),
    (4334, 4.90782469526),
    (4802, 4.90749125553),
    (5294, 4.90762073452),
    (5810, 4.90792902522),
];

/// A point is kept where its weight times its switching function is past
/// this.
const KEEP: f64 = 1e-16;

/// A switching argument under this is zero.
const ARGUMENT_FLOOR: f64 = 1e-8;

/// How a cavity is discretized; [`Default`] is PySCF's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// The Lebedev points of each sphere.
    pub points_per_sphere: usize,
    /// The scale of the van der Waals radii.
    pub scale: f64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            points_per_sphere: 302,
            scale: 1.2,
        }
    }
}

/// The kept points of a molecule's cavity, atom by atom, each sphere's in
/// its rule's order. Bohr throughout.
#[derive(Clone, Debug)]
pub struct Surface {
    /// The points.
    pub points: Vec<[f64; 3]>,
    /// The outward unit normals, each its point's Lebedev direction.
    pub normals: Vec<[f64; 3]>,
    /// The switching function `F_P`, in `(0, 1]`.
    pub switching: Vec<f64>,
    /// The areas `A_P = w_P R² F_P`, `w_P` summing to 4π over a sphere.
    pub areas: Vec<f64>,
    /// The widths `ζ_P`; the smeared charge's Gaussian exponent is `ζ_P²`.
    pub zetas: Vec<f64>,
    /// The radius of the sphere each point is on.
    pub radii: Vec<f64>,
    /// The atom each point moves with.
    pub owners: Vec<usize>,
}

impl Surface {
    /// The cavity of `molecule`.
    ///
    /// # Errors
    ///
    /// An element without a radius, or a point count without a Lebedev rule
    /// or a width parameter.
    #[debug_requires(lt!(0.0, options.scale), "the radii are positive")]
    pub fn new(molecule: &Molecule, options: &Options) -> Result<Surface> {
        let n = options.points_per_sphere;
        let rule = lebedev::rule(n)?;
        let xi = XI
            .iter()
            .find(|(points, _)| *points == n)
            .map(|(_, xi)| *xi)
            .ok_or_else(|| Error::config(format!("no charge width for {n} points a sphere")))?;
        let spheres = spheres(molecule, options)?;
        let mut surface = Surface {
            points: Vec::new(),
            normals: Vec::new(),
            switching: Vec::new(),
            areas: Vec::new(),
            zetas: Vec::new(),
            radii: Vec::new(),
            owners: Vec::new(),
        };
        for (atom, own) in spheres.iter().enumerate() {
            for (direction, weight) in rule.directions.iter().zip(&rule.weights) {
                let point = [0, 1, 2].map(|k| own.radius * direction[k] + own.center[k]);
                let weight = weight * 4.0 * PI;
                let switching: f64 = spheres
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != atom)
                    .map(|(_, sphere)| switch(sphere.argument(point)))
                    .product();
                if weight * switching > KEEP {
                    let area = weight * own.radius * own.radius * switching;
                    surface.points.push(point);
                    surface.normals.push(*direction);
                    surface.switching.push(switching);
                    surface.areas.push(area);
                    surface.zetas.push(xi / (own.radius * weight.sqrt()));
                    surface.radii.push(own.radius);
                    surface.owners.push(atom);
                }
            }
        }
        Ok(surface)
    }

    /// `S_PP = ζ_P √(2/π)/F_P`, the charge at `p` with itself.
    pub(crate) fn self_interaction(&self, p: usize) -> f64 {
        self.zetas[p] * FRAC_2_PI.sqrt() / self.switching[p]
    }

    /// The point count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether no point is kept.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// One atom's sphere and its switching region.
#[derive(Clone, Copy, Debug)]
struct Sphere {
    center: [f64; 3],
    radius: f64,
    /// `R_in`, where the switching function leaves 0.
    inner: f64,
    /// `R_sw`, the switching region's width.
    width: f64,
}

impl Sphere {
    /// The switching argument `(|r − R| − R_in) / R_sw` of a point of
    /// another sphere.
    fn argument(&self, point: [f64; 3]) -> f64 {
        let x = (distance(point, self.center) - self.inner) / self.width;
        if x < ARGUMENT_FLOOR { 0.0 } else { x }
    }
}

/// Each atom's sphere, in atom order.
fn spheres(molecule: &Molecule, options: &Options) -> Result<Vec<Sphere>> {
    #[expect(clippy::cast_precision_loss, reason = "a rule has at most 5810 points")]
    let points = options.points_per_sphere as f64;
    molecule
        .atoms()
        .iter()
        .map(|atom| {
            let vdw = VDW.get(usize::from(atom.element.z())).copied();
            let vdw = vdw.filter(|r| *r > 0.0).ok_or_else(|| {
                Error::config(format!("no cavity radius for {}", atom.element.symbol()))
            })?;
            let radius = options.scale * (vdw / PYSCF_BOHR);
            let width = radius * (14.0 / points).sqrt();
            let ratio = radius / width;
            let alpha = 0.5 + ratio - (ratio * ratio - 1.0 / 28.0).sqrt();
            Ok(Sphere {
                center: [atom.position.x, atom.position.y, atom.position.z],
                radius,
                inner: radius - alpha * width,
                width,
            })
        })
        .collect()
}

/// The switching function `x³ (10 − 15 x + 6 x²)`, 0 under 0 and 1 over 1.
fn switch(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
    }
}

/// `∂ ln F_P/∂R_A` of `surface`'s points, `3 natoms` values per point:
/// `h'(x_PJ)/(h(x_PJ) R_sw,J)` along `r_P − R_J` on the owner, which carries
/// the point, and its negative on `J`.
pub(crate) fn log_switching_gradient(
    molecule: &Molecule,
    surface: &Surface,
    options: &Options,
) -> Result<Vec<f64>> {
    let spheres = spheres(molecule, options)?;
    let size = 3 * spheres.len();
    let mut out = vec![0.0; size * surface.len()];
    for (p, row) in out.chunks_exact_mut(size).enumerate() {
        let (point, own) = (surface.points[p], surface.owners[p]);
        for (other, sphere) in spheres.iter().enumerate() {
            let x = sphere.argument(point);
            // A kept point has x > 0; h is flat past 1.
            if other == own || x >= 1.0 {
                continue;
            }
            // h'/h = 30 x² (1 − x)² / (x³ (10 − 15 x + 6 x²)).
            let slope = 30.0 * (1.0 - x) * (1.0 - x) / (x * (10.0 - 15.0 * x + 6.0 * x * x));
            let scale = slope / (sphere.width * distance(point, sphere.center));
            for k in 0..3 {
                let term = scale * (point[k] - sphere.center[k]);
                row[3 * own + k] += term;
                row[3 * other + k] -= term;
            }
        }
    }
    Ok(out)
}

/// `|a − b|`.
pub(crate) fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [0, 1, 2].map(|k| a[k] - b[k]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}
