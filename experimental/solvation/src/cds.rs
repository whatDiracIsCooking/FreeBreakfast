//! SMD's cavity-dispersion-solvent-structure term (#5922), the README's
//! "SMD": `G_CDS`, each atom's solvent-accessible area times a surface
//! tension that its bonds switch. A function of the geometry alone, added to
//! the electrostatic SCF's energy ([`crate::smd`]) for SMD's total.
//!
//! The areas are exact, as the compiled routine PySCF calls has them, by a
//! bookkeeping of their own. On the unit sphere about an atom, each
//! neighbour covers a cap; what is left is bounded by the arcs of the caps'
//! circles that no other cap covers. Its solid angle is, modulo 4π, minus
//! the sum over those arcs of the solid angle each subtends from any fixed
//! direction, and an arc's is a triangle's and a circular segment's.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Element;
use fb_core::error_handling::{Error, Result};

use crate::energy::dot;
use crate::smd::Solvent;
use crate::surface::distance;

/// The routine's bohr in angstrom; not [`crate::surface`]'s.
pub(crate) const BOHR: f64 = 0.529_177_249_24;

/// The routine's hartree in kcal/mol, times the 1000 that takes its
/// tensions' cal to kcal.
pub(crate) const HARTREE: f64 = 627_509.451;

/// What the accessible area adds to each van der Waals radius, angstrom.
const PROBE: f64 = 0.4;

/// The van der Waals radius of each element through xenon, angstrom, by
/// atomic number: Mantina et al., CRC Handbook of Chemistry and Physics,
/// 91st ed. (2010), 9-49, with Bondi's hydrogen, as the routine has them:
/// its tables are single-precision literals, 2e-8 of the area. Not [`crate::surface`]'s table in the d block.
#[rustfmt::skip]
const VDW: [f32; 55] = [
    0.0, 1.20, 1.40, // H, He
    1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54, // Li to Ne
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88, // Na to Ar
    2.75, 2.31, 2.16, 1.87, 1.79, 1.89, 1.97, 1.94, 1.92, 1.84, 1.86, 2.10, // K to Zn
    1.87, 2.11, 1.85, 1.90, 1.85, 2.02, // Ga to Kr
    3.03, 2.49, 2.19, 1.86, 2.07, 2.09, 2.09, 2.07, 1.95, 2.02, 2.03, 2.30, // Rb to Cd
    1.93, 2.17, 2.06, 2.06, 1.98, 2.16, // In to Xe
];

/// A molecule as the routine takes it: angstrom, and the accessible spheres.
#[derive(Clone, Debug)]
pub(crate) struct Geometry {
    pub(crate) elements: Vec<Element>,
    pub(crate) positions: Vec<[f64; 3]>,
    pub(crate) radii: Vec<f64>,
}

impl Geometry {
    pub(crate) fn new(molecule: &Molecule) -> Result<Geometry> {
        let atoms = molecule.atoms();
        let radius = |element: Element| {
            let vdw = VDW.get(usize::from(element.z())).copied();
            vdw.filter(|r| *r > 0.0)
                .map(|r| f64::from(r) + PROBE)
                .ok_or_else(|| {
                    Error::config(format!("no accessible radius for {}", element.symbol()))
                })
        };
        let radii: Result<Vec<f64>> = atoms.iter().map(|a| radius(a.element)).collect();
        Ok(Geometry {
            elements: atoms.iter().map(|a| a.element).collect(),
            positions: atoms
                .iter()
                .map(|a| [a.position.x, a.position.y, a.position.z].map(|x| x * BOHR))
                .collect(),
            radii: radii?,
        })
    }

    /// Every atom's accessible area, square angstrom.
    pub(crate) fn areas(&self) -> Vec<f64> {
        (0..self.radii.len())
            .map(|k| self.radii[k].powi(2) * solid_angle(self.circles(k).as_deref()))
            .collect()
    }

    /// The circles in which other spheres cut sphere `k`, with their exposed
    /// arcs; `None` where one sphere holds all of it.
    pub(crate) fn circles(&self, k: usize) -> Option<Vec<Circle>> {
        let (center, r) = (self.positions[k], self.radii[k]);
        let mut circles = Vec::new();
        for (atom, (position, other)) in self.positions.iter().zip(&self.radii).enumerate() {
            let d = distance(*position, center);
            if atom == k || d >= r + other {
                continue;
            }
            if d <= (r - other).abs() {
                if r <= *other {
                    return None;
                }
                continue;
            }
            let axis = [0, 1, 2].map(|x| (position[x] - center[x]) / d);
            circles.push(Circle::new(
                atom,
                d,
                axis,
                (r * r + d * d - other * other) / (2.0 * r * d),
            ));
        }
        for i in 0..circles.len() {
            circles[i].arcs = exposed(&circles, i);
        }
        Some(circles)
    }
}

/// The boundary, on the unit sphere about an atom, of the cap another
/// sphere covers: the directions at angle `acos(cosine)` from `axis`.
#[derive(Clone, Debug)]
pub(crate) struct Circle {
    /// The atom that sphere is about.
    pub(crate) atom: usize,
    /// Its distance, angstrom.
    pub(crate) distance: f64,
    /// The unit vector towards it.
    pub(crate) axis: [f64; 3],
    pub(crate) cosine: f64,
    pub(crate) sine: f64,
    /// Two unit vectors that make a right-handed frame with `axis`; an
    /// angle on the circle is from the first towards the second.
    pub(crate) plane: [[f64; 3]; 2],
    /// The arcs no other cap covers, `(start, length)`.
    pub(crate) arcs: Vec<(f64, f64)>,
}

impl Circle {
    fn new(atom: usize, distance: f64, axis: [f64; 3], cosine: f64) -> Circle {
        // The coordinate axis the least along `axis`, made orthogonal to it.
        let least = (0..3).fold(0, |m, k| if axis[k].abs() < axis[m].abs() { k } else { m });
        let along = axis[least];
        let first = [0, 1, 2].map(|k| f64::from(u8::from(k == least)) - along * axis[k]);
        let norm = dot(&first, &first).sqrt();
        let first = first.map(|x| x / norm);
        Circle {
            atom,
            distance,
            axis,
            cosine,
            sine: ((1.0 - cosine) * (1.0 + cosine)).sqrt(),
            plane: [first, cross(axis, first)],
            arcs: Vec::new(),
        }
    }

    pub(crate) fn at(&self, angle: f64) -> [f64; 3] {
        let (sin, cos) = angle.sin_cos();
        let [a, b] = self.plane;
        [0, 1, 2].map(|k| self.cosine * self.axis[k] + self.sine * (cos * a[k] + sin * b[k]))
    }
}

/// The arcs of `circles[i]` that no other cap covers.
fn exposed(circles: &[Circle], i: usize) -> Vec<(f64, f64)> {
    let own = &circles[i];
    let mut covered = Vec::new();
    for (j, other) in circles.iter().enumerate() {
        if j == i {
            continue;
        }
        // Covered where cos(angle − middle) > edge.
        let [x, y] = own.plane.map(|e| dot(&e, &other.axis));
        let edge =
            (other.cosine - own.cosine * dot(&own.axis, &other.axis)) / (own.sine * x.hypot(y));
        // 0/0 is one circle twice: the first of the two keeps it.
        if edge >= 1.0 || (edge.is_nan() && i < j) {
            continue;
        }
        if edge.is_nan() || edge <= -1.0 {
            return Vec::new();
        }
        let half = edge.acos();
        covered.push(((y.atan2(x) - half).rem_euclid(TAU), 2.0 * half));
    }
    covered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let Some(&(first, _)) = covered.first() else {
        return vec![(0.0, TAU)];
    };
    // Once round from the first covered arc's start, or from the end of one
    // that began before it and wraps past it.
    let wrapped = covered.iter().map(|(start, length)| start + length - TAU);
    let mut end = wrapped.fold(first, f64::max);
    let mut arcs = Vec::new();
    for (start, length) in covered.into_iter().chain([(first + TAU, 0.0)]) {
        if start > end {
            arcs.push((end, start - end));
        }
        end = end.max(start + length);
    }
    arcs
}

/// The solid angle left of a sphere cut in `circles`, 0 for `None`.
fn solid_angle(circles: Option<&[Circle]>) -> f64 {
    let Some(circles) = circles else {
        return 0.0;
    };
    let Some(widest) = circles.iter().map(|c| c.cosine).reduce(f64::min) else {
        return 4.0 * PI;
    };
    // Pieces of at most a quarter turn: no two ends are opposite.
    let mut pieces = Vec::new();
    for circle in circles {
        for (start, length) in &circle.arcs {
            let count = (length / FRAC_PI_2).ceil();
            let turn = length / count;
            let mut from = circle.at(*start);
            let mut angle = *start;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "at most 4"
            )]
            for _ in 0..count as usize {
                angle += turn;
                let to = circle.at(angle);
                pieces.push((circle, turn, from, to));
                from = to;
            }
        }
    }
    if pieces.is_empty() {
        return 0.0;
    }
    // From a direction no piece's end is opposite: the best of the six.
    let clearance = |q: [f64; 3]| {
        let ends = pieces.iter().flat_map(|(_, _, a, b)| [a, b]);
        ends.map(|end| 1.0 + dot(&q, end))
            .fold(f64::INFINITY, f64::min)
    };
    let mut pole = [1.0, 0.0, 0.0];
    for k in 0..3 {
        for sign in [1.0, -1.0] {
            let mut q = [0.0; 3];
            q[k] = sign;
            if clearance(q) > clearance(pole) {
                pole = q;
            }
        }
    }
    let covered: f64 = pieces
        .iter()
        .map(|(circle, turn, a, b)| {
            triangle(pole, *a, *b) + (1.0 - circle.cosine) * turn - triangle(circle.axis, *a, *b)
        })
        .sum();
    let angle = (-covered).rem_euclid(4.0 * PI);
    // The largest cap alone covers 2π (1 − cos): an angle past its
    // complement is a zero rounded below 0.
    if angle > 4.0 * PI - PI * (1.0 - widest) {
        0.0
    } else {
        angle
    }
}

/// The signed solid angle, modulo 4π, of the spherical triangle of three
/// unit vectors, positive counterclockwise from outside (Van Oosterom and
/// Strackee, IEEE Trans. Biomed. Eng. 30, 125 (1983)).
fn triangle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    2.0 * dot(&a, &cross(b, c)).atan2(1.0 + dot(&a, &b) + dot(&b, &c) + dot(&c, &a))
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| {
        let (l, m) = ((k + 1) % 3, (k + 2) % 3);
        a[l] * b[m] - a[m] * b[l]
    })
}

/// A bond's switch, `exp(Δ/(r − r₀ − Δ))` under `r₀ + Δ` and 0 past it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Switch {
    pub(crate) r0: f64,
    pub(crate) width: f64,
}

impl Switch {
    pub(crate) const fn new(r0: f64, width: f64) -> Switch {
        Switch { r0, width }
    }

    /// Its value and slope at `r`.
    pub(crate) fn at(self, r: f64) -> (f64, f64) {
        let x = r - self.r0 - self.width;
        if x < 0.0 {
            let t = (self.width / x).exp();
            (t, -t * self.width / (x * x))
        } else {
            (0.0, 0.0)
        }
    }
}

/// The switch of a carbon's bond to `element`, by which nitrogen's tension
/// counts what else its carbon holds.
pub(crate) fn carbon_bond(element: Element) -> Option<Switch> {
    let r0 = match element {
        Element::H => 1.55,
        Element::C | Element::N | Element::O | Element::F => 1.84,
        Element::P | Element::S => 2.20,
        Element::Cl => 2.10,
        Element::Br => 2.30,
        Element::I => 2.60,
        _ => return None,
    };
    Some(Switch::new(r0, 0.3))
}

/// One term `coefficient · Σ T(r)` over the atoms of `element`.
pub(crate) type Bond = (Element, Switch, f64);

/// The tension coefficients in one solvent, cal/(mol Å²): the published
/// parameters (Marenich, Cramer and Truhlar, J. Phys. Chem. B 113, 6378
/// (2009)), rounded to single precision as the routine's
/// are.
#[derive(Clone, Debug)]
pub(crate) struct Coefficients {
    /// Each element's own.
    atoms: Vec<(Element, f64)>,
    /// Those linear in the bonds' switches, by the atom that bears them.
    pub(crate) bonds: Vec<(Element, Bond)>,
    /// Carbon's in its nitrogens, squared.
    pub(crate) carbon_nitrogen: f64,
    /// Nitrogen's in its carbons, by what else each holds.
    pub(crate) nitrogen_carbon: f64,
    /// `σ_M`, every atom's.
    pub(crate) molecular: f64,
}

impl Coefficients {
    #[rustfmt::skip]
    pub(crate) fn new(solvent: &Solvent) -> Coefficients {
        use Element::{Br, C, Cl, F, H, N, O, P, S, Si};
        let one = |x: f32| f64::from(x);
        let single = Switch::new(1.84, 0.3);
        let hydrogen = Switch::new(1.55, 0.3);
        if solvent.name == "water" {
            return Coefficients {
                atoms: vec![
                    (H, one(48.69)), (C, one(129.74)), (F, one(38.18)),
                    (S, one(-9.10)), (Cl, one(9.82)), (Br, one(-8.72)),
                ],
                bonds: vec![
                    (H, (C, hydrogen, one(-60.77))),
                    (C, (C, single, one(-72.95))),
                    (N, (C, Switch::new(1.225, 0.065), one(84.10))),
                    (O, (C, Switch::new(1.33, 0.1), one(68.69))),
                    (O, (N, Switch::new(1.5, 0.3), one(121.98))),
                    (O, (P, Switch::new(2.1, 0.3), one(68.85))),
                ],
                carbon_nitrogen: 0.0,
                nitrogen_carbon: one(-48.22),
                molecular: 0.0,
            };
        }
        let mix = |refraction: f32, acidity: f32, basicity: f32| {
            one(refraction) * solvent.refraction
                + one(acidity) * solvent.acidity
                + one(basicity) * solvent.basicity
        };
        Coefficients {
            atoms: vec![
                (C, mix(58.10, 48.10, 32.87)),
                (N, mix(32.62, 0.0, 0.0)),
                (O, mix(-17.56, 193.06, -43.79)),
                (Si, mix(-18.04, 0.0, 0.0)),
                (S, mix(-33.17, 0.0, 0.0)),
                (Cl, mix(-24.31, 0.0, 0.0)),
                (Br, mix(-35.42, 0.0, 0.0)),
            ],
            bonds: vec![
                (H, (C, hydrogen, mix(-36.37, 0.0, 0.0))),
                (H, (O, hydrogen, mix(-19.39, 0.0, 0.0))),
                (C, (C, single, mix(-62.05, 0.0, 0.0))),
                (O, (C, Switch::new(1.33, 0.1), mix(-15.70, 95.99, 0.0))),
                (O, (N, Switch::new(1.5, 0.3), mix(0.0, 0.0, 79.13))),
                (O, (O, Switch::new(1.8, 0.3), mix(0.0, 0.0, -128.16))),
            ],
            carbon_nitrogen: mix(-99.76, 152.20, 0.0),
            nitrogen_carbon: mix(0.0, -41.00, 0.0),
            molecular: one(0.35) * solvent.tension
                - one(4.19) * solvent.aromaticity.powi(2)
                - one(6.68) * solvent.halogenicity.powi(2),
        }
    }
}

/// `(i, j, ∂σ/∂r_ij)`: a tension's slope in one distance, angstrom.
pub(crate) type Slope = (usize, usize, f64);

/// Atom `k`'s tension `σ_K`, without `σ_M`, and its slopes.
pub(crate) fn tension(
    geometry: &Geometry,
    coefficients: &Coefficients,
    k: usize,
) -> (f64, Vec<Slope>) {
    let bonds = |i: usize, element: Element, switch: Switch| {
        let atoms = geometry.elements.iter().enumerate();
        atoms
            .filter(move |(j, e)| *j != i && **e == element)
            .map(move |(j, _)| {
                let (t, slope) = switch.at(distance(geometry.positions[i], geometry.positions[j]));
                (j, t, slope)
            })
            .filter(|(_, t, _)| *t > 0.0)
    };
    let own = geometry.elements[k];
    let atom = coefficients.atoms.iter().find(|(e, _)| *e == own);
    let mut sigma = atom.map_or(0.0, |(_, value)| *value);
    let mut slopes = Vec::new();
    for (_, (element, switch, coefficient)) in coefficients
        .bonds
        .iter()
        .filter(|(bearer, _)| *bearer == own)
    {
        for (j, t, slope) in bonds(k, *element, *switch) {
            sigma += coefficient * t;
            slopes.push((k, j, coefficient * slope));
        }
    }
    let single = Switch::new(1.84, 0.3);
    if own == Element::C {
        let coefficient = coefficients.carbon_nitrogen;
        let count: f64 = bonds(k, Element::N, single).map(|(_, t, _)| t).sum();
        sigma += coefficient * count * count;
        slopes.extend(
            bonds(k, Element::N, single)
                .map(|(j, _, slope)| (k, j, 2.0 * coefficient * count * slope)),
        );
    }
    if own == Element::N {
        // Each carbon's switch by the square of its other bonds' sum.
        let mut count = 0.0;
        let mut inner = Vec::new();
        for (j, t, slope) in bonds(k, Element::C, single) {
            let mut others = Vec::new();
            for (l, element) in geometry.elements.iter().enumerate() {
                if let Some(switch) = carbon_bond(*element)
                    && l != j
                    && l != k
                {
                    let r = distance(geometry.positions[j], geometry.positions[l]);
                    let (t, slope) = switch.at(r);
                    others.push((l, t, slope));
                }
            }
            let held: f64 = others.iter().map(|(_, t, _)| t).sum();
            count += t * held * held;
            inner.push((k, j, slope * held * held));
            inner.extend(
                others
                    .iter()
                    .map(|(l, _, slope)| (j, *l, 2.0 * t * held * slope)),
            );
        }
        let coefficient = coefficients.nitrogen_carbon;
        sigma += coefficient * count.powf(1.3);
        let outer = 1.3 * coefficient * count.powf(0.3);
        slopes.extend(inner.iter().map(|(i, j, slope)| (*i, *j, outer * slope)));
    }
    (sigma, slopes)
}

/// Each atom's solvent-accessible area, square angstrom: of its van der
/// Waals sphere grown by 0.4 Å, the part outside every other atom's.
///
/// # Errors
///
/// An element past xenon.
pub fn accessible_areas(molecule: &Molecule) -> Result<Vec<f64>> {
    Ok(Geometry::new(molecule)?.areas())
}

/// `G_CDS` of `molecule` in `solvent`, hartree.
///
/// # Errors
///
/// [`accessible_areas`]'.
pub fn free_energy(molecule: &Molecule, solvent: &Solvent) -> Result<f64> {
    let geometry = Geometry::new(molecule)?;
    let coefficients = Coefficients::new(solvent);
    let areas = geometry.areas().into_iter().enumerate();
    let sum: f64 = areas
        .map(|(k, area)| {
            let (sigma, _) = tension(&geometry, &coefficients, k);
            (sigma + coefficients.molecular) * area
        })
        .sum();
    Ok(sum / HARTREE)
}
