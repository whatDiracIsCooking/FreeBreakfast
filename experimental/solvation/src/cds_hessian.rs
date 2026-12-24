//! The second nuclear derivative of [`crate::cds`]' term (#6398), in closed
//! form: [`crate::cds_gradient`]'s once more. With `A_K = r² Ω_K` and `σ_K`
//! the tension with `σ_M` in it,
//!
//! ```text
//! ∂²G = Σ_K A_K ∂²σ_K + ∂σ_K ⊗ ∂A_K + ∂A_K ⊗ ∂σ_K + σ_K ∂²A_K.
//! ```
//!
//! On sphere K, `x` a point of neighbour J's circle, `u` the unit vector to
//! J and `d` its distance, the gradient is `∂Ω_K/∂R_J = ∫ w_J(x) dφ` over the
//! exposed arcs, `w_J(x) = u/r − x/d`. Its derivative is the integrand's with
//! the arcs' angles held, and each arc's ends' motion. An end is a vertex,
//! where J's circle meets another's, M's; there `w_J · δR_J` is the rate at
//! which J's circle sweeps past `x`, so with `D = det(u_J, u_M, x)` the
//! coupling is `∂²Ω_K/∂R_J∂R_M = ∓ w_J ⊗ w_M / D`.

use std::f64::consts::TAU;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Element;
use fb_core::error_handling::{Error, Result};

use crate::cds::{
    BOHR, Circle, Coefficients, Geometry, HARTREE, Slope, Switch, carbon_bond, cross, tension,
};
use crate::cds_gradient::solid_angle_slope;
use crate::energy::dot;
use crate::smd::Solvent;
use crate::surface::distance;

/// How near a geometry may be to one without a Hessian, angstrom: two
/// accessible spheres' distance from touching, or the gap or the overlap, on
/// a sphere, of two circles that are nearly tangent.
const TOUCH: f64 = 1e-3;

/// Under this from a third circle's edge, a vertex's two circles are not
/// told from it.
const AMBIGUOUS: f64 = 1e-10;

type Block = [[f64; 3]; 3];

/// `∂²G_CDS/∂R∂R`, hartree/bohr²: a `3 natoms × 3 natoms` matrix, element
/// `(3 A + k) 3 natoms + (3 B + l)`, symmetric to rounding.
///
/// # Errors
///
/// An element past xenon, or a geometry at or near one where there is no
/// Hessian, the atoms named:
///
/// - two accessible spheres within 1e-3 Å of touching, from outside or from
///   inside, at a point no third covers: the gradient jumps there;
/// - three whose surfaces nearly meet in a single exposed point: on one
///   of them the circles in which the other two cut it are within 1e-3 Å of
///   tangent, crossing or not. The arcs' ends move infinitely fast there;
/// - four with an arc's end in common, to 1e-10 of a radius: the Hessian
///   itself jumps there. Off it, however near, it is its own side's.
pub fn free_energy_hessian(molecule: &Molecule, solvent: &Solvent) -> Result<Vec<f64>> {
    let geometry = Geometry::new(molecule)?;
    let coefficients = Coefficients::new(solvent);
    apart(&geometry)?;
    let areas = geometry.areas();
    // cal/mol per square angstrom until the end.
    let mut out = Hessian::new(areas.len());
    for (k, area) in areas.iter().enumerate() {
        let (sigma, slopes) = tension(&geometry, &coefficients, k);
        for (i, j, slope) in &slopes {
            let (u, r) = direction(&geometry, *i, *j);
            let across = block(|a, b| area * slope * (delta(a, b) - u[a] * u[b]) / r);
            out.pair([*i, *i], *j, &across);
        }
        for (scale, form) in curvature(&geometry, &coefficients, k) {
            let form = gradient(&geometry, &form);
            out.outer(area * scale, &form, &form);
        }
        let Some(circles) = geometry.circles(k) else {
            continue;
        };
        let radius = geometry.radii[k];
        let mut area_slope = vec![0.0; out.size];
        for circle in &circles {
            let slope = solid_angle_slope(circle, radius).map(|x| x * radius * radius);
            for (x, slope) in slope.iter().enumerate() {
                area_slope[3 * circle.atom + x] += slope;
                area_slope[3 * k + x] -= slope;
            }
        }
        let tension_slope = gradient(&geometry, &slopes);
        out.outer(1.0, &tension_slope, &area_slope);
        out.outer(1.0, &area_slope, &tension_slope);

        transversal(&geometry, k, &circles)?;
        let scale = (sigma + coefficients.molecular) * radius * radius;
        for own in 0..circles.len() {
            for (other, b) in solid_angle_curvature(&geometry, k, &circles, own)? {
                let b = b.map(|row| row.map(|x| scale * x));
                out.pair([circles[own].atom, other], k, &b);
            }
        }
    }
    let unit = BOHR * BOHR / HARTREE;
    Ok(out.values.into_iter().map(|x| x * unit).collect())
}

/// A `size × size` matrix in the nuclear coordinates.
struct Hessian {
    size: usize,
    values: Vec<f64>,
}

impl Hessian {
    fn new(atoms: usize) -> Hessian {
        let size = 3 * atoms;
        Hessian {
            size,
            values: vec![0.0; size * size],
        }
    }

    /// Adds `b`, the derivative in `R_i` and `R_j` of a function of `R_i − R_k`
    /// and `R_j − R_k`, to all four pairs of atoms it is in.
    fn pair(&mut self, [i, j]: [usize; 2], k: usize, b: &Block) {
        for (row, column, sign) in [(i, j, 1.0), (i, k, -1.0), (k, j, -1.0), (k, k, 1.0)] {
            for (x, b) in b.iter().enumerate() {
                let start = (3 * row + x) * self.size + 3 * column;
                for (out, b) in self.values[start..start + 3].iter_mut().zip(b) {
                    *out += sign * b;
                }
            }
        }
    }

    /// Adds `scale · a ⊗ b`.
    fn outer(&mut self, scale: f64, a: &[f64], b: &[f64]) {
        for (row, a) in self.values.chunks_exact_mut(self.size).zip(a) {
            if *a != 0.0 {
                row.iter_mut()
                    .zip(b)
                    .for_each(|(out, b)| *out += scale * a * b);
            }
        }
    }
}

fn delta(a: usize, b: usize) -> f64 {
    f64::from(u8::from(a == b))
}

fn block(f: impl Fn(usize, usize) -> f64) -> Block {
    [0, 1, 2].map(|a| [0, 1, 2].map(|b| f(a, b)))
}

/// `Σ x v` over the pairs `(x, v)`.
fn combine<const N: usize>(terms: [(f64, [f64; 3]); N]) -> [f64; 3] {
    [0, 1, 2].map(|k| terms.iter().map(|(x, v)| x * v[k]).sum())
}

/// The unit vector from atom `j` to atom `i`, and their distance.
fn direction(geometry: &Geometry, i: usize, j: usize) -> ([f64; 3], f64) {
    let (a, b) = (geometry.positions[i], geometry.positions[j]);
    let r = distance(a, b);
    ([0, 1, 2].map(|x| (a[x] - b[x]) / r), r)
}

/// The linear form `Σ s δr_ij` of `slopes` in the nuclear coordinates.
fn gradient(geometry: &Geometry, slopes: &[Slope]) -> Vec<f64> {
    let mut out = vec![0.0; 3 * geometry.radii.len()];
    for (i, j, slope) in slopes {
        let (u, _) = direction(geometry, *i, *j);
        for x in 0..3 {
            out[3 * i + x] += slope * u[x];
            out[3 * j + x] -= slope * u[x];
        }
    }
    out
}

/// A switch's value and its first two derivatives at `r`.
fn curved(switch: Switch, r: f64) -> [f64; 3] {
    let (t, slope) = switch.at(r);
    if t == 0.0 {
        return [0.0; 3];
    }
    // ln T = Δ/x, so T'/T = −Δ/x² and T''/T = (Δ² + 2 Δ x)/x⁴.
    let (width, x) = (switch.width, r - switch.r0 - switch.width);
    [t, slope, t * width * (width + 2.0 * x) / x.powi(4)]
}

/// The second derivative of atom `k`'s tension in the distances, as
/// `Σ scale · form²`: [`tension`]'s terms, whose slopes it returns itself.
fn curvature(geometry: &Geometry, coefficients: &Coefficients, k: usize) -> Vec<(f64, Vec<Slope>)> {
    let bonds = |i: usize, element: Element, switch: Switch| -> Vec<(usize, [f64; 3])> {
        let atoms = geometry.elements.iter().enumerate();
        atoms
            .filter(|(j, e)| *j != i && **e == element)
            .map(|(j, _)| {
                let r = distance(geometry.positions[i], geometry.positions[j]);
                (j, curved(switch, r))
            })
            .filter(|(_, t)| t[0] > 0.0)
            .collect()
    };
    let own = geometry.elements[k];
    let mut out = Vec::new();
    for (_, (element, switch, coefficient)) in coefficients
        .bonds
        .iter()
        .filter(|(bearer, _)| *bearer == own)
    {
        for (j, [_, _, second]) in bonds(k, *element, *switch) {
            out.push((coefficient * second, vec![(k, j, 1.0)]));
        }
    }
    let single = Switch::new(1.84, 0.3);
    if own == Element::C {
        // c n², n = Σ T.
        let coefficient = 2.0 * coefficients.carbon_nitrogen;
        let nitrogens = bonds(k, Element::N, single);
        let count: f64 = nitrogens.iter().map(|(_, t)| t[0]).sum();
        let form = nitrogens.iter().map(|(j, t)| (k, *j, t[1])).collect();
        out.push((coefficient, form));
        for (j, [_, _, second]) in nitrogens {
            out.push((coefficient * count * second, vec![(k, j, 1.0)]));
        }
    }
    if own == Element::N {
        // c n^1.3, n = Σ T h² over the carbons, h = Σ T over each one's
        // other bonds.
        let mut count = 0.0;
        let mut whole = Vec::new();
        let mut inner = Vec::new();
        for (j, [t, slope, second]) in bonds(k, Element::C, single) {
            let mut held = 0.0;
            let mut others = Vec::new();
            for (l, element) in geometry.elements.iter().enumerate() {
                if let Some(switch) = carbon_bond(*element)
                    && l != j
                    && l != k
                {
                    let r = distance(geometry.positions[j], geometry.positions[l]);
                    let other = curved(switch, r);
                    held += other[0];
                    others.push((l, other));
                }
            }
            count += t * held * held;
            whole.push((k, j, slope * held * held));
            // ∂²(T h²) = 2T (∂h + (h T'/T) ∂r)² + h² (T'' − 2T'²/T) ∂r² + 2T h ∂²h.
            let ratio = slope / t;
            let mut form = vec![(k, j, held * ratio)];
            for (l, [_, slope, second]) in others {
                whole.push((j, l, 2.0 * t * held * slope));
                form.push((j, l, slope));
                inner.push((2.0 * t * held * second, vec![(j, l, 1.0)]));
            }
            inner.push((2.0 * t, form));
            let rest = held * held * (second - 2.0 * slope * ratio);
            inner.push((rest, vec![(k, j, 1.0)]));
        }
        if count > 0.0 {
            let outer = 1.3 * coefficients.nitrogen_carbon;
            let first = outer * count.powf(0.3);
            out.push((0.3 * outer * count.powf(-0.7), whole));
            out.extend(inner.into_iter().map(|(x, form)| (first * x, form)));
        }
    }
    out
}

/// The derivative of [`solid_angle_slope`] of `circles[own]` on sphere `k`
/// in each neighbour's position, by its atom, per square angstrom. An atom
/// comes once for each vertex it makes.
fn solid_angle_curvature(
    geometry: &Geometry,
    k: usize,
    circles: &[Circle],
    own: usize,
) -> Result<Vec<(usize, Block)>> {
    let circle = &circles[own];
    let (r, d) = (geometry.radii[k], circle.distance);
    let (u, c, s) = (circle.axis, circle.cosine, circle.sine);
    // w_J(x), J's circle's speed past x.
    let speed = |circle: &Circle, x: [f64; 3]| {
        combine([(1.0 / r, circle.axis), (-1.0 / circle.distance, x)])
    };

    // The arcs' angles held: ∫dφ, and ∫x dφ = c L u + s t.
    let (mut length, mut cosine, mut sine) = (0.0, 0.0, 0.0);
    for (start, arc) in &circle.arcs {
        let (end, start) = ((start + arc).sin_cos(), start.sin_cos());
        length += arc;
        cosine += end.0 - start.0;
        sine += start.1 - end.1;
    }
    let t = combine([(cosine, circle.plane[0]), (sine, circle.plane[1])]);
    let sum = combine([(c * length, u), (s, t)]);
    // ∂c/∂d, by which ∂s/∂d = −c/s of it.
    let g = 1.0 / r - c / d;
    let mut held = block(|a, b| {
        let across = delta(a, b) - u[a] * u[b];
        across * length * g / d + sum[a] * u[b] / (d * d)
            - (g * length * u[a] * u[b] - c * g / s * t[a] * u[b] - s / d * u[a] * t[b]) / d
    });

    let mut out = Vec::new();
    for (start, arc) in circle.arcs.iter().filter(|(_, arc)| *arc < TAU) {
        for (angle, sign) in [(*start, -1.0), (start + arc, 1.0)] {
            let x = circle.at(angle);
            let other = &circles[vertex(geometry, k, circles, own, x)?];
            let det = dot(&u, &cross(other.axis, x));
            let (mine, theirs) = (speed(circle, x), speed(other, x));
            // δφ of the end, J moving and M moving.
            let along = (dot(&u, &other.axis) - c * other.cosine) / det;
            let moved = combine([(along, mine), (-c / d, cross(u, x))]);
            for a in 0..3 {
                for b in 0..3 {
                    held[a][b] += sign * mine[a] * moved[b] / (s * s);
                }
            }
            let coupling = block(|a, b| -sign * mine[a] * theirs[b] / det);
            out.push((other.atom, coupling));
        }
    }
    out.push((circle.atom, held));
    Ok(out)
}

/// The circle of sphere `k` other than `circles[own]` that the end `x` of
/// one of its arcs is on.
fn vertex(
    geometry: &Geometry,
    k: usize,
    circles: &[Circle],
    own: usize,
    x: [f64; 3],
) -> Result<usize> {
    let mut near: Vec<(f64, usize)> = (0..circles.len())
        .filter(|m| *m != own)
        .map(|m| ((dot(&x, &circles[m].axis) - circles[m].cosine).abs(), m))
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let other = near[0].1;
    let mut atoms = vec![k, circles[own].atom, circles[other].atom];
    if let Some((gap, third)) = near.get(1)
        && *gap < AMBIGUOUS
    {
        atoms.push(circles[*third].atom);
        return Err(refused(geometry, &atoms, "share a point"));
    }
    let close = tangencies(&circles[own], &circles[other]);
    if close.iter().any(|(gap, _)| gap * geometry.radii[k] < TOUCH) {
        return Err(refused(geometry, &atoms, "nearly meet in one point"));
    }
    Ok(other)
}

/// How far, as an angle on the sphere, two of its circles are from each way
/// of being tangent, and the point of the first where they would be.
fn tangencies(a: &Circle, b: &Circle) -> [(f64, [f64; 3]); 3] {
    let normal = cross(a.axis, b.axis);
    let sine = dot(&normal, &normal).sqrt();
    let between = sine.atan2(dot(&a.axis, &b.axis));
    let [first, second] = [a, b].map(|c| c.sine.atan2(c.cosine));
    // Towards b, along the great circle through the axes.
    let towards = cross(normal, a.axis).map(|x| x / sine);
    let at = |sign: f64| combine([(a.cosine, a.axis), (sign * a.sine, towards)]);
    let inner = if first > second { 1.0 } else { -1.0 };
    [
        ((between - first - second).abs(), at(1.0)),
        ((between - (first - second).abs()).abs(), at(inner)),
        ((TAU - between - first - second).abs(), at(-1.0)),
    ]
}

/// Refuses a pair of spheres about to touch where no third covers them.
fn apart(geometry: &Geometry) -> Result<()> {
    let atoms = geometry.radii.len();
    for i in 0..atoms {
        for j in 0..i {
            let (r, s) = (geometry.radii[i], geometry.radii[j]);
            let d = distance(geometry.positions[i], geometry.positions[j]);
            if (d - r - s).abs() >= TOUCH && (d - (r - s).abs()).abs() >= TOUCH {
                continue;
            }
            // On the larger, towards the smaller: both contacts are there.
            let (large, small) = if r >= s { (i, j) } else { (j, i) };
            let (u, _) = direction(geometry, small, large);
            let point = combine([(1.0, geometry.positions[large]), (geometry.radii[large], u)]);
            let covered = (0..atoms)
                .filter(|m| *m != i && *m != j)
                .any(|m| distance(point, geometry.positions[m]) < geometry.radii[m] - TOUCH);
            if !covered {
                return Err(refused(geometry, &[j, i], "nearly touch"));
            }
        }
    }
    Ok(())
}

/// Refuses two circles of sphere `k` that are nearly tangent at a point no
/// third covers. [`vertex`] refuses those that cross by an exposed end.
fn transversal(geometry: &Geometry, k: usize, circles: &[Circle]) -> Result<()> {
    let near = TOUCH / geometry.radii[k];
    for (i, a) in circles.iter().enumerate() {
        for (j, b) in circles.iter().enumerate().take(i) {
            for (gap, x) in tangencies(a, b) {
                if gap >= near {
                    continue;
                }
                let normal = cross(a.axis, b.axis);
                // Two circles about one axis are near all the way round.
                let exposed = if dot(&normal, &normal).sqrt() < near {
                    !(a.arcs.is_empty() && b.arcs.is_empty())
                } else {
                    let mut others = circles.iter().enumerate();
                    others.all(|(m, c)| m == i || m == j || dot(&x, &c.axis) <= c.cosine + near)
                };
                if exposed {
                    let atoms = [k, b.atom, a.atom];
                    return Err(refused(geometry, &atoms, "nearly meet in one point"));
                }
            }
        }
    }
    Ok(())
}

/// The error of the accessible spheres of `atoms`, counted from 0.
fn refused(geometry: &Geometry, atoms: &[usize], what: &str) -> Error {
    let name = |atom: &usize| format!("{} {atom}", geometry.elements[*atom].symbol());
    let names: Vec<String> = atoms.iter().map(name).collect();
    Error::config(format!(
        "G_CDS has no Hessian: the accessible spheres of atoms {} {what}",
        names.join(", ")
    ))
}
