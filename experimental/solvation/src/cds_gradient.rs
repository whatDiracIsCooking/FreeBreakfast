//! The nuclear gradient of [`crate::cds`]' term (#5923): the accessible
//! areas' derivatives and the surface tensions'. A function of the geometry
//! alone; with [`crate::gradient::solvent_gradient`] on [`crate::smd`]'s
//! surface it is everything SMD adds to a gradient.
//!
//! No vertex of an exposed region enters. An area changes only as its
//! boundary moves, and the boundary is arcs of the neighbours' circles, so a
//! neighbour's motion costs one integral over its own arcs.

use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;

use crate::cds::{BOHR, Circle, Coefficients, Geometry, HARTREE, tension};
use crate::smd::Solvent;
use crate::surface::distance;

/// `∂G_CDS/∂R`, hartree/bohr, `3 natoms` values, `3 A + k`.
///
/// It jumps where two accessible spheres first touch: a cap opens there at a
/// finite rate.
///
/// # Errors
///
/// An element past xenon.
pub fn free_energy_gradient(molecule: &Molecule, solvent: &Solvent) -> Result<Vec<f64>> {
    let geometry = Geometry::new(molecule)?;
    let coefficients = Coefficients::new(solvent);
    let areas = geometry.areas();
    // cal/mol per angstrom until the end.
    let mut out = vec![0.0; 3 * areas.len()];
    let mut pull = |moved: usize, held: usize, slope: [f64; 3]| {
        for k in 0..3 {
            out[3 * moved + k] += slope[k];
            out[3 * held + k] -= slope[k];
        }
    };
    for (k, area) in areas.iter().enumerate() {
        let (sigma, slopes) = tension(&geometry, &coefficients, k);
        for (i, j, slope) in slopes {
            let (a, b) = (geometry.positions[i], geometry.positions[j]);
            let scale = area * slope / distance(a, b);
            pull(i, j, [0, 1, 2].map(|x| scale * (a[x] - b[x])));
        }
        let scale = (sigma + coefficients.molecular) * geometry.radii[k].powi(2);
        for circle in geometry.circles(k).iter().flatten() {
            let slope = solid_angle_slope(circle, geometry.radii[k]);
            pull(circle.atom, k, slope.map(|x| scale * x));
        }
    }
    Ok(out.into_iter().map(|x| x * BOHR / HARTREE).collect())
}

/// The derivative of the exposed solid angle of a sphere of `radius` in the
/// position of the neighbour that cuts it in `circle`, per angstrom.
///
/// The cap is `u · x > c`, so per unit of the angle φ about it the exposed
/// side gains `δc − δu · x` at the boundary point `x`: with
/// `∂c/∂d = 1/r − c/d`, and `δu` the displacement across `u` over `d`.
pub(crate) fn solid_angle_slope(circle: &Circle, radius: f64) -> [f64; 3] {
    let (mut length, mut cosine, mut sine) = (0.0, 0.0, 0.0);
    for (start, arc) in &circle.arcs {
        let (end, start) = ((start + arc).sin_cos(), start.sin_cos());
        length += arc;
        cosine += end.0 - start.0;
        sine += start.1 - end.1;
    }
    let along = length * (1.0 / radius - circle.cosine / circle.distance);
    let across = circle.sine / circle.distance;
    let [a, b] = circle.plane;
    [0, 1, 2].map(|k| along * circle.axis[k] - across * (cosine * a[k] + sine * b[k]))
}
