//! The second nuclear derivatives of the overlap `S` and of the core
//! Hamiltonian `h = T + V` as AO matrices, along two displacements `a` and
//! `b` of the atoms: `Σ_xy a_x b_y ∂²S/∂R_x ∂R_y` and `h`'s
//! ([`one_electron_second`]), the basis functions and the nuclei both moving
//! with their atoms. A nuclear cubic contracts them with every first-order
//! density; `fb-integrals-host` has the second derivatives contracted with a
//! matrix alone, and this module's test holds the two together.
//!
//! **The overlap and the kinetic energy** depend on `A − B` alone, so the
//! derivative along `a` is `(a_A − a_B)·∂/∂A`, a pair on one atom has none,
//! and `T_μν = −½ ∇²_A S_μν`: both are polynomials in one centre's
//! gradient, `T`'s of order 4. Of even order, they are the same in `∂/∂B`,
//! and each primitive pair takes the centre of its more diffuse primitive:
//! the integral changes over that one's length, and the derivatives of a
//! tight one would be a small difference of terms of the size of its
//! exponent.
//!
//! **The nuclear attraction** is a three-centre integral with the nucleus
//! `C` in an aux shell's place, `(μ|1/r_C|ν) = (2π/p) Σ_tuv E_tuv
//! R_tuv(p, P − C)`, so its derivatives are `three_center_cubic`'s
//! polynomials in the two orbital centres' gradients ("The directions,
//! triple by triple"), the nucleus's own by translational invariance.
//!
//! **The tasks.** One rayon task per shell pair; no result depends on the
//! thread count.

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::{eq, le};
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use rayon::prelude::*;

use crate::three_center::{MAX_MOMENTUM, highest_momentum, sub, to_harmonics};
use crate::three_center_cubic::{Polynomial, Polynomials, derivative, monomial_hermite, times};
use crate::three_center_gradient::{Scratch, Sets, orbital_atoms};
use crate::three_center_hessian::AuxGroup;

/// `(S_ab, h_ab)`: the second derivatives of the overlap and of
/// `rhf::core_hamiltonian`'s `h` along the displacements `a` and `b` of the
/// atoms, `3N` values each, as column-major `nao × nao` symmetric matrices.
/// `basis` is placed on `molecule`.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no shell is past g")]
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[debug_requires(eq!(a.len(), 3 * basis.natoms() as usize), "a is 3N")]
#[debug_requires(eq!(b.len(), 3 * basis.natoms() as usize), "b is 3N")]
#[must_use]
pub fn one_electron_second(
    molecule: &Molecule,
    basis: &BasisSet,
    a: &[f64],
    b: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let atoms = orbital_atoms(basis);
    // `T` is two derivatives past `S`.
    let sets = Sets::new(basis, &BasisSet::new(Vec::new()), 4);
    let blocks: Vec<[Vec<f64>; 2]> = sets
        .shell_pairs()
        .par_iter()
        .map_init(Scratch::default, |s, &(sa, sb)| {
            invariant_block(&sets, sa, sb, [atoms[sa], atoms[sb]], [a, b], s)
        })
        .collect();
    let (overlap, kinetic): (Vec<_>, Vec<_>) = blocks.into_iter().map(|[s, t]| (s, t)).unzip();

    let nuclei: Vec<Option<usize>> = (0..basis.natoms() as usize).map(Some).collect();
    let mut core = attraction_second(basis, &point_charges(molecule), &nuclei, a, b);
    for (h, t) in core.iter_mut().zip(symmetric(&sets, &kinetic)) {
        *h += t;
    }
    (symmetric(&sets, &overlap), core)
}

/// The column-major `nao × nao` symmetric matrix of the blocks
/// `ja * nsph_b + jb` of every shell pair, in [`Sets::shell_pairs`]' order;
/// a diagonal block's lower triangle is mirrored.
fn symmetric(sets: &Sets, blocks: &[Vec<f64>]) -> Vec<f64> {
    let n: usize = sets.orbital.iter().map(|a| a.nsph).sum();
    let mut out = vec![0.0; n * n];
    for ((sa, sb), block) in sets.shell_pairs().into_iter().zip(blocks) {
        let (a, b) = (&sets.orbital[sa], &sets.orbital[sb]);
        for (at, &value) in block.iter().enumerate() {
            let (mu, nu) = (a.offset + at / b.nsph, b.offset + at % b.nsph);
            if nu <= mu {
                out[mu + n * nu] = value;
                out[nu + n * mu] = value;
            }
        }
    }
    out
}

/// The blocks `ja * nsph_b + jb` of `S`'s second derivative and of `T`'s,
/// orbital shells `sa` and `sb` on the atoms `on`.
fn invariant_block(
    sets: &Sets,
    sa: usize,
    sb: usize,
    on: [usize; 2],
    along: [&[f64]; 2],
    s: &mut Scratch,
) -> [Vec<f64>; 2] {
    let (a, b) = (&sets.orbital[sa], &sets.orbital[sb]);
    let (va, vb) = (&sets.views[a.l], &sets.views[b.l]);
    let zero = || vec![0.0; a.nsph * b.nsph];
    if on[0] == on[1] {
        return [zero(), zero()];
    }
    let gradient = |x: [f64; 3]| x.map(|x| [x, 0.0]);
    let one = Polynomial::from([([[0; 2]; 3], 1.0)]);
    let overlap = along.iter().fold(one, |product, d| {
        let apart = std::array::from_fn(|i| d[3 * on[0] + i] - d[3 * on[1] + i]);
        times(&product, &gradient(apart))
    });
    let mut kinetic = Polynomial::new();
    for axis in 0..3 {
        let unit = gradient(std::array::from_fn(|i| f64::from(i == axis)));
        for (monomial, x) in times(&times(&overlap, &unit), &unit) {
            *kinetic.entry(monomial).or_insert(0.0) -= 0.5 * x;
        }
    }

    let mut cart = [&overlap, &kinetic].map(|_| vec![0.0; va.ncart() * vb.ncart()]);
    sets.primitive_pairs(sa, sb, s, |pair, exponents, s| {
        let e = sets.expansions(sa, sb, &s.e);
        let scale = pair.kab * (PI / pair.p).powf(1.5);
        let diffuse = usize::from(exponents[1] < exponents[0]);
        for (polynomial, cart) in [&overlap, &kinetic].into_iter().zip(&mut cart) {
            let mut values = cart.iter_mut();
            for pa in va.powers() {
                for (pb, value) in vb.powers().iter().zip(&mut values) {
                    for (monomial, factor) in polynomial {
                        let axes: [f64; 3] = std::array::from_fn(|k| {
                            let mut counts = [0; 2];
                            counts[diffuse] = monomial[k][0];
                            derivative(&e, k, exponents, counts, [pa[k], pb[k]], 0)
                        });
                        *value += scale * factor * axes[0] * axes[1] * axes[2];
                    }
                }
            }
        }
    });
    cart.map(|cart| {
        let mut sph = zero();
        to_harmonics(va, vb, 1, &cart, &mut s.half, &mut sph);
        sph
    })
}

/// The second derivative along `a` and `b` of the attraction to the point
/// `charges`, `−Σ_c q_c (μ|1/r_c|ν)`, each charge moving with the atom
/// `charge_atoms` names for it, or with none: column-major `nao × nao`,
/// symmetric.
pub(crate) fn attraction_second(
    basis: &BasisSet,
    charges: &[PointCharge],
    charge_atoms: &[Option<usize>],
    a: &[f64],
    b: &[f64],
) -> Vec<f64> {
    let natoms = basis.natoms() as usize;
    let atoms = orbital_atoms(basis);
    let sets = Sets::new(basis, &BasisSet::new(Vec::new()), 2);
    // The charges in the aux shells' place, the ones of an atom together.
    let groups = AuxGroup::all(charge_atoms);
    // By atom pair, `A * natoms + B`.
    let reads: Vec<Polynomials> = (0..natoms * natoms)
        .map(|at| {
            let on = [at / natoms, at % natoms];
            Polynomials::new(on, &groups, &[a, b], |_, both| vec![both.clone()])
        })
        .collect();
    let blocks: Vec<Vec<f64>> = sets
        .shell_pairs()
        .par_iter()
        .map_init(
            || (sets.scratch(), Vec::new()),
            |(s, tables), &(sa, sb)| {
                let reads = &reads[atoms[sa] * natoms + atoms[sb]];
                attraction_block(&sets, charges, &groups, reads, [sa, sb], s, tables)
            },
        )
        .collect();
    symmetric(&sets, &blocks)
}

/// The block `ja * nsph_b + jb` of [`attraction_second`] of the two orbital
/// shells. `tables` is a buffer.
fn attraction_block(
    sets: &Sets,
    charges: &[PointCharge],
    groups: &[AuxGroup],
    reads: &Polynomials,
    [sa, sb]: [usize; 2],
    s: &mut Scratch,
    tables: &mut Vec<f64>,
) -> Vec<f64> {
    let hermite = sets.hermite(sa, sb);
    let nh = hermite.len();
    let mut block = vec![0.0; sets.orbital[sa].nsph * sets.orbital[sb].nsph];
    let size = block.len() * nh;
    sets.primitive_pairs(sa, sb, s, |pair, exponents, s| {
        monomial_hermite(sets, sa, sb, exponents, reads, s, tables);
        let side = pair.order + 1;
        for (group, forms) in groups.iter().zip(&reads.by_group) {
            let form = &forms[0];
            if form.iter().all(|&f| f == 0.0) {
                continue;
            }
            s.w.clear();
            s.w.resize(nh, 0.0);
            for &charge in &group.shells {
                let PointCharge { position, charge } = charges[charge];
                s.table.fill(pair.order, pair.p, sub(pair.at, position));
                let scale = -charge * 2.0 * PI / pair.p * pair.kab;
                let cube = s.table.cube();
                for (w, &[t, u, v]) in s.w.iter_mut().zip(hermite) {
                    *w += scale * cube[(t * side + u) * side + v];
                }
            }
            for (f, e) in form.iter().zip(s.sph.chunks_exact(size)) {
                for (value, e) in block.iter_mut().zip(e.chunks_exact(nh)) {
                    let sum = e
                        .iter()
                        .zip(&s.w)
                        .fold(0.0, |acc, (e, w)| e.mul_add(*w, acc));
                    *value = f.mul_add(sum, *value);
                }
            }
        }
    });
    block
}
