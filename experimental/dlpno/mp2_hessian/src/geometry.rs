//! The four integrals of `frozen::Integrals` differentiated along one
//! nuclear direction, as matrices contracted with nothing (#6104):
//! [`IntegralsTangent`].
//!
//! `X^v = Σ_x v_x ∂X/∂x` for the overlap S, the dipoles M about the frozen
//! origin, the metric `(K|L)` and `(μν|K)`. The first, third and fourth are
//! sums of the tree's own derivative matrices with v's weights; the dipoles'
//! matrices are formed here, which `fb-integrals-host` has only contracted
//! (`moment_gradient`). `notes/geometry.md` is the account.

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics, to_spherical};
use fb_core::eq;
use fb_core::primitives::lower_index;
use fb_dlpno_mp2_gradient::frozen::Integrals;
use fb_host_scf::three_center::pair_count;
use fb_host_scf::three_center_derivative::derivative_into;
use fb_host_scf::three_center_gradient::atoms_of;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::overlap_derivative_into;
use rayon::prelude::*;

/// [`Integrals`]' four integrals along a direction, each in its own layout.
#[derive(Clone, Debug)]
pub struct IntegralsTangent {
    /// `S^v`, `nao × nao`, symmetric.
    pub overlap: Vec<f64>,
    /// `M^{x,v}`, `M^{y,v}`, `M^{z,v}` about the frozen origin, which does
    /// not move: each `nao × nao`, symmetric.
    pub dipoles: Vec<f64>,
    /// `(K|L)^v`, the packed triangle's elements differentiated, with no
    /// factor off the diagonal.
    pub metric: Vec<f64>,
    /// `(μν|K)^v`, stored, unlike the tensor: the pair `ν <= μ` and K at
    /// `lower_index(μ, ν) * naux + K`, Γ's layout, no factor either.
    pub eri: Vec<f64>,
}

impl IntegralsTangent {
    /// The derivatives of `integrals` along `v`, `3N` numbers, atom A's axis
    /// k at `3 A + k`; `origin` is the dipoles' (`Frozen::origin`).
    ///
    /// `(μν|K)` is differentiated a coordinate at a time, so v's zeros cost
    /// nothing, and one buffer beside the result is held.
    #[debug_requires(eq!(v.len(), 3 * integrals.basis.natoms() as usize), "v is 3N numbers")]
    #[debug_requires(eq!(integrals.basis.natoms(), integrals.aux.natoms()), "both sets are one molecule's")]
    #[must_use]
    pub fn new(integrals: &Integrals, origin: [f64; 3], v: &[f64]) -> IntegralsTangent {
        let Integrals { basis, aux, .. } = integrals;
        IntegralsTangent {
            overlap: overlap_tangent(basis, v),
            dipoles: dipoles_tangent(basis, origin, v),
            metric: metric_tangent(aux, v),
            eri: eri_tangent(basis, aux, v),
        }
    }
}

/// `y += a x`.
fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    y.par_iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// `S^v`, an atom's three matrices at a time.
fn overlap_tangent(basis: &BasisSet, v: &[f64]) -> Vec<f64> {
    let nn = (basis.nao_sphe() as usize).pow(2);
    let mut out = vec![0.0; nn];
    let mut by_atom = vec![0.0; 3 * nn];
    for (atom, v) in v.as_chunks::<3>().0.iter().enumerate() {
        overlap_derivative_into(basis, atom..atom + 1, &mut by_atom);
        for (&v, s) in v.iter().zip(by_atom.chunks_exact(nn)) {
            axpy(v, s, &mut out);
        }
    }
    out
}

/// `(μν|K)^v`, a coordinate at a time.
fn eri_tangent(basis: &BasisSet, aux: &BasisSet, v: &[f64]) -> Vec<f64> {
    let size = pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize;
    let aux_atoms = atoms_of(aux);
    let mut out = vec![0.0; size];
    let mut by_coordinate = vec![0.0; size];
    for (x, &v) in v.iter().enumerate().filter(|&(_, &v)| v != 0.0) {
        derivative_into(basis, aux, &aux_atoms, x, &mut by_coordinate);
        axpy(v, &by_coordinate, &mut out);
    }
    out
}

/// `(K|L)^v`. `(K|L)` depends on the two centres' difference alone, so with
/// `M¹_k` its derivative by K's centre along k it is
/// `Σ_k (v_{A(K),k} − v_{A(L),k}) M¹_k`.
fn metric_tangent(aux: &BasisSet, v: &[f64]) -> Vec<f64> {
    let n = aux.nao_sphe() as usize;
    let mut by_bra = vec![0.0; 3 * n * n];
    metric_derivative_into(aux, &mut by_bra);
    let mut moves = Vec::with_capacity(n);
    for shell in placed(aux, v) {
        moves.resize(shell.row0 + shell.nsph, shell.v);
    }
    let mut out = vec![0.0; lower_index(n, 0)];
    for k in 0..n {
        for l in 0..=k {
            out[lower_index(k, l)] = (0..3)
                .map(|x| (moves[k][x] - moves[l][x]) * by_bra[k + n * (l + n * x)])
                .sum();
        }
    }
    out
}

/// A shell with the velocity of its atom.
struct Placed<'a> {
    shell: &'a Shell,
    /// Its centre, bohr.
    center: [f64; 3],
    /// Its atom's three numbers of the direction.
    v: [f64; 3],
    /// Its first spherical function, and how many.
    row0: usize,
    nsph: usize,
}

/// Every shell of `set`, placed on the molecule v is a direction of.
fn placed<'a>(set: &'a BasisSet, v: &[f64]) -> Vec<Placed<'a>> {
    let v = v.as_chunks::<3>().0;
    let atoms = atoms_of(set);
    set.shells()
        .iter()
        .zip(&atoms)
        .enumerate()
        .map(|(index, (shell, atom))| {
            let center = shell.center();
            Placed {
                shell,
                center: [center.x, center.y, center.z],
                v: v[atom.expect("a placed set groups every shell by atom")],
                row0: set.ao_offset_sphe(index as u32) as usize,
                nsph: shell.function_count_sphe() as usize,
            }
        })
        .collect()
}

/// `M^{c,v}`, c = x, y, z, one rayon task per shell against those up to it.
///
/// A primitive pair's `⟨a|(r − O)_c|b⟩` is the product of the three axes'
/// overlaps `s`, axis c's replaced by its moment
/// `m_ij = s_i(j+1) + (B − O) s_ij`. Along v each factor moves in turn.
/// With `∂s` and `∂m` the derivatives by the bra's centre, and since moving
/// both centres by t leaves s alone and adds `t s` to m,
///
/// `s^v = (v_A − v_B) ∂s,   m^v = (v_A − v_B) ∂m + v_B s`.
fn dipoles_tangent(basis: &BasisSet, origin: [f64; 3], v: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let shells = placed(basis, v);
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .collect();
    let blocks: Vec<[Vec<f64>; 3]> = pairs
        .par_iter()
        .map(|&(a, b)| dipole_block(&views, &shells[a], &shells[b], origin))
        .collect();
    let mut out = vec![0.0; 3 * n * n];
    for (&(a, b), blocks) in pairs.iter().zip(&blocks) {
        let (a, b) = (&shells[a], &shells[b]);
        for (matrix, block) in out.chunks_exact_mut(n * n).zip(blocks) {
            for (at, &value) in block.iter().enumerate() {
                let (mu, nu) = (a.row0 + at / b.nsph, b.row0 + at % b.nsph);
                matrix[mu + n * nu] = value;
                matrix[nu + n * mu] = value;
            }
        }
    }
    out
}

/// One shell pair's three spherical blocks, `nsph_a` rows by `nsph_b`
/// columns at `ia * nsph_b + ib`.
fn dipole_block(
    views: &[SolidHarmonics],
    a: &Placed<'_>,
    b: &Placed<'_>,
    origin: [f64; 3],
) -> [Vec<f64>; 3] {
    let view = |s: &Placed<'_>| &views[s.shell.angular_momentum() as usize];
    let (va, vb) = (view(a), view(b));
    let ncart = va.ncart() * vb.ncart();
    let mut blocks = [(); 3].map(|()| vec![0.0; ncart]);
    for pa in a.shell.primitives() {
        for pb in b.shell.primitives() {
            let axes: [Axis; 3] = std::array::from_fn(|k| Axis {
                s: axis_overlaps(
                    [va.l() + 1, vb.l() + 1],
                    [pa.exponent, pb.exponent],
                    [a.center[k], b.center[k]],
                ),
                width: vb.l() + 2,
                exponent: pa.exponent,
                b_from_origin: b.center[k] - origin[k],
                relative: a.v[k] - b.v[k],
                ket: b.v[k],
            });
            let c = pa.coefficient * pb.coefficient;
            for (ia, i) in va.powers().iter().enumerate() {
                for (ib, j) in vb.powers().iter().enumerate() {
                    // Each axis's (value, tangent), plain and with the moment.
                    let s = [0, 1, 2].map(|k| axes[k].overlap(i[k], j[k]));
                    let m = [0, 1, 2].map(|k| axes[k].moment(i[k], j[k]));
                    for (c_axis, block) in blocks.iter_mut().enumerate() {
                        let f = [0, 1, 2].map(|k| if k == c_axis { m[k] } else { s[k] });
                        block[ia * vb.ncart() + ib] += c
                            * (f[0].1 * f[1].0 * f[2].0
                                + f[0].0 * f[1].1 * f[2].0
                                + f[0].0 * f[1].0 * f[2].1);
                    }
                }
            }
        }
    }
    blocks.map(|block| to_spherical(&block, va, vb))
}

/// One axis of a primitive pair.
struct Axis {
    /// `s_ij` at `i * width + j`, one power past each shell's momentum.
    s: Vec<f64>,
    width: usize,
    /// The bra's exponent.
    exponent: f64,
    /// `B − O`.
    b_from_origin: f64,
    /// `v_A − v_B`.
    relative: f64,
    /// `v_B`.
    ket: f64,
}

impl Axis {
    fn s(&self, i: usize, j: usize) -> f64 {
        self.s[i * self.width + j]
    }

    fn m(&self, i: usize, j: usize) -> f64 {
        self.s(i, j + 1) + self.b_from_origin * self.s(i, j)
    }

    /// The derivative by the bra's centre of `f(i)`, a factor
    /// `x_A^i exp(-a x_A²)` under it: `2a f(i + 1) − i f(i − 1)`.
    fn by_bra(&self, i: usize, f: impl Fn(usize) -> f64) -> f64 {
        let up = 2.0 * self.exponent * f(i + 1);
        if i == 0 { up } else { up - i as f64 * f(i - 1) }
    }

    /// `(s_ij, s_ij^v)`.
    fn overlap(&self, i: usize, j: usize) -> (f64, f64) {
        let moved = self.relative * self.by_bra(i, |i| self.s(i, j));
        (self.s(i, j), moved)
    }

    /// `(m_ij, m_ij^v)`.
    fn moment(&self, i: usize, j: usize) -> (f64, f64) {
        let moved = self.relative * self.by_bra(i, |i| self.m(i, j));
        (self.m(i, j), moved + self.ket * self.s(i, j))
    }
}

/// The overlaps `s_ij = ∫ x_A^i x_B^j exp(-a x_A² - b x_B²) dx`, `i <= la`,
/// `j <= lb`, at `i * (lb + 1) + j`: Obara–Saika, with `p = a + b` and P the
/// pair's centre,
/// `s_(i+1)j = (P − A) s_ij + (i s_(i-1)j + j s_i(j-1)) / 2p`, and the same
/// up the ket.
fn axis_overlaps([la, lb]: [usize; 2], [a, b]: [f64; 2], [xa, xb]: [f64; 2]) -> Vec<f64> {
    let d = lb + 1;
    let p = a + b;
    let half = 0.5 / p;
    let center = (a * xa + b * xb) / p;
    let (pa, pb) = (center - xa, center - xb);
    let mut s = vec![0.0; (la + 1) * d];
    s[0] = (PI / p).sqrt() * (-a * b / p * (xa - xb).powi(2)).exp();
    for j in 0..lb {
        let down = if j == 0 { 0.0 } else { j as f64 * s[j - 1] };
        s[j + 1] = pb * s[j] + half * down;
    }
    for i in 0..la {
        for j in 0..d {
            let bra = if i == 0 {
                0.0
            } else {
                i as f64 * s[(i - 1) * d + j]
            };
            let ket = if j == 0 {
                0.0
            } else {
                j as f64 * s[i * d + j - 1]
            };
            s[(i + 1) * d + j] = pa * s[i * d + j] + half * (bra + ket);
        }
    }
    s
}
