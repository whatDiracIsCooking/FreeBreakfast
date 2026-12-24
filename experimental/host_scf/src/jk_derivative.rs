//! The nuclear derivatives of the fitted J and K as matrices, the density
//! held fixed: `∂J[D]/∂R_x` and `∂K[D]/∂R_x`, `nao × nao` and symmetric, one
//! nuclear coordinate `x = 3 A + k` at a time ([`JkDerivative::at`]). They
//! are the two-electron part of a nuclear perturbation's Fock matrix,
//! `∂J − (x/2) ∂K` at an exchange fraction `x`, before the density
//! responds.
//!
//! **The derivative of the fit.** With `A = (P|μν)`, `M = (P|Q)` and the
//! fitting coefficients `C = M⁻¹ A`, the fitted integrals are
//! `Aᵀ M⁻¹ A`, and
//!
//! ```text
//! ∂(Aᵀ M⁻¹ A) = ∂Aᵀ C + Cᵀ ∂A − Cᵀ ∂M C = Zᵀ C + Cᵀ Z,   Z = ∂A − ½ ∂M C
//! ```
//!
//! since `Cᵀ ∂M C` is symmetric: one tensor `Z` per coordinate, and no
//! solve. Contracted with `D`, `c = C·D` and `z = Z·D`,
//!
//! ```text
//! ∂J_μν = Σ_P Z_P,μν c_P + C_P,μν z_P
//! ∂K    = X + Xᵀ,   X = Σ_P Z_P D C_P
//! ```
//!
//! with `D C_P` formed once for every coordinate. `∂A` is
//! `three_center_derivative`'s. The metric's derivative by atom `A` is
//! `∂M_PQ = ([P on A] − [Q on A]) M¹_PQ`, `M¹` the bra's alone
//! (`fb_integrals_host::df_metric_hessian::metric_derivative_into`), which
//! is antisymmetric.
//!
//! **The second derivative** along two displacements `a` and `b` of the
//! atoms ([`second`]) is that once more. With `G_a = A_a − M_a C` and the
//! coefficients' own response `C_b = M⁻¹ G_b`,
//!
//! ```text
//! ∂_a∂_b (Aᵀ M⁻¹ A) = Zᵀ C + Cᵀ Z + G_aᵀ C_b + C_bᵀ G_a,
//! Z = A_ab − ½ M_ab C,
//! ```
//!
//! the same product of two tensors twice, from four of `directional`'s
//! derivatives and one solve; nothing is built for each coordinate.
//!
//! **The gradient between two densities** ([`jk_gradient_pair`]), each
//! held fixed and neither symmetric, is the number `⟨A, J[B]⟩ − (x/2) ⟨A,
//! K[B]⟩` differentiated: with `Σ_P tr(Aᵀ X_P B Y_P)` for `K`'s part,
//!
//! ```text
//! Γ_P = A (C·B)_P + B (C·A)_P − (x/2) (Aᵀ C_P B + B C_P Aᵀ),
//! ∂ = Σ_P,μν Γ_P,μν ∂(P|μν) + Σ_PQ Ω_PQ ∂(P|Q),   Ω_PQ = −½ Σ_μν Γ_P,μν C_Q,μν,
//! ```
//!
//! `rhf_gradient`'s contractions, twice its two-electron term at
//! `A = B = D`.
//!
//! **The size.** One tensor for `C`, one for `D C` (one a spin for a UHF), one for the coordinate
//! at hand and `4 naux²` for the metric; nothing grows with `3N`.

use contracts::debug_requires;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, Par};
use fb_basis::BasisSet;
use fb_core::primitives::lower_index;
use fb_core::{eq, lt};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use rayon::prelude::*;

use crate::directional::{FitResponse, metric_along, subtract_product, three_center_along_into};
use crate::jk::{CHUNK, Fit};
use crate::rhf::{to_vec, view};
use crate::rhf_gradient::{aux_slice, pair_weighted};
use crate::rhf_hessian::add;
use crate::three_center_derivative::derivative_into;
use crate::three_center_gradient::{atoms_of, contract_gamma};

/// `∂J[D]/∂R_x` and `∂K[D]/∂R_x`, each column-major `nao × nao` and
/// symmetric.
#[derive(Clone, Debug, PartialEq)]
pub struct Derivative {
    /// `∂J`.
    pub j: Vec<f64>,
    /// `∂K`, not scaled by the exchange fraction; `None` at a fraction of 0,
    /// where it is not built.
    pub k: Option<Vec<f64>>,
}

impl Derivative {
    /// `∂G = ∂J − (x/2) ∂K` at the fraction `exchange`.
    pub(crate) fn combined(mut self, exchange: f64) -> Vec<f64> {
        for (j, k) in self.j.iter_mut().zip(self.k.iter().flatten()) {
            *j -= 0.5 * exchange * k;
        }
        self.j
    }
}

/// The derivatives of J and K at one geometry and one density: what every
/// coordinate shares, and the buffer they are built in.
pub struct JkDerivative<'a> {
    fit: FitDerivative<'a>,
    /// `c_P = Σ_μν C_P,μν D_μν`.
    fitted: Vec<f64>,
    /// The density over the packed pairs, off-diagonal elements doubled.
    packed: Vec<f64>,
    /// `D C_P`, `nao × nao` for each `P` in turn, of each density K is taken
    /// of; none with no exchange.
    half: Vec<Vec<f64>>,
    /// `Z` of the coordinate at hand.
    z: Vec<f64>,
}

impl<'a> JkDerivative<'a> {
    /// The derivatives at the symmetric column-major `nao × nao` `density`,
    /// which need not be positive, for a Fock matrix with the fraction
    /// `exchange` of exact exchange: at 0 no K is built. `basis`, `aux` and
    /// `fit` are the geometry's, both sets placed on its atoms.
    #[debug_requires(eq!(fit.nao(), basis.nao_sphe() as usize), "basis is the fit's")]
    #[debug_requires(eq!(fit.naux(), aux.nao_sphe() as usize), "aux is the fit's")]
    #[debug_requires(eq!(aux.natoms(), basis.natoms()), "both sets are placed on the molecule")]
    #[debug_requires(eq!(density.len(), fit.nao() * fit.nao()), "density is nao × nao")]
    #[must_use]
    pub fn new(
        basis: &'a BasisSet,
        aux: &'a BasisSet,
        fit: &Fit,
        density: &[f64],
        exchange: f64,
    ) -> JkDerivative<'a> {
        let exchanged: &[&[f64]] = if exchange == 0.0 { &[] } else { &[density] };
        JkDerivative::of_densities(basis, aux, fit, density, exchanged)
    }

    /// J of the total `density`, K of each of `exchanged`: a UHF's two spins'.
    pub(crate) fn of_densities(
        basis: &'a BasisSet,
        aux: &'a BasisSet,
        fit: &Fit,
        density: &[f64],
        exchanged: &[&[f64]],
    ) -> JkDerivative<'a> {
        let fit = FitDerivative::new(basis, aux, fit);
        let (nao, naux) = (fit.nao, fit.naux);
        let packed = pair_weighted(nao, density);
        let c = view(&fit.c, naux, packed.len());
        let fitted = to_vec((c * view(&packed, packed.len(), 1)).as_ref());
        let half = exchanged
            .iter()
            .map(|density| half_product(nao, naux, density, &fit.c))
            .collect();
        JkDerivative {
            z: vec![0.0; fit.c.len()],
            fit,
            fitted,
            packed,
            half,
        }
    }

    /// `∂J` and `∂K` by nuclear coordinate `coordinate = 3 A + k`.
    #[debug_requires(lt!(coordinate, self.fit.coordinates()), "coordinate is one of the molecule's")]
    #[must_use]
    pub fn at(&mut self, coordinate: usize) -> Derivative {
        let (j, mut k) = self.parts(coordinate);
        Derivative { j, k: k.pop() }
    }

    /// `∂J`, and the `∂K` of each density K is taken of, in their order.
    pub(crate) fn parts(&mut self, coordinate: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
        self.fit.tensor_into(coordinate, 0.5, &mut self.z);
        let (nao, naux, z) = (self.fit.nao, self.fit.naux, &self.z);
        let k = self.half.iter().map(|half| exchange(nao, naux, z, half));
        let j = coulomb(nao, &self.packed, z, &self.fit.c, &self.fitted);
        (j, k.collect())
    }
}

/// The first derivatives of J and K along the displacement `a` of the atoms:
/// [`JkDerivative::at`]'s summed over the coordinates, at one coordinate's
/// cost, with [`second`]'s arguments.
pub(crate) fn along(
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    density: &[f64],
    exchange: f64,
    a: &[f64],
) -> Derivative {
    let c = fit.fitting_coefficients();
    let mut z = vec![0.0; c.len()];
    three_center_along_into(basis, aux, &[a], &mut z);
    subtract_product(0.5, &metric_along(aux, &[a]), &c, &mut z);
    symmetric_product(fit, density, exchange, &z, &c)
}

/// The second derivatives of J and K along the displacements `a` and `b` of
/// the atoms, `3N` values each, at the fixed symmetric column-major
/// `nao × nao` `density`, for a Fock matrix with the fraction `exchange` of
/// exact exchange: at 0 no K is built. `basis`, `aux` and `fit` are the
/// geometry's, both sets placed on its atoms.
#[debug_requires(eq!(fit.nao(), basis.nao_sphe() as usize), "basis is the fit's")]
#[debug_requires(eq!(fit.naux(), aux.nao_sphe() as usize), "aux is the fit's")]
#[debug_requires(eq!(aux.natoms(), basis.natoms()), "both sets are placed on the molecule")]
#[debug_requires(eq!(density.len(), fit.nao() * fit.nao()), "density is nao × nao")]
#[debug_requires(eq!(a.len(), 3 * basis.natoms() as usize), "a is 3N")]
#[debug_requires(eq!(b.len(), 3 * basis.natoms() as usize), "b is 3N")]
#[must_use]
pub fn second(
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    density: &[f64],
    exchange: f64,
    a: &[f64],
    b: &[f64],
) -> Derivative {
    let c = fit.fitting_coefficients();
    let mut z = vec![0.0; c.len()];
    three_center_along_into(basis, aux, &[a, b], &mut z);
    subtract_product(0.5, &metric_along(aux, &[a, b]), &c, &mut z);
    let mut sum = symmetric_product(fit, density, exchange, &z, &c);
    let g_a = FitResponse::new(basis, aux, fit, &c, a).unsolved;
    let c_b = FitResponse::new(basis, aux, fit, &c, b).coefficients;
    let other = symmetric_product(fit, density, exchange, &g_a, &c_b);
    add(&mut sum.j, &other.j);
    for (k, other) in sum.k.iter_mut().zip(&other.k) {
        add(k, other);
    }
    sum
}

/// The nuclear gradient of `⟨a, J[b]⟩ − (x/2) ⟨a, K[b]⟩ = Σ_μν a_μν (J[b] −
/// (x/2) K[b])_μν`, `x` the fraction `exchange`, `J` and `K` the fitted
/// ones ([`crate::jk::exchange`]'s `K` for a nonsymmetric `b`), at the two
/// column-major `nao × nao` matrices held fixed, either of them
/// nonsymmetric: `3N` values, `3 A + k`. At a fraction of 0 no exchange is
/// built. `basis`, `aux` and `fit` are the geometry's, both sets placed on
/// its atoms.
#[debug_requires(eq!(fit.nao(), basis.nao_sphe() as usize), "basis is the fit's")]
#[debug_requires(eq!(fit.naux(), aux.nao_sphe() as usize), "aux is the fit's")]
#[debug_requires(eq!(aux.natoms(), basis.natoms()), "both sets are placed on the molecule")]
#[debug_requires(eq!(a.len(), fit.nao() * fit.nao()), "a is nao × nao")]
#[debug_requires(eq!(b.len(), fit.nao() * fit.nao()), "b is nao × nao")]
#[must_use]
pub fn jk_gradient_pair(
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    a: &[f64],
    b: &[f64],
    exchange: f64,
) -> Vec<f64> {
    let (n, naux) = (fit.nao(), fit.naux());
    let c = fit.fitting_coefficients();
    let (by_a, by_b) = (pair_weighted(n, a), pair_weighted(n, b));
    let npairs = by_a.len();
    let coefficients = view(&c, naux, npairs);
    let fitted = |packed: &[f64]| to_vec((coefficients * view(packed, npairs, 1)).as_ref());
    let (fitted_a, fitted_b) = (fitted(&by_a), fitted(&by_b));
    // Γ_P over the packed pairs, one task per fitting function.
    let columns: Vec<Vec<f64>> = (0..naux)
        .into_par_iter()
        .map(|p| {
            let pairs = by_a.iter().zip(&by_b);
            let mut gamma: Vec<f64> = pairs
                .map(|(a, b)| a * fitted_b[p] + b * fitted_a[p])
                .collect();
            if exchange != 0.0 {
                let slice = aux_slice(n, naux, &c, p);
                let (a, b, slice) = (view(a, n, n), view(b, n, n), view(&slice, n, n));
                let sum = a.transpose() * slice * b + b * slice * a.transpose();
                for (g, x) in gamma
                    .iter_mut()
                    .zip(pair_weighted(n, &to_vec(sum.as_ref())))
                {
                    *g -= 0.5 * exchange * x;
                }
            }
            gamma
        })
        .collect();
    let gamma: Vec<f64> = (0..npairs * naux)
        .map(|at| columns[at % naux][at / naux])
        .collect();
    let omega = view(&gamma, naux, npairs) * coefficients.transpose() * -0.5;
    let mut out = contract_gamma(basis, aux, &atoms_of(aux), &gamma).atoms;
    add(&mut out, &metric_gradient(aux, &to_vec(omega.as_ref())));
    out
}

/// `Uᵀ V + Vᵀ U` of two tensors in the tensor's layout, in a fitted
/// integral's place in J and K of the symmetric `density`; no K at an
/// `exchange` of 0.
fn symmetric_product(
    fit: &Fit,
    density: &[f64],
    exchange: f64,
    u: &[f64],
    v: &[f64],
) -> Derivative {
    let (nao, naux) = (fit.nao(), fit.naux());
    let packed = pair_weighted(nao, density);
    let by_v = to_vec((view(v, naux, packed.len()) * view(&packed, packed.len(), 1)).as_ref());
    Derivative {
        j: coulomb(nao, &packed, u, v, &by_v),
        k: (exchange != 0.0)
            .then(|| self::exchange(nao, naux, u, &half_product(nao, naux, density, v))),
    }
}

/// `D C_P`, `nao × nao` for each `P` in turn, of the symmetric slices of
/// `c`.
fn half_product(nao: usize, naux: usize, density: &[f64], c: &[f64]) -> Vec<f64> {
    let mut half = vec![0.0; nao * nao * naux];
    let d = view(density, nao, nao);
    half.par_chunks_exact_mut(nao * nao)
        .enumerate()
        .for_each(|(p, out)| {
            let slice = aux_slice(nao, naux, c, p);
            let out = MatMut::from_column_major_slice_mut(out, nao, nao);
            let slice = view(&slice, nao, nao);
            matmul(out, Accum::Replace, d, slice, 1.0, Par::Seq);
        });
    half
}

/// `Σ_P Z_P,μν (C·D)_P + C_P,μν (Z·D)_P`, `packed` the density's
/// `pair_weighted` and `fitted` `C·D`.
fn coulomb(nao: usize, packed: &[f64], z: &[f64], c: &[f64], fitted: &[f64]) -> Vec<f64> {
    let (naux, npairs) = (fitted.len(), packed.len());
    let (c, z) = (view(c, naux, npairs), view(z, naux, npairs));
    let by_z = z * view(packed, npairs, 1);
    let j = z.transpose() * view(fitted, naux, 1) + c.transpose() * by_z;
    let mut out = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..=mu {
            let value = j[(lower_index(mu, nu), 0)];
            out[mu + nao * nu] = value;
            out[nu + nao * mu] = value;
        }
    }
    out
}

/// `X + Xᵀ`, `X = Σ_P Z_P (D C_P)`, `half` the [`half_product`]: summed by
/// [`CHUNK`]s of fitting functions, in order, as `jk`'s K.
fn exchange(n: usize, naux: usize, z: &[f64], half: &[f64]) -> Vec<f64> {
    let partials: Vec<Mat<f64>> = half
        .par_chunks(CHUNK * n * n)
        .enumerate()
        .map(|(chunk, halves)| {
            let mut x = Mat::<f64>::zeros(n, n);
            for (at, half) in halves.chunks_exact(n * n).enumerate() {
                let slice = aux_slice(n, naux, z, chunk * CHUNK + at);
                let (slice, half) = (view(&slice, n, n), view(half, n, n));
                matmul(x.as_mut(), Accum::Add, slice, half, 1.0, Par::Seq);
            }
            x
        })
        .collect();
    let mut x = Mat::<f64>::zeros(n, n);
    for partial in &partials {
        x += partial;
    }
    to_vec((&x + x.transpose()).as_ref())
}

/// The first derivative of a geometry's fit: `∂A` and `∂M` of the module
/// doc, and the fitting coefficients they meet.
pub(crate) struct FitDerivative<'a> {
    pub(crate) nao: usize,
    pub(crate) naux: usize,
    /// The fitting coefficients `C`, in the tensor's layout.
    pub(crate) c: Vec<f64>,
    basis: &'a BasisSet,
    aux: &'a BasisSet,
    /// The atom of each aux shell.
    aux_atoms: Vec<Option<usize>>,
    /// The atom of each aux function.
    function_atoms: Vec<Option<usize>>,
    /// `M¹`, `naux × naux` for x, y and z.
    metric: Vec<f64>,
}

impl<'a> FitDerivative<'a> {
    pub(crate) fn new(basis: &'a BasisSet, aux: &'a BasisSet, fit: &Fit) -> FitDerivative<'a> {
        let naux = fit.naux();
        let mut metric = vec![0.0; 3 * naux * naux];
        metric_derivative_into(aux, &mut metric);
        let aux_atoms = atoms_of(aux);
        let function_atoms = aux
            .shells()
            .iter()
            .zip(&aux_atoms)
            .flat_map(|(shell, &atom)| {
                std::iter::repeat_n(atom, shell.function_count_sphe() as usize)
            })
            .collect();
        FitDerivative {
            nao: fit.nao(),
            naux,
            c: fit.fitting_coefficients(),
            basis,
            aux,
            aux_atoms,
            function_atoms,
            metric,
        }
    }

    /// The nuclear coordinates, `3N`.
    pub(crate) fn coordinates(&self) -> usize {
        3 * self.basis.natoms() as usize
    }

    /// `∂A − factor ∂M C` by `coordinate` into `out`, in the tensor's
    /// layout: `Z` at a factor of ½.
    pub(crate) fn tensor_into(&self, coordinate: usize, factor: f64, out: &mut [f64]) {
        /// The pairs one task subtracts the metric's part from.
        const PAIRS: usize = 64;
        derivative_into(self.basis, self.aux, &self.aux_atoms, coordinate, out);
        let n = self.naux;
        let m1 = view(&self.metric[coordinate % 3 * n * n..][..n * n], n, n);
        let on = |p: usize| f64::from(self.function_atoms[p] == Some(coordinate / 3));
        let dm = Mat::from_fn(n, n, |p, q| (on(p) - on(q)) * m1[(p, q)]);
        out.par_chunks_mut(PAIRS * n)
            .zip(self.c.par_chunks(PAIRS * n))
            .for_each(|(out, c)| {
                let pairs = c.len() / n;
                let out = MatMut::from_column_major_slice_mut(out, n, pairs);
                let c = view(c, n, pairs);
                matmul(out, Accum::Add, dm.as_ref(), c, -factor, Par::Seq);
            });
    }
}
