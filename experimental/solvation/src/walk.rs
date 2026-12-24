//! The surface potentials of a block of densities, and the Fock terms of a
//! block of charge vectors, in one pass over `(μν|P)` with the tensor never
//! whole (#5908): host_scf's `tensor_into` over `batch` points at a time,
//! contracted with every vector of the block and overwritten. A pass holds
//! `8 batch nao (nao + 1)/2` bytes and generates every integral once,
//! whatever the block's size.
//!
//! A term `F[D]` takes two passes: the charges need the potential at every
//! point before the first of them is known.

use contracts::debug_requires;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use fb_basis::BasisSet;
use fb_core::primitives::lower_index;
use fb_core::{eq, lt};
use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::three_center::{pair_count, tensor_into};

/// The electrons' potential on the surface of each of `densities`
/// (column-major `nao × nao`), `−Σ_μν (μν|P) D_μν`: `esp::electronic`'s,
/// `aux` the surface's `esp::aux_set`.
#[debug_requires(lt!(0, batch), "a batch holds a point")]
#[debug_requires(eq!(aux.nao_sphe() as usize, aux.shells().len()), "aux is all s")]
#[debug_requires(
    densities.iter().all(|d| d.len() == (basis.nao_sphe() as usize).pow(2)),
    "each D is nao × nao"
)]
#[must_use]
pub fn potentials(
    basis: &BasisSet,
    aux: &BasisSet,
    densities: &[&[f64]],
    batch: usize,
) -> Vec<Vec<f64>> {
    let (npairs, k) = (pair_count(basis.nao_sphe() as usize), densities.len());
    let packed: Vec<f64> = densities.iter().flat_map(|d| pack(basis, d)).collect();
    let packed = MatRef::from_column_major_slice(&packed, npairs, k);
    let mut out = vec![Vec::with_capacity(aux.shells().len()); k];
    each_batch(basis, aux, batch, |_, tensor| {
        let v = tensor * packed;
        for (out, v) in out.iter_mut().zip(v.col_iter()) {
            out.extend(v.iter());
        }
    });
    out
}

/// The Fock term of each of `charges` (one value per surface point),
/// `−Σ_P (μν|P) q_P`, column-major `nao × nao`: `esp::fock`'s.
#[debug_requires(lt!(0, batch), "a batch holds a point")]
#[debug_requires(eq!(aux.nao_sphe() as usize, aux.shells().len()), "aux is all s")]
#[debug_requires(
    charges.iter().all(|q| q.len() == aux.shells().len()),
    "one charge per surface point"
)]
#[must_use]
pub fn focks(basis: &BasisSet, aux: &BasisSet, charges: &[&[f64]], batch: usize) -> Vec<Vec<f64>> {
    let nao = basis.nao_sphe() as usize;
    let (npairs, k) = (pair_count(nao), charges.len());
    let mut packed = vec![0.0; npairs * k];
    each_batch(basis, aux, batch, |first, tensor| {
        let q: Vec<f64> = charges
            .iter()
            .flat_map(|q| &q[first..first + tensor.nrows()])
            .copied()
            .collect();
        matmul(
            MatMut::from_column_major_slice_mut(&mut packed, npairs, k),
            Accum::Add,
            tensor.transpose(),
            MatRef::from_column_major_slice(&q, tensor.nrows(), k),
            -1.0,
            Par::Seq,
        );
    });
    packed
        .chunks_exact(npairs)
        .map(|f| unpack_lower(nao, f))
        .collect()
}

/// `work(first, tensor)` for each run of `batch` points in order, `first`
/// its first point and `tensor` its `(P|μν)`, `points × npairs`.
fn each_batch(
    basis: &BasisSet,
    aux: &BasisSet,
    batch: usize,
    mut work: impl FnMut(usize, MatRef<'_, f64>),
) {
    let npairs = pair_count(basis.nao_sphe() as usize);
    let mut tensor = vec![0.0; npairs * batch.min(aux.shells().len())];
    for (index, points) in aux.shells().chunks(batch).enumerate() {
        let tensor = &mut tensor[..npairs * points.len()];
        tensor_into(basis, &BasisSet::new(points.to_vec()), tensor);
        work(
            index * batch,
            MatRef::from_column_major_slice(tensor, points.len(), npairs),
        );
    }
}

/// `−D` over the pairs `ν <= μ`, `(μν)` and `(νμ)` as one: what a
/// potential contracts the integrals with.
pub(crate) fn pack(basis: &BasisSet, d: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let mut packed = vec![0.0; pair_count(n)];
    for mu in 0..n {
        for nu in 0..mu {
            packed[lower_index(mu, nu)] = -(d[mu + n * nu] + d[nu + n * mu]);
        }
        packed[lower_index(mu, mu)] = -d[mu + n * mu];
    }
    packed
}
