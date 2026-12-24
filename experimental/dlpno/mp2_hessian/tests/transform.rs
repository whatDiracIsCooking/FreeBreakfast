//! The sparse transformation to first order and its adjoint's tangent
//! (#6102), on h2o_dimer and butane at the default maps with everything
//! random and seeded: `C`, `P̃`, the slabs' adjoints `w`, and all four
//! derivatives, the integrals' among them.
//!
//! - **(a)**: each output against the four-point difference, at step 1, of
//!   `transform` and of `transform_adjoint` with every argument moved at
//!   once. The slabs are trilinear in what moves, and so is each of the
//!   three adjoints, so along v each is a cubic, which four points
//!   differentiate exactly (three, exact to quadratics, would keep the
//!   cubic term). What is left is rounding: a few 1e-16 of a value the step
//!   of 2 makes some `3³` larger. [`STENCIL_BAR`], 1e-10 of the largest
//!   element; it has room for the integrals' two routes too (3e-14,
//!   `../mp2/notes/transform.md`), the stencil's being `host_scf`'s.
//! - **(b)**: `⟨w, B^v⟩ = ⟨C̄, C^v⟩ + ⟨P̃̄, P̃^v⟩ + ⟨Γ, I^v⟩`, [`PAIRING_BAR`],
//!   1e-11 relative: both sides sum the same terms in different orders, a
//!   few ulps of the product of two norms, and random vectors of N elements
//!   (3e6 at most, butane's Γ) pair to `1/√N` of that: near 1e-12 at worst.
//! - What the maps leave out is exactly zero in every output. The default
//!   maps compute every integral of these molecules, so water runs all
//!   three checks at seeded maps that cut inside shells as well.

use fb_basis::BasisSet;
use fb_core::primitives::lower_index;
use fb_dlpno_mp2::eri3::{Eri3, PackedTensor};
use fb_dlpno_mp2::pao::ao_atoms;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2::transform::{TransformMaps, transform};
use fb_dlpno_mp2_gradient::frozen::Frozen;
use fb_dlpno_mp2_gradient::transform::{TransformAdjoint, TransformInputs, transform_adjoint};
use fb_dlpno_mp2_hessian::harness::{OFFSETS, difference, load};
use fb_dlpno_mp2_hessian::transform::{
    TransformInputsTangent, transform_adjoint_tangent, transform_tangent,
};
use fb_host_scf::three_center::{pair_count, tensor_into};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const STENCIL_BAR: f64 = 1e-10;
const PAIRING_BAR: f64 = 1e-11;

fn random(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn plus(a: &[f64], h: f64, b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x + h * y).collect()
}

/// The largest error over the largest element of `want`.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let max = |x: f64, y: f64| x.max(y.abs());
    let largest = want.iter().copied().fold(0.0, max);
    assert!(largest > 0.0, "the reference is not all zero");
    let errors = got.iter().zip(want).map(|(g, w)| g - w);
    errors.fold(0.0, max) / largest
}

/// `C̄`, `P̃̄` and Γ, or their derivatives, from `f`'s buffers of zeros.
fn adjoints(at: &TransformInputs<'_>, f: impl FnOnce(&mut TransformAdjoint<'_>)) -> [Vec<f64>; 3] {
    let gamma_len = pair_count(at.eri.nao()) * at.eri.naux();
    let mut bars = [at.c.len(), at.paos.len(), gamma_len].map(|n| vec![0.0; n]);
    let [c, paos, gamma] = &mut bars;
    f(&mut TransformAdjoint { c, paos, gamma });
    bars
}

/// The slabs' values one after another.
fn values(slabs: &[fb_dlpno_mp2::transform::Slab]) -> Vec<f64> {
    slabs.iter().flat_map(|s| &s.values).copied().collect()
}

/// The three checks at `maps`.
fn check(label: &str, basis: &BasisSet, aux: &BasisSet, maps: TransformMaps<'_>, seed: u64) {
    let eri = Eri3::new(basis, aux);
    let (nao, naux) = (eri.nao(), eri.naux());
    let (n_lmo, n_pao) = (maps.lmo_to_ao.n_rows(), maps.pao_to_ao.n_rows());
    let mut integrals = vec![0.0; pair_count(nao) * naux];
    tensor_into(basis, aux, &mut integrals);

    let mut rng = XorShiftRng::seed_from_u64(seed);
    let [c, c_v] = [(); 2].map(|()| random(&mut rng, nao * n_lmo));
    let [paos, paos_v] = [(); 2].map(|()| random(&mut rng, nao * n_pao));
    let eri_v = random(&mut rng, integrals.len());
    let at = TransformInputs {
        eri: &eri,
        basis,
        aux,
        c: &c,
        paos: &paos,
        maps,
    };
    let at_v = TransformInputsTangent {
        eri: &eri_v,
        c: &c_v,
        paos: &paos_v,
    };

    let slabs_v = transform_tangent(&at, &at_v);
    let [w, w_v] = [(); 2].map(|()| -> Vec<Vec<f64>> {
        let lengths = slabs_v.iter().map(|s| s.values.len());
        lengths.map(|n| random(&mut rng, n)).collect()
    });
    let bars_v = adjoints(&at, |out| {
        transform_adjoint_tangent(&at, &at_v, &w, &w_v, out);
    });

    // (a)
    let displaced = OFFSETS.map(|offset| {
        let h = f64::from(offset);
        let tensor = plus(&integrals, h, &eri_v);
        let (c, paos) = (plus(&c, h, &c_v), plus(&paos, h, &paos_v));
        let w: Vec<Vec<f64>> = w.iter().zip(&w_v).map(|(w, w_v)| plus(w, h, w_v)).collect();
        let eri = PackedTensor::new(basis, aux, &tensor);
        let at = TransformInputs {
            eri: &eri,
            c: &c,
            paos: &paos,
            ..at
        };
        let slabs = transform(&eri, basis, aux, &c, &paos, &maps).slabs;
        for (slab, slab_v) in slabs.iter().zip(&slabs_v) {
            assert_eq!((&slab.paos, &slab.aux), (&slab_v.paos, &slab_v.aux));
        }
        let [c_bar, paos_bar, gamma] = adjoints(&at, |out| transform_adjoint(&at, &w, out));
        [values(&slabs), c_bar, paos_bar, gamma]
    });
    let [c_bar_v, paos_bar_v, gamma_v] = &bars_v;
    let outputs = [&values(&slabs_v), c_bar_v, paos_bar_v, gamma_v];
    for (which, (what, got)) in ["B", "C̄", "P̃̄", "Γ"].into_iter().zip(outputs).enumerate() {
        let four = displaced.each_ref().map(|point| point[which].clone());
        let error = relative(got, &difference(&four, 1.0));
        println!("{label}, {what}^v: {error:.1e}, bar {STENCIL_BAR:.0e}");
        assert!(error <= STENCIL_BAR, "{label}, {what}^v: {error:e}");
    }

    // (b)
    let [c_bar, paos_bar, gamma] = adjoints(&at, |out| transform_adjoint(&at, &w, out));
    let forward: f64 = w.iter().zip(&slabs_v).map(|(w, s)| dot(w, &s.values)).sum();
    let backward = dot(&c_bar, &c_v) + dot(&paos_bar, &paos_v) + dot(&gamma, &eri_v);
    let error = ((backward - forward) / forward).abs();
    println!("{label}, the pairing: {error:.1e}, bar {PAIRING_BAR:.0e}");
    assert!(error <= PAIRING_BAR, "{label}, the pairing: {error:e}");

    // What the maps leave out.
    let lmo_aux = maps.aux_to_lmo.inverse();
    let of_c = maps
        .lmo_to_ao
        .intersection(&lmo_aux.chain(maps.aux_to_ao_lmo));
    let pao_aux = maps.lmo_to_pao_ext.inverse().chain(&lmo_aux);
    let of_paos = pao_aux.chain(maps.aux_to_ao_pao);
    let mut cut = 0;
    let mut left_out = |what: &str, reached: bool, x: f64| {
        assert!(reached || x == 0.0, "{label}: {what} holds {x:e}");
        cut += usize::from(!reached);
    };
    for (what, bar, reached) in [("C̄^v", c_bar_v, of_c), ("P̃̄^v", paos_bar_v, of_paos)] {
        for (column, values) in bar.chunks_exact(nao).enumerate() {
            let row = reached.row(column);
            for (ao, &x) in values.iter().enumerate() {
                left_out(what, row.contains(&ao), x);
            }
        }
    }
    for k in 0..naux {
        let (k_mu, k_nu) = (maps.aux_to_ao_lmo.row(k), maps.aux_to_ao_pao.row(k));
        let holds = |mu: usize, nu: usize| k_mu.contains(&mu) && k_nu.contains(&nu);
        for mu in 0..nao {
            for nu in 0..=mu {
                let x = gamma_v[lower_index(mu, nu) * naux + k];
                left_out("Γ^v", holds(mu, nu) || holds(nu, mu), x);
            }
        }
    }
    println!("{label}: {cut} elements left out, each exactly zero");
}

fn at_the_defaults(name: &str, seed: u64) {
    let molecule = load(name).unwrap();
    let frozen = Frozen::capture(&molecule, &Thresholds::default()).unwrap();
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    check(name, &basis, &aux, frozen.transform_maps(), seed);
}

#[test]
fn water_dimer_at_the_default_maps() {
    at_the_defaults("h2o_dimer", 6102);
}

#[test]
fn butane_at_the_default_maps() {
    at_the_defaults("butane", 6103);
}

/// Seeded maps: each aux-side row drawn per aux atom, the AO lists of single
/// functions, so that shells are cut inside, and `L(K→ν)` widened to the
/// `L(μ̃→ν)` it serves, as `transform` requires.
#[test]
fn water_at_seeded_cut_maps() {
    let molecule = load("h2o").unwrap();
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    let (nao, n_lmo) = (basis.nao_sphe() as usize, 4);
    let (natoms, aux_atom) = (basis.natoms() as usize, ao_atoms(&aux));
    for seed in 0..4 {
        let mut rng = XorShiftRng::seed_from_u64(seed);
        let mut lists = |rows: usize, cols: usize, p: f64| -> Vec<Vec<usize>> {
            (0..rows)
                .map(|_| (0..cols).filter(|_| rng.random_bool(p)).collect())
                .collect()
        };
        let per_aux = |atoms: Vec<Vec<usize>>, cols: usize| {
            let rows: Vec<&Vec<usize>> = aux_atom.iter().map(|&a| &atoms[a]).collect();
            SparseMap::from_lists(cols, &rows)
        };
        let aux_to_ao_lmo = per_aux(lists(natoms, nao, 0.6), nao);
        let aux_to_ao_pao = per_aux(lists(natoms, nao, 0.3), nao);
        let aux_to_lmo = per_aux(lists(natoms, n_lmo, 0.6), n_lmo);
        let lmo_to_ao = SparseMap::from_lists(nao, &lists(n_lmo, nao, 0.6));
        // Sparse enough that the union over a shell's PAOs stays partial.
        let pao_to_ao = SparseMap::from_lists(nao, &lists(nao, nao, 0.5 / nao as f64));
        let lmo_to_pao_ext = SparseMap::from_lists(nao, &lists(n_lmo, nao, 0.5));
        let served = aux_to_lmo.chain(&lmo_to_pao_ext).chain(&pao_to_ao);
        let maps = TransformMaps {
            aux_to_ao_lmo: &aux_to_ao_lmo,
            aux_to_ao_pao: &aux_to_ao_pao.union(&served),
            aux_to_lmo: &aux_to_lmo,
            lmo_to_ao: &lmo_to_ao,
            pao_to_ao: &pao_to_ao,
            lmo_to_pao_ext: &lmo_to_pao_ext,
        };
        check(&format!("h2o, cut {seed}"), &basis, &aux, maps, 100 + seed);
    }
}
