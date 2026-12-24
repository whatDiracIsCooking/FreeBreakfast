//! `transform_vv`'s adjoint (#6204) against the forward, `transform_like`, on
//! h2o_dimer, at three sets of maps: the default thresholds', which cut
//! nothing there; the looser ones' of `../ccsd/tests/transform_vv.rs` over the
//! diagonal pairs alone, which cut every map but the PAOs' AOs; and those with
//! that one cut too. The coefficients, the integrals (a stored tensor in
//! their place), the sets' adjoint `w` and every direction are seeded.
//!
//! The sets are quadratic in the coefficients and linear in the integrals, so
//! the stencil is exact and the bar is `common::BAR`, 1e-10: a value is a sum
//! of 1e6 products at most, whose rounding, at random signs, is 1e3 u = 1e-13
//! of their size, over a step of 1/8.
//!
//! With every map full the adjoint is the dense formula, over the whole AO
//! block of each aux function: [`DENSE_BAR`], 1e-12 of each output's largest
//! element, rounding of the same terms summed in another order.

mod common;

use common::{check, dot, max_abs, random, rng};
use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::linalg::{matmul, unpack_lower};
use fb_dlpno_ccsd::transform_vv::{LikeMaps, LikePairs, PairIntegrals, transform_like};
use fb_dlpno_ccsd_gradient::transform_vv::{LikeInputs, transform_like_adjoint};
use fb_dlpno_mp2::domains::Domains;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::eri3::{BlockSource, PackedTensor};
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::pao::ao_atoms;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::transform::TransformAdjoint;
use fb_host_scf::three_center::pair_count;
use rand::RngExt;
use rand_xorshift::XorShiftRng;

const DENSE_BAR: f64 = 1e-12;

/// A molecule's sets, with seeded coefficients and integrals.
struct Case {
    orbitals: Orbitals,
    c: Vec<f64>,
    paos: Vec<f64>,
    /// `(μν|K)` in `Γ`'s layout.
    tensor: Vec<f64>,
}

impl Case {
    fn new(name: &str, rng: &mut XorShiftRng) -> Case {
        let orbitals = energy::orbitals(&molecules::load(name).unwrap()).unwrap();
        let (nao, naux) = (orbitals.nao(), orbitals.aux.nao_sphe() as usize);
        Case {
            c: random(rng, nao * orbitals.n_lmo(), 1.0),
            paos: random(rng, nao * nao, 1.0),
            tensor: random(rng, pair_count(nao) * naux, 1.0),
            orbitals,
        }
    }

    fn forward(
        &self,
        c: &[f64],
        paos: &[f64],
        tensor: &[f64],
        maps: &LikeMaps<'_>,
    ) -> PairIntegrals {
        let (basis, aux) = (&self.orbitals.basis, &self.orbitals.aux);
        let eri = PackedTensor::new(basis, aux, tensor);
        transform_like(&eri, basis, aux, c, paos, maps)
    }

    /// `P̃̄`, `C̄` and Γ, each filled with `start` before the call.
    fn adjoint(&self, maps: &LikeMaps<'_>, w: &PairIntegrals, start: f64) -> [Vec<f64>; 3] {
        let (basis, aux) = (&self.orbitals.basis, &self.orbitals.aux);
        let eri = PackedTensor::new(basis, aux, &self.tensor);
        let at = LikeInputs {
            eri: &eri as &dyn BlockSource,
            basis,
            aux,
            c: &self.c,
            paos: &self.paos,
            maps: *maps,
        };
        let mut bars = [&self.paos, &self.c, &self.tensor].map(|x| vec![start; x.len()]);
        let [paos, c, gamma] = &mut bars;
        transform_like_adjoint(&at, w, &mut TransformAdjoint { c, paos, gamma });
        bars
    }
}

/// Seeded adjoints of both sets, in their own packed layout.
fn weights(rng: &mut XorShiftRng, sets: &PairIntegrals) -> PairIntegrals {
    let mut out = sets.clone();
    for shell in out.pao.shells.iter_mut().chain(&mut out.lmo.shells) {
        shell.values = random(rng, shell.values.len(), 1.0);
    }
    out
}

fn against(w: &PairIntegrals, sets: &PairIntegrals) -> f64 {
    let of = |w: &LikePairs, x: &LikePairs| -> f64 {
        let shells = w.shells.iter().zip(&x.shells);
        shells.map(|(w, x)| dot(&w.values, &x.values)).sum()
    };
    of(&w.pao, &sets.pao) + of(&w.lmo, &sets.lmo)
}

/// Each output against the stencil, and zero where the maps cut.
fn check_maps(label: &str, case: &Case, maps: &LikeMaps<'_>, rng: &mut XorShiftRng) {
    let w = weights(rng, &case.forward(&case.c, &case.paos, &case.tensor, maps));
    let [paos_bar, c_bar, gamma] = case.adjoint(maps, &w, 0.0);
    let value =
        |c: &[f64], paos: &[f64], tensor: &[f64]| against(&w, &case.forward(c, paos, tensor, maps));
    let v = random(rng, case.paos.len(), 1.0);
    let of_paos = check(&format!("{label}, P̃"), &case.paos, &v, &paos_bar, |paos| {
        value(&case.c, paos, &case.tensor)
    });
    let v = random(rng, case.c.len(), 1.0);
    let of_c = check(&format!("{label}, C"), &case.c, &v, &c_bar, |c| {
        value(c, &case.paos, &case.tensor)
    });
    let v = random(rng, case.tensor.len(), 1.0);
    let of_gamma = check(&format!("{label}, Γ"), &case.tensor, &v, &gamma, |tensor| {
        value(&case.c, &case.paos, tensor)
    });
    println!("all: {label}: P̃ {of_paos:.1e}, C {of_c:.1e}, Γ {of_gamma:.1e}");

    let nao = case.orbitals.nao();
    let reached_c = maps
        .lmo_ao
        .intersection(&maps.aux_lmo.inverse().chain(maps.aux_lmo_ao));
    let reached_p = maps.aux_pao.inverse().chain(maps.aux_pao_ao);
    for (bar, reached) in [(&c_bar, reached_c), (&paos_bar, reached_p)] {
        for (m, column) in bar.chunks_exact(nao).enumerate() {
            for (mu, &x) in column.iter().enumerate() {
                assert!(
                    x == 0.0 || reached.row(m).contains(&mu),
                    "{label}: ({mu}, {m})"
                );
            }
        }
    }
    let naux = maps.aux_pao.n_rows();
    for mu in 0..nao {
        for nu in 0..=mu {
            for (k, &x) in gamma[lower_index(mu, nu) * naux..][..naux]
                .iter()
                .enumerate()
            {
                let both = |map: &SparseMap| [mu, nu].iter().all(|ao| map.row(k).contains(ao));
                assert!(
                    x == 0.0 || both(maps.aux_pao_ao) || both(maps.aux_lmo_ao),
                    "{label}: Γ({mu}, {nu}, {k})"
                );
            }
        }
    }
}

/// `../ccsd/tests/transform_vv.rs`'s looser cutoffs, over the diagonal pairs.
fn loose(orbitals: &Orbitals) -> Domains {
    let thresholds = Thresholds {
        t_cut_do: 0.15,
        t_cut_mkn: 0.05,
        t_cut_c: 0.1,
        ..Thresholds::default()
    };
    let n = orbitals.n_lmo();
    let diagonal = SparseMap::from_lists(n, &(0..n).map(|i| [i]).collect::<Vec<_>>());
    energy::domains(orbitals, &diagonal, &thresholds)
}

/// Every map at the default thresholds, or at none.
fn maps(orbitals: &Orbitals, thresholds: &Thresholds) -> Domains {
    let pairs = energy::pairs(orbitals, thresholds).unwrap().map;
    energy::domains(orbitals, &pairs, thresholds)
}

/// At the defaults, where h2o_dimer's maps cut nothing; at the
/// looser cutoffs; and at those with a seeded third of the AOs taken out of
/// each `L(K→ν)`, which the PAOs' tails keep whole at any of the thresholds on
/// so small a molecule.
#[test]
fn each_output_is_the_stencils() {
    let rng = &mut rng(6204);
    let case = Case::new("h2o_dimer", rng);
    let o = &case.orbitals;
    let kept = |map: &SparseMap| map.nnz() as f64 / (map.n_rows() * map.n_cols()) as f64;
    let of_all = |maps: &LikeMaps<'_>| {
        let pao = [maps.aux_pao, maps.aux_pao_ao];
        (
            pao.map(kept),
            [maps.aux_lmo, maps.aux_lmo_ao, maps.lmo_ao].map(kept),
        )
    };
    let whole = maps(o, &Thresholds::default());
    let whole = LikeMaps::from(&whole);
    println!("defaults, kept: {:?}", of_all(&whole));
    check_maps("defaults", &case, &whole, rng);

    let cut = loose(o);
    let cut = LikeMaps::from(&cut);
    let (pao, lmo) = of_all(&cut);
    println!("loose, kept: {:?}", (pao, lmo));
    assert!(pao[0] < 1.0 && lmo.iter().all(|&x| x < 1.0), "maps are cut");
    check_maps("loose", &case, &cut, rng);

    // A row for each aux atom: every function of a shell has the same.
    let atoms = ao_atoms(&o.aux);
    let natoms = o.basis.natoms() as usize;
    let rows: Vec<Vec<usize>> = (0..natoms)
        .map(|_| {
            (0..o.nao())
                .filter(|_| rng.random_bool(2.0 / 3.0))
                .collect()
        })
        .collect();
    let rows: Vec<&Vec<usize>> = atoms.iter().map(|&atom| &rows[atom]).collect();
    let thinned = cut
        .aux_pao_ao
        .intersection(&SparseMap::from_lists(o.nao(), &rows));
    let cut = LikeMaps {
        aux_pao_ao: &thinned,
        ..cut
    };
    println!("thinned, kept: {:?}", of_all(&cut));
    assert!(kept(&thinned) < 1.0);
    check_maps("thinned", &case, &cut, rng);
}

/// `P̃̄ = 2 Σ_K I_K P̃ X̄^K`, `C̄` the same and `Γ_K = P̃ X̄^K P̃ᵀ + C X̄^K Cᵀ`, an aux
/// function at a time over every AO.
#[test]
fn full_maps_give_the_dense_formula() {
    let rng = &mut rng(62040);
    let case = Case::new("h2o_dimer", rng);
    let maps = maps(&case.orbitals, &Thresholds::zero());
    let maps = LikeMaps::from(&maps);
    let w = weights(rng, &case.forward(&case.c, &case.paos, &case.tensor, &maps));
    let got = case.adjoint(&maps, &w, 0.0);
    let (nao, naux) = (case.orbitals.nao(), maps.aux_pao.n_rows());
    let mut want = got.each_ref().map(|x| vec![0.0; x.len()]);
    let [paos_bar, c_bar, gamma] = &mut want;
    for k in 0..naux {
        let packed: Vec<f64> = case.tensor[k..].iter().step_by(naux).copied().collect();
        let ao = unpack_lower(nao, &packed);
        for (set, c, bar) in [
            (&w.pao, &case.paos, &mut *paos_bar),
            (&w.lmo, &case.c, &mut *c_bar),
        ] {
            let m = c.len() / nao;
            assert_eq!(set.members(k).len(), m, "nothing is cut");
            // Read as a set, both orders hold the packed element: halve it.
            let all: Vec<usize> = (0..m).collect();
            let mut x = set.block(&all, &[k]);
            for (at, x) in x.iter_mut().enumerate() {
                *x *= if at % (m + 1) == 0 { 1.0 } else { 0.5 };
            }
            let cx = matmul(c, (nao, m), false, &x, (m, m), false);
            let of_c = matmul(&ao, (nao, nao), false, &cx, (nao, m), false);
            bar.iter_mut().zip(of_c).for_each(|(x, y)| *x += 2.0 * y);
            let g = matmul(&cx, (nao, m), false, c, (nao, m), true);
            for mu in 0..nao {
                for nu in 0..=mu {
                    let both = g[mu + nao * nu] + g[nu + nao * mu];
                    let one = if mu == nu { 0.5 } else { 1.0 };
                    gamma[lower_index(mu, nu) * naux + k] += one * both;
                }
            }
        }
    }
    for (what, (got, want)) in ["P̃̄", "C̄", "Γ"].iter().zip(got.iter().zip(&want)) {
        let gaps = got.iter().zip(want).map(|(x, y)| (x - y).abs());
        let error = gaps.fold(0.0, f64::max) / max_abs(want);
        println!("all: dense, {what} {error:.1e}");
        assert!(error <= DENSE_BAR, "{what}: {error:e}");
    }
}

/// Each target is added to, so one Γ serves all three transformations, and no
/// bit depends on the thread count.
#[test]
fn the_adjoint_accumulates_and_ignores_the_thread_count() {
    let rng = &mut rng(62041);
    let case = Case::new("h2o", rng);
    let maps = loose(&case.orbitals);
    let maps = LikeMaps::from(&maps);
    let w = weights(rng, &case.forward(&case.c, &case.paos, &case.tensor, &maps));
    let on = |threads: usize, start: f64| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build()
            .unwrap()
            .install(|| case.adjoint(&maps, &w, start))
    };
    let from_zero = on(1, 0.0);
    assert_eq!(from_zero, on(3, 0.0));
    for (zero, one) in from_zero.iter().flatten().zip(on(2, 1.0).iter().flatten()) {
        assert!((one - zero - 1.0).abs() <= 1e-13 * (1.0 + zero.abs()));
    }
}
