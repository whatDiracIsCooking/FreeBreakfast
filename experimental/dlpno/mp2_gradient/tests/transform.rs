//! The sparse transformation's adjoint (#5758) against the forward, on
//! `../mp2/tests/transform.rs`'s molecules, H2O and butane, with seeded
//! random coefficients, slab adjoints `w`, directions and maps.
//!
//! The forward is linear in `C`, in `P̃` and in the integrals, so nothing is
//! truncated: `⟨X̄, v⟩` against `⟨w, transform(X + v) − transform(X)⟩` for
//! the two coefficients, and `Σ Γ_{μν,K} (μν|K)`, the integrals from
//! `host_scf`'s packed tensor, against `⟨w, transform⟩`.
//!
//! The bar, **1e-10 relative** to the inner product: the two sides sum the
//! same terms in different orders, so they differ by rounding, a few ulps of
//! the product of the two vectors' norms. Random vectors of N elements have
//! an inner product near `1/√N` of that, and N is at most 3e6 (butane's Γ):
//! about 1e-12 at worst. `v` is dense, so an adjoint with anything where
//! the maps cut the forward fails it too; that those elements are exactly
//! zero is asserted beside it.

use std::time::Instant;

use fb_basis::BasisSet;
use fb_core::primitives::lower_index;
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::pao::ao_atoms;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::transform::{TransformMaps, Transformed, transform};
use fb_dlpno_mp2_gradient::transform::{TransformAdjoint, TransformInputs, transform_adjoint};
use fb_host_scf::three_center::{pair_count, tensor_into};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-10;

fn random(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn plus(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// One molecule's integrals and sets, with seeded `C` and `P̃` in [-1, 1].
struct Case {
    eri: Eri3,
    basis: BasisSet,
    aux: BasisSet,
    n_lmo: usize,
    c: Vec<f64>,
    paos: Vec<f64>,
}

impl Case {
    fn new(name: &str, rng: &mut XorShiftRng) -> Case {
        let test = molecules::load(name).unwrap();
        let (basis, aux) = (test.basis().unwrap(), test.aux_basis().unwrap());
        let eri = Eri3::new(&basis, &aux);
        let (nao, n_lmo) = (eri.nao(), test.golden().unwrap().n_valence());
        Case {
            eri,
            basis,
            aux,
            n_lmo,
            c: random(rng, nao * n_lmo),
            paos: random(rng, nao * nao),
        }
    }

    fn forward(&self, c: &[f64], paos: &[f64], maps: &Maps) -> Transformed {
        transform(&self.eri, &self.basis, &self.aux, c, paos, &maps.view())
    }

    fn inputs<'a>(&'a self, maps: &'a Maps) -> TransformInputs<'a> {
        TransformInputs {
            eri: &self.eri,
            basis: &self.basis,
            aux: &self.aux,
            c: &self.c,
            paos: &self.paos,
            maps: maps.view(),
        }
    }

    /// `C̄`, `P̃̄` and Γ, each filled with `start` before the call.
    fn adjoint(&self, maps: &Maps, w: &[Vec<f64>], start: f64) -> [Vec<f64>; 3] {
        let gamma_len = pair_count(self.eri.nao()) * self.eri.naux();
        let mut bars = [self.c.len(), self.paos.len(), gamma_len].map(|n| vec![start; n]);
        let [c, paos, gamma] = &mut bars;
        transform_adjoint(
            &self.inputs(maps),
            w,
            &mut TransformAdjoint { c, paos, gamma },
        );
        bars
    }
}

/// The six maps, owned.
struct Maps {
    k_mu: SparseMap,
    k_nu: SparseMap,
    k_i: SparseMap,
    i_mu: SparseMap,
    pao_nu: SparseMap,
    i_pao: SparseMap,
}

impl Maps {
    fn view(&self) -> TransformMaps<'_> {
        TransformMaps {
            aux_to_ao_lmo: &self.k_mu,
            aux_to_ao_pao: &self.k_nu,
            aux_to_lmo: &self.k_i,
            lmo_to_ao: &self.i_mu,
            pao_to_ao: &self.pao_nu,
            lmo_to_pao_ext: &self.i_pao,
        }
    }

    fn full(case: &Case) -> Maps {
        let (nao, naux, n_lmo) = (case.eri.nao(), case.eri.naux(), case.n_lmo);
        let full = |rows: usize, cols: usize| {
            let row: Vec<usize> = (0..cols).collect();
            SparseMap::from_lists(cols, &vec![row; rows])
        };
        Maps {
            k_mu: full(naux, nao),
            k_nu: full(naux, nao),
            k_i: full(naux, n_lmo),
            i_mu: full(n_lmo, nao),
            pao_nu: full(nao, nao),
            i_pao: full(n_lmo, nao),
        }
    }

    /// Seeded maps: each aux-side row drawn per aux atom, `L(K→μ)` and
    /// `L(K→ν)` of single functions, so that shells are cut inside, and
    /// `L(K→ν)` widened to hold every `L(μ̃→ν)` it serves, which
    /// `transform` requires. A row may be empty: such a shell, or such an
    /// LMO, contributes nothing.
    fn random(case: &Case, rng: &mut XorShiftRng) -> Maps {
        let (nao, naux, n_lmo) = (case.eri.nao(), case.eri.naux(), case.n_lmo);
        let natoms = case.basis.natoms() as usize;
        let mut lists = |rows: usize, cols: usize, p: f64| -> Vec<Vec<usize>> {
            (0..rows)
                .map(|_| (0..cols).filter(|_| rng.random_bool(p)).collect())
                .collect()
        };
        let aux_atom = ao_atoms(&case.aux);
        let per_aux = |atoms: Vec<Vec<usize>>, cols: usize| {
            let rows: Vec<&Vec<usize>> = (0..naux).map(|k| &atoms[aux_atom[k]]).collect();
            SparseMap::from_lists(cols, &rows)
        };
        let k_mu = per_aux(lists(natoms, nao, 0.6), nao);
        let k_nu = per_aux(lists(natoms, nao, 0.3), nao);
        let k_i = per_aux(lists(natoms, n_lmo, 0.5), n_lmo);
        let i_mu = SparseMap::from_lists(nao, &lists(n_lmo, nao, 0.6));
        // Sparse enough that the union over a shell's PAOs stays partial.
        let pao_nu = SparseMap::from_lists(nao, &lists(nao, nao, 0.5 / nao as f64));
        let i_pao = SparseMap::from_lists(nao, &lists(n_lmo, nao, 0.5));
        let k_nu = k_nu.union(&k_i.chain(&i_pao).chain(&pao_nu));
        Maps {
            k_mu,
            k_nu,
            k_i,
            i_mu,
            pao_nu,
            i_pao,
        }
    }
}

/// Seeded slab adjoints, in `slabs`' own shapes.
fn weights(slabs: &Transformed, rng: &mut XorShiftRng) -> Vec<Vec<f64>> {
    let len = |s: &fb_dlpno_mp2::transform::Slab| s.values.len();
    slabs.slabs.iter().map(|s| random(rng, len(s))).collect()
}

fn against(w: &[Vec<f64>], slabs: &Transformed) -> f64 {
    w.iter()
        .zip(&slabs.slabs)
        .map(|(w, s)| dot(w, &s.values))
        .sum()
}

/// The three identities at `maps`, printed and held to [`BAR`].
fn check(label: &str, case: &Case, tensor: &[f64], maps: &Maps, rng: &mut XorShiftRng) {
    let at = case.forward(&case.c, &case.paos, maps);
    let w = weights(&at, rng);
    let [c_bar, paos_bar, gamma] = case.adjoint(maps, &w, 0.0);
    let base = against(&w, &at);
    let relative = |got: f64, want: f64| {
        assert!(want != 0.0, "{label}: the inner product is not empty");
        ((got - want) / want).abs()
    };
    // ⟨w, J v⟩ slab by slab, before the sum.
    let difference = |moved: Transformed| -> f64 {
        let slabs = w.iter().zip(moved.slabs.iter().zip(&at.slabs));
        slabs
            .map(|(w, (m, s))| {
                let d: Vec<f64> = m.values.iter().zip(&s.values).map(|(m, s)| m - s).collect();
                dot(w, &d)
            })
            .sum()
    };

    let v = random(rng, case.c.len());
    let moved = case.forward(&plus(&case.c, &v), &case.paos, maps);
    let of_c = relative(dot(&c_bar, &v), difference(moved));
    let v = random(rng, case.paos.len());
    let moved = case.forward(&case.c, &plus(&case.paos, &v), maps);
    let of_paos = relative(dot(&paos_bar, &v), difference(moved));
    let of_gamma = relative(dot(&gamma, tensor), base);
    println!(
        "{label}: C {of_c:.1e}, PAO {of_paos:.1e}, Γ {of_gamma:.1e}, bar {BAR:.0e}; integrals {:.3} of dense",
        at.fraction()
    );
    for (what, error) in [("C", of_c), ("PAO", of_paos), ("Γ", of_gamma)] {
        assert!(error <= BAR, "{label}, {what}: {error:e}");
    }

    // What the maps leave out is exactly zero.
    let nao = case.eri.nao();
    let lmo_aux = maps.k_i.inverse();
    let of_c = maps.i_mu.intersection(&lmo_aux.chain(&maps.k_mu));
    let of_paos = maps.i_pao.inverse().chain(&lmo_aux).chain(&maps.k_nu);
    for (what, bar, reached) in [("C̄", &c_bar, of_c), ("P̃̄", &paos_bar, of_paos)] {
        for (column, values) in bar.chunks_exact(nao).enumerate() {
            for (ao, &x) in values.iter().enumerate() {
                let reached = reached.row(column).contains(&ao);
                assert!(
                    reached || x == 0.0,
                    "{label}: {what}({ao}, {column}) = {x:e}"
                );
            }
        }
    }
    let naux = case.eri.naux();
    for mu in 0..nao {
        for nu in 0..=mu {
            let row = &gamma[lower_index(mu, nu) * naux..][..naux];
            for (k, &x) in row.iter().enumerate() {
                let (k_mu, k_nu) = (maps.k_mu.row(k), maps.k_nu.row(k));
                let reached = k_mu.contains(&mu) && k_nu.contains(&nu)
                    || k_mu.contains(&nu) && k_nu.contains(&mu);
                assert!(reached || x == 0.0, "{label}: Γ({mu}, {nu}, {k}) = {x:e}");
            }
        }
    }
}

fn molecule(name: &str, seed: u64, draws: usize) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let case = Case::new(name, &mut rng);
    let mut tensor = vec![0.0; pair_count(case.eri.nao()) * case.eri.naux()];
    tensor_into(&case.basis, &case.aux, &mut tensor);
    check(
        &format!("{name}, full"),
        &case,
        &tensor,
        &Maps::full(&case),
        &mut rng,
    );
    for draw in 0..draws {
        let maps = Maps::random(&case, &mut rng);
        check(
            &format!("{name}, draw {draw}"),
            &case,
            &tensor,
            &maps,
            &mut rng,
        );
    }
}

#[test]
fn water_adjoint_is_the_forwards_transpose() {
    molecule("h2o", 5758, 8);
}

#[test]
fn butane_adjoint_is_the_forwards_transpose() {
    molecule("butane", 5759, 2);
}

/// Each target is added to, not overwritten, and no bit depends on the
/// thread count.
#[test]
fn the_adjoint_accumulates_and_ignores_the_thread_count() {
    let mut rng = XorShiftRng::seed_from_u64(5760);
    let case = Case::new("h2o", &mut rng);
    let maps = Maps::random(&case, &mut rng);
    let w = weights(&case.forward(&case.c, &case.paos, &maps), &mut rng);
    let on = |threads: usize, start: f64| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let pool = pool.build().unwrap();
        pool.install(|| case.adjoint(&maps, &w, start))
    };
    let from_zero = on(1, 0.0);
    assert_eq!(from_zero, on(3, 0.0));
    for (zero, one) in from_zero.iter().zip(on(2, 1.0)) {
        for (z, o) in zero.iter().zip(one) {
            assert!(
                (o - z - 1.0).abs() <= 1e-13 * (1.0 + z.abs()),
                "{o} from 1, {z} from 0"
            );
        }
    }
}

#[test]
#[ignore = "timing, reported not gated: run by hand with --ignored --nocapture"]
fn full_maps_timing() {
    for name in ["butane", "octane"] {
        let mut rng = XorShiftRng::seed_from_u64(5761);
        let case = Case::new(name, &mut rng);
        let maps = Maps::full(&case);
        let start = Instant::now();
        let slabs = case.forward(&case.c, &case.paos, &maps);
        let forward = start.elapsed().as_secs_f64();
        let w: Vec<Vec<f64>> = slabs.slabs.into_iter().map(|s| s.values).collect();
        let start = Instant::now();
        let [_, _, gamma] = case.adjoint(&maps, &w, 0.0);
        println!(
            "{name}, full maps: {} AOs, {} aux, {} LMOs: forward {forward:.1} s, adjoint {:.1} s on {} threads; Γ {:.0} MB",
            case.eri.nao(),
            case.eri.naux(),
            case.n_lmo,
            start.elapsed().as_secs_f64(),
            rayon::current_num_threads(),
            gamma.len() as f64 * 8e-6
        );
    }
}
