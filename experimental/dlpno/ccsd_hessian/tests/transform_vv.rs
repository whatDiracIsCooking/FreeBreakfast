//! The two like-index transformations to first order and their adjoint's
//! tangent (#6580), on h2o_dimer at the three sets of maps of
//! `../../ccsd_gradient/tests/transform_vv.rs`: the defaults', which cut
//! nothing there; looser ones over the diagonal pairs alone, which cut every
//! map but the PAOs' AOs; and those with that one cut too. `C`, `P̃`, the
//! integrals (a stored tensor in their place), the sets' adjoint and all four
//! derivatives are seeded, and symmetric nowhere.
//!
//! - **The stencil**: `transform_like` and `transform_like_adjoint` moved in
//!   each argument alone and in all together. Along v each output is a cubic
//!   at most, which the four-point difference at step 1 takes exactly, so what
//!   is left is rounding: [`STENCIL_BAR`], 1e-10 of the largest element.
//! - **The size of `C^v`**: the tangent is linear in the derivatives to
//!   [`LINEAR_BAR`] when they are scaled by 1e-7 and by 1e7, so no digit is
//!   lost to a step that does not fit them.
//! - What the maps leave out is exactly zero in every output.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;

use common::{max_abs, random, rng};
use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::transform_vv::{LikeMaps, PairIntegrals, transform_like};
use fb_dlpno_ccsd_gradient::transform_vv::{LikeInputs, transform_like_adjoint};
use fb_dlpno_ccsd_hessian::transform_vv::{transform_like_adjoint_tangent, transform_like_tangent};
use fb_dlpno_mp2::domains::Domains;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::eri3::{BlockSource, PackedTensor};
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::pao::ao_atoms;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::transform::TransformAdjoint;
use fb_dlpno_mp2_hessian::harness::{OFFSETS, difference};
use fb_dlpno_mp2_hessian::transform::TransformInputsTangent;
use fb_host_scf::three_center::pair_count;
use rand::RngExt;
use rand_xorshift::XorShiftRng;

const STENCIL_BAR: f64 = 1e-10;
/// A few roundings of the sums of 48² products behind an element.
const LINEAR_BAR: f64 = 1e-13;

/// Everything that moves, or its derivative: I, C, `P̃` and `X̄`, the last
/// both sets' values one after another.
#[derive(Clone)]
struct Arguments([Vec<f64>; 4]);

const NAMES: [&str; 4] = ["I", "C", "P̃", "X̄"];
const OUTPUTS: [&str; 4] = ["J", "C̄", "P̃̄", "Γ"];

impl Arguments {
    fn random(rng: &mut XorShiftRng, sizes: [usize; 4]) -> Arguments {
        Arguments(sizes.map(|n| random(rng, n, 1.0)))
    }

    /// `self + h v`.
    fn moved(&self, h: f64, v: &Arguments) -> Arguments {
        let mut out = self.clone();
        for (x, v) in out.0.iter_mut().zip(&v.0) {
            x.iter_mut().zip(v).for_each(|(x, v)| *x += h * v);
        }
        out
    }

    fn scaled(&self, a: f64) -> Arguments {
        Arguments(self.0.each_ref().map(|x| x.iter().map(|x| a * x).collect()))
    }

    /// Every array zero but `which`.
    fn only(&self, which: usize) -> Arguments {
        let mut out = self.scaled(0.0);
        out.0[which].clone_from(&self.0[which]);
        out
    }
}

fn values(sets: &PairIntegrals) -> Vec<f64> {
    let shells = sets.pao.shells.iter().chain(&sets.lmo.shells);
    shells.flat_map(|s| &s.values).copied().collect()
}

/// Sets of `like`'s lists holding `values`.
fn sets(like: &PairIntegrals, values: &[f64]) -> PairIntegrals {
    let mut out = like.clone();
    let mut from = values.iter();
    for shell in out.pao.shells.iter_mut().chain(&mut out.lmo.shells) {
        shell
            .values
            .iter_mut()
            .for_each(|x| *x = *from.next().unwrap());
    }
    assert!(from.next().is_none());
    out
}

struct Case<'a> {
    orbitals: &'a Orbitals,
    maps: LikeMaps<'a>,
    /// The sets' lists.
    lists: PairIntegrals,
}

impl Case<'_> {
    fn inputs<'b>(&'b self, x: &'b Arguments, eri: &'b dyn BlockSource) -> LikeInputs<'b> {
        LikeInputs {
            eri,
            basis: &self.orbitals.basis,
            aux: &self.orbitals.aux,
            c: &x.0[1],
            paos: &x.0[2],
            maps: self.maps,
        }
    }

    fn tensor<'b>(&'b self, x: &'b Arguments) -> PackedTensor<'b> {
        PackedTensor::new(&self.orbitals.basis, &self.orbitals.aux, &x.0[0])
    }

    /// The buffers' order is [`OUTPUTS`]', without J.
    fn buffers(
        &self,
        x: &Arguments,
        fill: impl FnOnce(&mut TransformAdjoint<'_>),
    ) -> [Vec<f64>; 3] {
        let mut out = [1, 2, 0].map(|at: usize| vec![0.0; x.0[at].len()]);
        let [c, paos, gamma] = &mut out;
        fill(&mut TransformAdjoint { c, paos, gamma });
        out
    }

    /// The sets and their adjoint at `x`.
    fn at(&self, x: &Arguments) -> [Vec<f64>; 4] {
        let eri = self.tensor(x);
        let at = self.inputs(x, &eri);
        let j = transform_like(&eri, at.basis, at.aux, at.c, at.paos, &at.maps);
        let bar = sets(&self.lists, &x.0[3]);
        let [c, paos, gamma] = self.buffers(x, |out| transform_like_adjoint(&at, &bar, out));
        [values(&j), c, paos, gamma]
    }

    /// Their tangents along `v`.
    fn tangent(&self, x: &Arguments, v: &Arguments) -> [Vec<f64>; 4] {
        let eri = self.tensor(x);
        let at = self.inputs(x, &eri);
        let at_v = TransformInputsTangent {
            eri: &v.0[0],
            c: &v.0[1],
            paos: &v.0[2],
        };
        let j = transform_like_tangent(&at, &at_v);
        assert_eq!(j.pao.shell_of, self.lists.pao.shell_of);
        let [bar, bar_v] = [x, v].map(|x| sets(&self.lists, &x.0[3]));
        let [c, paos, gamma] = self.buffers(x, |out| {
            transform_like_adjoint_tangent(&at, &at_v, &bar, &bar_v, out);
        });
        [values(&j), c, paos, gamma]
    }
}

/// The largest error over the largest element of `want`; where that is
/// nothing but zeros, `got` is too.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let largest = max_abs(want);
    let error = got.iter().zip(want).map(|(g, w)| (g - w).abs());
    let error = error.fold(0.0, f64::max);
    if error == 0.0 { 0.0 } else { error / largest }
}

fn check(label: &str, orbitals: &Orbitals, maps: LikeMaps<'_>, rng: &mut XorShiftRng) {
    let (nao, naux) = (orbitals.nao(), orbitals.aux.nao_sphe() as usize);
    let mut sizes = [pair_count(nao) * naux, nao * orbitals.n_lmo(), nao * nao, 0];
    let zero = Arguments(sizes.map(|n| vec![0.0; n]));
    let eri = PackedTensor::new(&orbitals.basis, &orbitals.aux, &zero.0[0]);
    let lists = transform_like(
        &eri,
        &orbitals.basis,
        &orbitals.aux,
        &zero.0[1],
        &zero.0[2],
        &maps,
    );
    sizes[3] = values(&lists).len();
    let case = Case {
        orbitals,
        maps,
        lists,
    };
    let x = Arguments::random(rng, sizes);
    let v = Arguments::random(rng, sizes);

    let whole = case.tangent(&x, &v);
    let each = (0..4).map(|which| (NAMES[which], v.only(which)));
    for (name, v) in each.chain([("all", v.clone())]) {
        let displaced = OFFSETS.map(|h| case.at(&x.moved(f64::from(h), &v)));
        let got = case.tangent(&x, &v);
        let errors: Vec<f64> = (0..4)
            .map(|out| {
                let four = displaced.each_ref().map(|at| at[out].clone());
                relative(&got[out], &difference(&four, 1.0))
            })
            .collect();
        println!(
            "{label}, {name} moved: J {:.1e}, C̄ {:.1e}, P̃̄ {:.1e}, Γ {:.1e}",
            errors[0], errors[1], errors[2], errors[3]
        );
        for (out, error) in OUTPUTS.iter().zip(&errors) {
            assert!(*error <= STENCIL_BAR, "{label}, {out} in {name}: {error:e}");
        }
    }

    for scale in [1e-7, 1e7] {
        let got = case.tangent(&x, &v.scaled(scale));
        for (out, (got, want)) in OUTPUTS.iter().zip(got.iter().zip(&whole)) {
            let want: Vec<f64> = want.iter().map(|x| scale * x).collect();
            let error = relative(got, &want);
            println!("{label}, {out} at {scale:.0e} v: {error:.1e}");
            assert!(
                error <= LINEAR_BAR,
                "{label}, {out} at {scale:e}: {error:e}"
            );
        }
    }

    // What the maps leave out.
    let of_c = maps
        .lmo_ao
        .intersection(&maps.aux_lmo.inverse().chain(maps.aux_lmo_ao));
    let of_paos = maps.aux_pao.inverse().chain(maps.aux_pao_ao);
    let mut cut = 0;
    let mut left_out = |reached: bool, x: f64| {
        assert!(reached || x == 0.0, "{label}: {x:e} outside the maps");
        cut += usize::from(!reached);
    };
    for (bar, reached) in [(&whole[1], of_c), (&whole[2], of_paos)] {
        for (column, values) in bar.chunks_exact(nao).enumerate() {
            for (ao, &x) in values.iter().enumerate() {
                left_out(reached.row(column).contains(&ao), x);
            }
        }
    }
    for mu in 0..nao {
        for nu in 0..=mu {
            for (k, &x) in whole[3][lower_index(mu, nu) * naux..][..naux]
                .iter()
                .enumerate()
            {
                let both = |map: &SparseMap| [mu, nu].iter().all(|ao| map.row(k).contains(ao));
                left_out(both(maps.aux_pao_ao) || both(maps.aux_lmo_ao), x);
            }
        }
    }
    println!("{label}: {cut} elements left out, each exactly zero");
}

/// `../../ccsd_gradient/tests/transform_vv.rs`'s looser cutoffs, over the
/// diagonal pairs.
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

fn dimer() -> Orbitals {
    energy::orbitals(&molecules::load("h2o_dimer").unwrap()).unwrap()
}

#[test]
fn both_tangents_are_the_stencils_at_whole_maps() {
    let orbitals = dimer();
    let thresholds = Thresholds::default();
    let pairs = energy::pairs(&orbitals, &thresholds).unwrap().map;
    let domains = energy::domains(&orbitals, &pairs, &thresholds);
    check(
        "defaults",
        &orbitals,
        LikeMaps::from(&domains),
        &mut rng(6580),
    );
}

/// The looser cutoffs, and those with a seeded third of the AOs taken out of
/// each `L(K→ν)`, which the PAOs' tails keep whole on so small a molecule.
#[test]
fn both_tangents_are_the_stencils_at_cut_maps() {
    let rng = &mut rng(65800);
    let orbitals = dimer();
    let domains = loose(&orbitals);
    let cut = LikeMaps::from(&domains);
    check("loose", &orbitals, cut, rng);

    // A row for each aux atom: every function of a shell has the same.
    let nao = orbitals.nao();
    let rows: Vec<Vec<usize>> = (0..orbitals.n_atoms())
        .map(|_| (0..nao).filter(|_| rng.random_bool(2.0 / 3.0)).collect())
        .collect();
    let atoms = ao_atoms(&orbitals.aux);
    let rows: Vec<&Vec<usize>> = atoms.iter().map(|&atom| &rows[atom]).collect();
    let thinned = cut
        .aux_pao_ao
        .intersection(&SparseMap::from_lists(nao, &rows));
    assert!(thinned.nnz() < cut.aux_pao_ao.nnz());
    let thinned = LikeMaps {
        aux_pao_ao: &thinned,
        ..cut
    };
    check("thinned", &orbitals, thinned, rng);
}
