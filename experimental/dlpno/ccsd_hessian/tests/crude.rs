//! The dropped pairs' energy derivative to first order (#6589), on h2o_dimer
//! and butane at `t_cut_pairs` = 1e-3, nine pairs dropped in each, along a
//! seeded direction in each of `C_core`, `C_val`, `F_ao`, S, the dipoles,
//! `(μν|K)` and the metric alone, and in all seven at once.
//!
//! - **Differences**: `ΔE_crude^v` and every field of the adjoint's tangent
//!   against the four-point difference of `crude_adjoint`, elementwise,
//!   [`BAR`] of the field's largest element; along each of the eight on
//!   h2o_dimer, along the last on butane. The steps are [`STEPS`] and
//!   [`TOGETHER`]; `notes/crude.md` has their scan.
//! - **With no step**, on both: `ΔE_crude^v` against `crude_adjoint`'s
//!   adjoint paired with v, [`PAIRED_BAR`]; `H v` symmetric between every two
//!   directions, [`SYMMETRY_BAR`].
//! - `right_hand_side` is `tangent` but for the fields the localization's
//!   multipliers enter.
//! - **No pair dropped**: zeros of the right shapes.
//!
//! Two things are the test's own. `crude_adjoint` computes `(μν|K)` where it
//! reads it, so a difference that moves the tensor takes [`with_tensor`], the
//! same stages over a stored one. And every differenced adjoint is
//! [`refined`]: the multipliers' solve taken past 1e-11.

#[path = "../../ccsd_gradient/tests/points/mod.rs"]
mod points;

use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::crude::{choices, crude_adjoint};
use fb_dlpno_ccsd_gradient::frozen::Frozen as Kept;
use fb_dlpno_ccsd_hessian::crude::{CrudePoint, CrudeReference};
use fb_dlpno_mp2::eri3::PackedTensor;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::transform::transform;
use fb_dlpno_mp2::{energy, molecules};
use fb_dlpno_mp2_gradient::frozen::{Frozen, Integrals, OrbitalInputs, orbital_stage, pair_stage};
use fb_dlpno_mp2_gradient::localize::{LocalizeAdjoint, localize_adjoint};
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_gradient::pairs::{PnoResponse, pairs_adjoint};
use fb_dlpno_mp2_gradient::pao::{ReferenceAdjoint, projector_adjoint};
use fb_dlpno_mp2_gradient::transform::{TransformAdjoint, TransformInputs, transform_adjoint};
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::harness::difference;
use fb_dlpno_mp2_hessian::orbital_stage::OrbitalInputsTangent;
use fb_host_scf::three_center::{pair_count, tensor_into};
use points::Evaluation;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// The issue's.
const BAR: f64 = 1e-7;
/// [`with_tensor`] against `crude_adjoint`, a hundredth of [`BAR`]. The two
/// tensors are 7e-16 apart; the 1s PAOs, almost all projected out, and the
/// metric's solves make 1.5e-10 of it on butane.
const SAME_BAR: f64 = 1e-9;
/// `ΔE_crude^v` two ways, the LMOs' turn solved for in one and the
/// multipliers in the other, each to 1e-11: `mp2_hessian`'s
/// `tests/orbitals_adjoint.rs`' bar for the same.
const PAIRED_BAR: f64 = 1e-9;
/// `⟨u, H v⟩` against `⟨v, H u⟩`: the same test's.
const SYMMETRY_BAR: f64 = 1e-7;

const ARGUMENTS: [&str; 7] = [
    "C_core", "C_val", "F_ao", "S", "dipoles", "(μν|K)", "metric",
];
const ERI: usize = 5;
const STEPS: [f64; 7] = [1e-6, 1e-5, 1e-3, 1e-5, 1e-2, 1e-2, 1e-4];
/// Each argument's share of the seven at once.
const TOGETHER: [f64; 7] = [5e-8, 5e-7, 5e-5, 5e-7, 5e-4, 5e-5, 5e-6];

/// `crude_adjoint`'s arguments, or its adjoint, or anything in their layouts,
/// in [`ARGUMENTS`]' order.
type Seven = [Vec<f64>; 7];

fn seven(x: FrozenAdjoint) -> Seven {
    [
        x.c_core, x.c_val, x.f_ao, x.overlap, x.dipoles, x.gamma, x.metric,
    ]
}

/// The reference point.
struct At {
    frozen: Frozen,
    integrals: Integrals,
    x: Seven,
}

/// `integrals` and the orbitals at x, all but the tensor.
fn placed<'a>(integrals: &Integrals, x: &'a Seven) -> (Integrals, OrbitalInputs<'a>) {
    let integrals = Integrals {
        overlap: x[3].clone(),
        dipoles: x[4].clone(),
        metric: x[6].clone(),
        ..integrals.clone()
    };
    let orbitals = OrbitalInputs {
        c_core: &x[0],
        c_val: &x[1],
        f_ao: &x[2],
    };
    (integrals, orbitals)
}

impl At {
    /// `dropped`: how many pairs the crude pass drops.
    fn new(name: &str, thresholds: &CcsdThresholds, dropped: usize) -> At {
        let molecule = molecules::load(name).unwrap();
        let orbitals = energy::orbitals(&molecule).unwrap();
        let pairs = classify(&orbitals, thresholds).unwrap();
        let frozen = choices(&orbitals, &pairs, thresholds).unwrap();
        assert_eq!(frozen.pairs.len(), dropped, "{name}");
        let kept = Kept::of(&orbitals, &pairs, thresholds).unwrap();
        let point = Evaluation::new(&kept, &molecule);
        let (of, o) = (point.integrals.clone(), point.orbitals());
        let mut eri = vec![0.0; pair_count(of.eri.nao()) * of.eri.naux()];
        tensor_into(&of.basis, &of.aux, &mut eri);
        let x = [
            o.c_core.to_vec(),
            o.c_val.to_vec(),
            o.f_ao.to_vec(),
            of.overlap.clone(),
            of.dipoles.clone(),
            eri,
            of.metric.clone(),
        ];
        At {
            frozen,
            integrals: of,
            x,
        }
    }

    /// A seeded unit direction in argument `which`, symmetric where it is;
    /// the metric's is `(a_K + a_L) (K|L)`, a uniform in [−1, 1), in
    /// proportion to its elements: it has small eigenvalues.
    fn direction(&self, which: usize, rng: &mut XorShiftRng) -> Vec<f64> {
        let (nao, naux) = (self.integrals.eri.nao(), self.integrals.eri.naux());
        let mut uniform =
            |n: usize| -> Vec<f64> { (0..n).map(|_| rng.random_range(-1.0..1.0)).collect() };
        let len = self.x[which].len();
        let mut v: Vec<f64> = match ARGUMENTS[which] {
            "F_ao" | "S" | "dipoles" => uniform(len)
                .chunks_exact(nao * nao)
                .flat_map(|a| (0..nao * nao).map(|k| 0.5 * (a[k] + a[k / nao + k % nao * nao])))
                .collect(),
            "metric" => {
                let (a, metric) = (uniform(naux), &self.x[which]);
                let packed = (0..naux).flat_map(|k| (0..=k).map(move |l| (k, l)));
                packed
                    .map(|(k, l)| (a[k] + a[l]) * metric[lower_index(k, l)])
                    .collect()
            }
            _ => uniform(len),
        };
        let norm = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    /// `[ΔE_crude]` and the seven adjoints at `x + h v`, one after another.
    fn pass(&self, v: &Seven, h: f64) -> Vec<f64> {
        let mut x = self.x.clone();
        for (x, v) in x.iter_mut().zip(v) {
            x.iter_mut().zip(v).for_each(|(x, v)| *x += h * v);
        }
        let (integrals, orbitals) = placed(&self.integrals, &x);
        let frozen = &self.frozen;
        let (energy, adjoint) = if v[ERI].iter().all(|&v| v == 0.0) {
            let pass = crude_adjoint(frozen, &integrals, &orbitals).unwrap();
            (pass.energy, pass.adjoint)
        } else {
            with_tensor(frozen, &integrals, &orbitals, &x[ERI])
        };
        let adjoint = refined(frozen, &integrals, &orbitals, adjoint);
        [vec![energy], seven(adjoint).concat()].concat()
    }
}

/// `adjoint`, `crude_adjoint`'s here, with the localization's multipliers
/// solved once more. Their solve stops at 1e-11 of its right-hand side, and
/// what it leaves in `M̄` moves smoothly with the arguments, a share of the
/// difference no step makes small. `ΔE_crude` does not see a turn of `C_val`,
/// so `C_valᵀ C̄_val` is symmetric but for that defect, and the localization's
/// adjoint of `C̄_val` itself is the solve's next refinement.
fn refined(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    mut adjoint: FrozenAdjoint,
) -> FrozenAdjoint {
    let localized = orbital_stage(frozen, integrals, orbitals)
        .unwrap()
        .localized;
    let (nao, n) = (frozen.nao(), localized.n);
    let c_loc = matmul(
        &adjoint.c_val,
        (nao, n),
        false,
        &localized.unitary,
        (n, n),
        false,
    );
    adjoint.c_val.fill(0.0);
    let no_fock = vec![0.0; n * n];
    let mut out = LocalizeAdjoint {
        c_val: &mut adjoint.c_val,
        dipoles: &mut adjoint.dipoles,
        f_ao: &mut adjoint.f_ao,
    };
    let (dipoles, f_ao) = (&integrals.dipoles, orbitals.f_ao);
    localize_adjoint(&localized, dipoles, nao, f_ao, &c_loc, &no_fock, &mut out).unwrap();
    adjoint
}

/// `crude_adjoint` with `eri` in the place of `integrals`' tensor: the
/// orbital stage's two transformations over it, and every other step the
/// gradient's.
fn with_tensor(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    eri: &[f64],
) -> (f64, FrozenAdjoint) {
    let nao = frozen.nao();
    let eri = PackedTensor::new(&integrals.basis, &integrals.aux, eri);
    let mut stage = orbital_stage(frozen, integrals, orbitals).unwrap();
    let paos = &stage.inputs.paos.coefficients;
    let (c, maps) = (&stage.localized.coefficients, frozen.transform_maps());
    let (basis, aux) = (&integrals.basis, &integrals.aux);
    let slabs = transform(&eri, basis, aux, c, paos, &maps).slabs;
    stage.inputs.slabs = slabs;

    let inputs = &stage.inputs;
    let pairs = pair_stage(frozen, inputs, f64::INFINITY).unwrap();
    let bar = pairs_adjoint(frozen, inputs, &pairs, PnoResponse::Relaxed).unwrap();

    let mut paos_bar = bar.paos;
    let mut c_loc = vec![0.0; orbitals.c_val.len()];
    let mut gamma = vec![0.0; pair_count(nao) * integrals.eri.naux()];
    transform_adjoint(
        &TransformInputs {
            eri: &eri,
            basis,
            aux,
            c,
            paos: &inputs.paos.coefficients,
            maps,
        },
        &bar.fit.slabs,
        &mut TransformAdjoint {
            c: &mut c_loc,
            paos: &mut paos_bar.coefficients,
            gamma: &mut gamma,
        },
    );
    let c_occ = [orbitals.c_core, orbitals.c_val].concat();
    let mut out = ReferenceAdjoint::zeros(nao, c_occ.len() / nao);
    let s = &integrals.overlap;
    projector_adjoint(&inputs.paos, s, &c_occ, orbitals.f_ao, &paos_bar, &mut out);
    let mut c_core = out.c_occ;
    let mut c_val = c_core.split_off(orbitals.c_core.len());
    let mut dipoles = vec![0.0; integrals.dipoles.len()];
    localize_adjoint(
        &stage.localized,
        &integrals.dipoles,
        nao,
        orbitals.f_ao,
        &c_loc,
        &bar.fock,
        &mut LocalizeAdjoint {
            c_val: &mut c_val,
            dipoles: &mut dipoles,
            f_ao: &mut out.f_ao,
        },
    )
    .unwrap();
    let adjoint = FrozenAdjoint {
        c_core,
        c_val,
        f_ao: out.f_ao,
        overlap: out.s,
        dipoles,
        gamma,
        metric: bar.fit.metric,
    };
    (pairs.energy(), adjoint)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The largest difference over `got`'s largest element.
fn error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let apart = got.iter().zip(want).map(|(x, y)| (x - y).abs());
    apart.fold(0.0, f64::max) / max_abs(got)
}

/// The direction v as the tangents take it.
fn along(v: &Seven) -> (IntegralsTangent, OrbitalInputsTangent<'_>) {
    let integrals_v = IntegralsTangent {
        overlap: v[3].clone(),
        dipoles: v[4].clone(),
        eri: v[ERI].clone(),
        metric: v[6].clone(),
    };
    let orbitals_v = OrbitalInputsTangent {
        c_core: &v[0],
        c_val: &v[1],
        f_ao: &v[2],
    };
    (integrals_v, orbitals_v)
}

/// `differenced`: the directions whose tangents are held to a difference,
/// [`ARGUMENTS`]' or `all`.
fn check(name: &str, differenced: &[&str]) {
    let at = At::new(name, &CcsdThresholds::with_pairs(1e-3), 9);
    let (integrals, orbitals) = placed(&at.integrals, &at.x);
    let point = CrudePoint {
        frozen: &at.frozen,
        integrals: &integrals,
        orbitals,
    };
    let pass = crude_adjoint(&at.frozen, &integrals, &orbitals).unwrap();
    let (energy, stored) = with_tensor(&at.frozen, &integrals, &orbitals, &at.x[ERI]);
    let mut apart = (energy / pass.energy - 1.0).abs();
    let still = seven(pass.adjoint);
    for (a, b) in seven(stored).iter().zip(&still) {
        apart = apart.max(error(a, b));
    }
    println!("{name}: over a stored tensor {apart:.1e}");
    assert!(apart <= SAME_BAR, "{name}: {apart:e}");

    let mut rng = XorShiftRng::seed_from_u64(6589);
    let zero = at.x.each_ref().map(|x| vec![0.0; x.len()]);
    // The seven at once are each at its own step: v_k h_k / h.
    let mut all = zero.clone();
    let mut directions = Vec::new();
    for (k, what) in ARGUMENTS.into_iter().enumerate() {
        let mut v = zero.clone();
        v[k] = at.direction(k, &mut rng);
        all[k] = v[k].iter().map(|x| x * TOGETHER[k]).collect();
        directions.push((what, v, STEPS[k]));
    }
    directions.push(("all", all, 1.0));

    let reference = CrudeReference::new(&point).unwrap();
    let mut runs: Vec<(Seven, Seven)> = Vec::new();
    let mut failures = Vec::new();
    for (what, v, h) in directions {
        let (integrals_v, orbitals_v) = along(&v);
        let got = reference
            .tangent(&point, &integrals_v, &orbitals_v)
            .unwrap();
        // Of the pairing's terms, the largest.
        let terms: Vec<f64> = (0..7).map(|k| dot(&still[k], &v[k])).collect();
        let paired = (got.energy - terms.iter().sum::<f64>()).abs() / max_abs(&terms);
        println!(
            "{name} {what}: ΔE^v {:+.2e}, paired {paired:.1e}, domains {:.1e}",
            got.energy, got.asymmetry
        );
        assert!(paired <= PAIRED_BAR, "{name}, {what}: {paired:e}");

        let got_x = seven(got.adjoint);
        if what == "all" {
            let left = reference.right_hand_side(&point, &integrals_v, &orbitals_v);
            let (left, right) = left.unwrap();
            assert_eq!(got.energy.to_bits(), left.energy.to_bits());
            assert!(max_abs(&right) > 0.0, "{name}");
            let left = seven(left.adjoint);
            // C̄_val, F̄_ao and M̄ are what the multipliers may enter.
            for k in [0, 3, 5, 6] {
                assert!(got_x[k] == left[k], "{name}, {}", ARGUMENTS[k]);
            }
        }
        let mut asymmetry = 0.0_f64;
        for (u, h_u) in &runs {
            let terms = |a: &Seven, b: &Seven| [0, 1, 2, 3, 4, 5, 6].map(|k| dot(&a[k], &b[k]));
            let (one, other) = (terms(u, &got_x), terms(&v, h_u));
            let apart = one.iter().sum::<f64>() - other.iter().sum::<f64>();
            asymmetry = asymmetry.max(apart.abs() / max_abs(&one).max(max_abs(&other)));
        }
        println!("  asymmetry with those before {asymmetry:.1e}");
        assert!(asymmetry <= SYMMETRY_BAR, "{name}, {what}: {asymmetry:e}");
        runs.push((v.clone(), got_x.clone()));
        if !differenced.contains(&what) {
            continue;
        }

        let values = [-2.0, -1.0, 1.0, 2.0].map(|k| at.pass(&v, k * h));
        let want = difference(&values, h);
        let mut from = 1;
        let mut errors = vec![(got.energy / want[0] - 1.0).abs()];
        for got in &got_x {
            errors.push(error(got, &want[from..][..got.len()]));
            from += got.len();
        }
        let line: Vec<String> = errors.iter().map(|e| format!("{e:.1e}")).collect();
        println!("  ΔE^v and the seven, differenced: {}", line.join(" "));
        if errors.iter().any(|&e| e > BAR || e.is_nan()) {
            failures.push(what);
        }
    }
    assert!(failures.is_empty(), "{name}: {failures:?}");
}

#[test]
fn h2o_dimer() {
    check("h2o_dimer", &[&ARGUMENTS[..], &["all"]].concat());
}

#[test]
fn butane() {
    check("butane", &["all"]);
}

#[test]
fn no_pair_dropped_is_zeros() {
    let at = At::new("h2o", &CcsdThresholds::default(), 0);
    let (integrals, orbitals) = placed(&at.integrals, &at.x);
    let point = CrudePoint {
        frozen: &at.frozen,
        integrals: &integrals,
        orbitals,
    };
    let mut rng = XorShiftRng::seed_from_u64(6589);
    let v = std::array::from_fn(|k| at.direction(k, &mut rng));
    let (integrals_v, orbitals_v) = along(&v);
    let reference = CrudeReference::new(&point).unwrap();
    let got = reference
        .tangent(&point, &integrals_v, &orbitals_v)
        .unwrap();
    let (left, right) = (reference.right_hand_side(&point, &integrals_v, &orbitals_v)).unwrap();
    let n = at.frozen.n_lmo();
    assert_eq!(right, vec![0.0; n * (n - 1) / 2]);
    for got in [got, left] {
        assert_eq!([got.energy, got.asymmetry], [0.0; 2]);
        for (x, bar) in at.x.iter().zip(seven(got.adjoint)) {
            assert_eq!(bar, vec![0.0; x.len()]);
        }
    }
}
