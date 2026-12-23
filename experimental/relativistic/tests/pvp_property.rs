//! `fb_relativistic::pvp_property` (#5644):
//!
//! - `p·r_c p` against the scalar part of libcint's `int1e_sprsp`, and the
//!   ordinary field gradient at each nucleus against PySCF's
//!   `int1e_ipiprinv` and `int1e_iprinvip` (`reference/pvp_property.py`),
//!   water and HBr in cc-pVDZ and HI in x2c-SVPall, contracted and
//!   uncontracted, within 1e-10 of each matrix's largest element;
//! - check (a): the small-component field gradient against a second
//!   central difference of `pvp::pvp` for a unit probe charge moved about
//!   `C` (one Richardson level), HBr in cc-pVDZ and HI in x2c-SVPall: at a
//!   seeded point off every nucleus, step 1e-2 bohr, within 1e-6 of the
//!   largest element; at the heavy nucleus, the step scaled to the
//!   tightest pair's width, within the difference's own estimated error
//!   (`notes/pvp_property.md`, "Check (a) at the heavy nucleus");
//! - every matrix's symmetry in `μν` and the trace identity
//!   `sum_c O_cc = -4 pi δ(r - C)` against the returned delta-function
//!   integrals, to 1e-10, the small trace at a nucleus to its rounding
//!   estimate (`notes/pvp_property.md`, "The small trace at a nucleus").

use fb_basis::BasisSet;
use fb_integrals_host::v_potential_en::PointCharge;
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::pvp;
use fb_relativistic::pvp_property::{
    FIELD_GRADIENT_COMPONENTS, FieldGradient, MAX_MOMENTUM, dipole, field_gradient,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const CASES: [(&str, BasisName); 3] = [
    ("water", BasisName::CcPvdz),
    ("hbr", BasisName::CcPvdz),
    ("hi", BasisName::X2cSvpAll),
];
const AXES: [char; 3] = ['x', 'y', 'z'];
const BAR: f64 = 1e-10;
const DIFFERENCE_BAR: f64 = 1e-6;
const DIFFERENCE_STEP: f64 = 1e-2;
/// At a nucleus, the step in units of the tightest pair's width
/// `1 / sqrt(2 α_max)` (`notes/pvp_property.md`, "Check (a)").
const NUCLEUS_STEP: f64 = 3e-3;
/// `pvp::pvp`'s rounding of its largest element (7.3e-16 against PySCF,
/// `notes/pvp.md`), rounded up.
const PVP_ROUNDING: f64 = 1e-15;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// The column-major `n × n` transpose of `m`.
fn transpose(m: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|k| m[(k % n) * n + k / n]).collect()
}

/// The label of field-gradient component `m`, `xx` to `zz`.
fn label(m: usize) -> String {
    let (c, d) = FIELD_GRADIENT_COMPONENTS[m];
    format!("{}{}", AXES[c], AXES[d])
}

/// A running largest error and where it was.
#[derive(Default)]
struct Worst(f64, String);

impl Worst {
    fn see(&mut self, error: f64, what: &str) {
        if error > self.0 {
            *self = Worst(error, what.to_string());
        }
    }
}

/// Each case's molecule and basis.
fn cases() -> Vec<(TestMolecule, BasisName, Contraction, BasisSet)> {
    let mut out = Vec::new();
    for (name, set) in CASES {
        let test = molecules::load(name).unwrap();
        for contraction in Contraction::ALL {
            let basis = test.basis_in(set, contraction).unwrap();
            out.push((test.clone(), set, contraction, basis));
        }
    }
    out
}

/// The atoms' positions of `test`.
fn nuclei(test: &TestMolecule) -> Vec<[f64; 3]> {
    test.molecule
        .atoms()
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

/// The symmetry in `μν` and the trace identity of one field gradient, each
/// of the largest element (the trace's of the diagonal components');
/// returns the largest symmetry error and the large and small trace
/// errors. The symmetry and the large trace are held to [`BAR`] here; the
/// small trace's bar is the caller's ([`small_trace_bar`]).
fn symmetry_and_trace(g: &FieldGradient, n: usize, what: &str) -> (f64, [f64; 2]) {
    let mut symmetry = 0.0_f64;
    for m in g.large.iter().chain(&g.small) {
        symmetry = symmetry.max(relative_error(&transpose(m, n), m));
    }
    symmetry = symmetry
        .max(relative_error(
            &transpose(&g.large_delta, n),
            &g.large_delta,
        ))
        .max(relative_error(
            &transpose(&g.small_delta, n),
            &g.small_delta,
        ));
    let trace = [(&g.large, &g.large_delta), (&g.small, &g.small_delta)].map(|(o, delta)| {
        let diagonal = [&o[0], &o[3], &o[5]];
        let scale = diagonal.iter().map(|m| largest(m)).fold(0.0_f64, f64::max);
        let worst = (0..n * n)
            .map(|k| {
                let sum = diagonal[0][k] + diagonal[1][k] + diagonal[2][k];
                (sum + 4.0 * std::f64::consts::PI * delta[k]).abs()
            })
            .fold(0.0_f64, f64::max);
        worst / scale
    });
    assert!(symmetry <= BAR, "{what}: symmetry {symmetry:e}");
    assert!(
        trace[0] <= BAR,
        "{what}: large trace identity {:e}",
        trace[0]
    );
    (symmetry, trace)
}

/// The small trace identity's bar at `at`: [`BAR`], or, at a nucleus, the
/// rounding of the McMurchie-Davidson terms that cancel to the tightest
/// same-centre s pair's zero (`notes/pvp_property.md`, "The small trace at
/// a nucleus"): `4 × 7.5 α c² ε` over the diagonal components' largest
/// element, `α`, `c` the s primitive on that nucleus of largest `α c²`.
fn small_trace_bar(basis: &BasisSet, g: &FieldGradient, at: [f64; 3]) -> f64 {
    let term = basis
        .shells()
        .iter()
        .filter(|s| s.angular_momentum() == 0)
        .filter(|s| {
            let c = s.center();
            (c.x - at[0]).abs() + (c.y - at[1]).abs() + (c.z - at[2]).abs() == 0.0
        })
        .flat_map(|s| s.primitives())
        .map(|p| 7.5 * p.exponent * p.coefficient * p.coefficient)
        .fold(0.0_f64, f64::max);
    let scale = [0, 3, 5]
        .iter()
        .map(|&m| largest(&g.small[m]))
        .fold(0.0_f64, f64::max);
    BAR.max(4.0 * term * f64::EPSILON / scale)
}

#[test]
fn dipole_matches_libcint_sprsp() {
    let origin = molecules::read_json("pvp_property/origin.json").unwrap()["origin"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect::<Vec<_>>();
    let origin = [origin[0], origin[1], origin[2]];
    let (mut worst, mut worst_symmetry) = (Worst::default(), Worst::default());
    for (test, set, contraction, basis) in cases() {
        let n = basis.nao_sphe() as usize;
        let case = test.case(set, contraction);
        for (c, got) in dipole(&basis, origin).iter().enumerate() {
            let file = format!("pvp_property/{case}_pvp_r_{}", AXES[c]);
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(want.shape, [n, n], "{file}");
            let error = relative_error(got, &want.data);
            let symmetry = relative_error(&transpose(got, n), got);
            println!("{file:48} n {n:3}  {error:.2e}  symmetry {symmetry:.2e}");
            assert!(error <= BAR, "{file}: {error:e} of the largest element");
            assert!(symmetry <= BAR, "{file}: symmetry {symmetry:e}");
            worst.see(error, &file);
            worst_symmetry.see(symmetry, &file);
        }
    }
    println!("largest against int1e_sprsp: {:.2e} ({})", worst.0, worst.1);
    println!(
        "largest symmetry: {:.2e} ({})",
        worst_symmetry.0, worst_symmetry.1
    );
}

#[test]
fn large_field_gradient_matches_pyscf_at_each_nucleus() {
    let (mut worst, mut worst_symmetry, mut worst_trace) =
        (Worst::default(), Worst::default(), Worst::default());
    for (test, set, contraction, basis) in cases() {
        let n = basis.nao_sphe() as usize;
        let case = test.case(set, contraction);
        for (atom, at) in nuclei(&test).into_iter().enumerate() {
            let g = field_gradient(&basis, at);
            let mut here = 0.0_f64;
            for (m, got) in g.large.iter().enumerate() {
                let file = format!("pvp_property/{case}_efg{atom}_{}", label(m));
                let want = molecules::read_reference(&file).unwrap();
                assert_eq!(want.shape, [n, n], "{file}");
                let error = relative_error(got, &want.data);
                assert!(error <= BAR, "{file}: {error:e} of the largest element");
                worst.see(error, &file);
                here = here.max(error);
            }
            let what = format!("{case} at atom {atom}");
            let (symmetry, trace) = symmetry_and_trace(&g, n, &what);
            let bar = small_trace_bar(&basis, &g, at);
            assert!(
                trace[1] <= bar,
                "{what}: small trace identity {:e} over {bar:e}",
                trace[1]
            );
            let trace = trace[0].max(trace[1]);
            println!(
                "{what:44} n {n:3}  vs PySCF {here:.2e}  symmetry {symmetry:.2e}  \
                 trace {trace:.2e} (small bar {bar:.1e})"
            );
            worst_symmetry.see(symmetry, &what);
            worst_trace.see(trace, &what);
        }
    }
    println!("largest against PySCF: {:.2e} ({})", worst.0, worst.1);
    println!(
        "largest symmetry: {:.2e} ({})",
        worst_symmetry.0, worst_symmetry.1
    );
    println!(
        "largest trace identity: {:.2e} ({})",
        worst_trace.0, worst_trace.1
    );
}

/// `pvp::pvp` of `basis` for a unit probe charge at `at`:
/// `sum_a <∂_a μ| 1/|r - at| |∂_a ν>` (the charge `-1` cancels `pvp`'s
/// `-Z`).
fn probe(basis: &BasisSet, at: [f64; 3]) -> Vec<f64> {
    let charge = PointCharge {
        position: at,
        charge: -1.0,
    };
    pvp::pvp(&pvp::components(basis, &[charge]))
}

/// `at` moved by `s_c` along `c` and `s_d` along `d`.
fn moved(at: [f64; 3], (c, s_c): (usize, f64), (d, s_d): (usize, f64)) -> [f64; 3] {
    let mut out = at;
    out[c] += s_c;
    out[d] += s_d;
    out
}

/// The six plain second differences of [`probe`] about `at` at step `h`,
/// `here` its value at `at`: `(f(+h) − 2 f + f(−h)) / h²` on the diagonal,
/// `(f(++) − f(+−) − f(−+) + f(−−)) / 4h²` off it.
fn plain_difference(basis: &BasisSet, at: [f64; 3], here: &[f64], h: f64) -> [Vec<f64>; 6] {
    let combine = |terms: &[(f64, &Vec<f64>)], scale: f64| -> Vec<f64> {
        (0..here.len())
            .map(|k| terms.iter().map(|(w, f)| w * f[k]).sum::<f64>() * scale)
            .collect()
    };
    let here = here.to_vec();
    FIELD_GRADIENT_COMPONENTS.map(|(c, d)| {
        if c == d {
            let plus = probe(basis, moved(at, (c, h), (d, 0.0)));
            let minus = probe(basis, moved(at, (c, -h), (d, 0.0)));
            combine(&[(1.0, &plus), (-2.0, &here), (1.0, &minus)], 1.0 / (h * h))
        } else {
            let f = |sc: f64, sd: f64| probe(basis, moved(at, (c, sc * h), (d, sd * h)));
            let (pp, pm, mp, mm) = (f(1.0, 1.0), f(1.0, -1.0), f(-1.0, 1.0), f(-1.0, -1.0));
            combine(
                &[(1.0, &pp), (-1.0, &pm), (-1.0, &mp), (1.0, &mm)],
                1.0 / (4.0 * h * h),
            )
        }
    })
}

/// One Richardson level of two plain differences, `(4 D(h) − D(2h)) / 3`.
fn richardson(fine: &[Vec<f64>; 6], coarse: &[Vec<f64>; 6]) -> [Vec<f64>; 6] {
    std::array::from_fn(|m| {
        fine[m]
            .iter()
            .zip(&coarse[m])
            .map(|(f, g)| (4.0 * f - g) / 3.0)
            .collect()
    })
}

/// The largest absolute value of `m`.
fn largest(m: &[f64]) -> f64 {
    m.iter().fold(0.0_f64, |s, x| s.max(x.abs()))
}

/// The largest exponent of `basis`.
fn tightest(basis: &BasisSet) -> f64 {
    basis
        .shells()
        .iter()
        .flat_map(|s| s.primitives())
        .fold(0.0_f64, |m, p| m.max(p.exponent))
}

/// A seeded point within 1.5 bohr of the heavy nucleus, at least 0.5 bohr
/// from every nucleus.
fn seeded_point(rng: &mut ChaCha8Rng, nuclei: &[[f64; 3]]) -> [f64; 3] {
    loop {
        let offset: [f64; 3] = std::array::from_fn(|_| rng.random_range(-1.5..1.5));
        let at = std::array::from_fn(|k| nuclei[0][k] + offset[k]);
        let far = nuclei.iter().all(|r| {
            let d2: f64 = (0..3).map(|k| (at[k] - r[k]).powi(2)).sum();
            d2 >= 0.25
        });
        if far {
            return at;
        }
    }
}

#[test]
fn small_field_gradient_matches_a_second_difference_of_pvp() {
    let mut rng = ChaCha8Rng::seed_from_u64(5644);
    let (mut worst, mut worst_nucleus) = (Worst::default(), Worst::default());
    let (mut worst_symmetry, mut worst_trace) = (Worst::default(), Worst::default());
    for (test, set, contraction, basis) in cases() {
        if test.name == "water" {
            continue;
        }
        let n = basis.nao_sphe() as usize;
        let case = test.case(set, contraction);
        let nuclei = nuclei(&test);
        let point = seeded_point(&mut rng, &nuclei);
        // The heavy nucleus is the molecules' first atom; there the step is
        // scaled to the tightest pair's width (`notes/pvp_property.md`).
        let nucleus_step = NUCLEUS_STEP / (2.0 * tightest(&basis)).sqrt();
        for (where_, at, h) in [
            ("seeded point", point, DIFFERENCE_STEP),
            ("heavy nucleus", nuclei[0], nucleus_step),
        ] {
            let at_nucleus = where_ == "heavy nucleus";
            let g = field_gradient(&basis, at);
            let here = probe(&basis, at);
            let d1 = plain_difference(&basis, at, &here, h);
            let d2 = plain_difference(&basis, at, &here, 2.0 * h);
            let difference = richardson(&d1, &d2);
            // At the nucleus, the a-posteriori truncation estimate
            // |R(h) − R(2h)| / 15 (R(2h)'s error is 16 times R(h)'s).
            let coarse =
                at_nucleus.then(|| richardson(&d2, &plain_difference(&basis, at, &here, 4.0 * h)));
            let what = format!("{case} at the {where_}");
            for (m, (got, want)) in g.small.iter().zip(&difference).enumerate() {
                let error = relative_error(got, want);
                let scale = largest(want);
                let tag = format!("{what} {}", label(m));
                if let Some(coarse) = &coarse {
                    // Rounding: the stencil's absolute weights, 17/3 on the
                    // diagonal and 17/12 off it over h², times pvp's
                    // rounding of the largest |f|.
                    let (c, d) = FIELD_GRADIENT_COMPONENTS[m];
                    let weight = if c == d { 17.0 / 3.0 } else { 17.0 / 12.0 };
                    let rounding = weight * PVP_ROUNDING * largest(&here) / (h * h) / scale;
                    let truncation = relative_error(want, &coarse[m]) / 15.0;
                    let bar = DIFFERENCE_BAR.max(2.0 * (rounding + truncation));
                    println!(
                        "{what:48} h {h:.1e} {}  {error:.2e} (of {scale:.2e})  \
                         rounding {rounding:.1e} truncation {truncation:.1e} bar {bar:.1e}",
                        label(m)
                    );
                    assert!(error <= bar, "{tag}: {error:e} over {bar:e}");
                    worst_nucleus.see(error, &tag);
                } else {
                    println!(
                        "{what:48} h {h:.1e} {}  {error:.2e} (of {scale:.2e})",
                        label(m)
                    );
                    assert!(error <= DIFFERENCE_BAR, "{tag}: {error:e}");
                    worst.see(error, &tag);
                }
            }
            let (symmetry, trace) = symmetry_and_trace(&g, n, &what);
            let bar = small_trace_bar(&basis, &g, at);
            println!(
                "{what:48} symmetry {symmetry:.2e}  trace {:.2e} {:.2e} (small bar {bar:.1e})",
                trace[0], trace[1]
            );
            assert!(
                trace[1] <= bar,
                "{what}: small trace identity {:e} over {bar:e}",
                trace[1]
            );
            worst_symmetry.see(symmetry, &what);
            worst_trace.see(trace[0].max(trace[1]), &what);
        }
    }
    println!(
        "largest against the difference, seeded points: {:.2e} ({})",
        worst.0, worst.1
    );
    println!(
        "largest against the difference, heavy nuclei: {:.2e} ({})",
        worst_nucleus.0, worst_nucleus.1
    );
    println!(
        "largest symmetry: {:.2e} ({})",
        worst_symmetry.0, worst_symmetry.1
    );
    println!(
        "largest trace identity: {:.2e} ({})",
        worst_trace.0, worst_trace.1
    );
}

/// The heavy set's highest l on I (d) is within the pass's reach.
#[test]
fn x2c_svpall_on_iodine_is_within_max_momentum() {
    let test = molecules::load("i").unwrap();
    for contraction in Contraction::ALL {
        let basis = test.basis_in(BasisName::X2cSvpAll, contraction).unwrap();
        let l_max = basis
            .shells()
            .iter()
            .map(|s| s.angular_momentum() as usize)
            .max()
            .unwrap();
        assert!(
            l_max <= MAX_MOMENTUM,
            "l_max {l_max}, MAX_MOMENTUM {MAX_MOMENTUM}"
        );
    }
}
