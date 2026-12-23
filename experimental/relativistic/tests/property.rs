//! `fb_relativistic::property` (#5650), HBr in cc-pVDZ and in x2c-SVPall
//! and HI in x2c-SVPall, contracted:
//!
//! - the picture-changed dipole (about `pvp_property`'s origin) and field
//!   gradient at the halogen, delta function included, with the molecular
//!   `X`, `R` (`x2c::x2c_parts`) and the DLU's (`dlu::dlu_parts`,
//!   `Decoupling::Dlu`), against `reference/property.py`'s numpy over
//!   PySCF's `X` and `R` and its atom-diagonal build, within 1e-8 of each
//!   matrix's largest element;
//! - the nonrelativistic limit: each picture-changed matrix, its `1/c²`
//!   term removed by one Richardson step from `c × 1e4` and `c × 1e5`,
//!   equals the untransformed contracted operator `Pᵀ O P` within 1e-7 of
//!   its largest element. The raw `c × 1e4` difference is printed: on HI
//!   it is the physical `1/c²` term itself, 2.4e-7, over the issue's bar
//!   (`notes/property.md`, "The nonrelativistic limit");
//! - not gated: `notes/property.md`'s table, the dipole moment and the
//!   halogen's largest principal field-gradient component over the X2C
//!   and the nonrelativistic RHF densities the generator committed,
//!   printed beside the generator's own numbers.

use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_integrals_host::r_moment::moment_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::dlu::{Decoupling, dlu_parts};
use fb_relativistic::linalg::eigh;
use fb_relativistic::molecules::{self, BasisName, Contraction};
use fb_relativistic::property::{Decoupled, dipole, field_gradient};
use fb_relativistic::pvp_property::{self, FIELD_GRADIENT_COMPONENTS};
use fb_relativistic::x2c::{Uncontraction, uncontraction, x2c_parts};

const CASES: [(&str, BasisName); 3] = [
    ("hbr", BasisName::CcPvdz),
    ("hbr", BasisName::X2cSvpAll),
    ("hi", BasisName::X2cSvpAll),
];
const AXES: [char; 3] = ['x', 'y', 'z'];
const REFERENCE_BAR: f64 = 1e-8;
const LIMIT_BAR: f64 = 1e-7;
const LIMIT_SCALE: f64 = 1e4;

/// Matrices with their labels, as the generator's files name them.
type Labelled = Vec<(String, Vec<f64>)>;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// The label of field-gradient component `k`, `xx` to `zz`.
fn label(k: usize) -> String {
    let (c, d) = FIELD_GRADIENT_COMPONENTS[k];
    format!("{}{}", AXES[c], AXES[d])
}

/// `pvp_property`'s dipole origin, bohr.
fn origin() -> [f64; 3] {
    let json = molecules::read_json("pvp_property/origin.json").unwrap();
    let o = json["origin"].as_array().unwrap();
    std::array::from_fn(|k| o[k].as_f64().unwrap())
}

/// Atom `k`'s position, bohr.
fn position(molecule: &Molecule, k: usize) -> [f64; 3] {
    let p = molecule.atoms()[k].position;
    [p.x, p.y, p.z]
}

/// Every matrix of one decoupling, labelled as the generator's files:
/// `dipole_<c>`, `efg_<cd>`, `efg_delta`.
fn matrices(unc: &Uncontraction, parts: &impl Decoupled, at: [f64; 3], c: f64) -> Labelled {
    let mut out = Vec::new();
    for (k, m) in dipole(unc, parts, origin(), c).into_iter().enumerate() {
        out.push((format!("dipole_{}", AXES[k]), m));
    }
    let efg = field_gradient(unc, parts, at, c);
    for (k, m) in efg.components.into_iter().enumerate() {
        out.push((format!("efg_{}", label(k)), m));
    }
    out.push(("efg_delta".to_string(), efg.delta));
    out
}

/// The untransformed contracted operators `Pᵀ O P`, labelled as
/// [`matrices`].
fn untransformed(unc: &Uncontraction, at: [f64; 3]) -> Labelled {
    let n = unc.n_uncontracted;
    let mut moment = vec![0.0; 3 * n * n];
    moment_into(&unc.basis, origin(), 1, &mut moment);
    let mut out = Vec::new();
    for k in 0..3 {
        let m = unc.contract(&moment[k * n * n..(k + 1) * n * n]);
        out.push((format!("dipole_{}", AXES[k]), m));
    }
    let efg = pvp_property::field_gradient(&unc.basis, at);
    for (k, m) in efg.large.iter().enumerate() {
        out.push((format!("efg_{}", label(k)), unc.contract(m)));
    }
    out.push(("efg_delta".to_string(), unc.contract(&efg.large_delta)));
    out
}

/// One case: its molecule, stem, uncontraction and the halogen's position.
struct Case {
    molecule: Molecule,
    stem: String,
    unc: Uncontraction,
    stamp: fb_basis::BasisStamp,
    at: [f64; 3],
}

fn case(name: &str, set: BasisName) -> Case {
    let test = molecules::load(name).unwrap();
    let stamp = set.stamp().unwrap();
    let unc = uncontraction(&stamp, &test.molecule).unwrap();
    Case {
        stem: format!("property/{}", test.case(set, Contraction::Contracted)),
        at: position(&test.molecule, 0),
        molecule: test.molecule,
        unc,
        stamp,
    }
}

/// Each decoupling's matrices at `c`, labelled `x2c` and `dlu`.
fn both(case: &Case, c: f64) -> [(&'static str, Labelled); 2] {
    let molecular = x2c_parts(&case.unc.basis, &point_charges(&case.molecule), c).unwrap();
    let dlu = dlu_parts(&case.stamp, &case.molecule, c, Decoupling::Dlu).unwrap();
    [
        ("x2c", matrices(&case.unc, &molecular, case.at, c)),
        ("dlu", matrices(&case.unc, &dlu, case.at, c)),
    ]
}

#[test]
fn matches_the_numpy_reference() {
    let c = molecules::light_speed().unwrap();
    // The largest error of each decoupling, x2c then dlu.
    let mut worst = [(0.0_f64, String::new()), (0.0_f64, String::new())];
    for (name, set) in CASES {
        let case = case(name, set);
        let n = case.unc.n_contracted;
        for (worst, (way, all)) in worst.iter_mut().zip(both(&case, c)) {
            for (label, got) in all {
                let file = format!("{}_{way}_{label}", case.stem);
                let want = molecules::read_reference(&file).unwrap();
                assert_eq!(want.shape, [n, n], "{file}");
                let error = relative_error(&got, &want.data);
                assert!(error <= REFERENCE_BAR, "{file}: {error:.2e}");
                if error > worst.0 {
                    *worst = (error, file);
                }
            }
        }
    }
    for (error, file) in worst {
        println!("largest vs reference: {error:.2e} ({file})");
    }
}

#[test]
fn nonrelativistic_limit_is_the_untransformed_operator() {
    let c = molecules::light_speed().unwrap();
    let (near, far) = (LIMIT_SCALE * c, 10.0 * LIMIT_SCALE * c);
    let mut raw = (0.0_f64, String::new());
    let mut limit = (0.0_f64, String::new());
    for (name, set) in CASES {
        let case = case(name, set);
        let bare = untransformed(&case.unc, case.at);
        let (at_near, at_far) = (both(&case, near), both(&case, far));
        for ((way, all), (_, all_far)) in at_near.iter().zip(&at_far) {
            for (((label, got), (_, got_far)), (_, want)) in all.iter().zip(all_far).zip(&bare) {
                let what = format!("{}_{way}_{label}", case.stem);
                let error = relative_error(got, want);
                if error > raw.0 {
                    raw = (error, what.clone());
                }
                // The 1/c² term removed: (100 f(10c) − f(c)) / 99.
                let extrapolated: Vec<f64> = got
                    .iter()
                    .zip(got_far)
                    .map(|(a, b)| (100.0 * b - a) / 99.0)
                    .collect();
                let error = relative_error(&extrapolated, want);
                assert!(error <= LIMIT_BAR, "{what}: {error:.2e}");
                if error > limit.0 {
                    limit = (error, what);
                }
            }
        }
    }
    println!("largest at c × {LIMIT_SCALE:e}: {:.2e} ({})", raw.0, raw.1);
    println!("largest extrapolated: {:.2e} ({})", limit.0, limit.1);
}

/// `Σ D O` over column-major `n × n` matrices.
fn trace_product(d: &[f64], o: &[f64]) -> f64 {
    d.iter().zip(o).map(|(a, b)| a * b).sum()
}

/// The dipole moment's length (a.u., nuclei included) and the halogen's
/// traceless field gradient's largest principal component (a.u., the other
/// nuclei included) of the density `d` over `ops`.
fn observables(case: &Case, d: &[f64], ops: &Labelled) -> (f64, f64) {
    let o = origin();
    let atoms = case.molecule.atoms();
    let mu: Vec<f64> = (0..3)
        .map(|k| {
            let nuclei: f64 = (0..atoms.len())
                .map(|b| {
                    f64::from(nuclear_charge(&atoms[b])) * (position(&case.molecule, b)[k] - o[k])
                })
                .sum();
            nuclei - trace_product(d, &ops[k].1)
        })
        .collect();
    let mut v = [0.0; 9];
    for (k, &(c, e)) in FIELD_GRADIENT_COMPONENTS.iter().enumerate() {
        let value = -trace_product(d, &ops[3 + k].1);
        v[c + 3 * e] = value;
        v[e + 3 * c] = value;
    }
    let third = (v[0] + v[4] + v[8]) / 3.0;
    for k in 0..3 {
        v[4 * k] -= third;
    }
    for (b, atom) in atoms.iter().enumerate().skip(1) {
        let p = position(&case.molecule, b);
        let r: Vec<f64> = (0..3).map(|k| p[k] - case.at[k]).collect();
        let r2: f64 = r.iter().map(|x| x * x).sum();
        let z = f64::from(nuclear_charge(atom));
        for i in 0..3 {
            for j in 0..3 {
                let delta = if i == j { r2 } else { 0.0 };
                v[i + 3 * j] += z * (3.0 * r[i] * r[j] - delta) / r2.powf(2.5);
            }
        }
    }
    let (values, _) = eigh(&v, 3).unwrap();
    let principal = values
        .into_iter()
        .fold(0.0_f64, |m, x| if x.abs() > m.abs() { x } else { m });
    (mu.iter().map(|x| x * x).sum::<f64>().sqrt(), principal)
}

#[test]
fn physics_not_gated() {
    let c = molecules::light_speed().unwrap();
    let summary = molecules::read_json("property/summary.json").unwrap();
    for (name, set) in CASES {
        let case = case(name, set);
        let density = |kind: &str| {
            molecules::read_reference(&format!("{}_density_{kind}", case.stem))
                .unwrap()
                .data
        };
        let (x2c_density, nr_density) = (density("x2c"), density("nr"));
        let bare = untransformed(&case.unc, case.at);
        let [(_, x2c), (_, dlu)] = both(&case, c);
        let rows = [
            ("untransformed", &x2c_density, &bare),
            ("x2c", &x2c_density, &x2c),
            ("dlu", &x2c_density, &dlu),
            ("nonrelativistic", &nr_density, &bare),
        ];
        let key = case.stem.trim_start_matches("property/");
        for (way, d, ops) in rows {
            let (mu, q) = observables(&case, d, ops);
            let want = &summary[key][way];
            println!(
                "{key:28} {way:16} dipole {mu:.8} (numpy {})  EFG {q:.6} (numpy {})",
                want["dipole"], want["efg_principal"]
            );
        }
    }
}
