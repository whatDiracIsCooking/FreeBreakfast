//! `fb_relativistic::soc_adjoint` (#5653): the nuclear gradient of a
//! spin-orbit coupling and of a spin-orbit level with one Z-vector solve
//! each.
//!
//! - **The weight** ([`Coupling::weighted`]) at seeded random inputs: each
//!   partial of `Σ_k β_k v_k`, contracted with a seeded direction, against
//!   a central difference of it, t = 1e-4. Along `C exp(tκ)` one
//!   Richardson level, bar 1e-8 relative (as `soc_partials`' orbital
//!   check); along `c + t δc` and `h + t δh` the sum is linear, so t = 1,
//!   bar 1e-11.
//! - **The right-hand sides** are this module's and the generator reads
//!   them from `reference/data/soc_adjoint/<m>_rhs.json`: recomputed and
//!   held to the committed file, 1e-12 of each array's largest element.
//!   `FB_SOC_ADJOINT_WRITE=1` writes the file instead (then run
//!   `reference/soc_harness.py --adjoint`).
//! - **Check (b)**, the couplings, at the harness's point: `⟨∇s_IJ, d⟩`
//!   for (S₀, T₁) and (S₁, T₂) along each of the three directions against
//!   [`Tangent`]'s `d s_IJ/dt` from the harness's responses; bar 1e-8 of
//!   the largest tangent.
//! - **Check (a)**, the levels: `⟨∇E, d⟩` of each level, a degenerate set
//!   by its trace, against the harness's finite-difference `dE/dt`; bar
//!   1e-6 of the largest over the levels and directions.
//! - **The sum rules** of every gradient: `Σ_A g_A = 0` and
//!   `Σ_A R_A × g_A = 0`, 1e-8 of the gradient's largest element.
//!
//! Formaldehyde and thioformaldehyde, Breit–Pauli and AMFI.

use std::time::Instant;

use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, Contraction, TestMolecule};
use fb_relativistic::soc_adjoint::{Adjoint, Multipliers, state_interaction};
use fb_relativistic::soc_integral_gradient::Operator;
use fb_relativistic::soc_partials::Coupling;
use fb_relativistic::soc_tangent::{Point, Response, Tangent};
use fb_relativistic::spin_rdm::{CiVector, strings};
use fb_relativistic::{amfi, soc};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

const STEP: f64 = 1e-4;
/// The sum is linear in a CI vector and in `h`: any step differences it
/// exactly, and a unit one leaves the least rounding.
const LINEAR_STEP: f64 = 1.0;
const ORBITAL_BAR: f64 = 1e-8;
const EXACT_BAR: f64 = 1e-11;
const RHS_BAR: f64 = 1e-12;
const COUPLING_BAR: f64 = 1e-8;
const LEVEL_BAR: f64 = 1e-6;
const SUM_RULE_BAR: f64 = 1e-8;
/// Two levels this close (hartree) are one degenerate set: the harness's
/// degenerate pairs are 0.0 apart, every other gap at least 4.4e-7.
const DEGENERATE: f64 = 1e-9;
const OUT: &str = "soc_adjoint";
const HARNESS: &str = "soc_harness";
const OPERATORS: [&str; 2] = ["pnucxp", "amfi"];

fn random(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `a b`, `a` `m × k`, `b` `k × n`, column-major.
fn product(a: &[f64], b: &[f64], m: usize, k: usize) -> Vec<f64> {
    let n = b.len() / k;
    let mut out = vec![0.0; m * n];
    for j in 0..n {
        for l in 0..k {
            let x = b[l + k * j];
            for i in 0..m {
                out[i + m * j] += a[i + m * l] * x;
            }
        }
    }
    out
}

/// `exp(a)` of a small `n × n` by its Taylor series, to rounding.
fn expm(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    (0..n).for_each(|i| out[i + n * i] = 1.0);
    let mut term = out.clone();
    for k in 1..=30 {
        term = product(&term, a, n, n);
        term.iter_mut().for_each(|x| *x /= f64::from(k));
        out.iter_mut().zip(&term).for_each(|(o, t)| *o += t);
        if term.iter().all(|t| t.abs() < 1e-30) {
            break;
        }
    }
    out
}

fn antisymmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for q in 0..n {
        for p in 0..q {
            let x: f64 = rng.random_range(-1.0..1.0);
            m[p + n * q] = x;
            m[q + n * p] = -x;
        }
    }
    m
}

fn check(label: &str, analytic: f64, numeric: f64, bar: f64) {
    let error = (analytic - numeric).abs() / analytic.abs();
    println!("{label}: directional {analytic:.6e}, error {error:.2e} (bar {bar:.0e})");
    assert!(
        error <= bar,
        "{label}: {analytic:e} vs {numeric:e}, {error:e}"
    );
}

#[test]
fn weighted_partials_match_differences_at_random_inputs() {
    let started = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(5653);
    let (nao, ncore, ncas) = (10, 2, 4);
    let orbitals = random(&mut rng, nao * nao);
    let h = [(); 3].map(|()| antisymmetric(&mut rng, nao));
    let vector = |rng: &mut ChaCha8Rng, sector: [usize; 2]| {
        let len = strings(ncas, sector[0]).len() * strings(ncas, sector[1]).len();
        CiVector::new(ncas, sector, random(rng, len)).unwrap()
    };
    let triplet = vector(&mut rng, [3, 1]);
    let triplet2 = vector(&mut rng, [3, 1]);
    let singlet = vector(&mut rng, [2, 2]);
    let beta: [f64; 3] = [0.3, -1.1, 0.7];
    for (label, bra, ket) in [
        ("flip", &triplet, &singlet),
        ("difference", &triplet, &triplet2),
    ] {
        let linear = |c: &[f64], h: &[Vec<f64>; 3], bra: &CiVector, ket: &CiVector| {
            let v = Coupling::new(c, nao, ncore, h, bra, ket).contraction();
            dot(&v, &beta)
        };
        let pair = Coupling::new(&orbitals, nao, ncore, &h, bra, ket).weighted(beta);
        let central = |f: &dyn Fn(f64) -> f64, t: f64| (f(t) - f(-t)) / (2.0 * t);

        let kappa = antisymmetric(&mut rng, nao);
        let analytic = 0.5 * dot(&pair.orbital_gradient(), &kappa);
        let at = |t: f64| {
            let scaled: Vec<f64> = kappa.iter().map(|x| t * x).collect();
            linear(
                &product(&orbitals, &expm(&scaled, nao), nao, nao),
                &h,
                bra,
                ket,
            )
        };
        let numeric = (4.0 * central(&at, STEP / 2.0) - central(&at, STEP)) / 3.0;
        check(&format!("{label} orbital"), analytic, numeric, ORBITAL_BAR);

        let grads = pair.ci_gradient();
        for (which, grad) in grads.iter().enumerate() {
            let vector = if which == 0 { bra } else { ket };
            let delta = random(&mut rng, vector.coefficients().len());
            let moved = |t: f64| {
                let c: Vec<f64> = vector
                    .coefficients()
                    .iter()
                    .zip(&delta)
                    .map(|(c, d)| c + t * d)
                    .collect();
                CiVector::new(vector.norb(), vector.nelec(), c).unwrap()
            };
            let at = |t: f64| {
                if which == 0 {
                    linear(&orbitals, &h, &moved(t), ket)
                } else {
                    linear(&orbitals, &h, bra, &moved(t))
                }
            };
            check(
                &format!("{label} CI {which}"),
                dot(grad, &delta),
                central(&at, LINEAR_STEP),
                EXACT_BAR,
            );
        }

        let delta = [(); 3].map(|()| antisymmetric(&mut rng, nao));
        let p = pair.operator_gradient();
        let analytic: f64 = p.iter().zip(&delta).map(|(p, d)| dot(p, d)).sum();
        let at = |t: f64| {
            let moved = [0, 1, 2].map(|k| {
                h[k].iter()
                    .zip(&delta[k])
                    .map(|(a, b)| a + t * b)
                    .collect::<Vec<_>>()
            });
            linear(&orbitals, &moved, bra, ket)
        };
        check(
            &format!("{label} operator"),
            analytic,
            central(&at, LINEAR_STEP),
            EXACT_BAR,
        );
    }
    println!("random: {:.3} s", started.elapsed().as_secs_f64());
}

/// The harness's point of one molecule.
struct Harness {
    name: String,
    ncore: usize,
    labels: Vec<String>,
    states: Vec<CiVector>,
    energies: Vec<f64>,
    pairs: Vec<[usize; 2]>,
    orbitals: Vec<f64>,
    directions: Vec<f64>,
    ndir: usize,
    test: TestMolecule,
    basis: fb_basis::BasisSet,
    light_speed: f64,
}

impl Harness {
    fn load(name: &str) -> Self {
        let meta: Value = molecules::read_json(&format!("{HARNESS}/{name}.json")).unwrap();
        let int = |key: &str| usize::try_from(meta[key].as_u64().unwrap()).unwrap();
        let ncas = int("ncas");
        let read = |file: &str| {
            molecules::read_reference(&format!("{HARNESS}/{name}_{file}"))
                .unwrap()
                .data
        };
        let mut labels = Vec::new();
        let mut states = Vec::new();
        for entry in meta["states"].as_array().unwrap() {
            let label = entry["label"].as_str().unwrap().to_owned();
            let nelec =
                [0, 1].map(|k| usize::try_from(entry["nelec"][k].as_u64().unwrap()).unwrap());
            states.push(CiVector::new(ncas, nelec, read(&format!("ci_{label}"))).unwrap());
            labels.push(label);
        }
        let pairs = meta["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                [0, 1].map(|k| {
                    labels
                        .iter()
                        .position(|l| l == p[k].as_str().unwrap())
                        .unwrap()
                })
            })
            .collect();
        let test = molecules::load(name).unwrap();
        let basis = test.basis(Contraction::Contracted).unwrap();
        assert_eq!(basis.nao_sphe() as usize, int("nao"));
        assert_eq!(int("nmo"), int("nao"));
        Self {
            name: name.to_owned(),
            ncore: int("ncore"),
            labels,
            states,
            energies: read("energies"),
            pairs,
            orbitals: read("mo_coeff"),
            directions: read("directions"),
            ndir: int("directions"),
            test,
            basis,
            light_speed: molecules::light_speed().unwrap(),
        }
    }

    fn read(&self, file: &str) -> Vec<f64> {
        molecules::read_reference(&format!("{HARNESS}/{}_{file}", self.name))
            .unwrap()
            .data
    }

    fn operator(&self, op: &str) -> (Operator<'static>, [Vec<f64>; 3]) {
        match op {
            "pnucxp" => (
                Operator::BreitPauli { effective: &[] },
                soc::breit_pauli(
                    &self.basis,
                    &soc::nuclear_charges(&self.test.molecule, &[]),
                    self.light_speed,
                ),
            ),
            _ => (
                Operator::Amfi,
                amfi::operator(&self.basis, &self.test.molecule, self.light_speed).unwrap(),
            ),
        }
    }

    fn point<'a>(&'a self, operator: Operator<'a>, h: &'a [Vec<f64>; 3]) -> Point<'a> {
        Point {
            basis: &self.basis,
            molecule: &self.test.molecule,
            light_speed: self.light_speed,
            operator,
            h_ao: h,
            orbitals: &self.orbitals,
            ncore: self.ncore,
        }
    }

    fn direction(&self, k: usize) -> &[f64] {
        let n = self.directions.len() / self.ndir;
        &self.directions[n * k..n * (k + 1)]
    }
}

/// What one target is.
#[derive(Clone)]
enum Kind {
    /// `s_IJ` of the harness's pair `i`.
    Pair(usize),
    /// `Σ E_n` over a set of levels.
    Levels(Vec<usize>),
}

#[derive(Clone)]
struct Target {
    name: String,
    op: &'static str,
    kind: Kind,
    adjoint: Adjoint,
}

/// Every target of `harness` under `op`, and the levels.
fn targets(harness: &Harness, op: &'static str, point: &Point<'_>) -> (Vec<Target>, Vec<f64>) {
    let mut out = Vec::new();
    for (i, &pair) in harness.pairs.iter().enumerate() {
        out.push(Target {
            name: format!("{op}_pair{i}"),
            op,
            kind: Kind::Pair(i),
            adjoint: Adjoint::coupling(point, &harness.states, pair).unwrap(),
        });
    }
    let si = state_interaction(point, &harness.states, &harness.energies).unwrap();
    let levels = si.levels().to_vec();
    let mut sets: Vec<Vec<usize>> = Vec::new();
    for k in 0..levels.len() {
        match sets.last_mut() {
            Some(set) if levels[k] - levels[*set.last().unwrap()] < DEGENERATE => set.push(k),
            _ => sets.push(vec![k]),
        }
    }
    for set in sets {
        let tag: Vec<String> = set.iter().map(ToString::to_string).collect();
        out.push(Target {
            name: format!("{op}_levels{}", tag.join("-")),
            op,
            adjoint: Adjoint::level(point, &harness.states, &si, &set).unwrap(),
            kind: Kind::Levels(set),
        });
    }
    (out, levels)
}

fn rhs_json(harness: &Harness, targets: &[Target]) -> Value {
    let list: Vec<Value> = targets
        .iter()
        .map(|t| {
            let (kind, members) = match &t.kind {
                Kind::Pair(i) => ("pair", harness.pairs[*i].to_vec()),
                Kind::Levels(set) => ("levels", set.clone()),
            };
            json!({
                "name": t.name,
                "operator": t.op,
                "kind": kind,
                "members": members,
                "orbital": t.adjoint.orbital_rhs(),
                "ci": t.adjoint.ci_rhs(),
                "weights": t.adjoint.weights(),
            })
        })
        .collect();
    json!({
        "molecule": harness.name,
        "nmo": harness.orbitals.len() / harness.basis.nao_sphe() as usize,
        "ncore": harness.ncore,
        "ncas": harness.states[0].norb(),
        "states": harness.labels,
        "targets": list,
    })
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Each array of `computed` against `committed`, of its largest element.
fn rhs_error(computed: &Value, committed: &Value) -> f64 {
    let mut worst = 0.0_f64;
    let targets = |v: &Value| v["targets"].as_array().unwrap().clone();
    let (a, b) = (targets(computed), targets(committed));
    assert_eq!(a.len(), b.len(), "the committed right-hand sides' targets");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x["name"], y["name"]);
        let mut arrays = vec![(numbers(&x["orbital"]), numbers(&y["orbital"]))];
        arrays.push((numbers(&x["weights"]), numbers(&y["weights"])));
        for (p, q) in x["ci"]
            .as_array()
            .unwrap()
            .iter()
            .zip(y["ci"].as_array().unwrap())
        {
            arrays.push((numbers(p), numbers(q)));
        }
        for (p, q) in arrays {
            assert_eq!(p.len(), q.len());
            let scale = largest(&p).max(1e-300);
            let error = p
                .iter()
                .zip(&q)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            worst = worst.max(if largest(&p) == 0.0 {
                error
            } else {
                error / scale
            });
        }
    }
    worst
}

/// `Σ_A g_A` and `Σ_A R_A × g_A`, of the largest `|g|`.
fn sum_rules(g: &[f64], test: &TestMolecule) -> (f64, f64) {
    let positions = test.molecule.positions();
    let mut force = [0.0; 3];
    let mut torque = [0.0; 3];
    for (a, r) in positions.iter().enumerate() {
        let f = &g[3 * a..3 * a + 3];
        (0..3).for_each(|k| force[k] += f[k]);
        torque[0] += r.y * f[2] - r.z * f[1];
        torque[1] += r.z * f[0] - r.x * f[2];
        torque[2] += r.x * f[1] - r.y * f[0];
    }
    let scale = largest(g);
    (largest(&force) / scale, largest(&torque) / scale)
}

fn check_molecule(name: &str) {
    let started = Instant::now();
    let harness = Harness::load(name);
    let write = std::env::var("FB_SOC_ADJOINT_WRITE").is_ok_and(|v| v == "1");
    let nao = harness.basis.nao_sphe() as usize;
    let mut all = Vec::new();
    let mut operators = Vec::new();
    for op in OPERATORS {
        let (operator, h) = harness.operator(op);
        operators.push((op, operator, h));
    }
    for (op, operator, h) in &operators {
        let point = harness.point(*operator, h);
        let built = Instant::now();
        let (list, levels) = targets(&harness, op, &point);
        println!(
            "{name} {op}: {} targets' explicit terms and right-hand sides {:.2} s",
            list.len(),
            built.elapsed().as_secs_f64()
        );
        let committed = harness.read(&format!("{op}_levels"));
        let error = levels
            .iter()
            .zip(&committed)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        println!("{name} {op}: levels vs the harness's, {error:.2e} hartree");
        assert!(error <= 1e-9, "{name} {op}: levels {error:e}");
        all.push((op, list));
    }
    let every: Vec<Target> = all.iter().flat_map(|(_, l)| l.iter().cloned()).collect();
    let computed = rhs_json(&harness, &every);
    let path = molecules::reference_dir().join(format!("{OUT}/{name}_rhs.json"));
    if write {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            &path,
            serde_json::to_string_pretty(&computed).unwrap() + "\n",
        )
        .unwrap();
        println!("wrote {}", path.display());
        return;
    }
    let committed: Value = molecules::read_json(&format!("{OUT}/{name}_rhs.json")).unwrap();
    let error = rhs_error(&computed, &committed);
    println!("{name}: right-hand sides vs committed, {error:.2e} (bar {RHS_BAR:.0e})");
    assert!(error <= RHS_BAR, "{name}: right-hand sides {error:e}");

    let read = |file: &str| {
        molecules::read_reference(&format!("{OUT}/{name}_{file}"))
            .unwrap()
            .data
    };
    for ((op, operator, h), (_, list)) in operators.iter().zip(&all) {
        let point = harness.point(*operator, h);
        let mut level_rows = Vec::new();
        for target in list {
            let density = unpack_lower(nao, &read(&format!("{}_density", target.name)));
            let overlap = unpack_lower(nao, &read(&format!("{}_overlap", target.name)));
            let generator = read(&format!("{}_generator", target.name));
            let gradient = target.adjoint.gradient(
                &point,
                &Multipliers {
                    density: &density,
                    overlap: &overlap,
                    generator: &generator,
                },
            );
            let (force, torque) = sum_rules(&gradient, &harness.test);
            let label = format!("{name} {}", target.name);
            println!(
                "{label}: sum rules, translation {force:.2e}, rotation {torque:.2e} of the \
                 largest {:.3e} (bar {SUM_RULE_BAR:.0e})",
                largest(&gradient)
            );
            assert!(
                force <= SUM_RULE_BAR && torque <= SUM_RULE_BAR,
                "{label}: {force:e} {torque:e}"
            );
            match &target.kind {
                Kind::Pair(i) => {
                    let [bra, ket] = harness.pairs[*i];
                    let tangent =
                        Tangent::new(&point, &harness.states[bra], &harness.states[ket]).unwrap();
                    let mut got = Vec::new();
                    let mut want = Vec::new();
                    for k in 0..harness.ndir {
                        let u = harness.read(&format!("d{k}_u"));
                        let dci = [bra, ket]
                            .map(|s| harness.read(&format!("d{k}_dci_{}", harness.labels[s])));
                        let terms = tangent.along(
                            harness.direction(k),
                            &Response {
                                u: &u,
                                ci: [&dci[0], &dci[1]],
                            },
                        );
                        let adjoint = dot(&gradient, harness.direction(k));
                        let fd = harness.read(&format!("d{k}_{op}_dsoc"))[*i];
                        println!(
                            "{label} d{k}: adjoint {adjoint:.12e}, tangent {:.12e}, \
                             harness difference {fd:.12e}",
                            terms.total()
                        );
                        got.push(adjoint);
                        want.push(terms.total());
                    }
                    let error = got
                        .iter()
                        .zip(&want)
                        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
                        / largest(&want);
                    println!(
                        "{label}: check (b) {error:.2e} of the largest tangent {:.3e} \
                         (bar {COUPLING_BAR:.0e})",
                        largest(&want)
                    );
                    assert!(error <= COUPLING_BAR, "{label}: {error:e}");
                }
                Kind::Levels(set) => {
                    for k in 0..harness.ndir {
                        let fd = harness.read(&format!("d{k}_{op}_dlevels"));
                        let want: f64 = set.iter().map(|&n| fd[n]).sum();
                        let adjoint = dot(&gradient, harness.direction(k));
                        println!(
                            "{label} d{k}: adjoint {adjoint:.12e}, harness difference {want:.12e}"
                        );
                        level_rows.push((label.clone(), k, adjoint, want));
                    }
                }
            }
        }
        let scale = (0..harness.ndir)
            .map(|k| largest(&harness.read(&format!("d{k}_{op}_dlevels"))))
            .fold(0.0_f64, f64::max);
        let error = level_rows
            .iter()
            .fold(0.0_f64, |m, (_, _, a, b)| m.max((a - b).abs()))
            / scale;
        println!(
            "{name} {op}: check (a) {error:.2e} of the largest dE/dt {scale:.3e} \
             (bar {LEVEL_BAR:.0e})"
        );
        assert!(error <= LEVEL_BAR, "{name} {op}: levels {error:e}");
    }
    println!("{name}: {:.3} s", started.elapsed().as_secs_f64());
}

#[test]
fn adjoint_matches_the_harness_on_formaldehyde() {
    check_molecule("formaldehyde");
}

#[test]
fn adjoint_matches_the_harness_on_thioformaldehyde() {
    check_molecule("thioformaldehyde");
}
