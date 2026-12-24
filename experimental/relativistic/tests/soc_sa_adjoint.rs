//! `fb_relativistic::soc_sa_adjoint` (#6177): the nuclear gradient of a
//! spin-orbit coupling and of a spin-orbit level over SA-CASSCF orbitals
//! shared by two singlets and two triplets, one Z-vector solve each.
//!
//! At `sa_harness`' `nr` points (`T + V`), formaldehyde and thioformaldehyde,
//! Breit–Pauli and AMFI, for `s_IJ` of (S₀, T₁) and (S₁, T₂) and every
//! level set (a degenerate set by its trace):
//!
//! - **The right-hand sides** are this side's; the generator reads them
//!   from `reference/data/soc_sa_adjoint/<m>_<ham>_rhs.json`. Recomputed and
//!   held to the committed file, 1e-9 of the target's largest element over
//!   the orbital and CI parts, the weights of their own largest.
//!   `FB_SOC_SA_ADJOINT_WRITE=1` writes the file instead (then run
//!   `reference/sa_response.py --adjoint`). A part that vanishes by
//!   symmetry is noise and gets no scale of its own; rounding moves the
//!   rest by 1e-11 at most (`notes/soc_sa_adjoint.md`).
//! - **Check (b)**: `⟨∇X, d⟩` along each of the three directions against
//!   `soc_sa_tangent`'s `dX/dt` at the forward responses, bar 1e-8 of the
//!   target's largest tangent.
//! - **The sum rules**: `Σ_A g_A = 0` and `Σ_A R_A × g_A = 0`, 1e-8 of the
//!   gradient's largest element.
//! - Printed and not gated, since (b) and `tests/soc_sa_tangent.rs`' check
//!   (a) imply it: the gradient against the differenced totals.
//!
//! At its `dlu` points (#6180), the DLU core Hamiltonian and the X2C-AMFI
//! operator, the same, and first:
//!
//! - **The point**: the couplings and the levels against the harness's,
//!   1e-8 relative and 1e-9 hartree.
//! - **Check (a)**: `soc_sa_tangent`'s `dX/dt` at the `dlu` responses
//!   against the differenced totals, 1e-6 of each target's largest.

use std::time::Instant;

use fb_basis::{BasisSet, BasisStamp};
use fb_relativistic::dlu::{Decoupling, DluParts, dlu_parts};
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::soc_adjoint::{Adjoint, Multipliers, state_interaction};
use fb_relativistic::soc_integral_gradient::Operator;
use fb_relativistic::soc_partials::Coupling;
use fb_relativistic::soc_sa_adjoint::{CoreHamiltonian, gradient};
use fb_relativistic::soc_sa_tangent::{self, Response, Terms};
use fb_relativistic::soc_tangent::Point;
use fb_relativistic::spin_rdm::CiVector;
use fb_relativistic::x2c_soc::Scaling;
use fb_relativistic::{amfi, soc, x2c_amfi};
use serde_json::{Value, json};

const RHS_BAR: f64 = 1e-9;
const TANGENT_BAR: f64 = 1e-8;
const VALUE_BAR: f64 = 1e-8;
const LEVEL_BAR: f64 = 1e-9;
const TOTALS_BAR: f64 = 1e-6;
const SUM_RULE_BAR: f64 = 1e-8;
const OUT: &str = "soc_sa_adjoint";

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// Prints `error` beside `bar` and holds it.
fn hold(label: &str, error: f64, bar: f64) {
    println!("{label}: {error:.2e} (bar {bar:.0e})");
    assert!(error <= bar, "{label}: {error:e}");
}

/// A committed array.
fn read(path: &str) -> Vec<f64> {
    molecules::read_reference(path).unwrap().data
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| usize::try_from(x.as_u64().unwrap()).unwrap())
        .collect()
}

/// The responses along one direction.
struct Along {
    direction: Vec<f64>,
    u: Vec<f64>,
    ci: Vec<Vec<f64>>,
    energies: Vec<f64>,
}

impl Along {
    /// `scalar`'s derivative along this direction.
    fn terms(&self, scalar: &Adjoint, point: &Point<'_>) -> Terms {
        soc_sa_tangent::along(
            scalar,
            point,
            &self.direction,
            &Response {
                u: &self.u,
                ci: &self.ci,
                energies: &self.energies,
            },
        )
    }
}

/// One molecule's point under the `nr` Hamiltonian.
struct Harness {
    stem: String,
    ncore: usize,
    labels: Vec<String>,
    states: Vec<CiVector>,
    energies: Vec<f64>,
    pairs: Vec<[usize; 2]>,
    orbitals: Vec<f64>,
    moves: Vec<Along>,
    test: TestMolecule,
    basis: BasisSet,
    stamp: BasisStamp,
    /// The DLU core's parts, under `dlu`.
    parts: Option<DluParts>,
    light_speed: f64,
    meta: Value,
}

impl Harness {
    fn load(name: &str, ham: &str) -> Self {
        let stem = format!("{name}_{ham}");
        let files = format!("sa_harness/{stem}");
        let meta: Value = molecules::read_json(&format!("{files}.json")).unwrap();
        let int = |key: &str| usize::try_from(meta[key].as_u64().unwrap()).unwrap();
        let mut labels = Vec::new();
        let mut states = Vec::new();
        for entry in meta["states"].as_array().unwrap() {
            let label = entry["label"].as_str().unwrap().to_owned();
            let nelec = usizes(&entry["nelec"]);
            let c = read(&format!("{files}_ci_{label}"));
            states.push(CiVector::new(int("ncas"), [nelec[0], nelec[1]], c).unwrap());
            labels.push(label);
        }
        let pairs = meta["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [0, 1].map(|k| labels.iter().position(|l| p[k] == **l).unwrap()))
            .collect();
        let directions = read(&format!("sa_harness/{name}_directions"));
        let moves = directions
            .chunks_exact(directions.len() / int("directions"))
            .enumerate()
            .map(|(k, d)| {
                let file = |what: &str| read(&format!("sa_response/{stem}_d{k}_{what}"));
                Along {
                    direction: d.to_vec(),
                    u: file("u"),
                    ci: labels.iter().map(|l| file(&format!("dci_{l}"))).collect(),
                    energies: file("denergies"),
                }
            })
            .collect();
        let test = molecules::load(name).unwrap();
        let basis = test.basis(Contraction::Contracted).unwrap();
        let stamp = BasisName::CcPvdz.stamp().unwrap();
        let light_speed = molecules::light_speed().unwrap();
        let parts = (ham == "dlu")
            .then(|| dlu_parts(&stamp, &test.molecule, light_speed, Decoupling::Dlu).unwrap());
        assert_eq!(basis.nao_sphe() as usize, int("nao"));
        assert_eq!(int("nmo"), int("nao"));
        Self {
            ncore: int("ncore"),
            states,
            energies: read(&format!("{files}_energies")),
            pairs,
            orbitals: read(&format!("{files}_mo_coeff")),
            moves,
            test,
            basis,
            parts,
            stamp,
            light_speed,
            labels,
            stem,
            meta,
        }
    }

    /// The operator `op` and its AO triple.
    fn operator(&self, op: &str) -> (Operator<'_>, [Vec<f64>; 3]) {
        let charges = soc::nuclear_charges(&self.test.molecule, &[]);
        match op {
            "pnucxp" => (
                Operator::BreitPauli { effective: &[] },
                soc::breit_pauli(&self.basis, &charges, self.light_speed),
            ),
            "x2c_amfi" => (
                // The atoms' two-electron blocks do not move.
                Operator::X2c {
                    stamp: &self.stamp,
                    decoupling: Decoupling::Dlu,
                    scaling: Scaling::Bare,
                },
                x2c_amfi::operator(&self.stamp, &self.test.molecule, self.light_speed).unwrap(),
            ),
            _ => (
                Operator::Amfi,
                amfi::operator(&self.basis, &self.test.molecule, self.light_speed).unwrap(),
            ),
        }
    }

    fn point<'a>(&'a self, operator: Operator<'a>, h_ao: &'a [Vec<f64>; 3]) -> Point<'a> {
        Point {
            basis: &self.basis,
            molecule: &self.test.molecule,
            light_speed: self.light_speed,
            operator,
            h_ao,
            orbitals: &self.orbitals,
            ncore: self.ncore,
        }
    }

    fn core(&self) -> CoreHamiltonian<'_> {
        self.parts
            .as_ref()
            .map_or(CoreHamiltonian::Nonrelativistic, CoreHamiltonian::Dlu)
    }

    /// The Hamiltonian's operators.
    fn operators(&self) -> Vec<String> {
        let names = self.meta["operators"].as_array().unwrap().iter();
        names.map(|v| v.as_str().unwrap().to_owned()).collect()
    }

    /// The levels' degenerate sets under `op`.
    fn level_sets(&self, op: &str) -> Vec<Vec<usize>> {
        let sets = self.meta["level_sets"][op].as_array().unwrap();
        sets.iter().map(usizes).collect()
    }

    /// Element `i` of the differenced total `what` along each direction.
    fn totals(&self, what: &str, i: usize) -> Vec<f64> {
        (0..self.moves.len())
            .map(|k| read(&format!("sa_harness/{}_d{k}_{what}", self.stem))[i])
            .collect()
    }
}

struct Target {
    name: String,
    scalar: Adjoint,
    /// The scalar's differenced totals, one a direction.
    totals: Vec<f64>,
}

/// Every target of `harness` under `op`: the pairs, then the level sets.
fn targets(harness: &Harness, op: &str, point: &Point<'_>) -> Vec<Target> {
    let states = &harness.states;
    let mut out = Vec::new();
    for (i, &pair) in harness.pairs.iter().enumerate() {
        let [bra, ket] = pair.map(|s| &states[s]);
        let nao = harness.basis.nao_sphe() as usize;
        let coupling = Coupling::new(&harness.orbitals, nao, harness.ncore, point.h_ao, bra, ket);
        // The harness differences SOC = √s: ds = 2 SOC dSOC.
        let twice = 2.0 * coupling.value().sqrt();
        out.push(Target {
            name: format!("{op}_pair{i}"),
            scalar: Adjoint::coupling(point, states, pair).unwrap(),
            totals: harness
                .totals(&format!("{op}_dsoc"), i)
                .iter()
                .map(|x| twice * x)
                .collect(),
        });
    }
    let si = state_interaction(point, states, &harness.energies).unwrap();
    for (i, set) in harness.level_sets(op).iter().enumerate() {
        let tag: Vec<String> = set.iter().map(ToString::to_string).collect();
        out.push(Target {
            name: format!("{op}_levels{}", tag.join("-")),
            scalar: Adjoint::level(point, states, &si, set).unwrap(),
            totals: harness.totals(&format!("{op}_dlevels"), i),
        });
    }
    out
}

/// The generator's file, `soc_adjoint`'s layout.
fn rhs_json(harness: &Harness, targets: &[Target]) -> Value {
    let list: Vec<Value> = targets
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "orbital": t.scalar.orbital_rhs(),
                "ci": t.scalar.ci_rhs(),
                "weights": t.scalar.weights(),
            })
        })
        .collect();
    json!({
        "molecule": harness.test.name,
        "nmo": harness.basis.nao_sphe(),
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

/// `target`'s right-hand sides against the committed `entry`: the orbital
/// and CI parts of their largest together, the weights of theirs.
fn rhs_error(target: &Target, entry: &Value) -> f64 {
    assert_eq!(entry["name"], *target.name, "the committed targets");
    let scalar = &target.scalar;
    let mut got = scalar.orbital_rhs().to_vec();
    let mut want = numbers(&entry["orbital"]);
    let ci = entry["ci"].as_array().unwrap();
    assert_eq!(ci.len(), scalar.ci_rhs().len());
    for (r, committed) in scalar.ci_rhs().iter().zip(ci) {
        got.extend(r);
        want.extend(numbers(committed));
    }
    let weights = distance(scalar.weights(), &numbers(&entry["weights"]));
    let scale = largest(scalar.weights());
    let weights = if scale > 0.0 {
        weights / scale
    } else {
        weights
    };
    (distance(&got, &want) / largest(&got)).max(weights)
}

/// `Σ_A g_A` and `Σ_A R_A × g_A`, of the largest `|g|`.
fn sum_rules(g: &[f64], test: &TestMolecule) -> (f64, f64) {
    let mut force = [0.0; 3];
    let mut torque = [0.0; 3];
    for (f, r) in g.chunks_exact(3).zip(test.molecule.positions()) {
        (0..3).for_each(|k| force[k] += f[k]);
        torque[0] += r.y * f[2] - r.z * f[1];
        torque[1] += r.z * f[0] - r.x * f[2];
        torque[2] += r.x * f[1] - r.y * f[0];
    }
    let scale = largest(g);
    (largest(&force) / scale, largest(&torque) / scale)
}

fn check_target(harness: &Harness, point: &Point<'_>, target: &Target) {
    let label = format!("{} {}", harness.stem, target.name);
    let nmo = harness.basis.nao_sphe() as usize;
    let file = |what: &str| read(&format!("{OUT}/{}_{}_{what}", harness.stem, target.name));
    let g = gradient(
        &target.scalar,
        point,
        harness.core(),
        &Multipliers {
            density: &unpack_lower(nmo, &file("density")),
            overlap: &unpack_lower(nmo, &file("overlap")),
            generator: &file("generator"),
        },
    )
    .unwrap();
    let (force, torque) = sum_rules(&g, &harness.test);
    hold(&format!("{label}: translation"), force, SUM_RULE_BAR);
    hold(&format!("{label}: rotation"), torque, SUM_RULE_BAR);

    let got: Vec<f64> = harness
        .moves
        .iter()
        .map(|m| dot(&g, &m.direction))
        .collect();
    let want: Vec<f64> = harness
        .moves
        .iter()
        .map(|m| m.terms(&target.scalar, point).total())
        .collect();
    let scale = largest(&want);
    if harness.parts.is_some() {
        hold(
            &format!("{label}: check (a), the tangent vs the differenced totals"),
            distance(&want, &target.totals) / largest(&target.totals),
            TOTALS_BAR,
        );
    }
    println!(
        "{label}: vs the differenced totals {:.2e} (not gated)",
        distance(&got, &target.totals) / largest(&target.totals)
    );
    hold(
        &format!("{label}: check (b), tangents up to {scale:.3e}"),
        distance(&got, &want) / scale,
        TANGENT_BAR,
    );
}

/// The couplings and the levels under `op` against the harness's, so the
/// AO triple and the states are the ones it differenced.
fn check_values(harness: &Harness, op: &str, point: &Point<'_>) {
    let nao = harness.basis.nao_sphe() as usize;
    let committed = |what: &str| read(&format!("sa_harness/{}_{op}_{what}", harness.stem));
    let label = format!("{} {op}", harness.stem);
    let soc: Vec<f64> = harness
        .pairs
        .iter()
        .map(|&pair| {
            let [bra, ket] = pair.map(|s| &harness.states[s]);
            Coupling::new(&harness.orbitals, nao, harness.ncore, point.h_ao, bra, ket)
                .value()
                .sqrt()
        })
        .collect();
    let error = distance(&soc, &committed("soc")) / largest(&soc);
    hold(&format!("{label}: SOC"), error, VALUE_BAR);
    let si = state_interaction(point, &harness.states, &harness.energies).unwrap();
    let error = distance(si.levels(), &committed("levels"));
    hold(&format!("{label}: levels, hartree"), error, LEVEL_BAR);
}

fn check_molecule(name: &str, ham: &str) {
    let started = Instant::now();
    let harness = Harness::load(name, ham);
    let names = harness.operators();
    let operators: Vec<_> = names.iter().map(|op| (op, harness.operator(op))).collect();
    let points: Vec<_> = operators
        .iter()
        .map(|(op, (operator, h))| {
            let point = harness.point(*operator, h);
            (point, targets(&harness, op, &point))
        })
        .collect();

    let path = format!("{OUT}/{}_rhs.json", harness.stem);
    if std::env::var("FB_SOC_SA_ADJOINT_WRITE").is_ok_and(|v| v == "1") {
        let path = molecules::reference_dir().join(path);
        let every: Vec<Target> = points.into_iter().flat_map(|(_, list)| list).collect();
        let text = serde_json::to_string(&rhs_json(&harness, &every)).unwrap() + "\n";
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        println!("wrote {}", path.display());
        return;
    }
    let committed: Value = molecules::read_json(&path).unwrap();
    let entries = committed["targets"].as_array().unwrap();
    let every = points.iter().flat_map(|(_, list)| list);
    assert_eq!(every.clone().count(), entries.len());
    let error = every
        .zip(entries)
        .fold(0.0_f64, |m, (t, entry)| m.max(rhs_error(t, entry)));
    hold(
        &format!("{}: right-hand sides vs committed", harness.stem),
        error,
        RHS_BAR,
    );
    if harness.parts.is_some() {
        for (op, (point, _)) in names.iter().zip(&points) {
            check_values(&harness, op, point);
        }
    }
    for (point, list) in &points {
        for target in list {
            check_target(&harness, point, target);
        }
    }
    println!("{name} {ham}: {:.3} s", started.elapsed().as_secs_f64());
}

#[test]
fn adjoint_matches_the_tangent_on_formaldehyde() {
    check_molecule("formaldehyde", "nr");
}

#[test]
fn adjoint_matches_the_tangent_on_thioformaldehyde() {
    check_molecule("thioformaldehyde", "nr");
}

#[test]
fn dlu_tangent_and_adjoint_match_the_harness_on_formaldehyde() {
    check_molecule("formaldehyde", "dlu");
}

#[test]
fn dlu_tangent_and_adjoint_match_the_harness_on_thioformaldehyde() {
    check_molecule("thioformaldehyde", "dlu");
}
