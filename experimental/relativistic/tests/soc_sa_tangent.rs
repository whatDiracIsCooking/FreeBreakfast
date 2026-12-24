//! `fb_relativistic::soc_sa_tangent` (#6174): the derivative of a
//! spin-orbit coupling and of a spin-orbit level along a nuclear direction,
//! over SA-CASSCF orbitals shared by two singlets and two triplets.
//!
//! At `sa_harness`' `nr` points (`reference/data/sa_harness/`), with
//! `sa_response`'s forward responses (`reference/data/sa_response/`),
//! formaldehyde and thioformaldehyde, Breit–Pauli and AMFI, along each of
//! the three directions:
//!
//! - **Check (a)**: `d SOC_IJ/dt = (d s_IJ/dt) / (2 SOC_IJ)` of (S₀, T₁)
//!   and (S₁, T₂), and `dE/dt` of every level set (a degenerate set by its
//!   trace), against the harness's differenced totals; bar 1e-6 of the
//!   largest over the directions, and over the sets for the levels.
//! - **The energy part alone**: the responses' `dE_I/dt` against the
//!   harness's differenced ones, bar 1e-6 of the largest.
//! - **The active-active split**: `g_uv = Σ_I ⟨r_I| E_uv − E_vu |c_I⟩` for
//!   every scalar, bar 1e-12 of `g`'s largest element: the CI term carries
//!   the block of `g` that meets the responses' zero rotation.
//! - The point: `SOC_IJ` and the levels against the committed ones, 1e-8
//!   relative and 1e-9 hartree.

use std::time::Instant;

use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::soc_adjoint::{Adjoint, state_interaction};
use fb_relativistic::soc_integral_gradient::Operator;
use fb_relativistic::soc_partials::Coupling;
use fb_relativistic::soc_sa_tangent::{Response, along};
use fb_relativistic::soc_tangent::Point;
use fb_relativistic::spin_rdm::{CiVector, spin_densities};
use fb_relativistic::{amfi, soc};
use serde_json::Value;

const TANGENT_BAR: f64 = 1e-6;
const REDUNDANT_BAR: f64 = 1e-12;
const VALUE_BAR: f64 = 1e-8;
const LEVEL_BAR: f64 = 1e-9;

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

fn hold(label: &str, error: f64, bar: f64) {
    println!("{label}: {error:.2e} (bar {bar:.0e})");
    assert!(error <= bar, "{label}: {error:e}");
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| usize::try_from(x.as_u64().unwrap()).unwrap())
        .collect()
}

fn read(path: &str) -> Vec<f64> {
    molecules::read_reference(path).unwrap().data
}

/// `sa_response`'s files along one direction.
struct Responses {
    direction: Vec<f64>,
    u: Vec<f64>,
    ci: Vec<Vec<f64>>,
    energies: Vec<f64>,
}

impl Responses {
    fn view(&self) -> Response<'_> {
        Response {
            u: &self.u,
            ci: &self.ci,
            energies: &self.energies,
        }
    }

    /// The part of `scalar`'s CI term along the other state of each
    /// state's spin.
    fn same_spin(&self, scalar: &Adjoint, states: &[CiVector]) -> f64 {
        let mut sum = 0.0;
        for (i, r) in scalar.ci_rhs().iter().enumerate() {
            for (j, other) in states.iter().enumerate() {
                if i != j && other.nelec() == states[i].nelec() {
                    let c = other.coefficients();
                    sum += dot(r, c) * dot(c, &self.ci[i]);
                }
            }
        }
        sum
    }
}

/// `g`'s active-active block and the largest difference from
/// `Σ_I ⟨r_I| E_uv − E_vu |c_I⟩`, both of `g`'s largest element.
fn redundancy(scalar: &Adjoint, states: &[CiVector], ncore: usize) -> (f64, f64) {
    let ncas = states[0].norb();
    let columns = scalar.orbital_rhs();
    let nmo = columns.len() / ncas;
    let mut want = vec![0.0; ncas * ncas];
    for (r, state) in scalar.ci_rhs().iter().zip(states) {
        let bra = CiVector::new(ncas, state.nelec(), r.clone()).unwrap();
        let d = spin_densities(&bra, state).summed;
        for v in 0..ncas {
            for u in 0..ncas {
                want[u + ncas * v] += d[u + ncas * v] - d[v + ncas * u];
            }
        }
    }
    let block: Vec<f64> = (0..ncas * ncas)
        .map(|k| columns[ncore + k % ncas + nmo * (k / ncas)])
        .collect();
    let scale = largest(columns);
    (largest(&block) / scale, distance(&block, &want) / scale)
}

fn check_molecule(name: &str) {
    let started = Instant::now();
    let point_files = format!("sa_harness/{name}_nr");
    let meta: Value = molecules::read_json(&format!("{point_files}.json")).unwrap();
    let int = |key: &str| usize::try_from(meta[key].as_u64().unwrap()).unwrap();
    let (nao, ncore, ncas, ndir) = (int("nao"), int("ncore"), int("ncas"), int("directions"));
    assert_eq!(int("nmo"), nao);
    let mut labels = Vec::new();
    let mut states = Vec::new();
    for entry in meta["states"].as_array().unwrap() {
        let label = entry["label"].as_str().unwrap();
        let nelec = usizes(&entry["nelec"]);
        let c = read(&format!("{point_files}_ci_{label}"));
        states.push(CiVector::new(ncas, [nelec[0], nelec[1]], c).unwrap());
        labels.push(label);
    }
    let pairs: Vec<[usize; 2]> = meta["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| [0, 1].map(|k| labels.iter().position(|l| p[k] == *l).unwrap()))
        .collect();
    let energies = read(&format!("{point_files}_energies"));
    let orbitals = read(&format!("{point_files}_mo_coeff"));
    let directions = read(&format!("sa_harness/{name}_directions"));
    let responses: Vec<Responses> = directions
        .chunks_exact(directions.len() / ndir)
        .enumerate()
        .map(|(k, d)| {
            let file = |what: &str| read(&format!("sa_response/{name}_nr_d{k}_{what}"));
            Responses {
                direction: d.to_vec(),
                u: file("u"),
                ci: labels.iter().map(|l| file(&format!("dci_{l}"))).collect(),
                energies: file("denergies"),
            }
        })
        .collect();
    let total = |k: usize, what: &str| read(&format!("{point_files}_d{k}_{what}"));

    let got: Vec<f64> = responses.iter().flat_map(|r| r.energies.clone()).collect();
    let want: Vec<f64> = (0..ndir).flat_map(|k| total(k, "denergies")).collect();
    let error = distance(&got, &want) / largest(&want);
    hold(&format!("{name}: dE_I/dt alone"), error, TANGENT_BAR);

    let test = molecules::load(name).unwrap();
    let basis = test.basis(Contraction::Contracted).unwrap();
    let c = molecules::light_speed().unwrap();
    for op in ["pnucxp", "amfi"] {
        let (operator, h) = match op {
            "pnucxp" => (
                Operator::BreitPauli { effective: &[] },
                soc::breit_pauli(&basis, &soc::nuclear_charges(&test.molecule, &[]), c),
            ),
            _ => (
                Operator::Amfi,
                amfi::operator(&basis, &test.molecule, c).unwrap(),
            ),
        };
        let point = Point {
            basis: &basis,
            molecule: &test.molecule,
            light_speed: c,
            operator,
            h_ao: &h,
            orbitals: &orbitals,
            ncore,
        };
        // Every direction of one scalar; prints the terms, returns dX/dt.
        let tangent = |label: &str, scalar: &Adjoint| -> Vec<f64> {
            let (block, error) = redundancy(scalar, &states, ncore);
            println!("{label}: g's active-active block {block:.2e} of its largest");
            hold(&format!("{label}: its split"), error, REDUNDANT_BAR);
            responses
                .iter()
                .enumerate()
                .map(|(k, r)| {
                    let terms = along(scalar, &point, &r.direction, &r.view());
                    println!(
                        "{label} d{k}: explicit {:.3e}, rotation {:.3e}, CI {:.3e} (the other \
                         state of the spin {:.3e}), energy {:.3e}, total {:.9e}",
                        terms.explicit,
                        terms.rotation,
                        terms.ci,
                        r.same_spin(scalar, &states),
                        terms.energy,
                        terms.total()
                    );
                    terms.total()
                })
                .collect()
        };

        let committed = read(&format!("{point_files}_{op}_soc"));
        for (i, &pair) in pairs.iter().enumerate() {
            let label = format!("{name} {op} ({}, {})", labels[pair[0]], labels[pair[1]]);
            let [bra, ket] = pair.map(|s| &states[s]);
            let value = Coupling::new(&orbitals, nao, ncore, &h, bra, ket).value();
            let norm = value.sqrt();
            let error = (norm - committed[i]).abs() / committed[i];
            hold(&format!("{label}: SOC"), error, VALUE_BAR);
            let scalar = Adjoint::coupling(&point, &states, pair).unwrap();
            let got: Vec<f64> = tangent(&label, &scalar)
                .iter()
                .map(|ds| ds / (2.0 * norm))
                .collect();
            let want: Vec<f64> = (0..ndir)
                .map(|k| total(k, &format!("{op}_dsoc"))[i])
                .collect();
            let scale = largest(&want);
            let error = distance(&got, &want) / scale;
            hold(
                &format!("{label}: check (a), dSOC/dt up to {scale:.3e}"),
                error,
                TANGENT_BAR,
            );
        }

        let si = state_interaction(&point, &states, &energies).unwrap();
        let error = distance(si.levels(), &read(&format!("{point_files}_{op}_levels")));
        hold(&format!("{name} {op}: levels, hartree"), error, LEVEL_BAR);
        let mut got = Vec::new();
        let mut want = Vec::new();
        let sets = meta["level_sets"][op].as_array().unwrap();
        for (i, set) in sets.iter().map(usizes).enumerate() {
            let scalar = Adjoint::level(&point, &states, &si, &set).unwrap();
            got.extend(tangent(&format!("{name} {op} levels {set:?}"), &scalar));
            want.extend((0..ndir).map(|k| total(k, &format!("{op}_dlevels"))[i]));
        }
        let scale = largest(&want);
        let error = distance(&got, &want) / scale;
        hold(
            &format!("{name} {op}: check (a), dE/dt of the level sets up to {scale:.3e}"),
            error,
            TANGENT_BAR,
        );
    }
    println!("{name}: {:.3} s", started.elapsed().as_secs_f64());
}

#[test]
fn tangent_matches_the_harness_on_formaldehyde() {
    check_molecule("formaldehyde");
}

#[test]
fn tangent_matches_the_harness_on_thioformaldehyde() {
    check_molecule("thioformaldehyde");
}
