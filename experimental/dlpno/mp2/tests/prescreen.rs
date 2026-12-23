//! `prescreen` (#5532): the dipole estimate and its collinear bound on
//! seeded random dipoles, energies and centroids; on the water dimers'
//! LMOs, the dipole correction against the golden semicanonical
//! intermolecular pair energies; and the pair list's three rules.
//!
//! The bars, by the issue: Eq. 17 against its brute-force evaluation at
//! 1e-12 relative (rounding); `|bound| ≥ |ε^DIP|` exactly; `ΔE_DIP`'s
//! relative error to the golden below 25% at 30 bohr and falling by at
//! least 1.7 at 60 bohr (the first neglected multipole, dipole–quadrupole,
//! is one power of 1/R down, so doubling R halves it).

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules::{self, read_json, read_reference};
use fb_dlpno_mp2::pao::{Paos, ao_atoms};
use fb_dlpno_mp2::prescreen::{Lmos, Orbital, collinear_bound, dipole_energy, orbitals, pair_list};
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_integrals_host::r_moment::moment_into;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use serde_json::Value;

const BRUTE_FORCE_BAR: f64 = 1e-12;
const ERROR_BAR_30: f64 = 0.25;
const FALL_BAR: f64 = 1.7;
/// The reference's centroids and Fock diagonal against the ones rebuilt
/// here from the same LMOs: the golden C's orthonormality (1e-10) and the
/// JSON's round trip.
const HEADER_BAR: f64 = 1e-9;

fn random_orbital(rng: &mut XorShiftRng, scale: f64) -> Orbital {
    let k = rng.random_range(1..12);
    let mut v = || rng.random_range(-1.0..1.0);
    let dipoles = (0..k).map(|_| [v() * scale, v() * scale, v() * scale]);
    let dipoles: Vec<[f64; 3]> = dipoles.collect();
    Orbital {
        centroid: [10.0 * v(), 10.0 * v(), 10.0 * v()],
        fock: rng.random_range(-1.5..-0.3),
        energies: (0..k).map(|_| rng.random_range(0.1..3.0)).collect(),
        dipoles,
    }
}

/// Eq. 17 the long way: each dipole-approximated integral `(i μ̃|j ν̃) ≈
/// [d_i·d_j − 3 (d_i·R̂)(d_j·R̂)] / R³`, through `−4 Σ (i μ̃|j ν̃)² / Δ`.
fn brute_force(i: &Orbital, j: &Orbital) -> f64 {
    let r: Vec<f64> = (0..3).map(|x| i.centroid[x] - j.centroid[x]).collect();
    let length = r.iter().map(|x| x * x).sum::<f64>().sqrt();
    let unit: Vec<f64> = r.iter().map(|x| x / length).collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut energy = 0.0;
    for (di, ei) in i.dipoles.iter().zip(&i.energies) {
        for (dj, ej) in j.dipoles.iter().zip(&j.energies) {
            let integral = (dot(di, dj) - 3.0 * dot(di, &unit) * dot(dj, &unit)) / length.powi(3);
            energy -= 4.0 * integral * integral / (ei + ej - i.fock - j.fock);
        }
    }
    energy
}

#[test]
fn the_estimate_is_its_brute_force_and_the_bound_bounds_it() {
    let mut rng = XorShiftRng::seed_from_u64(5532);
    let mut worst = 0.0_f64;
    let mut tightest = 0.0_f64;
    for case in 0..400 {
        let (a, b) = (random_orbital(&mut rng, 1.0), random_orbital(&mut rng, 1.0));
        let estimate = dipole_energy(&a, &b);
        let bound = collinear_bound(&a, &b);
        let want = brute_force(&a, &b);
        let error = (estimate - want).abs() / want.abs();
        worst = worst.max(error);
        tightest = tightest.max(estimate / bound);
        assert!(estimate <= 0.0 && bound <= 0.0, "case {case}");
        assert!(
            bound.abs() >= estimate.abs(),
            "case {case}: {bound:e} {estimate:e}"
        );
        assert!(error <= BRUTE_FORCE_BAR, "case {case}: {error:e}");
        let swapped = (dipole_energy(&b, &a) - estimate).abs() / estimate.abs();
        assert!(
            swapped <= BRUTE_FORCE_BAR,
            "case {case}: symmetric, {swapped:e}"
        );
    }
    println!("400 pairs: worst relative error {worst:.2e}, largest ε^DIP / bound {tightest:.3}");
}

#[test]
fn the_bound_is_reached_by_collinear_dipoles() {
    let mut a = random_orbital(&mut XorShiftRng::seed_from_u64(1), 1.0);
    let mut b = random_orbital(&mut XorShiftRng::seed_from_u64(2), 1.0);
    let r: Vec<f64> = (0..3).map(|x| a.centroid[x] - b.centroid[x]).collect();
    let length = r.iter().map(|x| x * x).sum::<f64>().sqrt();
    for o in [&mut a, &mut b] {
        for d in &mut o.dipoles {
            let size = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            *d = [
                size * r[0] / length,
                size * r[1] / length,
                size * r[2] / length,
            ];
        }
    }
    let (estimate, bound) = (dipole_energy(&a, &b), collinear_bound(&a, &b));
    assert!(
        (estimate - bound).abs() <= 1e-14 * bound.abs(),
        "{estimate:e} {bound:e}"
    );
}

/// One dimer: `(ΔE_DIP, the golden intermolecular sum)`.
fn dimer(name: &str) -> (f64, f64) {
    let test = molecules::load(name).unwrap();
    let golden = test.golden().unwrap();
    let basis = test.basis().unwrap();
    let natoms = test.molecule.natoms() as usize;
    let header = read_json(&format!("prescreen/{name}/golden.json")).unwrap();
    let lmo = read_reference(&format!("prescreen/{name}/lmo"))
        .unwrap()
        .data;
    let pair_energy = read_reference(&format!("prescreen/{name}/pair_energy"))
        .unwrap()
        .data;
    let (nao, n) = (golden.nao, golden.n_valence());
    assert_eq!(lmo.len(), nao * n);
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let monomer: Vec<u64> = header["monomer"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();

    let mut dipole = vec![0.0; 3 * nao * nao];
    moment_into(&basis, [0.0; 3], 1, &mut dipole);
    let centroids: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            let l = &lmo[i * nao..(i + 1) * nao];
            let mut c = [0.0; 3];
            for (x, m) in dipole.chunks_exact(nao * nao).enumerate() {
                let ml = matmul(m, (nao, nao), false, l, (nao, 1), false);
                c[x] = l.iter().zip(&ml).map(|(a, b)| a * b).sum();
            }
            c
        })
        .collect();
    // F_ii = Σ_k U_ki² ε_k, U = C_valᵀ S L.
    let sl = matmul(&golden.s, (nao, nao), false, &lmo, (nao, n), false);
    let u = matmul(golden.valence(), (nao, n), true, &sl, (nao, n), false);
    let fock: Vec<f64> = (0..n)
        .map(|i| {
            (0..n)
                .map(|k| u[k + i * n] * u[k + i * n] * golden.valence_energies()[k])
                .sum()
        })
        .collect();
    for i in 0..n {
        let want = floats(&header["centroid"][i]);
        for x in 0..3 {
            assert!(
                (centroids[i][x] - want[x]).abs() <= HEADER_BAR,
                "{name} R_{i}"
            );
        }
    }
    for (got, want) in fock.iter().zip(floats(&header["fock"])) {
        assert!((got - want).abs() <= HEADER_BAR, "{name} F_ii {got} {want}");
    }

    let paos = Paos::new(
        &golden.s,
        &golden.c,
        &golden.mo_energy,
        golden.n_occupied,
        ao_atoms(&basis),
    )
    .unwrap();
    // The DOIs (#5527) are not needed for a full domain: every DOI(i, μ̃)
    // planted at one, above t_cut_do_pre = 0.
    let thresholds = Thresholds {
        t_cut_do_pre: 0.0,
        t_cut_pre: f64::INFINITY,
        ..Thresholds::default()
    };
    let lmos = Lmos {
        coefficients: &lmo,
        centroids: &centroids,
        fock: &fock,
    };
    let orbitals = orbitals(
        &lmos,
        &dipole,
        &paos,
        &vec![1.0; nao * n],
        natoms,
        &thresholds,
    )
    .unwrap();
    for o in &orbitals {
        assert_eq!(o.dipoles.len(), golden.n_virtual(), "{name}: a full domain");
    }
    // Every intramolecular pair kept by a planted DOI(i, j), every
    // intermolecular one dropped by an infinite t_cut_pre.
    let doi: Vec<f64> = (0..n * n)
        .map(|k| f64::from(u8::from(monomer[k % n] == monomer[k / n])))
        .collect();
    let list = pair_list(&orbitals, &doi, &thresholds);
    let mut sum = 0.0;
    let mut want = 0.0;
    for j in 0..n {
        let same: Vec<usize> = (0..n).filter(|&i| monomer[i] == monomer[j]).collect();
        assert_eq!(list.map.row(j), same.as_slice(), "{name}: row {j}");
        for i in 0..j {
            if monomer[i] != monomer[j] {
                let e = dipole_energy(&orbitals[i], &orbitals[j]);
                println!(
                    "{name} pair ({i}, {j}): ε^DIP {e:.4e}  golden {:.4e}",
                    pair_energy[i + j * n]
                );
                sum += e;
                want += pair_energy[i + j * n];
            }
        }
    }
    let golden_sum = header["e_intermolecular"].as_f64().unwrap();
    assert!((want - golden_sum).abs() <= 1e-15, "{name}");
    assert!(
        (list.delta_e_dip - sum).abs() <= 1e-12 * sum.abs(),
        "{name}"
    );
    (list.delta_e_dip, want)
}

#[test]
fn the_dipole_correction_converges_to_the_dimers_pair_energies() {
    let (e30, want30) = dimer("h2o_dimer_30");
    let (e60, want60) = dimer("h2o_dimer_60");
    let error30 = (e30 - want30).abs() / want30.abs();
    let error60 = (e60 - want60).abs() / want60.abs();
    println!(
        "30 bohr: ΔE_DIP {e30:.6e}, golden {want30:.6e}, relative error {error30:.3e}\n\
         60 bohr: ΔE_DIP {e60:.6e}, golden {want60:.6e}, relative error {error60:.3e}\n\
         the error falls by {:.2}",
        error30 / error60
    );
    assert!(error30 < ERROR_BAR_30, "{error30:e}");
    assert!(error30 >= FALL_BAR * error60, "{error30:e} {error60:e}");
}

/// Ten seeded orbitals with dipoles small enough that some pairs are dropped at
/// the default thresholds.
fn seeded_orbitals(seed: u64) -> Vec<Orbital> {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    (0..10).map(|_| random_orbital(&mut rng, 0.3)).collect()
}

#[test]
fn a_planted_overlap_keeps_a_pair_whatever_its_energy() {
    let orbitals = seeded_orbitals(55);
    let n = orbitals.len();
    let defaults = Thresholds::default();
    let none = pair_list(&orbitals, &vec![0.0; n * n], &defaults);
    // A dropped pair, with its energy, by the bound rule alone.
    let (i, j) = (0..n)
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .find(|&(i, j)| !none.map.row(i).contains(&j))
        .expect("a dropped pair at the defaults");
    let e = dipole_energy(&orbitals[i], &orbitals[j]);
    assert!(e < 0.0);
    let mut doi = vec![0.0; n * n];
    doi[i + j * n] = 2.0 * defaults.t_cut_do_ij;
    doi[j + i * n] = 2.0 * defaults.t_cut_do_ij;
    let planted = pair_list(&orbitals, &doi, &defaults);
    assert!(planted.map.row(i).contains(&j) && planted.map.row(j).contains(&i));
    assert_eq!(planted.map.nnz(), none.map.nnz() + 2);
    let shift = planted.delta_e_dip - (none.delta_e_dip - e);
    assert!(shift.abs() <= 1e-15 * none.delta_e_dip.abs(), "{shift:e}");
    println!(
        "pair ({i}, {j}), ε^DIP {e:.3e}: kept by DOI; ΔE_DIP {:.6e} → {:.6e}",
        none.delta_e_dip, planted.delta_e_dip
    );
}

#[test]
fn every_pair_follows_the_rules() {
    let orbitals = seeded_orbitals(5532);
    let n = orbitals.len();
    let mut rng = XorShiftRng::seed_from_u64(7);
    let mut doi = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..j {
            let x = 10f64.powf(rng.random_range(-8.0..-3.0));
            doi[i + j * n] = x;
            doi[j + i * n] = x;
        }
    }
    let t = Thresholds::default();
    let list = pair_list(&orbitals, &doi, &t);
    assert_eq!(list.map, list.map.inverse(), "symmetric");
    let mut dropped = 0.0;
    let (mut by_doi, mut by_bound, mut n_dropped) = (0, 0, 0);
    for j in 0..n {
        assert!(list.map.row(j).contains(&j), "diagonal {j}");
        for i in 0..j {
            let bound = collinear_bound(&orbitals[i], &orbitals[j]).abs();
            let kept = list.map.row(i).contains(&j);
            if doi[i + j * n] > t.t_cut_do_ij {
                assert!(kept, "({i}, {j}) by DOI");
                by_doi += 1;
            } else if bound >= t.t_cut_pre {
                assert!(kept, "({i}, {j}) by its bound");
                by_bound += 1;
            } else {
                assert!(!kept, "({i}, {j}) dropped");
                dropped += dipole_energy(&orbitals[i], &orbitals[j]);
                n_dropped += 1;
            }
        }
    }
    assert!(
        by_doi > 0 && by_bound > 0 && n_dropped > 0,
        "every rule exercised"
    );
    assert_eq!(list.delta_e_dip, dropped);
    println!("{by_doi} pairs kept by DOI, {by_bound} by the bound, {n_dropped} dropped");
}

#[test]
fn zero_thresholds_keep_every_pair() {
    let mut orbitals = seeded_orbitals(9);
    // One orbital with no dipoles at all: its bound is zero.
    orbitals[3].dipoles.iter_mut().for_each(|d| *d = [0.0; 3]);
    let n = orbitals.len();
    let list = pair_list(&orbitals, &vec![0.0; n * n], &Thresholds::zero());
    assert_eq!(list.map.nnz(), n * n);
    assert_eq!(list.delta_e_dip, 0.0);
}
